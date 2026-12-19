use crate::renderer::SlideRenderer;
use crate::sim::Simulation;
use crate::types::*;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, Modifiers, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

pub fn build_camera_uniforms(
    mode: SimMode,
    cam_x: f64,
    cam_y: f64,
    zoom_px_per_um: f64,
    focus_z_um: f32,
    viewport_w: f32,
    viewport_h: f32,
    params: &SimParams,
    optics_mode: u32,
) -> CameraUniforms {
    let base_dof = ((zoom_px_per_um - 3.0) / 12.0).clamp(0.0, 1.0) as f32;
    // In side-cut 60 um deep vessel view, keep optical DOF gentle so cells across the lumen stay crisp.
    let dof_strength = match mode {
        SimMode::StillSlide => base_dof,
        SimMode::ArterioleVessel => base_dof * 0.22,
    };
    CameraUniforms {
        cam_um: [cam_x as f32, cam_y as f32],
        viewport: [viewport_w.max(1.0), viewport_h.max(1.0)],
        world_size_um: [params.world_w, params.world_h],
        px_per_um: zoom_px_per_um as f32,
        world_depth_um: params.world_depth,
        focus_z_um,
        dof_strength,
        time: params.time,
        optics_mode,
        sim_mode: mode as u32,
        selected_rbc: params.selected_rbc,
        brush_pos_x: params.brush_pos_um[0],
        brush_pos_y: params.brush_pos_um[1],
        brush_rad_um: params.brush_rad_um,
        brush_mode: params.brush_mode,
        vessel_tone: params.vessel_tone,
        heart_phase: params.heart_phase,
        vessel_pathology: params.vessel_pathology,
        flow_q_scale: params.flow_q_scale,
        min_lumen_um: params.min_lumen_um,
        seal_x_start: params.seal_x_start,
    }
}

fn compute_scale_bar(px_per_um: f64) -> (f32, String) {
    const CANDIDATES_UM: &[(f64, &str)] = &[
        (2.0, "2 µm"),
        (5.0, "5 µm"),
        (10.0, "10 µm"),
        (20.0, "20 µm"),
        (50.0, "50 µm"),
        (100.0, "100 µm"),
        (200.0, "200 µm"),
    ];
    let target_px = 140.0;
    let mut best_px = 120.0f64;
    let mut best_label = "20 µm";
    let mut best_err = f64::INFINITY;
    for &(len_um, label) in CANDIDATES_UM {
        let px = len_um * px_per_um;
        if px >= 55.0 && px <= 260.0 {
            let err = (px - target_px).abs();
            if err < best_err {
                best_err = err;
                best_px = px;
                best_label = label;
            }
        }
    }
    (best_px as f32, best_label.to_string())
}

struct GpuState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,

    sim: Simulation,
    renderer: SlideRenderer,

    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,

    mode: SimMode,
    cam_x: f64,
    cam_y: f64,
    zoom: f64,
    target_cam_x: f64,
    target_cam_y: f64,
    target_zoom: f64,
    smooth_teleport: bool,

    focus_z_um: f32,
    time_scale: f64,
    last_frame_t: Instant,
    optics_mode: u32, // 0=Brightfield, 1=DIC, 2=Phase, 3=Darkfield
    vessel_brush: VesselBrushTool,
    plaque_slider: f32,
    paused: bool,
    hud_visible: bool,
    modifiers: Modifiers,

    dragging_left: bool,
    dragging_right: bool,
    drag_moved: bool,
    last_mouse: [f64; 2],
    cursor_pos: [f64; 2],
    last_brush_world: [f64; 2],

    stats: SimStats,
    inspected_rbc: Option<Rbc3D>,
    frame_count: u64,
    fps: f32,
    last_fps_t: Instant,
    fps_frames: u32,
}

impl GpuState {
    fn new(window: Arc<Window>) -> Self {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
            ..Default::default()
        });
        let surface = instance.create_surface(window.clone()).expect("create surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("GPU adapter");

        let mut limits = wgpu::Limits::default();
        limits.max_storage_buffers_per_shader_stage = 8;
        limits.max_buffer_size = 512 * 1024 * 1024;
        limits.max_storage_buffer_binding_size = 256 * 1024 * 1024;

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("primordial_device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("GPU device");

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb() && matches!(f, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm))
            .unwrap_or(caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let mode = SimMode::ArterioleVessel;
        let sim = Simulation::new(&device, &queue, 2026_1001, mode);
        let renderer = SlideRenderer::new(&device, &queue, &sim, format, config.width, config.height);
        let stats = sim.read_stats(&device, &queue);

        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);

        // Start framed cleanly across the entire 760 um (21:1) straight capillary/arteriole!
        let init_zoom = (config.width as f64 * 0.96) / VESSEL_LEN_UM as f64;
        let now = Instant::now();
        Self {
            window,
            surface,
            device,
            queue,
            config,
            sim,
            renderer,
            egui_ctx,
            egui_state,
            egui_renderer,
            mode,
            cam_x: VESSEL_LEN_UM as f64 * 0.5,
            cam_y: VESSEL_CENTER_Y_UM as f64,
            zoom: init_zoom,
            target_cam_x: VESSEL_LEN_UM as f64 * 0.5,
            target_cam_y: VESSEL_CENTER_Y_UM as f64,
            target_zoom: init_zoom,
            smooth_teleport: false,
            focus_z_um: VESSEL_DEPTH_UM * 0.5,
            time_scale: 0.08, // High-speed intravital camera slow-mo for real mm/s arteriolar flow!
            last_frame_t: now,
            optics_mode: 0,
            vessel_brush: VesselBrushTool::AddPlaque,
            plaque_slider: 0.0,
            paused: false,
            hud_visible: true,
            modifiers: Modifiers::default(),
            dragging_left: false,
            dragging_right: false,
            drag_moved: false,
            last_mouse: [0.0, 0.0],
            cursor_pos: [0.0, 0.0],
            last_brush_world: [380.0, 120.0],
            stats,
            inspected_rbc: None,
            frame_count: 0,
            fps: 60.0,
            last_fps_t: now,
            fps_frames: 0,
        }
    }

    fn fit_zoom(&self) -> f64 {
        match self.mode {
            SimMode::StillSlide => ((self.config.width as f64 * 0.92) / SLIDE_W_UM as f64)
                .min((self.config.height as f64 * 0.92) / SLIDE_H_UM as f64),
            SimMode::ArterioleVessel => (self.config.width as f64 * 0.96) / VESSEL_LEN_UM as f64,
        }
    }

    fn switch_mode(&mut self, new_mode: SimMode) {
        if self.mode == new_mode {
            return;
        }
        self.mode = new_mode;
        self.inspected_rbc = None;
        self.plaque_slider = 0.0;
        self.sim.set_mode_and_reset(&self.device, &self.queue, new_mode, self.sim.seed.wrapping_add(7));
        self.stats = self.sim.read_stats(&self.device, &self.queue);
        self.smooth_teleport = false;

        match new_mode {
            SimMode::StillSlide => {
                self.cam_x = SLIDE_W_UM as f64 * 0.5;
                self.cam_y = SLIDE_H_UM as f64 * 0.5;
                self.zoom = (self.config.width as f64) / 140.0;
                self.focus_z_um = SLIDE_DEPTH_UM * 0.5;
                self.time_scale = 1.0;
            }
            SimMode::ArterioleVessel => {
                self.cam_x = VESSEL_LEN_UM as f64 * 0.5;
                self.cam_y = VESSEL_CENTER_Y_UM as f64;
                self.zoom = self.fit_zoom();
                self.focus_z_um = VESSEL_DEPTH_UM * 0.5;
                self.time_scale = 0.08;
            }
        }
    }

    fn teleport_to(&mut self, x: f64, y: f64, z: f64) {
        self.target_cam_x = x;
        self.target_cam_y = y;
        self.target_zoom = z.clamp(1.2, 55.0);
        self.smooth_teleport = true;
    }

    fn screen_to_world(&self, sx: f64, sy: f64) -> [f64; 2] {
        let hw = self.config.width as f64 * 0.5;
        let hh = self.config.height as f64 * 0.5;
        [self.cam_x + (sx - hw) / self.zoom, self.cam_y + (sy - hh) / self.zoom]
    }

    fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width > 0 && size.height > 0 {
            self.config.width = size.width;
            self.config.height = size.height;
            self.surface.configure(&self.device, &self.config);
        }
    }

    fn render_frame(&mut self) {
        let now = Instant::now();
        let real_dt = now.duration_since(self.last_frame_t).as_secs_f64().min(0.05);
        self.last_frame_t = now;

        if self.smooth_teleport {
            let alpha = 0.16;
            self.cam_x += (self.target_cam_x - self.cam_x) * alpha;
            self.cam_y += (self.target_cam_y - self.cam_y) * alpha;
            let log_cur = self.zoom.ln();
            let log_tgt = self.target_zoom.ln();
            self.zoom = (log_cur + (log_tgt - log_cur) * alpha).exp();
            if (log_tgt - log_cur).abs() < 0.004
                && (self.target_cam_x - self.cam_x).abs() * self.zoom < 0.5
                && (self.target_cam_y - self.cam_y).abs() * self.zoom < 0.5
            {
                self.cam_x = self.target_cam_x;
                self.cam_y = self.target_cam_y;
                self.zoom = self.target_zoom;
                self.smooth_teleport = false;
            }
        }

        if self.dragging_right {
            let w = self.screen_to_world(self.cursor_pos[0], self.cursor_pos[1]);
            match self.mode {
                SimMode::StillSlide => {
                    let vx = ((w[0] - self.last_brush_world[0]) * 14.0).clamp(-90.0, 90.0) as f32;
                    let vy = ((w[1] - self.last_brush_world[1]) * 14.0).clamp(-90.0, 90.0) as f32;
                    self.last_brush_world = w;
                    self.sim.params.brush_mode = 1;
                    self.sim.params.brush_pos_um = [w[0] as f32, w[1] as f32];
                    self.sim.params.brush_vel_um = [vx, vy];
                    self.sim.params.brush_rad_um = (60.0 / self.zoom.max(0.8)).clamp(14.0, 72.0) as f32;
                }
                SimMode::ArterioleVessel => {
                    let shift = self.modifiers.state().shift_key();
                    let active_tool = if shift {
                        match self.vessel_brush {
                            VesselBrushTool::AddPlaque => VesselBrushTool::RemovePlaque,
                            VesselBrushTool::RemovePlaque => VesselBrushTool::AddPlaque,
                            VesselBrushTool::ConstrictWall => VesselBrushTool::DilateWall,
                            VesselBrushTool::DilateWall => VesselBrushTool::ConstrictWall,
                        }
                    } else {
                        self.vessel_brush
                    };
                    let rad = (55.0 / self.zoom.max(1.0)).clamp(16.0, 68.0) as f32;
                    let wx = w[0] as f32;
                    let wy = w[1] as f32;
                    match active_tool {
                        VesselBrushTool::AddPlaque => {
                            self.sim.paint_plaque(&self.queue, wx, wy, rad, 18.0 * real_dt as f32);
                            self.sim.params.brush_mode = 1;
                        }
                        VesselBrushTool::RemovePlaque => {
                            self.sim.paint_plaque(&self.queue, wx, wy, rad, -22.0 * real_dt as f32);
                            self.sim.params.brush_mode = 2;
                        }
                        VesselBrushTool::ConstrictWall => {
                            self.sim.paint_tone(&self.queue, wx, rad, -0.60 * real_dt as f32);
                            self.sim.params.brush_mode = 3;
                        }
                        VesselBrushTool::DilateWall => {
                            self.sim.paint_tone(&self.queue, wx, rad, 0.60 * real_dt as f32);
                            self.sim.params.brush_mode = 4;
                        }
                    }
                    self.sim.params.brush_pos_um = [wx, wy];
                    self.sim.params.brush_rad_um = rad;
                }
            }
        } else {
            self.sim.params.brush_mode = 0;
        }

        if !self.paused {
            self.sim.step_seconds(&self.device, &self.queue, real_dt * self.time_scale);
        }

        self.frame_count += 1;
        if self.frame_count % 16 == 0 {
            self.stats = self.sim.read_stats(&self.device, &self.queue);
            if self.sim.params.selected_rbc != INVALID_ID {
                let rbcs = self.sim.read_all_rbcs(&self.device, &self.queue);
                if let Some(c) = rbcs.get(self.sim.params.selected_rbc as usize) {
                    if c.state[0] == 1 { self.inspected_rbc = Some(*c); }
                    else { self.inspected_rbc = None; self.sim.params.selected_rbc = INVALID_ID; }
                }
            }
        }

        self.fps_frames += 1;
        let dt_fps = self.last_fps_t.elapsed().as_secs_f32();
        if dt_fps >= 0.4 {
            self.fps = self.fps_frames as f32 / dt_fps;
            self.fps_frames = 0;
            self.last_fps_t = Instant::now();
        }

        let output = match self.surface.get_current_texture() {
            Ok(t) => t,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            Err(_) => return,
        };
        let view = output.texture.create_view(&Default::default());

        let cam = build_camera_uniforms(
            self.mode,
            self.cam_x,
            self.cam_y,
            self.zoom,
            self.focus_z_um,
            self.config.width as f32,
            self.config.height as f32,
            &self.sim.params,
            self.optics_mode,
        );

        let raw_input = self.egui_state.take_egui_input(&self.window);
        let mut req_mode: Option<SimMode> = None;
        let mut req_teleport: Option<&str> = None;
        let mut req_reset = false;
        let mut req_clear_sel = false;
        let mut req_clear_plaque = false;
        let mut req_reset_wall = false;
        let mut req_recompute_hemo = false;
        let mut req_set_plaque: Option<f32> = None;

        let full_output = self.egui_ctx.run(raw_input, |ctx| {
            let (bar_px, bar_label) = compute_scale_bar(cam.px_per_um as f64);
            let fov_um = self.config.width as f64 / (cam.px_per_um as f64).max(1e-6);
            let opt_name = match self.optics_mode {
                0 => "Unstained Brightfield",
                1 => "Nomarski DIC",
                2 => "Phase Contrast",
                _ => "Darkfield",
            };
            let subtitle = match self.mode {
                SimMode::StillSlide => format!(
                    "Microscope Slide · {opt_name} · Focus Z = {:.1} µm",
                    self.focus_z_um
                ),
                SimMode::ArterioleVessel => {
                    let flow_txt = if self.sim.params.min_lumen_um <= 0.25 {
                        "TOTAL OCCLUSION · 0% STASIS".to_string()
                    } else {
                        format!("Flow {:.1}%", self.sim.params.flow_q_scale * 100.0)
                    };
                    format!(
                        "Finite Vessel (760 × {:.0} µm) · {opt_name} · {flow_txt}",
                        VESSEL_BASE_R_UM * 2.0 * self.sim.params.vessel_tone,
                    )
                }
            };

            egui::Area::new(egui::Id::new("scale_bar_overlay"))
                .anchor(egui::Align2::RIGHT_BOTTOM, [-18.0, -16.0])
                .interactable(false)
                .show(ctx, |ui| {
                    egui::Frame::NONE
                        .fill(egui::Color32::from_rgba_unmultiplied(12, 15, 20, 215))
                        .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 36)))
                        .corner_radius(6.0)
                        .inner_margin(egui::Margin::symmetric(12, 8))
                        .show(ui, |ui| {
                            ui.with_layout(egui::Layout::top_down(egui::Align::RIGHT), |ui| {
                                ui.label(egui::RichText::new(subtitle).size(11.5).color(egui::Color32::from_rgb(228, 232, 238)));
                                ui.add_space(4.0);
                                ui.horizontal(|ui| {
                                    ui.label(egui::RichText::new(format!("FOV {:.0} µm  |  {bar_label}", fov_um)).size(12.0).strong().color(egui::Color32::WHITE));
                                    ui.add_space(8.0);
                                    let (rect, _) = ui.allocate_exact_size(
                                        egui::vec2(bar_px / self.window.scale_factor() as f32, 10.0),
                                        egui::Sense::hover(),
                                    );
                                    let p = ui.painter();
                                    let y = rect.center().y;
                                    let stroke = egui::Stroke::new(2.2_f32, egui::Color32::WHITE);
                                    p.line_segment([egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)], stroke);
                                    p.line_segment([egui::pos2(rect.left(), rect.top()), egui::pos2(rect.left(), rect.bottom())], stroke);
                                    p.line_segment([egui::pos2(rect.right(), rect.top()), egui::pos2(rect.right(), rect.bottom())], stroke);
                                });
                            });
                        });
                });

            if !self.hud_visible {
                return;
            }

            egui::Window::new("Primordial · Human Erythrocytes")
                .default_pos([14.0, 14.0])
                .default_width(326.0)
                .resizable(false)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        let mut m = self.mode;
                        if ui.selectable_value(&mut m, SimMode::ArterioleVessel, "Capillary / Vessel (21:1)").changed() {
                            req_mode = Some(SimMode::ArterioleVessel);
                        }
                        if ui.selectable_value(&mut m, SimMode::StillSlide, "Microscope Slide").changed() {
                            req_mode = Some(SimMode::StillSlide);
                        }
                    });
                    ui.separator();

                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(format!("{:.0} FPS", self.fps)).strong());
                        ui.separator();
                        if ui.button(if self.paused { "▶ Play" } else { "⏸ Pause" }).clicked() {
                            self.paused = !self.paused;
                        }
                        if ui.button("↺ Reset").clicked() {
                            req_reset = true;
                        }
                        ui.label(egui::RichText::new("[H] Hide").weak().size(11.0));
                    });

                    ui.separator();
                    ui.horizontal_wrapped(|ui| {
                        ui.label(egui::RichText::new("Optics [O]:").strong().size(12.0));
                        ui.selectable_value(&mut self.optics_mode, 0, "Brightfield");
                        ui.selectable_value(&mut self.optics_mode, 1, "DIC");
                        ui.selectable_value(&mut self.optics_mode, 2, "Phase");
                        ui.selectable_value(&mut self.optics_mode, 3, "Darkfield");
                    });

                    ui.separator();
                    ui.label(egui::RichText::new("Speed (0.01× Slow-Mo ↔ 4×):").strong().size(12.0));
                    ui.horizontal_wrapped(|ui| {
                        for &(spd, lbl) in &[
                            (0.01, "0.01×"),
                            (0.02, "0.02×"),
                            (0.04, "0.04×"),
                            (0.08, "0.08× Cam"),
                            (0.25, "0.25×"),
                            (1.0, "1× Real"),
                            (2.0, "2×"),
                            (4.0, "4×"),
                        ] {
                            ui.selectable_value(&mut self.time_scale, spd, lbl);
                        }
                    });
                    ui.add(
                        egui::Slider::new(&mut self.time_scale, 0.01..=4.0)
                            .logarithmic(true)
                            .fixed_decimals(2)
                            .suffix("×")
                            .text("Fine Speed [ / ]"),
                    );

                    ui.separator();
                    match self.mode {
                        SimMode::StillSlide => {
                            ui.horizontal_wrapped(|ui| {
                                if ui.button("10× Full Slide").clicked() { req_teleport = Some("full"); }
                                if ui.button("40× Live Field").clicked() { req_teleport = Some("field"); }
                                if ui.button("100× Close-Up").clicked() { req_teleport = Some("close"); }
                            });
                            ui.add_space(4.0);
                            ui.add(egui::Slider::new(&mut self.sim.params.ambient_o2, 0.05..=1.0).text("Dissolved O₂"));
                            ui.add(egui::Slider::new(&mut self.focus_z_um, 1.0..=(SLIDE_DEPTH_UM - 1.0)).text("Focus Z (µm)"));
                            ui.label(egui::RichText::new("Shift + Scroll racks the fine-focus knob (watch lens inversion!)").weak().size(11.0));
                            ui.separator();
                            ui.label(format!(
                                "RBCs: {} | Rouleaux: {} | Indented: {}\nEdge-on: {} | O₂ Sat: {:.1}%",
                                self.stats.intact_rbcs,
                                self.stats.rouleaux_rbcs,
                                self.stats.indented_rbcs,
                                self.stats.edge_on_rbcs,
                                self.stats.mean_o2_pct
                            ));
                        }
                        SimMode::ArterioleVessel => {
                            ui.horizontal_wrapped(|ui| {
                                if ui.button("Full 21:1 Vessel").clicked() { req_teleport = Some("full"); }
                                if ui.button("Mid-Vessel 40×").clicked() { req_teleport = Some("mid"); }
                                if ui.button("Cell Close-Up 100×").clicked() { req_teleport = Some("close"); }
                            });
                            ui.add_space(4.0);

                            // Global Vasoconstriction <-> Vasodilation
                            if ui.add(egui::Slider::new(&mut self.sim.params.vessel_tone, 0.45..=1.50).text("Global Vessel Tone")).changed() {
                                req_recompute_hemo = true;
                            }
                            ui.horizontal(|ui| {
                                if ui.button("Constrict").clicked() { self.sim.params.vessel_tone = 0.56; req_recompute_hemo = true; }
                                if ui.button("Normal 36 µm").clicked() { self.sim.params.vessel_tone = 1.0; req_recompute_hemo = true; }
                                if ui.button("Dilate").clicked() { self.sim.params.vessel_tone = 1.42; req_recompute_hemo = true; }
                                if ui.button("Reset Wall").clicked() { self.plaque_slider = 0.0; req_reset_wall = true; }
                            });

                            // Plaque / Stenosis & Pathology
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("Pathology:").strong().size(12.0));
                                ui.selectable_value(&mut self.sim.params.vessel_pathology, 0, "Atheroma (scaled)");
                                ui.selectable_value(&mut self.sim.params.vessel_pathology, 1, "Hyaline (36 µm)");
                            });
                            if ui.add(egui::Slider::new(&mut self.plaque_slider, 0.0..=1.0).text("Focal Stenosis")).changed() {
                                req_set_plaque = Some(self.plaque_slider);
                            }
                            ui.horizontal_wrapped(|ui| {
                                if ui.button("Clear").clicked() { self.plaque_slider = 0.0; req_clear_plaque = true; }
                                if ui.button("60%").clicked() { self.plaque_slider = 0.60; req_set_plaque = Some(0.60); }
                                if ui.button("80%").clicked() { self.plaque_slider = 0.80; req_set_plaque = Some(0.80); }
                                if ui.button("100% Occlude").clicked() { self.plaque_slider = 1.0; req_set_plaque = Some(1.0); }
                            });

                            // Explicit Right-Click Brush Tool Selector
                            ui.add_space(4.0);
                            ui.label(egui::RichText::new("Right-Click Brush Tool:").strong().size(12.0));
                            ui.horizontal_wrapped(|ui| {
                                ui.selectable_value(&mut self.vessel_brush, VesselBrushTool::AddPlaque, "Add Plaque");
                                ui.selectable_value(&mut self.vessel_brush, VesselBrushTool::RemovePlaque, "Remove Plaque");
                                ui.selectable_value(&mut self.vessel_brush, VesselBrushTool::ConstrictWall, "Constrict Wall");
                                ui.selectable_value(&mut self.vessel_brush, VesselBrushTool::DilateWall, "Dilate Wall");
                            });
                            ui.label(egui::RichText::new("Right-drag wall to apply · Shift+Right-drag inverts tool").weak().size(11.0));

                            ui.add_space(4.0);
                            ui.add(egui::Slider::new(&mut self.sim.params.heart_bpm, 40.0..=150.0).text("Pulse Rate (BPM)"));
                            ui.add(egui::Slider::new(&mut self.sim.params.ambient_o2, 0.05..=1.0).text("Dissolved O₂"));
                            ui.add(egui::Slider::new(&mut self.focus_z_um, 2.0..=(self.sim.params.world_depth - 2.0)).text("Focus Z (µm)"));

                            ui.separator();
                            if self.sim.params.min_lumen_um <= 0.25 {
                                ui.colored_label(
                                    egui::Color32::from_rgb(235, 90, 80),
                                    egui::RichText::new("TOTAL OCCLUSION (0.0 µm) · STASIS (Q = 0.0%)").strong(),
                                );
                            }
                            ui.label(format!(
                                "RBCs: {} (H_T {:.1}%) | Parachutes: {} | Min Lumen: {:.1} µm\nRel Flow Q: {:.1}% | Peak: {:.2} mm/s | Avg: {:.2} mm/s\nBase γ̇: {:.0} s⁻¹ | Peak γ̇: {:.0} s⁻¹ | Re: {:.3}",
                                self.stats.intact_rbcs,
                                self.sim.params.tube_hct * 100.0,
                                self.stats.parachutes,
                                self.sim.params.min_lumen_um,
                                self.sim.params.flow_q_scale * 100.0,
                                self.stats.max_speed_um_s * 0.001,
                                self.stats.mean_speed_um_s * 0.001,
                                self.sim.params.wall_shear_rate,
                                self.sim.params.peak_shear_rate,
                                self.sim.params.reynolds_num,
                            ));
                        }
                    }
                });

            if let Some(c) = self.inspected_rbc {
                egui::Window::new(format!("Selected RBC #{}", self.sim.params.selected_rbc))
                    .anchor(egui::Align2::RIGHT_TOP, [-14.0, 14.0])
                    .resizable(false)
                    .show(ctx, |ui| {
                        let kind = if c.traits[1] < -0.5 {
                            "Reticulocyte (Immature RBC)"
                        } else if c.deform[2] > 0.25 {
                            "Parachute / Slipper RBC (In Shear Flow)"
                        } else if c.state[1] >= 1 {
                            "Healthy Disc (Rouleaux Stack)"
                        } else if c.axis_atp[2].abs() < 0.45 {
                            "Healthy Disc (Edge-On)"
                        } else {
                            "Healthy Biconcave Discocyte"
                        };
                        let tilt_deg = c.axis_atp[2].abs().clamp(0.0, 1.0).acos().to_degrees();
                        let spd = (c.vel_o2[0] * c.vel_o2[0] + c.vel_o2[1] * c.vel_o2[1] + c.vel_o2[2] * c.vel_o2[2]).sqrt();
                        ui.label(egui::RichText::new(kind).strong());
                        ui.label(format!("Diameter: {:.2} µm  |  Speed: {:.0} µm/s", c.pos_r[3] * 2.0, spd));
                        ui.label(format!("3D Tilt: {:.0}°  |  Contact Indent: {:.2} µm", tilt_deg, c.indent[3]));
                        ui.label(format!("Hemoglobin: {:.0} g/L  |  O₂ Sat: {:.1}%", 330.0 * c.traits[3], c.vel_o2[3] * 100.0));
                        if ui.button("Close").clicked() { req_clear_sel = true; }
                    });
            }
        });

        if let Some(nm) = req_mode { self.switch_mode(nm); }
        if req_reset {
            self.plaque_slider = 0.0;
            self.sim.set_mode_and_reset(&self.device, &self.queue, self.mode, self.sim.seed.wrapping_add(1));
            self.inspected_rbc = None;
        }
        if req_clear_sel {
            self.inspected_rbc = None;
            self.sim.params.selected_rbc = INVALID_ID;
        }
        if req_clear_plaque { self.sim.clear_plaques(&self.queue); }
        if req_reset_wall { self.sim.reset_wall(&self.queue); }
        if let Some(f) = req_set_plaque { self.sim.set_focal_plaque(&self.queue, f); }
        if req_recompute_hemo { self.sim.recompute_hemodynamics(&self.queue); }
        if let Some(tp) = req_teleport {
            match (self.mode, tp) {
                (SimMode::StillSlide, "full") => self.teleport_to(SLIDE_W_UM as f64 * 0.5, SLIDE_H_UM as f64 * 0.5, self.fit_zoom()),
                (SimMode::StillSlide, "field") => self.teleport_to(self.cam_x.clamp(60.0, 740.0), self.cam_y.clamp(60.0, 440.0), self.config.width as f64 / 140.0),
                (SimMode::StillSlide, "close") => self.teleport_to(self.cam_x.clamp(30.0, 770.0), self.cam_y.clamp(30.0, 470.0), self.config.width as f64 / 56.0),
                (SimMode::ArterioleVessel, "full") => self.teleport_to(VESSEL_LEN_UM as f64 * 0.5, VESSEL_CENTER_Y_UM as f64, self.fit_zoom()),
                (SimMode::ArterioleVessel, "mid") => self.teleport_to(380.0, VESSEL_CENTER_Y_UM as f64, self.config.width as f64 / 180.0),
                (SimMode::ArterioleVessel, "close") => self.teleport_to(380.0, VESSEL_CENTER_Y_UM as f64, self.config.width as f64 / 68.0),
                _ => {}
            }
        }

        self.egui_state.handle_platform_output(&self.window, full_output.platform_output);
        let paint_jobs = self.egui_ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: full_output.pixels_per_point,
        };

        let mut enc = self.device.create_command_encoder(&Default::default());
        self.renderer.encode_render(&self.device, &mut enc, &self.queue, &self.sim, &view, self.config.width, self.config.height, &cam);

        for (id, delta) in &full_output.textures_delta.set {
            self.egui_renderer.update_texture(&self.device, &self.queue, *id, delta);
        }
        self.egui_renderer.update_buffers(&self.device, &self.queue, &mut enc, &paint_jobs, &screen_desc);
        {
            let rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            self.egui_renderer.render(&mut rp.forget_lifetime(), &paint_jobs, &screen_desc);
        }
        for id in &full_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }

        self.queue.submit(Some(enc.finish()));
        output.present();
    }
}

struct AppHandler {
    state: Option<GpuState>,
}

impl ApplicationHandler for AppHandler {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_none() {
            let attrs = WindowAttributes::default()
                .with_title("Primordial — Living Human Erythrocytes (Microscope Slide & 21:1 Vessel)")
                .with_inner_size(PhysicalSize::new(1520, 920));
            let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
            self.state = Some(GpuState::new(window));
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(st) = self.state.as_mut() else { return };
        let resp = st.egui_state.on_window_event(&st.window, &event);
        if resp.consumed {
            // Always propagate modifier updates and button releases so dragging can never stick over HUD!
            match &event {
                WindowEvent::ModifiersChanged(m) => st.modifiers = *m,
                WindowEvent::MouseInput { state: ElementState::Released, button: MouseButton::Right, .. } => {
                    st.dragging_right = false;
                }
                WindowEvent::MouseInput { state: ElementState::Released, button: MouseButton::Left, .. } => {
                    st.dragging_left = false;
                }
                _ => {}
            }
            return;
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(sz) => st.resize(sz),
            WindowEvent::ModifiersChanged(m) => st.modifiers = m,
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::Space => st.paused = !st.paused,
                        KeyCode::KeyH => st.hud_visible = !st.hud_visible,
                        KeyCode::KeyO => st.optics_mode = (st.optics_mode + 1) % 4,
                        KeyCode::BracketLeft => {
                            const SPEEDS: &[f64] = &[0.01, 0.02, 0.04, 0.08, 0.25, 1.0, 2.0, 4.0];
                            if let Some(&prev) = SPEEDS.iter().rev().find(|&&s| s < st.time_scale - 1e-4) {
                                st.time_scale = prev;
                            } else {
                                st.time_scale = SPEEDS[0];
                            }
                        }
                        KeyCode::BracketRight => {
                            const SPEEDS: &[f64] = &[0.01, 0.02, 0.04, 0.08, 0.25, 1.0, 2.0, 4.0];
                            if let Some(&next) = SPEEDS.iter().find(|&&s| s > st.time_scale + 1e-4) {
                                st.time_scale = next;
                            } else {
                                st.time_scale = *SPEEDS.last().unwrap();
                            }
                        }
                        KeyCode::Tab => {
                            let next = if st.mode == SimMode::StillSlide { SimMode::ArterioleVessel } else { SimMode::StillSlide };
                            st.switch_mode(next);
                        }
                        KeyCode::Digit1 => {
                            let fit = st.fit_zoom();
                            match st.mode {
                                SimMode::StillSlide => st.teleport_to(SLIDE_W_UM as f64 * 0.5, SLIDE_H_UM as f64 * 0.5, fit),
                                SimMode::ArterioleVessel => st.teleport_to(VESSEL_LEN_UM as f64 * 0.5, VESSEL_CENTER_Y_UM as f64, fit),
                            }
                        }
                        KeyCode::Digit2 => match st.mode {
                            SimMode::StillSlide => st.teleport_to(st.cam_x.clamp(60.0, 740.0), st.cam_y.clamp(60.0, 440.0), st.config.width as f64 / 140.0),
                            SimMode::ArterioleVessel => st.teleport_to(380.0, VESSEL_CENTER_Y_UM as f64, st.config.width as f64 / 180.0),
                        },
                        KeyCode::Digit3 => match st.mode {
                            SimMode::StillSlide => st.teleport_to(st.cam_x.clamp(30.0, 770.0), st.cam_y.clamp(30.0, 470.0), st.config.width as f64 / 56.0),
                            SimMode::ArterioleVessel => st.teleport_to(380.0, VESSEL_CENTER_Y_UM as f64, st.config.width as f64 / 68.0),
                        },
                        KeyCode::Escape => {
                            st.inspected_rbc = None;
                            st.sim.params.selected_rbc = INVALID_ID;
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => match button {
                MouseButton::Left => {
                    if state == ElementState::Pressed {
                        st.dragging_left = true;
                        st.drag_moved = false;
                        st.last_mouse = st.cursor_pos;
                        st.smooth_teleport = false;
                    } else {
                        if !st.drag_moved {
                            let w = st.screen_to_world(st.cursor_pos[0], st.cursor_pos[1]);
                            if let Some((id, cell)) = st.sim.find_nearest_rbc(&st.device, &st.queue, w, 5.5) {
                                st.sim.params.selected_rbc = id;
                                st.inspected_rbc = Some(cell);
                            } else {
                                st.sim.params.selected_rbc = INVALID_ID;
                                st.inspected_rbc = None;
                            }
                        }
                        st.dragging_left = false;
                    }
                }
                MouseButton::Right => {
                    st.dragging_right = state == ElementState::Pressed;
                    if st.dragging_right {
                        st.last_brush_world = st.screen_to_world(st.cursor_pos[0], st.cursor_pos[1]);
                    }
                }
                _ => {}
            },
            WindowEvent::CursorMoved { position, .. } => {
                let p = [position.x, position.y];
                if st.dragging_left {
                    let dx = p[0] - st.last_mouse[0];
                    let dy = p[1] - st.last_mouse[1];
                    if dx * dx + dy * dy > 4.0 { st.drag_moved = true; }
                    st.cam_x -= dx / st.zoom;
                    st.cam_y -= dy / st.zoom;
                    match st.mode {
                        SimMode::StillSlide => {
                            st.cam_x = st.cam_x.clamp(-120.0, SLIDE_W_UM as f64 + 120.0);
                            st.cam_y = st.cam_y.clamp(-120.0, SLIDE_H_UM as f64 + 120.0);
                        }
                        SimMode::ArterioleVessel => {
                            st.cam_x = st.cam_x.clamp(-60.0, VESSEL_LEN_UM as f64 + 60.0);
                            st.cam_y = st.cam_y.clamp(20.0, VESSEL_STAGE_H_UM as f64 - 20.0);
                        }
                    }
                    st.last_mouse = p;
                }
                st.cursor_pos = p;
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y as f64,
                    MouseScrollDelta::PixelDelta(pos) => pos.y / 60.0,
                };
                if scroll.abs() > 1e-4 {
                    if st.modifiers.state().shift_key() {
                        let max_z = st.sim.params.world_depth - 1.2;
                        st.focus_z_um = (st.focus_z_um + scroll as f32 * 0.65).clamp(1.2, max_z);
                    } else {
                        st.smooth_teleport = false;
                        let world_before = st.screen_to_world(st.cursor_pos[0], st.cursor_pos[1]);
                        let factor = 1.24_f64.powf(scroll);
                        st.zoom = (st.zoom * factor).clamp(1.2, 55.0);
                        let world_after = st.screen_to_world(st.cursor_pos[0], st.cursor_pos[1]);
                        st.cam_x += world_before[0] - world_after[0];
                        st.cam_y += world_before[1] - world_after[1];
                    }
                }
            }
            WindowEvent::RedrawRequested => st.render_frame(),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(st) = self.state.as_ref() {
            st.window.request_redraw();
        }
    }
}

pub fn run_window() {
    let event_loop = EventLoop::new().expect("create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = AppHandler { state: None };
    event_loop.run_app(&mut app).expect("run app");
}
