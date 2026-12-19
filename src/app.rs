use crate::renderer::SlideRenderer;
use crate::sim::{sample_heart_flow_mm_s, wiggers_hud_info, Simulation};
use crate::types::*;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, Modifiers, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

#[inline]
fn smoothstep_f64(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub fn build_camera_uniforms(
    mode: SimMode,
    cam_x: f64,      // Slide: um | Heart: mm!
    cam_y: f64,      // Slide: um | Heart: mm!
    zoom: f64,       // Slide: px_per_um | Heart: px_per_mm!
    focus_z_um: f32,
    viewport_w: f32,
    viewport_h: f32,
    params: &SimParams,
    optics_mode: u32,
) -> CameraUniforms {
    match mode {
        SimMode::StillSlide => {
            let dof_strength = ((zoom - 3.5) / 14.0).clamp(0.0, 1.0) as f32;
            CameraUniforms {
                cam_um: [cam_x as f32, cam_y as f32],
                viewport: [viewport_w.max(1.0), viewport_h.max(1.0)],
                heart_cam_mm: [HEART_WORLD_W_MM * 0.5, HEART_WORLD_H_MM * 0.5],
                world_size_um: [SLIDE_W_UM, SLIDE_H_UM],
                px_per_um: zoom as f32,
                px_per_mm: (zoom * 1000.0) as f32,
                cell_blend: 1.0,
                world_depth_um: SLIDE_DEPTH_UM,
                focus_z_um,
                dof_strength,
                time: params.time,
                optics_mode,
                sim_mode: 0,
                heart_phase: params.heart_phase,
                heart_bpm: params.heart_bpm,
                selected_rbc: params.selected_rbc,
                brush_pos_x: params.brush_pos_um[0],
                brush_pos_y: params.brush_pos_um[1],
                brush_rad_um: params.brush_rad_um,
                brush_mode: params.brush_mode,
                periodic_rbcs: 0,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            }
        }
        SimMode::HeartCirculatory => {
            let px_per_mm = zoom;
            let px_per_um = zoom / 1000.0;
            // Seamless cross-fade from macro 120 mm heart blood -> true-scale 7.82 um 3D RBCs as you zoom past ~500-2200 px/mm!
            let cell_blend = smoothstep_f64(550.0, 2200.0, px_per_mm) as f32;
            // Exact f64 modulo reduction into the 240x240 um local cellular zoom window (ZERO float32 jitter!)
            let patch = ZOOM_PATCH_UM as f64;
            let local_x = (cam_x * 1000.0).rem_euclid(patch) as f32;
            let local_y = (cam_y * 1000.0).rem_euclid(patch) as f32;
            let dof_strength = ((px_per_um - 3.5) / 14.0).clamp(0.0, 1.0) as f32;

            CameraUniforms {
                cam_um: [local_x, local_y],
                viewport: [viewport_w.max(1.0), viewport_h.max(1.0)],
                heart_cam_mm: [cam_x as f32, cam_y as f32],
                world_size_um: [ZOOM_PATCH_UM, ZOOM_PATCH_UM],
                px_per_um: px_per_um as f32,
                px_per_mm: px_per_mm as f32,
                cell_blend,
                world_depth_um: SLIDE_DEPTH_UM,
                focus_z_um,
                dof_strength,
                time: params.time,
                optics_mode,
                sim_mode: 1,
                heart_phase: params.heart_phase,
                heart_bpm: params.heart_bpm,
                selected_rbc: INVALID_ID,
                brush_pos_x: 0.0,
                brush_pos_y: 0.0,
                brush_rad_um: 36.0,
                brush_mode: 0,
                periodic_rbcs: 1,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            }
        }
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
        (500.0, "500 µm"),
        (1_000.0, "1 mm"),
        (2_000.0, "2 mm"),
        (5_000.0, "5 mm"),
        (10_000.0, "10 mm"),
        (20_000.0, "20 mm"),
        (50_000.0, "50 mm"),
    ];
    let target_px = 140.0;
    let mut best_px = 120.0f64;
    let mut best_label = "20 mm";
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
    if best_err.is_infinite() {
        let (len_um, label) = if px_per_um > 25.0 { CANDIDATES_UM[0] } else { *CANDIDATES_UM.last().unwrap() };
        best_px = (len_um * px_per_um).clamp(40.0, 260.0);
        best_label = label;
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
    // Slide mode: um & px_per_um | Heart mode: mm & px_per_mm
    cam_x: f64,
    cam_y: f64,
    zoom: f64,
    target_cam_x: f64,
    target_cam_y: f64,
    target_zoom: f64,
    smooth_teleport: bool,
    focus_z_um: f32,

    // Exact real-time wall-clock time scaling (1.0 = exact real-time!)
    time_scale: f64,
    last_frame_t: Instant,

    optics_mode: u32,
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

        // Open on the new Hyper-Realistic 120 mm Human Heart Circulatory view (Tab switches to Still Microscope Slide anytime!)
        let mode = SimMode::HeartCirculatory;
        let sim = Simulation::new(&device, &queue, 2026_0801, mode);
        let renderer = SlideRenderer::new(&device, &sim, format, config.width, config.height);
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

        let fit_mm = ((config.width as f64 * 0.90) / HEART_WORLD_W_MM as f64)
            .min((config.height as f64 * 0.90) / HEART_WORLD_H_MM as f64);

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
            cam_x: HEART_WORLD_W_MM as f64 * 0.5,
            cam_y: HEART_WORLD_H_MM as f64 * 0.5,
            zoom: fit_mm,
            target_cam_x: HEART_WORLD_W_MM as f64 * 0.5,
            target_cam_y: HEART_WORLD_H_MM as f64 * 0.5,
            target_zoom: fit_mm,
            smooth_teleport: false,
            focus_z_um: SLIDE_DEPTH_UM * 0.5,
            time_scale: 1.0, // Exact 1x Real-Time!
            last_frame_t: now,
            optics_mode: 0,
            paused: false,
            hud_visible: true,
            modifiers: Modifiers::default(),
            dragging_left: false,
            dragging_right: false,
            drag_moved: false,
            last_mouse: [0.0, 0.0],
            cursor_pos: [0.0, 0.0],
            last_brush_world: [400.0, 250.0],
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
            SimMode::HeartCirculatory => ((self.config.width as f64 * 0.90) / HEART_WORLD_W_MM as f64)
                .min((self.config.height as f64 * 0.90) / HEART_WORLD_H_MM as f64),
        }
    }

    fn zoom_bounds(&self) -> (f64, f64) {
        match self.mode {
            SimMode::StillSlide => (0.9, 55.0),
            SimMode::HeartCirculatory => (2.5, 28_000.0), // 280 mm full heart -> 50 um cellular view inside any valve!
        }
    }

    fn switch_mode(&mut self, new_mode: SimMode) {
        if self.mode == new_mode {
            return;
        }
        self.mode = new_mode;
        self.inspected_rbc = None;
        self.sim.set_mode_and_reset(&self.device, &self.queue, new_mode, self.sim.seed.wrapping_add(7));
        self.stats = self.sim.read_stats(&self.device, &self.queue);
        self.focus_z_um = SLIDE_DEPTH_UM * 0.5;
        self.smooth_teleport = false;

        match new_mode {
            SimMode::StillSlide => {
                self.cam_x = SLIDE_W_UM as f64 * 0.5;
                self.cam_y = SLIDE_H_UM as f64 * 0.5;
                self.zoom = (self.config.width as f64) / 140.0;
            }
            SimMode::HeartCirculatory => {
                self.cam_x = HEART_WORLD_W_MM as f64 * 0.5;
                self.cam_y = HEART_WORLD_H_MM as f64 * 0.5;
                self.zoom = self.fit_zoom();
            }
        }
    }

    fn teleport_to(&mut self, x: f64, y: f64, z: f64) {
        let (lo, hi) = self.zoom_bounds();
        self.target_cam_x = x;
        self.target_cam_y = y;
        self.target_zoom = z.clamp(lo, hi);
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

        // In Heart mode, couple the live cellular zoom window to exact local instantaneous blood velocity!
        if self.mode == SimMode::HeartCirculatory {
            let active = self.zoom > 500.0;
            self.sim.params.zoom_active = if active { 1.0 } else { 0.0 };
            if active {
                self.sim.params.zoom_flow_mm_s = sample_heart_flow_mm_s(
                    [self.cam_x as f32, self.cam_y as f32],
                    self.sim.params.heart_phase,
                );
            }
            self.sim.params.brush_mode = 0;
        } else if self.dragging_right {
            let w = self.screen_to_world(self.cursor_pos[0], self.cursor_pos[1]);
            let vx = ((w[0] - self.last_brush_world[0]) * 14.0).clamp(-90.0, 90.0) as f32;
            let vy = ((w[1] - self.last_brush_world[1]) * 14.0).clamp(-90.0, 90.0) as f32;
            self.last_brush_world = w;
            self.sim.params.brush_mode = 1;
            self.sim.params.brush_pos_um = [w[0] as f32, w[1] as f32];
            self.sim.params.brush_vel_um = [vx, vy];
            self.sim.params.brush_rad_um = (60.0 / self.zoom.max(0.8)).clamp(14.0, 72.0) as f32;
        } else {
            self.sim.params.brush_mode = 0;
        }

        // EXACT REAL-TIME WALL-CLOCK STEPPING (1x = real stopwatch time!)
        if !self.paused {
            self.sim.step_seconds(&self.device, &self.queue, real_dt * self.time_scale);
        }

        self.frame_count += 1;
        if self.frame_count % 24 == 0 {
            self.stats = self.sim.read_stats(&self.device, &self.queue);
            if self.mode == SimMode::StillSlide && self.sim.params.selected_rbc != INVALID_ID {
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

        let full_output = self.egui_ctx.run(raw_input, |ctx| {
            // Dynamic real-world scale bar (mm <-> um seamlessly!)
            let (bar_px, bar_label) = compute_scale_bar(cam.px_per_um as f64);
            let fov_um = self.config.width as f64 / (cam.px_per_um as f64).max(1e-6);
            let fov_text = if fov_um >= 1_500.0 {
                format!("FOV {:.1} mm", fov_um / 1_000.0)
            } else {
                format!("FOV {:.0} µm", fov_um)
            };
            let (phase_lbl, lv_p, ao_p, _) = wiggers_hud_info(self.sim.params.heart_phase);
            let subtitle = match self.mode {
                SimMode::StillSlide => format!(
                    "Still Microscope Slide · Focus Z = {:.1} µm · {:.2}× Real-Time",
                    self.focus_z_um, self.time_scale
                ),
                SimMode::HeartCirculatory => {
                    if cam.cell_blend > 0.5 {
                        format!("Zoomed Inside 120 mm Heart · True-Scale 7.82 µm 3D RBCs · {}× Speed", self.time_scale)
                    } else {
                        format!("120 mm Anatomical Human Heart · {:.0} BPM · {phase_lbl}", self.sim.params.heart_bpm)
                    }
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
                                    ui.label(egui::RichText::new(format!("{fov_text}  |  {bar_label}")).size(12.0).strong().color(egui::Color32::WHITE));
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

            egui::Window::new("Primordial · Human Heart & Erythrocytes")
                .default_pos([14.0, 14.0])
                .default_width(312.0)
                .resizable(false)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        let mut m = self.mode;
                        if ui.selectable_value(&mut m, SimMode::StillSlide, "Microscope Slide").changed() {
                            req_mode = Some(SimMode::StillSlide);
                        }
                        if ui.selectable_value(&mut m, SimMode::HeartCirculatory, "120 mm Human Heart").changed() {
                            req_mode = Some(SimMode::HeartCirculatory);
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

                    // Real-Time Speed Selector (exact stopwatch 1x, slow-mo 0.1x/0.25x, fast 2x/4x/8x/16x!)
                    ui.separator();
                    ui.label(egui::RichText::new("Simulation Speed (Real-Time Clock):").strong().size(12.0));
                    ui.horizontal_wrapped(|ui| {
                        for &(spd, lbl) in &[
                            (0.1, "0.1×"),
                            (0.25, "0.25×"),
                            (1.0, "1× Real"),
                            (2.0, "2×"),
                            (4.0, "4×"),
                            (8.0, "8×"),
                            (16.0, "16×"),
                        ] {
                            ui.selectable_value(&mut self.time_scale, spd, lbl);
                        }
                    });

                    ui.separator();
                    match self.mode {
                        SimMode::StillSlide => {
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("Optics:").strong().size(12.0));
                                ui.selectable_value(&mut self.optics_mode, 0, "Brightfield");
                                ui.selectable_value(&mut self.optics_mode, 1, "Phase");
                                ui.selectable_value(&mut self.optics_mode, 2, "Darkfield");
                            });
                            ui.horizontal_wrapped(|ui| {
                                if ui.button("10× Full Slide").clicked() { req_teleport = Some("full"); }
                                if ui.button("40× Live Field").clicked() { req_teleport = Some("field"); }
                                if ui.button("100× Close-Up").clicked() { req_teleport = Some("close"); }
                            });
                            ui.add_space(4.0);
                            ui.add(egui::Slider::new(&mut self.sim.params.ambient_o2, 0.05..=1.0).text("Dissolved O₂"));
                            ui.add(egui::Slider::new(&mut self.focus_z_um, 1.0..=(SLIDE_DEPTH_UM - 1.0)).text("Focus Z (µm)"));
                            ui.label(egui::RichText::new("Shift + Scroll adjusts optical focal plane").weak().size(11.0));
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
                        SimMode::HeartCirculatory => {
                            ui.label(egui::RichText::new("Anatomical Views (Scroll or Keys 1–4):").strong().size(12.0));
                            ui.horizontal_wrapped(|ui| {
                                if ui.button("Full Heart & Vessels").clicked() { req_teleport = Some("full"); }
                                if ui.button("4 Chambers & Valves").clicked() { req_teleport = Some("chambers"); }
                                if ui.button("Aortic Valve").clicked() { req_teleport = Some("aortic"); }
                                if ui.button("Zoom to 7.8 µm RBCs").clicked() { req_teleport = Some("rbcs"); }
                            });
                            ui.add_space(4.0);
                            ui.add(egui::Slider::new(&mut self.sim.params.heart_bpm, 40.0..=160.0).text("Heart Rate (BPM)"));
                            ui.separator();
                            ui.label(egui::RichText::new(phase_lbl).strong().color(egui::Color32::from_rgb(245, 190, 175)));
                            ui.label(format!(
                                "LV Pressure: {:.0} mmHg  |  Aorta: {:.0} mmHg\nPeak Jet: {:.0} cm/s  |  Avg Flow: {:.0} cm/s",
                                lv_p, ao_p, self.stats.max_flow_cm_s, self.stats.mean_flow_cm_s
                            ));
                            ui.label(egui::RichText::new("Scroll deep into any chamber or vessel to resolve real 7.82 µm 3D RBCs").weak().size(11.0));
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
                        } else if c.state[1] >= 1 {
                            "Healthy Disc (Rouleaux Stack)"
                        } else if c.axis_atp[2].abs() < 0.45 {
                            "Healthy Disc (Edge-On)"
                        } else {
                            "Healthy Biconcave Discocyte"
                        };
                        let tilt_deg = c.axis_atp[2].abs().clamp(0.0, 1.0).acos().to_degrees();
                        ui.label(egui::RichText::new(kind).strong());
                        ui.label(format!("Diameter: {:.2} µm  |  Z-depth: {:.1} µm", c.pos_r[3] * 2.0, c.pos_r[2]));
                        ui.label(format!("3D Tilt: {:.0}°  |  Contact Indent: {:.2} µm", tilt_deg, c.indent[3]));
                        ui.label(format!("Hemoglobin: {:.0} g/L  |  O₂ Sat: {:.1}%", 330.0 * c.traits[3], c.vel_o2[3] * 100.0));
                        if ui.button("Close").clicked() { req_clear_sel = true; }
                    });
            }
        });

        if let Some(nm) = req_mode { self.switch_mode(nm); }
        if req_reset {
            self.sim.set_mode_and_reset(&self.device, &self.queue, self.mode, self.sim.seed.wrapping_add(1));
            self.inspected_rbc = None;
        }
        if req_clear_sel {
            self.inspected_rbc = None;
            self.sim.params.selected_rbc = INVALID_ID;
        }
        if let Some(tp) = req_teleport {
            match (self.mode, tp) {
                (SimMode::StillSlide, "full") => self.teleport_to(SLIDE_W_UM as f64 * 0.5, SLIDE_H_UM as f64 * 0.5, self.fit_zoom()),
                (SimMode::StillSlide, "field") => self.teleport_to(self.cam_x.clamp(60.0, 740.0), self.cam_y.clamp(60.0, 440.0), self.config.width as f64 / 140.0),
                (SimMode::StillSlide, "close") => self.teleport_to(self.cam_x.clamp(30.0, 770.0), self.cam_y.clamp(30.0, 470.0), self.config.width as f64 / 56.0),
                (SimMode::HeartCirculatory, "full") => self.teleport_to(HEART_WORLD_W_MM as f64 * 0.5, HEART_WORLD_H_MM as f64 * 0.5, self.fit_zoom()),
                (SimMode::HeartCirculatory, "chambers") => self.teleport_to(138.0, 114.0, (self.config.height as f64) / 118.0),
                (SimMode::HeartCirculatory, "aortic") => self.teleport_to(146.0, 88.0, (self.config.height as f64) / 48.0),
                (SimMode::HeartCirculatory, "rbcs") => self.teleport_to(145.0, 68.0, 12_000.0),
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
        self.renderer.render(&self.device, &mut enc, &self.queue, &self.sim, &view, self.config.width, self.config.height, &cam);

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
                .with_title("Primordial — True-Scale 120 mm Human Heart & 3D Red Blood Cell Simulation")
                .with_inner_size(PhysicalSize::new(1520, 920));
            let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
            self.state = Some(GpuState::new(window));
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(st) = self.state.as_mut() else { return };
        let resp = st.egui_state.on_window_event(&st.window, &event);
        if resp.consumed {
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
                        KeyCode::KeyO => st.optics_mode = (st.optics_mode + 1) % 3,
                        KeyCode::Tab => {
                            let next = if st.mode == SimMode::StillSlide { SimMode::HeartCirculatory } else { SimMode::StillSlide };
                            st.switch_mode(next);
                        }
                        KeyCode::Digit1 => {
                            let fit = st.fit_zoom();
                            match st.mode {
                                SimMode::StillSlide => st.teleport_to(SLIDE_W_UM as f64 * 0.5, SLIDE_H_UM as f64 * 0.5, fit),
                                SimMode::HeartCirculatory => st.teleport_to(HEART_WORLD_W_MM as f64 * 0.5, HEART_WORLD_H_MM as f64 * 0.5, fit),
                            }
                        }
                        KeyCode::Digit2 => match st.mode {
                            SimMode::StillSlide => st.teleport_to(st.cam_x.clamp(60.0, 740.0), st.cam_y.clamp(60.0, 440.0), st.config.width as f64 / 140.0),
                            SimMode::HeartCirculatory => st.teleport_to(138.0, 114.0, (st.config.height as f64) / 118.0),
                        },
                        KeyCode::Digit3 => match st.mode {
                            SimMode::StillSlide => st.teleport_to(st.cam_x.clamp(30.0, 770.0), st.cam_y.clamp(30.0, 470.0), st.config.width as f64 / 56.0),
                            SimMode::HeartCirculatory => st.teleport_to(146.0, 88.0, (st.config.height as f64) / 48.0),
                        },
                        KeyCode::Digit4 if st.mode == SimMode::HeartCirculatory => {
                            st.teleport_to(145.0, 68.0, 12_000.0);
                        }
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
                        if !st.drag_moved && st.mode == SimMode::StillSlide {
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
                        SimMode::HeartCirculatory => {
                            st.cam_x = st.cam_x.clamp(-40.0, HEART_WORLD_W_MM as f64 + 40.0);
                            st.cam_y = st.cam_y.clamp(-40.0, HEART_WORLD_H_MM as f64 + 40.0);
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
                    if st.modifiers.state().shift_key() && st.mode == SimMode::StillSlide {
                        st.focus_z_um = (st.focus_z_um + scroll as f32 * 0.65).clamp(1.0, SLIDE_DEPTH_UM - 1.0);
                    } else {
                        st.smooth_teleport = false;
                        let world_before = st.screen_to_world(st.cursor_pos[0], st.cursor_pos[1]);
                        let (lo, hi) = st.zoom_bounds();
                        let factor = 1.24_f64.powf(scroll);
                        st.zoom = (st.zoom * factor).clamp(lo, hi);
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
