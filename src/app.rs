use crate::renderer::MultiscaleRenderer;
use crate::sim::Simulation;
use crate::types::*;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

#[inline]
pub fn smoothstep_f64(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Shared exact f64 -> CameraUniforms builder used by both interactive app and headless multi-scale capture.
pub fn build_camera_uniforms(
    cam_x_um: f64,
    cam_y_um: f64,
    px_per_um: f64,
    viewport_w: f32,
    viewport_h: f32,
    params: &SimParams,
    stats: &SimStats,
    view_mode: u32,
    brush_active: f32,
) -> CameraUniforms {
    let patch = CELL_PATCH_UM as f64;
    let nano_box = NANO_BOX_NM as f64;

    // Exact f64 modulo reduction so zooming 1,000,000x into 5.5 nm molecules has ZERO float32 jitter!
    let cell_local_x = cam_x_um.rem_euclid(patch) as f32;
    let cell_local_y = cam_y_um.rem_euclid(patch) as f32;
    let nano_local_x = (cam_x_um * 1000.0).rem_euclid(nano_box) as f32;
    let nano_local_y = (cam_y_um * 1000.0).rem_euclid(nano_box) as f32;

    // Smooth scale cross-fades across 7 orders of magnitude:
    // px_per_um = 0.009  -> 90 mm Petri dish fills screen
    // px_per_um = 0.12   -> 10 mm blood drop fills screen
    // px_per_um = 0.55..2.2 -> cross-fade from glossy macro drop into 7.82 um deformable RBCs!
    // px_per_um = 95..240   -> cross-fade inside RBC interior into 1:1 330 mg/mL 5.5 nm hemoglobin!
    let cell_blend = smoothstep_f64(0.55, 2.20, px_per_um) as f32;
    let nano_blend = smoothstep_f64(95.0, 240.0, px_per_um) as f32;

    let total_cells = (stats.intact_rbcs + stats.hemolyzed_rbcs).max(1) as f32;
    let hemolysis_frac = (stats.hemolyzed_rbcs as f32 / total_cells).clamp(0.0, 1.0);
    let sickle_frac = (stats.sickled_rbcs as f32 / total_cells).clamp(0.0, 1.0);

    CameraUniforms {
        dish_cam_um: [cam_x_um as f32, cam_y_um as f32],
        viewport: [viewport_w.max(1.0), viewport_h.max(1.0)],
        cell_cam_local_um: [cell_local_x, cell_local_y],
        nano_cam_local_nm: [nano_local_x, nano_local_y],
        px_per_um: px_per_um as f32,
        dish_radius_um: DISH_RADIUS_UM as f32,
        drop_radius_um: DROP_RADIUS_UM as f32,
        plasma_rim_um: PLASMA_RIM_UM as f32,
        cell_blend,
        nano_blend,
        time: params.time,
        view_mode,
        dish_oxygen: params.dish_oxygen,
        hemolysis_frac,
        tonicity: params.tonicity,
        selected_cell: params.selected_cell,
        patch_um: CELL_PATCH_UM,
        nano_box_nm: NANO_BOX_NM,
        sickle_frac,
        brush_active,
    }
}

/// Pick a clean human-readable scale bar length (1, 2, or 5 x 10^n) between ~90px and ~210px wide.
fn compute_scale_bar(px_per_um: f64) -> (f32, String) {
    // Candidate lengths in micrometers from 10 nm (0.01 um) up to 50 mm (50,000 um)
    const CANDIDATES_UM: &[(f64, &str)] = &[
        (0.01, "10 nm"),
        (0.02, "20 nm"),
        (0.05, "50 nm"),
        (0.1, "100 nm"),
        (0.2, "200 nm"),
        (0.5, "500 nm"),
        (1.0, "1 µm"),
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
    let mut best_label = "10 mm";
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
        let (len_um, label) = if px_per_um > 100.0 { CANDIDATES_UM[0] } else { *CANDIDATES_UM.last().unwrap() };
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
    renderer: MultiscaleRenderer,

    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,

    // Exact f64 multi-scale camera (um from dish center, px/um across 7 orders of magnitude)
    cam_x_um: f64,
    cam_y_um: f64,
    px_per_um: f64,
    target_cam_x_um: f64,
    target_cam_y_um: f64,
    target_px_per_um: f64,
    smooth_teleport: bool,

    view_mode: u32,
    paused: bool,
    steps_per_frame: u32,
    hud_visible: bool,
    right_tool: u32, // 1 = stir pipette, 2 = hypoxic drop

    dragging_left: bool,
    dragging_right: bool,
    drag_moved: bool,
    last_mouse: [f64; 2],
    cursor_pos: [f64; 2],

    stats: SimStats,
    inspected_cell: Option<RbcCell>,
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

        let sim = Simulation::new(&device, &queue, 2026_0501);
        let renderer = MultiscaleRenderer::new(&device, &sim, format, config.width, config.height);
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

        // Start framed cleanly on the FULL 90 mm Petri dish with the single 10 mm blood drop right in the center!
        let min_dim = (config.width.min(config.height) as f64).max(400.0);
        let init_px_per_um = (min_dim * 0.84) / DISH_DIAMETER_UM;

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
            cam_x_um: 0.0,
            cam_y_um: 0.0,
            px_per_um: init_px_per_um,
            target_cam_x_um: 0.0,
            target_cam_y_um: 0.0,
            target_px_per_um: init_px_per_um,
            smooth_teleport: false,
            view_mode: 0,
            paused: false,
            steps_per_frame: 2,
            hud_visible: true,
            right_tool: 1,
            dragging_left: false,
            dragging_right: false,
            drag_moved: false,
            last_mouse: [0.0, 0.0],
            cursor_pos: [0.0, 0.0],
            stats,
            inspected_cell: None,
            frame_count: 0,
            fps: 60.0,
            last_fps_t: Instant::now(),
            fps_frames: 0,
        }
    }

    fn fit_dish_px_per_um(&self) -> f64 {
        let min_dim = (self.config.width.min(self.config.height) as f64).max(400.0);
        (min_dim * 0.84) / DISH_DIAMETER_UM
    }

    fn teleport_to(&mut self, x_um: f64, y_um: f64, px_per_um: f64) {
        self.target_cam_x_um = x_um;
        self.target_cam_y_um = y_um;
        self.target_px_per_um = px_per_um.clamp(0.005, 14_000.0);
        self.smooth_teleport = true;
    }

    fn teleport_inside_rbc(&mut self) {
        // If currently outside the blood drop, look near the drop center (0, 0); otherwise lock onto the closest RBC!
        let r = (self.cam_x_um * self.cam_x_um + self.cam_y_um * self.cam_y_um).sqrt();
        let probe = if r < DROP_RADIUS_UM * 0.90 {
            [self.cam_x_um, self.cam_y_um]
        } else {
            [0.0, 0.0]
        };
        if let Some((pos, id, cell)) = self.sim.find_nearest_intact_rbc(&self.device, &self.queue, probe, 40.0) {
            self.sim.params.selected_cell = id;
            self.inspected_cell = Some(cell);
            // 4,800 px/um -> ~330 nm FOV across 1600px -> each 5.5 nm Hb tetramer is ~26 px wide!
            self.teleport_to(pos[0], pos[1], 4_800.0);
        } else {
            self.teleport_to(0.0, 0.0, 4_800.0);
        }
    }

    fn screen_to_world_um(&self, sx: f64, sy: f64) -> [f64; 2] {
        let hw = self.config.width as f64 * 0.5;
        let hh = self.config.height as f64 * 0.5;
        [
            self.cam_x_um + (sx - hw) / self.px_per_um,
            self.cam_y_um + (sy - hh) / self.px_per_um,
        ]
    }

    fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width > 0 && size.height > 0 {
            self.config.width = size.width;
            self.config.height = size.height;
            self.surface.configure(&self.device, &self.config);
        }
    }

    fn apply_preset(&mut self, preset: &str) {
        match preset {
            "healthy" => {
                self.sim.params.tonicity = 1.0;
                self.sim.params.dish_oxygen = 0.92;
                self.sim.params.sickle_mutation = 0.0;
                self.sim.params.spectrin_scale = 1.0;
                self.sim.params.fibrinogen = 0.28;
                self.sim.params.atp_supply = 1.0;
                self.sim.params.brownian_temp = 1.0;
            }
            "hypotonic" => {
                self.sim.params.tonicity = 0.58;
                self.sim.params.dish_oxygen = 0.90;
                self.sim.params.sickle_mutation = 0.0;
                self.sim.params.fibrinogen = 0.30;
            }
            "hypertonic" => {
                self.sim.params.tonicity = 1.55;
                self.sim.params.dish_oxygen = 0.90;
                self.sim.params.sickle_mutation = 0.0;
                self.sim.params.fibrinogen = 0.40;
            }
            "sickle" => {
                self.sim.params.tonicity = 1.0;
                self.sim.params.dish_oxygen = 0.16;
                self.sim.params.sickle_mutation = 1.0;
                self.sim.params.spectrin_scale = 1.25;
                self.sim.params.fibrinogen = 0.70;
            }
            "rouleaux" => {
                self.sim.params.tonicity = 1.0;
                self.sim.params.dish_oxygen = 0.88;
                self.sim.params.sickle_mutation = 0.0;
                self.sim.params.fibrinogen = 1.95;
            }
            _ => {}
        }
    }

    fn render_frame(&mut self) {
        // Smooth logarithmic zoom & camera interpolation during 1-click scale teleports
        if self.smooth_teleport {
            let alpha = 0.16;
            self.cam_x_um += (self.target_cam_x_um - self.cam_x_um) * alpha;
            self.cam_y_um += (self.target_cam_y_um - self.cam_y_um) * alpha;
            let log_cur = self.px_per_um.ln();
            let log_tgt = self.target_px_per_um.ln();
            self.px_per_um = (log_cur + (log_tgt - log_cur) * alpha).exp();
            if (log_tgt - log_cur).abs() < 0.004
                && (self.target_cam_x_um - self.cam_x_um).abs() * self.px_per_um < 0.5
                && (self.target_cam_y_um - self.cam_y_um).abs() * self.px_per_um < 0.5
            {
                self.cam_x_um = self.target_cam_x_um;
                self.cam_y_um = self.target_cam_y_um;
                self.px_per_um = self.target_px_per_um;
                self.smooth_teleport = false;
            }
        }

        // Update active periodic tile origin so cell_geom knows real drop-edge distance!
        let patch = CELL_PATCH_UM as f64;
        self.sim.params.patch_origin_um = [
            ((self.cam_x_um / patch).floor() * patch) as f32,
            ((self.cam_y_um / patch).floor() * patch) as f32,
        ];

        // Couple Scale 3 nanoscale Hb box to the inspected/dish oxygen & HbS state!
        if let Some(c) = self.inspected_cell {
            self.sim.params.nano_o2 = c.physio[0];
            self.sim.params.nano_sickle = self.sim.params.sickle_mutation * c.traits[1];
        } else {
            self.sim.params.nano_o2 = self.sim.params.dish_oxygen;
            self.sim.params.nano_sickle = self.sim.params.sickle_mutation;
        }

        // Right-drag interactive tool (stir pipette or local hypoxic micro-drop)
        if self.dragging_right && self.px_per_um >= 1.2 {
            let w = self.screen_to_world_um(self.cursor_pos[0], self.cursor_pos[1]);
            self.sim.params.brush_mode = self.right_tool;
            self.sim.params.brush_local_um = [
                w[0].rem_euclid(patch) as f32,
                w[1].rem_euclid(patch) as f32,
            ];
            self.sim.params.brush_rad_um = (48.0 / self.px_per_um.max(0.5)).clamp(10.0, 48.0) as f32;
        } else {
            self.sim.params.brush_mode = 0;
        }

        if !self.paused {
            self.sim.step_batch(&self.device, &self.queue, self.steps_per_frame);
        }

        self.frame_count += 1;
        if self.frame_count % 24 == 0 {
            self.stats = self.sim.read_stats(&self.device, &self.queue);
            if self.sim.params.selected_cell != INVALID_ID {
                let cells = self.sim.read_all_cells(&self.device, &self.queue);
                if let Some(c) = cells.get(self.sim.params.selected_cell as usize) {
                    if c.alive != 0 {
                        self.inspected_cell = Some(*c);
                    } else {
                        self.inspected_cell = None;
                        self.sim.params.selected_cell = INVALID_ID;
                    }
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
            self.cam_x_um,
            self.cam_y_um,
            self.px_per_um,
            self.config.width as f32,
            self.config.height as f32,
            &self.sim.params,
            &self.stats,
            self.view_mode,
            if self.sim.params.brush_mode != 0 { 1.0 } else { 0.0 },
        );

        let raw_input = self.egui_state.take_egui_input(&self.window);
        let mut req_teleport: Option<&str> = None;
        let mut req_preset: Option<&str> = None;
        let mut req_reset = false;
        let mut req_clear_sel = false;

        let full_output = self.egui_ctx.run(raw_input, |ctx| {
            // 1. Always-on crisp dynamic physical scale bar (bottom-right)
            let (bar_px, bar_label) = compute_scale_bar(self.px_per_um);
            let active_scale_desc = if cam.nano_blend > 0.55 {
                "Scale 3 · Inside RBC · 5.5 nm Hemoglobin (330 mg/mL = 270M/RBC)"
            } else if cam.cell_blend > 0.45 {
                "Scale 2 · Cellular Window · 7.82 µm Deformable PBD RBCs"
            } else {
                "Scale 1 · 90 mm Petri Dish · 10 mm Blood Drop (~50 µL · ~250M RBCs)"
            };
            let fov_um = self.config.width as f64 / self.px_per_um;
            let fov_text = if fov_um >= 1_000.0 {
                format!("FOV {:.1} mm", fov_um / 1_000.0)
            } else if fov_um >= 1.5 {
                format!("FOV {:.1} µm", fov_um)
            } else {
                format!("FOV {:.0} nm", fov_um * 1_000.0)
            };

            egui::Area::new(egui::Id::new("scale_bar_overlay"))
                .anchor(egui::Align2::RIGHT_BOTTOM, [-18.0, -16.0])
                .interactable(false)
                .show(ctx, |ui| {
                    egui::Frame::NONE
                        .fill(egui::Color32::from_rgba_unmultiplied(12, 15, 20, 210))
                        .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 36)))
                        .corner_radius(6.0)
                        .inner_margin(egui::Margin::symmetric(12, 8))
                        .show(ui, |ui| {
                            ui.with_layout(egui::Layout::top_down(egui::Align::RIGHT), |ui| {
                                ui.label(
                                    egui::RichText::new(active_scale_desc)
                                        .size(11.5)
                                        .color(egui::Color32::from_rgb(228, 232, 238)),
                                );
                                ui.add_space(4.0);
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new(format!("{fov_text}  |  {bar_label}"))
                                            .size(12.0)
                                            .strong()
                                            .color(egui::Color32::WHITE),
                                    );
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

            // 2. Main compact Biophysical Lab HUD (top-left)
            egui::Window::new("Primordial · True-Scale Human Erythrocytes")
                .default_pos([14.0, 14.0])
                .default_width(305.0)
                .resizable(false)
                .show(ctx, |ui| {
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
                    ui.label(egui::RichText::new("Continuous 3-Scale Zoom (Scroll or Click):").strong().size(12.0));
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("90 mm Dish").clicked() { req_teleport = Some("dish"); }
                        if ui.button("10 mm Drop").clicked() { req_teleport = Some("drop"); }
                        if ui.button("Drop Edge").clicked() { req_teleport = Some("edge"); }
                        if ui.button("7.8 µm RBCs").clicked() { req_teleport = Some("cells"); }
                        if ui.button("5.5 nm Inside RBC").clicked() { req_teleport = Some("nano"); }
                    });

                    ui.separator();
                    ui.label(egui::RichText::new("Real-World Population & Telemetry").strong().size(12.0));
                    ui.label(format!(
                        "Drop: ~50 µL (10 mm) · ~250,000,000 RBCs\nActive 240 µm patch: {} intact | {} burst | {} Rouleaux",
                        self.stats.intact_rbcs, self.stats.hemolyzed_rbcs, self.stats.rouleaux_rbcs
                    ));
                    ui.label(format!(
                        "RBC Interior: 270M Hb/cell (330 mg/mL) · O₂ {:.0}% · HbS {:.0}%",
                        self.stats.mean_o2_pct, self.stats.nano_poly_pct
                    ));

                    ui.separator();
                    ui.label(egui::RichText::new("Physiological Experiments").strong().size(12.0));
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("Healthy").clicked() { req_preset = Some("healthy"); }
                        if ui.button("Hypotonic Burst").clicked() { req_preset = Some("hypotonic"); }
                        if ui.button("Hypertonic").clicked() { req_preset = Some("hypertonic"); }
                        if ui.button("Sickle Crisis").clicked() { req_preset = Some("sickle"); }
                        if ui.button("Rouleaux").clicked() { req_preset = Some("rouleaux"); }
                    });

                    ui.add_space(4.0);
                    let mut cur_on = self.sim.params.current_enabled != 0;
                    if ui.checkbox(&mut cur_on, "Circular Dish Current (OFF by default)").changed() {
                        self.sim.params.current_enabled = if cur_on { 1 } else { 0 };
                    }
                    if cur_on {
                        ui.add(egui::Slider::new(&mut self.sim.params.current_speed, 2.0..=45.0).text("Current µm/s"));
                    }

                    ui.add(egui::Slider::new(&mut self.sim.params.tonicity, 0.52..=1.65).text("Tonicity (1.0=290mOsm)"));
                    ui.add(egui::Slider::new(&mut self.sim.params.dish_oxygen, 0.05..=1.0).text("Dissolved O₂"));
                    ui.add(egui::Slider::new(&mut self.sim.params.sickle_mutation, 0.0..=1.0).text("HbS Sickle Gene"));
                    ui.add(egui::Slider::new(&mut self.sim.params.fibrinogen, 0.0..=2.0).text("Fibrinogen (Rouleaux)"));
                    ui.add(egui::Slider::new(&mut self.sim.params.spectrin_scale, 0.3..=2.2).text("Spectrin Stiffness"));
                    ui.add(egui::Slider::new(&mut self.sim.params.brownian_temp, 0.1..=2.0).text("Thermal Brownian"));

                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label("Stage:");
                        ui.selectable_value(&mut self.view_mode, 0, "Brightfield");
                        ui.selectable_value(&mut self.view_mode, 1, "Dark Lab");
                    });
                    ui.horizontal(|ui| {
                        ui.label("Right-Drag:");
                        ui.selectable_value(&mut self.right_tool, 1, "Stir");
                        ui.selectable_value(&mut self.right_tool, 2, "Hypoxia");
                    });
                });

            // 3. Individual RBC Inspector (when a cell is clicked)
            if let Some(c) = self.inspected_cell {
                egui::Window::new(format!("Selected RBC #{}", self.sim.params.selected_cell))
                    .anchor(egui::Align2::RIGHT_TOP, [-14.0, 14.0])
                    .resizable(false)
                    .show(ctx, |ui| {
                        let status = if c.alive == 2 {
                            "Hemolyzed Ghost"
                        } else if c.physio[3] > 0.35 {
                            "Sickled (Deoxy-HbS Fiber)"
                        } else if c.geom[1] > 0.25 {
                            "Echinocyte (Crenated)"
                        } else if c.rouleaux_links >= 2 {
                            "Rouleaux Stack"
                        } else {
                            "Healthy Biconcave Disc"
                        };
                        ui.label(egui::RichText::new(status).strong());
                        ui.label(format!("Diameter: {:.2} µm  |  Area: {:.1} µm²", RBC_DIAMETER_UM * c.shape[3], c.area));
                        ui.label(format!("Hemoglobin: {:.0}M tetramers ({:.0} mg/mL)", 270.0 * c.traits[3], 330.0 * c.traits[3]));
                        ui.label(format!("O₂ Sat: {:.1}%  |  HbS Poly: {:.0}%", c.physio[0] * 100.0, c.physio[3] * 100.0));
                        ui.label(format!("Membrane Integrity: {:.0}%  |  Stretch: {:.0}%", c.integrity * 100.0, c.physio[2] * 100.0));
                        if ui.button("Zoom Inside This RBC (5.5 nm)").clicked() {
                            req_teleport = Some("nano");
                        }
                        if ui.button("Close").clicked() {
                            req_clear_sel = true;
                        }
                    });
            }
        });

        if req_reset {
            self.sim.reset(&self.device, &self.queue, self.sim.seed.wrapping_add(1));
            self.inspected_cell = None;
        }
        if req_clear_sel {
            self.inspected_cell = None;
            self.sim.params.selected_cell = INVALID_ID;
        }
        if let Some(p) = req_preset {
            self.apply_preset(p);
        }
        if let Some(tp) = req_teleport {
            match tp {
                "dish" => {
                    let fit = self.fit_dish_px_per_um();
                    self.teleport_to(0.0, 0.0, fit);
                }
                "drop" => {
                    let min_dim = (self.config.width.min(self.config.height) as f64).max(400.0);
                    self.teleport_to(0.0, 0.0, (min_dim * 0.72) / (DROP_RADIUS_UM * 2.0));
                }
                "edge" => self.teleport_to(DROP_RADIUS_UM + 260.0, 0.0, 2.6),
                "cells" => self.teleport_to(0.0, 0.0, 17.5),
                "nano" => self.teleport_inside_rbc(),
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
        self.renderer.render(
            &self.device,
            &mut enc,
            &self.queue,
            &self.sim,
            &view,
            self.config.width,
            self.config.height,
            &cam,
        );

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
                .with_title("Primordial — True 3-Scale Human Red Blood Cell Simulation (90 mm → 7.8 µm → 5.5 nm)")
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
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::Space => st.paused = !st.paused,
                        KeyCode::KeyH => st.hud_visible = !st.hud_visible,
                        KeyCode::Digit1 => {
                            let fit = st.fit_dish_px_per_um();
                            st.teleport_to(0.0, 0.0, fit);
                        }
                        KeyCode::Digit2 => {
                            let min_dim = (st.config.width.min(st.config.height) as f64).max(400.0);
                            st.teleport_to(0.0, 0.0, (min_dim * 0.72) / (DROP_RADIUS_UM * 2.0));
                        }
                        KeyCode::Digit3 => st.teleport_to(DROP_RADIUS_UM + 260.0, 0.0, 2.6),
                        KeyCode::Digit4 => st.teleport_to(0.0, 0.0, 17.5),
                        KeyCode::Digit5 => st.teleport_inside_rbc(),
                        KeyCode::Escape => {
                            st.inspected_cell = None;
                            st.sim.params.selected_cell = INVALID_ID;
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
                        if !st.drag_moved && st.px_per_um >= 1.5 {
                            let w = st.screen_to_world_um(st.cursor_pos[0], st.cursor_pos[1]);
                            let r = (w[0] * w[0] + w[1] * w[1]).sqrt();
                            if r <= DROP_RADIUS_UM + 150.0 {
                                if let Some((_, id, cell)) =
                                    st.sim.find_nearest_intact_rbc(&st.device, &st.queue, w, 5.2)
                                {
                                    st.sim.params.selected_cell = id;
                                    st.inspected_cell = Some(cell);
                                } else {
                                    st.sim.params.selected_cell = INVALID_ID;
                                    st.inspected_cell = None;
                                }
                            }
                        }
                        st.dragging_left = false;
                    }
                }
                MouseButton::Right => {
                    st.dragging_right = state == ElementState::Pressed;
                }
                _ => {}
            },
            WindowEvent::CursorMoved { position, .. } => {
                let p = [position.x, position.y];
                if st.dragging_left {
                    let dx = p[0] - st.last_mouse[0];
                    let dy = p[1] - st.last_mouse[1];
                    if dx * dx + dy * dy > 4.0 {
                        st.drag_moved = true;
                    }
                    st.cam_x_um -= dx / st.px_per_um;
                    st.cam_y_um -= dy / st.px_per_um;
                    // Clamp pan gently within ~60 mm of dish center
                    st.cam_x_um = st.cam_x_um.clamp(-60_000.0, 60_000.0);
                    st.cam_y_um = st.cam_y_um.clamp(-60_000.0, 60_000.0);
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
                    st.smooth_teleport = false;
                    let world_before = st.screen_to_world_um(st.cursor_pos[0], st.cursor_pos[1]);
                    let factor = 1.22_f64.powf(scroll);
                    st.px_per_um = (st.px_per_um * factor).clamp(0.0055, 14_000.0);
                    let world_after = st.screen_to_world_um(st.cursor_pos[0], st.cursor_pos[1]);
                    st.cam_x_um += world_before[0] - world_after[0];
                    st.cam_y_um += world_before[1] - world_after[1];
                }
            }
            WindowEvent::RedrawRequested => {
                st.render_frame();
            }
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
