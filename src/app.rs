use crate::renderer::BloodRenderer;
use crate::sim::Simulation;
use crate::types::*;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

struct GpuState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    sim: Simulation,
    renderer: BloodRenderer,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
}

pub struct App {
    gpu: Option<GpuState>,
    rbc_count: u32,
    seed: u64,

    cam_center: [f32; 2],
    cam_zoom: f32,
    view_mode: u32, // 0=Physical Blood (Bright Dish), 1=Molecular Cutaway (Dark Stage), 2=Fluid & O2
    contrast: f32,

    paused: bool,
    steps_per_frame: u32,
    brush_mode: u32, // 1=Stir Vortex, 2=Hypoxic O2 Sink, 3=High-Shear Poke
    brush_radius: f32,
    hud_open: bool,

    cursor_px: [f32; 2],
    left_dragging: bool,
    left_drag_dist: f32,
    right_dragging: bool,

    selected_cell: Option<u32>,
    selected_data: Option<RbcCell>,
    follow_selected: bool,
    stats: SimStats,
    last_frame: Instant,
    fps_smooth: f32,
    frame_counter: u64,
}

fn screen_to_world(cam_center: [f32; 2], cam_zoom: f32, px: [f32; 2], vp: [f32; 2]) -> [f32; 2] {
    [
        cam_center[0] + (px[0] - vp[0] * 0.5) / cam_zoom,
        cam_center[1] + (px[1] - vp[1] * 0.5) / cam_zoom,
    ]
}

fn fit_dish_zoom(vp: [f32; 2]) -> f32 {
    let min_dim = vp[0].min(vp[1]).max(200.0);
    (min_dim / (DISH_RADIUS * 2.22)).clamp(0.16, 4.0)
}

impl App {
    pub fn new(rbc_count: u32, seed: u64) -> Self {
        Self {
            gpu: None,
            rbc_count,
            seed,
            cam_center: DISH_CENTER,
            cam_zoom: 0.44,
            view_mode: 0,
            contrast: 1.05,
            paused: false,
            steps_per_frame: 2,
            brush_mode: 1,
            brush_radius: 90.0,
            hud_open: true,
            cursor_px: [0.0, 0.0],
            left_dragging: false,
            left_drag_dist: 0.0,
            right_dragging: false,
            selected_cell: None,
            selected_data: None,
            follow_selected: false,
            stats: SimStats::default(),
            last_frame: Instant::now(),
            fps_smooth: 60.0,
            frame_counter: 0,
        }
    }

    pub fn run(mut self) -> Result<(), String> {
        let event_loop = EventLoop::new().map_err(|e| format!("EventLoop failed: {e}"))?;
        event_loop.set_control_flow(ControlFlow::Poll);
        event_loop
            .run_app(&mut self)
            .map_err(|e| format!("run_app failed: {e}"))
    }

    fn render_frame(&mut self) {
        let Some(gpu) = self.gpu.as_mut() else { return; };

        let now = Instant::now();
        let dt_frame = (now - self.last_frame).as_secs_f32().clamp(0.0001, 0.25);
        self.last_frame = now;
        self.fps_smooth = self.fps_smooth * 0.9 + (1.0 / dt_frame) * 0.1;
        self.frame_counter += 1;

        let vp = [gpu.config.width as f32, gpu.config.height as f32];
        let brush_world = screen_to_world(self.cam_center, self.cam_zoom, self.cursor_px, vp);

        if self.right_dragging {
            gpu.sim.params.brush_mode = self.brush_mode;
            gpu.sim.params.brush_pos_rad_str = [brush_world[0], brush_world[1], self.brush_radius, 1.0];
        } else {
            gpu.sim.params.brush_mode = 0;
        }
        gpu.sim.params.selected_cell = self.selected_cell.unwrap_or(INVALID_ID);

        if !self.paused && self.steps_per_frame > 0 {
            gpu.sim.step_batch(&gpu.device, &gpu.queue, self.steps_per_frame);
        }

        if self.frame_counter == 1 || self.frame_counter % 8 == 0 {
            self.stats = gpu.sim.read_stats(&gpu.device, &gpu.queue, true);
        }

        if let Some(sel) = self.selected_cell {
            if self.frame_counter % 3 == 0 {
                let all = gpu.sim.read_all_cells(&gpu.device, &gpu.queue);
                let c = all[sel as usize];
                if c.alive != 0 {
                    if self.follow_selected {
                        self.cam_center = c.centroid;
                    }
                    self.selected_data = Some(c);
                } else {
                    self.selected_cell = None;
                    self.selected_data = None;
                    self.follow_selected = false;
                }
            } else if self.follow_selected {
                if let Some(c) = self.selected_data {
                    self.cam_center = c.centroid;
                }
            }
        }

        let output = match gpu.surface.get_current_texture() {
            Ok(tex) => tex,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                gpu.surface.configure(&gpu.device, &gpu.config);
                return;
            }
            Err(e) => {
                log::warn!("surface error: {e:?}");
                return;
            }
        };
        let view = output.texture.create_view(&wgpu::TextureViewDescriptor::default());

        let cam = CameraUniforms {
            center: self.cam_center,
            viewport: vp,
            zoom: self.cam_zoom,
            world_size: WORLD_SIZE,
            dish_radius: DISH_RADIUS,
            time: gpu.sim.params.time,
            view_mode: self.view_mode,
            fluid_res: FLUID_RES,
            selected_cell: self.selected_cell.unwrap_or(INVALID_ID),
            o2_gradient_mode: gpu.sim.params.o2_gradient_mode,
            dish_oxygen: gpu.sim.params.dish_oxygen,
            contrast: self.contrast,
            brush_active: if self.right_dragging { 1.0 } else { 0.0 },
            _pad0: 0.0,
            brush_pos_rad: [brush_world[0], brush_world[1], self.brush_radius, 0.0],
        };

        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        gpu.renderer.render(
            &gpu.device,
            &mut encoder,
            &gpu.queue,
            &gpu.sim,
            &view,
            gpu.config.width,
            gpu.config.height,
            &cam,
        );

        let raw_input = gpu.egui_state.take_egui_input(&gpu.window);
        let mut step_once = false;
        let mut reset_cnt: Option<u32> = None;
        let mut fit_dish = false;
        let mut zoom_cluster = false;
        let mut clear_sel = false;

        let full_output = gpu.egui_ctx.run(raw_input, |ctx| {
            let panel_frame = egui::Frame::window(&ctx.style())
                .fill(egui::Color32::from_rgba_unmultiplied(16, 20, 24, 228))
                .stroke(egui::Stroke::new(
                    1.0_f32,
                    egui::Color32::from_rgba_unmultiplied(120, 140, 150, 100),
                ));

            egui::Window::new("PRIMORDIAL  •  Red Blood Cell Lab")
                .default_pos([14.0, 14.0])
                .default_width(332.0)
                .resizable(false)
                .collapsible(true)
                .open(&mut self.hud_open)
                .frame(panel_frame)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.colored_label(
                            egui::Color32::from_rgb(125, 225, 185),
                            format!("{:.0} FPS", self.fps_smooth),
                        );
                        ui.separator();
                        ui.label(format!("Tick {}", gpu.sim.params.tick));
                        ui.separator();
                        let play_lbl = if self.paused { "▶ Play" } else { "⏸ Pause" };
                        if ui.button(play_lbl).clicked() { self.paused = !self.paused; }
                        if ui.button("Step").clicked() { self.paused = true; step_once = true; }
                    });
                    ui.horizontal(|ui| {
                        ui.small("Speed:");
                        for &spd in &[1u32, 2, 4, 8, 16] {
                            let sel = !self.paused && self.steps_per_frame == spd;
                            if ui.selectable_label(sel, format!("{spd}x")).clicked() {
                                self.steps_per_frame = spd;
                                self.paused = false;
                            }
                        }
                    });

                    ui.separator();
                    egui::Grid::new("rbc_telemetry")
                        .num_columns(2)
                        .spacing([12.0, 2.0])
                        .show(ui, |ui| {
                            ui.label("Intact / Hemolyzed");
                            ui.strong(format!(
                                "{} intact  |  {} burst",
                                self.stats.intact_rbcs, self.stats.hemolyzed_rbcs
                            ));
                            ui.end_row();

                            ui.label("Mean Hb O₂ Saturation");
                            ui.strong(format!(
                                "{:.1}%  (Sickled: {}, {} HbS rods)",
                                self.stats.mean_o2_pct, self.stats.sickled_rbcs, self.stats.polymerized_hb
                            ));
                            ui.end_row();

                            ui.label("Rouleaux / Integrity");
                            ui.strong(format!(
                                "{} stacked  |  {:.0}% intact (+{:.2}%)",
                                self.stats.rouleaux_rbcs, self.stats.mean_integrity_pct, self.stats.mean_stretch_pct * 0.1
                            ));
                            ui.end_row();

                            ui.label("Crowded Molecules");
                            ui.small(format!(
                                "{} Hb ({} spilled) • {} ATP • {} Plt",
                                self.stats.total_hb, self.stats.spilled_hb, self.stats.total_atp, self.stats.total_platelets
                            ));
                            ui.end_row();
                        });

                    ui.separator();
                    ui.horizontal(|ui| {
                        if ui.button("Fit Full Dish").clicked() { fit_dish = true; }
                        if ui.button("Zoom Into RBCs").clicked() { zoom_cluster = true; }
                    });

                    ui.separator();
                    ui.label("View Mode (keys 1–3)");
                    ui.horizontal(|ui| {
                        for (id, name) in [
                            (0u32, "1: Physical Blood"),
                            (1, "2: Molecular Cutaway"),
                            (2, "3: Fluid & O₂"),
                        ] {
                            if ui.selectable_label(self.view_mode == id, name).clicked() {
                                self.view_mode = id;
                            }
                        }
                    });

                    ui.separator();
                    ui.strong("Physiology & Perturbation Experiments");
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("Healthy").clicked() {
                            gpu.sim.params.tonicity = 1.0;
                            gpu.sim.params.dish_oxygen = 0.88;
                            gpu.sim.params.sickle_mutation = 0.0;
                            gpu.sim.params.spectrin_scale = 1.0;
                            gpu.sim.params.fibrinogen = 0.85;
                            gpu.sim.params.swirl_speed = 10.5;
                            gpu.sim.params.o2_gradient_mode = 0;
                            gpu.sim.params.atp_supply = 1.0;
                        }
                        if ui.button("Hypotonic Burst").clicked() {
                            gpu.sim.params.tonicity = 0.58;
                        }
                        if ui.button("Hypertonic Crenate").clicked() {
                            gpu.sim.params.tonicity = 1.48;
                        }
                        if ui.button("Sickle Crisis").clicked() {
                            gpu.sim.params.sickle_mutation = 1.0;
                            gpu.sim.params.dish_oxygen = 0.22;
                            gpu.sim.params.o2_gradient_mode = 1;
                            gpu.sim.params.tonicity = 1.0;
                        }
                        if ui.button("Rouleaux").clicked() {
                            gpu.sim.params.fibrinogen = 1.85;
                            gpu.sim.params.swirl_speed = 2.5;
                            gpu.sim.params.tonicity = 1.0;
                        }
                    });

                    ui.add(egui::Slider::new(&mut gpu.sim.params.swirl_speed, 0.0..=26.0).text("Dish Swirl Current"));
                    ui.add(egui::Slider::new(&mut gpu.sim.params.tonicity, 0.52..=1.60).text("Osmolarity (1.0=Iso)"));
                    ui.add(egui::Slider::new(&mut gpu.sim.params.dish_oxygen, 0.04..=1.0).text("Dissolved O₂"));
                    let mut grad_on = gpu.sim.params.o2_gradient_mode != 0;
                    if ui.checkbox(&mut grad_on, "Spatial O₂ Gradient (Oxy Rim -> Hypoxic Core)").changed() {
                        gpu.sim.params.o2_gradient_mode = u32::from(grad_on);
                    }
                    ui.add(egui::Slider::new(&mut gpu.sim.params.sickle_mutation, 0.0..=1.0).text("HbS Sickle Gene"));
                    ui.add(egui::Slider::new(&mut gpu.sim.params.spectrin_scale, 0.25..=2.4).text("Spectrin Stiffness"));
                    ui.add(egui::Slider::new(&mut gpu.sim.params.fibrinogen, 0.0..=2.0).text("Fibrinogen (Rouleaux)"));
                    ui.add(egui::Slider::new(&mut gpu.sim.params.atp_supply, 0.05..=1.8).text("Glucose / ATP"));
                    ui.add(egui::Slider::new(&mut gpu.sim.params.brownian_temp, 0.0..=2.0).text("Brownian Chaos"));

                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.small("Right-Drag:");
                        for (id, name) in [(1u32, "Stir"), (2, "O₂ Sink"), (3, "Shear Poke")] {
                            if ui.selectable_label(self.brush_mode == id, name).clicked() {
                                self.brush_mode = id;
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        if ui.button("Reset 240 RBCs").clicked() { reset_cnt = Some(240); }
                        if ui.button("Reset 340 RBCs").clicked() { reset_cnt = Some(340); }
                        if ui.button("Reset 440 RBCs").clicked() { reset_cnt = Some(440); }
                    });
                    ui.small("Drag: pan • Scroll: full dish <-> Hb molecules • Click: inspect RBC");
                });

            if let (Some(sel_id), Some(c)) = (self.selected_cell, self.selected_data) {
                let state_str = if c.alive == 2 {
                    "HEMOLYZED (Ghost Membrane)"
                } else if c.physio[3] > 0.25 {
                    "SICKLING (Deoxy-HbS Fibers)"
                } else if c.geom[2] > 0.25 {
                    "CRENATED (Echinocyte)"
                } else if c.area > c.geom[1] * 1.10 {
                    "SWOLLEN (Hypotonic Stress)"
                } else {
                    "Healthy Discocyte"
                };

                egui::Window::new(format!("Erythrocyte #{sel_id}  •  {state_str}"))
                    .anchor(egui::Align2::RIGHT_BOTTOM, [-14.0, -14.0])
                    .default_width(310.0)
                    .resizable(false)
                    .frame(panel_frame)
                    .show(ctx, |ui| {
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut self.follow_selected, "Follow in Current");
                            if ui.button("Zoom Close").clicked() {
                                self.cam_center = c.centroid;
                                self.cam_zoom = self.cam_zoom.max(7.5);
                            }
                            if ui.button("Close").clicked() { clear_sel = true; }
                        });
                        ui.separator();
                        ui.strong("Real Physical Cell Construction");
                        ui.small(format!(
                            "Lipid-Spectrin Wall: {} nodes  |  Stretch: {:.1}%  |  Integrity: {:.0}%",
                            c.ring_n, (c.physio[2] - 1.0).max(0.0) * 100.0, c.integrity * 100.0
                        ));
                        ui.small(format!(
                            "Packed Interior: {} Hemoglobin ({} HbS rods) • {} Spectrin • {} ATP",
                            c.inv[0], c.inv[3], c.inv[1], c.inv[2]
                        ));
                        ui.small(format!(
                            "Bound O₂: {:.1}%  |  ATP Energy: {:.0}%  |  Rouleaux Links: {}",
                            c.physio[0] * 100.0, c.physio[1] * 100.0, c.rouleaux_links
                        ));
                        ui.small(format!(
                            "Osmotic Area: {:.0} / {:.0} target  |  Eccentricity: {:.2}",
                            c.area, c.target_area, c.shape[2]
                        ));
                    });
            }
        });

        gpu.egui_state.handle_platform_output(&gpu.window, full_output.platform_output);
        let paint_jobs = gpu.egui_ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [gpu.config.width, gpu.config.height],
            pixels_per_point: full_output.pixels_per_point,
        };

        for (id, delta) in &full_output.textures_delta.set {
            gpu.egui_renderer.update_texture(&gpu.device, &gpu.queue, *id, delta);
        }
        gpu.egui_renderer.update_buffers(&gpu.device, &gpu.queue, &mut encoder, &paint_jobs, &screen_desc);

        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            gpu.egui_renderer.render(&mut rpass.forget_lifetime(), &paint_jobs, &screen_desc);
        }

        for id in &full_output.textures_delta.free {
            gpu.egui_renderer.free_texture(id);
        }

        gpu.queue.submit(Some(encoder.finish()));
        output.present();

        if step_once { gpu.sim.step_batch(&gpu.device, &gpu.queue, 1); }
        if let Some(cnt) = reset_cnt {
            self.seed = self.seed.wrapping_add(1);
            gpu.sim.reset(&gpu.device, &gpu.queue, cnt, self.seed);
            self.selected_cell = None;
            self.selected_data = None;
            self.follow_selected = false;
        }
        if fit_dish {
            self.cam_center = DISH_CENTER;
            self.cam_zoom = fit_dish_zoom(vp);
            self.follow_selected = false;
        }
        if zoom_cluster {
            self.cam_center = gpu.sim.find_featured_rbc_cluster(&gpu.device, &gpu.queue);
            self.cam_zoom = self.cam_zoom.max(6.2);
            self.follow_selected = false;
        }
        if clear_sel {
            self.selected_cell = None;
            self.selected_data = None;
            self.follow_selected = false;
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() { return; }

        let attrs = Window::default_attributes()
            .with_title("Primordial — Real Soft-Body Red Blood Cell Petri Dish")
            .with_inner_size(LogicalSize::new(1440.0, 900.0));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let surface = instance.create_surface(window.clone()).expect("create surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("No GPU adapter found");

        let mut limits = wgpu::Limits::default();
        limits.max_storage_buffers_per_shader_stage =
            adapter.limits().max_storage_buffers_per_shader_stage.min(16);
        limits.max_buffer_size = adapter.limits().max_buffer_size.min(512 * 1024 * 1024);

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("primordial_device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("request_device failed");

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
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

        let sim = Simulation::new(&device, &queue, self.rbc_count, self.seed);
        let renderer = BloodRenderer::new(&device, &sim, format, config.width, config.height);

        self.cam_center = DISH_CENTER;
        self.cam_zoom = fit_dish_zoom([size.width.max(1) as f32, size.height.max(1) as f32]);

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

        self.gpu = Some(GpuState {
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
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(gpu) = self.gpu.as_mut() else { return; };
        let egui_resp = gpu.egui_state.on_window_event(&gpu.window, &event);
        let ui_wants_pointer = gpu.egui_ctx.wants_pointer_input();
        let ui_wants_keyboard = gpu.egui_ctx.wants_keyboard_input();

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if new_size.width > 0 && new_size.height > 0 {
                    gpu.config.width = new_size.width;
                    gpu.config.height = new_size.height;
                    gpu.surface.configure(&gpu.device, &gpu.config);
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let new_px = [position.x as f32, position.y as f32];
                if self.left_dragging && !ui_wants_pointer {
                    let dx = new_px[0] - self.cursor_px[0];
                    let dy = new_px[1] - self.cursor_px[1];
                    self.left_drag_dist += (dx * dx + dy * dy).sqrt();
                    self.cam_center[0] = (self.cam_center[0] - dx / self.cam_zoom)
                        .clamp(DISH_CENTER[0] - DISH_RADIUS * 1.35, DISH_CENTER[0] + DISH_RADIUS * 1.35);
                    self.cam_center[1] = (self.cam_center[1] - dy / self.cam_zoom)
                        .clamp(DISH_CENTER[1] - DISH_RADIUS * 1.35, DISH_CENTER[1] + DISH_RADIUS * 1.35);
                    self.follow_selected = false;
                }
                self.cursor_px = new_px;
            }
            WindowEvent::MouseInput { state, button, .. } if !ui_wants_pointer => match button {
                MouseButton::Left => {
                    if state == ElementState::Pressed {
                        self.left_dragging = true;
                        self.left_drag_dist = 0.0;
                    } else {
                        self.left_dragging = false;
                        if self.left_drag_dist < 5.0 {
                            let vp = [gpu.config.width as f32, gpu.config.height as f32];
                            let wpos = screen_to_world(self.cam_center, self.cam_zoom, self.cursor_px, vp);
                            if let Some((idx, cell)) = gpu.sim.pick_cell_at(&gpu.device, &gpu.queue, wpos[0], wpos[1]) {
                                self.selected_cell = Some(idx);
                                self.selected_data = Some(cell);
                            } else {
                                self.selected_cell = None;
                                self.selected_data = None;
                                self.follow_selected = false;
                            }
                        }
                    }
                }
                MouseButton::Right => self.right_dragging = state == ElementState::Pressed,
                _ => {}
            },
            WindowEvent::MouseWheel { delta, .. } if !ui_wants_pointer => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(pos) => pos.y as f32 / 40.0,
                };
                let vp = [gpu.config.width as f32, gpu.config.height as f32];
                let before = screen_to_world(self.cam_center, self.cam_zoom, self.cursor_px, vp);
                self.cam_zoom = (self.cam_zoom * (1.14_f32).powf(scroll)).clamp(0.16, 42.0);
                let dx = (self.cursor_px[0] - vp[0] * 0.5) / self.cam_zoom;
                let dy = (self.cursor_px[1] - vp[1] * 0.5) / self.cam_zoom;
                self.cam_center[0] = (before[0] - dx)
                    .clamp(DISH_CENTER[0] - DISH_RADIUS * 1.35, DISH_CENTER[0] + DISH_RADIUS * 1.35);
                self.cam_center[1] = (before[1] - dy)
                    .clamp(DISH_CENTER[1] - DISH_RADIUS * 1.35, DISH_CENTER[1] + DISH_RADIUS * 1.35);
            }
            WindowEvent::KeyboardInput { event, .. }
                if !ui_wants_keyboard && event.state == ElementState::Pressed =>
            {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::Space => self.paused = !self.paused,
                        KeyCode::Digit1 => self.view_mode = 0,
                        KeyCode::Digit2 => self.view_mode = 1,
                        KeyCode::Digit3 => self.view_mode = 2,
                        KeyCode::KeyH => self.hud_open = !self.hud_open,
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => self.render_frame(),
            _ => {
                if egui_resp.repaint {
                    gpu.window.request_redraw();
                }
            }
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(gpu) = &self.gpu {
            gpu.window.request_redraw();
        }
    }
}
