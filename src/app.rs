use crate::renderer::MicroscopeRenderer;
use crate::sim::Simulation;
use crate::types::*;
use std::collections::VecDeque;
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
    renderer: MicroscopeRenderer,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
}

pub struct App {
    gpu: Option<GpuState>,
    initial_cells: u32,
    seed: u64,

    // Camera & optical microscope settings
    cam_center: [f32; 2],
    cam_zoom: f32,
    lens_mode: u32, // 0=DIC, 1=Phase-Contrast, 2=Real Darkfield, 3=Fluid Wake & Chemistry
    show_fields: f32,
    optical_contrast: f32,

    // Playback & pipette
    paused: bool,
    steps_per_frame: u32,
    brush_mode: u32, // 1=Organics, 2=Minerals, 3=Stir Vortex, 4=Spotlight
    brush_radius: f32,
    hud_open: bool,

    // Pointer interaction
    cursor_px: [f32; 2],
    left_dragging: bool,
    left_drag_dist: f32,
    right_dragging: bool,

    // Selection & telemetry
    selected_cell: Option<u32>,
    selected_data: Option<(CellState, Genome)>,
    selected_org: Option<OrganismInfo>,
    follow_selected: bool,
    stats: SimStats,
    pop_history: VecDeque<(u32, u32)>,
    last_frame: Instant,
    fps_smooth: f32,
    frame_counter: u64,
}

fn screen_to_world(
    cam_center: [f32; 2],
    cam_zoom: f32,
    px: [f32; 2],
    viewport: [f32; 2],
) -> [f32; 2] {
    let dx = (px[0] - viewport[0] * 0.5) / cam_zoom;
    let dy = (px[1] - viewport[1] * 0.5) / cam_zoom;
    [cam_center[0] + dx, cam_center[1] + dy]
}

fn fit_dish_zoom(viewport: [f32; 2]) -> f32 {
    let min_dim = viewport[0].min(viewport[1]).max(200.0);
    (min_dim / (DISH_RADIUS * 2.22)).clamp(0.16, 4.0)
}

impl App {
    pub fn new(initial_cells: u32, seed: u64) -> Self {
        Self {
            gpu: None,
            initial_cells,
            seed,
            cam_center: DISH_CENTER,
            cam_zoom: 0.44,
            lens_mode: 0, // Photorealistic DIC brightfield default!
            show_fields: 1.0,
            optical_contrast: 1.0,
            paused: false,
            steps_per_frame: 2,
            brush_mode: 3, // Stir Fluid Vortex default on right-drag!
            brush_radius: 90.0,
            hud_open: true,
            cursor_px: [0.0, 0.0],
            left_dragging: false,
            left_drag_dist: 0.0,
            right_dragging: false,
            selected_cell: None,
            selected_data: None,
            selected_org: None,
            follow_selected: false,
            stats: SimStats::default(),
            pop_history: VecDeque::with_capacity(180),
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
            gpu.sim.params.brush_pos_rad_str =
                [brush_world[0], brush_world[1], self.brush_radius, 1.0];
        } else {
            gpu.sim.params.brush_mode = 0;
        }
        gpu.sim.params.selected_cell = self.selected_cell.unwrap_or(INVALID_CELL);
        gpu.sim.params.selected_organism = self
            .selected_org
            .map(|o| o.organism_id)
            .unwrap_or(INVALID_CELL);

        if !self.paused && self.steps_per_frame > 0 {
            gpu.sim.step_batch(&gpu.device, &gpu.queue, self.steps_per_frame);
        }

        if self.frame_counter == 1 || self.frame_counter % 10 == 0 {
            self.stats = gpu.sim.read_stats(&gpu.device, &gpu.queue, true);
            if self.pop_history.len() >= 180 {
                self.pop_history.pop_front();
            }
            self.pop_history.push_back((self.stats.live_count, self.stats.bonded_cells));
        }

        if let Some(sel) = self.selected_cell {
            if let Some((cell, genome)) = gpu.sim.read_cell(&gpu.device, &gpu.queue, sel) {
                if self.follow_selected {
                    self.cam_center = cell.pos;
                }
                self.selected_data = Some((cell, genome));
            } else {
                self.selected_cell = None;
                self.selected_data = None;
                self.selected_org = None;
                self.follow_selected = false;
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

        let cam_uniform = CameraUniforms {
            center: self.cam_center,
            viewport: vp,
            zoom: self.cam_zoom,
            world_size: WORLD_SIZE,
            dish_radius: DISH_RADIUS,
            time: gpu.sim.params.time,
            lens_mode: self.lens_mode,
            field_res: FIELD_RES,
            fluid_res: FLUID_RES,
            selected_cell: self.selected_cell.unwrap_or(INVALID_CELL),
            selected_organism: self
                .selected_org
                .map(|o| o.organism_id)
                .unwrap_or(INVALID_CELL),
            show_fields: self.show_fields,
            optical_contrast: self.optical_contrast,
            brush_active: if self.right_dragging { 1.0 } else { 0.0 },
            brush_pos_rad: [
                brush_world[0],
                brush_world[1],
                self.brush_radius,
                gpu.sim.params.lamp_angle,
            ],
        };

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame_encoder"),
            });

        gpu.renderer.render_into(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &view,
            &gpu.sim,
            &cam_uniform,
            gpu.config.width,
            gpu.config.height,
        );

        let raw_input = gpu.egui_state.take_egui_input(&gpu.window);
        let mut step_once = false;
        let mut reset_request: Option<u32> = None;
        let mut center_reset = false;
        let mut locate_biggest = false;
        let mut clear_selection = false;

        let full_output = gpu.egui_ctx.run(raw_input, |ctx| {
            let panel_frame = egui::Frame::window(&ctx.style())
                .fill(egui::Color32::from_rgba_unmultiplied(18, 22, 26, 224))
                .stroke(egui::Stroke::new(
                    1.0_f32,
                    egui::Color32::from_rgba_unmultiplied(120, 140, 150, 100),
                ));

            egui::Window::new("PRIMORDIAL  •  Optical Microscope")
                .default_pos([14.0, 14.0])
                .default_width(316.0)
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
                        let tps = if self.paused { 0.0 } else { self.fps_smooth * self.steps_per_frame as f32 };
                        ui.label(format!("{:.0} ticks/s", tps));
                        ui.separator();
                        ui.label(format!("Tick {}", gpu.sim.params.tick));
                    });

                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        let play_lbl = if self.paused { "▶ Play" } else { "⏸ Pause" };
                        if ui.button(play_lbl).clicked() { self.paused = !self.paused; }
                        if ui.button("Step").clicked() { self.paused = true; step_once = true; }
                        for &spd in &[1u32, 3, 10, 25, 50] {
                            let sel = !self.paused && self.steps_per_frame == spd;
                            if ui.selectable_label(sel, format!("{spd}x")).clicked() {
                                self.steps_per_frame = spd;
                                self.paused = false;
                            }
                        }
                    });

                    ui.separator();
                    let multi_pct = if self.stats.live_count > 0 {
                        (self.stats.bonded_cells as f32 / self.stats.live_count as f32) * 100.0
                    } else { 0.0 };

                    egui::Grid::new("eco_stats")
                        .num_columns(2)
                        .spacing([12.0, 2.0])
                        .show(ui, |ui| {
                            ui.label("Live Cells");
                            ui.strong(format!(
                                "{}  (Gen {})",
                                self.stats.live_count, self.stats.max_generation
                            ));
                            ui.end_row();

                            ui.label("Multicellular Tissue");
                            ui.strong(format!(
                                "{:.1}%  ({} bonds)",
                                multi_pct, self.stats.total_bonds
                            ));
                            ui.end_row();

                            ui.label("Births / Deaths");
                            ui.label(format!("+{} / -{}", self.stats.births, self.stats.deaths));
                            ui.end_row();
                        });

                    // 5 Discrete Cell Types breakdown bar
                    ui.add_space(4.0);
                    let n_f = self.stats.live_count.max(1) as f32;
                    let (trect, _) = ui.allocate_exact_size(
                        egui::vec2(ui.available_width(), 10.0),
                        egui::Sense::hover(),
                    );
                    let tp = ui.painter();
                    let tw = trect.width();
                    let mut tx = trect.min.x;
                    for (cnt, col) in [
                        (self.stats.count_photo, egui::Color32::from_rgb(95, 160, 82)),
                        (self.stats.count_flag, egui::Color32::from_rgb(120, 175, 190)),
                        (self.stats.count_myo, egui::Color32::from_rgb(190, 118, 108)),
                        (self.stats.count_decomp, egui::Color32::from_rgb(195, 152, 85)),
                        (self.stats.count_stem, egui::Color32::from_rgb(198, 194, 178)),
                    ] {
                        let sw = (cnt as f32 / n_f) * tw;
                        tp.rect_filled(
                            egui::Rect::from_min_size(egui::pos2(tx, trect.min.y), egui::vec2(sw, trect.height())),
                            0.0,
                            col,
                        );
                        tx += sw;
                    }
                    ui.small(format!(
                        "Photo {} • Flag {} • Myo {} • Decomp {} • Stem {}",
                        self.stats.count_photo,
                        self.stats.count_flag,
                        self.stats.count_myo,
                        self.stats.count_decomp,
                        self.stats.count_stem
                    ));

                    // Closed-Dish Conservation of Matter bar
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.small("Sealed Dish Mass:");
                        ui.strong(format!("{:.0}", self.stats.total_mass));
                    });
                    let tot_m = self.stats.total_mass.max(1.0);
                    let (mrect, _) = ui.allocate_exact_size(
                        egui::vec2(ui.available_width(), 8.0),
                        egui::Sense::hover(),
                    );
                    let mp = ui.painter();
                    let mw = mrect.width();
                    let mut mx = mrect.min.x;
                    for (frac, col) in [
                        (self.stats.total_biomass / tot_m, egui::Color32::from_rgb(100, 175, 105)),
                        (self.stats.total_organics / tot_m, egui::Color32::from_rgb(205, 155, 72)),
                        (self.stats.total_minerals / tot_m, egui::Color32::from_rgb(82, 158, 185)),
                    ] {
                        let sw = (frac * mw).max(0.0);
                        mp.rect_filled(
                            egui::Rect::from_min_size(egui::pos2(mx, mrect.min.y), egui::vec2(sw, mrect.height())),
                            0.0,
                            col,
                        );
                        mx += sw;
                    }
                    ui.small(format!(
                        "Bio {:.0}% • Org {:.0}% • Min {:.0}%",
                        (self.stats.total_biomass / tot_m) * 100.0,
                        (self.stats.total_organics / tot_m) * 100.0,
                        (self.stats.total_minerals / tot_m) * 100.0,
                    ));

                    ui.separator();
                    ui.horizontal(|ui| {
                        if ui.button("🔬 Find Organism").clicked() { locate_biggest = true; }
                        if ui.button("Fit Dish").clicked() { center_reset = true; }
                    });

                    ui.separator();
                    ui.label("Optical Microscope Lens (keys 1–4)");
                    ui.horizontal(|ui| {
                        for (id, name) in [
                            (0u32, "DIC"),
                            (1, "Phase"),
                            (2, "Darkfield"),
                            (3, "Fluid/Chem"),
                        ] {
                            if ui.selectable_label(self.lens_mode == id, name).clicked() {
                                self.lens_mode = id;
                            }
                        }
                    });
                    ui.add(egui::Slider::new(&mut self.optical_contrast, 0.4..=1.8).text("Optical Relief"));
                    ui.add(egui::Slider::new(&mut self.show_fields, 0.0..=1.5).text("Dissolved Soup"));

                    ui.separator();
                    ui.collapsing("Lamp & Physics (Sealed Dish)", |ui| {
                        ui.add(egui::Slider::new(&mut gpu.sim.params.light_intensity, 0.0..=2.2).text("Lamp Brightness"));
                        ui.add(egui::Slider::new(&mut gpu.sim.params.lamp_angle, -std::f32::consts::PI..=std::f32::consts::PI).text("Lamp Angle"));
                        let mut dn = gpu.sim.params.day_night_cycle != 0;
                        if ui.checkbox(&mut dn, "Day / Night Cycle").changed() {
                            gpu.sim.params.day_night_cycle = u32::from(dn);
                        }
                        ui.add(egui::Slider::new(&mut gpu.sim.params.mutation_scale, 0.0..=3.0).text("Mutation Rate"));
                        ui.add(egui::Slider::new(&mut gpu.sim.params.bond_stiffness_scale, 0.3..=2.2).text("Tissue Stiffness"));
                        ui.add(egui::Slider::new(&mut gpu.sim.params.fluid_drag, 2.0..=10.0).text("Water Viscosity"));
                    });

                    ui.collapsing("Micro-Tool (Right-Drag)", |ui| {
                        ui.horizontal(|ui| {
                            for (id, name) in [
                                (3u32, "Stir Water"),
                                (1, "Drop Org"),
                                (2, "Drop Min"),
                                (4, "Lamp"),
                            ] {
                                if ui.selectable_label(self.brush_mode == id, name).clicked() {
                                    self.brush_mode = id;
                                }
                            }
                        });
                        ui.add(egui::Slider::new(&mut self.brush_radius, 25.0..=240.0).text("Tool Radius"));
                    });

                    ui.separator();
                    ui.horizontal(|ui| {
                        if ui.button("Re-seed 3k").clicked() { reset_request = Some(3_000); }
                        if ui.button("Re-seed 8k").clicked() { reset_request = Some(8_000); }
                    });
                    ui.small("Drag: pan • Scroll: full zoom • Click: inspect organism • Right-drag: tool");
                });

            // Organism & Developmental Genome Inspector
            if let (Some(sel_id), Some((cell, g))) = (self.selected_cell, self.selected_data) {
                let ctype = (cell.state_flags >> 4) & 15;
                let bcount = (cell.state_flags >> 8) & 15;
                let dmode = (cell.state_flags >> 12) & 3;
                let title = if let Some(org) = self.selected_org {
                    if org.cell_count > 1 {
                        format!("Organism ({} cells) • Cell #{sel_id}", org.cell_count)
                    } else {
                        format!("Cell #{sel_id} (Gen {})", cell.generation)
                    }
                } else {
                    format!("Cell #{sel_id}")
                };

                egui::Window::new(title)
                    .anchor(egui::Align2::RIGHT_BOTTOM, [-14.0, -14.0])
                    .default_width(305.0)
                    .resizable(false)
                    .frame(panel_frame)
                    .show(ctx, |ui| {
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut self.follow_selected, "Follow");
                            if ui.button("Zoom In").clicked() {
                                self.cam_center = cell.pos;
                                self.cam_zoom = self.cam_zoom.max(8.5);
                            }
                            if ui.button("Close").clicked() { clear_selection = true; }
                        });

                        if let Some(org) = self.selected_org {
                            if org.cell_count > 1 {
                                ui.separator();
                                ui.strong(format!(
                                    "Body: {} cells  |  {:.1} Biomass  |  Max r={:.1}",
                                    org.cell_count, org.total_energy, org.max_radius
                                ));
                                ui.small(format!(
                                    "{} Photo • {} Flag • {} Myo • {} Decomp • {} Stem",
                                    org.photo_cells, org.flag_cells, org.myo_cells, org.decomp_cells, org.stem_cells
                                ));
                            }
                        }

                        ui.separator();
                        ui.strong(format!("{}  (Mode {dmode})", cell_type_name(ctype)));
                        ui.small(format!(
                            "Biomass: {:.2}  |  r={:.2}  |  Bonds: {bcount}  |  Gen {}",
                            cell.energy, cell.radius, cell.generation
                        ));

                        ui.add_space(4.0);
                        ui.strong("4-Mode Developmental DNA Program");
                        for m_i in 0..4usize {
                            let m = g.modes[m_i];
                            let mt = (m.spec0[0].floor() as u32).min(4);
                            let n_self = (m.spec0[1].floor() as u32).min(3);
                            let n_child = (m.spec0[2].floor() as u32).min(3);
                            let marker = if m_i as u32 == dmode { "▶" } else { " " };
                            ui.small(format!(
                                "{marker} M{m_i}: {} -> (self M{n_self}, child M{n_child}) bond {:.0}% r={:.1}",
                                match mt {
                                    TYPE_PHOTOCYTE => "Photo",
                                    TYPE_FLAGELLOCYTE => "Flag ",
                                    TYPE_MYOCYTE => "Myo  ",
                                    TYPE_DECOMPOSER => "Decom",
                                    _ => "Stem ",
                                },
                                m.spec0[3] * 100.0,
                                m.spec1[1]
                            ));
                        }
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
                label: Some("egui_render_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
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

        if step_once {
            gpu.sim.step_batch(&gpu.device, &gpu.queue, 1);
        }
        if locate_biggest {
            if let Some((pos, _, _)) = gpu.sim.find_largest_organism_center(&gpu.device, &gpu.queue) {
                self.cam_center = pos;
                self.cam_zoom = self.cam_zoom.max(7.5);
                if let Some((idx, cell, genome, org)) =
                    gpu.sim.pick_nearest_cell(&gpu.device, &gpu.queue, pos, 40.0)
                {
                    self.selected_cell = Some(idx);
                    self.selected_data = Some((cell, genome));
                    self.selected_org = Some(org);
                    self.follow_selected = true;
                }
            }
        }
        if let Some(cnt) = reset_request {
            self.seed = self.seed.wrapping_add(1);
            gpu.sim.reset(&gpu.queue, cnt, self.seed);
            self.pop_history.clear();
            self.selected_cell = None;
            self.selected_data = None;
            self.selected_org = None;
            self.follow_selected = false;
        }
        if center_reset {
            self.cam_center = DISH_CENTER;
            self.cam_zoom = fit_dish_zoom(vp);
            self.follow_selected = false;
        }
        if clear_selection {
            self.selected_cell = None;
            self.selected_data = None;
            self.selected_org = None;
            self.follow_selected = false;
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() { return; }

        let attrs = Window::default_attributes()
            .with_title("Primordial — Optical Microscopy & Cellular Morphogenesis")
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
        .expect("No high-performance GPU adapter found");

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
        self.cam_center = DISH_CENTER;
        self.cam_zoom = fit_dish_zoom([size.width.max(1) as f32, size.height.max(1) as f32]);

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

        let sim = Simulation::new(&device, &queue, self.initial_cells, self.seed);
        let renderer = MicroscopeRenderer::new(&device, &sim, format, config.width, config.height);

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
                            let pick_rad = (20.0 / self.cam_zoom).clamp(8.0, 45.0);
                            if let Some((idx, cell, genome, org)) = gpu.sim.pick_nearest_cell(
                                &gpu.device,
                                &gpu.queue,
                                wpos,
                                pick_rad,
                            ) {
                                self.selected_cell = Some(idx);
                                self.selected_data = Some((cell, genome));
                                self.selected_org = Some(org);
                            } else {
                                self.selected_cell = None;
                                self.selected_data = None;
                                self.selected_org = None;
                                self.follow_selected = false;
                            }
                        }
                    }
                }
                MouseButton::Right => {
                    self.right_dragging = state == ElementState::Pressed;
                }
                _ => {}
            },
            WindowEvent::MouseWheel { delta, .. } if !ui_wants_pointer => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(pos) => pos.y as f32 / 40.0,
                };
                let vp = [gpu.config.width as f32, gpu.config.height as f32];
                let before = screen_to_world(self.cam_center, self.cam_zoom, self.cursor_px, vp);
                let factor = (1.14f32).powf(scroll);
                self.cam_zoom = (self.cam_zoom * factor).clamp(0.16, 36.0);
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
                        KeyCode::Digit1 => self.lens_mode = 0,
                        KeyCode::Digit2 => self.lens_mode = 1,
                        KeyCode::Digit3 => self.lens_mode = 2,
                        KeyCode::Digit4 => self.lens_mode = 3,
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
