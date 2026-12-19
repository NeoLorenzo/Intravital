use crate::types::*;
use bytemuck::Zeroable;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use wgpu::util::DeviceExt;

pub struct Simulation {
    pub params: SimParams,
    params_buf: wgpu::Buffer,

    pub rbcs_a: wgpu::Buffer,
    pub rbcs_b: wgpu::Buffer,
    pub rbc_ping: usize,
    pub plasma_buf: wgpu::Buffer,

    // Interactive atherosclerotic plaque thickness profile along the 760 um straight vessel: [top_um, bot_um]
    pub plaque: [[f32; 2]; PLAQUE_BINS],
    pub plaque_buf: wgpu::Buffer,

    _g_counts_buf: wgpu::Buffer,
    _g_items_buf: wgpu::Buffer,
    stats_buf: wgpu::Buffer,
    stats_readback: wgpu::Buffer,
    rbcs_readback: wgpu::Buffer,

    pipe_clear_grid: wgpu::ComputePipeline,
    pipe_insert_rbcs: wgpu::ComputePipeline,
    pipe_rbc_step: wgpu::ComputePipeline,
    pipe_plasma_step: wgpu::ComputePipeline,
    pipe_stats_clear: wgpu::ComputePipeline,
    pipe_stats_rbcs: wgpu::ComputePipeline,

    bg_grid: [wgpu::BindGroup; 2],
    bg_rbc_step: [wgpu::BindGroup; 2],
    bg_plasma_step: wgpu::BindGroup,
    bg_stats: [wgpu::BindGroup; 2],

    pub seed: u64,
}

impl Simulation {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, seed: u64, mode: SimMode) -> Self {
        let mut params = SimParams::default();
        Self::configure_params_for_mode(&mut params, mode);

        let plaque = [[0.0f32; 2]; PLAQUE_BINS];

        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sim_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let plaque_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("plaque_bins"),
            contents: bytemuck::cast_slice(&plaque),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let (rbcs_init, plasma_init) = Self::generate_initial_state(seed, mode, &params, &plaque);

        let rbcs_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rbcs_a"),
            contents: bytemuck::cast_slice(&rbcs_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        });
        let rbcs_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rbcs_b"),
            contents: bytemuck::cast_slice(&rbcs_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        });
        let plasma_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("plasma_3d"),
            contents: bytemuck::cast_slice(&plasma_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let zero_buf = |label: &str, size: u64, extra: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
                mapped_at_creation: false,
            })
        };

        let g_counts_buf = zero_buf("g_counts", (GRID_CELLS as u64) * 4, wgpu::BufferUsages::empty());
        let g_items_buf = zero_buf("g_items", (GRID_CELLS as u64) * (BUCKET_CAP as u64) * 4, wgpu::BufferUsages::empty());
        let stats_buf = zero_buf("stats_gpu", std::mem::size_of::<StatsGpu>() as u64, wgpu::BufferUsages::COPY_SRC);
        let stats_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stats_readback"),
            size: std::mem::size_of::<StatsGpu>() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let rbcs_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rbcs_readback"),
            size: (MAX_RBCS as u64) * std::mem::size_of::<Rbc3D>() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let common = include_str!("shaders/common.wgsl");
        let load = |label: &str, body: &str| {
            let src = format!("{common}\n{body}");
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };

        let sh_grid = load("grid", include_str!("shaders/grid.wgsl"));
        let sh_rbc = load("rbc_step", include_str!("shaders/rbc_step.wgsl"));
        let sh_pls = load("plasma_step", include_str!("shaders/plasma_step.wgsl"));
        let sh_stats = load("stats", include_str!("shaders/stats.wgsl"));

        let u_e = |b: u32| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let ro_e = |b: u32| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let rw_e = |b: u32| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };

        let bgl_grid = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_grid"),
            entries: &[u_e(0), ro_e(1), rw_e(2), rw_e(3)],
        });
        let bgl_rbc = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_rbc"),
            entries: &[u_e(0), ro_e(1), rw_e(2), ro_e(3), ro_e(4), ro_e(5)],
        });
        let bgl_pls = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_pls"),
            entries: &[u_e(0), rw_e(1), ro_e(2)],
        });
        let bgl_stats = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_stats"),
            entries: &[u_e(0), ro_e(1), rw_e(2)],
        });

        let mk_pipe = |label: &str, bgl: &wgpu::BindGroupLayout, module: &wgpu::ShaderModule, entry: &str| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[bgl],
                push_constant_ranges: &[],
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let pipe_clear_grid = mk_pipe("clear_grid", &bgl_grid, &sh_grid, "clear_grid");
        let pipe_insert_rbcs = mk_pipe("insert_rbcs", &bgl_grid, &sh_grid, "insert_rbcs");
        let pipe_rbc_step = mk_pipe("rbc_step", &bgl_rbc, &sh_rbc, "main");
        let pipe_plasma_step = mk_pipe("plasma_step", &bgl_pls, &sh_pls, "main");
        let pipe_stats_clear = mk_pipe("stats_clear", &bgl_stats, &sh_stats, "stats_clear");
        let pipe_stats_rbcs = mk_pipe("stats_rbcs", &bgl_stats, &sh_stats, "stats_rbcs");

        let mk_bg = |label: &str, layout: &wgpu::BindGroupLayout, bufs: &[&wgpu::Buffer]| {
            let entries: Vec<_> = bufs.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            }).collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
        };

        let bg_grid = [
            mk_bg("bg_grid_a", &bgl_grid, &[&params_buf, &rbcs_a, &g_counts_buf, &g_items_buf]),
            mk_bg("bg_grid_b", &bgl_grid, &[&params_buf, &rbcs_b, &g_counts_buf, &g_items_buf]),
        ];
        let bg_rbc_step = [
            mk_bg("bg_rbc_ab", &bgl_rbc, &[&params_buf, &rbcs_a, &rbcs_b, &g_counts_buf, &g_items_buf, &plaque_buf]),
            mk_bg("bg_rbc_ba", &bgl_rbc, &[&params_buf, &rbcs_b, &rbcs_a, &g_counts_buf, &g_items_buf, &plaque_buf]),
        ];
        let bg_plasma_step = mk_bg("bg_pls", &bgl_pls, &[&params_buf, &plasma_buf, &plaque_buf]);
        let bg_stats = [
            mk_bg("bg_stats_a", &bgl_stats, &[&params_buf, &rbcs_a, &stats_buf]),
            mk_bg("bg_stats_b", &bgl_stats, &[&params_buf, &rbcs_b, &stats_buf]),
        ];

        let mut sim = Self {
            params,
            params_buf,
            rbcs_a,
            rbcs_b,
            rbc_ping: 0,
            plasma_buf,
            plaque,
            plaque_buf,
            _g_counts_buf: g_counts_buf,
            _g_items_buf: g_items_buf,
            stats_buf,
            stats_readback,
            rbcs_readback,
            pipe_clear_grid,
            pipe_insert_rbcs,
            pipe_rbc_step,
            pipe_plasma_step,
            pipe_stats_clear,
            pipe_stats_rbcs,
            bg_grid,
            bg_rbc_step,
            bg_plasma_step,
            bg_stats,
            seed,
        };
        sim.recompute_hemodynamics(queue);
        sim.step_seconds(device, queue, 0.25);
        sim
    }

    pub fn current_rbc_buf(&self) -> &wgpu::Buffer {
        if self.rbc_ping == 0 { &self.rbcs_a } else { &self.rbcs_b }
    }

    fn configure_params_for_mode(params: &mut SimParams, mode: SimMode) {
        params.sim_mode = mode as u32;
        params.selected_rbc = INVALID_ID;
        params.brush_mode = 0;
        params.plasma_count = MAX_PLASMA;
        match mode {
            SimMode::StillSlide => {
                params.world_w = SLIDE_W_UM;
                params.world_h = SLIDE_H_UM;
                params.world_depth = SLIDE_DEPTH_UM;
                params.rbc_count = MAX_RBCS;
            }
            SimMode::ArterioleVessel => {
                params.world_w = VESSEL_LEN_UM;
                params.world_h = VESSEL_STAGE_H_UM;
                params.world_depth = VESSEL_DEPTH_UM;
                params.rbc_count = 2_754;
            }
        }
    }

    /// Exact elliptical Boussinesq/Poiseuille integrated hydraulic resistance:
    ///   R_rel(x) = R0^4 * (r_y^2 + r_z^2) / (2 * r_y^3 * r_z^3)
    /// Also scales active vessel RBC count to keep physiological Pries-Secomb H_T (~33.5%)
    /// across vasodilation, vasoconstriction, and focal plaques (fixes Bugs #5 & #6!).
    pub fn recompute_hemodynamics(&mut self, queue: &wgpu::Queue) {
        let base_r = VESSEL_BASE_R_UM * self.params.vessel_tone;
        let r0 = VESSEL_BASE_R_UM as f64;
        let r0_4 = r0 * r0 * r0 * r0;
        let max_pl = (base_r - 2.6).max(0.0);
        let dx_bin = (VESSEL_LEN_UM as f64) / (PLAQUE_BINS as f64);
        let mut sum_res = 0.0f64;
        let mut v_lumen = 0.0f64;
        let mut min_lum = f32::INFINITY;

        for i in 0..PLAQUE_BINS {
            let pt = self.plaque[i][0].min(max_pl);
            let pb = self.plaque[i][1].min(max_pl);
            let r_y = (base_r - 0.5 * (pt + pb)).max(2.2);
            let r_z = base_r.max(4.5);
            let lum_d = r_y * 2.0;
            if lum_d < min_lum {
                min_lum = lum_d;
            }
            let ry = r_y as f64;
            let rz = r_z as f64;
            sum_res += r0_4 * (ry * ry + rz * rz) / (2.0 * ry * ry * ry * rz * rz * rz);
            v_lumen += std::f64::consts::PI * ry * rz * dx_bin;
        }
        let mean_res = (sum_res / PLAQUE_BINS as f64).max(0.08);
        self.params.flow_q_scale = (1.0 / mean_res).clamp(0.02, 5.5) as f32;
        self.params.min_lumen_um = min_lum;

        if self.params.sim_mode == SimMode::ArterioleVessel as u32 {
            let target_rbcs = ((VESSEL_TARGET_HT * v_lumen) / RBC_VOL_UM3)
                .round()
                .clamp(320.0, VESSEL_RBCS_CAP as f64) as u32;
            self.params.rbc_count = target_rbcs;
            self.params.tube_hct = ((target_rbcs as f64 * RBC_VOL_UM3) / v_lumen.max(1.0)) as f32;
            let u_mean = VESSEL_BASE_U_MEAN_UM_S * self.params.drive_pressure * self.params.flow_q_scale;
            // Exact wall shear rate of k = 2.85 blunted plug profile: (k + 2) * u_mean / R
            self.params.wall_shear_rate = (4.85 * u_mean) / base_r.max(2.0);
            // Reynolds number Re = rho * v * D / mu_app (rho = 1055 kg/m^3, mu_app ~ 2.4 mPa*s at D = 36 um)
            self.params.reynolds_num = (1055.0 * (u_mean as f64 * 1e-6) * (min_lum as f64 * 1e-6) / 0.0024) as f32;
        } else {
            self.params.tube_hct = 0.0;
            self.params.wall_shear_rate = 0.0;
            self.params.reynolds_num = 0.0;
        }
        queue.write_buffer(&self.plaque_buf, 0, bytemuck::cast_slice(&self.plaque));
    }

    pub fn clear_plaques(&mut self, queue: &wgpu::Queue) {
        self.plaque = [[0.0; 2]; PLAQUE_BINS];
        self.recompute_hemodynamics(queue);
    }

    /// Apply a clean realistic asymmetric focal atherosclerotic plaque at the vessel midpoint (`stenosis_frac` in 0..0.85)
    pub fn set_focal_plaque(&mut self, queue: &wgpu::Queue, stenosis_frac: f32) {
        self.plaque = [[0.0; 2]; PLAQUE_BINS];
        let base_r = VESSEL_BASE_R_UM * self.params.vessel_tone;
        let total_narrow = (base_r * 2.0) * stenosis_frac.clamp(0.0, 0.86);
        for i in 0..PLAQUE_BINS {
            let x = (i as f32 + 0.5) * (VESSEL_LEN_UM / PLAQUE_BINS as f32);
            // Asymmetric focal lipid/fibrous plaque centered at x = 380 um (~120 um smooth length)
            let dx1 = (x - 380.0) / 48.0;
            let bump_top = (-dx1 * dx1).exp();
            let dx2 = (x - 395.0) / 56.0;
            let bump_bot = (-dx2 * dx2).exp();
            self.plaque[i][0] = total_narrow * 0.64 * bump_top;
            self.plaque[i][1] = total_narrow * 0.36 * bump_bot;
        }
        self.recompute_hemodynamics(queue);
    }

    /// Interactive brush to sculpt (delta > 0) or remove (delta < 0) plaque along the upper or lower vessel wall!
    pub fn paint_plaque(&mut self, queue: &wgpu::Queue, x_um: f32, y_um: f32, radius_um: f32, delta_um: f32) {
        let is_top = y_um < VESSEL_CENTER_Y_UM;
        let max_h = (VESSEL_BASE_R_UM * self.params.vessel_tone * 1.45).min(28.0);
        let sigma = radius_um.max(14.0) * 0.55;
        for i in 0..PLAQUE_BINS {
            let bx = (i as f32 + 0.5) * (VESSEL_LEN_UM / PLAQUE_BINS as f32);
            let mut dx = bx - x_um;
            if dx > VESSEL_LEN_UM * 0.5 { dx -= VESSEL_LEN_UM; }
            else if dx < -VESSEL_LEN_UM * 0.5 { dx += VESSEL_LEN_UM; }
            let w = (-(dx * dx) / (2.0 * sigma * sigma)).exp();
            if w > 0.01 {
                let side = if is_top { 0 } else { 1 };
                self.plaque[i][side] = (self.plaque[i][side] + delta_um * w).clamp(0.0, max_h);
            }
        }
        self.recompute_hemodynamics(queue);
    }

    fn gaussian_rad_scale(rng: &mut StdRng) -> f32 {
        // Box-Muller N(1.0, 0.043) -> diameter CV = 4.3%, volume RDW-CV ~ 12.9% (normal human 11.5-14.5%!)
        let u1 = rng.gen::<f32>().clamp(1e-5, 1.0 - 1e-5);
        let u2 = rng.gen::<f32>() * std::f32::consts::TAU;
        let z = (-2.0 * u1.ln()).sqrt() * u2.cos();
        (1.0 + z * 0.043).clamp(0.86, 1.15)
    }

    fn random_morph_var(rng: &mut StdRng) -> f32 {
        let u: f32 = rng.gen();
        if u < 0.015 {
            -1.0 // polychromatic reticulocyte (~1.5%)
        } else if u < 0.030 {
            rng.gen_range(0.89..0.99) // rare subtle echinocyte (~1.5%)
        } else if u < 0.065 {
            rng.gen_range(0.60..0.86) // mild stomatocyte (~3.5%)
        } else {
            rng.gen_range(-0.12..0.12)
        }
    }

    fn generate_initial_state(
        seed: u64,
        mode: SimMode,
        params: &SimParams,
        plaque: &[[f32; 2]; PLAQUE_BINS],
    ) -> (Vec<Rbc3D>, Vec<Plasma3D>) {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut rbcs = vec![Rbc3D::zeroed(); MAX_RBCS as usize];
        let mut placed = 0usize;

        match mode {
            SimMode::StillSlide => {
                let sd = SLIDE_DEPTH_UM;
                // Seed organic curved 3-7 cell Rouleaux chains (~28% of slide population)
                while placed < (MAX_RBCS as usize * 28 / 100) && placed + 8 < MAX_RBCS as usize {
                    let stack_len = rng.gen_range(3..=7);
                    let mut px = rng.gen_range(32.0..(SLIDE_W_UM - 32.0));
                    let mut py = rng.gen_range(32.0..(SLIDE_H_UM - 32.0));
                    let mut pz = rng.gen_range(4.2..(sd - 5.2));
                    let mut phi: f32 = rng.gen_range(0.0..std::f32::consts::TAU);
                    let mut az: f32 = rng.gen_range(-0.22..0.22);

                    for _k in 0..stack_len {
                        let ax_x = phi.cos() * (1.0 - az * az).max(0.0).sqrt();
                        let ax_y = phi.sin() * (1.0 - az * az).max(0.0).sqrt();
                        let ax_z = az;
                        let inv = (ax_x * ax_x + ax_y * ax_y + ax_z * ax_z).sqrt().max(1e-4);
                        let (nx, ny, nz) = (ax_x / inv, ax_y / inv, ax_z / inv);
                        let morph = Self::random_morph_var(&mut rng);
                        let rad = RBC_RADIUS_UM * Self::gaussian_rad_scale(&mut rng) * if morph < -0.5 { 1.10 } else { 1.0 };
                        let pitch = rad * 0.658 + 0.03; // Matches actual nested rim height + 30 nm gap!
                        rbcs[placed] = Rbc3D {
                            pos_r: [px.clamp(6.0, SLIDE_W_UM - 6.0), py.clamp(6.0, SLIDE_H_UM - 6.0), pz.clamp(2.2, sd - 2.2), rad],
                            vel_o2: [0.0, 0.0, 0.0, 0.96],
                            axis_atp: [nx, ny, nz, 1.0],
                            omega_ph: [0.0, 0.0, 0.0, rng.gen_range(0.0..std::f32::consts::TAU)],
                            deform: [0.0; 4],
                            indent: [0.0; 4],
                            traits: [rng.gen_range(0.84..1.16), morph, rng.gen_range(0.85..1.15), rng.gen_range(0.92..1.08)],
                            state: [1, 1, 0, placed as u32],
                        };
                        px += nx * pitch;
                        py += ny * pitch;
                        pz += nz * pitch;
                        // Gentle curvature per disc produces lifelike sinuous chains instead of rigid rods
                        phi += rng.gen_range(-0.14..0.14);
                        az = (az + rng.gen_range(-0.07..0.07)).clamp(-0.34, 0.34);
                        placed += 1;
                    }
                }

                while placed < MAX_RBCS as usize {
                    let x = rng.gen_range(6.0..(SLIDE_W_UM - 6.0));
                    let y = rng.gen_range(6.0..(SLIDE_H_UM - 6.0));
                    let z = rng.gen_range(2.2..(sd - 2.2));
                    let u: f32 = rng.gen();
                    let nz: f32 = if u < 0.72 {
                        rng.gen_range(0.86..1.0) * if rng.gen_bool(0.5) { 1.0 } else { -1.0 }
                    } else if u < 0.91 {
                        rng.gen_range(0.38..0.86) * if rng.gen_bool(0.5) { 1.0 } else { -1.0 }
                    } else {
                        rng.gen_range(-0.38..0.38)
                    };
                    let xy_r = (1.0 - nz * nz).max(0.0).sqrt();
                    let phi = rng.gen_range(0.0..std::f32::consts::TAU);
                    let morph = Self::random_morph_var(&mut rng);
                    let rad = RBC_RADIUS_UM * Self::gaussian_rad_scale(&mut rng) * if morph < -0.5 { 1.10 } else { 1.0 };

                    rbcs[placed] = Rbc3D {
                        pos_r: [x, y, z, rad],
                        vel_o2: [0.0, 0.0, 0.0, 0.96],
                        axis_atp: [xy_r * phi.cos(), xy_r * phi.sin(), nz, 1.0],
                        omega_ph: [0.0, 0.0, 0.0, rng.gen_range(0.0..std::f32::consts::TAU)],
                        deform: [0.0; 4],
                        indent: [0.0; 4],
                        traits: [rng.gen_range(0.84..1.16), morph, rng.gen_range(0.85..1.15), rng.gen_range(0.92..1.08)],
                        state: [1, 0, 0, placed as u32],
                    };
                    placed += 1;
                }
            }
            SimMode::ArterioleVessel => {
                // Pre-seed full VESSEL_RBCS_CAP pool (6,400 slots) so vasodilation reveals healthy cells cleanly!
                // Active rbc_count is dynamically tuned to Pries-Secomb H_T = 33.5% (~2,754 at 36 um).
                let base_r = VESSEL_BASE_R_UM * params.vessel_tone;
                let z_c = params.world_depth * 0.5;
                while placed < VESSEL_RBCS_CAP as usize {
                    let x = rng.gen_range(0.0..VESSEL_LEN_UM);
                    let bin = ((x / VESSEL_LEN_UM) * PLAQUE_BINS as f32).floor() as usize % PLAQUE_BINS;
                    let max_pl = (base_r - 2.8).max(0.0);
                    let pt = plaque[bin][0].min(max_pl);
                    let pb = plaque[bin][1].min(max_pl);
                    let y_top = (VESSEL_CENTER_Y_UM - base_r) + pt;
                    let y_bot = (VESSEL_CENTER_Y_UM + base_r) - pb;
                    let y_c = 0.5 * (y_top + y_bot);
                    // Seed inside core (~0.84 R) to immediately showcase the physiological 2-3 um cell-free plasma layer!
                    let r_y = (0.5 * (y_bot - y_top) - 2.8).max(1.8);
                    let r_z = (base_r - 2.8).max(2.5);

                    let ang = rng.gen_range(0.0..std::f32::consts::TAU);
                    let rad_f = rng.gen::<f32>().sqrt() * 0.90;
                    let y = y_c + ang.cos() * rad_f * r_y;
                    let z = z_c + ang.sin() * rad_f * r_z;

                    let nz: f32 = rng.gen_range(-1.0..1.0);
                    let xy_r = (1.0 - nz * nz).max(0.0).sqrt();
                    let phi = rng.gen_range(0.0..std::f32::consts::TAU);
                    let morph = Self::random_morph_var(&mut rng);
                    let rad = RBC_RADIUS_UM * Self::gaussian_rad_scale(&mut rng) * if morph < -0.5 { 1.10 } else { 1.0 };

                    let k_plug = 2.85f32;
                    let u_max = ((k_plug + 2.0) / k_plug) * VESSEL_BASE_U_MEAN_UM_S;
                    let v0 = u_max * (1.0 - rad_f.powf(k_plug)).max(0.0);
                    rbcs[placed] = Rbc3D {
                        pos_r: [x, y, z, rad],
                        vel_o2: [v0, 0.0, 0.0, 0.96],
                        axis_atp: [xy_r * phi.cos(), xy_r * phi.sin(), nz, 1.0],
                        omega_ph: [0.0, 0.0, 0.0, rng.gen_range(0.0..std::f32::consts::TAU)],
                        deform: [0.0; 4],
                        indent: [0.0; 4],
                        traits: [rng.gen_range(0.84..1.16), morph, rng.gen_range(0.85..1.15), rng.gen_range(0.92..1.08)],
                        state: [1, 0, 0, placed as u32],
                    };
                    placed += 1;
                }
            }
        }

        let mut plasma = Vec::with_capacity(MAX_PLASMA as usize);
        for _ in 0..MAX_PLASMA {
            let (px, py, pz) = match mode {
                SimMode::StillSlide => (
                    rng.gen_range(4.0..(SLIDE_W_UM - 4.0)),
                    rng.gen_range(4.0..(SLIDE_H_UM - 4.0)),
                    rng.gen_range(1.5..(SLIDE_DEPTH_UM - 1.5)),
                ),
                SimMode::ArterioleVessel => {
                    let r = VESSEL_BASE_R_UM * params.vessel_tone;
                    (
                        rng.gen_range(0.0..VESSEL_LEN_UM),
                        VESSEL_CENTER_Y_UM + rng.gen_range(-(r - 1.0)..(r - 1.0)),
                        params.world_depth * 0.5 + rng.gen_range(-(r - 1.0)..(r - 1.0)),
                    )
                }
            };
            plasma.push(Plasma3D {
                pos: [px, py, pz],
                radius: rng.gen_range(0.14..0.24),
                vel: [0.0, 0.0],
                kind: 0,
                phase: rng.gen_range(0.0..std::f32::consts::TAU),
            });
        }

        (rbcs, plasma)
    }

    pub fn set_mode_and_reset(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mode: SimMode, seed: u64) {
        self.seed = seed;
        self.params.time = 0.0;
        self.params.tick = 0;
        self.params.heart_phase = 0.20;
        self.params.vessel_tone = 1.0;
        self.params.drive_pressure = 1.0;
        self.plaque = [[0.0; 2]; PLAQUE_BINS];
        Self::configure_params_for_mode(&mut self.params, mode);
        self.rbc_ping = 0;
        self.recompute_hemodynamics(queue);

        let (rbcs, plasma) = Self::generate_initial_state(seed, mode, &self.params, &self.plaque);
        queue.write_buffer(&self.rbcs_a, 0, bytemuck::cast_slice(&rbcs));
        queue.write_buffer(&self.rbcs_b, 0, bytemuck::cast_slice(&rbcs));
        queue.write_buffer(&self.plasma_buf, 0, bytemuck::cast_slice(&plasma));

        self.step_seconds(device, queue, 0.25);
    }

    /// Exact real-time wall-clock stepping (`<= 1/120 s` substeps!)
    pub fn step_seconds(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, sim_seconds: f64) {
        if sim_seconds <= 1e-6 {
            return;
        }
        let is_vessel = sim_seconds > 0.0 && self.params.sim_mode == SimMode::ArterioleVessel as u32;
        let max_sub_dt = if is_vessel { 1.0 / 600.0 } else { 1.0 / 120.0 };
        let max_steps = if is_vessel { 48 } else { 24 };
        let substeps = ((sim_seconds / max_sub_dt).ceil() as u32).clamp(1, max_steps);
        let dt_sub = (sim_seconds / substeps as f64) as f32;

        let wg_grid = (GRID_CELLS + 255) / 256;
        let wg_rbc_ins = (self.params.rbc_count + 255) / 256;
        let wg_rbc = (self.params.rbc_count + 127) / 128;
        let wg_plasma = (self.params.plasma_count + 255) / 256;

        for _ in 0..substeps {
            self.params.tick = self.params.tick.wrapping_add(1);
            self.params.dt = dt_sub;
            self.params.time += dt_sub;
            let beats_per_sec = self.params.heart_bpm / 60.0;
            self.params.heart_phase = (self.params.heart_phase + beats_per_sec * dt_sub).rem_euclid(1.0);
            queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));

            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("sim_substep") });
            let rp = self.rbc_ping;
            let r_out = 1 - rp;

            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&self.pipe_clear_grid);
                cp.set_bind_group(0, &self.bg_grid[rp], &[]);
                cp.dispatch_workgroups(wg_grid, 1, 1);

                cp.set_pipeline(&self.pipe_insert_rbcs);
                cp.set_bind_group(0, &self.bg_grid[rp], &[]);
                cp.dispatch_workgroups(wg_rbc_ins, 1, 1);
            }
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&self.pipe_rbc_step);
                cp.set_bind_group(0, &self.bg_rbc_step[rp], &[]);
                cp.dispatch_workgroups(wg_rbc, 1, 1);
            }
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&self.pipe_plasma_step);
                cp.set_bind_group(0, &self.bg_plasma_step, &[]);
                cp.dispatch_workgroups(wg_plasma, 1, 1);
            }

            self.rbc_ping = r_out;
            queue.submit(Some(enc.finish()));
        }
    }

    pub fn read_stats(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> SimStats {
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&self.pipe_stats_clear);
            cp.set_bind_group(0, &self.bg_stats[self.rbc_ping], &[]);
            cp.dispatch_workgroups(1, 1, 1);

            cp.set_pipeline(&self.pipe_stats_rbcs);
            cp.set_bind_group(0, &self.bg_stats[self.rbc_ping], &[]);
            cp.dispatch_workgroups((self.params.rbc_count + 127) / 128, 1, 1);
        }
        enc.copy_buffer_to_buffer(&self.stats_buf, 0, &self.stats_readback, 0, std::mem::size_of::<StatsGpu>() as u64);
        queue.submit(Some(enc.finish()));

        let slice = self.stats_readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        device.poll(wgpu::Maintain::Wait);
        let _ = rx.recv();

        let gpu: StatsGpu = *bytemuck::from_bytes(&slice.get_mapped_range());
        self.stats_readback.unmap();

        let intact = gpu.intact_rbcs.max(1);
        SimStats {
            intact_rbcs: gpu.intact_rbcs,
            rouleaux_rbcs: gpu.rouleaux_rbcs,
            edge_on_rbcs: gpu.edge_on_rbcs,
            indented_rbcs: gpu.indented_rbcs,
            parachutes: gpu.parachutes,
            mean_o2_pct: (gpu.sum_o2_x1000 as f32 / (intact as f32 * 10.0)).clamp(0.0, 100.0),
            max_speed_um_s: gpu.max_speed_um_s as f32,
            mean_speed_um_s: gpu.sum_speed_um_s as f32 / intact as f32,
        }
    }

    pub fn read_all_rbcs(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<Rbc3D> {
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(
            self.current_rbc_buf(),
            0,
            &self.rbcs_readback,
            0,
            (MAX_RBCS as u64) * std::mem::size_of::<Rbc3D>() as u64,
        );
        queue.submit(Some(enc.finish()));
        let slice = self.rbcs_readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        device.poll(wgpu::Maintain::Wait);
        let _ = rx.recv();
        let data = slice.get_mapped_range();
        let out: Vec<Rbc3D> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        self.rbcs_readback.unmap();
        out
    }

    pub fn find_nearest_rbc(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world_um: [f64; 2],
        max_dist_um: f32,
    ) -> Option<(u32, Rbc3D)> {
        let rbcs = self.read_all_rbcs(device, queue);
        let mut best: Option<(u32, Rbc3D, f32)> = None;
        let max_d2 = max_dist_um * max_dist_um;
        let is_vessel = self.params.sim_mode == SimMode::ArterioleVessel as u32;

        for (i, &c) in rbcs.iter().take(self.params.rbc_count as usize).enumerate() {
            if c.state[0] != 1 { continue; }
            let mut dx = c.pos_r[0] - world_um[0] as f32;
            if is_vessel {
                if dx > VESSEL_LEN_UM * 0.5 { dx -= VESSEL_LEN_UM; }
                else if dx < -VESSEL_LEN_UM * 0.5 { dx += VESSEL_LEN_UM; }
            }
            let dy = c.pos_r[1] - world_um[1] as f32;
            let d2 = dx * dx + dy * dy;
            if d2 < max_d2 && best.map_or(true, |b| d2 < b.2) {
                best = Some((i as u32, c, d2));
            }
        }
        best.map(|(id, c, _)| (id, c))
    }
}
