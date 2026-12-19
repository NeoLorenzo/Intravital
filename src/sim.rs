use crate::types::*;
use bytemuck::Zeroable;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use wgpu::util::DeviceExt;

/// Exact Rust-side mirror of vascular.wgsl segments for cleanly seeding RBCs & platelets inside the vascular lumen!
const VASC_SEGS: &[([f32; 2], [f32; 2], f32, f32)] = &[
    // (a, b, radius_um, initial_o2_sat)
    // Left Heart (oxygenated scarlet)
    ([648.0, 290.0], [654.0, 345.0], 25.0, 0.96),
    ([654.0, 345.0], [662.0, 405.0], 31.0, 0.96),
    ([662.0, 405.0], [722.0, 355.0], 21.0, 0.96),
    // Right Heart (deoxygenated venous burgundy)
    ([552.0, 470.0], [546.0, 415.0], 25.0, 0.62),
    ([546.0, 415.0], [538.0, 355.0], 30.0, 0.62),
    ([538.0, 355.0], [478.0, 405.0], 21.0, 0.62),
    // Aorta & Systemic Arterioles (scarlet)
    ([722.0, 355.0], [838.0, 290.0], 20.0, 0.96),
    ([838.0, 290.0], [940.0, 155.0], 13.5, 0.95),
    ([838.0, 290.0], [968.0, 292.0], 12.5, 0.95),
    ([838.0, 290.0], [942.0, 430.0], 13.5, 0.95),
    // Systemic Tissue Capillaries (O2 transition 0.92 -> 0.62)
    ([940.0, 155.0], [1068.0, 200.0], 10.5, 0.90),
    ([1068.0, 200.0], [1092.0, 355.0], 9.5, 0.80),
    ([1092.0, 355.0], [1055.0, 520.0], 10.0, 0.70),
    ([1055.0, 520.0], [945.0, 608.0], 12.0, 0.64),
    ([968.0, 292.0], [1032.0, 375.0], 9.0, 0.84),
    ([1032.0, 375.0], [1002.0, 505.0], 9.0, 0.72),
    ([1002.0, 505.0], [915.0, 605.0], 11.5, 0.64),
    ([942.0, 430.0], [948.0, 530.0], 9.5, 0.78),
    ([948.0, 530.0], [870.0, 615.0], 12.5, 0.66),
    // Systemic Vena Cava (venous burgundy)
    ([945.0, 608.0], [870.0, 615.0], 16.5, 0.63),
    ([870.0, 615.0], [710.0, 632.0], 21.0, 0.62),
    ([710.0, 632.0], [582.0, 582.0], 22.0, 0.62),
    ([582.0, 582.0], [552.0, 470.0], 22.0, 0.62),
    // Pulmonary Artery & Arterioles (venous burgundy going to lungs)
    ([478.0, 405.0], [362.0, 470.0], 20.0, 0.62),
    ([362.0, 470.0], [260.0, 605.0], 13.5, 0.63),
    ([362.0, 470.0], [232.0, 468.0], 12.5, 0.63),
    ([362.0, 470.0], [258.0, 330.0], 13.5, 0.63),
    // Lung Alveolar Capillaries (O2 reload 0.64 -> 0.96!)
    ([260.0, 605.0], [132.0, 560.0], 10.5, 0.68),
    ([132.0, 560.0], [108.0, 405.0], 9.5, 0.80),
    ([108.0, 405.0], [145.0, 240.0], 10.0, 0.90),
    ([145.0, 240.0], [255.0, 152.0], 12.0, 0.95),
    ([232.0, 468.0], [168.0, 385.0], 9.0, 0.76),
    ([168.0, 385.0], [198.0, 255.0], 9.0, 0.88),
    ([198.0, 255.0], [285.0, 155.0], 11.5, 0.95),
    ([258.0, 330.0], [252.0, 230.0], 9.5, 0.84),
    ([252.0, 230.0], [330.0, 145.0], 12.5, 0.94),
    // Pulmonary Vein (fresh arterial scarlet back to Left Heart!)
    ([255.0, 152.0], [330.0, 145.0], 16.5, 0.96),
    ([330.0, 145.0], [490.0, 128.0], 21.0, 0.96),
    ([490.0, 128.0], [618.0, 178.0], 22.0, 0.96),
    ([618.0, 178.0], [648.0, 290.0], 22.0, 0.96),
];

pub struct Simulation {
    pub params: SimParams,
    params_buf: wgpu::Buffer,

    rbcs_a: wgpu::Buffer,
    rbcs_b: wgpu::Buffer,
    pub rbc_ping: usize,

    plasma_buf: wgpu::Buffer,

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
    bg_plasma_step: [wgpu::BindGroup; 2],
    bg_stats: [wgpu::BindGroup; 2],

    pub seed: u64,
}

impl Simulation {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, seed: u64, mode: SimMode) -> Self {
        let mut params = SimParams::default();
        Self::configure_params_for_mode(&mut params, mode);

        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sim_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let (rbcs_init, plasma_init) = Self::generate_initial_state(seed, &params);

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
        let vasc = include_str!("shaders/vascular.wgsl");
        let load = |label: &str, body: &str, with_vasc: bool| {
            let src = if with_vasc {
                format!("{common}\n{vasc}\n{body}")
            } else {
                format!("{common}\n{body}")
            };
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };

        let sh_grid = load("grid", include_str!("shaders/grid.wgsl"), false);
        let sh_rbc = load("rbc_step", include_str!("shaders/rbc_step.wgsl"), true);
        let sh_pls = load("plasma_step", include_str!("shaders/plasma_step.wgsl"), true);
        let sh_stats = load("stats", include_str!("shaders/stats.wgsl"), false);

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
            entries: &[u_e(0), ro_e(1), rw_e(2), ro_e(3), ro_e(4)],
        });
        let bgl_pls = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_pls"),
            entries: &[u_e(0), rw_e(1), ro_e(2), ro_e(3), ro_e(4)],
        });
        let bgl_stats = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_stats"),
            entries: &[u_e(0), ro_e(1), rw_e(2)],
        });

        let mk_pipe = |label: &str, bgl: &wgpu::BindGroupLayout, module: &wgpu::ShaderModule, entry: &str| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[bgl],
                push_constant_ranges: &[],
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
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

        let mk_grid_bg = |rbuf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_grid"),
                layout: &bgl_grid,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: rbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: g_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: g_items_buf.as_entire_binding() },
                ],
            })
        };
        let bg_grid = [mk_grid_bg(&rbcs_a), mk_grid_bg(&rbcs_b)];

        let mk_rbc_bg = |rin: &wgpu::Buffer, rout: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_rbc_step"),
                layout: &bgl_rbc,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: rin.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: rout.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: g_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: g_items_buf.as_entire_binding() },
                ],
            })
        };
        let bg_rbc_step = [mk_rbc_bg(&rbcs_a, &rbcs_b), mk_rbc_bg(&rbcs_b, &rbcs_a)];

        let mk_pls_bg = |rbuf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_pls_step"),
                layout: &bgl_pls,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: plasma_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: rbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: g_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: g_items_buf.as_entire_binding() },
                ],
            })
        };
        let bg_plasma_step = [mk_pls_bg(&rbcs_a), mk_pls_bg(&rbcs_b)];

        let mk_stats_bg = |rbuf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_stats"),
                layout: &bgl_stats,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: rbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: stats_buf.as_entire_binding() },
                ],
            })
        };
        let bg_stats = [mk_stats_bg(&rbcs_a), mk_stats_bg(&rbcs_b)];

        let mut sim = Self {
            params,
            params_buf,
            rbcs_a,
            rbcs_b,
            rbc_ping: 0,
            plasma_buf,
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

        sim.step_batch(device, queue, 35);
        sim
    }

    fn configure_params_for_mode(params: &mut SimParams, mode: SimMode) {
        params.sim_mode = mode as u32;
        params.selected_rbc = INVALID_ID;
        match mode {
            SimMode::StillSlide => {
                params.world_w = SLIDE_W_UM;
                params.world_h = SLIDE_H_UM;
                params.world_depth = SLIDE_DEPTH_UM;
                params.rbc_count = MAX_RBCS; // 10,000 unique RBCs on the still glass slide!
                params.plasma_count = MAX_PLASMA;
            }
            SimMode::Circulatory => {
                params.world_w = CIRC_W_UM;
                params.world_h = CIRC_H_UM;
                params.world_depth = CIRC_DEPTH_UM;
                params.rbc_count = 8_600; // Rich physiological hematocrit filling heart, arteries, capillaries & veins!
                params.plasma_count = 4_096;
            }
        }
    }

    pub fn rbcs_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        (&self.rbcs_a, &self.rbcs_b)
    }

    pub fn plasma_buffer(&self) -> &wgpu::Buffer {
        &self.plasma_buf
    }

    fn random_morph_var(rng: &mut StdRng) -> f32 {
        let r: f32 = rng.gen();
        if r < 0.012 {
            -0.8 // ~1.2% immature polychromatic reticulocytes
        } else if r < 0.05 {
            rng.gen_range(0.35..0.85) // subtle natural oval/cupped variation
        } else {
            rng.gen_range(0.0..0.22) // healthy biconcave discocyte
        }
    }

    fn generate_initial_state(seed: u64, params: &SimParams) -> (Vec<Rbc3D>, Vec<Plasma3D>) {
        let mut rng = StdRng::seed_from_u64(seed);
        let sw = params.world_w;
        let sh = params.world_h;
        let sd = params.world_depth;
        let count = (params.rbc_count as usize).min(MAX_RBCS as usize);

        let mut rbcs = vec![Rbc3D::zeroed(); MAX_RBCS as usize];
        let mut plasma = Vec::with_capacity(MAX_PLASMA as usize);

        if params.sim_mode == SimMode::StillSlide as u32 {
            // MODE 0: PURE STILL HEALTHY HUMAN BLOOD SLIDE!
            // Mostly free discs with subtle natural ~6% short 3-4 cell Rouleaux nuclei (no mega-snakes!)
            let mut placed = 0usize;
            let roul_budget = (count as f32 * 0.06) as usize;
            while placed + 5 < roul_budget {
                let chain_len = rng.gen_range(3..=5);
                let mut cx = rng.gen_range(24.0..(sw - 24.0));
                let mut cy = rng.gen_range(24.0..(sh - 24.0));
                let cz = rng.gen_range(4.8..(sd - 4.8));
                let mut ang = rng.gen_range(0.0..std::f32::consts::TAU);
                let tilt_z = rng.gen_range(-0.22..0.22);

                for _k in 0..chain_len {
                    if placed >= roul_budget { break; }
                    let mut nx = ang.cos();
                    let mut ny = ang.sin();
                    let mut nz = tilt_z;
                    let nl = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-4);
                    nx /= nl; ny /= nl; nz /= nl;

                    let rad = RBC_RADIUS_UM * rng.gen_range(0.91..1.09);
                    rbcs[placed] = Rbc3D {
                        pos_r: [cx.clamp(6.0, sw - 6.0), cy.clamp(6.0, sh - 6.0), cz, rad],
                        vel_o2: [0.0, 0.0, 0.0, 0.96],
                        axis_atp: [nx, ny, nz, 1.0],
                        omega_ph: [0.0, 0.0, 0.0, rng.gen_range(0.0..std::f32::consts::TAU)],
                        deform: [0.0; 4],
                        indent: [0.0; 4],
                        traits: [
                            rng.gen_range(0.84..1.16),
                            Self::random_morph_var(&mut rng),
                            rng.gen_range(0.85..1.15),
                            rng.gen_range(0.90..1.12),
                        ],
                        state: [1, 1, 0, placed as u32],
                    };
                    placed += 1;
                    cx += nx * 2.45;
                    cy += ny * 2.45;
                    ang += rng.gen_range(-0.12..0.12);
                }
            }

            while placed < count {
                let x = rng.gen_range(8.0..(sw - 8.0));
                let y = rng.gen_range(8.0..(sh - 8.0));
                let z = rng.gen_range(2.4..(sd - 2.4));

                // Realistic wet-mount resting orientation mix: ~62% flat/gently tilted, ~26% oblique, ~12% edge-on!
                let roll: f32 = rng.gen();
                let nz: f32 = if roll < 0.62 {
                    rng.gen_range(0.76..1.0)
                } else if roll < 0.88 {
                    rng.gen_range(0.28..0.76)
                } else {
                    rng.gen_range(0.0..0.28)
                } * if rng.gen_bool(0.5) { 1.0 } else { -1.0 };

                let xy_r = (1.0 - nz * nz).max(0.0).sqrt();
                let phi = rng.gen_range(0.0..std::f32::consts::TAU);
                let morph = Self::random_morph_var(&mut rng);
                let rad = RBC_RADIUS_UM * rng.gen_range(0.90..1.10) * if morph < -0.5 { 1.12 } else { 1.0 };

                rbcs[placed] = Rbc3D {
                    pos_r: [x, y, z, rad],
                    vel_o2: [0.0, 0.0, 0.0, 0.96],
                    axis_atp: [xy_r * phi.cos(), xy_r * phi.sin(), nz, 1.0],
                    omega_ph: [0.0, 0.0, 0.0, rng.gen_range(0.0..std::f32::consts::TAU)],
                    deform: [0.0; 4],
                    indent: [0.0; 4],
                    traits: [
                        rng.gen_range(0.84..1.16),
                        morph,
                        rng.gen_range(0.85..1.15),
                        rng.gen_range(0.90..1.12),
                    ],
                    state: [1, 0, 0, placed as u32],
                };
                placed += 1;
            }

            for i in 0..MAX_PLASMA {
                let is_plt = i < 700;
                plasma.push(Plasma3D {
                    pos: [rng.gen_range(4.0..(sw - 4.0)), rng.gen_range(4.0..(sh - 4.0)), rng.gen_range(1.5..(sd - 1.5))],
                    radius: if is_plt { rng.gen_range(0.65..1.05) } else { rng.gen_range(0.14..0.25) },
                    vel: [0.0, 0.0],
                    kind: if is_plt { 1 } else { 0 },
                    phase: rng.gen_range(0.0..std::f32::consts::TAU),
                });
            }
        } else {
            // MODE 1: DOUBLE-LOOP HUMAN CIRCULATORY SYSTEM — seed RBCs & platelets uniformly by segment area!
            let mut weights: Vec<f32> = Vec::with_capacity(VASC_SEGS.len());
            let mut total_w = 0.0f32;
            for &(a, b, r, _) in VASC_SEGS {
                let len = ((b[0] - a[0]).hypot(b[1] - a[1])).max(1.0);
                let area = len * r * 2.0 + std::f32::consts::PI * r * r * 0.4;
                total_w += area;
                weights.push(total_w);
            }

            let pick_in_vessel = |rng: &mut StdRng| -> ([f32; 3], [f32; 2], f32) {
                let pick = rng.gen_range(0.0..total_w);
                let idx = weights.iter().position(|&w| w >= pick).unwrap_or(VASC_SEGS.len() - 1);
                let (a, b, r, o2_init) = VASC_SEGS[idx];
                let t = rng.gen_range(0.0..1.0);
                let dx = b[0] - a[0];
                let dy = b[1] - a[1];
                let len = dx.hypot(dy).max(1e-4);
                let tx = dx / len;
                let ty = dy / len;
                let nx = -ty;
                let ny = tx;
                let lat = rng.gen_range(-1.0..1.0) * (r - 2.6).max(2.0);
                let x = a[0] + dx * t + nx * lat;
                let y = a[1] + dy * t + ny * lat;
                let z = rng.gen_range(3.0..(sd - 3.0));
                ([x, y, z], [tx, ty], o2_init)
            };

            for cid in 0..count {
                let (pos, dir, o2_init) = pick_in_vessel(&mut rng);
                let nz: f32 = rng.gen_range(-0.92..0.92);
                let xy_r = (1.0 - nz * nz).max(0.0).sqrt();
                let phi = rng.gen_range(0.0..std::f32::consts::TAU);
                let morph = Self::random_morph_var(&mut rng);
                let rad = RBC_RADIUS_UM * rng.gen_range(0.91..1.09);

                rbcs[cid] = Rbc3D {
                    pos_r: [pos[0], pos[1], pos[2], rad],
                    vel_o2: [dir[0] * 35.0, dir[1] * 35.0, 0.0, o2_init],
                    axis_atp: [xy_r * phi.cos(), xy_r * phi.sin(), nz, 1.0],
                    omega_ph: [0.0, 0.0, 0.0, rng.gen_range(0.0..std::f32::consts::TAU)],
                    deform: [0.0; 4],
                    indent: [0.0; 4],
                    traits: [
                        rng.gen_range(0.84..1.16),
                        morph,
                        rng.gen_range(0.85..1.15),
                        rng.gen_range(0.90..1.12),
                    ],
                    state: [1, 0, 0, cid as u32],
                };
            }

            for i in 0..MAX_PLASMA {
                let (pos, dir, _) = pick_in_vessel(&mut rng);
                let is_plt = i < 420;
                plasma.push(Plasma3D {
                    pos,
                    radius: if is_plt { rng.gen_range(0.65..1.05) } else { rng.gen_range(0.14..0.24) },
                    vel: [dir[0] * 30.0, dir[1] * 30.0],
                    kind: if is_plt { 1 } else { 0 },
                    phase: rng.gen_range(0.0..std::f32::consts::TAU),
                });
            }
        }

        (rbcs, plasma)
    }

    pub fn set_mode_and_reset(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mode: SimMode, seed: u64) {
        self.seed = seed;
        self.params.time = 0.0;
        self.params.tick = 0;
        self.params.heart_phase = 0.14; // start right near systolic ejection for immediate visible pulse!
        Self::configure_params_for_mode(&mut self.params, mode);
        self.rbc_ping = 0;

        let (rbcs, plasma) = Self::generate_initial_state(seed, &self.params);
        queue.write_buffer(&self.rbcs_a, 0, bytemuck::cast_slice(&rbcs));
        queue.write_buffer(&self.rbcs_b, 0, bytemuck::cast_slice(&rbcs));
        queue.write_buffer(&self.plasma_buf, 0, bytemuck::cast_slice(&plasma));

        self.step_batch(device, queue, 35);
    }

    pub fn step_batch(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, steps: u32) {
        let wg_grid = (GRID_CELLS + 255) / 256;
        let wg_rbc_ins = (self.params.rbc_count + 255) / 256;
        let wg_rbc = (self.params.rbc_count + 127) / 128;
        let wg_plasma = (self.params.plasma_count + 255) / 256;

        for _ in 0..steps {
            self.params.tick = self.params.tick.wrapping_add(1);
            self.params.time += self.params.dt;
            let beats_per_sec = self.params.heart_bpm / 60.0;
            self.params.heart_phase = (self.params.heart_phase + beats_per_sec * self.params.dt).rem_euclid(1.0);
            queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));

            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sim_step"),
            });

            let rp = self.rbc_ping;
            let r_out = 1 - rp;

            // 1. Spatial hash for all live 3D RBCs
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&self.pipe_clear_grid);
                cp.set_bind_group(0, &self.bg_grid[rp], &[]);
                cp.dispatch_workgroups(wg_grid, 1, 1);

                cp.set_pipeline(&self.pipe_insert_rbcs);
                cp.set_bind_group(0, &self.bg_grid[rp], &[]);
                cp.dispatch_workgroups(wg_rbc_ins, 1, 1);
            }

            // 2. Soft-body RBC 3D contacts, indentation, low-Re lubrication, Rouleaux & cardiac flow
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&self.pipe_rbc_step);
                cp.set_bind_group(0, &self.bg_rbc_step[rp], &[]);
                cp.dispatch_workgroups(wg_rbc, 1, 1);
            }

            // 3. Live 3D platelets & Brownian chylomicrons
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&self.pipe_plasma_step);
                cp.set_bind_group(0, &self.bg_plasma_step[r_out], &[]);
                cp.dispatch_workgroups(wg_plasma, 1, 1);
            }

            queue.submit(Some(enc.finish()));
            self.rbc_ping = r_out;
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
        enc.copy_buffer_to_buffer(
            &self.stats_buf,
            0,
            &self.stats_readback,
            0,
            std::mem::size_of::<StatsGpu>() as u64,
        );
        queue.submit(Some(enc.finish()));

        let slice = self.stats_readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        device.poll(wgpu::Maintain::Wait);
        if rx.recv().ok().and_then(|r| r.ok()).is_some() {
            let data = slice.get_mapped_range();
            let raw: StatsGpu = *bytemuck::from_bytes(&data);
            drop(data);
            self.stats_readback.unmap();
            SimStats::from(raw)
        } else {
            SimStats::default()
        }
    }

    pub fn read_all_rbcs(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<Rbc3D> {
        let src = if self.rbc_ping == 0 { &self.rbcs_a } else { &self.rbcs_b };
        let byte_size = (MAX_RBCS as u64) * std::mem::size_of::<Rbc3D>() as u64;
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(src, 0, &self.rbcs_readback, 0, byte_size);
        queue.submit(Some(enc.finish()));

        let slice = self.rbcs_readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        device.poll(wgpu::Maintain::Wait);
        let mut out = Vec::new();
        if rx.recv().ok().and_then(|r| r.ok()).is_some() {
            let data = slice.get_mapped_range();
            out.extend_from_slice(bytemuck::cast_slice(&data));
            drop(data);
            self.rbcs_readback.unmap();
        }
        out
    }

    pub fn find_nearest_rbc(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world_um: [f64; 2],
        max_dist_um: f64,
    ) -> Option<(u32, Rbc3D)> {
        let rbcs = self.read_all_rbcs(device, queue);
        let mut best: Option<(f64, u32, Rbc3D)> = None;
        for (i, c) in rbcs.iter().enumerate().take(self.params.rbc_count as usize) {
            if c.state[0] != 1 { continue; }
            let dx = c.pos_r[0] as f64 - world_um[0];
            let dy = c.pos_r[1] as f64 - world_um[1];
            let d2 = dx * dx + dy * dy;
            if d2 <= max_dist_um * max_dist_um {
                if best.map_or(true, |(bd2, _, _)| d2 < bd2) {
                    best = Some((d2, i as u32, *c));
                }
            }
        }
        best.map(|(_, id, c)| (id, c))
    }
}
