use crate::types::*;
use bytemuck::Zeroable;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use wgpu::util::DeviceExt;

pub struct Simulation {
    pub params: SimParams,
    params_buf: wgpu::Buffer,

    // 10,000 Unique 3D Deformable Red Blood Cells (double-buffered)
    rbcs_a: wgpu::Buffer,
    rbcs_b: wgpu::Buffer,
    pub rbc_ping: usize,

    // 8,192 Live 3D Platelets & Brownian Chylomicrons
    plasma_buf: wgpu::Buffer,

    // 160x100 Spatial Hash & 2-Way Wake Buffers
    _g_counts_buf: wgpu::Buffer,
    _g_items_buf: wgpu::Buffer,
    _wake_x_buf: wgpu::Buffer,
    _wake_y_buf: wgpu::Buffer,

    // 160x100 Incompressible Plasma Navier-Stokes Fluid
    fluid_a: wgpu::Buffer,
    fluid_b: wgpu::Buffer,
    pressure_a: wgpu::Buffer,
    pressure_b: wgpu::Buffer,
    fluid_ping: usize,

    // Scale 3: 1:1 330 mg/mL Nanoscale Interior Box (12,000 Hb + 1,600 ATP)
    nano_buf: wgpu::Buffer,
    _n_counts_buf: wgpu::Buffer,
    _n_items_buf: wgpu::Buffer,

    // Telemetry & Picking Readback
    stats_buf: wgpu::Buffer,
    stats_readback: wgpu::Buffer,
    rbcs_readback: wgpu::Buffer,

    // Compute Pipelines
    pipe_clear_grid: wgpu::ComputePipeline,
    pipe_insert_rbcs: wgpu::ComputePipeline,
    pipe_fluid_advect: wgpu::ComputePipeline,
    pipe_fluid_jacobi: wgpu::ComputePipeline,
    pipe_fluid_project: wgpu::ComputePipeline,
    pipe_rbc_step: wgpu::ComputePipeline,
    pipe_plasma_step: wgpu::ComputePipeline,
    pipe_clear_nano: wgpu::ComputePipeline,
    pipe_insert_nano: wgpu::ComputePipeline,
    pipe_step_nano: wgpu::ComputePipeline,
    pipe_stats_clear: wgpu::ComputePipeline,
    pipe_stats_rbcs: wgpu::ComputePipeline,
    pipe_stats_nano: wgpu::ComputePipeline,

    // Bind Groups
    bg_grid: [wgpu::BindGroup; 2],
    bg_fluid: [wgpu::BindGroup; 2],
    bg_fluid_jacobi: [wgpu::BindGroup; 2],
    bg_fluid_jacobi_alt: [wgpu::BindGroup; 2],
    bg_fluid_proj: [wgpu::BindGroup; 2],
    bg_rbc_step: [wgpu::BindGroup; 4],    // [rbc_ping * 2 + fluid_ping]
    bg_plasma_step: [wgpu::BindGroup; 4], // [rbc_out * 2 + fluid_ping]
    bg_nano: wgpu::BindGroup,
    bg_stats: [wgpu::BindGroup; 2],       // [rbc_ping]

    pub seed: u64,
}

impl Simulation {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, seed: u64) -> Self {
        let params = SimParams::default();
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sim_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let (rbcs_init, plasma_init, nano_init) = Self::generate_initial_state(seed, &params);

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
        let nano_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nano_mols"),
            contents: bytemuck::cast_slice(&nano_init),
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
        let wake_x_buf = zero_buf("wake_x", (GRID_CELLS as u64) * 4, wgpu::BufferUsages::empty());
        let wake_y_buf = zero_buf("wake_y", (GRID_CELLS as u64) * 4, wgpu::BufferUsages::empty());

        let fluid_a = zero_buf("fluid_a", (FLUID_CELLS as u64) * 16, wgpu::BufferUsages::empty());
        let fluid_b = zero_buf("fluid_b", (FLUID_CELLS as u64) * 16, wgpu::BufferUsages::empty());
        let pressure_a = zero_buf("pressure_a", (FLUID_CELLS as u64) * 4, wgpu::BufferUsages::empty());
        let pressure_b = zero_buf("pressure_b", (FLUID_CELLS as u64) * 4, wgpu::BufferUsages::empty());

        let n_counts_buf = zero_buf("n_counts", (NGRID_CELLS as u64) * 4, wgpu::BufferUsages::empty());
        let n_items_buf = zero_buf("n_items", (NGRID_CELLS as u64) * (NBUCKET_CAP as u64) * 4, wgpu::BufferUsages::empty());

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
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(format!("{common}\n{body}").into()),
            })
        };

        let sh_grid = load("grid", include_str!("shaders/grid.wgsl"));
        let sh_fluid = load("fluid_step", include_str!("shaders/fluid_step.wgsl"));
        let sh_rbc = load("rbc_step", include_str!("shaders/rbc_step.wgsl"));
        let sh_pls = load("plasma_step", include_str!("shaders/plasma_step.wgsl"));
        let sh_nano = load("nano_step", include_str!("shaders/nano_step.wgsl"));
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
            entries: &[u_e(0), ro_e(1), rw_e(2), rw_e(3), rw_e(4), rw_e(5)],
        });
        let bgl_fluid = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_fluid"),
            entries: &[u_e(0), ro_e(1), rw_e(2), ro_e(3), rw_e(4), ro_e(5), ro_e(6), ro_e(7)],
        });
        let bgl_rbc = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_rbc"),
            entries: &[u_e(0), ro_e(1), rw_e(2), ro_e(3), ro_e(4), ro_e(5)],
        });
        let bgl_pls = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_pls"),
            entries: &[u_e(0), rw_e(1), ro_e(2), ro_e(3), ro_e(4), ro_e(5)],
        });
        let bgl_nano = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_nano"),
            entries: &[u_e(0), rw_e(1), rw_e(2), rw_e(3)],
        });
        let bgl_stats = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_stats"),
            entries: &[u_e(0), ro_e(1), ro_e(2), rw_e(3)],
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
        let pipe_fluid_advect = mk_pipe("fluid_advect", &bgl_fluid, &sh_fluid, "fluid_advect");
        let pipe_fluid_jacobi = mk_pipe("fluid_jacobi", &bgl_fluid, &sh_fluid, "fluid_jacobi");
        let pipe_fluid_project = mk_pipe("fluid_project", &bgl_fluid, &sh_fluid, "fluid_project");
        let pipe_rbc_step = mk_pipe("rbc_step", &bgl_rbc, &sh_rbc, "main");
        let pipe_plasma_step = mk_pipe("plasma_step", &bgl_pls, &sh_pls, "main");
        let pipe_clear_nano = mk_pipe("clear_nano", &bgl_nano, &sh_nano, "clear_nano");
        let pipe_insert_nano = mk_pipe("insert_nano", &bgl_nano, &sh_nano, "insert_nano");
        let pipe_step_nano = mk_pipe("step_nano", &bgl_nano, &sh_nano, "step_nano");
        let pipe_stats_clear = mk_pipe("stats_clear", &bgl_stats, &sh_stats, "stats_clear");
        let pipe_stats_rbcs = mk_pipe("stats_rbcs", &bgl_stats, &sh_stats, "stats_rbcs");
        let pipe_stats_nano = mk_pipe("stats_nano", &bgl_stats, &sh_stats, "stats_nano");

        let mk_grid_bg = |rbuf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_grid"),
                layout: &bgl_grid,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: rbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: g_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: g_items_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: wake_x_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: wake_y_buf.as_entire_binding() },
                ],
            })
        };
        let bg_grid = [mk_grid_bg(&rbcs_a), mk_grid_bg(&rbcs_b)];

        let mk_fl_bg = |fi: &wgpu::Buffer, fo: &wgpu::Buffer, pi: &wgpu::Buffer, po: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_fluid"),
                layout: &bgl_fluid,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: fi.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: fo.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: pi.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: po.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: g_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: wake_x_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: wake_y_buf.as_entire_binding() },
                ],
            })
        };
        let bg_fluid = [
            mk_fl_bg(&fluid_a, &fluid_b, &pressure_a, &pressure_b),
            mk_fl_bg(&fluid_b, &fluid_a, &pressure_a, &pressure_b),
        ];
        let bg_fluid_jacobi = [
            mk_fl_bg(&fluid_b, &fluid_a, &pressure_b, &pressure_a),
            mk_fl_bg(&fluid_b, &fluid_a, &pressure_a, &pressure_b),
        ];
        let bg_fluid_jacobi_alt = [
            mk_fl_bg(&fluid_a, &fluid_b, &pressure_b, &pressure_a),
            mk_fl_bg(&fluid_a, &fluid_b, &pressure_a, &pressure_b),
        ];
        let bg_fluid_proj = [
            mk_fl_bg(&fluid_b, &fluid_a, &pressure_a, &pressure_b),
            mk_fl_bg(&fluid_a, &fluid_b, &pressure_a, &pressure_b),
        ];

        let mk_rbc_bg = |rin: &wgpu::Buffer, rout: &wgpu::Buffer, fbuf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_rbc_step"),
                layout: &bgl_rbc,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: rin.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: rout.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: g_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: g_items_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: fbuf.as_entire_binding() },
                ],
            })
        };
        let bg_rbc_step = [
            mk_rbc_bg(&rbcs_a, &rbcs_b, &fluid_a),
            mk_rbc_bg(&rbcs_a, &rbcs_b, &fluid_b),
            mk_rbc_bg(&rbcs_b, &rbcs_a, &fluid_a),
            mk_rbc_bg(&rbcs_b, &rbcs_a, &fluid_b),
        ];

        let mk_pls_bg = |rbuf: &wgpu::Buffer, fbuf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_pls_step"),
                layout: &bgl_pls,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: plasma_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: rbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: g_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: g_items_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: fbuf.as_entire_binding() },
                ],
            })
        };
        let bg_plasma_step = [
            mk_pls_bg(&rbcs_a, &fluid_a),
            mk_pls_bg(&rbcs_a, &fluid_b),
            mk_pls_bg(&rbcs_b, &fluid_a),
            mk_pls_bg(&rbcs_b, &fluid_b),
        ];

        let bg_nano = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_nano"),
            layout: &bgl_nano,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: nano_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: n_counts_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: n_items_buf.as_entire_binding() },
            ],
        });

        let mk_stats_bg = |rbuf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_stats"),
                layout: &bgl_stats,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: rbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: nano_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: stats_buf.as_entire_binding() },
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
            _wake_x_buf: wake_x_buf,
            _wake_y_buf: wake_y_buf,
            fluid_a,
            fluid_b,
            pressure_a,
            pressure_b,
            fluid_ping: 0,
            nano_buf,
            _n_counts_buf: n_counts_buf,
            _n_items_buf: n_items_buf,
            stats_buf,
            stats_readback,
            rbcs_readback,
            pipe_clear_grid,
            pipe_insert_rbcs,
            pipe_fluid_advect,
            pipe_fluid_jacobi,
            pipe_fluid_project,
            pipe_rbc_step,
            pipe_plasma_step,
            pipe_clear_nano,
            pipe_insert_nano,
            pipe_step_nano,
            pipe_stats_clear,
            pipe_stats_rbcs,
            pipe_stats_nano,
            bg_grid,
            bg_fluid,
            bg_fluid_jacobi,
            bg_fluid_jacobi_alt,
            bg_fluid_proj,
            bg_rbc_step,
            bg_plasma_step,
            bg_nano,
            bg_stats,
            seed,
        };

        // Brief relaxation so initial contacts, wakes & orientations are physically settled
        sim.step_batch(device, queue, 30);
        sim
    }

    pub fn rbcs_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        (&self.rbcs_a, &self.rbcs_b)
    }

    pub fn plasma_buffer(&self) -> &wgpu::Buffer {
        &self.plasma_buf
    }

    pub fn nano_buffer(&self) -> &wgpu::Buffer {
        &self.nano_buf
    }

    fn generate_initial_state(seed: u64, params: &SimParams) -> (Vec<Rbc3D>, Vec<Plasma3D>, Vec<NanoMol>) {
        let mut rng = StdRng::seed_from_u64(seed);
        let sw = params.slide_w;
        let sh = params.slide_h;
        let sd = params.slide_depth;
        let count = (params.rbc_count as usize).min(MAX_RBCS as usize);

        let mut rbcs = vec![Rbc3D::zeroed(); MAX_RBCS as usize];
        let mut placed = 0usize;

        // 1. Seed ~22% of RBCs into organic pre-nucleated 3D coin-stack Rouleaux chains (4-9 cells each)
        // so the wet-mount slide immediately exhibits realistic sinuous Rouleaux alongside free tumbling RBCs!
        let roul_budget = (count as f32 * 0.22) as usize;
        while placed + 9 < roul_budget {
            let chain_len = rng.gen_range(4..=9);
            let mut cx = rng.gen_range(26.0..(sw - 26.0));
            let mut cy = rng.gen_range(26.0..(sh - 26.0));
            let cz = rng.gen_range(5.2..(sd - 5.2));
            let mut ang = rng.gen_range(0.0..std::f32::consts::TAU);
            let tilt_z = rng.gen_range(-0.22..0.22);

            for _k in 0..chain_len {
                if placed >= roul_budget { break; }
                let mut nx = ang.cos();
                let mut ny = ang.sin();
                let mut nz = tilt_z;
                let nl = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-4);
                nx /= nl; ny /= nl; nz /= nl;

                let rad = RBC_RADIUS_UM * rng.gen_range(0.93..1.07);
                rbcs[placed] = Rbc3D {
                    pos_r: [cx.clamp(6.0, sw - 6.0), cy.clamp(6.0, sh - 6.0), cz, rad],
                    vel_int: [rng.gen_range(-2.0..2.0), rng.gen_range(-2.0..2.0), 0.0, 1.0],
                    axis_sw: [nx, ny, nz, 0.0],
                    omega_ph: [0.0, 0.0, 0.0, rng.gen_range(0.0..std::f32::consts::TAU)],
                    deform: [0.0; 4],
                    physio: [params.slide_oxygen, params.atp_supply.clamp(0.2, 1.0), 0.0, 0.0],
                    traits: [
                        rng.gen_range(0.84..1.16),
                        rng.gen_range(0.78..1.00),
                        rng.gen_range(0.85..1.15),
                        rng.gen_range(0.90..1.12),
                    ],
                    state: [1, 1, 0, 1000],
                };
                placed += 1;
                cx += nx * 2.45;
                cy += ny * 2.45;
                ang += rng.gen_range(-0.14..0.14); // gently curving sinuous poker-chip stack!
            }
        }

        // 2. Fill remaining ~78% across the 800x500x16 um wet-mount chamber with organic density variation
        // and realistic 3D orientations (flat discs, tilted ovals, and edge-on dumbbells)!
        while placed < count {
            // Subtle organic spatial clustering (sinusoidal wet-mount rivers & plasma pockets)
            let x = rng.gen_range(8.0..(sw - 8.0));
            let y = rng.gen_range(8.0..(sh - 8.0));
            let wave = 0.5 + 0.30 * (x * 0.015 + (y * 0.012).sin()).sin() * (y * 0.017).cos();
            if rng.gen::<f32>() > wave + 0.25 {
                continue;
            }
            let z = rng.gen_range(2.6..(sd - 2.6));

            // Realistic wet-mount 3D orientation mix: ~55% mostly flat, ~30% tilted, ~15% edge-on!
            let roll: f32 = rng.gen();
            let nz: f32 = if roll < 0.55 {
                rng.gen_range(0.76..1.0)
            } else if roll < 0.85 {
                rng.gen_range(0.28..0.76)
            } else {
                rng.gen_range(0.0..0.28)
            } * if rng.gen_bool(0.5) { 1.0 } else { -1.0 };

            let xy_r = (1.0 - nz * nz).max(0.0).sqrt();
            let phi = rng.gen_range(0.0..std::f32::consts::TAU);
            let nx = xy_r * phi.cos();
            let ny = xy_r * phi.sin();
            let rad = RBC_RADIUS_UM * rng.gen_range(0.92..1.08);

            rbcs[placed] = Rbc3D {
                pos_r: [x, y, z, rad],
                vel_int: [rng.gen_range(-4.0..4.0), rng.gen_range(-4.0..4.0), rng.gen_range(-0.6..0.6), 1.0],
                axis_sw: [nx, ny, nz, 0.0],
                omega_ph: [
                    rng.gen_range(-0.4..0.4),
                    rng.gen_range(-0.4..0.4),
                    rng.gen_range(-0.4..0.4),
                    rng.gen_range(0.0..std::f32::consts::TAU),
                ],
                deform: [0.0; 4],
                physio: [params.slide_oxygen, params.atp_supply.clamp(0.2, 1.0), 0.0, 0.0],
                traits: [
                    rng.gen_range(0.84..1.16),
                    rng.gen_range(0.78..1.00),
                    rng.gen_range(0.85..1.15),
                    rng.gen_range(0.90..1.12),
                ],
                state: [1, 0, 0, 1000],
            };
            placed += 1;
        }

        // 3. Seed 8,192 live 3D platelets (~1.5 um, ~700 count ~ 1:14 physiological ratio!) & chylomicrons
        let mut plasma = Vec::with_capacity(MAX_PLASMA as usize);
        for i in 0..MAX_PLASMA {
            let is_plt = i < 720;
            plasma.push(Plasma3D {
                pos: [rng.gen_range(4.0..(sw - 4.0)), rng.gen_range(4.0..(sh - 4.0)), rng.gen_range(1.5..(sd - 1.5))],
                radius: if is_plt { rng.gen_range(0.65..1.05) } else { rng.gen_range(0.14..0.26) },
                vel: [rng.gen_range(-4.0..4.0), rng.gen_range(-4.0..4.0)],
                kind: if is_plt { 1 } else { 0 },
                phase: rng.gen_range(0.0..std::f32::consts::TAU),
            });
        }

        // 4. Seed Scale 3: EXACT 1:1 330 mg/mL 12,000 real 5.5 nm Hemoglobin tetramers + 1,600 ATP!
        let box_nm = params.nano_box_nm;
        let mut nano = Vec::with_capacity(NANO_TOTAL_MOLS as usize);
        let grid_side = 110usize;
        let step_nm = box_nm / grid_side as f32;
        let mut hb_sites: Vec<[f32; 2]> = Vec::with_capacity(grid_side * grid_side);
        for gy in 0..grid_side {
            for gx in 0..grid_side {
                let px = (gx as f32 + 0.5) * step_nm + rng.gen_range(-1.55..1.55);
                let py = (gy as f32 + 0.5) * step_nm + rng.gen_range(-1.55..1.55);
                hb_sites.push([px.rem_euclid(box_nm), py.rem_euclid(box_nm)]);
            }
        }
        for i in (1..hb_sites.len()).rev() {
            let j = rng.gen_range(0..=i);
            hb_sites.swap(i, j);
        }
        for i in 0..NANO_HB_COUNT as usize {
            nano.push(NanoMol {
                pos: hb_sites[i],
                vel: [rng.gen_range(-1.5..1.5), rng.gen_range(-1.5..1.5)],
                kind: 0,
                poly_flag: 0,
                o2_bound: params.nano_o2,
                angle: rng.gen_range(0.0..std::f32::consts::TAU),
            });
        }
        for _ in 0..NANO_ATP_COUNT {
            nano.push(NanoMol {
                pos: [rng.gen_range(0.0..box_nm), rng.gen_range(0.0..box_nm)],
                vel: [rng.gen_range(-4.0..4.0), rng.gen_range(-4.0..4.0)],
                kind: 1,
                poly_flag: 0,
                o2_bound: 1.0,
                angle: rng.gen_range(0.0..std::f32::consts::TAU),
            });
        }

        (rbcs, plasma, nano)
    }

    pub fn reset(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, seed: u64) {
        self.seed = seed;
        self.params.time = 0.0;
        self.params.tick = 0;
        self.params.selected_rbc = INVALID_ID;
        self.rbc_ping = 0;
        self.fluid_ping = 0;

        let (rbcs, plasma, nano) = Self::generate_initial_state(seed, &self.params);
        queue.write_buffer(&self.rbcs_a, 0, bytemuck::cast_slice(&rbcs));
        queue.write_buffer(&self.rbcs_b, 0, bytemuck::cast_slice(&rbcs));
        queue.write_buffer(&self.plasma_buf, 0, bytemuck::cast_slice(&plasma));
        queue.write_buffer(&self.nano_buf, 0, bytemuck::cast_slice(&nano));

        let zeros_f = vec![0u8; (FLUID_CELLS as usize) * 16];
        let zeros_p = vec![0u8; (FLUID_CELLS as usize) * 4];
        queue.write_buffer(&self.fluid_a, 0, &zeros_f);
        queue.write_buffer(&self.fluid_b, 0, &zeros_f);
        queue.write_buffer(&self.pressure_a, 0, &zeros_p);
        queue.write_buffer(&self.pressure_b, 0, &zeros_p);

        self.step_batch(device, queue, 30);
    }

    pub fn step_batch(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, steps: u32) {
        let wg_grid = (GRID_CELLS + 255) / 256;
        let wg_rbc_ins = (self.params.rbc_count + 255) / 256;
        let wg_rbc = (self.params.rbc_count + 127) / 128;
        let wg_plasma = (self.params.plasma_count + 255) / 256;
        let wg_fx = (FLUID_W + 15) / 16;
        let wg_fy = (FLUID_H + 9) / 10;
        let wg_ngrid = (NGRID_CELLS + 255) / 256;
        let wg_nano = (self.params.nano_count + 255) / 256;

        for _ in 0..steps {
            self.params.tick = self.params.tick.wrapping_add(1);
            self.params.time += self.params.dt;
            queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));

            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("slide_step"),
            });

            let rp = self.rbc_ping;
            let r_out = 1 - rp;
            let fp = self.fluid_ping;

            // 1. Spatial hash for 10,000 3D RBCs + 2-way wake velocity deposition
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&self.pipe_clear_grid);
                cp.set_bind_group(0, &self.bg_grid[rp], &[]);
                cp.dispatch_workgroups(wg_grid, 1, 1);

                cp.set_pipeline(&self.pipe_insert_rbcs);
                cp.set_bind_group(0, &self.bg_grid[rp], &[]);
                cp.dispatch_workgroups(wg_rbc_ins, 1, 1);
            }

            // 2. 160x100 2-way coupled incompressible Navier-Stokes plasma fluid
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&self.pipe_fluid_advect);
                cp.set_bind_group(0, &self.bg_fluid[fp], &[]);
                cp.dispatch_workgroups(wg_fx, wg_fy, 1);

                cp.set_pipeline(&self.pipe_fluid_jacobi);
                let jac = if fp == 0 { &self.bg_fluid_jacobi } else { &self.bg_fluid_jacobi_alt };
                for it in 0..7 {
                    cp.set_bind_group(0, &jac[it & 1], &[]);
                    cp.dispatch_workgroups(wg_fx, wg_fy, 1);
                }

                cp.set_pipeline(&self.pipe_fluid_project);
                cp.set_bind_group(0, &self.bg_fluid_proj[fp], &[]);
                cp.dispatch_workgroups(wg_fx, wg_fy, 1);
            }

            // 3. 10,000 3D RBC anisotropic contacts, 3D tumbling, coin-stack Rouleaux & biochemistry
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&self.pipe_rbc_step);
                cp.set_bind_group(0, &self.bg_rbc_step[rp * 2 + fp], &[]);
                cp.dispatch_workgroups(wg_rbc, 1, 1);
            }

            // 4. 8,192 live 3D platelets & Brownian chylomicrons
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&self.pipe_plasma_step);
                cp.set_bind_group(0, &self.bg_plasma_step[r_out * 2 + fp], &[]);
                cp.dispatch_workgroups(wg_plasma, 1, 1);
            }

            // 5. Scale 3: 1:1 330 mg/mL Nanoscale 12,000 Hb tetramers + 1,600 ATP box
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&self.pipe_clear_nano);
                cp.set_bind_group(0, &self.bg_nano, &[]);
                cp.dispatch_workgroups(wg_ngrid, 1, 1);

                cp.set_pipeline(&self.pipe_insert_nano);
                cp.set_bind_group(0, &self.bg_nano, &[]);
                cp.dispatch_workgroups(wg_nano, 1, 1);

                cp.set_pipeline(&self.pipe_step_nano);
                cp.set_bind_group(0, &self.bg_nano, &[]);
                cp.dispatch_workgroups(wg_nano, 1, 1);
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

            cp.set_pipeline(&self.pipe_stats_nano);
            cp.set_bind_group(0, &self.bg_stats[self.rbc_ping], &[]);
            cp.dispatch_workgroups((self.params.nano_count + 255) / 256, 1, 1);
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

    pub fn find_nearest_intact_rbc(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world_um: [f64; 2],
        max_dist_um: f64,
        prefer_flat: bool,
    ) -> Option<([f64; 2], u32, Rbc3D)> {
        let rbcs = self.read_all_rbcs(device, queue);
        let mut best: Option<(f64, [f64; 2], u32, Rbc3D)> = None;
        for (i, c) in rbcs.iter().enumerate().take(self.params.rbc_count as usize) {
            if c.state[0] != 1 { continue; }
            if prefer_flat && c.axis_sw[2].abs() < 0.65 { continue; }
            let dx = c.pos_r[0] as f64 - world_um[0];
            let dy = c.pos_r[1] as f64 - world_um[1];
            let d2 = dx * dx + dy * dy;
            if d2 <= max_dist_um * max_dist_um {
                if best.map_or(true, |(bd2, _, _, _)| d2 < bd2) {
                    best = Some((d2, [c.pos_r[0] as f64, c.pos_r[1] as f64], i as u32, *c));
                }
            }
        }
        best.map(|(_, p, id, c)| (p, id, c))
    }
}
