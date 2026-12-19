use crate::types::*;
use bytemuck::Zeroable;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use wgpu::util::DeviceExt;

pub struct Simulation {
    pub params: SimParams,
    params_buf: wgpu::Buffer,

    // Scale 2: Cellular active window (240 x 240 um)
    cells_buf: wgpu::Buffer,
    verts_a: wgpu::Buffer,
    verts_b: wgpu::Buffer,
    pub vert_ping: usize,

    plasma_buf: wgpu::Buffer,
    _v_counts_buf: wgpu::Buffer,
    _v_items_buf: wgpu::Buffer,
    _roul_counts_buf: wgpu::Buffer,

    fluid_a: wgpu::Buffer,
    fluid_b: wgpu::Buffer,
    pressure_a: wgpu::Buffer,
    pressure_b: wgpu::Buffer,
    fluid_ping: usize,

    // Scale 3: 1:1 Nanoscale molecular box (400 x 400 x 25 nm)
    nano_buf: wgpu::Buffer,
    _n_counts_buf: wgpu::Buffer,
    _n_items_buf: wgpu::Buffer,

    // Telemetry
    stats_buf: wgpu::Buffer,
    stats_readback: wgpu::Buffer,
    cells_readback: wgpu::Buffer,

    // Compute pipelines
    pipe_clear_grid: wgpu::ComputePipeline,
    pipe_insert_verts: wgpu::ComputePipeline,
    pipe_cell_geom: wgpu::ComputePipeline,
    pipe_membrane_step: wgpu::ComputePipeline,
    pipe_membrane_pbd: wgpu::ComputePipeline,
    pipe_plasma_step: wgpu::ComputePipeline,

    pipe_fluid_advect: wgpu::ComputePipeline,
    pipe_fluid_jacobi: wgpu::ComputePipeline,
    pipe_fluid_project: wgpu::ComputePipeline,

    pipe_clear_nano: wgpu::ComputePipeline,
    pipe_insert_nano: wgpu::ComputePipeline,
    pipe_step_nano: wgpu::ComputePipeline,

    pipe_stats_clear: wgpu::ComputePipeline,
    pipe_stats_cells: wgpu::ComputePipeline,
    pipe_stats_nano: wgpu::ComputePipeline,

    // Bind groups
    bg_grid: [wgpu::BindGroup; 2],          // [vert_ping]
    bg_cell_geom: [wgpu::BindGroup; 2],     // [vert_ping]
    bg_membrane_step: [wgpu::BindGroup; 4], // [vert_ping * 2 + fluid_ping]
    bg_membrane_pbd: [wgpu::BindGroup; 2],  // [vert_out]
    bg_plasma_step: [wgpu::BindGroup; 4],   // [vert_ping * 2 + fluid_ping]
    bg_fluid: [wgpu::BindGroup; 2],         // [0: A->B, 1: B->A]
    bg_fluid_jacobi: [wgpu::BindGroup; 2],  // [0: fluid_in=B, p: A->B; 1: fluid_in=B, p: B->A] per fluid_out
    bg_fluid_jacobi_alt: [wgpu::BindGroup; 2],
    bg_fluid_proj: [wgpu::BindGroup; 2],    // [0: f=B->A, p=B; 1: f=A->B, p=B]
    bg_nano: wgpu::BindGroup,
    bg_stats: wgpu::BindGroup,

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

        let (cells_init, verts_init, plasma_init, nano_init) = Self::generate_initial_state(seed, &params);

        let cells_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rbc_cells"),
            contents: bytemuck::cast_slice(&cells_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        });
        let verts_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("verts_a"),
            contents: bytemuck::cast_slice(&verts_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let verts_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("verts_b"),
            contents: bytemuck::cast_slice(&verts_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let plasma_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("plasma_parts"),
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

        let v_counts_buf = zero_buf("v_counts", (VGRID_CELLS as u64) * 4, wgpu::BufferUsages::empty());
        let v_items_buf = zero_buf("v_items", (VGRID_CELLS as u64) * (VBUCKET_CAP as u64) * 4, wgpu::BufferUsages::empty());
        let roul_counts_buf = zero_buf("roul_counts", (MAX_CELLS as u64) * 4, wgpu::BufferUsages::empty());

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
        let cells_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cells_readback"),
            size: (MAX_CELLS as u64) * std::mem::size_of::<RbcCell>() as u64,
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
        let sh_geom = load("cell_geom", include_str!("shaders/cell_geom.wgsl"));
        let sh_mem = load("membrane_step", include_str!("shaders/membrane_step.wgsl"));
        let sh_pbd = load("membrane_pbd", include_str!("shaders/membrane_pbd.wgsl"));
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
            entries: &[u_e(0), ro_e(1), ro_e(2), rw_e(3), rw_e(4), rw_e(5)],
        });
        let bgl_fluid = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_fluid"),
            entries: &[u_e(0), ro_e(1), rw_e(2), ro_e(3), rw_e(4)],
        });
        let bgl_geom = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_geom"),
            entries: &[u_e(0), rw_e(1), rw_e(2), ro_e(3)],
        });
        let bgl_mem = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_mem"),
            entries: &[u_e(0), ro_e(1), ro_e(2), rw_e(3), ro_e(4), ro_e(5), ro_e(6)],
        });
        let bgl_pbd = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_pbd"),
            entries: &[u_e(0), ro_e(1), rw_e(2)],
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
        let pipe_insert_verts = mk_pipe("insert_verts", &bgl_grid, &sh_grid, "insert_verts");
        let pipe_fluid_advect = mk_pipe("fluid_advect", &bgl_fluid, &sh_fluid, "fluid_advect");
        let pipe_fluid_jacobi = mk_pipe("fluid_jacobi", &bgl_fluid, &sh_fluid, "fluid_jacobi");
        let pipe_fluid_project = mk_pipe("fluid_project", &bgl_fluid, &sh_fluid, "fluid_project");
        let pipe_cell_geom = mk_pipe("cell_geom", &bgl_geom, &sh_geom, "main");
        let pipe_membrane_step = mk_pipe("membrane_step", &bgl_mem, &sh_mem, "main");
        let pipe_membrane_pbd = mk_pipe("membrane_pbd", &bgl_pbd, &sh_pbd, "main");
        let pipe_plasma_step = mk_pipe("plasma_step", &bgl_pls, &sh_pls, "main");
        let pipe_clear_nano = mk_pipe("clear_nano", &bgl_nano, &sh_nano, "clear_nano");
        let pipe_insert_nano = mk_pipe("insert_nano", &bgl_nano, &sh_nano, "insert_nano");
        let pipe_step_nano = mk_pipe("step_nano", &bgl_nano, &sh_nano, "step_nano");
        let pipe_stats_clear = mk_pipe("stats_clear", &bgl_stats, &sh_stats, "stats_clear");
        let pipe_stats_cells = mk_pipe("stats_cells", &bgl_stats, &sh_stats, "stats_cells");
        let pipe_stats_nano = mk_pipe("stats_nano", &bgl_stats, &sh_stats, "stats_nano");

        let mk_grid_bg = |v: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_grid"),
                layout: &bgl_grid,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: cells_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: v.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: v_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: v_items_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: roul_counts_buf.as_entire_binding() },
                ],
            })
        };
        let bg_grid = [mk_grid_bg(&verts_a), mk_grid_bg(&verts_b)];

        let mk_geom_bg = |v: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_geom"),
                layout: &bgl_geom,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: cells_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: v.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: roul_counts_buf.as_entire_binding() },
                ],
            })
        };
        let bg_cell_geom = [mk_geom_bg(&verts_a), mk_geom_bg(&verts_b)];

        let mk_mem_bg = |vin: &wgpu::Buffer, vout: &wgpu::Buffer, fbuf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_mem"),
                layout: &bgl_mem,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: cells_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: vin.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: vout.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: v_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: v_items_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: fbuf.as_entire_binding() },
                ],
            })
        };
        let bg_membrane_step = [
            mk_mem_bg(&verts_a, &verts_b, &fluid_a),
            mk_mem_bg(&verts_a, &verts_b, &fluid_b),
            mk_mem_bg(&verts_b, &verts_a, &fluid_a),
            mk_mem_bg(&verts_b, &verts_a, &fluid_b),
        ];

        let mk_pbd_bg = |v: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_pbd"),
                layout: &bgl_pbd,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: cells_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: v.as_entire_binding() },
                ],
            })
        };
        let bg_membrane_pbd = [mk_pbd_bg(&verts_a), mk_pbd_bg(&verts_b)];

        let mk_pls_bg = |v: &wgpu::Buffer, fbuf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_pls"),
                layout: &bgl_pls,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: plasma_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: v.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: v_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: v_items_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: fbuf.as_entire_binding() },
                ],
            })
        };
        let bg_plasma_step = [
            mk_pls_bg(&verts_a, &fluid_a),
            mk_pls_bg(&verts_a, &fluid_b),
            mk_pls_bg(&verts_b, &fluid_a),
            mk_pls_bg(&verts_b, &fluid_b),
        ];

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
                ],
            })
        };
        // Advect: fluid_ping=0 reads A -> writes B (pressure A->B); fluid_ping=1 reads B -> writes A (pressure A->B)
        let bg_fluid = [
            mk_fl_bg(&fluid_a, &fluid_b, &pressure_a, &pressure_b),
            mk_fl_bg(&fluid_b, &fluid_a, &pressure_a, &pressure_b),
        ];
        // Jacobi when advect wrote into fluid_b (reads fluid_b; fluid_out unused so bind fluid_a)
        let bg_fluid_jacobi = [
            mk_fl_bg(&fluid_b, &fluid_a, &pressure_b, &pressure_a),
            mk_fl_bg(&fluid_b, &fluid_a, &pressure_a, &pressure_b),
        ];
        // Jacobi when advect wrote into fluid_a (reads fluid_a; fluid_out unused so bind fluid_b)
        let bg_fluid_jacobi_alt = [
            mk_fl_bg(&fluid_a, &fluid_b, &pressure_b, &pressure_a),
            mk_fl_bg(&fluid_a, &fluid_b, &pressure_a, &pressure_b),
        ];
        // Project: reads advected fluid + pressure_a (after 7 jacobi swaps: start B -> A -> B -> A -> B -> A -> B -> A!) -> writes final fluid
        let bg_fluid_proj = [
            mk_fl_bg(&fluid_b, &fluid_a, &pressure_a, &pressure_b),
            mk_fl_bg(&fluid_a, &fluid_b, &pressure_a, &pressure_b),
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

        let bg_stats = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_stats"),
            layout: &bgl_stats,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: cells_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: nano_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: stats_buf.as_entire_binding() },
            ],
        });

        let mut sim = Self {
            params,
            params_buf,
            cells_buf,
            verts_a,
            verts_b,
            vert_ping: 0,
            plasma_buf,
            _v_counts_buf: v_counts_buf,
            _v_items_buf: v_items_buf,
            _roul_counts_buf: roul_counts_buf,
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
            cells_readback,
            pipe_clear_grid,
            pipe_insert_verts,
            pipe_cell_geom,
            pipe_membrane_step,
            pipe_membrane_pbd,
            pipe_plasma_step,
            pipe_fluid_advect,
            pipe_fluid_jacobi,
            pipe_fluid_project,
            pipe_clear_nano,
            pipe_insert_nano,
            pipe_step_nano,
            pipe_stats_clear,
            pipe_stats_cells,
            pipe_stats_nano,
            bg_grid,
            bg_cell_geom,
            bg_membrane_step,
            bg_membrane_pbd,
            bg_plasma_step,
            bg_fluid,
            bg_fluid_jacobi,
            bg_fluid_jacobi_alt,
            bg_fluid_proj,
            bg_nano,
            bg_stats,
            seed,
        };

        // Run 4 gentle relaxation ticks so initial normals, areas & centroids are exact
        sim.step_batch(device, queue, 4);
        sim
    }

    pub fn cells_buffer(&self) -> &wgpu::Buffer {
        &self.cells_buf
    }

    pub fn verts_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        (&self.verts_a, &self.verts_b)
    }

    pub fn plasma_buffer(&self) -> &wgpu::Buffer {
        &self.plasma_buf
    }

    pub fn nano_buffer(&self) -> &wgpu::Buffer {
        &self.nano_buf
    }

    fn generate_initial_state(
        seed: u64,
        params: &SimParams,
    ) -> (Vec<RbcCell>, Vec<MembraneVert>, Vec<PlasmaPart>, Vec<NanoMol>) {
        let mut rng = StdRng::seed_from_u64(seed);
        let patch = params.patch_um;
        let rbc_target = (params.rbc_count as usize).min(MAX_CELLS as usize);

        // 1. Seed true-scale 7.82 um RBCs via organic periodic Poisson-disc dart throwing (ZERO grid rows, ZERO overlaps!)
        let mut sites: Vec<([f32; 2], f32)> = Vec::with_capacity(rbc_target);
        for _ in 0..(rbc_target * 60) {
            if sites.len() >= rbc_target {
                break;
            }
            let cx = rng.gen_range(0.0..patch);
            let cy = rng.gen_range(0.0..patch);
            let rad_scale = rng.gen_range(0.93..1.07);
            let r_new = RBC_RADIUS_UM * rad_scale;
            let mut ok = true;
            for &(other, os) in &sites {
                let mut dx = cx - other[0];
                let mut dy = cy - other[1];
                if dx > patch * 0.5 { dx -= patch; } else if dx < -patch * 0.5 { dx += patch; }
                if dy > patch * 0.5 { dy -= patch; } else if dy < -patch * 0.5 { dy += patch; }
                let min_d = r_new + RBC_RADIUS_UM * os + 0.55;
                if dx * dx + dy * dy < min_d * min_d {
                    ok = false;
                    break;
                }
            }
            if ok {
                sites.push(([cx, cy], rad_scale));
            }
        }
        let placed = sites.len();

        let mut cells = vec![RbcCell::zeroed(); MAX_CELLS as usize];
        let mut verts = vec![
            MembraneVert {
                pos: [0.0, 0.0],
                vel: [0.0, 0.0],
                normal: [1.0, 0.0],
                rest_len: REST_EDGE_UM,
                flicker_phase: 0.0,
                adhesion_partner: INVALID_ID,
                cell_id: INVALID_ID,
                local_idx: 0,
                _pad: 0,
            };
            TOTAL_VERTS as usize
        ];

        for cid in 0..placed {
            let (center, rad_scale) = sites[cid];
            let r_base = RBC_RADIUS_UM * rad_scale;
            let orient = rng.gen_range(0.0..std::f32::consts::TAU);
            let ca = orient.cos();
            let sa = orient.sin();
            // Exact 24-gon inscribed area matching perimeter 24 * REST_EDGE_UM * rad_scale so resting RBCs are smooth discs (no kidney buckling!)
            let area0 = 0.5 * (MAX_VERTS as f32) * r_base * r_base * (std::f32::consts::TAU / MAX_VERTS as f32).sin();

            cells[cid] = RbcCell {
                centroid: center,
                vel: [0.0, 0.0],
                area: area0,
                target_area: area0,
                perimeter: MAX_VERTS as f32 * REST_EDGE_UM * rad_scale,
                integrity: 1.0,
                physio: [params.dish_oxygen, params.atp_supply.clamp(0.2, 1.0), 1.0, 0.0],
                shape: [ca, sa, 0.0, rad_scale],
                traits: [
                    rng.gen_range(0.84..1.16), // spectrin stiffness
                    rng.gen_range(0.78..1.00), // HbS gene expression
                    rng.gen_range(0.85..1.15), // sialic zeta potential
                    rng.gen_range(0.92..1.08), // MCHC (310..355 mg/mL natural variation!)
                ],
                alive: 1,
                ring_n: MAX_VERTS,
                rouleaux_links: 0,
                _pad0: 0,
                geom: [area0, 0.0, 1.0, 1.0],
            };

            let base_v = cid * MAX_VERTS as usize;
            for k in 0..MAX_VERTS as usize {
                let th = (k as f32 / MAX_VERTS as f32) * std::f32::consts::TAU;
                let lx = th.cos() * r_base;
                let ly = th.sin() * r_base;
                let rx = lx * ca - ly * sa;
                let ry = lx * sa + ly * ca;
                let px = (center[0] + rx).rem_euclid(patch);
                let py = (center[1] + ry).rem_euclid(patch);
                let nlen = (rx * rx + ry * ry).sqrt().max(1e-4);
                verts[base_v + k] = MembraneVert {
                    pos: [px, py],
                    vel: [0.0, 0.0],
                    normal: [rx / nlen, ry / nlen],
                    rest_len: REST_EDGE_UM * rad_scale,
                    flicker_phase: rng.gen_range(0.0..std::f32::consts::TAU),
                    adhesion_partner: INVALID_ID,
                    cell_id: cid as u32,
                    local_idx: k as u32,
                    _pad: 0,
                };
            }
        }

        // 2. Seed 4,096 live plasma platelets (~1.5 um, ~260 count) & chylomicrons OUTSIDE RBC bodies!
        let mut plasma = Vec::with_capacity(MAX_PLASMA as usize);
        let excl_r2 = (RBC_RADIUS_UM + 1.15) * (RBC_RADIUS_UM + 1.15);
        for i in 0..MAX_PLASMA {
            let is_platelet = i < 240;
            let mut px = rng.gen_range(0.0..patch);
            let mut py = rng.gen_range(0.0..patch);
            if is_platelet {
                for _attempt in 0..24 {
                    let mut inside_any = false;
                    for c in cells.iter().take(rbc_target) {
                        let mut dx = px - c.centroid[0];
                        let mut dy = py - c.centroid[1];
                        if dx > patch * 0.5 { dx -= patch; } else if dx < -patch * 0.5 { dx += patch; }
                        if dy > patch * 0.5 { dy -= patch; } else if dy < -patch * 0.5 { dy += patch; }
                        if dx * dx + dy * dy < excl_r2 {
                            inside_any = true;
                            break;
                        }
                    }
                    if !inside_any {
                        break;
                    }
                    px = rng.gen_range(0.0..patch);
                    py = rng.gen_range(0.0..patch);
                }
            }
            plasma.push(PlasmaPart {
                pos: [px, py],
                vel: [rng.gen_range(-0.6..0.6), rng.gen_range(-0.6..0.6)],
                radius: if is_platelet { rng.gen_range(0.62..0.90) } else { rng.gen_range(0.14..0.24) },
                kind: if is_platelet { 1 } else { 0 },
                phase: rng.gen_range(0.0..std::f32::consts::TAU),
                alpha: if is_platelet { rng.gen_range(0.60..0.85) } else { rng.gen_range(0.22..0.48) },
            });
        }

        // 3. Seed Scale 3: EXACT 1:1 true-density 12,000 real 5.5 nm Hemoglobin tetramers + 1,600 ATP/2,3-BPG in 400x400x25 nm!
        let box_nm = params.nano_box_nm;
        let mut nano = Vec::with_capacity(NANO_TOTAL_MOLS as usize);
        let grid_side = 110usize; // 110*110 = 12,100 sites -> exact uniform 330 mg/mL slab density
        let step_nm = box_nm / grid_side as f32;
        let mut hb_sites: Vec<[f32; 2]> = Vec::with_capacity(grid_side * grid_side);
        for gy in 0..grid_side {
            for gx in 0..grid_side {
                let px = (gx as f32 + 0.5) * step_nm + rng.gen_range(-1.55..1.55);
                let py = (gy as f32 + 0.5) * step_nm + rng.gen_range(-1.55..1.55);
                hb_sites.push([px.rem_euclid(box_nm), py.rem_euclid(box_nm)]);
            }
        }
        // Shuffle sites so deterministic z-layers are evenly distributed across the 25nm optical slab!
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

        (cells, verts, plasma, nano)
    }

    pub fn reset(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, seed: u64) {
        self.seed = seed;
        self.params.time = 0.0;
        self.params.tick = 0;
        self.params.selected_cell = INVALID_ID;
        self.vert_ping = 0;
        self.fluid_ping = 0;

        let (cells, verts, plasma, nano) = Self::generate_initial_state(seed, &self.params);
        queue.write_buffer(&self.cells_buf, 0, bytemuck::cast_slice(&cells));
        queue.write_buffer(&self.verts_a, 0, bytemuck::cast_slice(&verts));
        queue.write_buffer(&self.verts_b, 0, bytemuck::cast_slice(&verts));
        queue.write_buffer(&self.plasma_buf, 0, bytemuck::cast_slice(&plasma));
        queue.write_buffer(&self.nano_buf, 0, bytemuck::cast_slice(&nano));

        let zeros_f = vec![0u8; (FLUID_CELLS as usize) * 16];
        let zeros_p = vec![0u8; (FLUID_CELLS as usize) * 4];
        queue.write_buffer(&self.fluid_a, 0, &zeros_f);
        queue.write_buffer(&self.fluid_b, 0, &zeros_f);
        queue.write_buffer(&self.pressure_a, 0, &zeros_p);
        queue.write_buffer(&self.pressure_b, 0, &zeros_p);

        self.step_batch(device, queue, 4);
    }

    pub fn step_batch(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, steps: u32) {
        let wg_vgrid = (VGRID_CELLS + 255) / 256;
        let wg_verts = (self.params.rbc_count * MAX_VERTS + 255) / 256;
        let wg_cells = (self.params.rbc_count + 63) / 64;
        let wg_plasma = (self.params.plasma_count + 255) / 256;
        let wg_fluid = (FLUID_RES + 15) / 16;
        let wg_ngrid = (NGRID_CELLS + 255) / 256;
        let wg_nano = (self.params.nano_count + 255) / 256;

        for _ in 0..steps {
            self.params.tick = self.params.tick.wrapping_add(1);
            self.params.time += self.params.dt;
            queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));

            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sim_step"),
            });

            let vp = self.vert_ping;
            let v_out = 1 - vp;
            let fp = self.fluid_ping;

            // 1. Optional 128x128 plasma fluid solver (damps to stillness when current_enabled == 0)
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&self.pipe_fluid_advect);
                cp.set_bind_group(0, &self.bg_fluid[fp], &[]);
                cp.dispatch_workgroups(wg_fluid, wg_fluid, 1);

                // 7 Jacobi iterations (pressure_b -> a -> b -> a -> b -> a -> b -> a)
                cp.set_pipeline(&self.pipe_fluid_jacobi);
                let jac = if fp == 0 { &self.bg_fluid_jacobi } else { &self.bg_fluid_jacobi_alt };
                for it in 0..7 {
                    cp.set_bind_group(0, &jac[it & 1], &[]);
                    cp.dispatch_workgroups(wg_fluid, wg_fluid, 1);
                }

                // Project advected velocity with solved pressure_a back into fluid_ping buffer!
                cp.set_pipeline(&self.pipe_fluid_project);
                cp.set_bind_group(0, &self.bg_fluid_proj[fp], &[]);
                cp.dispatch_workgroups(wg_fluid, wg_fluid, 1);
            }

            // 2. Spatial hash for 24,576 membrane vertices & Rouleaux link counts
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&self.pipe_clear_grid);
                cp.set_bind_group(0, &self.bg_grid[vp], &[]);
                cp.dispatch_workgroups(wg_vgrid, 1, 1);

                cp.set_pipeline(&self.pipe_insert_verts);
                cp.set_bind_group(0, &self.bg_grid[vp], &[]);
                cp.dispatch_workgroups(wg_verts, 1, 1);
            }

            // 3. Per-RBC geometry, Van 't Hoff osmosis, Hill O2, HbS & hemolysis
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&self.pipe_cell_geom);
                cp.set_bind_group(0, &self.bg_cell_geom[vp], &[]);
                cp.dispatch_workgroups(wg_cells, 1, 1);
            }

            // 4. Lipid-spectrin membrane forces + 6-iteration periodic PBD inextensibility
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&self.pipe_membrane_step);
                cp.set_bind_group(0, &self.bg_membrane_step[vp * 2 + fp], &[]);
                cp.dispatch_workgroups(wg_verts, 1, 1);

                cp.set_pipeline(&self.pipe_membrane_pbd);
                cp.set_bind_group(0, &self.bg_membrane_pbd[v_out], &[]);
                cp.dispatch_workgroups(wg_cells, 1, 1);
            }

            // 5. Plasma platelets & chylomicrons bouncing off flexing RBC membranes
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&self.pipe_plasma_step);
                cp.set_bind_group(0, &self.bg_plasma_step[v_out * 2 + fp], &[]);
                cp.dispatch_workgroups(wg_plasma, 1, 1);
            }

            // 6. Scale 3: 1:1 330 mg/mL Nanoscale 12,000 Hb tetramers + 1,600 ATP box!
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
            self.vert_ping = v_out;
        }
    }

    pub fn read_stats(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> SimStats {
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&self.pipe_stats_clear);
            cp.set_bind_group(0, &self.bg_stats, &[]);
            cp.dispatch_workgroups(1, 1, 1);

            cp.set_pipeline(&self.pipe_stats_cells);
            cp.set_bind_group(0, &self.bg_stats, &[]);
            cp.dispatch_workgroups((self.params.rbc_count + 63) / 64, 1, 1);

            cp.set_pipeline(&self.pipe_stats_nano);
            cp.set_bind_group(0, &self.bg_stats, &[]);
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
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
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

    pub fn read_all_cells(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<RbcCell> {
        let byte_size = (MAX_CELLS as u64) * std::mem::size_of::<RbcCell>() as u64;
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.cells_buf, 0, &self.cells_readback, 0, byte_size);
        queue.submit(Some(enc.finish()));

        let slice = self.cells_readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::Maintain::Wait);
        let mut out = Vec::new();
        if rx.recv().ok().and_then(|r| r.ok()).is_some() {
            let data = slice.get_mapped_range();
            let slice_cells: &[RbcCell] = bytemuck::cast_slice(&data);
            out.extend_from_slice(slice_cells);
            drop(data);
            self.cells_readback.unmap();
        }
        out
    }

    /// Find the closest intact RBC to `world_um` (using periodic 240 um patch mapping) and return its exact world centroid + cell ID!
    pub fn find_nearest_intact_rbc(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world_um: [f64; 2],
        max_dist_um: f64,
    ) -> Option<([f64; 2], u32, RbcCell)> {
        let cells = self.read_all_cells(device, queue);
        let patch = CELL_PATCH_UM as f64;
        let local_x = world_um[0].rem_euclid(patch);
        let local_y = world_um[1].rem_euclid(patch);

        let mut best: Option<(f64, [f64; 2], u32, RbcCell)> = None;
        for (i, c) in cells.iter().enumerate().take(self.params.rbc_count as usize) {
            if c.alive != 1 {
                continue;
            }
            let mut dx = c.centroid[0] as f64 - local_x;
            let mut dy = c.centroid[1] as f64 - local_y;
            if dx > patch * 0.5 { dx -= patch; } else if dx < -patch * 0.5 { dx += patch; }
            if dy > patch * 0.5 { dy -= patch; } else if dy < -patch * 0.5 { dy += patch; }
            let d2 = dx * dx + dy * dy;
            if d2 <= max_dist_um * max_dist_um {
                if best.map_or(true, |(bd2, _, _, _)| d2 < bd2) {
                    best = Some((d2, [world_um[0] + dx, world_um[1] + dy], i as u32, *c));
                }
            }
        }
        best.map(|(_, pos, id, c)| (pos, id, c))
    }
}
