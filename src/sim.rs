use crate::types::*;
use bytemuck::Zeroable;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use wgpu::util::DeviceExt;

pub struct Simulation {
    pub params: SimParams,
    pub vert_ping: usize,
    pub fluid_ping: usize,
    pub seed: u64,
    pub initial_cells: u32,

    params_buf: wgpu::Buffer,
    cells_buf: wgpu::Buffer,
    verts_bufs: [wgpu::Buffer; 2],
    particles_buf: wgpu::Buffer,
    part_alloc_buf: wgpu::Buffer,
    cell_alloc_buf: wgpu::Buffer,
    alloc_cursors_buf: wgpu::Buffer,

    _vert_counts_buf: wgpu::Buffer,
    _vert_items_buf: wgpu::Buffer,
    _part_counts_buf: wgpu::Buffer,
    _part_items_buf: wgpu::Buffer,
    cell_counters_buf: wgpu::Buffer,
    vert_impulse_buf: wgpu::Buffer,

    fluid_bufs: [wgpu::Buffer; 2],
    _fluid_force_buf: wgpu::Buffer,
    pressure_bufs: [wgpu::Buffer; 2],

    stats_buf: wgpu::Buffer,
    stats_readback: wgpu::Buffer,
    cells_readback: wgpu::Buffer,

    // Compute pipelines
    clear_grids_pipe: wgpu::ComputePipeline,
    insert_verts_pipe: wgpu::ComputePipeline,
    insert_parts_pipe: wgpu::ComputePipeline,
    cell_geom_pipe: wgpu::ComputePipeline,
    particle_step_pipe: wgpu::ComputePipeline,
    membrane_step_pipe: wgpu::ComputePipeline,
    membrane_pbd_pipe: wgpu::ComputePipeline,
    cell_lifecycle_pipe: wgpu::ComputePipeline,
    rebind_particles_pipe: wgpu::ComputePipeline,
    fluid_advect_pipe: wgpu::ComputePipeline,
    fluid_jacobi_pipe: wgpu::ComputePipeline,
    fluid_project_pipe: wgpu::ComputePipeline,
    stats_clear_pipe: wgpu::ComputePipeline,
    stats_cells_pipe: wgpu::ComputePipeline,
    stats_parts_pipe: wgpu::ComputePipeline,

    // Bind groups
    grid_bgs: [wgpu::BindGroup; 2],         // indexed by vert_ping
    cell_geom_bgs: [wgpu::BindGroup; 2],    // indexed by vert_ping
    part_step_bgs: [[wgpu::BindGroup; 2]; 2], // [vert_ping][fluid_ping]
    mem_step_bgs: [[wgpu::BindGroup; 2]; 2],  // [vert_ping (in->1-in)][fluid_ping]
    mem_pbd_bgs: [wgpu::BindGroup; 2],        // indexed by vert_ping
    lifecycle_bgs: [wgpu::BindGroup; 2],    // indexed by vert_ping
    fluid_advect_bgs: [wgpu::BindGroup; 2], // indexed by fluid_ping (in -> 1-in, writes pressure_a)
    fluid_jacobi_bgs: [[wgpu::BindGroup; 2]; 2], // [adv_fluid_idx][press_in_idx]
    fluid_project_bgs: [wgpu::BindGroup; 2], // [adv_fluid_idx] reading pressure_b -> writing 1-adv
    stats_bg: wgpu::BindGroup,

    pub last_stats: SimStats,
}

impl Simulation {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, initial_cells: u32, seed: u64) -> Self {
        let params = SimParams::default();

        let (init_cells, init_verts, init_parts, init_palloc, init_calloc, init_fluid) =
            Self::build_initial_dish(initial_cells, seed);

        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sim_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let cells_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cells_buf"),
            contents: bytemuck::cast_slice(&init_cells),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        });

        let verts_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("verts_a"),
            contents: bytemuck::cast_slice(&init_verts),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let verts_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("verts_b"),
            contents: bytemuck::cast_slice(&init_verts),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let particles_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particles_buf"),
            contents: bytemuck::cast_slice(&init_parts),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let part_alloc_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("part_alloc_buf"),
            contents: bytemuck::cast_slice(&init_palloc),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let cell_alloc_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cell_alloc_buf"),
            contents: bytemuck::cast_slice(&init_calloc),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let alloc_cursors_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("alloc_cursors_buf"),
            contents: bytemuck::cast_slice(&[0u32; 4]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let make_zero_buf = |label: &str, size_bytes: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size_bytes,
                usage,
                mapped_at_creation: false,
            })
        };

        let rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let vert_counts_buf = make_zero_buf("vert_counts", (GRID_CELLS * 4) as u64, rw);
        let vert_items_buf = make_zero_buf("vert_items", (GRID_CELLS * BUCKET_CAP * 4) as u64, rw);
        let part_counts_buf = make_zero_buf("part_counts", (GRID_CELLS * 4) as u64, rw);
        let part_items_buf = make_zero_buf("part_items", (GRID_CELLS * BUCKET_CAP * 4) as u64, rw);
        let cell_counters_buf = make_zero_buf("cell_counters", (MAX_CELLS * CELL_COUNTERS_STRIDE * 4) as u64, rw);
        let vert_impulse_buf = make_zero_buf("vert_impulse", (TOTAL_VERTS * 2 * 4) as u64, rw);

        let fluid_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_a"),
            contents: bytemuck::cast_slice(&init_fluid),
            usage: rw,
        });
        let fluid_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_b"),
            contents: bytemuck::cast_slice(&init_fluid),
            usage: rw,
        });
        let fluid_force_buf = make_zero_buf("fluid_force", (FLUID_CELLS * 2 * 4) as u64, rw);
        let pressure_a = make_zero_buf("pressure_a", (FLUID_CELLS * 4) as u64, rw);
        let pressure_b = make_zero_buf("pressure_b", (FLUID_CELLS * 4) as u64, rw);

        let stats_size = std::mem::size_of::<StatsGpu>() as u64;
        let stats_buf = make_zero_buf("stats_buf", stats_size, rw | wgpu::BufferUsages::COPY_SRC);
        let stats_readback = make_zero_buf(
            "stats_readback",
            stats_size,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let cells_readback = make_zero_buf(
            "cells_readback",
            (MAX_CELLS as usize * std::mem::size_of::<Cell>()) as u64,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );

        let common = include_str!("shaders/common.wgsl");
        let load_shader = |label: &str, body: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(format!("{common}\n{body}").into()),
            })
        };

        let grid_sh = load_shader("grid", include_str!("shaders/grid.wgsl"));
        let geom_sh = load_shader("cell_geom", include_str!("shaders/cell_geom.wgsl"));
        let mem_sh = load_shader("membrane_step", include_str!("shaders/membrane_step.wgsl"));
        let pbd_sh = load_shader("membrane_pbd", include_str!("shaders/membrane_pbd.wgsl"));
        let part_sh = load_shader("particle_step", include_str!("shaders/particle_step.wgsl"));
        let life_sh = load_shader("lifecycle", include_str!("shaders/lifecycle.wgsl"));
        let fluid_sh = load_shader("fluid_step", include_str!("shaders/fluid_step.wgsl"));
        let stats_sh = load_shader("stats", include_str!("shaders/stats.wgsl"));

        let u_ent = |b: u32| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let s_ent = |b: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let make_pipe = |label: &str, bgl: &wgpu::BindGroupLayout, module: &wgpu::ShaderModule, entry: &str| {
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

        // 1. Grid BGL
        let bgl_grid = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_grid"),
            entries: &[
                u_ent(0), s_ent(1, true), s_ent(2, true), s_ent(3, false),
                s_ent(4, false), s_ent(5, false), s_ent(6, false), s_ent(7, false),
                s_ent(8, false), s_ent(9, false),
            ],
        });
        let clear_grids_pipe = make_pipe("clear_grids", &bgl_grid, &grid_sh, "clear_grids");
        let insert_verts_pipe = make_pipe("insert_verts", &bgl_grid, &grid_sh, "insert_verts");
        let insert_parts_pipe = make_pipe("insert_parts", &bgl_grid, &grid_sh, "insert_parts");

        // 2. Cell Geom BGL
        let bgl_geom = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_geom"),
            entries: &[
                u_ent(0), s_ent(1, false), s_ent(2, false), s_ent(3, false),
                s_ent(4, true), s_ent(5, true), s_ent(6, true),
            ],
        });
        let cell_geom_pipe = make_pipe("cell_geom", &bgl_geom, &geom_sh, "main");

        // 3. Particle Step BGL
        let bgl_part = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_part"),
            entries: &[
                u_ent(0), s_ent(1, true), s_ent(2, true), s_ent(3, false),
                s_ent(4, false), s_ent(5, false), s_ent(6, true), s_ent(7, true),
                s_ent(8, true), s_ent(9, true), s_ent(10, false), s_ent(11, false),
                s_ent(12, true),
            ],
        });
        let particle_step_pipe = make_pipe("particle_step", &bgl_part, &part_sh, "main");

        // 4. Membrane Step BGL
        let bgl_mem = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_mem"),
            entries: &[
                u_ent(0), s_ent(1, true), s_ent(2, true), s_ent(3, false),
                s_ent(4, true), s_ent(5, true), s_ent(6, false), s_ent(7, true),
                s_ent(8, false),
            ],
        });
        let membrane_step_pipe = make_pipe("membrane_step", &bgl_mem, &mem_sh, "main");

        // 4B. Membrane PBD Inextensible Constraint Projection BGL
        let bgl_pbd = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_pbd"),
            entries: &[u_ent(0), s_ent(1, false), s_ent(2, false)],
        });
        let membrane_pbd_pipe = make_pipe("membrane_pbd", &bgl_pbd, &pbd_sh, "main");

        // 5. Lifecycle BGL
        let bgl_life = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_life"),
            entries: &[
                u_ent(0), s_ent(1, false), s_ent(2, false), s_ent(3, false),
                s_ent(4, false), s_ent(5, false), s_ent(6, false), s_ent(7, false),
            ],
        });
        let cell_lifecycle_pipe = make_pipe("cell_lifecycle", &bgl_life, &life_sh, "cell_lifecycle");
        let rebind_particles_pipe = make_pipe("rebind_particles", &bgl_life, &life_sh, "rebind_particles");

        // 6. Fluid BGL
        let bgl_fluid = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_fluid"),
            entries: &[
                u_ent(0), s_ent(1, true), s_ent(2, false), s_ent(3, false),
                s_ent(4, true), s_ent(5, false),
            ],
        });
        let fluid_advect_pipe = make_pipe("fluid_advect", &bgl_fluid, &fluid_sh, "fluid_advect");
        let fluid_jacobi_pipe = make_pipe("fluid_jacobi", &bgl_fluid, &fluid_sh, "fluid_jacobi");
        let fluid_project_pipe = make_pipe("fluid_project", &bgl_fluid, &fluid_sh, "fluid_project");

        // 7. Stats BGL
        let bgl_stats = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_stats"),
            entries: &[
                u_ent(0), s_ent(1, true), s_ent(2, true), s_ent(3, true),
                s_ent(4, true), s_ent(5, false),
            ],
        });
        let stats_clear_pipe = make_pipe("stats_clear", &bgl_stats, &stats_sh, "stats_clear");
        let stats_cells_pipe = make_pipe("stats_cells", &bgl_stats, &stats_sh, "stats_cells");
        let stats_parts_pipe = make_pipe("stats_parts", &bgl_stats, &stats_sh, "stats_parts");

        let verts_bufs = [verts_a, verts_b];
        let fluid_bufs = [fluid_a, fluid_b];
        let pressure_bufs = [pressure_a, pressure_b];

        let mk_grid_bg = |vp: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_grid"),
                layout: &bgl_grid,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: cells_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: verts_bufs[vp].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: particles_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: vert_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: vert_items_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: part_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: part_items_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: cell_counters_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: part_alloc_buf.as_entire_binding() },
                ],
            })
        };
        let grid_bgs = [mk_grid_bg(0), mk_grid_bg(1)];

        let mk_geom_bg = |vp: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_geom"),
                layout: &bgl_geom,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: cells_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: verts_bufs[vp].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: cell_counters_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: part_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: part_items_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: particles_buf.as_entire_binding() },
                ],
            })
        };
        let cell_geom_bgs = [mk_geom_bg(0), mk_geom_bg(1)];

        let mk_part_bg = |vp: usize, fp: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_part_step"),
                layout: &bgl_part,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: cells_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: verts_bufs[vp].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: particles_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: part_alloc_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: alloc_cursors_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: vert_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: vert_items_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: part_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: part_items_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 10, resource: vert_impulse_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 11, resource: cell_counters_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 12, resource: fluid_bufs[fp].as_entire_binding() },
                ],
            })
        };
        let part_step_bgs = [
            [mk_part_bg(0, 0), mk_part_bg(0, 1)],
            [mk_part_bg(1, 0), mk_part_bg(1, 1)],
        ];

        let mk_mem_bg = |vp: usize, fp: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_mem_step"),
                layout: &bgl_mem,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: cells_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: verts_bufs[vp].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: verts_bufs[1 - vp].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: vert_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: vert_items_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: vert_impulse_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: fluid_bufs[fp].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: fluid_force_buf.as_entire_binding() },
                ],
            })
        };
        let mem_step_bgs = [
            [mk_mem_bg(0, 0), mk_mem_bg(0, 1)],
            [mk_mem_bg(1, 0), mk_mem_bg(1, 1)],
        ];

        let mk_pbd_bg = |vp: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_pbd"),
                layout: &bgl_pbd,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: cells_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: verts_bufs[vp].as_entire_binding() },
                ],
            })
        };
        let mem_pbd_bgs = [mk_pbd_bg(0), mk_pbd_bg(1)];

        let mk_life_bg = |vp: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_life"),
                layout: &bgl_life,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: cells_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: verts_bufs[vp].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: particles_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: part_alloc_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: cell_alloc_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: alloc_cursors_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: cell_counters_buf.as_entire_binding() },
                ],
            })
        };
        let lifecycle_bgs = [mk_life_bg(0), mk_life_bg(1)];

        let mk_fluid_bg = |fin: usize, fout: usize, pin: usize, pout: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_fluid"),
                layout: &bgl_fluid,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: fluid_bufs[fin].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: fluid_bufs[fout].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: fluid_force_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: pressure_bufs[pin].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: pressure_bufs[pout].as_entire_binding() },
                ],
            })
        };
        let fluid_advect_bgs = [mk_fluid_bg(0, 1, 1, 0), mk_fluid_bg(1, 0, 1, 0)];
        let fluid_jacobi_bgs = [
            [mk_fluid_bg(0, 1, 0, 1), mk_fluid_bg(0, 1, 1, 0)],
            [mk_fluid_bg(1, 0, 0, 1), mk_fluid_bg(1, 0, 1, 0)],
        ];
        let fluid_project_bgs = [mk_fluid_bg(0, 1, 1, 0), mk_fluid_bg(1, 0, 1, 0)];

        let stats_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_stats"),
            layout: &bgl_stats,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: cells_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: particles_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: part_alloc_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: alloc_cursors_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: stats_buf.as_entire_binding() },
            ],
        });

        let mut sim = Self {
            params,
            vert_ping: 0,
            fluid_ping: 0,
            seed,
            initial_cells,
            params_buf,
            cells_buf,
            verts_bufs,
            particles_buf,
            part_alloc_buf,
            cell_alloc_buf,
            alloc_cursors_buf,
            _vert_counts_buf: vert_counts_buf,
            _vert_items_buf: vert_items_buf,
            _part_counts_buf: part_counts_buf,
            _part_items_buf: part_items_buf,
            cell_counters_buf,
            vert_impulse_buf,
            fluid_bufs,
            _fluid_force_buf: fluid_force_buf,
            pressure_bufs,
            stats_buf,
            stats_readback,
            cells_readback,
            clear_grids_pipe,
            insert_verts_pipe,
            insert_parts_pipe,
            cell_geom_pipe,
            particle_step_pipe,
            membrane_step_pipe,
            membrane_pbd_pipe,
            cell_lifecycle_pipe,
            rebind_particles_pipe,
            fluid_advect_pipe,
            fluid_jacobi_pipe,
            fluid_project_pipe,
            stats_clear_pipe,
            stats_cells_pipe,
            stats_parts_pipe,
            grid_bgs,
            cell_geom_bgs,
            part_step_bgs,
            mem_step_bgs,
            mem_pbd_bgs,
            lifecycle_bgs,
            fluid_advect_bgs,
            fluid_jacobi_bgs,
            fluid_project_bgs,
            stats_bg,
            last_stats: SimStats::default(),
        };
        sim.last_stats = sim.read_stats(device, queue, true);
        sim
    }

    pub fn cells_buffer(&self) -> &wgpu::Buffer { &self.cells_buf }
    pub fn verts_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer) { (&self.verts_bufs[0], &self.verts_bufs[1]) }
    pub fn particles_buffer(&self) -> &wgpu::Buffer { &self.particles_buf }
    pub fn part_alloc_buffer(&self) -> &wgpu::Buffer { &self.part_alloc_buf }
    pub fn fluid_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer) { (&self.fluid_bufs[0], &self.fluid_bufs[1]) }

    fn build_initial_dish(
        initial_cells: u32,
        seed: u64,
    ) -> (Vec<Cell>, Vec<MembraneVert>, Vec<Particle>, Vec<u32>, Vec<u32>, Vec<[f32; 4]>) {
        let mut rng = StdRng::seed_from_u64(seed);
        let n_cells = initial_cells.clamp(24, MAX_CELLS / 2);

        let mut cells = vec![Cell::zeroed(); MAX_CELLS as usize];
        let mut verts = vec![MembraneVert::zeroed(); TOTAL_VERTS as usize];
        let mut parts = vec![Particle::zeroed(); MAX_PARTICLES as usize];
        let mut palloc = vec![0u32; MAX_PARTICLES as usize];
        let mut calloc = vec![0u32; MAX_CELLS as usize];

        for v in &mut verts {
            v.cell_id = INVALID_ID;
            v.adhesion_partner = INVALID_ID;
            v.contact_cell = INVALID_ID;
        }
        for p in &mut parts {
            p.host_cell = INVALID_ID;
            p.link_idx = INVALID_ID;
        }

        let mut p_cursor = 0usize;
        let mut placed: Vec<[f32; 2]> = Vec::with_capacity(n_cells as usize);

        // Seed diverse soft-body protocells using ONE unified continuous DNA space (zero hardcoded types!)
        for cid in 0..n_cells {
            // Find non-overlapping spot inside circular Petri dish
            let mut cx = DISH_CENTER[0];
            let mut cy = DISH_CENTER[1];
            for _ in 0..64 {
                let r = rng.gen::<f32>().sqrt() * (DISH_RADIUS - 48.0);
                let a = rng.gen::<f32>() * std::f32::consts::TAU;
                let tx = DISH_CENTER[0] + a.cos() * r;
                let ty = DISH_CENTER[1] + a.sin() * r;
                let ok = placed.iter().all(|q| {
                    let dx = tx - q[0];
                    let dy = ty - q[1];
                    dx * dx + dy * dy > 26.0 * 26.0
                });
                if ok {
                    cx = tx;
                    cy = ty;
                    break;
                }
            }
            placed.push([cx, cy]);

            // Continuous random expression genome (natural diversity for evolution to act upon!)
            let e_pig: f32 = rng.gen_range(0.08..0.92);
            let e_enz: f32 = rng.gen_range(0.08..0.85);
            let e_fib: f32 = rng.gen_range(0.08..0.88);
            let e_por: f32 = rng.gen_range(0.12..0.65);
            let e_sum = e_pig + e_enz + e_fib + e_por;

            let adhesion: f32 = rng.gen_range(0.05..0.92);
            let stiff: f32 = rng.gen_range(0.18..0.88);
            let turgor: f32 = rng.gen_range(0.84..1.22);
            let div_verts: f32 = rng.gen_range(24.0..34.0);

            let ring_n: u32 = rng.gen_range(19..=24);
            let eq_r = (ring_n as f32 * 2.6) / std::f32::consts::TAU;
            let z_depth: f32 = rng.gen_range(0.26..0.74);
            let pol_ang: f32 = rng.gen::<f32>() * std::f32::consts::TAU;

            let base_v = (cid * MAX_VERTS) as usize;
            for k in 0..ring_n {
                let ang = (k as f32 / ring_n as f32) * std::f32::consts::TAU;
                // Slight organic initial asymmetry so cells never start as sterile mathematical circles
                let wobble = 1.0 + 0.08 * (ang * 2.0 + pol_ang).sin() + 0.05 * (ang * 3.0 - pol_ang).cos();
                let rr = eq_r * wobble;
                let nx = ang.cos();
                let ny = ang.sin();
                verts[base_v + k as usize] = MembraneVert {
                    pos: [cx + nx * rr, cy + ny * rr],
                    vel: [0.0, 0.0],
                    normal: [nx, ny],
                    rest_len: 2.6,
                    pore_flag: if rng.gen::<f32>() < (0.2 + (e_por / e_sum) * 0.8) { 1.0 } else { 0.0 },
                    adhesion_partner: INVALID_ID,
                    cell_id: cid,
                    local_idx: k,
                    contact_cell: INVALID_ID,
                };
            }

            cells[cid as usize] = Cell {
                centroid: [cx, cy],
                vel: [0.0, 0.0],
                area: std::f32::consts::PI * eq_r * eq_r,
                target_area: std::f32::consts::PI * eq_r * eq_r * turgor,
                perimeter: ring_n as f32 * 2.6,
                integrity: rng.gen_range(0.82..1.0),
                polarity: [pol_ang.cos(), pol_ang.sin()],
                z_depth,
                age: rng.gen_range(0.0..20.0),
                alive: 1,
                ring_n,
                generation: 1,
                lineage_id: cid + 1,
                pinch_a: 0,
                pinch_b: ring_n / 2,
                pinch_t: 0.0,
                metabolic_flash: 0.2,
                dna_expr: [e_pig, e_enz, e_fib, e_por],
                dna_mech: [adhesion, stiff, turgor, div_verts],
                dna_behav: [
                    rng.gen_range(-0.9..0.9),
                    rng.gen_range(-0.4..0.4),
                    rng.gen_range(0.2..0.95),
                    rng.gen_range(0.06..0.18),
                ],
                counts_a: [0; 4],
                counts_b: [0; 4],
                split_child: INVALID_ID,
                split_axis_x: 1.0,
                split_axis_y: 0.0,
                split_mid_dot: 0.0,
            };
            calloc[cid as usize] = 1;

            // 1. Seed real coiled DNA chromatin strand (6 linked beads) inside the cell!
            let dna_start = p_cursor;
            let dna_len = 6usize;
            for d in 0..dna_len {
                if p_cursor >= MAX_PARTICLES as usize { break; }
                let da = (d as f32 / dna_len as f32) * std::f32::consts::TAU + pol_ang;
                let dr = 1.6 + (d as f32) * 0.25;
                let next_link = if d + 1 < dna_len { (dna_start + d + 1) as u32 } else { INVALID_ID };
                parts[p_cursor] = Particle {
                    pos: [cx + da.cos() * dr, cy + da.sin() * dr],
                    vel: [0.0, 0.0],
                    kind: KIND_DNA,
                    host_cell: cid,
                    link_idx: next_link,
                    flags: 0,
                    charge: 0.0,
                    phase: rng.gen::<f32>() * std::f32::consts::TAU,
                    z_offset: rng.gen_range(-0.1..0.1),
                    aux: 0.85,
                };
                palloc[p_cursor] = 1;
                p_cursor += 1;
            }

            // 2. Seed real physical internal machinery drawn strictly from continuous dna_expr!
            let w_org = e_pig + e_enz + e_fib;
            let n_org = rng.gen_range(16..=22);
            for _ in 0..n_org {
                if p_cursor >= MAX_PARTICLES as usize { break; }
                let a = rng.gen::<f32>() * std::f32::consts::TAU;
                let r = rng.gen::<f32>().sqrt() * (eq_r * 0.72);
                let pick = rng.gen::<f32>() * w_org;
                let (kind, link) = if pick < e_pig {
                    (KIND_PIGMENT, INVALID_ID)
                } else if pick < e_pig + e_enz {
                    (KIND_ENZYME, INVALID_ID)
                } else {
                    (KIND_FIBER, rng.gen_range(0..ring_n))
                };
                parts[p_cursor] = Particle {
                    pos: [cx + a.cos() * r, cy + a.sin() * r],
                    vel: [0.0, 0.0],
                    kind,
                    host_cell: cid,
                    link_idx: link,
                    flags: 0,
                    charge: rng.gen_range(0.1..0.8),
                    phase: rng.gen::<f32>() * std::f32::consts::TAU,
                    z_offset: rng.gen_range(-0.15..0.15),
                    aux: 0.75,
                };
                palloc[p_cursor] = 1;
                p_cursor += 1;
            }

            // 3. Seed starter internal ATP & Monomers so metabolism kicks off immediately
            for m in 0..7 {
                if p_cursor >= MAX_PARTICLES as usize { break; }
                let a = rng.gen::<f32>() * std::f32::consts::TAU;
                let r = rng.gen::<f32>().sqrt() * (eq_r * 0.65);
                let kind = if m < 4 { KIND_ATP } else { KIND_MONOMER };
                parts[p_cursor] = Particle {
                    pos: [cx + a.cos() * r, cy + a.sin() * r],
                    vel: [0.0, 0.0],
                    kind,
                    host_cell: cid,
                    link_idx: INVALID_ID,
                    flags: 0,
                    charge: 0.95,
                    phase: rng.gen::<f32>() * std::f32::consts::TAU,
                    z_offset: rng.gen_range(-0.1..0.1),
                    aux: 0.7,
                };
                palloc[p_cursor] = 1;
                p_cursor += 1;
            }
        }

        // 4. Seed ~26,000 free water Monomers + Organic Floc clouds inside the circular Petri dish!
        let mut org_clusters = Vec::new();
        for _ in 0..38 {
            let r = rng.gen::<f32>().sqrt() * (DISH_RADIUS - 85.0);
            let a = rng.gen::<f32>() * std::f32::consts::TAU;
            org_clusters.push([DISH_CENTER[0] + a.cos() * r, DISH_CENTER[1] + a.sin() * r]);
        }

        let target_water = 26_000usize;
        for i in 0..target_water {
            if p_cursor >= MAX_PARTICLES as usize { break; }
            let is_org = i < 6_500;
            let (px, py) = if is_org && rng.gen::<f32>() < 0.75 {
                let c = org_clusters[rng.gen_range(0..org_clusters.len())];
                let a = rng.gen::<f32>() * std::f32::consts::TAU;
                let rr = rng.gen::<f32>().sqrt() * 68.0;
                let mut x = c[0] + a.cos() * rr;
                let mut y = c[1] + a.sin() * rr;
                let dx = x - DISH_CENTER[0];
                let dy = y - DISH_CENTER[1];
                let dd = (dx * dx + dy * dy).sqrt();
                if dd > DISH_RADIUS - 18.0 {
                    let sc = (DISH_RADIUS - 18.0) / dd;
                    x = DISH_CENTER[0] + dx * sc;
                    y = DISH_CENTER[1] + dy * sc;
                }
                (x, y)
            } else {
                let r = rng.gen::<f32>().sqrt() * (DISH_RADIUS - 18.0);
                let a = rng.gen::<f32>() * std::f32::consts::TAU;
                (DISH_CENTER[0] + a.cos() * r, DISH_CENTER[1] + a.sin() * r)
            };

            parts[p_cursor] = Particle {
                pos: [px, py],
                vel: [rng.gen_range(-0.4..0.4), rng.gen_range(-0.4..0.4)],
                kind: if is_org { KIND_ORGANIC } else { KIND_MONOMER },
                host_cell: INVALID_ID,
                link_idx: INVALID_ID,
                flags: 0,
                charge: 0.0,
                phase: rng.gen::<f32>() * std::f32::consts::TAU,
                z_offset: rng.gen_range(0.05..0.95),
                aux: if is_org { 0.72 } else { 0.5 },
            };
            palloc[p_cursor] = 1;
            p_cursor += 1;
        }

        // Gentle initial swirl in the circular Petri dish fluid
        let mut init_fluid = vec![[0.0f32; 4]; FLUID_CELLS as usize];
        let cell_w = WORLD_SIZE / FLUID_RES as f32;
        for gy in 0..FLUID_RES {
            for gx in 0..FLUID_RES {
                let wx = (gx as f32 + 0.5) * cell_w - DISH_CENTER[0];
                let wy = (gy as f32 + 0.5) * cell_w - DISH_CENTER[1];
                let r = (wx * wx + wy * wy).sqrt();
                if r < DISH_RADIUS - 20.0 && r > 1.0 {
                    let s = (1.0 - r / DISH_RADIUS) * 0.85;
                    init_fluid[(gy * FLUID_RES + gx) as usize] = [(-wy / r) * s, (wx / r) * s, 0.0, s];
                }
            }
        }

        (cells, verts, parts, palloc, calloc, init_fluid)
    }

    pub fn reset(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, initial_cells: u32, seed: u64) {
        self.initial_cells = initial_cells;
        self.seed = seed;
        self.params.tick = 0;
        self.params.time = 0.0;
        self.params.selected_cell = INVALID_ID;
        self.params.selected_lineage = INVALID_ID;
        self.vert_ping = 0;
        self.fluid_ping = 0;

        let (init_cells, init_verts, init_parts, init_palloc, init_calloc, init_fluid) =
            Self::build_initial_dish(initial_cells, seed);

        queue.write_buffer(&self.cells_buf, 0, bytemuck::cast_slice(&init_cells));
        queue.write_buffer(&self.verts_bufs[0], 0, bytemuck::cast_slice(&init_verts));
        queue.write_buffer(&self.verts_bufs[1], 0, bytemuck::cast_slice(&init_verts));
        queue.write_buffer(&self.particles_buf, 0, bytemuck::cast_slice(&init_parts));
        queue.write_buffer(&self.part_alloc_buf, 0, bytemuck::cast_slice(&init_palloc));
        queue.write_buffer(&self.cell_alloc_buf, 0, bytemuck::cast_slice(&init_calloc));
        queue.write_buffer(&self.alloc_cursors_buf, 0, bytemuck::cast_slice(&[0u32; 4]));
        queue.write_buffer(&self.cell_counters_buf, 0, &vec![0u8; (MAX_CELLS * CELL_COUNTERS_STRIDE * 4) as usize]);
        queue.write_buffer(&self.vert_impulse_buf, 0, &vec![0u8; (TOTAL_VERTS * 2 * 4) as usize]);
        queue.write_buffer(&self.fluid_bufs[0], 0, bytemuck::cast_slice(&init_fluid));
        queue.write_buffer(&self.fluid_bufs[1], 0, bytemuck::cast_slice(&init_fluid));
        queue.write_buffer(&self.pressure_bufs[0], 0, &vec![0u8; (FLUID_CELLS * 4) as usize]);
        queue.write_buffer(&self.pressure_bufs[1], 0, &vec![0u8; (FLUID_CELLS * 4) as usize]);

        self.last_stats = self.read_stats(device, queue, true);
    }

    pub fn step_batch(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, steps: u32) {
        if steps == 0 { return; }
        for _ in 0..steps {
            self.params.tick += 1;
            self.params.time += self.params.dt;
            queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));

            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sim_tick"),
            });

            let vp = self.vert_ping;
            let fp = self.fluid_ping;
            let fluid_adv = 1 - fp;

            // 1. Clear spatial hash grids & counters
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&self.clear_grids_pipe);
                cp.set_bind_group(0, &self.grid_bgs[vp], &[]);
                cp.dispatch_workgroups((GRID_CELLS.max(MAX_CELLS * CELL_COUNTERS_STRIDE) + 255) / 256, 1, 1);

                // 2. Insert membrane vertices & reconcile/insert sub-cellular particles
                cp.set_pipeline(&self.insert_verts_pipe);
                cp.dispatch_workgroups((TOTAL_VERTS + 255) / 256, 1, 1);

                cp.set_pipeline(&self.insert_parts_pipe);
                cp.dispatch_workgroups((MAX_PARTICLES + 255) / 256, 1, 1);

                // 3. Per-cell exact polygon geometry, osmotic turgor, polarity & triggers
                cp.set_pipeline(&self.cell_geom_pipe);
                cp.set_bind_group(0, &self.cell_geom_bgs[vp], &[]);
                cp.dispatch_workgroups((MAX_CELLS + 63) / 64, 1, 1);

                // 4. Sub-cellular particles: metabolism, organelles, fibers, containment & uptake
                cp.set_pipeline(&self.particle_step_pipe);
                cp.set_bind_group(0, &self.part_step_bgs[vp][fp], &[]);
                cp.dispatch_workgroups((MAX_PARTICLES + 255) / 256, 1, 1);

                // 5. Soft-body membrane vertices (reads vp -> writes 1 - vp)
                cp.set_pipeline(&self.membrane_step_pipe);
                cp.set_bind_group(0, &self.mem_step_bgs[vp][fp], &[]);
                cp.dispatch_workgroups((TOTAL_VERTS + 255) / 256, 1, 1);
            }

            let next_vp = 1 - vp;
            self.vert_ping = next_vp;

            // 6. PBD Inextensible Lipid Bilayer Projection + Lifecycle + daughter rebind
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&self.membrane_pbd_pipe);
                cp.set_bind_group(0, &self.mem_pbd_bgs[next_vp], &[]);
                cp.dispatch_workgroups((MAX_CELLS + 63) / 64, 1, 1);

                cp.set_pipeline(&self.cell_lifecycle_pipe);
                cp.set_bind_group(0, &self.lifecycle_bgs[next_vp], &[]);
                cp.dispatch_workgroups((MAX_CELLS + 63) / 64, 1, 1);

                cp.set_pipeline(&self.rebind_particles_pipe);
                cp.set_bind_group(0, &self.lifecycle_bgs[next_vp], &[]);
                cp.dispatch_workgroups((MAX_PARTICLES + 255) / 256, 1, 1);

                // 7. Incompressible 2D micro-fluid solver (advect + 7 Jacobi iterations + project)
                let fwg = (FLUID_RES + 15) / 16;
                cp.set_pipeline(&self.fluid_advect_pipe);
                cp.set_bind_group(0, &self.fluid_advect_bgs[fp], &[]);
                cp.dispatch_workgroups(fwg, fwg, 1);

                cp.set_pipeline(&self.fluid_jacobi_pipe);
                // 3 pairs + 1 = 7 iterations -> lands cleanly in pressure_b (index 1)
                for _ in 0..3 {
                    cp.set_bind_group(0, &self.fluid_jacobi_bgs[fluid_adv][0], &[]);
                    cp.dispatch_workgroups(fwg, fwg, 1);
                    cp.set_bind_group(0, &self.fluid_jacobi_bgs[fluid_adv][1], &[]);
                    cp.dispatch_workgroups(fwg, fwg, 1);
                }
                cp.set_bind_group(0, &self.fluid_jacobi_bgs[fluid_adv][0], &[]);
                cp.dispatch_workgroups(fwg, fwg, 1);

                cp.set_pipeline(&self.fluid_project_pipe);
                cp.set_bind_group(0, &self.fluid_project_bgs[fluid_adv], &[]);
                cp.dispatch_workgroups(fwg, fwg, 1);
            }
            // Note: fluid_project wrote from fluid_adv back into fp, so fluid_ping stays fp!
            queue.submit(Some(enc.finish()));
        }
    }

    pub fn read_stats(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, blocking: bool) -> SimStats {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("stats_enc"),
        });
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_bind_group(0, &self.stats_bg, &[]);
            cp.set_pipeline(&self.stats_clear_pipe);
            cp.dispatch_workgroups(1, 1, 1);
            cp.set_pipeline(&self.stats_cells_pipe);
            cp.dispatch_workgroups((MAX_CELLS + 63) / 64, 1, 1);
            cp.set_pipeline(&self.stats_parts_pipe);
            cp.dispatch_workgroups((MAX_PARTICLES + 255) / 256, 1, 1);
        }
        enc.copy_buffer_to_buffer(
            &self.stats_buf,
            0,
            &self.stats_readback,
            0,
            std::mem::size_of::<StatsGpu>() as u64,
        );
        queue.submit(Some(enc.finish()));

        if blocking {
            let slice = self.stats_readback.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            device.poll(wgpu::Maintain::Wait);
            if rx.recv().ok().and_then(|r| r.ok()).is_some() {
                let data = slice.get_mapped_range();
                let gpu: StatsGpu = *bytemuck::from_bytes(&data);
                drop(data);
                self.stats_readback.unmap();
                self.last_stats = SimStats::from(gpu);
            }
        }
        self.last_stats
    }

    pub fn read_all_cells(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<Cell> {
        let size = (MAX_CELLS as usize * std::mem::size_of::<Cell>()) as u64;
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.cells_buf, 0, &self.cells_readback, 0, size);
        queue.submit(Some(enc.finish()));

        let slice = self.cells_readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::Maintain::Wait);
        let mut out = vec![Cell::zeroed(); MAX_CELLS as usize];
        if rx.recv().ok().and_then(|r| r.ok()).is_some() {
            let data = slice.get_mapped_range();
            let slice_cells: &[Cell] = bytemuck::cast_slice(&data);
            out.copy_from_slice(slice_cells);
            drop(data);
            self.cells_readback.unmap();
        }
        out
    }

    pub fn pick_cell_at(&self, device: &wgpu::Device, queue: &wgpu::Queue, wx: f32, wy: f32) -> Option<(u32, Cell)> {
        let cells = self.read_all_cells(device, queue);
        let mut best: Option<(u32, Cell, f32)> = None;
        for (i, c) in cells.iter().enumerate() {
            if c.alive != 1 && c.alive != 2 { continue; }
            let dx = c.centroid[0] - wx;
            let dy = c.centroid[1] - wy;
            let d2 = dx * dx + dy * dy;
            let r = (c.area / std::f32::consts::PI).sqrt().max(7.0) * 1.35;
            if d2 <= r * r {
                if best.map_or(true, |b| d2 < b.2) {
                    best = Some((i as u32, *c, d2));
                }
            }
        }
        best.map(|(id, c, _)| (id, c))
    }

    /// Finds the richest adhered multicellular cluster (or dividing/dense group) away from the dish edge.
    pub fn find_featured_cluster(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<([f32; 2], u32, u32)> {
        let cells = self.read_all_cells(device, queue);
        let mut best_score = 0.0f32;
        let mut best_pos = DISH_CENTER;
        let mut best_count = 0u32;
        let mut best_lin = 0u32;

        for (i, c) in cells.iter().enumerate() {
            if c.alive != 1 && c.alive != 2 { continue; }
            let dx = c.centroid[0] - DISH_CENTER[0];
            let dy = c.centroid[1] - DISH_CENTER[1];
            let dist_c = (dx * dx + dy * dy).sqrt();
            if dist_c > DISH_RADIUS - 130.0 { continue; }

            let mut local_n = 0u32;
            let mut local_adh = 0u32;
            let mut local_div = 0u32;
            let mut sum_x = 0.0f32;
            let mut sum_y = 0.0f32;
            for (j, o) in cells.iter().enumerate() {
                if o.alive != 1 && o.alive != 2 { continue; }
                let ddx = o.centroid[0] - c.centroid[0];
                let ddy = o.centroid[1] - c.centroid[1];
                if ddx * ddx + ddy * ddy < 72.0 * 72.0 {
                    local_n += 1;
                    if o.counts_b[3] > 0 { local_adh += 1; }
                    if o.alive == 2 { local_div += 1; }
                    sum_x += o.centroid[0];
                    sum_y += o.centroid[1];
                    let _ = (i, j);
                }
            }
            let score = local_n as f32 * 2.0 + local_adh as f32 * 4.5 + local_div as f32 * 5.0 + (c.counts_a[0] + c.counts_a[1] + c.counts_a[2]) as f32 * 0.15;
            if score > best_score {
                best_score = score;
                best_pos = [sum_x / local_n.max(1) as f32, sum_y / local_n.max(1) as f32];
                best_count = local_n;
                best_lin = c.lineage_id;
            }
        }
        if best_count > 0 {
            Some((best_pos, best_count, best_lin))
        } else {
            None
        }
    }
}
