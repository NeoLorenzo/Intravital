use crate::types::*;
use bytemuck::Zeroable;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use wgpu::util::DeviceExt;

const MAX_BATCH_STEPS: u32 = 64;

pub struct Simulation {
    pub params: SimParams,
    params_stride: u32,
    params_buf: wgpu::Buffer,

    // Double-buffered cells, tissue bonds, chemical fields, and 2D micro-fluid velocity
    cells_a: wgpu::Buffer,
    cells_b: wgpu::Buffer,
    bonds_a: wgpu::Buffer,
    bonds_b: wgpu::Buffer,
    genomes: wgpu::Buffer,
    fields_a: wgpu::Buffer,
    fields_b: wgpu::Buffer,
    field_delta: wgpu::Buffer,
    fluid_a: wgpu::Buffer,
    fluid_b: wgpu::Buffer,
    _fluid_mid: wgpu::Buffer,
    fluid_delta: wgpu::Buffer,
    pressure_a: wgpu::Buffer,
    pressure_b: wgpu::Buffer,
    _bond_proposals: wgpu::Buffer,

    // Spatial hash grid buffers
    _grid_counts: wgpu::Buffer,
    _grid_offsets: wgpu::Buffer,
    _grid_block_sums: wgpu::Buffer,
    _grid_cursors: wgpu::Buffer,
    _sorted_indices: wgpu::Buffer,

    // Lock-free allocator & stats
    free_list: wgpu::Buffer,
    free_top: wgpu::Buffer,
    stats_buf: wgpu::Buffer,
    stats_staging: wgpu::Buffer,

    // Compute pipelines
    p_grid_clear: wgpu::ComputePipeline,
    p_grid_count: wgpu::ComputePipeline,
    p_scan_blocks: wgpu::ComputePipeline,
    p_scan_block_sums: wgpu::ComputePipeline,
    p_scan_add_offsets: wgpu::ComputePipeline,
    p_grid_scatter: wgpu::ComputePipeline,
    p_sim_step: wgpu::ComputePipeline,
    p_reclaim_dead: wgpu::ComputePipeline,
    p_spawn_mitosis: wgpu::ComputePipeline,
    p_clamp_free_top: wgpu::ComputePipeline,
    p_bond_propose: wgpu::ComputePipeline,
    p_bond_accept: wgpu::ComputePipeline,
    p_fluid_advect: wgpu::ComputePipeline,
    p_fluid_jacobi: wgpu::ComputePipeline,
    p_fluid_project: wgpu::ComputePipeline,
    p_field_step: wgpu::ComputePipeline,
    p_stats_clear: wgpu::ComputePipeline,
    p_stats_clear_events: wgpu::ComputePipeline,
    p_stats_reduce_cells: wgpu::ComputePipeline,
    p_stats_reduce_fields: wgpu::ComputePipeline,

    // Ping-pong bind groups
    bg_grid: [wgpu::BindGroup; 2],
    bg_sim: [wgpu::BindGroup; 2],
    bg_lifecycle: [wgpu::BindGroup; 2],
    bg_bonds: [wgpu::BindGroup; 2],
    bg_fluid_advect: [wgpu::BindGroup; 2],  // fluid_a/b -> fluid_mid, pressure_a -> pressure_b
    bg_fluid_jacobi: [wgpu::BindGroup; 2],  // reads fluid_mid; pings pressure_b <-> pressure_a
    bg_fluid_project: [wgpu::BindGroup; 2], // reads fluid_mid + pressure_b -> writes fluid_b/a
    bg_field: [wgpu::BindGroup; 2],
    bg_stats: [wgpu::BindGroup; 2],

    pub ping: usize,
    pub initial_count: u32,
}

impl Simulation {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, initial_count: u32, seed: u64) -> Self {
        let initial_count = initial_count.min(MAX_CELLS - 1024);
        let align = device.limits().min_uniform_buffer_offset_alignment.max(256);
        let params_size = std::mem::size_of::<SimParams>() as u32;
        let params_stride = ((params_size + align - 1) / align) * align;

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sim_params_ring"),
            size: (params_stride * MAX_BATCH_STEPS) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (init_cells, init_genomes, init_bonds, init_free_list, init_free_top) =
            Self::generate_primordial_soup(initial_count, seed);
        let init_fields = Self::generate_initial_fields();
        let init_fluid = vec![[0.0f32; 2]; FLUID_CELLS as usize];

        let cells_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cells_a"),
            contents: bytemuck::cast_slice(&init_cells),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let cells_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cells_b"),
            contents: bytemuck::cast_slice(&init_cells),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let bonds_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bonds_a"),
            contents: bytemuck::cast_slice(&init_bonds),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let bonds_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bonds_b"),
            contents: bytemuck::cast_slice(&init_bonds),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let genomes = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("genomes"),
            contents: bytemuck::cast_slice(&init_genomes),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let fields_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fields_a"),
            contents: bytemuck::cast_slice(&init_fields),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let fields_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fields_b"),
            contents: bytemuck::cast_slice(&init_fields),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let field_delta = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("field_delta"),
            size: (FIELD_CELLS as u64) * 4 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let fluid_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_a"),
            contents: bytemuck::cast_slice(&init_fluid),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let fluid_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_b"),
            contents: bytemuck::cast_slice(&init_fluid),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let fluid_mid = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_mid"),
            contents: bytemuck::cast_slice(&init_fluid),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let fluid_delta = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_delta"),
            size: (FLUID_CELLS as u64) * 2 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let init_pressure = vec![0.0f32; FLUID_CELLS as usize];
        let pressure_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pressure_a"),
            contents: bytemuck::cast_slice(&init_pressure),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let pressure_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pressure_b"),
            contents: bytemuck::cast_slice(&init_pressure),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let bond_proposals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bond_proposals"),
            size: (MAX_CELLS as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let grid_counts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grid_counts"),
            size: (GRID_CELLS as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let grid_offsets = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grid_offsets"),
            size: (GRID_CELLS as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let grid_block_sums = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grid_block_sums"),
            size: (GRID_BLOCKS as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let grid_cursors = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grid_cursors"),
            size: (GRID_CELLS as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let sorted_indices = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sorted_indices"),
            size: (MAX_CELLS as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let free_list = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("free_list"),
            contents: bytemuck::cast_slice(&init_free_list),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let free_top = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("free_top"),
            contents: bytemuck::bytes_of(&init_free_top),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let zero_stats = StatsGpu::default();
        let stats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("stats_buf"),
            contents: bytemuck::bytes_of(&zero_stats),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let stats_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stats_staging"),
            size: std::mem::size_of::<StatsGpu>() as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let common = include_str!("shaders/common.wgsl");
        let grid_src = format!("{common}\n{}", include_str!("shaders/grid.wgsl"));
        let sim_src = format!("{common}\n{}", include_str!("shaders/sim_step.wgsl"));
        let life_src = format!("{common}\n{}", include_str!("shaders/lifecycle.wgsl"));
        let bonds_src = format!("{common}\n{}", include_str!("shaders/bonds.wgsl"));
        let fluid_src = format!("{common}\n{}", include_str!("shaders/fluid_step.wgsl"));
        let field_src = format!("{common}\n{}", include_str!("shaders/field_step.wgsl"));
        let stats_src = format!("{common}\n{}", include_str!("shaders/stats.wgsl"));

        let sm_grid = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("grid_shader"),
            source: wgpu::ShaderSource::Wgsl(grid_src.into()),
        });
        let sm_sim = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sim_step_shader"),
            source: wgpu::ShaderSource::Wgsl(sim_src.into()),
        });
        let sm_life = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lifecycle_shader"),
            source: wgpu::ShaderSource::Wgsl(life_src.into()),
        });
        let sm_bonds = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bonds_shader"),
            source: wgpu::ShaderSource::Wgsl(bonds_src.into()),
        });
        let sm_fluid = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fluid_step_shader"),
            source: wgpu::ShaderSource::Wgsl(fluid_src.into()),
        });
        let sm_field = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("field_step_shader"),
            source: wgpu::ShaderSource::Wgsl(field_src.into()),
        });
        let sm_stats = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("stats_shader"),
            source: wgpu::ShaderSource::Wgsl(stats_src.into()),
        });

        let dyn_uniform = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(params_size as u64),
            },
            count: None,
        };
        let storage_ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_rw = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bgl_grid = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_grid"),
            entries: &[
                dyn_uniform(0),
                storage_ro(1),
                storage_rw(2),
                storage_rw(3),
                storage_rw(4),
                storage_rw(5),
                storage_rw(6),
            ],
        });
        let bgl_sim = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_sim"),
            entries: &[
                dyn_uniform(0),
                storage_ro(1),
                storage_rw(2),
                storage_ro(3),
                storage_ro(4),
                storage_rw(5),
                storage_ro(6),
                storage_rw(7),
                storage_ro(8),
                storage_rw(9),
                storage_ro(10),
                storage_ro(11),
                storage_ro(12),
            ],
        });
        let bgl_life = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_life"),
            entries: &[
                dyn_uniform(0),
                storage_rw(1),
                storage_rw(2),
                storage_rw(3),
                storage_rw(4),
                storage_rw(5),
                storage_rw(6),
            ],
        });
        let bgl_bonds = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_bonds"),
            entries: &[
                dyn_uniform(0),
                storage_ro(1),
                storage_ro(2),
                storage_rw(3),
                storage_rw(4),
                storage_ro(5),
                storage_ro(6),
                storage_ro(7),
            ],
        });
        let bgl_fluid = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_fluid"),
            entries: &[
                dyn_uniform(0),
                storage_ro(1),
                storage_rw(2),
                storage_rw(3),
                storage_ro(4),
                storage_rw(5),
            ],
        });
        let bgl_field = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_field"),
            entries: &[
                dyn_uniform(0),
                storage_ro(1),
                storage_rw(2),
                storage_rw(3),
                storage_ro(4),
            ],
        });
        let bgl_stats = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_stats"),
            entries: &[
                dyn_uniform(0),
                storage_ro(1),
                storage_ro(2),
                storage_ro(3),
                storage_rw(4),
            ],
        });

        let make_pipe = |label: &str,
                         bgl: &wgpu::BindGroupLayout,
                         module: &wgpu::ShaderModule,
                         entry: &str| {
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

        let p_grid_clear = make_pipe("grid_clear", &bgl_grid, &sm_grid, "grid_clear");
        let p_grid_count = make_pipe("grid_count", &bgl_grid, &sm_grid, "grid_count");
        let p_scan_blocks = make_pipe("scan_blocks", &bgl_grid, &sm_grid, "scan_blocks");
        let p_scan_block_sums =
            make_pipe("scan_block_sums", &bgl_grid, &sm_grid, "scan_block_sums");
        let p_scan_add_offsets =
            make_pipe("scan_add_offsets", &bgl_grid, &sm_grid, "scan_add_offsets");
        let p_grid_scatter = make_pipe("grid_scatter", &bgl_grid, &sm_grid, "grid_scatter");

        let p_sim_step = make_pipe("sim_step", &bgl_sim, &sm_sim, "sim_step");
        let p_reclaim_dead = make_pipe("reclaim_dead", &bgl_life, &sm_life, "reclaim_dead");
        let p_spawn_mitosis = make_pipe("spawn_mitosis", &bgl_life, &sm_life, "spawn_mitosis");
        let p_clamp_free_top = make_pipe("clamp_free_top", &bgl_life, &sm_life, "clamp_free_top");
        let p_bond_propose = make_pipe("bond_propose", &bgl_bonds, &sm_bonds, "bond_propose");
        let p_bond_accept = make_pipe("bond_accept", &bgl_bonds, &sm_bonds, "bond_accept");
        let p_fluid_advect = make_pipe("fluid_advect", &bgl_fluid, &sm_fluid, "fluid_advect");
        let p_fluid_jacobi = make_pipe("fluid_jacobi", &bgl_fluid, &sm_fluid, "fluid_jacobi");
        let p_fluid_project = make_pipe("fluid_project", &bgl_fluid, &sm_fluid, "fluid_project");
        let p_field_step = make_pipe("field_step", &bgl_field, &sm_field, "field_step");
        let p_stats_clear = make_pipe("stats_clear", &bgl_stats, &sm_stats, "stats_clear");
        let p_stats_clear_events = make_pipe(
            "stats_clear_events",
            &bgl_stats,
            &sm_stats,
            "stats_clear_events",
        );
        let p_stats_reduce_cells = make_pipe(
            "stats_reduce_cells",
            &bgl_stats,
            &sm_stats,
            "stats_reduce_cells",
        );
        let p_stats_reduce_fields = make_pipe(
            "stats_reduce_fields",
            &bgl_stats,
            &sm_stats,
            "stats_reduce_fields",
        );

        let params_binding = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &params_buf,
            offset: 0,
            size: wgpu::BufferSize::new(params_size as u64),
        });

        let make_bg_grid = |cells_in: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_grid"),
                layout: &bgl_grid,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_binding.clone() },
                    wgpu::BindGroupEntry { binding: 1, resource: cells_in.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: grid_counts.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: grid_offsets.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: grid_block_sums.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: grid_cursors.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: sorted_indices.as_entire_binding() },
                ],
            })
        };

        let make_bg_sim = |cells_in: &wgpu::Buffer,
                           cells_out: &wgpu::Buffer,
                           bonds_in: &wgpu::Buffer,
                           bonds_out: &wgpu::Buffer,
                           fields_in: &wgpu::Buffer,
                           fluid_in: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_sim"),
                layout: &bgl_sim,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_binding.clone() },
                    wgpu::BindGroupEntry { binding: 1, resource: cells_in.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: cells_out.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: genomes.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: bonds_in.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: bonds_out.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: fields_in.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: field_delta.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: fluid_in.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: fluid_delta.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 10, resource: grid_offsets.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 11, resource: grid_counts.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 12, resource: sorted_indices.as_entire_binding() },
                ],
            })
        };

        let make_bg_life = |cells_out: &wgpu::Buffer, bonds_out: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_life"),
                layout: &bgl_life,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_binding.clone() },
                    wgpu::BindGroupEntry { binding: 1, resource: cells_out.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: genomes.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: bonds_out.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: free_list.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: free_top.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: stats_buf.as_entire_binding() },
                ],
            })
        };

        let make_bg_bonds = |cells_out: &wgpu::Buffer, bonds_out: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_bonds"),
                layout: &bgl_bonds,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_binding.clone() },
                    wgpu::BindGroupEntry { binding: 1, resource: cells_out.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: genomes.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: bonds_out.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: bond_proposals.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: grid_offsets.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: grid_counts.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: sorted_indices.as_entire_binding() },
                ],
            })
        };

        let make_bg_fluid = |f_in: &wgpu::Buffer,
                             f_out: &wgpu::Buffer,
                             p_in: &wgpu::Buffer,
                             p_out: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_fluid"),
                layout: &bgl_fluid,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_binding.clone() },
                    wgpu::BindGroupEntry { binding: 1, resource: f_in.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: f_out.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: fluid_delta.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: p_in.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: p_out.as_entire_binding() },
                ],
            })
        };

        let make_bg_field = |fields_in: &wgpu::Buffer,
                             fields_out: &wgpu::Buffer,
                             fluid_out: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_field"),
                layout: &bgl_field,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_binding.clone() },
                    wgpu::BindGroupEntry { binding: 1, resource: fields_in.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: fields_out.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: field_delta.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: fluid_out.as_entire_binding() },
                ],
            })
        };

        let make_bg_stats = |cells: &wgpu::Buffer, fields: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_stats"),
                layout: &bgl_stats,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_binding.clone() },
                    wgpu::BindGroupEntry { binding: 1, resource: cells.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: genomes.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: fields.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: stats_buf.as_entire_binding() },
                ],
            })
        };

        let bg_grid = [make_bg_grid(&cells_a), make_bg_grid(&cells_b)];
        let bg_sim = [
            make_bg_sim(&cells_a, &cells_b, &bonds_a, &bonds_b, &fields_a, &fluid_a),
            make_bg_sim(&cells_b, &cells_a, &bonds_b, &bonds_a, &fields_b, &fluid_b),
        ];
        let bg_lifecycle = [
            make_bg_life(&cells_b, &bonds_b),
            make_bg_life(&cells_a, &bonds_a),
        ];
        let bg_bonds = [
            make_bg_bonds(&cells_b, &bonds_b),
            make_bg_bonds(&cells_a, &bonds_a),
        ];
        let bg_fluid_advect = [
            make_bg_fluid(&fluid_a, &fluid_mid, &pressure_b, &pressure_a),
            make_bg_fluid(&fluid_b, &fluid_mid, &pressure_b, &pressure_a),
        ];
        // Note: during jacobi, fluid_mid is read-only (bound to f_in), f_out is unused so bind fluid_a/b cleanly
        let bg_fluid_jacobi = [
            make_bg_fluid(&fluid_mid, &fluid_a, &pressure_a, &pressure_b), // reads p_a -> writes p_b
            make_bg_fluid(&fluid_mid, &fluid_a, &pressure_b, &pressure_a), // reads p_b -> writes p_a
        ];
        let bg_fluid_project = [
            make_bg_fluid(&fluid_mid, &fluid_b, &pressure_b, &pressure_a),
            make_bg_fluid(&fluid_mid, &fluid_a, &pressure_b, &pressure_a),
        ];
        let bg_field = [
            make_bg_field(&fields_a, &fields_b, &fluid_b),
            make_bg_field(&fields_b, &fields_a, &fluid_a),
        ];
        let bg_stats = [
            make_bg_stats(&cells_a, &fields_a),
            make_bg_stats(&cells_b, &fields_b),
        ];

        let sim = Self {
            params: SimParams::default(),
            params_stride,
            params_buf,
            cells_a,
            cells_b,
            bonds_a,
            bonds_b,
            genomes,
            fields_a,
            fields_b,
            field_delta,
            fluid_a,
            fluid_b,
            _fluid_mid: fluid_mid,
            fluid_delta,
            pressure_a,
            pressure_b,
            _bond_proposals: bond_proposals,
            _grid_counts: grid_counts,
            _grid_offsets: grid_offsets,
            _grid_block_sums: grid_block_sums,
            _grid_cursors: grid_cursors,
            _sorted_indices: sorted_indices,
            free_list,
            free_top,
            stats_buf,
            stats_staging,
            p_grid_clear,
            p_grid_count,
            p_scan_blocks,
            p_scan_block_sums,
            p_scan_add_offsets,
            p_grid_scatter,
            p_sim_step,
            p_reclaim_dead,
            p_spawn_mitosis,
            p_clamp_free_top,
            p_bond_propose,
            p_bond_accept,
            p_fluid_advect,
            p_fluid_jacobi,
            p_fluid_project,
            p_field_step,
            p_stats_clear,
            p_stats_clear_events,
            p_stats_reduce_cells,
            p_stats_reduce_fields,
            bg_grid,
            bg_sim,
            bg_lifecycle,
            bg_bonds,
            bg_fluid_advect,
            bg_fluid_jacobi,
            bg_fluid_project,
            bg_field,
            bg_stats,
            ping: 0,
            initial_count,
        };

        queue.write_buffer(&sim.params_buf, 0, bytemuck::bytes_of(&sim.params));
        sim
    }

    pub fn active_cells_buffer(&self) -> &wgpu::Buffer {
        if self.ping == 0 { &self.cells_a } else { &self.cells_b }
    }

    pub fn cells_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        (&self.cells_a, &self.cells_b)
    }

    pub fn bonds_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        (&self.bonds_a, &self.bonds_b)
    }

    pub fn fields_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        (&self.fields_a, &self.fields_b)
    }

    pub fn fluid_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        (&self.fluid_a, &self.fluid_b)
    }

    pub fn genomes_buffer(&self) -> &wgpu::Buffer {
        &self.genomes
    }

    pub fn reset(&mut self, queue: &wgpu::Queue, count: u32, seed: u64) {
        let count = count.min(MAX_CELLS - 1024);
        self.initial_count = count;
        let (init_cells, init_genomes, init_bonds, init_free_list, init_free_top) =
            Self::generate_primordial_soup(count, seed);
        let init_fields = Self::generate_initial_fields();
        let init_fluid = vec![[0.0f32; 2]; FLUID_CELLS as usize];

        queue.write_buffer(&self.cells_a, 0, bytemuck::cast_slice(&init_cells));
        queue.write_buffer(&self.cells_b, 0, bytemuck::cast_slice(&init_cells));
        queue.write_buffer(&self.bonds_a, 0, bytemuck::cast_slice(&init_bonds));
        queue.write_buffer(&self.bonds_b, 0, bytemuck::cast_slice(&init_bonds));
        queue.write_buffer(&self.genomes, 0, bytemuck::cast_slice(&init_genomes));
        queue.write_buffer(&self.fields_a, 0, bytemuck::cast_slice(&init_fields));
        queue.write_buffer(&self.fields_b, 0, bytemuck::cast_slice(&init_fields));
        queue.write_buffer(&self.fluid_a, 0, bytemuck::cast_slice(&init_fluid));
        queue.write_buffer(&self.fluid_b, 0, bytemuck::cast_slice(&init_fluid));
        let zeros_p = vec![0.0f32; FLUID_CELLS as usize];
        queue.write_buffer(&self.pressure_a, 0, bytemuck::cast_slice(&zeros_p));
        queue.write_buffer(&self.pressure_b, 0, bytemuck::cast_slice(&zeros_p));
        queue.write_buffer(&self.free_list, 0, bytemuck::cast_slice(&init_free_list));
        queue.write_buffer(&self.free_top, 0, bytemuck::bytes_of(&init_free_top));
        let zeros_f = vec![0i32; (FIELD_CELLS as usize) * 4];
        queue.write_buffer(&self.field_delta, 0, bytemuck::cast_slice(&zeros_f));
        let zeros_fl = vec![0i32; (FLUID_CELLS as usize) * 2];
        queue.write_buffer(&self.fluid_delta, 0, bytemuck::cast_slice(&zeros_fl));
        let zero_stats = StatsGpu::default();
        queue.write_buffer(&self.stats_buf, 0, bytemuck::bytes_of(&zero_stats));

        self.ping = 0;
        self.params.tick = 0;
        self.params.time = 0.0;
        self.params.selected_cell = INVALID_CELL;
        self.params.selected_organism = INVALID_CELL;
    }

    pub fn step_batch(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mut steps: u32) {
        if steps == 0 { return; }
        while steps > 0 {
            let chunk = steps.min(MAX_BATCH_STEPS);
            steps -= chunk;

            let mut ring_bytes = vec![0u8; (self.params_stride * chunk) as usize];
            for i in 0..chunk {
                self.params.tick = self.params.tick.wrapping_add(1);
                self.params.time += self.params.dt;
                let off = (i * self.params_stride) as usize;
                let bytes = bytemuck::bytes_of(&self.params);
                ring_bytes[off..off + bytes.len()].copy_from_slice(bytes);
            }
            queue.write_buffer(&self.params_buf, 0, &ring_bytes);

            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sim_batch_encoder"),
            });

            let cell_wg = (MAX_CELLS + 255) / 256;
            let grid_wg = (GRID_CELLS + 255) / 256;
            let fluid_wg = (FLUID_RES + 15) / 16;
            let field_wg = (FIELD_RES + 15) / 16;

            for i in 0..chunk {
                let dyn_off = i * self.params_stride;
                let p = self.ping;

                // 1. Spatial hash grid
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("grid_build"),
                        timestamp_writes: None,
                    });
                    pass.set_bind_group(0, &self.bg_grid[p], &[dyn_off]);
                    pass.set_pipeline(&self.p_grid_clear);
                    pass.dispatch_workgroups(grid_wg, 1, 1);
                    pass.set_pipeline(&self.p_grid_count);
                    pass.dispatch_workgroups(cell_wg, 1, 1);
                    pass.set_pipeline(&self.p_scan_blocks);
                    pass.dispatch_workgroups(GRID_BLOCKS, 1, 1);
                    pass.set_pipeline(&self.p_scan_block_sums);
                    pass.dispatch_workgroups(1, 1, 1);
                    pass.set_pipeline(&self.p_scan_add_offsets);
                    pass.dispatch_workgroups(grid_wg, 1, 1);
                    pass.set_pipeline(&self.p_grid_scatter);
                    pass.dispatch_workgroups(cell_wg, 1, 1);
                }

                // 2. Developmental cellular physics, Myocyte contraction, micro-fluid coupling & closed metabolism
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("sim_step"),
                        timestamp_writes: None,
                    });
                    pass.set_bind_group(0, &self.bg_sim[p], &[dyn_off]);
                    pass.set_pipeline(&self.p_sim_step);
                    pass.dispatch_workgroups(cell_wg, 1, 1);
                }

                // 3. Reclaim dead + 4-mode developmental mitosis / spore budding
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("lifecycle"),
                        timestamp_writes: None,
                    });
                    pass.set_bind_group(0, &self.bg_lifecycle[p], &[dyn_off]);
                    pass.set_pipeline(&self.p_reclaim_dead);
                    pass.dispatch_workgroups(cell_wg, 1, 1);
                    pass.set_pipeline(&self.p_spawn_mitosis);
                    pass.dispatch_workgroups(cell_wg, 1, 1);
                    pass.set_pipeline(&self.p_clamp_free_top);
                    pass.dispatch_workgroups(1, 1, 1);
                }

                // 4. Kin cross-linking (every 3rd tick)
                if ((self.params.tick.wrapping_sub(chunk) + i + 1) % 3) == 0 {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("bond_crosslink"),
                        timestamp_writes: None,
                    });
                    pass.set_bind_group(0, &self.bg_bonds[p], &[dyn_off]);
                    pass.set_pipeline(&self.p_bond_propose);
                    pass.dispatch_workgroups(cell_wg, 1, 1);
                    pass.set_pipeline(&self.p_bond_accept);
                    pass.dispatch_workgroups(cell_wg, 1, 1);
                }

                // 5. True incompressible 2D Micro-fluid solver (advect + 4 Jacobi pressure projections + project)
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("fluid_step"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.p_fluid_advect);
                    pass.set_bind_group(0, &self.bg_fluid_advect[p], &[dyn_off]);
                    pass.dispatch_workgroups(fluid_wg, fluid_wg, 1);

                    // 11 Jacobi iterations (5 pairs + 1 -> lands cleanly in pressure_b!) for genuine Stokeslet circulation!
                    pass.set_pipeline(&self.p_fluid_jacobi);
                    for _ in 0..5 {
                        pass.set_bind_group(0, &self.bg_fluid_jacobi[0], &[dyn_off]);
                        pass.dispatch_workgroups(fluid_wg, fluid_wg, 1);
                        pass.set_bind_group(0, &self.bg_fluid_jacobi[1], &[dyn_off]);
                        pass.dispatch_workgroups(fluid_wg, fluid_wg, 1);
                    }
                    pass.set_bind_group(0, &self.bg_fluid_jacobi[0], &[dyn_off]);
                    pass.dispatch_workgroups(fluid_wg, fluid_wg, 1);

                    // Project reads fluid_mid + pressure_b -> writes fluid_b (if p==0) or fluid_a (if p==1)
                    pass.set_pipeline(&self.p_fluid_project);
                    pass.set_bind_group(0, &self.bg_fluid_project[p], &[dyn_off]);
                    pass.dispatch_workgroups(fluid_wg, fluid_wg, 1);
                }

                // 6. Exact mass-conserving chemical diffusion + conservative fluid advection (512x512)
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("field_step"),
                        timestamp_writes: None,
                    });
                    pass.set_bind_group(0, &self.bg_field[p], &[dyn_off]);
                    pass.set_pipeline(&self.p_field_step);
                    pass.dispatch_workgroups(field_wg, field_wg, 1);
                }

                self.ping = 1 - self.ping;
            }

            queue.submit(Some(enc.finish()));
        }
    }

    pub fn read_stats(&self, device: &wgpu::Device, queue: &wgpu::Queue, clear_events: bool) -> SimStats {
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("stats_encoder"),
        });

        let cell_wg = (MAX_CELLS + 255) / 256;
        let field_wg = (FIELD_RES + 15) / 16;

        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("stats_reduce"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.bg_stats[self.ping], &[0]);
            pass.set_pipeline(&self.p_stats_clear);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&self.p_stats_reduce_cells);
            pass.dispatch_workgroups(cell_wg, 1, 1);
            pass.set_pipeline(&self.p_stats_reduce_fields);
            pass.dispatch_workgroups(field_wg, field_wg, 1);
        }

        enc.copy_buffer_to_buffer(
            &self.stats_buf,
            0,
            &self.stats_staging,
            0,
            std::mem::size_of::<StatsGpu>() as u64,
        );

        if clear_events {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("stats_clear_events"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.bg_stats[self.ping], &[0]);
            pass.set_pipeline(&self.p_stats_clear_events);
            pass.dispatch_workgroups(1, 1, 1);
        }

        queue.submit(Some(enc.finish()));

        let slice = self.stats_staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        let _ = rx.recv();

        let data = slice.get_mapped_range();
        let gpu_stats: StatsGpu = *bytemuck::from_bytes(&data);
        drop(data);
        self.stats_staging.unmap();
        SimStats::from(gpu_stats)
    }

    pub fn read_cell(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cell_idx: u32,
    ) -> Option<(CellState, Genome)> {
        if cell_idx >= MAX_CELLS { return None; }
        let c_size = std::mem::size_of::<CellState>() as u64;
        let g_size = std::mem::size_of::<Genome>() as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("single_cell_staging"),
            size: c_size + g_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("read_cell_enc"),
        });
        enc.copy_buffer_to_buffer(self.active_cells_buffer(), (cell_idx as u64) * c_size, &staging, 0, c_size);
        enc.copy_buffer_to_buffer(&self.genomes, (cell_idx as u64) * g_size, &staging, c_size, g_size);
        queue.submit(Some(enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| { let _ = tx.send(res); });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().ok()?.ok()?;

        let data = slice.get_mapped_range();
        let cell: CellState = *bytemuck::from_bytes(&data[..c_size as usize]);
        let genome: Genome = *bytemuck::from_bytes(&data[c_size as usize..]);
        drop(data);
        staging.unmap();
        if cell.alive == 1 { Some((cell, genome)) } else { None }
    }

    pub fn pick_nearest_cell(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world_pos: [f32; 2],
        max_dist: f32,
    ) -> Option<(u32, CellState, Genome, OrganismInfo)> {
        let total_bytes = (MAX_CELLS as u64) * (std::mem::size_of::<CellState>() as u64);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pick_cells_staging"),
            size: total_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pick_enc"),
        });
        enc.copy_buffer_to_buffer(self.active_cells_buffer(), 0, &staging, 0, total_bytes);
        queue.submit(Some(enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| { let _ = tx.send(res); });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().ok()?.ok()?;

        let data = slice.get_mapped_range();
        let cells: &[CellState] = bytemuck::cast_slice(&data);

        let mut best_idx = None;
        let mut best_d2 = max_dist * max_dist;
        for (i, c) in cells.iter().enumerate() {
            if c.alive != 1 { continue; }
            let dx = c.pos[0] - world_pos[0];
            let dy = c.pos[1] - world_pos[1];
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best_idx = Some(i as u32);
            }
        }

        let idx = best_idx?;
        let picked = cells[idx as usize];
        let org_id = picked.organism_id;

        let mut org = OrganismInfo {
            organism_id: org_id,
            ..Default::default()
        };
        for c in cells.iter() {
            if c.alive == 1 && c.organism_id == org_id {
                org.cell_count += 1;
                org.total_energy += c.energy;
                org.max_radius = org.max_radius.max(c.radius);
                match (c.state_flags >> 4) & 15 {
                    TYPE_PHOTOCYTE => org.photo_cells += 1,
                    TYPE_FLAGELLOCYTE => org.flag_cells += 1,
                    TYPE_MYOCYTE => org.myo_cells += 1,
                    TYPE_DECOMPOSER => org.decomp_cells += 1,
                    _ => org.stem_cells += 1,
                }
            }
        }
        drop(data);
        staging.unmap();

        let (cell, genome) = self.read_cell(device, queue, idx)?;
        Some((idx, cell, genome, org))
    }

    /// Find an interesting multicellular organism (preferring multi-type differentiated organisms with swimmers/muscles!).
    pub fn find_largest_organism_center(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<([f32; 2], u32, u32)> {
        let total_bytes = (MAX_CELLS as u64) * (std::mem::size_of::<CellState>() as u64);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("largest_org_staging"),
            size: total_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("largest_org_enc"),
        });
        enc.copy_buffer_to_buffer(self.active_cells_buffer(), 0, &staging, 0, total_bytes);
        queue.submit(Some(enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| { let _ = tx.send(res); });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().ok()?.ok()?;

        let data = slice.get_mapped_range();
        let cells: &[CellState] = bytemuck::cast_slice(&data);

        // Track (cell_count, type_mask, sum_x, sum_y)
        let mut map: std::collections::HashMap<u32, (u32, u32, f32, f32)> =
            std::collections::HashMap::new();
        for c in cells.iter() {
            if c.alive != 1 { continue; }
            let bc = (c.state_flags >> 8) & 15;
            if bc == 0 { continue; }
            let ct = (c.state_flags >> 4) & 15;
            let e = map.entry(c.organism_id).or_insert((0, 0, 0.0, 0.0));
            e.0 += 1;
            e.1 |= 1u32 << ct;
            e.2 += c.pos[0];
            e.3 += c.pos[1];
        }

        // Score favors distinct multi-type organisms (3..45 cells with diverse specialized cell types!)
        let best = map.into_iter().max_by_key(|(_, (cnt, tmask, _, _))| {
            let diversity = tmask.count_ones();
            let size_score = (*cnt).min(40);
            (diversity * 30 + size_score, *cnt)
        });
        drop(data);
        staging.unmap();

        best.map(|(org_id, (cnt, _, sx, sy))| ([sx / cnt as f32, sy / cnt as f32], cnt, org_id))
    }

    fn random_dev_mode(rng: &mut StdRng, force_viable_founder: bool) -> DevMode {
        let ctype = if force_viable_founder {
            // Mode 0 founders start as a viable self-bootstrapping cell (Stem, Photocyte, or Decomposer)
            match rng.gen_range(0..3) {
                0 => TYPE_STEM,
                1 => TYPE_PHOTOCYTE,
                _ => TYPE_DECOMPOSER,
            }
        } else {
            // Modes 1..3 draw freely across ALL 5 discrete cell types (including Flagellocytes & Myocytes!)
            rng.gen_range(0..5) as u32
        };

        let target_r = match ctype {
            TYPE_STEM => rng.gen_range(4.6..8.2),
            TYPE_PHOTOCYTE => rng.gen_range(3.6..6.4),
            TYPE_DECOMPOSER => rng.gen_range(3.8..6.8),
            TYPE_MYOCYTE => rng.gen_range(3.2..5.4),
            _ => rng.gen_range(2.8..4.8), // sleek Flagellocyte
        };

        DevMode {
            spec0: [
                ctype as f32 + 0.5,
                rng.gen_range(0..4) as f32 + 0.5,
                rng.gen_range(0..4) as f32 + 0.5,
                rng.gen_range(0.40..0.96),
            ],
            spec1: [
                rng.gen_range(-std::f32::consts::PI..std::f32::consts::PI),
                target_r,
                rng.gen_range(0.95..2.05),
                rng.gen_range(0.35..1.45),
            ],
        }
    }

    fn generate_primordial_soup(
        count: u32,
        seed: u64,
    ) -> (Vec<CellState>, Vec<Genome>, Vec<BondList>, Vec<u32>, i32) {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut cells = vec![CellState::zeroed(); MAX_CELLS as usize];
        let mut genomes = vec![Genome::zeroed(); MAX_CELLS as usize];
        let bonds = vec![BondList::default(); MAX_CELLS as usize];
        let mut free_list = vec![0u32; MAX_CELLS as usize];

        for i in 0..count as usize {
            let g = Genome {
                modes: [
                    Self::random_dev_mode(&mut rng, true),
                    Self::random_dev_mode(&mut rng, false),
                    Self::random_dev_mode(&mut rng, false),
                    Self::random_dev_mode(&mut rng, false),
                ],
                steer_w: [
                    rng.gen_range(-0.4..2.0),  // light_steer
                    rng.gen_range(-0.4..2.0),  // organic_steer
                    rng.gen_range(-0.6..1.4),  // mineral_steer
                    rng.gen_range(0.1..1.4),   // collective heading alignment
                ],
                tissue_w: [
                    rng.gen_range(0.2..0.95),  // max_bonds_norm (1..5 bonds)
                    rng.gen_range(0.05..0.85), // crosslink_drive
                    rng.gen_range(0.45..0.98), // vascular_share
                    rng.gen_range(0.04..0.12), // mutation_rate
                ],
            };

            let ctype0 = (g.modes[0].spec0[0].floor() as u32).min(4);
            let tint = cell_type_pigment(ctype0);
            let angle = rng.gen_range(0.0..std::f32::consts::TAU);
            let init_r = (g.modes[0].spec1[1] * 0.78).clamp(2.4, 6.2);

            let r_dish = (DISH_RADIUS - 32.0) * rng.gen_range(0.0f32..1.0f32).sqrt();
            let theta_dish = rng.gen_range(0.0..std::f32::consts::TAU);
            let px = DISH_CENTER[0] + r_dish * theta_dish.cos();
            let py = DISH_CENTER[1] + r_dish * theta_dish.sin();

            let state_flags = (ctype0 & 15) << 4; // mode 0, 0 bonds
            genomes[i] = g;
            cells[i] = CellState {
                pos: [px, py],
                vel: [angle.cos() * 1.5, angle.sin() * 1.5],
                angle,
                radius: init_r,
                energy: rng.gen_range(1.4..2.6),
                age: rng.gen_range(0.0..10.0),
                alive: 1,
                generation: 1,
                organism_id: (i as u32).wrapping_mul(2654435761).wrapping_add(17),
                state_flags,
                morph: [0.0, 0.0, 0.0, rng.gen_range(0.15..0.85)],
                color_tint: tint,
            };
        }

        let free_count = (MAX_CELLS - count) as usize;
        for k in 0..free_count {
            free_list[k] = count + (k as u32);
        }

        (cells, genomes, bonds, free_list, free_count as i32)
    }

    fn generate_initial_fields() -> Vec<[f32; 4]> {
        let mut fields = vec![[0.0f32; 4]; FIELD_CELLS as usize];
        let lamp_angle: f32 = -0.65;
        let lx = lamp_angle.cos();
        let ly = lamp_angle.sin();

        for y in 0..FIELD_RES {
            for x in 0..FIELD_RES {
                let wx = (x as f32 + 0.5) * (WORLD_SIZE / FIELD_RES as f32);
                let wy = (y as f32 + 0.5) * (WORLD_SIZE / FIELD_RES as f32);
                let rx = wx - DISH_CENTER[0];
                let ry = wy - DISH_CENTER[1];
                if rx * rx + ry * ry > DISH_RADIUS * DISH_RADIUS {
                    continue;
                }

                let nx = rx / DISH_RADIUS;
                let ny = ry / DISH_RADIUS;
                let proj = nx * lx + ny * ly;
                let t = ((proj + 0.88) / (0.72 + 0.88)).clamp(0.0, 1.0);
                let light =
                    (t * t * (3.0 - 2.0 * t) * 0.88 + 0.12) * (1.0 - (nx * nx + ny * ny) * 0.12);

                // Realistic open-water finite broth (~42,000 conserved mass -> 80-85% open water with rich 8-30 cell creatures!)
                let floc = ((wx * 0.011).sin() * (wy * 0.013).cos() * 0.5 + 0.5).powf(2.0);
                let minerals = 0.145;
                let organics = 0.035 + floc * 0.085;
                let o2 = 0.35; // ambient dissolved O2 saturation
                fields[(y * FIELD_RES + x) as usize] = [light, minerals, organics, o2];
            }
        }
        fields
    }
}
