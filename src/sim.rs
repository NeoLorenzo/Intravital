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

    params_buf: wgpu::Buffer,
    cells_buf: wgpu::Buffer,
    verts_bufs: [wgpu::Buffer; 2],
    mols_buf: wgpu::Buffer,

    _v_counts_buf: wgpu::Buffer,
    _v_items_buf: wgpu::Buffer,
    _p_counts_buf: wgpu::Buffer,
    _p_items_buf: wgpu::Buffer,
    _cell_counters_buf: wgpu::Buffer,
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
    insert_mols_pipe: wgpu::ComputePipeline,
    cell_geom_pipe: wgpu::ComputePipeline,
    mol_step_pipe: wgpu::ComputePipeline,
    mem_step_pipe: wgpu::ComputePipeline,
    mem_pbd_pipe: wgpu::ComputePipeline,
    fluid_advect_pipe: wgpu::ComputePipeline,
    fluid_jacobi_pipe: wgpu::ComputePipeline,
    fluid_project_pipe: wgpu::ComputePipeline,
    stats_clear_pipe: wgpu::ComputePipeline,
    stats_cells_pipe: wgpu::ComputePipeline,
    stats_mols_pipe: wgpu::ComputePipeline,

    // Bind groups
    grid_bgs: [wgpu::BindGroup; 2],
    geom_bgs: [wgpu::BindGroup; 2],
    mol_step_bgs: [[wgpu::BindGroup; 2]; 2], // [vert_ping][fluid_ping]
    mem_step_bgs: [[wgpu::BindGroup; 2]; 2], // [vert_ping][fluid_ping]
    mem_pbd_bgs: [wgpu::BindGroup; 2],
    fluid_advect_bgs: [wgpu::BindGroup; 2],
    fluid_jacobi_bgs: [[wgpu::BindGroup; 2]; 2],
    fluid_project_bgs: [wgpu::BindGroup; 2],
    stats_bg: wgpu::BindGroup,

    pub last_stats: SimStats,
}

impl Simulation {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, rbc_count: u32, seed: u64) -> Self {
        let mut params = SimParams::default();
        params.rbc_count = rbc_count.clamp(24, MAX_CELLS);

        let (init_cells, init_verts, init_mols, init_fluid, actual_mols) =
            Self::build_initial_blood_dish(params.rbc_count, params.swirl_speed, seed);
        params.particle_count = actual_mols;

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
        let mols_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mols_buf"),
            contents: bytemuck::cast_slice(&init_mols),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let mk_zero = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };

        let v_counts_buf = mk_zero("v_counts", (VGRID_CELLS * 4) as u64, rw);
        let v_items_buf = mk_zero("v_items", (VGRID_CELLS * VBUCKET_CAP * 4) as u64, rw);
        let p_counts_buf = mk_zero("p_counts", (PGRID_CELLS * 4) as u64, rw);
        let p_items_buf = mk_zero("p_items", (PGRID_CELLS * PBUCKET_CAP * 4) as u64, rw);
        let cell_counters_buf = mk_zero("cell_counters", (MAX_CELLS * CELL_COUNTERS_STRIDE * 4) as u64, rw);
        let vert_impulse_buf = mk_zero("vert_impulse", (TOTAL_VERTS * 2 * 4) as u64, rw);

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
        let fluid_force_buf = mk_zero("fluid_force", (FLUID_CELLS * 2 * 4) as u64, rw);
        let pressure_a = mk_zero("pressure_a", (FLUID_CELLS * 4) as u64, rw);
        let pressure_b = mk_zero("pressure_b", (FLUID_CELLS * 4) as u64, rw);

        let stats_size = std::mem::size_of::<StatsGpu>() as u64;
        let stats_buf = mk_zero("stats_buf", stats_size, rw | wgpu::BufferUsages::COPY_SRC);
        let stats_readback = mk_zero("stats_rb", stats_size, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let cells_readback = mk_zero(
            "cells_rb",
            (MAX_CELLS as usize * std::mem::size_of::<RbcCell>()) as u64,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );

        let common = include_str!("shaders/common.wgsl");
        let load = |label: &str, body: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(format!("{common}\n{body}").into()),
            })
        };

        let grid_sh = load("grid", include_str!("shaders/grid.wgsl"));
        let geom_sh = load("cell_geom", include_str!("shaders/cell_geom.wgsl"));
        let mol_sh = load("molecule_step", include_str!("shaders/molecule_step.wgsl"));
        let mem_sh = load("membrane_step", include_str!("shaders/membrane_step.wgsl"));
        let pbd_sh = load("membrane_pbd", include_str!("shaders/membrane_pbd.wgsl"));
        let fluid_sh = load("fluid_step", include_str!("shaders/fluid_step.wgsl"));
        let stats_sh = load("stats", include_str!("shaders/stats.wgsl"));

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

        let bgl_grid = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_grid"),
            entries: &[
                u_ent(0), s_ent(1, true), s_ent(2, true), s_ent(3, true),
                s_ent(4, false), s_ent(5, false), s_ent(6, false), s_ent(7, false), s_ent(8, false),
            ],
        });
        let clear_grids_pipe = mk_pipe("clear_grids", &bgl_grid, &grid_sh, "clear_grids");
        let insert_verts_pipe = mk_pipe("insert_verts", &bgl_grid, &grid_sh, "insert_verts");
        let insert_mols_pipe = mk_pipe("insert_mols", &bgl_grid, &grid_sh, "insert_mols");

        let bgl_geom = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_geom"),
            entries: &[u_ent(0), s_ent(1, false), s_ent(2, false), s_ent(3, true)],
        });
        let cell_geom_pipe = mk_pipe("cell_geom", &bgl_geom, &geom_sh, "main");

        let bgl_mol = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_mol"),
            entries: &[
                u_ent(0), s_ent(1, true), s_ent(2, true), s_ent(3, false),
                s_ent(4, true), s_ent(5, true), s_ent(6, true), s_ent(7, true),
                s_ent(8, false), s_ent(9, true),
            ],
        });
        let mol_step_pipe = mk_pipe("mol_step", &bgl_mol, &mol_sh, "main");

        let bgl_mem = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_mem"),
            entries: &[
                u_ent(0), s_ent(1, true), s_ent(2, true), s_ent(3, false),
                s_ent(4, true), s_ent(5, true), s_ent(6, false), s_ent(7, true), s_ent(8, false),
            ],
        });
        let mem_step_pipe = mk_pipe("mem_step", &bgl_mem, &mem_sh, "main");

        let bgl_pbd = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_pbd"),
            entries: &[u_ent(0), s_ent(1, false), s_ent(2, false)],
        });
        let mem_pbd_pipe = mk_pipe("mem_pbd", &bgl_pbd, &pbd_sh, "main");

        let bgl_fluid = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_fluid"),
            entries: &[u_ent(0), s_ent(1, true), s_ent(2, false), s_ent(3, false), s_ent(4, true), s_ent(5, false)],
        });
        let fluid_advect_pipe = mk_pipe("fluid_advect", &bgl_fluid, &fluid_sh, "fluid_advect");
        let fluid_jacobi_pipe = mk_pipe("fluid_jacobi", &bgl_fluid, &fluid_sh, "fluid_jacobi");
        let fluid_project_pipe = mk_pipe("fluid_project", &bgl_fluid, &fluid_sh, "fluid_project");

        let bgl_stats = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_stats"),
            entries: &[u_ent(0), s_ent(1, true), s_ent(2, true), s_ent(3, false)],
        });
        let stats_clear_pipe = mk_pipe("stats_clear", &bgl_stats, &stats_sh, "stats_clear");
        let stats_cells_pipe = mk_pipe("stats_cells", &bgl_stats, &stats_sh, "stats_cells");
        let stats_mols_pipe = mk_pipe("stats_mols", &bgl_stats, &stats_sh, "stats_mols");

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
                    wgpu::BindGroupEntry { binding: 3, resource: mols_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: v_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: v_items_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: p_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: p_items_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: cell_counters_buf.as_entire_binding() },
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
                ],
            })
        };
        let geom_bgs = [mk_geom_bg(0), mk_geom_bg(1)];

        let mk_mol_bg = |vp: usize, fp: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_mol_step"),
                layout: &bgl_mol,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: cells_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: verts_bufs[vp].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: mols_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: v_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: v_items_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: p_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: p_items_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: vert_impulse_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: fluid_bufs[fp].as_entire_binding() },
                ],
            })
        };
        let mol_step_bgs = [[mk_mol_bg(0, 0), mk_mol_bg(0, 1)], [mk_mol_bg(1, 0), mk_mol_bg(1, 1)]];

        let mk_mem_bg = |vp: usize, fp: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_mem_step"),
                layout: &bgl_mem,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: cells_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: verts_bufs[vp].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: verts_bufs[1 - vp].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: v_counts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: v_items_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: vert_impulse_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: fluid_bufs[fp].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: fluid_force_buf.as_entire_binding() },
                ],
            })
        };
        let mem_step_bgs = [[mk_mem_bg(0, 0), mk_mem_bg(0, 1)], [mk_mem_bg(1, 0), mk_mem_bg(1, 1)]];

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
                wgpu::BindGroupEntry { binding: 2, resource: mols_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: stats_buf.as_entire_binding() },
            ],
        });

        let mut sim = Self {
            params,
            vert_ping: 0,
            fluid_ping: 0,
            seed,
            params_buf,
            cells_buf,
            verts_bufs,
            mols_buf,
            _v_counts_buf: v_counts_buf,
            _v_items_buf: v_items_buf,
            _p_counts_buf: p_counts_buf,
            _p_items_buf: p_items_buf,
            _cell_counters_buf: cell_counters_buf,
            vert_impulse_buf,
            fluid_bufs,
            _fluid_force_buf: fluid_force_buf,
            pressure_bufs,
            stats_buf,
            stats_readback,
            cells_readback,
            clear_grids_pipe,
            insert_verts_pipe,
            insert_mols_pipe,
            cell_geom_pipe,
            mol_step_pipe,
            mem_step_pipe,
            mem_pbd_pipe,
            fluid_advect_pipe,
            fluid_jacobi_pipe,
            fluid_project_pipe,
            stats_clear_pipe,
            stats_cells_pipe,
            stats_mols_pipe,
            grid_bgs,
            geom_bgs,
            mol_step_bgs,
            mem_step_bgs,
            mem_pbd_bgs,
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
    pub fn mols_buffer(&self) -> &wgpu::Buffer { &self.mols_buf }
    pub fn fluid_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer) { (&self.fluid_bufs[0], &self.fluid_bufs[1]) }

    fn build_initial_blood_dish(
        rbc_count: u32,
        swirl_speed: f32,
        seed: u64,
    ) -> (Vec<RbcCell>, Vec<MembraneVert>, Vec<Molecule>, Vec<[f32; 4]>, u32) {
        let mut rng = StdRng::seed_from_u64(seed);
        let n_cells = rbc_count.clamp(24, MAX_CELLS);

        let mut cells = vec![RbcCell::zeroed(); MAX_CELLS as usize];
        let mut verts = vec![MembraneVert::zeroed(); TOTAL_VERTS as usize];
        let mut mols = vec![Molecule::zeroed(); MAX_PARTICLES as usize];

        for v in &mut verts {
            v.cell_id = INVALID_ID;
            v.adhesion_partner = INVALID_ID;
        }
        for m in &mut mols {
            m.host_cell = INVALID_ID;
            m.link_idx = INVALID_ID;
        }

        // Pre-seed circular Petri dish fluid swirl velocity so cells immediately glide smoothly!
        let mut init_fluid = vec![[0.0f32; 4]; FLUID_CELLS as usize];
        let cell_w = WORLD_SIZE / FLUID_RES as f32;
        for gy in 0..FLUID_RES {
            for gx in 0..FLUID_RES {
                let wx = (gx as f32 + 0.5) * cell_w - DISH_CENTER[0];
                let wy = (gy as f32 + 0.5) * cell_w - DISH_CENTER[1];
                let r = (wx * wx + wy * wy).sqrt();
                if r < DISH_RADIUS - 16.0 && r > 2.0 {
                    let rf = (r / DISH_RADIUS).clamp(0.0, 1.0);
                    let prof = (rf * std::f32::consts::PI).sin() * (0.45 + 0.55 * (rf / 0.32).min(1.0));
                    let sp = swirl_speed * prof;
                    init_fluid[(gy * FLUID_RES + gx) as usize] = [(-wy / r) * sp, (wx / r) * sp, 0.0, sp];
                }
            }
        }

        let mut placed: Vec<[f32; 2]> = Vec::with_capacity(n_cells as usize);
        let mut p_cursor = 0usize;

        // Calculate exact crowded Hb molecules per cell so we pack every RBC shoulder-to-shoulder (~35% area fraction!)
        let reserve_plasma = 9_600usize;
        let budget_per_cell = ((MAX_PARTICLES as usize).saturating_sub(reserve_plasma)) / (n_cells as usize);
        let n_spec = 12usize;
        let n_atp = 14usize;
        let n_hb = budget_per_cell.saturating_sub(n_spec + n_atp).clamp(80, 128);

        for cid in 0..n_cells {
            let mut cx = DISH_CENTER[0];
            let mut cy = DISH_CENTER[1];
            for _ in 0..80 {
                let r = rng.gen::<f32>().sqrt() * (DISH_RADIUS - 44.0);
                let a = rng.gen::<f32>() * std::f32::consts::TAU;
                let tx = DISH_CENTER[0] + a.cos() * r;
                let ty = DISH_CENTER[1] + a.sin() * r;
                let ok = placed.iter().all(|q| {
                    let dx = tx - q[0];
                    let dy = ty - q[1];
                    dx * dx + dy * dy > 29.0 * 29.0
                });
                if ok {
                    cx = tx;
                    cy = ty;
                    break;
                }
            }
            placed.push([cx, cy]);

            // Initial tangential velocity matching local circular Petri dish current
            let rx = cx - DISH_CENTER[0];
            let ry = cy - DISH_CENTER[1];
            let rr = (rx * rx + ry * ry).sqrt().max(2.0);
            let rf = (rr / DISH_RADIUS).clamp(0.0, 1.0);
            let sp = swirl_speed * (rf * std::f32::consts::PI).sin() * (0.45 + 0.55 * (rf / 0.32).min(1.0));
            let vx0 = (-ry / rr) * sp;
            let vy0 = (rx / rr) * sp;

            let sc: f32 = rng.gen_range(0.92..1.08);
            let eq_r = RBC_EQ_RADIUS * sc;
            let rest_e = REST_EDGE_LEN * sc;
            let base_area = std::f32::consts::PI * eq_r * eq_r * 0.945;
            let rot0: f32 = rng.gen::<f32>() * std::f32::consts::TAU;

            let base_v = (cid * MAX_VERTS) as usize;
            for k in 0..MAX_VERTS {
                let ang = (k as f32 / MAX_VERTS as f32) * std::f32::consts::TAU;
                // Natural flexible biconcave discocyte contour (~94.5% of max circular area)
                let rx_l = eq_r * 1.02 * ang.cos();
                let ry_l = eq_r * 0.93 * ang.sin();
                let ca = rot0.cos();
                let sa = rot0.sin();
                let wx = cx + rx_l * ca - ry_l * sa;
                let wy = cy + rx_l * sa + ry_l * ca;
                let nx = ang.cos() * ca - ang.sin() * sa;
                let ny = ang.cos() * sa + ang.sin() * ca;
                verts[base_v + k as usize] = MembraneVert {
                    pos: [wx, wy],
                    vel: [vx0, vy0],
                    normal: [nx, ny],
                    rest_len: rest_e,
                    flicker_phase: rng.gen::<f32>() * std::f32::consts::TAU,
                    adhesion_partner: INVALID_ID,
                    cell_id: cid,
                    local_idx: k,
                    strain_flags: 0,
                };
            }

            cells[cid as usize] = RbcCell {
                centroid: [cx, cy],
                vel: [vx0, vy0],
                area: base_area,
                target_area: base_area,
                perimeter: MAX_VERTS as f32 * rest_e,
                integrity: 1.0,
                physio: [0.92, 0.90, 1.0, 0.0],
                shape: [rot0.cos(), rot0.sin(), 0.22, 0.85],
                traits: [
                    rng.gen_range(0.82..1.20), // natural spectrin stiffness variation
                    rng.gen_range(0.75..1.0),  // HbS penetrance if sickle_mutation slider > 0
                    rng.gen_range(0.80..1.20), // sialic acid zeta charge
                    rng.gen_range(0.0..0.45),  // cellular age (0..120 days)
                ],
                alive: 1,
                ring_n: MAX_VERTS,
                rouleaux_links: 0,
                rupture_timer: 0,
                inv: [n_hb as u32, n_spec as u32, n_atp as u32, 0],
                geom: [sc, base_area, 0.0, 1.0],
            };

            // 1. Seed 12 Cortical Spectrin-Actin Junction Nodes evenly lining the inner lipid membrane!
            for s in 0..n_spec {
                if p_cursor >= MAX_PARTICLES as usize { break; }
                let k_link = ((s * 3) as u32) % MAX_VERTS;
                let mv = verts[base_v + k_link as usize];
                mols[p_cursor] = Molecule {
                    pos: [mv.pos[0] - mv.normal[0] * 1.65, mv.pos[1] - mv.normal[1] * 1.65],
                    vel: [vx0, vy0],
                    kind: KIND_SPECTRIN,
                    host_cell: cid,
                    link_idx: k_link,
                    flags: 0,
                    o2_bound: 0.0,
                    energy: rng.gen_range(0.6..1.0),
                    phase: rng.gen::<f32>() * std::f32::consts::TAU,
                    radius: 0.56,
                };
                p_cursor += 1;
            }

            // 2. Seed densely packed Hemoglobin Tetramers (~330 mg/mL wall-to-wall crowded chaos!)
            let golden = 2.3999632_f32;
            for h in 0..n_hb {
                if p_cursor >= MAX_PARTICLES as usize { break; }
                let frac = ((h as f32 + 0.5) / n_hb as f32).sqrt() * 0.88;
                let a = h as f32 * golden + rot0;
                let lx = eq_r * 0.96 * frac * a.cos();
                let ly = eq_r * 0.88 * frac * a.sin();
                let ca = rot0.cos();
                let sa = rot0.sin();
                mols[p_cursor] = Molecule {
                    pos: [cx + lx * ca - ly * sa, cy + lx * sa + ly * ca],
                    vel: [vx0 + rng.gen_range(-1.2..1.2), vy0 + rng.gen_range(-1.2..1.2)],
                    kind: KIND_HB,
                    host_cell: cid,
                    link_idx: INVALID_ID,
                    flags: 0,
                    o2_bound: rng.gen_range(0.86..0.96),
                    energy: 0.5,
                    phase: rng.gen::<f32>() * std::f32::consts::TAU,
                    radius: 0.72 * sc,
                };
                p_cursor += 1;
            }

            // 3. Seed 16 Glycolytic ATP / 2,3-BPG Packets darting through the crowded hemoglobin!
            for _ in 0..n_atp {
                if p_cursor >= MAX_PARTICLES as usize { break; }
                let frac = rng.gen::<f32>().sqrt() * 0.72;
                let a = rng.gen::<f32>() * std::f32::consts::TAU;
                mols[p_cursor] = Molecule {
                    pos: [cx + eq_r * 0.85 * frac * a.cos(), cy + eq_r * 0.85 * frac * a.sin()],
                    vel: [vx0 + rng.gen_range(-2.0..2.0), vy0 + rng.gen_range(-2.0..2.0)],
                    kind: KIND_ATP,
                    host_cell: cid,
                    link_idx: INVALID_ID,
                    flags: 0,
                    o2_bound: 0.0,
                    energy: rng.gen_range(0.75..1.0),
                    phase: rng.gen::<f32>() * std::f32::consts::TAU,
                    radius: 0.38,
                };
                p_cursor += 1;
            }
        }

        // 4. Fill remaining particle slots with real Petri dish Platelets (~240) + Swirling Plasma Macromolecules!
        let mut plt_left = 240usize;
        while p_cursor < MAX_PARTICLES as usize {
            let r = rng.gen::<f32>().sqrt() * (DISH_RADIUS - 18.0);
            let a = rng.gen::<f32>() * std::f32::consts::TAU;
            let px = DISH_CENTER[0] + a.cos() * r;
            let py = DISH_CENTER[1] + a.sin() * r;
            let rf = (r / DISH_RADIUS).clamp(0.0, 1.0);
            let sp = swirl_speed * (rf * std::f32::consts::PI).sin() * (0.45 + 0.55 * (rf / 0.32).min(1.0));
            let vx = -a.sin() * sp;
            let vy = a.cos() * sp;

            let is_plt = plt_left > 0;
            if is_plt { plt_left -= 1; }
            mols[p_cursor] = Molecule {
                pos: [px, py],
                vel: [vx, vy],
                kind: if is_plt { KIND_PLATELET } else { KIND_PLASMA },
                host_cell: INVALID_ID,
                link_idx: INVALID_ID,
                flags: 0,
                o2_bound: 0.0,
                energy: rng.gen::<f32>(),
                phase: rng.gen::<f32>() * std::f32::consts::TAU,
                radius: if is_plt { rng.gen_range(2.0..2.8) } else { rng.gen_range(0.38..0.62) },
            };
            p_cursor += 1;
        }

        (cells, verts, mols, init_fluid, p_cursor as u32)
    }

    pub fn reset(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, rbc_count: u32, seed: u64) {
        self.seed = seed;
        self.params.rbc_count = rbc_count.clamp(24, MAX_CELLS);
        self.params.tick = 0;
        self.params.time = 0.0;
        self.params.selected_cell = INVALID_ID;
        self.vert_ping = 0;
        self.fluid_ping = 0;

        let (init_cells, init_verts, init_mols, init_fluid, actual_mols) =
            Self::build_initial_blood_dish(self.params.rbc_count, self.params.swirl_speed, seed);
        self.params.particle_count = actual_mols;

        queue.write_buffer(&self.cells_buf, 0, bytemuck::cast_slice(&init_cells));
        queue.write_buffer(&self.verts_bufs[0], 0, bytemuck::cast_slice(&init_verts));
        queue.write_buffer(&self.verts_bufs[1], 0, bytemuck::cast_slice(&init_verts));
        queue.write_buffer(&self.mols_buf, 0, bytemuck::cast_slice(&init_mols));
        queue.write_buffer(&self.vert_impulse_buf, 0, &vec![0u8; (TOTAL_VERTS * 2 * 4) as usize]);
        queue.write_buffer(&self.fluid_bufs[0], 0, bytemuck::cast_slice(&init_fluid));
        queue.write_buffer(&self.fluid_bufs[1], 0, bytemuck::cast_slice(&init_fluid));
        queue.write_buffer(&self.pressure_bufs[0], 0, &vec![0u8; (FLUID_CELLS * 4) as usize]);
        queue.write_buffer(&self.pressure_bufs[1], 0, &vec![0u8; (FLUID_CELLS * 4) as usize]);

        self.last_stats = self.read_stats(device, queue, true);
    }

    pub fn step_batch(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, steps: u32) {
        for _ in 0..steps {
            self.params.tick += 1;
            self.params.time += self.params.dt;
            queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));

            let mut enc = device.create_command_encoder(&Default::default());
            let vp = self.vert_ping;
            let fp = self.fluid_ping;
            let fluid_adv = 1 - fp;

            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_bind_group(0, &self.grid_bgs[vp], &[]);
                cp.set_pipeline(&self.clear_grids_pipe);
                cp.dispatch_workgroups((PGRID_CELLS + 255) / 256, 1, 1);

                cp.set_pipeline(&self.insert_verts_pipe);
                cp.dispatch_workgroups((self.params.rbc_count * MAX_VERTS + 255) / 256, 1, 1);

                cp.set_pipeline(&self.insert_mols_pipe);
                cp.dispatch_workgroups((self.params.particle_count + 255) / 256, 1, 1);

                cp.set_pipeline(&self.cell_geom_pipe);
                cp.set_bind_group(0, &self.geom_bgs[vp], &[]);
                cp.dispatch_workgroups((self.params.rbc_count + 63) / 64, 1, 1);

                cp.set_pipeline(&self.mol_step_pipe);
                cp.set_bind_group(0, &self.mol_step_bgs[vp][fp], &[]);
                cp.dispatch_workgroups((self.params.particle_count + 255) / 256, 1, 1);

                cp.set_pipeline(&self.mem_step_pipe);
                cp.set_bind_group(0, &self.mem_step_bgs[vp][fp], &[]);
                cp.dispatch_workgroups((self.params.rbc_count * MAX_VERTS + 255) / 256, 1, 1);
            }

            let next_vp = 1 - vp;
            self.vert_ping = next_vp;

            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                // 6-iteration PBD inextensible lipid bilayer + incompressible osmotic volume!
                cp.set_pipeline(&self.mem_pbd_pipe);
                cp.set_bind_group(0, &self.mem_pbd_bgs[next_vp], &[]);
                cp.dispatch_workgroups((self.params.rbc_count + 63) / 64, 1, 1);

                // Incompressible 256x256 circular Petri dish fluid solver (7 Jacobi iterations)
                let fwg = (FLUID_RES + 15) / 16;
                cp.set_pipeline(&self.fluid_advect_pipe);
                cp.set_bind_group(0, &self.fluid_advect_bgs[fp], &[]);
                cp.dispatch_workgroups(fwg, fwg, 1);

                cp.set_pipeline(&self.fluid_jacobi_pipe);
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

            queue.submit(Some(enc.finish()));
        }
    }

    pub fn read_stats(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, blocking: bool) -> SimStats {
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_bind_group(0, &self.stats_bg, &[]);
            cp.set_pipeline(&self.stats_clear_pipe);
            cp.dispatch_workgroups(1, 1, 1);
            cp.set_pipeline(&self.stats_cells_pipe);
            cp.dispatch_workgroups((self.params.rbc_count + 63) / 64, 1, 1);
            cp.set_pipeline(&self.stats_mols_pipe);
            cp.dispatch_workgroups((self.params.particle_count + 255) / 256, 1, 1);
        }
        enc.copy_buffer_to_buffer(&self.stats_buf, 0, &self.stats_readback, 0, std::mem::size_of::<StatsGpu>() as u64);
        queue.submit(Some(enc.finish()));

        if blocking {
            let slice = self.stats_readback.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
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

    pub fn read_all_cells(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<RbcCell> {
        let size = (MAX_CELLS as usize * std::mem::size_of::<RbcCell>()) as u64;
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.cells_buf, 0, &self.cells_readback, 0, size);
        queue.submit(Some(enc.finish()));

        let slice = self.cells_readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        device.poll(wgpu::Maintain::Wait);
        let mut out = vec![RbcCell::zeroed(); MAX_CELLS as usize];
        if rx.recv().ok().and_then(|r| r.ok()).is_some() {
            let data = slice.get_mapped_range();
            let s: &[RbcCell] = bytemuck::cast_slice(&data);
            out.copy_from_slice(s);
            drop(data);
            self.cells_readback.unmap();
        }
        out
    }

    pub fn pick_cell_at(&self, device: &wgpu::Device, queue: &wgpu::Queue, wx: f32, wy: f32) -> Option<(u32, RbcCell)> {
        let cells = self.read_all_cells(device, queue);
        let mut best: Option<(u32, RbcCell, f32)> = None;
        for (i, c) in cells.iter().enumerate() {
            if c.alive != 1 { continue; }
            let dx = c.centroid[0] - wx;
            let dy = c.centroid[1] - wy;
            let d2 = dx * dx + dy * dy;
            let r = (c.area / std::f32::consts::PI).sqrt().max(11.0) * 1.25;
            if d2 <= r * r && best.map_or(true, |b| d2 < b.2) {
                best = Some((i as u32, *c, d2));
            }
        }
        best.map(|(id, c, _)| (id, c))
    }

    pub fn find_featured_rbc_cluster(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> [f32; 2] {
        let cells = self.read_all_cells(device, queue);
        let mut best_score = -1.0f32;
        let mut best_pos = DISH_CENTER;
        for c in cells.iter().take(self.params.rbc_count as usize) {
            if c.alive != 1 { continue; }
            let dx = c.centroid[0] - DISH_CENTER[0];
            let dy = c.centroid[1] - DISH_CENTER[1];
            let dc = (dx * dx + dy * dy).sqrt();
            if dc > DISH_RADIUS - 180.0 || dc < 120.0 { continue; }

            let mut local_n = 0.0f32;
            let mut sx = 0.0f32;
            let mut sy = 0.0f32;
            for o in cells.iter().take(self.params.rbc_count as usize) {
                if o.alive != 1 { continue; }
                let ddx = o.centroid[0] - c.centroid[0];
                let ddy = o.centroid[1] - c.centroid[1];
                if ddx * ddx + ddy * ddy < 95.0 * 95.0 {
                    local_n += 1.0 + (o.rouleaux_links as f32) * 0.25;
                    sx += o.centroid[0];
                    sy += o.centroid[1];
                }
            }
            if local_n > best_score {
                best_score = local_n;
                best_pos = [c.centroid[0], c.centroid[1]];
                let _ = (sx, sy);
            }
        }
        best_pos
    }
}
