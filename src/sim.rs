use crate::types::*;
use bytemuck::Zeroable;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use wgpu::util::DeviceExt;

/// Rust-side seed segments across the ENTIRE 340 x 210 mm closed-loop circulatory network
/// (a, b, r0, r1, layer_flag: 0.0 = Main Circuit Layer 0, 1.0 = Back Pulmonary Overpass Layer 1)
const LOOP_SEGS_MM: &[([f32; 2], [f32; 2], f32, f32, f32)] = &[
    // Right Heart (RA, RV, Conus)
    ([137.0, 86.0], [139.0, 102.0], 11.0, 11.0, 0.0),
    ([140.0, 106.0], [150.0, 134.0], 11.0, 10.5, 0.0),
    ([150.0, 126.0], [155.0, 80.0], 9.0, 7.2, 0.0),
    // Left Heart (LA, LV, LVOT, Ascending Aorta)
    ([200.0, 84.0], [194.0, 100.0], 11.0, 11.0, 0.0),
    ([192.0, 106.0], [186.0, 138.0], 11.5, 10.5, 0.0),
    ([182.0, 120.0], [173.0, 82.0], 9.0, 8.2, 0.0),
    ([173.0, 82.0], [173.0, 48.0], 8.2, 7.8, 0.0),
    // Aortic Arch & Descending Aorta
    ([173.0, 48.0], [184.0, 26.0], 7.8, 7.6, 0.0),
    ([184.0, 26.0], [216.0, 22.0], 7.6, 7.5, 0.0),
    ([216.0, 22.0], [268.0, 30.0], 7.5, 7.4, 0.0),
    ([268.0, 30.0], [303.0, 74.0], 7.4, 7.2, 0.0),
    ([303.0, 74.0], [304.0, 136.0], 7.2, 6.8, 0.0),
    ([304.0, 136.0], [278.0, 174.0], 6.8, 6.2, 0.0),
    // 4-Branch Lower Systemic Vascular Bed
    ([278.0, 174.0], [170.0, 164.0], 2.5, 2.5, 0.0),
    ([170.0, 164.0], [62.0, 174.0], 2.5, 2.5, 0.0),
    ([278.0, 174.0], [170.0, 174.0], 2.5, 2.5, 0.0),
    ([170.0, 174.0], [62.0, 174.0], 2.5, 2.5, 0.0),
    ([278.0, 174.0], [170.0, 184.0], 2.5, 2.5, 0.0),
    ([170.0, 184.0], [62.0, 174.0], 2.5, 2.5, 0.0),
    ([278.0, 174.0], [170.0, 194.0], 2.4, 2.4, 0.0),
    ([170.0, 194.0], [62.0, 174.0], 2.4, 2.4, 0.0),
    // Inferior Vena Cava -> Right Atrium
    ([62.0, 174.0], [39.0, 140.0], 6.4, 6.8, 0.0),
    ([39.0, 140.0], [41.0, 100.0], 6.8, 7.0, 0.0),
    ([41.0, 100.0], [126.0, 96.0], 7.0, 7.2, 0.0),
    // Upper Systemic Branch -> 2-Branch Bed -> SVC -> RA
    ([182.0, 26.0], [138.0, 24.0], 4.6, 4.0, 0.0),
    ([138.0, 24.0], [102.0, 21.0], 2.5, 2.5, 0.0),
    ([102.0, 21.0], [66.0, 32.0], 2.5, 2.5, 0.0),
    ([138.0, 24.0], [102.0, 31.0], 2.5, 2.5, 0.0),
    ([102.0, 31.0], [66.0, 32.0], 2.5, 2.5, 0.0),
    ([66.0, 32.0], [56.0, 62.0], 5.0, 5.8, 0.0),
    ([56.0, 62.0], [126.0, 84.0], 5.8, 6.6, 0.0),
    // Layer 1: Back Pulmonary Overpass (behind Ascending Aorta!)
    ([155.0, 77.0], [170.0, 60.0], 6.4, 6.4, 1.0),
    ([170.0, 60.0], [208.0, 56.0], 6.4, 6.4, 1.0),
    // Layer 0: Pulmonary Artery -> 3-Branch Pulmonary Bed -> Pulmonary Vein -> LA
    ([208.0, 56.0], [244.0, 54.0], 6.2, 5.2, 0.0),
    ([244.0, 54.0], [238.0, 72.0], 2.6, 2.6, 0.0),
    ([238.0, 72.0], [244.0, 88.0], 2.6, 2.6, 0.0),
    ([244.0, 54.0], [250.0, 72.0], 2.6, 2.6, 0.0),
    ([250.0, 72.0], [244.0, 88.0], 2.6, 2.6, 0.0),
    ([244.0, 54.0], [264.0, 72.0], 2.6, 2.6, 0.0),
    ([264.0, 72.0], [244.0, 88.0], 2.6, 2.6, 0.0),
    ([244.0, 88.0], [208.0, 88.0], 5.4, 6.0, 0.0),
];

pub fn cardiac_phase_label(phase: f32) -> &'static str {
    let p = phase.rem_euclid(1.0);
    if p < 0.13 {
        "Atrial Systole (P)"
    } else if p < 0.18 {
        "Isovolumetric Contraction (S1 LUB)"
    } else if p < 0.34 {
        "Rapid Ventricular Ejection"
    } else if p < 0.46 {
        "Reduced Ejection (T)"
    } else if p < 0.54 {
        "Isovolumetric Relaxation (S2 DUB)"
    } else if p < 0.74 {
        "Rapid Passive Filling"
    } else {
        "Diastasis (Resting Fill)"
    }
}

pub struct Simulation {
    pub params: SimParams,
    params_buf: wgpu::Buffer,

    // Mode 0: Still Microscope Slide (10,000 3D RBCs + 6,144 Platelets)
    pub rbcs_a: wgpu::Buffer,
    pub rbcs_b: wgpu::Buffer,
    pub rbc_ping: usize,
    pub plasma_buf: wgpu::Buffer,
    _g_counts_buf: wgpu::Buffer,
    _g_items_buf: wgpu::Buffer,

    // Mode 1: Real 2D Incompressible Navier-Stokes Fluid Grid (512 x 320 x 2 layers) + 48,000 Streamline Tracers
    pub fluid_vel_a: wgpu::Buffer,
    pub fluid_vel_b: wgpu::Buffer,
    pub fluid_pres_buf: wgpu::Buffer,
    _fluid_div_buf: wgpu::Buffer,
    _fluid_solid_buf: wgpu::Buffer,
    pub valve_buf: wgpu::Buffer,
    valve_readback: wgpu::Buffer,
    pub parcels_buf: wgpu::Buffer,

    stats_buf: wgpu::Buffer,
    stats_readback: wgpu::Buffer,
    rbcs_readback: wgpu::Buffer,

    // Slide Compute Pipelines
    pipe_clear_grid: wgpu::ComputePipeline,
    pipe_insert_rbcs: wgpu::ComputePipeline,
    pipe_rbc_step: wgpu::ComputePipeline,
    pipe_plasma_step: wgpu::ComputePipeline,

    // Navier-Stokes Fluid + Valve FSI + Parcel Pipelines
    pipe_fluid_solid: wgpu::ComputePipeline,
    pipe_fluid_advect: wgpu::ComputePipeline,
    pipe_fluid_div: wgpu::ComputePipeline,
    pipe_fluid_pres_red: wgpu::ComputePipeline,
    pipe_fluid_pres_black: wgpu::ComputePipeline,
    pipe_fluid_project: wgpu::ComputePipeline,
    pipe_valve_step: wgpu::ComputePipeline,
    pipe_parcel_step: wgpu::ComputePipeline,

    pipe_stats_clear: wgpu::ComputePipeline,
    pipe_stats_rbcs: wgpu::ComputePipeline,
    pipe_stats_parcels: wgpu::ComputePipeline,

    bg_grid: [wgpu::BindGroup; 2],
    bg_rbc_step: [wgpu::BindGroup; 2],
    bg_plasma_step: [wgpu::BindGroup; 2],
    bg_fluid_ab: wgpu::BindGroup, // vel_in = A, vel_out = B
    bg_fluid_ba: wgpu::BindGroup, // vel_in = B, vel_out = A
    bg_parcel_step: wgpu::BindGroup,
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

        let (rbcs_init, plasma_init, parcels_init) = Self::generate_initial_state(seed, &params);
        let init_pres = Self::generate_initial_pressures();
        let init_vel = vec![[0.0f32; 4]; FLUID_TOTAL_CELLS as usize];
        let init_solid = vec![[10.0f32, 0.0, 0.0, 0.0]; FLUID_TOTAL_CELLS as usize];
        let init_valves = ValveState::default();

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
        let parcels_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("flow_parcels"),
            contents: bytemuck::cast_slice(&parcels_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let fluid_vel_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_vel_a"),
            contents: bytemuck::cast_slice(&init_vel),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let fluid_vel_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_vel_b"),
            contents: bytemuck::cast_slice(&init_vel),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let fluid_pres_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_pres"),
            contents: bytemuck::cast_slice(&init_pres),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let fluid_div_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fluid_div"),
            size: (FLUID_TOTAL_CELLS as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let fluid_solid_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fluid_solid"),
            contents: bytemuck::cast_slice(&init_solid),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let valve_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("valve_state"),
            contents: bytemuck::bytes_of(&init_valves),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        });
        let valve_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("valve_readback"),
            size: std::mem::size_of::<ValveState>() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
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
        let heart = include_str!("shaders/heart_anatomy.wgsl");
        let load = |label: &str, body: &str, with_heart: bool| {
            let src = if with_heart {
                format!("{common}\n{heart}\n{body}")
            } else {
                format!("{common}\n{body}")
            };
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };

        let sh_grid = load("grid", include_str!("shaders/grid.wgsl"), false);
        let sh_rbc = load("rbc_step", include_str!("shaders/rbc_step.wgsl"), false);
        let sh_pls = load("plasma_step", include_str!("shaders/plasma_step.wgsl"), false);
        let sh_fluid = load("fluid_step", include_str!("shaders/fluid_step.wgsl"), true);
        let sh_prc = load("parcel_step", include_str!("shaders/parcel_step.wgsl"), true);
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
        let bgl_fluid = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_fluid"),
            entries: &[u_e(0), ro_e(1), rw_e(2), rw_e(3), rw_e(4), rw_e(5), rw_e(6)],
        });
        let bgl_prc = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_prc"),
            entries: &[u_e(0), rw_e(1), ro_e(2), ro_e(3)],
        });
        let bgl_stats = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_stats"),
            entries: &[u_e(0), ro_e(1), ro_e(2), rw_e(3)],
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

        let pipe_fluid_solid = mk_pipe("fluid_solid", &bgl_fluid, &sh_fluid, "cs_solid");
        let pipe_fluid_advect = mk_pipe("fluid_advect", &bgl_fluid, &sh_fluid, "cs_advect");
        let pipe_fluid_div = mk_pipe("fluid_div", &bgl_fluid, &sh_fluid, "cs_divergence");
        let pipe_fluid_pres_red = mk_pipe("fluid_pres_red", &bgl_fluid, &sh_fluid, "cs_pressure_red");
        let pipe_fluid_pres_black = mk_pipe("fluid_pres_black", &bgl_fluid, &sh_fluid, "cs_pressure_black");
        let pipe_fluid_project = mk_pipe("fluid_project", &bgl_fluid, &sh_fluid, "cs_project");
        let pipe_valve_step = mk_pipe("valve_step", &bgl_fluid, &sh_fluid, "cs_valve_step");
        let pipe_parcel_step = mk_pipe("parcel_step", &bgl_prc, &sh_prc, "main");

        let pipe_stats_clear = mk_pipe("stats_clear", &bgl_stats, &sh_stats, "stats_clear");
        let pipe_stats_rbcs = mk_pipe("stats_rbcs", &bgl_stats, &sh_stats, "stats_rbcs");
        let pipe_stats_parcels = mk_pipe("stats_parcels", &bgl_stats, &sh_stats, "stats_parcels");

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
            mk_bg("bg_rbc_ab", &bgl_rbc, &[&params_buf, &rbcs_a, &rbcs_b, &g_counts_buf, &g_items_buf]),
            mk_bg("bg_rbc_ba", &bgl_rbc, &[&params_buf, &rbcs_b, &rbcs_a, &g_counts_buf, &g_items_buf]),
        ];
        let bg_plasma_step = [
            mk_bg("bg_pls_a", &bgl_pls, &[&params_buf, &plasma_buf, &rbcs_a, &g_counts_buf, &g_items_buf]),
            mk_bg("bg_pls_b", &bgl_pls, &[&params_buf, &plasma_buf, &rbcs_b, &g_counts_buf, &g_items_buf]),
        ];
        let bg_fluid_ab = mk_bg(
            "bg_fluid_ab",
            &bgl_fluid,
            &[&params_buf, &fluid_vel_a, &fluid_vel_b, &fluid_pres_buf, &fluid_div_buf, &fluid_solid_buf, &valve_buf],
        );
        let bg_fluid_ba = mk_bg(
            "bg_fluid_ba",
            &bgl_fluid,
            &[&params_buf, &fluid_vel_b, &fluid_vel_a, &fluid_pres_buf, &fluid_div_buf, &fluid_solid_buf, &valve_buf],
        );
        let bg_parcel_step = mk_bg(
            "bg_prc",
            &bgl_prc,
            &[&params_buf, &parcels_buf, &fluid_vel_a, &fluid_solid_buf],
        );
        let bg_stats = [
            mk_bg("bg_stats_a", &bgl_stats, &[&params_buf, &rbcs_a, &parcels_buf, &stats_buf]),
            mk_bg("bg_stats_b", &bgl_stats, &[&params_buf, &rbcs_b, &parcels_buf, &stats_buf]),
        ];

        let mut sim = Self {
            params,
            params_buf,
            rbcs_a,
            rbcs_b,
            rbc_ping: 0,
            plasma_buf,
            _g_counts_buf: g_counts_buf,
            _g_items_buf: g_items_buf,
            fluid_vel_a,
            fluid_vel_b,
            fluid_pres_buf,
            _fluid_div_buf: fluid_div_buf,
            _fluid_solid_buf: fluid_solid_buf,
            valve_buf,
            valve_readback,
            parcels_buf,
            stats_buf,
            stats_readback,
            rbcs_readback,
            pipe_clear_grid,
            pipe_insert_rbcs,
            pipe_rbc_step,
            pipe_plasma_step,
            pipe_fluid_solid,
            pipe_fluid_advect,
            pipe_fluid_div,
            pipe_fluid_pres_red,
            pipe_fluid_pres_black,
            pipe_fluid_project,
            pipe_valve_step,
            pipe_parcel_step,
            pipe_stats_clear,
            pipe_stats_rbcs,
            pipe_stats_parcels,
            bg_grid,
            bg_rbc_step,
            bg_plasma_step,
            bg_fluid_ab,
            bg_fluid_ba,
            bg_parcel_step,
            bg_stats,
            seed,
        };

        // Brief warm-up so Navier-Stokes velocity/pressure fields and valves start smoothly energized!
        sim.step_seconds(device, queue, 0.25);
        sim
    }

    pub fn current_rbc_buf(&self) -> &wgpu::Buffer {
        if self.rbc_ping == 0 { &self.rbcs_a } else { &self.rbcs_b }
    }

    fn configure_params_for_mode(params: &mut SimParams, mode: SimMode) {
        params.sim_mode = mode as u32;
        params.world_w = SLIDE_W_UM;
        params.world_h = SLIDE_H_UM;
        params.world_depth = SLIDE_DEPTH_UM;
        params.rbc_count = MAX_RBCS;
        params.plasma_count = MAX_PLASMA;
        params.parcel_count = MAX_FLOW_PARCELS;
        params.selected_rbc = INVALID_ID;
        params.brush_mode = 0;
        params.fluid_dx_mm = HEART_WORLD_W_MM / FLUID_W as f32;
    }

    fn random_morph_var(rng: &mut StdRng) -> f32 {
        let u: f32 = rng.gen();
        if u < 0.015 {
            -1.0 // polychromatic reticulocyte (~1.5%)
        } else if u < 0.06 {
            rng.gen_range(0.55..0.95)
        } else if u < 0.16 {
            rng.gen_range(0.15..0.55)
        } else {
            rng.gen_range(-0.15..0.15)
        }
    }

    fn generate_initial_pressures() -> Vec<f32> {
        let mut p = vec![8.0f32; FLUID_TOTAL_CELLS as usize];
        for y in 0..FLUID_H {
            let ym = (y as f32 + 0.5) * (HEART_WORLD_H_MM / FLUID_H as f32);
            for x in 0..FLUID_W {
                let xm = (x as f32 + 0.5) * (HEART_WORLD_W_MM / FLUID_W as f32);
                let id0 = (y * FLUID_W + x) as usize;
                let id1 = (FLUID_CELLS_PER_LAYER + y * FLUID_W + x) as usize;
                // Systemic arterial side starts at physiological 82 mmHg Windkessel diastolic pressure!
                if (xm > 165.0 && ym < 72.0) || (xm > 275.0 && ym < 170.0) {
                    p[id0] = 82.0;
                } else if xm > 170.0 && xm < 205.0 && ym > 105.0 && ym < 152.0 {
                    p[id0] = 105.0; // LV starting right in early systole
                } else {
                    p[id0] = 7.0;
                }
                p[id1] = 18.0; // Pulmonary Overpass
            }
        }
        p
    }

    fn generate_initial_state(seed: u64, _params: &SimParams) -> (Vec<Rbc3D>, Vec<Plasma3D>, Vec<FlowParcel>) {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut rbcs = vec![Rbc3D::zeroed(); MAX_RBCS as usize];
        let sd = SLIDE_DEPTH_UM;
        let mut placed = 0usize;

        // 1. Still Slide: natural 2-4 cell Rouleaux stacks (~16%) + individual free 3D biconcave discs
        while placed < (MAX_RBCS as usize / 6) && placed + 4 < MAX_RBCS as usize {
            let stack_len = rng.gen_range(2..=4);
            let cx = rng.gen_range(26.0..(SLIDE_W_UM - 26.0));
            let cy = rng.gen_range(26.0..(SLIDE_H_UM - 26.0));
            let cz = rng.gen_range(4.8..(sd - 4.8));
            let phi = rng.gen_range(0.0..std::f32::consts::TAU);
            let ax_x = phi.cos() * 0.94;
            let ax_y = phi.sin() * 0.94;
            let ax_z = rng.gen_range(-0.28..0.28);
            let inv = (ax_x * ax_x + ax_y * ax_y + ax_z * ax_z).sqrt().max(1e-4);
            let (nx, ny, nz) = (ax_x / inv, ax_y / inv, ax_z / inv);

            for k in 0..stack_len {
                let off = (k as f32 - 0.5 * (stack_len as f32 - 1.0)) * 2.42;
                let morph = Self::random_morph_var(&mut rng);
                let rad = RBC_RADIUS_UM * rng.gen_range(0.91..1.09) * if morph < -0.5 { 1.12 } else { 1.0 };
                rbcs[placed] = Rbc3D {
                    pos_r: [(cx + nx * off).clamp(6.0, SLIDE_W_UM - 6.0), (cy + ny * off).clamp(6.0, SLIDE_H_UM - 6.0), (cz + nz * off).clamp(2.2, sd - 2.2), rad],
                    vel_o2: [0.0, 0.0, 0.0, 0.96],
                    axis_atp: [nx, ny, nz, 1.0],
                    omega_ph: [0.0, 0.0, 0.0, rng.gen_range(0.0..std::f32::consts::TAU)],
                    deform: [0.0; 4],
                    indent: [0.0; 4],
                    traits: [rng.gen_range(0.84..1.16), morph, rng.gen_range(0.85..1.15), rng.gen_range(0.90..1.12)],
                    state: [1, 1, 0, placed as u32],
                };
                placed += 1;
            }
        }

        while placed < MAX_RBCS as usize {
            let x = rng.gen_range(6.0..(SLIDE_W_UM - 6.0));
            let y = rng.gen_range(6.0..(SLIDE_H_UM - 6.0));
            let z = rng.gen_range(2.2..(sd - 2.2));
            let u: f32 = rng.gen();
            let nz: f32 = if u < 0.70 {
                rng.gen_range(0.86..1.0) * if rng.gen_bool(0.5) { 1.0 } else { -1.0 }
            } else if u < 0.90 {
                rng.gen_range(0.38..0.86) * if rng.gen_bool(0.5) { 1.0 } else { -1.0 }
            } else {
                rng.gen_range(-0.38..0.38)
            };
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
                traits: [rng.gen_range(0.84..1.16), morph, rng.gen_range(0.85..1.15), rng.gen_range(0.90..1.12)],
                state: [1, 0, 0, placed as u32],
            };
            placed += 1;
        }

        let mut plasma = Vec::with_capacity(MAX_PLASMA as usize);
        for i in 0..MAX_PLASMA {
            let is_plt = i < 620;
            plasma.push(Plasma3D {
                pos: [rng.gen_range(4.0..(SLIDE_W_UM - 4.0)), rng.gen_range(4.0..(SLIDE_H_UM - 4.0)), rng.gen_range(1.5..(sd - 1.5))],
                radius: if is_plt { rng.gen_range(0.65..1.05) } else { rng.gen_range(0.14..0.25) },
                vel: [0.0, 0.0],
                kind: if is_plt { 1 } else { 0 },
                phase: rng.gen_range(0.0..std::f32::consts::TAU),
            });
        }

        // 2. Seed 48,000 passive blood tracers evenly across the ENTIRE 340x210 mm closed double-loop circulatory system!
        let mut weights = Vec::with_capacity(LOOP_SEGS_MM.len());
        let mut total_w = 0.0f32;
        for &(a, b, r0, r1, _) in LOOP_SEGS_MM {
            let len = (b[0] - a[0]).hypot(b[1] - a[1]).max(1.0);
            let rm = 0.5 * (r0 + r1);
            total_w += len * rm * 2.0 + std::f32::consts::PI * rm * rm * 0.25;
            weights.push(total_w);
        }

        let mut parcels = Vec::with_capacity(MAX_FLOW_PARCELS as usize);
        for _ in 0..MAX_FLOW_PARCELS {
            let pick = rng.gen_range(0.0..total_w);
            let idx = weights.iter().position(|&w| w >= pick).unwrap_or(LOOP_SEGS_MM.len() - 1);
            let (a, b, r0, r1, layer) = LOOP_SEGS_MM[idx];
            let t = rng.gen_range(0.0..1.0);
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let len = dx.hypot(dy).max(1e-4);
            let tx = dx / len;
            let ty = dy / len;
            let r = (r0 + (r1 - r0) * t - 0.8).max(1.2);
            let lat = rng.gen_range(-1.0..1.0) * r;
            let px = a[0] + dx * t - ty * lat;
            let py = a[1] + dy * t + tx * lat;
            parcels.push(FlowParcel {
                pos_mm: [px, py],
                vel_mm_s: [tx * 100.0, ty * 100.0],
                prev_mm: [px, py],
                age_seed: rng.gen_range(0.0..1.0),
                layer_flag: layer,
            });
        }

        (rbcs, plasma, parcels)
    }

    pub fn set_mode_and_reset(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mode: SimMode, seed: u64) {
        self.seed = seed;
        self.params.time = 0.0;
        self.params.tick = 0;
        self.params.heart_phase = 0.24;
        Self::configure_params_for_mode(&mut self.params, mode);
        self.rbc_ping = 0;

        let (rbcs, plasma, parcels) = Self::generate_initial_state(seed, &self.params);
        let init_pres = Self::generate_initial_pressures();
        let init_vel = vec![[0.0f32; 4]; FLUID_TOTAL_CELLS as usize];
        let init_valves = ValveState::default();

        queue.write_buffer(&self.rbcs_a, 0, bytemuck::cast_slice(&rbcs));
        queue.write_buffer(&self.rbcs_b, 0, bytemuck::cast_slice(&rbcs));
        queue.write_buffer(&self.plasma_buf, 0, bytemuck::cast_slice(&plasma));
        queue.write_buffer(&self.parcels_buf, 0, bytemuck::cast_slice(&parcels));
        queue.write_buffer(&self.fluid_vel_a, 0, bytemuck::cast_slice(&init_vel));
        queue.write_buffer(&self.fluid_vel_b, 0, bytemuck::cast_slice(&init_vel));
        queue.write_buffer(&self.fluid_pres_buf, 0, bytemuck::cast_slice(&init_pres));
        queue.write_buffer(&self.valve_buf, 0, bytemuck::bytes_of(&init_valves));

        self.step_seconds(device, queue, 0.25);
    }

    /// Exact wall-clock physical stepping (`<= 1/120 s` per substep -> 72 BPM = EXACTLY 72 beats/minute!)
    pub fn step_seconds(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, sim_seconds: f64) {
        if sim_seconds <= 1e-6 {
            return;
        }
        let max_sub_dt = 1.0 / 120.0;
        let substeps = ((sim_seconds / max_sub_dt).ceil() as u32).clamp(1, 20);
        let dt_sub = (sim_seconds / substeps as f64) as f32;

        let is_heart = self.params.sim_mode == SimMode::HeartCirculatory as u32;

        let wg_grid = (GRID_CELLS + 255) / 256;
        let wg_rbc_ins = (self.params.rbc_count + 255) / 256;
        let wg_rbc = (self.params.rbc_count + 127) / 128;
        let wg_plasma = (self.params.plasma_count + 255) / 256;
        let wg_parcels = (self.params.parcel_count + 255) / 256;
        let wg_fx = (FLUID_W + 7) / 8;
        let wg_fy = (FLUID_H + 7) / 8;

        for _ in 0..substeps {
            self.params.tick = self.params.tick.wrapping_add(1);
            self.params.dt = dt_sub;
            self.params.time += dt_sub;
            let beats_per_sec = self.params.heart_bpm / 60.0;
            self.params.heart_phase = (self.params.heart_phase + beats_per_sec * dt_sub).rem_euclid(1.0);
            queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.params));

            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("sim_substep") });

            if is_heart {
                // REAL 2D Incompressible Navier-Stokes Fluid Step + Pressure-Driven Heart Valve FSI!
                // 1. Rasterize moving heart myocardium & flexible curved FSI valves
                {
                    let mut cp = enc.begin_compute_pass(&Default::default());
                    cp.set_pipeline(&self.pipe_fluid_solid);
                    cp.set_bind_group(0, &self.bg_fluid_ab, &[]);
                    cp.dispatch_workgroups(wg_fx, wg_fy, 2);
                }
                // 2. RK2 Semi-Lagrangian Advection + Blood Viscosity + Vorticity Confinement (A -> B)
                {
                    let mut cp = enc.begin_compute_pass(&Default::default());
                    cp.set_pipeline(&self.pipe_fluid_advect);
                    cp.set_bind_group(0, &self.bg_fluid_ab, &[]);
                    cp.dispatch_workgroups(wg_fx, wg_fy, 2);
                }
                // 3. Exact Divergence + Moving-Wall Flux (reads B)
                {
                    let mut cp = enc.begin_compute_pass(&Default::default());
                    cp.set_pipeline(&self.pipe_fluid_div);
                    cp.set_bind_group(0, &self.bg_fluid_ba, &[]);
                    cp.dispatch_workgroups(wg_fx, wg_fy, 2);
                }
                // 4. 28 Red-Black SOR Poisson Pressure Sweeps (56 half-passes in real mmHg!)
                for _ in 0..28 {
                    let mut cp = enc.begin_compute_pass(&Default::default());
                    cp.set_pipeline(&self.pipe_fluid_pres_red);
                    cp.set_bind_group(0, &self.bg_fluid_ba, &[]);
                    cp.dispatch_workgroups(wg_fx, wg_fy, 2);

                    cp.set_pipeline(&self.pipe_fluid_pres_black);
                    cp.set_bind_group(0, &self.bg_fluid_ba, &[]);
                    cp.dispatch_workgroups(wg_fx, wg_fy, 2);
                }
                // 5. Velocity Projection (B -> A, enforces div(u)=0 + curl vorticity + Layer 0<->1 portals)
                {
                    let mut cp = enc.begin_compute_pass(&Default::default());
                    cp.set_pipeline(&self.pipe_fluid_project);
                    cp.set_bind_group(0, &self.bg_fluid_ba, &[]);
                    cp.dispatch_workgroups(wg_fx, wg_fy, 2);
                }
                // 6. Real Navier-Stokes Pressure-Driven Valve Dynamics (4 valves, 1 thread!)
                {
                    let mut cp = enc.begin_compute_pass(&Default::default());
                    cp.set_pipeline(&self.pipe_valve_step);
                    cp.set_bind_group(0, &self.bg_fluid_ab, &[]);
                    cp.dispatch_workgroups(1, 1, 1);
                }
                // 7. Advect 48,000 Passive Blood Streamline Tracers through the Navier-Stokes velocity field (reads A)
                {
                    let mut cp = enc.begin_compute_pass(&Default::default());
                    cp.set_pipeline(&self.pipe_parcel_step);
                    cp.set_bind_group(0, &self.bg_parcel_step, &[]);
                    cp.dispatch_workgroups(wg_parcels, 1, 1);
                }
            } else {
                // Smooth High-Performance Still Microscope Slide (10,000 3D RBCs + 6,144 Platelets)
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
                    cp.set_bind_group(0, &self.bg_plasma_step[r_out], &[]);
                    cp.dispatch_workgroups(wg_plasma, 1, 1);
                }
                self.rbc_ping = r_out;
            }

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

            cp.set_pipeline(&self.pipe_stats_parcels);
            cp.set_bind_group(0, &self.bg_stats[self.rbc_ping], &[]);
            cp.dispatch_workgroups((self.params.parcel_count + 255) / 256, 1, 1);
        }
        enc.copy_buffer_to_buffer(&self.stats_buf, 0, &self.stats_readback, 0, std::mem::size_of::<StatsGpu>() as u64);
        enc.copy_buffer_to_buffer(&self.valve_buf, 0, &self.valve_readback, 0, std::mem::size_of::<ValveState>() as u64);
        queue.submit(Some(enc.finish()));

        let s_slice = self.stats_readback.slice(..);
        let v_slice = self.valve_readback.slice(..);
        let (tx1, rx1) = std::sync::mpsc::channel();
        let (tx2, rx2) = std::sync::mpsc::channel();
        s_slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx1.send(r); });
        v_slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx2.send(r); });
        device.poll(wgpu::Maintain::Wait);
        let _ = rx1.recv();
        let _ = rx2.recv();

        let gpu: StatsGpu = *bytemuck::from_bytes(&s_slice.get_mapped_range());
        let valves: ValveState = *bytemuck::from_bytes(&v_slice.get_mapped_range());
        self.stats_readback.unmap();
        self.valve_readback.unmap();

        let intact = gpu.intact_rbcs.max(1);
        let p_n = self.params.parcel_count.max(1) as f32;
        SimStats {
            intact_rbcs: gpu.intact_rbcs,
            rouleaux_rbcs: gpu.rouleaux_rbcs,
            edge_on_rbcs: gpu.edge_on_rbcs,
            indented_rbcs: gpu.indented_rbcs,
            mean_o2_pct: (gpu.sum_o2_x1000 as f32 / (intact as f32 * 10.0)).clamp(0.0, 100.0),
            max_flow_cm_s: gpu.max_flow_mm_s as f32 * 0.1,
            mean_flow_cm_s: (gpu.sum_flow_mm_s as f32 / p_n) * 0.1,
            valves,
        }
    }

    pub fn find_nearest_rbc(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world_um: [f64; 2],
        max_dist_um: f32,
    ) -> Option<(u32, Rbc3D)> {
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
        let rbcs: &[Rbc3D] = bytemuck::cast_slice(&data);
        let mut best: Option<(u32, Rbc3D, f32)> = None;
        let max_d2 = max_dist_um * max_dist_um;

        for (i, &c) in rbcs.iter().take(self.params.rbc_count as usize).enumerate() {
            if c.state[0] != 1 { continue; }
            let dx = c.pos_r[0] - world_um[0] as f32;
            let dy = c.pos_r[1] - world_um[1] as f32;
            let d2 = dx * dx + dy * dy;
            if d2 < max_d2 && best.map_or(true, |b| d2 < b.2) {
                best = Some((i as u32, c, d2));
            }
        }
        drop(data);
        self.rbcs_readback.unmap();
        best.map(|(id, c, _)| (id, c))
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
}
