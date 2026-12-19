use crate::types::*;
use bytemuck::Zeroable;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use wgpu::util::DeviceExt;

/// Rust-side anatomical seed table matching the upgraded 120 mm anatomical heart_anatomy.wgsl (in mm!)
/// (a, b, r0, r1, side_flag: 0.0=front right, 1.0=front left, 3.0=back IVC, 4.0=back desc aorta, 5.0=back pulmonary)
const HEART_SEGS_MM: &[([f32; 2], [f32; 2], f32, f32, f32)] = &[
    // Circuit 0: Right Heart (SVC, RA, Tricuspid, RV, RV Outflow + Back IVC)
    ([93.0, 16.0], [97.0, 78.0], 7.2, 7.5, 0.0),
    ([95.0, 178.0], [98.0, 108.0], 7.4, 7.6, 3.0), // Back IVC
    ([99.0, 81.0], [102.0, 102.0], 11.8, 12.0, 0.0),
    ([102.0, 102.0], [114.0, 129.0], 9.8, 10.8, 0.0),
    ([114.0, 129.0], [135.0, 148.0], 10.5, 6.2, 0.0),
    ([118.0, 131.0], [126.0, 80.0], 9.0, 7.8, 0.0),
    // Circuit 1: Left Heart & Aorta (Pulm Veins, LA, Mitral, LV, Ascending Aorta, Arch, 3 Branches + Back Desc Aorta)
    ([202.0, 77.0], [176.0, 84.0], 3.8, 4.0, 1.0),
    ([200.0, 93.0], [176.0, 91.0], 3.8, 4.0, 1.0),
    ([173.0, 85.0], [165.0, 98.0], 11.2, 11.5, 1.0),
    ([165.0, 98.0], [164.0, 128.0], 9.8, 10.8, 1.0),
    ([164.0, 128.0], [163.0, 150.0], 10.5, 6.2, 1.0),
    ([157.0, 129.0], [144.0, 92.0], 9.2, 8.6, 1.0),
    ([144.0, 92.0], [142.0, 56.0], 9.8, 9.0, 1.0),
    // Iconic Aortic Arch (center=(165,56), R=23)
    ([142.0, 56.0], [149.0, 39.0], 8.6, 8.6, 1.0),
    ([149.0, 39.0], [165.0, 33.0], 8.6, 8.6, 1.0),
    ([165.0, 33.0], [181.0, 39.0], 8.6, 8.6, 1.0),
    ([181.0, 39.0], [188.0, 56.0], 8.6, 8.6, 1.0),
    // 3 Superior Aortic Arch Branches
    ([151.0, 38.0], [143.0, 15.0], 4.0, 3.6, 1.0),
    ([165.0, 33.0], [165.0, 13.0], 3.2, 2.9, 1.0),
    ([178.0, 38.0], [186.0, 15.0], 3.5, 3.2, 1.0),
    // Descending Thoracic Aorta (Back layer behind LA/LV!)
    ([188.0, 56.0], [185.0, 180.0], 8.4, 7.6, 4.0),
    // Circuit 2: Back Overpass (Pulmonary Trunk behind Ascending Aorta -> Left & Right Pulmonary Arteries!)
    ([126.0, 80.0], [136.0, 56.0], 7.6, 7.5, 5.0),
    ([136.0, 56.0], [202.0, 57.0], 6.8, 6.2, 5.0),
    ([136.0, 56.0], [76.0, 57.0], 6.4, 5.8, 5.0),
];

/// Exact Rust-side Wiggers phase info for HUD telemetry & zoomed cellular flow coupling!
pub fn wiggers_hud_info(phase: f32) -> (&'static str, f32, f32, f32) {
    let p = phase.rem_euclid(1.0);
    let label = if p < 0.13 {
        "Atrial Systole (P)"
    } else if p < 0.19 {
        "Isovolumetric Contraction (S1 LUB)"
    } else if p < 0.33 {
        "Rapid Ventricular Ejection"
    } else if p < 0.48 {
        "Reduced Ejection (T)"
    } else if p < 0.56 {
        "Isovolumetric Relaxation (S2 DUB)"
    } else if p < 0.74 {
        "Rapid Passive Filling"
    } else {
        "Diastasis (Resting Fill)"
    };

    let atrial_kick = if p < 0.13 { ((p / 0.13) * std::f32::consts::PI).sin() } else { 0.0 };
    let lv_p = if p >= 0.13 && p < 0.56 {
        let t = (p - 0.13) / 0.43;
        8.0 + 114.0 * (t.powf(0.78) * std::f32::consts::PI).sin()
    } else {
        5.0 + 5.0 * atrial_kick + 3.0 * ((p - 0.56) / 0.44).clamp(0.0, 1.0)
    };
    let ao_p = if p >= 0.19 && p < 0.49 {
        (lv_p - 2.0).max(80.0)
    } else {
        let dt_d = (p - 0.49).rem_euclid(1.0);
        let notch = (-((dt_d - 0.03) / 0.02).powi(2)).exp() * 5.0;
        102.0 * (-dt_d * 0.48).exp() + notch
    };
    let v_eject = if p >= 0.19 && p <= 0.48 {
        let t = (p - 0.19) / 0.29;
        1050.0 * (t.powf(0.68) * std::f32::consts::PI).sin()
    } else {
        0.0
    };
    (label, lv_p, ao_p, v_eject)
}

/// Sample approximate local blood velocity (mm/s) at `p_mm` for driving zoomed-in 7.82 um 3D RBCs inside the heart!
pub fn sample_heart_flow_mm_s(p_mm: [f32; 2], phase: f32) -> [f32; 2] {
    let (_, _, _, v_ej) = wiggers_hud_info(phase);
    let base_v = 140.0 + v_ej * 0.65;
    let mut best_d = f32::INFINITY;
    let mut best_dir = [1.0f32, 0.0f32];
    for &(a, b, r0, r1, _) in HEART_SEGS_MM {
        let pax = p_mm[0] - a[0];
        let pay = p_mm[1] - a[1];
        let bax = b[0] - a[0];
        let bay = b[1] - a[1];
        let l2 = (bax * bax + bay * bay).max(1e-4);
        let h = ((pax * bax + pay * bay) / l2).clamp(0.0, 1.0);
        let d = (pax - bax * h).hypot(pay - bay * h) - (r0 + (r1 - r0) * h);
        if d < best_d {
            best_d = d;
            let inv = l2.sqrt().recip();
            best_dir = [bax * inv, bay * inv];
        }
    }
    [best_dir[0] * base_v, best_dir[1] * base_v]
}

pub struct Simulation {
    pub params: SimParams,
    params_buf: wgpu::Buffer,

    rbcs_a: wgpu::Buffer,
    rbcs_b: wgpu::Buffer,
    pub rbc_ping: usize,

    plasma_buf: wgpu::Buffer,
    parcels_buf: wgpu::Buffer,

    _g_counts_buf: wgpu::Buffer,
    _g_items_buf: wgpu::Buffer,

    stats_buf: wgpu::Buffer,
    stats_readback: wgpu::Buffer,
    rbcs_readback: wgpu::Buffer,

    pipe_clear_grid: wgpu::ComputePipeline,
    pipe_insert_rbcs: wgpu::ComputePipeline,
    pipe_rbc_step: wgpu::ComputePipeline,
    pipe_plasma_step: wgpu::ComputePipeline,
    pipe_parcel_step: wgpu::ComputePipeline,
    pipe_stats_clear: wgpu::ComputePipeline,
    pipe_stats_rbcs: wgpu::ComputePipeline,
    pipe_stats_parcels: wgpu::ComputePipeline,

    bg_grid: [wgpu::BindGroup; 2],
    bg_rbc_step: [wgpu::BindGroup; 2],
    bg_plasma_step: [wgpu::BindGroup; 2],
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
        let bgl_prc = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_prc"),
            entries: &[u_e(0), rw_e(1)],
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
        let pipe_rbc_step = mk_pipe("rbc_step", &bgl_rbc, &sh_rbc, "main");
        let pipe_plasma_step = mk_pipe("plasma_step", &bgl_pls, &sh_pls, "main");
        let pipe_parcel_step = mk_pipe("parcel_step", &bgl_prc, &sh_prc, "main");
        let pipe_stats_clear = mk_pipe("stats_clear", &bgl_stats, &sh_stats, "stats_clear");
        let pipe_stats_rbcs = mk_pipe("stats_rbcs", &bgl_stats, &sh_stats, "stats_rbcs");
        let pipe_stats_parcels = mk_pipe("stats_parcels", &bgl_stats, &sh_stats, "stats_parcels");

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

        let bg_parcel_step = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_parcel_step"),
            layout: &bgl_prc,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: parcels_buf.as_entire_binding() },
            ],
        });

        let mk_stats_bg = |rbuf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_stats"),
                layout: &bgl_stats,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: rbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: parcels_buf.as_entire_binding() },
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
            parcels_buf,
            _g_counts_buf: g_counts_buf,
            _g_items_buf: g_items_buf,
            stats_buf,
            stats_readback,
            rbcs_readback,
            pipe_clear_grid,
            pipe_insert_rbcs,
            pipe_rbc_step,
            pipe_plasma_step,
            pipe_parcel_step,
            pipe_stats_clear,
            pipe_stats_rbcs,
            pipe_stats_parcels,
            bg_grid,
            bg_rbc_step,
            bg_plasma_step,
            bg_parcel_step,
            bg_stats,
            seed,
        };

        sim.step_seconds(device, queue, 0.25);
        sim
    }

    fn configure_params_for_mode(params: &mut SimParams, mode: SimMode) {
        params.sim_mode = mode as u32;
        params.selected_rbc = INVALID_ID;
        params.world_w = SLIDE_W_UM;
        params.world_h = SLIDE_H_UM;
        params.world_depth = SLIDE_DEPTH_UM;
        match mode {
            SimMode::StillSlide => {
                params.rbc_count = MAX_RBCS;
                params.plasma_count = MAX_PLASMA;
                params.zoom_active = 0.0;
            }
            SimMode::HeartCirculatory => {
                params.rbc_count = 720; // Live 240x240 um zoom cellular patch inside the 120 mm heart!
                params.plasma_count = 0;
                params.parcel_count = MAX_FLOW_PARCELS;
            }
        }
    }

    pub fn rbcs_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        (&self.rbcs_a, &self.rbcs_b)
    }

    pub fn plasma_buffer(&self) -> &wgpu::Buffer {
        &self.plasma_buf
    }

    pub fn parcels_buffer(&self) -> &wgpu::Buffer {
        &self.parcels_buf
    }

    fn random_morph_var(rng: &mut StdRng) -> f32 {
        let r: f32 = rng.gen();
        if r < 0.012 { -0.8 } else if r < 0.05 { rng.gen_range(0.35..0.85) } else { rng.gen_range(0.0..0.22) }
    }

    fn generate_initial_state(seed: u64, params: &SimParams) -> (Vec<Rbc3D>, Vec<Plasma3D>, Vec<FlowParcel>) {
        let mut rng = StdRng::seed_from_u64(seed);
        let is_heart = params.sim_mode == SimMode::HeartCirculatory as u32;
        let sw = if is_heart { ZOOM_PATCH_UM } else { SLIDE_W_UM };
        let sh = if is_heart { ZOOM_PATCH_UM } else { SLIDE_H_UM };
        let sd = SLIDE_DEPTH_UM;
        let count = (params.rbc_count as usize).min(MAX_RBCS as usize);

        let mut rbcs = vec![Rbc3D::zeroed(); MAX_RBCS as usize];
        let mut placed = 0usize;

        // Seed ~5% small 3-4 cell Rouleaux nuclei on the still slide
        let roul_budget = if is_heart { 0 } else { (count as f32 * 0.05) as usize };
        while placed + 5 < roul_budget {
            let chain_len = rng.gen_range(3..=5);
            let mut cx = rng.gen_range(24.0..(sw - 24.0));
            let mut cy = rng.gen_range(24.0..(sh - 24.0));
            let cz = rng.gen_range(4.8..(sd - 4.8));
            let mut ang = rng.gen_range(0.0..std::f32::consts::TAU);
            let tilt_z = rng.gen_range(-0.22..0.22);

            for _ in 0..chain_len {
                if placed >= roul_budget { break; }
                let mut nx = ang.cos();
                let mut ny = ang.sin();
                let mut nz = tilt_z;
                let nl = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-4);
                nx /= nl; ny /= nl; nz /= nl;

                rbcs[placed] = Rbc3D {
                    pos_r: [cx.clamp(6.0, sw - 6.0), cy.clamp(6.0, sh - 6.0), cz, RBC_RADIUS_UM * rng.gen_range(0.91..1.09)],
                    vel_o2: [0.0, 0.0, 0.0, 0.96],
                    axis_atp: [nx, ny, nz, 1.0],
                    omega_ph: [0.0, 0.0, 0.0, rng.gen_range(0.0..std::f32::consts::TAU)],
                    deform: [0.0; 4],
                    indent: [0.0; 4],
                    traits: [rng.gen_range(0.84..1.16), Self::random_morph_var(&mut rng), rng.gen_range(0.85..1.15), rng.gen_range(0.90..1.12)],
                    state: [1, 1, 0, placed as u32],
                };
                placed += 1;
                cx += nx * 2.45;
                cy += ny * 2.45;
                ang += rng.gen_range(-0.12..0.12);
            }
        }

        while placed < count {
            let x = rng.gen_range(4.0..(sw - 4.0));
            let y = rng.gen_range(4.0..(sh - 4.0));
            let z = rng.gen_range(2.4..(sd - 2.4));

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

        // Seed 24,000 hemodynamic blood flow parcels evenly across the 120 mm human heart & great vessels!
        let mut weights = Vec::with_capacity(HEART_SEGS_MM.len());
        let mut total_w = 0.0f32;
        for &(a, b, r0, r1, _) in HEART_SEGS_MM {
            let len = (b[0] - a[0]).hypot(b[1] - a[1]).max(1.0);
            let rm = 0.5 * (r0 + r1);
            total_w += len * rm * 2.0 + std::f32::consts::PI * rm * rm * 0.3;
            weights.push(total_w);
        }

        let mut parcels = Vec::with_capacity(MAX_FLOW_PARCELS as usize);
        for _ in 0..MAX_FLOW_PARCELS {
            let pick = rng.gen_range(0.0..total_w);
            let idx = weights.iter().position(|&w| w >= pick).unwrap_or(HEART_SEGS_MM.len() - 1);
            let (a, b, r0, r1, layer) = HEART_SEGS_MM[idx];
            let t = rng.gen_range(0.0..1.0);
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let len = dx.hypot(dy).max(1e-4);
            let tx = dx / len;
            let ty = dy / len;
            let r = (r0 + (r1 - r0) * t - 1.2).max(1.5);
            let lat = rng.gen_range(-1.0..1.0) * r;
            let px = a[0] + dx * t - ty * lat;
            let py = a[1] + dy * t + tx * lat;
            parcels.push(FlowParcel {
                pos_mm: [px, py],
                vel_mm_s: [tx * 120.0, ty * 120.0],
                prev_mm: [px, py],
                age_seed: rng.gen_range(0.0..1.0),
                side_flag: layer,
            });
        }

        (rbcs, plasma, parcels)
    }

    pub fn set_mode_and_reset(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mode: SimMode, seed: u64) {
        self.seed = seed;
        self.params.time = 0.0;
        self.params.tick = 0;
        self.params.heart_phase = 0.24; // start right in rapid systolic ejection!
        Self::configure_params_for_mode(&mut self.params, mode);
        self.rbc_ping = 0;

        let (rbcs, plasma, parcels) = Self::generate_initial_state(seed, &self.params);
        queue.write_buffer(&self.rbcs_a, 0, bytemuck::cast_slice(&rbcs));
        queue.write_buffer(&self.rbcs_b, 0, bytemuck::cast_slice(&rbcs));
        queue.write_buffer(&self.plasma_buf, 0, bytemuck::cast_slice(&plasma));
        queue.write_buffer(&self.parcels_buf, 0, bytemuck::cast_slice(&parcels));

        self.step_seconds(device, queue, 0.20);
    }

    /// Advance the physics by an exact physical duration `sim_seconds` (in real-world seconds!),
    /// subdivided cleanly into stable substeps (`<= 1/120 s` each) so 72 BPM = EXACTLY 72 beats per real minute!
    pub fn step_seconds(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, sim_seconds: f64) {
        if sim_seconds <= 1e-6 {
            return;
        }
        let max_sub_dt = 1.0 / 120.0;
        let substeps = ((sim_seconds / max_sub_dt).ceil() as u32).clamp(1, 20);
        let dt_sub = (sim_seconds / substeps as f64) as f32;

        let is_heart = self.params.sim_mode == SimMode::HeartCirculatory as u32;
        let run_rbcs = !is_heart || self.params.zoom_active > 0.05;

        let wg_grid = (GRID_CELLS + 255) / 256;
        let wg_rbc_ins = (self.params.rbc_count + 255) / 256;
        let wg_rbc = (self.params.rbc_count + 127) / 128;
        let wg_plasma = (self.params.plasma_count + 255) / 256;
        let wg_parcels = (self.params.parcel_count + 255) / 256;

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

            if is_heart {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&self.pipe_parcel_step);
                cp.set_bind_group(0, &self.bg_parcel_step, &[]);
                cp.dispatch_workgroups(wg_parcels, 1, 1);
            }

            if run_rbcs {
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
                if !is_heart && self.params.plasma_count > 0 {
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

    pub fn find_nearest_rbc(&self, device: &wgpu::Device, queue: &wgpu::Queue, world_um: [f64; 2], max_dist_um: f64) -> Option<(u32, Rbc3D)> {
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
