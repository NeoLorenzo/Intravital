use bytemuck::{Pod, Zeroable};

pub const MAX_RBCS: u32 = 10_000;
pub const VESSEL_RBCS_CAP: u32 = 7_000; // Pool supporting full 1.55x vasodilation (55.8 um lumen) at ~33.5% H_T
pub const VESSEL_TARGET_HT: f64 = 0.335; // Pries & Secomb (1992) tube hematocrit for D = 36 um (H_D = 0.43)
pub const RBC_VOL_UM3: f64 = 94.08; // Exact Evans & Fung (1972) mean human RBC volume (um^3)
pub const MAX_PLASMA: u32 = 2_048;  // Subtle natural plasma chylomicrons (optical depth / Tyndall scatter)
pub const PLAQUE_BINS: usize = 128;
pub const INVALID_ID: u32 = 0xFFFF_FFFF;

pub const GRID_W: u32 = 128;
pub const GRID_H: u32 = 80;
pub const GRID_CELLS: u32 = GRID_W * GRID_H;
pub const BUCKET_CAP: u32 = 48;

// Real human erythrocyte & microscope dimensions (micrometers)
pub const RBC_RADIUS_UM: f32 = 3.91; // 7.82 um average diameter (Evans & Fung 1972)
pub const SLIDE_W_UM: f32 = 800.0;
pub const SLIDE_H_UM: f32 = 500.0;
pub const SLIDE_DEPTH_UM: f32 = 16.0;

// 21:1 Side-View Human Arteriole dimensions (micrometers)
pub const VESSEL_LEN_UM: f32 = 760.0;
pub const VESSEL_STAGE_H_UM: f32 = 240.0;
pub const VESSEL_CENTER_Y_UM: f32 = 120.0;
pub const VESSEL_BASE_R_UM: f32 = 18.0; // 36 um healthy lumen diameter -> 760 / 36 = 21.1 : 1 length ratio
pub const VESSEL_DEPTH_UM: f32 = 64.0;  // Clears max 1.55x dilation (55.8 um diameter) inside Depth32Float
pub const VESSEL_BASE_U_MEAN_UM_S: f32 = 3600.0; // 3.6 mm/s mean arteriolar flow (~6.2 mm/s core, ~970 s^-1 wall shear)
pub const TONE_MIN: f32 = 0.35;
pub const TONE_MAX: f32 = 1.55;
pub const SEAL_MIN_RY_UM: f32 = 1.35; // < 2.7 um lumen diameter blocks unlysed RBC passage

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum SimMode {
    StillSlide = 0,
    ArterioleVessel = 1,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum VesselBrushTool {
    AddPlaque = 0,
    RemovePlaque = 1,
    ConstrictWall = 2,
    DilateWall = 3,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Rbc3D {
    pub pos_r: [f32; 4],    // (x, y, z, radius_um)
    pub vel_o2: [f32; 4],   // (vx, vy, vz, o2_sat)
    pub axis_atp: [f32; 4], // (nx, ny, nz, atp)
    pub omega_ph: [f32; 4], // (wx, wy, wz, phase)
    pub deform: [f32; 4],   // (stretch_x, sym_flat, cup_signed, squash)
    pub indent: [f32; 4],   // (world_dir_x, world_dir_y, world_dir_z, depth_um)
    pub traits: [f32; 4],   // (stiffness, morph_var, zeta_charge, mchc_scale)
    pub state: [u32; 4],    // (alive, rouleaux_links, contacts, id)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Plasma3D {
    pub pos: [f32; 3],
    pub radius: f32,
    pub vel: [f32; 2],
    pub kind: u32, // 0 = chylomicron, 1 = platelet, 2 = neutrophil WBC, 3 = lymphocyte WBC
    pub phase: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SimParams {
    pub world_w: f32,
    pub world_h: f32,
    pub world_depth: f32,
    pub dt: f32,

    pub ambient_o2: f32,
    pub brownian_temp: f32,
    pub time: f32,
    pub brush_rad_um: f32,

    pub rbc_count: u32,
    pub plasma_count: u32,
    pub tick: u32,
    pub selected_rbc: u32,

    pub brush_pos_um: [f32; 2],
    pub brush_vel_um: [f32; 2],

    pub sim_mode: u32,       // 0 = StillSlide, 1 = ArterioleVessel
    pub brush_mode: u32,     // Slide: 1=pipette | Vessel: 1=add plaque, 2=remove plaque, 3=constrict, 4=dilate
    pub heart_bpm: f32,      // Cardiac pulse rate driving arteriolar Windkessel flow (default 72 BPM)
    pub heart_phase: f32,    // Exact wall-clock cardiac phase [0, 1)

    pub vessel_tone: f32,    // Global multiplier (0.45 .. 1.50), combined with local tone_bins[128] (clamped 0.35..1.55)
    pub drive_pressure: f32, // Arterial pressure drive multiplier (default 1.0 -> ~3.6 mm/s mean arteriolar flow)
    pub flow_q_scale: f32,   // Exact elliptical Poiseuille conductance (0.0 on total occlusion!)
    pub min_lumen_um: f32,   // Narrowest lumen diameter along the 21:1 vessel (0.0 on total occlusion!)

    pub vessel_pathology: u32, // 0 = Atheromatous Plaque (scaled demo), 1 = Hyaline Arteriolosclerosis
    pub wall_shear_rate: f32,  // Baseline wall shear rate (s^-1)
    pub reynolds_num: f32,     // Arteriolar Reynolds number (Stokes regime << 1)
    pub tube_hct: f32,         // Current tube hematocrit H_T fraction

    pub prev_rbc_count: u32,   // Triggers one-shot scatter of newly activated slots on vasodilation
    pub seal_x_start: f32,     // First x_um of impassable occlusion (r_y < SEAL_MIN_RY_UM), or -1.0
    pub seal_x_end: f32,       // End x_um of contiguous impassable occlusion, or -1.0
    pub seal_peak_x: f32,      // Narrowest x_um inside the occlusion seal, or -1.0

    pub occl_compaction: f32,  // Decaying transient upstream pressure-head creep (0..1) for realistic jamming
    pub peak_shear_rate: f32,  // Peak wall shear rate at narrowest stenosis throat (s^-1)
    pub pad_sim0: f32,
    pub pad_sim1: f32,
}

impl Default for SimParams {
    fn default() -> Self {
        Self {
            world_w: VESSEL_LEN_UM,
            world_h: VESSEL_STAGE_H_UM,
            world_depth: VESSEL_DEPTH_UM,
            dt: 1.0 / 120.0,
            ambient_o2: 0.96,
            brownian_temp: 1.0,
            time: 0.0,
            brush_rad_um: 36.0,
            rbc_count: 2_754,
            plasma_count: MAX_PLASMA,
            tick: 0,
            selected_rbc: INVALID_ID,
            brush_pos_um: [0.0; 2],
            brush_vel_um: [0.0; 2],
            sim_mode: SimMode::ArterioleVessel as u32,
            brush_mode: 0,
            heart_bpm: 72.0,
            heart_phase: 0.20,
            vessel_tone: 1.0,
            drive_pressure: 1.0,
            flow_q_scale: 1.0,
            min_lumen_um: VESSEL_BASE_R_UM * 2.0,
            vessel_pathology: 0,
            wall_shear_rate: 970.0,
            reynolds_num: 0.055,
            tube_hct: VESSEL_TARGET_HT as f32,
            prev_rbc_count: 2_754,
            seal_x_start: -1.0,
            seal_x_end: -1.0,
            seal_peak_x: -1.0,
            occl_compaction: 0.0,
            peak_shear_rate: 970.0,
            pad_sim0: 0.0,
            pad_sim1: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct CameraUniforms {
    pub cam_um: [f32; 2],
    pub viewport: [f32; 2],
    pub world_size_um: [f32; 2],
    pub px_per_um: f32,
    pub world_depth_um: f32,

    pub focus_z_um: f32,
    pub dof_strength: f32,
    pub time: f32,
    pub optics_mode: u32, // 0 = Unstained Brightfield, 1 = Nomarski DIC, 2 = Phase Contrast, 3 = Darkfield

    pub sim_mode: u32,
    pub selected_rbc: u32,
    pub brush_pos_x: f32,
    pub brush_pos_y: f32,

    pub brush_rad_um: f32,
    pub brush_mode: u32,
    pub vessel_tone: f32,
    pub heart_phase: f32,

    pub vessel_pathology: u32,
    pub flow_q_scale: f32,
    pub min_lumen_um: f32,
    pub seal_x_start: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct StatsGpu {
    pub intact_rbcs: u32,
    pub rouleaux_rbcs: u32,
    pub edge_on_rbcs: u32,
    pub indented_rbcs: u32,
    pub sum_o2_x1000: u32,
    pub max_speed_um_s: u32,
    pub sum_speed_um_s: u32,
    pub parachutes: u32,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct SimStats {
    pub intact_rbcs: u32,
    pub rouleaux_rbcs: u32,
    pub edge_on_rbcs: u32,
    pub indented_rbcs: u32,
    pub parachutes: u32,
    pub mean_o2_pct: f32,
    pub max_speed_um_s: f32,
    pub mean_speed_um_s: f32,
}
