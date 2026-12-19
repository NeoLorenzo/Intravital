use bytemuck::{Pod, Zeroable};

pub const MAX_RBCS: u32 = 10_000;
pub const VESSEL_RBCS_CAP: u32 = 6_400; // Pool supporting full vasodilation (up to 54 um lumen) at ~33.5% H_T
pub const VESSEL_TARGET_HT: f64 = 0.335; // Pries & Secomb (1992) tube hematocrit for D = 36 um (H_D = 0.43)
pub const RBC_VOL_UM3: f64 = 94.08; // Exact Evans & Fung (1972) mean human RBC volume (um^3)
pub const MAX_PLASMA: u32 = 2_048;  // Subtle natural plasma chylomicrons (optical depth only)
pub const PLAQUE_BINS: usize = 128;
pub const INVALID_ID: u32 = 0xFFFF_FFFF;

pub const GRID_W: u32 = 128;
pub const GRID_H: u32 = 80;
pub const GRID_CELLS: u32 = GRID_W * GRID_H;
pub const BUCKET_CAP: u32 = 32;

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
pub const VESSEL_DEPTH_UM: f32 = 60.0;  // Clears max 1.50x dilation (54 um diameter) inside Depth32Float
pub const VESSEL_BASE_U_MEAN_UM_S: f32 = 3600.0; // 3.6 mm/s mean arteriolar flow (~6.2 mm/s core, ~700-900 s^-1 wall shear)

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum SimMode {
    StillSlide = 0,
    ArterioleVessel = 1,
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
    pub brush_mode: u32,     // Slide: 1=pipette | Arteriole: 1=add plaque, 2=clear plaque
    pub heart_bpm: f32,      // Cardiac pulse rate driving arteriolar Windkessel flow (default 72 BPM)
    pub heart_phase: f32,    // Exact wall-clock cardiac phase [0, 1)

    pub vessel_tone: f32,    // 0.45 (vasoconstriction) .. 1.00 (normal) .. 1.50 (vasodilation)
    pub drive_pressure: f32, // Arterial pressure drive multiplier (default 1.0 -> ~3.6 mm/s mean arteriolar flow)
    pub flow_q_scale: f32,   // Exact elliptical Poiseuille 1 / mean(R0^4*(ry^2+rz^2)/(2*ry^3*rz^3))
    pub min_lumen_um: f32,   // Narrowest lumen diameter along the 21:1 vessel (um)

    pub vessel_pathology: u32, // 0 = Atheromatous Plaque (scaled demo), 1 = Hyaline Arteriolosclerosis
    pub wall_shear_rate: f32,  // Physiological wall shear rate (s^-1)
    pub reynolds_num: f32,     // Arteriolar Reynolds number (Stokes regime << 1)
    pub tube_hct: f32,         // Current tube hematocrit H_T fraction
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
            wall_shear_rate: 800.0,
            reynolds_num: 0.05,
            tube_hct: VESSEL_TARGET_HT as f32,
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
    pub pad0: u32,
    pub pad1: u32,
    pub pad2: u32,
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
