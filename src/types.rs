use bytemuck::{Pod, Zeroable};

pub const MAX_RBCS: u32 = 10_000;
pub const VESSEL_RBCS: u32 = 3_200; // Exact physiological ~37% hematocrit inside a 760 x 36 um straight vessel!
pub const MAX_PLASMA: u32 = 2_048;  // Subtle natural plasma chylomicrons (optical depth only, ZERO RBC corruption!)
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
pub const VESSEL_BASE_R_UM: f32 = 18.0; // 36 um healthy lumen diameter -> 760 / 36 = 21.1 : 1 length ratio!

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
    pub deform: [f32; 4],   // (stretch_x, stretch_y, cup, squash)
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

    pub vessel_tone: f32,    // 0.48 (vasoconstriction) .. 1.00 (normal) .. 1.48 (vasodilation)
    pub drive_pressure: f32, // Arterial pressure drive multiplier (default 1.0 -> ~350-650 um/s arteriolar flow!)
    pub flow_q_scale: f32,   // Exact Hagen-Poiseuille 1 / integral((R0/R(x))^4 dx)
    pub min_lumen_um: f32,   // Narrowest lumen diameter along the 21:1 vessel (um)
}

impl Default for SimParams {
    fn default() -> Self {
        Self {
            world_w: VESSEL_LEN_UM,
            world_h: VESSEL_STAGE_H_UM,
            world_depth: VESSEL_BASE_R_UM * 2.4,
            dt: 1.0 / 120.0,
            ambient_o2: 0.96,
            brownian_temp: 1.0,
            time: 0.0,
            brush_rad_um: 36.0,
            rbc_count: VESSEL_RBCS,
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
