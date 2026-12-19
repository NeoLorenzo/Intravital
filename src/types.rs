use bytemuck::{Pod, Zeroable};

// ============================================================================
// PRIMORDIAL — REALISTIC 3D HUMAN ERYTHROCYTE ENGINE
// Mode 0: Pure Still Microscope Slide (800 x 500 x 16 um, 10,000 live 3D RBCs)
// Mode 1: Human Double-Loop Circulatory System (1200 x 760 x 24 um, Beating Heart + Valves + Lungs + Tissue)
// ============================================================================

pub const SLIDE_W_UM: f32 = 800.0;
pub const SLIDE_H_UM: f32 = 500.0;
pub const SLIDE_DEPTH_UM: f32 = 16.0;

pub const CIRC_W_UM: f32 = 1200.0;
pub const CIRC_H_UM: f32 = 760.0;
pub const CIRC_DEPTH_UM: f32 = 24.0;

pub const RBC_RADIUS_UM: f32 = 3.91; // 7.82 um mean human erythrocyte diameter
pub const MAX_RBCS: u32 = 10_000;
pub const MAX_PLASMA: u32 = 8_192;   // Live 3D platelets (~1.6 um) & Brownian chylomicrons

// 5.0 um spatial hash over maximum world (1200 x 760 um -> 240 x 152 buckets)
pub const GRID_W: u32 = 240;
pub const GRID_H: u32 = 152;
pub const GRID_CELLS: u32 = GRID_W * GRID_H;
pub const BUCKET_CAP: u32 = 20;

pub const INVALID_ID: u32 = u32::MAX;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum SimMode {
    StillSlide = 0,
    Circulatory = 1,
}

/// One unique, physically simulated 3D deformable human Red Blood Cell (128 bytes = 8 x vec4).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Rbc3D {
    /// [x, y, z (um), radius (3.45..4.30 um natural RDW)]
    pub pos_r: [f32; 4],
    /// [vx, vy, vz (um/s), o2_sat (0..1 cooperative Hill curve)]
    pub vel_o2: [f32; 4],
    /// [nx, ny, nz (unit 3D disc normal!), atp (0..1)]
    pub axis_atp: [f32; 4],
    /// [wx, wy, wz (3D angular velocity rad/s), flicker_phase]
    pub omega_ph: [f32; 4],
    /// [stretch_x, stretch_y (in-plane shear/slipper elongation), cup_bend (parachute!), squash (0..1)]
    pub deform: [f32; 4],
    /// Real soft-body local contact indentation plane: [ix, iy, iz (unit normal toward neighbor), depth_um (0..1.4)]
    pub indent: [f32; 4],
    /// [spectrin_stiff (0.8..1.2), morph_var (0=disc, >0 mild stomatocyte/oval, <0 reticulocyte), zeta_charge, mchc (0.90..1.12)]
    pub traits: [f32; 4],
    /// [alive (0=gone, 1=intact), rouleaux_links, contact_count, cell_seed]
    pub state: [u32; 4],
}

/// One live 3D platelet (~1.6 um) or Brownian chylomicron (~0.25 um) in plasma (32 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Plasma3D {
    pub pos: [f32; 3],
    pub radius: f32,
    pub vel: [f32; 2],
    pub kind: u32, // 0 = chylomicron, 1 = platelet
    pub phase: f32,
}

/// Live Simulation Uniforms (96 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SimParams {
    pub world_w: f32,
    pub world_h: f32,
    pub world_depth: f32,
    pub dt: f32,

    pub time: f32,
    pub tick: u32,
    pub rbc_count: u32,
    pub plasma_count: u32,

    pub sim_mode: u32,      // 0 = Still Microscope Slide, 1 = Human Circulatory System
    pub ambient_o2: f32,    // 0.04..1.0 ambient/alveolar O2 level!
    pub heart_bpm: f32,     // 40..160 BPM (default 72 BPM)
    pub heart_phase: f32,   // 0..1 continuous cardiac cycle phase

    pub brownian_temp: f32, // 1.0 = 37 C
    pub brush_mode: u32,    // 0=off, 1=gentle pipette push
    pub selected_rbc: u32,
    pub _pad0: u32,

    pub brush_pos_um: [f32; 2],
    pub brush_vel_um: [f32; 2],

    pub brush_rad_um: f32,
    pub _p1: f32,
    pub _p2: f32,
    pub _p3: f32,
}

impl Default for SimParams {
    fn default() -> Self {
        Self {
            world_w: SLIDE_W_UM,
            world_h: SLIDE_H_UM,
            world_depth: SLIDE_DEPTH_UM,
            dt: 0.028,
            time: 0.0,
            tick: 0,
            rbc_count: MAX_RBCS,
            plasma_count: MAX_PLASMA,
            sim_mode: SimMode::StillSlide as u32,
            ambient_o2: 0.92,
            heart_bpm: 72.0,
            heart_phase: 0.0,
            brownian_temp: 1.0,
            brush_mode: 0,
            selected_rbc: INVALID_ID,
            _pad0: 0,
            brush_pos_um: [400.0, 250.0],
            brush_vel_um: [0.0, 0.0],
            brush_rad_um: 36.0,
            _p1: 0.0,
            _p2: 0.0,
            _p3: 0.0,
        }
    }
}

/// GPU-reduced live population telemetry (48 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct StatsGpu {
    pub intact_rbcs: u32,
    pub rouleaux_rbcs: u32,
    pub edge_on_rbcs: u32,
    pub indented_rbcs: u32,

    pub sum_o2_x1000: u32,
    pub sum_speed_x100: u32,
    pub total_contacts: u32,
    pub arterial_rbcs: u32,

    pub venous_rbcs: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct SimStats {
    pub intact_rbcs: u32,
    pub rouleaux_rbcs: u32,
    pub edge_on_rbcs: u32,
    pub indented_rbcs: u32,
    pub mean_o2_pct: f32,
    pub mean_speed_um_s: f32,
    pub mean_contacts: f32,
    pub arterial_rbcs: u32,
    pub venous_rbcs: u32,
}

impl From<StatsGpu> for SimStats {
    fn from(g: StatsGpu) -> Self {
        let denom = g.intact_rbcs.max(1) as f32;
        Self {
            intact_rbcs: g.intact_rbcs,
            rouleaux_rbcs: g.rouleaux_rbcs,
            edge_on_rbcs: g.edge_on_rbcs,
            indented_rbcs: g.indented_rbcs,
            mean_o2_pct: g.sum_o2_x1000 as f32 / (denom * 10.0),
            mean_speed_um_s: g.sum_speed_x100 as f32 / (denom * 100.0),
            mean_contacts: g.total_contacts as f32 / denom,
            arterial_rbcs: g.arterial_rbcs,
            venous_rbcs: g.venous_rbcs,
        }
    }
}

/// Camera & Optical Microscope Uniforms (96 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CameraUniforms {
    pub cam_um: [f32; 2],
    pub viewport: [f32; 2],

    pub world_size_um: [f32; 2],
    pub world_depth_um: f32,
    pub px_per_um: f32,

    pub focus_z_um: f32,    // Real optical microscope focal plane Z (um)!
    pub dof_strength: f32,  // Optical depth-of-field strength (scales automatically with magnification!)
    pub time: f32,
    pub optics_mode: u32,   // 0 = Brightfield + DIC, 1 = Phase Contrast, 2 = Darkfield

    pub sim_mode: u32,      // 0 = Still Slide, 1 = Circulatory System
    pub heart_phase: f32,
    pub ambient_o2: f32,
    pub selected_rbc: u32,

    pub brush_pos_x: f32,
    pub brush_pos_y: f32,
    pub brush_rad_um: f32,
    pub brush_mode: u32,

    pub _p0: f32,
    pub _p1: f32,
    pub _p2: f32,
    pub _p3: f32,
}
