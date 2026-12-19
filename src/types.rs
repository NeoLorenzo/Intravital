use bytemuck::{Pod, Zeroable};

// ============================================================================
// PRIMORDIAL — HIGH-PERFORMANCE 3D ERYTHROCYTE SLIDE + TRUE-SCALE 120 mm HUMAN HEART
// Mode 0: Pure Still Microscope Slide (800 x 500 x 16 um, 10,000 live 3D RBCs)
// Mode 1: True-Scale 120 mm 4-Chamber Human Heart + Great Vessels (280 x 210 mm)
//         with exact real-time Wiggers cardiac cycle & seamless zoom to 7.82 um 3D RBCs!
// ============================================================================

pub const SLIDE_W_UM: f32 = 800.0;
pub const SLIDE_H_UM: f32 = 500.0;
pub const SLIDE_DEPTH_UM: f32 = 16.0;

// Macro Heart World in MILLIMETERS (120 mm anatomical human heart centered at [140, 105] mm!)
pub const HEART_WORLD_W_MM: f32 = 280.0;
pub const HEART_WORLD_H_MM: f32 = 210.0;

// Local periodic cellular patch (240 x 240 um) shown when zooming deep into any vessel/valve of the 120 mm heart!
pub const ZOOM_PATCH_UM: f32 = 240.0;

pub const RBC_RADIUS_UM: f32 = 3.91; // 7.82 um exact mean human erythrocyte diameter
pub const MAX_RBCS: u32 = 10_000;
pub const MAX_PLASMA: u32 = 6_144;
pub const MAX_FLOW_PARCELS: u32 = 24_000; // 24,000 live hemodynamic blood flow tracers inside the 120 mm heart & vessels!

// 5.0 um spatial hash for 800 x 500 um slide (160 x 100 buckets)
pub const GRID_W: u32 = 160;
pub const GRID_H: u32 = 100;
pub const GRID_CELLS: u32 = GRID_W * GRID_H;
pub const BUCKET_CAP: u32 = 20;

pub const INVALID_ID: u32 = u32::MAX;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum SimMode {
    StillSlide = 0,
    HeartCirculatory = 1,
}

/// One unique, physically simulated 3D deformable human Red Blood Cell (128 bytes = 8 x vec4).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Rbc3D {
    /// [x, y, z (um), radius (3.45..4.30 um natural RDW)]
    pub pos_r: [f32; 4],
    /// [vx, vy, vz (um/s), o2_sat (0..1 Hill curve)]
    pub vel_o2: [f32; 4],
    /// [nx, ny, nz (unit 3D disc normal!), atp (0..1)]
    pub axis_atp: [f32; 4],
    /// [wx, wy, wz (3D angular velocity rad/s), flicker_phase]
    pub omega_ph: [f32; 4],
    /// [stretch_x, stretch_y, cup_bend, squash]
    pub deform: [f32; 4],
    /// Soft-body local contact indentation plane: [ix, iy, iz (local normal), depth_um]
    pub indent: [f32; 4],
    /// [spectrin_stiff, morph_var, zeta_charge, mchc]
    pub traits: [f32; 4],
    /// [alive (0/1), rouleaux_links, contact_count, cell_seed]
    pub state: [u32; 4],
}

/// One live 3D platelet (~1.6 um) or Brownian chylomicron (~0.25 um) on the slide (32 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Plasma3D {
    pub pos: [f32; 3],
    pub radius: f32,
    pub vel: [f32; 2],
    pub kind: u32, // 0 = chylomicron, 1 = platelet
    pub phase: f32,
}

/// One hemodynamic blood flow parcel inside the true-scale 120 mm anatomical human heart & great vessels (32 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct FlowParcel {
    pub pos_mm: [f32; 2],  // real position in mm inside [0..280, 0..210]
    pub vel_mm_s: [f32; 2],// real physical velocity in mm/s (up to ~1,100 mm/s = 1.1 m/s systolic aortic jet!)
    pub prev_mm: [f32; 2], // previous position for smooth velocity motion-streak rendering
    pub age_seed: f32,     // organic brightness/depth variation
    pub side_flag: f32,    // 0.0 = right heart/pulmonary circuit, 1.0 = left heart/systemic circuit
}

/// Live Simulation Uniforms (96 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SimParams {
    pub world_w: f32,
    pub world_h: f32,
    pub world_depth: f32,
    pub dt: f32, // real physical seconds per substep!

    pub time: f32,
    pub tick: u32,
    pub rbc_count: u32,
    pub plasma_count: u32,

    pub sim_mode: u32,      // 0 = Still Microscope Slide, 1 = 120 mm Human Heart Circulatory
    pub ambient_o2: f32,    // 0.04..1.0 dissolved O2 (used on Microscope Slide)
    pub heart_bpm: f32,     // 40..160 BPM (default 72 BPM -> exact 0.8333 s/beat at 1x real-time!)
    pub heart_phase: f32,   // 0..1 exact Wiggers cardiac cycle phase

    pub brownian_temp: f32,
    pub brush_mode: u32,
    pub selected_rbc: u32,
    pub parcel_count: u32,

    pub brush_pos_um: [f32; 2],
    pub brush_vel_um: [f32; 2],

    /// Instantaneous macroscopic blood velocity (mm/s) sampled at the zoomed-in camera spot inside the 120 mm heart!
    pub zoom_flow_mm_s: [f32; 2],
    pub brush_rad_um: f32,
    pub zoom_active: f32, // 1.0 when zoomed into cellular scale inside the heart
}

impl Default for SimParams {
    fn default() -> Self {
        Self {
            world_w: SLIDE_W_UM,
            world_h: SLIDE_H_UM,
            world_depth: SLIDE_DEPTH_UM,
            dt: 1.0 / 120.0,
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
            parcel_count: MAX_FLOW_PARCELS,
            brush_pos_um: [400.0, 250.0],
            brush_vel_um: [0.0, 0.0],
            zoom_flow_mm_s: [0.0, 0.0],
            brush_rad_um: 36.0,
            zoom_active: 0.0,
        }
    }
}

/// GPU-reduced live telemetry (48 bytes).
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
    pub max_parcel_mm_s: u32,

    pub mean_parcel_mm_s: u32,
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
    pub _mean_contacts: f32,
    pub max_flow_cm_s: f32,
    pub mean_flow_cm_s: f32,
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
            _mean_contacts: g.total_contacts as f32 / denom,
            max_flow_cm_s: g.max_parcel_mm_s as f32 * 0.1,
            mean_flow_cm_s: (g.mean_parcel_mm_s as f32 / MAX_FLOW_PARCELS.max(1) as f32) * 0.1,
        }
    }
}

/// Unified Multi-Scale Camera Uniforms (112 bytes).
/// - In StillSlide mode: cam_um in [0..800, 0..500] um, px_per_um in [1.0..50.0]
/// - In HeartCirculatory mode: heart_cam_mm in [0..280, 0..210] mm, px_per_mm in [3.0..25,000.0]
///   (cell_cam_local_um holds exact f64-reduced local position inside the 240x240 um zoom patch!)
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CameraUniforms {
    pub cam_um: [f32; 2],         // Slide mode: world um | Heart zoom mode: exact f64-reduced local um inside 240 um patch
    pub viewport: [f32; 2],

    pub heart_cam_mm: [f32; 2],   // Heart mode: world mm (center [140, 105])
    pub world_size_um: [f32; 2],  // Slide mode: [800, 500] | Heart zoom: [240, 240]

    pub px_per_um: f32,           // Active cellular scale px/um (in heart mode: px_per_mm / 1000.0)
    pub px_per_mm: f32,           // Active macro heart scale px/mm
    pub cell_blend: f32,          // Slide mode: 1.0 | Heart mode: 0.0 at macro -> smooth 1.0 when zoomed into blood!
    pub world_depth_um: f32,

    pub focus_z_um: f32,
    pub dof_strength: f32,
    pub time: f32,
    pub optics_mode: u32,         // 0 = Brightfield+DIC, 1 = Phase Contrast, 2 = Darkfield

    pub sim_mode: u32,            // 0 = Still Slide, 1 = 120 mm Human Heart Circulatory
    pub heart_phase: f32,
    pub heart_bpm: f32,
    pub selected_rbc: u32,

    pub brush_pos_x: f32,
    pub brush_pos_y: f32,
    pub brush_rad_um: f32,
    pub brush_mode: u32,

    pub periodic_rbcs: u32,       // 0 on Still Slide, 1 when tiling 240x240 um RBC window zoomed inside the 120 mm heart!
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}
