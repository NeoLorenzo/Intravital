use bytemuck::{Pod, Zeroable};

// ============================================================================
// TRUE-SCALE 3D WET-MOUNT MICROSCOPE SLIDE DIMENSIONS (MICROMETERS, um!)
// ============================================================================
// Live wet-mount blood chamber between glass slide (z=0) and glass coverslip (z=16 um):
// 800 x 500 um (0.8 mm x 0.5 mm) — ZERO fake tiling! Every single RBC is unique & simulated live!
pub const SLIDE_W_UM: f32 = 800.0;
pub const SLIDE_H_UM: f32 = 500.0;
pub const SLIDE_DEPTH_UM: f32 = 16.0;

pub const RBC_RADIUS_UM: f32 = 3.91;

pub const MAX_RBCS: u32 = 10_000;      // 10,000 unique 3D-oriented deformable human RBCs on the slide!
pub const MAX_PLASMA: u32 = 8_192;     // 8,192 live 3D platelets (~1.6 um) & Brownian chylomicrons!

// Spatial hash & 2-way coupled incompressible Navier-Stokes plasma grid (5.0 um cells over 800x500 um)
pub const GRID_W: u32 = 160;
pub const GRID_H: u32 = 100;
pub const GRID_CELLS: u32 = GRID_W * GRID_H;
pub const BUCKET_CAP: u32 = 20;

pub const FLUID_W: u32 = 160;
pub const FLUID_H: u32 = 100;
pub const FLUID_CELLS: u32 = FLUID_W * FLUID_H;

// Scale 3: 1:1 True-Density Nanoscale Interior Box (400 x 400 x 25 nm slab INSIDE any RBC!)
// Exact physiological 330 mg/mL = 270,000,000 Hb/cell -> 12,000 real 5.5 nm tetramers!
pub const NANO_BOX_NM: f32 = 400.0;
pub const NANO_HB_COUNT: u32 = 12_000;
pub const NANO_ATP_COUNT: u32 = 1_600;
pub const NANO_TOTAL_MOLS: u32 = NANO_HB_COUNT + NANO_ATP_COUNT;
pub const NGRID_DIM: u32 = 128;
pub const NGRID_CELLS: u32 = NGRID_DIM * NGRID_DIM;
pub const NBUCKET_CAP: u32 = 16;

pub const INVALID_ID: u32 = u32::MAX;

/// One unique, physically simulated 3D deformable human Red Blood Cell (128 bytes = 8 x vec4).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Rbc3D {
    /// [x, y, z (0..SLIDE_DEPTH_UM), radius (~3.65..4.15 um)]
    pub pos_r: [f32; 4],
    /// [vx, vy, vz (um/s), integrity (1.0 healthy -> 0.0 osmotic/mechanical hemolysis)]
    pub vel_int: [f32; 4],
    /// [nx, ny, nz (unit 3D disc normal!), swell (0=biconcave disc -> 1=swollen sphere)]
    pub axis_sw: [f32; 4],
    /// [wx, wy, wz (3D angular velocity rad/s), flicker_phase]
    pub omega_ph: [f32; 4],
    /// [stretch_x, stretch_y (in-plane shear/elongation), cup_bend (parachute/contact bend), squash (0..1)]
    pub deform: [f32; 4],
    /// [o2_sat (0..1 Hill curve), atp (0..1), hbs_poly (0..1), crenation (0..1)]
    pub physio: [f32; 4],
    /// [spectrin_stiff (0.8..1.2), hbs_gene (0.78..1.0), zeta_charge (0.85..1.15), mchc (0.90..1.12)]
    pub traits: [f32; 4],
    /// [alive (0=gone, 1=intact, 2=ghost), rouleaux_links, contact_count, ghost_alpha_x1000]
    pub state: [u32; 4],
}

/// One live 3D platelet (~1.6 um) or Brownian chylomicron (~0.25 um) in the plasma film (32 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Plasma3D {
    pub pos: [f32; 3],
    pub radius: f32,
    pub vel: [f32; 2],
    pub kind: u32,  // 0 = chylomicron/lipoprotein, 1 = platelet
    pub phase: f32,
}

/// One true 1:1 nanoscale molecule inside the 400x400x25 nm RBC interior box (32 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct NanoMol {
    pub pos: [f32; 2],  // nm in [0, 400)
    pub vel: [f32; 2],  // nm/step
    pub kind: u32,      // 0 = 5.5 nm Hemoglobin alpha2-beta2 tetramer, 1 = 1.2 nm ATP/2,3-BPG
    pub poly_flag: u32, // 1 if polymerized into deoxy-HbS sickle fiber!
    pub o2_bound: f32,  // 0..1 live Hill-curve oxygen saturation
    pub angle: f32,     // 2D molecular rotation angle (radians)
}

/// Live Microscope Slide + Nanoscale Simulation Uniforms (128 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SimParams {
    pub slide_w: f32,
    pub slide_h: f32,
    pub slide_depth: f32,
    pub dt: f32,

    pub time: f32,
    pub tick: u32,
    pub rbc_count: u32,
    pub plasma_count: u32,

    pub nano_count: u32,
    pub flow_mode: u32,       // 0 = Natural Wet-Mount Drift (gentle organic micro-currents), 1 = Still (Brownian only), 2 = Capillary Flow
    pub flow_speed: f32,      // um/s when flow active
    pub tonicity: f32,        // 0.55=Hypotonic (swell/burst), 1.0=Isotonic (290 mOsm), 1.55=Hypertonic (crenate)

    pub slide_oxygen: f32,    // 0.04..1.0 dissolved O2
    pub sickle_mutation: f32, // 0..1 HbS sickle gene penetrance
    pub spectrin_scale: f32,  // 0.25..2.5 membrane stiffness
    pub fibrinogen: f32,      // 0..2.2 Rouleaux 3D coin-stacking adhesion!

    pub brownian_temp: f32,   // 0..2.0 thermal agitation (1.0 = 37C)
    pub atp_supply: f32,      // 0.05..1.5 glycolytic ATP supply
    pub brush_mode: u32,      // 0=off, 1=pipette push/flow, 2=hypoxic drop, 3=hypotonic drop
    pub selected_rbc: u32,

    pub brush_pos_um: [f32; 2],
    pub brush_vel_um: [f32; 2],

    pub brush_rad_um: f32,
    pub nano_o2: f32,
    pub nano_sickle: f32,
    pub nano_box_nm: f32,

    pub edge_evap: f32,       // subtle hypertonic drying right at the glass coverslip edges
    pub _p0: f32,
    pub _p1: f32,
    pub _p2: f32,
}

impl Default for SimParams {
    fn default() -> Self {
        Self {
            slide_w: SLIDE_W_UM,
            slide_h: SLIDE_H_UM,
            slide_depth: SLIDE_DEPTH_UM,
            dt: 0.032,
            time: 0.0,
            tick: 0,
            rbc_count: MAX_RBCS, // Full 10,000 unique interacting 3D RBCs!
            plasma_count: MAX_PLASMA,
            nano_count: NANO_TOTAL_MOLS,
            flow_mode: 0, // Natural gentle wet-mount coverslip drift & micro-currents!
            flow_speed: 14.0,
            tonicity: 1.0,
            slide_oxygen: 0.90,
            sickle_mutation: 0.0,
            spectrin_scale: 1.0,
            fibrinogen: 0.95, // Organic partial 3D Rouleaux coin stacks + tumbling free discs!
            brownian_temp: 1.0,
            atp_supply: 1.0,
            brush_mode: 0,
            selected_rbc: INVALID_ID,
            brush_pos_um: [SLIDE_W_UM * 0.5, SLIDE_H_UM * 0.5],
            brush_vel_um: [0.0, 0.0],
            brush_rad_um: 36.0,
            nano_o2: 0.90,
            nano_sickle: 0.0,
            nano_box_nm: NANO_BOX_NM,
            edge_evap: 0.30,
            _p0: 0.0,
            _p1: 0.0,
            _p2: 0.0,
        }
    }
}

/// GPU-reduced live slide + nanoscale telemetry (48 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct StatsGpu {
    pub intact_rbcs: u32,
    pub hemolyzed_rbcs: u32,
    pub rouleaux_rbcs: u32,
    pub sickled_rbcs: u32,

    pub crenated_rbcs: u32,
    pub edge_on_rbcs: u32,
    pub sum_o2_x1000: u32,
    pub sum_speed_x100: u32,

    pub nano_poly_hb: u32,
    pub nano_sum_o2_x1000: u32,
    pub total_contacts: u32,
    pub _p0: u32,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct SimStats {
    pub intact_rbcs: u32,
    pub hemolyzed_rbcs: u32,
    pub rouleaux_rbcs: u32,
    pub sickled_rbcs: u32,
    pub _crenated_rbcs: u32,
    pub edge_on_rbcs: u32,
    pub mean_o2_pct: f32,
    pub mean_speed_um_s: f32,
    pub mean_contacts: f32,
    pub nano_poly_pct: f32,
    pub _nano_o2_pct: f32,
}

impl From<StatsGpu> for SimStats {
    fn from(g: StatsGpu) -> Self {
        let denom = g.intact_rbcs.max(1) as f32;
        let ndenom = (NANO_HB_COUNT.max(1) as f32) * 10.0;
        Self {
            intact_rbcs: g.intact_rbcs,
            hemolyzed_rbcs: g.hemolyzed_rbcs,
            rouleaux_rbcs: g.rouleaux_rbcs,
            sickled_rbcs: g.sickled_rbcs,
            _crenated_rbcs: g.crenated_rbcs,
            edge_on_rbcs: g.edge_on_rbcs,
            mean_o2_pct: g.sum_o2_x1000 as f32 / (denom * 10.0),
            mean_speed_um_s: g.sum_speed_x100 as f32 / (denom * 100.0),
            mean_contacts: g.total_contacts as f32 / denom,
            nano_poly_pct: (g.nano_poly_hb as f32 / NANO_HB_COUNT as f32) * 100.0,
            _nano_o2_pct: g.nano_sum_o2_x1000 as f32 / ndenom,
        }
    }
}

/// Microscope Slide + Seamless Nanoscale Camera Uniforms (96 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CameraUniforms {
    /// Camera center on the 800x500 um microscope slide (um)
    pub slide_cam_um: [f32; 2],
    pub viewport: [f32; 2],

    /// Exact f64-reduced nanoscale camera offset inside 400x400 nm box (nm)
    pub nano_cam_local_nm: [f32; 2],
    pub slide_size_um: [f32; 2], // [800.0, 500.0]

    pub px_per_um: f32,    // 1.1 (whole slide + coverslip edges) -> 12,000 (40 nm inside RBC!)
    pub nano_blend: f32,   // 0..1 seamless dissolve inside RBC interior -> 5.5 nm Hb tetramers!
    pub time: f32,
    pub optics_mode: u32,  // 0 = Brightfield + DIC, 1 = Phase Contrast, 2 = Darkfield

    pub slide_oxygen: f32,
    pub hemolysis_frac: f32,
    pub tonicity: f32,
    pub selected_rbc: u32,

    pub nano_box_nm: f32,
    pub brush_pos_x: f32,
    pub brush_pos_y: f32,
    pub brush_rad_um: f32,

    pub brush_mode: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}
