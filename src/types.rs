use bytemuck::{Pod, Zeroable};

// ============================================================================
// TRUE REAL-WORLD PHYSICAL DIMENSIONS (ALL COORDINATES IN MICROMETERS, um!)
// ============================================================================
pub const DISH_DIAMETER_UM: f64 = 90_000.0; // Standard 90 mm lab Petri dish!
pub const DISH_RADIUS_UM: f64 = 45_000.0;   // 45 mm radius
pub const DROP_RADIUS_UM: f64 = 5_000.0;    // Single ~50 uL blood drop (~10 mm wide, ~250M RBCs!) right in center!
pub const PLASMA_RIM_UM: f64 = 5_450.0;     // Thin translucent plasma meniscus halo around the blood drop

// Scale 2: Live Cellular Active Window (240 x 240 um window centered around camera when zoomed in!)
// 1 human RBC = 7.82 um diameter (R = 3.91 um) -> 11,500x smaller than the 90 mm Petri dish!
pub const CELL_PATCH_UM: f32 = 240.0;
pub const RBC_DIAMETER_UM: f32 = 7.82;
pub const RBC_RADIUS_UM: f32 = 3.91;
pub const MAX_CELLS: u32 = 1_024;           // Up to 1,024 live true-scale 7.82 um deformable RBCs in active window!
pub const MAX_VERTS: u32 = 24;              // 24 linked lipid-spectrin beads/cell (Chaikin-smoothed to 48 curves!)
pub const TOTAL_VERTS: u32 = MAX_CELLS * MAX_VERTS; // 24,576 physical membrane nodes
pub const REST_EDGE_UM: f32 = 1.0207;       // Exact 24-gon chord length 2*R*sin(pi/24) for R = 3.91 um (7.82 um human RBC!)

pub const MAX_PLASMA: u32 = 4_096;          // Live platelets (~1.8 um) & Brownian chylomicrons in cellular window
pub const VGRID_DIM: u32 = 128;             // 1.875 um spatial hash buckets for 24,576 membrane vertices
pub const VGRID_CELLS: u32 = VGRID_DIM * VGRID_DIM;
pub const VBUCKET_CAP: u32 = 16;

pub const FLUID_RES: u32 = 128;             // Optional toggleable incompressible 2D fluid over the cellular window
pub const FLUID_CELLS: u32 = FLUID_RES * FLUID_RES;

// Scale 3: 1:1 True-Density Nanoscale Molecular Interior Box (400 x 400 x 25 nm slab INSIDE an RBC!)
// Exact physiological 330 mg/mL = 270,000,000 Hb/cell = 0.0030 tetramers/nm^3 -> 12,000 real 5.5 nm tetramers!
pub const NANO_BOX_NM: f32 = 400.0;         // 400 nm x 400 nm = 0.4 um x 0.4 um periodic nanoscale box
pub const NANO_HB_COUNT: u32 = 12_000;      // EXACT 1:1 physiological density (330 mg/mL = 270M/cell!)
pub const NANO_ATP_COUNT: u32 = 1_600;      // Real 1.2 nm glycolytic ATP / 2,3-BPG & ion shuttles
pub const NANO_TOTAL_MOLS: u32 = NANO_HB_COUNT + NANO_ATP_COUNT; // 13,600 true-scale nanoscale molecules
pub const NGRID_DIM: u32 = 128;             // 3.125 nm buckets for 5.5 nm tetramers!
pub const NGRID_CELLS: u32 = NGRID_DIM * NGRID_DIM;
pub const NBUCKET_CAP: u32 = 16;

pub const INVALID_ID: u32 = u32::MAX;

/// One physically simulated lipid-spectrin membrane vertex inside the 240x240 um cellular patch (48 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct MembraneVert {
    pub pos: [f32; 2], // local coords in [0, CELL_PATCH_UM)
    pub vel: [f32; 2], // um/s

    pub normal: [f32; 2],
    pub rest_len: f32,      // ~1.024 um
    pub flicker_phase: f32, // 1-30 Hz spectrin cortex undulation phase

    pub adhesion_partner: u32, // Rouleaux fibrinogen-docked neighbor vertex, or INVALID_ID
    pub cell_id: u32,
    pub local_idx: u32,
    pub _pad: u32,
}

/// One true-scale 7.82 um deformable human Red Blood Cell (112 bytes = 7 x vec4, 16-byte aligned).
/// Represents its full 270,000,000 hemoglobin molecules continuously at cellular scale (zero fake 100-dot marbles!).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct RbcCell {
    pub centroid: [f32; 2], // local coords in [0, CELL_PATCH_UM)
    pub vel: [f32; 2],

    pub area: f32,        // um^2 (~44 um^2 resting)
    pub target_area: f32, // um^2 (Van 't Hoff osmotic equilibrium)
    pub perimeter: f32,   // um (~24.6 um)
    pub integrity: f32,   // 1.0 healthy -> 0.0 osmotic/mechanical hemolysis!

    /// [o2_sat (0..1 Hill curve), atp_level (0..1), stretch_ratio, hbs_poly_frac (0..1)]
    pub physio: [f32; 4],

    /// [major_ax_x, major_ax_y, eccentricity, radius_scale (0.92..1.08)]
    pub shape: [f32; 4],

    /// [spectrin_stiff (0.8..1.2), hbs_gene (0.75..1.0), zeta_charge (0.8..1.2), hb_mchc (0.90..1.10)]
    pub traits: [f32; 4],

    pub alive: u32,        // 0=inactive/outside drop, 1=intact RBC, 2=hemolyzed ghost membrane
    pub ring_n: u32,       // 24 vertices
    pub rouleaux_links: u32,
    pub _pad0: u32,

    /// [base_iso_area, crenation (0..1), ghost_alpha (0..1), drop_mask (0..1)]
    pub geom: [f32; 4],
}

/// One plasma platelet (~1.8 um) or Brownian micro-particle inside the 240x240 um cellular patch (32 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct PlasmaPart {
    pub pos: [f32; 2],
    pub vel: [f32; 2],
    pub radius: f32, // ~0.95 um platelet or ~0.22 um chylomicron
    pub kind: u32,   // 0=chylomicron, 1=platelet, 2=spilled Hb lysate cloud
    pub phase: f32,
    pub alpha: f32,
}

/// One true 1:1 nanoscale molecule inside the 400x400x25 nm RBC interior box (32 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct NanoMol {
    pub pos: [f32; 2],   // nm in [0, 400)
    pub vel: [f32; 2],   // nm/step
    pub kind: u32,       // 0 = 5.5 nm Hemoglobin alpha2-beta2 tetramer, 1 = 1.2 nm ATP/2,3-BPG
    pub poly_flag: u32,  // 1 if polymerized into deoxy-HbS sickle fiber!
    pub o2_bound: f32,   // 0..1 live Hill-curve oxygen saturation
    pub angle: f32,      // 2D molecular rotation angle (radians)
}

/// Cellular + Nanoscale Physics Uniforms (128 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SimParams {
    pub patch_um: f32,
    pub dt: f32,
    pub time: f32,
    pub tick: u32,

    pub rbc_count: u32,
    pub plasma_count: u32,
    pub nano_count: u32,
    pub fluid_res: u32,

    /// Real world position (in um from dish center) of the cellular patch origin (0,0)
    pub patch_origin_um: [f32; 2],
    pub drop_radius_um: f32,
    pub plasma_rim_um: f32,

    pub current_enabled: u32, // 0 = OFF by default (real still blood drop!), 1 = circular current ON!
    pub current_speed: f32,   // um/s when toggled on
    pub tonicity: f32,        // 0.55=Hypotonic (swell/burst), 1.0=Isotonic (290 mOsm), 1.55=Hypertonic (crenate)
    pub dish_oxygen: f32,     // 0.04..1.0 ambient dissolved O2

    pub sickle_mutation: f32, // 0..1 HbS sickle gene penetrance
    pub spectrin_scale: f32,  // 0.25..2.5 spectrin stiffness
    pub fibrinogen: f32,      // 0..2.0 Rouleaux stacking force
    pub brownian_temp: f32,   // 0..2.0 thermal agitation (1.0 = 37C)

    pub atp_supply: f32,      // 0.05..1.8 glycolytic ATP supply
    pub edge_evap: f32,       // 0..1 subtle drying/crenation right at the drop rim
    pub brush_mode: u32,      // 0=off, 1=stir pipette, 2=hypoxic drop
    pub selected_cell: u32,

    pub brush_local_um: [f32; 2], // brush pos inside 240x240 patch
    pub brush_rad_um: f32,
    pub brush_str: f32,

    /// Local O2 & HbS state of the inspected/centered RBC driving the 400nm nanoscale interior box!
    pub nano_o2: f32,
    pub nano_sickle: f32,
    pub nano_box_nm: f32,
    pub _pad0: f32,
}

impl Default for SimParams {
    fn default() -> Self {
        Self {
            patch_um: CELL_PATCH_UM,
            dt: 0.035,
            time: 0.0,
            tick: 0,
            rbc_count: 540, // True organic Poisson-disc ~40% wet-mount packing in 240x240 um patch!
            plasma_count: MAX_PLASMA,
            nano_count: NANO_TOTAL_MOLS,
            fluid_res: FLUID_RES,
            patch_origin_um: [-CELL_PATCH_UM * 0.5, -CELL_PATCH_UM * 0.5],
            drop_radius_um: DROP_RADIUS_UM as f32,
            plasma_rim_um: PLASMA_RIM_UM as f32,
            current_enabled: 0, // OFF by default — realistic still drop of blood!
            current_speed: 18.0,
            tonicity: 1.0,
            dish_oxygen: 0.90,
            sickle_mutation: 0.0,
            spectrin_scale: 1.0,
            fibrinogen: 0.28,
            brownian_temp: 1.0,
            atp_supply: 1.0,
            edge_evap: 0.35,
            brush_mode: 0,
            selected_cell: INVALID_ID,
            brush_local_um: [0.0, 0.0],
            brush_rad_um: 24.0,
            brush_str: 1.0,
            nano_o2: 0.90,
            nano_sickle: 0.0,
            nano_box_nm: NANO_BOX_NM,
            _pad0: 0.0,
        }
    }
}

/// GPU-reduced cellular & nanoscale telemetry (48 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct StatsGpu {
    pub intact_rbcs: u32,
    pub hemolyzed_rbcs: u32,
    pub rouleaux_rbcs: u32,
    pub sickled_rbcs: u32,

    pub sum_o2_x1000: u32,
    pub sum_stretch_x1000: u32,
    pub nano_poly_hb: u32,
    pub nano_sum_o2_x1000: u32,

    pub crenated_rbcs: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct SimStats {
    pub intact_rbcs: u32,
    pub hemolyzed_rbcs: u32,
    pub rouleaux_rbcs: u32,
    pub sickled_rbcs: u32,
    pub crenated_rbcs: u32,
    pub mean_o2_pct: f32,
    pub mean_stretch_pct: f32,
    pub nano_poly_pct: f32,
    pub nano_o2_pct: f32,
}

impl From<StatsGpu> for SimStats {
    fn from(g: StatsGpu) -> Self {
        let denom = (g.intact_rbcs.max(1) as f32) * 10.0;
        let ndenom = (NANO_HB_COUNT.max(1) as f32) * 10.0;
        Self {
            intact_rbcs: g.intact_rbcs,
            hemolyzed_rbcs: g.hemolyzed_rbcs,
            rouleaux_rbcs: g.rouleaux_rbcs,
            sickled_rbcs: g.sickled_rbcs,
            crenated_rbcs: g.crenated_rbcs,
            mean_o2_pct: g.sum_o2_x1000 as f32 / denom,
            mean_stretch_pct: g.sum_stretch_x1000 as f32 / denom,
            nano_poly_pct: (g.nano_poly_hb as f32 / NANO_HB_COUNT as f32) * 100.0,
            nano_o2_pct: g.nano_sum_o2_x1000 as f32 / ndenom,
        }
    }
}

/// Seamless 3-Scale Camera Uniforms (96 bytes = 6 x vec4, 16-byte aligned).
/// CPU holds f64 camera coords & computes exact sub-nanometer relative offsets for each scale!
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CameraUniforms {
    /// Camera center in um relative to Petri dish center (0, 0)
    pub dish_cam_um: [f32; 2],
    pub viewport: [f32; 2],

    /// Camera center inside the 240x240 um cellular patch (exact f64-reduced local offset!)
    pub cell_cam_local_um: [f32; 2],
    /// Camera center inside the 400x400 nm nanoscale box (exact f64-reduced local offset in nm!)
    pub nano_cam_local_nm: [f32; 2],

    pub px_per_um: f32,      // Continuous zoom across 7 orders of magnitude: 0.008 (90mm dish) -> 12,000 (40nm box)!
    pub dish_radius_um: f32, // 45,000 um
    pub drop_radius_um: f32, // 5,000 um (10 mm blood drop!)
    pub plasma_rim_um: f32,  // 5,450 um

    pub cell_blend: f32,     // 0..1 smooth cross-fade from Macro 90mm Dish -> Cellular 7.8um RBCs
    pub nano_blend: f32,     // 0..1 smooth cross-fade from Cellular 7.8um RBCs -> 5.5nm Hemoglobin Molecular Box!
    pub time: f32,
    pub view_mode: u32,      // 0 = Natural Lab Brightfield, 1 = High-Contrast Dark Stage

    pub dish_oxygen: f32,
    pub hemolysis_frac: f32, // tints drop plasma rim pink as cells burst!
    pub tonicity: f32,
    pub selected_cell: u32,

    pub patch_um: f32,
    pub nano_box_nm: f32,
    pub sickle_frac: f32,
    pub brush_active: f32,
}
