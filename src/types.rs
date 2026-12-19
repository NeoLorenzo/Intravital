use bytemuck::{Pod, Zeroable};

pub const MAX_CELLS: u32 = 512; // Capacity for up to 512 real deformable soft-body blood cells
pub const MAX_VERTS: u32 = 36;  // 36 linked lipid-spectrin membrane beads per RBC
pub const TOTAL_VERTS: u32 = MAX_CELLS * MAX_VERTS; // 18,432 physical membrane nodes
pub const MAX_PARTICLES: u32 = 65_536; // 65,536 real simulated macromolecules (Hb, Spectrin, ATP, Platelets, Plasma)
pub const INVALID_ID: u32 = u32::MAX;

pub const WORLD_SIZE: f32 = 2048.0;
pub const DISH_CENTER: [f32; 2] = [WORLD_SIZE * 0.5, WORLD_SIZE * 0.5];
pub const DISH_RADIUS: f32 = 960.0; // 1 world unit = 0.32 um -> ~615 um circular glass Petri dish!

// Spatial hash grids:
// Membrane vertices: 128x128 buckets (16x16 world units each)
pub const VGRID_DIM: u32 = 128;
pub const VGRID_CELLS: u32 = VGRID_DIM * VGRID_DIM;
pub const VBUCKET_CAP: u32 = 16;

// Crowded macromolecules: 256x256 buckets (8x8 world units each) for crisp ~35%-packed Hb collisions!
pub const PGRID_DIM: u32 = 256;
pub const PGRID_CELLS: u32 = PGRID_DIM * PGRID_DIM;
pub const PBUCKET_CAP: u32 = 16;

pub const FLUID_RES: u32 = 256;
pub const FLUID_CELLS: u32 = FLUID_RES * FLUID_RES;

pub const CELL_COUNTERS_STRIDE: u32 = 8;

// Real physical macromolecule / blood component kinds
#[allow(dead_code)]
pub const KIND_EMPTY: u32 = 0;
pub const KIND_HB: u32 = 1;       // Crowded Hemoglobin tetramer complex (~330 mg/mL inside RBCs, carries O2!)
pub const KIND_SPECTRIN: u32 = 2; // Cortical spectrin-actin junction node tethered to inner membrane
pub const KIND_ATP: u32 = 3;      // Glycolytic ATP / 2,3-BPG packet powering ion pumps & spectrin flicker
pub const KIND_PLATELET: u32 = 4; // Blood platelet (thrombocyte) in plasma
pub const KIND_PLASMA: u32 = 5;   // Dissolved plasma protein / glucose / chylomicron macromolecule

// Resting physiological human RBC geometry in world units (1 unit = 0.32 um -> D = 24.4 units = 7.82 um)
pub const RBC_EQ_RADIUS: f32 = 12.2;
pub const REST_EDGE_LEN: f32 = 2.13; // 36 * 2.13 / 2pi = 12.20

/// One physically simulated lipid-bilayer + spectrin membrane node (48 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct MembraneVert {
    pub pos: [f32; 2],
    pub vel: [f32; 2],

    pub normal: [f32; 2],
    pub rest_len: f32,
    pub flicker_phase: f32,

    pub adhesion_partner: u32, // Rouleaux fibrinogen-docked neighbor vertex, or INVALID_ID
    pub cell_id: u32,
    pub local_idx: u32,
    pub strain_flags: u32,
}

/// One real physically constructed Red Blood Cell (Erythrocyte) (128 bytes = 8 x vec4, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct RbcCell {
    pub centroid: [f32; 2],
    pub vel: [f32; 2],

    pub area: f32,
    pub target_area: f32,
    pub perimeter: f32,
    pub integrity: f32, // 1.0 healthy -> 0.0 mechanical/osmotic hemolysis (membrane ruptures!)

    /// [mean_o2 (0..1), mean_atp (0..1), membrane_stretch (ratio), sickle_alignment (0..1)]
    pub physio: [f32; 4],

    /// [major_axis_x, major_axis_y, eccentricity (0..1), flicker_energy (0..1)]
    pub shape: [f32; 4],

    /// Individual biological traits (mutable/testable per cell!):
    /// [spectrin_stiff (0.4..2.0), hb_sickle_gene (0..1), zeta_charge (0.3..1.5), age_senescence (0..1)]
    pub traits: [f32; 4],

    pub alive: u32,        // 0=gone, 1=intact RBC, 2=hemolyzing ghost membrane
    pub ring_n: u32,       // 36 active lipid-spectrin beads
    pub rouleaux_links: u32,
    pub rupture_timer: u32,

    /// Live physical internal inventory counted from REAL particles every tick:
    /// [n_hb, n_spectrin, n_atp, n_polymerized_hb]
    pub inv: [u32; 4],

    /// [radius_scale (0.92..1.08), base_area, crenation_factor (0..1), ghost_alpha]
    pub geom: [f32; 4],
}

/// One physically simulated macromolecule, hemoglobin tetramer, spectrin node, ATP, or plasma particle (48 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Molecule {
    pub pos: [f32; 2],
    pub vel: [f32; 2],

    pub kind: u32,      // KIND_*
    pub host_cell: u32, // owning RBC id, or INVALID_ID if free in Petri dish plasma (or spilled after hemolysis!)
    pub link_idx: u32,  // SPECTRIN: tethered membrane vertex local_idx; HB: polymerization partner hint
    pub flags: u32,     // bit 0 = polymerized HbS fiber state

    pub o2_bound: f32,  // Real cooperative Hill-curve bound oxygen [0=deoxy purple-crimson, 1=oxy bright scarlet]
    pub energy: f32,    // ATP energy / thermal agitation
    pub phase: f32,     // Orientation angle / oscillation phase
    pub radius: f32,    // Physical excluded-volume radius
}

/// Live experiment & physics parameters uploaded every tick (128 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SimParams {
    pub world_size: f32,
    pub dt: f32,
    pub time: f32,
    pub tick: u32,

    pub rbc_count: u32,
    pub particle_count: u32,
    pub vgrid_dim: u32,
    pub pgrid_dim: u32,

    pub fluid_res: u32,
    pub dish_radius: f32,
    pub swirl_speed: f32,      // Circular Petri dish fluid current speed (0..25)
    pub fluid_drag: f32,       // Plasma viscosity / Stokes drag

    pub tonicity: f32,         // Plasma osmolarity: 0.55=Hypotonic (swell/burst), 1.0=Isotonic, 1.55=Hypertonic (crenate)
    pub dish_oxygen: f32,      // Ambient dissolved O2 level (0.0=hypoxic venous, 1.0=oxygenated arterial)
    pub sickle_mutation: f32,  // Population HbS mutation strength (0=normal HbA, 1=severe Sickle Cell HbS!)
    pub spectrin_scale: f32,   // Global spectrin cytoskeleton stiffness multiplier (0.25..2.5)

    pub fibrinogen: f32,       // Plasma fibrinogen / Rouleaux stacking strength (0..2.0)
    pub brownian_temp: f32,    // Thermal macromolecular chaos intensity (0..2.0)
    pub atp_supply: f32,       // Plasma glucose / glycolytic ATP regeneration rate (0..2.0)
    pub o2_gradient_mode: u32, // 0=uniform dish O2, 1=oxygenated rim / hypoxic center (watch real O2 loading & unloading!)

    /// Interactive micro-pipette: [world_x, world_y, radius, strength]
    pub brush_pos_rad_str: [f32; 4],
    /// Pipette mode: 0=off, 1=stir vortex, 2=hypoxic drop (O2 sink), 3=shear poke
    pub brush_mode: u32,
    pub selected_cell: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

impl Default for SimParams {
    fn default() -> Self {
        Self {
            world_size: WORLD_SIZE,
            dt: 0.045,
            time: 0.0,
            tick: 0,
            rbc_count: 420,
            particle_count: MAX_PARTICLES,
            vgrid_dim: VGRID_DIM,
            pgrid_dim: PGRID_DIM,
            fluid_res: FLUID_RES,
            dish_radius: DISH_RADIUS,
            swirl_speed: 10.5,      // Gentle continuous circular current around the Petri dish!
            fluid_drag: 5.2,
            tonicity: 1.0,          // Physiological 290 mOsm isotonic plasma
            dish_oxygen: 0.88,      // Arterial oxygenated blood
            sickle_mutation: 0.0,   // Healthy HbA by default (dial up + lower O2 to watch real emergent HbS sickling!)
            spectrin_scale: 1.0,
            fibrinogen: 0.85,       // Natural physiological rouleaux stacking in slow eddies
            brownian_temp: 1.0,     // Physiological 37C macromolecular crowding chaos
            atp_supply: 1.0,
            o2_gradient_mode: 0,
            brush_pos_rad_str: [0.0; 4],
            brush_mode: 0,
            selected_cell: INVALID_ID,
            _pad0: 0,
            _pad1: 0,
        }
    }
}

/// GPU-reduced real-time blood population telemetry (64 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct StatsGpu {
    pub intact_rbcs: u32,
    pub hemolyzed_rbcs: u32,
    pub rouleaux_rbcs: u32,
    pub sickled_rbcs: u32,

    pub total_hb: u32,
    pub spilled_hb: u32,
    pub polymerized_hb: u32,
    pub total_atp: u32,

    pub sum_o2_x1000: u32,
    pub sum_stretch_x1000: u32,
    pub sum_integrity_x1000: u32,
    pub total_platelets: u32,

    pub total_plasma: u32,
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
    pub total_hb: u32,
    pub spilled_hb: u32,
    pub polymerized_hb: u32,
    pub total_atp: u32,
    pub mean_o2_pct: f32,
    pub mean_stretch_pct: f32,
    pub mean_integrity_pct: f32,
    pub total_platelets: u32,
    pub total_plasma: u32,
}

impl From<StatsGpu> for SimStats {
    fn from(g: StatsGpu) -> Self {
        let denom = (g.intact_rbcs.max(1) as f32) * 10.0; // x1000 -> %
        Self {
            intact_rbcs: g.intact_rbcs,
            hemolyzed_rbcs: g.hemolyzed_rbcs,
            rouleaux_rbcs: g.rouleaux_rbcs,
            sickled_rbcs: g.sickled_rbcs,
            total_hb: g.total_hb,
            spilled_hb: g.spilled_hb,
            polymerized_hb: g.polymerized_hb,
            total_atp: g.total_atp,
            mean_o2_pct: g.sum_o2_x1000 as f32 / denom,
            mean_stretch_pct: g.sum_stretch_x1000 as f32 / denom,
            mean_integrity_pct: g.sum_integrity_x1000 as f32 / denom,
            total_platelets: g.total_platelets,
            total_plasma: g.total_plasma,
        }
    }
}

/// Crisp physical renderer camera uniforms (80 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CameraUniforms {
    pub center: [f32; 2],
    pub viewport: [f32; 2],
    pub zoom: f32,
    pub world_size: f32,
    pub dish_radius: f32,
    pub time: f32,
    /// 0 = Physical Blood (Crisp translucent crimson RBCs + densely packed chaotic hemoglobin interior!)
    /// 1 = Molecular Cutaway (High-contrast dark stage showing every Hb/O2, spectrin mesh & ATP molecule!)
    /// 2 = Fluid Shear & O2 Map (Live circular Petri dish velocity/vorticity + oxygen field)
    pub view_mode: u32,
    pub fluid_res: u32,
    pub selected_cell: u32,
    pub o2_gradient_mode: u32,
    pub dish_oxygen: f32,
    pub contrast: f32,
    pub brush_active: f32,
    pub _pad0: f32,
    pub brush_pos_rad: [f32; 4],
}
