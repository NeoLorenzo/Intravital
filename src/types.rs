use bytemuck::{Pod, Zeroable};

pub const MAX_CELLS: u32 = 1_024;
pub const MAX_VERTS: u32 = 48;
pub const TOTAL_VERTS: u32 = MAX_CELLS * MAX_VERTS; // 49,152 physically simulated membrane beads
pub const MAX_PARTICLES: u32 = 65_536; // 65,536 physically simulated molecules, organelles & fibers
pub const INVALID_ID: u32 = u32::MAX;

pub const WORLD_SIZE: f32 = 2048.0;
pub const DISH_CENTER: [f32; 2] = [WORLD_SIZE * 0.5, WORLD_SIZE * 0.5];
pub const DISH_RADIUS: f32 = 960.0;

pub const GRID_DIM: u32 = 128; // 16x16 world units per spatial bucket
pub const GRID_CELLS: u32 = GRID_DIM * GRID_DIM; // 16,384 buckets
pub const BUCKET_CAP: u32 = 16; // fixed slots per bucket (1 MB per grid)

pub const FLUID_RES: u32 = 256;
pub const FLUID_CELLS: u32 = FLUID_RES * FLUID_RES;

pub const CELL_COUNTERS_STRIDE: u32 = 12;

// Sub-cellular physical particle kinds (real physical entities — NO hardcoded cell classes!)
#[allow(dead_code)]
pub const KIND_EMPTY: u32 = 0;
pub const KIND_MONOMER: u32 = 1; // Free/internal carbon building block (mass = 1)
pub const KIND_ORGANIC: u32 = 2; // High-energy broken lipid/peptide debris (mass = 1)
pub const KIND_ATP: u32 = 3;     // Pure chemical energy carrier packet (mass = 0)
pub const KIND_PIGMENT: u32 = 4; // Light-harvesting chlorophyll/thylakoid complex (mass = 1)
pub const KIND_ENZYME: u32 = 5;  // Catabolic digestive enzyme vesicle (mass = 1)
pub const KIND_FIBER: u32 = 6;   // Cytoskeletal actin-myosin contractile motor node (mass = 1)
pub const KIND_DNA: u32 = 7;     // Chromatin/DNA polymer strand bead (mass = 1)

/// One physically simulated lipid-bilayer membrane vertex (48 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct MembraneVert {
    pub pos: [f32; 2],
    pub vel: [f32; 2],

    pub normal: [f32; 2],
    pub rest_len: f32,
    pub pore_flag: f32, // >= 0.5 if active transporter pore embedded here

    pub adhesion_partner: u32, // global vertex index of adhered neighbor cell, or INVALID_ID
    pub cell_id: u32,          // owning cell index (0..MAX_CELLS-1), or INVALID_ID
    pub local_idx: u32,        // 0..ring_n-1
    pub contact_cell: u32,     // touching neighbor cell_id this tick, or INVALID_ID
}

/// One deformable soft-body protocell compartment (176 bytes = 11 x vec4, 16-byte aligned).
/// Zero hardcoded cell types: all morphology and behavior emerge from continuous DNA expression
/// and the actual physical particles living inside this membrane ring.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Cell {
    pub centroid: [f32; 2],
    pub vel: [f32; 2],

    pub area: f32,
    pub target_area: f32,
    pub perimeter: f32,
    pub integrity: f32, // 0..1; when <= 0 membrane ruptures (lysis)

    pub polarity: [f32; 2], // unit direction for cytoskeletal crawling / chemotaxis
    pub z_depth: f32,       // optical focal plane depth (0..1)
    pub age: f32,

    pub alive: u32,      // 0=dead, 1=alive, 2=dividing (cytokinesis), 3=lysing
    pub ring_n: u32,     // active vertices in membrane ring [16..48]
    pub generation: u32, // evolutionary generation
    pub lineage_id: u32, // persistent colony/lineage identifier

    pub pinch_a: u32,         // first cleavage-furrow vertex
    pub pinch_b: u32,         // opposite cleavage-furrow vertex
    pub pinch_t: f32,         // 0..1 cytokinesis pinch progress
    pub metabolic_flash: f32, // subtle live ATP/metabolic turnover activity

    /// Continuous DNA synthesis expression weights (unnormalized positive floats):
    /// [expr_pigment, expr_enzyme, expr_fiber, expr_pore]
    pub dna_expr: [f32; 4],

    /// Continuous DNA mechanical & multicellular traits:
    /// [adhesion (0..1), membrane_stiff (0.15..1.0), turgor_target (0.75..1.45), division_verts (26..44)]
    pub dna_mech: [f32; 4],

    /// Continuous DNA behavioral & developmental differentiation traits:
    /// [chemotaxis_bias (-1..1), diff_shift (-0.5..0.5), gap_share (0..1), mutation_rate (0.04..0.24)]
    pub dna_behav: [f32; 4],

    /// Live physical organelle inventory inside this membrane:
    /// [n_pigment, n_enzyme, n_fiber, n_dna]
    pub counts_a: [u32; 4],

    /// Live physical resource inventory & adhesion contacts:
    /// [n_atp, n_monomer, n_organic, adhered_verts]
    pub counts_b: [u32; 4],

    /// Cytokinesis split handoff (transient for 1 sub-pass so internal particles rebind cleanly):
    /// [just_split_child, split_axis_x_bits, split_axis_y_bits, split_mid_packed]
    pub split_child: u32,
    pub split_axis_x: f32,
    pub split_axis_y: f32,
    pub split_mid_dot: f32,
}

/// One physically simulated sub-cellular molecule, organelle, fiber, or DNA bead (48 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Particle {
    pub pos: [f32; 2],
    pub vel: [f32; 2],

    pub kind: u32,      // KIND_*
    pub host_cell: u32, // owning cell_id or INVALID_ID if free in dish water
    pub link_idx: u32,  // DNA: next DNA bead idx; FIBER: tethered membrane local_idx
    pub flags: u32,     // DNA strand copy (0 or 1), or transient tags

    pub charge: f32,   // photon charge / ATP energy / fiber stroke charge
    pub phase: f32,    // oscillation phase
    pub z_offset: f32, // focal depth offset
    pub aux: f32,      // physical radius / activity intensity
}

/// Simulation parameters uploaded per sub-step (128 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SimParams {
    pub world_size: f32,
    pub dt: f32,
    pub time: f32,
    pub tick: u32,

    pub max_cells: u32,
    pub max_verts: u32,
    pub max_particles: u32,
    pub grid_dim: u32,

    pub fluid_res: u32,
    pub light_intensity: f32,
    pub lamp_angle: f32,
    pub mutation_scale: f32,

    pub fluid_drag: f32,
    pub membrane_upkeep: f32,
    pub adhesion_scale: f32,
    pub dish_radius: f32,

    /// Interactive micro-pipette: [world_x, world_y, radius, strength]
    pub brush_pos_rad_str: [f32; 4],
    /// Pipette mode: 0=off, 1=stir fluid vortex, 2=drop organic debris, 3=drop monomers, 4=lamp spotlight
    pub brush_mode: u32,
    pub day_night_cycle: u32,
    pub selected_cell: u32,
    pub selected_lineage: u32,
}

impl Default for SimParams {
    fn default() -> Self {
        Self {
            world_size: WORLD_SIZE,
            dt: 0.055,
            time: 0.0,
            tick: 0,
            max_cells: MAX_CELLS,
            max_verts: MAX_VERTS,
            max_particles: MAX_PARTICLES,
            grid_dim: GRID_DIM,
            fluid_res: FLUID_RES,
            light_intensity: 1.0,
            lamp_angle: -0.65,
            mutation_scale: 1.0,
            fluid_drag: 4.8,
            membrane_upkeep: 0.00095,
            adhesion_scale: 1.0,
            dish_radius: DISH_RADIUS,
            brush_pos_rad_str: [0.0; 4],
            brush_mode: 0,
            day_night_cycle: 0,
            selected_cell: INVALID_ID,
            selected_lineage: INVALID_ID,
        }
    }
}

/// GPU-reduced telemetry & exact integer carbon mass conservation readout (80 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct StatsGpu {
    pub live_cells: u32,
    pub dividing_cells: u32,
    pub adhered_cells: u32,
    pub max_generation: u32,

    pub births: u32,
    pub deaths: u32,
    pub total_membrane_beads: u32,
    pub total_adhesion_links_x2: u32,

    pub count_monomer: u32,
    pub count_organic: u32,
    pub count_atp: u32,
    pub count_pigment: u32,

    pub count_enzyme: u32,
    pub count_fiber: u32,
    pub count_dna: u32,
    pub free_water_particles: u32,

    // Scaled trait averages across live cells (sum of trait * 1000)
    pub sum_expr_pigment: u32,
    pub sum_expr_enzyme: u32,
    pub sum_expr_fiber: u32,
    pub sum_adhesion: u32,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct SimStats {
    pub live_cells: u32,
    pub dividing_cells: u32,
    pub adhered_cells: u32,
    pub max_generation: u32,
    pub births: u32,
    pub deaths: u32,
    pub total_membrane_beads: u32,
    pub total_adhesion_links: u32,
    pub count_monomer: u32,
    pub count_organic: u32,
    pub count_atp: u32,
    pub count_pigment: u32,
    pub count_enzyme: u32,
    pub count_fiber: u32,
    pub count_dna: u32,
    pub free_water_particles: u32,
    /// Exact integer carbon count: membrane_beads + monomer + organic + pigment + enzyme + fiber + dna
    pub total_carbon: u32,
    pub avg_expr_pigment: f32,
    pub avg_expr_enzyme: f32,
    pub avg_expr_fiber: f32,
    pub avg_adhesion: f32,
}

impl From<StatsGpu> for SimStats {
    fn from(g: StatsGpu) -> Self {
        let total_carbon = g.total_membrane_beads
            + g.count_monomer
            + g.count_organic
            + g.count_pigment
            + g.count_enzyme
            + g.count_fiber
            + g.count_dna;
        let denom = (g.live_cells.max(1) as f32) * 1000.0;
        Self {
            live_cells: g.live_cells,
            dividing_cells: g.dividing_cells,
            adhered_cells: g.adhered_cells,
            max_generation: g.max_generation,
            births: g.births,
            deaths: g.deaths,
            total_membrane_beads: g.total_membrane_beads,
            total_adhesion_links: g.total_adhesion_links_x2 / 2,
            count_monomer: g.count_monomer,
            count_organic: g.count_organic,
            count_atp: g.count_atp,
            count_pigment: g.count_pigment,
            count_enzyme: g.count_enzyme,
            count_fiber: g.count_fiber,
            count_dna: g.count_dna,
            free_water_particles: g.free_water_particles,
            total_carbon,
            avg_expr_pigment: g.sum_expr_pigment as f32 / denom,
            avg_expr_enzyme: g.sum_expr_enzyme as f32 / denom,
            avg_expr_fiber: g.sum_expr_fiber as f32 / denom,
            avg_adhesion: g.sum_adhesion as f32 / denom,
        }
    }
}

/// Camera and optical microscope render settings uniform (80 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CameraUniforms {
    pub center: [f32; 2],
    pub viewport: [f32; 2],
    pub zoom: f32,
    pub world_size: f32,
    pub dish_radius: f32,
    pub time: f32,
    /// 0 = DIC Brightfield (Nomarski relief on real soft membranes & real internal machinery)
    /// 1 = Real Darkfield (diffraction-limited silver membranes & luminous internal organelles)
    /// 2 = Phase-Contrast (optical phase-ring microscopy)
    /// 3 = Fluid Currents & Molecular Field
    pub lens_mode: u32,
    pub fluid_res: u32,
    pub selected_cell: u32,
    pub selected_lineage: u32,
    pub show_fluid_overlay: f32,
    pub optical_contrast: f32,
    pub brush_active: f32,
    pub _pad0: f32,
    pub brush_pos_rad: [f32; 4], // xy = brush pos, z = brush rad, w = lamp_angle
}
