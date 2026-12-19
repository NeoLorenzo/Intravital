use bytemuck::{Pod, Zeroable};

pub const MAX_CELLS: u32 = 65_536; // 64K capacity (default dish runs lush 2k-10k cells in open water)
pub const MAX_BONDS: u32 = 6;
pub const INVALID_CELL: u32 = u32::MAX;
pub const WORLD_SIZE: f32 = 2048.0;
pub const DISH_CENTER: [f32; 2] = [WORLD_SIZE * 0.5, WORLD_SIZE * 0.5];
pub const DISH_RADIUS: f32 = 960.0;
pub const FIELD_RES: u32 = 512;
pub const FIELD_CELLS: u32 = FIELD_RES * FIELD_RES;
pub const FLUID_RES: u32 = 256;
pub const FLUID_CELLS: u32 = FLUID_RES * FLUID_RES;
pub const GRID_DIM: u32 = 64; // 32x32 world units per bucket
pub const GRID_CELLS: u32 = GRID_DIM * GRID_DIM; // 4,096 buckets
pub const GRID_BLOCKS: u32 = GRID_CELLS / 256; // 16 blocks

// Discrete biological cell types
pub const TYPE_PHOTOCYTE: u32 = 0; // Chloroplast autotroph (makes biomass from light+minerals, cannot swim)
pub const TYPE_FLAGELLOCYTE: u32 = 1; // Flagellated swimmer (high thrust, cannot photosynthesize!)
pub const TYPE_MYOCYTE: u32 = 2; // Contractile muscle hinge (bends/pulses tissue bonds in waves!)
pub const TYPE_DECOMPOSER: u32 = 3; // Amoeboid saprotroph (digests organic detritus -> biomass + minerals)
pub const TYPE_STEM: u32 = 4; // Giant reproductive stem/germ cell (stores reserves, buds spores)

/// Hot per-cell physical, developmental & visual state (80 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CellState {
    pub pos: [f32; 2],
    pub vel: [f32; 2],
    pub angle: f32,
    pub radius: f32,
    /// Conserved cellular carbon/biomass
    pub energy: f32,
    pub age: f32,

    pub alive: u32,       // 0=dead, 1=alive, 2=dying
    pub generation: u32,  // evolutionary generation
    pub organism_id: u32, // shared across all bonded cells of one organism
    /// Packed state:
    /// bits [0..4] = flags (want_divide, spore_bud, active)
    /// bits [4..8] = cell_type (0..4)
    /// bits [8..12] = active bond_count (0..6)
    /// bits [12..14] = developmental mode index (0..3)
    pub state_flags: u32,

    /// [morph_phase (body axis 0..1), contraction_state (-1..1), vascular_flow (-1..1), z_depth (0..1)]
    pub morph: [f32; 4],
    /// Natural biological pigment tint [r, g, b] + metabolic activity [a]
    pub color_tint: [f32; 4],
}

/// One developmental state inside an organism's DNA (32 bytes = 2 x vec4).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct DevMode {
    /// [cell_type_f (0..4.99), next_self_mode (0..3.99), child_mode (0..3.99), stay_bonded_prob (0..1)]
    pub spec0: [f32; 4],
    /// [split_angle (-PI..PI), target_radius (2.5..8.5), split_mass (1.2..4.8), osc_freq_or_stiff (0.3..1.5)]
    pub spec1: [f32; 4],
}

/// Compact 4-mode developmental DNA genome (160 bytes = 10 x vec4, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Genome {
    pub modes: [DevMode; 4],
    /// [light_steer, organic_steer, mineral_steer, align_weight]
    pub steer_w: [f32; 4],
    /// [max_bonds_norm (0..1), crosslink_drive (0..1), vascular_share (0..1), mutation_rate (0.02..0.18)]
    pub tissue_w: [f32; 4],
}

/// Fixed-stride per-cell tissue bond list (32 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct BondList {
    pub peers: [u32; 6],
    pub count: u32,
    pub _pad: u32,
}

impl Default for BondList {
    fn default() -> Self {
        Self {
            peers: [INVALID_CELL; 6],
            count: 0,
            _pad: 0,
        }
    }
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
    pub grid_dim: u32,
    pub field_res: u32,
    pub fluid_res: u32,

    pub light_intensity: f32,
    pub lamp_angle: f32,
    pub mutation_scale: f32,
    pub fluid_drag: f32,

    pub basal_cost: f32,
    pub bond_stiffness_scale: f32,
    pub diffusion_rate: f32,
    pub dish_radius: f32,

    /// Interactive pipette: [world_x, world_y, radius, strength]
    pub brush_pos_rad_str: [f32; 4],
    /// Pipette mode: 0=off, 1=drop organics, 2=drop minerals, 3=stir fluid swirl, 4=spotlight
    pub brush_mode: u32,
    pub day_night_cycle: u32,
    pub selected_cell: u32,
    pub selected_organism: u32,
}

impl Default for SimParams {
    fn default() -> Self {
        Self {
            world_size: WORLD_SIZE,
            dt: 0.05,
            time: 0.0,
            tick: 0,
            max_cells: MAX_CELLS,
            grid_dim: GRID_DIM,
            field_res: FIELD_RES,
            fluid_res: FLUID_RES,
            light_intensity: 1.05,
            lamp_angle: -0.65,
            mutation_scale: 1.0,
            fluid_drag: 6.2, // True overdamped Low-Reynolds-Number Stokes drag!
            basal_cost: 0.0024,
            bond_stiffness_scale: 1.0,
            diffusion_rate: 0.16,
            dish_radius: DISH_RADIUS,
            brush_pos_rad_str: [0.0; 4],
            brush_mode: 0,
            day_night_cycle: 0,
            selected_cell: INVALID_CELL,
            selected_organism: INVALID_CELL,
        }
    }
}

/// GPU-reduced per-frame telemetry & exact closed-mass balance (64 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct StatsGpu {
    pub live_count: u32,
    pub max_generation: u32,
    pub births: u32,
    pub deaths: u32,

    pub bonded_cells: u32,
    pub total_bonds_x2: u32,
    pub sum_biomass_fp: u32,  // sum(cell.energy * 64)
    pub sum_minerals_fp: u32, // sum(field.y * 64)

    pub sum_organics_fp: u32, // sum(field.z * 64)
    pub count_photo: u32,
    pub count_flag: u32,
    pub count_myo: u32,

    pub count_decomp: u32,
    pub count_stem: u32,
    pub giant_cells: u32,
    pub _pad: u32,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct SimStats {
    pub live_count: u32,
    pub max_generation: u32,
    pub births: u32,
    pub deaths: u32,
    pub bonded_cells: u32,
    pub total_bonds: u32,
    pub total_biomass: f32,
    pub total_minerals: f32,
    pub total_organics: f32,
    pub total_mass: f32,
    pub count_photo: u32,
    pub count_flag: u32,
    pub count_myo: u32,
    pub count_decomp: u32,
    pub count_stem: u32,
}

impl From<StatsGpu> for SimStats {
    fn from(g: StatsGpu) -> Self {
        let total_biomass = g.sum_biomass_fp as f32 / 64.0;
        let total_minerals = g.sum_minerals_fp as f32 / 64.0;
        let total_organics = g.sum_organics_fp as f32 / 64.0;
        Self {
            live_count: g.live_count,
            max_generation: g.max_generation,
            births: g.births,
            deaths: g.deaths,
            bonded_cells: g.bonded_cells,
            total_bonds: g.total_bonds_x2 / 2,
            total_biomass,
            total_minerals,
            total_organics,
            total_mass: total_biomass + total_minerals + total_organics,
            count_photo: g.count_photo,
            count_flag: g.count_flag,
            count_myo: g.count_myo,
            count_decomp: g.count_decomp,
            count_stem: g.count_stem,
        }
    }
}

/// Live summary of an entire clicked multicellular organism.
#[derive(Copy, Clone, Debug, Default)]
pub struct OrganismInfo {
    pub organism_id: u32,
    pub cell_count: u32,
    pub total_energy: f32,
    pub max_radius: f32,
    pub photo_cells: u32,
    pub flag_cells: u32,
    pub myo_cells: u32,
    pub decomp_cells: u32,
    pub stem_cells: u32,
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
    /// 0 = DIC (Differential Interference Contrast - default photorealistic brightfield!)
    /// 1 = Phase-Contrast (cool optical brightfield with phase rings)
    /// 2 = Real Darkfield (silvery translucent optical glass on dark slide)
    /// 3 = Fluid Wake & Chemistry (live micro-vortices + minerals + organics)
    pub lens_mode: u32,
    pub field_res: u32,
    pub fluid_res: u32,
    pub selected_cell: u32,
    pub selected_organism: u32,
    pub show_fields: f32,
    pub optical_contrast: f32,
    pub brush_active: f32,
    pub brush_pos_rad: [f32; 4], // xy = brush pos, z = brush rad, w = lamp_angle
}

pub fn cell_type_name(t: u32) -> &'static str {
    match t {
        TYPE_PHOTOCYTE => "Photocyte (Chloroplast)",
        TYPE_FLAGELLOCYTE => "Flagellocyte (Swimmer)",
        TYPE_MYOCYTE => "Myocyte (Muscle Hinge)",
        TYPE_DECOMPOSER => "Decomposer (Amoeboid)",
        _ => "Stem / Germ Cell",
    }
}

/// Natural biological pigment tint for each discrete cell type (muted real microscopy pigments!).
pub fn cell_type_pigment(t: u32) -> [f32; 4] {
    match t {
        // Olive-chlorophyll algal green
        TYPE_PHOTOCYTE => [0.36, 0.56, 0.30, 0.6],
        // Pale silvery-teal translucent flagellate cytoplasm
        TYPE_FLAGELLOCYTE => [0.58, 0.66, 0.68, 0.6],
        // Subtle warm rose-ochre contractile myofibril tint
        TYPE_MYOCYTE => [0.68, 0.48, 0.44, 0.6],
        // Warm amber-sienna saprotroph vacuoles
        TYPE_DECOMPOSER => [0.68, 0.56, 0.36, 0.6],
        // Milky ivory-pearl dense stem cell
        _ => [0.64, 0.63, 0.58, 0.6],
    }
}
