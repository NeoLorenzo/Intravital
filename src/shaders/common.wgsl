// Shared WGSL structs & helpers for Primordial Phase 3 (Pass 1 Realism Upgrade):
// - 5 Discrete strictly specialized cell types (Photocyte, Flagellocyte, Myocyte, Decomposer, Stem)
// - Smooth pre-mitotic cleavage & gradual ghost-membrane lysis (alive=3)
// - Exact Closed Conservation of Matter + Dissolved O2 (channel w) + Incompressible 2D Micro-Fluid

const INVALID_CELL: u32 = 0xFFFFFFFFu;
const MAX_BONDS: u32 = 6u;
const FLAG_WANT_DIVIDE: u32 = 1u;
const FLAG_SPORE_BUD: u32 = 2u;
const FLAG_ACTIVE: u32 = 4u;
const FP_SCALE: f32 = 16384.0;
const FLUID_FP_SCALE: f32 = 1024.0;

const TYPE_PHOTOCYTE: u32 = 0u;
const TYPE_FLAGELLOCYTE: u32 = 1u;
const TYPE_MYOCYTE: u32 = 2u;
const TYPE_DECOMPOSER: u32 = 3u;
const TYPE_STEM: u32 = 4u;

struct CellState {
    pos: vec2<f32>,
    vel: vec2<f32>,
    angle: f32,
    radius: f32,
    energy: f32,
    age: f32,

    alive: u32,       // 0=dead, 1=alive, 2=reclaim_now, 3=lysing_ghost
    generation: u32,
    organism_id: u32,
    state_flags: u32, // [0..4]=flags, [4..8]=cell_type, [8..12]=bond_count, [12..14]=dev_mode

    morph: vec4<f32>,      // x=morph_phase, y=contraction (-1..1), z=mitosis_cleavage_or_lysis (0..1), w=z_depth (0.15..0.85)
    color_tint: vec4<f32>, // rgb=natural biological pigment, a=metabolic activity
};

struct DevMode {
    spec0: vec4<f32>, // cell_type_f, next_self_mode, child_mode, stay_bonded_prob
    spec1: vec4<f32>, // split_angle, target_radius, split_mass, osc_freq_or_stiff
};

struct Genome {
    modes: array<DevMode, 4>,
    steer_w: vec4<f32>,  // light_steer, organic_steer, mineral_steer, align_weight
    tissue_w: vec4<f32>, // max_bonds_norm, crosslink_drive, vascular_share, mutation_rate
};

struct BondList {
    peers: array<u32, 6>,
    count: u32,
    _pad: u32,
};

struct SimParams {
    world_size: f32,
    dt: f32,
    time: f32,
    tick: u32,

    max_cells: u32,
    grid_dim: u32,
    field_res: u32,
    fluid_res: u32,

    light_intensity: f32,
    lamp_angle: f32,
    mutation_scale: f32,
    fluid_drag: f32,

    basal_cost: f32,
    bond_stiffness_scale: f32,
    diffusion_rate: f32,
    dish_radius: f32,

    brush_pos_rad_str: vec4<f32>,
    brush_mode: u32,
    day_night_cycle: u32,
    selected_cell: u32,
    selected_organism: u32,
};

struct StatsGpu {
    live_count: atomic<u32>,
    max_generation: atomic<u32>,
    births: atomic<u32>,
    deaths: atomic<u32>,

    bonded_cells: atomic<u32>,
    total_bonds_x2: atomic<u32>,
    sum_biomass_fp: atomic<u32>,
    sum_minerals_fp: atomic<u32>,

    sum_organics_fp: atomic<u32>,
    count_photo: atomic<u32>,
    count_flag: atomic<u32>,
    count_myo: atomic<u32>,

    count_decomp: atomic<u32>,
    count_stem: atomic<u32>,
    giant_cells: atomic<u32>,
    _pad: atomic<u32>,
};

fn pcg_hash(v_in: u32) -> u32 {
    var state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(seed: ptr<function, u32>) -> f32 {
    *seed = pcg_hash(*seed);
    return f32(*seed & 0x00FFFFFFu) / 16777216.0;
}

fn rand_normal(seed: ptr<function, u32>) -> f32 {
    let u = rand01(seed) + rand01(seed) + rand01(seed) + rand01(seed) - 2.0;
    return u * 1.7320508;
}

fn pack_state_flags(flags: u32, ctype: u32, bcount: u32, dmode: u32) -> u32 {
    return (flags & 15u) | ((ctype & 15u) << 4u) | ((bcount & 15u) << 8u) | ((dmode & 3u) << 12u);
}

fn unpack_cell_type(sf: u32) -> u32 { return (sf >> 4u) & 15u; }
fn unpack_bond_count(sf: u32) -> u32 { return (sf >> 8u) & 15u; }
fn unpack_dev_mode(sf: u32) -> u32 { return (sf >> 12u) & 3u; }

fn dish_center_vec(ws: f32) -> vec2<f32> {
    return vec2<f32>(ws * 0.5, ws * 0.5);
}

fn clamp_inside_dish(p: vec2<f32>, ws: f32, max_r: f32) -> vec2<f32> {
    let center = dish_center_vec(ws);
    let d = p - center;
    let dist = length(d);
    if (dist > max_r) {
        return center + (d / max(dist, 0.0001)) * max_r;
    }
    return p;
}

fn pixel_inside_dish(gx: i32, gy: i32, res: i32, ws: f32, dish_r: f32) -> bool {
    if (gx < 0 || gy < 0 || gx >= res || gy >= res) { return false; }
    let wp = (vec2<f32>(f32(gx), f32(gy)) + 0.5) * (ws / f32(res));
    let d = wp - dish_center_vec(ws);
    return dot(d, d) <= dish_r * dish_r;
}

// Per-cell-type bond limit: Flagellocytes stay 1-bond exterior thrusters; Myocytes stay 2-bond hinges!
fn cell_max_bonds_for_type(g: Genome, ctype: u32) -> u32 {
    let base_max = u32(clamp(round(g.tissue_w.x * 5.0), 1.0, 6.0));
    if (ctype == TYPE_FLAGELLOCYTE) { return 1u; }
    if (ctype == TYPE_MYOCYTE) { return min(base_max, 2u); }
    return base_max;
}

fn mode_cell_type(m: DevMode) -> u32 {
    return u32(clamp(floor(m.spec0.x), 0.0, 4.0));
}

fn cell_capacity_for_mode(m: DevMode) -> f32 {
    let ctype = mode_cell_type(m);
    let r = clamp(m.spec1.y, 2.5, 8.8);
    let area = (r / 3.5) * (r / 3.5);
    let stem_bonus = select(1.0, 1.55, ctype == TYPE_STEM);
    return max(m.spec1.z, 0.95) * (0.45 + 0.55 * area) * stem_bonus;
}

// Natural biological microscope pigments (muted authentic microscopy palette)
fn type_to_pigment(ctype: u32, activity: f32) -> vec4<f32> {
    var col = vec3<f32>(0.64, 0.63, 0.58);
    if (ctype == TYPE_PHOTOCYTE) {
        col = vec3<f32>(0.34, 0.54, 0.27); // Natural olive chlorophyll
    } else if (ctype == TYPE_FLAGELLOCYTE) {
        col = vec3<f32>(0.54, 0.65, 0.70); // Translucent cool glass-teal
    } else if (ctype == TYPE_MYOCYTE) {
        col = vec3<f32>(0.68, 0.48, 0.44); // Subtle muscular ochre-rose
    } else if (ctype == TYPE_DECOMPOSER) {
        col = vec3<f32>(0.68, 0.55, 0.34); // Warm saprotroph amber-sienna
    } else {
        col = vec3<f32>(0.66, 0.65, 0.60); // Pearlescent ivory stem cell
    }
    return vec4<f32>(col, clamp(activity, 0.0, 1.0));
}
