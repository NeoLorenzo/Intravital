const MAX_CELLS: u32 = 1024u;
const MAX_VERTS: u32 = 48u;
const TOTAL_VERTS: u32 = 49152u;
const MAX_PARTICLES: u32 = 65536u;
const INVALID_ID: u32 = 0xFFFFFFFFu;

const WORLD_SIZE: f32 = 2048.0;
const DISH_HALF: f32 = 1024.0;
const DISH_RADIUS: f32 = 960.0;

const GRID_DIM: u32 = 128u;
const GRID_CELLS: u32 = 16384u;
const BUCKET_CAP: u32 = 16u;

const FLUID_RES: u32 = 256u;
const CELL_COUNTERS_STRIDE: u32 = 12u;

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

// Sub-cellular physical particle kinds (zero hardcoded cell types!)
const KIND_EMPTY: u32 = 0u;
const KIND_MONOMER: u32 = 1u;
const KIND_ORGANIC: u32 = 2u;
const KIND_ATP: u32 = 3u;
const KIND_PIGMENT: u32 = 4u;
const KIND_ENZYME: u32 = 5u;
const KIND_FIBER: u32 = 6u;
const KIND_DNA: u32 = 7u;

// Default equilibrium membrane segment rest length (world units)
const REST_EDGE_LEN: f32 = 2.6;

struct MembraneVert {
    pos: vec2<f32>,
    vel: vec2<f32>,

    normal: vec2<f32>,
    rest_len: f32,
    pore_flag: f32,

    adhesion_partner: u32,
    cell_id: u32,
    local_idx: u32,
    contact_cell: u32,
}

struct Cell {
    centroid: vec2<f32>,
    vel: vec2<f32>,

    area: f32,
    target_area: f32,
    perimeter: f32,
    integrity: f32,

    polarity: vec2<f32>,
    z_depth: f32,
    age: f32,

    alive: u32,
    ring_n: u32,
    generation: u32,
    lineage_id: u32,

    pinch_a: u32,
    pinch_b: u32,
    pinch_t: f32,
    metabolic_flash: f32,

    dna_expr: vec4<f32>,
    dna_mech: vec4<f32>,
    dna_behav: vec4<f32>,

    counts_a: vec4<u32>,
    counts_b: vec4<u32>,

    split_child: u32,
    split_axis_x: f32,
    split_axis_y: f32,
    split_mid_dot: f32,
}

struct Particle {
    pos: vec2<f32>,
    vel: vec2<f32>,

    kind: u32,
    host_cell: u32,
    link_idx: u32,
    flags: u32,

    charge: f32,
    phase: f32,
    z_offset: f32,
    aux: f32,
}

struct SimParams {
    world_size: f32,
    dt: f32,
    time: f32,
    tick: u32,

    max_cells: u32,
    max_verts: u32,
    max_particles: u32,
    grid_dim: u32,

    fluid_res: u32,
    light_intensity: f32,
    lamp_angle: f32,
    mutation_scale: f32,

    fluid_drag: f32,
    membrane_upkeep: f32,
    adhesion_scale: f32,
    dish_radius: f32,

    brush_pos_rad_str: vec4<f32>,
    brush_mode: u32,
    day_night_cycle: u32,
    selected_cell: u32,
    selected_lineage: u32,
}

struct StatsGpu {
    live_cells: u32,
    dividing_cells: u32,
    adhered_cells: u32,
    max_generation: u32,

    births: u32,
    deaths: u32,
    total_membrane_beads: u32,
    total_adhesion_links_x2: u32,

    count_monomer: u32,
    count_organic: u32,
    count_atp: u32,
    count_pigment: u32,

    count_enzyme: u32,
    count_fiber: u32,
    count_dna: u32,
    free_water_particles: u32,

    sum_expr_pigment: u32,
    sum_expr_enzyme: u32,
    sum_expr_fiber: u32,
    sum_adhesion: u32,
}

fn pcg_hash(v_in: u32) -> u32 {
    var s = v_in * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn rand01(seed: u32) -> f32 {
    return f32(pcg_hash(seed)) * (1.0 / 4294967296.0);
}

fn rand_signed(seed: u32) -> f32 {
    return rand01(seed) * 2.0 - 1.0;
}

fn pos_to_bucket(pos: vec2<f32>, world_size: f32, grid_dim: u32) -> u32 {
    let gx = clamp(i32(floor((pos.x / world_size) * f32(grid_dim))), 0, i32(grid_dim) - 1);
    let gy = clamp(i32(floor((pos.y / world_size) * f32(grid_dim))), 0, i32(grid_dim) - 1);
    return u32(gy) * grid_dim + u32(gx);
}

fn dish_light_at(pos: vec2<f32>, params: SimParams) -> f32 {
    let dish_c = vec2<f32>(params.world_size * 0.5);
    let rel = (pos - dish_c) / max(params.dish_radius, 1.0);
    let r2 = dot(rel, rel);
    // Centered radial Kohler condenser illumination (brightest in open water, dim near glass wall -> ZERO wall pile-up!)
    let condenser = exp(-r2 * 0.72);
    // Gentle drifting thermal/caustic light patches in open water so cells explore naturally
    let t = params.time * 0.035;
    let light_patch = 0.88 + 0.16 * sin(rel.x * 3.4 + t) * cos(rel.y * 3.1 - t * 0.8);
    var day_mul = 1.0;
    if (params.day_night_cycle != 0u) {
        day_mul = 0.30 + 0.70 * max(0.0, sin(params.time * 0.045));
    }
    var spot = 0.0;
    if (params.brush_mode == 4u) {
        let d = length(pos - params.brush_pos_rad_str.xy);
        let br = max(params.brush_pos_rad_str.z, 10.0);
        spot = 1.5 * exp(-(d * d) / (br * br * 0.65));
    }
    return max(0.06, params.light_intensity * condenser * light_patch * day_mul + spot);
}

fn clamp_inside_dish(pos: vec2<f32>, vel: vec2<f32>, margin: f32, params: SimParams) -> vec4<f32> {
    let dish_c = vec2<f32>(params.world_size * 0.5);
    let max_r = params.dish_radius - margin;
    let rel = pos - dish_c;
    let d = length(rel);
    if (d > max_r && d > 1e-4) {
        let n = rel / d;
        let clamped_p = dish_c + n * max_r;
        // Overdamped no-slip glass wall: absorb outward normal & damp tangential sliding
        let vn = dot(vel, n);
        var new_v = vel;
        if (vn > 0.0) {
            new_v = (vel - n * (1.15 * vn)) * 0.45;
        }
        return vec4<f32>(clamped_p, new_v);
    }
    return vec4<f32>(pos, vel);
}

fn normalize_expr(expr: vec4<f32>) -> vec4<f32> {
    let e = max(expr, vec4<f32>(0.02));
    let s = e.x + e.y + e.z + e.w;
    return e / max(s, 0.001);
}

fn mutate_float(v: f32, lo: f32, hi: f32, rate: f32, seed: u32) -> f32 {
    if (rand01(seed) > rate) {
        return v;
    }
    let span = hi - lo;
    // Mix small fine drifts with occasional larger evolutionary leaps
    var delta = rand_signed(seed ^ 0x9E3779B9u) * span * 0.16;
    if (rand01(seed ^ 0x517CC1B7u) < 0.14) {
        delta = rand_signed(seed ^ 0x6C62272Eu) * span * 0.42;
    }
    return clamp(v + delta, lo, hi);
}
