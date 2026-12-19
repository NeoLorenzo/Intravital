const MAX_CELLS: u32 = 512u;
const MAX_VERTS: u32 = 36u;
const TOTAL_VERTS: u32 = 18432u;
const MAX_PARTICLES: u32 = 65536u;
const INVALID_ID: u32 = 0xFFFFFFFFu;

const WORLD_SIZE: f32 = 2048.0;
const DISH_HALF: f32 = 1024.0;
const DISH_RADIUS: f32 = 960.0;

const VGRID_DIM: u32 = 128u;
const VGRID_CELLS: u32 = 16384u;
const VBUCKET_CAP: u32 = 16u;

const PGRID_DIM: u32 = 256u;
const PGRID_CELLS: u32 = 65536u;
const PBUCKET_CAP: u32 = 16u;

const FLUID_RES: u32 = 256u;
const CELL_COUNTERS_STRIDE: u32 = 8u;

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

const KIND_EMPTY: u32 = 0u;
const KIND_HB: u32 = 1u;
const KIND_SPECTRIN: u32 = 2u;
const KIND_ATP: u32 = 3u;
const KIND_PLATELET: u32 = 4u;
const KIND_PLASMA: u32 = 5u;

const RBC_EQ_RADIUS: f32 = 12.2;
const REST_EDGE_LEN: f32 = 2.13;

struct MembraneVert {
    pos: vec2<f32>,
    vel: vec2<f32>,

    normal: vec2<f32>,
    rest_len: f32,
    flicker_phase: f32,

    adhesion_partner: u32,
    cell_id: u32,
    local_idx: u32,
    strain_flags: u32,
}

struct RbcCell {
    centroid: vec2<f32>,
    vel: vec2<f32>,

    area: f32,
    target_area: f32,
    perimeter: f32,
    integrity: f32,

    physio: vec4<f32>,
    shape: vec4<f32>,
    traits: vec4<f32>,

    alive: u32,
    ring_n: u32,
    rouleaux_links: u32,
    rupture_timer: u32,

    inv: vec4<u32>,
    geom: vec4<f32>,
}

struct Molecule {
    pos: vec2<f32>,
    vel: vec2<f32>,

    kind: u32,
    host_cell: u32,
    link_idx: u32,
    flags: u32,

    o2_bound: f32,
    energy: f32,
    phase: f32,
    radius: f32,
}

struct SimParams {
    world_size: f32,
    dt: f32,
    time: f32,
    tick: u32,

    rbc_count: u32,
    particle_count: u32,
    vgrid_dim: u32,
    pgrid_dim: u32,

    fluid_res: u32,
    dish_radius: f32,
    swirl_speed: f32,
    fluid_drag: f32,

    tonicity: f32,
    dish_oxygen: f32,
    sickle_mutation: f32,
    spectrin_scale: f32,

    fibrinogen: f32,
    brownian_temp: f32,
    atp_supply: f32,
    o2_gradient_mode: u32,

    brush_pos_rad_str: vec4<f32>,
    brush_mode: u32,
    selected_cell: u32,
    _pad0: u32,
    _pad1: u32,
}

struct StatsGpu {
    intact_rbcs: u32,
    hemolyzed_rbcs: u32,
    rouleaux_rbcs: u32,
    sickled_rbcs: u32,

    total_hb: u32,
    spilled_hb: u32,
    polymerized_hb: u32,
    total_atp: u32,

    sum_o2_x1000: u32,
    sum_stretch_x1000: u32,
    sum_integrity_x1000: u32,
    total_platelets: u32,

    total_plasma: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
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

// Local dissolved Oxygen partial pressure (normalized pO2 in 0..1) inside the Petri dish
fn dish_o2_at(pos: vec2<f32>, dish_o2: f32, grad_mode: u32, brush_mode: u32, brush_prs: vec4<f32>) -> f32 {
    var po2 = dish_o2;
    if (grad_mode != 0u) {
        // Spatial O2 gradient: oxygenated arterial perimeter -> hypoxic venous core!
        let rel = (pos - vec2<f32>(DISH_HALF)) / DISH_RADIUS;
        let r = clamp(length(rel), 0.0, 1.0);
        po2 = clamp(dish_o2 * (0.14 + 0.96 * smoothstep(0.15, 0.88, r)), 0.04, 1.0);
    }
    if (brush_mode == 2u) {
        // Interactive hypoxic O2-sink pipette (watch RBCs deoxygenate & sickle right under your cursor!)
        let d = length(pos - brush_prs.xy);
        let br = max(brush_prs.z, 16.0);
        let drop = exp(-(d * d) / (br * br * 0.55));
        po2 *= (1.0 - 0.92 * drop);
    }
    return clamp(po2, 0.02, 1.0);
}

// Real cooperative Hill equation for human Hemoglobin O2 saturation (Hill coeff n = 2.8, P50 = 0.32)
fn hill_o2_saturation(po2: f32) -> f32 {
    let p = max(po2, 0.001);
    let pn = pow(p, 2.8);
    let p50n = pow(0.32, 2.8);
    return pn / (pn + p50n);
}

fn clamp_inside_dish(pos: vec2<f32>, vel: vec2<f32>, margin: f32, params: SimParams) -> vec4<f32> {
    let dish_c = vec2<f32>(params.world_size * 0.5);
    let max_r = params.dish_radius - margin;
    let rel = pos - dish_c;
    let d = length(rel);
    if (d > max_r && d > 1e-4) {
        let n = rel / d;
        let clamped_p = dish_c + n * max_r;
        let vn = dot(vel, n);
        var new_v = vel;
        if (vn > 0.0) {
            new_v = (vel - n * (1.15 * vn)) * 0.55;
        }
        return vec4<f32>(clamped_p, new_v);
    }
    return vec4<f32>(pos, vel);
}
