const MAX_CELLS: u32 = 1024u;
const MAX_VERTS: u32 = 24u;
const TOTAL_VERTS: u32 = 24576u;
const MAX_PLASMA: u32 = 4096u;
const INVALID_ID: u32 = 0xFFFFFFFFu;

const CELL_PATCH_UM: f32 = 240.0;
const RBC_RADIUS_UM: f32 = 3.91;
const REST_EDGE_UM: f32 = 1.024;

const VGRID_DIM: u32 = 128u;
const VGRID_CELLS: u32 = 16384u;
const VBUCKET_CAP: u32 = 16u;

const FLUID_RES: u32 = 128u;

const NANO_BOX_NM: f32 = 400.0;
const NANO_HB_COUNT: u32 = 12000u;
const NANO_ATP_COUNT: u32 = 1600u;
const NANO_TOTAL_MOLS: u32 = 13600u;
const NGRID_DIM: u32 = 128u;
const NGRID_CELLS: u32 = 16384u;
const NBUCKET_CAP: u32 = 16u;

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

struct MembraneVert {
    pos: vec2<f32>,
    vel: vec2<f32>,

    normal: vec2<f32>,
    rest_len: f32,
    flicker_phase: f32,

    adhesion_partner: u32,
    cell_id: u32,
    local_idx: u32,
    _pad: u32,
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
    _pad0: u32,

    geom: vec4<f32>,
}

struct PlasmaPart {
    pos: vec2<f32>,
    vel: vec2<f32>,
    radius: f32,
    kind: u32,
    phase: f32,
    alpha: f32,
}

struct NanoMol {
    pos: vec2<f32>,
    vel: vec2<f32>,
    kind: u32,
    poly_flag: u32,
    o2_bound: f32,
    angle: f32,
}

struct SimParams {
    patch_um: f32,
    dt: f32,
    time: f32,
    tick: u32,

    rbc_count: u32,
    plasma_count: u32,
    nano_count: u32,
    fluid_res: u32,

    patch_origin_um: vec2<f32>,
    drop_radius_um: f32,
    plasma_rim_um: f32,

    current_enabled: u32,
    current_speed: f32,
    tonicity: f32,
    dish_oxygen: f32,

    sickle_mutation: f32,
    spectrin_scale: f32,
    fibrinogen: f32,
    brownian_temp: f32,

    atp_supply: f32,
    edge_evap: f32,
    brush_mode: u32,
    selected_cell: u32,

    brush_local_um: vec2<f32>,
    brush_rad_um: f32,
    brush_str: f32,

    nano_o2: f32,
    nano_sickle: f32,
    nano_box_nm: f32,
    _pad0: f32,
}

struct StatsGpu {
    intact_rbcs: u32,
    hemolyzed_rbcs: u32,
    rouleaux_rbcs: u32,
    sickled_rbcs: u32,

    sum_o2_x1000: u32,
    sum_stretch_x1000: u32,
    nano_poly_hb: u32,
    nano_sum_o2_x1000: u32,

    crenated_rbcs: u32,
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

fn wrap_patch(p: vec2<f32>, sz: f32) -> vec2<f32> {
    return ((p % vec2<f32>(sz)) + vec2<f32>(sz)) % vec2<f32>(sz);
}

fn wrap_delta(d: vec2<f32>, sz: f32) -> vec2<f32> {
    var o = d;
    if (o.x > sz * 0.5) { o.x -= sz; }
    else if (o.x < -sz * 0.5) { o.x += sz; }
    if (o.y > sz * 0.5) { o.y -= sz; }
    else if (o.y < -sz * 0.5) { o.y += sz; }
    return o;
}

fn pos_to_bucket(pos: vec2<f32>, domain_sz: f32, grid_dim: u32) -> u32 {
    let wp = wrap_patch(pos, domain_sz);
    let gx = clamp(i32(floor((wp.x / domain_sz) * f32(grid_dim))), 0, i32(grid_dim) - 1);
    let gy = clamp(i32(floor((wp.y / domain_sz) * f32(grid_dim))), 0, i32(grid_dim) - 1);
    return u32(gy) * grid_dim + u32(gx);
}

// Cooperative Hill equation for human Hemoglobin O2 binding (n = 2.8, P50 = 0.32)
fn hill_o2_sat(po2: f32) -> f32 {
    let p = max(po2, 0.001);
    let pn = pow(p, 2.8);
    let p50n = pow(0.32, 2.8);
    return pn / (pn + p50n);
}
