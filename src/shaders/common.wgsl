// Shared WGSL structs & biophysical helpers for Primordial 3D Wet-Mount Microscope Slide
// 10,000 unique 3D-oriented deformable human RBCs + 8,192 platelets + 2-way plasma + 1:1 5.5nm Hb interior!

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

const SLIDE_W_UM: f32 = 800.0;
const SLIDE_H_UM: f32 = 500.0;
const SLIDE_DEPTH_UM: f32 = 16.0;

const RBC_RADIUS_UM: f32 = 3.91;
const RBC_THICK_UM: f32 = 2.52;

const MAX_RBCS: u32 = 10000u;
const MAX_PLASMA: u32 = 8192u;

const GRID_W: u32 = 160u;
const GRID_H: u32 = 100u;
const GRID_CELLS: u32 = 16000u;
const BUCKET_CAP: u32 = 20u;

const FLUID_W: u32 = 160u;
const FLUID_H: u32 = 100u;

const NANO_BOX_NM: f32 = 400.0;
const NANO_HB_COUNT: u32 = 12000u;
const NANO_TOTAL_MOLS: u32 = 13600u;
const NGRID_DIM: u32 = 128u;
const NGRID_CELLS: u32 = 16384u;
const NBUCKET_CAP: u32 = 16u;

const INVALID_ID: u32 = 0xFFFFFFFFu;

struct Rbc3D {
    pos_r: vec4<f32>,    // [x, y, z, radius]
    vel_int: vec4<f32>,  // [vx, vy, vz, integrity]
    axis_sw: vec4<f32>,  // [nx, ny, nz, swell]
    omega_ph: vec4<f32>, // [wx, wy, wz, flicker_phase]
    deform: vec4<f32>,   // [stretch_x, stretch_y, cup_bend, squash]
    physio: vec4<f32>,   // [o2_sat, atp, hbs_poly, crenation]
    traits: vec4<f32>,   // [spectrin_stiff, hbs_gene, zeta_charge, mchc]
    state: vec4<u32>,    // [alive, rouleaux_links, contact_count, ghost_alpha_x1000]
}

struct Plasma3D {
    pos: vec3<f32>,
    radius: f32,
    vel: vec2<f32>,
    kind: u32,
    phase: f32,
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
    slide_w: f32,
    slide_h: f32,
    slide_depth: f32,
    dt: f32,

    time: f32,
    tick: u32,
    rbc_count: u32,
    plasma_count: u32,

    nano_count: u32,
    flow_mode: u32,
    flow_speed: f32,
    tonicity: f32,

    slide_oxygen: f32,
    sickle_mutation: f32,
    spectrin_scale: f32,
    fibrinogen: f32,

    brownian_temp: f32,
    atp_supply: f32,
    brush_mode: u32,
    selected_rbc: u32,

    brush_pos_um: vec2<f32>,
    brush_vel_um: vec2<f32>,

    brush_rad_um: f32,
    nano_o2: f32,
    nano_sickle: f32,
    nano_box_nm: f32,

    edge_evap: f32,
    _p0: f32,
    _p1: f32,
    _p2: f32,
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
    return p - floor(p / sz) * sz;
}

fn wrap_delta(d: vec2<f32>, sz: f32) -> vec2<f32> {
    return d - round(d / sz) * sz;
}

fn pos_to_bucket(p: vec2<f32>, sz: f32, dim: u32) -> u32 {
    let wp = wrap_patch(p, sz);
    let gx = min(u32(floor((wp.x / sz) * f32(dim))), dim - 1u);
    let gy = min(u32(floor((wp.y / sz) * f32(dim))), dim - 1u);
    return gy * dim + gx;
}

fn slide_to_bucket(p: vec2<f32>, w: f32, h: f32) -> u32 {
    let gx = clamp(i32(floor((p.x / w) * f32(GRID_W))), 0, i32(GRID_W) - 1);
    let gy = clamp(i32(floor((p.y / h) * f32(GRID_H))), 0, i32(GRID_H) - 1);
    return u32(gy) * GRID_W + u32(gx);
}

// Cooperative Hill equation for Human Hemoglobin A (n = 2.8, P50 = 0.27 normalized O2)
fn hill_o2_sat(po2: f32) -> f32 {
    let x = max(po2, 0.0);
    let xn = pow(x, 2.8);
    let p50n = pow(0.27, 2.8);
    return xn / (xn + p50n);
}

// Build an orthonormal 3D frame (u, v, n) around unit disc normal n
fn disc_basis(n: vec3<f32>) -> mat3x3<f32> {
    let ref_v = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.z) > 0.92);
    let u = normalize(cross(ref_v, n));
    let v = cross(n, u);
    return mat3x3<f32>(u, v, n);
}
