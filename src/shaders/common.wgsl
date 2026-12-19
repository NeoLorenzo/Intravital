// Shared WGSL structs & math for Primordial
// High-Performance 3D Erythrocyte Microscope Slide + True-Scale 120 mm Anatomical Human Heart

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

const RBC_RADIUS_UM: f32 = 3.91;
const RBC_THICK_UM: f32 = 2.52;
const ZOOM_PATCH_UM: f32 = 240.0;

const MAX_RBCS: u32 = 10000u;
const MAX_PLASMA: u32 = 6144u;
const MAX_FLOW_PARCELS: u32 = 24000u;

const GRID_W: u32 = 160u;
const GRID_H: u32 = 100u;
const GRID_CELLS: u32 = 16000u;
const BUCKET_CAP: u32 = 20u;

const INVALID_ID: u32 = 0xFFFFFFFFu;

struct Rbc3D {
    pos_r: vec4<f32>,    // [x, y, z, radius]
    vel_o2: vec4<f32>,   // [vx, vy, vz, o2_sat]
    axis_atp: vec4<f32>, // [nx, ny, nz, atp]
    omega_ph: vec4<f32>, // [wx, wy, wz, flicker_phase]
    deform: vec4<f32>,   // [stretch_x, stretch_y, cup_bend, squash]
    indent: vec4<f32>,   // [ix, iy, iz (local normal), depth_um]
    traits: vec4<f32>,   // [spectrin_stiff, morph_var, zeta_charge, mchc]
    state: vec4<u32>,    // [alive, rouleaux_links, contact_count, cell_seed]
}

struct Plasma3D {
    pos: vec3<f32>,
    radius: f32,
    vel: vec2<f32>,
    kind: u32,
    phase: f32,
}

struct FlowParcel {
    pos_mm: vec2<f32>,
    vel_mm_s: vec2<f32>,
    prev_mm: vec2<f32>,
    age_seed: f32,
    side_flag: f32,
}

struct SimParams {
    world_w: f32,
    world_h: f32,
    world_depth: f32,
    dt: f32,

    time: f32,
    tick: u32,
    rbc_count: u32,
    plasma_count: u32,

    sim_mode: u32,
    ambient_o2: f32,
    heart_bpm: f32,
    heart_phase: f32,

    brownian_temp: f32,
    brush_mode: u32,
    selected_rbc: u32,
    parcel_count: u32,

    brush_pos_um: vec2<f32>,
    brush_vel_um: vec2<f32>,

    zoom_flow_mm_s: vec2<f32>,
    brush_rad_um: f32,
    zoom_active: f32,
}

struct CameraUniforms {
    cam_um: vec2<f32>,
    viewport: vec2<f32>,

    heart_cam_mm: vec2<f32>,
    world_size_um: vec2<f32>,

    px_per_um: f32,
    px_per_mm: f32,
    cell_blend: f32,
    world_depth_um: f32,

    focus_z_um: f32,
    dof_strength: f32,
    time: f32,
    optics_mode: u32,

    sim_mode: u32,
    heart_phase: f32,
    heart_bpm: f32,
    selected_rbc: u32,

    brush_pos_x: f32,
    brush_pos_y: f32,
    brush_rad_um: f32,
    brush_mode: u32,

    periodic_rbcs: u32,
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
    return p - floor(p / sz) * sz;
}

fn wrap_delta(d: vec2<f32>, sz: f32) -> vec2<f32> {
    return d - round(d / sz) * sz;
}

fn world_to_bucket(p: vec2<f32>, w: f32, h: f32) -> u32 {
    let gx = clamp(i32(floor((p.x / w) * f32(GRID_W))), 0, i32(GRID_W) - 1);
    let gy = clamp(i32(floor((p.y / h) * f32(GRID_H))), 0, i32(GRID_H) - 1);
    return u32(gy) * GRID_W + u32(gx);
}

fn hill_o2_sat(po2: f32) -> f32 {
    let x = max(po2, 0.0);
    let xn = pow(x, 2.8);
    let p50n = pow(0.27, 2.8);
    return xn / (xn + p50n);
}

fn disc_basis(n: vec3<f32>) -> mat3x3<f32> {
    let ref_v = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.z) > 0.92);
    let u = normalize(cross(ref_v, n));
    let v = cross(n, u);
    return mat3x3<f32>(u, v, n);
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

fn smax(a: f32, b: f32, k: f32) -> f32 {
    return -smin(-a, -b, k);
}

fn sd_capsule(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-4), 0.0, 1.0);
    return length(pa - ba * h) - r;
}

fn sd_taper_cap(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, r0: f32, r1: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-4), 0.0, 1.0);
    return length(pa - ba * h) - mix(r0, r1, h);
}

fn sd_ellipse(p: vec2<f32>, center: vec2<f32>, ab: vec2<f32>, angle: f32) -> f32 {
    let q = p - center;
    let c = cos(angle);
    let s = sin(angle);
    let rp = vec2<f32>(q.x * c + q.y * s, -q.x * s + q.y * c);
    let k0 = length(rp / ab);
    if (k0 < 1e-4) { return -min(ab.x, ab.y); }
    let k1 = length(rp / (ab * ab));
    return k0 * (k0 - 1.0) / max(k1, 1e-4);
}
