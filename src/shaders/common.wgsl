// Shared GPU structures & biophysical math for Primordial

const MAX_RBCS: u32 = 10000u;
const MAX_PLASMA: u32 = 6144u;
const MAX_FLOW_PARCELS: u32 = 48000u;
const INVALID_ID: u32 = 0xFFFFFFFFu;

const GRID_W: u32 = 128u;
const GRID_H: u32 = 80u;
const GRID_CELLS: u32 = 10240u;
const BUCKET_CAP: u32 = 32u;

const FLUID_W: u32 = 512u;
const FLUID_H: u32 = 320u;
const FLUID_LAYER_STRIDE: u32 = 163840u; // 512 * 320

const RBC_RADIUS_UM: f32 = 3.91;
const RBC_THICK_UM: f32 = 2.50;
const HEART_W_MM: f32 = 340.0;
const HEART_H_MM: f32 = 210.0;
const PI: f32 = 3.14159265;
const TAU: f32 = 6.28318530;

struct Rbc3D {
    pos_r: vec4<f32>,
    vel_o2: vec4<f32>,
    axis_atp: vec4<f32>,
    omega_ph: vec4<f32>,
    deform: vec4<f32>,
    indent: vec4<f32>,
    traits: vec4<f32>,
    state: vec4<u32>,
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
    layer_flag: f32,
}

struct ValveState {
    open_frac: vec4<f32>,  // x=Tricuspid, y=Pulmonary, z=Mitral, w=Aortic
    open_vel: vec4<f32>,
    delta_p: vec4<f32>,
    chamber_p: vec4<f32>,  // x=LV, y=Ao, z=RV, w=PA (mmHg)
}

struct SimParams {
    world_w: f32,
    world_h: f32,
    world_depth: f32,
    dt: f32,

    ambient_o2: f32,
    brownian_temp: f32,
    heart_bpm: f32,
    heart_phase: f32,

    time: f32,
    rbc_count: u32,
    plasma_count: u32,
    parcel_count: u32,

    tick: u32,
    sim_mode: u32,
    selected_rbc: u32,
    brush_mode: u32,

    brush_pos_um: vec2<f32>,
    brush_vel_um: vec2<f32>,

    brush_rad_um: f32,
    fluid_dx_mm: f32,
    pressure_iter: u32,
    _pad0: u32,
}

struct CameraUniforms {
    cam_um: vec2<f32>,
    viewport: vec2<f32>,
    heart_cam_mm: vec2<f32>,
    world_size_um: vec2<f32>,

    px_per_um: f32,
    px_per_mm: f32,
    world_depth_um: f32,
    focus_z_um: f32,

    dof_strength: f32,
    time: f32,
    optics_mode: u32,
    sim_mode: u32,

    heart_phase: f32,
    heart_bpm: f32,
    selected_rbc: u32,
    fluid_viz_mode: u32,

    brush_pos_x: f32,
    brush_pos_y: f32,
    brush_rad_um: f32,
    brush_mode: u32,
}

struct StatsGpu {
    intact_rbcs: atomic<u32>,
    rouleaux_rbcs: atomic<u32>,
    edge_on_rbcs: atomic<u32>,
    indented_rbcs: atomic<u32>,
    sum_o2_x1000: atomic<u32>,
    max_flow_mm_s: atomic<u32>,
    sum_flow_mm_s: atomic<u32>,
    moving_parcels: atomic<u32>,
}

fn pcg_hash(n_in: u32) -> u32 {
    let state = n_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(seed: u32) -> f32 {
    return f32(pcg_hash(seed)) * (1.0 / 4294967296.0);
}

fn rand_signed(seed: u32) -> f32 {
    return rand01(seed) * 2.0 - 1.0;
}

fn hill_o2_sat(po2_norm: f32) -> f32 {
    let po2 = clamp(po2_norm, 0.0, 1.5) * 100.0;
    let p_n = pow(max(po2, 0.1), 2.7);
    let p50_n = pow(26.8, 2.7);
    return clamp(p_n / (p_n + p50_n), 0.04, 0.995);
}

fn disc_basis(axis_in: vec3<f32>) -> mat3x3<f32> {
    let n = normalize(axis_in + vec3<f32>(0.0, 0.0, 1e-6));
    let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.z) > 0.92);
    let u = normalize(cross(up, n));
    let v = cross(n, u);
    return mat3x3<f32>(u, v, n);
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = max(k - abs(a - b), 0.0) / max(k, 1e-4);
    return min(a, b) - h * h * k * 0.25;
}

fn smax(a: f32, b: f32, k: f32) -> f32 {
    return -smin(-a, -b, k);
}

fn sd_capsule(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-5), 0.0, 1.0);
    return length(pa - ba * h) - r;
}

fn sd_taper_cap(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, r0: f32, r1: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-5), 0.0, 1.0);
    return length(pa - ba * h) - mix(r0, r1, h);
}

fn sd_ellipse(p: vec2<f32>, c: vec2<f32>, rad: vec2<f32>, ang: f32) -> f32 {
    let ca = cos(ang);
    let sa = sin(ang);
    let q = p - c;
    let r = vec2<f32>(q.x * ca + q.y * sa, -q.x * sa + q.y * ca);
    let k0 = length(r / max(rad, vec2<f32>(1e-4)));
    let k1 = length(r / max(rad * rad, vec2<f32>(1e-4)));
    return k0 * (k0 - 1.0) / max(k1, 1e-4);
}

// Smooth exact quadratic Bezier distance (12 segments for silky-smooth long vascular curves & delicate curved valve cusps!)
fn sd_quad_bezier(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, c: vec2<f32>, r0: f32, r1: f32) -> f32 {
    var best_d = 1e6;
    var prev = a;
    for (var i = 1; i <= 12; i = i + 1) {
        let t = f32(i) / 12.0;
        let omt = 1.0 - t;
        let cur = omt * omt * a + 2.0 * omt * t * b + t * t * c;
        let ra = mix(r0, r1, f32(i - 1) / 12.0);
        let rb = mix(r0, r1, t);
        best_d = min(best_d, sd_taper_cap(p, prev, cur, ra, rb));
        prev = cur;
    }
    return best_d;
}

// Exact C-infinity circular arc distance (zero scalloped bumps on curved arteries & veins!)
fn sd_circ_arc(p: vec2<f32>, center: vec2<f32>, R: f32, r_tube: f32, a0: f32, a1: f32) -> f32 {
    let q = p - center;
    let ang = atan2(q.y, q.x);
    let a_min = min(a0, a1);
    let a_max = max(a0, a1);
    let a_mid = 0.5 * (a_min + a_max);
    var a_u = ang;
    if (a_u - a_mid > PI) { a_u -= TAU; }
    else if (a_u - a_mid < -PI) { a_u += TAU; }
    let a_cl = clamp(a_u, a_min, a_max);
    let closest = center + vec2<f32>(cos(a_cl), sin(a_cl)) * R;
    return length(p - closest) - r_tube;
}
