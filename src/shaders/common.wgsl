// Shared GPU structures & biophysical math for Primordial
// - Mode 0: Hyper-Realistic Still Microscope Slide (10,000 3D RBCs, True Wet-Mount Optics)
// - Mode 1: Straight 21:1 Side-Cut Vessel / Capillary (760 x 36 um, 3,200 3D RBCs, Plaques, Vasodilation/Vasoconstriction)

const MAX_RBCS: u32 = 10000u;
const MAX_PLASMA: u32 = 2048u;
const PLAQUE_BINS: u32 = 128u;
const INVALID_ID: u32 = 0xFFFFFFFFu;

const GRID_W: u32 = 128u;
const GRID_H: u32 = 80u;
const GRID_CELLS: u32 = 10240u;
const BUCKET_CAP: u32 = 32u;

const RBC_RADIUS_UM: f32 = 3.91;
const RBC_THICK_UM: f32 = 2.50;
const VESSEL_LEN_UM: f32 = 760.0;
const VESSEL_CENTER_Y_UM: f32 = 120.0;
const VESSEL_BASE_R_UM: f32 = 18.0;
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

struct SimParams {
    world_w: f32,
    world_h: f32,
    world_depth: f32,
    dt: f32,

    ambient_o2: f32,
    brownian_temp: f32,
    time: f32,
    brush_rad_um: f32,

    rbc_count: u32,
    plasma_count: u32,
    tick: u32,
    selected_rbc: u32,

    brush_pos_um: vec2<f32>,
    brush_vel_um: vec2<f32>,

    sim_mode: u32,
    brush_mode: u32,
    heart_bpm: f32,
    heart_phase: f32,

    vessel_tone: f32,
    drive_pressure: f32,
    flow_q_scale: f32,
    min_lumen_um: f32,
}

struct CameraUniforms {
    cam_um: vec2<f32>,
    viewport: vec2<f32>,
    world_size_um: vec2<f32>,
    px_per_um: f32,
    world_depth_um: f32,

    focus_z_um: f32,
    dof_strength: f32,
    time: f32,
    optics_mode: u32, // 0=Brightfield, 1=Nomarski DIC, 2=Phase Contrast, 3=Darkfield

    sim_mode: u32,
    selected_rbc: u32,
    brush_pos_x: f32,
    brush_pos_y: f32,

    brush_rad_um: f32,
    brush_mode: u32,
    vessel_tone: f32,
    heart_phase: f32,
}

struct StatsGpu {
    intact_rbcs: atomic<u32>,
    rouleaux_rbcs: atomic<u32>,
    edge_on_rbcs: atomic<u32>,
    indented_rbcs: atomic<u32>,
    sum_o2_x1000: atomic<u32>,
    max_speed_um_s: atomic<u32>,
    sum_speed_um_s: atomic<u32>,
    parachutes: atomic<u32>,
}

fn pcg_hash(n_in: u32) -> u32 {
    let state = n_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(seed: u32) -> f32 {
    return f32(pcg_hash(seed)) * (1.0 / 4294967296.0);
}

fn hill_o2_sat(po2_norm: f32) -> f32 {
    let po2 = clamp(po2_norm, 0.0, 1.5) * 100.0;
    let p_n = pow(max(po2, 0.1), 2.7);
    let p50_n = pow(26.8, 2.7);
    return clamp(p_n / (p_n + p50_n), 0.04, 0.995);
}

// Physiological Windkessel arteriolar/capillary pulse wave (rhythmic systolic surge + continuous forward diastolic runoff!)
fn vessel_pulse_wave(phase_in: f32) -> f32 {
    let p = fract(phase_in);
    let sys = select(0.0, sin(pow((p - 0.10) / 0.30, 0.72) * PI), p >= 0.10 && p <= 0.40);
    let dicrotic = exp(-pow((p - 0.46) / 0.06, 2.0)) * 0.14;
    let diast = 0.56 + 0.18 * exp(-fract(p - 0.36) * 2.4);
    return diast + 0.66 * sys + dicrotic;
}

fn wrap_x_delta(dx: f32, len: f32) -> f32 {
    var d = dx;
    if (d > len * 0.5) { d -= len; }
    else if (d < -len * 0.5) { d += len; }
    return d;
}
