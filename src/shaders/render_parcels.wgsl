// 48,000 Passive Blood Flow Streamline Tracers Advected by the REAL 2D Navier-Stokes Velocity Field!

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var<storage, read> parcels: array<FlowParcel>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) speed_norm: f32,
    @location(2) seed_val: f32,
    @location(3) is_back: f32,
}

@vertex
fn vs_main(
    @builtin(vertex_index) vidx: u32,
    @builtin(instance_index) inst: u32,
) -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.local_uv = vec2<f32>(0.0);
    out.speed_norm = 0.0;
    out.seed_val = 0.5;
    out.is_back = 0.0;

    if (cam.sim_mode != 1u || inst >= MAX_FLOW_PARCELS) { return out; }

    let pr = parcels[inst];
    let rel_mm = pr.pos_mm - cam.heart_cam_mm;
    let half_vw_mm = (cam.viewport * 0.5) / max(cam.px_per_mm, 1e-3) + vec2<f32>(8.0);
    if (abs(rel_mm.x) > half_vw_mm.x || abs(rel_mm.y) > half_vw_mm.y) { return out; }

    let vel = pr.vel_mm_s;
    let spd = length(vel);
    let dir = select(vec2<f32>(1.0, 0.0), vel / spd, spd > 1.0);
    let perp = vec2<f32>(-dir.y, dir.x);

    let base_w_mm = max(0.26, 0.92 / max(cam.px_per_mm, 1.0));
    let len_mm = base_w_mm * (1.25 + clamp(spd / 130.0, 0.0, 5.2));

    var q = vec2<f32>(-1.0, -1.0);
    if (vidx == 1u) { q = vec2<f32>(1.0, -1.0); }
    else if (vidx == 2u || vidx == 4u) { q = vec2<f32>(1.0, 1.0); }
    else if (vidx == 5u) { q = vec2<f32>(-1.0, 1.0); }

    let off_mm = dir * (q.x * len_mm) + perp * (q.y * base_w_mm);
    let screen_px = (rel_mm + off_mm) * cam.px_per_mm;
    let ndc = vec2<f32>(screen_px.x / (cam.viewport.x * 0.5), -screen_px.y / (cam.viewport.y * 0.5));

    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.local_uv = q;
    out.speed_norm = clamp(spd / 620.0, 0.0, 1.0);
    out.seed_val = pr.age_seed;
    out.is_back = select(0.0, 1.0, pr.layer_flag > 0.5);
    return out;
}

// r = Layer 1 (Back Pulmonary Overpass) density, g = Layer 0 (Main Circuit) density, b = high-speed systolic jet highlight
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.local_uv, in.local_uv);
    if (r2 > 1.0) { discard; }

    let prof = (1.0 - r2) * (1.0 - r2);
    let bright = prof * (0.09 + 0.07 * in.seed_val + 0.16 * in.speed_norm);
    let hi = prof * pow(in.speed_norm, 1.45) * 0.22;

    if (in.is_back > 0.5) {
        return vec4<f32>(bright, 0.0, 0.0, prof * 0.10);
    } else {
        return vec4<f32>(0.0, bright, hi, prof * 0.10);
    }
}
