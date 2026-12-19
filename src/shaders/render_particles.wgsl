// Live 3D Platelets (~1.6 um) & Shimmering Brownian Chylomicrons (~0.25 um)
// Two entry points matching the 2-pass optical pipeline (fs_absorb + depth-tested fs_front)!

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var<storage, read> plasma: array<Plasma3D>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) kind_f: f32,
    @location(2) phase: f32,
    @location(3) world_z: f32,
}

@vertex
fn vs_main(
    @builtin(vertex_index) vidx: u32,
    @builtin(instance_index) inst: u32,
) -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.local_uv = vec2<f32>(0.0);
    out.kind_f = 0.0;
    out.phase = 0.0;
    out.world_z = 8.0;

    if (inst >= MAX_PLASMA) { return out; }
    let p = plasma[inst];
    let rel = p.pos.xy - cam.cam_um;

    let half_vw = (cam.viewport * 0.5) / max(cam.px_per_um, 1e-4) + vec2<f32>(3.0);
    if (abs(rel.x) > half_vw.x || abs(rel.y) > half_vw.y) { return out; }
    if (p.kind == 0u && cam.px_per_um < 2.2) { return out; }

    let min_um = 0.72 / max(cam.px_per_um, 0.5);
    let draw_r = max(p.radius, min_um);

    var q = vec2<f32>(-1.0, -1.0);
    if (vidx == 1u) { q = vec2<f32>(1.0, -1.0); }
    else if (vidx == 2u || vidx == 4u) { q = vec2<f32>(1.0, 1.0); }
    else if (vidx == 5u) { q = vec2<f32>(-1.0, 1.0); }

    let screen_px = (rel + q * draw_r) * cam.px_per_um;
    let ndc = vec2<f32>(screen_px.x / (cam.viewport.x * 0.5), -screen_px.y / (cam.viewport.y * 0.5));

    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.local_uv = q;
    out.kind_f = f32(p.kind);
    out.phase = p.phase;
    out.world_z = p.pos.z;
    return out;
}

@fragment
fn fs_absorb(in: VsOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.local_uv, in.local_uv);
    if (r2 > 1.0) { discard; }
    let is_plt = in.kind_f > 0.5;
    if (is_plt) {
        let ang = atan2(in.local_uv.y, in.local_uv.x);
        let lim = 0.84 + 0.10 * sin(ang * 2.0 + in.phase) + 0.05 * cos(ang * 5.0 - in.phase);
        let r = sqrt(r2);
        if (r > lim) { discard; }
        let dome = sqrt(max(0.0, 1.0 - (r / lim) * (r / lim)));
        return vec4<f32>(vec3<f32>(0.11, 0.13, 0.08) * dome, dome * 0.14);
    } else {
        let core = exp(-r2 * 3.8);
        return vec4<f32>(vec3<f32>(0.03, 0.035, 0.04) * core, core * 0.05);
    }
}

struct FrontOut {
    @location(0) front: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@fragment
fn fs_front(in: VsOut) -> FrontOut {
    let r2 = dot(in.local_uv, in.local_uv);
    if (r2 > 1.0) { discard; }
    let is_plt = in.kind_f > 0.5;
    let signed_defocus = clamp((in.world_z - cam.focus_z_um) / 6.5, -1.5, 1.5);
    let sharp = exp(-signed_defocus * signed_defocus * 0.75 * cam.dof_strength);
    let depth_ndc = clamp(1.0 - (in.world_z + 4.0) / (cam.world_depth_um + 10.0), 0.001, 0.999);

    var dic = 0.0;
    var rim = 0.0;
    var df = 0.0;
    if (is_plt) {
        let ang = atan2(in.local_uv.y, in.local_uv.x);
        let lim = 0.84 + 0.10 * sin(ang * 2.0 + in.phase) + 0.05 * cos(ang * 5.0 - in.phase);
        let r = sqrt(r2);
        if (r > lim) { discard; }
        let u = r / lim;
        let dome = sqrt(max(0.0, 1.0 - u * u));
        dic = dot(in.local_uv, vec2<f32>(-0.7, -0.7)) * 0.28 * sharp;
        rim = smoothstep(0.55, 0.95, u) * 0.36 * sharp;
        df = (dome * 0.52 + rim * 0.42) * (0.6 + 0.4 * sharp);
    } else {
        let core = exp(-r2 * 3.8);
        rim = core * 0.14 * sharp;
        df = core * 0.32;
    }

    var out: FrontOut;
    out.front = vec4<f32>(dic, rim, signed_defocus, df);
    out.depth = depth_ndc;
    return out;
}
