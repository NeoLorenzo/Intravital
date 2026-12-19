// Dancing Tyndall Plasma Chylomicrons (additive Darkfield scatter ONLY — never darkens Brightfield
// or writes depth into tex_front! Finite vessel clipped cleanly to [0, 760] um.)

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var<storage, read> plasma: array<Plasma3D>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) world_x: f32,
    @location(2) twinkle: f32,
}

@vertex
fn vs_main(
    @builtin(vertex_index) vidx: u32,
    @builtin(instance_index) inst: u32,
) -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.local_uv = vec2<f32>(0.0);
    out.world_x = -1.0;
    out.twinkle = 0.0;

    if (inst >= MAX_PLASMA || cam.px_per_um < 2.5 || cam.optics_mode != 3u) { return out; }
    let p = plasma[inst];
    let rel = p.pos.xy - cam.cam_um; // Finite vessel — NO wrap_x_delta!

    let half_vw = (cam.viewport * 0.5) / max(cam.px_per_um, 1e-4) + vec2<f32>(2.0);
    if (abs(rel.x) > half_vw.x || abs(rel.y) > half_vw.y) { return out; }

    let draw_r = max(p.radius * 1.9, 1.9 / max(cam.px_per_um, 0.5));
    var q = vec2<f32>(-1.0, -1.0);
    if (vidx == 1u) { q = vec2<f32>(1.0, -1.0); }
    else if (vidx == 2u || vidx == 4u) { q = vec2<f32>(1.0, 1.0); }
    else if (vidx == 5u) { q = vec2<f32>(-1.0, 1.0); }

    let local_um = q * draw_r;
    let screen_px = (rel + local_um) * cam.px_per_um;
    let ndc = vec2<f32>(screen_px.x / (cam.viewport.x * 0.5), -screen_px.y / (cam.viewport.y * 0.5));

    let z_def = abs(p.pos.z - cam.focus_z_um);
    let in_focus = exp(-pow(z_def / 5.5, 2.0));
    let shimmer = 0.65 + 0.35 * sin(cam.time * 4.5 + p.phase * 2.1 + f32(inst) * 1.37);

    // Match RBC Depth32Float NDC so background chylomicrons never shine through front RBCs!
    let depth_ndc = clamp(1.0 - (p.pos.z + 5.0) / (cam.world_depth_um + 14.0), 0.001, 0.999);
    out.clip_pos = vec4<f32>(ndc, depth_ndc, 1.0);
    out.local_uv = q;
    out.world_x = p.pos.x + local_um.x;
    out.twinkle = (0.18 + 0.82 * in_focus) * shimmer;
    return out;
}

@fragment
fn fs_darkfield(in: VsOut) -> @location(0) vec4<f32> {
    if (cam.sim_mode == 1u && (in.world_x < 0.0 || in.world_x > cam.world_size_um.x)) { discard; }
    let r2 = dot(in.local_uv, in.local_uv);
    if (r2 > 1.0) { discard; }
    // Tiny Rayleigh/Tyndall Airy pinpoint with cool silver-blue sheen (classic live-blood darkfield!)
    let core = exp(-r2 * 5.8) * in.twinkle;
    let halo = exp(-r2 * 2.1) * 0.28 * in.twinkle;
    let rgb = vec3<f32>(0.74, 0.86, 1.0) * (core * 1.15) + vec3<f32>(0.50, 0.68, 0.96) * halo;
    return vec4<f32>(rgb, 0.0);
}
