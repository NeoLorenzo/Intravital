// Subtle Natural Plasma Chylomicrons (fs_absorb ONLY — NEVER writes to tex_front depth buffer!)
// Completely eliminates single-frame depth/defocus hole flickering over RBCs!

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var<storage, read> plasma: array<Plasma3D>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
}

@vertex
fn vs_main(
    @builtin(vertex_index) vidx: u32,
    @builtin(instance_index) inst: u32,
) -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.local_uv = vec2<f32>(0.0);

    if (inst >= MAX_PLASMA || cam.px_per_um < 3.0) { return out; }
    let p = plasma[inst];
    var rel = p.pos.xy - cam.cam_um;
    if (cam.sim_mode == 1u) {
        rel.x = wrap_x_delta(rel.x, cam.world_size_um.x);
    }

    let half_vw = (cam.viewport * 0.5) / max(cam.px_per_um, 1e-4) + vec2<f32>(2.0);
    if (abs(rel.x) > half_vw.x || abs(rel.y) > half_vw.y) { return out; }

    let draw_r = max(p.radius, 0.55 / max(cam.px_per_um, 0.5));
    var q = vec2<f32>(-1.0, -1.0);
    if (vidx == 1u) { q = vec2<f32>(1.0, -1.0); }
    else if (vidx == 2u || vidx == 4u) { q = vec2<f32>(1.0, 1.0); }
    else if (vidx == 5u) { q = vec2<f32>(-1.0, 1.0); }

    let screen_px = (rel + q * draw_r) * cam.px_per_um;
    let ndc = vec2<f32>(screen_px.x / (cam.viewport.x * 0.5), -screen_px.y / (cam.viewport.y * 0.5));

    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.local_uv = q;
    return out;
}

@fragment
fn fs_absorb(in: VsOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.local_uv, in.local_uv);
    if (r2 > 1.0) { discard; }
    let core = exp(-r2 * 4.2);
    // Store chylomicron scatter in .b only (never corrupts oxy/deoxy hemoglobin path lengths in .rg!)
    return vec4<f32>(0.0, 0.0, core * 0.045, 0.0);
}
