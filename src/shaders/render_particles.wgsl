// Live 3D Plasma Platelets (~1.6 um) & Shimmering Brownian Chylomicrons (~0.25 um) on the 800x500 um Slide!

struct CameraUniforms {
    slide_cam_um: vec2<f32>,
    viewport: vec2<f32>,
    nano_cam_local_nm: vec2<f32>,
    slide_size_um: vec2<f32>,

    px_per_um: f32,
    nano_blend: f32,
    time: f32,
    optics_mode: u32,

    slide_oxygen: f32,
    hemolysis_frac: f32,
    tonicity: f32,
    selected_rbc: u32,

    nano_box_nm: f32,
    brush_pos_x: f32,
    brush_pos_y: f32,
    brush_rad_um: f32,

    brush_mode: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var<storage, read> plasma: array<Plasma3D>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) kind_f: f32,
    @location(2) phase: f32,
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

    if (inst >= MAX_PLASMA) { return out; }
    let p = plasma[inst];
    let rel = p.pos.xy - cam.slide_cam_um;

    let half_vw = (cam.viewport * 0.5) / max(cam.px_per_um, 1e-4) + vec2<f32>(3.0);
    if (abs(rel.x) > half_vw.x || abs(rel.y) > half_vw.y) { return out; }

    // Skip sub-pixel chylomicrons when zoomed way out to the full slide
    if (p.kind == 0u && cam.px_per_um < 2.2) { return out; }

    let min_um = 0.75 / max(cam.px_per_um, 0.5);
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
    return out;
}

struct FsOut {
    @location(0) absorb: vec4<f32>,
    @location(1) optics: vec4<f32>,
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let r2 = dot(in.local_uv, in.local_uv);
    if (r2 > 1.0) { discard; }
    let r = sqrt(r2);
    let is_plt = in.kind_f > 0.5;

    var abs_v = vec3<f32>(0.0);
    var dic = 0.0;
    var rim = 0.0;
    var df = 0.0;

    if (is_plt) {
        let ang = atan2(in.local_uv.y, in.local_uv.x);
        let lim = 0.84 + 0.11 * sin(ang * 2.0 + in.phase) + 0.05 * cos(ang * 5.0 - in.phase);
        if (r > lim) { discard; }
        let u = r / lim;
        let dome = sqrt(max(0.0, 1.0 - u * u));
        // Subtle lavender-amber translucent platelet body + crisp phase/darkfield scatter
        abs_v = vec3<f32>(0.14, 0.16, 0.10) * dome;
        dic = dot(in.local_uv, vec2<f32>(-0.7, -0.7)) * 0.35;
        rim = smoothstep(0.55, 0.95, u) * 0.42;
        df = dome * 0.58 + rim * 0.45;
    } else {
        let core = exp(-r2 * 3.8);
        abs_v = vec3<f32>(0.04, 0.045, 0.05) * core;
        rim = core * 0.16;
        df = core * 0.34;
    }

    var out: FsOut;
    out.absorb = vec4<f32>(abs_v, 0.0);
    out.optics = vec4<f32>(dic, rim, df, 0.0);
    return out;
}
