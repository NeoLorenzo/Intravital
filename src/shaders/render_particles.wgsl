// Scale 2B: Plasma Platelets (~1.8 um) & Brownian Chylomicrons inside the blood drop plasma.

struct CameraUniforms {
    dish_cam_um: vec2<f32>,
    viewport: vec2<f32>,
    cell_cam_local_um: vec2<f32>,
    nano_cam_local_nm: vec2<f32>,
    px_per_um: f32,
    dish_radius_um: f32,
    drop_radius_um: f32,
    plasma_rim_um: f32,
    cell_blend: f32,
    nano_blend: f32,
    time: f32,
    view_mode: u32,
    dish_oxygen: f32,
    hemolysis_frac: f32,
    tonicity: f32,
    selected_cell: u32,
    patch_um: f32,
    nano_box_nm: f32,
    sickle_frac: f32,
    brush_active: f32,
}

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var<storage, read> plasma: array<PlasmaPart>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) kind_f: f32,
    @location(2) phase: f32,
}

fn drop_edge_radius(dir: vec2<f32>, base_r: f32) -> f32 {
    let a = atan2(dir.y, dir.x);
    return base_r * (1.0 + 0.018 * sin(a * 3.0 + 0.7) + 0.011 * cos(a * 5.0 - 1.2) + 0.006 * sin(a * 9.0 + 2.1));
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

    if (cam.cell_blend < 0.02 || cam.px_per_um < 2.2) { return out; }

    let pid = inst % MAX_PLASMA;
    let tile_i = inst / MAX_PLASMA;
    let tx = i32(tile_i % 3u) - 1;
    let ty = i32(tile_i / 3u) - 1;
    let p = plasma[pid];
    let sz = cam.patch_um;
    var rel = wrap_delta(p.pos - cam.cell_cam_local_um, sz);
    rel += vec2<f32>(f32(tx) * sz, f32(ty) * sz);
    let world_p = cam.dish_cam_um + rel;
    let rim_r = drop_edge_radius(normalize(world_p + vec2<f32>(1e-4, 0.0)), cam.plasma_rim_um);
    if (length(world_p) > rim_r) { return out; }

    let half_vw = (cam.viewport * 0.5) / max(cam.px_per_um, 1e-4) + vec2<f32>(3.0);
    if (abs(rel.x) > half_vw.x || abs(rel.y) > half_vw.y) { return out; }

    let min_um = 0.9 / max(cam.px_per_um, 0.5);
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
    @location(0) geom: vec4<f32>,
    @location(1) color: vec4<f32>,
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let r2 = dot(in.local_uv, in.local_uv);
    if (r2 > 1.0) { discard; }
    let r = sqrt(r2);
    let is_plt = in.kind_f > 0.5;

    var col = vec3<f32>(0.76, 0.78, 0.80);
    var w = 0.0;
    var h = 0.0;
    var rim = 0.0;

    if (is_plt) {
        let ang = atan2(in.local_uv.y, in.local_uv.x);
        let lim = 0.84 + 0.10 * sin(ang * 2.0 + in.phase) + 0.04 * cos(ang * 5.0 - in.phase);
        if (r > lim) { discard; }
        let u = r / lim;
        let dome = sqrt(max(0.0, 1.0 - u * u));
        col = mix(vec3<f32>(0.68, 0.66, 0.76), vec3<f32>(0.84, 0.83, 0.90), dome * 0.55);
        h = dome * 0.24;
        rim = smoothstep(0.55, 0.92, u) * 0.38;
        w = dome * 0.46;
    } else {
        let core = exp(-r2 * 3.5);
        col = vec3<f32>(0.74, 0.76, 0.78);
        h = core * 0.12;
        rim = core * 0.25;
        w = core * 0.24;
    }

    var out: FsOut;
    out.geom = vec4<f32>(h, rim, 0.0, 0.0);
    out.color = vec4<f32>(col * w, w);
    return out;
}
