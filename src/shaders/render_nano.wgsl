// Scale 3: 1:1 True-Density Nanoscale Interior Renderer (400 x 400 x 25 nm box INSIDE any RBC!).
// Renders 12,000 real 5.5 nm 4-subunit (alpha2-beta2) Hemoglobin tetramers + 1,600 golden ATP shuttles.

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
@group(0) @binding(1) var<storage, read> nano: array<NanoMol>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) kind_f: f32,
    @location(2) o2_val: f32,
    @location(3) poly_f: f32,
    @location(4) depth_layer: f32,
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
    out.o2_val = 0.0;
    out.poly_f = 0.0;
    out.depth_layer = 0.5;

    if (cam.nano_blend < 0.005) { return out; }

    let pid = inst % NANO_TOTAL_MOLS;
    let tile_i = inst / NANO_TOTAL_MOLS;
    let tx = i32(tile_i % 3u) - 1;
    let ty = i32(tile_i / 3u) - 1;

    let m = nano[pid];
    let box_nm = cam.nano_box_nm;
    var rel_nm = wrap_delta(m.pos - cam.nano_cam_local_nm, box_nm);
    rel_nm += vec2<f32>(f32(tx) * box_nm, f32(ty) * box_nm);

    let px_per_nm = cam.px_per_um * 0.001;
    let half_vw_nm = (cam.viewport * 0.5) / max(px_per_nm, 1e-4) + vec2<f32>(6.0);
    if (abs(rel_nm.x) > half_vw_nm.x || abs(rel_nm.y) > half_vw_nm.y) {
        return out;
    }

    let is_hb = m.kind == 0u;
    let rad_nm = select(1.25, 2.85, is_hb);

    var q = vec2<f32>(-1.0, -1.0);
    if (vidx == 1u) { q = vec2<f32>(1.0, -1.0); }
    else if (vidx == 2u || vidx == 4u) { q = vec2<f32>(1.0, 1.0); }
    else if (vidx == 5u) { q = vec2<f32>(-1.0, 1.0); }

    let ca = cos(m.angle);
    let sa = sin(m.angle);
    let rq = vec2<f32>(q.x * ca - q.y * sa, q.x * sa + q.y * ca);

    let screen_px = (rel_nm + rq * rad_nm) * px_per_nm;
    let ndc = vec2<f32>(screen_px.x / (cam.viewport.x * 0.5), -screen_px.y / (cam.viewport.y * 0.5));

    let z_layer = rand01(pid * 2654435761u + 11u);
    let z_ndc = 1.0 - z_layer * 0.95;

    out.clip_pos = vec4<f32>(ndc, z_ndc, 1.0);
    out.local_uv = q;
    out.kind_f = f32(m.kind);
    out.o2_val = m.o2_bound;
    out.poly_f = f32(m.poly_flag);
    out.depth_layer = z_layer;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let p = in.local_uv;
    let is_hb = in.kind_f < 0.5;
    let depth_shade = 0.52 + 0.48 * in.depth_layer;

    if (!is_hb) {
        let r2 = dot(p, p);
        if (r2 > 0.85) { discard; }
        let dome = sqrt(max(0.0, 1.0 - r2 / 0.85));
        let col = vec3<f32>(0.98, 0.84, 0.32) * (0.60 + 0.40 * dome) * depth_shade;
        let rim = smoothstep(0.65, 0.85, r2);
        return vec4<f32>(mix(col, vec3<f32>(0.35, 0.24, 0.08), rim * 0.55), 1.0);
    }

    let c0 = vec2<f32>(-0.36, -0.32);
    let c1 = vec2<f32>( 0.36, -0.32);
    let c2 = vec2<f32>(-0.34,  0.34);
    let c3 = vec2<f32>( 0.34,  0.34);
    let lr = 0.53;

    let d0 = length(p - c0) / lr;
    let d1 = length(p - c1) / lr;
    let d2 = length(p - c2) / lr;
    let d3 = length(p - c3) / lr;

    let md = min(min(d0, d1), min(d2, d3));
    if (md > 1.0) { discard; }

    var best_c = c0;
    var is_beta = false;
    if (d1 <= d0 && d1 <= d2 && d1 <= d3) { best_c = c1; is_beta = true; }
    else if (d2 <= d0 && d2 <= d1 && d2 <= d3) { best_c = c2; is_beta = true; }
    else if (d3 <= d0 && d3 <= d1 && d3 <= d2) { best_c = c3; is_beta = false; }

    let rel_sub = (p - best_c) / lr;
    let z_sub = sqrt(max(0.0, 1.0 - dot(rel_sub, rel_sub)));
    let n_sub = normalize(vec3<f32>(rel_sub, z_sub + 0.05));
    let l_dir = normalize(vec3<f32>(-0.55, -0.55, 0.62));
    let diff = 0.48 + 0.52 * max(0.0, dot(n_sub, l_dir));

    let o2 = clamp(in.o2_val, 0.0, 1.0);
    let alpha_col = mix(vec3<f32>(0.48, 0.11, 0.24), vec3<f32>(0.88, 0.18, 0.15), o2);
    let beta_col = mix(vec3<f32>(0.36, 0.08, 0.21), vec3<f32>(0.73, 0.13, 0.14), o2);
    var col = select(alpha_col, beta_col, is_beta);

    if (in.poly_f > 0.5) {
        col = mix(col, vec3<f32>(0.62, 0.14, 0.42), 0.55);
    }

    let heme_r = length(rel_sub - vec2<f32>(0.10, -0.08));
    let heme_glow = exp(-heme_r * heme_r * 16.0) * 0.22;
    col += vec3<f32>(0.95, 0.52, 0.22) * heme_glow * o2;

    let outline = smoothstep(0.74, 0.99, md);
    let final_rgb = mix(col * diff, col * 0.18, outline * 0.78) * depth_shade;
    return vec4<f32>(final_rgb, 1.0);
}
