// Scale 3: 1:1 True-Density Nanoscale RBC Interior Renderer (400 x 400 x 25 nm box)!
// Renders 12,000 REAL 5.5 nm Hemoglobin alpha2-beta2 Tetramers (exact 330 mg/mL = 270M/RBC density!)
// with authentic 4-subunit globular tetramer morphology + 1,600 1.2 nm ATP/2,3-BPG molecules!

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
@group(0) @binding(1) var<storage, read> nano: array<NanoMol>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) kind_f: f32,
    @location(2) o2_val: f32,
    @location(3) poly_f: f32,
    @location(4) depth_layer: f32, // pseudo-z within the 25nm optical slab for realistic 3D crowding depth!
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

    // Tile 3x3 periodic copies of the 400x400 nm box so you can pan seamlessly anywhere inside an RBC!
    let pid = inst % NANO_TOTAL_MOLS;
    let tile_i = inst / NANO_TOTAL_MOLS; // 0..8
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
    let rad_nm = select(1.25, 2.85, is_hb); // Real 5.7 nm outer tetramer span, 2.5 nm ATP/hydrated complex

    var q = vec2<f32>(-1.0, -1.0);
    if (vidx == 1u) { q = vec2<f32>(1.0, -1.0); }
    else if (vidx == 2u || vidx == 4u) { q = vec2<f32>(1.0, 1.0); }
    else if (vidx == 5u) { q = vec2<f32>(-1.0, 1.0); }

    let ca = cos(m.angle);
    let sa = sin(m.angle);
    let rq = vec2<f32>(q.x * ca - q.y * sa, q.x * sa + q.y * ca);

    let screen_px = (rel_nm + rq * rad_nm) * px_per_nm;
    let ndc = vec2<f32>(screen_px.x / (cam.viewport.x * 0.5), -screen_px.y / (cam.viewport.y * 0.5));

    // Deterministic slab depth within the 25nm optical slice (0=back, 1=front -> realistic Goodsell depth layering!)
    let z_layer = rand01(pid * 2654435761u + 11u);
    let z_ndc = 1.0 - z_layer * 0.95; // front molecules win hardware depth test cleanly!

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
    let uv = in.local_uv;
    let is_hb = in.kind_f < 0.5;
    let depth_shade = 0.42 + 0.58 * in.depth_layer;

    if (is_hb) {
        // Real 4-subunit Hemoglobin alpha2-beta2 globular tetramer geometry (2 alpha + 2 beta lobes!)
        let d_a1 = length(uv - vec2<f32>(-0.34, -0.32));
        let d_a2 = length(uv - vec2<f32>( 0.34,  0.32));
        let d_b1 = length(uv - vec2<f32>( 0.34, -0.30));
        let d_b2 = length(uv - vec2<f32>(-0.34,  0.30));

        let r_sub = 0.56;
        let min_a = min(d_a1, d_a2);
        let min_b = min(d_b1, d_b2);
        let min_d = min(min_a, min_b);
        if (min_d > r_sub) { discard; }

        let u = min_d / r_sub;
        let dome = sqrt(max(0.0, 1.0 - u * u));
        // Subtle crevice ambient occlusion where the 4 globin chains meet in the central 2,3-BPG pocket
        let crevice = smoothstep(0.10, 0.42, length(uv));
        let is_alpha = min_a < min_b;

        // Arterial oxy-Hb (rich scarlet-ruby) vs venous deoxy-Hb (deep burgundy-violet), subtle alpha vs beta chain distinction!
        let oxy_a = vec3<f32>(0.88, 0.22, 0.19);
        let oxy_b = vec3<f32>(0.76, 0.15, 0.16);
        let deoxy_a = vec3<f32>(0.50, 0.12, 0.30);
        let deoxy_b = vec3<f32>(0.38, 0.08, 0.24);
        var base_c = mix(
            select(deoxy_b, deoxy_a, is_alpha),
            select(oxy_b, oxy_a, is_alpha),
            clamp(in.o2_val, 0.0, 1.0)
        );
        // Polymerized deoxy-HbS fibers highlight subtly in crystalline rose-violet so fiber strands stand out!
        if (in.poly_f > 0.5) {
            base_c = mix(base_c, vec3<f32>(0.74, 0.22, 0.46), 0.38);
        }

        // Clean Goodsell-inspired 3D molecular shading (soft top-left diffuse + dark protein outline)
        let light_v = normalize(vec2<f32>(-0.6, -0.6));
        let sub_c = select(
            select(vec2<f32>(-0.34, 0.30), vec2<f32>(0.34, -0.30), d_b1 < d_b2),
            select(vec2<f32>(0.34, 0.32), vec2<f32>(-0.34, -0.32), d_a1 < d_a2),
            is_alpha
        );
        let n_xy = (uv - sub_c) / max(r_sub, 0.01);
        let diff = 0.58 + 0.42 * max(0.0, dot(n_xy, light_v) * 0.7 + dome * 0.7);
        let outline = smoothstep(0.98, 0.78, u);
        let col = base_c * diff * (0.72 + 0.28 * crevice) * (0.45 + 0.55 * outline) * depth_shade;
        return vec4<f32>(col, 1.0);
    } else {
        // Real 1.2 nm Glycolytic ATP / 2,3-BPG molecule (golden-amber triphosphate glint!)
        let r2 = dot(uv, uv);
        if (r2 > 1.0) { discard; }
        let dome = sqrt(max(0.0, 1.0 - r2));
        let col = vec3<f32>(0.96, 0.84, 0.42) * (0.55 + 0.45 * dome) * depth_shade;
        return vec4<f32>(col, 1.0);
    }
}
