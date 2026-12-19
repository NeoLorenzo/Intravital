// Scale 2A: True-Scale 7.82 um Deformable PBD Red Blood Cells (Chaikin C1-Smoothed).
// ZERO fake 100-dot marbles! Smooth, dense 330 mg/mL translucent hemoglobin gel interior with
// authentic Evans-Fung biconcave central pallor, Hill-curve oxy/deoxy color & drop-edge meniscus clipping!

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
@group(0) @binding(1) var<storage, read> cells: array<RbcCell>;
@group(0) @binding(2) var<storage, read> verts: array<MembraneVert>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) rel_um: vec2<f32>,    // position relative to cell centroid (um)
    @location(1) world_um: vec2<f32>,  // real dish coords (um from dish center)
    @location(2) @interpolate(flat) cell_id: u32,
}

// Organic capillary blood-drop edge radius (matches render_composite.wgsl identically!)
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
    out.rel_um = vec2<f32>(0.0);
    out.world_um = vec2<f32>(0.0);
    out.cell_id = INVALID_ID;

    if (cam.cell_blend < 0.005) { return out; }

    // Tile 3x3 copies around the camera for seamless infinite panning across the 10mm blood drop!
    let cid = inst % MAX_CELLS;
    let tile_i = inst / MAX_CELLS; // 0..8
    let tx = i32(tile_i % 3u) - 1;
    let ty = i32(tile_i / 3u) - 1;

    let c = cells[cid];
    if (c.alive == 0u) { return out; }

    let sz = cam.patch_um;
    // Camera-relative centroid of this tiled copy (in real um!)
    var base_rel = wrap_delta(c.centroid - cam.cell_cam_local_um, sz);
    base_rel += vec2<f32>(f32(tx) * sz, f32(ty) * sz);

    let world_c = cam.dish_cam_um + base_rel;
    let dist_drop = length(world_c);
    let edge_r = drop_edge_radius(normalize(world_c + vec2<f32>(1e-4, 0.0)), cam.drop_radius_um);

    // Real blood drop density profile:
    // Dense ~45% hematocrit inside drop core; smoothly sparser near edge; ZERO cells on dry glass outside drop!
    if (dist_drop > edge_r + 120.0) { return out; }
    let edge_thin = smoothstep(edge_r + 100.0, edge_r - 360.0, dist_drop);
    let cell_h = rand01(cid * 747796405u + u32(tx + 5) * 977u + u32(ty + 5) * 313u);
    if (cell_h > edge_thin) { return out; }

    // Frustum cull cleanly in real um
    let half_vw = (cam.viewport * 0.5) / max(cam.px_per_um, 1e-4);
    let pad = 6.5;
    if (abs(base_rel.x) > half_vw.x + pad || abs(base_rel.y) > half_vw.y + pad) {
        return out;
    }

    var q = vec2<f32>(-1.0, -1.0);
    if (vidx == 1u) { q = vec2<f32>(1.0, -1.0); }
    else if (vidx == 2u || vidx == 4u) { q = vec2<f32>(1.0, 1.0); }
    else if (vidx == 5u) { q = vec2<f32>(-1.0, 1.0); }

    let local_off = q * 6.2; // covers any flexing/sickling 7.82 um RBC generously
    let screen_px = (base_rel + local_off) * cam.px_per_um;
    let ndc = vec2<f32>(screen_px.x / (cam.viewport.x * 0.5), -screen_px.y / (cam.viewport.y * 0.5));

    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.rel_um = local_off;
    out.world_um = world_c + local_off;
    out.cell_id = cid;
    return out;
}

struct FsOut {
    @location(0) geom: vec4<f32>,  // r = biconcave optical thickness, g = lipid rim, b = inside_rbc_mask (for nano!), a = select
    @location(1) color: vec4<f32>, // premultiplied rgb + weight
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let cid = in.cell_id;
    if (cid >= MAX_CELLS) { discard; }
    let c = cells[cid];
    let n = clamp(c.ring_n, 12u, MAX_VERTS);
    let base_v = cid * MAX_VERTS;
    let sz = cam.patch_um;
    let p = in.rel_um;

    // Exact Chaikin C1-smoothed polygon SDF in centroid-relative um!
    var inside = false;
    var min_d2 = 1e9;
    var best_n = vec2<f32>(1.0, 0.0);

    for (var k = 0u; k < n; k = k + 1u) {
        let kn = (k + 1u) % n;
        let kn2 = (k + 2u) % n;
        let v0 = verts[base_v + k];
        let v1 = verts[base_v + kn];
        let v2 = verts[base_v + kn2];

        let p0 = wrap_delta(v0.pos - c.centroid, sz);
        let p1 = wrap_delta(v1.pos - c.centroid, sz);
        let p2 = wrap_delta(v2.pos - c.centroid, sz);

        let c0 = mix(p0, p1, 0.25);
        let c1 = mix(p0, p1, 0.75);
        let c2 = mix(p1, p2, 0.25);
        let n0 = normalize(mix(v0.normal, v1.normal, 0.25) + vec2<f32>(1e-4, 0.0));
        let n1 = normalize(mix(v0.normal, v1.normal, 0.75) + vec2<f32>(1e-4, 0.0));
        let n2 = normalize(mix(v1.normal, v2.normal, 0.25) + vec2<f32>(1e-4, 0.0));

        if (((c0.y > p.y) != (c1.y > p.y)) &&
            (p.x < (c1.x - c0.x) * (p.y - c0.y) / ((c1.y - c0.y) + 1e-6) + c0.x)) {
            inside = !inside;
        }
        let ab0 = c1 - c0;
        let ab02 = dot(ab0, ab0);
        let t0 = select(0.0, clamp(dot(p - c0, ab0) / ab02, 0.0, 1.0), ab02 > 1e-6);
        let q0 = c0 + ab0 * t0;
        let d02 = dot(p - q0, p - q0);
        if (d02 < min_d2) {
            min_d2 = d02;
            best_n = normalize(mix(n0, n1, t0) + vec2<f32>(1e-4, 0.0));
        }

        if (((c1.y > p.y) != (c2.y > p.y)) &&
            (p.x < (c2.x - c1.x) * (p.y - c1.y) / ((c2.y - c1.y) + 1e-6) + c1.x)) {
            inside = !inside;
        }
        let ab1 = c2 - c1;
        let ab12 = dot(ab1, ab1);
        let t1 = select(0.0, clamp(dot(p - c1, ab1) / ab12, 0.0, 1.0), ab12 > 1e-6);
        let q1 = c1 + ab1 * t1;
        let d12 = dot(p - q1, p - q1);
        if (d12 < min_d2) {
            min_d2 = d12;
            best_n = normalize(mix(n1, n2, t1) + vec2<f32>(1e-4, 0.0));
        }
    }

    let dist = sqrt(min_d2);
    let um_per_px = 1.0 / max(cam.px_per_um, 1e-4);
    // Physical lipid bilayer thickness = ~5-8 nm (0.008 um), floored at ~1.1 screen px for crispness!
    let rim_sigma = max(0.008, um_per_px * 1.15);
    if (!inside && dist > rim_sigma * 2.6) { discard; }

    let d_in = select(-dist, dist, inside);
    let aa = max(0.004, um_per_px * 0.85);
    let body_mask = smoothstep(-aa, aa, d_in);

    // Hemolyzed ghost membrane (ruptured shell)
    if (c.alive == 2u) {
        let ga = c.geom.z;
        let ring = exp(-pow(d_in / (rim_sigma * 1.2), 2.0)) * ga;
        var out: FsOut;
        out.geom = vec4<f32>(ring * 0.15, ring * 0.55, 0.0, 0.0);
        out.color = vec4<f32>(vec3<f32>(0.80, 0.64, 0.64) * ring * 0.4, ring * 0.4);
        return out;
    }

    // Exact Evans-Fung biconcave optical thickness profile (0.81 um central pallor dimple -> 2.56 um thick rim!)
    // Smoothly vanishes into a plump sphere if swollen by hypotonic plasma!
    let eq_r = max(sqrt(c.area / PI), 1.5);
    let rho = clamp(1.0 - max(d_in, 0.0) / eq_r, 0.0, 1.0);
    let swell_t = clamp((c.area / max(c.geom.x, 12.0) - 1.01) * 3.5, 0.0, 1.0);
    let evans_h = sqrt(max(0.0, 1.0 - rho * rho * 0.96)) * (0.22 + 2.15 * rho * rho - 1.18 * rho * rho * rho * rho);
    let sphere_h = sqrt(max(0.0, 1.0 - rho * rho * 0.94)) * 0.95;
    let biconcave_h = mix(evans_h, sphere_h, swell_t) * c.traits.w;

    // Continuous 330 mg/mL Hemoglobin Beer-Lambert absorption (deep ruby-crimson thick rim <-> translucent pale central pallor!)
    let o2 = clamp(c.physio.x, 0.0, 1.0);
    let oxy_col = vec3<f32>(0.76, 0.10, 0.09);
    let deoxy_col = vec3<f32>(0.38, 0.05, 0.18);
    var hb_col = mix(deoxy_col, oxy_col, o2);
    // Polymerized deoxy-HbS shifts subtly deeper plum-crimson
    hb_col = mix(hb_col, vec3<f32>(0.48, 0.07, 0.24), c.physio.w * 0.45);

    // Authentic central pallor: thin 0.81 um center transmits warm pale peach-pink; thick 2.56 um rim absorbs to rich crimson!
    let pallor_col = mix(vec3<f32>(0.96, 0.78, 0.71), vec3<f32>(0.80, 0.60, 0.68), 1.0 - o2);
    let abs_t = clamp(1.0 - exp(-biconcave_h * 1.95), 0.12, 1.0);
    let body_col = mix(pallor_col, hb_col, abs_t);

    // Crisp physical double-leaflet lipid bilayer rim (5nm membrane resolves cleanly as you zoom in!)
    let mem_outer = exp(-pow(d_in / rim_sigma, 2.0));
    let mem_inner = exp(-pow((d_in - max(0.008, rim_sigma * 1.6)) / (rim_sigma * 0.85), 2.0)) * 0.35;
    let light_dir = normalize(vec2<f32>(-0.7, -0.7));
    let rim_shade = 0.62 + 0.38 * dot(best_n, light_dir);
    let rim_val = (mem_outer + mem_inner) * rim_shade;

    let sel = select(0.0, 1.0, cid == cam.selected_cell);
    let final_body = mix(body_col, vec3<f32>(0.24, 0.78, 0.98), sel * 0.35);
    let rim_col = mix(hb_col * 0.56 + vec3<f32>(0.18, 0.05, 0.05), vec3<f32>(0.42, 0.90, 1.0), sel);

    let body_w = body_mask * (0.66 + 0.52 * clamp(biconcave_h, 0.0, 1.25));
    let w_tot = body_w + mem_outer * 0.52;
    let rgb_pre = final_body * body_w + rim_col * (mem_outer * 0.52);

    // Clean inner RBC mask (inset slightly past the 5nm lipid bilayer) so Scale 3 nanoscale hemoglobin ONLY appears INSIDE RBCs!
    let inside_nano_mask = smoothstep(0.0, max(0.012, rim_sigma * 1.4), d_in);

    var out: FsOut;
    out.geom = vec4<f32>(biconcave_h * body_mask, rim_val + sel * mem_outer * 0.8, inside_nano_mask, sel);
    out.color = vec4<f32>(rgb_pre, w_tot);
    return out;
}
