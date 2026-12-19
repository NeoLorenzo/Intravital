// Pass 1: Crisp, Direct Chaikin C1-Smoothed Deformable Red Blood Cell Bodies & Lipid Bilayer Walls.
// ZERO fake microscope blur LARP! Renders the exact flexing 36-vertex lipid-spectrin polygon
// with physiological biconcave central-pallor profile & real oxy/deoxy hemoglobin coloration.

struct CameraUniforms {
    center: vec2<f32>,
    viewport: vec2<f32>,
    zoom: f32,
    world_size: f32,
    dish_radius: f32,
    time: f32,
    view_mode: u32,
    fluid_res: u32,
    selected_cell: u32,
    o2_gradient_mode: u32,
    dish_oxygen: f32,
    contrast: f32,
    brush_active: f32,
    _pad0: f32,
    brush_pos_rad: vec4<f32>,
}

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var<storage, read> cells: array<RbcCell>;
@group(0) @binding(2) var<storage, read> verts: array<MembraneVert>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec2<f32>,
    @location(1) @interpolate(flat) cell_id: u32,
}

fn world_to_clip(wp: vec2<f32>) -> vec4<f32> {
    let rel = (wp - cam.center) * cam.zoom;
    let ndc = vec2<f32>(rel.x / (cam.viewport.x * 0.5), -rel.y / (cam.viewport.y * 0.5));
    return vec4<f32>(ndc, 0.0, 1.0);
}

@vertex
fn vs_main(
    @builtin(vertex_index) vidx: u32,
    @builtin(instance_index) cid: u32,
) -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.world_pos = vec2<f32>(0.0);
    out.cell_id = INVALID_ID;

    if (cid >= MAX_CELLS) { return out; }
    let c = cells[cid];
    if (c.alive == 0u) { return out; }
    let n = clamp(c.ring_n, 12u, MAX_VERTS);
    let base_v = cid * MAX_VERTS;

    var bmin = vec2<f32>(1e9, 1e9);
    var bmax = vec2<f32>(-1e9, -1e9);
    for (var k = 0u; k < n; k = k + 1u) {
        let vp = verts[base_v + k].pos;
        bmin = min(bmin, vp);
        bmax = max(bmax, vp);
    }

    let half_vw = (cam.viewport * 0.5) / max(cam.zoom, 0.05);
    let view_min = cam.center - half_vw;
    let view_max = cam.center + half_vw;
    let pad = max(1.8, 3.5 / max(cam.zoom, 0.2));
    bmin -= vec2<f32>(pad);
    bmax += vec2<f32>(pad);
    if (bmax.x < view_min.x || bmin.x > view_max.x || bmax.y < view_min.y || bmin.y > view_max.y) {
        return out;
    }

    var wp = bmin;
    if (vidx == 1u) { wp = vec2<f32>(bmax.x, bmin.y); }
    else if (vidx == 2u) { wp = bmax; }
    else if (vidx == 4u) { wp = bmax; }
    else if (vidx == 5u) { wp = vec2<f32>(bmin.x, bmax.y); }

    out.clip_pos = world_to_clip(wp);
    out.world_pos = wp;
    out.cell_id = cid;
    return out;
}

struct FsOut {
    @location(0) geom_buf: vec4<f32>, // r = thickness/relief, g = membrane rim, b = ghost/select, a = occupancy
    @location(1) color_buf: vec4<f32>, // premultiplied rgb + weight
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let cid = in.cell_id;
    if (cid >= MAX_CELLS) { discard; }
    let c = cells[cid];
    let n = clamp(c.ring_n, 12u, MAX_VERTS);
    let base_v = cid * MAX_VERTS;
    let p = in.world_pos;

    // Exact Chaikin C1-smoothed polygon inside test & distance to flexing lipid membrane!
    var inside = false;
    var min_d2 = 1e9;
    var best_n = vec2<f32>(1.0, 0.0);

    for (var k = 0u; k < n; k = k + 1u) {
        let kn = (k + 1u) % n;
        let kn2 = (k + 2u) % n;
        let v0 = verts[base_v + k];
        let v1 = verts[base_v + kn];
        let v2 = verts[base_v + kn2];

        let c0 = mix(v0.pos, v1.pos, 0.25);
        let c1 = mix(v0.pos, v1.pos, 0.75);
        let c2 = mix(v1.pos, v2.pos, 0.25);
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
    let px_w = 1.0 / max(cam.zoom, 0.2);
    let rim_sigma = max(0.32, px_w * 1.15);
    if (!inside && dist > rim_sigma * 2.5) { discard; }

    let d_in = select(-dist, dist, inside);
    let aa = max(0.16, px_w * 0.9);
    let body_mask = smoothstep(-aa, aa, d_in);

    // If hemolyzed ghost membrane (alive == 2), draw only the faint ruptured lipid shell fading away!
    if (c.alive == 2u) {
        let ga = c.geom.w;
        let mem_ring = exp(-pow(d_in / (rim_sigma * 1.15), 2.0)) * ga;
        let ghost_col = vec3<f32>(0.78, 0.62, 0.62);
        var out: FsOut;
        out.geom_buf = vec4<f32>(mem_ring * 0.15, mem_ring * 0.45, ga * 0.5, mem_ring * 0.18);
        out.color_buf = vec4<f32>(ghost_col * mem_ring * 0.35, mem_ring * 0.35);
        return out;
    }

    // Physiological Evans-Fung biconcave optical thickness profile (pale central pallor dimple, rich thick rim!)
    // Smoothly vanishes into a plump sphere if hypotonically swollen (area > 1.08 * base_area)!
    let eq_r = max(sqrt(c.area / PI), 4.0);
    let rho = clamp(1.0 - max(d_in, 0.0) / eq_r, 0.0, 1.0);
    let swell_t = clamp((c.area / max(c.geom.y, 80.0) - 1.02) * 3.2, 0.0, 1.0);
    let evans_prof = sqrt(max(0.0, 1.0 - rho * rho * 0.92)) * (0.34 + 1.55 * rho * rho - 0.85 * rho * rho * rho * rho);
    let sphere_prof = sqrt(max(0.0, 1.0 - rho * rho * 0.92));
    let biconcave_h = mix(evans_prof, sphere_prof, swell_t);

    // Real Oxy-Hb (bright arterial scarlet) vs Deoxy-Hb (deep venous burgundy-plum) from actual internal Hb molecules!
    let o2 = clamp(c.physio.x, 0.0, 1.0);
    let oxy_col = vec3<f32>(0.84, 0.21, 0.18);
    let deoxy_col = vec3<f32>(0.48, 0.11, 0.26);
    let hb_base = mix(deoxy_col, oxy_col, o2);
    // Central pallor: thinner dimple transmits lighter coral-pink; thick rim is richer crimson!
    let body_col = mix(hb_base * 0.55 + vec3<f32>(0.45, 0.36, 0.34), hb_base, clamp(biconcave_h * 1.15, 0.15, 1.0));

    // Crisp double-leaflet lipid bilayer wall
    let mem_outer = exp(-pow(d_in / rim_sigma, 2.0));
    let mem_inner = exp(-pow((d_in - rim_sigma * 1.45) / (rim_sigma * 0.85), 2.0)) * 0.34;
    let light_dir = normalize(vec2<f32>(-0.7, -0.7));
    let rim_shade = 0.65 + 0.35 * dot(best_n, light_dir);
    let rim_val = (mem_outer + mem_inner) * rim_shade;

    // As user zooms in close (zoom > 2.2), open cytosol slightly more translucent so the ~112 packed Hb molecules pop!
    let zoom_cutaway = smoothstep(1.8, 5.0, cam.zoom);
    let body_alpha = body_mask * mix(0.68, 0.34, zoom_cutaway) * (0.45 + 0.55 * biconcave_h);

    let sel = select(0.0, 1.0, cid == cam.selected_cell);
    let final_rgb = mix(body_col, vec3<f32>(0.35, 0.82, 0.98), sel * 0.35);
    let rim_rgb = mix(hb_base * 0.72 + vec3<f32>(0.22, 0.12, 0.12), vec3<f32>(0.45, 0.90, 1.0), sel);

    let w_tot = body_alpha + mem_outer * 0.55;
    let rgb_premul = final_rgb * body_alpha + rim_rgb * (mem_outer * 0.55);

    var out: FsOut;
    out.geom_buf = vec4<f32>(biconcave_h * body_mask, rim_val + sel * mem_outer * 0.8, sel, body_mask);
    out.color_buf = vec4<f32>(rgb_premul, w_tot);
    return out;
}
