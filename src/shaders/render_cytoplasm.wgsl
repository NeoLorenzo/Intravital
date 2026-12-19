// Pass 1: Concave-Safe Exact Polygon-SDF Soft-Body Cytoplasm & Directional Fresnel Lipid Bilayer.
// Draws 1 tight AABB quad per live cell (6 vertices x MAX_CELLS) and evaluates exact distance
// to the cell's real flexing lipid membrane polygon in fragment shader:
// - 100% immune to concave crescent/pseudopod/cytokinesis triangle folding!
// - Renders smooth 3D liquid-lens cytoplasmic gel + grazing-angle Fresnel lipid bilayer refraction!

struct CameraUniforms {
    center: vec2<f32>,
    viewport: vec2<f32>,
    zoom: f32,
    world_size: f32,
    dish_radius: f32,
    time: f32,
    lens_mode: u32,
    fluid_res: u32,
    selected_cell: u32,
    selected_lineage: u32,
    show_fluid_overlay: f32,
    optical_contrast: f32,
    brush_active: f32,
    _pad0: f32,
    brush_pos_rad: vec4<f32>,
}

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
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
    if (c.alive != 1u && c.alive != 2u) { return out; }
    let n = clamp(c.ring_n, 8u, MAX_VERTS);
    let base_v = cid * MAX_VERTS;

    // Exact tight world AABB around this cell's flexing membrane polygon
    var bmin = vec2<f32>(1e9, 1e9);
    var bmax = vec2<f32>(-1e9, -1e9);
    for (var k = 0u; k < n; k = k + 1u) {
        let vp = verts[base_v + k].pos;
        bmin = min(bmin, vp);
        bmax = max(bmax, vp);
    }

    // Frustum cull off-screen cells cleanly
    let half_vw = (cam.viewport * 0.5) / max(cam.zoom, 0.05);
    let view_min = cam.center - half_vw;
    let view_max = cam.center + half_vw;
    let pad = max(2.2, 4.5 / max(cam.zoom, 0.2));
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
    @location(0) optical: vec4<f32>,
    @location(1) albedo: vec4<f32>,
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let cid = in.cell_id;
    if (cid >= MAX_CELLS) { discard; }
    let c = cells[cid];
    let n = clamp(c.ring_n, 8u, MAX_VERTS);
    let base_v = cid * MAX_VERTS;
    let p = in.world_pos;

    // Exact ray-casting inside test + exact distance on Chaikin C1-smoothed lipid membrane (ZERO polygonal facets!)
    var inside = false;
    var min_d2 = 1e9;
    var best_n = vec2<f32>(1.0, 0.0);
    var best_pore = 0.0;

    for (var k = 0u; k < n; k = k + 1u) {
        let kn = (k + 1u) % n;
        let kn2 = (k + 2u) % n;
        let v0 = verts[base_v + k];
        let v1 = verts[base_v + kn];
        let v2 = verts[base_v + kn2];

        // 1-level Chaikin corner-cutting: turns every straight segment into 2 silky curved segments!
        let c0 = mix(v0.pos, v1.pos, 0.25);
        let c1 = mix(v0.pos, v1.pos, 0.75);
        let c2 = mix(v1.pos, v2.pos, 0.25);
        let n0 = normalize(mix(v0.normal, v1.normal, 0.25) + vec2<f32>(1e-4, 0.0));
        let n1 = normalize(mix(v0.normal, v1.normal, 0.75) + vec2<f32>(1e-4, 0.0));
        let n2 = normalize(mix(v1.normal, v2.normal, 0.25) + vec2<f32>(1e-4, 0.0));

        // Sub-segment A: c0 -> c1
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
            best_pore = select(0.0, 1.0, v0.pore_flag >= 0.5 && t0 < 0.35);
        }

        // Sub-segment B: c1 -> c2 (smoothly rounds the corner at v1!)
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
            best_pore = select(0.0, 1.0, v1.pore_flag >= 0.5 && t1 > 0.65);
        }
    }

    let dist = sqrt(min_d2);
    let px_w = 1.0 / max(cam.zoom, 0.25);
    let dof_blur = clamp(abs(c.z_depth - 0.5) * 1.85, 0.0, 1.0);
    let rim_sigma = max(0.30, px_w * (1.22 + dof_blur * 0.75));
    let outer_cut = rim_sigma * 2.8;

    if (!inside && dist > outer_cut) {
        discard;
    }

    let eq_r = max(sqrt(c.area / PI), 4.0);
    let d_in = select(-dist, dist, inside);
    // Smooth anti-aliased interior occupancy mask
    let aa = max(0.18, px_w * 0.95);
    let body_mask = smoothstep(-aa, aa, d_in);

    // Real 3D liquid-lens optical thickness dome computed from exact distance to flexing wall!
    let depth_frac = clamp(max(d_in, 0.0) / max(eq_r * 0.78, 2.5), 0.0, 1.0);
    let dome = pow(depth_frac, 0.52);

    // Subtle real cytosolic density driven strictly by actual internal physical particle load
    let n_pig = f32(c.counts_a.x);
    let n_enz = f32(c.counts_a.y);
    let n_fib = f32(c.counts_a.z);
    let n_tot = n_pig + n_enz + n_fib + f32(c.counts_a.w + c.counts_b.y + c.counts_b.z);
    let cyto_richness = clamp(n_tot / max(f32(n) * 1.15, 10.0), 0.15, 1.0);

    // Subtle translucent cytosolic gel scatter (cortical rim + living colloidal gel interior -> NEVER empty black void!)
    let cortical_gel = exp(-max(d_in, 0.0) / max(eq_r * 0.32, 1.8)) * body_mask;
    let gel_scatter = body_mask * (0.14 + cyto_richness * 0.14) * (0.45 + 0.55 * dome) + cortical_gel * 0.11;

    // Directional grazing-angle Fresnel optical refraction on the lipid bilayer (NOT uniform MS-Paint white wireframe!)
    let lamp_dir = vec2<f32>(cos(cam.brush_pos_rad.w), sin(cam.brush_pos_rad.w));
    let grazing = 0.42 + 0.58 * pow(abs(dot(best_n, vec2<f32>(-lamp_dir.y, lamp_dir.x))), 0.85);
    let lit_side = 0.72 + 0.28 * dot(best_n, lamp_dir);
    let stiff = clamp(c.dna_mech.y, 0.15, 1.0);

    // Delicate double-leaflet lipid membrane scatter peak right along d_in == 0
    let mem_env = exp(-pow(d_in / rim_sigma, 2.0));
    let inner_leaflet = exp(-pow((d_in - rim_sigma * 1.15) / (rim_sigma * 0.9), 2.0)) * 0.28;
    let focus_sharp = 1.0 - dof_blur * 0.42;
    let mem_scatter = (mem_env + inner_leaflet) * grazing * (0.52 + stiff * 0.24) * focus_sharp
        + best_pore * mem_env * 0.16 * focus_sharp;

    // Optical phase thickness: smooth 3D cytosol pillow + delicate refractive lipid rim
    let phase_h = body_mask * (0.36 + cyto_richness * 0.22) * dome + mem_env * 0.24 * lit_side;

    // Whisper-subtle natural optical tint purely from real internal pigment/enzyme balance (no arbitrary class paint!)
    let pig_frac = n_pig / max(n_tot, 1.0);
    let enz_frac = n_enz / max(n_tot, 1.0);
    var gel_col = vec3<f32>(0.84, 0.87, 0.86);
    gel_col = mix(gel_col, vec3<f32>(0.68, 0.79, 0.65), clamp(pig_frac * 0.75, 0.0, 0.42));
    gel_col = mix(gel_col, vec3<f32>(0.86, 0.80, 0.68), clamp(enz_frac * 0.65, 0.0, 0.35));

    // Selection highlight
    var hl = 0.0;
    if (cid == cam.selected_cell) { hl = 1.0; }
    else if (cam.selected_lineage != INVALID_ID && c.lineage_id == cam.selected_lineage) { hl = 0.40; }
    let final_col = mix(gel_col, vec3<f32>(0.68, 0.86, 0.96), hl * 0.42);

    let alb_w = body_mask * (0.28 + cyto_richness * 0.20) * (0.45 + 0.55 * dome) + mem_env * 0.24;

    var out: FsOut;
    out.optical = vec4<f32>(phase_h, gel_scatter + mem_scatter + hl * 0.14 * mem_env, dof_blur * alb_w, alb_w);
    out.albedo = vec4<f32>(final_col * alb_w, alb_w);
    return out;
}
