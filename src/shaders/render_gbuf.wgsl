// Phase 3 (Pass 2 Realism Refinement) Optical G-Buffer Passes:
// - Fuller optical dome (pow 0.56) eliminating Photocyte chalky white margins
// - Widened out-of-focus circle-of-confusion shoulder for genuine spatial DoF
// - Domain-warped irregular Decomposer amoeba silhouettes + soft filled droplet vacuoles (no "o8" Cheerios!)
// - Organically curved Voronoi depth septa + crisp pinned centerline flagella!

struct CameraUniforms {
    center: vec2<f32>,
    viewport: vec2<f32>,
    zoom: f32,
    world_size: f32,
    dish_radius: f32,
    time: f32,
    lens_mode: u32,
    field_res: u32,
    fluid_res: u32,
    selected_cell: u32,
    selected_organism: u32,
    show_fields: f32,
    optical_contrast: f32,
    brush_active: f32,
    brush_pos_rad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var<storage, read> cells: array<CellState>;
@group(0) @binding(2) var<storage, read> genomes: array<Genome>;
@group(0) @binding(3) var<storage, read> bonds: array<BondList>;

fn cell_hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn cell_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(cell_hash21(i + vec2<f32>(0.0, 0.0)), cell_hash21(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(cell_hash21(i + vec2<f32>(0.0, 1.0)), cell_hash21(i + vec2<f32>(1.0, 1.0)), u.x),
        u.y
    );
}

fn cell_shaped_dist(p: vec2<f32>, ctype: u32, contraction: f32, mitosis_prog: f32, is_ghost: bool, phase: f32, t: f32) -> f32 {
    var ps = p;
    if (ctype == TYPE_FLAGELLOCYTE) {
        let taper = 1.0 - clamp(-p.x * 0.30, -0.16, 0.40);
        ps = vec2<f32>(p.x * 0.88, p.y / max(taper, 0.52));
    } else if (ctype == TYPE_MYOCYTE) {
        let stretch = 1.32 + 0.24 * contraction;
        ps = vec2<f32>(p.x / stretch, p.y * sqrt(stretch));
    } else if (ctype == TYPE_PHOTOCYTE) {
        ps = vec2<f32>(p.x * 0.94, p.y * 1.04);
    }

    if (!is_ghost && mitosis_prog > 0.02) {
        let elong = 1.0 + mitosis_prog * 0.32;
        ps = vec2<f32>(ps.x / elong, ps.y * sqrt(elong));
    }

    let r = length(ps);
    let theta = atan2(ps.y, ps.x);

    var wobble = sin(theta * 3.0 + t * 1.3 + phase) * 0.028
               + cos(theta * 5.0 - t * 1.0 + phase * 1.7) * 0.015;
    if (ctype == TYPE_DECOMPOSER) {
        // Unique domain-warped asymmetric amoeba pseudopods (no identical cloverleaf shapes!)
        let dir_v = vec2<f32>(cos(theta), sin(theta));
        let n1 = cell_noise(dir_v * 1.8 + vec2<f32>(phase * 4.3, t * 0.32));
        let n2 = cell_noise(dir_v * 3.1 - vec2<f32>(t * 0.24, phase * 2.7));
        wobble = (n1 - 0.5) * 0.44 + (n2 - 0.5) * 0.22;
    } else if (is_ghost) {
        wobble += sin(theta * 7.0 + phase * 3.0) * 0.07 * mitosis_prog;
    }

    let furrow = select(0.0, -abs(sin(theta)) * 0.24 * mitosis_prog * mitosis_prog, !is_ghost && mitosis_prog > 0.05);
    return r / max(1.0 + wobble + furrow, 0.56);
}

// ===================== PASS 1A: FULL-SHOULDER 3D OPTICAL PHASE-THICKNESS & LUMINOUS FLAGELLA =====================

struct ThickOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) pigment: vec4<f32>,
    @location(2) cdata: vec4<f32>,  // x=ctype_f, y=contraction, z=phase, w=screen_r
    @location(3) cextra: vec4<f32>, // x=speed_norm, y=bcount_f, z=mitosis_or_lysis, w=dof_blur_signed
};

@vertex
fn vs_thick_cell(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> ThickOut {
    var out: ThickOut;
    let c = cells[iid];
    if (c.alive != 1u && c.alive != 3u) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }

    let delta = c.pos - cam.center;
    let screen_center = delta * cam.zoom;
    let screen_r = max(c.radius * cam.zoom, 1.25);

    let margin = screen_r * 3.8 + 12.0;
    if (abs(screen_center.x) > cam.viewport.x * 0.5 + margin ||
        abs(screen_center.y) > cam.viewport.y * 0.5 + margin) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }

    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0,  1.0), vec2<f32>(-1.0,  1.0),
    );
    let ctype = unpack_cell_type(c.state_flags);
    let bcount = unpack_bond_count(c.state_flags);
    let is_ghost = c.alive == 3u;
    let quad_scale = select(1.75, 3.55, ctype == TYPE_FLAGELLOCYTE && !is_ghost);
    let local = corners[vid] * quad_scale;

    let fwd = vec2<f32>(cos(c.angle), sin(c.angle));
    let right = vec2<f32>(-fwd.y, fwd.x);
    let eff_r = max(c.radius, 1.25 / cam.zoom);
    let world_off = (fwd * local.x + right * local.y) * eff_r;

    let px = (delta + world_off) * cam.zoom;
    let ndc = vec2<f32>(
        px.x / (cam.viewport.x * 0.5),
        -px.y / (cam.viewport.y * 0.5),
    );

    let phase = f32(iid % 1024u) * 0.0061359 * 6.2831853;
    let dof_blur = clamp(abs(c.morph.w - 0.5) * 1.9, 0.0, 0.90);
    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.local = local;
    out.pigment = c.color_tint;
    out.cdata = vec4<f32>(f32(ctype), c.morph.y, phase, screen_r);
    out.cextra = vec4<f32>(
        clamp(length(c.vel) / 24.0, 0.0, 1.0),
        f32(bcount),
        c.morph.z,
        select(dof_blur + 0.001, -(dof_blur + 0.001), is_ghost),
    );
    return out;
}

@fragment
fn fs_thick_cell(v_in: ThickOut) -> @location(0) vec4<f32> {
    let p = v_in.local;
    let ctype = u32(round(v_in.cdata.x));
    let contraction = v_in.cdata.y;
    let phase = v_in.cdata.z;
    let screen_r = v_in.cdata.w;
    let speed_norm = v_in.cextra.x;
    let bcount = v_in.cextra.y;
    let prog = v_in.cextra.z;
    let is_ghost = v_in.cextra.w < 0.0;
    let dof_blur = abs(v_in.cextra.w);

    let d = cell_shaped_dist(p, ctype, contraction, prog, is_ghost, phase, cam.time);

    // Out-of-focus cells genuinely widen their optical shoulder into a real circle of confusion!
    let edge_r = 1.04 + dof_blur * 0.22;
    let dof_att = 1.0 - dof_blur * 0.32;
    var h: f32 = 0.0;
    if (d < edge_r) {
        let u = clamp(1.0 - (d / edge_r) * (d / edge_r), 0.0, 1.0);
        // Fuller dome profile (pow 0.56) keeps chlorophyll pigment rich right up to the membrane (zero chalky margin!)
        h = pow(u, 0.56 + dof_blur * 0.65) * 0.94 * dof_att;
        if (is_ghost) {
            h *= (1.0 - prog) * 0.42;
        }
    }

    // Rigidly pinned, fine luminous flagellum (zero root sliding: amp ~ tail_t^1.65)
    var is_tail: f32 = 0.0;
    if (!is_ghost && ctype == TYPE_FLAGELLOCYTE && bcount < 1.5 && screen_r > 2.2 && p.x < -0.78 && p.x > -3.45) {
        let tail_t = clamp((-p.x - 0.78) / 2.55, 0.0, 1.0);
        let wave_freq = 11.5 + speed_norm * 9.0;
        let amp = 0.42 * pow(tail_t, 1.65);
        let tail_y = sin(tail_t * 9.8 - cam.time * wave_freq + phase) * amp;
        let dist_tail = abs(p.y - tail_y);
        let tail_w = mix(0.078, 0.022, tail_t) + max(1.05 / screen_r, 0.016);
        let tail_h = smoothstep(tail_w, 0.0, dist_tail) * (1.0 - tail_t * 0.72) * 0.64 * dof_att;
        if (tail_h > h) {
            h = tail_h;
            is_tail = 1.0;
        }
    }

    if (h < 0.002) { discard; }
    let col = select(v_in.pigment.rgb, vec3<f32>(0.68, 0.76, 0.80), is_tail > 0.5);
    return vec4<f32>(col * h, h);
}

// ===================== PASS 1B: SUBTLE SAME-ORGANISM ECM BRIDGES =====================

struct BondThickOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) col_a: vec3<f32>,
    @location(2) col_b: vec3<f32>,
};

@vertex
fn vs_thick_bond(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> BondThickOut {
    var out: BondThickOut;
    let cell_i = iid / MAX_BONDS;
    let slot = iid % MAX_BONDS;
    let bl = bonds[cell_i];
    if (slot >= bl.count) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }
    let cell_j = bl.peers[slot];
    if (cell_j == INVALID_CELL || cell_i >= cell_j) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }

    let ci = cells[cell_i];
    let cj = cells[cell_j];
    if (ci.alive != 1u || cj.alive != 1u || ci.organism_id != cj.organism_id) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }

    let bond_vec = cj.pos - ci.pos;
    let dist = length(bond_vec);
    if (dist < 0.05 || dist > (ci.radius + cj.radius) * 3.1) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }

    let mid_world = ci.pos + bond_vec * 0.5;
    let mid_delta = mid_world - cam.center;
    let screen_mid = mid_delta * cam.zoom;
    let half_len = dist * 0.48;
    let half_w = max(min(ci.radius, cj.radius) * 0.62, 1.4 / cam.zoom);

    let margin = (half_len + half_w) * cam.zoom + 8.0;
    if (abs(screen_mid.x) > cam.viewport.x * 0.5 + margin ||
        abs(screen_mid.y) > cam.viewport.y * 0.5 + margin) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }

    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0,  1.0), vec2<f32>(-1.0,  1.0),
    );
    let uv = corners[vid];
    let axis = bond_vec / dist;
    let perp = vec2<f32>(-axis.y, axis.x);
    let world_off = axis * (uv.x * half_len) + perp * (uv.y * half_w);
    let px = (mid_delta + world_off) * cam.zoom;
    let ndc = vec2<f32>(
        px.x / (cam.viewport.x * 0.5),
        -px.y / (cam.viewport.y * 0.5),
    );

    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.uv = uv;
    out.col_a = ci.color_tint.rgb;
    out.col_b = cj.color_tint.rgb;
    return out;
}

@fragment
fn fs_thick_bond(v_in: BondThickOut) -> @location(0) vec4<f32> {
    let x = v_in.uv.x;
    let y = v_in.uv.y;
    let pinch = 0.52 + 0.48 * x * x;
    let ey = y / pinch;
    let end_fade = 1.0 - smoothstep(0.50, 1.0, abs(x));
    let h = exp(-ey * ey * 4.2) * end_fade * 0.22; // gentle ECM bridge (zero pillow bulge!)
    if (h < 0.002) { discard; }
    let col = mix(v_in.col_a, v_in.col_b, x * 0.5 + 0.5);
    return vec4<f32>(col * h, h);
}

// ===================== PASS 2: 2-TARGET ORGANIC CURVED VORONOI INTERIOR & ORGANELLES =====================

struct VoronoiOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) vdata: vec4<f32>,
    @location(2) vmeta: vec4<f32>,
    @location(3) vpigment: vec4<f32>,
};

struct VoronoiFragOut {
    @location(0) interior_a: vec4<f32>, // r=organelle_density, g=local_d, b=cell_hash, a=org_hash
    @location(1) interior_b: vec4<f32>, // rgb=unbled pigment, a=packed(dof_blur + sel*2.0 + ghost_sign)
    @builtin(frag_depth) depth: f32,
};

@vertex
fn vs_voronoi_cell(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VoronoiOut {
    var out: VoronoiOut;
    let c = cells[iid];
    if (c.alive != 1u && c.alive != 3u) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }

    let delta = c.pos - cam.center;
    let screen_center = delta * cam.zoom;
    let screen_r = max(c.radius * cam.zoom, 1.25);

    let margin = screen_r * 2.0 + 8.0;
    if (abs(screen_center.x) > cam.viewport.x * 0.5 + margin ||
        abs(screen_center.y) > cam.viewport.y * 0.5 + margin) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }

    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0,  1.0), vec2<f32>(-1.0,  1.0),
    );
    let local = corners[vid] * 1.55;

    let fwd = vec2<f32>(cos(c.angle), sin(c.angle));
    let right = vec2<f32>(-fwd.y, fwd.x);
    let eff_r = max(c.radius, 1.25 / cam.zoom);
    let world_off = (fwd * local.x + right * local.y) * eff_r;

    let px = (delta + world_off) * cam.zoom;
    let ndc = vec2<f32>(
        px.x / (cam.viewport.x * 0.5),
        -px.y / (cam.viewport.y * 0.5),
    );

    let ctype = unpack_cell_type(c.state_flags);
    let phase = f32(iid % 1024u) * 0.0061359 * 6.2831853;
    let cell_hash = fract(f32(iid + 1u) * 0.61803398875) + 0.02;
    let org_hash = fract(f32((c.organism_id & 65535u) + 1u) * 0.38196601125) + 0.02;

    var sel_val: f32 = 0.0;
    if (iid == cam.selected_cell) {
        sel_val = 2.0;
    } else if (cam.selected_organism != INVALID_CELL && c.organism_id == cam.selected_organism) {
        sel_val = 1.0;
    }

    let dof_offset = clamp(abs(c.morph.w - 0.5) * 1.9, 0.0, 0.90);
    let is_ghost = c.alive == 3u;
    let packed_a = select(dof_offset + sel_val * 2.0, -(0.2 + c.morph.z), is_ghost);

    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.local = local;
    out.vdata = vec4<f32>(f32(ctype), c.morph.y, phase, screen_r);
    out.vmeta = vec4<f32>(cell_hash, org_hash, clamp(c.energy / 2.8, 0.0, 1.2), c.morph.z);
    out.vpigment = vec4<f32>(c.color_tint.rgb, packed_a);
    return out;
}

@fragment
fn fs_voronoi_cell(v_in: VoronoiOut) -> VoronoiFragOut {
    let p = v_in.local;
    let ctype = u32(round(v_in.vdata.x));
    let contraction = v_in.vdata.y;
    let phase = v_in.vdata.z;
    let screen_r = v_in.vdata.w;
    let cell_hash = v_in.vmeta.x;
    let org_hash = v_in.vmeta.y;
    let energy_norm = v_in.vmeta.z;
    let prog = v_in.vmeta.w;
    let is_ghost = v_in.vpigment.a < 0.0;

    let d = cell_shaped_dist(p, ctype, contraction, prog, is_ghost, phase, cam.time);
    if (d > 1.03) {
        discard;
    }

    let t = cam.time;
    let gran_n = cell_noise(p * 6.2 + vec2<f32>(phase * 3.1, phase * 1.7 + t * 0.14));
    let fine_n = cell_noise(p * 13.5 - vec2<f32>(phase * 2.2, t * 0.22));

    var org: f32 = 0.0;
    if (screen_r > 3.2) {
        let cyto_tex = (gran_n * 0.55 + fine_n * 0.45) * 0.24 * smoothstep(1.0, 0.35, d);

        if (is_ghost) {
            org = smoothstep(0.68, 0.92, gran_n) * (1.0 - prog) * 0.45;
        } else if (ctype == TYPE_PHOTOCYTE) {
            // Lush parietal chloroplasts extending right up near the membrane (eliminates chalky white border!)
            let cup_angle = atan2(p.y, p.x) + phase * 2.1;
            let cup_band = smoothstep(0.24, 0.58, d) * smoothstep(1.01, 0.88, d);
            let cup_lobes = smoothstep(0.22, 0.72, cell_noise(vec2<f32>(cup_angle * 2.2 + phase, d * 4.5 + phase)));
            let parietal = cup_band * cup_lobes * 0.76;
            let pyr_p = vec2<f32>(cos(phase * 1.9), sin(phase * 1.9)) * 0.28;
            let pyrenoid = smoothstep(0.18, 0.04, length(p - pyr_p)) * 0.48;
            let drops = smoothstep(0.76, 0.94, fine_n) * smoothstep(0.92, 0.2, d) * 0.38;
            org = cyto_tex + parietal + pyrenoid + drops;
        } else if (ctype == TYPE_STEM) {
            let noff = vec2<f32>(cos(phase * 2.7) * 0.20, sin(phase * 1.9) * 0.16);
            let q = p - noff;
            let warp = (gran_n - 0.5) * 0.15;
            let nd = length(vec2<f32>(q.x * 0.88, q.y * 1.18)) + warp;
            let nuc_cloud = smoothstep(0.42, 0.08, nd) * (0.34 + 0.34 * fine_n);
            let nucleolus = smoothstep(0.14, 0.03, length(q - vec2<f32>(0.09, -0.06))) * 0.42;
            let vesicles = smoothstep(0.72, 0.92, gran_n) * smoothstep(0.88, 0.30, d) * 0.30;
            org = cyto_tex + max(nuc_cloud, nucleolus) + vesicles;
        } else if (ctype == TYPE_MYOCYTE) {
            let fiber = (0.5 + 0.5 * sin(p.y * 14.0 + gran_n * 2.4 + phase)) * smoothstep(0.96, 0.28, d);
            let nuc = smoothstep(0.24, 0.05, length((p - vec2<f32>(0.08, 0.02)) * vec2<f32>(0.65, 1.35)));
            org = cyto_tex + fiber * 0.38 + nuc * 0.38;
        } else if (ctype == TYPE_DECOMPOSER) {
            // Soft filled translucent digestive droplet vacuoles (NO metallic embossed "o8" Cheerios!) + hyaline ectoplasm
            let endo = smoothstep(0.84, 0.38, d) * (0.20 + 0.36 * gran_n);
            var vac: f32 = 0.0;
            for (var k: i32 = 0; k < 4; k = k + 1) {
                let fk = f32(k);
                let h1 = fract(sin(phase * 17.3 + fk * 53.7) * 31415.926);
                let h2 = fract(sin(phase * 31.1 + fk * 79.3) * 19283.471);
                let a = h1 * 6.2831853 + t * 0.10;
                let vp = vec2<f32>(cos(a), sin(a)) * (0.12 + 0.36 * h2);
                let vd = length(p - vp);
                let vr = 0.11 + 0.10 * h1;
                // Soft filled translucent sphere profile (smooth dome, not harsh metallic ring!)
                vac += smoothstep(vr, vr * 0.15, vd) * (0.34 + 0.18 * h2);
            }
            org = endo + vac;
        } else {
            let n1 = smoothstep(0.24, 0.04, length(p - vec2<f32>(0.24, 0.05 * sin(phase)))) * 0.48;
            let k1 = smoothstep(0.11, 0.02, length(p - vec2<f32>(-0.62, 0.0))) * 0.42;
            org = cyto_tex * 0.8 + max(n1, k1);
        }
        org = clamp(org * (0.58 + 0.50 * energy_norm), 0.0, 1.15);
    }

    var out: VoronoiFragOut;
    // Slight organic curvature perturbation on depth -> bonded septa curve naturally like real membranes!
    let septa_warp = (gran_n - 0.5) * 0.045;
    out.depth = clamp((d + septa_warp) * 0.96, 0.002, 0.998);
    out.interior_a = vec4<f32>(org, clamp(d, 0.0, 1.05), cell_hash, org_hash);
    out.interior_b = v_in.vpigment;
    return out;
}
