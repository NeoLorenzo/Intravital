// Phase 3 Optical G-Buffer Passes:
// Pass 1A & 1B: Additive 3D phase-thickness splatting (fuses bonded organisms into seamless liquid-glass bodies + flagella!)
// Pass 2: Hardware Depth-Buffer Voronoi cell partitioning (eliminates overlapping Venn circles -> real polygonal cell walls + internal organelles!)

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

// Organic shaped radial distance `d` (d < 1.0 inside membrane) tailored to each biological cell type!
fn cell_shaped_dist(p: vec2<f32>, ctype: u32, contraction: f32, phase: f32, t: f32) -> f32 {
    var ps = p;
    if (ctype == TYPE_FLAGELLOCYTE) {
        // Sleek teardrop / pear-shaped flagellate (wider nose at +x, tapered rear toward flagellum at -x)
        let taper = 1.0 - clamp(-p.x * 0.28, -0.18, 0.36);
        ps = vec2<f32>(p.x * 0.86, p.y / max(taper, 0.55));
    } else if (ctype == TYPE_MYOCYTE) {
        // Elongated contractile muscle spindle (visibly stretches & thickens in peristaltic waves!)
        let stretch = 1.32 + 0.24 * contraction;
        ps = vec2<f32>(p.x / stretch, p.y * sqrt(stretch));
    } else if (ctype == TYPE_PHOTOCYTE) {
        // Plump algal oval
        ps = vec2<f32>(p.x * 0.94, p.y * 1.04);
    }

    let r = length(ps);
    let theta = atan2(ps.y, ps.x);

    var wobble = sin(theta * 3.0 + t * 1.4 + phase) * 0.032
               + cos(theta * 5.0 - t * 1.1 + phase * 1.7) * 0.016;
    if (ctype == TYPE_DECOMPOSER) {
        // Soft creeping amoeboid pseudopod lobes!
        wobble = sin(theta * 3.0 + t * 1.8 + phase) * 0.11
               + cos(theta * 4.0 - t * 1.3 + phase * 2.1) * 0.075
               + sin(theta * 2.0 + t * 0.9 + phase) * 0.06;
    }

    return r / max(1.0 + wobble, 0.65);
}

// ===================== PASS 1A: ADDITIVE 3D PHASE-THICKNESS CELL DOMES =====================

struct ThickOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) pigment: vec4<f32>,
    @location(2) cdata: vec4<f32>, // x=ctype_f, y=contraction, z=phase, w=screen_r
    @location(3) cextra: vec4<f32>, // x=speed_norm, y=bcount_f, z=energy_norm, w=0
};

@vertex
fn vs_thick_cell(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> ThickOut {
    var out: ThickOut;
    let c = cells[iid];
    if (c.alive != 1u) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }

    let delta = c.pos - cam.center;
    let screen_center = delta * cam.zoom;
    let screen_r = max(c.radius * cam.zoom, 1.25);

    let margin = screen_r * 3.2 + 12.0;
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
    // Larger quad for Flagellocytes to hold their long whipping translucent tail
    let quad_scale = select(1.75, 2.95, ctype == TYPE_FLAGELLOCYTE);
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
    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.local = local;
    out.pigment = c.color_tint;
    out.cdata = vec4<f32>(f32(ctype), c.morph.y, phase, screen_r);
    out.cextra = vec4<f32>(clamp(length(c.vel) / 26.0, 0.0, 1.0), f32(bcount), clamp(c.energy / 3.0, 0.0, 1.2), 0.0);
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

    let d = cell_shaped_dist(p, ctype, contraction, phase, cam.time);

    // Smooth optical 3D phase-thickness dome (metaball-like fusion for cohesive bonded bodies!)
    var h: f32 = 0.0;
    if (d < 1.18) {
        let u = clamp(1.0 - (d / 1.18) * (d / 1.18), 0.0, 1.0);
        // Slightly fuller dome for crisp DIC meniscus refraction
        h = pow(u, 1.45) * 1.15;
    }

    // Translucent whipping flagellum splatted into optical thickness so DIC lights the tail in 3D!
    if (ctype == TYPE_FLAGELLOCYTE && bcount < 2.5 && screen_r > 2.6 && p.x < -0.70 && p.x > -2.90) {
        let tail_t = clamp((-p.x - 0.75) / 2.05, 0.0, 1.0);
        let wave_freq = 10.0 + speed_norm * 8.0;
        let tail_y = sin(tail_t * 8.5 - cam.time * wave_freq + phase) * (0.06 + 0.34 * tail_t);
        let dist_tail = abs(p.y - tail_y);
        let tail_w = mix(0.14, 0.038, tail_t) + max(1.2 / screen_r, 0.024);
        let tail_h = smoothstep(tail_w, 0.0, dist_tail) * (1.0 - tail_t * 0.72) * 0.72;
        h = max(h, tail_h);
    }

    if (h < 0.002) { discard; }
    return vec4<f32>(v_in.pigment.rgb * h, h);
}

// ===================== PASS 1B: SEAMLESS EXTRACELLULAR MATRIX (ECM) SHEATH BRIDGES =====================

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
    if (dist < 0.05 || dist > (ci.radius + cj.radius) * 2.55) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }

    let mid_world = ci.pos + bond_vec * 0.5;
    let mid_delta = mid_world - cam.center;
    let screen_mid = mid_delta * cam.zoom;
    let half_len = dist * 0.55;
    let half_w = max(min(ci.radius, cj.radius) * 0.92, 2.0 / cam.zoom);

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
    let pinch = 0.62 + 0.38 * x * x;
    let ey = y / pinch;
    let end_fade = 1.0 - smoothstep(0.55, 1.0, abs(x));
    let h = exp(-ey * ey * 2.8) * end_fade * 0.55;
    if (h < 0.002) { discard; }
    let col = mix(v_in.col_a, v_in.col_b, x * 0.5 + 0.5);
    return vec4<f32>(col * h, h);
}

// ===================== PASS 2: HARDWARE DEPTH-BUFFER VORONOI CELL PARTITIONS & ORGANELLES =====================

struct VoronoiOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) vdata: vec4<f32>,  // x=ctype_f, y=contraction, z=phase, w=screen_r
    @location(2) vmeta: vec4<f32>,  // x=cell_hash, y=sel_flags (0,1=org,2=cell), z=energy_norm, w=bcount_f
};

struct VoronoiFragOut {
    @location(0) interior: vec4<f32>, // r=organelle_density, g=cell_type/8, b=cell_hash, a=packed(sel + local_d)
    @builtin(frag_depth) depth: f32,
};

@vertex
fn vs_voronoi_cell(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VoronoiOut {
    var out: VoronoiOut;
    let c = cells[iid];
    if (c.alive != 1u) {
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
    let bcount = unpack_bond_count(c.state_flags);
    let phase = f32(iid % 1024u) * 0.0061359 * 6.2831853;
    let cell_hash = fract(f32(iid + 1u) * 0.61803398875);

    var sel_flags: f32 = 0.0;
    if (iid == cam.selected_cell) {
        sel_flags = 2.0;
    } else if (cam.selected_organism != INVALID_CELL && c.organism_id == cam.selected_organism) {
        sel_flags = 1.0;
    }

    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.local = local;
    out.vdata = vec4<f32>(f32(ctype), c.morph.y, phase, screen_r);
    out.vmeta = vec4<f32>(cell_hash, sel_flags, clamp(c.energy / 3.0, 0.0, 1.2), f32(bcount));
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
    let sel_flags = v_in.vmeta.y;
    let energy_norm = v_in.vmeta.z;

    let d = cell_shaped_dist(p, ctype, contraction, phase, cam.time);
    if (d > 1.04) {
        discard;
    }

    // Procedural real microscopic internal organelles specific to each biological cell type!
    var org: f32 = 0.0;
    let t = cam.time;
    if (screen_r > 3.6) {
        if (ctype == TYPE_PHOTOCYTE) {
            // Irregularly scattered organic green chloroplast discs of varied size & orientation!
            for (var k: i32 = 0; k < 6; k = k + 1) {
                let fk = f32(k);
                let h1 = fract(sin(phase * 13.7 + fk * 47.3) * 43758.5453);
                let h2 = fract(sin(phase * 29.1 + fk * 91.7) * 23421.6311);
                let a = h1 * 6.2831853 + t * (0.08 + 0.06 * h2);
                let rad = 0.18 + 0.48 * sqrt(h2);
                let cp = vec2<f32>(cos(a), sin(a)) * rad;
                let ca = h2 * 6.2831853;
                let q = p - cp;
                let rx = q.x * cos(ca) + q.y * sin(ca);
                let ry = -q.x * sin(ca) + q.y * cos(ca);
                let sz = 0.14 + 0.11 * h1;
                let cd = length(vec2<f32>(rx * 0.85, ry * 1.42));
                org += smoothstep(sz, sz * 0.22, cd) * 0.58;
            }
        } else if (ctype == TYPE_STEM) {
            // Asymmetric translucent oval nucleus with subtle chromatin mottling + tiny cytoplasm granules!
            let noff = vec2<f32>(cos(phase * 2.3) * 0.18, sin(phase * 3.1) * 0.15);
            let q = p - noff;
            let nd = length(vec2<f32>(q.x * 0.92, q.y * 1.14));
            let nuc_body = smoothstep(0.40, 0.12, nd) * 0.42;
            let nuc_edge = exp(-pow((nd - 0.37) * 9.0, 2.0)) * 0.45;
            let chrom = smoothstep(0.14, 0.03, length(q - vec2<f32>(0.08, -0.05))) * 0.55;
            var gran: f32 = 0.0;
            for (var k: i32 = 0; k < 4; k = k + 1) {
                let fk = f32(k);
                let a = phase * 3.7 + fk * 1.65 + t * 0.12;
                let gp = vec2<f32>(cos(a), sin(a)) * (0.48 + 0.14 * sin(fk * 2.7 + phase));
                gran += smoothstep(0.11, 0.02, length(p - gp)) * 0.32;
            }
            org = max(nuc_body + nuc_edge, chrom) + gran;
        } else if (ctype == TYPE_MYOCYTE) {
            // Longitudinal striated contractile myofibril fibers!
            let striation = pow(0.5 + 0.5 * sin(p.y * 18.0 + phase), 3.0) * smoothstep(0.95, 0.25, d);
            let center_n = smoothstep(0.24, 0.05, length((p - vec2<f32>(0.06, 0.02)) * vec2<f32>(0.7, 1.3)));
            org = striation * 0.52 + center_n * 0.42;
        } else if (ctype == TYPE_DECOMPOSER) {
            // Asymmetric translucent digestive food vacuoles of varied sizes!
            for (var k: i32 = 0; k < 5; k = k + 1) {
                let fk = f32(k);
                let h1 = fract(sin(phase * 19.3 + fk * 61.1) * 31415.926);
                let a = h1 * 6.2831853 + t * 0.16;
                let vp = vec2<f32>(cos(a), sin(a)) * (0.16 + 0.44 * h1);
                let vd = length(p - vp);
                let vr = 0.10 + 0.12 * fract(fk * 0.41 + h1);
                org += exp(-pow((vd - vr) * 12.0, 2.0)) * 0.52 + smoothstep(vr, 0.0, vd) * 0.24;
            }
        } else {
            // Flagellocyte: subtle translucent anterior nucleus + posterior basal body
            let n1 = smoothstep(0.24, 0.04, length(p - vec2<f32>(0.22, 0.04 * sin(phase))));
            let k1 = smoothstep(0.13, 0.02, length(p - vec2<f32>(-0.52, 0.0)));
            org = max(n1 * 0.58, k1 * 0.52);
        }
        org = clamp(org * (0.55 + 0.55 * energy_norm), 0.0, 1.15);
    }

    var out: VoronoiFragOut;
    // Hardware depth = normalized radial distance -> exact pixel-perfect Voronoi cell walls between touching cells!
    out.depth = clamp(d * 0.96, 0.002, 0.998);
    // Pack cell_type in g, unique cell_hash in b (for 1px Voronoi seam detection!), selection in a
    let sel_packed = select(0.0, select(0.5, 1.0, sel_flags > 1.5), sel_flags > 0.5);
    out.interior = vec4<f32>(org, (f32(ctype) + 0.5) / 8.0, cell_hash + 0.005, sel_packed);
    return out;
}
