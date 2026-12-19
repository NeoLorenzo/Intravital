// Pass 2: Pure-geometry Catmull-Rom smooth lipid bilayer membranes, cadherin adhesion bridges,
// real cytoskeletal actin-myosin tether filaments, and real coiled DNA chromatin polymer strands.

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
@group(0) @binding(3) var<storage, read> particles: array<Particle>;
@group(0) @binding(4) var<storage, read> part_alloc: array<u32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,     // x = along segment (0..1), y = across ribbon (-1..1)
    @location(1) kind_code: f32,    // 0 = lipid membrane, 1 = cadherin bridge, 2 = actin fiber, 3 = DNA polymer
    @location(2) intensity: f32,
    @location(3) z_depth: f32,
    @location(4) extra: f32,        // pore highlight / selected glow
}

fn world_to_clip(wp: vec2<f32>) -> vec4<f32> {
    let rel = (wp - cam.center) * cam.zoom;
    let ndc = vec2<f32>(rel.x / (cam.viewport.x * 0.5), -rel.y / (cam.viewport.y * 0.5));
    return vec4<f32>(ndc, 0.0, 1.0);
}

fn catmull_rom(p0: vec2<f32>, p1: vec2<f32>, p2: vec2<f32>, p3: vec2<f32>, t: f32) -> vec2<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return 0.5 * (
        (2.0 * p1) +
        (-p0 + p2) * t +
        (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 +
        (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    );
}

fn catmull_rom_deriv(p0: vec2<f32>, p1: vec2<f32>, p2: vec2<f32>, p3: vec2<f32>, t: f32) -> vec2<f32> {
    let t2 = t * t;
    return 0.5 * (
        (-p0 + p2) +
        (4.0 * p0 - 10.0 * p1 + 8.0 * p2 - 2.0 * p3) * t +
        (-3.0 * p0 + 9.0 * p1 - 9.0 * p2 + 3.0 * p3) * t2
    );
}

// Entry 1: Smooth subdivided lipid bilayer membrane spline (4 curved sub-segments per edge = 24 verts/instance)
// plus 1 extra quad (verts 24..29) for cadherin adhesion bridge if adhered!
@vertex
fn vs_membrane(
    @builtin(vertex_index) vidx: u32,
    @builtin(instance_index) vid: u32,
) -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.kind_code = 0.0;
    out.intensity = 0.0;
    out.z_depth = 0.5;
    out.extra = 0.0;

    if (vid >= TOTAL_VERTS) { return out; }
    let v = verts[vid];
    if (v.cell_id >= MAX_CELLS) { return out; }
    let cid = v.cell_id;
    let c = cells[cid];
    if (c.alive != 1u && c.alive != 2u) { return out; }
    let n = c.ring_n;
    if (v.local_idx >= n) { return out; }

    let base_v = cid * MAX_VERTS;
    let k = v.local_idx;
    let sub = vidx / 6u;
    let corner = vidx % 6u;

    // Quad corners: 0=(0,-1), 1=(1,-1), 2=(1,1), 3=(0,-1), 4=(1,1), 5=(0,1)
    var qx = 0.0;
    var qy = -1.0;
    if (corner == 1u) { qx = 1.0; qy = -1.0; }
    else if (corner == 2u) { qx = 1.0; qy = 1.0; }
    else if (corner == 4u) { qx = 1.0; qy = 1.0; }
    else if (corner == 5u) { qx = 0.0; qy = 1.0; }

    // Sub-quad 4 = Cadherin intercellular adhesion cross-bridge!
    if (sub == 4u) {
        if (v.adhesion_partner == INVALID_ID || v.adhesion_partner >= TOTAL_VERTS) { return out; }
        let ov = verts[v.adhesion_partner];
        if (ov.cell_id >= MAX_CELLS || ov.cell_id <= cid) { return out; } // draw once per pair
        let diff = ov.pos - v.pos;
        let len = length(diff);
        if (len < 0.2 || len > 5.5) { return out; }
        let tang = diff / len;
        let perp = vec2<f32>(-tang.y, tang.x);
        let half_w = max(0.32, 0.9 / max(cam.zoom, 0.35));
        let wp = mix(v.pos, ov.pos, qx) + perp * (qy * half_w);
        out.clip_pos = world_to_clip(wp);
        out.uv = vec2<f32>(qx, qy);
        out.kind_code = 1.0;
        out.intensity = 0.65;
        out.z_depth = c.z_depth;
        return out;
    }

    // Sub-quads 0..3 = smooth Catmull-Rom cubic spline segment of the lipid bilayer
    let km = (k + n - 1u) % n;
    let kp = (k + 1u) % n;
    let kp2 = (k + 2u) % n;

    let p0 = verts[base_v + km].pos;
    let p1 = v.pos;
    let p2 = verts[base_v + kp].pos;
    let p3 = verts[base_v + kp2].pos;

    let t0 = f32(sub) * 0.25;
    let t1 = f32(sub + 1u) * 0.25;
    let a = catmull_rom(p0, p1, p2, p3, t0);
    let b = catmull_rom(p0, p1, p2, p3, t1);
    let da = catmull_rom_deriv(p0, p1, p2, p3, t0);
    let db = catmull_rom_deriv(p0, p1, p2, p3, t1);
    let la = length(da);
    let lb = length(db);
    if (la < 1e-4 || lb < 1e-4) { return out; }
    let ta = da / la;
    let tb = db / lb;
    let perp_a = vec2<f32>(-ta.y, ta.x);
    let perp_b = vec2<f32>(-tb.y, tb.x);

    // Physical diffraction-limited membrane width (silky continuous mitered ribbon, ZERO overlap seams!)
    let stiff = clamp(c.dna_mech.y, 0.15, 1.0);
    let phys_w = 0.36 + stiff * 0.18;
    let min_px_w = 1.25 / max(cam.zoom, 0.25);
    let half_w = max(phys_w, min_px_w);

    let pt = select(a, b, qx > 0.5);
    let perp = select(perp_a, perp_b, qx > 0.5);
    let wp = pt + perp * (qy * half_w);
    out.clip_pos = world_to_clip(wp);
    out.uv = vec2<f32>(mix(t0, t1, qx), qy);
    out.kind_code = 0.0;
    out.intensity = 0.72 + stiff * 0.28;
    out.z_depth = c.z_depth;

    var ex = 0.0;
    if (v.pore_flag >= 0.5 && sub == 0u) { ex = 0.55; }
    if (cid == cam.selected_cell) { ex = 1.0; }
    else if (cam.selected_lineage != INVALID_ID && c.lineage_id == cam.selected_lineage) { ex = max(ex, 0.65); }
    out.extra = ex;
    return out;
}

// Entry 2: Real physical cytoskeletal actin-myosin fibers & coiled DNA chromatin polymer links!
@vertex
fn vs_filaments(
    @builtin(vertex_index) vidx: u32,
    @builtin(instance_index) pid: u32,
) -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.kind_code = 2.0;
    out.intensity = 0.0;
    out.z_depth = 0.5;
    out.extra = 0.0;

    if (pid >= MAX_PARTICLES) { return out; }
    if (part_alloc[pid] != 1u) { return out; }
    let p = particles[pid];
    if (p.host_cell >= MAX_CELLS) { return out; }
    let c = cells[p.host_cell];
    if (c.alive != 1u && c.alive != 2u) { return out; }

    var p_start = p.pos;
    var p_end = p.pos;
    var kind_code = 2.0;
    var inten = 0.6;
    var half_w = 0.24;

    if (p.kind == KIND_FIBER) {
        let k = p.link_idx % max(c.ring_n, 1u);
        p_end = verts[p.host_cell * MAX_VERTS + k].pos;
        kind_code = 2.0;
        inten = 0.45 + p.aux * 0.45;
        half_w = max(0.24, 0.75 / max(cam.zoom, 0.4));
    } else if (p.kind == KIND_DNA) {
        if (p.link_idx >= MAX_PARTICLES) { return out; }
        let np = particles[p.link_idx];
        if (np.kind != KIND_DNA || np.host_cell != p.host_cell || np.flags != p.flags) { return out; }
        p_end = np.pos;
        kind_code = 3.0;
        inten = 0.78;
        half_w = max(0.32, 0.85 / max(cam.zoom, 0.4));
    } else {
        return out;
    }

    let diff = p_end - p_start;
    let len = length(diff);
    if (len < 0.1 || len > 18.0) { return out; }
    let tang = diff / len;
    let perp = vec2<f32>(-tang.y, tang.x);

    var qx = 0.0;
    var qy = -1.0;
    if (vidx == 1u) { qx = 1.0; qy = -1.0; }
    else if (vidx == 2u) { qx = 1.0; qy = 1.0; }
    else if (vidx == 4u) { qx = 1.0; qy = 1.0; }
    else if (vidx == 5u) { qx = 0.0; qy = 1.0; }

    let wp = mix(p_start, p_end, qx) + perp * (qy * half_w);
    out.clip_pos = world_to_clip(wp);
    out.uv = vec2<f32>(qx, qy);
    out.kind_code = kind_code;
    out.intensity = inten;
    out.z_depth = clamp(c.z_depth + p.z_offset * 0.1, 0.0, 1.0);
    return out;
}

struct FsOut {
    @location(0) optical: vec4<f32>,
    @location(1) albedo: vec4<f32>,
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let ay = abs(in.uv.y);
    let profile = exp(-ay * ay * 3.8);
    let dof_blur = clamp(abs(in.z_depth - 0.5) * 1.85, 0.0, 1.0);

    var phase_h = 0.0;
    var scatter = 0.0;
    var col = vec3<f32>(0.86, 0.88, 0.87);
    var w = 0.0;

    if (in.kind_code < 0.5) {
        // Real lipid bilayer membrane: crisp double-walled optical rim!
        // Subtle bilayer double-peak at high zoom (inner & outer lipid leaflets!)
        let leaflet = 0.72 + 0.28 * cos(ay * 4.2);
        let rim = profile * leaflet * in.intensity;
        phase_h = rim * 0.42;
        scatter = rim * (0.95 + in.extra * 0.35);
        col = mix(vec3<f32>(0.82, 0.85, 0.84), vec3<f32>(0.62, 0.86, 0.98), step(0.8, in.extra) * 0.65);
        // Subtle transporter pore density dimple on active pore beads
        if (in.extra > 0.4 && in.extra < 0.7 && in.uv.x < 0.22) {
            let pore_dot = exp(-pow((in.uv.x - 0.08) * 12.0, 2.0)) * profile;
            phase_h += pore_dot * 0.22;
            scatter += pore_dot * 0.35;
        }
        w = rim * 0.62;
    } else if (in.kind_code < 1.5) {
        // Cadherin intercellular adhesion cross-bridge
        let mid_fade = sin(in.uv.x * PI);
        let br = profile * (0.45 + 0.55 * mid_fade) * in.intensity;
        phase_h = br * 0.18;
        scatter = br * 0.52;
        col = vec3<f32>(0.76, 0.82, 0.80);
        w = br * 0.38;
    } else if (in.kind_code < 2.5) {
        // Real actin-myosin cytoskeletal tension filament
        let taper = 0.55 + 0.45 * sin(in.uv.x * PI);
        let fib = profile * taper * in.intensity;
        phase_h = fib * 0.16;
        scatter = fib * 0.42;
        col = vec3<f32>(0.66, 0.45, 0.44);
        w = fib * 0.42;
    } else {
        // Real coiled DNA chromatin polymer backbone
        let dna = profile * in.intensity;
        phase_h = dna * 0.24;
        scatter = dna * 0.55;
        col = vec3<f32>(0.50, 0.58, 0.72);
        w = dna * 0.52;
    }

    var out: FsOut;
    out.optical = vec4<f32>(phase_h, scatter, dof_blur * w, w * 0.25);
    out.albedo = vec4<f32>(col * w, w);
    return out;
}
