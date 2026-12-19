// Pass 2: Delicate intracellular cytoskeletal actin-myosin tether filaments,
// coiled DNA chromatin polymer backbone, and subtle intercellular cadherin bridges.
// (Main lipid bilayer membrane is now rendered seamlessly by exact polygon-SDF in Pass 1!)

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
    @location(0) uv: vec2<f32>,
    @location(1) kind_code: f32, // 1 = cadherin bridge, 2 = actin-myosin fiber, 3 = DNA chromatin strand
    @location(2) intensity: f32,
    @location(3) z_depth: f32,
}

fn world_to_clip(wp: vec2<f32>) -> vec4<f32> {
    let rel = (wp - cam.center) * cam.zoom;
    let ndc = vec2<f32>(rel.x / (cam.viewport.x * 0.5), -rel.y / (cam.viewport.y * 0.5));
    return vec4<f32>(ndc, 0.0, 1.0);
}

// Entry 1: Delicate cadherin intercellular adhesion bridges between docked membranes
@vertex
fn vs_bridges(
    @builtin(vertex_index) vidx: u32,
    @builtin(instance_index) vid: u32,
) -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.kind_code = 1.0;
    out.intensity = 0.0;
    out.z_depth = 0.5;

    if (vid >= TOTAL_VERTS) { return out; }
    let v = verts[vid];
    if (v.cell_id >= MAX_CELLS) { return out; }
    if (v.adhesion_partner == INVALID_ID || v.adhesion_partner >= TOTAL_VERTS) { return out; }
    let cid = v.cell_id;
    let c = cells[cid];
    if (c.alive != 1u && c.alive != 2u) { return out; }
    if (v.local_idx >= c.ring_n) { return out; }

    let ov = verts[v.adhesion_partner];
    if (ov.cell_id >= MAX_CELLS || ov.cell_id <= cid) { return out; }
    let diff = ov.pos - v.pos;
    let len = length(diff);
    if (len < 0.2 || len > 5.2) { return out; }
    let tang = diff / len;
    let perp = vec2<f32>(-tang.y, tang.x);

    var qx = 0.0;
    var qy = -1.0;
    if (vidx == 1u) { qx = 1.0; qy = -1.0; }
    else if (vidx == 2u) { qx = 1.0; qy = 1.0; }
    else if (vidx == 4u) { qx = 1.0; qy = 1.0; }
    else if (vidx == 5u) { qx = 0.0; qy = 1.0; }

    let half_w = max(0.24, 0.72 / max(cam.zoom, 0.35));
    let wp = mix(v.pos, ov.pos, qx) + perp * (qy * half_w);
    out.clip_pos = world_to_clip(wp);
    out.uv = vec2<f32>(qx, qy);
    out.kind_code = 1.0;
    out.intensity = 0.34;
    out.z_depth = c.z_depth;
    return out;
}

// Entry 2: Real cytoskeletal actin-myosin fibers & coiled DNA chromatin polymer backbone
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

    if (pid >= MAX_PARTICLES) { return out; }
    if (part_alloc[pid] != 1u) { return out; }
    let p = particles[pid];
    if (p.host_cell >= MAX_CELLS) { return out; }
    let c = cells[p.host_cell];
    if (c.alive != 1u && c.alive != 2u) { return out; }

    var p_start = p.pos;
    var p_end = p.pos;
    var kind_code = 2.0;
    var inten = 0.45;
    var half_w = 0.22;

    if (p.kind == KIND_FIBER) {
        let k = p.link_idx % max(c.ring_n, 1u);
        p_end = verts[p.host_cell * MAX_VERTS + k].pos;
        kind_code = 2.0;
        inten = 0.32 + p.aux * 0.28;
        half_w = max(0.20, 0.65 / max(cam.zoom, 0.4));
    } else if (p.kind == KIND_DNA) {
        if (p.link_idx >= MAX_PARTICLES) { return out; }
        let np = particles[p.link_idx];
        if (np.kind != KIND_DNA || np.host_cell != p.host_cell || np.flags != p.flags) { return out; }
        p_end = np.pos;
        kind_code = 3.0;
        inten = 0.58;
        half_w = max(0.45, 0.95 / max(cam.zoom, 0.4));
    } else {
        return out;
    }

    let diff = p_end - p_start;
    let len = length(diff);
    if (len < 0.1 || len > 16.0) { return out; }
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
    let profile = exp(-ay * ay * 3.6);
    let dof_blur = clamp(abs(in.z_depth - 0.5) * 1.85, 0.0, 1.0);
    let focus_w = 1.0 - dof_blur * 0.4;

    var phase_h = 0.0;
    var scatter = 0.0;
    var col = vec3<f32>(0.78, 0.82, 0.82);
    var w = 0.0;

    if (in.kind_code < 1.5) {
        // Subtle translucent cadherin bridge
        let mid_fade = sin(in.uv.x * PI);
        let br = profile * (0.4 + 0.6 * mid_fade) * in.intensity * focus_w;
        phase_h = br * 0.12;
        scatter = br * 0.34;
        col = vec3<f32>(0.76, 0.80, 0.79);
        w = br * 0.24;
    } else if (in.kind_code < 2.5) {
        // Delicate translucent silvery-warm actin-myosin cytoskeletal filament
        let taper = 0.45 + 0.55 * sin(in.uv.x * PI);
        let fib = profile * taper * in.intensity * focus_w;
        phase_h = fib * 0.14;
        scatter = fib * 0.36;
        col = vec3<f32>(0.76, 0.71, 0.68);
        w = fib * 0.32;
    } else {
        // Translucent refractive chromatin polymer ribbon inside nucleoid
        let dna = profile * in.intensity * focus_w;
        phase_h = dna * 0.24;
        scatter = dna * 0.38;
        col = vec3<f32>(0.64, 0.69, 0.75);
        w = dna * 0.44;
    }

    var out: FsOut;
    out.optical = vec4<f32>(phase_h, scatter, dof_blur * w, w * 0.2);
    out.albedo = vec4<f32>(col * w, w);
    return out;
}
