// Pass 2: Real Physical Cortical Spectrin-Actin Cytoskeleton Mesh & Fibrinogen Rouleaux Bridges.
// Visible when zooming into an RBC: shows the elastic cortical mesh lining the inner lipid wall!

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
@group(0) @binding(3) var<storage, read> mols: array<Molecule>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) kind_code: f32, // 0 = fibrinogen rouleaux link, 1 = spectrin-actin tether
    @location(2) intensity: f32,
}

fn world_to_clip(wp: vec2<f32>) -> vec4<f32> {
    let rel = (wp - cam.center) * cam.zoom;
    let ndc = vec2<f32>(rel.x / (cam.viewport.x * 0.5), -rel.y / (cam.viewport.y * 0.5));
    return vec4<f32>(ndc, 0.0, 1.0);
}

@vertex
fn vs_bridges(
    @builtin(vertex_index) vidx: u32,
    @builtin(instance_index) vid: u32,
) -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.kind_code = 0.0;
    out.intensity = 0.0;

    if (vid >= TOTAL_VERTS || cam.zoom < 1.2) { return out; }
    let v = verts[vid];
    if (v.cell_id >= MAX_CELLS || v.adhesion_partner == INVALID_ID || v.adhesion_partner >= TOTAL_VERTS) { return out; }
    let c = cells[v.cell_id];
    if (c.alive != 1u || v.local_idx >= c.ring_n) { return out; }

    let ov = verts[v.adhesion_partner];
    if (ov.cell_id >= MAX_CELLS || ov.cell_id <= v.cell_id) { return out; }
    let diff = ov.pos - v.pos;
    let len = length(diff);
    if (len < 0.2 || len > 5.0) { return out; }
    let tang = diff / len;
    let perp = vec2<f32>(-tang.y, tang.x);

    var qx = 0.0; var qy = -1.0;
    if (vidx == 1u) { qx = 1.0; qy = -1.0; }
    else if (vidx == 2u || vidx == 4u) { qx = 1.0; qy = 1.0; }
    else if (vidx == 5u) { qx = 0.0; qy = 1.0; }

    let half_w = max(0.18, 0.6 / max(cam.zoom, 0.5));
    out.clip_pos = world_to_clip(mix(v.pos, ov.pos, qx) + perp * (qy * half_w));
    out.uv = vec2<f32>(qx, qy);
    out.kind_code = 0.0;
    out.intensity = 0.30;
    return out;
}

@vertex
fn vs_spectrin(
    @builtin(vertex_index) vidx: u32,
    @builtin(instance_index) pid: u32,
) -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.kind_code = 1.0;
    out.intensity = 0.0;

    if (pid >= MAX_PARTICLES || cam.zoom < 1.6) { return out; }
    let m = mols[pid];
    if (m.kind != KIND_SPECTRIN || m.host_cell >= MAX_CELLS) { return out; }
    let c = cells[m.host_cell];
    if (c.alive != 1u) { return out; }

    let sub = vidx / 6u; // 0 = radial tether to lipid wall, 1 = cortical ring link to next spectrin node!
    let corner = vidx % 6u;
    let k = m.link_idx % max(c.ring_n, 1u);
    var p_end = verts[m.host_cell * MAX_VERTS + k].pos;
    if (sub == 1u) {
        let kn = (k + 3u) % max(c.ring_n, 1u);
        p_end = verts[m.host_cell * MAX_VERTS + kn].pos - verts[m.host_cell * MAX_VERTS + kn].normal * 1.65;
    }

    let diff = p_end - m.pos;
    let len = length(diff);
    if (len < 0.1 || len > 12.0) { return out; }
    let tang = diff / len;
    let perp = vec2<f32>(-tang.y, tang.x);

    var qx = 0.0; var qy = -1.0;
    if (corner == 1u) { qx = 1.0; qy = -1.0; }
    else if (corner == 2u || corner == 4u) { qx = 1.0; qy = 1.0; }
    else if (corner == 5u) { qx = 0.0; qy = 1.0; }

    let half_w = max(0.16, 0.55 / max(cam.zoom, 0.5));
    out.clip_pos = world_to_clip(mix(m.pos, p_end, qx) + perp * (qy * half_w));
    out.uv = vec2<f32>(qx, qy);
    out.kind_code = 1.0;
    out.intensity = 0.35 + m.energy * 0.35;
    return out;
}

struct FsOut {
    @location(0) geom_buf: vec4<f32>,
    @location(1) color_buf: vec4<f32>,
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let ay = abs(in.uv.y);
    let prof = exp(-ay * ay * 4.0) * in.intensity;
    let col = select(vec3<f32>(0.76, 0.72, 0.68), vec3<f32>(0.92, 0.78, 0.72), in.kind_code > 0.5);
    let w = prof * 0.45;
    var out: FsOut;
    out.geom_buf = vec4<f32>(prof * 0.15, prof * 0.45, 0.0, 0.0);
    out.color_buf = vec4<f32>(col * w, w);
    return out;
}
