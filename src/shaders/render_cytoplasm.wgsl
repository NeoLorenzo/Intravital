// Pass 1: Pure-geometry translucent cytoplasm optical thickness splatting.
// Draws each cell's REAL flexing polygon fan (centroid, v_k, v_{k+1}) directly from GPU SSBO.
// ZERO fake procedural textures, ZERO hardcoded cell type colors!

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
    @location(0) radial_u: f32, // 0 at centroid, 1 at membrane wall
    @location(1) z_depth: f32,
    @location(2) solute_density: f32,
    @location(3) highlight: f32,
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
    out.radial_u = 1.0;
    out.z_depth = 0.5;
    out.solute_density = 0.0;
    out.highlight = 0.0;

    if (cid >= MAX_CELLS) { return out; }
    let c = cells[cid];
    if (c.alive != 1u && c.alive != 2u) { return out; }

    let tri_idx = vidx / 3u;
    let corner = vidx % 3u;
    if (tri_idx >= c.ring_n) { return out; }

    let base_v = cid * MAX_VERTS;
    let k0 = tri_idx;
    let k1 = (tri_idx + 1u) % c.ring_n;

    var wp = c.centroid;
    var u = 0.0;
    if (corner == 1u) {
        wp = verts[base_v + k0].pos;
        u = 1.0;
    } else if (corner == 2u) {
        wp = verts[base_v + k1].pos;
        u = 1.0;
    }

    out.clip_pos = world_to_clip(wp);
    out.radial_u = u;
    out.z_depth = c.z_depth;

    // Subtle real optical density from actual internal particle concentration (no arbitrary class tints!)
    let total_inside = f32(c.counts_a.x + c.counts_a.y + c.counts_a.z + c.counts_a.w + c.counts_b.y + c.counts_b.z);
    out.solute_density = clamp(total_inside / max(f32(c.ring_n) * 1.4, 8.0), 0.05, 1.0);

    var hl = 0.0;
    if (cid == cam.selected_cell) {
        hl = 1.0;
    } else if (cam.selected_lineage != INVALID_ID && c.lineage_id == cam.selected_lineage) {
        hl = 0.45;
    }
    out.highlight = hl;
    return out;
}

struct FsOut {
    @location(0) optical: vec4<f32>,
    @location(1) albedo: vec4<f32>,
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let u = clamp(in.radial_u, 0.0, 1.0);
    // Smooth 3D liquid-lens optical phase profile of a real flattened soft-body vesicle
    let dome = pow(max(0.0, 1.0 - u * u * 0.94), 0.58);
    let phase_h = (0.38 + in.solute_density * 0.24) * dome;
    // Slight cytoplasmic refractive scattering inside body
    let body_scatter = 0.06 * dome * (0.6 + in.solute_density * 0.6);
    let dof_blur = clamp(abs(in.z_depth - 0.5) * 1.85, 0.0, 1.0);

    // Crystal-clear neutral aqueous cytoplasm (tinted ONLY by real internal particles rendered in Pass 3!)
    let cyto_col = mix(vec3<f32>(0.93, 0.95, 0.94), vec3<f32>(0.84, 0.87, 0.84), in.solute_density * 0.6);
    let sel_tint = mix(cyto_col, vec3<f32>(0.72, 0.88, 0.96), in.highlight * 0.45);
    let w = (0.22 + in.solute_density * 0.16) * dome;

    var out: FsOut;
    out.optical = vec4<f32>(phase_h, body_scatter + in.highlight * 0.12, dof_blur * w, w);
    out.albedo = vec4<f32>(sel_tint * w, w);
    return out;
}
