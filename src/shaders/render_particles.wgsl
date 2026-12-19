// Pass 3: 62,400 Real Crowded Macromolecules (Hemoglobin Tetramers colored by live Hill-curve O2,
// Polymerized HbS Sickle Fibers, Cortical Spectrin Hubs, Darting ATP, Platelets & Plasma).
// Crisp direct physical rendering — ZERO fake blur, ZERO painted textures!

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
@group(0) @binding(2) var<storage, read> mols: array<Molecule>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) kind_f: f32,
    @location(2) o2_val: f32,
    @location(3) energy_val: f32,
    @location(4) poly_flag: f32,
}

fn world_to_clip(wp: vec2<f32>) -> vec4<f32> {
    let rel = (wp - cam.center) * cam.zoom;
    let ndc = vec2<f32>(rel.x / (cam.viewport.x * 0.5), -rel.y / (cam.viewport.y * 0.5));
    return vec4<f32>(ndc, 0.0, 1.0);
}

@vertex
fn vs_main(
    @builtin(vertex_index) vidx: u32,
    @builtin(instance_index) pid: u32,
) -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.local_uv = vec2<f32>(0.0);
    out.kind_f = 0.0;
    out.o2_val = 0.0;
    out.energy_val = 0.0;
    out.poly_flag = 0.0;

    if (pid >= MAX_PARTICLES) { return out; }
    let m = mols[pid];
    if (m.kind == KIND_EMPTY) { return out; }

    // At macro dish zoom, skip ultra-fine intracellular & plasma dust that is sub-pixel anyway
    // (ALWAYS draw spilled free hemoglobin plumes, platelets, and zoomed-in crowded hemoglobin!)
    let is_free = m.host_cell >= MAX_CELLS;
    if (cam.zoom < 1.15) {
        if (m.kind == KIND_PLASMA && (pid & 7u) != 0u) { return out; }
        if (!is_free && m.kind != KIND_HB) { return out; }
        if (!is_free && m.kind == KIND_HB && (pid & 3u) != 0u) { return out; }
    }

    let half_vw = (cam.viewport * 0.5) / max(cam.zoom, 0.05) + vec2<f32>(6.0);
    if (abs(m.pos.x - cam.center.x) > half_vw.x || abs(m.pos.y - cam.center.y) > half_vw.y) {
        return out;
    }

    let is_poly = (m.kind == KIND_HB) && ((m.flags & 1u) != 0u);
    var rad = m.radius;
    var aspect = 1.0;
    var rot_ang = m.phase;

    if (m.kind == KIND_HB) {
        rad = m.radius * 1.12; // Visibly dense ~35% crowded macromolecular packing!
        if (is_poly) {
            aspect = 1.85; // Polymerized HbS sickle fiber rod aligned along cell major axis!
            if (m.host_cell < MAX_CELLS) {
                let ax = cells[m.host_cell].shape.xy;
                rot_ang = atan2(ax.y, ax.x);
            }
        } else {
            aspect = 1.16; // Real globular hemoglobin tetramer
        }
    } else if (m.kind == KIND_PLATELET) {
        aspect = 1.32;
    }

    let min_px = select(0.95, 0.72, m.kind == KIND_PLASMA) / max(cam.zoom, 0.25);
    let draw_r = max(rad, min_px);

    var q = vec2<f32>(-1.0, -1.0);
    if (vidx == 1u) { q = vec2<f32>(1.0, -1.0); }
    else if (vidx == 2u || vidx == 4u) { q = vec2<f32>(1.0, 1.0); }
    else if (vidx == 5u) { q = vec2<f32>(-1.0, 1.0); }

    let ca = cos(rot_ang);
    let sa = sin(rot_ang);
    let sq = vec2<f32>(q.x * aspect, q.y / sqrt(aspect));
    let rq = vec2<f32>(sq.x * ca - sq.y * sa, sq.x * sa + sq.y * ca);

    out.clip_pos = world_to_clip(m.pos + rq * draw_r);
    out.local_uv = q;
    out.kind_f = f32(m.kind);
    out.o2_val = m.o2_bound;
    out.energy_val = m.energy;
    out.poly_flag = select(0.0, 1.0, is_poly);
    return out;
}

struct FsOut {
    @location(0) geom_buf: vec4<f32>,
    @location(1) color_buf: vec4<f32>,
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let r2 = dot(in.local_uv, in.local_uv);
    if (r2 > 1.0) { discard; }
    let r = sqrt(r2);
    let dome = sqrt(max(0.0, 1.0 - r2));
    let rim = smoothstep(0.48, 0.90, r) * (1.0 - smoothstep(0.90, 1.0, r));
    let kind = u32(round(in.kind_f));

    var col = vec3<f32>(0.8, 0.8, 0.8);
    var h = 0.0;
    var scat = 0.0;
    var w = 0.0;

    if (kind == KIND_HB) {
        // Real Hemoglobin Tetramer: smooth arterial scarlet (oxy) <-> venous burgundy-purple (deoxy)!
        let oxy = vec3<f32>(0.88, 0.16, 0.14);
        let deoxy = vec3<f32>(0.42, 0.08, 0.28);
        var hb_col = mix(deoxy, oxy, clamp(in.o2_val, 0.0, 1.0));
        // Polymerized HbS sickle fiber rods gleam slightly brighter violet-crimson so sickling is unmistakably clear!
        if (in.poly_flag > 0.5) {
            hb_col = mix(hb_col, vec3<f32>(0.72, 0.18, 0.48), 0.55);
        }
        // Subtle 3D specular molecular highlight on each globular tetramer!
        let spec = pow(max(0.0, 1.0 - length(in.local_uv + vec2<f32>(0.28, 0.28))), 3.0);
        col = hb_col * (0.72 + 0.38 * dome) + vec3<f32>(0.28, 0.14, 0.14) * spec;
        let zoom_vis = smoothstep(0.85, 2.8, cam.zoom);
        h = dome * (0.28 + 0.32 * zoom_vis);
        scat = (dome * 0.24 + rim * 0.52) * (0.35 + 0.65 * zoom_vis);
        w = dome * (0.45 + 0.50 * zoom_vis);
    } else if (kind == KIND_SPECTRIN) {
        // Cortical spectrin-actin junction hub
        col = mix(vec3<f32>(0.82, 0.72, 0.66), vec3<f32>(0.98, 0.90, 0.76), in.energy_val * 0.6);
        h = dome * 0.34;
        scat = dome * 0.32 + rim * 0.52;
        w = dome * 0.72;
    } else if (kind == KIND_ATP) {
        // Crisp tiny glycolytic ATP spark zipping through the crowded hemoglobin!
        let core = exp(-r2 * 4.2);
        col = vec3<f32>(0.98, 0.88, 0.44);
        h = core * 0.22;
        scat = core * (0.65 + in.energy_val * 0.45);
        w = core * 0.75;
    } else if (kind == KIND_PLATELET) {
        // Pale irregular refractile blood platelet fragment drifting in plasma
        let ang = atan2(in.local_uv.y, in.local_uv.x);
        let lim = 0.85 + 0.12 * sin(ang * 3.0 + in.energy_val * 6.0);
        if (r > lim) { discard; }
        let u = r / lim;
        let p_dome = sqrt(max(0.0, 1.0 - u * u));
        col = mix(vec3<f32>(0.68, 0.66, 0.76), vec3<f32>(0.84, 0.82, 0.90), p_dome * 0.6);
        h = p_dome * 0.38;
        scat = p_dome * 0.28 + rim * 0.55;
        w = p_dome * 0.68;
    } else {
        // Free plasma protein / glucose / chylomicron macromolecule (makes circular dish current visibly alive!)
        let core = exp(-r2 * 3.0);
        col = vec3<f32>(0.74, 0.78, 0.82);
        h = core * 0.14;
        scat = core * 0.26;
        w = core * 0.30;
    }

    var out: FsOut;
    out.geom_buf = vec4<f32>(h, scat, 0.0, w * 0.15);
    out.color_buf = vec4<f32>(col * w, w);
    return out;
}
