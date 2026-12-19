// Pass 3: Real physically simulated sub-cellular organelles, fibers, DNA beads, ATP packets,
// and free water monomers / organic debris rendered at their exact physical positions.
// ZERO fake shader noise — every dot/vesicle you see is a real simulated entity!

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
@group(0) @binding(2) var<storage, read> particles: array<Particle>;
@group(0) @binding(3) var<storage, read> part_alloc: array<u32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) kind_f: f32,
    @location(2) aux: f32,
    @location(3) z_depth: f32,
    @location(4) is_free: f32,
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
    out.aux = 0.0;
    out.z_depth = 0.5;
    out.is_free = 0.0;

    if (pid >= MAX_PARTICLES) { return out; }
    let st = part_alloc[pid];
    if (st != 1u && st != 2u) { return out; }
    let p = particles[pid];
    if (p.kind == KIND_EMPTY) { return out; }

    var rad = 0.55;
    var z_d = 0.5;
    var is_free = 0.0;

    if (p.host_cell < MAX_CELLS) {
        z_d = clamp(cells[p.host_cell].z_depth + p.z_offset * 0.08, 0.0, 1.0);
    } else {
        z_d = clamp(0.15 + p.z_offset * 0.7, 0.0, 1.0);
        is_free = 1.0;
    }

    // True relative biophysical scale + subtle organic size/aspect variation per physical particle
    let h_sz = rand01(pid * 2654435761u + 17u);
    let sz_var = 0.78 + h_sz * 0.44;
    var aspect = 1.0;
    var rot_ang = p.phase;

    if (p.kind == KIND_MONOMER) {
        rad = 0.36 * sz_var;
    } else if (p.kind == KIND_ORGANIC) {
        rad = 0.66 * sz_var;
        aspect = 1.28; // irregular organic lipid/peptide floc flecks
    } else if (p.kind == KIND_ATP) {
        rad = 0.44;
    } else if (p.kind == KIND_PIGMENT) {
        rad = 1.08 * sz_var; // organic oval chloroplast / thylakoid complexes
        aspect = 1.36;
    } else if (p.kind == KIND_ENZYME) {
        rad = 0.92 * sz_var; // translucent digestive enzyme vesicles
        aspect = 1.12;
    } else if (p.kind == KIND_FIBER) {
        rad = 0.62 * sz_var; // compact actin-myosin motor anchor
        aspect = 1.25;
    } else if (p.kind == KIND_DNA) {
        rad = 0.68 * (0.85 + h_sz * 0.30); // chromatin nucleosome bead along polymer fiber
        aspect = 1.18;
    }

    // At macro zoom, keep free dust subtle so cells & tissues dominate cleanly
    if (is_free > 0.5 && cam.zoom < 1.1) {
        if (p.kind == KIND_MONOMER && (pid & 3u) != 0u) { return out; }
    }

    let dof_blur = clamp(abs(z_d - 0.5) * 1.85, 0.0, 1.0);
    let min_px = select(1.10, 0.80, is_free > 0.5) / max(cam.zoom, 0.28);
    let draw_r = max(rad * (1.0 + dof_blur * 0.25), min_px);

    var q = vec2<f32>(-1.0, -1.0);
    if (vidx == 1u) { q = vec2<f32>(1.0, -1.0); }
    else if (vidx == 2u) { q = vec2<f32>(1.0, 1.0); }
    else if (vidx == 4u) { q = vec2<f32>(1.0, 1.0); }
    else if (vidx == 5u) { q = vec2<f32>(-1.0, 1.0); }

    let ca = cos(rot_ang);
    let sa = sin(rot_ang);
    let scaled_q = vec2<f32>(q.x * aspect, q.y / sqrt(aspect));
    let rot_q = vec2<f32>(scaled_q.x * ca - scaled_q.y * sa, scaled_q.x * sa + scaled_q.y * ca);

    out.clip_pos = world_to_clip(p.pos + rot_q * draw_r);
    out.local_uv = q;
    out.kind_f = f32(p.kind);
    out.aux = p.aux;
    out.z_depth = z_d;
    out.is_free = is_free;
    return out;
}

struct FsOut {
    @location(0) optical: vec4<f32>,
    @location(1) albedo: vec4<f32>,
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let r2 = dot(in.local_uv, in.local_uv);
    if (r2 > 1.0) { discard; }
    let r = sqrt(r2);
    let dome = sqrt(max(0.0, 1.0 - r2));
    let rim = smoothstep(0.45, 0.92, r) * (1.0 - smoothstep(0.92, 1.0, r));
    let dof_blur = clamp(abs(in.z_depth - 0.5) * 1.85, 0.0, 1.0);
    let focus_w = 1.0 - dof_blur * 0.45;

    let kind = u32(round(in.kind_f));
    var col = vec3<f32>(0.7, 0.72, 0.74);
    var phase_h = 0.0;
    var scatter = 0.0;
    var w = 0.0;

    if (kind == KIND_MONOMER) {
        // Tiny translucent dissolved carbon/mineral dust speck
        col = vec3<f32>(0.68, 0.76, 0.80);
        let f_scale = select(0.55, 0.28, in.is_free > 0.5);
        phase_h = dome * 0.14 * f_scale;
        scatter = dome * 0.26 * f_scale * focus_w;
        w = dome * 0.25 * f_scale;
    } else if (kind == KIND_ORGANIC) {
        // Warm translucent amber organic floc debris
        col = vec3<f32>(0.62, 0.48, 0.28);
        let f_scale = select(0.85, 0.52, in.is_free > 0.5);
        phase_h = dome * 0.28 * f_scale;
        scatter = (dome * 0.35 + rim * 0.35) * f_scale * focus_w;
        w = dome * 0.55 * f_scale;
    } else if (kind == KIND_ATP) {
        // Pinpoint luminous pearl-gold chemical energy packet
        let core = exp(-r2 * 4.5);
        col = vec3<f32>(0.98, 0.88, 0.54);
        phase_h = core * 0.18;
        scatter = core * (0.75 + in.aux * 0.45);
        w = core * 0.65;
    } else if (kind == KIND_PIGMENT) {
        // Natural olive-green chlorophyll thylakoid granule (refractive translucent ellipsoid)
        col = mix(vec3<f32>(0.20, 0.42, 0.18), vec3<f32>(0.34, 0.56, 0.26), dome * 0.6 + in.aux * 0.3);
        phase_h = dome * 0.48;
        scatter = (dome * 0.28 + rim * 0.62) * focus_w;
        w = dome * 0.88;
    } else if (kind == KIND_ENZYME) {
        // Translucent warm amber digestive enzyme vesicle
        col = mix(vec3<f32>(0.66, 0.44, 0.18), vec3<f32>(0.82, 0.62, 0.30), dome * 0.7);
        phase_h = dome * 0.44;
        scatter = (dome * 0.30 + rim * 0.68) * focus_w;
        w = dome * 0.82;
    } else if (kind == KIND_FIBER) {
        // Rose-silver contractile actin-myosin motor complex
        col = mix(vec3<f32>(0.66, 0.40, 0.42), vec3<f32>(0.82, 0.58, 0.58), in.aux * 0.5);
        phase_h = dome * 0.34;
        scatter = (dome * 0.32 + rim * 0.58) * focus_w;
        w = dome * 0.72;
    } else if (kind == KIND_DNA) {
        // Refractive cool slate-violet chromatin nucleosome bead
        col = vec3<f32>(0.42, 0.50, 0.68);
        phase_h = dome * 0.42;
        scatter = (dome * 0.36 + rim * 0.55) * focus_w;
        w = dome * 0.78;
    }

    var out: FsOut;
    out.optical = vec4<f32>(phase_h, scatter, dof_blur * w, w * 0.15);
    out.albedo = vec4<f32>(col * w, w);
    return out;
}
