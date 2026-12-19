// Pass 3: Real physically simulated sub-cellular organelles, fibers, chromatin, ATP & water molecules
// rendered with authentic UNSTAINED OPTICAL MICROSCOPY refraction (translucent glass/lipid/chlorophyll
// rather than opaque colored Skittles confetti!).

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

    let h_sz = rand01(pid * 2654435761u + 17u);
    let sz_var = 0.76 + h_sz * 0.48;
    var aspect = 1.0;
    let rot_ang = p.phase;

    if (p.kind == KIND_MONOMER) {
        rad = 0.34 * sz_var;
    } else if (p.kind == KIND_ORGANIC) {
        rad = 0.70 * sz_var;
        aspect = 1.32;
    } else if (p.kind == KIND_ATP) {
        rad = 0.40;
    } else if (p.kind == KIND_PIGMENT) {
        rad = 1.15 * sz_var; // Translucent olive thylakoid ellipsoid
        aspect = 1.42;
    } else if (p.kind == KIND_ENZYME) {
        rad = 0.96 * sz_var; // Refractive translucent secretory/digestive droplet
        aspect = 1.10;
    } else if (p.kind == KIND_FIBER) {
        rad = 0.55 * sz_var; // Fine actin-myosin cortical motor complex
        aspect = 1.25;
    } else if (p.kind == KIND_DNA) {
        // Wider soft nucleoid chromatin halo so adjacent DNA beads merge into a coherent translucent nucleus!
        rad = 1.55 * (0.88 + h_sz * 0.24);
        aspect = 1.15;
    }

    if (is_free > 0.5 && cam.zoom < 1.1) {
        if (p.kind == KIND_MONOMER && (pid & 3u) != 0u) { return out; }
    }

    let dof_blur = clamp(abs(z_d - 0.5) * 1.85, 0.0, 1.0);
    let min_px = select(1.05, 0.75, is_free > 0.5) / max(cam.zoom, 0.28);
    let draw_r = max(rad * (1.0 + dof_blur * 0.30), min_px);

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
    let soft_fall = exp(-r2 * 2.6);
    let rim = smoothstep(0.42, 0.88, r) * (1.0 - smoothstep(0.88, 1.0, r));
    let dof_blur = clamp(abs(in.z_depth - 0.5) * 1.85, 0.0, 1.0);
    let focus_w = 1.0 - dof_blur * 0.45;

    let kind = u32(round(in.kind_f));
    var col = vec3<f32>(0.76, 0.79, 0.78);
    var phase_h = 0.0;
    var scatter = 0.0;
    var w = 0.0;

    if (kind == KIND_MONOMER) {
        // Ultra-subtle dissolved crystalline water speck
        col = vec3<f32>(0.72, 0.78, 0.80);
        let f_scale = select(0.48, 0.24, in.is_free > 0.5);
        phase_h = soft_fall * 0.12 * f_scale;
        scatter = soft_fall * 0.24 * f_scale * focus_w;
        w = soft_fall * 0.22 * f_scale;
    } else if (kind == KIND_ORGANIC) {
        // Translucent wispy organic lipid/protein floc debris
        col = vec3<f32>(0.68, 0.60, 0.46);
        let f_scale = select(0.70, 0.46, in.is_free > 0.5);
        phase_h = soft_fall * 0.24 * f_scale;
        scatter = (soft_fall * 0.22 + rim * 0.34) * f_scale * focus_w;
        w = soft_fall * 0.44 * f_scale;
    } else if (kind == KIND_ATP) {
        // Delicate warm-ivory micro-vesicle / ATP shuttle sparkle
        let core = exp(-r2 * 5.2);
        col = vec3<f32>(0.93, 0.91, 0.80);
        phase_h = core * 0.12;
        scatter = core * (0.48 + in.aux * 0.30) * focus_w;
        w = core * 0.38;
    } else if (kind == KIND_PIGMENT) {
        // Natural muted olive-chlorophyll translucent thylakoid ellipsoid (refractive rim + soft body!)
        col = mix(vec3<f32>(0.30, 0.46, 0.25), vec3<f32>(0.44, 0.58, 0.36), dome * 0.5 + in.aux * 0.25);
        phase_h = dome * 0.42;
        scatter = (soft_fall * 0.16 + rim * 0.48) * focus_w;
        w = (soft_fall * 0.58 + rim * 0.22);
    } else if (kind == KIND_ENZYME) {
        // Translucent warm-ivory/amber refractive secretory vesicle (bright refractive shell, clear center!)
        col = mix(vec3<f32>(0.74, 0.65, 0.48), vec3<f32>(0.86, 0.80, 0.68), rim * 0.6);
        phase_h = dome * 0.36;
        scatter = (soft_fall * 0.14 + rim * 0.56) * focus_w;
        w = (soft_fall * 0.36 + rim * 0.34);
    } else if (kind == KIND_FIBER) {
        // Subtle silvery-warm cortical actin-myosin anchor node
        col = vec3<f32>(0.78, 0.73, 0.70);
        phase_h = soft_fall * 0.24;
        scatter = (soft_fall * 0.22 + rim * 0.36) * focus_w;
        w = soft_fall * 0.42;
    } else if (kind == KIND_DNA) {
        // Coherent translucent refractive nucleoid/chromatin cloud + denser inner nucleosome core!
        let halo = exp(-r2 * 2.2);
        let core = exp(-r2 * 10.0);
        col = mix(vec3<f32>(0.68, 0.73, 0.78), vec3<f32>(0.54, 0.60, 0.69), core * 0.65);
        phase_h = halo * 0.28 + core * 0.22;
        scatter = (halo * 0.14 + core * 0.32) * focus_w;
        w = halo * 0.36 + core * 0.34;
    }

    var out: FsOut;
    out.optical = vec4<f32>(phase_h, scatter, dof_blur * w, w * 0.15);
    out.albedo = vec4<f32>(col * w, w);
    return out;
}
