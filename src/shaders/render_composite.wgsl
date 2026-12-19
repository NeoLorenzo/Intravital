// Master Wet-Mount Microscope Slide + Seamless Nanoscale Compositor!
// - Glass microscope slide & bevelled coverslip chamber (800 x 500 um, ZERO fake tiling!)
// - Exact multi-layer Beer-Lambert light transmission through overlapping 3D Evans-Fung RBCs!
// - 3 real microscopy optics modes: 0 = Brightfield + DIC, 1 = Phase Contrast, 2 = Darkfield
// - Seamless zoom straight inside any RBC into 1:1 330 mg/mL 5.5 nm Hemoglobin + 70 nm Spectrin mesh!

struct CameraUniforms {
    slide_cam_um: vec2<f32>,
    viewport: vec2<f32>,
    nano_cam_local_nm: vec2<f32>,
    slide_size_um: vec2<f32>,

    px_per_um: f32,
    nano_blend: f32,
    time: f32,
    optics_mode: u32,

    slide_oxygen: f32,
    hemolysis_frac: f32,
    tonicity: f32,
    selected_rbc: u32,

    nano_box_nm: f32,
    brush_pos_x: f32,
    brush_pos_y: f32,
    brush_rad_um: f32,

    brush_mode: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var tex_absorb: texture_2d<f32>;
@group(0) @binding(2) var tex_optics: texture_2d<f32>;
@group(0) @binding(3) var tex_nano: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vidx: u32) -> VsOut {
    var out: VsOut;
    let x = f32((vidx & 1u) << 2u) - 1.0;
    let y = f32((vidx & 2u) << 1u) - 1.0;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

fn load_abs(p: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
    return textureLoad(tex_absorb, clamp(p, vec2<i32>(0), dims - vec2<i32>(1)), 0);
}
fn load_opt(p: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
    return textureLoad(tex_optics, clamp(p, vec2<i32>(0), dims - vec2<i32>(1)), 0);
}
fn load_nano(p: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
    return textureLoad(tex_nano, clamp(p, vec2<i32>(0), dims - vec2<i32>(1)), 0);
}

fn spectrin_mesh_70nm(pos_nm: vec2<f32>) -> f32 {
    let scale = 70.0;
    let p = pos_nm / scale;
    let d0 = abs(fract(p.y + 0.5) - 0.5);
    let d1 = abs(fract(p.x * 0.8660254 + p.y * 0.5 + 0.5) - 0.5);
    let d2 = abs(fract(p.x * 0.8660254 - p.y * 0.5 + 0.5) - 0.5);
    let line_d = min(d0, min(d1, d2)) * scale;
    return exp(-pow(line_d / 2.6, 2.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(tex_absorb, 0));
    let px = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0), dims - vec2<i32>(1));

    let screen_rel = (in.uv - vec2<f32>(0.5)) * cam.viewport;
    let world_um = cam.slide_cam_um + screen_rel / max(cam.px_per_um, 1e-4);

    // Subtle Koehler condenser illumination falloff across the microscope field
    let vig_r2 = dot(in.uv - vec2<f32>(0.5), in.uv - vec2<f32>(0.5));
    let koehler = 1.0 - vig_r2 * 0.16;

    // Coverslip glass chamber boundary (rounded rectangle 800 x 500 um)
    let half_s = cam.slide_size_um * 0.5;
    let q_box = abs(world_um - half_s) - half_s + vec2<f32>(10.0);
    let sd_slide = length(max(q_box, vec2<f32>(0.0))) + min(max(q_box.x, q_box.y), 0.0) - 10.0;

    // -------------------------------------------------------------------------
    // 1. Background Plasma / Glass Slide Illumination
    // -------------------------------------------------------------------------
    let hemo = clamp(cam.hemolysis_frac * 1.3, 0.0, 0.85);
    var bg_col = vec3<f32>(0.955, 0.935, 0.885); // Warm brightfield wet-mount plasma
    if (cam.optics_mode == 0u) {
        // Brightfield + DIC: warm pale straw plasma (tints rosy-pink when RBCs hemolyze!)
        bg_col = mix(vec3<f32>(0.955, 0.935, 0.885), vec3<f32>(0.95, 0.72, 0.72), hemo) * koehler;
    } else if (cam.optics_mode == 1u) {
        // Phase Contrast: classic clinical silver-amber gray microscope condenser background!
        bg_col = mix(vec3<f32>(0.42, 0.44, 0.43), vec3<f32>(0.48, 0.36, 0.37), hemo * 0.6) * koehler;
    } else {
        // Darkfield: deep velvet black optical stage!
        bg_col = mix(vec3<f32>(0.014, 0.016, 0.022), vec3<f32>(0.09, 0.02, 0.025), hemo * 0.65);
    }

    // Outside the coverslip edge: borosilicate coverslip bevel + bare glass slide stage
    if (sd_slide > 0.0) {
        let bevel_w = 14.0;
        let glass_outer = select(vec3<f32>(0.82, 0.84, 0.86) * koehler, vec3<f32>(0.06, 0.07, 0.085), cam.optics_mode == 2u);
        let rim_hl = exp(-pow((sd_slide - 3.0) / 3.2, 2.0));
        let rim_sh = exp(-pow((sd_slide - 9.0) / 4.0, 2.0));
        var edge_col = mix(bg_col * 0.88, glass_outer, smoothstep(0.0, bevel_w, sd_slide));
        edge_col += vec3<f32>(0.18, 0.20, 0.22) * rim_hl;
        edge_col *= (1.0 - rim_sh * 0.16);
        return vec4<f32>(clamp(edge_col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    // Subtle capillary meniscus shadow right inside the coverslip perimeter
    let men_in = exp(-pow(abs(sd_slide) / 7.5, 2.0)) * 0.14;
    bg_col *= (1.0 - men_in);

    // -------------------------------------------------------------------------
    // 2. Exact Multi-Layer Beer-Lambert Light Transmission + 3D Microscopy Optics!
    // -------------------------------------------------------------------------
    let ab = load_abs(px, dims);
    let opt = load_opt(px, dims);
    let inside_nano_mask = clamp(ab.a, 0.0, 1.0);

    // Exact spectral transmittance through ANY number of overlapping 3D RBCs: T = exp(-sum(mu * L))
    let trans = exp(-ab.rgb);
    let dic = clamp(opt.r, -1.2, 1.2);
    let rim = 1.0 - exp(-opt.g * 1.15);
    let df_sc = 1.0 - exp(-opt.b * 1.25);
    let sel = clamp(opt.a, 0.0, 1.0);

    var col = bg_col;

    if (cam.optics_mode == 0u) {
        // MODE 0: Clinical Brightfield + Subtle 3D DIC Refractive Relief!
        col = bg_col * trans;
        // 3D glossy refractive highlight on upper-left curves, subtle shadow on lower-right curves
        if (dic > 0.0) {
            col = mix(col, col * 0.72 + vec3<f32>(0.34, 0.30, 0.28), dic * 0.36);
        } else {
            col *= (1.0 + dic * 0.28);
        }
        // Crisp refractive membrane boundary darkline
        col *= (1.0 - rim * 0.24);
    } else if (cam.optics_mode == 1u) {
        // MODE 1: Phase Contrast Microscopy (bright phase halo around membranes + dark refractive body!)
        let ab_l = load_abs(px + vec2<i32>(-2, 0), dims).g;
        let ab_r = load_abs(px + vec2<i32>( 2, 0), dims).g;
        let ab_u = load_abs(px + vec2<i32>( 0,-2), dims).g;
        let ab_d = load_abs(px + vec2<i32>( 0, 2), dims).g;
        let neigh_max = max(max(ab_l, ab_r), max(ab_u, ab_d));
        let phase_halo = clamp((neigh_max - ab.g) * 0.75, 0.0, 1.0);

        let body_pc = bg_col * (0.28 + 0.72 * trans) * vec3<f32>(1.08, 0.94, 0.90);
        col = body_pc + vec3<f32>(0.42, 0.44, 0.40) * phase_halo;
        col = mix(col, vec3<f32>(0.92, 0.94, 0.90), rim * 0.45);
        col *= (1.0 + dic * 0.26);
    } else {
        // MODE 2: Darkfield Live-Blood Microscopy (luminous glowing golden-crimson rims on velvet black!)
        let body_glow = (vec3<f32>(1.0) - trans) * vec3<f32>(0.72, 0.16, 0.14);
        let rim_glow = vec3<f32>(1.00, 0.76, 0.62) * (df_sc * 0.82 + rim * 0.38);
        let raw_df = bg_col + body_glow * 0.68 + rim_glow + vec3<f32>(max(0.0, dic) * 0.22);
        col = raw_df / (vec3<f32>(1.0) + raw_df * 0.24);
    }

    // Selected RBC crisp cyan outline highlight
    if (sel > 0.02) {
        col = mix(col, vec3<f32>(0.18, 0.86, 1.0), sel * (0.25 + rim * 0.65));
    }

    // Interactive pipette cursor ring when right-dragging
    if (cam.brush_mode != 0u) {
        let bd = length(world_um - vec2<f32>(cam.brush_pos_x, cam.brush_pos_y));
        let ring = exp(-pow((bd - cam.brush_rad_um) / max(1.4 / max(cam.px_per_um, 0.5), 0.35), 2.0));
        let bcol = select(vec3<f32>(0.35, 0.75, 1.0), vec3<f32>(0.85, 0.28, 0.95), cam.brush_mode == 2u);
        col = mix(col, bcol, ring * 0.65);
    }

    // -------------------------------------------------------------------------
    // 3. Seamless Zoom Straight INSIDE Any RBC -> 1:1 330 mg/mL 5.5 nm Hemoglobin!
    // -------------------------------------------------------------------------
    if (cam.nano_blend > 0.005 && inside_nano_mask > 0.02) {
        let px_per_nm = cam.px_per_um * 0.001;
        let world_nm = cam.nano_cam_local_nm + screen_rel / max(px_per_nm, 1e-5);
        let n_sample = load_nano(px, dims);

        let spec_w = spectrin_mesh_70nm(world_nm);
        let solvent_bg = select(vec3<f32>(0.15, 0.045, 0.055), vec3<f32>(0.04, 0.015, 0.02), cam.optics_mode == 2u);
        let nano_bg = mix(solvent_bg, vec3<f32>(0.54, 0.44, 0.36), spec_w * 0.44);
        let nano_final = mix(nano_bg, n_sample.rgb, n_sample.a);

        col = mix(col, nano_final, cam.nano_blend * inside_nano_mask);
    }

    // Subtle 8-bit dither prevents gradient banding
    let dseed = u32(px.x) * 374761393u + u32(px.y) * 668265263u;
    let dither = (rand01(dseed) + rand01(dseed ^ 0x9E3779B9u) - 1.0) * (0.85 / 255.0);
    col += vec3<f32>(dither);

    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
