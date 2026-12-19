// Pass 4: Full-screen Optical Microscopy Compositor (DIC Brightfield, Real Darkfield,
// Phase-Contrast, Fluid Wake & Currents) inside the circular borosilicate glass Petri dish.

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
@group(0) @binding(1) var tex_optical: texture_2d<f32>;
@group(0) @binding(2) var tex_albedo: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> fluid_vel: array<vec4<f32>>;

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

fn load_opt(p: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
    return textureLoad(tex_optical, clamp(p, vec2<i32>(0), dims - vec2<i32>(1)), 0);
}

fn load_alb(p: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
    return textureLoad(tex_albedo, clamp(p, vec2<i32>(0), dims - vec2<i32>(1)), 0);
}

fn sample_fluid_world(wp: vec2<f32>) -> vec4<f32> {
    let f = (wp / cam.world_size) * f32(cam.fluid_res) - vec2<f32>(0.5);
    let x0 = clamp(i32(floor(f.x)), 0, i32(cam.fluid_res) - 1);
    let y0 = clamp(i32(floor(f.y)), 0, i32(cam.fluid_res) - 1);
    let x1 = min(x0 + 1, i32(cam.fluid_res) - 1);
    let y1 = min(y0 + 1, i32(cam.fluid_res) - 1);
    let tx = clamp(f.x - f32(x0), 0.0, 1.0);
    let ty = clamp(f.y - f32(y0), 0.0, 1.0);
    let r = cam.fluid_res;
    let v00 = fluid_vel[u32(y0) * r + u32(x0)];
    let v10 = fluid_vel[u32(y0) * r + u32(x1)];
    let v01 = fluid_vel[u32(y1) * r + u32(x0)];
    let v11 = fluid_vel[u32(y1) * r + u32(x1)];
    return mix(mix(v00, v10, tx), mix(v01, v11, tx), ty);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(tex_optical, 0));
    let px = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0), dims - vec2<i32>(1));

    let screen_rel = (in.uv - vec2<f32>(0.5)) * cam.viewport;
    let world_pos = cam.center + screen_rel / cam.zoom;
    let dish_c = vec2<f32>(cam.world_size * 0.5);
    let rel_dish = world_pos - dish_c;
    let dist_dish = length(rel_dish);
    let dish_r = cam.dish_radius;

    // -------------------------------------------------------------------------
    // 1. DARK MICROSCOPE STAGE + SHADOWED REFRACTING BOROSILICATE GLASS PETRI RIM
    // -------------------------------------------------------------------------
    let glass_outer = dish_r + 34.0;
    if (dist_dish > dish_r) {
        let stage_bg = vec3<f32>(0.055, 0.062, 0.072);
        // Subtle radial stage vignette
        let v_stage = 1.0 - dot(in.uv - vec2<f32>(0.5), in.uv - vec2<f32>(0.5)) * 0.35;
        var col = stage_bg * v_stage;

        // Cast glass drop-shadow on dark stage opposite the condenser lamp
        let lamp_dir = vec2<f32>(cos(cam.brush_pos_rad.w), sin(cam.brush_pos_rad.w));
        let shadow_off = rel_dish + lamp_dir * 26.0;
        let d_sh = length(shadow_off) - glass_outer;
        let cast_sh = smoothstep(55.0, 0.0, max(d_sh, 0.0)) * 0.58;
        col *= (1.0 - cast_sh);

        // Refracted glass caustic glow arc just outside rim on the lit side
        let d_caust = dist_dish - glass_outer;
        if (d_caust > 0.0 && d_caust < 44.0) {
            let rim_n = rel_dish / max(dist_dish, 1.0);
            let lit_arc = pow(max(0.0, dot(rim_n, -lamp_dir)), 3.0);
            let caust_fall = exp(-d_caust * 0.09);
            col += vec3<f32>(0.18, 0.21, 0.24) * (lit_arc * caust_fall * 0.32);
        }

        // Borosilicate glass wall thickness & specular bevel
        if (dist_dish <= glass_outer) {
            let u = (dist_dish - dish_r) / (glass_outer - dish_r);
            let rim_n = rel_dish / max(dist_dish, 1.0);
            let spec = pow(max(0.0, dot(rim_n, -lamp_dir)), 2.0);
            let glass_bevel = sin(u * PI);
            let inner_band = exp(-pow((u - 0.16) * 14.0, 2.0));
            let outer_band = exp(-pow((u - 0.84) * 14.0, 2.0));
            let glass_col = vec3<f32>(0.22, 0.25, 0.28)
                + vec3<f32>(0.42, 0.45, 0.48) * (inner_band * 0.55 + outer_band * 0.45)
                + vec3<f32>(0.35, 0.38, 0.40) * (spec * glass_bevel * 0.8);
            col = mix(col, glass_col, smoothstep(1.0, 0.88, u));
        }
        return vec4<f32>(col, 1.0);
    }

    // -------------------------------------------------------------------------
    // 2. SAMPLE REAL OPTICAL BUFFERS + TRUE SPATIAL DEPTH-OF-FIELD BLUR
    // -------------------------------------------------------------------------
    let opt_c = load_opt(px, dims);
    let alb_c = load_alb(px, dims);

    let occ_w = max(alb_c.a, 1e-4);
    let blur_amt = clamp(opt_c.b / max(opt_c.a + alb_c.a, 1e-3), 0.0, 1.0);
    let macro_smooth = smoothstep(1.1, 0.45, cam.zoom);
    let tap_r = i32(round(clamp(blur_amt * 2.6 + macro_smooth * 1.2, 0.0, 3.0)));

    var opt = opt_c;
    var alb = alb_c;
    if (tap_r > 0) {
        let o1 = load_opt(px + vec2<i32>(tap_r, 0), dims);
        let o2 = load_opt(px - vec2<i32>(tap_r, 0), dims);
        let o3 = load_opt(px + vec2<i32>(0, tap_r), dims);
        let o4 = load_opt(px - vec2<i32>(0, tap_r), dims);
        let a1 = load_alb(px + vec2<i32>(tap_r, 0), dims);
        let a2 = load_alb(px - vec2<i32>(tap_r, 0), dims);
        let a3 = load_alb(px + vec2<i32>(0, tap_r), dims);
        let a4 = load_alb(px - vec2<i32>(0, tap_r), dims);
        let mix_f = clamp(blur_amt * 0.58 + macro_smooth * 0.35, 0.0, 0.68);
        opt = mix(opt_c, 0.25 * (o1 + o2 + o3 + o4), mix_f);
        alb = mix(alb_c, 0.25 * (a1 + a2 + a3 + a4), mix_f);
    }

    // Softly compress stacked optical thickness so overlapping soft bodies never clip harsh white
    let h_c = 1.0 - exp(-opt.r * 1.35);
    let h_r = 1.0 - exp(-load_opt(px + vec2<i32>(1, 0), dims).r * 1.35);
    let h_l = 1.0 - exp(-load_opt(px - vec2<i32>(1, 0), dims).r * 1.35);
    let h_d = 1.0 - exp(-load_opt(px + vec2<i32>(0, 1), dims).r * 1.35);
    let h_u = 1.0 - exp(-load_opt(px - vec2<i32>(0, 1), dims).r * 1.35);

    let grad = vec2<f32>(h_r - h_l, h_d - h_u) * 0.5;
    let lap = 0.25 * (h_r + h_l + h_d + h_u) - h_c;

    let scatter = 1.0 - exp(-opt.g * 1.45);
    let density = 1.0 - exp(-alb.a * 1.35);
    let pigment_rgb = select(vec3<f32>(0.85, 0.87, 0.86), clamp(alb.rgb / max(alb.a, 1e-4), vec3<f32>(0.0), vec3<f32>(1.0)), alb.a > 1e-4);

    let lamp_dir = vec2<f32>(cos(cam.brush_pos_rad.w), sin(cam.brush_pos_rad.w));
    let zoom_gain = clamp(smoothstep(0.32, 2.2, cam.zoom), 0.16, 1.0) * cam.optical_contrast;
    let dic_relief = clamp(dot(grad, lamp_dir) * 4.4 * zoom_gain, -0.58, 0.58);

    // Eyepiece Kohler illumination vignette + Petri meniscus shading near glass wall
    let ep_rel = in.uv - vec2<f32>(0.5);
    let kohler = 1.0 - dot(ep_rel, ep_rel) * 0.16;
    let meniscus_dark = smoothstep(dish_r - 22.0, dish_r, dist_dish) * 0.14;

    var final_col = vec3<f32>(0.0);

    // =========================================================================
    // LENS 0: DIC BRIGHTFIELD (ZEISS NOMARSKI DIFFERENTIAL INTERFERENCE CONTRAST)
    // =========================================================================
    if (cam.lens_mode == 0u) {
        let water_bg = vec3<f32>(0.865, 0.878, 0.868) * kohler * (1.0 - meniscus_dark);
        // Beer-Lambert optical absorption by REAL physical organelles/membranes/cytoplasm
        let absorbed = mix(water_bg, water_bg * mix(vec3<f32>(1.0), pigment_rgb, 0.82), density * 0.86);
        // Nomarski 3D relief shading (tinted softly on highlights so zero chalky white sticker margins!)
        let hi_tint = mix(vec3<f32>(0.98, 0.99, 0.97), pigment_rgb * 0.55 + vec3<f32>(0.48), density * 0.65);
        let lo_tint = vec3<f32>(0.24, 0.27, 0.26);
        var dic = absorbed;
        if (dic_relief >= 0.0) {
            dic = mix(dic, hi_tint, dic_relief * 0.72);
        } else {
            dic = mix(dic, dic * lo_tint, (-dic_relief) * 0.65);
        }
        // Subtle refractive rim darkening along real lipid membranes & filaments
        dic *= (1.0 - scatter * 0.16 * zoom_gain);
        final_col = dic;
    }
    // =========================================================================
    // LENS 1: REAL OPTICAL DARKFIELD (SILKY PHOTOGRAPHIC REFRACTION ON DEEP ABYSS)
    // =========================================================================
    else if (cam.lens_mode == 1u) {
        let abyss = vec3<f32>(0.014, 0.020, 0.025) * kohler;
        let grad_mag = length(grad) * 3.8 * zoom_gain;
        // Soft photographic darkfield scatter (zero chalky 100%-white wireframe blowout!)
        let raw_scatter = scatter * 0.82 + grad_mag * 0.36;
        let soft_rim = raw_scatter / (1.0 + raw_scatter * 0.55);
        let body_glow = pigment_rgb * (density * 0.28 + scatter * 0.44);
        let rim_tint = mix(vec3<f32>(0.82, 0.88, 0.92), pigment_rgb * 0.55 + vec3<f32>(0.45), density * 0.55);
        let raw_df = abyss + body_glow + rim_tint * (soft_rim * 0.68);
        // Gentle filmic shoulder so dense adhered tissues stay translucent & detailed!
        final_col = raw_df / (vec3<f32>(1.0) + raw_df * 0.22);
        // Subtle dish meniscus internal reflection
        final_col += vec3<f32>(0.08, 0.10, 0.12) * smoothstep(dish_r - 12.0, dish_r, dist_dish);
    }
    // =========================================================================
    // LENS 2: PHASE-CONTRAST MICROSCOPY (COOL GREY-BLUE PHASE HALOS)
    // =========================================================================
    else if (cam.lens_mode == 2u) {
        let bg = vec3<f32>(0.68, 0.72, 0.74) * kohler * (1.0 - meniscus_dark);
        let phase_halo = clamp(lap * 6.5 * zoom_gain, -0.35, 0.42);
        let dark_obj = mix(bg, pigment_rgb * 0.52, density * 0.85);
        final_col = clamp(dark_obj + vec3<f32>(0.92, 0.95, 0.98) * max(0.0, phase_halo) - vec3<f32>(0.22) * max(0.0, -phase_halo), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    // =========================================================================
    // LENS 3: 2D MICRO-FLUID CURRENTS & VORTICITY + TRANSLUCENT CELLS
    // =========================================================================
    else {
        let fv = sample_fluid_world(world_pos);
        let speed = fv.w;
        let curl = fv.z;
        let base_dark = vec3<f32>(0.03, 0.045, 0.065);
        let pos_curl = vec3<f32>(0.14, 0.55, 0.72) * clamp(curl * 0.35, 0.0, 1.0);
        let neg_curl = vec3<f32>(0.72, 0.36, 0.18) * clamp(-curl * 0.35, 0.0, 1.0);
        let flow_glow = vec3<f32>(0.18, 0.34, 0.42) * clamp(speed * 0.09, 0.0, 0.85);
        let fluid_col = base_dark + flow_glow + pos_curl + neg_curl;
        let cell_overlay = mix(vec3<f32>(0.85, 0.92, 0.96), pigment_rgb, 0.55);
        final_col = fluid_col + cell_overlay * (scatter * 0.75 + density * 0.25);
    }

    // Subtle pipette cursor ring when active
    if (cam.brush_active > 0.5) {
        let bd = length(world_pos - cam.brush_pos_rad.xy);
        let br = max(cam.brush_pos_rad.z, 8.0);
        let ring = exp(-pow((bd - br) * cam.zoom * 0.55, 2.0));
        final_col = mix(final_col, vec3<f32>(0.25, 0.72, 0.95), ring * 0.55);
    }

    // Subtle triangular 8-bit optical sensor dithering (eliminates smooth brightfield banding!)
    let dseed = u32(px.x) * 374761393u + u32(px.y) * 668265263u;
    let dither = (rand01(dseed) + rand01(dseed ^ 0x9E3779B9u) - 1.0) * (1.1 / 255.0);
    final_col += vec3<f32>(dither);

    return vec4<f32>(clamp(final_col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
