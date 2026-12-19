// Phase 3 (Pass 2 Realism Refinement) Full-Screen Optical Microscope Composite:
// - Screen-pixel diffraction-limited 1.6px darkfield plasma membrane rims (zero 10px chalky halos!)
// - Real spatial 5-tap variable-radius optical Depth-of-Field defocus blur (no fake faded stickers!)
// - Direct centerline luminous flagellum rendering in BOTH DIC & Darkfield!
// - Recessed organic junction grooves (no contradictory bulging pillow ridges!)
// - Velvety macro biofilm cloud blending + cast borosilicate glass dish shadow & caustic arc!
// - Crisp Tyndall darkfield pico-plankton sparkles + eyepiece-centered Köhler brightfield optics!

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
@group(0) @binding(1) var<storage, read> fields: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> fluid: array<vec2<f32>>;
@group(0) @binding(3) var opt_thickness: texture_2d<f32>;
@group(0) @binding(4) var opt_int_a: texture_2d<f32>;
@group(0) @binding(5) var opt_int_b: texture_2d<f32>;

struct CompOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_comp(@builtin(vertex_index) vid: u32) -> CompOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 3.0,  1.0),
    );
    let p = pos[vid];
    var out: CompOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn sample_field_dish(world_pos: vec2<f32>) -> vec4<f32> {
    let clamped = clamp_inside_dish(world_pos, cam.world_size, cam.dish_radius - 5.0);
    let fres = f32(cam.field_res);
    let u = clamp((clamped.x / cam.world_size) * fres - 0.5, 0.0, fres - 1.001);
    let v = clamp((clamped.y / cam.world_size) * fres - 0.5, 0.0, fres - 1.001);
    let x0 = u32(floor(u));
    let y0 = u32(floor(v));
    let fx = u - f32(x0);
    let fy = v - f32(y0);
    let x1 = min(x0 + 1u, cam.field_res - 1u);
    let y1 = min(y0 + 1u, cam.field_res - 1u);
    let res = cam.field_res;
    return mix(
        mix(fields[y0 * res + x0], fields[y0 * res + x1], fx),
        mix(fields[y1 * res + x0], fields[y1 * res + x1], fx),
        fy
    );
}

fn sample_fluid_dish(world_pos: vec2<f32>) -> vec2<f32> {
    let clamped = clamp_inside_dish(world_pos, cam.world_size, cam.dish_radius - 6.0);
    let fres = f32(cam.fluid_res);
    let u = clamp((clamped.x / cam.world_size) * fres - 0.5, 0.0, fres - 1.001);
    let v = clamp((clamped.y / cam.world_size) * fres - 0.5, 0.0, fres - 1.001);
    let x0 = u32(floor(u));
    let y0 = u32(floor(v));
    let fx = u - f32(x0);
    let fy = v - f32(y0);
    let x1 = min(x0 + 1u, cam.fluid_res - 1u);
    let y1 = min(y0 + 1u, cam.fluid_res - 1u);
    let res = cam.fluid_res;
    return mix(
        mix(fluid[y0 * res + x0], fluid[y0 * res + x1], fx),
        mix(fluid[y1 * res + x0], fluid[y1 * res + x1], fx),
        fy
    );
}

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn load_thick(coord: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
    return textureLoad(opt_thickness, clamp(coord, vec2<i32>(0), dims - vec2<i32>(1)), 0);
}

fn load_ia(coord: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
    return textureLoad(opt_int_a, clamp(coord, vec2<i32>(0), dims - vec2<i32>(1)), 0);
}

fn load_ib(coord: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
    return textureLoad(opt_int_b, clamp(coord, vec2<i32>(0), dims - vec2<i32>(1)), 0);
}

fn compress_h(raw_h: f32) -> f32 {
    return raw_h / (1.0 + 0.58 * raw_h);
}

@fragment
fn fs_comp(v_in: CompOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(opt_thickness));
    let px_i = vec2<i32>(v_in.clip_pos.xy);

    let screen_px = (v_in.uv - vec2<f32>(0.5, 0.5)) * cam.viewport;
    let world_pos = cam.center + screen_px / cam.zoom;
    let dish_c = dish_center_vec(cam.world_size);
    let rel = world_pos - dish_c;
    let dist_c = length(rel);
    let dish_r = cam.dish_radius;
    let rim_dir = rel / max(dist_c, 0.0001);
    let lamp_dir = vec2<f32>(cos(cam.brush_pos_rad.w), sin(cam.brush_pos_rad.w));
    let rim_sun = dot(rim_dir, lamp_dir) * 0.5 + 0.5;

    let ia_c = load_ia(px_i, dims);
    let ib_c = load_ib(px_i, dims);
    let has_cell = ia_c.b > 0.005;

    // Decode unbled pigment, DoF blur radius, selection & lysing ghost state
    let is_ghost = has_cell && (ib_c.a < 0.0);
    let ghost_fade = select(1.0, clamp(1.2 - abs(ib_c.a), 0.1, 1.0), is_ghost);
    let raw_sel = select(floor(ib_c.a * 0.5), 0.0, is_ghost);
    let dof_blur = select(clamp(ib_c.a - raw_sel * 2.0, 0.0, 0.90), 0.35, is_ghost);

    // REAL SPATIAL OPTICAL DEFOCUS BLUR (variable-radius disc tap for out-of-focus depth planes!)
    let zoom_dic = smoothstep(0.28, 2.4, cam.zoom);
    let coc_px = i32(round(dof_blur * clamp(cam.zoom * 0.48, 0.0, 4.0) * zoom_dic));
    // At low macro zoom (< 1.0), softly average thickness across +/-2px for velvety biofilm clouds!
    let macro_r = select(0, 2, cam.zoom < 1.0);
    let tap_r = max(coc_px, macro_r);

    var t_c = load_thick(px_i, dims);
    var org_c = ia_c.r;
    var pig_int = ib_c.rgb;

    if (tap_r > 0) {
        let t_1 = load_thick(px_i + vec2<i32>( tap_r, 0), dims);
        let t_2 = load_thick(px_i + vec2<i32>(-tap_r, 0), dims);
        let t_3 = load_thick(px_i + vec2<i32>( 0, tap_r), dims);
        let t_4 = load_thick(px_i + vec2<i32>( 0,-tap_r), dims);
        let blur_mix = select(clamp(dof_blur * 0.78, 0.0, 0.78), 0.62, cam.zoom < 1.0);
        t_c = mix(t_c, (t_c + t_1 + t_2 + t_3 + t_4) * 0.20, blur_mix);

        if (coc_px > 0 && has_cell) {
            let o1 = load_ia(px_i + vec2<i32>( coc_px, 0), dims).r;
            let o2 = load_ia(px_i + vec2<i32>(-coc_px, 0), dims).r;
            let o3 = load_ia(px_i + vec2<i32>( 0, coc_px), dims).r;
            let o4 = load_ia(px_i + vec2<i32>( 0,-coc_px), dims).r;
            org_c = mix(org_c, (org_c + o1 + o2 + o3 + o4) * 0.20, dof_blur * 0.80);

            let p1 = load_ib(px_i + vec2<i32>( coc_px, 0), dims).rgb;
            let p2 = load_ib(px_i + vec2<i32>(-coc_px, 0), dims).rgb;
            let p3 = load_ib(px_i + vec2<i32>( 0, coc_px), dims).rgb;
            let p4 = load_ib(px_i + vec2<i32>( 0,-coc_px), dims).rgb;
            pig_int = mix(pig_int, (pig_int + p1 + p2 + p3 + p4) * 0.20, dof_blur * 0.45);
        }
    }

    let h = compress_h(t_c.a);
    let step_g = max(1, coc_px);
    let h_l = compress_h(load_thick(px_i + vec2<i32>(-step_g, 0), dims).a);
    let h_r = compress_h(load_thick(px_i + vec2<i32>( step_g, 0), dims).a);
    let h_u = compress_h(load_thick(px_i + vec2<i32>( 0,-step_g), dims).a);
    let h_d = compress_h(load_thick(px_i + vec2<i32>( 0, step_g), dims).a);
    let h_l2 = compress_h(load_thick(px_i + vec2<i32>(-2, 0), dims).a);
    let h_r2 = compress_h(load_thick(px_i + vec2<i32>( 2, 0), dims).a);
    let h_u2 = compress_h(load_thick(px_i + vec2<i32>( 0,-2), dims).a);
    let h_d2 = compress_h(load_thick(px_i + vec2<i32>( 0, 2), dims).a);

    let grad_h = vec2<f32>(h_r - h_l, h_d - h_u) * 0.65 + vec2<f32>(h_r2 - h_l2, h_d2 - h_u2) * 0.35;
    let grad_mag = length(grad_h);
    let lap_h = (h_l2 + h_r2 + h_u2 + h_d2) * 0.25 - h;

    let ia_l = load_ia(px_i + vec2<i32>(-1, 0), dims);
    let ia_r = load_ia(px_i + vec2<i32>( 1, 0), dims);
    let ia_u = load_ia(px_i + vec2<i32>( 0,-1), dims);
    let ia_d = load_ia(px_i + vec2<i32>( 0, 1), dims);
    let ia_ul = load_ia(px_i + vec2<i32>(-1,-1), dims);
    let ia_ur = load_ia(px_i + vec2<i32>( 1,-1), dims);
    let ia_dl = load_ia(px_i + vec2<i32>(-1, 1), dims);
    let ia_dr = load_ia(px_i + vec2<i32>( 1, 1), dims);

    let grad_org = vec2<f32>(ia_r.r - ia_l.r, ia_d.r - ia_u.r);

    // Smooth 8-neighbor Voronoi seam separation: SAME organism vs DIFFERENT organisms
    var same_org_wall: f32 = 0.0;
    var diff_org_cleft: f32 = 0.0;
    if (has_cell) {
        if (ia_l.b > 0.005 && abs(ia_l.b - ia_c.b) > 0.0008) {
            if (abs(ia_l.a - ia_c.a) < 0.0008) { same_org_wall += 0.34; } else { diff_org_cleft += 0.34; }
        }
        if (ia_r.b > 0.005 && abs(ia_r.b - ia_c.b) > 0.0008) {
            if (abs(ia_r.a - ia_c.a) < 0.0008) { same_org_wall += 0.34; } else { diff_org_cleft += 0.34; }
        }
        if (ia_u.b > 0.005 && abs(ia_u.b - ia_c.b) > 0.0008) {
            if (abs(ia_u.a - ia_c.a) < 0.0008) { same_org_wall += 0.34; } else { diff_org_cleft += 0.34; }
        }
        if (ia_d.b > 0.005 && abs(ia_d.b - ia_c.b) > 0.0008) {
            if (abs(ia_d.a - ia_c.a) < 0.0008) { same_org_wall += 0.34; } else { diff_org_cleft += 0.34; }
        }
        if (ia_ul.b > 0.005 && abs(ia_ul.b - ia_c.b) > 0.0008) {
            if (abs(ia_ul.a - ia_c.a) < 0.0008) { same_org_wall += 0.18; } else { diff_org_cleft += 0.18; }
        }
        if (ia_ur.b > 0.005 && abs(ia_ur.b - ia_c.b) > 0.0008) {
            if (abs(ia_ur.a - ia_c.a) < 0.0008) { same_org_wall += 0.18; } else { diff_org_cleft += 0.18; }
        }
        if (ia_dl.b > 0.005 && abs(ia_dl.b - ia_c.b) > 0.0008) {
            if (abs(ia_dl.a - ia_c.a) < 0.0008) { same_org_wall += 0.18; } else { diff_org_cleft += 0.18; }
        }
        if (ia_dr.b > 0.005 && abs(ia_dr.b - ia_c.b) > 0.0008) {
            if (abs(ia_dr.a - ia_c.a) < 0.0008) { same_org_wall += 0.18; } else { diff_org_cleft += 0.18; }
        }
        same_org_wall = clamp(same_org_wall, 0.0, 1.0);
        diff_org_cleft = clamp(diff_org_cleft, 0.0, 1.0);
    }

    // SCREEN-PIXEL DIFFRACTION-LIMITED PLASMA MEMBRANE RIM (1.6px regardless of cell diameter!)
    // Eliminates the 10px chalky cotton-candy halos on giant Stem cells!
    var plasma_rim: f32 = 0.0;
    if (has_cell) {
        let local_d = ia_c.g;
        let dl_x = abs(ia_r.g - ia_l.g) * 0.5;
        let dl_y = abs(ia_d.g - ia_u.g) * 0.5;
        let d_per_px = clamp(length(vec2<f32>(dl_x, dl_y)), 0.008, 0.25);
        let dist_edge_px = max(1.0 - local_d, 0.0) / d_per_px;
        let rim_sigma = 1.35 + dof_blur * 2.2; // widens naturally when out of focus!
        plasma_rim = exp(-pow(max(dist_edge_px - 0.35, 0.0) / rim_sigma, 2.0)) * smoothstep(1.03, 0.99, local_d);
        // Suppress outer rim right along an internal same-organism septum so bonded cells don't double-brighten!
        plasma_rim *= (1.0 - same_org_wall * 0.65);
    }

    // Direct centerline flagellum intensity (!has_cell && h > 0.015) -> crisp bright silver whips in Darkfield & refractive hairs in DIC!
    let tail_centerline = select(0.0, smoothstep(0.015, 0.34, h), !has_cell && t_c.a > 0.015);

    let focus_sharp = 1.0 - dof_blur * 0.58;

    let ib_l = load_ib(px_i + vec2<i32>(-1, 0), dims).a;
    let ib_r = load_ib(px_i + vec2<i32>( 1, 0), dims).a;
    let ib_u = load_ib(px_i + vec2<i32>( 0,-1), dims).a;
    let ib_d = load_ib(px_i + vec2<i32>( 0, 1), dims).a;
    let sel_edge = select(
        0.0,
        1.0,
        (raw_sel > 0.5) && (ib_l < 1.5 || ib_r < 1.5 || ib_u < 1.5 || ib_d < 1.5)
    );

    let macro_pigment = select(vec3<f32>(0.55, 0.58, 0.56), t_c.rgb / max(t_c.a, 0.001), t_c.a > 0.01);
    let pigment = select(macro_pigment, pig_int, has_cell && cam.zoom > 1.15);

    let f = sample_field_dish(world_pos);
    let u_fl = sample_fluid_dish(world_pos);
    let light = clamp(f.x, 0.0, 1.5);
    let minerals = clamp(f.y, 0.0, 4.0);
    let organics = clamp(f.z, 0.0, 4.0);
    let o2 = clamp(f.w, 0.0, 2.5);

    // Living pond-water Tyndall pico-plankton specks & gently drifting micro-silt!
    var micro_silt: f32 = 0.0;
    var silt_bokeh: f32 = 0.0;
    if (dist_c < dish_r) {
        let drift_wp = world_pos + vec2<f32>(cam.time * 0.4, -cam.time * 0.25) - u_fl * 0.85;
        // Layer 1: Crisp sub-micron Brownian bacteria / silt pinpoints (visible in DIC & sparkling in Darkfield!)
        let t1 = 26.0;
        let id1 = floor(drift_wp / t1);
        let uv1 = fract(drift_wp / t1) - 0.5;
        let r1 = hash21(id1);
        if (r1 > 0.78) {
            let j1 = vec2<f32>(hash21(id1 + 17.3), hash21(id1 + 81.9)) - 0.5;
            let br = vec2<f32>(sin(cam.time * 1.4 + r1 * 29.0), cos(cam.time * 1.2 + r1 * 23.0)) * 0.04;
            let d1 = length(uv1 - j1 * 0.55 + br);
            let speck_r = clamp(0.055 / max(cam.zoom * 0.14, 0.45), 0.025, 0.10);
            micro_silt += smoothstep(speck_r, speck_r * 0.18, d1) * (r1 - 0.78) * 3.2;
        }
        // Layer 2: Soft deep-water out-of-focus organic floc bokeh
        let t2 = 74.0;
        let id2 = floor((world_pos - u_fl * 0.35 + vec2<f32>(-cam.time * 0.2, cam.time * 0.15)) / t2);
        let uv2 = fract((world_pos - u_fl * 0.35 + vec2<f32>(-cam.time * 0.2, cam.time * 0.15)) / t2) - 0.5;
        let r2 = hash21(id2 + 43.1);
        if (r2 > 0.74) {
            let j2 = vec2<f32>(hash21(id2 + 11.7), hash21(id2 + 64.3)) - 0.5;
            let d2 = length(uv2 - j2 * 0.48);
            silt_bokeh += smoothstep(0.24, 0.02, d2) * (r2 - 0.74) * 1.5;
        }
    }

    // Nomarski DIC Wollaston shear gradient — recessed gently along junctions to eliminate bulging pillow ridges!
    let shear_axis = normalize(vec2<f32>(-0.707, -0.707));
    let seam_recess = 1.0 - clamp(same_org_wall * 0.55 + diff_org_cleft * 0.85, 0.0, 0.90);
    let dic_body = clamp(dot(grad_h, shear_axis) * (0.45 + 2.15 * zoom_dic) * cam.optical_contrast * focus_sharp * seam_recess, -0.78, 0.78);
    let dic_org = clamp(dot(grad_org, shear_axis) * 1.85 * cam.optical_contrast * focus_sharp, -0.60, 0.60);
    let body_mask = smoothstep(0.04, 0.20, h);

    // Eyepiece-centered Köhler brightfield illumination (works smoothly at ALL zoom levels!)
    let eye_d = length((v_in.uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(1.15, 1.0));
    let kohler_eye = 1.0 - smoothstep(0.18, 0.95, eye_d) * 0.14;

    var dish_col = vec3<f32>(0.0);
    var stage_col = vec3<f32>(0.0);

    if (cam.lens_mode == 0u) {
        // ========== LENS 0: PHOTOREALISTIC DIC (NOMARSKI) BRIGHTFIELD MICROSCOPY ==========
        stage_col = vec3<f32>(0.062, 0.068, 0.078);
        let base_water = mix(vec3<f32>(0.72, 0.75, 0.75), vec3<f32>(0.87, 0.89, 0.86), clamp(light, 0.0, 1.0)) * kohler_eye;
        dish_col = base_water;

        // Visible suspended pond-water organic floc & drifting micro-silt
        let org_cloud = (1.0 - exp(-organics * 1.8)) * 0.22 * cam.show_fields;
        dish_col = mix(dish_col, vec3<f32>(0.68, 0.62, 0.47), org_cloud);
        dish_col -= vec3<f32>(0.09, 0.085, 0.075) * micro_silt * (0.35 + 0.65 * zoom_dic);
        dish_col -= vec3<f32>(0.036, 0.033, 0.028) * silt_bokeh;

        // Velvety Beer-Lambert translucent living pigment (rich olive biofilms at macro zoom, glassy green up close!)
        let macro_boost = mix(1.55, 0.95, zoom_dic);
        let absorb = (1.0 - exp(-h * 0.98 * macro_boost)) * ghost_fade;
        let cyto_tint = mix(vec3<f32>(0.86, 0.89, 0.86), pigment * 1.06, mix(0.92, 0.76, zoom_dic));
        dish_col = mix(dish_col, dish_col * cyto_tint, absorb * body_mask);

        // Internal organelles (parietal chloroplasts, chromatin nuclei, myofibrils, soft droplet vacuoles)
        let org_tint = mix(pigment * 0.56, vec3<f32>(0.22, 0.28, 0.24), 0.30);
        dish_col = mix(dish_col, org_tint, clamp(org_c * 0.48 * focus_sharp, 0.0, 0.62) * body_mask * ghost_fade);

        // Organic recessed same-organism septa vs crisp separate-organism plasma membrane clefts!
        dish_col = mix(dish_col, dish_col * 0.74, same_org_wall * 0.65 * body_mask * zoom_dic * focus_sharp);
        dish_col = mix(dish_col, dish_col * 0.52, diff_org_cleft * 0.85 * body_mask * zoom_dic * focus_sharp);

        // Screen-pixel diffraction-limited membrane contour + crisp refractive flagellum whip!
        let rim_dark = (plasma_rim * 0.46 + tail_centerline * 0.58) * zoom_dic * focus_sharp;
        dish_col -= vec3<f32>(0.16, 0.17, 0.18) * rim_dark * ghost_fade;

        // Tinted Nomarski DIC 3D liquid-glass relief (avoids chalky white rim washout on Photocytes!)
        let relief_strength = mix(0.05, 0.26, zoom_dic);
        let relief = dic_body * relief_strength + dic_org * 0.19 * body_mask * zoom_dic;
        let hi_tint = mix(vec3<f32>(0.98, 0.98, 0.94), pigment * 1.25, 0.30 * body_mask);
        dish_col += select(
            vec3<f32>(0.88, 0.92, 0.96) * relief,
            hi_tint * relief,
            relief >= 0.0
        ) * ghost_fade;

        if (raw_sel > 0.5) {
            dish_col = mix(dish_col, vec3<f32>(0.06, 0.46, 0.56), sel_edge * 0.85 + select(0.05, 0.10, raw_sel > 1.5));
        }
    } else if (cam.lens_mode == 1u) {
        // ========== LENS 1: REAL PHASE-CONTRAST MICROSCOPY ==========
        stage_col = vec3<f32>(0.052, 0.060, 0.070);
        dish_col = mix(vec3<f32>(0.50, 0.55, 0.58), vec3<f32>(0.66, 0.70, 0.72), clamp(light, 0.0, 1.0)) * kohler_eye;
        dish_col = mix(dish_col, vec3<f32>(0.54, 0.51, 0.45), (1.0 - exp(-organics * 1.5)) * 0.16 * cam.show_fields);
        dish_col -= vec3<f32>(0.07) * micro_silt;

        let phase_halo = clamp(lap_h * 2.4 * cam.optical_contrast * focus_sharp, -0.45, 0.62) * zoom_dic;
        dish_col += vec3<f32>(0.92, 0.96, 0.98) * max(phase_halo, 0.0) * 0.72 * ghost_fade;
        let dark_body = (1.0 - exp(-h * 0.85)) * body_mask * ghost_fade;
        dish_col = mix(dish_col, mix(vec3<f32>(0.26, 0.31, 0.34), pigment * 0.55, 0.35), dark_body * 0.62);
        let wall_dark = same_org_wall * 0.42 + diff_org_cleft * 0.74 + plasma_rim * 0.48 + tail_centerline * 0.55;
        dish_col = mix(dish_col, vec3<f32>(0.13, 0.17, 0.20), clamp(org_c * 0.62 + wall_dark, 0.0, 0.86) * max(body_mask, tail_centerline) * focus_sharp);
        dish_col += vec3<f32>(0.85, 0.92, 0.95) * dic_body * 0.09 * zoom_dic;

        if (raw_sel > 0.5) {
            dish_col = mix(dish_col, vec3<f32>(0.96, 0.99, 1.0), sel_edge * 0.85);
        }
    } else if (cam.lens_mode == 2u) {
        // ========== LENS 2: TRUE DIFFRACTION-LIMITED OPTICAL DARKFIELD MICROSCOPY ==========
        stage_col = vec3<f32>(0.008, 0.011, 0.015);
        dish_col = vec3<f32>(0.014, 0.019, 0.025) + vec3<f32>(0.010, 0.014, 0.018) * light * cam.show_fields;
        // Authentic Tyndall sub-micron suspended pond colloids & faint glowing organic floc!
        dish_col += vec3<f32>(0.090, 0.072, 0.042) * (1.0 - exp(-organics * 1.5)) * cam.show_fields;
        dish_col += vec3<f32>(0.42, 0.46, 0.50) * micro_silt * 0.42;
        dish_col += vec3<f32>(0.08, 0.095, 0.11) * silt_bokeh * 0.65;

        // Razor-sharp 1.6px silvery diffraction plasma membrane + luminous centerline flagella!
        let rim_scatter = plasma_rim * 0.96 * focus_sharp;
        let seam_scatter = (same_org_wall * 0.46 + diff_org_cleft * 0.86) * focus_sharp;
        let org_scatter = (length(grad_org) * 1.35 + org_c * 0.46) * body_mask * focus_sharp;
        let tail_glow = tail_centerline * 0.92 * focus_sharp;

        // Subtle darkfield stray-light optical scatter haze around bright membranes (NOT opaque body fill!)
        let faint_cyto = (1.0 - exp(-h * 0.50)) * 0.12 * body_mask * ghost_fade;
        let silver_rim = mix(vec3<f32>(0.90, 0.94, 0.96), pigment * 1.30, 0.26);
        let org_col = mix(vec3<f32>(0.80, 0.84, 0.86), pigment * 1.55, 0.58);

        dish_col += pigment * faint_cyto;
        dish_col += silver_rim * (rim_scatter * 0.84 + seam_scatter * 0.62 + tail_glow * 0.92) * cam.optical_contrast * ghost_fade;
        dish_col += org_col * org_scatter * 0.65 * cam.optical_contrast * ghost_fade;

        if (raw_sel > 0.5) {
            dish_col += vec3<f32>(0.78, 0.94, 1.0) * (sel_edge * 0.85 + 0.06);
        }
    } else {
        // ========== LENS 3: LIVE 2D INCOMPRESSIBLE MICRO-FLUID VORTICES, O2 & CLOSED CHEMISTRY ==========
        stage_col = vec3<f32>(0.015, 0.019, 0.026);
        let speed = length(u_fl);
        let flow_angle = atan2(u_fl.y, u_fl.x);
        let flow_stripe = 0.5 + 0.5 * sin((world_pos.x * cos(flow_angle) + world_pos.y * sin(flow_angle)) * 0.25 - cam.time * 4.5);
        let wake_glow = clamp(speed * 0.18, 0.0, 1.0) * (0.38 + 0.62 * flow_stripe);

        dish_col = vec3<f32>(0.018, 0.026, 0.038);
        dish_col += vec3<f32>(0.04, 0.28, 0.40) * (1.0 - exp(-minerals * 1.8));
        dish_col += vec3<f32>(0.68, 0.44, 0.08) * (1.0 - exp(-organics * 2.2));
        dish_col += vec3<f32>(0.06, 0.26, 0.16) * clamp(o2 - 0.35, 0.0, 1.2) * 0.55;
        dish_col += vec3<f32>(0.62, 0.88, 1.00) * wake_glow * 0.90;

        let edge = clamp(plasma_rim * 0.85 + same_org_wall * 0.45 + diff_org_cleft * 0.80 + tail_centerline * 0.85, 0.0, 1.0);
        dish_col = mix(dish_col, pigment * 1.2, body_mask * 0.32);
        dish_col += vec3<f32>(0.88, 0.94, 0.98) * edge * 0.60;
    }

    // Photorealistic borosilicate glass Petri dish rim + cast shadow & refracted glass caustic arc on stage!
    let aa = max(1.6 / cam.zoom, 1.2);
    let inside_mask = 1.0 - smoothstep(dish_r - aa, dish_r + aa, dist_c);

    // Subtle cast drop-shadow & refracted caustic crescent on the dark anodized stage outside the glass dish
    let glass_outer_r = dish_r + 28.0;
    let out_d = max(dist_c - glass_outer_r, 0.0);
    let shadow_dir = dot(rim_dir, -lamp_dir) * 0.5 + 0.5; // strongest opposite the lamp!
    let cast_shadow = exp(-out_d * 0.016) * (0.35 + 0.65 * shadow_dir);
    let caustic_arc = exp(-pow((out_d - 34.0) / 26.0, 2.0)) * pow(shadow_dir, 3.0) * 0.055;
    stage_col = stage_col * (1.0 - cast_shadow * 0.52) + vec3<f32>(0.65, 0.72, 0.76) * caustic_arc;

    // Inner liquid meniscus optical refraction
    let meniscus_d = dish_r - dist_c;
    if (meniscus_d > 0.0 && meniscus_d < 46.0) {
        let men = exp(-meniscus_d * 0.085);
        if (cam.lens_mode <= 1u) {
            dish_col *= 1.0 - men * (0.28 - 0.12 * rim_sun);
        } else {
            dish_col += vec3<f32>(0.16, 0.22, 0.26) * men * (0.22 + 0.52 * rim_sun);
        }
    }

    var col = mix(stage_col, dish_col, inside_mask);

    let glass_body = smoothstep(dish_r - aa, dish_r + 3.0, dist_c)
                   * (1.0 - smoothstep(glass_outer_r - 3.0, glass_outer_r + aa, dist_c));
    let inner_bevel = exp(-pow((dist_c - dish_r) / max(3.2, 2.2 / cam.zoom), 2.0));
    let outer_bevel = exp(-pow((dist_c - glass_outer_r) / max(3.6, 2.4 / cam.zoom), 2.0));
    let glint = pow(rim_sun, 3.0) * 0.85 + pow(1.0 - rim_sun, 4.0) * 0.28;

    let glass_base = select(vec3<f32>(0.22, 0.26, 0.30), vec3<f32>(0.50, 0.54, 0.56), cam.lens_mode <= 1u);
    let glint_col = vec3<f32>(0.92, 0.95, 0.97);
    col = mix(col, glass_base, glass_body * 0.42);
    col += mix(glass_base, glint_col, 0.45 + 0.55 * glint) * inner_bevel * (0.36 + 0.48 * glint);
    col += mix(glass_base, glint_col, 0.35 + 0.50 * glint) * outer_bevel * (0.28 + 0.42 * glint);

    if (cam.brush_active > 0.5) {
        let bd = length(world_pos - cam.brush_pos_rad.xy);
        let ring_w = max(1.6 / cam.zoom, 0.6);
        let ring = exp(-pow((bd - cam.brush_pos_rad.z) / ring_w, 2.0));
        let ring_col = select(vec3<f32>(0.85, 0.94, 1.0), vec3<f32>(0.10, 0.32, 0.42), cam.lens_mode <= 1u);
        col = mix(col, ring_col, clamp(ring * 0.75, 0.0, 1.0));
    }

    let grain = (hash21(v_in.clip_pos.xy + fract(cam.time) * 100.0) - 0.5) * 0.011;
    let vignette = 1.0 - smoothstep(0.55, 1.02, eye_d) * 0.14;
    col = clamp((col + vec3<f32>(grain)) * vignette, vec3<f32>(0.0), vec3<f32>(1.0));

    return vec4<f32>(col, 1.0);
}
