// Master 3-Scale Continuous Zoom Compositor (7 Orders of Magnitude: 90 mm -> 10 mm -> 7.8 um -> 5.5 nm):
// - Scale 1 (90mm Petri Dish): Real 90 mm borosilicate glass Petri dish with ONE 10 mm crimson blood drop (~50 uL, 250M RBCs) in the center!
// - Scale 2 (7.82 um RBCs): Seamless dissolve into 680 true-scale deformable PBD Red Blood Cells inside the drop!
// - Scale 3 (5.5 nm Hemoglobin): Zoom straight INSIDE any RBC into the 1:1 330 mg/mL 12,000-tetramer nanoscale box + 70 nm spectrin mesh!

struct CameraUniforms {
    dish_cam_um: vec2<f32>,
    viewport: vec2<f32>,
    cell_cam_local_um: vec2<f32>,
    nano_cam_local_nm: vec2<f32>,
    px_per_um: f32,
    dish_radius_um: f32,
    drop_radius_um: f32,
    plasma_rim_um: f32,
    cell_blend: f32,
    nano_blend: f32,
    time: f32,
    view_mode: u32,
    dish_oxygen: f32,
    hemolysis_frac: f32,
    tonicity: f32,
    selected_cell: u32,
    patch_um: f32,
    nano_box_nm: f32,
    sickle_frac: f32,
    brush_active: f32,
}

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var tex_geom: texture_2d<f32>;
@group(0) @binding(2) var tex_color: texture_2d<f32>;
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

fn load_g(p: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
    return textureLoad(tex_geom, clamp(p, vec2<i32>(0), dims - vec2<i32>(1)), 0);
}
fn load_c(p: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
    return textureLoad(tex_color, clamp(p, vec2<i32>(0), dims - vec2<i32>(1)), 0);
}
fn load_n(p: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
    return textureLoad(tex_nano, clamp(p, vec2<i32>(0), dims - vec2<i32>(1)), 0);
}

fn drop_edge_radius(dir: vec2<f32>, base_r: f32) -> f32 {
    let a = atan2(dir.y, dir.x);
    return base_r * (1.0 + 0.018 * sin(a * 3.0 + 0.7) + 0.011 * cos(a * 5.0 - 1.2) + 0.006 * sin(a * 9.0 + 2.1));
}

// Analytical 70 nm triangular Spectrin-Actin cortical cytoskeleton meshwork behind the 5.5 nm hemoglobin!
fn spectrin_mesh_70nm(pos_nm: vec2<f32>) -> f32 {
    let scale = 70.0; // Exact physiological ~70 nm spectrin tetramer contour length!
    let p = pos_nm / scale;
    // 3 hexagonal/triangular lattice directions (0, 60, 120 deg)
    let d0 = abs(fract(p.y + 0.5) - 0.5);
    let d1 = abs(fract(p.x * 0.8660254 + p.y * 0.5 + 0.5) - 0.5);
    let d2 = abs(fract(p.x * 0.8660254 - p.y * 0.5 + 0.5) - 0.5);
    let line_d = min(d0, min(d1, d2)) * scale; // in nm!
    return exp(-pow(line_d / 2.8, 2.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(tex_geom, 0));
    let px = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0), dims - vec2<i32>(1));

    let screen_rel = (in.uv - vec2<f32>(0.5)) * cam.viewport;
    let world_um = cam.dish_cam_um + screen_rel / max(cam.px_per_um, 1e-5);
    let dist_dish = length(world_um);
    let dish_r = cam.dish_radius_um; // 45,000 um = 45 mm radius (90 mm Petri dish!)

    // =========================================================================
    // 1. REAL 90 mm BOROSILICATE GLASS PETRI DISH WALL & LAB BENCH
    // =========================================================================
    let glass_outer = dish_r + 1700.0; // 1.7 mm borosilicate glass wall thickness!
    if (dist_dish > dish_r) {
        let bench = vec3<f32>(0.055, 0.062, 0.072);
        let vig = 1.0 - dot(in.uv - vec2<f32>(0.5), in.uv - vec2<f32>(0.5)) * 0.28;
        var col = bench * vig;

        let lamp = normalize(vec2<f32>(-0.7, -0.7));
        let d_sh = length(world_um + lamp * 1400.0) - glass_outer;
        col *= (1.0 - smoothstep(2600.0, 0.0, max(d_sh, 0.0)) * 0.58);

        if (dist_dish <= glass_outer) {
            let u = (dist_dish - dish_r) / (glass_outer - dish_r);
            let rim_n = world_um / max(dist_dish, 1.0);
            let spec = pow(max(0.0, dot(rim_n, -lamp)), 2.2);
            let bevel = sin(u * PI);
            let b_in = exp(-pow((u - 0.16) * 14.0, 2.0));
            let b_out = exp(-pow((u - 0.84) * 14.0, 2.0));
            let glass_col = vec3<f32>(0.22, 0.25, 0.28)
                + vec3<f32>(0.44, 0.46, 0.49) * (b_in * 0.55 + b_out * 0.45)
                + vec3<f32>(0.36, 0.38, 0.40) * (spec * bevel * 0.85);
            col = mix(col, glass_col, smoothstep(1.0, 0.88, u));
        }
        return vec4<f32>(col, 1.0);
    }

    // =========================================================================
    // 2. SCALE 1 — REAL 90 mm EMPTY GLASS + SINGLE 10 mm DROP OF BLOOD IN CENTER!
    // =========================================================================
    let is_dark = cam.view_mode == 1u;
    let meniscus_dish = smoothstep(dish_r - 1200.0, dish_r, dist_dish) * 0.12;
    var glass_bg = select(vec3<f32>(0.935, 0.942, 0.945) * (1.0 - meniscus_dish), vec3<f32>(0.020, 0.024, 0.032), is_dark);

    let dir_drop = normalize(world_um + vec2<f32>(1e-4, 0.0));
    let drop_r = drop_edge_radius(dir_drop, cam.drop_radius_um);
    let rim_r = drop_edge_radius(dir_drop, cam.plasma_rim_um);

    // Thin translucent amber blood plasma meniscus around the 10 mm drop (tints pink if hemolyzed!)
    let plasma_mask = smoothstep(rim_r + 25.0, rim_r - 55.0, dist_dish);
    let plasma_col = mix(
        select(vec3<f32>(0.94, 0.91, 0.82), vec3<f32>(0.045, 0.042, 0.038), is_dark),
        select(vec3<f32>(0.92, 0.66, 0.66), vec3<f32>(0.18, 0.04, 0.05), is_dark),
        clamp(cam.hemolysis_frac * 1.4, 0.0, 0.85)
    );
    var macro_col = mix(glass_bg, plasma_col, plasma_mask * 0.92);

    // Real 10 mm (~50 uL, 250M RBCs) domed crimson drop of blood right in the center of the Petri dish!
    let o2_sat = hill_o2_sat(cam.dish_oxygen);
    let drop_oxy = vec3<f32>(0.56, 0.045, 0.042);   // Deep glossy arterial whole blood
    let drop_deoxy = vec3<f32>(0.28, 0.025, 0.075); // Dark venous whole blood
    let drop_base = mix(drop_deoxy, drop_oxy, o2_sat);

    let drop_mask = smoothstep(drop_r + 35.0, drop_r - 180.0, dist_dish);
    if (drop_mask > 0.001) {
        let rf = clamp(dist_dish / max(drop_r, 1.0), 0.0, 1.0);
        // Thick glossy domed center (deeper dark ruby) thinning smoothly to bright translucent crimson at the rim!
        let dome_thick = sqrt(max(0.0, 1.0 - rf * rf * 0.92));
        let rim_bright = mix(drop_base * 1.55 + vec3<f32>(0.14, 0.02, 0.02), drop_base * 0.72, dome_thick);
        // Soft curved liquid meniscus specular highlight on top-left of the 10 mm blood drop
        let lamp = normalize(vec2<f32>(-0.7, -0.7));
        let spec_p = (world_um / max(drop_r, 1.0)) - lamp * 0.36;
        let spec_hl = exp(-dot(spec_p, spec_p) * 14.0) * 0.24 * (1.0 - cam.cell_blend);
        // Subtle dark capillary rim line around the blood drop meniscus
        let cap_rim = exp(-pow((dist_dish - drop_r) / max(60.0, 1.5 / max(cam.px_per_um, 1e-4)), 2.0)) * 0.28;
        let drop_col = rim_bright * (1.0 - cap_rim) + vec3<f32>(0.98, 0.88, 0.86) * spec_hl;
        macro_col = mix(macro_col, drop_col, drop_mask);
    }

    // Subtle plasma rim meniscus edge
    let pls_edge = exp(-pow((dist_dish - rim_r) / max(18.0, 1.4 / max(cam.px_per_um, 1e-4)), 2.0)) * 0.18;
    macro_col = mix(macro_col, select(vec3<f32>(0.72, 0.70, 0.66), vec3<f32>(0.24, 0.26, 0.28), is_dark), pls_edge);

    // =========================================================================
    // 3. SCALE 2 — TRUE-SCALE 7.82 um DEFORMABLE RED BLOOD CELLS!
    // =========================================================================
    var col = macro_col;
    var rbc_inside_mask = 0.0;

    if (cam.cell_blend > 0.005) {
        let g = load_g(px, dims);
        let c_raw = load_c(px, dims);
        rbc_inside_mask = clamp(g.b, 0.0, 1.0);

        let h_c = 1.0 - exp(-g.r * 1.4);
        let h_r = 1.0 - exp(-load_g(px + vec2<i32>(1, 0), dims).r * 1.4);
        let h_l = 1.0 - exp(-load_g(px - vec2<i32>(1, 0), dims).r * 1.4);
        let h_d = 1.0 - exp(-load_g(px + vec2<i32>(0, 1), dims).r * 1.4);
        let h_u = 1.0 - exp(-load_g(px - vec2<i32>(0, 1), dims).r * 1.4);
        let grad = vec2<f32>(h_r - h_l, h_d - h_u) * 0.5;
        let light_dir = normalize(vec2<f32>(-0.7, -0.7));
        let relief = clamp(dot(grad, light_dir) * 2.4 * smoothstep(1.2, 6.0, cam.px_per_um), -0.38, 0.38);

        let rim = 1.0 - exp(-g.g * 1.35);
        let alpha = 1.0 - exp(-c_raw.a * 1.45);
        let obj_col = select(vec3<f32>(0.8), clamp(c_raw.rgb / max(c_raw.a, 1e-4), vec3<f32>(0.0), vec3<f32>(1.0)), c_raw.a > 1e-4);

        // Background at cellular scale is plasma inside the drop, or clean empty glass outside the drop!
        let cell_bg = mix(glass_bg, plasma_col, plasma_mask * 0.95);
        var cell_col = cell_bg;
        if (!is_dark) {
            cell_col = mix(cell_bg, obj_col, alpha * 0.94);
            if (relief >= 0.0) {
                cell_col = mix(cell_col, cell_col * 0.65 + vec3<f32>(0.38), relief * 0.48);
            } else {
                cell_col *= (1.0 + relief * 0.40);
            }
            cell_col = mix(cell_col, obj_col * 0.52, rim * 0.24);
        } else {
            let body_g = obj_col * (alpha * 0.72 + rim * 0.35);
            let edge_hi = mix(vec3<f32>(0.95, 0.80, 0.78), obj_col * 0.65 + vec3<f32>(0.42), alpha) * (rim * 0.62);
            let raw_d = cell_bg + body_g + edge_hi + vec3<f32>(max(0.0, relief) * 0.22);
            cell_col = raw_d / (vec3<f32>(1.0) + raw_d * 0.18);
        }

        col = mix(macro_col, cell_col, cam.cell_blend);
    }

    // =========================================================================
    // 4. SCALE 3 — 1:1 5.5 nm HEMOGLOBIN TETRAMERS + 70 nm SPECTRIN MESH INSIDE RBC!
    // =========================================================================
    if (cam.nano_blend > 0.005 && rbc_inside_mask > 0.02) {
        let px_per_nm = cam.px_per_um * 0.001;
        let world_nm = cam.nano_cam_local_nm + screen_rel / max(px_per_nm, 1e-5);
        let n_sample = load_n(px, dims);

        // Aqueous cytosolic solvent + 70 nm spectrin-actin triangular cortical meshwork behind the Hb soup!
        let spec_w = spectrin_mesh_70nm(world_nm);
        let solvent_bg = select(vec3<f32>(0.16, 0.05, 0.06), vec3<f32>(0.04, 0.015, 0.02), is_dark);
        let spec_col = vec3<f32>(0.52, 0.42, 0.36);
        let nano_bg = mix(solvent_bg, spec_col, spec_w * 0.42);
        let nano_final = mix(nano_bg, n_sample.rgb, n_sample.a);

        // Cross-fade seamlessly INSIDE the RBC's real flexing lipid membrane only!
        col = mix(col, nano_final, cam.nano_blend * rbc_inside_mask);
    }

    // Subtle 8-bit dithering to prevent gradient banding (zero visible noise!)
    let dseed = u32(px.x) * 374761393u + u32(px.y) * 668265263u;
    let dither = (rand01(dseed) + rand01(dseed ^ 0x9E3779B9u) - 1.0) * (0.85 / 255.0);
    col += vec3<f32>(dither);

    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
