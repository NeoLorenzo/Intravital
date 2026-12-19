// Pass 4: Crisp Direct Physical Circular Borosilicate Glass Petri Dish Compositor!
// ZERO fake microscope focus-blur LARP, ZERO fake camera noise!
// View 0: Physical Blood (Bright Petri Dish — translucent crimson biconcave RBCs + packed Hb chaos)
// View 1: Molecular Cutaway (Crisp Dark Stage — high-contrast double lipid walls + crowded Hb/O2/Spectrin/ATP)
// View 2: Fluid Shear & Oxygen Field (Live circular Petri dish current + dissolved O2 map)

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
@group(0) @binding(1) var tex_geom: texture_2d<f32>;
@group(0) @binding(2) var tex_color: texture_2d<f32>;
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

fn load_g(p: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
    return textureLoad(tex_geom, clamp(p, vec2<i32>(0), dims - vec2<i32>(1)), 0);
}

fn load_c(p: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
    return textureLoad(tex_color, clamp(p, vec2<i32>(0), dims - vec2<i32>(1)), 0);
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
    let dims = vec2<i32>(textureDimensions(tex_geom, 0));
    let px = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0), dims - vec2<i32>(1));

    let screen_rel = (in.uv - vec2<f32>(0.5)) * cam.viewport;
    let world_pos = cam.center + screen_rel / cam.zoom;
    let dish_c = vec2<f32>(cam.world_size * 0.5);
    let rel_dish = world_pos - dish_c;
    let dist_dish = length(rel_dish);
    let dish_r = cam.dish_radius;

    // 1. Dark lab bench + realistic borosilicate glass Petri dish wall & soft drop shadow
    let glass_outer = dish_r + 34.0;
    if (dist_dish > dish_r) {
        let stage_bg = vec3<f32>(0.052, 0.058, 0.068);
        let v_stage = 1.0 - dot(in.uv - vec2<f32>(0.5), in.uv - vec2<f32>(0.5)) * 0.30;
        var col = stage_bg * v_stage;

        let lamp_dir = normalize(vec2<f32>(-0.7, -0.7));
        let d_sh = length(rel_dish + lamp_dir * 26.0) - glass_outer;
        col *= (1.0 - smoothstep(56.0, 0.0, max(d_sh, 0.0)) * 0.58);

        if (dist_dish <= glass_outer) {
            let u = (dist_dish - dish_r) / (glass_outer - dish_r);
            let rim_n = rel_dish / max(dist_dish, 1.0);
            let spec = pow(max(0.0, dot(rim_n, -lamp_dir)), 2.2);
            let bevel = sin(u * PI);
            let inner_band = exp(-pow((u - 0.15) * 14.0, 2.0));
            let outer_band = exp(-pow((u - 0.85) * 14.0, 2.0));
            let glass_col = vec3<f32>(0.22, 0.25, 0.28)
                + vec3<f32>(0.42, 0.45, 0.48) * (inner_band * 0.55 + outer_band * 0.45)
                + vec3<f32>(0.36, 0.38, 0.40) * (spec * bevel * 0.85);
            col = mix(col, glass_col, smoothstep(1.0, 0.88, u));
        }
        return vec4<f32>(col, 1.0);
    }

    // 2. Crisp physical geometry & premultiplied molecular color readout (ZERO fake blur!)
    let g = load_g(px, dims);
    let c_raw = load_c(px, dims);

    let h_c = 1.0 - exp(-g.r * 1.45);
    let h_r = 1.0 - exp(-load_g(px + vec2<i32>(1, 0), dims).r * 1.45);
    let h_l = 1.0 - exp(-load_g(px - vec2<i32>(1, 0), dims).r * 1.45);
    let h_d = 1.0 - exp(-load_g(px + vec2<i32>(0, 1), dims).r * 1.45);
    let h_u = 1.0 - exp(-load_g(px - vec2<i32>(0, 1), dims).r * 1.45);

    let grad = vec2<f32>(h_r - h_l, h_d - h_u) * 0.5;
    let light_dir = normalize(vec2<f32>(-0.7, -0.7));
    let relief = clamp(dot(grad, light_dir) * 2.6 * cam.contrast * smoothstep(0.25, 1.6, cam.zoom), -0.42, 0.42);

    let rim = 1.0 - exp(-g.g * 1.35);
    let alpha = 1.0 - exp(-c_raw.a * 1.45);
    let obj_col = select(vec3<f32>(0.85), clamp(c_raw.rgb / max(c_raw.a, 1e-4), vec3<f32>(0.0), vec3<f32>(1.0)), c_raw.a > 1e-4);

    let meniscus = smoothstep(dish_r - 22.0, dish_r, dist_dish) * 0.14;
    var final_col = vec3<f32>(0.0);

    // =========================================================================
    // VIEW 0: PHYSICAL BLOOD (CLEAN BRIGHT PETRI DISH + PACKED CROWDED HB!)
    // =========================================================================
    if (cam.view_mode == 0u) {
        // Warm straw-tinted blood plasma inside the circular Petri dish
        let plasma_bg = vec3<f32>(0.945, 0.935, 0.905) * (1.0 - meniscus);
        var col = mix(plasma_bg, obj_col, alpha * 0.94);
        // Subtle crisp 3D shading on flexing membranes & packed globular hemoglobin molecules
        if (relief >= 0.0) {
            col = mix(col, col * 0.6 + vec3<f32>(0.42), relief * 0.55);
        } else {
            col *= (1.0 + relief * 0.45);
        }
        // Crisp dark-crimson membrane rim contrast
        col = mix(col, obj_col * 0.55, rim * 0.22);
        final_col = col;
    }
    // =========================================================================
    // VIEW 1: MOLECULAR CUTAWAY (ULTRA-CRISP DARK STAGE — SEE EVERY MOLECULE!)
    // =========================================================================
    else if (cam.view_mode == 1u) {
        let dark_bg = vec3<f32>(0.022, 0.026, 0.034);
        let body_glow = obj_col * (alpha * 0.78 + rim * 0.35);
        let edge_hi = mix(vec3<f32>(0.92, 0.84, 0.82), obj_col * 0.65 + vec3<f32>(0.42), alpha) * (rim * 0.58);
        let raw_c = dark_bg + body_glow + edge_hi + vec3<f32>(max(0.0, relief) * 0.25);
        final_col = raw_c / (vec3<f32>(1.0) + raw_c * 0.18);
        final_col += vec3<f32>(0.08, 0.10, 0.12) * smoothstep(dish_r - 12.0, dish_r, dist_dish);
    }
    // =========================================================================
    // VIEW 2: FLUID SHEAR CURRENT & DISSOLVED OXYGEN MAP
    // =========================================================================
    else {
        let fv = sample_fluid_world(world_pos);
        let spd = fv.w;
        let curl = fv.z;
        let po2 = dish_o2_at(world_pos, cam.dish_oxygen, cam.o2_gradient_mode, 0u, vec4<f32>(0.0));
        let o2_bg = mix(vec3<f32>(0.05, 0.04, 0.12), vec3<f32>(0.04, 0.14, 0.22), po2);
        let flow_col = vec3<f32>(0.10, 0.36, 0.48) * clamp(spd * 0.045, 0.0, 0.75)
            + vec3<f32>(0.15, 0.55, 0.70) * clamp(curl * 0.25, 0.0, 0.6)
            + vec3<f32>(0.68, 0.32, 0.18) * clamp(-curl * 0.25, 0.0, 0.6);
        final_col = o2_bg + flow_col + obj_col * (alpha * 0.85 + rim * 0.45);
    }

    if (cam.brush_active > 0.5) {
        let bd = length(world_pos - cam.brush_pos_rad.xy);
        let br = max(cam.brush_pos_rad.z, 10.0);
        let ring = exp(-pow((bd - br) * cam.zoom * 0.55, 2.0));
        final_col = mix(final_col, vec3<f32>(0.25, 0.75, 0.98), ring * 0.55);
    }

    // Gentle 8-bit dithering only (eliminates gradient banding, zero visible grain!)
    let dseed = u32(px.x) * 374761393u + u32(px.y) * 668265263u;
    let dither = (rand01(dseed) + rand01(dseed ^ 0x9E3779B9u) - 1.0) * (0.9 / 255.0);
    final_col += vec3<f32>(dither);

    return vec4<f32>(clamp(final_col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
