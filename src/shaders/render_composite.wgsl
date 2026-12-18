// Phase 3 Full-Screen Optical Microscope Composite Shader:
// - Lens 0: Real DIC (Differential Interference Contrast) brightfield — 3D liquid-glass relief in illuminated water!
// - Lens 1: Real Phase-Contrast brightfield — cool slate-gray optics with crisp bright phase halos & dark organelles!
// - Lens 2: Real Optical Darkfield — silvery translucent edge refraction on deep charcoal slide (no neon)!
// - Lens 3: Live 2D Fluid Wake & Chemistry — swirling micro-vortices + dissolved minerals + organic floc!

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
@group(0) @binding(4) var opt_interior: texture_2d<f32>;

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

fn load_int(coord: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
    return textureLoad(opt_interior, clamp(coord, vec2<i32>(0), dims - vec2<i32>(1)), 0);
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

    // Sample optical thickness & compute exact Wollaston-prism optical phase gradient!
    let t_c = load_thick(px_i, dims);
    let t_l = load_thick(px_i + vec2<i32>(-1, 0), dims).a;
    let t_r = load_thick(px_i + vec2<i32>( 1, 0), dims).a;
    let t_u = load_thick(px_i + vec2<i32>( 0,-1), dims).a;
    let t_d = load_thick(px_i + vec2<i32>( 0, 1), dims).a;
    // Also wider 2px gradient for soft phase-contrast halo & broad liquid-glass bevel
    let t_l2 = load_thick(px_i + vec2<i32>(-2, 0), dims).a;
    let t_r2 = load_thick(px_i + vec2<i32>( 2, 0), dims).a;
    let t_u2 = load_thick(px_i + vec2<i32>( 0,-2), dims).a;
    let t_d2 = load_thick(px_i + vec2<i32>( 0, 2), dims).a;

    let h = t_c.a;
    let grad_h = vec2<f32>(t_r - t_l, t_d - t_u) * 0.65 + vec2<f32>(t_r2 - t_l2, t_d2 - t_u2) * 0.35;
    let grad_mag = length(grad_h);
    let lap_h = (t_l2 + t_r2 + t_u2 + t_d2) * 0.25 - h;

    // Sample Voronoi interior + organelle optical density & detect razor-sharp polygonal cell walls!
    let i_c = load_int(px_i, dims);
    let i_l = load_int(px_i + vec2<i32>(-1, 0), dims);
    let i_r = load_int(px_i + vec2<i32>( 1, 0), dims);
    let i_u = load_int(px_i + vec2<i32>( 0,-1), dims);
    let i_d = load_int(px_i + vec2<i32>( 0, 1), dims);

    let has_cell = i_c.b > 0.002;
    let org_c = i_c.r;
    let grad_org = vec2<f32>(i_r.r - i_l.r, i_d.r - i_u.r);

    // Exact Voronoi cell-wall seam detection between two adjacent bonded cells!
    var voronoi_wall: f32 = 0.0;
    if (has_cell) {
        let diff_l = select(0.0, 1.0, i_l.b > 0.002 && abs(i_l.b - i_c.b) > 0.0005);
        let diff_r = select(0.0, 1.0, i_r.b > 0.002 && abs(i_r.b - i_c.b) > 0.0005);
        let diff_u = select(0.0, 1.0, i_u.b > 0.002 && abs(i_u.b - i_c.b) > 0.0005);
        let diff_d = select(0.0, 1.0, i_d.b > 0.002 && abs(i_d.b - i_c.b) > 0.0005);
        voronoi_wall = clamp((diff_l + diff_r + diff_u + diff_d) * 0.55, 0.0, 1.0);
    }

    // Subtle organism/cell selection highlight
    let sel_val = i_c.a;
    let sel_edge = select(
        0.0,
        1.0,
        (sel_val > 0.2) && (i_l.a < 0.2 || i_r.a < 0.2 || i_u.a < 0.2 || i_d.a < 0.2)
    );

    // Unpremultiplied natural biological pigment color
    let pigment = select(vec3<f32>(0.55, 0.58, 0.56), t_c.rgb / max(h, 0.001), h > 0.01);

    // Sample fluid & chemical soup inside dish
    let f = sample_field_dish(world_pos);
    let u_fl = sample_fluid_dish(world_pos);
    let light = clamp(f.x, 0.0, 1.5);
    let minerals = clamp(f.y, 0.0, 4.0);
    let organics = clamp(f.z, 0.0, 4.0);

    // Subtle shallow-depth-of-field out-of-focus suspended micro-particles in the liquid
    var bokeh_speck: f32 = 0.0;
    if (dist_c < dish_r) {
        let tile = 52.0;
        let cid = floor(world_pos / tile);
        let cuv = fract(world_pos / tile) - 0.5;
        let rnd = hash21(cid);
        if (rnd > 0.78) {
            let jit = vec2<f32>(hash21(cid + 19.3), hash21(cid + 73.1)) - 0.5;
            let drift = vec2<f32>(sin(cam.time * 0.16 + rnd * 14.0), cos(cam.time * 0.13 + rnd * 11.0)) * 0.06;
            let bd = length(cuv - jit * 0.52 + drift);
            bokeh_speck = smoothstep(0.18, 0.02, bd) * (rnd - 0.78) * 1.4;
        }
    }

    // DIC Wollaston shear axis (45-degree oblique Nomarski illumination)
    let shear_axis = normalize(vec2<f32>(-0.707, -0.707));
    let dic_body = clamp(dot(grad_h, shear_axis) * 2.8 * cam.optical_contrast, -1.0, 1.0);
    let dic_org = clamp(dot(grad_org, shear_axis) * 2.1 * cam.optical_contrast, -0.75, 0.75);
    let body_mask = smoothstep(0.06, 0.24, h);

    var dish_col = vec3<f32>(0.0);
    var stage_col = vec3<f32>(0.0);

    if (cam.lens_mode == 0u) {
        // ========== LENS 0: REAL DIC (DIFFERENTIAL INTERFERENCE CONTRAST) MICROSCOPY ==========
        // Warm-alabaster optical condenser brightfield illumination across the glass slide
        stage_col = vec3<f32>(0.075, 0.082, 0.092);
        let base_water = mix(vec3<f32>(0.68, 0.72, 0.73), vec3<f32>(0.85, 0.87, 0.85), clamp(light, 0.0, 1.0));
        dish_col = base_water;

        // Subtle dissolved organic floc clouds drifting softly in illuminated water (never garish!)
        let org_cloud = (1.0 - exp(-organics * 1.15)) * 0.16 * cam.show_fields;
        dish_col = mix(dish_col, vec3<f32>(0.66, 0.61, 0.48), org_cloud);
        // Out-of-focus background bokeh debris (slight translucent darkening + tiny bright core)
        dish_col -= vec3<f32>(0.035, 0.032, 0.028) * bokeh_speck;

        // Translucent living organism cytoplasm absorption (beer-lambert optical transmission!)
        let absorb = 1.0 - exp(-h * 0.58);
        let cyto_tint = mix(vec3<f32>(0.90, 0.92, 0.90), pigment * 1.12, 0.62);
        dish_col = mix(dish_col, dish_col * cyto_tint, absorb * body_mask);

        // Internal organelles (chloroplasts, nuclei, vacuoles, myofibrils) absorb light softly + 3D DIC relief
        let org_tint = mix(pigment * 0.65, vec3<f32>(0.24, 0.30, 0.26), 0.35);
        dish_col = mix(dish_col, org_tint, clamp(org_c * 0.44, 0.0, 0.62) * body_mask);

        // Crisp translucent polygonal Voronoi cell wall between bonded cells!
        dish_col = mix(dish_col, dish_col * 0.74, voronoi_wall * 0.68 * body_mask);

        // Nomarski DIC 3D liquid-glass relief (silvery highlight on light-facing bevel, soft slate shadow opposite!)
        let relief = dic_body * 0.34 + dic_org * 0.22 * body_mask;
        dish_col += select(
            vec3<f32>(0.90, 0.94, 0.98) * relief,   // cool shadow absorption
            vec3<f32>(1.00, 0.99, 0.95) * relief,   // warm crisp refractive glass highlight
            relief >= 0.0
        );

        // Delicate refractive membrane rim definition
        let outer_rim = clamp(grad_mag * 0.85, 0.0, 1.0) * (1.0 - smoothstep(0.45, 0.95, h));
        dish_col -= vec3<f32>(0.09, 0.10, 0.11) * outer_rim * 0.55;

        // Selection ring in crisp optical teal
        if (sel_val > 0.2) {
            dish_col = mix(dish_col, vec3<f32>(0.08, 0.48, 0.56), sel_edge * 0.85 + select(0.06, 0.12, sel_val > 0.75));
        }
    } else if (cam.lens_mode == 1u) {
        // ========== LENS 1: REAL PHASE-CONTRAST MICROSCOPY ==========
        stage_col = vec3<f32>(0.06, 0.07, 0.08);
        dish_col = mix(vec3<f32>(0.50, 0.55, 0.58), vec3<f32>(0.65, 0.70, 0.72), clamp(light, 0.0, 1.0));
        dish_col = mix(dish_col, vec3<f32>(0.52, 0.50, 0.44), (1.0 - exp(-organics * 1.1)) * 0.14 * cam.show_fields);
        dish_col -= vec3<f32>(0.04) * bokeh_speck;

        // Authentic phase-contrast optical signature: bright white halo OUTSIDE membrane, dark refractive interior!
        let phase_halo = clamp(lap_h * 2.2 * cam.optical_contrast, -0.45, 0.55);
        dish_col += vec3<f32>(0.92, 0.96, 0.98) * max(phase_halo, 0.0) * 0.75;
        let dark_body = (1.0 - exp(-h * 0.95)) * body_mask;
        dish_col = mix(dish_col, mix(vec3<f32>(0.24, 0.29, 0.32), pigment * 0.55, 0.32), dark_body * 0.65);
        dish_col = mix(dish_col, vec3<f32>(0.14, 0.18, 0.21), clamp(org_c * 0.65 + voronoi_wall * 0.45, 0.0, 0.85) * body_mask);
        dish_col += vec3<f32>(0.85, 0.92, 0.95) * dic_body * 0.12;

        if (sel_val > 0.2) {
            dish_col = mix(dish_col, vec3<f32>(0.95, 0.98, 1.0), sel_edge * 0.85);
        }
    } else if (cam.lens_mode == 2u) {
        // ========== LENS 2: REAL OPTICAL DARKFIELD MICROSCOPY (Silvery Glass, No Neon!) ==========
        stage_col = vec3<f32>(0.014, 0.018, 0.022);
        dish_col = vec3<f32>(0.022, 0.028, 0.036) + vec3<f32>(0.014, 0.020, 0.024) * light * cam.show_fields;
        dish_col += vec3<f32>(0.075, 0.062, 0.038) * (1.0 - exp(-organics * 1.1)) * cam.show_fields;
        dish_col += vec3<f32>(0.08, 0.09, 0.10) * bokeh_speck;

        // Real darkfield scatters oblique white/silver light off refractive membrane edges & organelles
        let edge_scatter = clamp(grad_mag * 2.2 * cam.optical_contrast, 0.0, 1.2);
        let wall_scatter = voronoi_wall * 0.55 * body_mask;
        let org_scatter = (length(grad_org) * 1.1 + org_c * 0.35) * body_mask;
        let body_fill = (1.0 - exp(-h * 0.65)) * 0.28 * body_mask;

        let silver_tint = mix(vec3<f32>(0.84, 0.88, 0.90), pigment * 1.35, 0.45);
        dish_col += pigment * body_fill;
        dish_col += silver_tint * (edge_scatter * 0.72 + wall_scatter * 0.48 + org_scatter * 0.55);

        if (sel_val > 0.2) {
            dish_col += vec3<f32>(0.82, 0.94, 1.0) * (sel_edge * 0.8 + 0.08);
        }
    } else {
        // ========== LENS 3: LIVE 2D MICRO-FLUID WAKE & CLOSED CHEMISTRY ==========
        stage_col = vec3<f32>(0.02, 0.025, 0.035);
        let speed = length(u_fl);
        // Subtle animated flow-line texture advected along local velocity vector
        let flow_angle = atan2(u_fl.y, u_fl.x);
        let flow_stripe = 0.5 + 0.5 * sin((world_pos.x * cos(flow_angle) + world_pos.y * sin(flow_angle)) * 0.25 - cam.time * 4.0);
        let wake_glow = clamp(speed * 0.12, 0.0, 1.0) * (0.45 + 0.55 * flow_stripe);

        dish_col = vec3<f32>(0.025, 0.035, 0.052);
        dish_col += vec3<f32>(0.05, 0.30, 0.42) * (1.0 - exp(-minerals * 1.3)); // Inorganic Minerals (cyan-teal)
        dish_col += vec3<f32>(0.68, 0.44, 0.08) * (1.0 - exp(-organics * 1.8)); // Organic Detritus (amber)
        dish_col += vec3<f32>(0.55, 0.82, 1.00) * wake_glow * 0.75;             // Live 2D micro-fluid wake vortices!

        // Crisp translucent cell overlay
        let edge = clamp(grad_mag * 1.8 + voronoi_wall * 0.6, 0.0, 1.0);
        dish_col = mix(dish_col, pigment * 1.2, body_mask * 0.45);
        dish_col += vec3<f32>(0.88, 0.94, 0.98) * edge * 0.55;
    }

    // Smooth curved borosilicate glass Petri dish rim + liquid meniscus shadow!
    let aa = max(1.6 / cam.zoom, 1.2);
    let inside_mask = 1.0 - smoothstep(dish_r - aa, dish_r + aa, dist_c);

    // Subtle meniscus optical refraction right inside the curved glass wall
    let meniscus_d = dish_r - dist_c;
    if (meniscus_d > 0.0 && meniscus_d < 42.0) {
        let men = exp(-meniscus_d * 0.095);
        if (cam.lens_mode <= 1u) {
            // Brightfield meniscus casts a soft realistic curved glass shadow inside the rim
            dish_col *= 1.0 - men * (0.28 - 0.12 * rim_sun);
        } else {
            dish_col += vec3<f32>(0.18, 0.24, 0.28) * men * (0.25 + 0.55 * rim_sun);
        }
    }

    var col = mix(stage_col, dish_col, inside_mask);

    // Thick borosilicate glass rim cylinder around the circular dish
    let glass_outer_r = dish_r + 28.0;
    let glass_body = smoothstep(dish_r - aa, dish_r + 3.0, dist_c)
                   * (1.0 - smoothstep(glass_outer_r - 3.0, glass_outer_r + aa, dist_c));
    let inner_bevel = exp(-pow((dist_c - dish_r) / max(3.2, 2.2 / cam.zoom), 2.0));
    let outer_bevel = exp(-pow((dist_c - glass_outer_r) / max(3.6, 2.4 / cam.zoom), 2.0));
    let glint = pow(rim_sun, 3.0) * 0.85 + pow(1.0 - rim_sun, 4.0) * 0.28;

    let glass_base = select(vec3<f32>(0.24, 0.28, 0.32), vec3<f32>(0.54, 0.58, 0.60), cam.lens_mode <= 1u);
    let glint_col = vec3<f32>(0.90, 0.94, 0.96);
    col = mix(col, glass_base, glass_body * 0.42);
    col += mix(glass_base, glint_col, 0.45 + 0.55 * glint) * inner_bevel * (0.36 + 0.48 * glint);
    col += mix(glass_base, glint_col, 0.35 + 0.50 * glint) * outer_bevel * (0.28 + 0.42 * glint);

    // Interactive pipette / stir ring overlay
    if (cam.brush_active > 0.5) {
        let bd = length(world_pos - cam.brush_pos_rad.xy);
        let ring_w = max(1.6 / cam.zoom, 0.6);
        let ring = exp(-pow((bd - cam.brush_pos_rad.z) / ring_w, 2.0));
        let ring_col = select(vec3<f32>(0.85, 0.94, 1.0), vec3<f32>(0.10, 0.32, 0.42), cam.lens_mode <= 1u);
        col = mix(col, ring_col, clamp(ring * 0.75, 0.0, 1.0));
    }

    // Subtle real camera sensor micro-grain + optical eyepiece vignette
    let grain = (hash21(v_in.clip_pos.xy + fract(cam.time) * 100.0) - 0.5) * 0.014;
    let vig_d = length((v_in.uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(1.12, 1.0));
    let vignette = 1.0 - smoothstep(0.55, 1.02, vig_d) * 0.18;
    col = clamp((col + vec3<f32>(grain)) * vignette, vec3<f32>(0.0), vec3<f32>(1.0));

    return vec4<f32>(col, 1.0);
}
