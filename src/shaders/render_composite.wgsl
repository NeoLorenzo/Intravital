// Master Optical Microscope & Anatomical Human Circulatory System Compositor!
// - Multi-layer Beer-Lambert light transmission (tex_absorb) + Depth-tested Front-Surface relief (tex_front, ZERO X-ray ghosting!)
// - Real adjustable microscope focal-plane optical blur & Becke refractive diffraction halo!
// - Mode 0: Pure Still Microscope Slide | Mode 1: Anatomical Beating Heart, One-Way Valves, Lungs & Systemic Tissue!

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var tex_absorb: texture_2d<f32>;
@group(0) @binding(2) var tex_front: texture_2d<f32>;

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
fn load_fr(p: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
    return textureLoad(tex_front, clamp(p, vec2<i32>(0), dims - vec2<i32>(1)), 0);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(tex_absorb, 0));
    let px = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0), dims - vec2<i32>(1));

    let screen_rel = (in.uv - vec2<f32>(0.5)) * cam.viewport;
    let world_um = cam.cam_um + screen_rel / max(cam.px_per_um, 1e-4);

    let vig_r2 = dot(in.uv - vec2<f32>(0.5), in.uv - vec2<f32>(0.5));
    let koehler = 1.0 - vig_r2 * 0.14;

    // =========================================================================
    // 1. REAL MICROSCOPE DEPTH-OF-FIELD OPTICAL BLUR + FRONT-SURFACE SAMPLING!
    // =========================================================================
    let fr_c = load_fr(px, dims);
    let abs_c = load_abs(px, dims);
    let signed_defocus = fr_c.b; // < 0 below focus, > 0 above focus!
    let blur_r = clamp(abs(signed_defocus) * cam.dof_strength * clamp(cam.px_per_um * 0.28, 0.0, 5.5), 0.0, 5.5);

    var ab = abs_c;
    var fr = fr_c;
    if (blur_r > 0.65 && (abs_c.a > 0.002 || fr_c.a > 0.002)) {
        let ir = i32(round(blur_r));
        var ab_s = abs_c * 2.0;
        var fr_s = fr_c * 2.0;
        ab_s += load_abs(px + vec2<i32>( ir,  0), dims) + load_abs(px + vec2<i32>(-ir,  0), dims);
        ab_s += load_abs(px + vec2<i32>( 0,  ir), dims) + load_abs(px + vec2<i32>( 0, -ir), dims);
        ab_s += (load_abs(px + vec2<i32>( ir,  ir), dims) + load_abs(px + vec2<i32>(-ir,  ir), dims)
              +  load_abs(px + vec2<i32>( ir, -ir), dims) + load_abs(px + vec2<i32>(-ir, -ir), dims)) * 0.7;
        fr_s += load_fr(px + vec2<i32>( ir,  0), dims) + load_fr(px + vec2<i32>(-ir,  0), dims);
        fr_s += load_fr(px + vec2<i32>( 0,  ir), dims) + load_fr(px + vec2<i32>( 0, -ir), dims);
        fr_s += (load_fr(px + vec2<i32>( ir,  ir), dims) + load_fr(px + vec2<i32>(-ir,  ir), dims)
              +  load_fr(px + vec2<i32>( ir, -ir), dims) + load_fr(px + vec2<i32>(-ir, -ir), dims)) * 0.7;
        ab = ab_s / 8.8;
        fr = fr_s / 8.8;
    }

    // Real microscope Becke refractive line shift when slightly out of focus!
    let becke = signed_defocus * cam.dof_strength * clamp(ab.a * 1.1, 0.0, 0.6) * 0.14;

    // Decode front-surface DIC shading, glass rim, darkfield scatter & selection
    let dic = clamp(fr.r, -1.0, 1.0);
    let rim = clamp(fr.g, 0.0, 1.0);
    let is_sel = fr_c.a > 2.5;
    let df_sc = select(fr.a, fr.a - 4.0, is_sel);

    // =========================================================================
    // 2. BACKGROUND: MODE 0 (STILL GLASS SLIDE) vs MODE 1 (CIRCULATORY ANATOMY!)
    // =========================================================================
    var bg_col = vec3<f32>(0.96, 0.945, 0.905) * koehler;
    if (cam.optics_mode == 1u) {
        bg_col = vec3<f32>(0.45, 0.47, 0.46) * koehler;
    } else if (cam.optics_mode == 2u) {
        bg_col = vec3<f32>(0.015, 0.017, 0.024);
    }

    var wall_overlay = vec3<f32>(0.0);
    var wall_alpha = 0.0;

    if (cam.sim_mode == 0u) {
        // MODE 0: Pure Still Glass Microscope Slide Coverslip Chamber (800 x 500 um)
        let half_s = cam.world_size_um * 0.5;
        let q_box = abs(world_um - half_s) - half_s + vec2<f32>(10.0);
        let sd_slide = length(max(q_box, vec2<f32>(0.0))) + min(max(q_box.x, q_box.y), 0.0) - 10.0;

        if (sd_slide > 0.0) {
            let glass_out = select(vec3<f32>(0.83, 0.85, 0.87) * koehler, vec3<f32>(0.055, 0.065, 0.08), cam.optics_mode == 2u);
            let rim_hl = exp(-pow((sd_slide - 3.0) / 3.0, 2.0));
            let rim_sh = exp(-pow((sd_slide - 9.0) / 4.0, 2.0));
            var ec = mix(bg_col * 0.88, glass_out, smoothstep(0.0, 14.0, sd_slide));
            ec += vec3<f32>(0.16, 0.18, 0.20) * rim_hl;
            ec *= (1.0 - rim_sh * 0.14);
            return vec4<f32>(clamp(ec, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
        }
        bg_col *= (1.0 - exp(-pow(abs(sd_slide) / 7.5, 2.0)) * 0.10);
    } else {
        // MODE 1: HUMAN DOUBLE-LOOP CIRCULATORY SYSTEM (Beating Heart + Valves + Lungs + Tissue!)
        let vasc = eval_vascular(world_um, cam.heart_phase);
        let sys = cardiac_systole(cam.heart_phase);
        let is_dark = cam.optics_mode == 2u;

        // Subtle anatomical organ zones behind the vessels:
        // Left side (x < 330): airy translucent Lung Alveolar Lobules!
        // Right side (x > 870): warm perfused Systemic Organ Tissue Stroma!
        // Center (490..710, 240..520): pulsing Heart Pericardium & Myocardium!
        let lung_d = length((world_um - vec2<f32>(195.0, 380.0)) / vec2<f32>(145.0, 275.0));
        let tiss_d = length((world_um - vec2<f32>(1005.0, 380.0)) / vec2<f32>(145.0, 275.0));
        let heart_d = length((world_um - vec2<f32>(600.0, 382.0)) / (vec2<f32>(138.0, 142.0) * (1.0 - 0.06 * sys)));

        let base_stage = select(vec3<f32>(0.935, 0.928, 0.915) * koehler, vec3<f32>(0.025, 0.028, 0.036), is_dark);
        let lung_tint = select(vec3<f32>(0.88, 0.94, 0.96), vec3<f32>(0.04, 0.09, 0.12), is_dark);
        let tiss_tint = select(vec3<f32>(0.95, 0.90, 0.87), vec3<f32>(0.10, 0.06, 0.05), is_dark);
        let heart_musc = select(vec3<f32>(0.76, 0.44, 0.46), vec3<f32>(0.24, 0.08, 0.09), is_dark);

        var stroma = base_stage;
        stroma = mix(stroma, lung_tint, smoothstep(1.15, 0.65, lung_d) * 0.65);
        stroma = mix(stroma, tiss_tint, smoothstep(1.15, 0.65, tiss_d) * 0.65);

        // Pulsing muscular heart silhouette around the 4 chambers!
        let heart_mask = smoothstep(1.06, 0.88, heart_d);
        let heart_rim = exp(-pow((heart_d - 0.97) / 0.04, 2.0)) * 0.25;
        stroma = mix(stroma, heart_musc, heart_mask * 0.88);
        stroma *= (1.0 - heart_rim);

        // Smoothly varying anatomical vessel wall thickness (no discontinuous steps!)
        let cap_f = smoothstep(0.55, 1.0, vasc.vessel_kind) * smoothstep(1.55, 1.0, vasc.vessel_kind);
        let hrt_f = smoothstep(2.1, 2.8, vasc.vessel_kind);
        let wall_thick = mix(mix(5.8, 3.2, cap_f), 9.0, hrt_f);
        let art_wall = select(vec3<f32>(0.84, 0.56, 0.58), vec3<f32>(0.36, 0.14, 0.16), is_dark);
        let vein_wall = select(vec3<f32>(0.64, 0.66, 0.78), vec3<f32>(0.16, 0.18, 0.30), is_dark);
        let cap_wall = select(vec3<f32>(0.82, 0.72, 0.70), vec3<f32>(0.26, 0.18, 0.18), is_dark);
        let w_col = mix(
            mix(art_wall, vein_wall, clamp(vasc.vessel_kind * 0.5, 0.0, 1.0)),
            cap_wall,
            cap_f
        );

        if (vasc.sdf > 0.0) {
            let wall_m = smoothstep(wall_thick + 2.0, 0.0, vasc.sdf);
            let outer_edge = exp(-pow((vasc.sdf - wall_thick) / 1.4, 2.0)) * 0.18;
            var out_c = mix(stroma, w_col, wall_m);
            out_c *= (1.0 - outer_edge);
            return vec4<f32>(clamp(out_c, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
        }

        // Inside vessel lumen: warm translucent plasma background with endothelial rim shadow!
        let endo_sh = exp(-pow(abs(vasc.sdf) / 3.2, 2.0)) * 0.22;
        bg_col = select(vec3<f32>(0.96, 0.935, 0.895) * koehler, vec3<f32>(0.03, 0.025, 0.035), is_dark);
        bg_col = mix(bg_col, w_col * 0.72, endo_sh);

        // Render ANIMATED ONE-WAY HEART VALVES (Aortic, Pulmonary, Mitral, Tricuspid leaflets!)
        let out_open = smoothstep(0.06, 0.26, sys);
        let in_open  = 1.0 - smoothstep(0.04, 0.22, sys);

        // Aortic valve leaflets swinging open/shut at (698, 373)
        let ao_l1 = sd_capsule(world_um, vec2<f32>(684.0, 355.0), mix(vec2<f32>(698.0, 373.0), vec2<f32>(708.0, 350.0), out_open), 2.2);
        let ao_l2 = sd_capsule(world_um, vec2<f32>(712.0, 392.0), mix(vec2<f32>(698.0, 373.0), vec2<f32>(724.0, 376.0), out_open), 2.2);
        // Pulmonary valve leaflets at (502, 387)
        let pu_l1 = sd_capsule(world_um, vec2<f32>(516.0, 405.0), mix(vec2<f32>(502.0, 387.0), vec2<f32>(492.0, 410.0), out_open), 2.2);
        let pu_l2 = sd_capsule(world_um, vec2<f32>(488.0, 368.0), mix(vec2<f32>(502.0, 387.0), vec2<f32>(476.0, 384.0), out_open), 2.2);
        // Mitral valve leaflets at (651, 336)
        let mi_l1 = sd_capsule(world_um, vec2<f32>(626.0, 335.0), mix(vec2<f32>(651.0, 336.0), vec2<f32>(636.0, 358.0), in_open), 2.2);
        let mi_l2 = sd_capsule(world_um, vec2<f32>(676.0, 338.0), mix(vec2<f32>(651.0, 336.0), vec2<f32>(666.0, 360.0), in_open), 2.2);
        // Tricuspid valve leaflets at (549, 424)
        let tr_l1 = sd_capsule(world_um, vec2<f32>(574.0, 425.0), mix(vec2<f32>(549.0, 424.0), vec2<f32>(564.0, 402.0), in_open), 2.2);
        let tr_l2 = sd_capsule(world_um, vec2<f32>(524.0, 422.0), mix(vec2<f32>(549.0, 424.0), vec2<f32>(534.0, 400.0), in_open), 2.2);

        let d_valves = min(min(min(ao_l1, ao_l2), min(pu_l1, pu_l2)), min(min(mi_l1, mi_l2), min(tr_l1, tr_l2)));
        if (d_valves < 1.2) {
            wall_alpha = smoothstep(1.2, -0.8, d_valves) * 0.92;
            wall_overlay = select(vec3<f32>(0.96, 0.92, 0.88), vec3<f32>(0.88, 0.82, 0.78), is_dark);
        }
    }

    // =========================================================================
    // 3. EXACT MULTI-LAYER BEER-LAMBERT + FRONT-SURFACE 3D MICROSCOPY OPTICS!
    // =========================================================================
    let trans = exp(-ab.rgb);
    var col = bg_col;

    if (cam.optics_mode == 0u) {
        // BRIGHTFIELD + FRONT-SURFACE DIC (Authentic pale golden-rose single RBC -> rich ruby overlap!)
        col = bg_col * trans;
        // Front-surface-only 3D DIC relief (ZERO X-ray ghosting from cells behind!)
        if (dic > 0.0) {
            col = mix(col, col * 0.76 + vec3<f32>(0.28, 0.25, 0.22), dic * 0.34);
        } else {
            col *= (1.0 + dic * 0.24);
        }
        // Subtle crisp Fresnel refractive membrane edge (n=1.40 vs 1.334) + Becke focal shift
        col *= (1.0 - rim * 0.22);
        col += vec3<f32>(becke);
    } else if (cam.optics_mode == 1u) {
        // PHASE CONTRAST (Bright refractive diffraction halo around frontmost membranes!)
        let ab_l = load_abs(px + vec2<i32>(-2, 0), dims).a;
        let ab_r = load_abs(px + vec2<i32>( 2, 0), dims).a;
        let ab_u = load_abs(px + vec2<i32>( 0,-2), dims).a;
        let ab_d = load_abs(px + vec2<i32>( 0, 2), dims).a;
        let neigh_max = max(max(ab_l, ab_r), max(ab_u, ab_d));
        let phase_halo = clamp((neigh_max - ab.a) * 1.15, 0.0, 1.0);

        let body_pc = bg_col * (0.34 + 0.66 * trans) * vec3<f32>(1.06, 0.95, 0.92);
        col = body_pc + vec3<f32>(0.40, 0.42, 0.39) * phase_halo;
        col = mix(col, vec3<f32>(0.94, 0.95, 0.92), rim * 0.42);
        col *= (1.0 + dic * 0.22);
    } else {
        // DARKFIELD (Luminous glowing golden-rose frontmost rims on velvet black!)
        let body_glow = (vec3<f32>(1.0) - trans) * vec3<f32>(0.85, 0.22, 0.16);
        let rim_glow = vec3<f32>(1.00, 0.80, 0.66) * (clamp(df_sc, 0.0, 1.5) * 0.72 + rim * 0.36);
        let raw_df = bg_col + body_glow * 0.72 + rim_glow + vec3<f32>(max(0.0, dic) * 0.18);
        col = raw_df / (vec3<f32>(1.0) + raw_df * 0.22);
    }

    // Draw animated one-way heart valve leaflets crisply over the flowing blood!
    if (wall_alpha > 0.01) {
        col = mix(col, wall_overlay, wall_alpha);
    }

    // Selected RBC crisp cyan outline highlight
    if (is_sel) {
        col = mix(col, vec3<f32>(0.18, 0.86, 1.0), 0.24 + rim * 0.62);
    }

    // Interactive pipette cursor ring
    if (cam.brush_mode != 0u) {
        let bd = length(world_um - vec2<f32>(cam.brush_pos_x, cam.brush_pos_y));
        let ring = exp(-pow((bd - cam.brush_rad_um) / max(1.4 / max(cam.px_per_um, 0.5), 0.35), 2.0));
        col = mix(col, vec3<f32>(0.32, 0.74, 1.0), ring * 0.62);
    }

    let dseed = u32(px.x) * 374761393u + u32(px.y) * 668265263u;
    let dither = (rand01(dseed) + rand01(dseed ^ 0x9E3779B9u) - 1.0) * (0.85 / 255.0);
    col += vec3<f32>(dither);

    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
