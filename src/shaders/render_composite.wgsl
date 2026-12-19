// Master Compositor:
// - Mode 0: High-Performance Still Microscope Slide (Beer-Lambert + Depth-Tested Front DIC + Optical Focus Plane)
// - Mode 1: Museum-Grade True-Scale 120 mm Anatomical 4-Chamber Human Heart + Great Vessels
//           with True 3D Layering (Descending Aorta & Pulmonary Trunk behind Heart/Aorta),
//           Contour-Following Striated Myocardium, Trabeculae Carneae, Translucent Fibrous Valves & Chordae,
//           24,000 Rich Crimson Flow Streamlines, AND Seamless Zoom Into Real 7.82 um 3D RBCs!

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var tex_absorb: texture_2d<f32>;
@group(0) @binding(2) var tex_front: texture_2d<f32>;
@group(0) @binding(3) var tex_parcels: texture_2d<f32>;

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
fn load_pr(p: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
    return textureLoad(tex_parcels, clamp(p, vec2<i32>(0), dims - vec2<i32>(1)), 0);
}

fn shade_cells(px: vec2<i32>, dims: vec2<i32>, bg_col: vec3<f32>) -> vec3<f32> {
    let fr_c = load_fr(px, dims);
    let abs_c = load_abs(px, dims);
    let signed_defocus = fr_c.b;
    let blur_r = clamp(abs(signed_defocus) * cam.dof_strength * clamp(cam.px_per_um * 0.25, 0.0, 4.5), 0.0, 4.5);

    var ab = abs_c;
    var fr = fr_c;
    if (blur_r > 0.70 && (abs_c.a > 0.002 || fr_c.a > 0.002)) {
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

    let becke = signed_defocus * cam.dof_strength * clamp(ab.a * 1.1, 0.0, 0.6) * 0.14;
    let dic = clamp(fr.r, -1.0, 1.0);
    let rim = clamp(fr.g, 0.0, 1.0);
    let is_sel = fr_c.a > 2.5;
    let df_sc = select(fr.a, fr.a - 4.0, is_sel);

    let trans = exp(-ab.rgb);
    var col = bg_col;

    if (cam.optics_mode == 0u) {
        col = bg_col * trans;
        if (dic > 0.0) {
            col = mix(col, col * 0.76 + vec3<f32>(0.28, 0.25, 0.22), dic * 0.34);
        } else {
            col *= (1.0 + dic * 0.24);
        }
        col *= (1.0 - rim * 0.22);
        col += vec3<f32>(becke);
    } else if (cam.optics_mode == 1u) {
        let ab_l = load_abs(px + vec2<i32>(-2, 0), dims).a;
        let ab_r = load_abs(px + vec2<i32>( 2, 0), dims).a;
        let ab_u = load_abs(px + vec2<i32>( 0,-2), dims).a;
        let ab_d = load_abs(px + vec2<i32>( 0, 2), dims).a;
        let phase_halo = clamp((max(max(ab_l, ab_r), max(ab_u, ab_d)) - ab.a) * 1.15, 0.0, 1.0);
        let body_pc = bg_col * (0.34 + 0.66 * trans) * vec3<f32>(1.06, 0.95, 0.92);
        col = body_pc + vec3<f32>(0.40, 0.42, 0.39) * phase_halo;
        col = mix(col, vec3<f32>(0.94, 0.95, 0.92), rim * 0.42);
        col *= (1.0 + dic * 0.22);
    } else {
        let body_glow = (vec3<f32>(1.0) - trans) * vec3<f32>(0.85, 0.22, 0.16);
        let rim_glow = vec3<f32>(1.00, 0.80, 0.66) * (clamp(df_sc, 0.0, 1.5) * 0.72 + rim * 0.36);
        let raw_df = bg_col + body_glow * 0.72 + rim_glow + vec3<f32>(max(0.0, dic) * 0.18);
        col = raw_df / (vec3<f32>(1.0) + raw_df * 0.22);
    }

    if (is_sel) {
        col = mix(col, vec3<f32>(0.18, 0.86, 1.0), 0.24 + rim * 0.62);
    }
    return col;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(tex_absorb, 0));
    let px = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0), dims - vec2<i32>(1));
    let screen_rel = (in.uv - vec2<f32>(0.5)) * cam.viewport;
    let vig_r2 = dot(in.uv - vec2<f32>(0.5), in.uv - vec2<f32>(0.5));
    let koehler = 1.0 - vig_r2 * 0.14;

    var col = vec3<f32>(0.0);

    if (cam.sim_mode == 0u) {
        // =====================================================================
        // MODE 0: HIGH-PERFORMANCE STILL MICROSCOPE SLIDE
        // =====================================================================
        let world_um = cam.cam_um + screen_rel / max(cam.px_per_um, 1e-4);
        var bg_col = vec3<f32>(0.96, 0.945, 0.905) * koehler;
        if (cam.optics_mode == 1u) { bg_col = vec3<f32>(0.45, 0.47, 0.46) * koehler; }
        else if (cam.optics_mode == 2u) { bg_col = vec3<f32>(0.015, 0.017, 0.024); }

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
        col = shade_cells(px, dims, bg_col);

        if (cam.brush_mode != 0u) {
            let bd = length(world_um - vec2<f32>(cam.brush_pos_x, cam.brush_pos_y));
            let ring = exp(-pow((bd - cam.brush_rad_um) / max(1.4 / max(cam.px_per_um, 0.5), 0.35), 2.0));
            col = mix(col, vec3<f32>(0.32, 0.74, 1.0), ring * 0.62);
        }
    } else {
        // =====================================================================
        // MODE 1: MUSEUM-GRADE 120 mm ANATOMICAL HUMAN HEART + GREAT VESSELS
        // =====================================================================
        let p_mm = cam.heart_cam_mm + screen_rel / max(cam.px_per_mm, 1e-4);
        let hf = eval_heart_anatomy(p_mm, cam.heart_phase);
        let pr = load_pr(px, dims); // r = back blood streaks, g = front blood streaks, b = peak systolic jet
        let is_dark = cam.optics_mode == 2u;

        let d_front = min(hf.sdf_right, hf.sdf_left);
        let d_back_all = min(hf.sdf_back_pulm, hf.sdf_back_sys);
        let d_front_solid = min(d_front, hf.sdf_myocard);

        // Clean surgical/anatomical lab backdrop
        let bg_stage = select(
            vec3<f32>(0.078, 0.084, 0.098) * (1.0 - vig_r2 * 0.28),
            vec3<f32>(0.025, 0.028, 0.036),
            is_dark
        );
        col = bg_stage;

        // Soft anatomical drop shadow behind heart & great vessels
        let d_any = min(d_front_solid, d_back_all);
        col *= (1.0 - smoothstep(13.0, 0.0, max(d_any, 0.0)) * 0.48);

        // --- LAYER 1 (BACK): DESCENDING THORACIC AORTA, LOWER IVC, PULMONARY TRUNK & L/R PULMONARY ARTERIES ---
        let back_wall_t = 2.3;
        if (d_back_all < back_wall_t + 1.0) {
            let bw_mask = smoothstep(back_wall_t + 0.45, back_wall_t - 0.45, d_back_all);
            let wall_grad = smoothstep(back_wall_t, 0.0, d_back_all);
            // Realistic cast shadow from the Ascending Aorta & Heart sitting IN FRONT of these back vessels!
            let cast_sh = smoothstep(6.5, -1.0, d_front_solid) * 0.56;
            let back_wall_col = vec3<f32>(0.50, 0.25, 0.27) * (0.68 + 0.32 * wall_grad) * (1.0 - cast_sh);
            col = mix(col, back_wall_col, bw_mask);

            if (d_back_all < 0.45) {
                let lum_m = smoothstep(0.4, -0.4, d_back_all);
                let depth_in = clamp(-d_back_all / 8.0, 0.0, 1.0);
                var blood_b = mix(vec3<f32>(0.22, 0.020, 0.032), vec3<f32>(0.42, 0.042, 0.054), depth_in);
                let b_str = 1.0 - exp(-pr.r * 1.15);
                blood_b += vec3<f32>(0.68, 0.11, 0.12) * (b_str * 0.58);
                blood_b *= (1.0 - cast_sh * 0.85);
                col = mix(col, blood_b, lum_m);
            }
        }

        // --- LAYER 2 (FRONT): GREAT VESSEL WALLS (Thick Muscular Aortic Arch 2.7mm, Thinner SVC/Pulm Veins 2.1mm) ---
        let front_wall_t = mix(2.1, 2.7, hf.is_artery_mask);
        // Suppress circular cap seam where Aortic Arch joins Descending Thoracic Aorta at (188, 56)!
        let ao_join_zone = smoothstep(174.0, 179.0, p_mm.x) * smoothstep(50.0, 56.0, p_mm.y) * smoothstep(73.0, 67.0, p_mm.y);
        let d_front_wall = mix(d_front, min(d_front, hf.sdf_back_sys), ao_join_zone);
        if (d_front_wall < front_wall_t + 0.8 && d_front < front_wall_t + 0.8) {
            let fw_m = smoothstep(front_wall_t + 0.45, front_wall_t - 0.45, d_front_wall) * smoothstep(0.5, -0.5, d_front_wall - front_wall_t);
            let wall_sh = 0.68 + 0.32 * smoothstep(front_wall_t, 0.0, d_front_wall);
            let art_tint = mix(vec3<f32>(0.56, 0.32, 0.36), vec3<f32>(0.72, 0.38, 0.38), hf.is_artery_mask);
            let outer_rim = exp(-pow((d_front_wall - front_wall_t) / 0.50, 2.0)) * 0.24;
            let inner_hl = exp(-pow(abs(d_front_wall) / 0.70, 2.0)) * 0.16;
            // Don't paint a front wall over the open lumen where the arch turns smoothly into Descending Aorta!
            let open_join = smoothstep(-0.4, 0.6, d_front_wall);
            col = mix(col, art_tint * wall_sh * (1.0 - outer_rim) + vec3<f32>(0.22, 0.12, 0.12) * inner_hl, fw_m * open_join);
        }

        // --- LAYER 3: CONTOUR-FOLLOWING STRIATED MYOCARDIUM (11 mm LV, 9.5 mm Septum, 4.5 mm RV + Papillary Muscles!) ---
        if (hf.sdf_myocard < 0.7) {
            let myo_m = smoothstep(0.45, -0.45, hf.sdf_myocard);
            // Helical contour-following myocardial muscle fibers (ZERO fingerprint bullseye!)
            let tilt_x = p_mm.x * 0.90 + p_mm.y * 0.42;
            let tilt_y = p_mm.y * 0.90 - p_mm.x * 0.42;
            let fib1 = 0.5 + 0.5 * sin(hf.sdf_myocard * 2.1 + sin(tilt_y * 0.14) * 2.2);
            let fib2 = 0.5 + 0.5 * sin(tilt_x * 0.75 + sin(tilt_y * 0.25) * 1.8);

            let wall_depth = clamp(-hf.sdf_myocard / 5.5, 0.0, 1.0);
            // Crisp pale-rose endocardium lining inside every chamber + subtle epicardial sheen outside!
            let endo_rim = exp(-pow(abs(d_front) / 0.85, 2.0)) * 0.34;
            let epi_rim = exp(-pow(abs(hf.sdf_myocard) / 0.75, 2.0)) * 0.18;

            let myo_base = mix(vec3<f32>(0.42, 0.13, 0.15), vec3<f32>(0.64, 0.23, 0.25), wall_depth);
            let myo_col = myo_base * (0.84 + 0.12 * fib1 + 0.06 * fib2)
                        + vec3<f32>(0.30, 0.17, 0.16) * endo_rim
                        - vec3<f32>(0.10, 0.04, 0.04) * epi_rim;
            col = mix(col, myo_col, myo_m);
        }

        // --- LAYER 4: FRONT BLOOD CAVITIES (4 Chambers + Aortic Arch + 24,000 Rich Volumetric Crimson Streamlines!) ---
        var in_blood_mask = 0.0;
        if (d_front < 0.45) {
            in_blood_mask = smoothstep(0.4, -0.4, d_front);
            let depth_in = clamp(-d_front / 10.0, 0.0, 1.0);
            let endo_ao = smoothstep(0.0, 3.0, -d_front);
            var blood_f = mix(vec3<f32>(0.24, 0.018, 0.028), vec3<f32>(0.48, 0.042, 0.052), depth_in) * (0.64 + 0.36 * endo_ao);

            // Soft, natural crimson-scarlet hemodynamic streaks (NO neon-orange clipping!)
            let streak = 1.0 - exp(-pr.g * 1.10);
            let jet_hi = 1.0 - exp(-pr.b * 1.35);
            blood_f += vec3<f32>(0.72, 0.10, 0.10) * (streak * 0.62)
                     + vec3<f32>(0.94, 0.28, 0.20) * (jet_hi * 0.42);
            col = mix(col, blood_f, in_blood_mask);
        } else if (d_back_all < 0.0) {
            in_blood_mask = smoothstep(0.4, -0.4, d_back_all);
        }

        // --- LAYER 5: DELICATE FAN-LIKE CHORDAE TENDINEAE & TRANSLUCENT FIBROUS VALVE CUSPS! ---
        if (hf.sdf_chordae < 0.55) {
            let ch_m = smoothstep(0.38, -0.22, hf.sdf_chordae) * 0.62;
            col = mix(col, vec3<f32>(0.88, 0.78, 0.74), ch_m);
        }
        if (hf.sdf_valves < 0.75) {
            let v_m = smoothstep(0.42, -0.28, hf.sdf_valves);
            let v_core = smoothstep(0.35, -0.55, hf.sdf_valves);
            // Warm translucent ivory-rose fibrous leaflet with subtle edge shadow (never flat plastic!)
            let valve_col = mix(vec3<f32>(0.62, 0.44, 0.42), vec3<f32>(0.91, 0.83, 0.78), v_core);
            col = mix(col, valve_col, v_m * 0.92);
        }

        // --- LAYER 6: CLEAN ANATOMICAL CUT-VESSEL OPENINGS (soft fade into surgical backdrop, ZERO sealed sausage caps!) ---
        let open_fade_top = smoothstep(11.0, 22.0, p_mm.y);
        let open_fade_bot = smoothstep(185.0, 172.0, p_mm.y);
        let open_fade_l = smoothstep(69.0, 81.0, p_mm.x);
        let open_fade_r = smoothstep(208.0, 196.0, p_mm.x);
        let cut_mask = open_fade_top * open_fade_bot * open_fade_l * open_fade_r;
        col = mix(bg_stage, col, cut_mask);

        // --- LAYER 7: SEAMLESS ZOOM STRAIGHT INTO REAL TRUE-SCALE 7.82 um 3D RBCs! ---
        if (cam.cell_blend > 0.005 && in_blood_mask > 0.02) {
            let plasma_bg = select(vec3<f32>(0.955, 0.935, 0.895) * koehler, vec3<f32>(0.018, 0.020, 0.028), is_dark);
            let cell_col = shade_cells(px, dims, plasma_bg);
            col = mix(col, cell_col, cam.cell_blend * in_blood_mask);
        }
    }

    let dseed = u32(px.x) * 374761393u + u32(px.y) * 668265263u;
    let dither = (rand01(dseed) + rand01(dseed ^ 0x9E3779B9u) - 1.0) * (0.85 / 255.0);
    col += vec3<f32>(dither);

    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
