// Master Compositor:
// - Mode 0: Smooth, High-Performance Still Microscope Slide (10,000 3D RBCs, Beer-Lambert + Front DIC + Focus Z)
// - Mode 1: Full Closed-Loop Human Circulatory System Driven by REAL GPU 2D Navier-Stokes Fluid Mechanics!
//           - Sculpted asymmetric 120 mm 4-chamber heart + complete visible systemic & pulmonary vascular loops
//           - Live pressure-driven flexible curved biological valve leaflets & delicate chordae tendineae
//           - 3 Visualization modes: Natural Blood (0), Velocity PIV (1), Live Navier-Stokes Pressure Map (2)!

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var tex_absorb: texture_2d<f32>;
@group(0) @binding(2) var tex_front: texture_2d<f32>;
@group(0) @binding(3) var tex_parcels: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> fluid_vel: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> fluid_pres: array<f32>;
@group(0) @binding(6) var<storage, read> valves: ValveState;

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

fn f_idx(x: i32, y: i32, layer: u32) -> u32 {
    let cx = u32(clamp(x, 0, i32(FLUID_W) - 1));
    let cy = u32(clamp(y, 0, i32(FLUID_H) - 1));
    return layer * FLUID_LAYER_STRIDE + cy * FLUID_W + cx;
}

fn sample_fluid_vel(p_mm: vec2<f32>, layer: u32) -> vec4<f32> {
    let gx = p_mm.x * (f32(FLUID_W) / HEART_W_MM) - 0.5;
    let gy = p_mm.y * (f32(FLUID_H) / HEART_H_MM) - 0.5;
    let x0 = i32(floor(gx));
    let y0 = i32(floor(gy));
    let fx = clamp(gx - f32(x0), 0.0, 1.0);
    let fy = clamp(gy - f32(y0), 0.0, 1.0);
    let v00 = fluid_vel[f_idx(x0, y0, layer)];
    let v10 = fluid_vel[f_idx(x0 + 1, y0, layer)];
    let v01 = fluid_vel[f_idx(x0, y0 + 1, layer)];
    let v11 = fluid_vel[f_idx(x0 + 1, y0 + 1, layer)];
    return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
}

fn sample_fluid_pres(p_mm: vec2<f32>, layer: u32) -> f32 {
    let gx = p_mm.x * (f32(FLUID_W) / HEART_W_MM) - 0.5;
    let gy = p_mm.y * (f32(FLUID_H) / HEART_H_MM) - 0.5;
    let x0 = i32(floor(gx));
    let y0 = i32(floor(gy));
    let fx = clamp(gx - f32(x0), 0.0, 1.0);
    let fy = clamp(gy - f32(y0), 0.0, 1.0);
    let p00 = fluid_pres[f_idx(x0, y0, layer)];
    let p10 = fluid_pres[f_idx(x0 + 1, y0, layer)];
    let p01 = fluid_pres[f_idx(x0, y0 + 1, layer)];
    let p11 = fluid_pres[f_idx(x0 + 1, y0 + 1, layer)];
    return mix(mix(p00, p10, fx), mix(p01, p11, fx), fy);
}

// Scientific thermal/hemodynamic colormaps for Velocity PIV & Pressure overlays
fn colormap_piv(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.18, 0.02, 0.04);
    let c1 = vec3<f32>(0.58, 0.06, 0.08);
    let c2 = vec3<f32>(0.92, 0.34, 0.10);
    let c3 = vec3<f32>(1.00, 0.86, 0.42);
    if (t < 0.35) { return mix(c0, c1, t / 0.35); }
    if (t < 0.72) { return mix(c1, c2, (t - 0.35) / 0.37); }
    return mix(c2, c3, (t - 0.72) / 0.28);
}

fn colormap_pressure(mmhg: f32) -> vec3<f32> {
    let t = clamp(mmhg / 125.0, 0.0, 1.0);
    let c0 = vec3<f32>(0.08, 0.14, 0.34); // low venous (5 mmHg)
    let c1 = vec3<f32>(0.14, 0.44, 0.56); // pulmonary (~20-35 mmHg)
    let c2 = vec3<f32>(0.84, 0.42, 0.14); // diastolic aortic (~80 mmHg)
    let c3 = vec3<f32>(1.00, 0.88, 0.45); // peak systolic LV/Aorta (~120 mmHg)
    if (t < 0.25) { return mix(c0, c1, t / 0.25); }
    if (t < 0.68) { return mix(c1, c2, (t - 0.25) / 0.43); }
    return mix(c2, c3, (t - 0.68) / 0.32);
}

fn shade_blood_fluid(
    depth_in: f32,
    endo_ao: f32,
    streak_raw: f32,
    jet_raw: f32,
    fv: vec4<f32>,
    pres: f32,
) -> vec3<f32> {
    let spd = length(fv.xy);
    let vort_mag = clamp(abs(fv.z) * 0.012, 0.0, 1.0);
    let streak = 1.0 - exp(-streak_raw * 1.15);
    let jet_hi = 1.0 - exp(-jet_raw * 1.40);

    if (cam.fluid_viz_mode == 1u) {
        // Cardiovascular Velocity / PIV Flow Field overlay
        var col = colormap_piv(spd / 720.0) * (0.72 + 0.28 * endo_ao);
        col += vec3<f32>(0.42, 0.36, 0.28) * (streak * 0.45 + jet_hi * 0.35);
        return col;
    } else if (cam.fluid_viz_mode == 2u) {
        // Real-Time Navier-Stokes Pressure Field (mmHg)
        var col = colormap_pressure(pres) * (0.76 + 0.24 * endo_ao);
        col += vec3<f32>(0.26, 0.26, 0.28) * (streak * 0.35);
        return col;
    }

    // Default (0): Natural Living Crimson Blood with real vorticity sheen & crisp fluid streamlines!
    var blood = mix(vec3<f32>(0.20, 0.015, 0.025), vec3<f32>(0.44, 0.036, 0.046), depth_in) * (0.64 + 0.36 * endo_ao);
    blood += vec3<f32>(0.68, 0.09, 0.09) * (streak * 0.66)
           + vec3<f32>(0.90, 0.24, 0.17) * (jet_hi * 0.44)
           + vec3<f32>(0.30, 0.05, 0.06) * (vort_mag * 0.24);
    return blood;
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
        // MODE 0: SMOOTH, HIGH-PERFORMANCE STILL MICROSCOPE SLIDE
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
        // MODE 1: CLOSED-LOOP HUMAN CIRCULATORY SYSTEM + REAL 2D NAVIER-STOKES CFD
        // =====================================================================
        let p_mm = cam.heart_cam_mm + screen_rel / max(cam.px_per_mm, 1e-4);
        let vo = valves.open_frac;
        let an = eval_anatomy(p_mm, cam.heart_phase, vo);
        let pr = load_pr(px, dims); // r=Layer 1 overpass, g=Layer 0 main, b=systolic jet

        let d_front = an.sdf_l0;
        let d_back = an.sdf_l1;
        let d_front_solid = min(d_front, an.sdf_myocard);

        // Clean dark medical-imaging laboratory backdrop
        let bg_stage = vec3<f32>(0.068, 0.074, 0.088) * (1.0 - vig_r2 * 0.26);
        col = bg_stage;

        // Soft anatomical drop shadow behind heart & closed vascular loop
        let d_any = min(d_front_solid, d_back);
        col *= (1.0 - smoothstep(11.0, 0.0, max(d_any, 0.0)) * 0.45);

        // --- LAYER 1 (BACK OVERPASS): PULMONARY TRUNK PASSING BEHIND ASCENDING AORTA! ---
        let back_wall_t = 2.0;
        if (d_back < back_wall_t + 0.9) {
            let bw_m = smoothstep(back_wall_t + 0.4, back_wall_t - 0.4, d_back);
            let wall_g = smoothstep(back_wall_t, 0.0, d_back);
            // Cast shadow from the Ascending Aorta sitting cleanly IN FRONT of this overpass!
            let cast_sh = smoothstep(6.0, -1.0, d_front_solid) * 0.54;
            let bw_col = vec3<f32>(0.48, 0.25, 0.28) * (0.68 + 0.32 * wall_g) * (1.0 - cast_sh);
            col = mix(col, bw_col, bw_m);

            if (d_back < 0.4) {
                let lum_m = smoothstep(0.4, -0.4, d_back);
                let depth_in = clamp(-d_back / 7.5, 0.0, 1.0);
                let fv1 = sample_fluid_vel(p_mm, 1u);
                let fp1 = sample_fluid_pres(p_mm, 1u);
                var blood_b = shade_blood_fluid(depth_in, smoothstep(0.0, 2.2, -d_back), pr.r, pr.r * 0.5, fv1, fp1);
                blood_b *= (1.0 - cast_sh * 0.80);
                col = mix(col, blood_b, lum_m);
            }
        }

        // --- LAYER 2 (FRONT): MUSCULAR ARTERIAL & THINNER VENOUS VESSEL WALLS ---
        let wall_t = mix(1.85, 2.50, an.is_artery);
        // Seamless blend at Portal B where Back Pulmonary Overpass emerges into Layer 0 Pulmonary Artery (ZERO cap seam!)
        let pb_zone = smoothstep(PORTAL_RAD + 3.5, PORTAL_RAD - 1.0, length(p_mm - PORTAL_B));
        let d_front_w = mix(d_front, min(d_front, d_back), pb_zone);
        if (d_front_w < wall_t + 0.7 && d_front < wall_t + 0.7) {
            let fw_m = smoothstep(wall_t + 0.4, wall_t - 0.4, d_front_w);
            let wall_sh = 0.66 + 0.34 * smoothstep(wall_t, 0.0, d_front_w);
            let wall_tint = mix(vec3<f32>(0.50, 0.29, 0.34), vec3<f32>(0.68, 0.35, 0.36), an.is_artery);
            let outer_rim = exp(-pow((d_front_w - wall_t) / 0.45, 2.0)) * 0.25;
            let inner_hl = exp(-pow(abs(d_front_w) / 0.65, 2.0)) * 0.16;
            let open_pb = smoothstep(-0.3, 0.7, d_front_w);
            col = mix(col, wall_tint * wall_sh * (1.0 - outer_rim) + vec3<f32>(0.20, 0.11, 0.11) * inner_hl, fw_m * open_pb);
        }

        // --- LAYER 3: SCULPTED STRIATED MYOCARDIUM (10.5 mm LV, 9 mm Curved Septum, 4.5 mm RV!) ---
        if (an.sdf_myocard < 0.7) {
            let myo_m = smoothstep(0.45, -0.45, an.sdf_myocard);
            let tilt_x = p_mm.x * 0.91 + p_mm.y * 0.40;
            let tilt_y = p_mm.y * 0.91 - p_mm.x * 0.40;
            let fib1 = 0.5 + 0.5 * sin(an.sdf_myocard * 2.0 + sin(tilt_y * 0.15) * 2.0);
            let fib2 = 0.5 + 0.5 * sin(tilt_x * 0.72 + sin(tilt_y * 0.26) * 1.6);

            let wall_depth = clamp(-an.sdf_myocard / 5.5, 0.0, 1.0);
            let endo_rim = exp(-pow(abs(d_front) / 0.80, 2.0)) * 0.32;
            let epi_rim = exp(-pow(abs(an.sdf_myocard) / 0.70, 2.0)) * 0.18;

            let myo_base = mix(vec3<f32>(0.40, 0.12, 0.14), vec3<f32>(0.62, 0.22, 0.24), wall_depth);
            let myo_col = myo_base * (0.85 + 0.11 * fib1 + 0.05 * fib2)
                        + vec3<f32>(0.28, 0.16, 0.15) * endo_rim
                        - vec3<f32>(0.10, 0.04, 0.04) * epi_rim;
            col = mix(col, myo_col, myo_m);
        }

        // --- LAYER 4: FRONT BLOOD CAVITIES & ENTIRE CLOSED VASCULAR LOOP (REAL NAVIER-STOKES FLOW!) ---
        if (d_front < 0.45) {
            let lum_m = smoothstep(0.4, -0.4, d_front);
            let depth_in = clamp(-d_front / 10.5, 0.0, 1.0);
            let endo_ao = smoothstep(0.0, 2.8, -d_front);
            let fv0 = sample_fluid_vel(p_mm, 0u);
            let fp0 = sample_fluid_pres(p_mm, 0u);
            let blood_f = shade_blood_fluid(depth_in, endo_ao, pr.g, pr.b, fv0, fp0);
            col = mix(col, blood_f, lum_m);
        }

        // --- LAYER 5: SUBTLE TRANSLUCENT CHORDAE TENDINEAE & FLEXIBLE CURVED BIOLOGICAL VALVE LEAFLETS! ---
        if (an.sdf_chordae < 0.40) {
            let ch_m = smoothstep(0.28, -0.14, an.sdf_chordae) * 0.36;
            col = mix(col, vec3<f32>(0.78, 0.62, 0.58), ch_m);
        }
        if (an.sdf_valves < 0.60) {
            let v_m = smoothstep(0.36, -0.20, an.sdf_valves);
            let v_core = smoothstep(0.30, -0.38, an.sdf_valves);
            // Organic translucent rose-ivory endocardial valve membranes (blends naturally with heart tissue!)
            let valve_col = mix(vec3<f32>(0.48, 0.20, 0.22), vec3<f32>(0.82, 0.66, 0.62), v_core);
            col = mix(col, valve_col, v_m * 0.84);
        }
    }

    let dseed = u32(px.x) * 374761393u + u32(px.y) * 668265263u;
    let dither = (rand01(dseed) + rand01(dseed ^ 0x9E3779B9u) - 1.0) * (0.85 / 255.0);
    col += vec3<f32>(dither);

    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
