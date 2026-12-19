// Hyper-Realistic Wet-Mount Microscopy Optical Compositor:
// - Continuous sub-pixel bilinear Depth-of-Field Bokeh (FilterMode::Linear — ZERO integer blur-radius jumping!)
// - Real Biconcave Diverging-Lens Focal Inversion & Refractive Becke Rim Halo (Focus Z fine-focus physics!)
// - 4 Real Microscopy Optics Modes: Unstained Brightfield (0), Nomarski DIC (1), Phase Contrast (2), Darkfield (3)
// - Mode 0: Still Microscope Slide (10,000 3D RBCs)
// - Mode 1: Straight 21:1 Side-Cut Vessel / Capillary (Endothelium, Smooth Muscle Tunica Media, Adventitia, Interactive Plaque!)

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var tex_absorb: texture_2d<f32>;
@group(0) @binding(2) var tex_front: texture_2d<f32>;
@group(0) @binding(3) var lin_samp: sampler;
@group(0) @binding(4) var<storage, read> plaque_bins: array<vec2<f32>>;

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

fn hash_noise(p: vec2<f32>) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let n00 = rand01(u32(i.x * 1619 + i.y * 31337 + 1013));
    let n10 = rand01(u32((i.x + 1) * 1619 + i.y * 31337 + 1013));
    let n01 = rand01(u32(i.x * 1619 + (i.y + 1) * 31337 + 1013));
    let n11 = rand01(u32((i.x + 1) * 1619 + (i.y + 1) * 31337 + 1013));
    return mix(mix(n00, n10, u.x), mix(n01, n11, u.x), u.y);
}

fn organic_fbm(p: vec2<f32>) -> f32 {
    var v = 0.0;
    var a = 0.55;
    var q = p;
    for (var i = 0; i < 3; i = i + 1) {
        v += a * hash_noise(q);
        q = vec2<f32>(q.x * 1.92 - q.y * 0.62, q.x * 0.62 + q.y * 1.92) + vec2<f32>(17.3, 9.1);
        a *= 0.48;
    }
    return v;
}

fn sample_plaque(x_um: f32) -> vec2<f32> {
    let u = fract(x_um / VESSEL_LEN_UM) * f32(PLAQUE_BINS);
    let i0 = u32(floor(u)) % PLAQUE_BINS;
    let i1 = (i0 + 1u) % PLAQUE_BINS;
    let f = fract(u);
    return mix(plaque_bins[i0], plaque_bins[i1], f);
}

fn shade_cells(uv: vec2<f32>, inv_dims: vec2<f32>, bg_col: vec3<f32>) -> vec3<f32> {
    let abs_c = textureSampleLevel(tex_absorb, lin_samp, uv, 0.0);
    let fr_c = textureSampleLevel(tex_front, lin_samp, uv, 0.0);

    let has_cell = abs_c.a > 0.002 || fr_c.a > 0.5;
    let signed_defocus = fr_c.b;
    // Continuous sub-pixel bokeh radius (ZERO discrete integer jumps!)
    let blur_r = clamp(abs(signed_defocus) * cam.dof_strength * clamp(cam.px_per_um * 0.22, 0.0, 4.2), 0.0, 4.2);

    var ab = abs_c;
    var fr = fr_c;
    if (blur_r > 0.25 && has_cell) {
        let d1 = inv_dims * blur_r;
        let d2 = inv_dims * (blur_r * 0.7071);
        var ab_s = abs_c * 2.0;
        var fr_s = fr_c * 2.0;
        ab_s += textureSampleLevel(tex_absorb, lin_samp, uv + vec2<f32>( d1.x,  0.0), 0.0)
              + textureSampleLevel(tex_absorb, lin_samp, uv + vec2<f32>(-d1.x,  0.0), 0.0)
              + textureSampleLevel(tex_absorb, lin_samp, uv + vec2<f32>( 0.0,  d1.y), 0.0)
              + textureSampleLevel(tex_absorb, lin_samp, uv + vec2<f32>( 0.0, -d1.y), 0.0);
        ab_s += (textureSampleLevel(tex_absorb, lin_samp, uv + vec2<f32>( d2.x,  d2.y), 0.0)
              +  textureSampleLevel(tex_absorb, lin_samp, uv + vec2<f32>(-d2.x,  d2.y), 0.0)
              +  textureSampleLevel(tex_absorb, lin_samp, uv + vec2<f32>( d2.x, -d2.y), 0.0)
              +  textureSampleLevel(tex_absorb, lin_samp, uv + vec2<f32>(-d2.x, -d2.y), 0.0)) * 0.75;
        fr_s += textureSampleLevel(tex_front, lin_samp, uv + vec2<f32>( d1.x,  0.0), 0.0)
              + textureSampleLevel(tex_front, lin_samp, uv + vec2<f32>(-d1.x,  0.0), 0.0)
              + textureSampleLevel(tex_front, lin_samp, uv + vec2<f32>( 0.0,  d1.y), 0.0)
              + textureSampleLevel(tex_front, lin_samp, uv + vec2<f32>( 0.0, -d1.y), 0.0);
        fr_s += (textureSampleLevel(tex_front, lin_samp, uv + vec2<f32>( d2.x,  d2.y), 0.0)
              +  textureSampleLevel(tex_front, lin_samp, uv + vec2<f32>(-d2.x,  d2.y), 0.0)
              +  textureSampleLevel(tex_front, lin_samp, uv + vec2<f32>( d2.x, -d2.y), 0.0)
              +  textureSampleLevel(tex_front, lin_samp, uv + vec2<f32>(-d2.x, -d2.y), 0.0)) * 0.75;
        ab = ab_s / 9.0;
        fr = fr_s / 9.0;
    }

    // Spatial optical-path gradient for real refractive Becke halo & Phase Contrast diffraction ring!
    let step_uv = inv_dims * clamp(cam.px_per_um * 0.22, 1.0, 2.4);
    let op_l = textureSampleLevel(tex_absorb, lin_samp, uv + vec2<f32>(-step_uv.x, 0.0), 0.0).a;
    let op_r = textureSampleLevel(tex_absorb, lin_samp, uv + vec2<f32>( step_uv.x, 0.0), 0.0).a;
    let op_u = textureSampleLevel(tex_absorb, lin_samp, uv + vec2<f32>( 0.0, -step_uv.y), 0.0).a;
    let op_d = textureSampleLevel(tex_absorb, lin_samp, uv + vec2<f32>( 0.0,  step_uv.y), 0.0).a;
    let op_avg = 0.25 * (op_l + op_r + op_u + op_d);
    let op_lap = op_avg - ab.a; // > 0 just outside cell edge (bright halo), < 0 just inside rim (dark edge)!
    let edge_halo = clamp((max(max(op_l, op_r), max(op_u, op_d)) - ab.a) * 1.45, 0.0, 1.0);

    let dic = clamp(fr.r, -1.0, 1.0);
    let rim = clamp(fr.g, 0.0, 1.0);
    let is_sel = fr_c.a > 6.0;
    let lens_sign = select(0.0, (select(fr.a, fr.a - 8.0, is_sel) - 2.0), fr.a > 0.5);

    // Exact Beer-Lambert hemoglobin transmittance I = I0 * exp(-mu * L)
    let trans = exp(-ab.rgb);
    var col = bg_col;

    if (cam.optics_mode == 0u) {
        // MODE 0: TRUE UNSTAINED LIVING WET-MOUNT BRIGHTFIELD MICROSCOPY!
        // Delicate translucent pale amber-straw single cells, deepening to rich cherry-ruby only in stacks / edge-on,
        // with real refractive membrane edge darkening + luminous Becke outer halo + biconcave focal-plane inversion!
        col = bg_col * trans;
        // Crisp dark refractive boundary at grazing membrane incidence (Delta n = +0.067!)
        col *= (1.0 - rim * 0.34);
        // Subtle refractive bright Becke outer rim & real diverging-lens focal-plane inversion!
        let focus_invert = signed_defocus * cam.dof_strength;
        let becke_outer = edge_halo * (0.14 - focus_invert * 0.07);
        let lens_caustic = lens_sign * (0.045 + focus_invert * 0.085);
        col += vec3<f32>(0.96, 0.98, 0.94) * becke_outer + vec3<f32>(0.98, 0.96, 0.90) * lens_caustic;
        // Very subtle condenser oblique modeling so 3D tilts read crisply
        col *= (1.0 + dic * 0.11);
    } else if (cam.optics_mode == 1u) {
        // MODE 1: NOMARSKI DIFFERENTIAL INTERFERENCE CONTRAST (DIC) — Classic 3D Shadow-Cast Relief!
        let gray_bg = vec3<f32>(0.78, 0.79, 0.77) * (bg_col / max(bg_col.g, 0.01)) * 0.92;
        col = gray_bg * mix(vec3<f32>(1.0), trans, 0.45);
        // Strong directional optical-path gradient highlight/shadow (Wollaston prism shear!)
        let shear_grad = clamp(((op_r - op_l) + (op_d - op_u)) * 1.8 + dic * 0.72, -1.0, 1.0);
        if (shear_grad > 0.0) {
            col = mix(col, vec3<f32>(0.99, 0.98, 0.94), shear_grad * 0.58);
        } else {
            col *= (1.0 + shear_grad * 0.52);
        }
        col *= (1.0 - rim * 0.16);
    } else if (cam.optics_mode == 2u) {
        // MODE 2: PHASE CONTRAST — Dark Phase-Retarded Discs + Luminous Diffraction Halos!
        let body_pc = bg_col * (0.36 + 0.64 * trans) * vec3<f32>(0.94, 1.02, 0.94);
        col = body_pc + vec3<f32>(0.42, 0.48, 0.42) * edge_halo + vec3<f32>(0.18, 0.22, 0.18) * max(0.0, op_lap * 1.4);
        col = mix(col, vec3<f32>(0.92, 0.96, 0.92), rim * 0.36);
        col *= (1.0 + dic * 0.16);
    } else {
        // MODE 3: DARKFIELD — Luminous Golden-Pearl Membrane Scattering on Deep Optical Black!
        let body_glow = (vec3<f32>(1.0) - trans) * vec3<f32>(0.95, 0.48, 0.24);
        let rim_glow = vec3<f32>(1.00, 0.88, 0.72) * (rim * 0.78 + edge_halo * 0.42);
        let raw_df = bg_col + body_glow * 0.85 + rim_glow + vec3<f32>(max(0.0, dic) * 0.16);
        col = raw_df / (vec3<f32>(1.0) + raw_df * 0.22);
    }

    if (is_sel) {
        col = mix(col, vec3<f32>(0.15, 0.78, 0.96), 0.22 + rim * 0.58);
    }
    return col;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(tex_absorb, 0));
    let inv_dims = 1.0 / max(dims, vec2<f32>(1.0));
    let screen_rel = (in.uv - vec2<f32>(0.5)) * cam.viewport;
    let vig_r2 = dot(in.uv - vec2<f32>(0.5), in.uv - vec2<f32>(0.5));
    let koehler = 1.0 - vig_r2 * 0.13;
    let world_um = cam.cam_um + screen_rel / max(cam.px_per_um, 1e-4);

    // Optical illumination backdrop per microscopy mode
    var bg_col = vec3<f32>(0.955, 0.950, 0.922) * koehler; // Warm Köhler halogen brightfield
    if (cam.optics_mode == 1u) { bg_col = vec3<f32>(0.78, 0.79, 0.77) * koehler; }      // Neutral DIC gray
    else if (cam.optics_mode == 2u) { bg_col = vec3<f32>(0.46, 0.50, 0.46) * koehler; } // Green-filtered Phase Contrast
    else if (cam.optics_mode == 3u) { bg_col = vec3<f32>(0.014, 0.016, 0.022); }        // Optical Darkfield

    var col = bg_col;

    if (cam.sim_mode == 0u) {
        // =====================================================================
        // MODE 0: HYPER-REALISTIC STILL MICROSCOPE SLIDE
        // =====================================================================
        let half_s = cam.world_size_um * 0.5;
        let q_box = abs(world_um - half_s) - half_s + vec2<f32>(10.0);
        let sd_slide = length(max(q_box, vec2<f32>(0.0))) + min(max(q_box.x, q_box.y), 0.0) - 10.0;
        if (sd_slide > 0.0) {
            let glass_out = select(vec3<f32>(0.83, 0.85, 0.87) * koehler, vec3<f32>(0.045, 0.052, 0.065), cam.optics_mode == 3u);
            let rim_hl = exp(-pow((sd_slide - 3.0) / 3.0, 2.0));
            let rim_sh = exp(-pow((sd_slide - 9.0) / 4.0, 2.0));
            var ec = mix(bg_col * 0.88, glass_out, smoothstep(0.0, 14.0, sd_slide));
            ec += vec3<f32>(0.15, 0.17, 0.19) * rim_hl;
            ec *= (1.0 - rim_sh * 0.14);
            return vec4<f32>(clamp(ec, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
        }
        bg_col *= (1.0 - exp(-pow(abs(sd_slide) / 7.5, 2.0)) * 0.08);
        col = shade_cells(in.uv, inv_dims, bg_col);
    } else {
        // =====================================================================
        // MODE 1: STRAIGHT 21:1 SIDE-CUT CAPILLARY / ARTERIOLE (760 x 36 um!)
        // =====================================================================
        let is_dark = cam.optics_mode == 3u;
        let pulse = vessel_pulse_wave(cam.heart_phase);
        // Subtle physiological ~2.5% pulsatile elastic expansion of the arterial wall with each heartbeat!
        let base_r = VESSEL_BASE_R_UM * cam.vessel_tone * (1.0 + (pulse - 0.8) * 0.025);
        let pl = sample_plaque(world_um.x); // (top_plaque_um, bot_plaque_um)

        // Exact straight wall boundaries (y increases downward: top wall is y < yc, bottom wall is y > yc)
        let yc = VESSEL_CENTER_Y_UM;
        let y_media_top = yc - base_r;
        let y_media_bot = yc + base_r;
        // Sub-endothelial plaque bulges cleanly INWARD from the smooth muscle wall!
        let max_pl = max(0.0, base_r - 2.6);
        let pt = min(pl.x, max_pl);
        let pb = min(pl.y, max_pl);
        let y_lum_top = y_media_top + pt;
        let y_lum_bot = y_media_bot - pb;

        // Distance from lumen interior (< 0 inside blood lumen, > 0 inside plaque or vessel wall)
        let d_top = y_lum_top - world_um.y;
        let d_bot = world_um.y - y_lum_bot;
        let d_lumen = max(d_top, d_bot);

        // Smooth muscle wall (Tunica Media) thickness: visibly thickens during Vasoconstriction & thins during Vasodilation!
        let media_t = clamp(8.5 / max(cam.vessel_tone, 0.55), 5.5, 14.5);
        let adv_t = 9.0;
        let d_media = max(y_media_top - world_um.y, world_um.y - y_media_bot);

        // Outside the vessel: clean translucent surrounding connective tissue stroma (subtle organic fBm, ZERO zigzags!)
        let tissue_bg = select(
            bg_col * vec3<f32>(0.94, 0.925, 0.905),
            vec3<f32>(0.022, 0.024, 0.032),
            is_dark
        );
        let tissue_tex = organic_fbm(world_um * vec2<f32>(0.035, 0.08));
        col = tissue_bg * (0.96 + 0.05 * tissue_tex);

        // Tunica Adventitia (subtle pale fibrous collagen sheath)
        if (d_media < media_t + adv_t && d_media > 0.0) {
            let adv_m = smoothstep(media_t + adv_t, media_t + 1.5, d_media);
            let fib = organic_fbm(world_um * vec2<f32>(0.06, 0.35));
            let adv_col = select(vec3<f32>(0.86, 0.82, 0.80), vec3<f32>(0.07, 0.075, 0.095), is_dark) * (0.93 + 0.10 * fib);
            col = mix(col, adv_col, adv_m * 0.72);
        }

        // Tunica Media (organic contractile smooth muscle layer!)
        if (d_media < media_t + 0.8 && d_media > -0.5) {
            let med_m = smoothstep(media_t + 0.5, media_t - 0.5, d_media);
            let smc = organic_fbm(world_um * vec2<f32>(0.18, 0.42));
            let iel = exp(-pow(d_media / 0.85, 2.0)); // bright refractive Internal Elastic Lamina!
            let med_base = select(vec3<f32>(0.80, 0.71, 0.72), vec3<f32>(0.15, 0.10, 0.12), is_dark);
            var med_col = med_base * (0.90 + 0.14 * smc);
            med_col += select(vec3<f32>(0.10, 0.08, 0.06), vec3<f32>(0.14, 0.11, 0.09), is_dark) * iel;
            col = mix(col, med_col, med_m);
        }

        // Sub-Endothelial Atherosclerotic Plaque (organic amorphous lipid foam-cell core + smooth pale fibrous cap!)
        let in_plaque = d_lumen > -0.4 && d_media <= 0.4;
        if (in_plaque) {
            let pl_m = smoothstep(-0.4, 0.4, d_lumen);
            let foam = organic_fbm(world_um * 0.32);
            let droplets = organic_fbm(world_um * 0.85 + vec2<f32>(4.2, 8.7));
            let cap_w = smoothstep(2.6, 0.2, d_lumen);
            let lipid_col = select(vec3<f32>(0.88, 0.80, 0.54), vec3<f32>(0.34, 0.28, 0.12), is_dark)
                          * (0.86 + 0.14 * foam + 0.08 * droplets);
            let cap_col = select(vec3<f32>(0.87, 0.83, 0.76), vec3<f32>(0.24, 0.22, 0.20), is_dark) * (0.94 + 0.08 * foam);
            let pl_col = mix(lipid_col, cap_col, cap_w);
            col = mix(col, pl_col, pl_m);
        }

        // Blood Plasma Lumen + Real 3D Cylindrical Optical Shading + Live Flowing 3D RBCs!
        if (d_lumen < 0.6) {
            let lum_m = smoothstep(0.45, -0.45, d_lumen);
            // Subtle cylindrical meniscus shading (slightly brighter at centerline, faint refractive shadow right at wall!)
            let r_norm = clamp(abs(world_um.y - 0.5 * (y_lum_top + y_lum_bot)) / max(0.5 * (y_lum_bot - y_lum_top), 1.0), 0.0, 1.0);
            let cyl_sh = 1.0 - pow(r_norm, 3.0) * 0.09;
            let plasma_bg = bg_col * vec3<f32>(1.00, 0.992, 0.965) * cyl_sh;
            let cells_col = shade_cells(in.uv, inv_dims, plasma_bg);
            col = mix(col, cells_col, lum_m);
        }

        // Crisp Single-Cell Endothelial Lining right along the lumen interface (with subtle endothelial nuclear bumps!)
        let endo_line = exp(-pow(d_lumen / 0.65, 2.0));
        let endo_col = select(vec3<f32>(0.54, 0.44, 0.46), vec3<f32>(0.36, 0.30, 0.32), is_dark);
        col = mix(col, endo_col, endo_line * 0.68);
    }

    // Interactive pipette / plaque brush ring cursor
    if (cam.brush_mode != 0u) {
        let bd = length(world_um - vec2<f32>(cam.brush_pos_x, cam.brush_pos_y));
        let ring = exp(-pow((bd - cam.brush_rad_um) / max(1.4 / max(cam.px_per_um, 0.5), 0.35), 2.0));
        let ring_col = select(vec3<f32>(0.92, 0.72, 0.20), vec3<f32>(0.24, 0.76, 0.98), cam.sim_mode == 0u || cam.brush_mode == 2u);
        col = mix(col, ring_col, ring * 0.72);
    }

    let px_i = vec2<u32>(in.pos.xy);
    let dseed = px_i.x * 374761393u + px_i.y * 668265263u;
    let dither = (rand01(dseed) + rand01(dseed ^ 0x9E3779B9u) - 1.0) * (0.85 / 255.0);
    col += vec3<f32>(dither);

    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
