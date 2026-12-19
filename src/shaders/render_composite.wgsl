// Hyper-Realistic Optical Microscopy Compositor (Linear Light -> Exact sRGB):
// - Polychromatic Prahl OMLC spectral Beer-Lambert LUT (128x128 linear sRGB, oxy + deoxy additive)
// - 16-tap deterministic Vogel disk bokeh with foreground-masked lens_sign (ZERO dark ring artifact!)
// - Correct Becke outer/inner focal direction & biconcave diverging-lens focal inversion (Delta n = +0.067)
// - Optically coherent Brightfield (0), Optical-Sectioned Nomarski DIC (1), Zernike Phase Contrast (2), Darkfield (3)
// - Full arteriolar wall histology: endothelial nuclear bumps, corrugated fenestrated IEL, cross-sectioned SMCs,
//   area-conserving Tunica Media, adventitia collagen, fibrous cap, necrotic core, cholesterol clefts, or hyaline sclerosis.

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var tex_absorb: texture_2d<f32>;
@group(0) @binding(2) var tex_front: texture_2d<f32>;
@group(0) @binding(3) var lin_samp: sampler;
@group(0) @binding(4) var<storage, read> plaque_bins: array<vec2<f32>>;
@group(0) @binding(5) var tex_hb_lut: texture_2d<f32>;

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

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

fn sample_hb_trans(l_oxy_um: f32, l_deoxy_um: f32) -> vec3<f32> {
    let scale = (HB_LUT_SIZE - 1.0) / HB_LUT_SIZE;
    let off = 0.5 / HB_LUT_SIZE;
    let u = sqrt(clamp(l_oxy_um / HB_LUT_MAX_UM, 0.0, 1.0)) * scale + off;
    let v = sqrt(clamp(l_deoxy_um / HB_LUT_MAX_UM, 0.0, 1.0)) * scale + off;
    return textureSampleLevel(tex_hb_lut, lin_samp, vec2<f32>(u, v), 0.0).rgb;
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
    return mix(plaque_bins[i0], plaque_bins[i1], fract(u));
}

// Endothelial nuclear bump profile along top/bottom vessel wall (spaced ~32 um, oval 10 x 1.0 um)
fn endo_nucleus_bump(x_um: f32, side_seed: f32) -> f32 {
    let cell_w = 32.0;
    let idx = floor((x_um + side_seed * 13.7) / cell_w);
    let h = rand01(u32(i32(idx) * 7919 + i32(side_seed * 101.0) * 131 + 17));
    let local_x = fract((x_um + side_seed * 13.7) / cell_w) * cell_w - (11.0 + h * 10.0);
    let dx = local_x / (4.4 + h * 1.4);
    return exp(-dx * dx) * (0.62 + 0.34 * h);
}

// Needle-shaped translucent cholesterol clefts inside necrotic lipid core (2x2 Voronoi cell hash)
fn cholesterol_cleft(p_um: vec2<f32>) -> f32 {
    let cell_sz = 4.6;
    let gp = p_um / cell_sz;
    let base = vec2<i32>(floor(gp));
    var best = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let ci = base + vec2<i32>(dx, dy);
            let s = u32(ci.x * 73856093 ^ ci.y * 19349663 ^ 83492791);
            if (rand01(s) < 0.42) { continue; }
            let ctr = (vec2<f32>(ci) + vec2<f32>(rand01(s + 1u), rand01(s + 2u)) * 0.72 + 0.14) * cell_sz;
            let ang = rand01(s + 3u) * PI;
            let ca = cos(ang);
            let sa = sin(ang);
            let d = p_um - ctr;
            let rx = abs(d.x * ca + d.y * sa);
            let ry = abs(-d.x * sa + d.y * ca);
            let len = 1.6 + rand01(s + 4u) * 1.9;
            // Fusiform pointed crystal needle
            let taper = max(0.0, 1.0 - rx / len);
            let half_w = 0.28 * taper;
            if (rx < len && ry < half_w + 0.18) {
                let c = smoothstep(half_w + 0.16, half_w * 0.3, ry) * smoothstep(len, len * 0.35, rx);
                best = max(best, c);
            }
        }
    }
    return best;
}

struct HistSample {
    albedo: vec3<f32>,
    relief: f32,
    scatter: f32,
}

// Unified optical-property generator for arterial/arteriolar wall & plaque histology
// Works identically across Brightfield (unstained intravital), Nomarski DIC, Phase Contrast, and Darkfield!
fn eval_vessel_histology(
    world_um: vec2<f32>,
    base_r: f32,
    media_t: f32,
    adv_t: f32,
    pt: f32,
    pb: f32,
) -> HistSample {
    var hs: HistSample;
    let yc = VESSEL_CENTER_Y_UM;
    let is_top = world_um.y < yc;
    let side_seed = select(2.0, 1.0, is_top);
    let local_pl = select(pb, pt, is_top);

    // Subtle outward (Glagov positive) remodeling of media/IEL under atheromatous plaque
    let glagov = select(0.0, local_pl * 0.22, cam.vessel_pathology == 0u);
    let y_media_base = select(yc + base_r + glagov, yc - base_r - glagov, is_top);
    let y_lum_base = select(yc + base_r - pb, yc - base_r + pt, is_top);

    // Endothelial nuclear bump projects gently into the lumen (0.6-1.0 um)
    let nuc_bump = endo_nucleus_bump(world_um.x, side_seed);
    let y_lum_w = select(y_lum_base - nuc_bump * 0.82, y_lum_base + nuc_bump * 0.82, is_top);

    let d_lumen = select(world_um.y - y_lum_w, y_lum_w - world_um.y, is_top);
    let d_media = select(world_um.y - y_media_base, y_media_base - world_um.y, is_top);

    // Perivascular loose connective tissue / interstitial stroma (low-contrast organic fibers, never dead beige!)
    let st_macro = organic_fbm(world_um * vec2<f32>(0.025, 0.055));
    let st_fib = organic_fbm(vec2<f32>(world_um.x * 0.045, world_um.y * 0.22 + sin(world_um.x * 0.03) * 1.4));
    let st_fine = organic_fbm(world_um * vec2<f32>(0.18, 0.42));
    var col = vec3<f32>(0.91, 0.90, 0.87) * (0.94 + 0.05 * st_macro + 0.04 * st_fib + 0.02 * st_fine);
    var relief = (st_macro * 0.35 + st_fib * 0.45 + st_fine * 0.20) * 0.26;
    var scatter = 0.06 * smoothstep(0.56, 0.85, st_fib);

    // Sparse faint perivascular fibroblasts (jittered per cell, no regular dashed-line repeat!)
    let f_cell = vec2<f32>(world_um.x / 52.0, world_um.y / 17.0);
    let fi = vec2<i32>(floor(f_cell));
    let fs = u32(fi.x * 73856093 ^ fi.y * 19349663 ^ 4099);
    if (d_media > media_t + 4.0 && rand01(fs) > 0.80) {
        let fc = (vec2<f32>(fi) + vec2<f32>(0.15 + 0.70 * rand01(fs + 1u), 0.18 + 0.64 * rand01(fs + 2u))) * vec2<f32>(52.0, 17.0);
        let fang = (rand01(fs + 3u) - 0.5) * 0.45;
        let dvf = world_um - fc;
        let rxf = dvf.x * cos(fang) + dvf.y * sin(fang);
        let ryf = -dvf.x * sin(fang) + dvf.y * cos(fang);
        let fd = vec2<f32>(rxf / (3.4 + 2.2 * rand01(fs + 4u)), ryf / 0.85);
        let fnuc = exp(-dot(fd, fd));
        col *= (1.0 - fnuc * 0.08);
        relief += fnuc * 0.20;
        scatter += fnuc * 0.12;
    }

    // Tunica Adventitia: organic fBm-warped wavy longitudinal collagen fiber bundles
    if (d_media > -0.2 && d_media < media_t + adv_t) {
        let adv_m = smoothstep(media_t + adv_t, media_t + 0.6, d_media) * smoothstep(-0.2, media_t - 0.2, d_media);
        let adv_warp = organic_fbm(world_um * vec2<f32>(0.055, 0.20)) * 2.4;
        let wave = sin(world_um.x * 0.11 + adv_warp + d_media * 0.35) * 0.55;
        let bundle = 0.5 + 0.5 * sin((d_media + wave) * 2.35 + adv_warp * 0.6);
        let bundle_hi = pow(bundle, 2.0);
        let col_fib = organic_fbm(vec2<f32>(world_um.x * 0.085, (d_media + wave) * 0.55));
        let adv_alb = vec3<f32>(0.84, 0.82, 0.79) * (0.93 + 0.09 * col_fib - 0.05 * bundle_hi);
        col = mix(col, adv_alb, adv_m * 0.82);
        relief = mix(relief, 0.42 + 0.26 * bundle_hi + 0.20 * col_fib, adv_m);
        scatter = mix(scatter, 0.14 + 0.46 * bundle_hi, adv_m);
    }

    // Internal Elastic Lamina (IEL): crisp 0.30 um glassy sheet buckling into organic irregular corrugations on constriction!
    let buckle_amp = clamp((1.0 - cam.vessel_tone) * 2.5, 0.0, 1.25);
    let iel_warp = organic_fbm(vec2<f32>(world_um.x * 0.19, side_seed * 7.3)) * 2.2;
    let iel_amp_mod = 0.55 + 0.70 * organic_fbm(vec2<f32>(world_um.x * 0.14 + 3.1, side_seed * 5.7));
    let iel_wave = (sin(world_um.x * 1.07 + iel_warp + side_seed * 1.9) * 0.78
                 + sin(world_um.x * 1.83 - iel_warp * 0.6 + side_seed * 0.7) * 0.28) * buckle_amp * iel_amp_mod;
    let d_iel = d_media - iel_wave;

    // Tunica Media: soft organic ovoid cross-sectioned smooth muscle cells (NO hard bathroom-tile seams!)
    if (d_media > -0.6 && d_media < media_t + 0.6) {
        let med_m = smoothstep(media_t + 0.4, media_t - 0.35, d_media) * smoothstep(-0.6, 0.25, d_media);
        let smc_sx = clamp(3.3 * cam.vessel_tone + 1.2, 2.8, 6.2);
        let smc_sy = clamp(media_t / max(round(media_t / 3.7), 1.0), 2.8, 5.2);
        let warp = vec2<f32>(
            organic_fbm(vec2<f32>(world_um.x * 0.32, d_media * 0.42)) - 0.5,
            organic_fbm(vec2<f32>(world_um.x * 0.32 + 11.7, d_media * 0.42 + 4.3)) - 0.5
        ) * 0.85;
        let qv = vec2<f32>((world_um.x + warp.x) / smc_sx, (d_media + warp.y) / smc_sy);
        let qi = vec2<i32>(floor(qv));
        var d1 = 99.0;
        var d2 = 99.0;
        var best_v = vec2<f32>(0.0);
        var best_s = 0u;
        for (var vy = -1; vy <= 1; vy = vy + 1) {
            for (var vx = -1; vx <= 1; vx = vx + 1) {
                let ci = qi + vec2<i32>(vx, vy);
                let cs = u32(ci.x * 73856093 ^ ci.y * 19349663 ^ i32(side_seed * 83492791.0));
                let ctr = vec2<f32>(ci) + vec2<f32>(0.18 + 0.64 * rand01(cs), 0.20 + 0.60 * rand01(cs + 1u));
                let dv = qv - ctr;
                let dist = length(dv);
                if (dist < d1) {
                    d2 = d1;
                    d1 = dist;
                    best_v = dv;
                    best_s = cs;
                } else if (dist < d2) {
                    d2 = dist;
                }
            }
        }
        // Soft ovoid muscle cushion + faint delicate intercellular matrix (not carved stone!)
        let edge_d = d2 - d1;
        let oval_r2 = dot(best_v / vec2<f32>(0.48, 0.44), best_v / vec2<f32>(0.48, 0.44));
        let cushion = exp(-oval_r2 * 1.45) * smoothstep(0.0, 0.34, edge_d);
        let seam = smoothstep(0.18, 0.01, edge_d) * 0.48;
        let cyto = organic_fbm(world_um * 0.72 + vec2<f32>(f32(best_s & 255u) * 0.03, 1.7));
        // ~58% of thin longitudinal cuts intersect the eccentric ovoid SMC nucleus
        let has_nuc = select(0.0, 1.0, rand01(best_s + 2u) > 0.42);
        let n_off = vec2<f32>((rand01(best_s + 3u) - 0.5) * 0.16, (rand01(best_s + 4u) - 0.5) * 0.14);
        let n_vec = (best_v - n_off) / vec2<f32>(0.19 + 0.08 * rand01(best_s + 5u), 0.23);
        let smc_nuc = exp(-dot(n_vec, n_vec) * 2.0) * has_nuc * smoothstep(0.05, 0.22, edge_d);

        // Restrained unstained translucent smooth-muscle tone with slightly crisper tissue depth
        let tone_var = 0.92 + 0.10 * rand01(best_s + 6u) + 0.05 * cyto;
        var med_alb = vec3<f32>(0.80, 0.76, 0.74) * tone_var;
        med_alb *= (1.0 - seam * 0.11 - smc_nuc * 0.15);
        col = mix(col, med_alb, med_m);
        relief = mix(relief, 0.48 + 0.20 * cushion + 0.24 * smc_nuc - 0.14 * seam + 0.08 * cyto, med_m);
        scatter = mix(scatter, 0.08 + 0.24 * seam + 0.22 * smc_nuc, med_m);
    }

    // Crisp fenestrated IEL ribbon (attenuated/fragmented beneath thick atheromatous necrotic core)
    let iel_fen = smoothstep(0.26, 0.48, hash_noise(vec2<f32>(world_um.x * 0.65, side_seed * 4.3)));
    let iel_intact = select(1.0, mix(1.0, 0.22 + 0.30 * iel_fen, smoothstep(2.0, 7.0, local_pl)), cam.vessel_pathology == 0u);
    let iel_band = exp(-pow(d_iel / 0.30, 2.0)) * iel_intact * (0.78 + 0.22 * iel_fen);
    col = mix(col, vec3<f32>(0.97, 0.96, 0.92), iel_band * 0.50);
    col *= (1.0 - exp(-pow((abs(d_iel) - 0.40) / 0.22, 2.0)) * 0.14 * iel_intact);
    relief += iel_band * 0.88;
    scatter += iel_band * 0.92;

    // Sub-Endothelial Pathology Layer (Atheromatous Plaque demo vs Hyaline Arteriolosclerosis)
    if (d_lumen > -0.35 && d_media <= 0.45 && local_pl > 0.25) {
        let pl_m = smoothstep(-0.35, 0.25, d_lumen) * smoothstep(0.45, -0.3, d_media);
        if (cam.vessel_pathology == 0u) {
            // Focal Atheromatous Plaque: stratified fibrous cap + foam cells + clustered cholesterol clefts + calc flecks
            let cap_thick = clamp(1.3 + local_pl * 0.16, 1.3, 3.8);
            let cap_w = smoothstep(cap_thick + 0.8, cap_thick * 0.45, d_lumen);
            let foam = organic_fbm(world_um * 0.36);
            let debris = organic_fbm(world_um * 1.15 + vec2<f32>(4.2, 8.7));
            let cleft_cluster = smoothstep(0.32, 0.72, organic_fbm(world_um * 0.15 + vec2<f32>(2.3, 6.1)));
            let cleft = cholesterol_cleft(world_um) * cleft_cluster * smoothstep(cap_thick * 0.55, cap_thick + 1.4, d_lumen);
            // Bubbly pale lipid-laden foam macrophage vacuoles near shoulder / sub-cap zone
            let foam_cell = smoothstep(0.70, 0.86, organic_fbm(world_um * 0.95 + vec2<f32>(9.1, 2.4))) * smoothstep(cap_thick + 2.8, cap_thick * 0.7, d_lumen);
            let calc_n = hash_noise(world_um * 0.95 + vec2<f32>(11.3, 3.7));
            let calc_f = smoothstep(0.84, 0.93, calc_n) * smoothstep(2.0, 0.3, abs(d_media + 1.6)) * smoothstep(4.0, 8.5, local_pl);

            var core_alb = vec3<f32>(0.82, 0.77, 0.65) * (0.86 + 0.15 * foam + 0.08 * debris);
            core_alb = mix(core_alb, vec3<f32>(0.91, 0.88, 0.81), foam_cell * 0.44);
            core_alb *= (1.0 - smoothstep(0.05, 0.25, cleft) * (1.0 - smoothstep(0.35, 0.80, cleft)) * 0.18);
            core_alb = mix(core_alb, vec3<f32>(0.96, 0.96, 0.93), cleft * 0.62);
            core_alb = mix(core_alb, vec3<f32>(0.48, 0.50, 0.56), calc_f * 0.72);

            let cap_bands = 0.5 + 0.5 * sin(d_lumen * 4.4 + organic_fbm(world_um * 0.25) * 1.8);
            let cap_alb = vec3<f32>(0.87, 0.86, 0.83) * (0.91 + 0.08 * cap_bands + 0.04 * foam);

            let pl_alb = mix(core_alb, cap_alb, cap_w);
            let pl_rel = mix(0.32 + 0.22 * foam + 0.18 * foam_cell + 0.58 * cleft + 0.75 * calc_f, 0.68 + 0.22 * cap_bands, cap_w);
            let pl_scat = mix(0.18 + 0.16 * debris + 0.24 * foam_cell + 0.90 * cleft + 0.88 * calc_f, 0.38 + 0.32 * cap_bands, cap_w);
            col = mix(col, pl_alb, pl_m);
            relief = mix(relief, pl_rel, pl_m);
            scatter = mix(scatter, pl_scat, pl_m);
        } else {
            // Hyaline Arteriolosclerosis (authentic 36 um arteriolar pathology: glassy homogeneous acellular thickening!)
            let lam = 0.5 + 0.5 * sin(d_lumen * 2.8);
            let glass = organic_fbm(world_um * 0.18);
            let hy_alb = vec3<f32>(0.90, 0.86, 0.85) * (0.95 + 0.04 * glass - 0.03 * lam);
            col = mix(col, hy_alb, pl_m);
            relief = mix(relief, 0.74 + 0.10 * glass + 0.06 * lam, pl_m);
            scatter = mix(scatter, 0.24 + 0.10 * lam, pl_m);
        }
    }

    // Endothelial cell lining & nucleus (crisp refractile apical border + faint nuclear optical density)
    let endo_line = exp(-pow(d_lumen / 0.28, 2.0));
    let nuc_body = exp(-pow((d_lumen - 0.35) / 0.48, 2.0)) * nuc_bump;
    col = mix(col, vec3<f32>(0.68, 0.66, 0.65), endo_line * 0.45);
    col *= (1.0 - nuc_body * 0.12);
    relief += endo_line * 0.45 + nuc_body * 0.52;
    scatter += endo_line * 0.72 + nuc_body * 0.32;

    hs.albedo = col;
    hs.relief = relief;
    hs.scatter = scatter;
    return hs;
}

fn shade_cells(uv: vec2<f32>, inv_dims: vec2<f32>, bg_col: vec3<f32>) -> vec3<f32> {
    let abs_c = textureSampleLevel(tex_absorb, lin_samp, uv, 0.0);
    let fr_c = textureSampleLevel(tex_front, lin_samp, uv, 0.0);

    // Pre-probe 4 diagonal neighbors so out-of-focus bokeh feathers smoothly OUTWARD into plasma!
    let probe_uv = inv_dims * clamp(cam.px_per_um * 0.35, 1.5, 4.8);
    let p_d1 = abs(textureSampleLevel(tex_front, lin_samp, uv + vec2<f32>( probe_uv.x,  probe_uv.y), 0.0).b);
    let p_d2 = abs(textureSampleLevel(tex_front, lin_samp, uv + vec2<f32>(-probe_uv.x,  probe_uv.y), 0.0).b);
    let p_d3 = abs(textureSampleLevel(tex_front, lin_samp, uv + vec2<f32>( probe_uv.x, -probe_uv.y), 0.0).b);
    let p_d4 = abs(textureSampleLevel(tex_front, lin_samp, uv + vec2<f32>(-probe_uv.x, -probe_uv.y), 0.0).b);
    let has_c_fg = fr_c.a > 0.5;
    let c_def_um = abs(fr_c.b);
    let max_def_um = max(select(0.0, c_def_um, has_c_fg), max(max(p_d1, p_d2), max(p_d3, p_d4)));
    let is_vessel = cam.sim_mode == 1u;
    let def_norm = select(6.0, 14.0, is_vessel);
    let max_blur_px = select(select(10.0, 5.2, cam.optics_mode == 1u), 4.0, is_vessel);
    let blur_r = clamp((max_def_um / def_norm) * cam.dof_strength * clamp(cam.px_per_um * 0.40, 0.0, max_blur_px), 0.0, max_blur_px);

    var ab = abs_c;
    var fr = fr_c;
    var fg_mask = select(0.0, 1.0, has_c_fg);

    // 16-tap deterministic golden-angle Vogel disk gather with FOREGROUND-MASKED fr average (fixes Bug #7!)
    if (blur_r > 0.35 && (abs_c.a > 0.002 || max_def_um > 0.01)) {
        var ab_sum = abs_c * 1.5;
        var w_ab = 1.5;
        var fr_sum = select(vec4<f32>(0.0), fr_c * 1.5, has_c_fg);
        var w_fg = select(0.0, 1.5, has_c_fg);

        for (var i = 0; i < 16; i = i + 1) {
            let fi = f32(i) + 0.5;
            let rad_f = sqrt(fi / 16.0) * blur_r;
            let ang = fi * 2.3999632; // Golden angle — zero cross/ring ghost artifacts!
            let suv = uv + vec2<f32>(cos(ang), sin(ang)) * inv_dims * rad_f;
            let ab_t = textureSampleLevel(tex_absorb, lin_samp, suv, 0.0);
            let fr_t = textureSampleLevel(tex_front, lin_samp, suv, 0.0);
            let tap_def = abs(fr_t.b);
            let wt = select(0.35, clamp(tap_def / max(max_def_um * 0.5, 0.5), 0.25, 1.0), fr_t.a > 0.5);
            ab_sum += ab_t * wt;
            w_ab += wt;
            if (fr_t.a > 0.5) {
                fr_sum += fr_t * wt;
                w_fg += wt;
            }
        }
        ab = ab_sum / max(w_ab, 1e-4);
        if (w_fg > 1e-4) {
            fr = fr_sum / w_fg;
            fg_mask = clamp(w_fg / (w_ab * 0.72), 0.0, 1.0);
        } else {
            fr = vec4<f32>(0.0);
            fg_mask = 0.0;
        }
    }

    let signed_defocus_um = fr.b;
    let dof_sigma_um = select(select(5.6, 4.4, cam.optics_mode == 1u), 18.0, is_vessel);
    let focus_sharp = exp(-pow(signed_defocus_um / dof_sigma_um, 2.0) * cam.dof_strength);

    // Local edge gradient for Becke halo — suppress unsharp-mask ringing inside dense overlapping blood stacks!
    let crowd_fade = exp(-ab.a * select(0.04, 0.095, is_vessel));
    let step_uv = inv_dims * clamp(cam.px_per_um * 0.24, 1.0, 2.8);
    let op_l = textureSampleLevel(tex_absorb, lin_samp, uv + vec2<f32>(-step_uv.x, 0.0), 0.0).a;
    let op_r = textureSampleLevel(tex_absorb, lin_samp, uv + vec2<f32>( step_uv.x, 0.0), 0.0).a;
    let op_u = textureSampleLevel(tex_absorb, lin_samp, uv + vec2<f32>( 0.0, -step_uv.y), 0.0).a;
    let op_d = textureSampleLevel(tex_absorb, lin_samp, uv + vec2<f32>( 0.0,  step_uv.y), 0.0).a;
    let op_max = max(max(op_l, op_r), max(op_u, op_d));
    let op_min = min(min(op_l, op_r), min(op_u, op_d));
    // Compare against unblurred abs_c.a (NOT blurred ab.a) to eliminate high-pass speckle confetti in throats!
    let edge_outer = clamp((op_max - abs_c.a) * 0.44, 0.0, 1.0) * (0.25 + 0.75 * focus_sharp) * crowd_fade;
    let edge_inner = clamp((abs_c.a - op_min) * 0.36, 0.0, 1.0) * (0.25 + 0.75 * focus_sharp) * crowd_fade;

    // Keep crisp front normal contribution in Nomarski DIC so overlapping RBCs show sharp 3D shadow-cast relief
    let fr_dic_src = select(fr.r, mix(fr.r, fr_c.r, 0.65), cam.optics_mode == 1u && has_c_fg);
    let dic = clamp(fr_dic_src, -1.0, 1.0);
    let graz = clamp(select(fr.g, mix(fr.g, fr_c.g, 0.50), cam.optics_mode == 1u && has_c_fg), 0.0, 1.0);
    let rim = graz * (0.22 + 0.78 * focus_sharp) * fg_mask * mix(0.45, 1.0, crowd_fade);
    let is_sel = fr_c.a > 6.0;
    let lens_sign = select(0.0, (select(fr.a, fr.a - 8.0, fr.a > 6.0) - 2.0), fg_mask > 0.05 && fr.a > 0.5);

    // Exact polychromatic Prahl spectral Beer-Lambert transmittance in LINEAR light
    // Condenser oblique-NA + multiple-scattering effective path multiplier yields authentic golden-straw -> cherry-crimson!
    let na_path = select(1.48, 2.05, is_vessel);
    let trans_hb = sample_hb_trans(ab.r * na_path, ab.g * na_path);
    let mie_deep = exp(-ab.a * select(0.008, 0.026, is_vessel));
    let trans = trans_hb * exp(-ab.b * na_path) * mix(1.0, mie_deep, 0.72);
    var col = bg_col;

    if (cam.optics_mode == 0u) {
        // MODE 0: TRUE UNSTAINED WET-MOUNT BRIGHTFIELD (pale golden-straw single disc -> amber -> cherry-crimson vessel!)
        col = bg_col * trans;
        // Real Delta n = +0.067 Schlick Fresnel membrane grazing edge darkening
        col *= (1.0 - rim * 0.40);
        // Correct Becke line rule (+focus_invert = focus BELOW cell -> outer halo bright; -focus_invert = ABOVE -> inward bright!)
        let focus_invert = clamp(signed_defocus_um / def_norm, -1.5, 1.5) * cam.dof_strength;
        let becke_outer = edge_outer * clamp(0.11 + focus_invert * 0.11, 0.0, 0.24);
        let becke_inner = edge_inner * clamp(0.05 - focus_invert * 0.10, 0.0, 0.18);
        let lens_caustic = lens_sign * (0.036 + focus_invert * 0.088) * (0.25 + 0.75 * focus_sharp) * mix(0.35, 1.0, crowd_fade);
        col += vec3<f32>(0.96, 0.96, 0.92) * (becke_outer + becke_inner) + vec3<f32>(0.99, 0.97, 0.90) * lens_caustic;
        // Minimal symmetric Köhler oblique modeling (NO plastic terracotta shading!)
        col *= (1.0 + dic * 0.03 * focus_sharp * fg_mask);
    } else if (cam.optics_mode == 1u) {
        // MODE 1: OPTICAL-SECTIONED NOMARSKI DIC (ZERO X-ray tex_absorb.a derivative!)
        // Neutral Wollaston gray relief driven purely by hardware Depth32Float front surface normal!
        let faint_tint = mix(vec3<f32>(1.0), trans, 0.10);
        col = bg_col * faint_tint;
        let dic_vis = select(0.18 + 0.82 * focus_sharp, 0.85 + 0.15 * focus_sharp, is_vessel) * fg_mask;
        let relief_grad = clamp(dic * (0.72 + 0.48 * graz), -1.0, 1.0) * dic_vis;
        let dic_hi = vec3<f32>(0.92, 0.93, 0.91);
        let dic_lo = vec3<f32>(0.055, 0.058, 0.056);
        if (relief_grad > 0.0) {
            col = mix(col, dic_hi, relief_grad * 0.78);
        } else {
            col = mix(col, dic_lo, (-relief_grad) * 0.80);
        }
        col *= (1.0 - rim * 0.16);
    } else if (cam.optics_mode == 2u) {
        // MODE 2: ZERNIKE POSITIVE PHASE CONTRAST (true Delta-phi = 0.765 * L_total + broad ~1.2 um halo!)
        let halo_r_px = clamp(cam.px_per_um * 1.15, 2.0, 14.0);
        var op_ring = 0.0;
        for (var k = 0; k < 12; k = k + 1) {
            let a = f32(k) * (TAU / 12.0);
            op_ring += textureSampleLevel(tex_absorb, lin_samp, uv + vec2<f32>(cos(a), sin(a)) * inv_dims * halo_r_px, 0.0).a;
        }
        op_ring /= 12.0;
        let delta_phi = 0.765 * ab.a; // 2*pi / 0.55 * 0.067 * L_um
        let low_halo = clamp((op_ring - ab.a) * 0.38, 0.0, 1.2) * (0.35 + 0.65 * focus_sharp) * exp(-ab.a * 0.06);
        let dark_body = clamp(1.0 - sin(clamp(delta_phi, 0.0, 2.2)) * 0.66 - ab.a * 0.035, 0.07, 1.0);
        col = bg_col * (dark_body * mix(vec3<f32>(1.0), trans, 0.12)) + vec3<f32>(0.42, 0.48, 0.41) * low_halo;
        col += vec3<f32>(0.24, 0.28, 0.23) * (rim * 0.48 + edge_outer * 0.32);
    } else {
        // MODE 3: OPTICAL DARKFIELD (hollow dark interiors, luminous silver-pearl thin membrane rings!)
        let core_scat = (1.0 - trans.g) * 0.065;
        let rim_ring = pow(clamp(graz, 0.0, 1.0), 1.32) * (0.35 + 0.65 * focus_sharp) * fg_mask;
        let edge_scat = edge_outer * 0.58;
        let raw_df = bg_col + vec3<f32>(0.85, 0.22, 0.12) * core_scat + vec3<f32>(0.90, 0.92, 0.96) * (rim_ring * 0.92 + edge_scat)
                   + vec3<f32>(0.78, 0.72, 0.58) * (max(0.0, dic) * rim_ring * 0.28);
        col = raw_df / (vec3<f32>(1.0) + raw_df * 0.35);
    }

    if (is_sel) {
        col = mix(col, vec3<f32>(0.04, 0.58, 0.92), 0.20 + rim * 0.55);
    }
    return col;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(tex_absorb, 0));
    let inv_dims = 1.0 / max(dims, vec2<f32>(1.0));
    let screen_rel = (in.uv - vec2<f32>(0.5)) * cam.viewport;
    let vig_r2 = dot(in.uv - vec2<f32>(0.5), in.uv - vec2<f32>(0.5));
    let koehler = 1.0 - vig_r2 * 0.14;
    let world_um = cam.cam_um + screen_rel / max(cam.px_per_um, 1e-4);

    // Linear-space Köhler optical illumination backdrop per microscopy mode
    var bg_col = vec3<f32>(0.905, 0.895, 0.858) * koehler; // Warm Köhler halogen (~0.957, 0.952, 0.934 sRGB)
    if (cam.optics_mode == 1u) { bg_col = vec3<f32>(0.42, 0.43, 0.42) * koehler; }      // Neutral DIC gray (~0.68 sRGB)
    else if (cam.optics_mode == 2u) { bg_col = vec3<f32>(0.21, 0.25, 0.21) * koehler; } // 546 nm green Phase (~0.50 sRGB)
    else if (cam.optics_mode == 3u) { bg_col = vec3<f32>(0.0022, 0.0026, 0.0036); }     // Deep optical Darkfield

    var col = bg_col;

    if (cam.sim_mode == 0u) {
        // MODE 0: STILL MICROSCOPE SLIDE
        let half_s = cam.world_size_um * 0.5;
        let q_box = abs(world_um - half_s) - half_s + vec2<f32>(10.0);
        let sd_slide = length(max(q_box, vec2<f32>(0.0))) + min(max(q_box.x, q_box.y), 0.0) - 10.0;
        if (sd_slide > 0.0) {
            let glass_out = select(vec3<f32>(0.64, 0.68, 0.72) * koehler, vec3<f32>(0.005, 0.006, 0.009), cam.optics_mode == 3u);
            let rim_hl = exp(-pow((sd_slide - 3.0) / 3.0, 2.0));
            let rim_sh = exp(-pow((sd_slide - 9.0) / 4.0, 2.0));
            var ec = mix(bg_col * 0.85, glass_out, smoothstep(0.0, 14.0, sd_slide));
            ec += vec3<f32>(0.16, 0.18, 0.20) * rim_hl;
            ec *= (1.0 - rim_sh * 0.18);
            return vec4<f32>(linear_to_srgb(ec), 1.0);
        }
        bg_col *= (1.0 - exp(-pow(abs(sd_slide) / 7.5, 2.0)) * 0.09);
        col = shade_cells(in.uv, inv_dims, bg_col);
    } else {
        // MODE 1: STRAIGHT 21:1 SIDE-CUT ARTERIOLE (760 x 36 um!)
        let pulse = vessel_pulse_wave(cam.heart_phase);
        let base_r = VESSEL_BASE_R_UM * cam.vessel_tone * (1.0 + (pulse - 0.96) * 0.02);
        let pl = sample_plaque(world_um.x);
        let max_pl = max(0.0, base_r - 2.6);
        let pt = min(pl.x, max_pl);
        let pb = min(pl.y, max_pl);

        // Exact cross-sectional area conservation of smooth muscle Tunica Media (5.2 um at healthy R = 18 um!)
        let media_area_over_pi = 2.0 * VESSEL_BASE_R_UM * 5.2 + 5.2 * 5.2;
        let media_t = sqrt(base_r * base_r + media_area_over_pi) - base_r;
        let adv_t = 9.5;

        let yc = VESSEL_CENTER_Y_UM;
        let top_bump = endo_nucleus_bump(world_um.x, 1.0) * 0.82;
        let bot_bump = endo_nucleus_bump(world_um.x, 2.0) * 0.82;
        let y_lum_top = yc - base_r + pt + top_bump;
        let y_lum_bot = yc + base_r - pb - bot_bump;
        let d_lumen = max(y_lum_top - world_um.y, world_um.y - y_lum_bot);

        // Evaluate unified wall histology + optional directional shear sample for DIC/Phase relief!
        let hs = eval_vessel_histology(world_um, base_r, media_t, adv_t, pt, pb);
        var wall_col = bg_col * hs.albedo;
        if (cam.optics_mode == 1u) {
            let eps_um = max(0.24, 0.75 / max(cam.px_per_um, 0.8));
            let hs_s = eval_vessel_histology(world_um + vec2<f32>(-0.7071, -0.7071) * eps_um, base_r, media_t, adv_t, pt, pb);
            let grad_s = clamp((hs_s.relief - hs.relief) * 2.6, -1.0, 1.0);
            wall_col = bg_col * mix(vec3<f32>(1.0), hs.albedo, 0.14);
            if (grad_s > 0.0) { wall_col = mix(wall_col, vec3<f32>(0.88, 0.89, 0.87), grad_s * 0.72); }
            else { wall_col = mix(wall_col, vec3<f32>(0.08, 0.085, 0.082), (-grad_s) * 0.74); }
        } else if (cam.optics_mode == 2u) {
            let eps_um = max(0.4, 1.1 / max(cam.px_per_um, 0.8));
            let hs_l = eval_vessel_histology(world_um + vec2<f32>(-eps_um, 0.0), base_r, media_t, adv_t, pt, pb).relief;
            let hs_r = eval_vessel_histology(world_um + vec2<f32>( eps_um, 0.0), base_r, media_t, adv_t, pt, pb).relief;
            let hs_u = eval_vessel_histology(world_um + vec2<f32>(0.0, -eps_um), base_r, media_t, adv_t, pt, pb).relief;
            let hs_d = eval_vessel_histology(world_um + vec2<f32>(0.0,  eps_um), base_r, media_t, adv_t, pt, pb).relief;
            let lap = 0.25 * (hs_l + hs_r + hs_u + hs_d) - hs.relief;
            wall_col = bg_col * clamp(1.0 - (hs.relief - 0.35) * 0.72, 0.25, 1.25) + vec3<f32>(0.36, 0.42, 0.35) * clamp(lap * 1.4, 0.0, 0.45);
        } else if (cam.optics_mode == 3u) {
            let raw_w = bg_col + vec3<f32>(0.82, 0.85, 0.90) * pow(clamp(hs.scatter, 0.0, 1.0), 1.35) * 0.78;
            wall_col = raw_w / (vec3<f32>(1.0) + raw_w * 0.38);
        }
        col = wall_col;

        // Blood Plasma Lumen + Flowing 3D RBCs + delicate translucent glycocalyx sheen along CFL edge
        if (d_lumen < 0.65) {
            let lum_m = smoothstep(0.45, -0.35, d_lumen);
            let r_norm = clamp(abs(world_um.y - 0.5 * (y_lum_top + y_lum_bot)) / max(0.5 * (y_lum_bot - y_lum_top), 1.0), 0.0, 1.0);
            let cyl_sh = 1.0 - pow(r_norm, 3.0) * 0.08;
            // Very faint natural albumin/bilirubin pale straw plasma tint (< 2% linear attenuation)
            let plasma_tint = select(vec3<f32>(1.00, 0.992, 0.968), vec3<f32>(1.0), cam.optics_mode != 0u);
            let plasma_bg = bg_col * plasma_tint * cyl_sh;
            var cells_col = shade_cells(in.uv, inv_dims, plasma_bg);
            // Subtle endothelial glycocalyx translucent sheen (0.45 um exclusion layer inside CFL)
            let glyco_m = smoothstep(-0.65, -0.05, d_lumen) * smoothstep(0.10, -0.20, d_lumen);
            if (cam.optics_mode == 0u) { cells_col = mix(cells_col, bg_col * vec3<f32>(0.97, 0.98, 0.96), glyco_m * 0.14); }
            col = mix(col, cells_col, lum_m);
        }
    }

    // Interactive pipette / plaque brush ring cursor
    if (cam.brush_mode != 0u) {
        let bd = length(world_um - vec2<f32>(cam.brush_pos_x, cam.brush_pos_y));
        let ring = exp(-pow((bd - cam.brush_rad_um) / max(1.4 / max(cam.px_per_um, 0.5), 0.35), 2.0));
        let ring_col = select(vec3<f32>(0.85, 0.52, 0.04), vec3<f32>(0.05, 0.55, 0.92), cam.sim_mode == 0u || cam.brush_mode == 2u);
        col = mix(col, ring_col, ring * 0.72);
    }

    // Exact Linear -> sRGB encoding (fixes Bug #2!)
    var srgb = linear_to_srgb(col);

    // Subtle zero-flicker optical sensor micro-grain + 8-bit anti-banding dither
    let px_i = vec2<u32>(in.pos.xy);
    let dseed = px_i.x * 374761393u + px_i.y * 668265263u;
    let grain = (rand01(dseed ^ 0xA511E9B3u) - 0.5) * select(0.011, 0.006, cam.optics_mode == 3u);
    let dither = (rand01(dseed) + rand01(dseed ^ 0x9E3779B9u) - 1.0) * (0.75 / 255.0);
    srgb += vec3<f32>(grain + dither);

    return vec4<f32>(clamp(srgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
