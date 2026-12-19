// Hyper-Realistic Optical Microscopy Compositor (Linear Light -> Exact sRGB):
// - Non-clipping 128 um camera-RGB Prahl OMLC spectral Beer-Lambert LUT (oxy + deoxy additive)
// - Per-cell Snell/Fresnel refractive grazing rims on ALL overlapping RBCs (.b channel)
// - 16-tap deterministic Vogel disk bokeh with foreground-masked lens_sign & lateral CA
// - Optically coherent Brightfield (0), sinusoidal-interference Nomarski DIC (1),
//   2-scale Fourier Zernike Phase Contrast (2), hollow Cardioid Darkfield (3)
// - Finite 760 um side-cut arteriole (NO tiling!): local tone_bins[128], corrugated endothelium
//   riding on buckled IEL, plump oval SMCs, kissing 100% occlusion seam, living intravital parenchyma,
//   and clean optical perfusion-aperture boundaries at x = 0 and x = 760 um.

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var tex_absorb: texture_2d<f32>;
@group(0) @binding(2) var tex_front: texture_2d<f32>;
@group(0) @binding(3) var lin_samp: sampler;
@group(0) @binding(4) var<storage, read> plaque_bins: array<vec2<f32>>;
@group(0) @binding(5) var tex_hb_lut: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> tone_bins: array<vec2<f32>>;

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

// Clamped finite-segment lookup — NO fract() / NO tiling outside [0, 760]!
fn sample_plaque(x_um: f32) -> vec2<f32> {
    let u = clamp(x_um / VESSEL_LEN_UM, 0.0, 0.999999) * f32(PLAQUE_BINS) - 0.5;
    let i0 = u32(clamp(i32(floor(u)), 0, i32(PLAQUE_BINS) - 1));
    let i1 = min(i0 + 1u, PLAQUE_BINS - 1u);
    let t = clamp(u - floor(u), 0.0, 1.0);
    return mix(plaque_bins[i0], plaque_bins[i1], t);
}

fn sample_tone(x_um: f32) -> f32 {
    let u = clamp(x_um / VESSEL_LEN_UM, 0.0, 0.999999) * f32(PLAQUE_BINS) - 0.5;
    let i0 = u32(clamp(i32(floor(u)), 0, i32(PLAQUE_BINS) - 1));
    let i1 = min(i0 + 1u, PLAQUE_BINS - 1u);
    let t = clamp(u - floor(u), 0.0, 1.0);
    return mix(tone_bins[i0].x, tone_bins[i1].x, t);
}

// Shared IEL buckling wave — BOTH IEL AND endothelial lining ride on this exact curve!
fn iel_buckle_wave(x_um: f32, side_seed: f32, eff_tone: f32) -> f32 {
    let buckle_amp = clamp((1.0 - eff_tone) * 2.15, 0.0, 1.15);
    let iel_warp = organic_fbm(vec2<f32>(x_um * 0.19, side_seed * 7.3)) * 2.2;
    let iel_amp_mod = 0.55 + 0.65 * organic_fbm(vec2<f32>(x_um * 0.14 + 3.1, side_seed * 5.7));
    return (sin(x_um * 1.07 + iel_warp + side_seed * 1.9) * 0.78
          + sin(x_um * 1.83 - iel_warp * 0.6 + side_seed * 0.7) * 0.28) * buckle_amp * iel_amp_mod;
}

// Endothelial nuclear bump profile along top/bottom vessel wall
fn endo_nucleus_bump(x_um: f32, side_seed: f32) -> f32 {
    let cell_w = 32.0;
    let idx = floor((x_um + side_seed * 13.7) / cell_w);
    let h = rand01(u32(i32(idx) * 7919 + i32(side_seed * 101.0) * 131 + 17));
    let local_x = fract((x_um + side_seed * 13.7) / cell_w) * cell_w - (11.0 + h * 10.0);
    let dx = local_x / (4.4 + h * 1.4);
    return exp(-dx * dx) * (0.62 + 0.34 * h);
}

// Crisp needle-shaped refractile cholesterol clefts inside necrotic lipid core
fn cholesterol_cleft(p_um: vec2<f32>) -> vec2<f32> {
    let cell_sz = 4.4;
    let gp = p_um / cell_sz;
    let base = vec2<i32>(floor(gp));
    var best_core = 0.0;
    var best_rim = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let ci = base + vec2<i32>(dx, dy);
            let s = u32(ci.x * 73856093 ^ ci.y * 19349663 ^ 83492791);
            if (rand01(s) < 0.34) { continue; }
            let ctr = (vec2<f32>(ci) + vec2<f32>(rand01(s + 1u), rand01(s + 2u)) * 0.72 + 0.14) * cell_sz;
            let ang = rand01(s + 3u) * PI;
            let ca = cos(ang);
            let sa = sin(ang);
            let d = p_um - ctr;
            let rx = abs(d.x * ca + d.y * sa);
            let ry = abs(-d.x * sa + d.y * ca);
            let len = 1.9 + rand01(s + 4u) * 2.2;
            let taper = max(0.0, 1.0 - rx / len);
            let half_w = 0.24 * taper;
            if (rx < len && ry < half_w + 0.26) {
                let c = smoothstep(half_w + 0.08, half_w * 0.25, ry) * smoothstep(len, len * 0.3, rx);
                let rim = smoothstep(half_w + 0.25, half_w + 0.06, ry) * (1.0 - c) * smoothstep(len, len * 0.35, rx);
                best_core = max(best_core, c);
                best_rim = max(best_rim, rim);
            }
        }
    }
    return vec2<f32>(best_core, best_rim);
}

// Packed circular vacuolated lipid-laden foam macrophages beneath fibrous cap
fn foam_vacuole(p_um: vec2<f32>) -> f32 {
    let cs = 2.6;
    let gp = p_um / cs;
    let base = vec2<i32>(floor(gp));
    var v = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let ci = base + vec2<i32>(dx, dy);
            let s = u32(ci.x * 19349663 ^ ci.y * 83492791 ^ 4123);
            if (rand01(s) < 0.30) { continue; }
            let ctr = (vec2<f32>(ci) + vec2<f32>(0.2 + 0.6 * rand01(s + 1u), 0.2 + 0.6 * rand01(s + 2u))) * cs;
            let r_vac = 0.55 + 0.50 * rand01(s + 3u);
            let d = length(p_um - ctr) / r_vac;
            v = max(v, smoothstep(1.05, 0.25, d));
        }
    }
    return v;
}

struct HistSample {
    albedo: vec3<f32>,
    relief: f32,
    scatter: f32,
}

// Unified optical-property generator for arterial/arteriolar wall, plaque & living intravital parenchyma!
fn eval_vessel_histology(
    world_um: vec2<f32>,
    eff_tone: f32,
    base_r: f32,
    media_t: f32,
    adv_t: f32,
    pt: f32,
    pb: f32,
) -> HistSample {
    var hs: HistSample;
    let yc = VESSEL_CENTER_Y_UM;
    let sum_p = pt + pb;
    let max_sum = 2.0 * base_r;
    var y_lum_top_b = (yc - base_r) + pt;
    var y_lum_bot_b = (yc + base_r) - pb;
    if (sum_p >= max_sum && sum_p > 1e-4) {
        let meet = (yc - base_r) + max_sum * (pt / sum_p);
        y_lum_top_b = meet;
        y_lum_bot_b = meet;
    }

    let y_mid = 0.5 * (y_lum_top_b + y_lum_bot_b);
    let is_top = world_um.y < y_mid;
    let side_seed = select(2.0, 1.0, is_top);
    let local_pl = select(pb, pt, is_top);

    // Subtle Glagov outward remodeling under atheromatous plaque
    let glagov = select(0.0, min(local_pl, base_r * 1.4) * 0.16, cam.vessel_pathology == 0u);
    let y_media_base = select(yc + base_r + glagov, yc - base_r - glagov, is_top);
    let y_lum_base = select(y_lum_bot_b, y_lum_top_b, is_top);

    // Corrugated IEL wave rides seamlessly into the endothelial lumen border during vasospasm!
    let iel_w = iel_buckle_wave(world_um.x, side_seed, eff_tone);
    let iel_lum_coup = select(0.18, 0.72, local_pl < 1.2) * (1.0 - smoothstep(0.0, 2.5, max(0.0, sum_p - max_sum + 1.5)));
    let nuc_bump = endo_nucleus_bump(world_um.x, side_seed);
    let y_lum_w = select(y_lum_base - nuc_bump * 0.80 - iel_w * iel_lum_coup,
                         y_lum_base + nuc_bump * 0.80 + iel_w * iel_lum_coup, is_top);

    let d_lumen = select(world_um.y - y_lum_w, y_lum_w - world_um.y, is_top);
    let d_media = select(world_um.y - y_media_base, y_media_base - world_um.y, is_top);

    // =========================================================================
    // LIVING INTRAVITAL PARENCHYMA (skeletal-muscle cross-striated myofibers +
    // delicate branching collagen web + soft deep defocused crossing venule shadow!)
    // =========================================================================
    let st_macro = organic_fbm(world_um * vec2<f32>(0.018, 0.028));
    let st_fib = organic_fbm(vec2<f32>(world_um.x * 0.036, world_um.y * 0.14 + sin(world_um.x * 0.018) * 2.1));
    let st_fine = organic_fbm(world_um * vec2<f32>(0.15, 0.34));
    // Soft oblique cremaster/skeletal myofiber texture (gentle, organic, zero hard stripes)
    let myo_coord = world_um.y * 0.042 + world_um.x * 0.008 + (st_macro - 0.5) * 2.2;
    let myo_band = 0.5 + 0.5 * sin(myo_coord * PI);
    let myofib_edge = pow(1.0 - abs(sin(myo_coord * 0.5 * PI)), 6.0);
    let sarc_x = world_um.x * 1.15 - world_um.y * 0.22;
    let sarc = 0.5 + 0.5 * sin(sarc_x);
    let tissue_depth = smoothstep(media_t + 3.0, media_t + 40.0, d_media);
    // Faint out-of-focus crossing deep capillary/venule ghost far below focal plane
    let cx_y = (world_um.x - 535.0) * 0.42 + (world_um.y - yc) + sin(world_um.x * 0.011) * 18.0;
    let deep_venule = exp(-pow(cx_y / 14.0, 2.0)) * smoothstep(22.0, 52.0, abs(world_um.y - yc)) * 0.068;
    let cx_y2 = -(world_um.x - 195.0) * 0.32 + (world_um.y - yc) + cos(world_um.x * 0.014) * 14.0;
    let deep_cap = exp(-pow(cx_y2 / 9.5, 2.0)) * smoothstep(18.0, 48.0, abs(world_um.y - yc)) * 0.048;

    var col = vec3<f32>(0.905, 0.892, 0.860)
            * (0.91 + 0.075 * st_macro + 0.045 * st_fib + 0.025 * st_fine)
            * (1.0 - myofib_edge * 0.036 * tissue_depth - (0.020 * myo_band + 0.014 * sarc) * tissue_depth);
    col = mix(col, vec3<f32>(0.76, 0.62, 0.60), deep_venule + deep_cap);
    var relief = (st_macro * 0.32 + st_fib * 0.44 + st_fine * 0.24) * 0.30
               + (0.10 * myo_band + 0.11 * myofib_edge + 0.03 * sarc) * tissue_depth;
    var scatter = (0.06 * smoothstep(0.54, 0.84, st_fib) + 0.06 * myofib_edge) * (0.4 + 0.6 * tissue_depth);

    // Sparse delicate stromal collagen threads & perivascular fibroblasts/mast cells
    let f_cell = vec2<f32>(world_um.x / 46.0, world_um.y / 19.0);
    let fi = vec2<i32>(floor(f_cell));
    let fs = u32(fi.x * 73856093 ^ fi.y * 19349663 ^ 4099);
    if (d_media > media_t + 3.0 && rand01(fs) > 0.72) {
        let fc = (vec2<f32>(fi) + vec2<f32>(0.15 + 0.70 * rand01(fs + 1u), 0.18 + 0.64 * rand01(fs + 2u))) * vec2<f32>(46.0, 19.0);
        let fang = (rand01(fs + 3u) - 0.5) * 0.55;
        let dvf = world_um - fc;
        let rxf = dvf.x * cos(fang) + dvf.y * sin(fang);
        let ryf = -dvf.x * sin(fang) + dvf.y * cos(fang);
        let fd = vec2<f32>(rxf / (3.8 + 2.4 * rand01(fs + 4u)), ryf / 0.95);
        let fnuc = exp(-dot(fd, fd));
        col *= (1.0 - fnuc * 0.11);
        relief += fnuc * 0.26;
        scatter += fnuc * 0.15;
    }

    // Tunica Adventitia: organic fBm-warped wavy longitudinal collagen fiber bundles
    if (d_media > -0.2 && d_media < media_t + adv_t) {
        let adv_m = smoothstep(media_t + adv_t, media_t + 0.6, d_media) * smoothstep(-0.2, media_t - 0.2, d_media);
        let adv_warp = organic_fbm(world_um * vec2<f32>(0.055, 0.20)) * 2.4;
        let wave = sin(world_um.x * 0.11 + adv_warp + d_media * 0.35) * 0.55;
        let bundle = 0.5 + 0.5 * sin((d_media + wave) * 2.35 + adv_warp * 0.6);
        let bundle_hi = pow(bundle, 2.0);
        let col_fib = organic_fbm(vec2<f32>(world_um.x * 0.085, (d_media + wave) * 0.55));
        let adv_alb = vec3<f32>(0.83, 0.80, 0.77) * (0.91 + 0.10 * col_fib - 0.06 * bundle_hi);
        col = mix(col, adv_alb, adv_m * 0.88);
        relief = mix(relief, 0.44 + 0.28 * bundle_hi + 0.22 * col_fib, adv_m);
        scatter = mix(scatter, 0.14 + 0.48 * bundle_hi, adv_m);
    }

    // Tunica Media: seamless organic packed smooth-muscle cells (3x3 jittered ovals, ZERO square tile seams!)
    let d_iel = d_media - iel_w;
    if (d_media > -0.6 && d_media < media_t + 0.6) {
        let med_m = smoothstep(media_t + 0.4, media_t - 0.35, d_media) * smoothstep(-0.6, 0.25, d_media);
        let n_layers = clamp(round(media_t / 4.1), 1.0, 3.0);
        let smc_sy = media_t / n_layers;
        let smc_sx = 4.9; // Constant axial pitch — vasospasm thickens radially without shrinking axially!
        let warp = vec2<f32>(
            organic_fbm(vec2<f32>(world_um.x * 0.24, d_media * 0.38)) - 0.5,
            organic_fbm(vec2<f32>(world_um.x * 0.24 + 9.3, d_media * 0.38 + 3.1)) - 0.5
        ) * 0.90;
        let qv = vec2<f32>((world_um.x + warp.x) / smc_sx, (d_media + warp.y) / max(smc_sy, 2.2));
        let qi = vec2<i32>(floor(qv));
        var d1 = 99.0;
        var d2 = 99.0;
        var best_v = vec2<f32>(0.0);
        var best_s = 0u;
        for (var vy = -1; vy <= 1; vy = vy + 1) {
            for (var vx = -1; vx <= 1; vx = vx + 1) {
                let ci = qi + vec2<i32>(vx, vy);
                let cs = u32(ci.x * 73856093 ^ ci.y * 19349663 ^ i32(side_seed * 83492791.0));
                let row_off = select(0.0, 0.42, (ci.y & 1) != 0);
                let ctr = vec2<f32>(f32(ci.x) + row_off * 0.5 + 0.16 + 0.68 * rand01(cs),
                                    f32(ci.y) + 0.22 + 0.56 * rand01(cs + 1u));
                let dv = qv - ctr;
                let dist = length(dv * vec2<f32>(0.94, 1.06));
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
        // Soft plump smooth-muscle fiber cushions with delicate intercellular endomysium (no carved-stone ridges!)
        let edge_d = d2 - d1;
        let cushion = smoothstep(0.0, 0.36, edge_d) * exp(-d1 * d1 * 1.15);
        let endomysium = smoothstep(0.18, 0.0, edge_d) * 0.24;
        let cyto = organic_fbm(world_um * 0.85 + vec2<f32>(f32(best_s & 255u) * 0.05, 1.7));
        let has_nuc = select(0.0, 1.0, rand01(best_s + 2u) > 0.48);
        let n_off = vec2<f32>((rand01(best_s + 3u) - 0.5) * 0.22, (rand01(best_s + 4u) - 0.5) * 0.18);
        let n_ang = (rand01(best_s + 7u) - 0.5) * 0.9;
        let dn = best_v - n_off;
        let rxn = dn.x * cos(n_ang) + dn.y * sin(n_ang);
        let ryn = -dn.x * sin(n_ang) + dn.y * cos(n_ang);
        let n_vec = vec2<f32>(rxn / (0.19 + 0.07 * rand01(best_s + 5u)), ryn / 0.14);
        let smc_nuc = exp(-dot(n_vec, n_vec) * 2.2) * has_nuc * smoothstep(0.04, 0.20, edge_d);

        let tone_var = 0.94 + 0.06 * rand01(best_s + 6u) + 0.05 * cyto;
        var med_alb = vec3<f32>(0.80, 0.75, 0.73) * tone_var;
        med_alb *= (1.0 - endomysium * 0.09 - smc_nuc * 0.14);
        col = mix(col, med_alb, med_m);
        relief = mix(relief, 0.47 + 0.13 * cushion + 0.18 * smc_nuc - 0.05 * endomysium + 0.07 * cyto, med_m);
        scatter = mix(scatter, 0.08 + 0.18 * endomysium + 0.18 * smc_nuc, med_m);
    }

    // Delicate fenestrated Internal Elastic Lamina (attenuated under thick atheroma core)
    let iel_fen = smoothstep(0.28, 0.50, hash_noise(vec2<f32>(world_um.x * 0.65, side_seed * 4.3)));
    let iel_intact = select(1.0, mix(1.0, 0.20 + 0.28 * iel_fen, smoothstep(2.0, 7.0, local_pl)), cam.vessel_pathology == 0u);
    let iel_band = exp(-pow(d_iel / 0.24, 2.0)) * iel_intact * (0.76 + 0.24 * iel_fen);
    col = mix(col, vec3<f32>(0.95, 0.94, 0.90), iel_band * 0.42);
    col *= (1.0 - exp(-pow((abs(d_iel) - 0.34) / 0.18, 2.0)) * 0.12 * iel_intact);
    relief += iel_band * 0.78;
    scatter += iel_band * 0.85;

    // Sub-Endothelial Pathology Layer (Atheromatous Plaque demo vs Hyaline Arteriolosclerosis)
    if (d_lumen > -0.35 && d_media <= 0.45 && local_pl > 0.22) {
        let pl_m = smoothstep(-0.35, 0.22, d_lumen) * smoothstep(0.45, -0.3, d_media);
        if (cam.vessel_pathology == 0u) {
            let cap_thick = clamp(1.3 + local_pl * 0.16, 1.3, 3.8);
            let cap_w = smoothstep(cap_thick + 0.9, cap_thick * 0.35, d_lumen);
            let foam = organic_fbm(world_um * 0.36);
            let debris = organic_fbm(world_um * 1.18 + vec2<f32>(4.2, 8.7));
            let cleft_cluster = smoothstep(0.28, 0.70, organic_fbm(world_um * 0.15 + vec2<f32>(2.3, 6.1)));
            let cf = cholesterol_cleft(world_um);
            let cleft_core = cf.x * cleft_cluster * smoothstep(cap_thick * 0.50, cap_thick + 1.3, d_lumen);
            let cleft_rim = cf.y * cleft_cluster * smoothstep(cap_thick * 0.50, cap_thick + 1.3, d_lumen);
            let foam_vac = foam_vacuole(world_um) * smoothstep(cap_thick + 3.4, cap_thick * 0.65, d_lumen);
            let calc_n = hash_noise(world_um * 0.95 + vec2<f32>(11.3, 3.7));
            let calc_f = smoothstep(0.84, 0.93, calc_n) * smoothstep(2.0, 0.3, abs(d_media + 1.6)) * smoothstep(4.0, 8.5, local_pl);

            var core_alb = vec3<f32>(0.80, 0.74, 0.60) * (0.85 + 0.15 * foam + 0.09 * debris);
            core_alb = mix(core_alb, vec3<f32>(0.91, 0.87, 0.78), foam_vac * 0.42);
            core_alb *= (1.0 - cleft_rim * 0.28);
            core_alb = mix(core_alb, vec3<f32>(0.97, 0.96, 0.92), cleft_core * 0.68);
            core_alb = mix(core_alb, vec3<f32>(0.45, 0.48, 0.54), calc_f * 0.74);

            // Smooth curving fibrous cap collagen fibers blending cleanly into intima
            let cap_bands = 0.5 + 0.5 * sin(d_lumen * 3.8 + organic_fbm(world_um * 0.22) * 1.4);
            let cap_alb = vec3<f32>(0.86, 0.83, 0.79) * (0.91 + 0.08 * cap_bands + 0.04 * foam);

            let pl_alb = mix(core_alb, cap_alb, cap_w);
            let pl_rel = mix(0.32 + 0.22 * foam + 0.22 * foam_vac + 0.62 * cleft_core + 0.78 * calc_f, 0.64 + 0.20 * cap_bands, cap_w);
            let pl_scat = mix(0.18 + 0.16 * debris + 0.26 * foam_vac + 0.92 * cleft_core + 0.90 * calc_f, 0.34 + 0.28 * cap_bands, cap_w);
            col = mix(col, pl_alb, pl_m);
            relief = mix(relief, pl_rel, pl_m);
            scatter = mix(scatter, pl_scat, pl_m);
        } else {
            // Hyaline Arteriolosclerosis (authentic 36 um arteriolar pathology: glassy homogeneous acellular thickening!)
            let lam = 0.5 + 0.5 * sin(d_lumen * 2.8);
            let glass = organic_fbm(world_um * 0.18);
            let hy_alb = vec3<f32>(0.90, 0.85, 0.84) * (0.94 + 0.04 * glass - 0.03 * lam);
            col = mix(col, hy_alb, pl_m);
            relief = mix(relief, 0.74 + 0.10 * glass + 0.06 * lam, pl_m);
            scatter = mix(scatter, 0.24 + 0.10 * lam, pl_m);
        }
    }

    // Endothelial cell lining & nucleus (refractile apical border + nuclear optical density)
    let endo_line = exp(-pow(d_lumen / 0.24, 2.0));
    let nuc_body = exp(-pow((d_lumen - 0.34) / 0.45, 2.0)) * nuc_bump;
    col = mix(col, vec3<f32>(0.64, 0.61, 0.60), endo_line * 0.48);
    col *= (1.0 - nuc_body * 0.14);
    relief += endo_line * 0.44 + nuc_body * 0.54;
    scatter += endo_line * 0.68 + nuc_body * 0.30;

    hs.albedo = col;
    hs.relief = relief;
    hs.scatter = scatter;
    return hs;
}

fn shade_cells(uv: vec2<f32>, inv_dims: vec2<f32>, bg_col: vec3<f32>) -> vec3<f32> {
    let abs_c = textureSampleLevel(tex_absorb, lin_samp, uv, 0.0);
    let fr_c = textureSampleLevel(tex_front, lin_samp, uv, 0.0);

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

    // 16-tap deterministic golden-angle Vogel disk bokeh with foreground-masked fr average
    if (blur_r > 0.35 && (abs_c.a > 0.002 || max_def_um > 0.01)) {
        var ab_sum = abs_c * 1.5;
        var w_ab = 1.5;
        var fr_sum = select(vec4<f32>(0.0), fr_c * 1.5, has_c_fg);
        var w_fg = select(0.0, 1.5, has_c_fg);

        for (var i = 0; i < 16; i = i + 1) {
            let fi = f32(i) + 0.5;
            let rad_f = sqrt(fi / 16.0) * blur_r;
            let ang = fi * 2.3999632;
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
    let sharp2 = focus_sharp * focus_sharp;

    let crowd_fade = exp(-ab.a * select(0.045, 0.095, is_vessel));
    let step_uv = inv_dims * clamp(cam.px_per_um * 0.24, 1.0, 2.8);
    let op_l = textureSampleLevel(tex_absorb, lin_samp, uv + vec2<f32>(-step_uv.x, 0.0), 0.0).a;
    let op_r = textureSampleLevel(tex_absorb, lin_samp, uv + vec2<f32>( step_uv.x, 0.0), 0.0).a;
    let op_u = textureSampleLevel(tex_absorb, lin_samp, uv + vec2<f32>( 0.0, -step_uv.y), 0.0).a;
    let op_d = textureSampleLevel(tex_absorb, lin_samp, uv + vec2<f32>( 0.0,  step_uv.y), 0.0).a;
    let op_max = max(max(op_l, op_r), max(op_u, op_d));
    let op_min = min(min(op_l, op_r), min(op_u, op_d));
    // Scale Becke edges by sharp2 so defocused bokeh cells never retain hard ringing!
    let edge_outer = clamp((op_max - ab.a) * 0.42, 0.0, 1.0) * sharp2 * crowd_fade;
    let edge_inner = clamp((ab.a - op_min) * 0.36, 0.0, 1.0) * sharp2 * crowd_fade;

    // Clamped front-surface height gradient along Wollaston shear (-1,-1)/sqrt(2) AND isotropic ridge for Darkfield
    let sh_step = inv_dims * clamp(cam.px_per_um * 0.14, 0.8, 1.8);
    let fr_sp = textureSampleLevel(tex_front, lin_samp, uv + vec2<f32>(-0.7071, -0.7071) * sh_step, 0.0);
    let fr_sm = textureSampleLevel(tex_front, lin_samp, uv + vec2<f32>( 0.7071,  0.7071) * sh_step, 0.0);
    let dz_same = select(0.0, fr_sp.b - fr_sm.b, fr_sp.a > 0.5 && fr_sm.a > 0.5 && abs(fr_sp.b - fr_sm.b) < 1.35);
    let fr_xl = textureSampleLevel(tex_front, lin_samp, uv + vec2<f32>(-sh_step.x, 0.0), 0.0);
    let fr_xr = textureSampleLevel(tex_front, lin_samp, uv + vec2<f32>( sh_step.x, 0.0), 0.0);
    let fr_yu = textureSampleLevel(tex_front, lin_samp, uv + vec2<f32>(0.0, -sh_step.y), 0.0);
    let fr_yd = textureSampleLevel(tex_front, lin_samp, uv + vec2<f32>(0.0,  sh_step.y), 0.0);
    let dz_x = select(0.0, fr_xr.b - fr_xl.b, fr_xr.a > 0.5 && fr_xl.a > 0.5 && abs(fr_xr.b - fr_xl.b) < 1.2);
    let dz_y = select(0.0, fr_yd.b - fr_yu.b, fr_yd.a > 0.5 && fr_yu.a > 0.5 && abs(fr_yd.b - fr_yu.b) < 1.2);
    let dz_iso = length(vec2<f32>(dz_x, dz_y));

    let fr_dic_src = select(fr.r, mix(fr.r, fr_c.r, 0.70), cam.optics_mode == 1u && has_c_fg);
    let dic = clamp(fr_dic_src, -1.0, 1.0);
    let graz = clamp(select(fr.g, mix(fr.g, fr_c.g, 0.55), cam.optics_mode == 1u && has_c_fg), 0.0, 1.0);
    let rim = graz * (0.18 + 0.82 * focus_sharp) * fg_mask * mix(0.45, 1.0, crowd_fade);
    let is_sel = fr_c.a > 6.0;
    let lens_sign = select(0.0, (select(fr.a, fr.a - 8.0, fr.a > 6.0) - 2.0), fg_mask > 0.05 && fr.a > 0.5);

    // Subtle high-NA lateral chromatic aberration (~0.35 px radial R/B offset on brightfield)
    let na_path = select(1.62, 2.05, is_vessel);
    var trans_hb = sample_hb_trans(ab.r * na_path, ab.g * na_path);
    if (cam.optics_mode == 0u && cam.px_per_um > 6.0) {
        let ca_off = (uv - vec2<f32>(0.5)) * inv_dims * 0.65;
        let ab_r = textureSampleLevel(tex_absorb, lin_samp, uv + ca_off, 0.0);
        let ab_b = textureSampleLevel(tex_absorb, lin_samp, uv - ca_off, 0.0);
        trans_hb.r = sample_hb_trans(ab_r.r * na_path, ab_r.g * na_path).r;
        trans_hb.b = sample_hb_trans(ab_b.r * na_path, ab_b.g * na_path).b;
    }

    // Per-cell multiplicative Snell/Fresnel rim extinction (.b channel) — crisp warm rims without sepia shift!
    let rim_ext = exp(-ab.b * select(0.58, 0.36, is_vessel));
    let mie_deep = exp(-ab.a * select(0.008, 0.016, is_vessel));
    let trans = trans_hb * mix(1.0, mie_deep, 0.55);
    var col = bg_col;

    if (cam.optics_mode == 0u) {
        // MODE 0: TRUE UNSTAINED OIL-IMMERSION BRIGHTFIELD
        col = bg_col * trans * mix(1.0, rim_ext, 0.85);
        col *= (1.0 - rim * 0.22);
        let focus_invert = clamp(signed_defocus_um / def_norm, -1.5, 1.5) * cam.dof_strength;
        let becke_outer = edge_outer * clamp(0.11 + focus_invert * 0.12, 0.0, 0.25);
        let becke_dark = edge_outer * clamp(0.09 - focus_invert * 0.08, 0.0, 0.20);
        let becke_inner = edge_inner * clamp(0.05 - focus_invert * 0.11, 0.0, 0.20);
        let lens_caustic = lens_sign * (0.042 + focus_invert * 0.095) * sharp2 * mix(0.32, 1.0, crowd_fade);
        col *= (1.0 - becke_dark * 0.50);
        col += vec3<f32>(0.97, 0.96, 0.92) * (becke_outer + becke_inner) + vec3<f32>(0.99, 0.97, 0.91) * lens_caustic;
        col *= (1.0 + dic * 0.030 * focus_sharp * fg_mask);
    } else if (cam.optics_mode == 1u) {
        // MODE 1: SOFT PEARLESCENT BIAS-RETARDED NOMARSKI DIC (translucent glass relief, NOT chrome!)
        let dic_vis = select(0.16 + 0.84 * focus_sharp, 0.86 + 0.14 * focus_sharp, is_vessel) * fg_mask;
        let slope = clamp(dic * 1.05 + dz_same * 0.70, -1.45, 1.45) * dic_vis;
        let phi_bias = 1.28; // Balanced translucent pearl bias
        let phase_tot = clamp(phi_bias + slope * 0.96, 0.18, 2.86);
        let s_bg = sin(0.5 * phi_bias);
        let s_cur = sin(0.5 * phase_tot);
        let i_dic = (s_cur * s_cur) / (s_bg * s_bg);
        let faint_tint = mix(vec3<f32>(1.0), trans, 0.07);
        let dic_tint = mix(vec3<f32>(0.96, 0.98, 1.00), vec3<f32>(1.02, 1.01, 0.98), clamp(slope * 0.5 + 0.5, 0.0, 1.0));
        col = clamp(bg_col * faint_tint * dic_tint * i_dic, vec3<f32>(0.025), vec3<f32>(0.95));
    } else if (cam.optics_mode == 2u) {
        // MODE 2: MONOCHROME 546 nm ZERNIKE POSITIVE PHASE CONTRAST (gentle 2-scale Fourier interference!)
        let r_in = clamp(cam.px_per_um * 1.75, 2.2, 18.0);
        let r_out = clamp(cam.px_per_um * 3.85, 4.5, 34.0);
        var op_lp = 0.0;
        for (var k = 0; k < 8; k = k + 1) {
            let a = f32(k) * (TAU / 8.0);
            let dir_k = vec2<f32>(cos(a), sin(a)) * inv_dims;
            op_lp += textureSampleLevel(tex_absorb, lin_samp, uv + dir_k * r_in, 0.0).a * 0.65;
            op_lp += textureSampleLevel(tex_absorb, lin_samp, uv + dir_k * r_out, 0.0).a * 0.35;
        }
        op_lp /= 8.0;
        let phi = 0.30 * ab.a;
        let phi_lp = 0.30 * op_lp;
        let p_amp = 0.52;
        let re = cos(phi) - cos(phi_lp);
        let im = p_amp - (sin(phi) - sin(phi_lp));
        let i_rel = (re * re + im * im) / (p_amp * p_amp);
        let i_tone = i_rel / (1.0 + 0.35 * max(0.0, i_rel - 1.0));
        let mono_val = mix(1.0, clamp(i_tone, 0.08, 2.15), 0.32 + 0.68 * focus_sharp);
        col = bg_col * mono_val; // Strictly monochrome 546 nm green-gray
    } else {
        // MODE 3: CARDIOID DARKFIELD (hollow pitch-black interiors, isotropic silver-pearl front rims!)
        let deep_scat = clamp(ab.a * 0.0018, 0.0, 0.025);
        let edge_ridge = clamp(dz_iso * 0.42, 0.0, 0.72) * fg_mask;
        let rim_ring = (pow(clamp(graz, 0.0, 1.0), 2.15) * 1.18 + edge_ridge * 0.52) * (0.28 + 0.72 * focus_sharp) * fg_mask;
        let rim_warm = 0.5 + 0.5 * dic;
        let rim_col = mix(vec3<f32>(0.84, 0.89, 0.96), vec3<f32>(0.98, 0.95, 0.89), rim_warm);
        col = bg_col + vec3<f32>(0.68, 0.09, 0.05) * deep_scat + rim_col * rim_ring;
        col = col / (vec3<f32>(1.0) + max(vec3<f32>(0.0), col - vec3<f32>(0.6)) * 0.65);
    }

    if (is_sel) {
        col = mix(col, vec3<f32>(0.04, 0.58, 0.92), 0.22 + rim * 0.55);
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
    var bg_col = vec3<f32>(0.905, 0.892, 0.855) * koehler; // Warm Köhler halogen (~0.95 sRGB)
    if (cam.optics_mode == 1u) { bg_col = vec3<f32>(0.33, 0.34, 0.33) * koehler; }       // Classic DIC mid-gray
    else if (cam.optics_mode == 2u) { bg_col = vec3<f32>(0.21, 0.255, 0.205) * koehler; } // 546 nm green Phase
    else if (cam.optics_mode == 3u) { bg_col = vec3<f32>(0.0009, 0.0011, 0.0016); }       // Deep cardioid Darkfield

    var col = bg_col;

    if (cam.sim_mode == 0u) {
        // MODE 0: STILL MICROSCOPE SLIDE
        let half_s = cam.world_size_um * 0.5;
        let q_box = abs(world_um - half_s) - half_s + vec2<f32>(10.0);
        let sd_slide = length(max(q_box, vec2<f32>(0.0))) + min(max(q_box.x, q_box.y), 0.0) - 10.0;
        if (sd_slide > 0.0) {
            let glass_out = select(vec3<f32>(0.64, 0.68, 0.72) * koehler, vec3<f32>(0.003, 0.004, 0.006), cam.optics_mode == 3u);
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
        // MODE 1: FINITE 21:1 SIDE-CUT ARTERIOLE (strictly x in [0, 760] um — NO tiling!)
        let x_out_d = max(-world_um.x, world_um.x - VESSEL_LEN_UM);
        if (x_out_d > 0.0) {
            // Clean beveled optical perfusion-chamber / tissue-section cut-edge margin
            let mount_bg = select(
                select(vec3<f32>(0.16, 0.17, 0.19), vec3<f32>(0.55, 0.56, 0.54), cam.optics_mode == 0u),
                vec3<f32>(0.004, 0.005, 0.008),
                cam.optics_mode == 3u
            ) * koehler;
            let bevel_hl = exp(-pow((x_out_d - 1.6) / 1.4, 2.0));
            let bevel_sh = exp(-pow((x_out_d - 5.0) / 3.8, 2.0));
            let mount_fade = smoothstep(0.0, 9.0, x_out_d);
            // Soft radial optical glass tint beyond the tissue window
            var ec = mix(bg_col * 0.72, mount_bg, mount_fade);
            ec += vec3<f32>(0.14, 0.15, 0.16) * bevel_hl * select(1.0, 0.35, cam.optics_mode == 3u);
            ec *= (1.0 - bevel_sh * 0.24);
            return vec4<f32>(linear_to_srgb(ec), 1.0);
        }

        let edge_vig = 1.0 - exp(-pow(min(world_um.x, VESSEL_LEN_UM - world_um.x) / 5.5, 2.0)) * 0.12;
        bg_col *= edge_vig;

        let pulse = vessel_pulse_wave(cam.heart_phase);
        let eff_tone = sample_tone(world_um.x);
        let base_r = VESSEL_BASE_R_UM * eff_tone * (1.0 + (pulse - 0.96) * 0.02);
        let pl = sample_plaque(world_um.x);
        let pt = max(0.0, pl.x);
        let pb = max(0.0, pl.y);
        let sum_p = pt + pb;
        let max_sum = 2.0 * base_r;

        // Exact cross-sectional area conservation of smooth muscle Tunica Media locally!
        let media_area_over_pi = 2.0 * VESSEL_BASE_R_UM * 5.2 + 5.2 * 5.2;
        let media_t = sqrt(base_r * base_r + media_area_over_pi) - base_r;
        let adv_t = 9.5;

        let yc = VESSEL_CENTER_Y_UM;
        var y_top_b = (yc - base_r) + pt;
        var y_bot_b = (yc + base_r) - pb;
        let is_kissing = sum_p >= max_sum && sum_p > 1e-4;
        if (is_kissing) {
            let meet = (yc - base_r) + max_sum * (pt / sum_p);
            y_top_b = meet;
            y_bot_b = meet;
        }
        let iel_lum_coup = select(0.18, 0.72, max(pt, pb) < 1.2) * (1.0 - smoothstep(0.0, 2.5, max(0.0, sum_p - max_sum + 1.5)));
        let top_wave = iel_buckle_wave(world_um.x, 1.0, eff_tone) * iel_lum_coup;
        let bot_wave = iel_buckle_wave(world_um.x, 2.0, eff_tone) * iel_lum_coup;
        let top_bump = endo_nucleus_bump(world_um.x, 1.0) * 0.80;
        let bot_bump = endo_nucleus_bump(world_um.x, 2.0) * 0.80;
        let y_lum_top = y_top_b + top_bump + top_wave;
        let y_lum_bot = y_bot_b - bot_bump - bot_wave;
        let d_lumen = max(y_lum_top - world_um.y, world_um.y - y_lum_bot);

        let hs = eval_vessel_histology(world_um, eff_tone, base_r, media_t, adv_t, pt, pb);
        var wall_col = bg_col * hs.albedo;
        if (cam.optics_mode == 1u) {
            let eps_um = max(0.24, 0.72 / max(cam.px_per_um, 0.8));
            let hs_s = eval_vessel_histology(world_um + vec2<f32>(-0.7071, -0.7071) * eps_um, eff_tone, base_r, media_t, adv_t, pt, pb);
            let grad_s = clamp((hs_s.relief - hs.relief) * 2.8, -1.35, 1.35);
            let phi_b = 1.08;
            let ph_t = clamp(phi_b + grad_s * 1.15, 0.14, 2.94);
            let sb = sin(0.5 * phi_b);
            let sc = sin(0.5 * ph_t);
            wall_col = clamp(bg_col * mix(vec3<f32>(1.0), hs.albedo, 0.10) * ((sc * sc) / (sb * sb)), vec3<f32>(0.01), vec3<f32>(0.94));
        } else if (cam.optics_mode == 2u) {
            let eps_um = max(0.4, 1.1 / max(cam.px_per_um, 0.8));
            let hs_l = eval_vessel_histology(world_um + vec2<f32>(-eps_um, 0.0), eff_tone, base_r, media_t, adv_t, pt, pb).relief;
            let hs_r = eval_vessel_histology(world_um + vec2<f32>( eps_um, 0.0), eff_tone, base_r, media_t, adv_t, pt, pb).relief;
            let hs_u = eval_vessel_histology(world_um + vec2<f32>(0.0, -eps_um), eff_tone, base_r, media_t, adv_t, pt, pb).relief;
            let hs_d = eval_vessel_histology(world_um + vec2<f32>(0.0,  eps_um), eff_tone, base_r, media_t, adv_t, pt, pb).relief;
            let lap = 0.25 * (hs_l + hs_r + hs_u + hs_d) - hs.relief;
            wall_col = bg_col * clamp(1.0 - (hs.relief - 0.35) * 0.72, 0.25, 1.25) + vec3<f32>(0.36, 0.42, 0.35) * clamp(lap * 1.4, 0.0, 0.45);
        } else if (cam.optics_mode == 3u) {
            let raw_w = bg_col + vec3<f32>(0.76, 0.80, 0.86) * pow(clamp(hs.scatter, 0.0, 1.0), 1.55) * 0.62;
            wall_col = raw_w / (vec3<f32>(1.0) + raw_w * 0.45);
        }
        col = wall_col;

        // Crisp dark endothelial kissing seam wherever upper & lower caps/bumps meet (no blunt 2-3 px step!)
        if (is_kissing || y_lum_bot <= y_lum_top + 0.05) {
            let d_seam = abs(world_um.y - 0.5 * (y_lum_top + y_lum_bot));
            let seam_m = exp(-pow(d_seam / 0.34, 2.0));
            if (cam.optics_mode == 3u) {
                col += vec3<f32>(0.85, 0.82, 0.76) * seam_m * 0.52;
            } else {
                col = mix(col, bg_col * vec3<f32>(0.34, 0.25, 0.23), seam_m * 0.68);
            }
        } else if (d_lumen < 0.65) {
            // Blood Plasma Lumen + Flowing 3D RBCs + delicate translucent glycocalyx sheen along CFL edge
            let lum_m = smoothstep(0.45, -0.35, d_lumen);
            let r_norm = clamp(abs(world_um.y - 0.5 * (y_lum_top + y_lum_bot)) / max(0.5 * (y_lum_bot - y_lum_top), 1.0), 0.0, 1.0);
            let cyl_sh = 1.0 - pow(r_norm, 3.0) * 0.08;
            let plasma_tint = select(vec3<f32>(1.00, 0.992, 0.968), vec3<f32>(1.0), cam.optics_mode != 0u);
            let plasma_bg = bg_col * plasma_tint * cyl_sh;
            var cells_col = shade_cells(in.uv, inv_dims, plasma_bg);
            let glyco_m = smoothstep(-0.65, -0.05, d_lumen) * smoothstep(0.10, -0.20, d_lumen);
            if (cam.optics_mode == 0u) { cells_col = mix(cells_col, bg_col * vec3<f32>(0.97, 0.98, 0.96), glyco_m * 0.14); }
            col = mix(col, cells_col, lum_m);
        }
    }

    // Color-coded brush ring cursor for pipette / all 4 Vessel tools
    if (cam.brush_mode != 0u) {
        let bd = length(world_um - vec2<f32>(cam.brush_pos_x, cam.brush_pos_y));
        let ring = exp(-pow((bd - cam.brush_rad_um) / max(1.4 / max(cam.px_per_um, 0.5), 0.35), 2.0));
        var ring_col = vec3<f32>(0.05, 0.55, 0.92); // Slide pipette / Remove Plaque (blue)
        if (cam.sim_mode == 1u) {
            if (cam.brush_mode == 1u) { ring_col = vec3<f32>(0.85, 0.52, 0.04); }      // Add Plaque (amber)
            else if (cam.brush_mode == 3u) { ring_col = vec3<f32>(0.82, 0.16, 0.22); } // Constrict Wall (crimson)
            else if (cam.brush_mode == 4u) { ring_col = vec3<f32>(0.08, 0.65, 0.48); } // Dilate Wall (emerald)
        }
        col = mix(col, ring_col, ring * 0.78);
    }

    // Exact Linear -> sRGB encoding
    var srgb = linear_to_srgb(col);

    // Subtle Poisson photon shot noise (variance scales with sqrt(I)) + 8-bit anti-banding dither
    let px_i = vec2<u32>(in.pos.xy);
    let dseed = px_i.x * 374761393u + px_i.y * 668265263u;
    let lum_s = clamp(dot(srgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.02, 1.0);
    let shot_amp = select(0.011 * sqrt(lum_s), 0.005 * sqrt(lum_s), cam.optics_mode == 3u);
    let grain = (rand01(dseed ^ 0xA511E9B3u) - 0.5) * shot_amp;
    let dither = (rand01(dseed) + rand01(dseed ^ 0x9E3779B9u) - 1.0) * (0.75 / 255.0);
    srgb += vec3<f32>(grain + dither);

    return vec4<f32>(clamp(srgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
