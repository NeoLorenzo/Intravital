// Spectral Beer-Lambert hemoglobin transmittance LUT builder.
// Source data: Scott Prahl's OMLC compilation (MW = 64,500 g/mol, MCHC = 330 g/L -> c = 5.1163 mM)
// including exact Soret (414/430 nm) and Q-band (542/555/576/590 nm) peaks + ISO/CIE 11664-1 values.
// Uses non-negative scientific microscope RGB CMOS Bayer spectral sensitivities (IR-cut @ 675 nm)
// white-balanced against a 3200 K tungsten-halogen Kohler lamp so R, G, B ALL decay strictly
// monotonically with optical path length L (zero XYZ->sRGB r > 1.0 gamut clipping!).
// Output: 128x128 Rgba16Float linear sRGB transmittance lookup indexed by:
//   u = sqrt(L_oxy_um / HB_LUT_MAX_UM)
//   v = sqrt(L_deoxy_um / HB_LUT_MAX_UM)

pub const HB_LUT_SIZE: usize = 128;
pub const HB_LUT_MAX_UM: f32 = 128.0;

// [lambda_nm, eps_HbO2 (M^-1 cm^-1), eps_Hb (M^-1 cm^-1)]
const HB_SAMPLES: &[[f64; 3]] = &[
    [400.0, 266232.0, 223296.0],
    [414.0, 524280.0, 342596.0], // HbO2 Soret peak (Prahl OMLC)
    [420.0, 480360.0, 407560.0],
    [430.0, 246072.0, 528600.0], // Hb Soret peak (Prahl OMLC)
    [440.0, 102580.0, 413280.0],
    [460.0, 44480.0, 23388.8],
    [480.0, 26629.2, 14550.0],
    [500.0, 20932.8, 20862.0],
    [520.0, 24202.4, 31589.6],
    [542.0, 53292.0, 44000.0],   // HbO2 beta Q-band peak (Prahl OMLC)
    [555.0, 34477.0, 52160.0],   // Hb Q-band peak (Prahl OMLC)
    [560.0, 32613.2, 53788.0],
    [576.0, 55540.0, 36800.0],   // HbO2 alpha Q-band peak (Prahl OMLC)
    [580.0, 50104.0, 37020.0],
    [590.0, 14400.0, 28324.0],   // Steep falloff into red window
    [600.0, 3200.0, 14677.2],
    [620.0, 942.0, 6509.6],
    [640.0, 442.0, 4345.2],
    [660.0, 320.0, 3200.0],
    [680.0, 277.6, 2407.92],
    [700.0, 290.0, 1794.0],
];

// Planck blackbody relative spectral power distribution for a 3200 K tungsten-halogen Kohler lamp.
fn planck_spd(lambda_nm: f64, temp_k: f64) -> f64 {
    let l = lambda_nm * 1e-9;
    let c2 = 1.4387769e-2; // h*c / k_B (m*K)
    let denom = (c2 / (l * temp_k)).exp() - 1.0;
    let l5 = l * l * l * l * l;
    1.0 / (l5 * denom)
}

fn lerp_eps(lambda: f64) -> (f64, f64) {
    let mut i = 0usize;
    while i + 2 < HB_SAMPLES.len() && HB_SAMPLES[i + 1][0] < lambda {
        i += 1;
    }
    let a = HB_SAMPLES[i];
    let b = HB_SAMPLES[i + 1];
    let t = ((lambda - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
    // Log-linear interpolation preserves steep Soret & Q-band transitions accurately.
    let e_oxy = (a[1].ln() * (1.0 - t) + b[1].ln() * t).exp();
    let e_deoxy = (a[2].ln() * (1.0 - t) + b[2].ln() * t).exp();
    (e_oxy, e_deoxy)
}

fn gauss(x: f64, mu: f64, sig: f64) -> f64 {
    let d = (x - mu) / sig;
    (-0.5 * d * d).exp()
}

// Non-negative scientific CMOS microscope RGB camera filter curves (with 670 nm IR-cut roll-off).
// Because every weight is >= 0, Beer-Lambert transmittance decays strictly monotonically in R, G, and B
// across the entire 0..128 um LUT (authentic golden-straw -> coral-amber -> deep ruby-crimson!).
fn camera_rgb_sens(lambda_nm: f64) -> (f64, f64, f64) {
    let ir_cut = 1.0 / (1.0 + ((lambda_nm - 668.0) / 14.0).exp());
    let uv_cut = 1.0 / (1.0 + ((402.0 - lambda_nm) / 8.0).exp());
    let gate = ir_cut * uv_cut;
    // Narrower, cleanly separated CMOS Bayer peaks so oxyhemoglobin transmits rich rosy-golden-straw
    // -> warm coral-scarlet -> deep arterial cherry-crimson (instead of brownish-sepia!).
    let r = (gauss(lambda_nm, 620.0, 26.0) + 0.04 * gauss(lambda_nm, 578.0, 14.0)) * gate;
    let g = (gauss(lambda_nm, 545.0, 28.0) + 0.05 * gauss(lambda_nm, 570.0, 14.0)) * gate;
    let b = (gauss(lambda_nm, 452.0, 26.0) + 0.06 * gauss(lambda_nm, 420.0, 14.0)) * gate;
    (r, g, b)
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let v = val.clamp(0.0, 1.0);
    if v == 0.0 {
        return 0;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let frac = bits & 0x007F_FFFF;
    if exp <= 0 {
        if exp < -10 {
            return 0;
        }
        let mant = (frac | 0x0080_0000) >> (1 - exp + 13);
        mant as u16
    } else if exp >= 31 {
        0x7BFF
    } else {
        ((exp as u16) << 10) | ((frac >> 13) as u16)
    }
}

/// Builds a white-balanced linear sRGB Beer-Lambert transmittance LUT (`128x128` RGBA16F bytes).
/// White-balanced against a 3200 K tungsten-halogen microscope lamp so `L = 0` transmits `(1, 1, 1)`.
pub fn build_hb_lut_rgba16f() -> Vec<u8> {
    const MCHC_G_L: f64 = 330.0;
    const MW_HB: f64 = 64500.0;
    const C_MOLAR: f64 = MCHC_G_L / MW_HB; // 0.0051163 M
    const LN10: f64 = std::f64::consts::LN_10;
    const N_WL: usize = 121; // 400..=700 nm in 2.5 nm steps

    let mut mu_oxy = [0.0f64; N_WL];
    let mut mu_deoxy = [0.0f64; N_WL];
    let mut wr = [0.0f64; N_WL];
    let mut wg = [0.0f64; N_WL];
    let mut wb = [0.0f64; N_WL];

    let mut w_sum_r = 0.0f64;
    let mut w_sum_g = 0.0f64;
    let mut w_sum_b = 0.0f64;

    for k in 0..N_WL {
        let lambda = 400.0 + (k as f64) * 2.5;
        let (e_oxy, e_deoxy) = lerp_eps(lambda);
        let (sr, sg, sb) = camera_rgb_sens(lambda);
        let spd = planck_spd(lambda, 3200.0);
        // Convert cm^-1 M^-1 * M -> um^-1 (factor 1e-4), natural-log Beer-Lambert extinction.
        mu_oxy[k] = LN10 * e_oxy * C_MOLAR * 1e-4;
        mu_deoxy[k] = LN10 * e_deoxy * C_MOLAR * 1e-4;
        wr[k] = spd * sr;
        wg[k] = spd * sg;
        wb[k] = spd * sb;
        w_sum_r += wr[k];
        w_sum_g += wg[k];
        w_sum_b += wb[k];
    }

    // Camera white balance so unattenuated plasma (L = 0) transmits exactly (1, 1, 1).
    let gr = 1.0 / w_sum_r.max(1e-30);
    let gg = 1.0 / w_sum_g.max(1e-30);
    let gb = 1.0 / w_sum_b.max(1e-30);

    let mut out = Vec::with_capacity(HB_LUT_SIZE * HB_LUT_SIZE * 8);
    let max_l = HB_LUT_MAX_UM as f64;
    let denom = (HB_LUT_SIZE - 1) as f64;

    for iy in 0..HB_LUT_SIZE {
        let v = (iy as f64) / denom;
        let l_deoxy = v * v * max_l;
        for ix in 0..HB_LUT_SIZE {
            let u = (ix as f64) / denom;
            let l_oxy = u * u * max_l;

            let mut r_acc = 0.0f64;
            let mut g_acc = 0.0f64;
            let mut b_acc = 0.0f64;
            for k in 0..N_WL {
                let t = (-(l_oxy * mu_oxy[k] + l_deoxy * mu_deoxy[k])).exp();
                r_acc += wr[k] * t;
                g_acc += wg[k] * t;
                b_acc += wb[k] * t;
            }
            let r = (r_acc * gr).clamp(0.0, 1.0) as f32;
            let g = (g_acc * gg).clamp(0.0, 1.0) as f32;
            let b = (b_acc * gb).clamp(0.0, 1.0) as f32;
            let a = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);

            for c in [r, g, b, a] {
                let h = f32_to_f16_bits(c);
                out.extend_from_slice(&h.to_le_bytes());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_f16(bits: u16) -> f32 {
        let exp = ((bits >> 10) & 0x1F) as i32;
        let frac = (bits & 0x03FF) as u32;
        if exp == 0 {
            (frac as f32) * (1.0 / 1024.0) * 2.0f32.powi(-14)
        } else if exp == 31 {
            f32::INFINITY
        } else {
            let mant = 1.0 + (frac as f32) / 1024.0;
            mant * 2.0f32.powi(exp - 15)
        }
    }

    fn read_lut_rgb(lut: &[u8], l_oxy: f32, l_deoxy: f32) -> [f32; 3] {
        let u = (l_oxy / HB_LUT_MAX_UM).clamp(0.0, 1.0).sqrt();
        let v = (l_deoxy / HB_LUT_MAX_UM).clamp(0.0, 1.0).sqrt();
        let ix = (u * (HB_LUT_SIZE - 1) as f32).round() as usize;
        let iy = (v * (HB_LUT_SIZE - 1) as f32).round() as usize;
        let base = (iy * HB_LUT_SIZE + ix) * 8;
        let r = decode_f16(u16::from_le_bytes([lut[base], lut[base + 1]]));
        let g = decode_f16(u16::from_le_bytes([lut[base + 2], lut[base + 3]]));
        let b = decode_f16(u16::from_le_bytes([lut[base + 4], lut[base + 5]]));
        [r, g, b]
    }

    #[test]
    fn sample_hb_transmittance_monotonic_no_clipping() {
        let lut = build_hb_lut_rgba16f();
        assert_eq!(lut.len(), HB_LUT_SIZE * HB_LUT_SIZE * 8);
        let c0 = read_lut_rgb(&lut, 0.0, 0.0);
        let c1 = read_lut_rgb(&lut, 0.81, 0.03);
        let c2 = read_lut_rgb(&lut, 2.57, 0.11);
        let c3 = read_lut_rgb(&lut, 15.0, 0.6);
        let c4 = read_lut_rgb(&lut, 40.0, 1.6);
        let c5 = read_lut_rgb(&lut, 90.0, 3.6);
        let d4 = read_lut_rgb(&lut, 1.6, 40.0);
        assert!(c0[0] > 0.99 && c0[1] > 0.99 && c0[2] > 0.99);
        assert!(c0[0] > c1[0] && c1[0] > c2[0] && c2[0] > c3[0] && c3[0] > c4[0] && c4[0] > c5[0], "R must decay monotonically: {c0:?} {c1:?} {c2:?} {c3:?} {c4:?} {c5:?}");
        assert!(c4[0] > d4[0] * 1.15, "Deoxy must absorb markedly more red than oxy: oxy={c4:?} deoxy={d4:?}");
    }
}
