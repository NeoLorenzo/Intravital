// Spectral Beer-Lambert hemoglobin transmittance LUT builder.
// Source data: Scott Prahl's OMLC compilation (MW = 64,500 g/mol, MCHC = 330 g/L -> c = 5.1163 mM)
// and standard CIE 1931 2-degree color matching functions (400-700 nm, 20 nm grid + Q-band peaks).
// Output: 128x128 Rgba16Float linear sRGB transmittance lookup indexed by:
//   u = sqrt(L_oxy_um / HB_LUT_MAX_UM)
//   v = sqrt(L_deoxy_um / HB_LUT_MAX_UM)

pub const HB_LUT_SIZE: usize = 128;
pub const HB_LUT_MAX_UM: f32 = 64.0;

// [lambda_nm, eps_HbO2 (M^-1 cm^-1), eps_Hb (M^-1 cm^-1), cie_x, cie_y, cie_z]
const HB_CIE_SAMPLES: &[[f64; 6]] = &[
    [400.0, 266232.0, 223296.0, 0.0143, 0.0004, 0.0679],
    [414.0, 524280.0, 342596.0, 0.0984, 0.0029, 0.4723], // HbO2 Soret peak (Prahl OMLC)
    [420.0, 480360.0, 407560.0, 0.1344, 0.0040, 0.6456],
    [430.0, 246072.0, 528600.0, 0.2414, 0.0135, 1.1964], // Hb Soret peak (Prahl OMLC)
    [440.0, 102580.0, 413280.0, 0.3483, 0.0230, 1.7471],
    [460.0, 44480.0, 23388.8, 0.2908, 0.0600, 1.6692],
    [480.0, 26629.2, 14550.0, 0.0956, 0.1390, 0.8130],
    [500.0, 20932.8, 20862.0, 0.0049, 0.3230, 0.2720],
    [520.0, 24202.4, 31589.6, 0.0633, 0.7100, 0.0782],
    [540.0, 53236.0, 46592.0, 0.2904, 0.9540, 0.0203],
    [550.0, 43016.0, 53412.0, 0.4334, 0.9950, 0.0087],
    [560.0, 32613.2, 53788.0, 0.5945, 0.9950, 0.0039],
    [576.0, 55540.0, 40092.0, 0.8690, 0.9030, 0.0020],
    [580.0, 50104.0, 37020.0, 0.9163, 0.8700, 0.0017],
    [600.0, 3200.0, 14677.2, 1.0622, 0.6310, 0.0008],
    [620.0, 942.0, 6509.6, 0.8544, 0.3810, 0.0002],
    [640.0, 442.0, 4345.2, 0.4479, 0.1750, 0.0000],
    [660.0, 320.0, 3200.0, 0.1649, 0.0610, 0.0000],
    [680.0, 277.6, 2407.92, 0.0468, 0.0170, 0.0000],
    [700.0, 290.0, 1794.0, 0.0114, 0.0041, 0.0000],
];

// Planck blackbody relative spectral power distribution for a 3200 K tungsten-halogen Kohler lamp.
fn planck_spd(lambda_nm: f64, temp_k: f64) -> f64 {
    let l = lambda_nm * 1e-9;
    let c2 = 1.4387769e-2; // h*c / k_B (m*K)
    let denom = (c2 / (l * temp_k)).exp() - 1.0;
    let l5 = l * l * l * l * l;
    1.0 / (l5 * denom)
}

fn lerp_sample(lambda: f64) -> (f64, f64, f64, f64, f64) {
    let mut i = 0usize;
    while i + 2 < HB_CIE_SAMPLES.len() && HB_CIE_SAMPLES[i + 1][0] < lambda {
        i += 1;
    }
    let a = HB_CIE_SAMPLES[i];
    let b = HB_CIE_SAMPLES[i + 1];
    let t = ((lambda - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
    // Log-linear interpolation preserves steep Soret & Q-band transitions accurately.
    let e_oxy = (a[1].ln() * (1.0 - t) + b[1].ln() * t).exp();
    let e_deoxy = (a[2].ln() * (1.0 - t) + b[2].ln() * t).exp();
    let x = a[3] + (b[3] - a[3]) * t;
    let y = a[4] + (b[4] - a[4]) * t;
    let z = a[5] + (b[5] - a[5]) * t;
    (e_oxy, e_deoxy, x, y, z)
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
    const N_WL: usize = 61; // 400..=700 nm in 5 nm steps

    let mut mu_oxy = [0.0f64; N_WL];
    let mut mu_deoxy = [0.0f64; N_WL];
    let mut wx = [0.0f64; N_WL];
    let mut wy = [0.0f64; N_WL];
    let mut wz = [0.0f64; N_WL];

    let mut w_sum_x = 0.0f64;
    let mut w_sum_y = 0.0f64;
    let mut w_sum_z = 0.0f64;

    for k in 0..N_WL {
        let lambda = 400.0 + (k as f64) * 5.0;
        let (e_oxy, e_deoxy, cx, cy, cz) = lerp_sample(lambda);
        let spd = planck_spd(lambda, 3200.0);
        // Convert cm^-1 M^-1 * M -> um^-1 (factor 1e-4), natural-log Beer-Lambert extinction.
        mu_oxy[k] = LN10 * e_oxy * C_MOLAR * 1e-4;
        mu_deoxy[k] = LN10 * e_deoxy * C_MOLAR * 1e-4;
        wx[k] = spd * cx;
        wy[k] = spd * cy;
        wz[k] = spd * cz;
        w_sum_x += wx[k];
        w_sum_y += wy[k];
        w_sum_z += wz[k];
    }

    // Normalize camera white-balance gains so unattenuated plasma maps to D65-white (XYZ_0 -> (1, 1, 1)).
    // D65 reference white: X = 0.95047, Y = 1.00000, Z = 1.08883.
    let gx = 0.95047 / w_sum_x.max(1e-30);
    let gy = 1.00000 / w_sum_y.max(1e-30);
    let gz = 1.08883 / w_sum_z.max(1e-30);

    let mut out = Vec::with_capacity(HB_LUT_SIZE * HB_LUT_SIZE * 8);
    let max_l = HB_LUT_MAX_UM as f64;
    let denom = (HB_LUT_SIZE - 1) as f64;

    for iy in 0..HB_LUT_SIZE {
        let v = (iy as f64) / denom;
        let l_deoxy = v * v * max_l;
        for ix in 0..HB_LUT_SIZE {
            let u = (ix as f64) / denom;
            let l_oxy = u * u * max_l;

            let mut x_acc = 0.0f64;
            let mut y_acc = 0.0f64;
            let mut z_acc = 0.0f64;
            for k in 0..N_WL {
                let t = (-(l_oxy * mu_oxy[k] + l_deoxy * mu_deoxy[k])).exp();
                x_acc += wx[k] * t;
                y_acc += wy[k] * t;
                z_acc += wz[k] * t;
            }
            let x = x_acc * gx;
            let y = y_acc * gy;
            let z = z_acc * gz;

            // CIE XYZ (D65) -> linear sRGB
            let r = (3.2406 * x - 1.5372 * y - 0.4986 * z).clamp(0.0, 1.0) as f32;
            let g = (-0.9689 * x + 1.8758 * y + 0.0415 * z).clamp(0.0, 1.0) as f32;
            let b = (0.0557 * x - 0.2040 * y + 1.0570 * z).clamp(0.0, 1.0) as f32;
            let a = (y.clamp(0.0, 1.0)) as f32;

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

    #[test]
    fn sample_hb_transmittance_sanity() {
        let lut = build_hb_lut_rgba16f();
        assert_eq!(lut.len(), HB_LUT_SIZE * HB_LUT_SIZE * 8);
    }
}
