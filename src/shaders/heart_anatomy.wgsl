// Museum-Grade True-Scale 120 mm 2D Anatomical Cross-Sectional Human Heart & Wiggers Cardiac Cycle!
// - Iconic ~25 deg tilted human heart silhouette (Base -> LV Apex, ZERO pretzel loops!)
// - Real anatomical asymmetry: 11 mm thick LV free wall, 9.5 mm solid IV septum, 4.5 mm thin RV wall, 3 mm atria!
// - Complete Great Vessels in true 3D depth order:
//   * FRONT: Ascending Aorta + C-infinity Aortic Arch + 3 Superior Branches (Brachiocephalic, L Carotid, L Subclavian),
//            SVC entering RA, Left Superior & Inferior Pulmonary Veins entering LA
//   * BACK:  Pulmonary Trunk passing BEHIND Ascending Aorta -> Left & Right Pulmonary Arteries,
//            Descending Thoracic Aorta passing BEHIND LA/LV, Lower IVC entering RA, Right Pulmonary Veins
// - Real trabeculae carneae inner muscular ripples, conical papillary muscles, fan-like chordae tendineae,
//   and gracefully tapered fibrous valve cusps (Tricuspid, Pulmonary, Mitral, Aortic)!

struct WiggersState {
    atrial_kick: f32,
    vent_squeeze: f32,
    av_open: f32,
    sl_open: f32,
    v_eject: f32,
    v_fill: f32,
    lv_pressure: f32,
    ao_pressure: f32,
}

fn eval_wiggers(phase_in: f32) -> WiggersState {
    let p = fract(phase_in);
    var w: WiggersState;

    w.atrial_kick = select(0.0, sin((p / 0.13) * PI), p < 0.13);

    if (p < 0.13) {
        w.vent_squeeze = 0.0;
    } else if (p < 0.19) {
        let t = (p - 0.13) / 0.06;
        w.vent_squeeze = 0.08 * t * t;
    } else if (p < 0.48) {
        let t = (p - 0.19) / 0.29;
        w.vent_squeeze = 0.08 + 0.92 * sin(t * (PI * 0.5));
    } else if (p < 0.56) {
        let t = (p - 0.48) / 0.08;
        w.vent_squeeze = 1.0 - 0.06 * t;
    } else if (p < 0.74) {
        let t = (p - 0.56) / 0.18;
        w.vent_squeeze = 0.94 * (1.0 - 0.84 * sin(t * (PI * 0.5)));
    } else {
        let t = (p - 0.74) / 0.26;
        w.vent_squeeze = 0.15 * (1.0 - t);
    }

    if (p < 0.12) {
        w.av_open = 0.94;
    } else if (p < 0.15) {
        w.av_open = 0.94 * (1.0 - smoothstep(0.12, 0.15, p));
    } else if (p < 0.56) {
        w.av_open = 0.0;
    } else if (p < 0.60) {
        w.av_open = smoothstep(0.56, 0.60, p);
    } else {
        w.av_open = mix(1.0, 0.80, smoothstep(0.70, 0.95, p));
    }

    if (p < 0.18 || p > 0.50) {
        w.sl_open = 0.0;
    } else if (p < 0.22) {
        w.sl_open = smoothstep(0.18, 0.22, p);
    } else if (p > 0.45) {
        w.sl_open = 1.0 - smoothstep(0.45, 0.50, p);
    } else {
        w.sl_open = 1.0;
    }

    if (p >= 0.19 && p <= 0.48) {
        let t = (p - 0.19) / 0.29;
        w.v_eject = 1050.0 * sin(pow(t, 0.68) * PI);
    } else {
        w.v_eject = 0.0;
    }

    let e_wave = select(0.0, sin(((p - 0.57) / 0.18) * PI) * 580.0, p >= 0.57 && p <= 0.75);
    let a_wave = w.atrial_kick * 380.0;
    let diastasis = select(0.0, 95.0, p > 0.75);
    w.v_fill = e_wave + a_wave + diastasis;

    if (p >= 0.13 && p < 0.56) {
        let t = (p - 0.13) / 0.43;
        w.lv_pressure = 8.0 + 114.0 * sin(pow(t, 0.78) * PI);
    } else {
        w.lv_pressure = 5.0 + 5.0 * w.atrial_kick + 3.0 * smoothstep(0.56, 1.0, p);
    }
    if (p >= 0.19 && p < 0.49) {
        w.ao_pressure = max(80.0, w.lv_pressure - 2.0);
    } else {
        let dt_d = fract(p - 0.49);
        let notch = exp(-pow((dt_d - 0.03) / 0.02, 2.0)) * 5.0;
        w.ao_pressure = 102.0 * exp(-dt_d * 0.48) + notch;
    }
    return w;
}

// Exact C-infinity smooth circular arc tube + parabolic Poiseuille velocity field!
fn acc_circ_arc(
    p: vec2<f32>,
    center: vec2<f32>,
    R: f32,
    r_tube: f32,
    a0: f32,
    a1: f32,
    speed: f32,
    k_smin: f32,
    sdf: ptr<function, f32>,
    f_acc: ptr<function, vec2<f32>>,
    w_acc: ptr<function, f32>,
) {
    let q = p - center;
    let ang = atan2(q.y, q.x);
    let cw = a1 >= a0;
    let a_min = min(a0, a1);
    let a_max = max(a0, a1);

    let a_mid = 0.5 * (a_min + a_max);
    var a_u = ang;
    if (a_u - a_mid > PI) { a_u -= TAU; }
    else if (a_u - a_mid < -PI) { a_u += TAU; }

    let a_cl = clamp(a_u, a_min, a_max);
    let closest = center + vec2<f32>(cos(a_cl), sin(a_cl)) * R;
    let d_cent = length(p - closest);
    let d = d_cent - r_tube;
    *sdf = smin(*sdf, d, k_smin);

    let tang = select(vec2<f32>(sin(a_cl), -cos(a_cl)), vec2<f32>(-sin(a_cl), cos(a_cl)), cw);
    let rf = clamp(d_cent / max(r_tube, 1.0), 0.0, 1.0);
    let prof = max(0.32, 1.0 - rf * rf * 0.65);
    let w = exp(-max(0.0, d + 0.5) * 0.65);
    *f_acc += tang * (speed * prof) * w;
    *w_acc += w;
}

fn acc_tube(
    p: vec2<f32>,
    a: vec2<f32>,
    b: vec2<f32>,
    r0: f32,
    r1: f32,
    speed: f32,
    k_smin: f32,
    sdf: ptr<function, f32>,
    f_acc: ptr<function, vec2<f32>>,
    w_acc: ptr<function, f32>,
) {
    let pa = p - a;
    let ba = b - a;
    let l2 = max(dot(ba, ba), 1e-4);
    let h = clamp(dot(pa, ba) / l2, 0.0, 1.0);
    let r = mix(r0, r1, h);
    let d_cent = length(pa - ba * h);
    let d = d_cent - r;
    *sdf = smin(*sdf, d, k_smin);

    let dir = ba * inverseSqrt(l2);
    let rf = clamp(d_cent / max(r, 1.0), 0.0, 1.0);
    let prof = max(0.32, 1.0 - rf * rf * 0.65);
    let w = exp(-max(0.0, d + 0.5) * 0.65);
    *f_acc += dir * (speed * prof) * w;
    *w_acc += w;
}

// Tapered, gracefully curved anatomical valve leaflet!
fn sd_valve_cusp(p: vec2<f32>, root: vec2<f32>, tip: vec2<f32>, bend: vec2<f32>, r_root: f32, r_tip: f32) -> f32 {
    let mid = 0.5 * (root + tip) + bend;
    let d0 = sd_taper_cap(p, root, mid, r_root, mix(r_root, r_tip, 0.52));
    let d1 = sd_taper_cap(p, mid, tip, mix(r_root, r_tip, 0.52), r_tip);
    return smin(d0, d1, 0.85);
}

struct HeartField {
    sdf_right: f32,       // Front Right Heart (SVC, RA, RV, Conus)
    sdf_left: f32,        // Front Left Heart & Aortic Arch (Pulm Veins R, LA, LV, Ascending Aorta, Arch, 3 Branches)
    sdf_back_pulm: f32,   // Back Layer 1: Pulmonary Trunk (behind Aorta!) + L/R Pulmonary Arteries + Left Pulm Veins
    sdf_back_sys: f32,    // Back Layer 2: Descending Thoracic Aorta (behind LA/LV!) + Lower IVC (behind RV!)
    sdf_myocard: f32,     // Anatomical striated myocardium (11 mm LV, 9.5 mm solid septum, 4.5 mm RV + papillary muscles!)
    sdf_valves: f32,      // Curved fibrous valve leaflets
    sdf_chordae: f32,     // Delicate fan-like chordae tendineae
    flow_right: vec2<f32>,
    flow_left: vec2<f32>,
    flow_back: vec2<f32>,
    valve_block_r: f32,
    valve_block_l: f32,
    valve_block_b: f32,
    is_artery_mask: f32,  // 1.0 on muscular high-pressure arterial walls (Aorta/Pulm), 0.0 on thinner venous walls
}

fn eval_heart_anatomy(p: vec2<f32>, heart_phase: f32) -> HeartField {
    let w = eval_wiggers(heart_phase);
    let sq = w.vent_squeeze;
    let ak = w.atrial_kick;
    // Real anatomical apex moves slightly upward-left during systolic longitudinal shortening (~6 mm!)
    let apex_sh = vec2<f32>(-3.2, -5.2) * sq;

    // =========================================================================
    // 1. ICONIC ~25 deg TILTED 120 mm HUMAN HEART OUTER MYOCARDIAL SILHOUETTE!
    //    Asymmetric anatomical walls: 11 mm LV free wall, 9.5 mm septum, 4.5 mm RV wall, 3 mm atria!
    // =========================================================================
    // Muscular LV free wall + rounded apex pointing down-right toward (166, 162)!
    let d_lv_outer = sd_taper_cap(p, vec2<f32>(161.0, 99.0), vec2<f32>(164.0, 158.0) + apex_sh, 27.5 - sq * 3.0, 16.5 - sq * 1.6);
    // Thinner RV free wall curving smoothly from right-side base down to inferior border!
    let d_rv_outer = sd_taper_cap(p, vec2<f32>(112.0, 108.0), vec2<f32>(137.0, 154.0) + apex_sh * 0.85, 22.0 - sq * 2.4, 14.0 - sq * 1.4);
    // Solid central myocardial mass bridging RV & LV seamlessly (no pinched waist at apex!)
    let d_mid_outer = sd_taper_cap(p, vec2<f32>(138.0, 98.0), vec2<f32>(153.0, 159.0) + apex_sh * 0.92, 26.5 - sq * 2.2, 16.5 - sq * 1.4);
    // Thin-walled Right & Left Atria crowning the upper base
    let d_ra_m = sd_ellipse(p, vec2<f32>(99.0, 91.0), vec2<f32>(17.5 - ak * 1.8, 19.0 - ak * 1.8), 0.14);
    let d_la_m = sd_ellipse(p, vec2<f32>(168.0, 86.0), vec2<f32>(19.0 - ak * 1.8, 16.0 - ak * 1.5), -0.14);

    var d_myo_outer = smin(d_lv_outer, d_mid_outer, 12.0);
    d_myo_outer = smin(d_myo_outer, d_rv_outer, 11.5);
    d_myo_outer = smin(d_myo_outer, d_ra_m, 9.0);
    d_myo_outer = smin(d_myo_outer, d_la_m, 9.0);

    // Real physiological flow velocities (mm/s) across the Wiggers cycle!
    let v_ao_root  = 160.0 + w.v_eject * 0.95;
    let v_ao_arch  = 210.0 + w.v_eject * 0.65;
    let v_ao_desc  = 200.0 + w.v_eject * 0.48;
    let v_ven_ret  = 185.0 + w.v_fill * 0.30;
    let v_fill_r   = 45.0  + w.v_fill * 0.95;
    let v_vent_out = 145.0 + w.v_eject * 0.95;
    let v_pulm_e   = 155.0 + w.v_eject * 0.85;
    let v_pulm_br  = 190.0 + w.v_eject * 0.45;

    // Subtle organic trabeculae carneae ripples strictly inside the inner ventricular cavities (ZERO outer epicardial bumps!)
    let trab_mask = smoothstep(108.0, 122.0, p.y) * smoothstep(162.0, 148.0, p.y);
    let trab_wave = (sin(p.x * 1.15 + p.y * 0.85) * 0.55 + sin(p.y * 1.65 - p.x * 0.65) * 0.45) * 0.40 * trab_mask;

    // =========================================================================
    // 2. RIGHT HEART CIRCUIT (Viewer's LEFT: SVC + IVC -> RA -> Tricuspid -> RV -> Pulmonary Valve)
    // =========================================================================
    var d_right = 1e6;
    var fr_acc = vec2<f32>(0.0);
    var wr_acc = 1e-5;

    // Superior Vena Cava (clean straight vertical venous trunk entering top of RA!)
    acc_tube(p, vec2<f32>(93.0, 14.0), vec2<f32>(97.0, 78.0), 8.6, 9.0, v_ven_ret, 4.5, &d_right, &fr_acc, &wr_acc);
    // Right Atrium (rounded upper-left chamber)
    acc_tube(p, vec2<f32>(99.0, 81.0), vec2<f32>(102.0, 102.0), 14.2 - ak * 2.0, 14.5 - ak * 2.0, 130.0 + w.v_fill * 0.55, 5.0, &d_right, &fr_acc, &wr_acc);
    // Tricuspid inflow sweeping into RV cavity
    acc_tube(p, vec2<f32>(102.0, 102.0), vec2<f32>(114.0, 129.0), 11.5, 13.0, v_fill_r, 5.0, &d_right, &fr_acc, &wr_acc);
    // Crescent-triangular RV cavity tilted down-right toward apex (135, 148), sweeping UP into Conus Arteriosus!
    let rv_apex = vec2<f32>(135.0, 149.0) + apex_sh * 0.85;
    acc_tube(p, rv_apex, vec2<f32>(118.0, 131.0) + apex_sh * 0.4, 8.0 - sq * 2.0, 13.5 - sq * 3.5, v_vent_out * 0.88, 5.5, &d_right, &fr_acc, &wr_acc);
    acc_tube(p, vec2<f32>(118.0, 131.0) + apex_sh * 0.4, vec2<f32>(126.0, 80.0), 11.2 - sq * 2.6, 9.2, v_vent_out, 5.5, &d_right, &fr_acc, &wr_acc);

    // Lower IVC enters from bottom-left BEHIND lower RV margin -> seamlessly joins RA at (98, 104)!
    var d_ivc_back = 1e6;
    acc_tube(p, vec2<f32>(95.0, 182.0), vec2<f32>(98.0, 102.0), 8.8, 9.0, v_ven_ret, 4.0, &d_ivc_back, &fr_acc, &wr_acc);

    // Add subtle trabeculae ripples inside RV chamber (kept well away from outer epicardium!)
    let rv_cham_zone = smoothstep(108.0, 122.0, p.y) * smoothstep(144.0, 134.0, p.x) * smoothstep(-4.5, -1.5, d_myo_outer);
    d_right += trab_wave * 0.55 * rv_cham_zone;

    // =========================================================================
    // 3. LEFT HEART & AORTA (Viewer's RIGHT: Pulm Veins -> LA -> Mitral -> LV -> Aortic Valve -> Arch + 3 Branches!)
    // =========================================================================
    var d_left = 1e6;
    var fl_acc = vec2<f32>(0.0);
    var wl_acc = 1e-5;

    // Left Superior & Inferior Pulmonary Veins entering right side of Left Atrium!
    acc_tube(p, vec2<f32>(204.0, 77.0), vec2<f32>(176.0, 84.0), 4.6, 5.0, v_ven_ret * 1.05, 3.5, &d_left, &fl_acc, &wl_acc);
    acc_tube(p, vec2<f32>(202.0, 93.0), vec2<f32>(176.0, 91.0), 4.6, 5.0, v_ven_ret * 1.05, 3.5, &d_left, &fl_acc, &wl_acc);

    // Left Atrium (smooth rounded upper-right chamber)
    acc_tube(p, vec2<f32>(173.0, 85.0), vec2<f32>(165.0, 98.0), 13.5 - ak * 1.8, 13.8 - ak * 1.8, 135.0 + w.v_fill * 0.55, 5.0, &d_left, &fl_acc, &wl_acc);
    // Mitral inflow into LV cavity
    acc_tube(p, vec2<f32>(165.0, 98.0), vec2<f32>(164.0, 128.0), 11.8, 13.0, v_fill_r, 5.0, &d_left, &fl_acc, &wl_acc);
    // Spacious muscular LV cavity tilted to LV apex (164, 152), sweeping continuously UP through LVOT -> Aortic Valve!
    let lv_apex = vec2<f32>(163.0, 151.0) + apex_sh;
    acc_tube(p, lv_apex, vec2<f32>(157.0, 129.0) + apex_sh * 0.45, 7.8 - sq * 2.0, 13.4 - sq * 3.8, v_vent_out * 0.90, 5.5, &d_left, &fl_acc, &wl_acc);
    acc_tube(p, vec2<f32>(157.0, 129.0) + apex_sh * 0.45, vec2<f32>(144.0, 92.0), 11.2 - sq * 2.6, 10.2, v_vent_out * 1.05, 5.5, &d_left, &fl_acc, &wl_acc);

    // Ascending Aorta with physiological Sinuses of Valsalva bulge at the aortic root!
    acc_tube(p, vec2<f32>(144.0, 92.0), vec2<f32>(142.0, 56.0), 11.8, 10.6, v_ao_root, 3.8, &d_left, &fl_acc, &wl_acc);

    // Iconic C-infinity Aortic Arch: center=(165, 56), R=23 mm, from -PI (142,56) -> 0 (188,56)!
    acc_circ_arc(p, vec2<f32>(165.0, 56.0), 23.0, 10.4, -PI, 0.0, v_ao_arch, 4.0, &d_left, &fl_acc, &wl_acc);

    // 3 Iconic Superior Aortic Arch Branches (Brachiocephalic, Left Common Carotid, Left Subclavian!)
    acc_tube(p, vec2<f32>(151.0, 38.0), vec2<f32>(143.0, 13.0), 5.0, 4.5, v_ao_arch * 0.85, 3.2, &d_left, &fl_acc, &wl_acc);
    acc_tube(p, vec2<f32>(165.0, 33.0), vec2<f32>(165.0, 11.0), 3.9, 3.6, v_ao_arch * 0.85, 3.0, &d_left, &fl_acc, &wl_acc);
    acc_tube(p, vec2<f32>(178.0, 38.0), vec2<f32>(186.0, 13.0), 4.3, 3.9, v_ao_arch * 0.85, 3.2, &d_left, &fl_acc, &wl_acc);

    // Descending Thoracic Aorta: slips cleanly BEHIND Left Atrium & LV wall down to (185, 184)!
    var d_desc_ao = 1e6;
    acc_tube(p, vec2<f32>(188.0, 56.0), vec2<f32>(185.0, 184.0), 10.4, 9.2, v_ao_desc, 4.0, &d_desc_ao, &fl_acc, &wl_acc);

    // Add subtle trabeculae carneae strictly inside LV chamber wall
    let lv_cham_zone = smoothstep(108.0, 122.0, p.y) * smoothstep(142.0, 152.0, p.x) * smoothstep(-4.5, -1.5, d_myo_outer);
    d_left += trab_wave * lv_cham_zone;

    // =========================================================================
    // 4. BACK LAYER: PULMONARY TRUNK (passes BEHIND Ascending Aorta!) -> L/R PULMONARY ARTERIES!
    // =========================================================================
    var d_back_pulm = 1e6;
    var fb_acc = vec2<f32>(0.0);
    var wb_acc = 1e-5;

    // Pulmonary Trunk rising from Pulmonary Valve (126,80) behind the Aortic Root to bifurcation (136,56)!
    acc_tube(p, vec2<f32>(126.0, 80.0), vec2<f32>(136.0, 56.0), 9.2, 9.0, v_pulm_e, 4.0, &d_back_pulm, &fb_acc, &wb_acc);
    // Left Pulmonary Artery sweeping right underneath the Aortic Arch -> (206, 57)!
    acc_tube(p, vec2<f32>(136.0, 56.0), vec2<f32>(206.0, 57.0), 8.4, 7.6, v_pulm_br, 4.2, &d_back_pulm, &fb_acc, &wb_acc);
    // Right Pulmonary Artery sweeping left behind the Ascending Aorta & SVC -> (72, 57)!
    acc_tube(p, vec2<f32>(136.0, 56.0), vec2<f32>(72.0, 57.0), 7.8, 7.0, v_pulm_br * 0.92, 4.2, &d_back_pulm, &fb_acc, &wb_acc);

    // Right Superior & Inferior Pulmonary Veins peeking behind the Right Atrium on the left (visual completeness!)
    var d_rpv_dummy = 1e6;
    var f_dummy = vec2<f32>(0.0);
    var w_dummy = 1e-5;
    acc_tube(p, vec2<f32>(72.0, 78.0), vec2<f32>(96.0, 84.0), 4.4, 4.6, 100.0, 3.0, &d_rpv_dummy, &f_dummy, &w_dummy);
    acc_tube(p, vec2<f32>(74.0, 92.0), vec2<f32>(96.0, 92.0), 4.4, 4.6, 100.0, 3.0, &d_rpv_dummy, &f_dummy, &w_dummy);
    d_back_pulm = min(d_back_pulm, d_rpv_dummy);

    let d_back_sys = min(d_desc_ao, d_ivc_back);

    // =========================================================================
    // 5. PAPILLARY MUSCLES, GRACEFUL TAPERED VALVE CUSPS & FAN-LIKE CHORDAE TENDINEAE!
    // =========================================================================
    // Fleshy conical papillary muscles seamlessly protruding from the inner ventricular walls!
    let pap_rv1 = sd_taper_cap(p, vec2<f32>(106.0, 140.0) + apex_sh * 0.4, vec2<f32>(112.0, 132.0) + apex_sh * 0.4, 3.4, 1.4);
    let pap_rv2 = sd_taper_cap(p, vec2<f32>(126.0, 143.0) + apex_sh * 0.4, vec2<f32>(122.0, 135.0) + apex_sh * 0.4, 3.2, 1.4);
    let pap_lv1 = sd_taper_cap(p, vec2<f32>(175.0, 139.0) + apex_sh * 0.6, vec2<f32>(169.0, 132.0) + apex_sh * 0.6, 3.8, 1.6);
    let pap_lv2 = sd_taper_cap(p, vec2<f32>(151.0, 141.0) + apex_sh * 0.6, vec2<f32>(156.0, 134.0) + apex_sh * 0.6, 3.6, 1.5);
    let d_paps = min(min(pap_rv1, pap_rv2), min(pap_lv1, pap_lv2));

    let av_o = w.av_open;
    let sl_o = w.sl_open;

    // Tricuspid Valve cusps (anchored cleanly into RA/RV fibrous annulus at (90,106) & (117,107)!)
    let tr_r1 = vec2<f32>(90.0, 106.0);
    let tr_r2 = vec2<f32>(117.0, 107.0);
    let tr_t1 = mix(vec2<f32>(103.5, 109.0), vec2<f32>(98.5, 121.5), av_o);
    let tr_t2 = mix(vec2<f32>(103.5, 109.0), vec2<f32>(114.5, 121.0), av_o);
    let d_tr = min(
        sd_valve_cusp(p, tr_r1, tr_t1, vec2<f32>(-1.4, -2.0) * (1.0 - av_o), 1.35, 0.55),
        sd_valve_cusp(p, tr_r2, tr_t2, vec2<f32>(1.4, -2.0) * (1.0 - av_o), 1.35, 0.55)
    );
    // Fan-like chordae tendineae (multiple delicate tendinous cords per leaflet!)
    let rv_p1 = vec2<f32>(112.0, 132.0) + apex_sh * 0.4;
    let rv_p2 = vec2<f32>(122.0, 135.0) + apex_sh * 0.4;
    let d_ch_tr = min(
        min(sd_capsule(p, tr_t1, rv_p1, 0.28), sd_capsule(p, mix(tr_r1, tr_t1, 0.68), rv_p1, 0.24)),
        min(sd_capsule(p, tr_t2, rv_p2, 0.28), sd_capsule(p, mix(tr_r2, tr_t2, 0.68), rv_p2, 0.24))
    );

    // Mitral Valve cusps (anchored cleanly into LA/LV fibrous annulus at (152,104) & (177,104)!)
    let mi_r1 = vec2<f32>(152.0, 104.0);
    let mi_r2 = vec2<f32>(177.0, 104.0);
    let mi_t1 = mix(vec2<f32>(164.5, 106.5), vec2<f32>(157.5, 120.0), av_o);
    let mi_t2 = mix(vec2<f32>(164.5, 106.5), vec2<f32>(171.5, 120.0), av_o);
    let d_mi = min(
        sd_valve_cusp(p, mi_r1, mi_t1, vec2<f32>(-1.5, -2.2) * (1.0 - av_o), 1.45, 0.60),
        sd_valve_cusp(p, mi_r2, mi_t2, vec2<f32>(1.5, -2.2) * (1.0 - av_o), 1.45, 0.60)
    );
    let lv_p1 = vec2<f32>(156.0, 134.0) + apex_sh * 0.6;
    let lv_p2 = vec2<f32>(169.0, 132.0) + apex_sh * 0.6;
    let d_ch_mi = min(
        min(sd_capsule(p, mi_t1, lv_p1, 0.30), sd_capsule(p, mix(mi_r1, mi_t1, 0.68), lv_p1, 0.25)),
        min(sd_capsule(p, mi_t2, lv_p2, 0.30), sd_capsule(p, mix(mi_r2, mi_t2, 0.68), lv_p2, 0.25))
    );

    // Aortic Semilunar Valve cusps (pocketed inside Sinuses of Valsalva at (133,92) & (155,92)!)
    let ao_t1 = mix(vec2<f32>(144.0, 88.2), vec2<f32>(135.5, 79.0), sl_o);
    let ao_t2 = mix(vec2<f32>(144.0, 88.2), vec2<f32>(152.5, 79.0), sl_o);
    let d_ao = min(
        sd_valve_cusp(p, vec2<f32>(133.0, 92.0), ao_t1, vec2<f32>(-2.0, 2.2) * (1.0 - sl_o), 1.35, 0.55),
        sd_valve_cusp(p, vec2<f32>(155.0, 92.0), ao_t2, vec2<f32>(2.0, 2.2) * (1.0 - sl_o), 1.35, 0.55)
    );

    // Pulmonary Semilunar Valve cusps (at (117,82) & (135,80)!)
    let pu_t1 = mix(vec2<f32>(126.0, 77.5), vec2<f32>(119.0, 69.5), sl_o);
    let pu_t2 = mix(vec2<f32>(126.0, 77.5), vec2<f32>(133.5, 69.0), sl_o);
    let d_pu = min(
        sd_valve_cusp(p, vec2<f32>(117.0, 82.0), pu_t1, vec2<f32>(-1.8, 2.0) * (1.0 - sl_o), 1.30, 0.52),
        sd_valve_cusp(p, vec2<f32>(135.0, 80.0), pu_t2, vec2<f32>(1.8, 2.0) * (1.0 - sl_o), 1.30, 0.52)
    );

    let d_valves = min(min(d_tr, d_mi), min(d_ao, d_pu));
    let d_chordae = min(d_ch_tr, d_ch_mi);

    let vb_r = select(0.0, 1.0 - av_o * 4.0, av_o < 0.25 && d_tr < 1.5);
    var vb_l = select(0.0, 1.0 - av_o * 4.0, av_o < 0.25 && d_mi < 1.5);
    if (sl_o < 0.25 && d_ao < 1.5) { vb_l = max(vb_l, 1.0 - sl_o * 4.0); }
    let vb_b = select(0.0, 1.0 - sl_o * 4.0, sl_o < 0.25 && d_pu < 1.5);

    var flow_r = fr_acc / wr_acc;
    var flow_l = fl_acc / wl_acc;
    let flow_b = fb_acc / wb_acc;

    // Physiological swirling ventricular vortices during diastolic filling & early systolic redirection!
    let rel_lv = p - (vec2<f32>(161.0, 134.0) + apex_sh * 0.5);
    let dlv = length(rel_lv);
    if (dlv < 16.0 && dlv > 1.5) {
        let vort = smoothstep(16.0, 3.0, dlv) * (w.v_fill * 0.45 + w.v_eject * 0.22);
        flow_l += vec2<f32>(-rel_lv.y, rel_lv.x) / dlv * vort;
    }
    let rel_rv = p - (vec2<f32>(118.0, 133.0) + apex_sh * 0.4);
    let drv = length(rel_rv);
    if (drv < 16.0 && drv > 1.5) {
        let vort = smoothstep(16.0, 3.0, drv) * (w.v_fill * 0.45 + w.v_eject * 0.22);
        flow_r += vec2<f32>(rel_rv.y, -rel_rv.x) / drv * vort;
    }

    // HARD union of left & right chambers so the 9.5 mm interventricular septum NEVER melts!
    let d_chambers = min(d_right, d_left);
    let d_myo = min(max(d_myo_outer, -d_chambers), d_paps);

    let is_art = smoothstep(126.0, 140.0, p.x); // Aorta vs SVC

    var out: HeartField;
    out.sdf_right = d_right;
    out.sdf_left = d_left;
    out.sdf_back_pulm = d_back_pulm;
    out.sdf_back_sys = d_back_sys;
    out.sdf_myocard = d_myo;
    out.sdf_valves = d_valves;
    out.sdf_chordae = d_chordae;
    out.flow_right = flow_r;
    out.flow_left = flow_l;
    out.flow_back = flow_b;
    out.valve_block_r = vb_r;
    out.valve_block_l = vb_l;
    out.valve_block_b = vb_b;
    out.is_artery_mask = is_art;
    return out;
}

// Circuit SDF for blood parcel confinement (includes Descending Aorta in Left circuit & IVC in Right circuit!)
fn circuit_sdf(hf: HeartField, p: vec2<f32>, circuit: u32) -> f32 {
    if (circuit == 0u) {
        // Right Heart includes Lower IVC (x < 120) so blood enters smoothly from bottom IVC -> RA!
        let d_ivc = select(1e6, hf.sdf_back_sys, p.x < 125.0);
        return min(hf.sdf_right, d_ivc);
    } else if (circuit == 1u) {
        // Left Heart & Aorta includes Descending Thoracic Aorta (x > 165)!
        let d_desc = select(1e6, hf.sdf_back_sys, p.x > 162.0);
        return min(hf.sdf_left, d_desc);
    } else {
        return hf.sdf_back_pulm;
    }
}

fn eval_grad_circuit(p: vec2<f32>, phase: f32, circuit: u32) -> vec2<f32> {
    let e = 0.45;
    let hx0 = circuit_sdf(eval_heart_anatomy(p + vec2<f32>(e, 0.0), phase), p + vec2<f32>(e, 0.0), circuit);
    let hx1 = circuit_sdf(eval_heart_anatomy(p - vec2<f32>(e, 0.0), phase), p - vec2<f32>(e, 0.0), circuit);
    let hy0 = circuit_sdf(eval_heart_anatomy(p + vec2<f32>(0.0, e), phase), p + vec2<f32>(0.0, e), circuit);
    let hy1 = circuit_sdf(eval_heart_anatomy(p - vec2<f32>(0.0, e), phase), p - vec2<f32>(0.0, e), circuit);
    let g = vec2<f32>(hx0 - hx1, hy0 - hy1);
    let gl = length(g);
    return select(vec2<f32>(1.0, 0.0), g / gl, gl > 1e-4);
}
