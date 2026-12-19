// Sculpted 120 mm Anatomical 4-Chamber Human Heart & Full Closed-Loop Double Circulatory System (340 x 210 mm)
// - Built from smooth organic ovoid chambers & Bezier vascular curves (ZERO boxy pipes or cut-off ends!)
// - Real anatomical asymmetry: 10.5 mm thick LV free wall, 9 mm solid curved septum, 4.5 mm thin RV wall
// - Curved, flexible membranous valve leaflets driven by LIVE Navier-Stokes fluid pressures (ValveState)
// - Single true 3D overpass: Pulmonary Trunk passes BEHIND Ascending Aorta on Fluid Layer 1!

struct CardiacKinematics {
    atrial_squeeze: f32,
    vent_squeeze: f32,
    annulus_shift_y: f32, // physiological AV-plane descent toward apex during systole (~5 mm!)
    lv_target_p: f32,     // physiological ventricular myofiber wall tension drive (mmHg)
    rv_target_p: f32,
}

fn eval_cardiac_kinematics(phase_in: f32) -> CardiacKinematics {
    let p = fract(phase_in);
    var k: CardiacKinematics;

    // Atrial systole (P wave: 0.00 -> 0.14)
    k.atrial_squeeze = select(0.0, sin((p / 0.14) * PI), p < 0.14);

    // Ventricular contraction & relaxation (exact Wiggers timing!)
    if (p < 0.13) {
        k.vent_squeeze = 0.0;
    } else if (p < 0.18) {
        let t = (p - 0.13) / 0.05;
        k.vent_squeeze = 0.06 * t * t;
    } else if (p < 0.46) {
        let t = (p - 0.18) / 0.28;
        k.vent_squeeze = 0.06 + 0.94 * sin(t * (PI * 0.5));
    } else if (p < 0.54) {
        let t = (p - 0.46) / 0.08;
        k.vent_squeeze = 1.0 - 0.05 * t;
    } else if (p < 0.74) {
        let t = (p - 0.54) / 0.20;
        k.vent_squeeze = 0.95 * (1.0 - 0.86 * sin(t * (PI * 0.5)));
    } else {
        let t = (p - 0.74) / 0.26;
        k.vent_squeeze = 0.13 * (1.0 - t);
    }

    k.annulus_shift_y = k.vent_squeeze * 3.8;

    // Myocardial active wall contraction tension (drives REAL Navier-Stokes fluid pressure inside LV & RV!)
    if (p >= 0.13 && p < 0.52) {
        let t = (p - 0.13) / 0.39;
        let act_f = sin(pow(t, 0.72) * PI);
        k.lv_target_p = 8.0 + 114.0 * act_f;
        k.rv_target_p = 4.0 + 24.0 * act_f;
    } else {
        k.lv_target_p = 5.0 + 5.0 * k.atrial_squeeze;
        k.rv_target_p = 3.0 + 3.5 * k.atrial_squeeze;
    }
    return k;
}

// Smooth, organic, bowed biological valve leaflet (curved Bezier membrane tapering from root to free edge!)
fn sd_bio_leaflet(
    p: vec2<f32>,
    root: vec2<f32>,
    tip_closed: vec2<f32>,
    ctrl_closed: vec2<f32>,
    tip_open: vec2<f32>,
    ctrl_open: vec2<f32>,
    open_f: f32,
    r_root: f32,
    r_tip: f32,
) -> f32 {
    let t = clamp(open_f, 0.0, 1.0);
    // Smooth organic S-curve unfolding so the leaflet flexes like living membranous tissue
    let s = t * t * (3.0 - 2.0 * t);
    let ctrl = mix(ctrl_closed, ctrl_open, s);
    let tip = mix(tip_closed, tip_open, s);
    return sd_quad_bezier(p, root, ctrl, tip, r_root, r_tip);
}

struct AnatomyEval {
    sdf_l0: f32,       // Layer 0 (Main Circuit: Heart + Systemic Loop + Upper/Right Pulmonary Bed + Veins)
    sdf_l1: f32,       // Layer 1 (Back Overpass: Pulmonary Trunk passing BEHIND Ascending Aorta!)
    sdf_myocard: f32,  // Sculpted asymmetric myocardium (10.5 mm LV, 9 mm septum, 4.5 mm RV + papillary muscles)
    sdf_valves: f32,   // Curved thin biological valve cusps (visual thickness)
    sdf_valves_col: f32, // Slightly thicker hydraulic barrier for Navier-Stokes fluid sealing
    sdf_chordae: f32,  // Subtle delicate curved chordae tendineae
    chamber_id: f32,   // 0=vessel, 1=RA, 2=RV, 3=LA, 4=LV, 5=Aorta/Arterial, 6=Venous/Capillary
    is_artery: f32,    // 1.0 on muscular arteries, 0.0 on veins
}

// Portal centers connecting Layer 0 <-> Layer 1 cleanly (Pulmonary Valve -> Behind Aorta -> Pulmonary Artery!)
const PORTAL_A: vec2<f32> = vec2<f32>(155.0, 77.0); // RV Outflow / just above Pulmonary Valve
const PORTAL_B: vec2<f32> = vec2<f32>(208.0, 56.0); // Pulmonary Artery emerging right of Ascending Aorta
const PORTAL_RAD: f32 = 8.2;

fn eval_anatomy(p: vec2<f32>, phase: f32, v_open: vec4<f32>) -> AnatomyEval {
    let k = eval_cardiac_kinematics(phase);
    let sq = k.vent_squeeze;
    let ak = k.atrial_squeeze;
    let av_dy = k.annulus_shift_y;
    let apex_sh = vec2<f32>(-2.4, -3.6) * sq;

    // =========================================================================
    // 1. SCULPTED 120 mm ANATOMICAL HUMAN HEART OUTER MYOCARDIAL SILHOUETTE
    //    Organic tilted pear-cone (10.5 mm LV free wall, 9 mm curved septum, 4.5 mm RV wall)
    // =========================================================================
    let d_lv_m = sd_ellipse(p, vec2<f32>(187.0, 125.0) + apex_sh * 0.65, vec2<f32>(25.5 - sq * 2.8, 32.0 - sq * 2.4), -0.18);
    let d_rv_m = sd_ellipse(p, vec2<f32>(152.0, 123.0) + apex_sh * 0.55, vec2<f32>(24.5 - sq * 2.5, 29.0 - sq * 2.2), 0.24);
    let d_apex_m = sd_ellipse(p, vec2<f32>(177.0, 146.0) + apex_sh, vec2<f32>(20.5 - sq * 1.8, 14.5 - sq * 1.4), -0.22);
    let d_ra_m = sd_ellipse(p, vec2<f32>(137.0, 91.0), vec2<f32>(18.5 - ak * 1.8, 17.5 - ak * 1.6), 0.14);
    let d_la_m = sd_ellipse(p, vec2<f32>(200.0, 88.0), vec2<f32>(18.5 - ak * 1.8, 15.5 - ak * 1.5), -0.14);

    var d_myo_outer = smin(d_lv_m, d_rv_m, 14.0);
    d_myo_outer = smin(d_myo_outer, d_apex_m, 12.0);
    d_myo_outer = smin(d_myo_outer, d_ra_m, 9.0);
    d_myo_outer = smin(d_myo_outer, d_la_m, 9.0);

    // =========================================================================
    // 2. RIGHT HEART CHAMBERS (RA + Crescentic RV + Smooth Conus -> Portal A)
    // =========================================================================
    let d_ra = sd_ellipse(p, vec2<f32>(137.0, 91.0), vec2<f32>(14.2 - ak * 2.2, 13.8 - ak * 2.0), 0.12);
    // Broad curved crescentic Right Ventricle (NOT a skinny carrot!)
    let d_rv_body = sd_ellipse(p, vec2<f32>(148.0, 124.0) + apex_sh * 0.5, vec2<f32>(13.8 - sq * 3.8, 22.0 - sq * 3.0), 0.28);
    let d_rv_tr = sd_taper_cap(p, vec2<f32>(138.0, 100.0), vec2<f32>(144.0, 118.0) + apex_sh * 0.3, 10.6, 11.8 - sq * 2.0);
    // Smooth curved Infundibulum (RV Outflow Tract) up to Pulmonary Valve & Portal A (155, 77)
    let d_rv_out = sd_quad_bezier(p, vec2<f32>(150.0, 116.0) + apex_sh * 0.3, vec2<f32>(153.0, 96.0), PORTAL_A, 10.2 - sq * 2.2, 7.6);
    var d_right_heart = smin(d_ra, d_rv_tr, 4.0);
    d_right_heart = smin(d_right_heart, d_rv_body, 5.5);
    d_right_heart = smin(d_right_heart, d_rv_out, 5.5);

    // =========================================================================
    // 3. LEFT HEART CHAMBERS (LA + Broad Muscular Ellipsoid LV + LVOT + Sinuses of Valsalva)
    // =========================================================================
    let d_la = sd_ellipse(p, vec2<f32>(200.0, 88.0), vec2<f32>(14.5 - ak * 2.2, 12.2 - ak * 1.8), -0.12);
    // Classic smooth prolate-ellipsoid Left Ventricle (spacious, anatomically curved!)
    let d_lv_body = sd_ellipse(p, vec2<f32>(187.0, 125.0) + apex_sh * 0.65, vec2<f32>(14.2 - sq * 4.2, 22.5 - sq * 3.2), -0.18);
    let d_lv_mi = sd_taper_cap(p, vec2<f32>(195.0, 96.0), vec2<f32>(191.0, 116.0) + apex_sh * 0.3, 10.6, 11.8 - sq * 2.2);
    // Smooth LV Outflow Tract curving naturally up-left into the Aortic Root
    let d_lv_out = sd_quad_bezier(p, vec2<f32>(182.0, 118.0) + apex_sh * 0.35, vec2<f32>(176.0, 100.0), vec2<f32>(173.0, 82.0), 10.5 - sq * 2.4, 8.8);
    // Bulbous Sinuses of Valsalva pockets right behind the Aortic Valve leaflets!
    let d_sinus_l = length(p - vec2<f32>(168.5, 79.0)) - 6.8;
    let d_sinus_r = length(p - vec2<f32>(177.5, 79.0)) - 6.8;
    let d_ao_root = smin(sd_taper_cap(p, vec2<f32>(173.0, 82.0), vec2<f32>(173.0, 48.0), 9.4, 8.8), min(d_sinus_l, d_sinus_r), 3.8);

    var d_left_heart = smin(d_la, d_lv_mi, 4.0);
    d_left_heart = smin(d_left_heart, d_lv_body, 5.5);
    d_left_heart = smin(d_left_heart, d_lv_out, 5.0);
    d_left_heart = smin(d_left_heart, d_ao_root, 4.0);

    // HARD union of Right & Left hearts so the 9 mm curved interventricular septum NEVER melts!
    let d_chambers = min(d_right_heart, d_left_heart);

    // =========================================================================
    // 4. COMPLETE CLOSED-LOOP SYSTEMIC CIRCULATION (Layer 0 — ALL VESSELS CONNECTED!)
    //    Aortic Arch -> Descending Aorta -> 4-Branch Lower Systemic Bed -> IVC -> RA
    //    + Upper Systemic Arch -> 2-Branch Upper Systemic Bed -> SVC -> RA
    // =========================================================================
    // Iconic Aortic Arch curving gracefully right & down
    let d_ao_arch1 = sd_quad_bezier(p, vec2<f32>(173.0, 48.0), vec2<f32>(174.0, 22.0), vec2<f32>(216.0, 22.0), 8.8, 8.5);
    let d_ao_arch2 = sd_quad_bezier(p, vec2<f32>(216.0, 22.0), vec2<f32>(298.0, 22.0), vec2<f32>(303.0, 74.0), 8.5, 8.2);
    let d_ao_desc  = sd_quad_bezier(p, vec2<f32>(303.0, 74.0), vec2<f32>(305.0, 140.0), vec2<f32>(278.0, 174.0), 8.2, 7.2);

    // 4-Branch Lower Systemic Vascular Bed (organic curved parallel resistance arcade: x=66..276, y=163..195!)
    let d_sb1 = sd_quad_bezier(p, vec2<f32>(276.0, 174.0), vec2<f32>(170.0, 161.0), vec2<f32>(64.0, 174.0), 3.4, 3.4);
    let d_sb2 = sd_quad_bezier(p, vec2<f32>(276.0, 174.0), vec2<f32>(170.0, 172.0), vec2<f32>(64.0, 174.0), 3.4, 3.4);
    let d_sb3 = sd_quad_bezier(p, vec2<f32>(276.0, 174.0), vec2<f32>(170.0, 184.0), vec2<f32>(64.0, 174.0), 3.4, 3.4);
    let d_sb4 = sd_quad_bezier(p, vec2<f32>(276.0, 174.0), vec2<f32>(170.0, 196.0), vec2<f32>(64.0, 174.0), 3.3, 3.3);
    let d_sys_bed = min(min(d_sb1, d_sb2), min(d_sb3, d_sb4));

    // Inferior Vena Cava sweeping in a graceful continuous anatomical S-curve (ZERO sharp 90-deg corner!)
    let d_ivc1 = sd_quad_bezier(p, vec2<f32>(64.0, 174.0), vec2<f32>(34.0, 164.0), vec2<f32>(40.0, 126.0), 7.4, 8.0);
    let d_ivc2 = sd_quad_bezier(p, vec2<f32>(40.0, 126.0), vec2<f32>(48.0, 96.0), vec2<f32>(126.0, 95.0), 8.0, 8.4);

    // Upper Systemic Loop (Head / Upper Body branching off top of Aortic Arch -> 2-Branch Bed -> smooth SVC -> RA!)
    let d_up_art = sd_quad_bezier(p, vec2<f32>(182.0, 26.0), vec2<f32>(162.0, 20.0), vec2<f32>(138.0, 24.0), 5.6, 4.8);
    let d_ub1    = sd_quad_bezier(p, vec2<f32>(138.0, 24.0), vec2<f32>(102.0, 18.0), vec2<f32>(66.0, 32.0), 3.3, 3.3);
    let d_ub2    = sd_quad_bezier(p, vec2<f32>(138.0, 24.0), vec2<f32>(102.0, 34.0), vec2<f32>(66.0, 32.0), 3.3, 3.3);
    let d_svc1   = sd_quad_bezier(p, vec2<f32>(66.0, 32.0), vec2<f32>(46.0, 44.0), vec2<f32>(74.0, 66.0), 5.8, 6.8);
    let d_svc2   = sd_quad_bezier(p, vec2<f32>(74.0, 66.0), vec2<f32>(100.0, 79.0), vec2<f32>(126.0, 84.0), 6.8, 7.6);
    let d_svc    = smin(d_svc1, d_svc2, 4.5);

    var d_sys_art = smin(d_ao_arch1, d_ao_arch2, 5.0);
    d_sys_art = smin(d_sys_art, d_ao_desc, 5.0);
    d_sys_art = smin(d_sys_art, d_up_art, 4.5);

    var d_sys_ven = smin(d_ivc1, d_ivc2, 6.0);
    d_sys_ven = smin(d_sys_ven, d_svc, 5.5);

    var d_systemic = smin(d_sys_art, d_sys_bed, 4.0);
    d_systemic = smin(d_systemic, min(d_ub1, d_ub2), 3.8);
    d_systemic = smin(d_systemic, d_sys_ven, 4.5);

    // =========================================================================
    // 5. COMPLETE CLOSED-LOOP PULMONARY CIRCULATION:
    //    - Layer 1 Overpass: Portal A (155,77) -> passes BEHIND Ascending Aorta -> Portal B (208,56)
    //    - Layer 0 Pulmonary Arcade: Portal B (208,56) -> Wide 3-Branch Pulmonary Bed -> Pulmonary Vein -> LA (208,88)
    // =========================================================================
    let d_l1_overpass = sd_quad_bezier(p, PORTAL_A, vec2<f32>(164.0, 56.0), PORTAL_B, 7.6, 7.4);

    let d_pa_main = sd_quad_bezier(p, PORTAL_B, vec2<f32>(228.0, 51.0), vec2<f32>(250.0, 52.0), 7.4, 6.0);
    // Spacious, gracefully arched 3-Branch Pulmonary Vascular Arcade nestled inside the Aortic Arch curve!
    let d_pb1 = sd_quad_bezier(p, vec2<f32>(250.0, 52.0), vec2<f32>(235.0, 70.0), vec2<f32>(250.0, 88.0), 3.4, 3.4);
    let d_pb2 = sd_quad_bezier(p, vec2<f32>(250.0, 52.0), vec2<f32>(255.0, 70.0), vec2<f32>(250.0, 88.0), 3.4, 3.4);
    let d_pb3 = sd_quad_bezier(p, vec2<f32>(250.0, 52.0), vec2<f32>(276.0, 70.0), vec2<f32>(250.0, 88.0), 3.4, 3.4);
    let d_pv_in = sd_quad_bezier(p, vec2<f32>(250.0, 88.0), vec2<f32>(228.0, 89.0), vec2<f32>(208.0, 88.0), 6.2, 7.0);

    var d_pulm_l0 = smin(d_pa_main, min(d_pb1, min(d_pb2, d_pb3)), 3.8);
    d_pulm_l0 = smin(d_pulm_l0, d_pv_in, 4.0);

    // Combine ALL Layer 0 cavities cleanly (Keep RA/RV separated from LA/LV septum & keep Pulm Artery clear of Aorta!)
    var d_l0 = smin(d_right_heart, d_sys_ven, 5.0);
    let d_left_side = smin(smin(d_left_heart, d_sys_art, 4.5), d_pulm_l0, 4.5);
    d_l0 = min(d_l0, d_left_side);
    d_l0 = smin(d_l0, min(d_sys_bed, min(d_ub1, d_ub2)), 3.5);

    // =========================================================================
    // 6. FLESHY PAPILLARY MUSCLES, CURVED BIOLOGICAL VALVE LEAFLETS & FINE CHORDAE!
    //    Driven by LIVE Navier-Stokes pressure-controlled ValveState `v_open`:
    //    v_open.x = Tricuspid, v_open.y = Pulmonary, v_open.z = Mitral, v_open.w = Aortic
    // =========================================================================
    let pap_rv1 = sd_taper_cap(p, vec2<f32>(134.0, 134.0) + apex_sh * 0.4, vec2<f32>(141.0, 127.0) + apex_sh * 0.4, 3.0, 1.2);
    let pap_rv2 = sd_taper_cap(p, vec2<f32>(158.0, 136.0) + apex_sh * 0.4, vec2<f32>(152.0, 129.0) + apex_sh * 0.4, 2.8, 1.2);
    let pap_lv1 = sd_taper_cap(p, vec2<f32>(200.0, 135.0) + apex_sh * 0.6, vec2<f32>(193.0, 128.0) + apex_sh * 0.6, 3.2, 1.3);
    let pap_lv2 = sd_taper_cap(p, vec2<f32>(176.0, 137.0) + apex_sh * 0.6, vec2<f32>(182.0, 129.0) + apex_sh * 0.6, 3.1, 1.3);
    let d_paps = min(min(pap_rv1, pap_rv2), min(pap_lv1, pap_lv2));

    let d_myo = min(max(d_myo_outer, -d_chambers), d_paps);

    // --- TRICUSPID VALVE (Graceful curved billowing dome when closed, sweeping down-outward when open!) ---
    let tr_o = v_open.x;
    let tr_r1 = vec2<f32>(127.5, 103.5 + av_dy * 0.45);
    let tr_r2 = vec2<f32>(151.0, 105.5 + av_dy * 0.45);
    let tr_c_tip = vec2<f32>(139.5, 105.5 + av_dy * 0.45); // smooth coaptation point!
    let tr_t1_o = vec2<f32>(133.5, 117.5 + av_dy * 0.35);
    let tr_t2_o = vec2<f32>(147.5, 117.5 + av_dy * 0.35);
    let d_tr = min(
        sd_bio_leaflet(p, tr_r1, tr_c_tip, vec2<f32>(133.0, 101.0 + av_dy * 0.45), tr_t1_o, vec2<f32>(130.0, 111.5), tr_o, 0.85, 0.34),
        sd_bio_leaflet(p, tr_r2, tr_c_tip, vec2<f32>(146.0, 102.0 + av_dy * 0.45), tr_t2_o, vec2<f32>(149.5, 112.0), tr_o, 0.85, 0.34)
    );
    let tr_t1_cur = mix(tr_c_tip, tr_t1_o, tr_o * tr_o * (3.0 - 2.0 * tr_o));
    let tr_t2_cur = mix(tr_c_tip, tr_t2_o, tr_o * tr_o * (3.0 - 2.0 * tr_o));
    let rv_p1 = vec2<f32>(141.0, 127.0) + apex_sh * 0.4;
    let rv_p2 = vec2<f32>(152.0, 129.0) + apex_sh * 0.4;
    let d_ch_tr = min(
        min(sd_quad_bezier(p, tr_t1_cur, 0.5 * (tr_t1_cur + rv_p1) + vec2<f32>(-1.0, 1.0), rv_p1, 0.18, 0.22),
            sd_quad_bezier(p, mix(tr_r1, tr_t1_cur, 0.65), 0.5 * (mix(tr_r1, tr_t1_cur, 0.65) + rv_p1), rv_p1, 0.16, 0.20)),
        min(sd_quad_bezier(p, tr_t2_cur, 0.5 * (tr_t2_cur + rv_p2) + vec2<f32>(1.0, 1.0), rv_p2, 0.18, 0.22),
            sd_quad_bezier(p, mix(tr_r2, tr_t2_cur, 0.65), 0.5 * (mix(tr_r2, tr_t2_cur, 0.65) + rv_p2), rv_p2, 0.16, 0.20))
    );

    // --- MITRAL VALVE (Graceful curved dome coaptation when closed, wide sweeping inflow leaflets when open!) ---
    let mi_o = v_open.z;
    let mi_r1 = vec2<f32>(181.5, 102.0 + av_dy * 0.45);
    let mi_r2 = vec2<f32>(204.5, 101.0 + av_dy * 0.45);
    let mi_c_tip = vec2<f32>(193.0, 103.5 + av_dy * 0.45);
    let mi_t1_o = vec2<f32>(184.5, 116.5 + av_dy * 0.35);
    let mi_t2_o = vec2<f32>(199.5, 116.5 + av_dy * 0.35);
    let d_mi = min(
        sd_bio_leaflet(p, mi_r1, mi_c_tip, vec2<f32>(186.5, 98.5 + av_dy * 0.45), mi_t1_o, vec2<f32>(183.0, 110.0), mi_o, 0.90, 0.36),
        sd_bio_leaflet(p, mi_r2, mi_c_tip, vec2<f32>(199.5, 98.0 + av_dy * 0.45), mi_t2_o, vec2<f32>(202.5, 109.5), mi_o, 0.90, 0.36)
    );
    let mi_t1_cur = mix(mi_c_tip, mi_t1_o, mi_o * mi_o * (3.0 - 2.0 * mi_o));
    let mi_t2_cur = mix(mi_c_tip, mi_t2_o, mi_o * mi_o * (3.0 - 2.0 * mi_o));
    let lv_p1 = vec2<f32>(182.0, 129.0) + apex_sh * 0.6;
    let lv_p2 = vec2<f32>(193.0, 128.0) + apex_sh * 0.6;
    let d_ch_mi = min(
        min(sd_quad_bezier(p, mi_t1_cur, 0.5 * (mi_t1_cur + lv_p1) + vec2<f32>(-1.0, 1.0), lv_p1, 0.19, 0.23),
            sd_quad_bezier(p, mix(mi_r1, mi_t1_cur, 0.65), 0.5 * (mix(mi_r1, mi_t1_cur, 0.65) + lv_p1), lv_p1, 0.16, 0.20)),
        min(sd_quad_bezier(p, mi_t2_cur, 0.5 * (mi_t2_cur + lv_p2) + vec2<f32>(1.0, 1.0), lv_p2, 0.19, 0.23),
            sd_quad_bezier(p, mix(mi_r2, mi_t2_cur, 0.65), 0.5 * (mix(mi_r2, mi_t2_cur, 0.65) + lv_p2), lv_p2, 0.16, 0.20))
    );

    // --- AORTIC SEMILUNAR VALVE (Curved pocket cusps tucking into the Sinuses of Valsalva when open!) ---
    let ao_o = v_open.w;
    let ao_r1 = vec2<f32>(164.0, 84.5);
    let ao_r2 = vec2<f32>(182.0, 84.5);
    let ao_c_tip = vec2<f32>(173.0, 79.0); // tangential upward coaptation lip!
    let d_ao = min(
        sd_bio_leaflet(p, ao_r1, ao_c_tip, vec2<f32>(168.0, 85.0), vec2<f32>(166.0, 73.5), vec2<f32>(164.2, 79.0), ao_o, 0.85, 0.34),
        sd_bio_leaflet(p, ao_r2, ao_c_tip, vec2<f32>(178.0, 85.0), vec2<f32>(180.0, 73.5), vec2<f32>(181.8, 79.0), ao_o, 0.85, 0.34)
    );

    // --- PULMONARY SEMILUNAR VALVE (Curved pocket cusps just below Portal A!) ---
    let pu_o = v_open.y;
    let pu_r1 = vec2<f32>(147.0, 87.0);
    let pu_r2 = vec2<f32>(162.5, 85.0);
    let pu_c_tip = vec2<f32>(154.8, 80.5);
    let d_pu = min(
        sd_bio_leaflet(p, pu_r1, pu_c_tip, vec2<f32>(150.5, 87.5), vec2<f32>(148.5, 76.5), vec2<f32>(147.2, 81.5), pu_o, 0.82, 0.32),
        sd_bio_leaflet(p, pu_r2, pu_c_tip, vec2<f32>(159.0, 86.0), vec2<f32>(161.2, 75.5), vec2<f32>(162.2, 80.5), pu_o, 0.82, 0.32)
    );

    let d_valves = min(min(d_tr, d_mi), min(d_ao, d_pu));
    // Hydraulic collision thickness is slightly fuller when closed so the 512x320 Navier-Stokes grid seals 100% leak-free!
    let seal_tr = select(0.0, 1.35 * (1.0 - tr_o * 3.0), tr_o < 0.33);
    let seal_mi = select(0.0, 1.35 * (1.0 - mi_o * 3.0), mi_o < 0.33);
    let seal_ao = select(0.0, 1.35 * (1.0 - ao_o * 3.0), ao_o < 0.33);
    let seal_pu = select(0.0, 1.35 * (1.0 - pu_o * 3.0), pu_o < 0.33);
    let d_valves_col = min(min(d_tr - seal_tr, d_mi - seal_mi), min(d_ao - seal_ao, d_pu - seal_pu));

    // Chamber region tagging (for exact myocardial pressure-pump coupling & Windkessel wall compliance!)
    var cid = 0.0;
    if (d_lv_body < 1.5 && p.y > 103.0) { cid = 4.0; }       // LV cavity
    else if (d_rv_body < 1.5 && p.y > 105.0) { cid = 2.0; }  // RV cavity
    else if (d_ra < 1.5 && p.y <= 104.0) { cid = 1.0; }      // RA cavity
    else if (d_la < 1.5 && p.y <= 101.0) { cid = 3.0; }      // LA cavity
    else if (d_sys_art < 1.5 || d_ao_root < 1.5) { cid = 5.0; } // Arterial Windkessel compliance
    else { cid = 6.0; }                                      // Venous / Capillary compliance

    // Smooth continuous artery-to-vein wall transition (ZERO abrupt seam across the capillary beds!)
    let is_art = smoothstep(-28.0, 28.0, min(d_sys_ven, d_pulm_l0) - min(d_sys_art, d_ao_root));

    var out: AnatomyEval;
    out.sdf_l0 = d_l0;
    out.sdf_l1 = d_l1_overpass;
    out.sdf_myocard = d_myo;
    out.sdf_valves = d_valves;
    out.sdf_valves_col = d_valves_col;
    out.sdf_chordae = min(d_ch_tr, d_ch_mi);
    out.chamber_id = cid;
    out.is_artery = is_art;
    return out;
}
