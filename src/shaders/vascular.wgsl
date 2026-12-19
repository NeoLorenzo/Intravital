// Shared Analytical Human Double-Loop Circulatory System SDF, Pulsatile Cardiac Flow & Animated One-Way Valves!
// World: 1200 x 760 um | Center Heart: (600, 380)
// Left Heart (right-center, oxygenated scarlet) -> Aorta -> 3 Curved Systemic Capillary Beds (O2 unloads!) -> Vena Cava
// -> Right Heart (left-center, venous burgundy) -> Pulmonary Artery -> 3 Curved Lung Capillary Beds (O2 reloads!) -> Pulmonary Vein -> Left Heart!

struct VascSample {
    sdf: f32,
    flow: vec2<f32>,
    o2_zone: f32,     // +1.0 = lung oxygenation, -1.0 = tissue O2 unloading, 0.0 = conduit vessel
    vessel_kind: f32, // 0 = artery, 1 = capillary, 2 = vein, 3 = heart chamber
    valve_block: f32,
}

fn cardiac_systole(phase: f32) -> f32 {
    let p = fract(phase);
    if (p < 0.36) {
        return sin((p / 0.36) * PI);
    }
    return 0.0;
}

fn cardiac_diastole(phase: f32) -> f32 {
    let p = fract(phase);
    if (p >= 0.36) {
        return sin(((p - 0.36) / 0.64) * PI);
    }
    return 0.0;
}

// Smooth organic vessel capsule with realistic parabolic Poiseuille velocity (NO centerline pinching!)
fn add_seg(
    p: vec2<f32>,
    a: vec2<f32>,
    b: vec2<f32>,
    r: f32,
    speed: f32,
    kind: f32,
    o2z: f32,
    cur_sdf: ptr<function, f32>,
    flow_acc: ptr<function, vec2<f32>>,
    w_acc: ptr<function, f32>,
    kind_acc: ptr<function, f32>,
    o2_acc: ptr<function, f32>,
) {
    let pa = p - a;
    let ba = b - a;
    let len2 = max(dot(ba, ba), 1e-4);
    let h = clamp(dot(pa, ba) / len2, 0.0, 1.0);
    let d_cent = length(pa - ba * h);
    let d = d_cent - r;
    *cur_sdf = smin(*cur_sdf, d, 16.0);

    // Wide smooth weight gives silky continuous velocity across organic bifurcations
    let w = exp(-max(0.0, d + 1.5) * 0.16);
    let dir = ba * inverseSqrt(len2);
    // True Poiseuille profile: broad blunt core (shear-thinning blood plug flow!) slowing gently near endothelium
    let r_frac = clamp(d_cent / max(r, 1.0), 0.0, 1.0);
    let plug_prof = max(0.38, 1.0 - pow(r_frac, 2.6) * 0.58);

    *flow_acc += dir * (speed * plug_prof) * w;
    *kind_acc += kind * w;
    *o2_acc += o2z * w;
    *w_acc += w;
}

// Smooth 2-segment quadratic Bezier curve helper for organic curved blood vessels!
fn add_arc(
    p: vec2<f32>,
    a: vec2<f32>,
    ctrl: vec2<f32>,
    b: vec2<f32>,
    r0: f32,
    r1: f32,
    speed: f32,
    kind: f32,
    o2z: f32,
    cur_sdf: ptr<function, f32>,
    flow_acc: ptr<function, vec2<f32>>,
    w_acc: ptr<function, f32>,
    kind_acc: ptr<function, f32>,
    o2_acc: ptr<function, f32>,
) {
    let m1 = 0.25 * a + 0.50 * ctrl + 0.25 * b;
    let q0 = mix(a, ctrl, 0.35);
    let q1 = mix(ctrl, b, 0.65);
    let r_mid = 0.5 * (r0 + r1);
    add_seg(p, a, q0, mix(r0, r_mid, 0.35), speed, kind, o2z, cur_sdf, flow_acc, w_acc, kind_acc, o2_acc);
    add_seg(p, q0, m1, mix(r0, r_mid, 0.75), speed, kind, o2z, cur_sdf, flow_acc, w_acc, kind_acc, o2_acc);
    add_seg(p, m1, q1, mix(r_mid, r1, 0.35), speed, kind, o2z, cur_sdf, flow_acc, w_acc, kind_acc, o2_acc);
    add_seg(p, q1, b, r1, speed, kind, o2z, cur_sdf, flow_acc, w_acc, kind_acc, o2_acc);
}

fn eval_vascular(p: vec2<f32>, heart_phase: f32) -> VascSample {
    let sys = cardiac_systole(heart_phase);
    let dia = cardiac_diastole(heart_phase);

    // Muscular ventricular contraction (20% inward squeeze during systole!)
    let vent_scale = 1.0 - 0.20 * sys;

    let v_heart_out = 26.0 + 115.0 * pow(sys, 1.15);
    let v_heart_in  = 24.0 + 68.0 * dia;
    let v_artery    = 40.0 + 82.0 * pow(sys, 1.15);
    let v_arteriole = 36.0 + 48.0 * pow(sys, 1.1);
    let v_capillary = 38.0 + 18.0 * sys;
    let v_vein      = 42.0 + 16.0 * dia;

    var d = 1e6;
    var f_acc = vec2<f32>(0.0);
    var w_acc = 1e-5;
    var k_acc = 0.0;
    var o2_acc = 0.0;

    // =========================================================================
    // 1. CENTER BEATING HEART (Left Heart on right-center, Right Heart on left-center)
    // =========================================================================
    // Left Atrium -> Mitral Valve -> Left Ventricle -> Aortic Valve
    add_seg(p, vec2<f32>(648.0, 285.0), vec2<f32>(654.0, 344.0), 25.0, v_heart_in, 3.0, 0.0, &d, &f_acc, &w_acc, &k_acc, &o2_acc);
    add_seg(p, vec2<f32>(654.0, 344.0), vec2<f32>(662.0, 400.0), 34.0 * vent_scale, 34.0 + 66.0 * sys, 3.0, 0.0, &d, &f_acc, &w_acc, &k_acc, &o2_acc);
    add_seg(p, vec2<f32>(662.0, 400.0), vec2<f32>(724.0, 355.0), 22.0, v_heart_out, 3.0, 0.0, &d, &f_acc, &w_acc, &k_acc, &o2_acc);

    // Right Atrium -> Tricuspid Valve -> Right Ventricle -> Pulmonary Valve
    add_seg(p, vec2<f32>(552.0, 475.0), vec2<f32>(546.0, 416.0), 25.0, v_heart_in, 3.0, 0.0, &d, &f_acc, &w_acc, &k_acc, &o2_acc);
    add_seg(p, vec2<f32>(546.0, 416.0), vec2<f32>(538.0, 360.0), 34.0 * vent_scale, 34.0 + 66.0 * sys, 3.0, 0.0, &d, &f_acc, &w_acc, &k_acc, &o2_acc);
    add_seg(p, vec2<f32>(538.0, 360.0), vec2<f32>(476.0, 405.0), 22.0, v_heart_out, 3.0, 0.0, &d, &f_acc, &w_acc, &k_acc, &o2_acc);

    // =========================================================================
    // 2. RIGHT LOOP: AORTA -> 3 CURVED TISSUE CAPILLARY BEDS (O2 UNLOAD!) -> VENA CAVA
    // =========================================================================
    // Smooth curving Aorta
    add_arc(p, vec2<f32>(724.0, 355.0), vec2<f32>(778.0, 316.0), vec2<f32>(838.0, 290.0), 22.0, 20.0, v_artery, 0.0, 0.0, &d, &f_acc, &w_acc, &k_acc, &o2_acc);

    // Upper Tissue Capillary Arc (smooth sweeping outer bed)
    add_arc(p, vec2<f32>(838.0, 290.0), vec2<f32>(892.0, 175.0), vec2<f32>(975.0, 165.0), 15.0, 13.0, v_arteriole, 0.0, -0.3, &d, &f_acc, &w_acc, &k_acc, &o2_acc);
    add_arc(p, vec2<f32>(975.0, 165.0), vec2<f32>(1105.0, 185.0), vec2<f32>(1092.0, 370.0), 12.5, 11.5, v_capillary, 1.0, -1.0, &d, &f_acc, &w_acc, &k_acc, &o2_acc);
    add_arc(p, vec2<f32>(1092.0, 370.0), vec2<f32>(1082.0, 548.0), vec2<f32>(955.0, 605.0), 11.5, 14.0, v_capillary, 1.0, -0.9, &d, &f_acc, &w_acc, &k_acc, &o2_acc);

    // Middle Tissue Capillary Arc
    add_arc(p, vec2<f32>(838.0, 290.0), vec2<f32>(958.0, 278.0), vec2<f32>(1026.0, 375.0), 14.0, 11.5, v_capillary, 1.0, -0.8, &d, &f_acc, &w_acc, &k_acc, &o2_acc);
    add_arc(p, vec2<f32>(1026.0, 375.0), vec2<f32>(1022.0, 520.0), vec2<f32>(912.0, 608.0), 11.5, 13.5, v_capillary, 1.0, -1.0, &d, &f_acc, &w_acc, &k_acc, &o2_acc);

    // Inner Tissue Capillary Arc
    add_arc(p, vec2<f32>(838.0, 290.0), vec2<f32>(928.0, 395.0), vec2<f32>(954.0, 488.0), 14.5, 11.5, v_capillary, 1.0, -0.8, &d, &f_acc, &w_acc, &k_acc, &o2_acc);
    add_arc(p, vec2<f32>(954.0, 488.0), vec2<f32>(942.0, 566.0), vec2<f32>(868.0, 616.0), 11.5, 15.0, v_capillary, 1.0, -0.9, &d, &f_acc, &w_acc, &k_acc, &o2_acc);

    // Smooth curving Vena Cava along bottom -> Right Atrium
    add_arc(p, vec2<f32>(955.0, 605.0), vec2<f32>(870.0, 622.0), vec2<f32>(740.0, 632.0), 18.0, 22.0, v_vein, 2.0, 0.0, &d, &f_acc, &w_acc, &k_acc, &o2_acc);
    add_arc(p, vec2<f32>(740.0, 632.0), vec2<f32>(582.0, 628.0), vec2<f32>(552.0, 475.0), 22.0, 24.0, v_vein, 2.0, 0.0, &d, &f_acc, &w_acc, &k_acc, &o2_acc);

    // =========================================================================
    // 3. LEFT LOOP: PULMONARY ARTERY -> 3 CURVED LUNG CAPILLARY BEDS (O2 RELOAD!) -> PULMONARY VEIN
    // =========================================================================
    add_arc(p, vec2<f32>(476.0, 405.0), vec2<f32>(422.0, 444.0), vec2<f32>(362.0, 470.0), 22.0, 20.0, v_artery, 2.0, 0.0, &d, &f_acc, &w_acc, &k_acc, &o2_acc);

    // Outer Lung Alveolar Capillary Arc
    add_arc(p, vec2<f32>(362.0, 470.0), vec2<f32>(308.0, 585.0), vec2<f32>(225.0, 595.0), 15.0, 13.0, v_arteriole, 2.0, 0.3, &d, &f_acc, &w_acc, &k_acc, &o2_acc);
    add_arc(p, vec2<f32>(225.0, 595.0), vec2<f32>(95.0, 575.0), vec2<f32>(108.0, 390.0), 12.5, 11.5, v_capillary, 1.0, 1.0, &d, &f_acc, &w_acc, &k_acc, &o2_acc);
    add_arc(p, vec2<f32>(108.0, 390.0), vec2<f32>(118.0, 212.0), vec2<f32>(245.0, 155.0), 11.5, 14.0, v_capillary, 1.0, 0.9, &d, &f_acc, &w_acc, &k_acc, &o2_acc);

    // Middle Lung Alveolar Capillary Arc
    add_arc(p, vec2<f32>(362.0, 470.0), vec2<f32>(242.0, 482.0), vec2<f32>(174.0, 385.0), 14.0, 11.5, v_capillary, 1.0, 0.8, &d, &f_acc, &w_acc, &k_acc, &o2_acc);
    add_arc(p, vec2<f32>(174.0, 385.0), vec2<f32>(178.0, 240.0), vec2<f32>(288.0, 152.0), 11.5, 13.5, v_capillary, 1.0, 1.0, &d, &f_acc, &w_acc, &k_acc, &o2_acc);

    // Inner Lung Alveolar Capillary Arc
    add_arc(p, vec2<f32>(362.0, 470.0), vec2<f32>(272.0, 365.0), vec2<f32>(246.0, 272.0), 14.5, 11.5, v_capillary, 1.0, 0.8, &d, &f_acc, &w_acc, &k_acc, &o2_acc);
    add_arc(p, vec2<f32>(246.0, 272.0), vec2<f32>(258.0, 194.0), vec2<f32>(332.0, 144.0), 11.5, 15.0, v_capillary, 1.0, 0.9, &d, &f_acc, &w_acc, &k_acc, &o2_acc);

    // Smooth curving Pulmonary Vein along top -> Left Atrium
    add_arc(p, vec2<f32>(245.0, 155.0), vec2<f32>(330.0, 138.0), vec2<f32>(460.0, 128.0), 18.0, 22.0, v_vein, 0.0, 0.0, &d, &f_acc, &w_acc, &k_acc, &o2_acc);
    add_arc(p, vec2<f32>(460.0, 128.0), vec2<f32>(618.0, 132.0), vec2<f32>(648.0, 285.0), 22.0, 24.0, v_vein, 0.0, 0.0, &d, &f_acc, &w_acc, &k_acc, &o2_acc);

    // =========================================================================
    // 4. REAL ONE-WAY HEART VALVES + VENTRICULAR SWIRL MIXING!
    // =========================================================================
    let outlet_closed = 1.0 - smoothstep(0.06, 0.24, sys);
    let inlet_closed  = smoothstep(0.04, 0.20, sys);

    var v_block = 0.0;
    if (outlet_closed > 0.25) {
        let d_aortic = sd_capsule(p, vec2<f32>(684.0, 355.0), vec2<f32>(712.0, 392.0), 3.6);
        let d_pulm   = sd_capsule(p, vec2<f32>(516.0, 405.0), vec2<f32>(488.0, 368.0), 3.6);
        if (d_aortic < 0.0 || d_pulm < 0.0) { v_block = outlet_closed; }
    }
    if (inlet_closed > 0.25) {
        let d_mitral = sd_capsule(p, vec2<f32>(628.0, 336.0), vec2<f32>(676.0, 338.0), 3.6);
        let d_tric   = sd_capsule(p, vec2<f32>(572.0, 424.0), vec2<f32>(524.0, 422.0), 3.6);
        if (d_mitral < 0.0 || d_tric < 0.0) { v_block = max(v_block, inlet_closed); }
    }

    var flow = f_acc / w_acc;

    // Physiological 4D-Flow ventricular redirection swirl (sweeps blood smoothly from inlet -> apex -> outlet with zero stagnation!)
    let rel_lv = p - vec2<f32>(662.0, 392.0);
    let dlv = length(rel_lv);
    if (dlv < 34.0 && dlv > 2.0) {
        let sw_lv = smoothstep(34.0, 6.0, dlv) * (16.0 + 26.0 * sys);
        flow += (vec2<f32>(rel_lv.y, -rel_lv.x) / dlv * (-1.0) + vec2<f32>(0.65, -0.55)) * sw_lv * 0.7;
    }
    let rel_rv = p - vec2<f32>(538.0, 368.0);
    let drv = length(rel_rv);
    if (drv < 34.0 && drv > 2.0) {
        let sw_rv = smoothstep(34.0, 6.0, drv) * (16.0 + 26.0 * sys);
        flow += (vec2<f32>(rel_rv.y, -rel_rv.x) / drv * (-1.0) + vec2<f32>(-0.65, 0.55)) * sw_rv * 0.7;
    }

    var out: VascSample;
    out.sdf = d;
    out.flow = flow;
    out.o2_zone = clamp(o2_acc / w_acc, -1.0, 1.0);
    out.vessel_kind = k_acc / w_acc;
    out.valve_block = v_block;
    return out;
}

fn eval_vascular_grad(p: vec2<f32>, heart_phase: f32) -> vec2<f32> {
    let e = 1.5;
    let gx = eval_vascular(p + vec2<f32>(e, 0.0), heart_phase).sdf - eval_vascular(p - vec2<f32>(e, 0.0), heart_phase).sdf;
    let gy = eval_vascular(p + vec2<f32>(0.0, e), heart_phase).sdf - eval_vascular(p - vec2<f32>(0.0, e), heart_phase).sdf;
    let g = vec2<f32>(gx, gy);
    let gl = length(g);
    return select(vec2<f32>(1.0, 0.0), g / gl, gl > 1e-4);
}
