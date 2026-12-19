// 24,000 Hemodynamic Blood Flow Parcels across the True-Scale 120 mm Human Heart & Great Vessels:
// - circuit = 0: Right Heart (SVC & IVC -> RA -> Tricuspid -> RV -> Pulmonary Valve)
// - circuit = 2: Pulmonary Trunk (behind Aorta) -> Left & Right Pulmonary Arteries -> (off-screen lungs) -> Pulm Veins
// - circuit = 1: Left Heart & Aorta (Pulm Veins -> LA -> Mitral -> LV -> Aortic Valve -> Arch + 3 Branches + Desc Aorta -> off-screen body -> SVC/IVC)
// Includes Segre-Silberberg / Fahraeus-Lindqvist axial migration so blood stays lushly spread across EVERY lumen!

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> parcels: array<FlowParcel>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= params.parcel_count) { return; }

    var pr = parcels[pid];
    var p = pr.pos_mm;
    let prev_p = p;
    var circuit = u32(round(pr.side_flag)) % 3u;

    let seed = pid * 747796405u + params.tick * 2891336453u + 13u;
    let hf = eval_heart_anatomy(p, params.heart_phase);
    let dt = params.dt;

    // 1. Internal Anatomical Handoff: RV Outflow -> Pulmonary Valve (126, 80) -> Pulmonary Trunk Back Layer (0 -> 2)
    if (circuit == 0u && p.x > 114.0 && p.x < 138.0 && p.y < 86.0 && p.y > 66.0 && hf.sdf_back_pulm < 2.5) {
        circuit = 2u;
    }

    // 2. Off-Screen Pulmonary Circulation: Exiting Left/Right Pulmonary Arteries -> Entering Left Pulmonary Veins into LA! (2 -> 1)
    if (circuit == 2u && (p.x > 200.0 || p.x < 76.0)) {
        circuit = 1u;
        let lane = rand_signed(seed ^ 0xA511E9B3u) * 3.0;
        let pick_sup = rand01(seed ^ 0x63D83595u) > 0.5;
        p = select(vec2<f32>(200.0, 93.0 + lane), vec2<f32>(202.0, 77.0 + lane), pick_sup);
        pr.vel_mm_s = vec2<f32>(-180.0, 15.0);
    }

    // 3. Off-Screen Systemic Circulation:
    //    - Exiting the 3 Superior Aortic Arch Branches (y < 16) -> Entering Superior Vena Cava (SVC)! (1 -> 0)
    //    - Exiting the Descending Thoracic Aorta (y > 179) -> Entering Inferior Vena Cava (IVC)! (1 -> 0)
    if (circuit == 1u && p.y < 16.5) {
        circuit = 0u;
        let lane = rand_signed(seed ^ 0x3C6EF372u) * 6.0;
        p = vec2<f32>(93.5 + lane, 17.0);
        pr.vel_mm_s = vec2<f32>(10.0, 190.0);
    } else if (circuit == 1u && p.y > 179.0) {
        circuit = 0u;
        let lane = rand_signed(seed ^ 0xBB67AE85u) * 6.0;
        p = vec2<f32>(95.5 + lane, 178.0);
        pr.vel_mm_s = vec2<f32>(5.0, -190.0);
    }

    let hf_now = eval_heart_anatomy(p, params.heart_phase);
    var target_v = hf_now.flow_right;
    var v_block = hf_now.valve_block_r;
    if (circuit == 1u) {
        target_v = hf_now.flow_left;
        v_block = hf_now.valve_block_l;
    } else if (circuit == 2u) {
        target_v = hf_now.flow_back;
        v_block = hf_now.valve_block_b;
    }

    if (v_block > 0.2) {
        target_v *= (1.0 - v_block * 0.96);
    }

    // Physiological radial shear-induced dispersion + axial migration (prevents wall-hugging ribbons!)
    let sdf_now = circuit_sdf(hf_now, p, circuit);
    let g_now = eval_grad_circuit(p, params.heart_phase, circuit);
    var mig_v = vec2<f32>(0.0);
    if (sdf_now > -4.2) {
        let prox = smoothstep(-4.2, -0.4, sdf_now);
        mig_v = -g_now * (prox * (48.0 + length(target_v) * 0.30));
    }

    let turb = vec2<f32>(rand_signed(seed), rand_signed(seed ^ 0x9E3779B9u)) * (32.0 + length(target_v) * 0.16);

    var vel = mix(pr.vel_mm_s, target_v + mig_v + turb, clamp(dt * 22.0, 0.08, 0.85));
    let spd = length(vel);
    if (spd > 1350.0) { vel *= (1350.0 / spd); }

    p += vel * dt;

    // Clean confinement inside the parcel's own anatomical circuit (ZERO septum crossing!)
    let hf2 = eval_heart_anatomy(p, params.heart_phase);
    let sdf_cur = circuit_sdf(hf2, p, circuit);
    if (sdf_cur > -0.8) {
        let g = eval_grad_circuit(p, params.heart_phase, circuit);
        p -= g * (sdf_cur + 1.4);
        let vn = dot(vel, g);
        if (vn > 0.0) { vel -= g * (vn * 1.15); }
    }

    p.x = clamp(p.x, 65.0, 212.0);
    p.y = clamp(p.y, 10.0, 186.0);

    // Encode rendering depth layer cleanly into side_flag:
    //   0, 1 = front blood cavities
    //   +3.0 offset => render in BACK layer (Pulmonary Trunk/Arteries, Descending Aorta behind LA/LV, Lower IVC behind RV!)
    var is_back = (circuit == 2u);
    if (circuit == 1u && p.x > 175.0 && p.y > 64.0 && hf2.sdf_left > 0.5) {
        is_back = true;
    }
    if (circuit == 0u && p.x < 112.0 && p.y > 106.0 && hf2.sdf_right > 0.5) {
        is_back = true;
    }

    pr.pos_mm = p;
    pr.prev_mm = mix(prev_p, p, 0.15);
    pr.vel_mm_s = vel;
    pr.side_flag = f32(circuit) + select(0.0, 3.0, is_back);
    parcels[pid] = pr;
}
