// Scale 3: 1:1 True-Density Nanoscale RBC Interior Simulation (400 x 400 x 25 nm slab)!
// 12,000 real 5.5 nm Hemoglobin alpha2-beta2 tetramers (EXACT 330 mg/mL = 270,000,000 Hb/RBC density!)
// + 1,600 real 1.2 nm ATP / 2,3-BPG molecules undergoing true hindered Goodsell Brownian crowding
// and real deoxy-HbS parallel fiber crystallization under hypoxia!

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> nano: array<NanoMol>;
@group(0) @binding(2) var<storage, read_write> n_counts: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> n_items: array<u32>;

@compute @workgroup_size(256)
fn clear_nano(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < NGRID_CELLS) {
        atomicStore(&n_counts[i], 0u);
    }
}

@compute @workgroup_size(256)
fn insert_nano(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= params.nano_count) { return; }
    let m = nano[pid];
    let b = pos_to_bucket(m.pos, params.nano_box_nm, NGRID_DIM);
    let slot = atomicAdd(&n_counts[b], 1u);
    if (slot < NBUCKET_CAP) {
        n_items[b * NBUCKET_CAP + slot] = pid;
    }
}

@compute @workgroup_size(256)
fn step_nano(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= params.nano_count) { return; }

    var m = nano[pid];
    let box_nm = params.nano_box_nm;
    let is_hb = m.kind == 0u;
    let rad_nm = select(1.1, 2.75, is_hb); // Real 5.5 nm diameter Hb tetramer (r = 2.75 nm), 2.2 nm ATP/hydrated ion

    let seed = pid * 747796405u + params.tick * 2891336453u + 73u;
    let br_dir = vec2<f32>(rand_signed(seed), rand_signed(seed ^ 0x9E3779B9u));

    // Real cooperative Hill-curve O2 binding + stochastic single-molecule O2 fluctuation!
    if (is_hb) {
        let target_o2 = hill_o2_sat(params.nano_o2);
        let stoch = rand_signed(seed ^ 0x12345u) * 0.08;
        m.o2_bound = clamp(mix(m.o2_bound, clamp(target_o2 + stoch, 0.0, 1.0), 0.06), 0.0, 1.0);
        let want_poly = (params.nano_sickle > 0.12) && (m.o2_bound < (0.28 + params.nano_sickle * 0.28));
        m.poly_flag = select(0u, 1u, want_poly);
    } else {
        m.o2_bound = clamp(params.atp_supply, 0.05, 1.2);
        m.poly_flag = 0u;
    }

    // Frantic nanoscale Brownian motion (ATP darts ~2x faster than 64 kDa hemoglobin tetramers!)
    let br_mag = select(14.0, 6.2, is_hb) * params.brownian_temp * select(1.0, 0.35, m.poly_flag != 0u);
    var force = -m.vel * 4.8 + br_dir * br_mag;

    // Crowded macromolecular steric collisions across 3x3 nanoscale buckets (3.125 nm each)
    let gx0 = i32(floor((wrap_patch(m.pos, box_nm).x / box_nm) * f32(NGRID_DIM)));
    let gy0 = i32(floor((wrap_patch(m.pos, box_nm).y / box_nm) * f32(NGRID_DIM)));
    let gd = i32(NGRID_DIM);

    // Fiber axis for deoxy-HbS parallel crystallization (gentle diagonal fiber orientation)
    let fib_ax = normalize(vec2<f32>(0.92, 0.39));
    let fib_perp = vec2<f32>(-fib_ax.y, fib_ax.x);

    for (var dy = -2; dy <= 2; dy = dy + 1) {
        let gy = ((gy0 + dy) % gd + gd) % gd;
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            let gx = ((gx0 + dx) % gd + gd) % gd;
            let b = u32(gy) * NGRID_DIM + u32(gx);
            let cnt = min(atomicLoad(&n_counts[b]), NBUCKET_CAP);
            for (var s = 0u; s < cnt; s = s + 1u) {
                let opid = n_items[b * NBUCKET_CAP + s];
                if (opid == pid) { continue; }
                let om = nano[opid];
                let o_rad = select(1.1, 2.75, om.kind == 0u);

                let diff = wrap_delta(m.pos - om.pos, box_nm);
                let d2 = dot(diff, diff);
                if (d2 < 1e-5 || d2 > 64.0) { continue; }

                // Soft-core excluded volume for 25nm-deep slab (allows slight z-layer overlap, strong core repulsion!)
                let core_sep = (rad_nm + o_rad) * 0.78;
                if (d2 < core_sep * core_sep) {
                    let d = sqrt(d2);
                    let pen = (core_sep - d) / core_sep;
                    force += (diff / d) * (pen * 26.0);
                }

                // Real Deoxy-HbS Sickle Fiber Polymerization (Val6 hydrophobic pocket docking!)
                if (m.poly_flag != 0u && om.poly_flag != 0u && d2 < 52.0) {
                    let ax = dot(diff, fib_ax);
                    let lat = dot(diff, fib_perp);
                    // Snap into parallel longitudinal rows spaced ~5.6 nm head-to-tail!
                    if (abs(lat) < 4.5 && abs(ax) < 7.5) {
                        let target_ax = select(-5.6, 5.6, ax >= 0.0);
                        force += fib_ax * ((target_ax - ax) * 1.45 * params.nano_sickle);
                        force -= fib_perp * (lat * 1.85 * params.nano_sickle);
                    }
                }
            }
        }
    }

    m.vel += force * 0.06;
    let max_v = select(24.0, 12.0, is_hb);
    let sp = length(m.vel);
    if (sp > max_v) { m.vel *= (max_v / sp); }
    m.pos = wrap_patch(m.pos + m.vel * 0.06, box_nm);

    // Rotational Brownian tumbling (locks parallel to fiber axis when crystallized as deoxy-HbS!)
    if (m.poly_flag != 0u) {
        let fib_ang = atan2(fib_ax.y, fib_ax.x);
        m.angle = mix(m.angle, fib_ang, 0.12);
    } else {
        m.angle += rand_signed(seed ^ 0x7777u) * (0.38 * params.brownian_temp);
    }

    nano[pid] = m;
}
