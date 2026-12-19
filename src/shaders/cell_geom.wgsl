// Per-RBC exact polygon geometry, Van 't Hoff osmotic volume balance, oxygenation/HbS telemetry,
// principal elongation axis, and physical mechanical/osmotic hemolysis (rupture) triggers.

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> cells: array<RbcCell>;
@group(0) @binding(2) var<storage, read_write> verts: array<MembraneVert>;
@group(0) @binding(3) var<storage, read> cell_counters: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cid = gid.x;
    if (cid >= params.rbc_count) { return; }

    var c = cells[cid];
    if (c.alive == 0u) { return; }

    // If hemolyzing ghost membrane, fade smoothly and drift slightly before dissolving
    if (c.alive == 2u) {
        c.rupture_timer += 1u;
        c.geom.w = max(0.0, c.geom.w - 0.008);
        if (c.geom.w <= 0.005) {
            c.alive = 0u;
        }
        cells[cid] = c;
        return;
    }

    let n = clamp(c.ring_n, 12u, MAX_VERTS);
    let base_v = cid * MAX_VERTS;

    // 1. Exact polygon centroid, mean velocity, signed shoelace area, and perimeter
    var sum_p = vec2<f32>(0.0);
    var sum_v = vec2<f32>(0.0);
    var area2 = 0.0;
    var perim = 0.0;
    for (var k = 0u; k < n; k = k + 1u) {
        let p0 = verts[base_v + k].pos;
        let p1 = verts[base_v + ((k + 1u) % n)].pos;
        sum_p += p0;
        sum_v += verts[base_v + k].vel;
        area2 += p0.x * p1.y - p1.x * p0.y;
        perim += length(p1 - p0);
    }

    let inv_n = 1.0 / f32(n);
    let centroid = sum_p * inv_n;
    let mean_vel = sum_v * inv_n;
    let area = abs(area2) * 0.5;
    let orient = select(-1.0, 1.0, area2 >= 0.0);

    // 2. Outward normals & principal inertia tensor (major axis for real HbS fiber alignment & shear tilt!)
    var ixx = 0.0;
    var iyy = 0.0;
    var ixy = 0.0;
    let rest_edge = REST_EDGE_LEN * c.geom.x;

    for (var k = 0u; k < n; k = k + 1u) {
        let km = (k + n - 1u) % n;
        let kp = (k + 1u) % n;
        let pm = verts[base_v + km].pos;
        let p0 = verts[base_v + k].pos;
        let pp = verts[base_v + kp].pos;

        let e_prev = p0 - pm;
        let e_next = pp - p0;
        let nrm = (vec2<f32>(e_prev.y, -e_prev.x) + vec2<f32>(e_next.y, -e_next.x)) * orient;
        let nl = length(nrm);
        if (nl > 1e-4) {
            verts[base_v + k].normal = nrm / nl;
        } else {
            let rad = p0 - centroid;
            let rl = length(rad);
            verts[base_v + k].normal = select(vec2<f32>(1.0, 0.0), rad / rl, rl > 1e-4);
        }
        verts[base_v + k].rest_len = rest_edge;

        let d = p0 - centroid;
        ixx += d.x * d.x;
        iyy += d.y * d.y;
        ixy += d.x * d.y;
    }

    let trace = ixx + iyy;
    let disc = sqrt(max(0.0, (ixx - iyy) * (ixx - iyy) + 4.0 * ixy * ixy));
    let lam1 = 0.5 * (trace + disc);
    let lam2 = max(0.5 * (trace - disc), 1e-3);
    let major_ang = 0.5 * atan2(2.0 * ixy, ixx - iyy);
    let major_axis = vec2<f32>(cos(major_ang), sin(major_ang));
    let ecc = clamp(1.0 - sqrt(lam2 / max(lam1, 1e-3)), 0.0, 0.95);

    // 3. Read REAL live physical macromolecule counts from cell_counters
    let cb = cid * CELL_COUNTERS_STRIDE;
    let n_hb = cell_counters[cb + 0u];
    let n_spec = cell_counters[cb + 1u];
    let n_atp = cell_counters[cb + 2u];
    let n_poly = cell_counters[cb + 3u];
    let sum_o2_fp = cell_counters[cb + 4u];
    let sum_atp_fp = cell_counters[cb + 5u];
    let roul_links = cell_counters[cb + 6u];

    c.inv = vec4<u32>(n_hb, n_spec, n_atp, n_poly);
    c.rouleaux_links = roul_links;

    let mean_o2 = select(0.5, f32(sum_o2_fp) / (f32(n_hb) * 1000.0), n_hb > 0u);
    let mean_atp = select(0.0, f32(sum_atp_fp) / (f32(n_atp) * 1000.0), n_atp > 0u);
    let sickle_frac = select(0.0, f32(n_poly) / f32(n_hb), n_hb > 0u);

    // 4. Real Van 't Hoff Osmotic Volume Equilibrium:
    // Isotonic (1.0): comfortable deformable discocyte (~86% of max circular area so it can flex & bend!)
    // Hypotonic (<0.75): swells past max circular area -> taut sphere -> real osmotic hemolysis!
    // Hypertonic (>1.25): shrinks -> internal hemoglobin jams -> real echinocyte crenation!
    let rest_perim = f32(n) * rest_edge;
    let max_circle_area = (rest_perim * rest_perim) / (4.0 * PI);
    let base_iso_area = max_circle_area * 0.945; // Real excess-area deformability without stiff rugby-ball collapse!
    // ATP-dependent Na+/K+-ATPase prevents passive osmotic swelling when ATP is healthy
    let pump_fail_swell = max(0.0, 0.35 - mean_atp) * 0.32;
    let osm_scale = clamp((1.0 / max(params.tonicity, 0.35)) + pump_fail_swell, 0.56, 1.38);
    // Sickling cells slightly elongate and lose area reserve as rigid HbS rods push outward
    let target_area = base_iso_area * osm_scale * (1.0 - sickle_frac * 0.14);

    // Hypertonic or ATP-depleted crenation factor (drives physical membrane crinkling!)
    let hyper_cren = clamp((params.tonicity - 1.16) * 2.1, 0.0, 1.0);
    let atp_cren = clamp((0.28 - mean_atp) * 2.0, 0.0, 0.75);
    let cren = max(hyper_cren, atp_cren);

    // 5. Real Membrane Stretch & Osmotic / Mechanical Hemolysis!
    let stretch_ratio = perim / max(rest_perim, 1.0);
    let over_swell = max(0.0, (target_area - max_circle_area * 1.015) / max_circle_area);
    let shear_strain = max(0.0, stretch_ratio - 1.055);
    let fragility = 1.0 + c.traits.w * 0.45 + max(0.0, 0.65 - c.traits.x * params.spectrin_scale) * 0.8;

    let dmg = (over_swell * 0.22 + shear_strain * 1.45) * fragility;
    if (dmg > 0.0005) {
        c.integrity = max(0.0, c.integrity - dmg);
    } else {
        // Gentle lipid self-sealing recovery when stress subsides
        c.integrity = min(1.0, c.integrity + 0.0025 * mean_atp);
    }

    if (c.integrity <= 0.001) {
        // REAL PHYSICAL HEMOLYSIS: membrane ruptures into fading ghost, spilling all ~140 molecules into dish!
        c.alive = 2u;
        c.rupture_timer = 0u;
        c.geom.w = 1.0;
    }

    c.centroid = centroid;
    c.vel = mean_vel;
    c.area = area;
    c.target_area = target_area;
    c.perimeter = perim;
    c.physio = vec4<f32>(mean_o2, mean_atp, stretch_ratio, sickle_frac);
    c.shape = vec4<f32>(major_axis.x, major_axis.y, ecc, clamp(mean_atp * (0.4 + 0.6 * params.brownian_temp), 0.0, 1.0));
    c.geom = vec4<f32>(c.geom.x, base_iso_area, cren, c.geom.w);

    cells[cid] = c;
}
