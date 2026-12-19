// Per-RBC true-scale 7.82 um biophysical geometry, Van 't Hoff osmotic volume balance,
// Hill-curve 270M-Hb oxygenation, HbS sickling polymerization fraction, and real hemolysis!

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> cells: array<RbcCell>;
@group(0) @binding(2) var<storage, read_write> verts: array<MembraneVert>;
@group(0) @binding(3) var<storage, read> roul_counts: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cid = gid.x;
    if (cid >= params.rbc_count) { return; }

    var c = cells[cid];
    if (c.alive == 0u) { return; }

    if (c.alive == 2u) {
        c.geom.z = max(0.0, c.geom.z - 0.006);
        if (c.geom.z <= 0.005) { c.alive = 0u; }
        cells[cid] = c;
        return;
    }

    let n = clamp(c.ring_n, 12u, MAX_VERTS);
    let base_v = cid * MAX_VERTS;
    let sz = params.patch_um;

    // Reference first vertex to unwrap polygon cleanly across periodic patch boundaries!
    let p_ref = verts[base_v].pos;
    var sum_rel = vec2<f32>(0.0);
    var sum_v = vec2<f32>(0.0);
    var area2 = 0.0;
    var perim = 0.0;

    for (var k = 0u; k < n; k = k + 1u) {
        let kn = (k + 1u) % n;
        let r0 = wrap_delta(verts[base_v + k].pos - p_ref, sz);
        let r1 = wrap_delta(verts[base_v + kn].pos - p_ref, sz);
        sum_rel += r0;
        sum_v += verts[base_v + k].vel;
        area2 += r0.x * r1.y - r1.x * r0.y;
        perim += length(r1 - r0);
    }

    let inv_n = 1.0 / f32(n);
    let cent_rel = sum_rel * inv_n;
    let centroid = wrap_patch(p_ref + cent_rel, sz);
    let mean_vel = sum_v * inv_n;
    let area = abs(area2) * 0.5;
    let orient = select(-1.0, 1.0, area2 >= 0.0);

    var ixx = 0.0;
    var iyy = 0.0;
    var ixy = 0.0;
    let rest_e = REST_EDGE_UM * c.shape.w;

    for (var k = 0u; k < n; k = k + 1u) {
        let km = (k + n - 1u) % n;
        let kp = (k + 1u) % n;
        let pm = wrap_delta(verts[base_v + km].pos - p_ref, sz);
        let p0 = wrap_delta(verts[base_v + k].pos - p_ref, sz);
        let pp = wrap_delta(verts[base_v + kp].pos - p_ref, sz);

        let e_prev = p0 - pm;
        let e_next = pp - p0;
        let nrm = (vec2<f32>(e_prev.y, -e_prev.x) + vec2<f32>(e_next.y, -e_next.x)) * orient;
        let nl = length(nrm);
        if (nl > 1e-4) {
            verts[base_v + k].normal = nrm / nl;
        } else {
            let rad = p0 - cent_rel;
            let rl = length(rad);
            verts[base_v + k].normal = select(vec2<f32>(1.0, 0.0), rad / rl, rl > 1e-4);
        }
        verts[base_v + k].rest_len = rest_e;

        let d = p0 - cent_rel;
        ixx += d.x * d.x;
        iyy += d.y * d.y;
        ixy += d.x * d.y;
    }

    let trace = ixx + iyy;
    let disc = sqrt(max(0.0, (ixx - iyy) * (ixx - iyy) + 4.0 * ixy * ixy));
    let lam1 = 0.5 * (trace + disc);
    let lam2 = max(0.5 * (trace - disc), 1e-4);
    let major_ang = 0.5 * atan2(2.0 * ixy, ixx - iyy);
    let major_ax = vec2<f32>(cos(major_ang), sin(major_ang));
    let ecc = clamp(1.0 - sqrt(lam2 / max(lam1, 1e-4)), 0.0, 0.95);

    // Real Petri dish world coordinates of this RBC (in um from dish center)
    let world_um = params.patch_origin_um + centroid;
    let drop_dist = length(world_um);
    let edge_frac = smoothstep(params.drop_radius_um * 0.88, params.drop_radius_um * 1.03, drop_dist);

    // Local oxygen partial pressure + interactive hypoxic pipette
    var local_o2 = params.dish_oxygen;
    if (params.brush_mode == 2u) {
        let db = length(wrap_delta(centroid - params.brush_local_um, sz));
        let br = max(params.brush_rad_um, 12.0);
        local_o2 *= (1.0 - 0.92 * exp(-(db * db) / (br * br * 0.55)));
    }
    let target_sat = hill_o2_sat(local_o2);
    let o2_sat = mix(c.physio.x, target_sat, 0.045);

    // Glycolytic ATP turnover (Embden-Meyerhof pathway)
    let atp = mix(c.physio.y, clamp(params.atp_supply, 0.02, 1.2), 0.02);

    // Real HbS Sickle-Cell Polymerization kinetics (sigmoidal polymerization of 270M HbS below critical O2!)
    let hbs_gene = clamp(params.sickle_mutation * c.traits.y, 0.0, 1.0);
    let target_poly = select(0.0, clamp((0.52 - o2_sat) * 2.4, 0.0, 1.0) * hbs_gene, hbs_gene > 0.08);
    let poly_frac = mix(c.physio.w, target_poly, 0.04);

    // Real Van 't Hoff Osmotic Volume Equilibrium (+ subtle edge-evaporation osmolarity rise near drop meniscus!)
    let rest_perim = f32(n) * rest_e;
    let max_circle_area = (rest_perim * rest_perim) / (4.0 * PI);
    let base_iso_area = max_circle_area * 0.992;
    let local_tonicity = params.tonicity + edge_frac * params.edge_evap * 0.32;
    let pump_swell = max(0.0, 0.30 - atp) * 0.25;
    let osm_scale = clamp((1.0 / max(local_tonicity, 0.35)) + pump_swell, 0.55, 1.38);
    let target_area = base_iso_area * osm_scale * (1.0 - poly_frac * 0.16);

    // Echinocyte crenation under hypertonic osmotic shrinkage or ATP depletion
    let cren = max(
        clamp((local_tonicity - 1.15) * 2.1, 0.0, 1.0),
        clamp((0.25 - atp) * 2.2, 0.0, 0.75)
    );

    // Real mechanical & osmotic hemolysis (rupture when lipid bilayer stretches past critical strain!)
    let stretch = perim / max(rest_perim, 0.1);
    let over_swell = max(0.0, (target_area - max_circle_area * 1.015) / max_circle_area);
    let shear_strain = max(0.0, stretch - 1.055);
    let fragility = 1.0 + max(0.0, 0.65 - c.traits.x * params.spectrin_scale) * 0.85;
    let dmg = (over_swell * 0.24 + shear_strain * 1.6) * fragility;
    if (dmg > 0.0005) {
        c.integrity = max(0.0, c.integrity - dmg);
    } else {
        c.integrity = min(1.0, c.integrity + 0.002 * atp);
    }
    if (c.integrity <= 0.001) {
        c.alive = 2u; // Ruptured ghost membrane!
        c.geom.z = 1.0;
    }

    c.centroid = centroid;
    c.vel = mean_vel;
    c.area = area;
    c.target_area = target_area;
    c.perimeter = perim;
    c.rouleaux_links = roul_counts[cid];
    c.physio = vec4<f32>(o2_sat, atp, stretch, poly_frac);
    c.shape = vec4<f32>(major_ax.x, major_ax.y, ecc, c.shape.w);
    c.geom = vec4<f32>(base_iso_area, cren, c.geom.z, 1.0);

    cells[cid] = c;
}
