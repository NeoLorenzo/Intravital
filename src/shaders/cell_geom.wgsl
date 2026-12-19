// Per-cell exact polygon geometry, osmotic turgor pressure setup, outward normals,
// real ATP-driven membrane maintenance, polarity sensing, and mitosis/lysis triggers.

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> cells: array<Cell>;
@group(0) @binding(2) var<storage, read_write> verts: array<MembraneVert>;
@group(0) @binding(3) var<storage, read_write> cell_counters: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> part_counts: array<u32>;
@group(0) @binding(5) var<storage, read> part_items: array<u32>;
@group(0) @binding(6) var<storage, read> particles: array<Particle>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cid = gid.x;
    if (cid >= MAX_CELLS) { return; }

    var c = cells[cid];
    if (c.alive == 0u || c.alive == 3u) { return; }

    let n = clamp(c.ring_n, 8u, MAX_VERTS);
    let base_v = cid * MAX_VERTS;

    // 1. Exact polygon centroid, mean velocity, signed area (shoelace), and perimeter
    var sum_p = vec2<f32>(0.0);
    var sum_v = vec2<f32>(0.0);
    var signed_area2 = 0.0;
    var perim = 0.0;

    for (var k = 0u; k < n; k = k + 1u) {
        let p0 = verts[base_v + k].pos;
        let p1 = verts[base_v + ((k + 1u) % n)].pos;
        sum_p += p0;
        sum_v += verts[base_v + k].vel;
        signed_area2 += (p0.x * p1.y - p1.x * p0.y);
        perim += length(p1 - p0);
    }

    let inv_n = 1.0 / f32(n);
    let centroid = sum_p * inv_n;
    let mean_vel = sum_v * inv_n;
    // CCW polygon has positive signed_area2; preserve sign orientation cleanly
    let area = abs(signed_area2) * 0.5;
    let orient = select(-1.0, 1.0, signed_area2 >= 0.0);

    // 2. Compute smooth outward unit normals per vertex & principal inertia axis (Hertwig's rule)
    var ixx = 0.0;
    var iyy = 0.0;
    var ixy = 0.0;
    let expr = normalize_expr(c.dna_expr);

    for (var k = 0u; k < n; k = k + 1u) {
        let km = (k + n - 1u) % n;
        let kp = (k + 1u) % n;
        let pm = verts[base_v + km].pos;
        let p0 = verts[base_v + k].pos;
        let pp = verts[base_v + kp].pos;

        let e_prev = p0 - pm;
        let e_next = pp - p0;
        // Outward normal for CCW loop is (dy, -dx)
        let n_prev = vec2<f32>(e_prev.y, -e_prev.x) * orient;
        let n_next = vec2<f32>(e_next.y, -e_next.x) * orient;
        var nrm = n_prev + n_next;
        let nl = length(nrm);
        if (nl > 1e-4) {
            nrm = nrm / nl;
        } else {
            let rad = p0 - centroid;
            let rl = length(rad);
            nrm = select(vec2<f32>(1.0, 0.0), rad / rl, rl > 1e-4);
        }
        verts[base_v + k].normal = nrm;
        verts[base_v + k].rest_len = REST_EDGE_LEN;

        // Assign active transporter pores deterministically across ring proportional to expr.w
        let pore_density = clamp(0.18 + expr.w * 0.95, 0.15, 0.85);
        let h_pore = rand01(cid * 97u + k * 31u + 7u);
        verts[base_v + k].pore_flag = select(0.0, 1.0, h_pore < pore_density);

        let d = p0 - centroid;
        ixx += d.x * d.x;
        iyy += d.y * d.y;
        ixy += d.x * d.y;
    }

    // 3. Copy live physical organelle/resource counts from cell_counters
    let cbase = cid * CELL_COUNTERS_STRIDE;
    let n_pigment = atomicLoad(&cell_counters[cbase + 0u]);
    let n_enzyme  = atomicLoad(&cell_counters[cbase + 1u]);
    let n_fiber   = atomicLoad(&cell_counters[cbase + 2u]);
    let n_dna     = atomicLoad(&cell_counters[cbase + 3u]);
    let n_atp     = atomicLoad(&cell_counters[cbase + 4u]);
    let n_monomer = atomicLoad(&cell_counters[cbase + 5u]);
    let n_organic = atomicLoad(&cell_counters[cbase + 6u]);
    let n_adhered = atomicLoad(&cell_counters[cbase + 7u]);

    c.counts_a = vec4<u32>(n_pigment, n_enzyme, n_fiber, n_dna);
    c.counts_b = vec4<u32>(n_atp, n_monomer, n_organic, n_adhered);

    // 4. Target osmotic area scales naturally with membrane ring length + internal solute load
    let eq_r = (f32(n) * REST_EDGE_LEN) / TAU;
    let base_circle_area = PI * eq_r * eq_r;
    let solute_swell = 1.0 + 0.004 * f32(n_monomer + n_organic + n_atp);
    // Low turgor cells are soft & deformable (amoeba-like); high turgor cells are taut & plump
    let target_area = base_circle_area * clamp(c.dna_mech.z, 0.72, 1.38) * min(solute_swell, 1.18);

    // 5. Real ATP-driven membrane maintenance & integrity
    // Real ATP particles hitting the membrane deposit fixed-point credit into slot 10
    let atp_credit_fp = atomicExchange(&cell_counters[cbase + 10u], 0u);
    let atp_delivered = f32(atp_credit_fp) * 0.001;

    // Upkeep scales with physical membrane size + active machinery count
    let machinery_load = f32(n) * 0.018 + f32(n_pigment + n_enzyme + n_fiber) * 0.024 + expr.w * 0.28;
    let upkeep = params.membrane_upkeep * (0.40 + machinery_load);

    // Senescence very slowly increases repair demand at extreme age so lineages turn over cleanly
    let age_factor = 1.0 + max(0.0, c.age - 460.0) * 0.0022;
    c.integrity = clamp(c.integrity + atp_delivered * 0.22 - upkeep * age_factor, 0.0, 1.0);
    c.metabolic_flash = mix(c.metabolic_flash, clamp(atp_delivered * 1.4, 0.0, 1.0), 0.18);

    // 6. Emergent local chemotaxis / phototaxis steering of cell polarity
    // Sample nearby free molecules in 3x3 spatial buckets around centroid
    let gx0 = clamp(i32(floor((centroid.x / params.world_size) * f32(params.grid_dim))), 0, i32(params.grid_dim) - 1);
    let gy0 = clamp(i32(floor((centroid.y / params.world_size) * f32(params.grid_dim))), 0, i32(params.grid_dim) - 1);

    var chem_dir = vec2<f32>(0.0);
    let bias = c.dna_behav.x; // -1 = seek organic debris, +1 = seek light & monomers
    let want_org = clamp(0.5 - bias * 0.5, 0.0, 1.0);
    let want_mon = clamp(0.5 + bias * 0.5, 0.0, 1.0);

    for (var dy = -2; dy <= 2; dy = dy + 1) {
        let gy = gy0 + dy;
        if (gy < 0 || gy >= i32(params.grid_dim)) { continue; }
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            let gx = gx0 + dx;
            if (gx < 0 || gx >= i32(params.grid_dim)) { continue; }
            let b = u32(gy) * params.grid_dim + u32(gx);
            let cnt = min(part_counts[b], BUCKET_CAP);
            for (var s = 0u; s < cnt; s = s + 1u) {
                let pid = part_items[b * BUCKET_CAP + s];
                let p = particles[pid];
                if (p.host_cell != INVALID_ID) { continue; }
                let diff = p.pos - centroid;
                let d2 = dot(diff, diff);
                if (d2 < 9.0 || d2 > 1800.0) { continue; }
                let inv_d = inverseSqrt(d2);
                if (p.kind == KIND_ORGANIC) {
                    chem_dir += diff * (inv_d * want_org * 1.35);
                } else if (p.kind == KIND_MONOMER) {
                    chem_dir += diff * (inv_d * want_mon * 0.85);
                }
            }
        }
    }
    // Add true local light gradient for phototactic polarity
    let eps_l = 18.0;
    let lx = dish_light_at(centroid + vec2<f32>(eps_l, 0.0), params) - dish_light_at(centroid - vec2<f32>(eps_l, 0.0), params);
    let ly = dish_light_at(centroid + vec2<f32>(0.0, eps_l), params) - dish_light_at(centroid - vec2<f32>(0.0, eps_l), params);
    chem_dir += vec2<f32>(lx, ly) * (18.0 * want_mon);

    // Gentle rotational diffusion + chemotactic alignment
    let seed = cid * 1664525u + params.tick * 22695477u + 13u;
    let rand_ang = rand_signed(seed) * 0.14;
    let ca = cos(rand_ang);
    let sa = sin(rand_ang);
    var pol = vec2<f32>(c.polarity.x * ca - c.polarity.y * sa, c.polarity.x * sa + c.polarity.y * ca);
    let cl = length(chem_dir);
    if (cl > 0.05) {
        pol = mix(pol, chem_dir / cl, 0.14);
    }
    let pl = length(pol);
    c.polarity = select(vec2<f32>(1.0, 0.0), pol / pl, pl > 1e-4);

    // 7. Trigger physical cytokinesis when cell has physically grown enough membrane + internal machinery
    let div_n = u32(clamp(round(c.dna_mech.w), 24.0, 38.0));
    let total_machinery = n_pigment + n_enzyme + n_fiber + n_dna;
    if (c.alive == 1u && n >= div_n && n_dna >= 3u && total_machinery >= 8u && c.integrity > 0.36 && n_atp >= 1u) {
        // Hertwig's rule: cleave perpendicular to principal elongation axis!
        let major_ang = 0.5 * atan2(2.0 * ixy, ixx - iyy);
        let cleave_dir = vec2<f32>(-sin(major_ang), cos(major_ang));

        var best_a = 0u;
        var best_dot = -1e9;
        for (var k = 0u; k < n; k = k + 1u) {
            let d = verts[base_v + k].pos - centroid;
            let proj = dot(d, cleave_dir);
            if (proj > best_dot) {
                best_dot = proj;
                best_a = k;
            }
        }
        c.pinch_a = best_a;
        c.pinch_b = (best_a + (n / 2u)) % n;
        c.pinch_t = 0.0;
        c.alive = 2u; // Enter active physical cytokinesis!
    }

    // 8. Trigger physical membrane lysis if integrity fails or cell collapses catastrophically
    if (c.integrity <= 0.001 || area < 12.0) {
        c.alive = 3u;
    }

    c.centroid = centroid;
    c.vel = mean_vel;
    c.area = area;
    c.target_area = target_area;
    c.perimeter = perim;
    c.age += params.dt;
    c.split_child = INVALID_ID;

    cells[cid] = c;
}
