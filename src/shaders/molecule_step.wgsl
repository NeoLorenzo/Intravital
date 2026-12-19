// Crowded Intracellular Macromolecular Physics (~330 mg/mL Hemoglobin Chaos, Spectrin Cortex,
// Glycolytic ATP, Cooperative Hill-Curve O2 Binding, Emergent HbS Sickling Polymerization,
// & Swirling Petri Dish Plasma Platelets / Macromolecules).

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> cells: array<RbcCell>;
@group(0) @binding(2) var<storage, read> verts: array<MembraneVert>;
@group(0) @binding(3) var<storage, read_write> mols: array<Molecule>;
@group(0) @binding(4) var<storage, read> v_counts: array<u32>;
@group(0) @binding(5) var<storage, read> v_items: array<u32>;
@group(0) @binding(6) var<storage, read> p_counts: array<u32>;
@group(0) @binding(7) var<storage, read> p_items: array<u32>;
@group(0) @binding(8) var<storage, read_write> vert_impulse: array<atomic<i32>>;
@group(0) @binding(9) var<storage, read> fluid_vel: array<vec4<f32>>;

fn sample_fluid(pos: vec2<f32>) -> vec2<f32> {
    let f = (pos / params.world_size) * f32(params.fluid_res) - vec2<f32>(0.5);
    let x0 = clamp(i32(floor(f.x)), 0, i32(params.fluid_res) - 1);
    let y0 = clamp(i32(floor(f.y)), 0, i32(params.fluid_res) - 1);
    let x1 = min(x0 + 1, i32(params.fluid_res) - 1);
    let y1 = min(y0 + 1, i32(params.fluid_res) - 1);
    let tx = clamp(f.x - f32(x0), 0.0, 1.0);
    let ty = clamp(f.y - f32(y0), 0.0, 1.0);
    let r = params.fluid_res;
    let v00 = fluid_vel[u32(y0) * r + u32(x0)].xy;
    let v10 = fluid_vel[u32(y0) * r + u32(x1)].xy;
    let v01 = fluid_vel[u32(y1) * r + u32(x0)].xy;
    let v11 = fluid_vel[u32(y1) * r + u32(x1)].xy;
    return mix(mix(v00, v10, tx), mix(v01, v11, tx), ty);
}

fn add_vert_impulse(vid: u32, f: vec2<f32>) {
    let ix = clamp(i32(f.x * 256.0), -4096, 4096);
    let iy = clamp(i32(f.y * 256.0), -4096, 4096);
    if (ix != 0) { atomicAdd(&vert_impulse[vid * 2u], ix); }
    if (iy != 0) { atomicAdd(&vert_impulse[vid * 2u + 1u], iy); }
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= params.particle_count) { return; }

    var m = mols[pid];
    if (m.kind == KIND_EMPTY) { return; }

    let seed = pid * 747796405u + params.tick * 2891336453u + 13u;
    let brownian_dir = vec2<f32>(rand_signed(seed), rand_signed(seed ^ 0x9E3779B9u));

    // =========================================================================
    // CASE A: FREE PLASMA MOLECULES, PLATELETS & SPILLED HEMOLYZED HEMOGLOBIN
    // =========================================================================
    if (m.host_cell >= MAX_CELLS) {
        let u_fluid = sample_fluid(m.pos);
        // Stokes-Einstein thermal jitter inversely proportional to sqrt(radius)!
        let br_str = inverseSqrt(max(m.radius, 0.25)) * 7.2 * params.brownian_temp;
        var f = (u_fluid - m.vel) * 4.2 + brownian_dir * br_str;

        // Free spilled hemoglobin still binds/releases O2 in the Petri dish plasma!
        if (m.kind == KIND_HB) {
            let po2 = dish_o2_at(m.pos, params.dish_oxygen, params.o2_gradient_mode, params.brush_mode, params.brush_pos_rad_str);
            m.o2_bound = mix(m.o2_bound, hill_o2_saturation(po2), 0.06);
            m.flags = 0u;
        }

        // Bounce gently off exterior RBC lipid membranes so plasma flows AROUND blood cells!
        let vgx0 = clamp(i32(floor((m.pos.x / params.world_size) * f32(VGRID_DIM))), 0, i32(VGRID_DIM) - 1);
        let vgy0 = clamp(i32(floor((m.pos.y / params.world_size) * f32(VGRID_DIM))), 0, i32(VGRID_DIM) - 1);
        let hit_r = m.radius + 1.85;
        let hit_r2 = hit_r * hit_r;

        for (var dy = -1; dy <= 1; dy = dy + 1) {
            let gy = vgy0 + dy;
            if (gy < 0 || gy >= i32(VGRID_DIM)) { continue; }
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let gx = vgx0 + dx;
                if (gx < 0 || gx >= i32(VGRID_DIM)) { continue; }
                let b = u32(gy) * VGRID_DIM + u32(gx);
                let cnt = min(v_counts[b], VBUCKET_CAP);
                for (var s = 0u; s < cnt; s = s + 1u) {
                    let vid = v_items[b * VBUCKET_CAP + s];
                    let mv = verts[vid];
                    let diff = m.pos - mv.pos;
                    let d2 = dot(diff, diff);
                    if (d2 > 1e-4 && d2 < hit_r2) {
                        let d = sqrt(d2);
                        f += (diff / d) * ((hit_r - d) * 14.0);
                    }
                }
            }
        }

        m.vel = m.vel + f * params.dt;
        let spd = length(m.vel);
        if (spd > 28.0) { m.vel *= (28.0 / spd); }
        let cl = clamp_inside_dish(m.pos + m.vel * params.dt, m.vel, 4.0, params);
        m.pos = cl.xy;
        m.vel = cl.zw;
        m.phase += rand_signed(seed ^ 0x555u) * 0.25;
        mols[pid] = m;
        return;
    }

    // =========================================================================
    // CASE B: DENSELY PACKED MACROMOLECULES LIVING INSIDE A REAL SOFT-BODY RBC!
    // =========================================================================
    let cid = m.host_cell;
    let c = cells[cid];

    // If host RBC hemolyzed (ruptured!), spill all ~140 packed macromolecules out into the Petri dish!
    if (c.alive != 1u) {
        m.host_cell = INVALID_ID;
        m.flags = 0u;
        let away = m.pos - c.centroid;
        let al = length(away);
        let burst = select(brownian_dir, away / al, al > 1e-3);
        m.vel = c.vel + burst * (3.5 + rand01(seed) * 4.5);
        mols[pid] = m;
        return;
    }

    let n = clamp(c.ring_n, 12u, MAX_VERTS);
    let base_v = cid * MAX_VERTS;

    // 1. Real crowded intracellular Brownian chaos + viscous coupling to cell body velocity
    let br_scale = select(10.5, 16.5, m.kind == KIND_ATP) * params.brownian_temp;
    var force = (c.vel - m.vel) * 6.2 + brownian_dir * br_scale;

    // 2. Cooperative Hill-Curve Oxygen Binding & Emergent HbS Sickle-Cell Polymerization!
    let sickle_gene = clamp(params.sickle_mutation * c.traits.y, 0.0, 1.0);
    if (m.kind == KIND_HB) {
        let po2 = dish_o2_at(m.pos, params.dish_oxygen, params.o2_gradient_mode, params.brush_mode, params.brush_pos_rad_str);
        let sat = hill_o2_saturation(po2);
        // Fast physiological O2 equilibration across the thin 2um RBC membrane
        m.o2_bound = mix(m.o2_bound, sat, 0.045);

        // Real deoxy-HbS polymerization! When deoxygenated (o2 < 0.44) & mutated, HbS monomers polymerize into rigid fibers!
        let is_poly = (sickle_gene > 0.12) && (m.o2_bound < (0.28 + sickle_gene * 0.24));
        m.flags = select(0u, 1u, is_poly);
    } else if (m.kind == KIND_ATP) {
        // Anaerobic Embden-Meyerhof glycolysis inside RBC regenerates ATP from plasma glucose
        let target_e = clamp(params.atp_supply * (0.75 + 0.25 * (1.0 - c.traits.w)), 0.02, 1.2);
        m.energy = mix(m.energy, target_e, 0.015);
    }

    // 3. REAL MACROMOLECULAR CROWDING COLLISIONS (256x256 spatial grid, ~35% volume fraction!)
    let gx0 = clamp(i32(floor((m.pos.x / params.world_size) * f32(PGRID_DIM))), 0, i32(PGRID_DIM) - 1);
    let gy0 = clamp(i32(floor((m.pos.y / params.world_size) * f32(PGRID_DIM))), 0, i32(PGRID_DIM) - 1);
    let major_ax = c.shape.xy;
    let minor_ax = vec2<f32>(-major_ax.y, major_ax.x);
    let self_poly = (m.kind == KIND_HB) && ((m.flags & 1u) != 0u);

    var atp_hit = false;

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        let gy = gy0 + dy;
        if (gy < 0 || gy >= i32(PGRID_DIM)) { continue; }
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let gx = gx0 + dx;
            if (gx < 0 || gx >= i32(PGRID_DIM)) { continue; }
            let b = u32(gy) * PGRID_DIM + u32(gx);
            let cnt = min(p_counts[b], PBUCKET_CAP);
            for (var s = 0u; s < cnt; s = s + 1u) {
                let opid = p_items[b * PBUCKET_CAP + s];
                if (opid == pid) { continue; }
                let om = mols[opid];
                if (om.host_cell != cid) { continue; }

                let diff = m.pos - om.pos;
                let d2 = dot(diff, diff);
                if (d2 < 1e-5 || d2 > 14.0) { continue; }

                // Excluded-volume hard-sphere crowding repulsion (real ~330 mg/mL wall-to-wall macromolecular chaos!)
                let min_sep = (m.radius + om.radius) * 1.24;
                if (d2 < min_sep * min_sep) {
                    let d = sqrt(d2);
                    let overlap = (min_sep - d) / min_sep;
                    force += (diff / d) * (overlap * 34.0);
                    // Short-range hydrodynamic lubrication transfer
                    force += (om.vel - m.vel) * (0.18 * overlap);
                }

                // Real HbS Sickle-Cell Fiber Polymerization Forces!
                // Polymerized deoxy-HbS molecules bundle tightly laterally & push head-to-tail along the major axis!
                if (self_poly && om.kind == KIND_HB && (om.flags & 1u) != 0u && d2 < 12.0) {
                    let d = sqrt(d2);
                    let lat = dot(diff, minor_ax);
                    let ax = dot(diff, major_ax);
                    // Pull into aligned longitudinal fiber bundle (tight laterally, spaced axially)
                    force -= minor_ax * (lat * 2.8 * sickle_gene);
                    let target_ax = select(-1.55, 1.55, ax >= 0.0);
                    force += major_ax * ((target_ax - ax) * 2.4 * sickle_gene);
                    let _d_used = d;
                }

                if (om.kind == KIND_ATP && d2 < 4.5 && om.energy > 0.25) {
                    atp_hit = true;
                }
            }
        }
    }

    // Polymerized HbS rods exert internal axial pushing stress toward the cell's poles (physically warping the cell!)
    if (self_poly) {
        let rel_c = m.pos - c.centroid;
        let pole_sign = select(-1.0, 1.0, dot(rel_c, major_ax) >= 0.0);
        // Gentle crescent bend + strong longitudinal rod extension!
        force += major_ax * (pole_sign * 4.2 * sickle_gene) + minor_ax * (1.35 * sickle_gene);
    }

    // 4. Cortical Spectrin-Actin Junction Nodes (tethered to inner lipid bilayer + ATP-driven flicker!)
    if (m.kind == KIND_SPECTRIN) {
        let k = m.link_idx % n;
        let tv = verts[base_v + k];
        let anchor = tv.pos - tv.normal * 1.65;
        let to_a = anchor - m.pos;
        force += to_a * 16.0;

        if (atp_hit) {
            m.energy = min(m.energy + 0.35, 1.0);
        } else {
            m.energy = max(0.05, m.energy - 0.012);
        }
        // Active ATP-driven spectrin-actin cortical flickering impulse (1-30 Hz physiological shimmer!)
        m.phase += params.dt * (5.0 + m.energy * 9.0);
        let flick = sin(m.phase) * (0.55 + m.energy * 1.45) * params.brownian_temp;
        add_vert_impulse(base_v + k, tv.normal * flick);
    }

    // Integrate molecule velocity & position
    m.vel = m.vel + force * params.dt;
    let max_v = select(14.0, 20.0, m.kind == KIND_ATP);
    let spd = length(m.vel);
    if (spd > max_v) { m.vel *= (max_v / spd); }
    m.pos = m.pos + m.vel * params.dt;
    m.phase += rand_signed(seed ^ 0x777u) * 0.28 * params.brownian_temp;

    // 5. EXACT CONCAVE-SAFE POLYGON MEMBRANE CONTAINMENT + INTERNAL CROWDED PRESSURE ON MEMBRANE!
    var inside = false;
    var min_d2 = 1e9;
    var best_q = m.pos;
    var best_k = 0u;

    for (var k = 0u; k < n; k = k + 1u) {
        let kn = (k + 1u) % n;
        let a = verts[base_v + k].pos;
        let b_pt = verts[base_v + kn].pos;
        if (((a.y > m.pos.y) != (b_pt.y > m.pos.y)) &&
            (m.pos.x < (b_pt.x - a.x) * (m.pos.y - a.y) / ((b_pt.y - a.y) + 1e-6) + a.x)) {
            inside = !inside;
        }
        let ab = b_pt - a;
        let ab2 = dot(ab, ab);
        let t = select(0.0, clamp(dot(m.pos - a, ab) / ab2, 0.0, 1.0), ab2 > 1e-6);
        let q = a + ab * t;
        let d2 = dot(m.pos - q, m.pos - q);
        if (d2 < min_d2) {
            min_d2 = d2;
            best_q = q;
            best_k = k;
        }
    }

    let min_d = sqrt(min_d2);
    let kn_best = (best_k + 1u) % n;
    let n_out = verts[base_v + best_k].normal;
    let wall_pad = m.radius + 0.32;

    if (!inside || min_d < wall_pad) {
        // Real Newton's-3rd-law internal macromolecular / HbS fiber pressure pushing the lipid membrane!
        let push_gain = select(0.28, 1.35, self_poly);
        if (!inside) {
            let to_c = c.centroid - best_q;
            let tcl = length(to_c);
            let inward = select(-n_out, to_c / tcl, tcl > 0.5);
            m.pos = best_q + inward * wall_pad;
            m.vel = m.vel * 0.35 + inward * 1.6;
            add_vert_impulse(base_v + best_k, -inward * (0.75 * push_gain));
            add_vert_impulse(base_v + kn_best, -inward * (0.75 * push_gain));
        } else {
            let push = wall_pad - min_d;
            m.pos -= n_out * (push * 0.65);
            let vn = dot(m.vel, n_out);
            if (vn > 0.0) {
                m.vel -= n_out * (1.45 * vn);
            }
            add_vert_impulse(base_v + best_k, n_out * (push * 0.55 * push_gain));
            add_vert_impulse(base_v + kn_best, n_out * (push * 0.55 * push_gain));
        }
    }

    mols[pid] = m;
}
