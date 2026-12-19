// Soft-body lipid bilayer membrane dynamics:
// - Edge tension springs, 3-point bending stiffness, signed-area osmotic turgor pressure
// - Intra-cell self-avoidance (prevents tangles/inversions)
// - Physical cleavage-furrow contractile ring during cytokinesis
// - Real inter-cell soft contact flattening & cadherin adhesion via spatial hash
// - Internal cytoskeletal fiber & particle impact forces (Newton's 3rd law)
// - 2D micro-fluid coupling + Stokes drag + circular glass Petri dish containment

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
@group(0) @binding(2) var<storage, read> verts_in: array<MembraneVert>;
@group(0) @binding(3) var<storage, read_write> verts_out: array<MembraneVert>;
@group(0) @binding(4) var<storage, read> vert_counts: array<u32>;
@group(0) @binding(5) var<storage, read> vert_items: array<u32>;
@group(0) @binding(6) var<storage, read_write> vert_impulse: array<atomic<i32>>;
@group(0) @binding(7) var<storage, read> fluid_vel: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> fluid_force: array<atomic<i32>>;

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

fn inject_fluid(pos: vec2<f32>, impulse: vec2<f32>) {
    let gx = clamp(i32(floor((pos.x / params.world_size) * f32(params.fluid_res))), 0, i32(params.fluid_res) - 1);
    let gy = clamp(i32(floor((pos.y / params.world_size) * f32(params.fluid_res))), 0, i32(params.fluid_res) - 1);
    let idx = (u32(gy) * params.fluid_res + u32(gx)) * 2u;
    let fx = clamp(i32(impulse.x * 256.0), -2048, 2048);
    let fy = clamp(i32(impulse.y * 256.0), -2048, 2048);
    if (fx != 0) { atomicAdd(&fluid_force[idx], fx); }
    if (fy != 0) { atomicAdd(&fluid_force[idx + 1u], fy); }
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let vid = gid.x;
    if (vid >= TOTAL_VERTS) { return; }

    var v = verts_in[vid];
    if (v.cell_id >= MAX_CELLS) {
        verts_out[vid] = v;
        return;
    }

    let cid = v.cell_id;
    let c = cells[cid];
    if (c.alive == 0u || c.alive == 3u || v.local_idx >= c.ring_n) {
        v.adhesion_partner = INVALID_ID;
        v.contact_cell = INVALID_ID;
        verts_out[vid] = v;
        return;
    }

    let n = c.ring_n;
    let k = v.local_idx;
    let base_v = cid * MAX_VERTS;

    let km = (k + n - 1u) % n;
    let kp = (k + 1u) % n;
    let vm = verts_in[base_v + km];
    let vp = verts_in[base_v + kp];

    var force = vec2<f32>(0.0);

    // 1. Lipid bilayer edge tension springs (exact Hookean + mild tangential damping)
    let k_edge = 16.5;
    let d_prev = vm.pos - v.pos;
    let l_prev = length(d_prev);
    if (l_prev > 1e-4) {
        force += (d_prev / l_prev) * ((l_prev - v.rest_len) * k_edge);
        force += (vm.vel - v.vel) * 0.45;
    }
    let d_next = vp.pos - v.pos;
    let l_next = length(d_next);
    if (l_next > 1e-4) {
        force += (d_next / l_next) * ((l_next - v.rest_len) * k_edge);
        force += (vp.vel - v.vel) * 0.45;
    }

    // Check cleavage-furrow membership early so bending stiffness yields cleanly at the pinch neck
    var is_pinch_vert = false;
    var pinch_ring_w = 0.0;
    if (c.alive == 2u) {
        let da = min((k + n - c.pinch_a) % n, (c.pinch_a + n - k) % n);
        let db = min((k + n - c.pinch_b) % n, (c.pinch_b + n - k) % n);
        if (da <= 1u || db <= 1u) {
            is_pinch_vert = true;
            pinch_ring_w = select(0.45, 1.0, da == 0u || db == 0u);
        }
    }

    // 2. Membrane bending stiffness (DNA-encoded: stiff plant-like wall vs. supple amoeba)
    let stiff = clamp(c.dna_mech.y, 0.12, 1.0);
    let mid_nb = 0.5 * (vm.pos + vp.pos);
    let k_bend = (3.2 + stiff * 11.5) * select(1.0, 0.18, is_pinch_vert);
    let chord = vp.pos - vm.pos;
    let sagitta = 0.5 * length(chord) * tan(PI / f32(n));
    let smooth_target = mid_nb + v.normal * sagitta;
    force += (smooth_target - v.pos) * k_bend;

    // 3. Osmotic turgor pressure (real enclosed-area volume preservation)
    let area_err = clamp((c.target_area - c.area) / max(c.target_area, 20.0), -0.65, 1.25);
    let k_pressure = (12.0 + stiff * 7.0) * select(1.0, 0.35, is_pinch_vert);
    force += v.normal * (area_err * k_pressure);

    // 4. Cleavage-furrow contractile actin ring during physical cytokinesis (alive == 2)
    if (is_pinch_vert) {
        let pa = verts_in[base_v + c.pinch_a].pos;
        let pb = verts_in[base_v + c.pinch_b].pos;
        let neck_mid = 0.5 * (pa + pb);
        let to_mid = neck_mid - v.pos;
        let ml = length(to_mid);
        if (ml > 0.35) {
            let pull = min(ml, 4.5) * (4.5 + c.pinch_t * 6.5) * pinch_ring_w;
            force += (to_mid / ml) * pull;
        }
    }

    // 5. Intra-cell non-adjacent vertex self-repulsion (prevents membrane folding/crossing!)
    let self_min_d = REST_EDGE_LEN * 1.45;
    let self_min_d2 = self_min_d * self_min_d;
    for (var j = 0u; j < n; j = j + 1u) {
        let ring_dist = min((k + n - j) % n, (j + n - k) % n);
        if (ring_dist <= 2u) { continue; }
        // Allow cleavage furrow vertices to approach their opposite cleavage partner cleanly!
        if (is_pinch_vert && c.alive == 2u) {
            let j_da = min((j + n - c.pinch_a) % n, (c.pinch_a + n - j) % n);
            let j_db = min((j + n - c.pinch_b) % n, (c.pinch_b + n - j) % n);
            if (j_da <= 2u || j_db <= 2u) { continue; }
        }
        let pj = verts_in[base_v + j].pos;
        let diff = v.pos - pj;
        let d2 = dot(diff, diff);
        if (d2 > 1e-5 && d2 < self_min_d2) {
            let d = sqrt(d2);
            let push = (self_min_d - d) / self_min_d;
            force += (diff / d) * (push * 18.0);
        }
    }

    // 6. Inter-cell soft-body steric contact & cadherin adhesion via spatial hash grid
    let gx0 = clamp(i32(floor((v.pos.x / params.world_size) * f32(params.grid_dim))), 0, i32(params.grid_dim) - 1);
    let gy0 = clamp(i32(floor((v.pos.y / params.world_size) * f32(params.grid_dim))), 0, i32(params.grid_dim) - 1);

    let adh_self = c.dna_mech.x * params.adhesion_scale;
    var best_adh_vid = INVALID_ID;
    var best_adh_d2 = 30.0; // max adhesion capture radius^2 (~5.5 units)
    var best_contact_cid = INVALID_ID;
    var best_contact_d2 = 24.0;

    let steric_r = 2.15;
    let steric_r2 = steric_r * steric_r;

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        let gy = gy0 + dy;
        if (gy < 0 || gy >= i32(params.grid_dim)) { continue; }
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let gx = gx0 + dx;
            if (gx < 0 || gx >= i32(params.grid_dim)) { continue; }
            let b = u32(gy) * params.grid_dim + u32(gx);
            let cnt = min(vert_counts[b], BUCKET_CAP);
            for (var s = 0u; s < cnt; s = s + 1u) {
                let ovid = vert_items[b * BUCKET_CAP + s];
                let ov = verts_in[ovid];
                if (ov.cell_id == cid || ov.cell_id >= MAX_CELLS) { continue; }

                // Exact vertex-to-neighbor-edge contact prevents membranes from EVER crossing each other!
                let oc = cells[ov.cell_id];
                let on = max(oc.ring_n, 1u);
                let ov_next = verts_in[ov.cell_id * MAX_VERTS + ((ov.local_idx + 1u) % on)];
                let seg = ov_next.pos - ov.pos;
                let seg2 = dot(seg, seg);
                var seg_t = 0.0;
                if (seg2 > 1e-5) {
                    seg_t = clamp(dot(v.pos - ov.pos, seg) / seg2, 0.0, 1.0);
                }
                let closest_p = ov.pos + seg * seg_t;
                let diff = v.pos - closest_p;
                let d2 = dot(diff, diff);
                if (d2 > 34.0 || d2 < 1e-6) { continue; }

                let d = sqrt(d2);
                let dir = diff / d;

                // Exact local outward normal of neighbor's membrane edge (100% valid for elongated & concave cells!)
                let edge_n = normalize(ov.normal + ov_next.normal + vec2<f32>(1e-4, 0.0));
                let signed_d = dot(diff, edge_n);
                let penetrated = (signed_d < 0.0) && (d < 4.5);

                if (d2 < best_contact_d2) {
                    best_contact_d2 = d2;
                    best_contact_cid = ov.cell_id;
                }

                // Soft-body membrane-to-membrane steric contact (creates REAL flat tissue walls without taffy stretching!)
                if (penetrated) {
                    let push = clamp(12.0 + abs(signed_d) * 16.0, 12.0, 26.0);
                    force += edge_n * push;
                    force += (ov.vel - v.vel) * 0.45;
                } else if (d2 < steric_r2) {
                    let overlap = (steric_r - d) / steric_r;
                    force += dir * (overlap * 26.0);
                    force += (ov.vel - v.vel) * (0.42 * overlap);
                } else {
                    // Emergent cadherin adhesion strictly outside steric wall!
                    let adh_pair = sqrt(max(0.0, adh_self * oc.dna_mech.x * params.adhesion_scale));
                    let kin_mul = select(0.55, 1.2, oc.lineage_id == c.lineage_id);
                    if (adh_pair * kin_mul > 0.22 && d < 5.0) {
                        let pull_str = (adh_pair * kin_mul - 0.18) * 7.2;
                        let eq_gap = 2.25;
                        force -= dir * ((d - eq_gap) * pull_str);
                        if (d2 < best_adh_d2) {
                            best_adh_d2 = d2;
                            best_adh_vid = ovid;
                        }
                    }
                }
            }
        }
    }

    // 7. Read & clear internal cytoskeletal fiber + internal particle impact impulses (Newton's 3rd law!)
    let imp_x = atomicExchange(&vert_impulse[vid * 2u], 0);
    let imp_y = atomicExchange(&vert_impulse[vid * 2u + 1u], 0);
    let internal_f = clamp(vec2<f32>(f32(imp_x), f32(imp_y)) * (1.0 / 256.0), vec2<f32>(-18.0), vec2<f32>(18.0));
    force += internal_f;

    // 8. Thermal Brownian membrane undulation (subtle live microscopic flicker)
    let seed = vid * 747796405u + params.tick * 2891336453u;
    let brownian = vec2<f32>(rand_signed(seed), rand_signed(seed ^ 0xA5A5A5A5u)) * (0.85 * (1.25 - 0.55 * stiff));
    force += brownian;

    // 9. Interactive vortex pipette tool
    if (params.brush_mode == 1u) {
        let to_b = v.pos - params.brush_pos_rad_str.xy;
        let bd = length(to_b);
        let br = max(params.brush_pos_rad_str.z, 12.0);
        if (bd < br && bd > 1.0) {
            let tang = vec2<f32>(-to_b.y, to_b.x) / bd;
            let fall = (1.0 - bd / br);
            force += tang * (fall * params.brush_pos_rad_str.w * 18.0);
        }
    }

    // Gentle curved meniscus cushion near the glass Petri wall so cells stay in open water
    let dish_c = vec2<f32>(params.world_size * 0.5);
    let rel_wall = v.pos - dish_c;
    let dist_wall = length(rel_wall);
    let cushion_r = params.dish_radius - 36.0;
    if (dist_wall > cushion_r && dist_wall > 1.0) {
        let wn = rel_wall / dist_wall;
        let depth = (dist_wall - cushion_r) / 36.0;
        force -= wn * (depth * depth * 16.0);
    }

    // 10. Couple to 2D incompressible micro-fluid + overdamped low-Reynolds Stokes drag
    let u_fluid = sample_fluid(v.pos);
    let rel_v = v.vel - u_fluid;
    force -= rel_v * params.fluid_drag;

    // Inject equal-and-opposite viscous reaction wake into the surrounding water!
    if (length(internal_f) > 0.25) {
        inject_fluid(v.pos, -internal_f * 0.14);
    }

    // Integrate with velocity clamp for numerical rock-solid stability
    var new_vel = v.vel + force * params.dt;
    let max_spd = 14.0;
    let spd = length(new_vel);
    if (spd > max_spd) {
        new_vel = new_vel * (max_spd / spd);
    }
    var new_pos = v.pos + new_vel * params.dt;

    // 11. Circular borosilicate glass Petri dish containment (no-slip wall!)
    let cl = clamp_inside_dish(new_pos, new_vel, 3.0, params);
    v.pos = cl.xy;
    v.vel = cl.zw;
    v.adhesion_partner = best_adh_vid;
    v.contact_cell = best_contact_cid;

    verts_out[vid] = v;
}
