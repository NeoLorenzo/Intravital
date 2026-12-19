// Deformable Lipid-Bilayer + Spectrin-Actin RBC Membrane Dynamics:
// - Lipid edge springs, spectrin bending stiffness, osmotic pressure, hypertonic crenation waves
// - Exact non-circular neighbor-edge soft contact flattening & fibrinogen Rouleaux stacking
// - Internal crowded hemoglobin & HbS fiber impulses + circular Petri dish fluid coupling

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> cells: array<RbcCell>;
@group(0) @binding(2) var<storage, read> verts_in: array<MembraneVert>;
@group(0) @binding(3) var<storage, read_write> verts_out: array<MembraneVert>;
@group(0) @binding(4) var<storage, read> v_counts: array<u32>;
@group(0) @binding(5) var<storage, read> v_items: array<u32>;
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
    if (c.alive != 1u || v.local_idx >= c.ring_n) {
        // Ghost membrane after hemolysis drifts passively with the circular fluid
        if (c.alive == 2u && v.local_idx < c.ring_n) {
            let u_f = sample_fluid(v.pos);
            v.vel = mix(v.vel, u_f, 0.25);
            let cl = clamp_inside_dish(v.pos + v.vel * params.dt, v.vel, 4.0, params);
            v.pos = cl.xy;
            v.vel = cl.zw;
        }
        v.adhesion_partner = INVALID_ID;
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

    // 1. Lipid bilayer edge tension springs
    let k_edge = 24.0;
    let d_prev = vm.pos - v.pos;
    let l_prev = length(d_prev);
    if (l_prev > 1e-4) {
        force += (d_prev / l_prev) * ((l_prev - v.rest_len) * k_edge);
        force += (vm.vel - v.vel) * 0.52;
    }
    let d_next = vp.pos - v.pos;
    let l_next = length(d_next);
    if (l_next > 1e-4) {
        force += (d_next / l_next) * ((l_next - v.rest_len) * k_edge);
        force += (vp.vel - v.vel) * 0.52;
    }

    // 2. Spectrin-Actin elastic bending stiffness (smooth healthy discocyte vs fragile or rigid!)
    let spec_stiff = clamp(c.traits.x * params.spectrin_scale, 0.2, 2.5);
    let mid_nb = 0.5 * (vm.pos + vp.pos);
    let chord = vp.pos - vm.pos;
    let sagitta = 0.5 * length(chord) * tan(PI / f32(n));
    let smooth_target = mid_nb + v.normal * sagitta;
    // Slightly softer bending during sickling so internal HbS fibers can physically warp the cell!
    let bend_mod = 1.0 - c.physio.w * 0.55;
    force += (smooth_target - v.pos) * ((4.2 + spec_stiff * 7.8) * bend_mod);

    // 3. Hypertonic / ATP-depleted Echinocyte Crenation (real spiky/scalloped membrane buckling!)
    let cren = c.geom.z;
    if (cren > 0.02) {
        let spicule = sin(f32(k) * (TAU * 9.0 / f32(n)) + v.flicker_phase);
        force += v.normal * (spicule * cren * 8.5);
    }

    // 4. Van 't Hoff Osmotic Pressure along outward normal
    let area_err = clamp((c.target_area - c.area) / max(c.target_area, 40.0), -0.8, 1.5);
    force += v.normal * (area_err * (15.0 + spec_stiff * 5.0));

    // 5. Intra-cell non-adjacent self-avoidance (prevents membrane folding/crossing!)
    let self_min = v.rest_len * 1.55;
    let self_min2 = self_min * self_min;
    for (var j = 0u; j < n; j = j + 1u) {
        let rdist = min((k + n - j) % n, (j + n - k) % n);
        if (rdist <= 2u) { continue; }
        let diff = v.pos - verts_in[base_v + j].pos;
        let d2 = dot(diff, diff);
        if (d2 > 1e-5 && d2 < self_min2) {
            let d = sqrt(d2);
            force += (diff / d) * (((self_min - d) / self_min) * 20.0);
        }
    }

    // 6. Inter-RBC exact edge-segment soft-body contact, Sialic Zeta repulsion & Fibrinogen Rouleaux!
    let gx0 = clamp(i32(floor((v.pos.x / params.world_size) * f32(VGRID_DIM))), 0, i32(VGRID_DIM) - 1);
    let gy0 = clamp(i32(floor((v.pos.y / params.world_size) * f32(VGRID_DIM))), 0, i32(VGRID_DIM) - 1);

    let steric_r = 2.05;
    let steric_r2 = steric_r * steric_r;
    var best_adh_vid = INVALID_ID;
    var best_adh_d2 = 22.0;

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        let gy = gy0 + dy;
        if (gy < 0 || gy >= i32(VGRID_DIM)) { continue; }
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let gx = gx0 + dx;
            if (gx < 0 || gx >= i32(VGRID_DIM)) { continue; }
            let b = u32(gy) * VGRID_DIM + u32(gx);
            let cnt = min(v_counts[b], VBUCKET_CAP);
            for (var s = 0u; s < cnt; s = s + 1u) {
                let ovid = v_items[b * VBUCKET_CAP + s];
                let ov = verts_in[ovid];
                if (ov.cell_id == cid || ov.cell_id >= MAX_CELLS) { continue; }

                let oc = cells[ov.cell_id];
                let on = max(oc.ring_n, 1u);
                let ov_next = verts_in[ov.cell_id * MAX_VERTS + ((ov.local_idx + 1u) % on)];
                let seg = ov_next.pos - ov.pos;
                let seg2 = dot(seg, seg);
                let seg_t = select(0.0, clamp(dot(v.pos - ov.pos, seg) / seg2, 0.0, 1.0), seg2 > 1e-5);
                let closest_p = ov.pos + seg * seg_t;
                let diff = v.pos - closest_p;
                let d2 = dot(diff, diff);
                if (d2 > 26.0 || d2 < 1e-6) { continue; }

                let d = sqrt(d2);
                let dir = diff / d;
                let edge_n = normalize(ov.normal + ov_next.normal + vec2<f32>(1e-4, 0.0));
                let signed_d = dot(diff, edge_n);
                let penetrated = (signed_d < 0.0) && (d < 4.5);

                if (penetrated) {
                    force += edge_n * clamp(14.0 + abs(signed_d) * 18.0, 14.0, 28.0);
                    force += (ov.vel - v.vel) * 0.45;
                } else if (d2 < steric_r2) {
                    let overlap = (steric_r - d) / steric_r;
                    // Sialic acid zeta potential modulates short-range electrostatic repulsion
                    let zeta = 0.75 + 0.25 * c.traits.z;
                    force += dir * (overlap * 28.0 * zeta);
                    force += (ov.vel - v.vel) * (0.45 * overlap);
                } else if (params.fibrinogen > 0.05 && d < 4.6) {
                    // Fibrinogen-depletion Rouleaux attraction (stronger when membranes face each other smoothly!)
                    let net_stick = max(0.0, params.fibrinogen - 0.18 * c.traits.z);
                    if (net_stick > 0.05) {
                        let eq_gap = 2.18;
                        force -= dir * ((d - eq_gap) * net_stick * 5.2);
                        force += (ov.vel - v.vel) * (0.18 * net_stick);
                        if (d2 < best_adh_d2) {
                            best_adh_d2 = d2;
                            best_adh_vid = ovid;
                        }
                    }
                }
            }
        }
    }

    // 7. Read & clear impulses from crowded internal Hemoglobin, HbS rods & flickering Spectrin nodes!
    let imp_x = atomicExchange(&vert_impulse[vid * 2u], 0);
    let imp_y = atomicExchange(&vert_impulse[vid * 2u + 1u], 0);
    let internal_f = clamp(vec2<f32>(f32(imp_x), f32(imp_y)) * (1.0 / 256.0), vec2<f32>(-20.0), vec2<f32>(20.0));
    force += internal_f;

    // 8. Thermal membrane undulation flicker
    let seed = vid * 747796405u + params.tick * 2891336453u;
    let flick_amp = (0.45 + c.shape.w * 0.75) * params.brownian_temp;
    force += v.normal * (rand_signed(seed) * flick_amp);

    // 9. Gentle curved glass wall meniscus cushion
    let dish_c = vec2<f32>(params.world_size * 0.5);
    let rel_w = v.pos - dish_c;
    let dist_w = length(rel_w);
    let cush_r = params.dish_radius - 26.0;
    if (dist_w > cush_r && dist_w > 1.0) {
        let depth = (dist_w - cush_r) / 26.0;
        force -= (rel_w / dist_w) * (depth * depth * 18.0);
    }

    // 10. Couple to circular Petri dish 2D plasma fluid + Stokes viscous drag
    let u_fluid = sample_fluid(v.pos);
    let rel_v = v.vel - u_fluid;
    force -= rel_v * params.fluid_drag;

    // Two-way fluid coupling: flexing RBCs push gentle viscous wakes back into plasma!
    if (length(rel_v) > 0.5) {
        inject_fluid(v.pos, rel_v * 0.08);
    }

    var new_vel = v.vel + force * params.dt;
    let max_spd = 26.0;
    let spd = length(new_vel);
    if (spd > max_spd) { new_vel *= (max_spd / spd); }
    let cl = clamp_inside_dish(v.pos + new_vel * params.dt, new_vel, 3.0, params);

    v.pos = cl.xy;
    v.vel = cl.zw;
    v.adhesion_partner = best_adh_vid;
    verts_out[vid] = v;
}
