// True-Scale 7.82 um Deformable Lipid-Spectrin Membrane Dynamics:
// - Still blood drop by default (currents OFF!): subtle Brownian jostling, 1-30 Hz spectrin flicker, Rouleaux stacking!
// - Exact non-circular neighbor-edge flattening, osmotic pressure, crenation, and HbS sickle rod bending!

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> cells: array<RbcCell>;
@group(0) @binding(2) var<storage, read> verts_in: array<MembraneVert>;
@group(0) @binding(3) var<storage, read_write> verts_out: array<MembraneVert>;
@group(0) @binding(4) var<storage, read> v_counts: array<u32>;
@group(0) @binding(5) var<storage, read> v_items: array<u32>;
@group(0) @binding(6) var<storage, read> fluid_vel: array<vec4<f32>>;

fn fluid_idx(ix: i32, iy: i32, res: i32) -> u32 {
    let wx = ((ix % res) + res) % res;
    let wy = ((iy % res) + res) % res;
    return u32(wy) * u32(res) + u32(wx);
}

fn sample_fluid(pos: vec2<f32>) -> vec2<f32> {
    let res = i32(params.fluid_res);
    let f = (wrap_patch(pos, params.patch_um) / params.patch_um) * f32(res) - vec2<f32>(0.5);
    let x0 = i32(floor(f.x));
    let y0 = i32(floor(f.y));
    let fx = f.x - f32(x0);
    let fy = f.y - f32(y0);
    let v00 = fluid_vel[fluid_idx(x0, y0, res)].xy;
    let v10 = fluid_vel[fluid_idx(x0 + 1, y0, res)].xy;
    let v01 = fluid_vel[fluid_idx(x0, y0 + 1, res)].xy;
    let v11 = fluid_vel[fluid_idx(x0 + 1, y0 + 1, res)].xy;
    return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let vid = gid.x;
    if (vid >= params.rbc_count * MAX_VERTS) { return; }

    var v = verts_in[vid];
    if (v.cell_id >= MAX_CELLS) {
        verts_out[vid] = v;
        return;
    }

    let cid = v.cell_id;
    let c = cells[cid];
    let sz = params.patch_um;

    if (c.alive != 1u || v.local_idx >= c.ring_n) {
        if (c.alive == 2u && v.local_idx < c.ring_n) {
            let uf = sample_fluid(v.pos);
            v.vel = mix(v.vel, uf, 0.25);
            v.pos = wrap_patch(v.pos + v.vel * params.dt, sz);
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
    let k_edge = 36.0;
    let d_prev = wrap_delta(vm.pos - v.pos, sz);
    let l_prev = length(d_prev);
    if (l_prev > 1e-4) {
        force += (d_prev / l_prev) * ((l_prev - v.rest_len) * k_edge);
        force += (vm.vel - v.vel) * 0.55;
    }
    let d_next = wrap_delta(vp.pos - v.pos, sz);
    let l_next = length(d_next);
    if (l_next > 1e-4) {
        force += (d_next / l_next) * ((l_next - v.rest_len) * k_edge);
        force += (vp.vel - v.vel) * 0.55;
    }

    // 2. Spectrin-actin bending stiffness
    let spec_stiff = clamp(c.traits.x * params.spectrin_scale, 0.25, 2.4);
    let p_m = v.pos + d_prev;
    let p_p = v.pos + d_next;
    let mid_nb = 0.5 * (p_m + p_p);
    let sagitta = 0.5 * length(p_p - p_m) * tan(PI / f32(n));
    let smooth_t = mid_nb + v.normal * sagitta;
    let bend_mod = 1.0 - c.physio.w * 0.55;
    force += (smooth_t - v.pos) * ((14.0 + spec_stiff * 18.0) * bend_mod);

    // 3. Real Osmotic Pressure
    let area_err = clamp((c.target_area - c.area) / max(c.target_area, 8.0), -0.8, 1.5);
    force += v.normal * (area_err * (20.0 + spec_stiff * 6.0));

    // 4. Hypertonic / ATP-depleted Echinocyte Crenation spicules
    let cren = c.geom.y;
    if (cren > 0.02) {
        let spicule = sin(f32(k) * (TAU * 8.0 / f32(n)) + v.flicker_phase);
        force += v.normal * (spicule * cren * 7.5);
    }

    // 5. Emergent HbS Sickle-Cell Internal Fiber Polymerization Distortion!
    let sickle = c.physio.w;
    if (sickle > 0.04) {
        let rel_c = wrap_delta(v.pos - c.centroid, sz);
        let maj = c.shape.xy;
        let min_ax = vec2<f32>(-maj.y, maj.x);
        let ax = dot(rel_c, maj);
        let lat = dot(rel_c, min_ax);
        // Rigid polymerized deoxy-HbS bundles push poles apart & curve the membrane into a classic sickle/crescent!
        let pole_push = sign(ax) * smoothstep(0.5, 3.2, abs(ax)) * 9.5 * sickle;
        let crescent_bend = (ax * ax * 0.24 - 1.4) * 2.2 * sickle;
        force += maj * pole_push + min_ax * (crescent_bend - lat * 1.6 * sickle);
    }

    // 6. 1-30 Hz ATP-Driven + Thermal Spectrin Membrane Flickering (40-90 nm live shimmer!)
    let seed = vid * 747796405u + params.tick * 2891336453u;
    let atp_flick = (0.35 + c.physio.y * 0.95) * params.brownian_temp;
    let wave_f = sin(params.time * 14.0 + f32(k) * 1.15 + v.flicker_phase) * 0.45
               + rand_signed(seed) * 0.55;
    force += v.normal * (wave_f * 1.15 * atp_flick);

    // 7. Intra-cell self-avoidance
    let self_min = v.rest_len * 1.45;
    let self_min2 = self_min * self_min;
    for (var j = 0u; j < n; j = j + 1u) {
        let rd = min((k + n - j) % n, (j + n - k) % n);
        if (rd <= 2u) { continue; }
        let diff = wrap_delta(v.pos - verts_in[base_v + j].pos, sz);
        let d2 = dot(diff, diff);
        if (d2 > 1e-5 && d2 < self_min2) {
            let d = sqrt(d2);
            force += (diff / d) * (((self_min - d) / self_min) * 22.0);
        }
    }

    // 8. Inter-RBC exact edge-segment soft-body contact & Fibrinogen Rouleaux stacking!
    let gx0 = i32(floor((wrap_patch(v.pos, sz).x / sz) * f32(VGRID_DIM)));
    let gy0 = i32(floor((wrap_patch(v.pos, sz).y / sz) * f32(VGRID_DIM)));
    let gd = i32(VGRID_DIM);

    let steric_r = 0.85;
    let steric_r2 = steric_r * steric_r;
    var best_adh = INVALID_ID;
    var best_adh_d2 = 2.0;
    var adh_force = vec2<f32>(0.0);

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        let gy = ((gy0 + dy) % gd + gd) % gd;
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let gx = ((gx0 + dx) % gd + gd) % gd;
            let b = u32(gy) * VGRID_DIM + u32(gx);
            let cnt = min(v_counts[b], VBUCKET_CAP);
            for (var s = 0u; s < cnt; s = s + 1u) {
                let ovid = v_items[b * VBUCKET_CAP + s];
                let ov = verts_in[ovid];
                if (ov.cell_id == cid || ov.cell_id >= MAX_CELLS) { continue; }

                let oc = cells[ov.cell_id];
                let on = max(oc.ring_n, 1u);
                let ov_next = verts_in[ov.cell_id * MAX_VERTS + ((ov.local_idx + 1u) % on)];
                let seg = wrap_delta(ov_next.pos - ov.pos, sz);
                let seg2 = dot(seg, seg);
                let rel_v = wrap_delta(v.pos - ov.pos, sz);
                let seg_t = select(0.0, clamp(dot(rel_v, seg) / seg2, 0.0, 1.0), seg2 > 1e-5);
                let closest_rel = seg * seg_t;
                let diff = rel_v - closest_rel;
                let d2 = dot(diff, diff);
                if (d2 > 3.2 || d2 < 1e-6) { continue; }

                let d = sqrt(d2);
                let dir = diff / d;
                let edge_n = normalize(ov.normal + ov_next.normal + vec2<f32>(1e-4, 0.0));
                let signed_d = dot(diff, edge_n);
                let penetrated = (signed_d < 0.0) && (d < 2.0);

                if (penetrated) {
                    force += edge_n * clamp(18.0 + abs(signed_d) * 26.0, 18.0, 36.0);
                    force += (ov.vel - v.vel) * 0.5;
                } else if (d2 < steric_r2) {
                    let overlap = (steric_r - d) / steric_r;
                    let zeta = 0.78 + 0.22 * c.traits.z;
                    force += dir * (overlap * 34.0 * zeta);
                    force += (ov.vel - v.vel) * (0.48 * overlap);
                } else if (params.fibrinogen > 0.15 && d < 1.38 && dot(v.normal, -edge_n) > 0.35) {
                    // Broad face-to-face fibrinogen bridging (Rouleaux) — never pinches sideways into sharp beaks!
                    let net_stick = max(0.0, params.fibrinogen - 0.22 * c.traits.z);
                    if (net_stick > 0.05) {
                        let eq_gap = 0.90;
                        adh_force -= dir * ((d - eq_gap) * net_stick * 2.1);
                        adh_force += (ov.vel - v.vel) * (0.14 * net_stick);
                        if (d2 < best_adh_d2) {
                            best_adh_d2 = d2;
                            best_adh = ovid;
                        }
                    }
                }
            }
        }
    }
    let adh_len = length(adh_force);
    if (adh_len > 6.5) { adh_force *= (6.5 / adh_len); }
    force += adh_force;

    // 9. Overdamped Stokes plasma drag + subtle thermal Brownian center-of-mass jostling
    let u_fluid = sample_fluid(v.pos);
    force -= (v.vel - u_fluid) * 7.2;
    let br_cell = vec2<f32>(
        rand_signed(cid * 977u + params.tick * 131u),
        rand_signed(cid * 613u + params.tick * 257u)
    ) * (1.25 * params.brownian_temp);
    force += br_cell;

    var new_vel = v.vel + force * params.dt;
    let spd = length(new_vel);
    if (spd > 35.0) { new_vel *= (35.0 / spd); }

    v.pos = wrap_patch(v.pos + new_vel * params.dt, sz);
    v.vel = new_vel;
    v.adhesion_partner = best_adh;
    verts_out[vid] = v;
}
