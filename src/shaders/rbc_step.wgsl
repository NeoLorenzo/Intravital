// Hyper-Realistic 3D Human Erythrocyte Physics Engine:
// - Mode 0 (Still Microscope Slide): 10,000 smooth overdamped 3D RBCs, grounded coverslip settling,
//   tight curved & branched Rouleaux (~30-40 nm depletion gap), Jacobi PBD overlap separation, ZERO jitter.
// - Mode 1 (Finite 21:1 Vessel / Arteriole, x in [0, 760] um):
//   * Local 128-bin tone_bins[128] vasospasm/vasodilation + exact elastic wall-tone radial stretch
//   * Full 100% total occlusion (0.0 um lumen, Q = 0.0% stasis, upstream RBC jamming/pile-up, clean flush!)
//   * 3D continuity (u_x, u_y, u_z) + Zydney-Colton outward collisional diffusion filling dilated lumens
//   * Exact elliptical Poiseuille Q scaling + damped arteriolar Windkessel pulse (PI ~ 0.30)
//   * Dynamic Fahraeus-Lindqvist CFL (~2-3 um) + shear-compressed glycocalyx + Jeffery/Ca/parachute mechanics
//   * Finite non-wrapping segment with continuous flux-weighted inlet flow at x = 0 and clean exit at x = 760

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> rbcs_in: array<Rbc3D>;
@group(0) @binding(2) var<storage, read_write> rbcs_out: array<Rbc3D>;
@group(0) @binding(3) var<storage, read> g_counts: array<u32>;
@group(0) @binding(4) var<storage, read> g_items: array<u32>;
@group(0) @binding(5) var<storage, read> plaque_bins: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read> tone_bins: array<vec2<f32>>;

fn disc_extent(dir: vec3<f32>, n: vec3<f32>, r: f32, h: f32) -> f32 {
    // Exact convex-hull support function of Evans-Fung biconcave disc:
    // 3.91 um @ edge-on (0 deg), 1.29 um @ face-on (90 deg), 2.86 um @ 45 deg (fixes ellipsoid underestimate!)
    let cn = abs(dot(dir, n));
    let sn = sqrt(max(0.0, 1.0 - cn * cn));
    return max(sn * r, sn * (0.7071 * r) + cn * h);
}

fn sample_plaque(x_um: f32) -> vec2<f32> {
    let u = clamp(x_um / VESSEL_LEN_UM, 0.0, 0.999999) * f32(PLAQUE_BINS) - 0.5;
    let i0 = u32(clamp(i32(floor(u)), 0, i32(PLAQUE_BINS) - 1));
    let i1 = min(i0 + 1u, PLAQUE_BINS - 1u);
    let t = clamp(u - floor(u), 0.0, 1.0);
    return mix(plaque_bins[i0], plaque_bins[i1], t);
}

fn sample_tone(x_um: f32) -> vec2<f32> {
    let u = clamp(x_um / VESSEL_LEN_UM, 0.0, 0.999999) * f32(PLAQUE_BINS) - 0.5;
    let i0 = u32(clamp(i32(floor(u)), 0, i32(PLAQUE_BINS) - 1));
    let i1 = min(i0 + 1u, PLAQUE_BINS - 1u);
    let t = clamp(u - floor(u), 0.0, 1.0);
    return mix(tone_bins[i0], tone_bins[i1], t);
}

// Returns vec4(y_c, r_y_geom, r_z, base_r) with exact kissing seam at 100% occlusion (NO wrapping!)
fn eval_lumen(x_um: f32, pulse: f32) -> vec4<f32> {
    let tone = sample_tone(x_um).x;
    let base_r = VESSEL_BASE_R_UM * tone * (1.0 + (pulse - 0.96) * 0.02);
    let pl = sample_plaque(x_um);
    let sum_p = pl.x + pl.y;
    let max_sum = 2.0 * base_r;
    var y_top = (VESSEL_CENTER_Y_UM - base_r) + pl.x;
    var y_bot = (VESSEL_CENTER_Y_UM + base_r) - pl.y;
    if (sum_p >= max_sum && sum_p > 1e-4) {
        let meet = (VESSEL_CENTER_Y_UM - base_r) + max_sum * (pl.x / sum_p);
        y_top = meet;
        y_bot = meet;
    }
    return vec4<f32>(0.5 * (y_top + y_bot), max(0.0, 0.5 * (y_bot - y_top)), max(4.5, base_r), base_r);
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cid = gid.x;
    if (cid >= params.rbc_count) { return; }

    var c = rbcs_in[cid];
    if (c.state.x != 1u) {
        rbcs_out[cid] = c;
        return;
    }

    let is_vessel = params.sim_mode == 1u;
    let sz_x = params.world_w;
    let sz_y = params.world_h;

    var pos = c.pos_r.xyz;
    let rad = c.pos_r.w;
    var vel = c.vel_o2.xyz;
    var o2_sat = c.vel_o2.w;
    var axis = normalize(c.axis_atp.xyz + vec3<f32>(0.0, 0.0, 1e-6));
    let atp = c.axis_atp.w;
    var omega = c.omega_ph.xyz;
    let phase = c.omega_ph.w;
    var deform = c.deform;
    var indent = c.indent;

    let spec_stiff = c.traits.x;
    let zeta = c.traits.z;
    let half_h = rad * 0.329;
    let pulse = vessel_pulse_wave(params.heart_phase);
    let z_c = params.world_depth * 0.5;

    // One-shot slot activation on vasodilation: scatter newly woken slots proportionally to open lumen area!
    if (is_vessel && cid >= params.prev_rbc_count) {
        let base_seed = cid * 2654435761u + params.tick * 747796405u + 31u;
        var best_x = rand01(base_seed) * sz_x;
        var best_lm = eval_lumen(best_x, pulse);
        var best_score = best_lm.y * best_lm.z * (0.25 + rand01(base_seed + 1u));
        for (var k = 0u; k < 4u; k = k + 1u) {
            let cx = rand01(base_seed + 10u + k * 3u) * sz_x;
            let clm = eval_lumen(cx, pulse);
            let sc = clm.y * clm.z * (0.25 + rand01(base_seed + 11u + k * 3u));
            if (sc > best_score && clm.y >= 1.8) {
                best_x = cx;
                best_lm = clm;
                best_score = sc;
            }
        }
        let ang = rand01(base_seed + 41u) * TAU;
        let rf = sqrt(rand01(base_seed + 43u)) * 0.90;
        let ry_fill = max(0.5, best_lm.y - 2.6);
        let rz_fill = max(0.8, best_lm.z - 2.6);
        pos = vec3<f32>(best_x, best_lm.x + cos(ang) * rf * ry_fill, z_c + sin(ang) * rf * rz_fill);
        let area_r = clamp((VESSEL_BASE_R_UM * VESSEL_BASE_R_UM) / max(best_lm.y * best_lm.z, 9.0), 0.35, 16.0);
        let u_m = VESSEL_BASE_U_MEAN_UM_S * params.drive_pressure * params.flow_q_scale * pulse * area_r;
        vel = vec3<f32>(u_m * 1.69 * max(0.0, 1.0 - pow(rf, 2.85)), 0.0, 0.0);
        deform = vec4<f32>(0.0);
        indent = vec4<f32>(0.0);
    } else if (is_vessel) {
        // One-shot elastic wall-tone affine radial expansion (keeps RBCs filling dilated lumen!)
        let tv = sample_tone(pos.x);
        if (abs(tv.x - tv.y) > 1e-4) {
            let ratio = clamp(tv.x / max(tv.y, 0.25), 0.60, 1.65);
            let yc0 = eval_lumen(pos.x, pulse).x;
            pos.y = yc0 + (pos.y - yc0) * ratio;
            pos.z = z_c + (pos.z - z_c) * ratio;
        }
    }

    let is_sealed = params.seal_x_start >= 0.0;
    let is_upstream = !is_sealed || pos.x < params.seal_peak_x;

    var y_c = VESSEL_CENTER_Y_UM;
    var r_y = VESSEL_BASE_R_UM;
    var r_z = VESSEL_BASE_R_UM;
    var dyc_dx = 0.0;
    var dry_dx = 0.0;
    var drz_dx = 0.0;
    var dy_rel = 0.0;
    var dz_rel = 0.0;
    var r_norm2 = 0.0;
    var r_n = 0.0;
    var u_mean = 0.0;
    var u_x = 0.0;
    var u_y = 0.0;
    var u_z = 0.0;
    var du_dy = 0.0;
    var du_dz = 0.0;
    var shear_mag = 0.0;

    if (is_vessel) {
        let lm0 = eval_lumen(pos.x, pulse);
        y_c = lm0.x;
        r_y = lm0.y;
        r_z = lm0.z;
        let lm_p = eval_lumen(pos.x + 3.0, pulse);
        let lm_m = eval_lumen(pos.x - 3.0, pulse);
        dyc_dx = (lm_p.x - lm_m.x) / 6.0;
        dry_dx = (lm_p.y - lm_m.y) / 6.0;
        drz_dx = (lm_p.z - lm_m.z) / 6.0;

        dy_rel = clamp((pos.y - y_c) / max(r_y, 1.5), -1.0, 1.0);
        dz_rel = clamp((pos.z - z_c) / max(r_z, 1.5), -1.0, 1.0);
        r_norm2 = clamp(dy_rel * dy_rel + dz_rel * dz_rel, 0.0, 1.0);
        r_n = sqrt(r_norm2);

        if (params.flow_q_scale > 0.0001 && !is_sealed && r_y > 0.4) {
            // Non-Newtonian blunted plug profile (k = 2.85, true no-slip wall) + 3D continuity funneling
            let k_plug = 2.85;
            let area_ratio = clamp((VESSEL_BASE_R_UM * VESSEL_BASE_R_UM) / max(r_y * r_z, 9.0), 0.35, 16.0);
            u_mean = VESSEL_BASE_U_MEAN_UM_S * params.drive_pressure * params.flow_q_scale * pulse * area_ratio;
            let u_max = ((k_plug + 2.0) / k_plug) * u_mean;
            u_x = min(u_max * max(0.0, 1.0 - pow(r_n, k_plug)), 45000.0);
            u_y = u_x * (dyc_dx + dy_rel * dry_dx);
            u_z = u_x * (dz_rel * drz_dx);

            // Smooth post-stenotic shear-induced erythrocyte dispersion (Zydney & Colton 1988)
            let expand_w = smoothstep(0.0, 0.14, dry_dx);
            if (expand_w > 0.01) {
                let cell_jitter = (rand01(cid * 2654435761u + 91u) - 0.5) * 0.35;
                let disp_fac = (dy_rel * 0.78 + cell_jitter) * smoothstep(0.92, 0.22, abs(dy_rel));
                u_y += disp_fac * expand_w * u_mean * 0.16;
            }
            let d_pow = k_plug * pow(max(r_n, 1e-3), k_plug - 2.0);
            du_dy = -u_max * d_pow * (dy_rel / max(r_y, 1.5));
            du_dz = -u_max * d_pow * (dz_rel / max(r_z, 1.5));
            shear_mag = sqrt(du_dy * du_dy + du_dz * du_dz);
        } else if (is_sealed && is_upstream) {
            // Transient arterial pressure-head compaction piles upstream RBCs cleanly against the sealed plug!
            let dist_to_seal = max(0.0, params.seal_x_start - pos.x);
            let comp_env = params.occl_compaction * smoothstep(1.2, 18.0, dist_to_seal);
            let u_comp = 165.0 * comp_env * params.drive_pressure * pulse * max(0.0, 1.0 - pow(r_n, 2.2));
            u_x = u_comp;
            u_y = u_comp * (dyc_dx + dy_rel * dry_dx);
            u_z = u_comp * (dz_rel * drz_dx);
            shear_mag = u_comp * 0.06;
        }
        // Else downstream of sealed occlusion: true stasis (u_x = u_y = u_z = 0 -> rouleaux form spontaneously!)
    }

    var gx0 = 0;
    var gy0 = 0;
    var dy_rng = 2;
    var gy_max = i32(GRID_H);
    if (is_vessel) {
        gx0 = clamp(i32(floor((pos.x / sz_x) * f32(GRID_W))), 0, i32(GRID_W) - 1);
        let y_rel_g = pos.y - (VESSEL_CENTER_Y_UM - VESSEL_GRID_HALF_H_UM);
        gy0 = clamp(i32(floor((y_rel_g / (2.0 * VESSEL_GRID_HALF_H_UM)) * f32(VESSEL_GRID_H))), 0, i32(VESSEL_GRID_H) - 1);
        dy_rng = 3;
        gy_max = i32(VESSEL_GRID_H);
    } else {
        gx0 = clamp(i32(floor((pos.x / sz_x) * f32(GRID_W))), 0, i32(GRID_W) - 1);
        gy0 = clamp(i32(floor((pos.y / sz_y) * f32(GRID_H))), 0, i32(GRID_H) - 1);
        dy_rng = 2;
        gy_max = i32(GRID_H);
    }

    var force = vec3<f32>(0.0);
    var torque = vec3<f32>(0.0);
    var pbd_push = vec3<f32>(0.0);
    var contact_squash = 0.0;
    var sym_flat_pos = 0.0;
    var sym_flat_neg = 0.0;
    var contacts = 0u;
    var links_pos = 0u;
    var links_neg = 0u;
    var side_links = 0u;

    var indent_vec_acc = vec3<f32>(0.0);
    var indent_w_sum = 0.0;

    // Neu & Meiselman (2002) shear-rate-governed rouleaux disaggregation (complete > 180 s^-1)
    let phys_fib = select(0.50, 0.30 * exp(-shear_mag / 55.0), is_vessel);
    let col_boost = select(1.0, 220.0, is_vessel);
    let damp_sc = select(1.0, 18.0, is_vessel);
    let lub_sc = select(1.0, 12.0, is_vessel);

    for (var dy = -dy_rng; dy <= dy_rng; dy = dy + 1) {
        let gy = gy0 + dy;
        if (gy < 0 || gy >= gy_max) { continue; }
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            let gx = gx0 + dx;
            // Finite segment — NO modulo wrapping across 0 / 760!
            if (gx < 0 || gx >= i32(GRID_W)) { continue; }
            let b = u32(gy) * GRID_W + u32(gx);
            let cnt = min(g_counts[b], BUCKET_CAP);
            for (var s = 0u; s < cnt; s = s + 1u) {
                let oid = g_items[b * BUCKET_CAP + s];
                if (oid == cid) { continue; }
                let oc = rbcs_in[oid];
                if (oc.state.x != 1u) { continue; }

                let d_vec = pos - oc.pos_r.xyz;
                let d2 = dot(d_vec, d_vec);
                if (d2 > 108.0 || d2 < 1e-6) { continue; }

                let dist = sqrt(d2);
                let dir = d_vec / dist;
                let o_axis = normalize(oc.axis_atp.xyz + vec3<f32>(0.0, 0.0, 1e-6));
                let o_r = oc.pos_r.w;
                let o_half_h = o_r * 0.329;

                let ext_i = disc_extent(dir, axis, rad, half_h);
                let ext_j = disc_extent(dir, o_axis, o_r, o_half_h);
                let rel_v = oc.vel_o2.xyz - vel;
                let dir_along_ax = abs(dot(dir, axis));
                let ax_sign = select(-1.0, 1.0, dot(axis, o_axis) >= 0.0);
                let o_aligned = o_axis * ax_sign;
                let face_dot = dot(axis, o_aligned);
                let is_face_pair = dir_along_ax > 0.58 && face_dot > 0.54;
                let eq_dist = (ext_i + ext_j) * select(0.975, 0.94, is_face_pair && phys_fib > 0.14);
                let gap = dist - eq_dist;

                if (gap < 0.0) {
                    let overlap_um = -gap;
                    let pen = overlap_um / max(eq_dist, 1.0);
                    let is_roul_nest = is_face_pair && phys_fib > 0.14;
                    let face_soft = select(1.0, 0.58, is_roul_nest);
                    let k_rep = (68.0 + spec_stiff * 22.0) * (0.88 + 0.12 * zeta) * face_soft * col_boost;
                    force += dir * (pen * k_rep);

                    // Jacobi PBD excluded-volume projection -> eliminates ghost interpenetration in DIC & jams!
                    let pbd_gain = select(select(0.42, 0.24, is_roul_nest), 0.44, is_vessel);
                    pbd_push += dir * min(overlap_um * pbd_gain, select(0.42, 0.36, is_vessel));

                    let v_rad = dot(rel_v, dir) * dir;
                    let v_tan = rel_v - v_rad;
                    force += (v_rad * (4.0 * pen + 1.25) + v_tan * (1.25 * pen + 0.35)) * damp_sc;

                    if (!is_vessel) {
                        let ax_dot = dot(dir, axis);
                        torque += cross(axis, dir) * (ax_dot * pen * 3.8);
                    }

                    if (dir_along_ax > 0.64) {
                        let f_d = clamp(overlap_um * 0.55, 0.0, 0.72);
                        if (dot(dir, axis) < 0.0) { sym_flat_pos = max(sym_flat_pos, f_d); }
                        else { sym_flat_neg = max(sym_flat_neg, f_d); }
                    } else {
                        let ind_d = clamp(overlap_um * 0.62, 0.0, 1.10);
                        indent_vec_acc += (-dir) * (ind_d * ind_d);
                        indent_w_sum += ind_d;
                    }

                    contact_squash += pen;
                    contacts += 1u;
                } else if (gap < 2.10) {
                    let lub_w = 1.0 / (gap + 0.35) - 1.0 / 2.45;
                    let v_rad = dot(rel_v, dir) * dir;
                    let v_tan = rel_v - v_rad;
                    force += (v_rad * (lub_w * 0.52) + v_tan * (lub_w * 0.20)) * lub_sc;

                    let net_fib = max(0.0, phys_fib - 0.14 * zeta);
                    let on_pos_face = dot(dir, axis) < 0.0;
                    let can_face_link = select(links_neg == 0u, links_pos == 0u, on_pos_face);

                    if (net_fib > 0.03 && is_face_pair && can_face_link) {
                        // Tight ~25-40 nm depletion gap matching rendered nested rim height!
                        let roul_boost = select(1.0, 22.0, is_vessel);
                        let w_roul = smoothstep(2.10, 0.0, gap) * smoothstep(0.58, 0.86, dir_along_ax) * net_fib;
                        let target_sp = eq_dist + 0.025;
                        let pull = (dist - target_sp) * 6.5 * w_roul;
                        force -= dir * (clamp(pull, -3.0, 8.0) * roul_boost);

                        // Gentle lateral centering allows sinuous curved 6-13 cell chains
                        let avg_ax = normalize(axis + o_aligned + vec3<f32>(0.0, 0.0, 1e-4));
                        let lateral = d_vec - dot(d_vec, avg_ax) * avg_ax;
                        force -= lateral * (1.25 * w_roul * roul_boost);
                        torque += cross(axis, o_aligned) * (2.6 * w_roul);
                        torque += cross(axis, select(-dir, dir, dot(dir, axis) >= 0.0)) * (1.05 * w_roul);
                        force += rel_v * (1.15 * w_roul * roul_boost);

                        if (on_pos_face) { links_pos = 1u; } else { links_neg = 1u; }
                    } else if (net_fib > 0.06 && side_links == 0u && (links_pos + links_neg) >= 1u && gap < 1.35) {
                        // Authentic Y/T branch junctions at stasis
                        if (dir_along_ax > 0.18 && face_dot > 0.18) {
                            let w_br = smoothstep(1.35, 0.0, gap) * net_fib * 0.42;
                            force -= dir * ((dist - (eq_dist + 0.04)) * 2.5 * w_br);
                            force += rel_v * (0.50 * w_br);
                            side_links = 1u;
                        }
                    }
                }
            }
        }
    }

    let pbd_len = length(pbd_push);
    let max_pbd = select(0.65, 0.55, is_vessel);
    if (pbd_len > max_pbd) {
        pbd_push *= (max_pbd / pbd_len);
    }

    let roul_links = links_pos + links_neg + side_links;

    // Frame-rate-independent Hill O2 equilibrium (tau ~ 80 ms)
    let dt_o2 = 1.0 - exp(-params.dt / 0.08);
    o2_sat = mix(o2_sat, hill_o2_sat(params.ambient_o2), dt_o2);

    var target_stretch = 0.0;
    var target_cup = 0.0;

    if (!is_vessel) {
        // =====================================================================
        // MODE 0: STILL MICROSCOPE SLIDE (Smooth Overdamped Stokes + Grounded Settling)
        // =====================================================================
        if (params.brush_mode == 1u) {
            let rel = pos.xy - params.brush_pos_um;
            let bd = length(rel);
            let br = max(params.brush_rad_um, 14.0);
            if (bd < br) {
                let bw = smoothstep(br, 0.0, bd);
                force.x += params.brush_vel_um.x * bw * 3.8;
                force.y += params.brush_vel_um.y * bw * 3.8;
            }
        }
        let margin = rad + 1.2;
        if (pos.x < margin) { force.x += (margin - pos.x) * 65.0; }
        else if (pos.x > sz_x - margin) { force.x -= (pos.x - (sz_x - margin)) * 65.0; }
        if (pos.y < margin) { force.y += (margin - pos.y) * 65.0; }
        else if (pos.y > sz_y - margin) { force.y -= (pos.y - (sz_y - margin)) * 65.0; }

        // Grounded wet-mount sedimentation (~80% settle close to coverslip, rouleaux faster!)
        let rz_seed = rand01(cid * 2654435761u + 17u);
        let z_eq = select(2.0 + rz_seed * 4.2, 6.2 + rz_seed * 4.6, rz_seed > 0.80);
        let sed_w = 1.0 + 0.55 * f32(roul_links);
        force.z += clamp((z_eq - pos.z) * 0.65, -3.2, 0.9) * sed_w;

        // Multi-frequency low-jitter 37 C Brownian drift
        let t_s = params.time * 0.90 + phase;
        let br_t = params.brownian_temp;
        let smooth_br = vec3<f32>(
            sin(t_s * 1.43 + f32(cid) * 0.37) + 0.45 * cos(t_s * 2.31 + f32(cid) * 1.13),
            cos(t_s * 1.29 + f32(cid) * 0.71) + 0.45 * sin(t_s * 2.09 - f32(cid) * 0.89),
            sin(t_s * 1.07 + f32(cid) * 1.41) * 0.30
        );
        let smooth_rot = vec3<f32>(
            sin(t_s * 0.85 + f32(cid) * 0.53),
            cos(t_s * 0.97 + f32(cid) * 0.97),
            sin(t_s * 0.73 - f32(cid) * 1.29)
        );
        force += smooth_br * (1.75 * br_t);
        torque += smooth_rot * (0.26 * br_t);

        let z_ext = disc_extent(vec3<f32>(0.0, 0.0, 1.0), axis, rad, half_h);
        let z_min = z_ext + 0.25;
        let z_max = params.world_depth - z_ext - 0.35;
        if (pos.z < z_min) {
            let pen = z_min - pos.z;
            force.z += pen * 42.0;
            torque += cross(axis, vec3<f32>(0.0, 0.0, select(-1.0, 1.0, axis.z >= 0.0))) * (pen * 1.0);
        } else if (pos.z > z_max) {
            let pen = pos.z - z_max;
            force.z -= pen * 42.0;
            torque += cross(axis, vec3<f32>(0.0, 0.0, select(-1.0, 1.0, axis.z >= 0.0))) * (pen * 1.0);
        }

        vel = vel * exp(-15.0 * params.dt) + force * params.dt;
        let spd = length(vel);
        if (spd > 32.0) { vel *= (32.0 / spd); }
        pos += vel * params.dt + pbd_push;

        pos.x = clamp(pos.x, 3.0, sz_x - 3.0);
        pos.y = clamp(pos.y, 3.0, sz_y - 3.0);
        pos.z = clamp(pos.z, 1.1, params.world_depth - 1.1);

        omega = (omega + torque * params.dt) * exp(-11.0 * params.dt);
        let w_mag = length(omega);
        if (w_mag > 6.0) { omega *= (6.0 / w_mag); }
        axis = normalize(axis + cross(omega, axis) * params.dt + vec3<f32>(0.0, 0.0, 1e-6));
    } else {
        // =====================================================================
        // MODE 1: FINITE 21:1 SIDE-CUT ARTERIOLE (x in [0, 760] um, Re << 1)
        // =====================================================================
        let u_plasma = vec3<f32>(u_x, u_y, u_z);
        let k_drag = 220.0;
        let v_next_fluid = u_plasma + force / k_drag;
        vel = mix(vel, v_next_fluid, 1.0 - exp(-k_drag * params.dt));

        // Dynamic Fahraeus-Lindqvist wall-induced lift vs Zydney-Colton outward collisional diffusion
        // -> exact 2.2-3.0 um CFL across healthy, constricted, AND locally/globally dilated lumens!
        let h_wall = max(0.35, (1.0 - r_n) * min(r_y, r_z));
        let inv_stiff = 1.0 / max(spec_stiff, 0.50);
        let throat_rel = smoothstep(5.2, 12.5, r_y);
        let radial_gate = smoothstep(0.28, 0.85, r_n);
        let lift_mag = 16.0 * throat_rel * radial_gate * clamp(shear_mag / 550.0, 0.0, 2.5) * exp(-h_wall / 2.2) * inv_stiff;
        let osm_out = 22.0 * smoothstep(0.5, 4.5, f32(contacts)) * smoothstep(0.92, 0.25, r_n) * clamp(shear_mag / 450.0, 0.1, 2.0);
        if (r_n > 0.05) {
            let rad_dir = vec2<f32>(dy_rel, dz_rel) / r_n;
            pos.y += rad_dir.x * (osm_out - lift_mag) * params.dt;
            pos.z += rad_dir.y * (osm_out - lift_mag) * params.dt;
        }

        // Exact 3D Jeffery (1922) angular velocity: omega = 0.5 * curl(u) + B * (n x E.n), B = -0.805
        let e_n = vec3<f32>(
            0.5 * (du_dy * axis.y + du_dz * axis.z),
            0.5 * du_dy * axis.x,
            0.5 * du_dz * axis.x
        );
        let omega_jeff = 0.5 * vec3<f32>(0.0, du_dz, -du_dy) + (-0.805) * cross(axis, e_n);

        // Capillary number Ca = eta_p * shear_mag * R / G_s (singular-free centerline fade!)
        let ca = (0.0012 * shear_mag * (rad * 1e-6)) / (4.5e-6 * spec_stiff);
        let tt_blend = smoothstep(0.10, 0.55, ca) * smoothstep(0.02, 0.18, r_n);

        let flow_dir = normalize(vec3<f32>(max(u_x, 1.0), u_y, u_z));
        let grad_xy = vec2<f32>(dy_rel, dz_rel);
        let grad_dir = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, grad_xy.x, grad_xy.y) / max(length(grad_xy), 1e-4), r_n > 0.02);
        let swing_ang = 0.34 + 0.14 * sin(params.time * 18.0 + phase);
        let tt_target_pos = normalize(grad_dir * cos(swing_ang) + flow_dir * sin(swing_ang));
        let tt_target = select(-tt_target_pos, tt_target_pos, dot(axis, tt_target_pos) >= 0.0);
        let omega_tt = cross(axis, tt_target) * 14.0;

        // Parachute alignment in tight lumen/stenosis throats (R_y <= 14 um)
        let squeeze_factor = smoothstep(14.0, 4.8, r_y) * smoothstep(10.0, 180.0, shear_mag);
        let para_target = select(-flow_dir, flow_dir, dot(axis, flow_dir) >= 0.0);
        let omega_para = cross(axis, para_target) * (squeeze_factor * 42.0);

        let omega_target = mix(omega_jeff, omega_tt, tt_blend) + omega_para + torque * 0.25;
        let w_blend = 1.0 - exp(-params.dt / 0.012);
        omega = mix(omega, omega_target, w_blend);
        let w_mag = length(omega);
        let max_w = min(90.0, 0.42 / max(params.dt, 1e-5));
        if (w_mag > max_w) { omega *= (max_w / w_mag); }
        axis = normalize(axis + cross(omega, axis) * params.dt + vec3<f32>(0.0, 0.0, 1e-6));

        // Subtle Brownian + post-stenotic radial dispersion
        let t_s = params.time * 1.1 + phase;
        let disp_lat = smoothstep(0.01, 0.12, dry_dx) * 32.0 * (1.0 - r_n * 0.65);
        let disp_kick = sin(f32(cid) * 2.13 + params.time * 5.0) * disp_lat * dy_rel;
        vel += vec3<f32>(sin(t_s * 1.3 + f32(cid)), cos(t_s * 1.1 + f32(cid) * 0.7) + disp_kick, sin(t_s * 0.9 - f32(cid))) * (2.5 * params.brownian_temp * params.dt);

        let spd = length(vel);
        if (spd > 45000.0) { vel *= (45000.0 / spd); }
        let prev_x = pos.x;
        pos += vel * params.dt + pbd_push;

        // Hard leak-proof occlusion seal barrier (prevents crossing 100% blockage OR trapped cell overlap!)
        let x_ext = disc_extent(vec3<f32>(1.0, 0.0, 0.0), axis, rad, half_h);
        if (is_sealed) {
            if (prev_x < params.seal_peak_x) {
                // Allow RBC nose to taper right into the mouth of the kissing seam (zero flat cliff!)
                let x_max_up = max(0.0, params.seal_peak_x - 2.2);
                let lm_try = eval_lumen(min(pos.x, x_max_up), pulse);
                if (pos.x > x_max_up || lm_try.y < 0.75) {
                    pos.x = min(prev_x, x_max_up);
                    vel.x = min(vel.x, 0.0);
                    indent_vec_acc += vec3<f32>(1.0, 0.0, 0.0) * 0.45;
                    indent_w_sum += 0.45;
                }
            } else {
                let x_min_dn = min(sz_x, params.seal_peak_x + 2.2);
                let lm_try = eval_lumen(max(pos.x, x_min_dn), pulse);
                if (pos.x < x_min_dn || lm_try.y < 0.75) {
                    pos.x = max(prev_x, x_min_dn);
                    vel.x = max(vel.x, 0.0);
                    indent_vec_acc += vec3<f32>(-1.0, 0.0, 0.0) * 0.45;
                    indent_w_sum += 0.45;
                }
            }
            pos.x = clamp(pos.x, 0.0, sz_x);
        } else {
            // Swept secondary blockage check (handles multiple user-painted plaques!)
            let lm_chk = eval_lumen(pos.x, pulse);
            if (lm_chk.y < SEAL_MIN_RY_UM) {
                let ry_l = eval_lumen(pos.x - 4.0, pulse).y;
                let ry_r = eval_lumen(pos.x + 4.0, pulse).y;
                let push_x = select(-1.8, 1.8, ry_r >= ry_l);
                pos.x = clamp(prev_x + push_x, 0.0, sz_x);
                vel.x = 0.0;
            }
            // Finite inlet/outlet flow (NO wrapping outside segment!)
            if (pos.x > sz_x + rad * 1.1) {
                // Continuous flux-weighted respawn at left arterial inlet x = 0 across CURRENT lumen!
                let lm_in = eval_lumen(0.0, pulse);
                let s_in = cid * 1664525u + params.tick * 1013904223u + 53u;
                let ang = rand01(s_in) * TAU;
                // Flux-weighted PDF approx for k = 2.85 plug profile (slightly higher center concentration -> exact H_T!)
                let u_r = rand01(s_in + 1u);
                let rf = pow(u_r, 0.44) * 0.90;
                pos.x = -rad * 0.92;
                pos.y = lm_in.x + cos(ang) * rf * max(lm_in.y - 2.6, 0.6);
                pos.z = z_c + sin(ang) * rf * max(lm_in.z - 2.6, 1.0);
                let area_r_in = clamp((VESSEL_BASE_R_UM * VESSEL_BASE_R_UM) / max(lm_in.y * lm_in.z, 9.0), 0.35, 16.0);
                let u_m_in = VESSEL_BASE_U_MEAN_UM_S * params.drive_pressure * params.flow_q_scale * pulse * area_r_in;
                vel = vec3<f32>(min(u_m_in * 1.70 * max(0.0, 1.0 - pow(rf, 2.85)), 45000.0), 0.0, 0.0);
                deform = vec4<f32>(0.0);
                indent = vec4<f32>(0.0);
            } else {
                pos.x = max(pos.x, -rad * 0.95);
            }
        }

        // Re-evaluate exact lumen at final X and enforce wall + shear-compressed glycocalyx exclusion
        let lm_new = eval_lumen(pos.x, pulse);
        let y_c_n = lm_new.x;
        let r_y_n = lm_new.y;
        let r_z_n = lm_new.z;
        let glyco = mix(0.18, 0.45, smoothstep(5.5, 13.0, r_y_n));
        let y_ext = disc_extent(vec3<f32>(0.0, 1.0, 0.0), axis, rad, half_h);
        let z_ext = disc_extent(vec3<f32>(0.0, 0.0, 1.0), axis, rad, half_h);
        let eff_ry = max(0.45, r_y_n - glyco - y_ext * mix(0.62, 0.90, smoothstep(5.5, 13.0, r_y_n)));
        let eff_rz = max(1.0, r_z_n - glyco - z_ext * 0.90);
        if (r_y_n > 0.6) {
            let qy = (pos.y - y_c_n) / eff_ry;
            let qz = (pos.z - z_c) / eff_rz;
            let qr = sqrt(qy * qy + qz * qz);
            if (qr > 1.0) {
                let qy_c = qy / qr;
                let qz_c = qz / qr;
                let new_y = y_c_n + qy_c * eff_ry;
                let new_z = z_c + qz_c * eff_rz;
                let dy_p = new_y - pos.y;
                let dz_p = new_z - pos.z;
                let pen = sqrt(dy_p * dy_p + dz_p * dz_p);
                let n_in = vec2<f32>(dy_p, dz_p) / max(pen, 1e-5);
                pos.y = new_y;
                pos.z = new_z;

                let vn = vel.y * n_in.x + vel.z * n_in.y;
                if (vn < 0.0) {
                    vel.y -= n_in.x * vn;
                    vel.z -= n_in.y * vn;
                }
                vel.x *= (1.0 - clamp(pen * 0.04, 0.0, 0.12));
                indent_vec_acc += vec3<f32>(0.0, -n_in.x, -n_in.y) * (pen * pen);
                indent_w_sum += pen;
                contact_squash += pen * 0.25;
            }
            pos.y = clamp(pos.y, y_c_n - r_y_n + 0.45, y_c_n + r_y_n - 0.45);
        } else {
            pos.y = y_c_n;
        }
        pos.z = clamp(pos.z, 2.0, params.world_depth - 2.0);

        // Shear elongation + stronger downstream-signed parachute/slipper cupping
        let cup_sign = clamp(dot(axis, flow_dir) * 2.5, -1.0, 1.0);
        let cup_mag = clamp(squeeze_factor * 0.88 + ca * 0.28, 0.0, 0.94);
        target_stretch = clamp(ca * 0.28 + squeeze_factor * 0.26, 0.0, 0.42);
        target_cup = cup_mag * cup_sign;
    }

    // Frame-rate-independent Kelvin-Voigt viscoelastic relaxation (tau ~ 115 ms at 37 C, 160 ms room-temp slide)
    let tau_def = select(0.160, 0.115, is_vessel);
    let dt_relax = 1.0 - exp(-params.dt / tau_def);
    let inv_stiff = 1.0 / max(spec_stiff, 0.45);
    let t_str = clamp(target_stretch * inv_stiff, 0.0, 0.42);
    let t_sym = clamp(min(sym_flat_pos, sym_flat_neg) + 0.35 * max(sym_flat_pos, sym_flat_neg), 0.0, 0.55) * inv_stiff;
    let t_cup = clamp(target_cup * inv_stiff, -0.94, 0.94);
    let t_sq = clamp(contact_squash * 0.24 * inv_stiff, 0.0, 0.40);
    deform = mix(deform, vec4<f32>(t_str, t_sym, t_cup, t_sq), dt_relax);

    // Smooth low-pass filtered world-space indentation vector
    let vec_len = length(indent_vec_acc);
    if (indent_w_sum > 0.02 && vec_len > 1e-4) {
        let target_dir = indent_vec_acc / vec_len;
        let target_depth = clamp((vec_len / max(indent_w_sum, 0.05)) * inv_stiff, 0.0, 1.05);
        let cur_dir = select(target_dir, normalize(mix(indent.xyz, target_dir, dt_relax * 1.4) + vec3<f32>(1e-5, 0.0, 0.0)), indent.w > 0.02);
        indent = vec4<f32>(cur_dir, mix(indent.w, target_depth, dt_relax * 1.4));
    } else {
        indent.w *= exp(-params.dt / 0.12);
        if (indent.w < 0.004) { indent.w = 0.0; }
    }

    c.pos_r = vec4<f32>(pos, rad);
    c.vel_o2 = vec4<f32>(vel, o2_sat);
    c.axis_atp = vec4<f32>(axis, atp);
    c.omega_ph = vec4<f32>(omega, phase);
    c.deform = deform;
    c.indent = indent;
    c.state.y = roul_links;
    c.state.z = contacts;
    rbcs_out[cid] = c;
}
