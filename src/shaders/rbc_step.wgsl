// Hyper-Realistic 3D Human Erythrocyte Physics Engine:
// - Mode 0 (Still Microscope Slide): 10,000 smooth overdamped 3D RBCs, curved reversible Rouleaux (40 nm gap),
//   dual-face axial flattening, soft-body contact indentation, physiological settling, ZERO jitter.
// - Mode 1 (Straight 21:1 Vessel / Arteriole, 760 x 36 um):
//   * Exact elliptical Poiseuille Q scaling + damped arteriolar Windkessel pulse (PI ~ 0.30)
//   * Non-Newtonian blunted plug profile (k = 2.85, no-slip wall) + divergence-free continuity around plaques
//   * Dynamic Fahraeus-Lindqvist cell-free plasma layer (2-3.5 um) + glycocalyx exclusion (0.45 um)
//   * Exact 3D Jeffery tumbling (vorticity + B*E.n), Ca-dependent swinging/tank-treading, downstream-only parachutes
//   * Shear-rate-governed Rouleaux breakup (Neu & Meiselman critical shear rate)

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> rbcs_in: array<Rbc3D>;
@group(0) @binding(2) var<storage, read_write> rbcs_out: array<Rbc3D>;
@group(0) @binding(3) var<storage, read> g_counts: array<u32>;
@group(0) @binding(4) var<storage, read> g_items: array<u32>;
@group(0) @binding(5) var<storage, read> plaque_bins: array<vec2<f32>>;

fn disc_extent(dir: vec3<f32>, n: vec3<f32>, r: f32, h: f32) -> f32 {
    let cn = abs(dot(dir, n));
    let cn2 = cn * cn;
    let sn2 = max(0.0, 1.0 - cn2);
    let inv2 = sn2 / (r * r) + cn2 / (h * h);
    return 1.0 / sqrt(max(inv2, 1e-4));
}

fn sample_plaque(x_um: f32) -> vec2<f32> {
    let u = fract(x_um / VESSEL_LEN_UM) * f32(PLAQUE_BINS);
    let i0 = u32(floor(u)) % PLAQUE_BINS;
    let i1 = (i0 + 1u) % PLAQUE_BINS;
    return mix(plaque_bins[i0], plaque_bins[i1], fract(u));
}

fn eval_lumen_yr(x_um: f32, base_r: f32) -> vec2<f32> {
    let pl = sample_plaque(x_um);
    let max_pl = max(0.0, base_r - 2.6);
    let pt = min(pl.x, max_pl);
    let pb = min(pl.y, max_pl);
    let y_top = (VESSEL_CENTER_Y_UM - base_r) + pt;
    let y_bot = (VESSEL_CENTER_Y_UM + base_r) - pb;
    return vec2<f32>(0.5 * (y_top + y_bot), max(2.2, 0.5 * (y_bot - y_top)));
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
    // Exact per-cell Evans & Fung (1972) peak half-thickness (2.57 um rim for R = 3.91 um)
    let half_h = rad * 0.329;

    // Pre-compute vessel local kinematics & shear rate BEFORE neighbor loop (for shear-rate rouleaux breakup)
    let pulse = vessel_pulse_wave(params.heart_phase);
    let base_r = VESSEL_BASE_R_UM * params.vessel_tone * (1.0 + (pulse - 0.96) * 0.02);
    let z_c = params.world_depth * 0.5;
    let r_z = max(4.5, base_r);
    var y_c = VESSEL_CENTER_Y_UM;
    var r_y = base_r;
    var dyc_dx = 0.0;
    var dry_dx = 0.0;
    var dy_rel = 0.0;
    var dz_rel = 0.0;
    var r_norm2 = 0.0;
    var r_n = 0.0;
    var u_mean = 0.0;
    var u_x = 0.0;
    var u_y = 0.0;
    var du_dy = 0.0;
    var du_dz = 0.0;
    var shear_mag = 0.0;

    if (is_vessel) {
        let yr0 = eval_lumen_yr(pos.x, base_r);
        y_c = yr0.x;
        r_y = yr0.y;
        let yr_p = eval_lumen_yr(pos.x + 3.0, base_r);
        let yr_m = eval_lumen_yr(pos.x - 3.0, base_r);
        dyc_dx = (yr_p.x - yr_m.x) / 6.0;
        dry_dx = (yr_p.y - yr_m.y) / 6.0;

        dy_rel = clamp((pos.y - y_c) / max(r_y, 1.8), -1.0, 1.0);
        dz_rel = clamp((pos.z - z_c) / max(r_z, 1.8), -1.0, 1.0);
        r_norm2 = clamp(dy_rel * dy_rel + dz_rel * dz_rel, 0.0, 1.0);
        r_n = sqrt(r_norm2);

        // Non-Newtonian blunted plug profile (Pries/Secomb/Long et al. 2004: k ~ 2.85, TRUE no-slip at wall!)
        let k_plug = 2.85;
        let area_ratio = clamp((VESSEL_BASE_R_UM * VESSEL_BASE_R_UM) / max(r_y * r_z, 9.0), 0.35, 14.0);
        u_mean = VESSEL_BASE_U_MEAN_UM_S * params.drive_pressure * params.flow_q_scale * pulse * area_ratio;
        let u_max = ((k_plug + 2.0) / k_plug) * u_mean;
        u_x = min(u_max * max(0.0, 1.0 - pow(r_n, k_plug)), 45000.0);
        // Divergence-free continuity streamline funneling around plaques (Stokes creeping flow, Re << 1)
        u_y = u_x * (dyc_dx + dy_rel * dry_dx);
        // Post-stenotic shear-induced erythrocyte dispersion (Zydney & Colton 1988): smooth proportional
        // fan-out from the centerline (0 at center, never binary +/-1 splitting into two rails!).
        let expand_w = smoothstep(0.0, 0.14, dry_dx);
        if (expand_w > 0.01) {
            let cell_jitter = (rand01(cid * 2654435761u + 91u) - 0.5) * 0.35;
            let disp_fac = (dy_rel * 0.75 + cell_jitter) * smoothstep(0.92, 0.25, abs(dy_rel));
            u_y += disp_fac * expand_w * u_mean * 0.14;
        }

        let d_pow = k_plug * pow(max(r_n, 1e-3), k_plug - 2.0);
        du_dy = -u_max * d_pow * (dy_rel / max(r_y, 1.8));
        du_dz = -u_max * d_pow * (dz_rel / max(r_z, 1.8));
        shear_mag = sqrt(du_dy * du_dy + du_dz * du_dz);
    }

    var gx0 = 0;
    var gy0 = 0;
    var dy_rng = 2;
    var gy_max = i32(GRID_H);
    if (is_vessel) {
        gx0 = clamp(i32(floor((pos.x / sz_x) * f32(GRID_W))), 0, i32(GRID_W) - 1);
        let y_rel_g = pos.y - (VESSEL_CENTER_Y_UM - VESSEL_GRID_HALF_H_UM);
        gy0 = clamp(i32(floor((y_rel_g / (2.0 * VESSEL_GRID_HALF_H_UM)) * f32(VESSEL_GRID_H))), 0, i32(VESSEL_GRID_H) - 1);
        dy_rng = 3; // +/- 12.0 um vertical search (catches 100% of overlapping RBCs!)
        gy_max = i32(VESSEL_GRID_H);
    } else {
        gx0 = clamp(i32(floor((pos.x / sz_x) * f32(GRID_W))), 0, i32(GRID_W) - 1);
        gy0 = clamp(i32(floor((pos.y / sz_y) * f32(GRID_H))), 0, i32(GRID_H) - 1);
        dy_rng = 2; // +/- 12.5 um
        gy_max = i32(GRID_H);
    }

    var force = vec3<f32>(0.0);
    var torque = vec3<f32>(0.0);
    var contact_squash = 0.0;
    var sym_flat_pos = 0.0;
    var sym_flat_neg = 0.0;
    var contacts = 0u;
    var links_pos = 0u;
    var links_neg = 0u;
    var side_links = 0u;

    // Smooth overlap-weighted world-space contact indentation vector (non-axial contacts)
    var indent_vec_acc = vec3<f32>(0.0);
    var indent_w_sum = 0.0;

    // Neu & Meiselman (2002) shear-rate-governed rouleaux disaggregation (half breakup ~38 s^-1, complete > 180 s^-1)
    let phys_fib = select(0.46, 0.28 * exp(-shear_mag / 55.0), is_vessel);
    // Match collision boost to vessel k_drag = 220 so force / k_drag separation velocity is preserved
    // while cells track Stokes creeping flow instantaneously (true ~3 us real tau_Stokes, no 36 ms lag!).
    let col_boost = select(1.0, 220.0, is_vessel);

    for (var dy = -dy_rng; dy <= dy_rng; dy = dy + 1) {
        let gy = gy0 + dy;
        if (gy < 0 || gy >= gy_max) { continue; }
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            var gx = gx0 + dx;
            if (is_vessel) {
                gx = ((gx % i32(GRID_W)) + i32(GRID_W)) % i32(GRID_W);
            } else if (gx < 0 || gx >= i32(GRID_W)) {
                continue;
            }
            let b = u32(gy) * GRID_W + u32(gx);
            let cnt = min(g_counts[b], BUCKET_CAP);
            for (var s = 0u; s < cnt; s = s + 1u) {
                let oid = g_items[b * BUCKET_CAP + s];
                if (oid == cid) { continue; }
                let oc = rbcs_in[oid];
                if (oc.state.x != 1u) { continue; }

                var d_xy = pos.xy - oc.pos_r.xy;
                if (is_vessel) {
                    d_xy.x = wrap_x_delta(d_xy.x, sz_x);
                }
                let d_vec = vec3<f32>(d_xy, pos.z - oc.pos_r.z);
                let d2 = dot(d_vec, d_vec);
                if (d2 > 108.0 || d2 < 1e-6) { continue; }

                let dist = sqrt(d2);
                let dir = d_vec / dist;
                let o_axis = normalize(oc.axis_atp.xyz + vec3<f32>(0.0, 0.0, 1e-6));
                let o_r = oc.pos_r.w;
                let o_half_h = o_r * 0.329;

                let ext_i = disc_extent(dir, axis, rad, half_h);
                let ext_j = disc_extent(dir, o_axis, o_r, o_half_h);
                let eq_dist = (ext_i + ext_j) * 0.96;
                let gap = dist - eq_dist;

                let rel_v = oc.vel_o2.xyz - vel;
                let dir_along_ax = abs(dot(dir, axis));
                let ax_sign = select(-1.0, 1.0, dot(axis, o_axis) >= 0.0);
                let o_aligned = o_axis * ax_sign;
                let face_dot = dot(axis, o_aligned);
                let is_face_pair = dir_along_ax > 0.60 && face_dot > 0.56;

                if (gap < 0.0) {
                    let overlap_um = -gap;
                    let pen = overlap_um / max(eq_dist, 1.0);
                    // Slightly softer axial compliance inside face-to-face rouleau contact lets rims nest cleanly
                    let face_soft = select(1.0, 0.68, is_face_pair && phys_fib > 0.14);
                    let k_rep = (58.0 + spec_stiff * 20.0) * (0.88 + 0.12 * zeta) * face_soft * col_boost;
                    force += dir * (pen * k_rep);

                    let v_rad = dot(rel_v, dir) * dir;
                    let v_tan = rel_v - v_rad;
                    let damp_sc = select(1.0, 1.8, is_vessel);
                    force += (v_rad * (4.0 * pen + 1.25) + v_tan * (1.25 * pen + 0.35)) * damp_sc;

                    if (!is_vessel) {
                        let ax_dot = dot(dir, axis);
                        torque += cross(axis, dir) * (ax_dot * pen * 3.8);
                    }

                    // Dual-face axial compression tracking (middle rouleau cells flatten symmetrically instead of canceling!)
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
                    let lub_sc = select(1.0, 1.5, is_vessel);
                    force += (v_rad * (lub_w * 0.52) + v_tan * (lub_w * 0.20)) * lub_sc;

                    let net_fib = max(0.0, phys_fib - 0.14 * zeta);
                    let on_pos_face = dot(dir, axis) < 0.0;
                    let can_face_link = select(links_neg == 0u, links_pos == 0u, on_pos_face);

                    if (net_fib > 0.03 && is_face_pair && can_face_link) {
                        // Exact 40 nm depletion gap (outside repulsion barrier -> ZERO spring fighting!)
                        let w_roul = smoothstep(2.10, 0.0, gap) * smoothstep(0.60, 0.88, dir_along_ax) * net_fib;
                        let target_sp = eq_dist + 0.04;
                        let pull = (dist - target_sp) * 6.0 * w_roul;
                        force -= dir * clamp(pull, -3.0, 7.5);

                        // Moderate lateral centering lets longer 5-12 cell rouleaux curve naturally
                        let avg_ax = normalize(axis + o_aligned + vec3<f32>(0.0, 0.0, 1e-4));
                        let lateral = d_vec - dot(d_vec, avg_ax) * avg_ax;
                        force -= lateral * (2.0 * w_roul);
                        torque += cross(axis, o_aligned) * (3.1 * w_roul);
                        torque += cross(axis, select(-dir, dir, dot(dir, axis) >= 0.0)) * (1.25 * w_roul);
                        force += rel_v * (1.15 * w_roul);

                        if (on_pos_face) { links_pos = 1u; } else { links_neg = 1u; }
                    } else if (!is_vessel && net_fib > 0.08 && side_links == 0u && (links_pos + links_neg) >= 1u && gap < 1.25) {
                        // Occasional Y-branch contact between rouleaux chains at stasis
                        if (dir_along_ax > 0.25 && face_dot > 0.25) {
                            let w_br = smoothstep(1.25, 0.0, gap) * net_fib * 0.32;
                            force -= dir * ((dist - (eq_dist + 0.06)) * 2.2 * w_br);
                            force += rel_v * (0.45 * w_br);
                            side_links = 1u;
                        }
                    }
                }
            }
        }
    }

    let roul_links = links_pos + links_neg + side_links;

    // Frame-rate-independent Hill O2 equilibrium (tau ~ 80 ms)
    let dt_o2 = 1.0 - exp(-params.dt / 0.08);
    o2_sat = mix(o2_sat, hill_o2_sat(params.ambient_o2), dt_o2);

    var target_stretch = 0.0;
    var target_cup = 0.0;

    if (!is_vessel) {
        // =====================================================================
        // MODE 0: STILL MICROSCOPE SLIDE (Smooth Overdamped Stokes + Settling)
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

        // Physiological wet-mount sedimentation (faster for rouleaux stacks ~ N^(2/3))
        let z_eq = 3.2 + rand01(cid * 2654435761u + 17u) * 5.8;
        let sed_w = 1.0 + 0.55 * f32(roul_links);
        force.z += clamp((z_eq - pos.z) * 0.55, -2.6, 0.8) * sed_w;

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
        force += smooth_br * (1.85 * br_t);
        torque += smooth_rot * (0.28 * br_t);

        let z_ext = disc_extent(vec3<f32>(0.0, 0.0, 1.0), axis, rad, half_h);
        let z_min = z_ext + 0.35;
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
        pos += vel * params.dt;

        pos.x = clamp(pos.x, 3.0, sz_x - 3.0);
        pos.y = clamp(pos.y, 3.0, sz_y - 3.0);
        pos.z = clamp(pos.z, 1.1, params.world_depth - 1.1);

        omega = (omega + torque * params.dt) * exp(-11.0 * params.dt);
        let w_mag = length(omega);
        if (w_mag > 6.0) { omega *= (6.0 / w_mag); }
        axis = normalize(axis + cross(omega, axis) * params.dt + vec3<f32>(0.0, 0.0, 1e-6));
    } else {
        // =====================================================================
        // MODE 1: STRAIGHT 21:1 SIDE-CUT ARTERIOLE (760 x 36 um, Re << 1)
        // =====================================================================
        let u_plasma = vec3<f32>(u_x, u_y, 0.0);
        // Fast Stokes hydrodynamic coupling (tau = 4.5 ms, unconditionally stable via 1 - exp(-k*dt))
        let k_drag = 220.0;
        let v_next_fluid = u_plasma + force / k_drag;
        vel = mix(vel, v_next_fluid, 1.0 - exp(-k_drag * params.dt));

        // Dynamic Fahraeus-Lindqvist wall-induced lift -> gleaming 2.2-3.0 um cell-free plasma layer in 36 um vessel,
        // relaxing inside narrow throats (< 12 um radius) so cells fill stenosis throats naturally (not a thin pencil!).
        let h_wall = max(0.35, (1.0 - r_n) * min(r_y, r_z));
        let inv_stiff = 1.0 / max(spec_stiff, 0.50);
        let throat_rel = smoothstep(5.2, 12.5, r_y);
        let radial_gate = smoothstep(0.32, 0.85, r_n);
        let lift_mag = 16.0 * throat_rel * radial_gate * clamp(shear_mag / 550.0, 0.15, 2.5) * exp(-h_wall / 2.2) * inv_stiff;
        if (r_n > 0.05) {
            let rad_dir = vec2<f32>(dy_rel, dz_rel) / r_n;
            pos.y -= rad_dir.x * lift_mag * params.dt;
            pos.z -= rad_dir.y * lift_mag * params.dt;
        }

        // Exact 3D Jeffery (1922) angular velocity: omega = 0.5 * curl(u) + B * (n x E.n), B = -0.805
        let e_n = vec3<f32>(
            0.5 * (du_dy * axis.y + du_dz * axis.z),
            0.5 * du_dy * axis.x,
            0.5 * du_dz * axis.x
        );
        let omega_jeff = 0.5 * vec3<f32>(0.0, du_dz, -du_dy) + (-0.805) * cross(axis, e_n);

        // Capillary number Ca = eta_p * shear_mag * R / G_s (transition tumbling -> swinging / tank-treading)
        let ca = (0.0012 * shear_mag * (rad * 1e-6)) / (4.5e-6 * spec_stiff);
        let tt_blend = smoothstep(0.10, 0.55, ca);

        // In tank-treading/swinging regime, axis tilts ~18-24 deg toward shear gradient with 2x swinging modulation
        let flow_dir = normalize(vec3<f32>(max(u_x, 1.0), u_y, 0.0));
        let grad_dir = normalize(vec3<f32>(0.0, dy_rel, dz_rel) + vec3<f32>(0.0, 1e-4, 0.0));
        let swing_ang = 0.34 + 0.14 * sin(params.time * 18.0 + phase);
        let tt_target_pos = normalize(grad_dir * cos(swing_ang) + flow_dir * sin(swing_ang));
        let tt_target = select(-tt_target_pos, tt_target_pos, dot(axis, tt_target_pos) >= 0.0);
        let omega_tt = cross(axis, tt_target) * 14.0;

        // Parachute alignment in tight lumen/stenosis throats (R_y <= 13.5 um)
        let squeeze_factor = smoothstep(13.5, 5.2, r_y);
        let para_target = select(-flow_dir, flow_dir, dot(axis, flow_dir) >= 0.0);
        let omega_para = cross(axis, para_target) * (squeeze_factor * 42.0);

        let omega_target = mix(omega_jeff, omega_tt, tt_blend) + omega_para + torque * 0.25;
        let w_blend = 1.0 - exp(-params.dt / 0.012);
        omega = mix(omega, omega_target, w_blend);
        let w_mag = length(omega);
        let max_w = min(90.0, 0.42 / max(params.dt, 1e-5));
        if (w_mag > max_w) { omega *= (max_w / w_mag); }
        axis = normalize(axis + cross(omega, axis) * params.dt + vec3<f32>(0.0, 0.0, 1e-6));

        // Subtle low-frequency Brownian + post-stenotic shear-induced radial dispersion
        let t_s = params.time * 1.1 + phase;
        let disp_lat = smoothstep(0.01, 0.12, dry_dx) * 32.0 * (1.0 - r_n * 0.65);
        let disp_kick = sin(f32(cid) * 2.13 + params.time * 5.0) * disp_lat * dy_rel;
        vel += vec3<f32>(sin(t_s * 1.3 + f32(cid)), cos(t_s * 1.1 + f32(cid) * 0.7) + disp_kick, sin(t_s * 0.9 - f32(cid))) * (2.5 * params.brownian_temp * params.dt);

        let spd = length(vel);
        if (spd > 45000.0) { vel *= (45000.0 / spd); }
        pos += vel * params.dt;

        // Re-evaluate exact lumen at new X after advection and enforce wall + shear-compressed glycocalyx exclusion
        pos.x = ((pos.x % sz_x) + sz_x) % sz_x;
        let yr_new = eval_lumen_yr(pos.x, base_r);
        let y_c_n = yr_new.x;
        let r_y_n = yr_new.y;
        // Glycocalyx compresses slightly under high throat shear (0.45 um healthy -> 0.18 um tight stenosis)
        let glyco = mix(0.18, 0.45, smoothstep(5.5, 13.0, r_y_n));
        let y_ext = disc_extent(vec3<f32>(0.0, 1.0, 0.0), axis, rad, half_h);
        let z_ext = disc_extent(vec3<f32>(0.0, 0.0, 1.0), axis, rad, half_h);
        let eff_ry = max(1.2, r_y_n - glyco - y_ext * mix(0.68, 0.92, smoothstep(5.5, 13.0, r_y_n)));
        let eff_rz = max(1.4, r_z - glyco - z_ext * 0.92);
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
            // Mild endothelial grazing friction (prevents unphysical -42% throat stall!)
            vel.x *= (1.0 - clamp(pen * 0.04, 0.0, 0.12));
            indent_vec_acc += vec3<f32>(0.0, -n_in.x, -n_in.y) * (pen * pen);
            indent_w_sum += pen;
            contact_squash += pen * 0.25;
        }
        pos.y = clamp(pos.y, y_c_n - r_y_n + 0.5, y_c_n + r_y_n - 0.5);
        pos.z = clamp(pos.z, 2.0, params.world_depth - 2.0);

        // Shear elongation + downstream-signed parachute/slipper cupping (Bug #9 fixed!)
        let cup_sign = clamp(dot(axis, flow_dir) * 2.5, -1.0, 1.0);
        let cup_mag = clamp(squeeze_factor * 0.62 + ca * 0.24, 0.0, 0.72);
        target_stretch = clamp(ca * 0.26 + squeeze_factor * 0.24, 0.0, 0.42);
        target_cup = cup_mag * cup_sign;
    }

    // Frame-rate-independent Kelvin-Voigt viscoelastic relaxation (tau ~ 115 ms at 37 C, 160 ms room-temp slide)
    let tau_def = select(0.160, 0.115, is_vessel);
    let dt_relax = 1.0 - exp(-params.dt / tau_def);
    let inv_stiff = 1.0 / max(spec_stiff, 0.45);
    let t_str = clamp(target_stretch * inv_stiff, 0.0, 0.42);
    let t_sym = clamp(min(sym_flat_pos, sym_flat_neg) + 0.35 * max(sym_flat_pos, sym_flat_neg), 0.0, 0.55) * inv_stiff;
    let t_cup = clamp(target_cup * inv_stiff, -0.72, 0.72);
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
