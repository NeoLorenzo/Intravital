// Hyper-Realistic 3D Human Erythrocyte Physics Engine:
// - Mode 0 (Still Microscope Slide): 10,000 smooth overdamped 3D RBCs, reversible Rouleaux, soft contact indentation, ZERO jitter!
// - Mode 1 (Straight 21:1 Vessel / Capillary): 3,200 3D RBCs inside a 760 x 36 um straight 3D cylindrical vessel with:
//   * Exact Hagen-Poiseuille Q ~ R^4 flow & Windkessel cardiac pulse (72 BPM wall-clock!)
//   * Venturi jet acceleration (R0/R)^2 & radial streamline funneling around interactive atherosclerotic plaques
//   * Fahraeus-Lindqvist axial lift (cell-free plasma layer!), 3D Jeffery tumbling, and parachute/slipper deformation!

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
    let f = fract(u);
    return mix(plaque_bins[i0], plaque_bins[i1], f);
}

// Returns vec2(lumen_center_y, lumen_half_height_R_y) at longitudinal coordinate x_um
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
    let half_h = RBC_THICK_UM * 0.5;

    let gx0 = clamp(i32(floor((pos.x / sz_x) * f32(GRID_W))), 0, i32(GRID_W) - 1);
    let gy0 = clamp(i32(floor((pos.y / sz_y) * f32(GRID_H))), 0, i32(GRID_H) - 1);

    var force = vec3<f32>(0.0);
    var torque = vec3<f32>(0.0);
    var contact_squash = 0.0;
    var contacts = 0u;
    var roul_links = 0u;

    // Smooth overlap-weighted world-space contact indentation vector (ZERO winner-take-all flipping!)
    var indent_vec_acc = vec3<f32>(0.0);
    var indent_w_sum = 0.0;

    // Rouleaux form naturally on the static slide, and only at low shear in the vessel (broken up by high flow!)
    let local_spd = length(vel);
    let phys_fib = select(0.36, 0.24 * exp(-local_spd * 0.012), is_vessel);

    for (var dy = -2; dy <= 2; dy = dy + 1) {
        let gy = gy0 + dy;
        if (gy < 0 || gy >= i32(GRID_H)) { continue; }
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
                if (d2 > 96.0 || d2 < 1e-6) { continue; }

                let dist = sqrt(d2);
                let dir = d_vec / dist;
                let o_axis = normalize(oc.axis_atp.xyz + vec3<f32>(0.0, 0.0, 1e-6));
                let o_r = oc.pos_r.w;

                let ext_i = disc_extent(dir, axis, rad, half_h);
                let ext_j = disc_extent(dir, o_axis, o_r, half_h);
                let eq_dist = (ext_i + ext_j) * 0.96;
                let gap = dist - eq_dist;

                let rel_v = oc.vel_o2.xyz - vel;

                if (gap < 0.0) {
                    let overlap_um = -gap;
                    let pen = overlap_um / max(eq_dist, 1.0);
                    let k_rep = (58.0 + spec_stiff * 20.0) * (0.88 + 0.12 * zeta);
                    force += dir * (pen * k_rep);

                    let v_rad = dot(rel_v, dir) * dir;
                    let v_tan = rel_v - v_rad;
                    force += v_rad * (4.0 * pen + 1.30) + v_tan * (1.35 * pen + 0.38);

                    let ax_dot = dot(dir, axis);
                    torque += cross(axis, dir) * (ax_dot * pen * 4.0);

                    let ind_d = clamp(overlap_um * 0.65, 0.0, 1.15);
                    indent_vec_acc += (-dir) * (ind_d * ind_d);
                    indent_w_sum += ind_d;

                    contact_squash += pen;
                    contacts += 1u;
                } else if (gap < 1.85) {
                    let lub_w = 1.0 / (gap + 0.35) - 1.0 / 2.20;
                    let v_rad = dot(rel_v, dir) * dir;
                    let v_tan = rel_v - v_rad;
                    force += v_rad * (lub_w * 0.55) + v_tan * (lub_w * 0.22);

                    let ax_sign = select(-1.0, 1.0, dot(axis, o_axis) >= 0.0);
                    let o_aligned = o_axis * ax_sign;
                    let face_dot = dot(axis, o_aligned);
                    let dir_along_ax = abs(dot(dir, axis));
                    let net_fib = max(0.0, phys_fib - 0.16 * zeta);

                    if (net_fib > 0.03 && roul_links < 2u && dir_along_ax > 0.58 && face_dot > 0.55) {
                        let w_roul = smoothstep(1.85, 0.0, gap) * smoothstep(0.58, 0.90, dir_along_ax) * net_fib;
                        let target_sp = RBC_THICK_UM - 0.15;
                        let pull = (dist - target_sp) * 5.6 * w_roul;
                        force -= dir * clamp(pull, -4.5, 7.0);

                        let avg_ax = normalize(axis + o_aligned + vec3<f32>(0.0, 0.0, 1e-4));
                        let lateral = d_vec - dot(d_vec, avg_ax) * avg_ax;
                        force -= lateral * (2.8 * w_roul);
                        torque += cross(axis, o_aligned) * (4.0 * w_roul);
                        torque += cross(axis, select(-dir, dir, dot(dir, axis) >= 0.0)) * (1.8 * w_roul);
                        force += rel_v * (1.10 * w_roul);
                        roul_links += 1u;
                    }
                }
            }
        }
    }

    // Real Hill O2 equilibrium
    o2_sat = mix(o2_sat, hill_o2_sat(params.ambient_o2), clamp(params.dt * 2.5, 0.01, 0.2));

    var target_stretch = 0.0;
    var target_cup = 0.0;

    if (!is_vessel) {
        // =====================================================================
        // MODE 0: STILL MICROSCOPE SLIDE (Smooth Overdamped Stokes + Pipette)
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
        force.z -= 0.72;

        // Silky-smooth low-frequency 37 C Brownian drift (ZERO high-frequency jitter!)
        let t_s = params.time * 0.95 + phase;
        let br_t = params.brownian_temp;
        let smooth_br = vec3<f32>(
            sin(t_s * 1.43 + f32(cid) * 0.37) + 0.5 * cos(t_s * 2.17 + f32(cid) * 1.13),
            cos(t_s * 1.29 + f32(cid) * 0.71) + 0.5 * sin(t_s * 1.97 - f32(cid) * 0.89),
            sin(t_s * 1.07 + f32(cid) * 1.41) * 0.35
        );
        let smooth_rot = vec3<f32>(
            sin(t_s * 0.85 + f32(cid) * 0.53),
            cos(t_s * 0.97 + f32(cid) * 0.97),
            sin(t_s * 0.73 - f32(cid) * 1.29)
        );
        force += smooth_br * (2.0 * br_t);
        torque += smooth_rot * (0.32 * br_t);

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

        vel = vel * exp(-16.0 * params.dt) + force * params.dt;
        let spd = length(vel);
        if (spd > 32.0) { vel *= (32.0 / spd); }
        pos += vel * params.dt;

        pos.x = clamp(pos.x, 3.0, sz_x - 3.0);
        pos.y = clamp(pos.y, 3.0, sz_y - 3.0);
        pos.z = clamp(pos.z, 1.1, params.world_depth - 1.1);
    } else {
        // =====================================================================
        // MODE 1: STRAIGHT 21:1 SIDE-CUT VESSEL / CAPILLARY (HAGEN-POISEUILLE + VENTURI + PLAQUES!)
        // =====================================================================
        let pulse = vessel_pulse_wave(params.heart_phase);
        let base_r = VESSEL_BASE_R_UM * params.vessel_tone * (1.0 + (pulse - 0.8) * 0.025);
        let z_c = params.world_depth * 0.5;
        let r_z = max(4.5, base_r);

        let yr0 = eval_lumen_yr(pos.x, base_r);
        let y_c = yr0.x;
        let r_y = yr0.y;
        let yr_p = eval_lumen_yr(pos.x + 3.0, base_r);
        let yr_m = eval_lumen_yr(pos.x - 3.0, base_r);
        let dyc_dx = (yr_p.x - yr_m.x) / 6.0;
        let dry_dx = (yr_p.y - yr_m.y) / 6.0;

        let dy_rel = (pos.y - y_c) / max(r_y, 2.0);
        let dz_rel = (pos.z - z_c) / max(r_z, 2.0);
        let r_norm2 = clamp(dy_rel * dy_rel + dz_rel * dz_rel, 0.0, 1.0);

        // Exact Hagen-Poiseuille + Venturi continuity:
        // Total flow Q scales as flow_q_scale (~ R^4), while local velocity accelerates as (R0^2 / (R_y * R_z)) through plaques!
        let area_ratio = clamp((VESSEL_BASE_R_UM * VESSEL_BASE_R_UM) / max(r_y * r_z, 9.0), 0.35, 14.0);
        let u_mean = 185.0 * params.drive_pressure * params.flow_q_scale * pulse * area_ratio;
        let u_x = min(2.0 * u_mean * max(0.08, 1.0 - r_norm2), 2400.0);
        // Exact radial incompressibility streamline funneling around plaques!
        let u_y = u_x * (dyc_dx + dy_rel * dry_dx);
        let u_plasma = vec3<f32>(u_x, u_y, 0.0);

        // Stokes hydrodynamic drag coupling the RBC to the flowing plasma
        let k_drag = 18.0;
        let v_next_fluid = u_plasma + force / k_drag;
        vel = mix(vel, v_next_fluid, 1.0 - exp(-k_drag * params.dt));

        // Real shear gradient -> 3D Jeffery tumbling + Fahraeus-Lindqvist axial lift (cell-free plasma layer!)
        let du_dy = -4.0 * u_mean * (pos.y - y_c) / max(r_y * r_y, 4.0);
        let du_dz = -4.0 * u_mean * (pos.z - z_c) / max(r_z * r_z, 4.0);
        let shear_mag = sqrt(du_dy * du_dy + du_dz * du_dz);

        // Fahraeus-Lindqvist radial lift gently migrates deformable RBCs ~2-3 um away from the endothelium!
        let lift_s = clamp(shear_mag * 0.015, 0.0, 12.0);
        vel.y -= dy_rel * lift_s * params.dt * 2.4;
        vel.z -= dz_rel * lift_s * params.dt * 2.4;

        // 3D Jeffery shear torque + parachute alignment when squeezing through narrow plaques / tight vessels!
        torque += vec3<f32>(0.0, du_dz * 0.16, -du_dy * 0.16);
        let squeeze_factor = smoothstep(14.0, 5.5, r_y);
        if (squeeze_factor > 0.05) {
            // In tight capillary/stenosis throats, RBCs align axis along flow X and cup into classic parachutes!
            let flow_ax = vec3<f32>(select(-1.0, 1.0, axis.x >= 0.0), 0.0, 0.0);
            torque += cross(axis, flow_ax) * (squeeze_factor * 14.0);
        }

        // Smooth physical confinement inside the 3D cylindrical vessel & plaque walls!
        let y_ext = disc_extent(vec3<f32>(0.0, 1.0, 0.0), axis, rad, half_h);
        let z_ext = disc_extent(vec3<f32>(0.0, 0.0, 1.0), axis, rad, half_h);
        let eff_ry = max(1.4, r_y - y_ext * 0.72);
        let eff_rz = max(1.6, r_z - z_ext * 0.72);
        let qy = (pos.y - y_c) / eff_ry;
        let qz = (pos.z - z_c) / eff_rz;
        let qr = sqrt(qy * qy + qz * qz);
        if (qr > 1.0) {
            let n_in = normalize(vec2<f32>(-qy / eff_ry, -qz / eff_rz) + vec2<f32>(1e-5, 0.0));
            let pen = (qr - 1.0) * min(eff_ry, eff_rz);
            pos.y += n_in.x * pen * 0.85;
            pos.z += n_in.y * pen * 0.85;
            // Endothelial wall friction & soft wall indentation when cells rub past plaques!
            let vn = vel.y * n_in.x + vel.z * n_in.y;
            if (vn < 0.0) {
                vel.y -= n_in.x * vn;
                vel.z -= n_in.y * vn;
            }
            vel.x *= (1.0 - clamp(pen * 0.12, 0.0, 0.45));
            indent_vec_acc += vec3<f32>(0.0, -n_in.x, -n_in.y) * (pen * pen);
            indent_w_sum += pen;
            contact_squash += pen * 0.35;
        }

        // Subtle low-frequency Brownian drift
        let t_s = params.time * 1.1 + phase;
        vel += vec3<f32>(sin(t_s * 1.3 + f32(cid)), cos(t_s * 1.1 + f32(cid) * 0.7), sin(t_s * 0.9 - f32(cid))) * (1.8 * params.brownian_temp * params.dt);

        let spd = length(vel);
        if (spd > 2400.0) { vel *= (2400.0 / spd); }
        pos += vel * params.dt;

        // Seamless periodic longitudinal circulation (x wraps 760 -> 0 um!)
        pos.x = ((pos.x % sz_x) + sz_x) % sz_x;
        pos.y = clamp(pos.y, VESSEL_CENTER_Y_UM - base_r - 2.0, VESSEL_CENTER_Y_UM + base_r + 2.0);
        pos.z = clamp(pos.z, 1.2, params.world_depth - 1.2);

        // Shear-induced elongation & capillary parachute cupping!
        target_stretch = clamp(shear_mag * 0.0055 + squeeze_factor * 0.28, 0.0, 0.40);
        target_cup = clamp(squeeze_factor * 0.58 + shear_mag * 0.0035, 0.0, 0.65);
    }

    omega = (omega + torque * params.dt) * exp(-11.0 * params.dt);
    let w_mag = length(omega);
    if (w_mag > 6.0) { omega *= (6.0 / w_mag); }
    axis = normalize(axis + cross(omega, axis) * params.dt + vec3<f32>(0.0, 0.0, 1e-6));

    // Viscoelastic soft-body deformation (~150 ms recovery!)
    let dt_relax = clamp(params.dt * 6.0, 0.015, 0.28);
    let inv_stiff = 1.0 / max(spec_stiff, 0.45);
    let t_str = clamp(target_stretch * inv_stiff, 0.0, 0.40);
    let t_cup = clamp((target_cup + contact_squash * 0.10) * inv_stiff, 0.0, 0.65);
    let t_sq = clamp(contact_squash * 0.28 * inv_stiff, 0.0, 0.48);
    deform = mix(deform, vec4<f32>(t_str, 0.0, t_cup, t_sq), dt_relax);

    // Smooth low-pass filtered WORLD-SPACE indentation vector (ZERO jumping between neighbors!)
    let vec_len = length(indent_vec_acc);
    if (indent_w_sum > 0.02 && vec_len > 1e-4) {
        let target_dir = indent_vec_acc / vec_len;
        let target_depth = clamp((vec_len / max(indent_w_sum, 0.05)) * inv_stiff, 0.0, 1.15);
        let cur_dir = select(target_dir, normalize(mix(indent.xyz, target_dir, dt_relax * 1.4) + vec3<f32>(1e-5, 0.0, 0.0)), indent.w > 0.02);
        indent = vec4<f32>(cur_dir, mix(indent.w, target_depth, dt_relax * 1.4));
    } else {
        indent.w *= exp(-params.dt * 6.0);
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
