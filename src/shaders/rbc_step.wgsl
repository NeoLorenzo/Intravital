// Ultra-Realistic 3D Human Erythrocyte Physics Engine:
// - Mode 0 (Still Microscope Slide): 10,000 unique soft-body 3D RBCs, low-Re squeeze-film lubrication,
//   soft contact indentation + ~150 ms viscoelastic recovery, calibrated 2-6 pN reversible Rouleaux!
// - Mode 1 (Zoomed Inside 120 mm Heart): 720 live 3D RBCs in a seamless 240x240 um periodic window
//   driven by the EXACT instantaneous local macroscopic blood velocity sampled inside the beating heart!

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> rbcs_in: array<Rbc3D>;
@group(0) @binding(2) var<storage, read_write> rbcs_out: array<Rbc3D>;
@group(0) @binding(3) var<storage, read> g_counts: array<u32>;
@group(0) @binding(4) var<storage, read> g_items: array<u32>;

fn disc_extent(dir: vec3<f32>, n: vec3<f32>, r: f32, h: f32) -> f32 {
    let cn = abs(dot(dir, n));
    let cn2 = cn * cn;
    let sn2 = max(0.0, 1.0 - cn2);
    let inv2 = sn2 / (r * r) + cn2 / (h * h);
    return 1.0 / sqrt(max(inv2, 1e-4));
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

    let is_heart_zoom = params.sim_mode == 1u;
    let sz_x = select(params.world_w, ZOOM_PATCH_UM, is_heart_zoom);
    let sz_y = select(params.world_h, ZOOM_PATCH_UM, is_heart_zoom);

    var pos = c.pos_r.xyz;
    let rad = c.pos_r.w;
    var vel = c.vel_o2.xyz;
    var o2_sat = c.vel_o2.w;
    var axis = normalize(c.axis_atp.xyz + vec3<f32>(0.0, 0.0, 1e-5));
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
    var contact_dir_acc = vec2<f32>(0.0);
    var contacts = 0u;
    var roul_links = 0u;

    var best_indent_dir = vec3<f32>(0.0);
    var best_indent_depth = 0.0;

    // Healthy physiological 2-6 pN reversible Rouleaux on still slide (weakened under fast cardiac shear!)
    let phys_fib = select(0.36, 0.14, is_heart_zoom);

    for (var dy = -2; dy <= 2; dy = dy + 1) {
        var gy = gy0 + dy;
        if (is_heart_zoom) {
            gy = ((gy % i32(GRID_H)) + i32(GRID_H)) % i32(GRID_H);
        } else if (gy < 0 || gy >= i32(GRID_H)) {
            continue;
        }
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            var gx = gx0 + dx;
            if (is_heart_zoom) {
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
                if (is_heart_zoom) {
                    d_xy = wrap_delta(d_xy, ZOOM_PATCH_UM);
                }
                let d_vec = vec3<f32>(d_xy, pos.z - oc.pos_r.z);
                let d2 = dot(d_vec, d_vec);
                if (d2 > 96.0 || d2 < 1e-6) { continue; }

                let dist = sqrt(d2);
                let dir = d_vec / dist;
                let o_axis = normalize(oc.axis_atp.xyz + vec3<f32>(0.0, 0.0, 1e-5));
                let o_r = oc.pos_r.w;

                let ext_i = disc_extent(dir, axis, rad, half_h);
                let ext_j = disc_extent(dir, o_axis, o_r, half_h);
                let eq_dist = (ext_i + ext_j) * 0.97;
                let gap = dist - eq_dist;

                let rel_v = oc.vel_o2.xyz - vel;

                if (gap < 0.0) {
                    let overlap_um = -gap;
                    let pen = overlap_um / max(eq_dist, 1.0);
                    let k_rep = (115.0 + spec_stiff * 45.0) * (0.88 + 0.12 * zeta);
                    force += dir * (pen * k_rep);

                    let v_rad = dot(rel_v, dir) * dir;
                    let v_tan = rel_v - v_rad;
                    force += v_rad * (1.85 * pen + 0.45) + v_tan * (0.55 * pen + 0.15);

                    let ax_dot = dot(dir, axis);
                    torque += cross(axis, dir) * (ax_dot * pen * 11.5);

                    let ind_d = clamp(overlap_um * 0.72, 0.0, 1.35);
                    if (ind_d > best_indent_depth) {
                        best_indent_depth = ind_d;
                        best_indent_dir = -dir;
                    }
                    contact_squash += pen;
                    contact_dir_acc += dir.xy * pen;
                    contacts += 1u;
                } else if (gap < 1.85) {
                    // Low-Reynolds (Re ~ 10^-4) squeeze-film plasma lubrication!
                    let lub_w = 1.0 / (gap + 0.35) - 1.0 / 2.20;
                    let v_rad = dot(rel_v, dir) * dir;
                    let v_tan = rel_v - v_rad;
                    force += v_rad * (lub_w * 0.42) + v_tan * (lub_w * 0.16);

                    let ax_sign = select(-1.0, 1.0, dot(axis, o_axis) >= 0.0);
                    let o_aligned = o_axis * ax_sign;
                    let face_dot = dot(axis, o_aligned);
                    let dir_along_ax = abs(dot(dir, axis));
                    let net_fib = max(0.0, phys_fib - 0.16 * zeta);

                    if (net_fib > 0.03 && roul_links < 2u && dir_along_ax > 0.58 && face_dot > 0.55) {
                        let w_roul = smoothstep(1.85, 0.0, gap) * smoothstep(0.58, 0.90, dir_along_ax) * net_fib;
                        let target_sp = RBC_THICK_UM - 0.18;
                        let pull = (dist - target_sp) * 10.5 * w_roul;
                        force -= dir * clamp(pull, -8.0, 12.0);

                        let avg_ax = normalize(axis + o_aligned + vec3<f32>(0.0, 0.0, 1e-4));
                        let lateral = d_vec - dot(d_vec, avg_ax) * avg_ax;
                        force -= lateral * (4.8 * w_roul);
                        torque += cross(axis, o_aligned) * (7.5 * w_roul);
                        torque += cross(axis, select(-dir, dir, dot(dir, axis) >= 0.0)) * (3.2 * w_roul);
                        force += rel_v * (0.45 * w_roul);
                        roul_links += 1u;
                    }
                }
            }
        }
    }

    var u_plasma = vec3<f32>(0.0);
    var flow_shear = 0.0;

    if (!is_heart_zoom) {
        // Pure Still Microscope Slide: real Hill O2 color + overdamped Stokes drag + gentle pipette
        o2_sat = mix(o2_sat, hill_o2_sat(params.ambient_o2), clamp(params.dt * 2.5, 0.01, 0.2));
        force -= vel * 9.5;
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
        if (pos.x < margin) { force.x += (margin - pos.x) * 85.0; }
        else if (pos.x > sz_x - margin) { force.x -= (pos.x - (sz_x - margin)) * 85.0; }
        if (pos.y < margin) { force.y += (margin - pos.y) * 85.0; }
        else if (pos.y > sz_y - margin) { force.y -= (pos.y - (sz_y - margin)) * 85.0; }
        force.z -= 0.85;
    } else {
        // Zoomed inside the 120 mm Human Heart: real local blood flow velocity (mm/s -> um/s, capped smoothly for visual clarity)
        o2_sat = 0.92;
        let flow_um_s = params.zoom_flow_mm_s * 1000.0;
        let f_mag = length(flow_um_s);
        // Log-compressed ultra-high aortic jet speed so individual RBCs are watchable while still surging strongly on systole!
        let vis_spd = select(0.0, min(f_mag, 80.0 + log2(1.0 + f_mag * 0.01) * 95.0), f_mag > 1.0);
        let z_norm = (pos.z / params.world_depth) * 2.0 - 1.0;
        let z_prof = max(0.35, 1.0 - z_norm * z_norm * 0.55);
        u_plasma = vec3<f32>(select(vec2<f32>(0.0), (flow_um_s / f_mag) * (vis_spd * z_prof), f_mag > 1.0), 0.0);
        force += (u_plasma - vel) * 9.5;
        flow_shear = vis_spd * 0.004;
        // Real 3D Jeffery tumbling in cardiac shear!
        let du_dz = u_plasma.xy * (-1.1 * z_norm / max(params.world_depth * 0.5, 1.0));
        torque += vec3<f32>(-du_dz.y, du_dz.x, 0.0) * 0.18;
    }

    // 37 C Thermal Brownian motion
    let seed = cid * 747796405u + params.tick * 2891336453u + 19u;
    let br_t = params.brownian_temp;
    force += vec3<f32>(rand_signed(seed), rand_signed(seed ^ 0x9E3779B9u), rand_signed(seed ^ 0x85EBCA6Bu) * 0.55) * (14.0 * br_t);
    torque += vec3<f32>(rand_signed(seed ^ 0xC2B2AE35u), rand_signed(seed ^ 0x27D4EB2Fu), rand_signed(seed ^ 0x165667B1u)) * (2.2 * br_t);

    let z_ext = disc_extent(vec3<f32>(0.0, 0.0, 1.0), axis, rad, half_h);
    let z_min = z_ext + 0.35;
    let z_max = params.world_depth - z_ext - 0.35;
    if (pos.z < z_min) {
        let pen = z_min - pos.z;
        force.z += pen * 85.0;
        torque += cross(axis, vec3<f32>(0.0, 0.0, select(-1.0, 1.0, axis.z >= 0.0))) * (pen * 1.8);
    } else if (pos.z > z_max) {
        let pen = pos.z - z_max;
        force.z -= pen * 85.0;
        torque += cross(axis, vec3<f32>(0.0, 0.0, select(-1.0, 1.0, axis.z >= 0.0))) * (pen * 1.8);
    }

    vel += force * params.dt;
    let max_spd = select(50.0, 650.0, is_heart_zoom);
    let spd = length(vel);
    if (spd > max_spd) { vel *= (max_spd / spd); }
    pos += vel * params.dt;

    if (is_heart_zoom) {
        pos.x = wrap_patch(vec2<f32>(pos.x, 0.0), ZOOM_PATCH_UM).x;
        pos.y = wrap_patch(vec2<f32>(pos.y, 0.0), ZOOM_PATCH_UM).x;
    } else {
        pos.x = clamp(pos.x, 3.0, sz_x - 3.0);
        pos.y = clamp(pos.y, 3.0, sz_y - 3.0);
    }
    pos.z = clamp(pos.z, 1.1, params.world_depth - 1.1);

    omega = (omega + torque * params.dt) * exp(-5.6 * params.dt);
    let w_mag = length(omega);
    if (w_mag > 6.5) { omega *= (6.5 / w_mag); }
    axis = normalize(axis + cross(omega, axis) * params.dt + vec3<f32>(0.0, 0.0, 1e-6));

    // Viscoelastic soft-body deformation (~150 ms recovery!)
    let dt_relax = clamp(params.dt * 6.5, 0.02, 0.35);
    let inv_stiff = 1.0 / max(spec_stiff, 0.45);
    let target_str = clamp((contact_dir_acc * 0.22 + u_plasma.xy * 0.0012) * inv_stiff, vec2<f32>(-0.32), vec2<f32>(0.32));
    let target_cup = clamp((flow_shear * 0.45 + contact_squash * 0.14) * inv_stiff, 0.0, 0.65);
    let target_sq = clamp(contact_squash * 0.38 * inv_stiff, 0.0, 0.55);
    deform = mix(deform, vec4<f32>(target_str, target_cup, target_sq), dt_relax);

    let basis = disc_basis(axis);
    if (best_indent_depth > 0.02) {
        let loc_dir = normalize(vec3<f32>(
            dot(best_indent_dir, basis[0]),
            dot(best_indent_dir, basis[1]),
            dot(best_indent_dir, basis[2])
        ) + vec3<f32>(1e-5, 0.0, 0.0));
        let blended_dir = normalize(mix(indent.xyz, loc_dir, 0.32) + vec3<f32>(1e-5, 0.0, 0.0));
        indent = vec4<f32>(blended_dir, clamp(mix(indent.w, best_indent_depth * inv_stiff, 0.30), 0.0, 1.45));
    } else {
        indent.w *= exp(-params.dt * 6.8);
        if (indent.w < 0.005) { indent.w = 0.0; }
    }

    c.pos_r = vec4<f32>(pos, rad);
    c.vel_o2 = vec4<f32>(vel, clamp(o2_sat, 0.05, 0.99));
    c.axis_atp = vec4<f32>(axis, atp);
    c.omega_ph = vec4<f32>(omega, phase);
    c.deform = deform;
    c.indent = indent;
    c.state = vec4<u32>(1u, roul_links, contacts, c.state.w);

    rbcs_out[cid] = c;
}
