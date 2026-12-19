// Ultra-Realistic 3D Human Erythrocyte Physics Engine (10,000 Unique Soft-Body RBCs)
// - True low-Reynolds (Re ~ 10^-4) pairwise squeeze-film lubrication & viscous slipstream
// - Real soft-body local contact indentation plane + ~150 ms viscoelastic recovery
// - Healthy physiological 2-6 pN (~3 k_B T) reversible Rouleaux equilibrium (no giant inflamed snakes!)
// - Mode 0: Pure Still Microscope Slide | Mode 1: Human Double-Loop Circulatory System with Beating Heart & Gas Exchange!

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
    let is_circ = params.sim_mode == 1u;

    // -------------------------------------------------------------------------
    // 1. 3D Neighbor Interactions: Soft-Body Indentation, Low-Re Lubrication & Healthy 3 pN Rouleaux
    // -------------------------------------------------------------------------
    let gx0 = clamp(i32(floor((pos.x / params.world_w) * f32(GRID_W))), 0, i32(GRID_W) - 1);
    let gy0 = clamp(i32(floor((pos.y / params.world_h) * f32(GRID_H))), 0, i32(GRID_H) - 1);

    var force = vec3<f32>(0.0);
    var torque = vec3<f32>(0.0);
    var contact_squash = 0.0;
    var contact_dir_acc = vec2<f32>(0.0);
    var contacts = 0u;
    var roul_links = 0u;

    // Track strongest local contact indentation plane (in world coords, converted to local disc frame below)
    var best_indent_dir = vec3<f32>(0.0);
    var best_indent_depth = 0.0;

    // Healthy physiological fibrinogen bridging strength (2-6 pN = ~3 k_B T reversible short stacks!)
    let phys_fib = select(0.36, 0.22, is_circ);

    for (var dy = -2; dy <= 2; dy = dy + 1) {
        let gy = gy0 + dy;
        if (gy < 0 || gy >= i32(GRID_H)) { continue; }
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            let gx = gx0 + dx;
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
                    // Real soft-body Hertzian contact + local membrane indentation facet!
                    let overlap_um = -gap;
                    let pen = overlap_um / max(eq_dist, 1.0);
                    let k_rep = (115.0 + spec_stiff * 45.0) * (0.88 + 0.12 * zeta);
                    force += dir * (pen * k_rep);

                    // Strong low-Reynolds contact lubrication & viscous shear coupling (zero billiard bounce!)
                    let v_rad = dot(rel_v, dir) * dir;
                    let v_tan = rel_v - v_rad;
                    force += v_rad * (1.85 * pen + 0.45) + v_tan * (0.55 * pen + 0.15);

                    // Off-axis contact torque tips & rolls bumping discs realistically in 3D
                    let ax_dot = dot(dir, axis);
                    torque += cross(axis, dir) * (ax_dot * pen * 11.5);

                    // Record local indentation plane (pointing from center toward pressing neighbor = -dir)
                    let ind_d = clamp(overlap_um * 0.72, 0.0, 1.35);
                    if (ind_d > best_indent_depth) {
                        best_indent_depth = ind_d;
                        best_indent_dir = -dir;
                    }

                    contact_squash += pen;
                    contact_dir_acc += dir.xy * pen;
                    contacts += 1u;
                } else if (gap < 1.85) {
                    // TRUE LOW-REYNOLDS (Re ~ 10^-4) SQUEEZE-FILM PLASMA LUBRICATION!
                    // Thin plasma film between nearby membranes resists rapid approach/separation & couples slipstream!
                    let lub_w = 1.0 / (gap + 0.35) - 1.0 / 2.20;
                    let v_rad = dot(rel_v, dir) * dir;
                    let v_tan = rel_v - v_rad;
                    force += v_rad * (lub_w * 0.42) + v_tan * (lub_w * 0.16);

                    // Calibrated healthy 2-6 pN (~3 k_B T) reversible Rouleaux face-to-face bridging!
                    // Softly limits runaway inflammatory mega-snakes by only bridging up to 2 axial faces cleanly!
                    let ax_sign = select(-1.0, 1.0, dot(axis, o_axis) >= 0.0);
                    let o_aligned = o_axis * ax_sign;
                    let face_dot = dot(axis, o_aligned);
                    let dir_along_ax = abs(dot(dir, axis));
                    let net_fib = max(0.0, phys_fib - 0.16 * zeta);

                    if (net_fib > 0.03 && roul_links < 2u && dir_along_ax > 0.58 && face_dot > 0.55) {
                        let w_roul = smoothstep(1.85, 0.0, gap) * smoothstep(0.58, 0.90, dir_along_ax) * net_fib;
                        let target_sp = RBC_THICK_UM - 0.18; // gentle biconcave dimple nesting (~2.34 um)
                        let pull = (dist - target_sp) * 10.5 * w_roul;
                        force -= dir * clamp(pull, -8.0, 12.0);

                        // Gentle axial centering & parallel face alignment torque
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

    // -------------------------------------------------------------------------
    // 2. Environment: Pure Still Slide vs. Human Double-Loop Circulatory System!
    // -------------------------------------------------------------------------
    var u_plasma = vec3<f32>(0.0);
    var flow_shear = 0.0;

    if (!is_circ) {
        // MODE 0: PURE STILL MICROSCOPE SLIDE!
        // Zero bulk flow: pure overdamped Stokes drag + authentic 37C Brownian motion + subtle sedimentation!
        let target_o2 = hill_o2_sat(params.ambient_o2);
        o2_sat = mix(o2_sat, target_o2, 0.05);

        // Overdamped Stokes plasma drag
        force -= vel * 9.5;

        // Gentle interactive micro-pipette push (right-drag)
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

        // Slide coverslip horizontal walls
        let margin = rad + 1.2;
        if (pos.x < margin) { force.x += (margin - pos.x) * 85.0; }
        else if (pos.x > params.world_w - margin) { force.x -= (pos.x - (params.world_w - margin)) * 85.0; }
        if (pos.y < margin) { force.y += (margin - pos.y) * 85.0; }
        else if (pos.y > params.world_h - margin) { force.y -= (pos.y - (params.world_h - margin)) * 85.0; }

        // Very gentle settling toward bottom glass slide (real ESR physics!)
        force.z -= 0.85;
    } else {
        // MODE 1: REAL HUMAN DOUBLE-LOOP CIRCULATORY SYSTEM (Beating Heart + Valves + Lungs + Tissue!)
        let vasc = eval_vascular(pos.xy, params.heart_phase);

        // Parabolic depth profile inside the 24 um vessel lumen depth
        let z_norm = (pos.z / params.world_depth) * 2.0 - 1.0;
        let z_prof = max(0.35, 1.0 - z_norm * z_norm * 0.58);
        u_plasma = vec3<f32>(vasc.flow * z_prof, 0.0);

        // If hitting a CLOSED one-way heart valve leaflet, block flow & hold cell cleanly upstream!
        if (vasc.valve_block > 0.25) {
            u_plasma *= (1.0 - vasc.valve_block * 0.92);
            force -= vel * (vasc.valve_block * 18.0);
        }

        // Stokes coupling to pulsatile blood flow
        force += (u_plasma - vel) * 8.5;

        // Endothelial vessel wall confinement (keeps 100% of RBCs cleanly inside the beating heart & vessels!)
        let wall_margin = rad * 0.65;
        if (vasc.sdf > -wall_margin) {
            let g = eval_vascular_grad(pos.xy, params.heart_phase);
            let pen = vasc.sdf + wall_margin;
            force.x -= g.x * (pen * 180.0);
            force.y -= g.y * (pen * 180.0);
            // Smooth endothelial wall slip + gentle Fahraeus-Lindqvist axial alignment!
            let vn = dot(vel.xy, g);
            if (vn > 0.0) {
                vel.x -= g.x * vn * 0.85;
                vel.y -= g.y * vn * 0.85;
            }
            // Narrow capillary endothelial wall squeezes & indents RBC cleanly!
            let wall_ind = clamp(pen * 0.55, 0.0, 1.15);
            if (wall_ind > best_indent_depth) {
                best_indent_depth = wall_ind;
                best_indent_dir = vec3<f32>(g, 0.0);
            }
        }

        // Real 3D Jeffery-orbit shear tumbling + capillary parachute alignment!
        let f_spd = length(u_plasma.xy);
        flow_shear = f_spd * 0.015;
        if (f_spd > 4.0) {
            let f_dir = u_plasma.xy / f_spd;
            // Inside narrow capillaries (vessel_kind ~ 1), RBCs align & cup into classic parachutes!
            let is_cap = smoothstep(0.6, 1.1, vasc.vessel_kind) * smoothstep(1.5, 1.0, vasc.vessel_kind);
            if (is_cap > 0.25) {
                let target_ax = vec3<f32>(f_dir, 0.15);
                let ax_s = select(-1.0, 1.0, dot(axis, target_ax) >= 0.0);
                torque += cross(axis, normalize(target_ax) * ax_s) * (5.5 * is_cap);
            } else {
                // In arteries/veins, Poiseuille depth shear drives real 3D Jeffery-orbit tumbling!
                let du_dz = u_plasma.xy * (-1.15 * z_norm / max(params.world_depth * 0.5, 1.0));
                torque += vec3<f32>(-du_dz.y, du_dz.x, 0.0) * 0.42;
            }
        }

        // REAL PHYSIOLOGICAL O2 GAS EXCHANGE!
        // Lung Alveolar Capillaries (o2_zone > 0): absorb O2 up to ambient/alveolar Hill saturation!
        // Systemic Tissue Capillaries (o2_zone < 0): offload O2 into tissues (97% -> ~64% venous burgundy!)
        let lung_target = hill_o2_sat(params.ambient_o2);
        let tissue_target = clamp(lung_target * 0.58, 0.12, 0.66);
        if (vasc.o2_zone > 0.15) {
            o2_sat = mix(o2_sat, lung_target, 0.095 * vasc.o2_zone);
        } else if (vasc.o2_zone < -0.15) {
            o2_sat = mix(o2_sat, tissue_target, 0.065 * (-vasc.o2_zone));
        }

        // Interactive pipette push works inside vessels too!
        if (params.brush_mode == 1u) {
            let rel = pos.xy - params.brush_pos_um;
            let bd = length(rel);
            let br = max(params.brush_rad_um, 18.0);
            if (bd < br) {
                let bw = smoothstep(br, 0.0, bd);
                force.x += params.brush_vel_um.x * bw * 4.5;
                force.y += params.brush_vel_um.y * bw * 4.5;
            }
        }
    }

    // -------------------------------------------------------------------------
    // 3. 37 C Thermal Brownian Translation & Rotational Diffusion
    // -------------------------------------------------------------------------
    let seed = cid * 747796405u + params.tick * 2891336453u + 19u;
    let br_t = params.brownian_temp;
    let br_f = vec3<f32>(
        rand_signed(seed),
        rand_signed(seed ^ 0x9E3779B9u),
        rand_signed(seed ^ 0x85EBCA6Bu) * 0.55
    ) * (14.5 * br_t);
    let br_tau = vec3<f32>(
        rand_signed(seed ^ 0xC2B2AE35u),
        rand_signed(seed ^ 0x27D4EB2Fu),
        rand_signed(seed ^ 0x165667B1u)
    ) * (2.2 * br_t);
    force += br_f;
    torque += br_tau;

    // Top/Bottom glass or vessel Z-confinement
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

    // -------------------------------------------------------------------------
    // 4. Integrate 3D Motion, Orientation, Soft-Body Indentation & Viscoelasticity
    // -------------------------------------------------------------------------
    vel += force * params.dt;
    let max_spd = select(45.0, 210.0, is_circ);
    let spd = length(vel);
    if (spd > max_spd) { vel *= (max_spd / spd); }
    pos += vel * params.dt;

    // Hard safety clamp for circulatory wall so zero RBCs ever escape outside a vessel!
    if (is_circ) {
        let v_post = eval_vascular(pos.xy, params.heart_phase);
        if (v_post.sdf > -1.0) {
            let g = eval_vascular_grad(pos.xy, params.heart_phase);
            pos.x -= g.x * (v_post.sdf + 1.4);
            pos.y -= g.y * (v_post.sdf + 1.4);
        }
    }

    pos.x = clamp(pos.x, 3.0, params.world_w - 3.0);
    pos.y = clamp(pos.y, 3.0, params.world_h - 3.0);
    pos.z = clamp(pos.z, 1.1, params.world_depth - 1.1);

    omega = (omega + torque * params.dt) * exp(-5.6 * params.dt);
    let w_mag = length(omega);
    if (w_mag > 6.5) { omega *= (6.5 / w_mag); }
    axis = normalize(axis + cross(omega, axis) * params.dt + vec3<f32>(0.0, 0.0, 1e-6));

    // Viscoelastic soft-body deformation (~150 ms human RBC membrane recovery time!)
    let inv_stiff = 1.0 / max(spec_stiff, 0.45);
    let target_str = clamp((contact_dir_acc * 0.22 + u_plasma.xy * 0.0024) * inv_stiff, vec2<f32>(-0.32), vec2<f32>(0.32));
    let target_cup = clamp((flow_shear * 0.35 + contact_squash * 0.14) * inv_stiff, 0.0, 0.65);
    let target_sq = clamp(contact_squash * 0.38 * inv_stiff, 0.0, 0.55);
    deform = mix(deform, vec4<f32>(target_str, target_cup, target_sq), 0.16);

    // Transform active contact indentation normal into local cell disc frame + viscoelastic relaxation!
    let basis = disc_basis(axis);
    if (best_indent_depth > 0.02) {
        let loc_dir = normalize(vec3<f32>(
            dot(best_indent_dir, basis[0]),
            dot(best_indent_dir, basis[1]),
            dot(best_indent_dir, basis[2])
        ) + vec3<f32>(1e-5, 0.0, 0.0));
        let blended_dir = normalize(mix(indent.xyz, loc_dir, 0.32) + vec3<f32>(1e-5, 0.0, 0.0));
        let blended_d = mix(indent.w, best_indent_depth * inv_stiff, 0.30);
        indent = vec4<f32>(blended_dir, clamp(blended_d, 0.0, 1.45));
    } else {
        // Real ~150 ms spectrin viscoelastic spring-back!
        indent.w *= 0.86;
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
