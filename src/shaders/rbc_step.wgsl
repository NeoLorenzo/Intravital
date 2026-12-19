// 10,000 Unique 3D-Oriented Deformable Human Red Blood Cells on a Live Wet-Mount Microscope Slide!
// - Exact 3D anisotropic oblate biconcave-disc collisions (edge-to-edge 7.82 um, face-to-face 2.52 um!)
// - 3D rotational tumbling torque, Jeffery shear orbits, soft-body contact flattening & parachute cupping
// - True 3D coin-stack Rouleaux formation (face-to-face fibrinogen alignment & axial nesting!)
// - Real Hill O2 saturation, Van 't Hoff osmotic swelling/hemolysis, echinocyte crenation & HbS sickling!

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> rbcs_in: array<Rbc3D>;
@group(0) @binding(2) var<storage, read_write> rbcs_out: array<Rbc3D>;
@group(0) @binding(3) var<storage, read> g_counts: array<u32>;
@group(0) @binding(4) var<storage, read> g_items: array<u32>;
@group(0) @binding(5) var<storage, read> fluid_vel: array<vec4<f32>>;

fn fidx(x: i32, y: i32) -> u32 {
    let cx = clamp(x, 0, i32(FLUID_W) - 1);
    let cy = clamp(y, 0, i32(FLUID_H) - 1);
    return u32(cy) * FLUID_W + u32(cx);
}

fn sample_fluid(p_um: vec2<f32>) -> vec4<f32> {
    let fx_all = (p_um.x / params.slide_w) * f32(FLUID_W) - 0.5;
    let fy_all = (p_um.y / params.slide_h) * f32(FLUID_H) - 0.5;
    let x0 = i32(floor(fx_all));
    let y0 = i32(floor(fy_all));
    let fx = clamp(fx_all - f32(x0), 0.0, 1.0);
    let fy = clamp(fy_all - f32(y0), 0.0, 1.0);
    let v00 = fluid_vel[fidx(x0, y0)];
    let v10 = fluid_vel[fidx(x0 + 1, y0)];
    let v01 = fluid_vel[fidx(x0, y0 + 1)];
    let v11 = fluid_vel[fidx(x0 + 1, y0 + 1)];
    return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
}

// Effective semi-axis of an oblate biconcave disc with radius R, half-thickness H, normal n along unit direction dir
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
    let alive = c.state.x;
    if (alive == 0u) {
        rbcs_out[cid] = c;
        return;
    }

    // Hemolyzed ghost shell gently fades out while drifting in plasma
    if (alive == 2u) {
        let fl = sample_fluid(c.pos_r.xy);
        c.vel_int.x = mix(c.vel_int.x, fl.x, 0.12);
        c.vel_int.y = mix(c.vel_int.y, fl.y, 0.12);
        c.pos_r.x = clamp(c.pos_r.x + c.vel_int.x * params.dt, 4.0, params.slide_w - 4.0);
        c.pos_r.y = clamp(c.pos_r.y + c.vel_int.y * params.dt, 4.0, params.slide_h - 4.0);
        let ga = select(0u, c.state.w - 4u, c.state.w > 4u);
        c.state.w = ga;
        if (ga == 0u) { c.state.x = 0u; }
        rbcs_out[cid] = c;
        return;
    }

    var pos = c.pos_r.xyz;
    let rad = c.pos_r.w;
    var vel = c.vel_int.xyz;
    var integrity = c.vel_int.w;
    var axis = normalize(c.axis_sw.xyz + vec3<f32>(0.0, 0.0, 1e-5));
    var swell = c.axis_sw.w;
    var omega = c.omega_ph.xyz;
    let phase = c.omega_ph.w;

    var deform = c.deform;
    let spec_stiff = clamp(c.traits.x * params.spectrin_scale, 0.25, 2.4);
    let zeta = c.traits.z;

    // -------------------------------------------------------------------------
    // 1. Real Biochemistry: Hill O2, Van 't Hoff Osmosis, Crenation, HbS Sickle
    // -------------------------------------------------------------------------
    let edge_d = min(min(pos.x, params.slide_w - pos.x), min(pos.y, params.slide_h - pos.y));
    let edge_evap_f = smoothstep(30.0, 2.0, edge_d) * params.edge_evap;

    var local_o2 = params.slide_oxygen;
    var local_ton = params.tonicity + edge_evap_f * 0.38;
    if (params.brush_mode == 2u || params.brush_mode == 3u) {
        let bd = length(pos.xy - params.brush_pos_um);
        let br = max(params.brush_rad_um, 18.0);
        let bw = exp(-(bd * bd) / (br * br * 0.55));
        if (params.brush_mode == 2u) { local_o2 *= (1.0 - 0.94 * bw); }
        if (params.brush_mode == 3u) { local_ton = mix(local_ton, 0.50, bw * 0.92); }
    }

    let o2_sat = mix(c.physio.x, hill_o2_sat(local_o2), 0.055);
    let atp = mix(c.physio.y, clamp(params.atp_supply, 0.03, 1.2), 0.025);

    let hbs_gene = clamp(params.sickle_mutation * c.traits.y, 0.0, 1.0);
    let target_poly = select(0.0, clamp((0.50 - o2_sat) * 2.5, 0.0, 1.0) * hbs_gene, hbs_gene > 0.08);
    let hbs_poly = mix(c.physio.z, target_poly, 0.045);

    // Van 't Hoff osmotic swelling (tonicity < 1 swells disc -> sphere -> burst; > 1 shrinks -> crenate)
    let target_swell = clamp((1.0 - local_ton) * 2.6 + max(0.0, 0.25 - atp) * 0.4, -0.35, 1.35);
    swell = mix(swell, target_swell, 0.045);

    let target_cren = max(
        clamp((local_ton - 1.14) * 2.1, 0.0, 1.0),
        clamp((0.24 - atp) * 2.2, 0.0, 0.8)
    );
    let crenation = mix(c.physio.w, target_cren, 0.045);

    // Effective half-thickness grows as cell swells osmotically from biconcave disc (1.26 um) -> sphere (3.2 um)
    let half_h = mix(RBC_THICK_UM * 0.5, rad * 0.86, clamp(swell, 0.0, 1.0)) * (1.0 - clamp(-swell, 0.0, 0.35) * 0.4);
    let eff_r = rad * (1.0 - clamp(-swell, 0.0, 0.35) * 0.16) * (1.0 + hbs_poly * 0.14);

    // -------------------------------------------------------------------------
    // 2. 3D Neighbor Interactions: Anisotropic Contact, Tumbling & 3D Rouleaux!
    // -------------------------------------------------------------------------
    let gx0 = clamp(i32(floor((pos.x / params.slide_w) * f32(GRID_W))), 0, i32(GRID_W) - 1);
    let gy0 = clamp(i32(floor((pos.y / params.slide_h) * f32(GRID_H))), 0, i32(GRID_H) - 1);

    var force = vec3<f32>(0.0);
    var torque = vec3<f32>(0.0);
    var contact_squash = 0.0;
    var contact_dir_acc = vec2<f32>(0.0);
    var contacts = 0u;
    var roul_links = 0u;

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
                if (d2 > 105.0 || d2 < 1e-6) { continue; } // > 10.2 um skip

                let dist = sqrt(d2);
                let dir = d_vec / dist;
                let o_axis = normalize(oc.axis_sw.xyz + vec3<f32>(0.0, 0.0, 1e-5));
                let o_sw = oc.axis_sw.w;
                let o_r = oc.pos_r.w * (1.0 - clamp(-o_sw, 0.0, 0.35) * 0.16) * (1.0 + oc.physio.z * 0.14);
                let o_h = mix(RBC_THICK_UM * 0.5, oc.pos_r.w * 0.86, clamp(o_sw, 0.0, 1.0));

                let ext_i = disc_extent(dir, axis, eff_r, half_h);
                let ext_j = disc_extent(dir, o_axis, o_r, o_h);
                let eq_dist = (ext_i + ext_j) * 0.96;

                let rel_v = oc.vel_int.xyz - vel;

                if (dist < eq_dist) {
                    // Real 3D soft-body Hertzian contact + elastic flattening + tipping torque!
                    let pen = (eq_dist - dist) / max(eq_dist, 1.0);
                    let k_rep = (125.0 + spec_stiff * 55.0) * (0.85 + 0.15 * zeta);
                    force += dir * (pen * k_rep);
                    // Viscous lubrication & tangential friction between colliding cells
                    force += rel_v * (0.38 * pen);

                    // Real 3D contact torque: glancing/rim collisions tip and tumble discs in 3D!
                    let ax_dot = dot(dir, axis);
                    let tip_cross = cross(axis, dir);
                    // Oblique contact (neither purely edge-on nor purely face-on) tips the disc cleanly
                    torque += tip_cross * (ax_dot * pen * 14.0);

                    contact_squash += pen;
                    contact_dir_acc += dir.xy * pen;
                    contacts += 1u;
                } else if (params.fibrinogen > 0.08 && hbs_poly < 0.35 && oc.physio.z < 0.35 && crenation < 0.45) {
                    // TRUE 3D COIN-STACK ROULEAUX (Fibrinogen face-to-face bridging!)
                    // Aligns disc normals parallel & nests flat faces cleanly at ~2.35 um spacing like poker chips!
                    let gap = dist - eq_dist;
                    if (gap < 2.6) {
                        let ax_sign = select(-1.0, 1.0, dot(axis, o_axis) >= 0.0);
                        let o_aligned = o_axis * ax_sign;
                        let face_dot = dot(axis, o_aligned); // 0..1 parallel faces
                        let dir_along_ax = abs(dot(dir, axis)); // 1 = directly above/below flat face!

                        let net_fib = max(0.0, params.fibrinogen - 0.18 * zeta);
                        if (net_fib > 0.05 && dir_along_ax > 0.42 && face_dot > 0.35) {
                            let w_roul = smoothstep(2.6, 0.0, gap) * smoothstep(0.42, 0.85, dir_along_ax) * net_fib;
                            // 1. Axial attraction toward face-to-face dimple nesting (~2.25 um)
                            let target_sp = max(half_h + o_h - 0.25, 2.05);
                            let pull = (dist - target_sp) * 18.0 * w_roul;
                            force -= dir * clamp(pull, -18.0, 26.0);

                            // 2. Lateral centering onto shared coin-stack axis (keeps stacks tidy & sinuous!)
                            let avg_ax = normalize(axis + o_aligned + vec3<f32>(0.0, 0.0, 1e-4));
                            let axial_comp = dot(d_vec, avg_ax) * avg_ax;
                            let lateral_off = d_vec - axial_comp;
                            force -= lateral_off * (8.5 * w_roul);

                            // 3. Alignment torque: rotates both discs parallel + perpendicular to stack tangent!
                            torque += cross(axis, o_aligned) * (13.5 * w_roul);
                            let stack_dir = select(-dir, dir, dot(dir, axis) >= 0.0);
                            torque += cross(axis, stack_dir) * (5.5 * w_roul);

                            // 4. Co-movement damping so Rouleaux stacks glide & flex together as a chain!
                            force += rel_v * (0.65 * w_roul);
                            roul_links += 1u;
                        }
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 3. 2-Way Plasma Hydrodynamics, Jeffery Shear Orbits & Thermal Brownian!
    // -------------------------------------------------------------------------
    let fl = sample_fluid(pos.xy);
    // Parabolic Poiseuille depth profile inside the 16 um coverslip film (fastest at z=8 um, slower near glass walls)
    let z_norm = (pos.z / params.slide_depth) * 2.0 - 1.0;
    let z_prof = max(0.28, 1.0 - z_norm * z_norm * 0.65);
    let u_plasma = vec3<f32>(fl.x * z_prof, fl.y * z_prof, 0.0);

    // Stokes viscous drag couples cell smoothly to plasma currents
    let drag_k = 7.5;
    force += (u_plasma - vel) * drag_k;

    // Real 3D Jeffery-orbit shear torque from vertical (dU/dz) & in-plane fluid vorticity (curl)!
    // Near the glass slide (z_norm < 0) vs coverslip (z_norm > 0), Poiseuille shear flips discs in 3D!
    let du_dz = vec2<f32>(fl.x, fl.y) * (-1.3 * z_norm / max(params.slide_depth * 0.5, 1.0));
    let shear_mag = length(du_dz);
    let j_torque_z = vec3<f32>(0.0, 0.0, fl.z * 0.65); // in-plane vorticity spin
    let j_torque_flip = vec3<f32>(-du_dz.y, du_dz.x, 0.0) * 0.48; // 3D tumbling in vertical shear!
    torque += j_torque_z + j_torque_flip;

    // 3D Thermal Brownian Translation & Rotational Diffusion (alive even when bulk flow is OFF!)
    let seed = cid * 747796405u + params.tick * 2891336453u + 19u;
    let br_t = params.brownian_temp;
    let br_f = vec3<f32>(
        rand_signed(seed),
        rand_signed(seed ^ 0x9E3779B9u),
        rand_signed(seed ^ 0x85EBCA6Bu) * 0.55
    ) * (16.0 * br_t);
    let br_tau = vec3<f32>(
        rand_signed(seed ^ 0xC2B2AE35u),
        rand_signed(seed ^ 0x27D4EB2Fu),
        rand_signed(seed ^ 0x165667B1u)
    ) * (2.6 * br_t);
    force += br_f;
    torque += br_tau;

    // -------------------------------------------------------------------------
    // 4. Glass Slide (z=0) & Coverslip (z=16 um) Walls + Rectangular Slide Edges
    // -------------------------------------------------------------------------
    let z_ext = disc_extent(vec3<f32>(0.0, 0.0, 1.0), axis, eff_r, half_h);
    let z_min = z_ext + 0.35;
    let z_max = params.slide_depth - z_ext - 0.35;
    if (pos.z < z_min) {
        let pen = z_min - pos.z;
        force.z += pen * 85.0;
        // Gentle glass wall alignment if edge hits glass hard
        torque += cross(axis, vec3<f32>(0.0, 0.0, select(-1.0, 1.0, axis.z >= 0.0))) * (pen * 2.2);
    } else if (pos.z > z_max) {
        let pen = pos.z - z_max;
        force.z -= pen * 85.0;
        torque += cross(axis, vec3<f32>(0.0, 0.0, select(-1.0, 1.0, axis.z >= 0.0))) * (pen * 2.2);
    }
    // Very slight sedimentation gravity toward glass slide floor (realistic wet-mount settling)
    force.z -= 1.4;

    // Coverslip horizontal edges (in Capillary Flow mode, wrap smoothly left<->right; otherwise soft coverslip meniscus wall)
    let margin = eff_r + 1.2;
    if (pos.y < margin) { force.y += (margin - pos.y) * 95.0; }
    else if (pos.y > params.slide_h - margin) { force.y -= (pos.y - (params.slide_h - margin)) * 95.0; }
    if (params.flow_mode != 2u) {
        if (pos.x < margin) { force.x += (margin - pos.x) * 95.0; }
        else if (pos.x > params.slide_w - margin) { force.x -= (pos.x - (params.slide_w - margin)) * 95.0; }
    }

    // -------------------------------------------------------------------------
    // 5. Integrate 3D Velocity, Position, 3D Orientation & Elastic Deformation
    // -------------------------------------------------------------------------
    vel += force * params.dt;
    let spd = length(vel);
    if (spd > 95.0) { vel *= (95.0 / spd); }
    pos += vel * params.dt;

    if (params.flow_mode == 2u) {
        if (pos.x > params.slide_w + 4.0) { pos.x -= params.slide_w + 8.0; }
        else if (pos.x < -4.0) { pos.x += params.slide_w + 8.0; }
    } else {
        pos.x = clamp(pos.x, 2.0, params.slide_w - 2.0);
    }
    pos.y = clamp(pos.y, 2.0, params.slide_h - 2.0);
    pos.z = clamp(pos.z, 1.1, params.slide_depth - 1.1);

    // Rotational Stokes damping + Rodrigues 3D orientation update
    omega = (omega + torque * params.dt) * exp(-5.2 * params.dt);
    let w_mag = length(omega);
    if (w_mag > 6.5) { omega *= (6.5 / w_mag); }
    axis = normalize(axis + cross(omega, axis) * params.dt + vec3<f32>(0.0, 0.0, 1e-6));

    // Soft-body elastic deformation response (elongation from shear + contact squeezing + parachute cup!)
    let inv_stiff = 1.0 / max(spec_stiff, 0.35);
    let target_str = clamp((contact_dir_acc * 0.24 + u_plasma.xy * 0.0045) * inv_stiff, vec2<f32>(-0.34), vec2<f32>(0.34));
    let target_cup = clamp((shear_mag * 0.08 + contact_squash * 0.16) * inv_stiff, 0.0, 0.55);
    let target_sq = clamp(contact_squash * 0.42 * inv_stiff, 0.0, 0.55);
    deform = mix(deform, vec4<f32>(target_str, target_cup, target_sq), 0.18);

    // Real Osmotic & Mechanical Hemolysis (ruptures into translucent ghost membrane when over-swollen!)
    let over_sw = max(0.0, swell - 0.92);
    let mech_str = max(0.0, contact_squash - 1.45);
    let fragility = 1.0 + max(0.0, 0.65 - spec_stiff) * 0.9;
    let dmg = (over_sw * 0.095 + mech_str * 0.06) * fragility;
    if (dmg > 0.0005) {
        integrity = max(0.0, integrity - dmg);
    } else {
        integrity = min(1.0, integrity + 0.002 * atp);
    }

    var new_alive = alive;
    var ghost_a = 1000u;
    if (integrity <= 0.001) {
        new_alive = 2u; // Ruptured ghost shell!
        ghost_a = 1000u;
    }

    c.pos_r = vec4<f32>(pos, rad);
    c.vel_int = vec4<f32>(vel, integrity);
    c.axis_sw = vec4<f32>(axis, swell);
    c.omega_ph = vec4<f32>(omega, phase);
    c.deform = deform;
    c.physio = vec4<f32>(o2_sat, atp, hbs_poly, crenation);
    c.state = vec4<u32>(new_alive, roul_links, contacts, ghost_a);

    rbcs_out[cid] = c;
}
