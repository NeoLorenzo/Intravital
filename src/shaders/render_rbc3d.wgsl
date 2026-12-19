// Zero-Flicker, Hyper-Realistic 3D Evans-Fung Human Erythrocyte Renderer
// - Pure WORLD-SPACE rotationally-symmetric Evans-Fung evaluation (ZERO tangent-frame 90-deg snap anywhere on S^2)
// - Exact piecewise-linear 22-step oblate-ellipsoid ray-marcher + 4-step bisection + 6-tap central-difference normals
// - Stores exact (L_oxy, L_deoxy, reticulo_scatter, L_total) for polychromatic Prahl spectral Beer-Lambert LUT lookup

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var<storage, read> rbcs: array<Rbc3D>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) rel_um: vec2<f32>,
    @location(1) @interpolate(flat) cid: u32,
}

@vertex
fn vs_main(
    @builtin(vertex_index) vidx: u32,
    @builtin(instance_index) inst: u32,
) -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.rel_um = vec2<f32>(0.0);
    out.cid = INVALID_ID;

    let cid = inst;
    if (cid >= MAX_RBCS) { return out; }
    let c = rbcs[cid];
    if (c.state.x == 0u) { return out; }

    var rel_c = c.pos_r.xy - cam.cam_um;
    if (cam.sim_mode == 1u) {
        rel_c.x = wrap_x_delta(rel_c.x, cam.world_size_um.x);
    }

    let rad_pad = c.pos_r.w * (1.36 + max(0.0, c.deform.x) * 0.35);
    let half_vw = (cam.viewport * 0.5) / max(cam.px_per_um, 1e-4) + vec2<f32>(rad_pad);
    if (abs(rel_c.x) > half_vw.x || abs(rel_c.y) > half_vw.y) {
        return out;
    }

    var q = vec2<f32>(-1.0, -1.0);
    if (vidx == 1u) { q = vec2<f32>(1.0, -1.0); }
    else if (vidx == 2u || vidx == 4u) { q = vec2<f32>(1.0, 1.0); }
    else if (vidx == 5u) { q = vec2<f32>(-1.0, 1.0); }

    let local_um = q * rad_pad;
    let screen_px = (rel_c + local_um) * cam.px_per_um;
    let ndc = vec2<f32>(screen_px.x / (cam.viewport.x * 0.5), -screen_px.y / (cam.viewport.y * 0.5));

    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.rel_um = local_um;
    out.cid = cid;
    return out;
}

fn smax_inside_min(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

// 100% C-infinity Singularity-Free WORLD-SPACE 3D Evans-Fung Biconcave Disc
fn eval_rbc_world(
    p_w: vec3<f32>,
    n_ax: vec3<f32>,
    rad: f32,
    deform: vec4<f32>,
    indent: vec4<f32>,
    morph_var: f32,
    phase: f32,
    time: f32,
) -> f32 {
    // Volume-conserving world-space flow elongation (sx * sy^2 = 1)
    let sx = 1.0 + clamp(deform.x, -0.22, 0.42);
    let sy = 1.0 / sqrt(max(sx, 0.6));
    let p_def = vec3<f32>(p_w.x / sx, p_w.y / sy, p_w.z / sy);

    let w = dot(p_def, n_ax);
    let r_xy2 = max(0.0, dot(p_def, p_def) - w * w);

    // Subtle per-cell ATP membrane flickering (~0.6 Hz, 0.3% - smooth, zero shimmer)
    let flick = 1.0 + 0.003 * sin(time * 3.8 + phase);
    let sq_fac = 1.0 - clamp(deform.w, 0.0, 0.40) * 0.10;
    let cup_abs = abs(deform.z);
    // Radial rim narrowing during parachute/slipper deformation + volume-conserving squash/indent bulge
    let r_eff = rad * flick * (1.0 - 0.18 * cup_abs) * (1.0 + 0.045 * indent.w) / sqrt(max(sq_fac, 0.68));

    let inv_r2 = 1.0 / max(r_eff * r_eff, 0.25);
    if (r_xy2 * inv_r2 > 1.18) {
        return -(sqrt(r_xy2) - r_eff);
    }

    let r_xy = sqrt(r_xy2);
    var rho = r_xy / max(r_eff, 0.5);

    // Rare subtle echinocyte crenation (~1.5% population, morph_var > 0.88)
    if (morph_var > 0.88 && rho > 0.58) {
        let ang_term = sin(p_def.x * 2.1 + phase) * cos(p_def.y * 2.1 - phase) + sin(p_def.z * 2.3 + phase * 0.7);
        rho -= 0.045 * smoothstep(0.58, 0.96, rho) * ang_term;
    }

    if (rho >= 1.0) { return -(rho - 1.0) * r_eff; }

    let r2 = rho * rho;
    let root = sqrt(max(0.0, 1.0 - r2));
    // Exact Evans & Fung (1972) human erythrocyte biconcave profile:
    // Dimple center = 0.81 um, max rim thickness = 2.57 um at rho = 0.707, volume = 94.08 um^3
    let h_evans = 0.5 * r_eff * root * (0.207 + 2.003 * r2 - 1.123 * r2 * r2);
    let h_half = h_evans * sq_fac;

    // Downstream-oriented parachute / stomatocyte cupping (signed deform.z eliminates 50% backward bug!)
    let stomato_bias = select(0.0, (morph_var - 0.58) * 0.30, morph_var > 0.58 && morph_var <= 0.88);
    let cup_amt = deform.z * 0.76 + stomato_bias;
    var inside_val = h_half - abs(w - cup_amt * (1.0 - r2));

    // Symmetric dual-face axial flattening inside Rouleaux stacks (deform.y)
    if (deform.y > 0.02) {
        let cap_h = rad * mix(0.328, 0.255, deform.y);
        inside_val = smax_inside_min(inside_val, cap_h - abs(w), 0.42);
    }

    // Smooth world-space lateral soft-body contact indentation facet
    if (indent.w > 0.015) {
        let proj = dot(p_w, indent.xyz);
        let n_comp = abs(dot(indent.xyz, n_ax));
        let reach = mix(r_eff, rad * 0.34, n_comp * n_comp);
        inside_val = smax_inside_min(inside_val, (reach - indent.w) - proj, 0.50);
    }
    return inside_val;
}

// Unified 22-step exact oblate-ellipsoid ray-marcher (fixes Bugs #1 & #12!)
fn march_rbc_exact(
    rel_um: vec2<f32>,
    c: Rbc3D,
    n_ax: vec3<f32>,
    need_front: bool,
) -> vec4<f32> {
    let rad = c.pos_r.w;
    // Generous ellipsoid bounds clear large reticulocytes & deeply cupped parachutes (fixes Bug #12)
    let R_b = rad * (1.28 + max(0.0, c.deform.x) * 0.5);
    let H_b = rad * 0.54 + abs(c.deform.z) * 0.96 + 0.42;
    let inv_R2 = 1.0 / (R_b * R_b);
    let k_aniso = (1.0 / (H_b * H_b)) - inv_R2;
    let p0 = vec3<f32>(rel_um, 0.0);
    let pdotn = dot(p0, n_ax);

    let A = inv_R2 + k_aniso * n_ax.z * n_ax.z;
    let B = 2.0 * k_aniso * pdotn * n_ax.z;
    let C = dot(rel_um, rel_um) * inv_R2 + k_aniso * pdotn * pdotn - 1.0;
    let disc = B * B - 4.0 * A * C;
    if (disc <= 0.0) { return vec4<f32>(0.0); }

    let sq = sqrt(disc);
    let inv2A = 0.5 / A;
    let t_lo = (-B - sq) * inv2A;
    let t_hi = (-B + sq) * inv2A;
    let span = t_hi - t_lo;
    if (span <= 0.02) { return vec4<f32>(0.0); }

    let steps = 26;
    let dt = span / f32(steps);

    var path_len = 0.0;
    var hit_front = false;
    var front_p = vec3<f32>(rel_um, t_hi);
    var prev_val = -1.0;
    var prev_t = t_hi;

    for (var i = 0; i < steps; i = i + 1) {
        let t = t_hi - (f32(i) + 0.5) * dt;
        let p_w = vec3<f32>(rel_um, t);
        let val = eval_rbc_world(p_w, n_ax, rad, c.deform, c.indent, c.traits.y, c.omega_ph.w, cam.time);

        if (val > 0.0) {
            if (prev_val <= 0.0) {
                let f_in = clamp(val / max(val - prev_val, 1e-4), 0.0, 1.0);
                path_len += dt * f_in;
                if (!hit_front) {
                    hit_front = true;
                    if (need_front) {
                        var ta = prev_t;
                        var tb = t;
                        for (var b = 0; b < 4; b = b + 1) {
                            let tm = 0.5 * (ta + tb);
                            let vm = eval_rbc_world(vec3<f32>(rel_um, tm), n_ax, rad, c.deform, c.indent, c.traits.y, c.omega_ph.w, cam.time);
                            if (vm > 0.0) { tb = tm; } else { ta = tm; }
                        }
                        front_p = vec3<f32>(rel_um, 0.5 * (ta + tb));
                    }
                }
            } else {
                path_len += dt;
            }
        } else if (prev_val > 0.0) {
            // Exact exit remainder from prev_t to boundary (fixes Bug #1: NO -0.5 bias!)
            let f_out = clamp(prev_val / max(prev_val - val, 1e-4), 0.0, 1.0);
            path_len += dt * f_out;
        }
        prev_val = val;
        prev_t = t;
    }

    return vec4<f32>(front_p, path_len);
}

@fragment
fn fs_absorb(in: VsOut) -> @location(0) vec4<f32> {
    let cid = in.cid;
    if (cid >= MAX_RBCS) { discard; }
    let c = rbcs[cid];
    if (c.state.x == 0u) { discard; }

    let n_ax = normalize(c.axis_atp.xyz + vec3<f32>(0.0, 0.0, 1e-6));
    let hit = march_rbc_exact(in.rel_um, c, n_ax, false);
    let path_len = hit.w;
    if (path_len <= 0.012) { discard; }

    // Additive exact optical path lengths for polychromatic Prahl spectral Beer-Lambert LUT:
    //   .r = oxyhemoglobin path length (um @ 330 g/L)
    //   .g = deoxyhemoglobin path length (um @ 330 g/L)
    //   .b = subtle reticulocyte polychromatic scattering term
    //   .a = total hemoglobin optical path length (Phase Contrast Delta-phi = 0.765 * L_total)
    let o2 = clamp(c.vel_o2.w, 0.0, 1.0);
    let w_path = path_len * c.traits.w;
    let ret_w = select(0.0, path_len * 0.015, c.traits.y < -0.5);
    return vec4<f32>(w_path * o2, w_path * (1.0 - o2), ret_w, w_path);
}

struct FrontOut {
    @location(0) front: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@fragment
fn fs_front(in: VsOut) -> FrontOut {
    let cid = in.cid;
    if (cid >= MAX_RBCS) { discard; }
    let c = rbcs[cid];
    if (c.state.x == 0u) { discard; }

    let n_ax = normalize(c.axis_atp.xyz + vec3<f32>(0.0, 0.0, 1e-6));
    let hit = march_rbc_exact(in.rel_um, c, n_ax, true);
    let path_len = hit.w;
    let fp = hit.xyz;
    if (path_len <= 0.012) { discard; }

    // Exact 6-tap central-difference 3D surface normal
    let rad = c.pos_r.w;
    let eps = 0.08;
    let gx = eval_rbc_world(fp + vec3<f32>(eps, 0.0, 0.0), n_ax, rad, c.deform, c.indent, c.traits.y, c.omega_ph.w, cam.time)
           - eval_rbc_world(fp - vec3<f32>(eps, 0.0, 0.0), n_ax, rad, c.deform, c.indent, c.traits.y, c.omega_ph.w, cam.time);
    let gy = eval_rbc_world(fp + vec3<f32>(0.0, eps, 0.0), n_ax, rad, c.deform, c.indent, c.traits.y, c.omega_ph.w, cam.time)
           - eval_rbc_world(fp - vec3<f32>(0.0, eps, 0.0), n_ax, rad, c.deform, c.indent, c.traits.y, c.omega_ph.w, cam.time);
    let gz = eval_rbc_world(fp + vec3<f32>(0.0, 0.0, eps), n_ax, rad, c.deform, c.indent, c.traits.y, c.omega_ph.w, cam.time)
           - eval_rbc_world(fp - vec3<f32>(0.0, 0.0, eps), n_ax, rad, c.deform, c.indent, c.traits.y, c.omega_ph.w, cam.time);
    let n_world = normalize(-vec3<f32>(gx, gy, gz) + vec3<f32>(0.0, 0.0, 1e-5));

    let front_z = c.pos_r.z + fp.z;
    let depth_ndc = clamp(1.0 - (front_z + 5.0) / (cam.world_depth_um + 14.0), 0.001, 0.999);

    // Raw signed defocus in micrometers (positive = cell closer to objective/above focus? Wait: +z faces objective;
    // front_z > focus_z means cell lies ABOVE focus_z -> raising objective toward +z focuses ON cell).
    let signed_defocus_um = clamp(front_z - cam.focus_z_um, -24.0, 24.0);

    // Biconcave diverging-lens optical curvature sign (+1 dimple, -0.55 rim)
    let w_p = dot(fp, n_ax);
    let rho_p = sqrt(max(0.0, dot(fp, fp) - w_p * w_p)) / max(rad, 0.5);
    let face_vis = abs(n_ax.z);
    let lens_sign = (smoothstep(0.62, 0.18, rho_p) - 0.55 * smoothstep(0.55, 0.94, rho_p)) * face_vis;

    // Unattenuated grazing & Wollaston shear normal (composite applies mode-specific optical section!)
    let graz = pow(clamp(1.0 - abs(n_world.z), 0.0, 1.0), 2.0);
    let shear_dir = vec2<f32>(-0.7071, -0.7071);
    let dic = clamp(dot(n_world.xy, shear_dir), -1.0, 1.0);

    // Pack lens_sign + selection flag cleanly into alpha ([1.45..3.0] unselected, [9.45..11.0] selected)
    let sel_offset = select(0.0, 8.0, cid == cam.selected_rbc);
    let a_packed = (lens_sign + 2.0) + sel_offset;

    var out: FrontOut;
    out.front = vec4<f32>(dic, graz, signed_defocus_um, a_packed);
    out.depth = depth_ndc;
    return out;
}
