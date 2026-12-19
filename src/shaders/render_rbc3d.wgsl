// Ultra-Realistic 3D Ray-Marched Human Erythrocyte Renderer!
// Two physical optical passes sharing exact 3D Evans-Fung + soft-body indentation + 4-mode ATP flicker:
// - fs_absorb: additive multi-layer Beer-Lambert spectral absorption (authentic pale amber-rose single RBC -> rich ruby overlap!)
// - fs_front:  hardware Depth32Float front-surface-only pass (ZERO X-ray ghosting! True 3D DIC relief, glass rim & focal-plane defocus!)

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

    if (inst >= MAX_RBCS) { return out; }
    let c = rbcs[inst];
    if (c.state.x == 0u) { return out; }

    let rel_c = c.pos_r.xy - cam.cam_um;
    let rad_pad = c.pos_r.w * 1.38;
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
    out.cid = inst;
    return out;
}

// Smooth minimum on inside-positive fields (smoothly flattens a soft contact facet!)
fn smax_inside_min(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

// Exact 3D Evans-Fung (1972) biconcave disc + real soft-body contact indentation + parachute cup + 4-mode ATP flicker!
fn eval_rbc_3d(
    p_local: vec3<f32>,
    rad: f32,
    deform: vec4<f32>,
    indent: vec4<f32>,
    morph_var: f32,
    phase: f32,
    time: f32,
) -> f32 {
    var u = p_local.x;
    var v = p_local.y;
    var w = p_local.z;

    // 1. Soft-body viscoelastic elongation + subtle natural human morphological ovality
    let oval = 1.0 + clamp(morph_var, 0.0, 1.0) * 0.11;
    let sx = (1.0 + clamp(deform.x, -0.26, 0.26)) * oval;
    u /= sx;
    v *= sx;

    let r_xy = sqrt(u * u + v * v);
    let ang = atan2(v, u);

    // 2. Real 4-mode thermal + ATP spectrin membrane flickering (~10-50 nm biological shimmer!)
    let flick = 1.0
        + 0.008 * sin(time * 10.5 + ang * 2.0 + phase)
        + 0.006 * sin(time * 18.0 - ang * 3.0 + phase * 1.7)
        + 0.004 * sin(time * 26.0 + ang * 5.0 - phase * 0.9);
    let r_eff = rad * flick;
    let rho = r_xy / max(r_eff, 0.5);
    if (rho >= 1.0) { return -(rho - 1.0) * r_eff; }

    let r2 = rho * rho;
    let root = sqrt(max(0.0, 1.0 - r2));

    // Exact Evans & Fung (1972): 0.81 um central dimple -> 2.56 um torus rim!
    let h_evans = 0.5 * r_eff * root * (0.207 + 2.003 * r2 - 1.123 * r2 * r2);
    let h_half = h_evans * (1.0 - deform.w * 0.12);

    // Real parachute / slipper cupping in capillary shear or mild natural stomatocyte asymmetry
    let cup_amt = deform.z * 0.62 + max(0.0, morph_var - 0.55) * 0.35;
    let w_shifted = w - cup_amt * (1.0 - r2);
    var inside_val = h_half - abs(w_shifted);

    // 3. REAL SOFT-BODY LOCAL CONTACT INDENTATION FACET!
    // Smoothly flattens the membrane right where a pressing neighbor or capillary wall touches!
    if (indent.w > 0.015) {
        let proj = dot(p_local, indent.xyz);
        // Effective reach along indent normal (shorter along flat face, wider along rim)
        let n_comp = abs(indent.z);
        let reach = mix(r_eff, RBC_THICK_UM * 0.54, n_comp * n_comp);
        let plane_inside = (reach - indent.w) - proj;
        inside_val = smax_inside_min(inside_val, plane_inside, 0.55);
    }

    return inside_val;
}

// Returns vec4(front_p.xyz, path_len); hit iff path_len > 0.015!
fn march_rbc(rel_um: vec2<f32>, c: Rbc3D, u_ax: vec3<f32>, v_ax: vec3<f32>, n_ax: vec3<f32>) -> vec4<f32> {
    let rad = c.pos_r.w;
    let bound_r = rad * 1.32;
    let xy2 = dot(rel_um, rel_um);
    if (xy2 >= bound_r * bound_r) {
        return vec4<f32>(0.0);
    }

    let z_span = sqrt(max(0.0, bound_r * bound_r - xy2));
    let steps = 22;
    let dt = (2.0 * z_span) / f32(steps);

    var path_len = 0.0;
    var hit_front = false;
    var front_p = vec3<f32>(0.0);
    var prev_val = -1.0;
    var prev_t = z_span;

    for (var i = 0; i < steps; i = i + 1) {
        let t = z_span - (f32(i) + 0.5) * dt;
        let p_w = vec3<f32>(rel_um, t);
        let p_loc = vec3<f32>(dot(p_w, u_ax), dot(p_w, v_ax), dot(p_w, n_ax));
        let val = eval_rbc_3d(p_loc, rad, c.deform, c.indent, c.traits.y, c.omega_ph.w, cam.time);

        if (val > 0.0) {
            if (prev_val <= 0.0) {
                let f_in = clamp(val / max(val - prev_val, 1e-4), 0.0, 1.0);
                path_len += dt * f_in;
                if (!hit_front) {
                    hit_front = true;
                    var ta = prev_t;
                    var tb = t;
                    for (var b = 0; b < 3; b = b + 1) {
                        let tm = 0.5 * (ta + tb);
                        let pm = vec3<f32>(rel_um, tm);
                        let pm_loc = vec3<f32>(dot(pm, u_ax), dot(pm, v_ax), dot(pm, n_ax));
                        let vm = eval_rbc_3d(pm_loc, rad, c.deform, c.indent, c.traits.y, c.omega_ph.w, cam.time);
                        if (vm > 0.0) { tb = tm; } else { ta = tm; }
                    }
                    front_p = vec3<f32>(rel_um, 0.5 * (ta + tb));
                }
            } else {
                path_len += dt;
            }
        } else if (prev_val > 0.0) {
            let f_out = clamp(prev_val / max(prev_val - val, 1e-4), 0.0, 1.0);
            path_len += dt * (f_out - 0.5);
        }
        prev_val = val;
        prev_t = t;
    }

    return vec4<f32>(front_p, path_len);
}

// PASS 1A: Additive Multi-Layer Beer-Lambert Spectral Light Absorption (NO depth test!)
@fragment
fn fs_absorb(in: VsOut) -> @location(0) vec4<f32> {
    let cid = in.cid;
    if (cid >= MAX_RBCS) { discard; }
    let c = rbcs[cid];
    if (c.state.x == 0u) { discard; }

    let axis = normalize(c.axis_atp.xyz + vec3<f32>(0.0, 0.0, 1e-5));
    let basis = disc_basis(axis);
    let hit = march_rbc(in.rel_um, c, basis[0], basis[1], basis[2]);
    let path_len = hit.w;
    if (path_len <= 0.015) { discard; }

    // Authentic 330 g/L Human Hemoglobin Brightfield Extinction (pale golden-rose single 2um disc -> rich ruby overlap!)
    let o2 = clamp(c.vel_o2.w, 0.0, 1.0);
    let mchc = c.traits.w;
    let mu_oxy   = vec3<f32>(0.055, 0.42, 0.62);
    let mu_deoxy = vec3<f32>(0.34,  0.74, 0.48);
    var mu = mix(mu_deoxy, mu_oxy, o2);

    if (c.traits.y < -0.5) {
        mu += vec3<f32>(0.07, 0.06, -0.05);
    }

    let opt_depth = mu * (path_len * 0.58 * mchc);
    return vec4<f32>(opt_depth, path_len * 0.25);
}

struct FrontOut {
    @location(0) front: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

// PASS 1B: Hardware Depth-Tested Front-Surface-Only Pass (KILLS X-RAY GHOSTING!)
@fragment
fn fs_front(in: VsOut) -> FrontOut {
    let cid = in.cid;
    if (cid >= MAX_RBCS) { discard; }
    let c = rbcs[cid];
    if (c.state.x == 0u) { discard; }

    let axis = normalize(c.axis_atp.xyz + vec3<f32>(0.0, 0.0, 1e-5));
    let basis = disc_basis(axis);
    let u_ax = basis[0];
    let v_ax = basis[1];
    let n_ax = basis[2];

    let hit = march_rbc(in.rel_um, c, u_ax, v_ax, n_ax);
    let path_len = hit.w;
    let front_p = hit.xyz;
    if (path_len <= 0.015) { discard; }

    let rad = c.pos_r.w;
    let eps = 0.14;
    let fp_loc = vec3<f32>(dot(front_p, u_ax), dot(front_p, v_ax), dot(front_p, n_ax));
    let fx = eval_rbc_3d(fp_loc + vec3<f32>(eps, 0.0, 0.0), rad, c.deform, c.indent, c.traits.y, c.omega_ph.w, cam.time)
           - eval_rbc_3d(fp_loc - vec3<f32>(eps, 0.0, 0.0), rad, c.deform, c.indent, c.traits.y, c.omega_ph.w, cam.time);
    let fy = eval_rbc_3d(fp_loc + vec3<f32>(0.0, eps, 0.0), rad, c.deform, c.indent, c.traits.y, c.omega_ph.w, cam.time)
           - eval_rbc_3d(fp_loc - vec3<f32>(0.0, eps, 0.0), rad, c.deform, c.indent, c.traits.y, c.omega_ph.w, cam.time);
    let fz = eval_rbc_3d(fp_loc + vec3<f32>(0.0, 0.0, eps), rad, c.deform, c.indent, c.traits.y, c.omega_ph.w, cam.time)
           - eval_rbc_3d(fp_loc - vec3<f32>(0.0, 0.0, eps), rad, c.deform, c.indent, c.traits.y, c.omega_ph.w, cam.time);

    let n_loc = normalize(-vec3<f32>(fx, fy, fz) + vec3<f32>(0.0, 0.0, 1e-4));
    let n_world = normalize(u_ax * n_loc.x + v_ax * n_loc.y + n_ax * n_loc.z + vec3<f32>(0.0, 0.0, 1e-4));

    let front_z = c.pos_r.z + front_p.z;
    let depth_ndc = clamp(1.0 - (front_z + 4.0) / (cam.world_depth_um + 10.0), 0.001, 0.999);

    let signed_defocus = clamp((front_z - cam.focus_z_um) / 6.5, -1.5, 1.5);
    let focus_sharp = exp(-signed_defocus * signed_defocus * 0.75 * cam.dof_strength);

    let graz = pow(clamp(1.0 - abs(n_world.z), 0.0, 1.0), 2.1);
    let light_dir = normalize(vec3<f32>(-0.62, -0.62, 0.48));
    let dic = clamp(dot(n_world.xy, light_dir.xy), -1.0, 1.0) * (0.48 + 0.52 * graz) * focus_sharp;

    let rim = graz * focus_sharp;
    let df_scatter = (graz * 1.15 + smoothstep(0.35, 2.2, path_len) * 0.24) * (0.6 + 0.4 * focus_sharp);
    let a_val = select(df_scatter, df_scatter + 4.0, cid == cam.selected_rbc);

    var out: FrontOut;
    out.front = vec4<f32>(dic, rim, signed_defocus, a_val);
    out.depth = depth_ndc;
    return out;
}
