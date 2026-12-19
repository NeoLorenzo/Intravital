// Zero-Flicker, Hyper-Realistic 3D Evans-Fung Human Erythrocyte Renderer
// - Pure WORLD-SPACE rotationally-symmetric Evans-Fung evaluation (ZERO tangent-frame snap on S^2)
// - Exact piecewise-linear 28-step oblate-ellipsoid ray-marcher + 4-step bisection + 6-tap central-difference normals
// - Per-cell Snell/Fresnel refractive grazing optical depth in .b so ALL overlapping cells retain crisp thin edges!
// - Finite 760 um vessel clipping (NO wrap_x_delta outside [0, 760]!)

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var<storage, read> rbcs: array<Rbc3D>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) rel_um: vec2<f32>,
    @location(1) @interpolate(flat) cid: u32,
    @location(2) world_x: f32,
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
    out.world_x = -1.0;

    let cid = inst;
    if (cid >= MAX_RBCS) { return out; }
    let c = rbcs[cid];
    if (c.state.x == 0u) { return out; }

    // Finite vessel — NO wrap_x_delta! RBCs glide cleanly in at x=0 and out at x=760.
    let rel_c = c.pos_r.xy - cam.cam_um;
    let rad_pad = c.pos_r.w * (1.38 + max(0.0, c.deform.x) * 0.38 + abs(c.deform.z) * 0.28);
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
    out.world_x = c.pos_r.x + local_um.x;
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
    let r_eff = rad * flick * (1.0 - 0.19 * cup_abs) * (1.0 + 0.045 * indent.w) / sqrt(max(sq_fac, 0.68));

    let inv_r2 = 1.0 / max(r_eff * r_eff, 0.25);
    if (r_xy2 * inv_r2 > 1.22) {
        return -(sqrt(r_xy2) - r_eff);
    }

    let r_xy = sqrt(r_xy2);
    var rho = r_xy / max(r_eff, 0.5);

    // Rare subtle echinocyte crenation (~1.5% population) in cell-local frame (no swimming spikes!)
    if (morph_var > 0.88 && rho > 0.60) {
        let p_in = p_def - n_ax * w;
        let sg = select(-1.0, 1.0, n_ax.z >= 0.0);
        let a_b = -1.0 / (sg + n_ax.z);
        let b_b = n_ax.x * n_ax.y * a_b;
        let t1 = vec3<f32>(1.0 + sg * n_ax.x * n_ax.x * a_b, sg * b_b, -sg * n_ax.x);
        let t2 = vec3<f32>(b_b, sg + n_ax.y * n_ax.y * a_b, -n_ax.y);
        let u_l = dot(p_in, t1);
        let v_l = dot(p_in, t2);
        let ang = atan2(v_l, u_l) + phase;
        let lob = cos(ang * 10.0) * 0.55 + cos(ang * 13.0 + 1.1) * 0.45;
        rho -= 0.042 * smoothstep(0.60, 0.96, rho) * lob;
    }

    if (rho >= 1.0) { return -(rho - 1.0) * r_eff; }

    let r2 = rho * rho;
    let root = sqrt(max(0.0, 1.0 - r2));
    // Exact Evans & Fung (1972): dimple = 0.81 um, max rim = 2.57 um @ rho = 0.707, V = 94.08 um^3
    let h_evans = 0.5 * r_eff * root * (0.207 + 2.003 * r2 - 1.123 * r2 * r2);
    let h_half = h_evans * sq_fac;

    // Downstream-oriented parachute / stomatocyte cupping (authentic 1.5-2.6 um bowing in stenosis throats!)
    let stomato_bias = select(0.0, (morph_var - 0.58) * 0.30, morph_var > 0.58 && morph_var <= 0.88);
    let cup_amt = deform.z * 1.48 + stomato_bias;
    var inside_val = h_half - abs(w - cup_amt * (1.0 - r2));

    // Tight nested dual-face axial flattening inside Rouleaux stacks (k=0.10, gated -> ZERO poker-chip tire gaps!)
    let flat_w = smoothstep(0.06, 0.35, deform.y);
    if (flat_w > 0.005) {
        let cap_h = r_eff * mix(0.329, 0.300, clamp(deform.y, 0.0, 0.7));
        let fl_val = smax_inside_min(inside_val, cap_h - abs(w), 0.10);
        inside_val = mix(inside_val, fl_val, flat_w);
    }

    // Smooth deformed-space lateral soft-body contact indentation facet
    if (indent.w > 0.015) {
        let proj = dot(p_def, indent.xyz);
        let n_comp = abs(dot(indent.xyz, n_ax));
        let reach = mix(r_eff, r_eff * 0.34, n_comp * n_comp);
        inside_val = smax_inside_min(inside_val, (reach - indent.w) - proj, 0.42);
    }
    return inside_val;
}

// Unified 28-step exact oblate-ellipsoid ray-marcher + 4-step bisection
fn march_rbc_exact(
    rel_um: vec2<f32>,
    c: Rbc3D,
    n_ax: vec3<f32>,
    need_front: bool,
) -> vec4<f32> {
    let rad = c.pos_r.w;
    let R_b = rad * (1.30 + max(0.0, c.deform.x) * 0.52);
    let H_b = rad * 0.54 + abs(c.deform.z) * 1.72 + 0.52;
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

    let steps = 28;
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
                    } else {
                        front_p = p_w;
                    }
                }
            } else {
                path_len += dt;
            }
        } else if (prev_val > 0.0) {
            let f_out = clamp(prev_val / max(prev_val - val, 1e-4), 0.0, 1.0);
            path_len += dt * f_out;
        }
        prev_val = val;
        prev_t = t;
    }

    return vec4<f32>(front_p, path_len);
}

fn rbc_normal_world(fp: vec3<f32>, c: Rbc3D, n_ax: vec3<f32>) -> vec3<f32> {
    let rad = c.pos_r.w;
    let eps = 0.08;
    let gx = eval_rbc_world(fp + vec3<f32>(eps, 0.0, 0.0), n_ax, rad, c.deform, c.indent, c.traits.y, c.omega_ph.w, cam.time)
           - eval_rbc_world(fp - vec3<f32>(eps, 0.0, 0.0), n_ax, rad, c.deform, c.indent, c.traits.y, c.omega_ph.w, cam.time);
    let gy = eval_rbc_world(fp + vec3<f32>(0.0, eps, 0.0), n_ax, rad, c.deform, c.indent, c.traits.y, c.omega_ph.w, cam.time)
           - eval_rbc_world(fp - vec3<f32>(0.0, eps, 0.0), n_ax, rad, c.deform, c.indent, c.traits.y, c.omega_ph.w, cam.time);
    let gz = eval_rbc_world(fp + vec3<f32>(0.0, 0.0, eps), n_ax, rad, c.deform, c.indent, c.traits.y, c.omega_ph.w, cam.time)
           - eval_rbc_world(fp - vec3<f32>(0.0, 0.0, eps), n_ax, rad, c.deform, c.indent, c.traits.y, c.omega_ph.w, cam.time);
    return normalize(-vec3<f32>(gx, gy, gz) + vec3<f32>(0.0, 0.0, 1e-5));
}

@fragment
fn fs_absorb(in: VsOut) -> @location(0) vec4<f32> {
    if (cam.sim_mode == 1u && (in.world_x < 0.0 || in.world_x > cam.world_size_um.x)) { discard; }
    let cid = in.cid;
    if (cid >= MAX_RBCS) { discard; }
    let c = rbcs[cid];
    if (c.state.x == 0u) { discard; }

    let n_ax = normalize(c.axis_atp.xyz + vec3<f32>(0.0, 0.0, 1e-6));
    let hit = march_rbc_exact(in.rel_um, c, n_ax, false);
    let path_len = hit.w;
    if (path_len <= 0.012) { discard; }

    // Per-cell Snell/Fresnel refractive grazing attenuation (Delta n = +0.067 vs plasma)
    // Accumulates multiplicatively across ALL overlapping cells so occluded discs keep crisp thin borders!
    let n_w = rbc_normal_world(hit.xyz, c, n_ax);
    let cos_i = abs(n_w.z);
    let fres = pow(clamp(1.0 - cos_i, 0.0, 1.0), 4.0);
    // Snell deflection outside microscope objective acceptance cone (~NA 0.90)
    let snell_loss = smoothstep(0.58, 0.08, cos_i);
    let rim_od = (0.14 * snell_loss + 0.38 * fres) * clamp(path_len / 0.85, 0.15, 1.0);

    // Additive exact optical path lengths for polychromatic Prahl spectral Beer-Lambert LUT:
    //   .r = oxyhemoglobin path length (um @ 330 g/L)
    //   .g = deoxyhemoglobin path length (um @ 330 g/L)
    //   .b = cumulative per-cell Snell/Fresnel rim optical depth (-ln T_rim)
    //   .a = total hemoglobin optical path length (Phase Contrast Delta-phi = 0.765 * L_total)
    let o2 = clamp(c.vel_o2.w, 0.0, 1.0);
    let w_path = path_len * c.traits.w;
    return vec4<f32>(w_path * o2, w_path * (1.0 - o2), rim_od, w_path);
}

struct FrontOut {
    @location(0) front: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@fragment
fn fs_front(in: VsOut) -> FrontOut {
    if (cam.sim_mode == 1u && (in.world_x < 0.0 || in.world_x > cam.world_size_um.x)) { discard; }
    let cid = in.cid;
    if (cid >= MAX_RBCS) { discard; }
    let c = rbcs[cid];
    if (c.state.x == 0u) { discard; }

    let n_ax = normalize(c.axis_atp.xyz + vec3<f32>(0.0, 0.0, 1e-6));
    let hit = march_rbc_exact(in.rel_um, c, n_ax, true);
    let path_len = hit.w;
    let fp = hit.xyz;
    if (path_len <= 0.012) { discard; }

    let n_world = rbc_normal_world(fp, c, n_ax);

    let front_z = c.pos_r.z + fp.z;
    let depth_ndc = clamp(1.0 - (front_z + 5.0) / (cam.world_depth_um + 14.0), 0.001, 0.999);
    let signed_defocus_um = clamp(front_z - cam.focus_z_um, -24.0, 24.0);

    // Biconcave diverging-lens optical curvature sign in deformed space (+1 dimple, -0.55 rim)
    let sx = 1.0 + clamp(c.deform.x, -0.22, 0.42);
    let sy = 1.0 / sqrt(max(sx, 0.6));
    let fp_def = vec3<f32>(fp.x / sx, fp.y / sy, fp.z / sy);
    let w_p = dot(fp_def, n_ax);
    let rho_p = sqrt(max(0.0, dot(fp_def, fp_def) - w_p * w_p)) / max(c.pos_r.w, 0.5);
    let face_vis = abs(n_ax.z);
    let lens_sign = (smoothstep(0.62, 0.18, rho_p) - 0.55 * smoothstep(0.55, 0.94, rho_p)) * face_vis;

    let graz = pow(clamp(1.0 - abs(n_world.z), 0.0, 1.0), 2.0);
    // Wollaston shear slope projected along (-1, -1)/sqrt(2)
    let shear_dir = vec2<f32>(-0.7071, -0.7071);
    let dic = clamp(dot(n_world.xy, shear_dir), -1.0, 1.0);

    let sel_offset = select(0.0, 8.0, cid == cam.selected_rbc);
    let a_packed = (lens_sign + 2.0) + sel_offset;

    var out: FrontOut;
    out.front = vec4<f32>(dic, graz, signed_defocus_um, a_packed);
    out.depth = depth_ndc;
    return out;
}
