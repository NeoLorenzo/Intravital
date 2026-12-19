// 3D Ray-Marched Evans-Fung Biconcave Red Blood Cell Renderer!
// Evaluates exact 3D optical path length through tilted/tumbling/stacked/sickled/crenated RBCs
// and accumulates spectral Beer-Lambert optical depth + 3D refractive DIC / Phase-Contrast normals!

struct CameraUniforms {
    slide_cam_um: vec2<f32>,
    viewport: vec2<f32>,
    nano_cam_local_nm: vec2<f32>,
    slide_size_um: vec2<f32>,

    px_per_um: f32,
    nano_blend: f32,
    time: f32,
    optics_mode: u32,

    slide_oxygen: f32,
    hemolysis_frac: f32,
    tonicity: f32,
    selected_rbc: u32,

    nano_box_nm: f32,
    brush_pos_x: f32,
    brush_pos_y: f32,
    brush_rad_um: f32,

    brush_mode: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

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

    let rel_c = c.pos_r.xy - cam.slide_cam_um;
    let rad_pad = c.pos_r.w * (1.36 + c.physio.z * 0.35);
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

// Signed-like inside value (> 0 inside, <= 0 outside) for exact 3D Evans-Fung biconcave RBC!
fn eval_rbc_3d(
    p_local: vec3<f32>, // (u, v, w) in cell disc frame
    rad: f32,
    swell: f32,
    cren: f32,
    hbs: f32,
    deform: vec4<f32>,
    phase: f32,
    time: f32,
) -> f32 {
    // 1. Soft-body shear/contact elongation + HbS sickle crescent warp
    var u = p_local.x;
    var v = p_local.y;
    var w = p_local.z;

    let sx = 1.0 + clamp(deform.x, -0.25, 0.25);
    let sy = 1.0 / sx;
    u *= sy;
    v *= sx;

    if (hbs > 0.02) {
        // Real polymerized deoxy-HbS crescent elongation & bending!
        u /= (1.0 + hbs * 0.42);
        v = (v - hbs * 0.14 * (u * u - 5.0)) / max(1.0 - hbs * 0.48, 0.45);
    }

    let r_xy = sqrt(u * u + v * v);
    let ang = atan2(v, u);

    // 2. Hypertonic echinocyte crenation spicules + subtle 1-30 Hz ATP membrane shimmer
    let cren_mod = 1.0 + cren * 0.14 * sin(ang * 9.0 + phase) + 0.012 * sin(time * 14.0 + ang * 3.0 + phase);
    let shrink_mod = 1.0 - clamp(-swell, 0.0, 0.35) * 0.18;
    let r_eff = rad * cren_mod * shrink_mod;
    let rho = r_xy / max(r_eff, 0.5);
    if (rho >= 1.0) { return -(rho - 1.0) * r_eff; }

    let r2 = rho * rho;
    let root = sqrt(max(0.0, 1.0 - r2));

    // Exact Evans & Fung (1972) human erythrocyte profile: 0.81 um central dimple -> 2.56 um torus rim!
    let h_evans = 0.5 * r_eff * root * (0.21 + 2.02 * r2 - 1.13 * r2 * r2);
    let h_sphere = 0.84 * r_eff * root;
    let h_half = mix(h_evans, h_sphere, clamp(swell, 0.0, 1.0)) * (1.0 - deform.w * 0.14);

    // Subtle parachute cupping in shear flow
    let w_shifted = w - deform.z * 0.55 * (1.0 - r2);
    return h_half - abs(w_shifted);
}

struct FsOut {
    @location(0) absorb: vec4<f32>, // rgb = physical Beer-Lambert spectral optical depth, a = inside_nano_mask
    @location(1) optics: vec4<f32>, // r = DIC 3D shading, g = refractive rim / phase halo, b = darkfield edge, a = select
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let cid = in.cid;
    if (cid >= MAX_RBCS) { discard; }
    let c = rbcs[cid];
    let alive = c.state.x;
    if (alive == 0u) { discard; }

    let rad = c.pos_r.w;
    let swell = c.axis_sw.w;
    let cren = c.physio.w;
    let hbs = c.physio.z;
    let phase = c.omega_ph.w;
    let axis = normalize(c.axis_sw.xyz + vec3<f32>(0.0, 0.0, 1e-5));
    let basis = disc_basis(axis);
    let u_ax = basis[0];
    let v_ax = basis[1];
    let n_ax = basis[2];

    // Bounding sphere quick reject for ray along viewing Z-axis
    let bound_r = rad * (1.28 + hbs * 0.34);
    let xy2 = dot(in.rel_um, in.rel_um);
    if (xy2 >= bound_r * bound_r) { discard; }

    let z_span = sqrt(max(0.0, bound_r * bound_r - xy2));
    let steps = 24;
    let dt = (2.0 * z_span) / f32(steps);

    var path_len = 0.0;
    var hit_front = false;
    var front_p = vec3<f32>(0.0);
    var prev_val = -1.0;
    var prev_t = z_span;

    // March from front (+z_span, coverslip side) toward back (-z_span, glass slide side)
    // with exact sub-step zero-crossing interpolation + bisection so 3D surfaces have ZERO banding!
    for (var i = 0; i < steps; i = i + 1) {
        let t = z_span - (f32(i) + 0.5) * dt;
        let p_w = vec3<f32>(in.rel_um, t);
        let p_loc = vec3<f32>(dot(p_w, u_ax), dot(p_w, v_ax), dot(p_w, n_ax));
        let val = eval_rbc_3d(p_loc, rad, swell, cren, hbs, c.deform, phase, cam.time);

        if (val > 0.0) {
            if (prev_val <= 0.0) {
                // Exact entry crossing between prev_t (outside) and t (inside)
                let f_in = clamp(val / max(val - prev_val, 1e-4), 0.0, 1.0);
                path_len += dt * f_in;
                if (!hit_front) {
                    hit_front = true;
                    // 2-iteration bisection refines front_p to < 0.02 um -> silky-smooth 3D normals!
                    var ta = prev_t;
                    var tb = t;
                    for (var b = 0; b < 3; b = b + 1) {
                        let tm = 0.5 * (ta + tb);
                        let pm = vec3<f32>(in.rel_um, tm);
                        let pm_loc = vec3<f32>(dot(pm, u_ax), dot(pm, v_ax), dot(pm, n_ax));
                        let vm = eval_rbc_3d(pm_loc, rad, swell, cren, hbs, c.deform, phase, cam.time);
                        if (vm > 0.0) { tb = tm; } else { ta = tm; }
                    }
                    front_p = vec3<f32>(in.rel_um, 0.5 * (ta + tb));
                }
            } else {
                path_len += dt;
            }
        } else if (prev_val > 0.0) {
            // Exact exit crossing between prev_t (inside) and t (outside)
            let f_out = clamp(prev_val / max(prev_val - val, 1e-4), 0.0, 1.0);
            path_len += dt * (f_out - 0.5);
        }
        prev_val = val;
        prev_t = t;
    }

    if (path_len <= 0.015) { discard; }

    // Depth-of-field / optical focus weight (subtle realism across the 16 um coverslip depth)
    let focus_z = 7.5;
    let defocus = abs(c.pos_r.z - focus_z) / 14.0;

    // Analytical 3D surface normal at front membrane entry (for glossy DIC relief & refractive phase rims!)
    let eps = 0.16;
    let fp_loc = vec3<f32>(dot(front_p, u_ax), dot(front_p, v_ax), dot(front_p, n_ax));
    let fx = eval_rbc_3d(fp_loc + vec3<f32>(eps, 0.0, 0.0), rad, swell, cren, hbs, c.deform, phase, cam.time)
           - eval_rbc_3d(fp_loc - vec3<f32>(eps, 0.0, 0.0), rad, swell, cren, hbs, c.deform, phase, cam.time);
    let fy = eval_rbc_3d(fp_loc + vec3<f32>(0.0, eps, 0.0), rad, swell, cren, hbs, c.deform, phase, cam.time)
           - eval_rbc_3d(fp_loc - vec3<f32>(0.0, eps, 0.0), rad, swell, cren, hbs, c.deform, phase, cam.time);
    let fz = eval_rbc_3d(fp_loc + vec3<f32>(0.0, 0.0, eps), rad, swell, cren, hbs, c.deform, phase, cam.time)
           - eval_rbc_3d(fp_loc - vec3<f32>(0.0, 0.0, eps), rad, swell, cren, hbs, c.deform, phase, cam.time);
    let n_loc = normalize(-vec3<f32>(fx, fy, fz) + vec3<f32>(0.0, 0.0, 1e-4));
    let n_world = normalize(u_ax * n_loc.x + v_ax * n_loc.y + n_ax * n_loc.z + vec3<f32>(0.0, 0.0, 1e-4));

    // Grazing refractive rim (strongest where viewing ray grazes the 3D curved lipid membrane!)
    let graz = pow(clamp(1.0 - abs(n_world.z), 0.0, 1.0), 1.85);
    let light_dir = normalize(vec3<f32>(-0.62, -0.62, 0.48));
    let dic_shade = clamp(dot(n_world.xy, light_dir.xy), -1.0, 1.0) * (0.45 + 0.55 * graz);

    // Hemolyzed ghost shell: empty membrane with tiny residual hemoglobin!
    if (alive == 2u) {
        let ga = f32(c.state.w) * 0.001;
        let ghost_rim = graz * ga;
        var out: FsOut;
        out.absorb = vec4<f32>(vec3<f32>(0.06, 0.14, 0.16) * ghost_rim * 0.45, 0.0);
        out.optics = vec4<f32>(dic_shade * ghost_rim * 0.45, ghost_rim * 0.55, ghost_rim * 0.65, 0.0);
        return out;
    }

    // Physical Hemoglobin Spectral Absorption Coefficients (Beer-Lambert law: I = I0 * exp(-mu * L)!)
    // Oxyhemoglobin absorbs green & blue strongly while transmitting warm ruby-scarlet red;
    // Deoxyhemoglobin absorbs red more strongly -> deeper venous purple-burgundy!
    let o2 = clamp(c.physio.x, 0.0, 1.0);
    let mchc = c.traits.w; // 0.90..1.12 physiological hemoglobin concentration variation!
    let mu_oxy = vec3<f32>(0.10, 0.72, 0.88);   // rich glowing arterial crimson-scarlet
    let mu_deoxy = vec3<f32>(0.36, 0.92, 0.62); // deep venous burgundy-plum
    var mu = mix(mu_deoxy, mu_oxy, o2);
    // Polymerized deoxy-HbS increases optical density & plum tint
    mu = mix(mu, vec3<f32>(0.42, 0.98, 0.72), hbs * 0.45);

    // Scale optical depth cleanly so 0.81 um dimple is bright translucent rose-amber,
    // 2.56 um torus rim is lush ruby-crimson, and 6+ um edge-on / stacked Rouleaux is deep rich ruby!
    let opt_depth = mu * (path_len * 0.68 * mchc);

    // Subtle specular/DIC membrane highlight + refractive edge darkline
    let rim_sig = graz * (1.0 - defocus * 0.35);
    let darkfield_scatter = (graz * 1.15 + smoothstep(0.4, 2.2, path_len) * 0.22) * (1.0 - defocus * 0.25);
    let sel = select(0.0, 1.0, cid == cam.selected_rbc);

    // Inside-RBC mask for Scale 3 seamless 5.5 nm hemoglobin molecular dissolve!
    let inside_nano = smoothstep(0.18, 0.65, path_len);

    var out: FsOut;
    out.absorb = vec4<f32>(opt_depth, inside_nano);
    out.optics = vec4<f32>(dic_shade * (1.0 - defocus * 0.3), rim_sig, darkfield_scatter, sel);
    return out;
}
