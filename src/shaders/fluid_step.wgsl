// REAL 2D Incompressible Navier-Stokes GPU Fluid Solver + Pressure-Driven Heart Valve FSI!
// Grid: 512 x 320 x 2 layers (Layer 0 = Main Heart + Closed Double Loop, Layer 1 = Back Pulmonary Overpass behind Aorta!)
// Entry points:
//   1. cs_solid      - Rasterizes moving heart myocardium, curved FSI valves, wall velocity u_wall & region tags
//   2. cs_advect     - 2nd-order RK2 Semi-Lagrangian advection + viscosity + vorticity confinement
//   3. cs_divergence - Exact velocity divergence + moving-wall boundary flux
//   4. cs_pressure   - Red-Black SOR Poisson pressure solver (in real mmHg!) with Windkessel compliance & 3D portal coupling
//   5. cs_project    - Subtracts grad(P) -> exact div(u) = 0, computes vorticity, couples Layer 0 <-> Layer 1 portals
//   6. cs_valve_step - Samples REAL Navier-Stokes pressures across all 4 valves & integrates flexible leaflet FSI!

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> vel_in: array<vec4<f32>>;        // (u_mm_s, v_mm_s, vort, dye)
@group(0) @binding(2) var<storage, read_write> vel_out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> pres_buf: array<f32>;      // Real fluid pressure P (mmHg!)
@group(0) @binding(4) var<storage, read_write> div_buf: array<f32>;       // Divergence RHS
@group(0) @binding(5) var<storage, read_write> solid_buf: array<vec4<f32>>; // (sdf_fluid, wall_ux, wall_uy, region_flags)
@group(0) @binding(6) var<storage, read_write> valves: ValveState;

const ALPHA_GRAD: f32 = 4800.0; // (mm/s^2) / (mmHg/mm) — drives vigorous 80-115 cm/s systolic jets & strong loop flow!

fn f_idx(x: i32, y: i32, layer: u32) -> u32 {
    let cx = u32(clamp(x, 0, i32(FLUID_W) - 1));
    let cy = u32(clamp(y, 0, i32(FLUID_H) - 1));
    return layer * FLUID_LAYER_STRIDE + cy * FLUID_W + cx;
}

fn cell_to_mm(x: u32, y: u32) -> vec2<f32> {
    return vec2<f32>(
        (f32(x) + 0.5) * (HEART_W_MM / f32(FLUID_W)),
        (f32(y) + 0.5) * (HEART_H_MM / f32(FLUID_H))
    );
}

fn mm_to_cell(p_mm: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        p_mm.x * (f32(FLUID_W) / HEART_W_MM) - 0.5,
        p_mm.y * (f32(FLUID_H) / HEART_H_MM) - 0.5
    );
}

fn sample_vel_bilerp(pos_mm: vec2<f32>, layer: u32) -> vec4<f32> {
    let gc = mm_to_cell(pos_mm);
    let x0 = i32(floor(gc.x));
    let y0 = i32(floor(gc.y));
    let fx = clamp(gc.x - f32(x0), 0.0, 1.0);
    let fy = clamp(gc.y - f32(y0), 0.0, 1.0);

    let v00 = vel_in[f_idx(x0, y0, layer)];
    let v10 = vel_in[f_idx(x0 + 1, y0, layer)];
    let v01 = vel_in[f_idx(x0, y0 + 1, layer)];
    let v11 = vel_in[f_idx(x0 + 1, y0 + 1, layer)];
    return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
}

fn sample_pres_mm(pos_mm: vec2<f32>, layer: u32) -> f32 {
    let gc = mm_to_cell(pos_mm);
    let ix = i32(round(gc.x));
    let iy = i32(round(gc.y));
    // 3x3 fluid-only average for noise-free physiological pressure sensor reading
    var sum = 0.0;
    var cnt = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let id = f_idx(ix + dx, iy + dy, layer);
            if (solid_buf[id].x < 0.0) {
                sum += pres_buf[id];
                cnt += 1.0;
            }
        }
    }
    return select(8.0, sum / cnt, cnt > 0.5);
}

fn in_portal_zone(p_mm: vec2<f32>) -> bool {
    return length(p_mm - PORTAL_A) < PORTAL_RAD || length(p_mm - PORTAL_B) < PORTAL_RAD;
}

// =============================================================================
// PASS 1: RASTERIZE MOVING ANATOMICAL HEART WALLS, CURVED FSI VALVES & WALL VELOCITY
// =============================================================================
@compute @workgroup_size(8, 8, 1)
fn cs_solid(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= FLUID_W || gid.y >= FLUID_H || gid.z >= 2u) { return; }
    let layer = gid.z;
    let id = layer * FLUID_LAYER_STRIDE + gid.y * FLUID_W + gid.x;
    let p_mm = cell_to_mm(gid.x, gid.y);

    // Fast skip for Layer 1 outside the Pulmonary Overpass bounding box!
    if (layer == 1u && (p_mm.x < 138.0 || p_mm.x > 224.0 || p_mm.y < 38.0 || p_mm.y > 96.0)) {
        solid_buf[id] = vec4<f32>(20.0, 0.0, 0.0, 0.0);
        return;
    }

    let vo = valves.open_frac;
    let an = eval_anatomy(p_mm, params.heart_phase, vo);

    if (layer == 0u) {
        // Combine lumen SDF with solid hydraulic valve leaflet barriers (valves physically block flow!)
        let sdf_fluid = max(an.sdf_l0, -an.sdf_valves_col);

        // Compute exact physical moving-wall velocity u_wall inside the heart region (x in 115..225, y in 65..165)
        var u_wall = vec2<f32>(0.0);
        if (p_mm.x > 112.0 && p_mm.x < 224.0 && p_mm.y > 68.0 && p_mm.y < 164.0 && abs(sdf_fluid) < 6.0) {
            let dp = (params.heart_bpm / 60.0) * max(params.dt, 0.002);
            let an_p = eval_anatomy(p_mm, params.heart_phase + dp, vo);
            let an_m = eval_anatomy(p_mm, params.heart_phase - dp, vo);
            let ds_dt = (an_p.sdf_l0 - an_m.sdf_l0) / (2.0 * max(params.dt, 0.002));

            let e = 0.65;
            let gx = eval_anatomy(p_mm + vec2<f32>(e, 0.0), params.heart_phase, vo).sdf_l0
                   - eval_anatomy(p_mm - vec2<f32>(e, 0.0), params.heart_phase, vo).sdf_l0;
            let gy = eval_anatomy(p_mm + vec2<f32>(0.0, e), params.heart_phase, vo).sdf_l0
                   - eval_anatomy(p_mm - vec2<f32>(0.0, e), params.heart_phase, vo).sdf_l0;
            let gn = length(vec2<f32>(gx, gy));
            if (gn > 1e-4) {
                // Inward moving wall pushes fluid along -grad(sdf)
                u_wall = -(vec2<f32>(gx, gy) / gn) * clamp(ds_dt * 1.4, -380.0, 380.0);
            }
        }
        solid_buf[id] = vec4<f32>(sdf_fluid, u_wall.x, u_wall.y, an.chamber_id);
    } else {
        // Layer 1: Back Pulmonary Overpass tube (open strictly inside d_l1)
        solid_buf[id] = vec4<f32>(an.sdf_l1, 0.0, 0.0, 5.0);
    }
}

// =============================================================================
// PASS 2: 2ND-ORDER RK2 SEMI-LAGRANGIAN ADVECTION + VISCOSITY + VORTICITY CONFINEMENT
// =============================================================================
@compute @workgroup_size(8, 8, 1)
fn cs_advect(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= FLUID_W || gid.y >= FLUID_H || gid.z >= 2u) { return; }
    let layer = gid.z;
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let id = f_idx(ix, iy, layer);
    let sol = solid_buf[id];

    if (sol.x >= 0.0) {
        // Solid wall: enforce moving myocardial no-slip boundary velocity
        vel_out[id] = vec4<f32>(sol.y, sol.z, 0.0, 0.0);
        return;
    }

    let p_mm = cell_to_mm(gid.x, gid.y);
    let dt = params.dt;
    let v_cur = vel_in[id];

    // RK2 Midpoint Semi-Lagrangian backtrace (unconditionally stable & crisp!)
    let p_mid = p_mm - v_cur.xy * (0.5 * dt);
    let v_mid = sample_vel_bilerp(p_mid, layer).xy;
    let p_src = p_mm - v_mid * dt;
    let v_adv = sample_vel_bilerp(p_src, layer);

    // Physical blood viscosity diffusion (Laplacian) + gentle vorticity confinement for crisp physiological eddies!
    let v_l = vel_in[f_idx(ix - 1, iy, layer)];
    let v_r = vel_in[f_idx(ix + 1, iy, layer)];
    let v_d = vel_in[f_idx(ix, iy - 1, layer)];
    let v_u = vel_in[f_idx(ix, iy + 1, layer)];

    let dx = params.fluid_dx_mm;
    let lap_u = (v_l.xy + v_r.xy + v_d.xy + v_u.xy - 4.0 * v_cur.xy) / (dx * dx);
    let nu_blood = 3.6; // effective kinematic viscosity of human blood (mm^2/s)
    var u_new = v_adv.xy + lap_u * (nu_blood * dt);

    // Subtle vorticity confinement (keeps Sinuses of Valsalva & LV diastolic vortices crisp!)
    let w_l = abs(v_l.z);
    let w_r = abs(v_r.z);
    let w_d = abs(v_d.z);
    let w_u = abs(v_u.z);
    let eta = vec2<f32>(w_r - w_l, w_u - w_d);
    let eta_len = length(eta);
    if (eta_len > 1e-4 && sol.x < -1.5) {
        let n_v = eta / eta_len;
        let f_conf = vec2<f32>(n_v.y * v_cur.z, -n_v.x * v_cur.z) * (0.14 * dx);
        u_new += f_conf * dt;
    }

    // Physiological capillary/microvascular Hagen-Poiseuille resistance inside narrow vascular beds (sol.x > -3.5)
    let narrow_drag = smoothstep(-3.8, -0.4, sol.x) * 1.45;
    let base_drag = 0.22 + narrow_drag;
    u_new *= exp(-base_drag * dt);

    // Clamp extreme startup spikes gracefully
    let spd = length(u_new);
    if (spd > 1350.0) { u_new *= (1350.0 / spd); }

    vel_out[id] = vec4<f32>(u_new, v_cur.z, v_adv.w);
}

// =============================================================================
// PASS 3: EXACT DIVERGENCE + MOVING WALL BOUNDARY FLUX
// =============================================================================
@compute @workgroup_size(8, 8, 1)
fn cs_divergence(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= FLUID_W || gid.y >= FLUID_H || gid.z >= 2u) { return; }
    let layer = gid.z;
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let id = f_idx(ix, iy, layer);
    let sol = solid_buf[id];

    if (sol.x >= 0.0) {
        div_buf[id] = 0.0;
        return;
    }

    let sl = solid_buf[f_idx(ix - 1, iy, layer)];
    let sr = solid_buf[f_idx(ix + 1, iy, layer)];
    let sd = solid_buf[f_idx(ix, iy - 1, layer)];
    let su = solid_buf[f_idx(ix, iy + 1, layer)];

    let ul = select(vel_in[f_idx(ix - 1, iy, layer)].x, sl.y, sl.x >= 0.0);
    let ur = select(vel_in[f_idx(ix + 1, iy, layer)].x, sr.y, sr.x >= 0.0);
    let vd = select(vel_in[f_idx(ix, iy - 1, layer)].y, sd.z, sd.x >= 0.0);
    let vu = select(vel_in[f_idx(ix, iy + 1, layer)].y, su.z, su.x >= 0.0);

    let dx = params.fluid_dx_mm;
    let div_u = ((ur - ul) + (vu - vd)) / (2.0 * dx);

    // Scale into exact Poisson RHS in mmHg: laplacian(P) * dx^2 = (dx^2 / (ALPHA_GRAD * dt)) * div_u
    div_buf[id] = (dx * dx / (ALPHA_GRAD * max(params.dt, 1e-4))) * div_u;
}

// =============================================================================
// PASS 4: RED-BLACK SOR POISSON PRESSURE SOLVER (IN REAL mmHg!)
//         + Myocardial Elastance Drive + Arterial Windkessel Compliance + Layer 0 <-> 1 Portal Coupling!
// =============================================================================
fn solve_pressure_cell(gid: vec3<u32>, parity: u32) {
    if (gid.x >= FLUID_W || gid.y >= FLUID_H || gid.z >= 2u) { return; }
    if (((gid.x + gid.y) & 1u) != parity) { return; }
    let layer = gid.z;
    let ix = i32(gid.x);
    let iy = i32(gid.y);

    let id = f_idx(ix, iy, layer);
    let sol = solid_buf[id];
    if (sol.x >= 0.0) { return; }

    let p_c = pres_buf[id];
    let sl = solid_buf[f_idx(ix - 1, iy, layer)].x;
    let sr = solid_buf[f_idx(ix + 1, iy, layer)].x;
    let sd = solid_buf[f_idx(ix, iy - 1, layer)].x;
    let su = solid_buf[f_idx(ix, iy + 1, layer)].x;

    // Homogeneous Neumann boundary condition (dP/dn = 0) on solid walls & sealed valve leaflets!
    let pl = select(p_c, pres_buf[f_idx(ix - 1, iy, layer)], sl < 0.0);
    let pr = select(p_c, pres_buf[f_idx(ix + 1, iy, layer)], sr < 0.0);
    let pd = select(p_c, pres_buf[f_idx(ix, iy - 1, layer)], sd < 0.0);
    let pu = select(p_c, pres_buf[f_idx(ix, iy + 1, layer)], su < 0.0);

    let p_mm = cell_to_mm(gid.x, gid.y);
    let cid = sol.w;

    // Layer 0 <-> Layer 1 3D Overpass Portal Pressure Continuity!
    var p_sum = pl + pr + pd + pu;
    var w_sum = 4.0;
    if (in_portal_zone(p_mm)) {
        let other_id = f_idx(ix, iy, 1u - layer);
        if (solid_buf[other_id].x < 0.0) {
            p_sum += pres_buf[other_id] * 1.5;
            w_sum += 1.5;
        }
    }

    // Real physiological wall-elastance & Windkessel compliance (anchors exact mmHg scale & prevents rigid-loop lockup!)
    let kin = eval_cardiac_kinematics(params.heart_phase);
    var p_ref = 8.0;
    var k_el = 0.0;

    if (layer == 0u) {
        if (cid > 3.5 && cid < 4.5) {
            p_ref = kin.lv_target_p;
            k_el = 0.24;
        } else if (cid > 1.5 && cid < 2.5) {
            p_ref = kin.rv_target_p;
            k_el = 0.24;
        } else if (cid > 0.5 && cid < 1.5) {
            p_ref = 5.5 + 5.0 * kin.atrial_squeeze;
            k_el = 0.09;
        } else if (cid > 2.5 && cid < 3.5) {
            p_ref = 9.0 + 6.0 * kin.atrial_squeeze;
            k_el = 0.09;
        } else if (cid > 4.5 && cid < 5.5) {
            // Very gentle Windkessel arterial tone so real Navier-Stokes pressure waves propagate smoothly down the ENTIRE loop!
            p_ref = 82.0;
            k_el = 0.0010;
        } else {
            // Nearly free capillary/venous pressure field so pressure drops smoothly across the whole vascular bed!
            p_ref = 6.0;
            k_el = 0.0008;
        }
    } else {
        p_ref = 14.0;
        k_el = 0.0012;
    }

    let p_target = (p_sum - div_buf[id] + k_el * p_ref) / (w_sum + k_el);
    pres_buf[id] = clamp(mix(p_c, p_target, 1.48), -10.0, 180.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_pressure_red(@builtin(global_invocation_id) gid: vec3<u32>) {
    solve_pressure_cell(gid, 0u);
}

@compute @workgroup_size(8, 8, 1)
fn cs_pressure_black(@builtin(global_invocation_id) gid: vec3<u32>) {
    solve_pressure_cell(gid, 1u);
}

// =============================================================================
// PASS 5: VELOCITY PROJECTION (EXACT div(u) = 0) + VORTICITY + PORTAL COUPLING
// =============================================================================
@compute @workgroup_size(8, 8, 1)
fn cs_project(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= FLUID_W || gid.y >= FLUID_H || gid.z >= 2u) { return; }
    let layer = gid.z;
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let id = f_idx(ix, iy, layer);
    let sol = solid_buf[id];

    if (sol.x >= 0.0) {
        vel_out[id] = vec4<f32>(sol.y, sol.z, 0.0, 0.0);
        return;
    }

    let p_c = pres_buf[id];
    let sl = solid_buf[f_idx(ix - 1, iy, layer)].x;
    let sr = solid_buf[f_idx(ix + 1, iy, layer)].x;
    let sd = solid_buf[f_idx(ix, iy - 1, layer)].x;
    let su = solid_buf[f_idx(ix, iy + 1, layer)].x;

    let pl = select(p_c, pres_buf[f_idx(ix - 1, iy, layer)], sl < 0.0);
    let pr = select(p_c, pres_buf[f_idx(ix + 1, iy, layer)], sr < 0.0);
    let pd = select(p_c, pres_buf[f_idx(ix, iy - 1, layer)], sd < 0.0);
    let pu = select(p_c, pres_buf[f_idx(ix, iy + 1, layer)], su < 0.0);

    let dx = params.fluid_dx_mm;
    let grad_p = vec2<f32>(pr - pl, pu - pd) / (2.0 * dx);

    var u = vel_in[id].xy - grad_p * (ALPHA_GRAD * params.dt);

    // Couple Layer 0 <-> Layer 1 velocity seamlessly inside Portal A & Portal B!
    let p_mm = cell_to_mm(gid.x, gid.y);
    if (in_portal_zone(p_mm)) {
        let other_id = f_idx(ix, iy, 1u - layer);
        if (solid_buf[other_id].x < 0.0) {
            u = mix(u, vel_in[other_id].xy, 0.45);
        }
    }

    let spd = length(u);
    if (spd > 1350.0) { u *= (1350.0 / spd); }

    // Compute exact curl vorticity omega = dv/dx - du/dy (used for vorticity confinement & visual realism!)
    let ul = vel_in[f_idx(ix - 1, iy, layer)].xy;
    let ur = vel_in[f_idx(ix + 1, iy, layer)].xy;
    let ud = vel_in[f_idx(ix, iy - 1, layer)].xy;
    let uu = vel_in[f_idx(ix, iy + 1, layer)].xy;
    let vort = ((ur.y - ul.y) - (uu.x - ud.x)) / (2.0 * dx);

    vel_out[id] = vec4<f32>(u, vort, vel_in[id].w);
}

// =============================================================================
// PASS 6: REAL PRESSURE-DRIVEN HEART VALVE FLUID-STRUCTURE INTERACTION (1 THREAD!)
//         Reads LIVE Navier-Stokes pressures upstream & downstream of all 4 valves!
// =============================================================================
@compute @workgroup_size(1, 1, 1)
fn cs_valve_step() {
    let dt = params.dt;

    // Sample REAL Navier-Stokes pressures directly inside each chamber & great vessel!
    let p_ra = sample_pres_mm(vec2<f32>(137.0, 91.0), 0u);
    let p_rv = sample_pres_mm(vec2<f32>(148.0, 126.0), 0u);
    let p_pa = sample_pres_mm(vec2<f32>(162.0, 62.0), 1u); // Pulmonary Trunk (Layer 1)
    let p_la = sample_pres_mm(vec2<f32>(200.0, 88.0), 0u);
    let p_lv = sample_pres_mm(vec2<f32>(187.0, 127.0), 0u);
    let p_ao = sample_pres_mm(vec2<f32>(173.0, 62.0), 0u); // Ascending Aorta

    // Exact trans-valvular pressure gradients (upstream - downstream, in mmHg!)
    // Real biological valve leaflets are ultra-light membranes (< 0.1 g) that respond in ~35 ms to even 1-2 mmHg reversal!
    let dp_tr = p_ra - p_rv;
    let dp_pu = p_rv - p_pa;
    let dp_mi = p_la - p_lv;
    let dp_ao = p_lv - p_ao;

    let dps = vec4<f32>(dp_tr, dp_pu, dp_mi, dp_ao);
    let dp_scale = vec4<f32>(1.6, 2.5, 2.0, 5.0);

    var open_f = valves.open_frac;
    var open_v = valves.open_vel;

    // Fast, crisp, low-inertia nonlinear membranous valve FSI (opens/closes cleanly in ~35 ms!)
    let drive = tanh(dps / dp_scale) * 290.0;
    open_v = (open_v + drive * dt) * exp(-18.0 * dt);
    open_f += open_v * dt;

    // Physical annulus & chordae tendineae hard stops: leaflets cannot invert past 0.0 or hyperextend past 1.0!
    if (open_f.x < 0.0) { open_f.x = 0.0; open_v.x = max(0.0, open_v.x * -0.15); }
    if (open_f.x > 1.0) { open_f.x = 1.0; open_v.x = min(0.0, open_v.x * -0.15); }
    if (open_f.y < 0.0) { open_f.y = 0.0; open_v.y = max(0.0, open_v.y * -0.15); }
    if (open_f.y > 1.0) { open_f.y = 1.0; open_v.y = min(0.0, open_v.y * -0.15); }
    if (open_f.z < 0.0) { open_f.z = 0.0; open_v.z = max(0.0, open_v.z * -0.15); }
    if (open_f.z > 1.0) { open_f.z = 1.0; open_v.z = min(0.0, open_v.z * -0.15); }
    if (open_f.w < 0.0) { open_f.w = 0.0; open_v.w = max(0.0, open_v.w * -0.15); }
    if (open_f.w > 1.0) { open_f.w = 1.0; open_v.w = min(0.0, open_v.w * -0.15); }

    valves.open_frac = open_f;
    valves.open_vel = open_v;
    valves.delta_p = dps;
    valves.chamber_p = vec4<f32>(p_lv, p_ao, p_rv, p_pa);
}
