// 48,000 Passive Blood Flow Streamline Tracers Advected by the REAL 2D Navier-Stokes Velocity Field!
// - Exact RK2 midpoint advection inside bilinearly-interpolated Navier-Stokes velocity u(x, y, t)
// - Seamless Layer 0 <-> Layer 1 overpass transitions through Portal A (Pulmonary Valve) & Portal B (Pulmonary Artery)
// - Zero hardcoded flow rails: every jet, vortex, Valsalva eddy, and Poiseuille curve emerges from Navier-Stokes!

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> parcels: array<FlowParcel>;
@group(0) @binding(2) var<storage, read> fluid_vel: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> fluid_solid: array<vec4<f32>>;

fn f_idx(x: i32, y: i32, layer: u32) -> u32 {
    let cx = u32(clamp(x, 0, i32(FLUID_W) - 1));
    let cy = u32(clamp(y, 0, i32(FLUID_H) - 1));
    return layer * FLUID_LAYER_STRIDE + cy * FLUID_W + cx;
}

fn mm_to_cell(p_mm: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        p_mm.x * (f32(FLUID_W) / HEART_W_MM) - 0.5,
        p_mm.y * (f32(FLUID_H) / HEART_H_MM) - 0.5
    );
}

fn sample_vel(pos_mm: vec2<f32>, layer: u32) -> vec2<f32> {
    let gc = mm_to_cell(pos_mm);
    let x0 = i32(floor(gc.x));
    let y0 = i32(floor(gc.y));
    let fx = clamp(gc.x - f32(x0), 0.0, 1.0);
    let fy = clamp(gc.y - f32(y0), 0.0, 1.0);

    let v00 = fluid_vel[f_idx(x0, y0, layer)].xy;
    let v10 = fluid_vel[f_idx(x0 + 1, y0, layer)].xy;
    let v01 = fluid_vel[f_idx(x0, y0 + 1, layer)].xy;
    let v11 = fluid_vel[f_idx(x0 + 1, y0 + 1, layer)].xy;
    return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
}

fn sample_sdf(pos_mm: vec2<f32>, layer: u32) -> f32 {
    let gc = mm_to_cell(pos_mm);
    let x0 = i32(floor(gc.x));
    let y0 = i32(floor(gc.y));
    let fx = clamp(gc.x - f32(x0), 0.0, 1.0);
    let fy = clamp(gc.y - f32(y0), 0.0, 1.0);

    let s00 = fluid_solid[f_idx(x0, y0, layer)].x;
    let s10 = fluid_solid[f_idx(x0 + 1, y0, layer)].x;
    let s01 = fluid_solid[f_idx(x0, y0 + 1, layer)].x;
    let s11 = fluid_solid[f_idx(x0 + 1, y0 + 1, layer)].x;
    return mix(mix(s00, s10, fx), mix(s01, s11, fx), fy);
}

fn sample_sdf_grad(pos_mm: vec2<f32>, layer: u32) -> vec2<f32> {
    let e = 0.70;
    let gx = sample_sdf(pos_mm + vec2<f32>(e, 0.0), layer) - sample_sdf(pos_mm - vec2<f32>(e, 0.0), layer);
    let gy = sample_sdf(pos_mm + vec2<f32>(0.0, e), layer) - sample_sdf(pos_mm - vec2<f32>(0.0, e), layer);
    let gl = length(vec2<f32>(gx, gy));
    return select(vec2<f32>(1.0, 0.0), vec2<f32>(gx, gy) / gl, gl > 1e-4);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= params.parcel_count) { return; }

    var pr = parcels[pid];
    var p = pr.pos_mm;
    let prev_p = p;
    var layer = select(0u, 1u, pr.layer_flag > 0.5);

    // Seamless Layer 0 <-> Layer 1 overpass handoff at Portal A (Pulmonary Valve) & Portal B (Pulmonary Artery)!
    if (layer == 0u && length(p - PORTAL_A) < PORTAL_RAD - 1.2 && sample_sdf(p, 1u) < -0.5) {
        let v_check = sample_vel(p, 1u);
        if (v_check.y < 0.0 || v_check.x > 10.0) {
            layer = 1u;
        }
    } else if (layer == 1u && length(p - PORTAL_B) < PORTAL_RAD - 1.2 && sample_sdf(p, 0u) < -0.5) {
        layer = 0u;
    }

    let dt = params.dt;
    let seed = pid * 747796405u + params.tick * 2891336453u + 17u;

    // Exact RK2 midpoint advection inside the REAL Navier-Stokes velocity field!
    let v1 = sample_vel(p, layer);
    let v2 = sample_vel(p + v1 * (0.5 * dt), layer);
    // Tiny physical Brownian/shear dispersion so tracers stay lushly spread across the lumen
    let disp = vec2<f32>(rand_signed(seed), rand_signed(seed ^ 0x9E3779B9u)) * 12.0;
    let vel = v2 + disp;

    p += vel * dt;

    // Gentle wall projection (keeps tracers smoothly inside lumen without clinging to walls!)
    let sdf_now = sample_sdf(p, layer);
    if (sdf_now > -0.65) {
        let g = sample_sdf_grad(p, layer);
        p -= g * (sdf_now + 1.15);
    }

    // Safety rescue if a moving valve leaflet ever pinches a tracer strictly inside solid wall
    if (sample_sdf(p, layer) > 0.8) {
        let g2 = sample_sdf_grad(p, layer);
        p -= g2 * 2.5;
    }

    p.x = clamp(p.x, 4.0, HEART_W_MM - 4.0);
    p.y = clamp(p.y, 4.0, HEART_H_MM - 4.0);

    pr.pos_mm = p;
    pr.prev_mm = mix(prev_p, p, 0.20);
    pr.vel_mm_s = v2;
    pr.layer_flag = f32(layer);
    parcels[pid] = pr;
}
