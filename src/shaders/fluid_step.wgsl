// 128x128 Incompressible 2D Plasma Fluid Solver over the 240x240 um cellular patch.
// Currents are OFF by default (real still blood drop!) and smoothly toggleable when desired.

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> fluid_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> fluid_out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> pressure_in: array<f32>;
@group(0) @binding(4) var<storage, read_write> pressure_out: array<f32>;

fn idx_wrap(x: i32, y: i32, r: i32) -> u32 {
    let wx = ((x % r) + r) % r;
    let wy = ((y % r) + r) % r;
    return u32(wy) * u32(r) + u32(wx);
}

fn sample_fluid_bilerp(pos: vec2<f32>) -> vec2<f32> {
    let res = i32(params.fluid_res);
    let f = (wrap_patch(pos, params.patch_um) / params.patch_um) * f32(res) - vec2<f32>(0.5);
    let x0 = i32(floor(f.x));
    let y0 = i32(floor(f.y));
    let fx = f.x - f32(x0);
    let fy = f.y - f32(y0);
    let v00 = fluid_in[idx_wrap(x0, y0, res)].xy;
    let v10 = fluid_in[idx_wrap(x0 + 1, y0, res)].xy;
    let v01 = fluid_in[idx_wrap(x0, y0 + 1, res)].xy;
    let v11 = fluid_in[idx_wrap(x0 + 1, y0 + 1, res)].xy;
    return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
}

@compute @workgroup_size(16, 16)
fn fluid_advect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = params.fluid_res;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let r = i32(res);
    let idx = gid.y * res + gid.x;

    let cell_w = params.patch_um / f32(res);
    let local_p = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) * cell_w;

    let c = fluid_in[idx].xy;
    let l = fluid_in[idx_wrap(x - 1, y, r)].xy;
    let ri = fluid_in[idx_wrap(x + 1, y, r)].xy;
    let d = fluid_in[idx_wrap(x, y - 1, r)].xy;
    let u = fluid_in[idx_wrap(x, y + 1, r)].xy;

    let adv = sample_fluid_bilerp(local_p - c * params.dt * 1.1);
    let lap = (l + ri + d + u) * 0.25 - c;

    // When currents are OFF (default), fluid gently damps to complete stillness!
    let damp = select(0.92, 0.985, params.current_enabled != 0u);
    var vel = (adv + lap * 0.22) * damp;

    // Optional toggleable circular dish current (computes local tangent direction of the 10mm blood drop!)
    if (params.current_enabled != 0u && params.current_speed > 0.01) {
        let world_p = params.patch_origin_um + local_p;
        let dist = length(world_p);
        let tang = select(vec2<f32>(1.0, 0.0), vec2<f32>(-world_p.y, world_p.x) / dist, dist > 5.0);
        let shear_mod = 0.72 + 0.28 * sin(local_p.y * (TAU / params.patch_um));
        let target_v = tang * (params.current_speed * shear_mod);
        vel = mix(vel, target_v, 0.06);
    }

    // Interactive pipette stir (right-drag)
    if (params.brush_mode == 1u) {
        let rel = wrap_delta(local_p - params.brush_local_um, params.patch_um);
        let bd = length(rel);
        let br = max(params.brush_rad_um, 8.0);
        if (bd < br && bd > 0.5) {
            let tang = vec2<f32>(-rel.y, rel.x) / bd;
            vel += tang * (smoothstep(br, 0.0, bd) * 24.0 * params.brush_str);
        }
    }

    let sp = length(vel);
    if (sp > 60.0) { vel *= (60.0 / sp); }
    fluid_out[idx] = vec4<f32>(vel, 0.0, sp);
    pressure_out[idx] = pressure_in[idx] * 0.85;
}

@compute @workgroup_size(16, 16)
fn fluid_jacobi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = params.fluid_res;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let r = i32(res);
    let idx = gid.y * res + gid.x;

    let div = 0.5 * (
        (fluid_in[idx_wrap(x + 1, y, r)].x - fluid_in[idx_wrap(x - 1, y, r)].x) +
        (fluid_in[idx_wrap(x, y + 1, r)].y - fluid_in[idx_wrap(x, y - 1, r)].y)
    );
    let p_sum = pressure_in[idx_wrap(x - 1, y, r)] + pressure_in[idx_wrap(x + 1, y, r)]
              + pressure_in[idx_wrap(x, y - 1, r)] + pressure_in[idx_wrap(x, y + 1, r)];
    pressure_out[idx] = 0.25 * (p_sum - div);
}

@compute @workgroup_size(16, 16)
fn fluid_project(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = params.fluid_res;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let r = i32(res);
    let idx = gid.y * res + gid.x;

    let grad_p = 0.5 * vec2<f32>(
        pressure_in[idx_wrap(x + 1, y, r)] - pressure_in[idx_wrap(x - 1, y, r)],
        pressure_in[idx_wrap(x, y + 1, r)] - pressure_in[idx_wrap(x, y - 1, r)]
    );
    let vel = fluid_in[idx].xy - grad_p;
    let curl = 0.5 * (
        (fluid_in[idx_wrap(x + 1, y, r)].y - fluid_in[idx_wrap(x - 1, y, r)].y) -
        (fluid_in[idx_wrap(x, y + 1, r)].x - fluid_in[idx_wrap(x, y - 1, r)].x)
    );
    fluid_out[idx] = vec4<f32>(vel, curl, length(vel));
}
