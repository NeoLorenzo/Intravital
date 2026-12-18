// 256x256 GPU 2D Micro-Fluid Velocity Field inside the Circular Glass Petri Dish:
// - Receives opposite momentum jets from swimming Flagellocytes & flexing Myocytes
// - Semi-Lagrangian advection + viscous diffusion + soft incompressibility swirl
// - Strict no-slip glass boundary (zero velocity outside dish rim)

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> fluid_in: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> fluid_out: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> fluid_delta: array<atomic<i32>>;

fn sample_fluid_bilerp(pos: vec2<f32>) -> vec2<f32> {
    let fres = f32(params.fluid_res);
    let u = clamp((pos.x / params.world_size) * fres - 0.5, 0.0, fres - 1.001);
    let v = clamp((pos.y / params.world_size) * fres - 0.5, 0.0, fres - 1.001);
    let x0 = u32(floor(u));
    let y0 = u32(floor(v));
    let fx = u - f32(x0);
    let fy = v - f32(y0);
    let x1 = min(x0 + 1u, params.fluid_res - 1u);
    let y1 = min(y0 + 1u, params.fluid_res - 1u);
    let res = params.fluid_res;

    let f00 = fluid_in[y0 * res + x0];
    let f10 = fluid_in[y0 * res + x1];
    let f01 = fluid_in[y1 * res + x0];
    let f11 = fluid_in[y1 * res + x1];
    return mix(mix(f00, f10, fx), mix(f01, f11, fx), fy);
}

@compute @workgroup_size(16, 16)
fn fluid_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = params.fluid_res;
    if (gid.x >= res || gid.y >= res) { return; }

    let x = i32(gid.x);
    let y = i32(gid.y);
    let r = i32(res);
    let idx = gid.y * res + gid.x;

    // Always consume and reset atomic momentum injections from cells
    let jx = f32(atomicExchange(&fluid_delta[idx * 2u + 0u], 0)) / FLUID_FP_SCALE;
    let jy = f32(atomicExchange(&fluid_delta[idx * 2u + 1u], 0)) / FLUID_FP_SCALE;

    if (!pixel_inside_dish(x, y, r, params.world_size, params.dish_radius - 6.0)) {
        fluid_out[idx] = vec2<f32>(0.0, 0.0);
        return;
    }

    let cell_w = params.world_size / f32(res);
    let world_pos = (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) * cell_w;

    let c = fluid_in[idx];
    let l = fluid_in[gid.y * res + u32(max(x - 1, 0))];
    let ri = fluid_in[gid.y * res + u32(min(x + 1, r - 1))];
    let d = fluid_in[u32(max(y - 1, 0)) * res + gid.x];
    let u = fluid_in[u32(min(y + 1, r - 1)) * res + gid.x];

    // Semi-Lagrangian backtrace advection
    let back_pos = clamp_inside_dish(world_pos - c * params.dt * 1.4, params.world_size, params.dish_radius - 8.0);
    let adv = sample_fluid_bilerp(back_pos);

    // High microscopic fluid viscosity diffusion
    let lap = (l + ri + d + u) * 0.25 - c;

    // Soft divergence damping -> creates real swirling micro-vortices around flagella!
    let div_x = (ri.x - l.x) * 0.5;
    let div_y = (u.y - d.y) * 0.5;
    let swirl_corr = vec2<f32>(div_y * 0.14 - div_x * 0.12, -div_x * 0.14 - div_y * 0.12);

    var vel = (adv + lap * 0.22 + swirl_corr) * 0.965 + vec2<f32>(jx, jy);

    // Interactive Stir Fluid brush (mode 3) creates a realistic gentle vortex!
    if (params.brush_mode == 3u) {
        let bpos = params.brush_pos_rad_str.xy;
        let brad = max(params.brush_pos_rad_str.z, 10.0);
        let rel = world_pos - bpos;
        let dist = length(rel);
        if (dist < brad && dist > 1.0) {
            let tang = vec2<f32>(-rel.y, rel.x) / dist;
            let fall = smoothstep(brad, 0.0, dist);
            vel += tang * (fall * 14.0 * params.brush_pos_rad_str.w);
        }
    }

    // Clamp max fluid speed for numerical stability
    let sp = length(vel);
    if (sp > 42.0) {
        vel = vel * (42.0 / sp);
    }

    // Smooth no-slip damping right against the circular glass wall
    let dist_c = length(world_pos - dish_center_vec(params.world_size));
    let wall_damp = smoothstep(params.dish_radius, params.dish_radius - 28.0, dist_c);
    fluid_out[idx] = vel * wall_damp;
}
