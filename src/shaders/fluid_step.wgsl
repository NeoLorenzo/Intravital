// 256x256 True Incompressible 2D Micro-Fluid Solver (Stokes/Navier-Stokes):
// Pass 1 (fluid_advect): Semi-Lagrangian advection + viscous diffusion + cell jet injection + stir vortex
// Pass 2 (fluid_jacobi): Iterative Jacobi pressure projection (nabla^2 p = div u) -> isotropic swirling vortices!
// Pass 3 (fluid_project): Subtract grad(p) and enforce circular glass no-slip wall!

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> fluid_in: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> fluid_out: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> fluid_delta: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read> pressure_in: array<f32>;
@group(0) @binding(5) var<storage, read_write> pressure_out: array<f32>;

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
    return mix(
        mix(fluid_in[y0 * res + x0], fluid_in[y0 * res + x1], fx),
        mix(fluid_in[y1 * res + x0], fluid_in[y1 * res + x1], fx),
        fy
    );
}

@compute @workgroup_size(16, 16)
fn fluid_advect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = params.fluid_res;
    if (gid.x >= res || gid.y >= res) { return; }

    let x = i32(gid.x);
    let y = i32(gid.y);
    let r = i32(res);
    let idx = gid.y * res + gid.x;

    let jx = f32(atomicExchange(&fluid_delta[idx * 2u + 0u], 0)) / FLUID_FP_SCALE;
    let jy = f32(atomicExchange(&fluid_delta[idx * 2u + 1u], 0)) / FLUID_FP_SCALE;

    if (!pixel_inside_dish(x, y, r, params.world_size, params.dish_radius - 6.0)) {
        fluid_out[idx] = vec2<f32>(0.0, 0.0);
        pressure_out[idx] = 0.0;
        return;
    }

    let cell_w = params.world_size / f32(res);
    let world_pos = (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) * cell_w;

    let c = fluid_in[idx];
    let l = fluid_in[gid.y * res + u32(max(x - 1, 0))];
    let ri = fluid_in[gid.y * res + u32(min(x + 1, r - 1))];
    let d = fluid_in[u32(max(y - 1, 0)) * res + gid.x];
    let u = fluid_in[u32(min(y + 1, r - 1)) * res + gid.x];

    let back_pos = clamp_inside_dish(world_pos - c * params.dt * 1.3, params.world_size, params.dish_radius - 8.0);
    let adv = sample_fluid_bilerp(back_pos);
    let lap = (l + ri + d + u) * 0.25 - c;

    var vel = (adv + lap * 0.22) * 0.982 + vec2<f32>(jx, jy);

    if (params.brush_mode == 3u) {
        let bpos = params.brush_pos_rad_str.xy;
        let brad = max(params.brush_pos_rad_str.z, 10.0);
        let rel = world_pos - bpos;
        let dist = length(rel);
        if (dist < brad && dist > 1.0) {
            let tang = vec2<f32>(-rel.y, rel.x) / dist;
            let fall = smoothstep(brad, 0.0, dist);
            vel += tang * (fall * 16.0 * params.brush_pos_rad_str.w);
        }
    }

    let sp = length(vel);
    if (sp > 42.0) { vel = vel * (42.0 / sp); }

    let dist_c = length(world_pos - dish_center_vec(params.world_size));
    let wall_damp = smoothstep(params.dish_radius, params.dish_radius - 26.0, dist_c);
    fluid_out[idx] = vel * wall_damp;
    pressure_out[idx] = pressure_in[idx] * 0.85; // warm-start pressure for fast convergence!
}

@compute @workgroup_size(16, 16)
fn fluid_jacobi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = params.fluid_res;
    if (gid.x >= res || gid.y >= res) { return; }

    let x = i32(gid.x);
    let y = i32(gid.y);
    let r = i32(res);
    let idx = gid.y * res + gid.x;

    if (!pixel_inside_dish(x, y, r, params.world_size, params.dish_radius - 6.0)) {
        pressure_out[idx] = 0.0;
        return;
    }

    let xm = u32(max(x - 1, 0));
    let xp = u32(min(x + 1, r - 1));
    let ym = u32(max(y - 1, 0));
    let yp = u32(min(y + 1, r - 1));

    // Note: during jacobi, fluid_in holds the advected intermediate velocity
    let div = 0.5 * (
        (fluid_in[gid.y * res + xp].x - fluid_in[gid.y * res + xm].x) +
        (fluid_in[yp * res + gid.x].y - fluid_in[ym * res + gid.x].y)
    );

    let p_c = pressure_in[idx];
    let p_l = select(p_c, pressure_in[gid.y * res + xm], pixel_inside_dish(x - 1, y, r, params.world_size, params.dish_radius - 6.0));
    let p_r = select(p_c, pressure_in[gid.y * res + xp], pixel_inside_dish(x + 1, y, r, params.world_size, params.dish_radius - 6.0));
    let p_d = select(p_c, pressure_in[ym * res + gid.x], pixel_inside_dish(x, y - 1, r, params.world_size, params.dish_radius - 6.0));
    let p_u = select(p_c, pressure_in[yp * res + gid.x], pixel_inside_dish(x, y + 1, r, params.world_size, params.dish_radius - 6.0));

    pressure_out[idx] = 0.25 * (p_l + p_r + p_d + p_u - div);
}

@compute @workgroup_size(16, 16)
fn fluid_project(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = params.fluid_res;
    if (gid.x >= res || gid.y >= res) { return; }

    let x = i32(gid.x);
    let y = i32(gid.y);
    let r = i32(res);
    let idx = gid.y * res + gid.x;

    if (!pixel_inside_dish(x, y, r, params.world_size, params.dish_radius - 6.0)) {
        fluid_out[idx] = vec2<f32>(0.0, 0.0);
        return;
    }

    let xm = u32(max(x - 1, 0));
    let xp = u32(min(x + 1, r - 1));
    let ym = u32(max(y - 1, 0));
    let yp = u32(min(y + 1, r - 1));

    let p_c = pressure_in[idx];
    let p_l = select(p_c, pressure_in[gid.y * res + xm], pixel_inside_dish(x - 1, y, r, params.world_size, params.dish_radius - 6.0));
    let p_r = select(p_c, pressure_in[gid.y * res + xp], pixel_inside_dish(x + 1, y, r, params.world_size, params.dish_radius - 6.0));
    let p_d = select(p_c, pressure_in[ym * res + gid.x], pixel_inside_dish(x, y - 1, r, params.world_size, params.dish_radius - 6.0));
    let p_u = select(p_c, pressure_in[yp * res + gid.x], pixel_inside_dish(x, y + 1, r, params.world_size, params.dish_radius - 6.0));

    let grad_p = 0.5 * vec2<f32>(p_r - p_l, p_u - p_d);
    let vel = fluid_in[idx] - grad_p;

    let cell_w = params.world_size / f32(res);
    let world_pos = (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) * cell_w;
    let dist_c = length(world_pos - dish_center_vec(params.world_size));
    let wall_damp = smoothstep(params.dish_radius, params.dish_radius - 24.0, dist_c);
    fluid_out[idx] = vel * wall_damp;
}
