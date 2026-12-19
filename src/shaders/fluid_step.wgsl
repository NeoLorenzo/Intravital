// 256x256 Incompressible 2D Circular Petri Dish Plasma Fluid Solver:
// Driven by an adjustable divergence-free circular swirling current around the Petri dish
// so red blood cells naturally flow, tumble, shear, form rouleaux in slow regions & flex in fast shear!

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> fluid_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> fluid_out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> fluid_force: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read> pressure_in: array<f32>;
@group(0) @binding(5) var<storage, read_write> pressure_out: array<f32>;

fn fluid_inside_dish(x: i32, y: i32, res: i32, max_r: f32) -> bool {
    let cell_w = params.world_size / f32(res);
    let wp = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5)) * cell_w;
    let rel = wp - vec2<f32>(params.world_size * 0.5);
    return dot(rel, rel) <= max_r * max_r;
}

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
        mix(fluid_in[y0 * res + x0].xy, fluid_in[y0 * res + x1].xy, fx),
        mix(fluid_in[y1 * res + x0].xy, fluid_in[y1 * res + x1].xy, fx),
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

    let jx = f32(atomicExchange(&fluid_force[idx * 2u + 0u], 0)) * (1.0 / 256.0);
    let jy = f32(atomicExchange(&fluid_force[idx * 2u + 1u], 0)) * (1.0 / 256.0);

    if (!fluid_inside_dish(x, y, r, params.dish_radius - 6.0)) {
        fluid_out[idx] = vec4<f32>(0.0);
        pressure_out[idx] = 0.0;
        return;
    }

    let cell_w = params.world_size / f32(res);
    let world_pos = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) * cell_w;

    let c = fluid_in[idx].xy;
    let l = fluid_in[gid.y * res + u32(max(x - 1, 0))].xy;
    let ri = fluid_in[gid.y * res + u32(min(x + 1, r - 1))].xy;
    let d = fluid_in[u32(max(y - 1, 0)) * res + gid.x].xy;
    let u = fluid_in[u32(min(y + 1, r - 1)) * res + gid.x].xy;

    let back_cl = clamp_inside_dish(world_pos - c * params.dt * 1.25, vec2<f32>(0.0), 8.0, params);
    let adv = sample_fluid_bilerp(back_cl.xy);
    let lap = (l + ri + d + u) * 0.25 - c;

    var vel = (adv + lap * 0.24) * 0.988 + vec2<f32>(jx, jy) * 0.35;

    // Real divergence-free Circular Petri Dish Swirl Current (Taylor-Couette / laminar annular profile!)
    // Zero velocity at center & no-slip glass rim, smooth shear profile peaking around r/R = 0.58!
    let rel = world_pos - vec2<f32>(params.world_size * 0.5);
    let dist_c = length(rel);
    if (dist_c > 2.0 && params.swirl_speed > 0.01) {
        let rf = clamp(dist_c / params.dish_radius, 0.0, 1.0);
        let tang = vec2<f32>(-rel.y, rel.x) / dist_c;
        let radial_profile = sin(rf * PI) * (0.45 + 0.55 * smoothstep(0.0, 0.32, rf));
        let target_swirl = tang * (params.swirl_speed * radial_profile);
        vel = mix(vel, target_swirl, 0.055);
    }

    // Interactive pipette stir vortex (brush_mode == 1) or shear poke (brush_mode == 3)
    if (params.brush_mode == 1u || params.brush_mode == 3u) {
        let rel_b = world_pos - params.brush_pos_rad_str.xy;
        let bd = length(rel_b);
        let brad = max(params.brush_pos_rad_str.z, 14.0);
        if (bd < brad && bd > 1.0) {
            let tang = vec2<f32>(-rel_b.y, rel_b.x) / bd;
            let fall = smoothstep(brad, 0.0, bd);
            let boost = select(14.0, 28.0, params.brush_mode == 3u);
            vel += tang * (fall * boost * params.brush_pos_rad_str.w);
        }
    }

    let sp = length(vel);
    if (sp > 42.0) { vel = vel * (42.0 / sp); }

    let wall_damp = smoothstep(params.dish_radius, params.dish_radius - 28.0, dist_c);
    fluid_out[idx] = vec4<f32>(vel * wall_damp, 0.0, sp);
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

    if (!fluid_inside_dish(x, y, r, params.dish_radius - 6.0)) {
        pressure_out[idx] = 0.0;
        return;
    }

    let xm = u32(max(x - 1, 0));
    let xp = u32(min(x + 1, r - 1));
    let ym = u32(max(y - 1, 0));
    let yp = u32(min(y + 1, r - 1));

    let div = 0.5 * (
        (fluid_in[gid.y * res + xp].x - fluid_in[gid.y * res + xm].x) +
        (fluid_in[yp * res + gid.x].y - fluid_in[ym * res + gid.x].y)
    );

    let p_c = pressure_in[idx];
    let p_l = select(p_c, pressure_in[gid.y * res + xm], fluid_inside_dish(x - 1, y, r, params.dish_radius - 6.0));
    let p_r = select(p_c, pressure_in[gid.y * res + xp], fluid_inside_dish(x + 1, y, r, params.dish_radius - 6.0));
    let p_d = select(p_c, pressure_in[ym * res + gid.x], fluid_inside_dish(x, y - 1, r, params.dish_radius - 6.0));
    let p_u = select(p_c, pressure_in[yp * res + gid.x], fluid_inside_dish(x, y + 1, r, params.dish_radius - 6.0));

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

    if (!fluid_inside_dish(x, y, r, params.dish_radius - 6.0)) {
        fluid_out[idx] = vec4<f32>(0.0);
        return;
    }

    let xm = u32(max(x - 1, 0));
    let xp = u32(min(x + 1, r - 1));
    let ym = u32(max(y - 1, 0));
    let yp = u32(min(y + 1, r - 1));

    let p_c = pressure_in[idx];
    let p_l = select(p_c, pressure_in[gid.y * res + xm], fluid_inside_dish(x - 1, y, r, params.dish_radius - 6.0));
    let p_r = select(p_c, pressure_in[gid.y * res + xp], fluid_inside_dish(x + 1, y, r, params.dish_radius - 6.0));
    let p_d = select(p_c, pressure_in[ym * res + gid.x], fluid_inside_dish(x, y - 1, r, params.dish_radius - 6.0));
    let p_u = select(p_c, pressure_in[yp * res + gid.x], fluid_inside_dish(x, y + 1, r, params.dish_radius - 6.0));

    let grad_p = 0.5 * vec2<f32>(p_r - p_l, p_u - p_d);
    let vel = fluid_in[idx].xy - grad_p;

    let curl = 0.5 * (
        (fluid_in[gid.y * res + xp].y - fluid_in[gid.y * res + xm].y) -
        (fluid_in[yp * res + gid.x].x - fluid_in[ym * res + gid.x].x)
    );

    let cell_w = params.world_size / f32(res);
    let world_pos = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) * cell_w;
    let dist_c = length(world_pos - vec2<f32>(params.world_size * 0.5));
    let wall_damp = smoothstep(params.dish_radius, params.dish_radius - 26.0, dist_c);
    let v_final = vel * wall_damp;
    fluid_out[idx] = vec4<f32>(v_final, curl * wall_damp, length(v_final));
}
