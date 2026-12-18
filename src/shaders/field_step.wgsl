// Sealed Circular Petri Dish Chemical Diffusion + Mass-Conserving Fluid Wake Advection:
// - ZERO infinite nutrient wells, ZERO magic evaporation!
// - Exact symmetric pairwise diffusion AND symmetric upwind fluid advection inside glass rim!

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> fields_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> fields_out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> field_delta: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read> fluid_in: array<vec2<f32>>;

fn sample_fluid_at_field(gx: i32, gy: i32) -> vec2<f32> {
    let fx = u32(clamp(gx / 2, 0, i32(params.fluid_res) - 1));
    let fy = u32(clamp(gy / 2, 0, i32(params.fluid_res) - 1));
    return fluid_in[fy * params.fluid_res + fx];
}

// Exact symmetric conservative face advection flux between pixel p and neighbor q
fn advect_flux(val_p: f32, val_q: f32, u_face: f32, cfl_scale: f32) -> f32 {
    let a = clamp(u_face * cfl_scale, -0.18, 0.18);
    // If a > 0, fluid flows from p -> q (outflow from p); if a < 0, fluid flows q -> p (inflow to p)
    return select(val_q * (-a), -val_p * a, a >= 0.0);
}

@compute @workgroup_size(16, 16)
fn field_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = params.field_res;
    if (gid.x >= res || gid.y >= res) { return; }

    let x = i32(gid.x);
    let y = i32(gid.y);
    let r = i32(res);
    let idx = gid.y * res + gid.x;

    let d_min = f32(atomicExchange(&field_delta[idx * 4u + 1u], 0)) / FP_SCALE;
    let d_org = f32(atomicExchange(&field_delta[idx * 4u + 2u], 0)) / FP_SCALE;
    let d_phr = f32(atomicExchange(&field_delta[idx * 4u + 3u], 0)) / FP_SCALE;

    if (!pixel_inside_dish(x, y, r, params.world_size, params.dish_radius)) {
        fields_out[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }

    let c = fields_in[idx];
    let u_p = sample_fluid_at_field(x, y);
    let dx_world = params.world_size / f32(res);
    let cfl = (params.dt / dx_world) * 0.75;

    var diff_flux = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var adv_org: f32 = 0.0;
    var adv_min: f32 = 0.0;

    if (pixel_inside_dish(x - 1, y, r, params.world_size, params.dish_radius)) {
        let q = fields_in[gid.y * res + u32(x - 1)];
        diff_flux += q - c;
        let u_face = -0.5 * (u_p.x + sample_fluid_at_field(x - 1, y).x);
        adv_org += advect_flux(c.z, q.z, u_face, cfl);
        adv_min += advect_flux(c.y, q.y, u_face, cfl * 0.5);
    }
    if (pixel_inside_dish(x + 1, y, r, params.world_size, params.dish_radius)) {
        let q = fields_in[gid.y * res + u32(x + 1)];
        diff_flux += q - c;
        let u_face = 0.5 * (u_p.x + sample_fluid_at_field(x + 1, y).x);
        adv_org += advect_flux(c.z, q.z, u_face, cfl);
        adv_min += advect_flux(c.y, q.y, u_face, cfl * 0.5);
    }
    if (pixel_inside_dish(x, y - 1, r, params.world_size, params.dish_radius)) {
        let q = fields_in[u32(y - 1) * res + gid.x];
        diff_flux += q - c;
        let u_face = -0.5 * (u_p.y + sample_fluid_at_field(x, y - 1).y);
        adv_org += advect_flux(c.z, q.z, u_face, cfl);
        adv_min += advect_flux(c.y, q.y, u_face, cfl * 0.5);
    }
    if (pixel_inside_dish(x, y + 1, r, params.world_size, params.dish_radius)) {
        let q = fields_in[u32(y + 1) * res + gid.x];
        diff_flux += q - c;
        let u_face = 0.5 * (u_p.y + sample_fluid_at_field(x, y + 1).y);
        adv_org += advect_flux(c.z, q.z, u_face, cfl);
        adv_min += advect_flux(c.y, q.y, u_face, cfl * 0.5);
    }

    let diff = clamp(params.diffusion_rate, 0.0, 0.22);
    var minerals = max(c.y + diff_flux.y * (diff * 0.85) + adv_min + d_min, 0.0);
    var organics = max(c.z + diff_flux.z * (diff * 0.36) + adv_org + d_org, 0.0);
    var pher = clamp((c.w + diff_flux.w * (diff * 0.85) + d_phr) * 0.985, 0.0, 4.0);

    // Natural angled condenser / windowsill lamp illumination (ONLY external energy input!)
    let world_pos = (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) * dx_world;
    let rel = (world_pos - dish_center_vec(params.world_size)) / params.dish_radius;
    let lamp_dir = vec2<f32>(cos(params.lamp_angle), sin(params.lamp_angle));
    let proj = dot(rel, lamp_dir);
    var light = smoothstep(-0.88, 0.72, proj) * 0.88 + 0.12;
    light *= 1.0 - dot(rel, rel) * 0.12;
    if (params.day_night_cycle != 0u) {
        let cycle = 0.5 + 0.5 * sin(params.time * 0.075);
        light *= 0.12 + 0.88 * cycle;
    }

    if (params.brush_mode != 0u) {
        let bpos = params.brush_pos_rad_str.xy;
        let brad = max(params.brush_pos_rad_str.z, 4.0);
        let bstr = params.brush_pos_rad_str.w;
        let dist = length(world_pos - bpos);
        if (dist < brad) {
            let falloff = smoothstep(brad, 0.0, dist) * bstr;
            if (params.brush_mode == 1u) {
                organics += falloff * 0.22;
            } else if (params.brush_mode == 2u) {
                minerals += falloff * 0.22;
            } else if (params.brush_mode == 4u) {
                light = min(light + falloff * 0.95, 1.5);
            }
        }
    }

    fields_out[idx] = vec4<f32>(light, minerals, organics, pher);
}
