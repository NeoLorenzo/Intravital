// 8,192 Live 3D Platelets (~1.6 um) & Brownian Chylomicrons (~0.25 um) in the 800x500x16 um plasma film!

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> plasma: array<Plasma3D>;
@group(0) @binding(2) var<storage, read> rbcs: array<Rbc3D>;
@group(0) @binding(3) var<storage, read> g_counts: array<u32>;
@group(0) @binding(4) var<storage, read> g_items: array<u32>;
@group(0) @binding(5) var<storage, read> fluid_vel: array<vec4<f32>>;

fn fidx(x: i32, y: i32) -> u32 {
    let cx = clamp(x, 0, i32(FLUID_W) - 1);
    let cy = clamp(y, 0, i32(FLUID_H) - 1);
    return u32(cy) * FLUID_W + u32(cx);
}

fn sample_fluid(p_um: vec2<f32>) -> vec2<f32> {
    let fx_all = (p_um.x / params.slide_w) * f32(FLUID_W) - 0.5;
    let fy_all = (p_um.y / params.slide_h) * f32(FLUID_H) - 0.5;
    let x0 = i32(floor(fx_all));
    let y0 = i32(floor(fy_all));
    let fx = clamp(fx_all - f32(x0), 0.0, 1.0);
    let fy = clamp(fy_all - f32(y0), 0.0, 1.0);
    let v00 = fluid_vel[fidx(x0, y0)].xy;
    let v10 = fluid_vel[fidx(x0 + 1, y0)].xy;
    let v01 = fluid_vel[fidx(x0, y0 + 1)].xy;
    let v11 = fluid_vel[fidx(x0 + 1, y0 + 1)].xy;
    return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= params.plasma_count) { return; }

    var p = plasma[pid];
    let seed = pid * 747796405u + params.tick * 2891336453u + 37u;
    let br_xy = vec2<f32>(rand_signed(seed), rand_signed(seed ^ 0x9E3779B9u));
    let br_z = rand_signed(seed ^ 0x85EBCA6Bu);

    let u_f = sample_fluid(p.pos.xy);
    let z_norm = (p.pos.z / params.slide_depth) * 2.0 - 1.0;
    let z_prof = max(0.30, 1.0 - z_norm * z_norm * 0.65);

    // Chylomicrons dart faster via thermal Brownian motion than 1.6 um platelets!
    let br_amp = select(36.0, 18.0, p.kind == 1u) * params.brownian_temp;
    var vel = p.vel + ((u_f * z_prof - p.vel) * 6.5 + br_xy * br_amp) * params.dt;

    // Bounce cleanly off nearby 3D RBCs in the 3x3 bucket neighborhood
    let gx0 = clamp(i32(floor((p.pos.x / params.slide_w) * f32(GRID_W))), 0, i32(GRID_W) - 1);
    let gy0 = clamp(i32(floor((p.pos.y / params.slide_h) * f32(GRID_H))), 0, i32(GRID_H) - 1);

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        let gy = gy0 + dy;
        if (gy < 0 || gy >= i32(GRID_H)) { continue; }
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let gx = gx0 + dx;
            if (gx < 0 || gx >= i32(GRID_W)) { continue; }
            let b = u32(gy) * GRID_W + u32(gx);
            let cnt = min(g_counts[b], BUCKET_CAP);
            for (var s = 0u; s < cnt; s = s + 1u) {
                let cid = g_items[b * BUCKET_CAP + s];
                let c = rbcs[cid];
                if (c.state.x != 1u) { continue; }
                let diff = p.pos - c.pos_r.xyz;
                let d2 = dot(diff, diff);
                let min_r = c.pos_r.w * 0.85 + p.radius;
                if (d2 < min_r * min_r && d2 > 1e-5) {
                    let d = sqrt(d2);
                    let push = (min_r - d) / min_r;
                    vel += (diff.xy / d) * (push * 22.0) + c.vel_int.xy * 0.15;
                }
            }
        }
    }

    let sp = length(vel);
    if (sp > 110.0) { vel *= (110.0 / sp); }
    p.pos.x += vel.x * params.dt;
    p.pos.y += vel.y * params.dt;
    p.pos.z = clamp(p.pos.z + br_z * (4.5 * params.brownian_temp * params.dt), 0.6, params.slide_depth - 0.6);

    if (params.flow_mode == 2u) {
        if (p.pos.x > params.slide_w) { p.pos.x -= params.slide_w; }
        else if (p.pos.x < 0.0) { p.pos.x += params.slide_w; }
    } else {
        if (p.pos.x < 1.5) { p.pos.x = 1.5; vel.x = abs(vel.x); }
        else if (p.pos.x > params.slide_w - 1.5) { p.pos.x = params.slide_w - 1.5; vel.x = -abs(vel.x); }
    }
    if (p.pos.y < 1.5) { p.pos.y = 1.5; vel.y = abs(vel.y); }
    else if (p.pos.y > params.slide_h - 1.5) { p.pos.y = params.slide_h - 1.5; vel.y = -abs(vel.y); }

    p.vel = vel;
    p.phase += params.dt * 2.5;
    plasma[pid] = p;
}
