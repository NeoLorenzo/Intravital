// 6,144 Live 3D Platelets (~1.6 um) & Brownian Chylomicrons (~0.25 um) on the Still Microscope Slide!

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> plasma: array<Plasma3D>;
@group(0) @binding(2) var<storage, read> rbcs: array<Rbc3D>;
@group(0) @binding(3) var<storage, read> g_counts: array<u32>;
@group(0) @binding(4) var<storage, read> g_items: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= params.plasma_count || params.sim_mode != 0u) { return; }

    var p = plasma[pid];
    let seed = pid * 747796405u + params.tick * 2891336453u + 37u;
    let br_xy = vec2<f32>(rand_signed(seed), rand_signed(seed ^ 0x9E3779B9u));
    let br_z = rand_signed(seed ^ 0x85EBCA6Bu);

    let br_amp = select(14.0, 7.5, p.kind == 1u) * params.brownian_temp;
    var vel = p.vel * exp(-10.0 * params.dt) + br_xy * (br_amp * params.dt);

    let gx0 = clamp(i32(floor((p.pos.x / params.world_w) * f32(GRID_W))), 0, i32(GRID_W) - 1);
    let gy0 = clamp(i32(floor((p.pos.y / params.world_h) * f32(GRID_H))), 0, i32(GRID_H) - 1);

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
                    vel += (diff.xy / d) * (push * 85.0 * params.dt);
                }
            }
        }
    }

    let sp = length(vel);
    if (sp > 65.0) { vel *= (65.0 / sp); }

    p.pos.x += vel.x * params.dt;
    p.pos.y += vel.y * params.dt;
    p.pos.z = clamp(p.pos.z + br_z * (4.0 * params.brownian_temp * params.dt), 0.6, params.world_depth - 0.6);

    if (p.pos.x < 1.5) { p.pos.x = 1.5; vel.x = abs(vel.x); }
    else if (p.pos.x > params.world_w - 1.5) { p.pos.x = params.world_w - 1.5; vel.x = -abs(vel.x); }
    if (p.pos.y < 1.5) { p.pos.y = 1.5; vel.y = abs(vel.y); }
    else if (p.pos.y > params.world_h - 1.5) { p.pos.y = params.world_h - 1.5; vel.y = -abs(vel.y); }

    p.vel = vel;
    p.phase += params.dt * 2.5;
    plasma[pid] = p;
}
