// Scale 2 Plasma Platelets (~1.8 um) & Brownian Chylomicrons (~0.25 um) inside the 240x240 um patch.

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> plasma: array<PlasmaPart>;
@group(0) @binding(2) var<storage, read> verts: array<MembraneVert>;
@group(0) @binding(3) var<storage, read> v_counts: array<u32>;
@group(0) @binding(4) var<storage, read> v_items: array<u32>;
@group(0) @binding(5) var<storage, read> fluid_vel: array<vec4<f32>>;

fn fluid_idx(ix: i32, iy: i32, res: i32) -> u32 {
    let wx = ((ix % res) + res) % res;
    let wy = ((iy % res) + res) % res;
    return u32(wy) * u32(res) + u32(wx);
}

fn sample_fluid(pos: vec2<f32>) -> vec2<f32> {
    let res = i32(params.fluid_res);
    let f = (wrap_patch(pos, params.patch_um) / params.patch_um) * f32(res) - vec2<f32>(0.5);
    let x0 = i32(floor(f.x));
    let y0 = i32(floor(f.y));
    let fx = f.x - f32(x0);
    let fy = f.y - f32(y0);
    let v00 = fluid_vel[fluid_idx(x0, y0, res)].xy;
    let v10 = fluid_vel[fluid_idx(x0 + 1, y0, res)].xy;
    let v01 = fluid_vel[fluid_idx(x0, y0 + 1, res)].xy;
    let v11 = fluid_vel[fluid_idx(x0 + 1, y0 + 1, res)].xy;
    return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= params.plasma_count) { return; }

    var p = plasma[pid];
    let sz = params.patch_um;
    let seed = pid * 747796405u + params.tick * 2891336453u + 29u;
    let br_dir = vec2<f32>(rand_signed(seed), rand_signed(seed ^ 0x9E3779B9u));

    let u_f = sample_fluid(p.pos);
    // True Stokes-Einstein Brownian motion (D ~ 1/r): tiny 0.25um chylomicrons jitter fast!
    let br_str = inverseSqrt(max(p.radius, 0.14)) * 3.8 * params.brownian_temp;
    var f = (u_f - p.vel) * 6.5 + br_dir * br_str;

    // Bounce platelets softly off nearby RBC lipid membranes
    if (p.kind == 1u) {
        let gx0 = i32(floor((wrap_patch(p.pos, sz).x / sz) * f32(VGRID_DIM)));
        let gy0 = i32(floor((wrap_patch(p.pos, sz).y / sz) * f32(VGRID_DIM)));
        let gd = i32(VGRID_DIM);
        let hit_r = p.radius + 0.75;
        let hit_r2 = hit_r * hit_r;
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            let gy = ((gy0 + dy) % gd + gd) % gd;
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let gx = ((gx0 + dx) % gd + gd) % gd;
                let b = u32(gy) * VGRID_DIM + u32(gx);
                let cnt = min(v_counts[b], VBUCKET_CAP);
                for (var s = 0u; s < cnt; s = s + 1u) {
                    let mv = verts[v_items[b * VBUCKET_CAP + s]];
                    let diff = wrap_delta(p.pos - mv.pos, sz);
                    let d2 = dot(diff, diff);
                    if (d2 > 1e-4 && d2 < hit_r2) {
                        let d = sqrt(d2);
                        f += (diff / d) * ((hit_r - d) * 18.0);
                    }
                }
            }
        }
    }

    p.vel += f * params.dt;
    let spd = length(p.vel);
    if (spd > 28.0) { p.vel *= (28.0 / spd); }
    p.pos = wrap_patch(p.pos + p.vel * params.dt, sz);
    p.phase += rand_signed(seed ^ 0x444u) * 0.25;
    plasma[pid] = p;
}
