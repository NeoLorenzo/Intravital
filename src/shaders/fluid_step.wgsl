// 160x100 Incompressible 2D Plasma Navier-Stokes Solver over the 800x500 um microscope slide
// with 2-way RBC momentum coupling, natural wet-mount micro-currents, capillary shear, and interactive pipette!

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> fluid_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> fluid_out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> pressure_in: array<f32>;
@group(0) @binding(4) var<storage, read_write> pressure_out: array<f32>;
@group(0) @binding(5) var<storage, read> g_counts: array<u32>;
@group(0) @binding(6) var<storage, read> wake_x: array<i32>;
@group(0) @binding(7) var<storage, read> wake_y: array<i32>;

fn fidx(x: i32, y: i32) -> u32 {
    let cx = clamp(x, 0, i32(FLUID_W) - 1);
    let cy = clamp(y, 0, i32(FLUID_H) - 1);
    return u32(cy) * FLUID_W + u32(cx);
}

fn sample_fluid_bilerp(pos_um: vec2<f32>) -> vec2<f32> {
    let fx_all = (pos_um.x / params.slide_w) * f32(FLUID_W) - 0.5;
    let fy_all = (pos_um.y / params.slide_h) * f32(FLUID_H) - 0.5;
    let x0 = i32(floor(fx_all));
    let y0 = i32(floor(fy_all));
    let fx = clamp(fx_all - f32(x0), 0.0, 1.0);
    let fy = clamp(fy_all - f32(y0), 0.0, 1.0);
    let v00 = fluid_in[fidx(x0, y0)].xy;
    let v10 = fluid_in[fidx(x0 + 1, y0)].xy;
    let v01 = fluid_in[fidx(x0, y0 + 1)].xy;
    let v11 = fluid_in[fidx(x0 + 1, y0 + 1)].xy;
    return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
}

@compute @workgroup_size(16, 10)
fn fluid_advect(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= FLUID_W || gid.y >= FLUID_H) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let idx = gid.y * FLUID_W + gid.x;

    let cell_w = params.slide_w / f32(FLUID_W);
    let cell_h = params.slide_h / f32(FLUID_H);
    let p_um = vec2<f32>((f32(gid.x) + 0.5) * cell_w, (f32(gid.y) + 0.5) * cell_h);

    let c = fluid_in[idx].xy;
    let l = fluid_in[fidx(x - 1, y)].xy;
    let r = fluid_in[fidx(x + 1, y)].xy;
    let d = fluid_in[fidx(x, y - 1)].xy;
    let u = fluid_in[fidx(x, y + 1)].xy;

    let adv = sample_fluid_bilerp(p_um - c * params.dt * 1.15);
    let lap = (l + r + d + u) * 0.25 - c;

    let damp = select(0.985, 0.91, params.flow_mode == 1u);
    var vel = (adv + lap * 0.24) * damp;

    // 2-way RBC-to-plasma momentum wake coupling!
    let cnt = g_counts[idx];
    if (cnt > 0u) {
        let mean_rbc_v = vec2<f32>(f32(wake_x[idx]), f32(wake_y[idx])) / (f32(cnt) * 100.0);
        vel = mix(vel, mean_rbc_v, 0.045);
    }

    // Flow Mode 0: Natural wet-mount coverslip micro-currents (slow gentle swirling convective eddies!)
    if (params.flow_mode == 0u && params.flow_speed > 0.05) {
        let nx = p_um.x / params.slide_w;
        let ny = p_um.y / params.slide_h;
        let t = params.time * 0.16;
        // Divergence-free streamfunction curl: organic gently shifting wet-mount rivers & eddies!
        let sx = cos(nx * TAU * 1.5 + t) * sin(ny * TAU * 1.5 - t * 0.7)
               + 0.45 * sin(nx * TAU * 3.0 - ny * TAU * 2.0 + t * 1.2);
        let sy = -sin(nx * TAU * 1.5 + t) * cos(ny * TAU * 1.5 - t * 0.7)
               + 0.45 * cos(nx * TAU * 2.0 + ny * TAU * 3.0 - t * 0.9);
        let target_v = vec2<f32>(sx, sy) * (params.flow_speed * 0.95);
        vel = mix(vel, target_v, 0.032);
    } else if (params.flow_mode == 2u && params.flow_speed > 0.05) {
        // Flow Mode 2: Capillary Poiseuille shear stream across the slide (fast in center, slower near coverslip walls!)
        let y_norm = (p_um.y / params.slide_h) * 2.0 - 1.0;
        let poiseuille = max(0.18, 1.0 - y_norm * y_norm * 0.78);
        let target_v = vec2<f32>(params.flow_speed * 2.4 * poiseuille, 0.0);
        vel = mix(vel, target_v, 0.065);
    }

    // Interactive micro-pipette push/flow (right-drag)
    if (params.brush_mode == 1u) {
        let rel = p_um - params.brush_pos_um;
        let bd = length(rel);
        let br = max(params.brush_rad_um, 14.0);
        if (bd < br) {
            let w = smoothstep(br, 0.0, bd);
            let push_sp = length(params.brush_vel_um);
            if (push_sp > 0.5) {
                vel += params.brush_vel_um * (w * 0.85);
            } else if (bd > 1.0) {
                // Gentle radial vortex stir when holding still
                let tang = vec2<f32>(-rel.y, rel.x) / bd;
                vel += tang * (w * 26.0);
            }
        }
    }

    // Soft coverslip glass wall damping at top/bottom (and left/right when not in capillary pass-through mode)
    let wall_y = min(p_um.y, params.slide_h - p_um.y);
    if (wall_y < 14.0) {
        vel.y *= smoothstep(0.0, 14.0, wall_y);
        vel.x *= 0.75 + 0.25 * smoothstep(0.0, 14.0, wall_y);
    }
    if (params.flow_mode != 2u) {
        let wall_x = min(p_um.x, params.slide_w - p_um.x);
        if (wall_x < 14.0) {
            vel.x *= smoothstep(0.0, 14.0, wall_x);
            vel.y *= 0.75 + 0.25 * smoothstep(0.0, 14.0, wall_x);
        }
    }

    let sp = length(vel);
    if (sp > 95.0) { vel *= (95.0 / sp); }
    fluid_out[idx] = vec4<f32>(vel, 0.0, sp);
    pressure_out[idx] = pressure_in[idx] * 0.85;
}

@compute @workgroup_size(16, 10)
fn fluid_jacobi(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= FLUID_W || gid.y >= FLUID_H) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let idx = gid.y * FLUID_W + gid.x;

    let div = 0.5 * (
        (fluid_in[fidx(x + 1, y)].x - fluid_in[fidx(x - 1, y)].x) +
        (fluid_in[fidx(x, y + 1)].y - fluid_in[fidx(x, y - 1)].y)
    );
    let p_sum = pressure_in[fidx(x - 1, y)] + pressure_in[fidx(x + 1, y)]
              + pressure_in[fidx(x, y - 1)] + pressure_in[fidx(x, y + 1)];
    pressure_out[idx] = 0.25 * (p_sum - div);
}

@compute @workgroup_size(16, 10)
fn fluid_project(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= FLUID_W || gid.y >= FLUID_H) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let idx = gid.y * FLUID_W + gid.x;

    let grad_p = 0.5 * vec2<f32>(
        pressure_in[fidx(x + 1, y)] - pressure_in[fidx(x - 1, y)],
        pressure_in[fidx(x, y + 1)] - pressure_in[fidx(x, y - 1)]
    );
    let vel = fluid_in[idx].xy - grad_p;
    let curl = 0.5 * (
        (fluid_in[fidx(x + 1, y)].y - fluid_in[fidx(x - 1, y)].y) -
        (fluid_in[fidx(x, y + 1)].x - fluid_in[fidx(x, y - 1)].x)
    );
    fluid_out[idx] = vec4<f32>(vel, curl, length(vel));
}
