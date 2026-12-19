// Subtle Natural Plasma Chylomicrons (optical depth only — follows vessel flow in Mode 1!)

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> plasma: array<Plasma3D>;
@group(0) @binding(2) var<storage, read> plaque_bins: array<vec2<f32>>;

fn sample_plaque(x_um: f32) -> vec2<f32> {
    let u = fract(x_um / VESSEL_LEN_UM) * f32(PLAQUE_BINS);
    let i0 = u32(floor(u)) % PLAQUE_BINS;
    let i1 = (i0 + 1u) % PLAQUE_BINS;
    return mix(plaque_bins[i0], plaque_bins[i1], fract(u));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= params.plasma_count) { return; }

    var p = plasma[pid];
    let t_s = params.time * 1.4 + p.phase;
    let br = vec2<f32>(sin(t_s * 1.3 + f32(pid) * 0.43), cos(t_s * 1.1 + f32(pid) * 0.79)) * (4.5 * params.brownian_temp);

    if (params.sim_mode == 0u) {
        var vel = p.vel * exp(-10.0 * params.dt) + br * params.dt;
        p.pos.x = clamp(p.pos.x + vel.x * params.dt, 2.0, params.world_w - 2.0);
        p.pos.y = clamp(p.pos.y + vel.y * params.dt, 2.0, params.world_h - 2.0);
        p.vel = vel;
    } else {
        let pulse = vessel_pulse_wave(params.heart_phase);
        let base_r = VESSEL_BASE_R_UM * params.vessel_tone * (1.0 + (pulse - 0.8) * 0.025);
        let pl = sample_plaque(p.pos.x);
        let max_pl = max(0.0, base_r - 2.6);
        let y_top = (VESSEL_CENTER_Y_UM - base_r) + min(pl.x, max_pl);
        let y_bot = (VESSEL_CENTER_Y_UM + base_r) - min(pl.y, max_pl);
        let y_c = 0.5 * (y_top + y_bot);
        let r_y = max(2.2, 0.5 * (y_bot - y_top));
        let dy_rel = clamp((p.pos.y - y_c) / r_y, -0.95, 0.95);
        let area_ratio = clamp((VESSEL_BASE_R_UM * VESSEL_BASE_R_UM) / max(r_y * base_r, 9.0), 0.35, 14.0);
        let u_mean = 185.0 * params.drive_pressure * params.flow_q_scale * pulse * area_ratio;
        let u_x = min(2.0 * u_mean * max(0.08, 1.0 - dy_rel * dy_rel), 2400.0);

        p.pos.x = ((p.pos.x + u_x * params.dt) % params.world_w + params.world_w) % params.world_w;
        p.pos.y = clamp(p.pos.y + br.y * params.dt, y_top + 0.8, y_bot - 0.8);
        p.vel = vec2<f32>(u_x, br.y);
    }

    p.phase += params.dt * 1.2;
    plasma[pid] = p;
}
