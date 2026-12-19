// Subtle Natural Plasma Chylomicrons (optical depth only — exact continuity streamlines in Mode 1!)

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> plasma: array<Plasma3D>;
@group(0) @binding(2) var<storage, read> plaque_bins: array<vec2<f32>>;

fn sample_plaque(x_um: f32) -> vec2<f32> {
    let u = fract(x_um / VESSEL_LEN_UM) * f32(PLAQUE_BINS);
    let i0 = u32(floor(u)) % PLAQUE_BINS;
    let i1 = (i0 + 1u) % PLAQUE_BINS;
    return mix(plaque_bins[i0], plaque_bins[i1], fract(u));
}

fn eval_lumen_yr(x_um: f32, base_r: f32) -> vec2<f32> {
    let pl = sample_plaque(x_um);
    let max_pl = max(0.0, base_r - 2.6);
    let y_top = (VESSEL_CENTER_Y_UM - base_r) + min(pl.x, max_pl);
    let y_bot = (VESSEL_CENTER_Y_UM + base_r) - min(pl.y, max_pl);
    return vec2<f32>(0.5 * (y_top + y_bot), max(2.2, 0.5 * (y_bot - y_top)));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= params.plasma_count) { return; }

    var p = plasma[pid];
    let t_s = params.time * 1.4 + p.phase;
    let br = vec2<f32>(sin(t_s * 1.3 + f32(pid) * 0.43), cos(t_s * 1.1 + f32(pid) * 0.79)) * (4.5 * params.brownian_temp);

    if (params.sim_mode == 0u) {
        let vel = p.vel * exp(-10.0 * params.dt) + br * params.dt;
        p.pos.x = clamp(p.pos.x + vel.x * params.dt, 2.0, params.world_w - 2.0);
        p.pos.y = clamp(p.pos.y + vel.y * params.dt, 2.0, params.world_h - 2.0);
        p.vel = vel;
    } else {
        let pulse = vessel_pulse_wave(params.heart_phase);
        let base_r = VESSEL_BASE_R_UM * params.vessel_tone * (1.0 + (pulse - 0.96) * 0.02);
        let r_z = max(4.5, base_r);
        let yr0 = eval_lumen_yr(p.pos.x, base_r);
        let y_c = yr0.x;
        let r_y = yr0.y;
        let yr_p = eval_lumen_yr(p.pos.x + 3.0, base_r);
        let yr_m = eval_lumen_yr(p.pos.x - 3.0, base_r);
        let dyc_dx = (yr_p.x - yr_m.x) / 6.0;
        let dry_dx = (yr_p.y - yr_m.y) / 6.0;

        let dy_rel = clamp((p.pos.y - y_c) / r_y, -0.98, 0.98);
        let dz_rel = clamp((p.pos.z - params.world_depth * 0.5) / r_z, -0.98, 0.98);
        let r_n = sqrt(clamp(dy_rel * dy_rel + dz_rel * dz_rel, 0.0, 1.0));
        let k_plug = 2.85;
        let area_ratio = clamp((VESSEL_BASE_R_UM * VESSEL_BASE_R_UM) / max(r_y * r_z, 9.0), 0.35, 14.0);
        let u_mean = VESSEL_BASE_U_MEAN_UM_S * params.drive_pressure * params.flow_q_scale * pulse * area_ratio;
        let u_x = min(((k_plug + 2.0) / k_plug) * u_mean * max(0.0, 1.0 - pow(r_n, k_plug)), 45000.0);
        // Divergence-free streamline funneling around plaques (fixes Bug #14!)
        let u_y = u_x * (dyc_dx + dy_rel * dry_dx);

        p.pos.x = ((p.pos.x + u_x * params.dt) % params.world_w + params.world_w) % params.world_w;
        let yr_new = eval_lumen_yr(p.pos.x, base_r);
        p.pos.y = clamp(p.pos.y + (u_y + br.y) * params.dt, yr_new.x - yr_new.y + 0.5, yr_new.x + yr_new.y - 0.5);
        p.vel = vec2<f32>(u_x, u_y + br.y);
    }

    p.phase += params.dt * 1.2;
    plasma[pid] = p;
}
