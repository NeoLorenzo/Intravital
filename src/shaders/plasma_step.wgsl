// Subtle Natural Plasma Chylomicrons (finite 760 um vessel, 3D continuity + elastic wall-tone stretch,
// clean stasis & seal barrier on 100% total occlusion!)

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> plasma: array<Plasma3D>;
@group(0) @binding(2) var<storage, read> plaque_bins: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> tone_bins: array<vec2<f32>>;

fn sample_plaque(x_um: f32) -> vec2<f32> {
    let u = clamp(x_um / VESSEL_LEN_UM, 0.0, 0.999999) * f32(PLAQUE_BINS) - 0.5;
    let i0 = u32(clamp(i32(floor(u)), 0, i32(PLAQUE_BINS) - 1));
    let i1 = min(i0 + 1u, PLAQUE_BINS - 1u);
    let t = clamp(u - floor(u), 0.0, 1.0);
    return mix(plaque_bins[i0], plaque_bins[i1], t);
}

fn sample_tone(x_um: f32) -> vec2<f32> {
    let u = clamp(x_um / VESSEL_LEN_UM, 0.0, 0.999999) * f32(PLAQUE_BINS) - 0.5;
    let i0 = u32(clamp(i32(floor(u)), 0, i32(PLAQUE_BINS) - 1));
    let i1 = min(i0 + 1u, PLAQUE_BINS - 1u);
    let t = clamp(u - floor(u), 0.0, 1.0);
    return mix(tone_bins[i0], tone_bins[i1], t);
}

// Returns vec4(y_c, r_y_geom, r_z, base_r) with exact kissing seam at 100% occlusion (no wrap!)
fn eval_lumen(x_um: f32, pulse: f32) -> vec4<f32> {
    let tone = sample_tone(x_um).x;
    let base_r = VESSEL_BASE_R_UM * tone * (1.0 + (pulse - 0.96) * 0.02);
    let pl = sample_plaque(x_um);
    let sum_p = pl.x + pl.y;
    let max_sum = 2.0 * base_r;
    var y_top = (VESSEL_CENTER_Y_UM - base_r) + pl.x;
    var y_bot = (VESSEL_CENTER_Y_UM + base_r) - pl.y;
    if (sum_p >= max_sum && sum_p > 1e-4) {
        let meet = (VESSEL_CENTER_Y_UM - base_r) + max_sum * (pl.x / sum_p);
        y_top = meet;
        y_bot = meet;
    }
    return vec4<f32>(0.5 * (y_top + y_bot), max(0.0, 0.5 * (y_bot - y_top)), max(4.5, base_r), base_r);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= params.plasma_count) { return; }

    var p = plasma[pid];
    let t_s = params.time * 1.4 + p.phase;
    let br = vec2<f32>(sin(t_s * 1.3 + f32(pid) * 0.43), cos(t_s * 1.1 + f32(pid) * 0.79)) * (6.0 * params.brownian_temp);

    if (params.sim_mode == 0u) {
        let vel = p.vel * exp(-10.0 * params.dt) + br * params.dt;
        p.pos.x = clamp(p.pos.x + vel.x * params.dt, 2.0, params.world_w - 2.0);
        p.pos.y = clamp(p.pos.y + vel.y * params.dt, 2.0, params.world_h - 2.0);
        p.vel = vel;
    } else {
        let pulse = vessel_pulse_wave(params.heart_phase);
        let z_c = params.world_depth * 0.5;

        // One-shot elastic wall-tone radial stretch (keeps chylomicrons filling dilated lumen!)
        let tv = sample_tone(p.pos.x);
        if (abs(tv.x - tv.y) > 1e-4) {
            let ratio = clamp(tv.x / max(tv.y, 0.25), 0.60, 1.65);
            let yc0 = eval_lumen(p.pos.x, pulse).x;
            p.pos.y = yc0 + (p.pos.y - yc0) * ratio;
            p.pos.z = z_c + (p.pos.z - z_c) * ratio;
        }

        let lm0 = eval_lumen(p.pos.x, pulse);
        let y_c = lm0.x;
        let r_y = lm0.y;
        let r_z = lm0.z;
        let lm_p = eval_lumen(p.pos.x + 3.0, pulse);
        let lm_m = eval_lumen(p.pos.x - 3.0, pulse);
        let dyc_dx = (lm_p.x - lm_m.x) / 6.0;
        let dry_dx = (lm_p.y - lm_m.y) / 6.0;
        let drz_dx = (lm_p.z - lm_m.z) / 6.0;

        let dy_rel = clamp((p.pos.y - y_c) / max(r_y, 0.5), -0.98, 0.98);
        let dz_rel = clamp((p.pos.z - z_c) / max(r_z, 0.5), -0.98, 0.98);
        let r_n = sqrt(clamp(dy_rel * dy_rel + dz_rel * dz_rel, 0.0, 1.0));
        var u_x = 0.0;
        var u_y = 0.0;
        var u_z = 0.0;

        if (params.flow_q_scale > 0.0001 && r_y > 0.25) {
            let k_plug = 2.85;
            let area_ratio = clamp((VESSEL_BASE_R_UM * VESSEL_BASE_R_UM) / max(r_y * r_z, 4.0), 0.35, 16.0);
            let u_mean = VESSEL_BASE_U_MEAN_UM_S * params.drive_pressure * params.flow_q_scale * pulse * area_ratio;
            u_x = min(((k_plug + 2.0) / k_plug) * u_mean * max(0.0, 1.0 - pow(r_n, k_plug)), 45000.0);
            u_y = u_x * (dyc_dx + dy_rel * dry_dx);
            u_z = u_x * (dz_rel * drz_dx);
        }

        var next_x = p.pos.x + u_x * params.dt;
        // Finite seal barrier on occlusion
        if (params.seal_x_start >= 0.0) {
            if (p.pos.x < params.seal_peak_x) {
                next_x = min(next_x, params.seal_x_start - 0.5);
            } else {
                next_x = max(next_x, params.seal_x_end + 0.5);
            }
            next_x = clamp(next_x, 0.0, params.world_w);
        } else if (next_x > params.world_w + 1.5) {
            // Smooth finite inlet respawn across CURRENT local inlet lumen!
            let lm_in = eval_lumen(0.0, pulse);
            let ang = rand01(pid * 1664525u + params.tick * 1013904223u + 19u) * TAU;
            let rf = sqrt(rand01(pid * 22695477u + params.tick * 747796405u + 7u)) * 0.94;
            next_x = -1.2;
            p.pos.y = lm_in.x + cos(ang) * rf * max(lm_in.y - 0.4, 0.2);
            p.pos.z = z_c + sin(ang) * rf * max(lm_in.z - 0.4, 0.5);
        } else {
            next_x = max(next_x, -1.5);
        }

        p.pos.x = next_x;
        let lm_new = eval_lumen(p.pos.x, pulse);
        if (lm_new.y > 0.5) {
            p.pos.y = clamp(p.pos.y + (u_y + br.y) * params.dt, lm_new.x - lm_new.y + 0.3, lm_new.x + lm_new.y - 0.3);
        } else {
            p.pos.y = lm_new.x;
        }
        p.pos.z = clamp(p.pos.z + u_z * params.dt, z_c - lm_new.z + 0.5, z_c + lm_new.z - 0.5);
        p.vel = vec2<f32>(u_x, u_y + br.y);
    }

    p.phase += params.dt * 1.2;
    plasma[pid] = p;
}
