// Phase 3 Developmental Simulation Step:
// - 5 Strictly Specialized Discrete Cell Types (Photocyte, Flagellocyte, Myocyte, Decomposer, Stem)
// - Peristaltic Myocyte muscle contractions bending & pulsing tissue bonds
// - 2D Micro-Fluid coupling (drag relative to water current + Newton's 3rd law flagellum wake jets!)
// - Strict Closed-Dish Conservation of Matter (Minerals <-> Biomass <-> Organics)

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> cells_in: array<CellState>;
@group(0) @binding(2) var<storage, read_write> cells_out: array<CellState>;
@group(0) @binding(3) var<storage, read> genomes: array<Genome>;
@group(0) @binding(4) var<storage, read> bonds_in: array<BondList>;
@group(0) @binding(5) var<storage, read_write> bonds_out: array<BondList>;
@group(0) @binding(6) var<storage, read> fields_in: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> field_delta: array<atomic<i32>>;
@group(0) @binding(8) var<storage, read> fluid_in: array<vec2<f32>>;
@group(0) @binding(9) var<storage, read_write> fluid_delta: array<atomic<i32>>;
@group(0) @binding(10) var<storage, read> grid_offsets: array<u32>;
@group(0) @binding(11) var<storage, read> grid_counts: array<u32>;
@group(0) @binding(12) var<storage, read> sorted_indices: array<u32>;

fn sample_field_clamped(pos: vec2<f32>) -> vec4<f32> {
    let clamped = clamp_inside_dish(pos, params.world_size, params.dish_radius - 5.0);
    let fres = f32(params.field_res);
    let u = clamp((clamped.x / params.world_size) * fres - 0.5, 0.0, fres - 1.001);
    let v = clamp((clamped.y / params.world_size) * fres - 0.5, 0.0, fres - 1.001);
    let x0 = u32(floor(u));
    let y0 = u32(floor(v));
    let fx = u - f32(x0);
    let fy = v - f32(y0);
    let x1 = min(x0 + 1u, params.field_res - 1u);
    let y1 = min(y0 + 1u, params.field_res - 1u);
    let res = params.field_res;

    let f00 = fields_in[y0 * res + x0];
    let f10 = fields_in[y0 * res + x1];
    let f01 = fields_in[y1 * res + x0];
    let f11 = fields_in[y1 * res + x1];
    return mix(mix(f00, f10, fx), mix(f01, f11, fx), fy);
}

fn sample_fluid(pos: vec2<f32>) -> vec2<f32> {
    let clamped = clamp_inside_dish(pos, params.world_size, params.dish_radius - 6.0);
    let fres = f32(params.fluid_res);
    let u = clamp((clamped.x / params.world_size) * fres - 0.5, 0.0, fres - 1.001);
    let v = clamp((clamped.y / params.world_size) * fres - 0.5, 0.0, fres - 1.001);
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

fn inject_fluid_jet(pos: vec2<f32>, impulse: vec2<f32>) {
    let safe_p = clamp_inside_dish(pos, params.world_size, params.dish_radius - 8.0);
    let res = params.fluid_res;
    let fx = u32(clamp(floor((safe_p.x / params.world_size) * f32(res)), 0.0, f32(res - 1u)));
    let fy = u32(clamp(floor((safe_p.y / params.world_size) * f32(res)), 0.0, f32(res - 1u)));
    let pix = fy * res + fx;
    let ix = i32(round(clamp(impulse.x, -12.0, 12.0) * FLUID_FP_SCALE));
    let iy = i32(round(clamp(impulse.y, -12.0, 12.0) * FLUID_FP_SCALE));
    if (ix != 0) { atomicAdd(&fluid_delta[pix * 2u + 0u], ix); }
    if (iy != 0) { atomicAdd(&fluid_delta[pix * 2u + 1u], iy); }
}

fn field_pixel_index_safe(pos: vec2<f32>) -> u32 {
    let safe_pos = clamp_inside_dish(pos, params.world_size, params.dish_radius - 6.0);
    let res = params.field_res;
    let fx = u32(clamp(floor((safe_pos.x / params.world_size) * f32(res)), 0.0, f32(res - 1u)));
    let fy = u32(clamp(floor((safe_pos.y / params.world_size) * f32(res)), 0.0, f32(res - 1u)));
    return fy * res + fx;
}

fn add_field_delta(pix: u32, channel: u32, amount: f32) {
    let fp = i32(round(amount * FP_SCALE));
    if (fp != 0) {
        atomicAdd(&field_delta[pix * 4u + channel], fp);
    }
}

fn bond_list_contains(bl: BondList, peer_id: u32) -> bool {
    for (var k: u32 = 0u; k < bl.count; k = k + 1u) {
        if (bl.peers[k] == peer_id) { return true; }
    }
    return false;
}

@compute @workgroup_size(256)
fn sim_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.max_cells) { return; }

    var c = cells_in[idx];
    if (c.alive != 1u) {
        c.alive = 0u;
        cells_out[idx] = c;
        var empty_b: BondList;
        empty_b.count = 0u;
        for (var k: u32 = 0u; k < MAX_BONDS; k = k + 1u) {
            empty_b.peers[k] = INVALID_CELL;
        }
        bonds_out[idx] = empty_b;
        return;
    }

    let g = genomes[idx];
    let ws = params.world_size;
    let dt = params.dt;
    let dish_c = dish_center_vec(ws);
    let dish_r = params.dish_radius;

    let dmode = unpack_dev_mode(c.state_flags);
    let mode = g.modes[dmode];
    let ctype = unpack_cell_type(c.state_flags);
    let cap_i = cell_capacity_for_mode(mode);
    let fill_i = c.energy / max(cap_i, 0.5);

    // Myocyte peristaltic contraction oscillator (-1 .. +1)
    let osc_freq = 2.4 + clamp(mode.spec1.w, 0.2, 2.0) * 2.8;
    let myo_phase = params.time * osc_freq + c.morph.x * 6.2831853 + f32(c.organism_id & 255u) * 0.025;
    let contraction = select(0.0, sin(myo_phase), ctype == TYPE_MYOCYTE);
    c.morph.y = contraction;

    // 1. Validate tissue bonds, spring-damper + Myocyte peristaltic bending + Vascular ATP sharing
    let old_b = bonds_in[idx];
    var new_b: BondList;
    new_b.count = 0u;
    for (var k: u32 = 0u; k < MAX_BONDS; k = k + 1u) {
        new_b.peers[k] = INVALID_CELL;
    }

    var bond_force = vec2<f32>(0.0, 0.0);
    var align_vec = vec2<f32>(0.0, 0.0);
    var vascular_delta: f32 = 0.0;
    var vascular_resp: f32 = 0.0;
    var net_flow_vis: f32 = 0.0;
    var myo_impulse = vec2<f32>(0.0, 0.0);

    let k_spring = (34.0 + 42.0 * clamp(mode.spec1.w, 0.2, 1.5)) * params.bond_stiffness_scale;

    for (var k: u32 = 0u; k < old_b.count; k = k + 1u) {
        let j = old_b.peers[k];
        if (j == INVALID_CELL || j >= params.max_cells || j == idx) { continue; }
        let cj = cells_in[j];
        if (cj.alive != 1u || cj.organism_id != c.organism_id) { continue; }

        let delta = cj.pos - c.pos;
        let dist = length(delta);
        let sum_r = c.radius + cj.radius;
        if (dist > sum_r * 2.55) { continue; }
        if (!bond_list_contains(bonds_in[j], idx)) { continue; }

        new_b.peers[new_b.count] = j;
        new_b.count = new_b.count + 1u;

        let dir = delta / max(dist, 0.0001);
        let perp = vec2<f32>(-dir.y, dir.x);

        // Myocytes rhythmically contract bond rest-length AND apply lateral undulation bending!
        let j_ctype = unpack_cell_type(cj.state_flags);
        let pair_contract = 0.5 * (contraction + cj.morph.y);
        let has_myo = (ctype == TYPE_MYOCYTE) || (j_ctype == TYPE_MYOCYTE);
        let rest_scale = select(0.92, 0.92 * (1.0 - 0.22 * pair_contract), has_myo);
        let rest_dist = sum_r * rest_scale;

        let stretch = dist - rest_dist;
        let rel_vel = cj.vel - c.vel;
        bond_force += dir * (stretch * k_spring + dot(rel_vel, dir) * 5.2);

        if (has_myo) {
            // Lateral peristaltic whip force creates realistic swimming undulation in chained worms!
            let bend_sign = select(-1.0, 1.0, c.morph.x >= cj.morph.x);
            let whip = perp * (pair_contract * bend_sign * 26.0);
            bond_force += whip;
            myo_impulse -= whip * 0.015;
        }

        align_vec += vec2<f32>(cos(cj.angle), sin(cj.angle));

        // Exact symmetric gap-junction vascular ATP sharing (Photocytes/Decomposers feed Flagellocytes & Myocytes!)
        let gj = genomes[j];
        let jmode = gj.modes[unpack_dev_mode(cj.state_flags)];
        let cap_j = cell_capacity_for_mode(jmode);
        let fill_j = cj.energy / max(cap_j, 0.5);

        let share_gene = clamp(g.tissue_w.z, 0.25, 1.0);
        // Stronger vascular flow when feeding hungry swimmers/muscles!
        let need_boost = select(1.0, 1.55, (ctype == TYPE_FLAGELLOCYTE || ctype == TYPE_MYOCYTE || j_ctype == TYPE_FLAGELLOCYTE || j_ctype == TYPE_MYOCYTE));
        let raw_flow = (fill_j - fill_i) * 0.135 * share_gene * need_boost * min(cap_i, cap_j);
        let max_transfer = min(c.energy, cj.energy) * 0.16;
        let flow = clamp(raw_flow, -max_transfer, max_transfer);

        if (flow > 0.0) {
            vascular_delta += flow * 0.985;
            vascular_resp += flow * 0.015;
        } else {
            vascular_delta += flow;
        }
        net_flow_vis += flow;
    }

    let bcount = new_b.count;
    bonds_out[idx] = new_b;
    c.morph.z = mix(c.morph.z, clamp(net_flow_vis * 18.0, -1.0, 1.0), 0.25);

    // 2. Sense local chemical gradients inside circular dish
    let fwd = vec2<f32>(cos(c.angle), sin(c.angle));
    let right = vec2<f32>(-fwd.y, fwd.x);
    let sense_dist = max(c.radius * 2.2, 9.0);
    let f_here = sample_field_clamped(c.pos);
    let f_fwd = sample_field_clamped(c.pos + fwd * sense_dist);
    let f_left = sample_field_clamped(c.pos - right * sense_dist);
    let f_right = sample_field_clamped(c.pos + right * sense_dist);

    let grad_fwd = f_fwd - f_here;
    let grad_side = f_right - f_left;

    // 3. Non-wrapping Euclidean spatial hash collisions
    let gdim = i32(params.grid_dim);
    let gscale = f32(params.grid_dim) / ws;
    let cx = i32(clamp(floor(c.pos.x * gscale), 0.0, f32(gdim - 1)));
    let cy = i32(clamp(floor(c.pos.y * gscale), 0.0, f32(gdim - 1)));

    var repulse = vec2<f32>(0.0, 0.0);
    var crowd: f32 = 0.0;
    let sense_range = max(c.radius * 3.0, 26.0);
    let sense_range_sq = sense_range * sense_range;

    let min_x = max(cx - 1, 0);
    let max_x = min(cx + 1, gdim - 1);
    let min_y = max(cy - 1, 0);
    let max_y = min(cy + 1, gdim - 1);

    for (var ny: i32 = min_y; ny <= max_y; ny = ny + 1) {
        for (var nx: i32 = min_x; nx <= max_x; nx = nx + 1) {
            let bucket = u32(ny * gdim + nx);
            let start = grid_offsets[bucket];
            let count = min(grid_counts[bucket], 48u);

            for (var k: u32 = 0u; k < count; k = k + 1u) {
                let j = sorted_indices[start + k];
                if (j == idx) { continue; }
                let cj = cells_in[j];
                if (cj.alive != 1u) { continue; }

                let delta = cj.pos - c.pos;
                let dist_sq = dot(delta, delta);
                if (dist_sq >= sense_range_sq) { continue; }

                let dist = sqrt(max(dist_sq, 0.0001));
                let prox = 1.0 - dist / sense_range;
                let is_same_org = cj.organism_id == c.organism_id;
                crowd += prox * prox * select(1.0, 0.35, is_same_org);

                let min_dist = (c.radius + cj.radius) * select(1.02, 0.90, is_same_org);
                if (dist < min_dist) {
                    let overlap = min_dist - dist;
                    let dir = delta / dist;
                    repulse -= dir * overlap * 52.0;
                }
            }
        }
    }

    // 4. Cell-type-specific motility (Run-and-tumble Flagellocytes, creeping Decomposers, immobile Photocytes!)
    var align_side: f32 = 0.0;
    if (bcount > 0u) {
        let alen = length(align_vec);
        if (alen > 0.001) {
            align_side = dot(align_vec / alen, right);
        }
    }

    let from_c = c.pos - dish_c;
    let dist_c = length(from_c);
    var wall_steer: f32 = 0.0;
    var wall_force = vec2<f32>(0.0, 0.0);
    let meniscus_zone = dish_r - 24.0;
    if (dist_c > meniscus_zone && dist_c > 0.001) {
        let inward = -from_c / dist_c;
        let pen = (dist_c - meniscus_zone) / 24.0;
        wall_steer = dot(inward, right) * pen * 2.8;
        wall_force = inward * (pen * pen * 36.0);
    }

    let steer_signal =
        g.steer_w.x * clamp(grad_side.x * 7.0, -2.2, 2.2) +
        g.steer_w.y * clamp(grad_side.z * 7.0, -2.2, 2.2) +
        g.steer_w.z * clamp(grad_side.y * 6.0, -2.0, 2.0) +
        (0.45 + g.steer_w.w) * align_side * 2.2 +
        wall_steer;

    var rng = pcg_hash(idx ^ (params.tick * 1664525u + 1013904223u));
    // Bacterial run-and-tumble burst for Flagellocytes when moving down a gradient!
    let going_down = (grad_fwd.x * g.steer_w.x + grad_fwd.z * g.steer_w.y) < -0.004;
    let tumble = select(0.0, rand_normal(&rng) * 2.8, ctype == TYPE_FLAGELLOCYTE && going_down && rand01(&rng) < 0.08);
    let brownian = rand_normal(&rng) * (0.22 / (1.0 + f32(bcount) * 0.7 + c.radius * 0.2));

    let turn_rate = clamp(tanh(steer_signal) * 4.4 + tumble + brownian, -6.5, 6.5);
    c.angle = c.angle + turn_rate * dt;

    let new_fwd = vec2<f32>(cos(c.angle), sin(c.angle));
    var thrust_mag: f32 = 0.0;
    if (ctype == TYPE_FLAGELLOCYTE) {
        // Exposed Flagellocytes beat vigorously in realistic rhythmic bursts!
        let exposed = select(0.25, 1.0, bcount <= 2u);
        let beat = 0.72 + 0.28 * sin(params.time * 14.0 + f32(idx & 255u) * 0.1);
        thrust_mag = 148.0 * exposed * beat;
    } else if (ctype == TYPE_DECOMPOSER) {
        // Slow amoeboid crawling toward organic detritus
        thrust_mag = 32.0 * select(0.4, 1.0, bcount <= 2u);
    } else if (ctype == TYPE_STEM && bcount == 0u) {
        // Freshly budded free spores have brief gentle dispersal cilia until they settle & divide
        thrust_mag = 44.0 * clamp(1.0 - c.age * 0.06, 0.15, 1.0);
    }
    // Note: PHOTOCYTE and MYOCYTE have thrust_mag = 0.0 (strict specialization!)

    let swim_force = new_fwd * thrust_mag;

    // Newton's 3rd law: swimming flagella & flexing muscles inject real wake vortices into the 2D micro-fluid!
    if (thrust_mag > 12.0) {
        inject_fluid_jet(c.pos - new_fwd * c.radius, -swim_force * 0.011);
    }
    if (length(myo_impulse) > 0.01) {
        inject_fluid_jet(c.pos, myo_impulse);
    }

    // Couple cell velocity to the live 2D micro-fluid velocity field!
    let u_fluid = sample_fluid(c.pos);
    let mass = 0.55 + 0.45 * (c.radius / 3.5) * (c.radius / 3.5);
    let acc = (swim_force + repulse + bond_force + wall_force) / mass;
    let drag_eff = params.fluid_drag * (1.0 - 0.07 * min(f32(bcount), 4.0));
    let drag_factor = exp(-drag_eff * dt);
    let rel_vel = (c.vel - u_fluid) + acc * dt;
    c.vel = u_fluid + rel_vel * drag_factor;

    let speed = length(c.vel);
    if (speed > 58.0) {
        c.vel = c.vel * (58.0 / speed);
    }
    c.pos = c.pos + c.vel * dt;

    // Reflective circular glass Petri dish wall
    let rel = c.pos - dish_c;
    let r_dist = length(rel);
    let max_pos_r = dish_r - c.radius - 2.0;
    if (r_dist > max_pos_r && r_dist > 0.0001) {
        let n_out = rel / r_dist;
        c.pos = dish_c + n_out * max_pos_r;
        let v_out = dot(c.vel, n_out);
        if (v_out > 0.0) {
            c.vel -= n_out * (v_out * 1.35);
        }
    }

    // 5. STRICT SPECIALIZATION METABOLISM & EXACT CLOSED CONSERVATION OF MATTER
    let pix = field_pixel_index_safe(c.pos);
    let f_pix = fields_in[pix];
    let surface_scale = pow(c.radius / 3.5, 1.35);
    let shade = 1.0 / (1.0 + 0.30 * crowd);

    var photo_gain: f32 = 0.0;
    var org_eaten: f32 = 0.0;
    var chemo_gain: f32 = 0.0;
    var chemo_mineralized: f32 = 0.0;

    if (ctype == TYPE_PHOTOCYTE) {
        let want = f_pix.x * params.light_intensity * 0.032 * surface_scale * shade;
        photo_gain = min(want, max(f_pix.y, 0.0) * 0.055);
    } else if (ctype == TYPE_DECOMPOSER) {
        let want = 0.044 * surface_scale;
        org_eaten = min(want, max(f_pix.z, 0.0) * 0.06);
        chemo_gain = org_eaten * 0.76;
        chemo_mineralized = org_eaten * 0.24;
    } else if (ctype == TYPE_STEM) {
        // Stem cells have modest bootstrap uptake so freshly budded spores can germinate into an organism!
        let want_p = f_pix.x * params.light_intensity * 0.014 * surface_scale * shade;
        photo_gain = min(want_p, max(f_pix.y, 0.0) * 0.04);
        let want_o = 0.016 * surface_scale;
        org_eaten = min(want_o, max(f_pix.z, 0.0) * 0.04);
        chemo_gain = org_eaten * 0.76;
        chemo_mineralized = org_eaten * 0.24;
    }
    // Note: FLAGELLOCYTE and MYOCYTE harvest 0.0 directly — they strictly depend on vascular bonds!

    // Kleiber-law respiration + tissue stabilization discount + specialized upkeep
    let kleiber_cost = pow(c.radius / 3.5, 1.45);
    let tissue_discount = 1.0 - 0.07 * min(f32(bcount), 5.0);
    let max_lifespan = 210.0 + 35.0 * min(f32(bcount), 5.0) + 16.0 * (c.radius - 3.0);
    let age_factor = 1.0 + max(c.age - max_lifespan * 0.65, 0.0) * 0.014;

    var type_cost = params.basal_cost;
    if (ctype == TYPE_FLAGELLOCYTE) {
        type_cost = params.basal_cost * 1.15 + 0.0014 * (thrust_mag / 148.0);
    } else if (ctype == TYPE_MYOCYTE) {
        type_cost = params.basal_cost * 1.10 + 0.0010 * abs(contraction);
    }
    let upkeep = type_cost * kleiber_cost * tissue_discount * age_factor;

    let e_after_in = max(c.energy + photo_gain + chemo_gain + vascular_delta, 0.0);
    let burn = min(upkeep, e_after_in);
    c.energy = e_after_in - burn;
    c.age = c.age + dt;

    let delta_minerals = burn + chemo_mineralized + vascular_resp - photo_gain;
    var delta_organics = -org_eaten;

    // Physical radius tracks conserved biomass cleanly up to mode's target_radius
    let r_max = clamp(mode.spec1.y, 2.5, 8.8);
    let r_min = max(r_max * 0.48, 1.9);
    let energy_frac = clamp(c.energy / max(cap_i, 0.5), 0.0, 1.15);
    let target_r = mix(r_min, r_max, sqrt(clamp(energy_frac, 0.0, 1.0)));
    c.radius = mix(c.radius, target_r, 0.09);

    let activity = clamp((photo_gain + chemo_gain) * 55.0 + abs(vascular_delta) * 18.0 + abs(contraction) * 0.35, 0.18, 1.0);
    c.color_tint = type_to_pigment(ctype, mix(c.color_tint.a, activity, 0.2));

    var flags: u32 = select(0u, FLAG_ACTIVE, photo_gain + chemo_gain > 0.002);

    let min_viable_mass = 0.24 * (0.65 + 0.35 * (c.radius / 3.5));
    if (c.energy <= min_viable_mass || c.age > max_lifespan) {
        delta_organics += c.energy;
        c.energy = 0.0;
        c.alive = 2u;
        c.state_flags = 0u;
    } else {
        let max_b = cell_max_bonds(g);
        let can_grow_tissue = bcount < max_b && mode.spec0.w > 0.15;
        let can_bud_spore = (ctype == TYPE_STEM || bcount >= max_b || mode.spec0.w <= 0.15);

        if (c.age > 2.8) {
            if (can_grow_tissue && c.energy >= cap_i * 0.90) {
                flags |= FLAG_WANT_DIVIDE;
            } else if (can_bud_spore && c.energy >= cap_i * 1.08) {
                flags |= FLAG_WANT_DIVIDE | FLAG_SPORE_BUD;
            }
        }
        c.state_flags = pack_state_flags(flags, ctype, bcount, dmode);
    }

    add_field_delta(pix, 1u, delta_minerals);
    add_field_delta(pix, 2u, delta_organics);

    cells_out[idx] = c;
}
