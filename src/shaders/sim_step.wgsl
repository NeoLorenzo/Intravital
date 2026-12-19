// Phase 3 (Pass 2 Realism Refinement) Developmental Simulation Step:
// - Fixed multi-bond vascular donor degree division (exact zero-overcommit conservation!)
// - Real angular bending stiffness on 2+ bond chains (structured filaments/worms, not crumpled blobs!)
// - Fixed bonded Flagellocyte steering (steers freely toward gradients without locking onto parent!)
// - Fixed Myocyte low-Re propulsion: traveling undulatory wave + anisotropic slender-body Stokes drag!
// - Universal Stokes-Einstein Brownian tremor for all free cells!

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
    return mix(
        mix(fields_in[y0 * res + x0], fields_in[y0 * res + x1], fx),
        mix(fields_in[y1 * res + x0], fields_in[y1 * res + x1], fx),
        fy
    );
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

    // Gradual 45-tick ghost-membrane lysis
    if (c.alive == 3u) {
        var empty_b: BondList;
        empty_b.count = 0u;
        for (var k: u32 = 0u; k < MAX_BONDS; k = k + 1u) { empty_b.peers[k] = INVALID_CELL; }
        bonds_out[idx] = empty_b;

        let u_fl = sample_fluid(c.pos);
        c.vel = mix(c.vel, u_fl, 0.25);
        c.pos = clamp_inside_dish(c.pos + c.vel * params.dt, params.world_size, params.dish_radius - c.radius - 2.0);
        c.radius = c.radius * 1.004;
        c.morph.z = min(c.morph.z + 0.022, 1.0);

        let pix = field_pixel_index_safe(c.pos);
        let release = select(c.energy * 0.09, c.energy, c.morph.z >= 0.99 || c.energy < 0.01);
        c.energy = max(c.energy - release, 0.0);
        add_field_delta(pix, 2u, release);

        if (c.morph.z >= 0.99 || c.energy <= 0.0001) {
            c.alive = 2u;
            c.energy = 0.0;
        }
        cells_out[idx] = c;
        return;
    }

    if (c.alive != 1u) {
        c.alive = 0u;
        cells_out[idx] = c;
        var empty_b: BondList;
        empty_b.count = 0u;
        for (var k: u32 = 0u; k < MAX_BONDS; k = k + 1u) { empty_b.peers[k] = INVALID_CELL; }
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

    // Traveling undulatory wave along body axis `c.morph.x` (breaks Scallop Theorem symmetry!)
    let osc_freq = 2.8 + clamp(mode.spec1.w, 0.2, 2.0) * 3.0;
    let myo_phase = params.time * osc_freq - c.morph.x * 6.2831853 + f32(c.organism_id & 255u) * 0.025;
    let contraction = select(0.0, sin(myo_phase), ctype == TYPE_MYOCYTE);
    c.morph.y = contraction;

    // 1. Validate tissue bonds, spring-damper, angular bending stiffness & degree-safe vascular ATP sharing!
    let old_b = bonds_in[idx];
    let my_deg_f = max(f32(old_b.count), 1.0);
    var new_b: BondList;
    new_b.count = 0u;
    for (var k: u32 = 0u; k < MAX_BONDS; k = k + 1u) { new_b.peers[k] = INVALID_CELL; }

    var bond_force = vec2<f32>(0.0, 0.0);
    var align_vec = vec2<f32>(0.0, 0.0);
    var bond_axis_sum = vec2<f32>(0.0, 0.0);
    var first_bond_dir = vec2<f32>(0.0, 0.0);
    var second_bond_dir = vec2<f32>(0.0, 0.0);
    var valid_dirs: u32 = 0u;
    var vascular_delta: f32 = 0.0;
    var vascular_resp: f32 = 0.0;
    var myo_impulse = vec2<f32>(0.0, 0.0);

    let k_spring = (42.0 + 48.0 * clamp(mode.spec1.w, 0.2, 1.5)) * params.bond_stiffness_scale;

    for (var k: u32 = 0u; k < old_b.count; k = k + 1u) {
        let j = old_b.peers[k];
        if (j == INVALID_CELL || j >= params.max_cells || j == idx) { continue; }
        let cj = cells_in[j];
        if (cj.alive != 1u || cj.organism_id != c.organism_id) { continue; }

        let delta = cj.pos - c.pos;
        let dist = length(delta);
        let sum_r = c.radius + cj.radius;
        if (dist > sum_r * 3.1) { continue; }
        let jb = bonds_in[j];
        if (!bond_list_contains(jb, idx)) { continue; }

        new_b.peers[new_b.count] = j;
        new_b.count = new_b.count + 1u;

        let dir = delta / max(dist, 0.0001);
        let perp = vec2<f32>(-dir.y, dir.x);
        bond_axis_sum += dir;
        if (valid_dirs == 0u) { first_bond_dir = dir; }
        else if (valid_dirs == 1u) { second_bond_dir = dir; }
        valid_dirs += 1u;

        let j_ctype = unpack_cell_type(cj.state_flags);
        let pair_contract = 0.5 * (contraction + cj.morph.y);
        let has_myo = (ctype == TYPE_MYOCYTE) || (j_ctype == TYPE_MYOCYTE);
        let rest_scale = select(0.94, 0.94 * (1.0 - 0.18 * pair_contract), has_myo);
        let rest_dist = sum_r * rest_scale;

        let stretch = dist - rest_dist;
        let rel_vel = cj.vel - c.vel;
        bond_force += dir * (stretch * k_spring + dot(rel_vel, dir) * 6.2);

        if (has_myo) {
            // Exact Newton's 3rd Law equal-and-opposite traveling-wave lateral bending!
            let whip = perp * (pair_contract * 28.0);
            bond_force += whip;
            myo_impulse -= whip * 0.018;
        }

        align_vec += vec2<f32>(cos(cj.angle), sin(cj.angle));

        // DEGREE-SAFE Vascular Gap-Junction ATP Sharing (zero multi-bond over-commitment!)
        let gj = genomes[j];
        let jmode = gj.modes[unpack_dev_mode(cj.state_flags)];
        let cap_j = cell_capacity_for_mode(jmode);
        let fill_j = cj.energy / max(cap_j, 0.5);
        let j_deg_f = max(f32(jb.count), 1.0);

        let share_gene = clamp(g.tissue_w.z, 0.40, 1.0);
        let need_boost = select(1.0, 2.2, (ctype == TYPE_FLAGELLOCYTE || ctype == TYPE_MYOCYTE || j_ctype == TYPE_FLAGELLOCYTE || j_ctype == TYPE_MYOCYTE));
        let raw_flow = (fill_j - fill_i) * 0.18 * share_gene * need_boost * min(cap_i, cap_j);

        var flow: f32 = 0.0;
        if (raw_flow > 0.0) {
            // Divide donor j's surplus by j's bond degree -> impossible to over-commit across 6 bonds!
            let donor_avail = max(cj.energy - 0.34, 0.0) * (0.45 / j_deg_f);
            flow = min(raw_flow, donor_avail);
            vascular_delta += flow * 0.985;
            vascular_resp += flow * 0.015;
        } else {
            let donor_avail = max(c.energy - 0.34, 0.0) * (0.45 / my_deg_f);
            flow = -min(-raw_flow, donor_avail);
            vascular_delta += flow;
        }
    }

    // Angular tissue bending stiffness for chained filaments & hinged organisms!
    // Pushes a 2-bond elbow gently back toward straight (or Myocyte-modulated curve) so chains don't crumple!
    if (valid_dirs == 2u) {
        let elbow_vec = first_bond_dir + second_bond_dir; // zero when perfectly straight (180 deg)!
        let bend_stiff = (14.0 + 18.0 * clamp(mode.spec1.w, 0.2, 1.5)) * params.bond_stiffness_scale;
        bond_force += elbow_vec * bend_stiff;
    }

    let bcount = new_b.count;
    bonds_out[idx] = new_b;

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
                crowd += prox * prox * select(1.0, 0.42, is_same_org);

                let min_dist = (c.radius + cj.radius) * select(1.06, 0.92, is_same_org);
                if (dist < min_dist) {
                    let overlap = min_dist - dist;
                    let dir = delta / dist;
                    repulse -= dir * overlap * select(62.0, 48.0, is_same_org);
                }
            }
        }
    }

    // 4. Cell orientation, FIXED bonded Flagellocyte chemotaxis/phototaxis & Universal Brownian motion!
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
        wall_steer = dot(inward, right) * pen * 2.6;
        wall_force = inward * (pen * pen * 28.0);
    }

    var rng = pcg_hash(idx ^ (params.tick * 1664525u + 1013904223u));
    // Universal Stokes-Einstein Brownian rotational & translational tremor for ALL free cells!
    let brownian_inv_r = 1.0 / (sqrt(max(c.radius, 1.8)) * (1.0 + f32(bcount) * 1.1));
    let brownian_rot = rand_normal(&rng) * 0.45 * brownian_inv_r;
    let brownian_force = vec2<f32>(rand_normal(&rng), rand_normal(&rng)) * (16.0 * brownian_inv_r);

    let is_motile_type = (ctype == TYPE_FLAGELLOCYTE) || (ctype == TYPE_DECOMPOSER) || (ctype == TYPE_STEM && bcount == 0u);

    if (is_motile_type) {
        let steer_signal =
            g.steer_w.x * clamp(grad_side.x * 8.0, -2.4, 2.4) +
            g.steer_w.y * clamp(grad_side.z * 8.0, -2.4, 2.4) +
            g.steer_w.z * clamp(grad_side.y * 7.5, -2.2, 2.2) +
            (0.45 + g.steer_w.w) * align_side * 1.6 +
            wall_steer;
        let going_down = (grad_fwd.x * g.steer_w.x + grad_fwd.z * g.steer_w.y + grad_fwd.y * g.steer_w.z) < -0.002;
        let tumble = select(0.0, rand_normal(&rng) * 3.0, ctype == TYPE_FLAGELLOCYTE && going_down && rand01(&rng) < 0.09);

        // FIXED: Bonded Flagellocytes steer freely toward gradients! Only nudge gently if pointing backward away from parent!
        var push_guard: f32 = 0.0;
        if (ctype == TYPE_FLAGELLOCYTE && bcount > 0u && length(bond_axis_sum) > 0.01) {
            let bdir = normalize(bond_axis_sum);
            if (dot(fwd, bdir) < -0.15) {
                push_guard = dot(bdir, right) * 2.4;
            }
        }
        let turn_rate = clamp(tanh(steer_signal) * 4.5 + push_guard + tumble + brownian_rot, -6.2, 6.2);
        c.angle = c.angle + turn_rate * dt;
    } else if (bcount > 0u && length(bond_axis_sum) > 0.01) {
        let axis_turn = dot(normalize(bond_axis_sum), right) * 2.0;
        c.angle = c.angle + clamp(axis_turn + brownian_rot * 0.4, -2.5, 2.5) * dt;
    } else {
        c.angle = c.angle + brownian_rot * dt;
    }

    let new_fwd = vec2<f32>(cos(c.angle), sin(c.angle));
    let new_right = vec2<f32>(-new_fwd.y, new_fwd.x);
    let o2_boost = 0.75 + 0.55 * clamp(f_here.w, 0.0, 1.5);

    var thrust_mag: f32 = 0.0;
    if (ctype == TYPE_FLAGELLOCYTE) {
        let beat = 0.78 + 0.22 * sin(params.time * 14.0 + f32(idx & 255u) * 0.1);
        thrust_mag = 165.0 * beat * o2_boost;
    } else if (ctype == TYPE_DECOMPOSER) {
        thrust_mag = 38.0 * select(0.45, 1.0, bcount <= 2u);
    } else if (ctype == TYPE_STEM && bcount == 0u) {
        thrust_mag = 44.0 * clamp(1.0 - c.age * 0.05, 0.15, 1.0);
    }

    let swim_force = new_fwd * thrust_mag;

    if (thrust_mag > 12.0) {
        inject_fluid_jet(c.pos - new_fwd * c.radius, -swim_force * 0.018);
    }
    if (length(myo_impulse) > 0.01) {
        inject_fluid_jet(c.pos, myo_impulse);
    }

    // Overdamped Anisotropic Slender-Body Stokes Drag!
    // Perpendicular drag is 1.85x parallel drag on elongated Myocytes & chained tissue ->
    // breaks Scallop Theorem so traveling peristaltic waves generate REAL net forward swimming!
    let u_fluid = sample_fluid(c.pos);
    let mass = 0.55 + 0.45 * (c.radius / 3.5) * (c.radius / 3.5);
    let acc = (swim_force + repulse + bond_force + wall_force + brownian_force) / mass;
    let rel_v = (c.vel - u_fluid) + acc * dt;

    let base_drag = max(params.fluid_drag, 5.4) * (1.0 - 0.06 * min(f32(bcount), 4.0));
    var body_axis = new_fwd;
    if (bcount > 0u && length(bond_axis_sum) > 0.01) {
        body_axis = normalize(bond_axis_sum);
    }
    let body_perp = vec2<f32>(-body_axis.y, body_axis.x);
    let is_slender = (ctype == TYPE_MYOCYTE) || (ctype == TYPE_FLAGELLOCYTE) || (bcount >= 1u && bcount <= 2u);
    let drag_para = base_drag * select(1.0, 0.82, is_slender);
    let drag_perp = base_drag * select(1.0, 1.62, is_slender);

    let v_para = dot(rel_v, body_axis) * exp(-drag_para * dt);
    let v_perp = dot(rel_v, body_perp) * exp(-drag_perp * dt);
    c.vel = u_fluid + body_axis * v_para + body_perp * v_perp;

    let speed = length(c.vel);
    if (speed > 48.0) { c.vel = c.vel * (48.0 / speed); }
    c.pos = c.pos + c.vel * dt;

    // Smooth tangential glass meniscus slide
    let rel = c.pos - dish_c;
    let r_dist = length(rel);
    let max_pos_r = dish_r - c.radius - 2.0;
    if (r_dist > max_pos_r && r_dist > 0.0001) {
        let n_out = rel / r_dist;
        c.pos = dish_c + n_out * max_pos_r;
        let v_out = dot(c.vel, n_out);
        if (v_out > 0.0) {
            c.vel -= n_out * (v_out * 1.02);
        }
    }

    // 5. STRICT SPECIALIZATION METABOLISM & EXACT CLOSED CONSERVATION OF MATTER
    let pix = field_pixel_index_safe(c.pos);
    let f_pix = fields_in[pix];
    let surface_scale = pow(c.radius / 3.5, 1.35);
    // Stronger self-shading rewards swimming colonies that glide into open sunlit & mineral-rich water!
    let shade = 1.0 / (1.0 + 0.52 * crowd);

    var photo_gain: f32 = 0.0;
    var org_eaten: f32 = 0.0;
    var chemo_gain: f32 = 0.0;
    var chemo_mineralized: f32 = 0.0;
    var o2_delta: f32 = 0.0;

    if (ctype == TYPE_PHOTOCYTE) {
        let want = f_pix.x * params.light_intensity * 0.028 * surface_scale * shade;
        photo_gain = min(want, max(f_pix.y, 0.0) * 0.068);
        o2_delta += photo_gain * 1.8;
    } else if (ctype == TYPE_DECOMPOSER) {
        let want = 0.048 * surface_scale;
        org_eaten = min(want, max(f_pix.z, 0.0) * 0.095);
        chemo_gain = org_eaten * 0.76;
        chemo_mineralized = org_eaten * 0.24;
        o2_delta -= org_eaten * 0.4;
    } else if (ctype == TYPE_STEM) {
        let want_p = f_pix.x * params.light_intensity * 0.014 * surface_scale * shade;
        photo_gain = min(want_p, max(f_pix.y, 0.0) * 0.055);
        let want_o = 0.018 * surface_scale;
        org_eaten = min(want_o, max(f_pix.z, 0.0) * 0.065);
        chemo_gain = org_eaten * 0.76;
        chemo_mineralized = org_eaten * 0.24;
    }

    let kleiber_cost = pow(c.radius / 3.5, 1.45);
    let tissue_discount = 1.0 - 0.07 * min(f32(bcount), 5.0);
    let max_lifespan = 200.0 + 35.0 * min(f32(bcount), 5.0) + 14.0 * (c.radius - 3.0);
    let age_factor = 1.0 + max(c.age - max_lifespan * 0.65, 0.0) * 0.015;

    // Realistic specialized organelle metabolic efficiency when part of a bonded multicellular organism!
    var type_cost = params.basal_cost;
    if (ctype == TYPE_FLAGELLOCYTE) {
        let bonded_eff = select(1.05, 0.56, bcount > 0u);
        type_cost = params.basal_cost * bonded_eff + 0.0005 * (thrust_mag / 165.0);
        o2_delta -= type_cost * 0.8;
    } else if (ctype == TYPE_MYOCYTE) {
        let bonded_eff = select(1.05, 0.54, bcount > 0u);
        type_cost = params.basal_cost * bonded_eff + 0.0004 * abs(contraction);
        o2_delta -= type_cost * 0.6;
    }
    let total_upkeep = type_cost * kleiber_cost * tissue_discount * age_factor;

    let e_after_in = max(c.energy + photo_gain + chemo_gain + vascular_delta, 0.0);
    let burn = min(total_upkeep, e_after_in);
    c.energy = e_after_in - burn;
    c.age = c.age + dt;

    let exudate = burn * 0.22;
    let resp_min = burn - exudate;
    let delta_minerals = resp_min + chemo_mineralized + vascular_resp - photo_gain;
    let delta_organics = exudate - org_eaten;

    if (abs(o2_delta) > 0.0002) {
        add_field_delta(pix, 3u, o2_delta);
    }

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
        c.alive = 3u;
        c.morph.z = 0.0;
        c.state_flags = pack_state_flags(0u, ctype, 0u, dmode);
    } else {
        let max_b = cell_max_bonds_for_type(g, ctype);
        let can_grow_tissue = bcount < max_b && mode.spec0.w > 0.15;
        let can_bud_spore = (ctype == TYPE_STEM || bcount >= max_b || mode.spec0.w <= 0.15);

        let ready_tissue = can_grow_tissue && c.energy >= cap_i * 0.88 && c.age > 2.8;
        let ready_spore = !can_grow_tissue && can_bud_spore && c.energy >= cap_i * 1.06 && c.age > 2.8;

        if (ready_tissue || ready_spore) {
            c.morph.z = min(c.morph.z + 0.042, 1.0);
            if (c.morph.z >= 1.0) {
                flags |= FLAG_WANT_DIVIDE;
                if (ready_spore) { flags |= FLAG_SPORE_BUD; }
            }
        } else {
            c.morph.z = max(c.morph.z - 0.05, 0.0);
        }
        c.state_flags = pack_state_flags(flags, ctype, bcount, dmode);
    }

    add_field_delta(pix, 1u, delta_minerals);
    add_field_delta(pix, 2u, delta_organics);

    cells_out[idx] = c;
}
