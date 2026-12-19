// Phase 3 (Pass 1 Realism Upgrade) Smooth Cytokinesis Abscission & Viable Mode-0 Spore Evolution.

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> cells: array<CellState>;
@group(0) @binding(2) var<storage, read_write> genomes: array<Genome>;
@group(0) @binding(3) var<storage, read_write> bonds: array<BondList>;
@group(0) @binding(4) var<storage, read_write> free_list: array<u32>;
@group(0) @binding(5) var<storage, read_write> free_top: array<atomic<i32>>;
@group(0) @binding(6) var<storage, read_write> stats: StatsGpu;

fn mutate_mode(m_in: DevMode, seed: ptr<function, u32>, r: f32, is_founder_mode: bool) -> DevMode {
    var m = m_in;
    if (rand01(seed) < r * 0.45) {
        if (is_founder_mode) {
            // Mode 0 founders stay viable self-bootstrapping types (Photocyte, Decomposer, or Stem)
            let pick = u32(floor(rand01(seed) * 3.0));
            m.spec0.x = select(select(0.5, 3.5, pick == 1u), 4.5, pick == 2u);
        } else {
            m.spec0.x = floor(rand01(seed) * 5.0) + 0.5;
        }
    }
    if (rand01(seed) < r * 0.45) {
        m.spec0.y = floor(rand01(seed) * 4.0) + 0.5;
    }
    if (rand01(seed) < r * 0.45) {
        m.spec0.z = floor(rand01(seed) * 4.0) + 0.5;
    }
    m.spec0.w = clamp(m.spec0.w + rand_normal(seed) * r * 0.85, 0.0, 1.0);
    m.spec1.x = clamp(m.spec1.x + rand_normal(seed) * r * 1.15, -3.14159, 3.14159);
    m.spec1.y = clamp(m.spec1.y + rand_normal(seed) * r * 1.6, 2.5, 8.6);
    m.spec1.z = clamp(m.spec1.z + rand_normal(seed) * r * 0.7, 0.95, 3.8);
    m.spec1.w = clamp(m.spec1.w + rand_normal(seed) * r * 0.6, 0.2, 1.8);
    return m;
}

fn mutate_genome(parent: Genome, seed_in: u32, mut_scale: f32) -> Genome {
    var seed = seed_in;
    var g = parent;
    let base_rate = clamp(parent.tissue_w.w, 0.02, 0.16) * mut_scale;
    let jump = select(1.0, 2.4, rand01(&seed) < 0.06);
    let r = base_rate * jump;

    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        g.modes[k] = mutate_mode(g.modes[k], &seed, r, k == 0u);
    }

    g.steer_w = clamp(
        g.steer_w + vec4<f32>(
            rand_normal(&seed), rand_normal(&seed), rand_normal(&seed), rand_normal(&seed)
        ) * (r * 1.2),
        vec4<f32>(-2.5),
        vec4<f32>(2.5),
    );
    g.tissue_w = vec4<f32>(
        clamp(g.tissue_w.x + rand_normal(&seed) * r * 0.7, 0.0, 1.0),
        clamp(g.tissue_w.y + rand_normal(&seed) * r * 0.7, 0.0, 1.0),
        clamp(g.tissue_w.z + rand_normal(&seed) * r * 0.6, 0.35, 1.0),
        clamp(g.tissue_w.w + rand_normal(&seed) * r * 0.15, 0.02, 0.16),
    );
    return g;
}

@compute @workgroup_size(256)
fn reclaim_dead(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.max_cells) { return; }
    if (cells[idx].alive != 2u) { return; }

    cells[idx].alive = 0u;
    var empty_b: BondList;
    empty_b.count = 0u;
    for (var k: u32 = 0u; k < MAX_BONDS; k = k + 1u) { empty_b.peers[k] = INVALID_CELL; }
    bonds[idx] = empty_b;

    let slot = atomicAdd(&free_top[0], 1);
    if (slot >= 0 && u32(slot) < params.max_cells) {
        free_list[u32(slot)] = idx;
    }
    atomicAdd(&stats.deaths, 1u);
}

@compute @workgroup_size(256)
fn spawn_mitosis(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.max_cells) { return; }

    var parent = cells[idx];
    if (parent.alive != 1u || (parent.state_flags & FLAG_WANT_DIVIDE) == 0u) {
        return;
    }

    let slot = atomicSub(&free_top[0], 1) - 1;
    if (slot < 0) {
        parent.state_flags &= ~(FLAG_WANT_DIVIDE | FLAG_SPORE_BUD);
        parent.morph.z = 0.0;
        cells[idx] = parent;
        return;
    }

    let child_idx = free_list[u32(slot)];
    let parent_g = genomes[idx];
    let p_mode_idx = unpack_dev_mode(parent.state_flags);
    let p_mode = parent_g.modes[p_mode_idx];
    let p_ctype = unpack_cell_type(parent.state_flags);
    var seed = pcg_hash(idx * 2654435761u ^ (params.tick * 2246822519u) ^ child_idx);

    var p_bonds = bonds[idx];
    let max_b = cell_max_bonds_for_type(parent_g, p_ctype);
    let wants_spore = (parent.state_flags & FLAG_SPORE_BUD) != 0u;
    let stay_bonded = !wants_spore
        && p_bonds.count < max_b
        && p_bonds.count < MAX_BONDS
        && (rand01(&seed) < p_mode.spec0.w);

    var child_g = parent_g;
    if (!stay_bonded) {
        child_g = mutate_genome(parent_g, seed, params.mutation_scale);
    }

    let next_self_mode = select(p_mode_idx, u32(clamp(floor(p_mode.spec0.y), 0.0, 3.0)), stay_bonded);
    let child_mode_idx = select(0u, u32(clamp(floor(p_mode.spec0.z), 0.0, 3.0)), stay_bonded);

    let next_p_type = mode_cell_type(parent_g.modes[next_self_mode]);
    let child_type = mode_cell_type(child_g.modes[child_mode_idx]);

    // Exact zero-sum biomass conservation across cytokinesis
    let is_motor_organ = stay_bonded && (child_type == TYPE_FLAGELLOCYTE || child_type == TYPE_MYOCYTE);
    let total_m = parent.energy;
    let child_frac = select(select(0.42, 0.48, stay_bonded), 0.34, is_motor_organ);
    let child_energy = total_m * child_frac;
    let parent_energy = total_m - child_energy;

    // Gentle non-explosive abscission along the already-elongated cleavage axis!
    let bud_angle = parent.angle + p_mode.spec1.x + (rand01(&seed) - 0.5) * 0.14;
    let axis = vec2<f32>(cos(bud_angle), sin(bud_angle));

    let child_r = max(parent.radius * 0.68, 2.0);
    let parent_r = max(parent.radius * 0.74, 2.0);
    let sep = (parent_r + child_r) * 0.88;

    var child = parent;
    child.pos = clamp_inside_dish(parent.pos + axis * sep, params.world_size, params.dish_radius - child_r - 2.5);
    child.vel = parent.vel + axis * select(3.2, 1.0, stay_bonded); // gentle biological abscission (no explosive pop!)
    child.angle = bud_angle;
    child.radius = child_r;
    child.energy = child_energy;
    child.age = 0.0;
    child.alive = 1u;

    var c_bonds: BondList;
    c_bonds.count = 0u;
    for (var k: u32 = 0u; k < MAX_BONDS; k = k + 1u) { c_bonds.peers[k] = INVALID_CELL; }

    if (stay_bonded) {
        p_bonds.peers[p_bonds.count] = child_idx;
        p_bonds.count = p_bonds.count + 1u;
        c_bonds.peers[0u] = idx;
        c_bonds.count = 1u;

        child.organism_id = parent.organism_id;
        child.generation = parent.generation;
        child.morph = vec4<f32>(
            fract(parent.morph.x + 0.18),
            0.0,
            0.0, // cleavage resets cleanly to 0
            parent.morph.w,
        );
        child.state_flags = pack_state_flags(0u, child_type, 1u, child_mode_idx);
    } else {
        child.organism_id = pcg_hash(child_idx ^ (params.tick * 747796405u + 1337u));
        child.generation = parent.generation + 1u;
        let new_z = 0.12 + 0.76 * rand01(&seed);
        child.morph = vec4<f32>(0.0, 0.0, 0.0, new_z);
        child.state_flags = pack_state_flags(0u, child_type, 0u, 0u);
    }
    child.color_tint = type_to_pigment(child_type, 0.8);

    parent.pos = clamp_inside_dish(parent.pos - axis * (sep * 0.25), params.world_size, params.dish_radius - parent_r - 2.5);
    parent.vel = parent.vel - axis * 0.8;
    parent.radius = parent_r;
    parent.energy = parent_energy;
    parent.morph.z = 0.0;
    parent.state_flags = pack_state_flags(0u, next_p_type, p_bonds.count, next_self_mode);
    parent.color_tint = type_to_pigment(next_p_type, 0.8);

    genomes[child_idx] = child_g;
    bonds[child_idx] = c_bonds;
    bonds[idx] = p_bonds;
    cells[child_idx] = child;
    cells[idx] = parent;
    atomicAdd(&stats.births, 1u);
}

@compute @workgroup_size(1)
fn clamp_free_top() {
    let cur = atomicLoad(&free_top[0]);
    if (cur < 0) {
        atomicStore(&free_top[0], 0);
    } else if (cur > i32(params.max_cells)) {
        atomicStore(&free_top[0], i32(params.max_cells));
    }
}
