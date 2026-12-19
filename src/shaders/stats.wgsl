// Exact integer carbon conservation & continuous evolutionary trait telemetry.

struct StatsAtomic {
    live_cells: atomic<u32>,
    dividing_cells: atomic<u32>,
    adhered_cells: atomic<u32>,
    max_generation: atomic<u32>,

    births: atomic<u32>,
    deaths: atomic<u32>,
    total_membrane_beads: atomic<u32>,
    total_adhesion_links_x2: atomic<u32>,

    count_monomer: atomic<u32>,
    count_organic: atomic<u32>,
    count_atp: atomic<u32>,
    count_pigment: atomic<u32>,

    count_enzyme: atomic<u32>,
    count_fiber: atomic<u32>,
    count_dna: atomic<u32>,
    free_water_particles: atomic<u32>,

    sum_expr_pigment: atomic<u32>,
    sum_expr_enzyme: atomic<u32>,
    sum_expr_fiber: atomic<u32>,
    sum_adhesion: atomic<u32>,
}

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
@group(0) @binding(2) var<storage, read> particles: array<Particle>;
@group(0) @binding(3) var<storage, read> part_alloc: array<u32>;
@group(0) @binding(4) var<storage, read> alloc_cursors: array<u32>;
@group(0) @binding(5) var<storage, read_write> stats: StatsAtomic;

@compute @workgroup_size(1)
fn stats_clear() {
    atomicStore(&stats.live_cells, 0u);
    atomicStore(&stats.dividing_cells, 0u);
    atomicStore(&stats.adhered_cells, 0u);
    atomicStore(&stats.max_generation, 0u);
    atomicStore(&stats.births, alloc_cursors[2]);
    atomicStore(&stats.deaths, alloc_cursors[3]);
    atomicStore(&stats.total_membrane_beads, 0u);
    atomicStore(&stats.total_adhesion_links_x2, 0u);
    atomicStore(&stats.count_monomer, 0u);
    atomicStore(&stats.count_organic, 0u);
    atomicStore(&stats.count_atp, 0u);
    atomicStore(&stats.count_pigment, 0u);
    atomicStore(&stats.count_enzyme, 0u);
    atomicStore(&stats.count_fiber, 0u);
    atomicStore(&stats.count_dna, 0u);
    atomicStore(&stats.free_water_particles, 0u);
    atomicStore(&stats.sum_expr_pigment, 0u);
    atomicStore(&stats.sum_expr_enzyme, 0u);
    atomicStore(&stats.sum_expr_fiber, 0u);
    atomicStore(&stats.sum_adhesion, 0u);
}

@compute @workgroup_size(64)
fn stats_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cid = gid.x;
    if (cid >= MAX_CELLS) { return; }
    let c = cells[cid];
    if (c.alive == 0u) { return; }

    atomicAdd(&stats.live_cells, 1u);
    if (c.alive == 2u) {
        atomicAdd(&stats.dividing_cells, 1u);
    }
    if (c.counts_b.w > 0u) {
        atomicAdd(&stats.adhered_cells, 1u);
        atomicAdd(&stats.total_adhesion_links_x2, c.counts_b.w);
    }
    atomicMax(&stats.max_generation, c.generation);
    atomicAdd(&stats.total_membrane_beads, c.ring_n);

    let expr = normalize_expr(c.dna_expr);
    atomicAdd(&stats.sum_expr_pigment, u32(expr.x * 1000.0));
    atomicAdd(&stats.sum_expr_enzyme, u32(expr.y * 1000.0));
    atomicAdd(&stats.sum_expr_fiber, u32(expr.z * 1000.0));
    atomicAdd(&stats.sum_adhesion, u32(clamp(c.dna_mech.x, 0.0, 1.0) * 1000.0));
}

@compute @workgroup_size(256)
fn stats_parts(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= MAX_PARTICLES) { return; }
    let st = part_alloc[pid];
    if (st != 1u && st != 2u) { return; }
    let p = particles[pid];
    if (p.kind == KIND_EMPTY) { return; }

    if (p.host_cell >= MAX_CELLS) {
        atomicAdd(&stats.free_water_particles, 1u);
    }
    if (p.kind == KIND_MONOMER) {
        atomicAdd(&stats.count_monomer, 1u);
    } else if (p.kind == KIND_ORGANIC) {
        atomicAdd(&stats.count_organic, 1u);
    } else if (p.kind == KIND_ATP) {
        atomicAdd(&stats.count_atp, 1u);
    } else if (p.kind == KIND_PIGMENT) {
        atomicAdd(&stats.count_pigment, 1u);
    } else if (p.kind == KIND_ENZYME) {
        atomicAdd(&stats.count_enzyme, 1u);
    } else if (p.kind == KIND_FIBER) {
        atomicAdd(&stats.count_fiber, 1u);
    } else if (p.kind == KIND_DNA) {
        atomicAdd(&stats.count_dna, 1u);
    }
}
