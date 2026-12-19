// Fixed-bucket GPU spatial hash for membrane vertices & sub-cellular particles,
// lock-free 4-state particle allocator reconciliation (0=free, 1=live, 2=new, 3=consumed),
// and per-cell live inventory counting.

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
@group(0) @binding(2) var<storage, read> verts: array<MembraneVert>;
@group(0) @binding(3) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(4) var<storage, read_write> vert_counts: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> vert_items: array<u32>;
@group(0) @binding(6) var<storage, read_write> part_counts: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> part_items: array<u32>;
@group(0) @binding(8) var<storage, read_write> cell_counters: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> part_alloc: array<atomic<u32>>;

@compute @workgroup_size(256)
fn clear_grids(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < GRID_CELLS) {
        atomicStore(&vert_counts[i], 0u);
        atomicStore(&part_counts[i], 0u);
    }
    if (i < MAX_CELLS * CELL_COUNTERS_STRIDE) {
        let slot = i % CELL_COUNTERS_STRIDE;
        // Preserve slot 8 (growth_tokens) and slot 10 (membrane_atp_credit) for cell_geom/lifecycle
        if (slot != 8u && slot != 10u) {
            atomicStore(&cell_counters[i], 0u);
        }
    }
}

@compute @workgroup_size(256)
fn insert_verts(@builtin(global_invocation_id) gid: vec3<u32>) {
    let vid = gid.x;
    if (vid >= TOTAL_VERTS) { return; }
    let v = verts[vid];
    if (v.cell_id >= MAX_CELLS) { return; }
    let c = cells[v.cell_id];
    if (c.alive == 0u || c.alive == 3u || v.local_idx >= c.ring_n) { return; }

    let b = pos_to_bucket(v.pos, params.world_size, params.grid_dim);
    let slot = atomicAdd(&vert_counts[b], 1u);
    if (slot < BUCKET_CAP) {
        vert_items[b * BUCKET_CAP + slot] = vid;
    }

    let cbase = v.cell_id * CELL_COUNTERS_STRIDE;
    if (v.adhesion_partner != INVALID_ID) {
        atomicAdd(&cell_counters[cbase + 7u], 1u);
    }
    if (v.contact_cell < MAX_CELLS) {
        atomicStore(&cell_counters[cbase + 11u], v.contact_cell + 1u);
    }
}

@compute @workgroup_size(256)
fn insert_parts(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= MAX_PARTICLES) { return; }

    // Reconcile 4-state lock-free particle allocator
    let st = atomicLoad(&part_alloc[pid]);
    if (st == 3u) {
        particles[pid].kind = KIND_EMPTY;
        particles[pid].host_cell = INVALID_ID;
        atomicStore(&part_alloc[pid], 0u);
        return;
    }
    if (st == 2u) {
        atomicStore(&part_alloc[pid], 1u);
    } else if (st == 0u) {
        if (particles[pid].kind != KIND_EMPTY) {
            particles[pid].kind = KIND_EMPTY;
        }
        return;
    }

    let p = particles[pid];
    if (p.kind == KIND_EMPTY) {
        atomicStore(&part_alloc[pid], 0u);
        return;
    }

    let b = pos_to_bucket(p.pos, params.world_size, params.grid_dim);
    let slot = atomicAdd(&part_counts[b], 1u);
    if (slot < BUCKET_CAP) {
        part_items[b * BUCKET_CAP + slot] = pid;
    }

    if (p.host_cell < MAX_CELLS) {
        let cbase = p.host_cell * CELL_COUNTERS_STRIDE;
        if (p.kind == KIND_PIGMENT) {
            atomicAdd(&cell_counters[cbase + 0u], 1u);
        } else if (p.kind == KIND_ENZYME) {
            atomicAdd(&cell_counters[cbase + 1u], 1u);
        } else if (p.kind == KIND_FIBER) {
            atomicAdd(&cell_counters[cbase + 2u], 1u);
        } else if (p.kind == KIND_DNA) {
            atomicAdd(&cell_counters[cbase + 3u], 1u);
        } else if (p.kind == KIND_ATP) {
            atomicAdd(&cell_counters[cbase + 4u], 1u);
        } else if (p.kind == KIND_MONOMER) {
            atomicAdd(&cell_counters[cbase + 5u], 1u);
        } else if (p.kind == KIND_ORGANIC) {
            atomicAdd(&cell_counters[cbase + 6u], 1u);
        }
    }
}
