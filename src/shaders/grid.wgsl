// Fixed-bucket GPU spatial hashing for 18k lipid-spectrin membrane vertices (128x128)
// and 65k crowded intracellular/plasma macromolecules (256x256), plus live per-RBC inventory.

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> cells: array<RbcCell>;
@group(0) @binding(2) var<storage, read> verts: array<MembraneVert>;
@group(0) @binding(3) var<storage, read> mols: array<Molecule>;
@group(0) @binding(4) var<storage, read_write> v_counts: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> v_items: array<u32>;
@group(0) @binding(6) var<storage, read_write> p_counts: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> p_items: array<u32>;
@group(0) @binding(8) var<storage, read_write> cell_counters: array<atomic<u32>>;

@compute @workgroup_size(256)
fn clear_grids(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < VGRID_CELLS) {
        atomicStore(&v_counts[i], 0u);
    }
    if (i < PGRID_CELLS) {
        atomicStore(&p_counts[i], 0u);
    }
    if (i < MAX_CELLS * CELL_COUNTERS_STRIDE) {
        atomicStore(&cell_counters[i], 0u);
    }
}

@compute @workgroup_size(256)
fn insert_verts(@builtin(global_invocation_id) gid: vec3<u32>) {
    let vid = gid.x;
    if (vid >= TOTAL_VERTS) { return; }
    let v = verts[vid];
    if (v.cell_id >= MAX_CELLS) { return; }
    let c = cells[v.cell_id];
    if (c.alive != 1u || v.local_idx >= c.ring_n) { return; }

    let b = pos_to_bucket(v.pos, params.world_size, VGRID_DIM);
    let slot = atomicAdd(&v_counts[b], 1u);
    if (slot < VBUCKET_CAP) {
        v_items[b * VBUCKET_CAP + slot] = vid;
    }

    if (v.adhesion_partner != INVALID_ID) {
        atomicAdd(&cell_counters[v.cell_id * CELL_COUNTERS_STRIDE + 6u], 1u);
    }
}

@compute @workgroup_size(256)
fn insert_mols(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= params.particle_count) { return; }
    let m = mols[pid];
    if (m.kind == KIND_EMPTY) { return; }

    let b = pos_to_bucket(m.pos, params.world_size, PGRID_DIM);
    let slot = atomicAdd(&p_counts[b], 1u);
    if (slot < PBUCKET_CAP) {
        p_items[b * PBUCKET_CAP + slot] = pid;
    }

    if (m.host_cell < MAX_CELLS) {
        let cb = m.host_cell * CELL_COUNTERS_STRIDE;
        if (m.kind == KIND_HB) {
            atomicAdd(&cell_counters[cb + 0u], 1u);
            atomicAdd(&cell_counters[cb + 4u], u32(clamp(m.o2_bound * 1000.0, 0.0, 1000.0)));
            if ((m.flags & 1u) != 0u) {
                atomicAdd(&cell_counters[cb + 3u], 1u); // polymerized HbS count
            }
        } else if (m.kind == KIND_SPECTRIN) {
            atomicAdd(&cell_counters[cb + 1u], 1u);
        } else if (m.kind == KIND_ATP) {
            atomicAdd(&cell_counters[cb + 2u], 1u);
            atomicAdd(&cell_counters[cb + 5u], u32(clamp(m.energy * 1000.0, 0.0, 1000.0)));
        }
    }
}
