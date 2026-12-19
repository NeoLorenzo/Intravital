// Spatial hash for 24,576 true-scale 7.82 um RBC membrane vertices (128x128 periodic buckets)
// and per-cell Rouleaux contact counting.

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> cells: array<RbcCell>;
@group(0) @binding(2) var<storage, read> verts: array<MembraneVert>;
@group(0) @binding(3) var<storage, read_write> v_counts: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> v_items: array<u32>;
@group(0) @binding(5) var<storage, read_write> roul_counts: array<atomic<u32>>;

@compute @workgroup_size(256)
fn clear_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < VGRID_CELLS) {
        atomicStore(&v_counts[i], 0u);
    }
    if (i < MAX_CELLS) {
        atomicStore(&roul_counts[i], 0u);
    }
}

@compute @workgroup_size(256)
fn insert_verts(@builtin(global_invocation_id) gid: vec3<u32>) {
    let vid = gid.x;
    if (vid >= params.rbc_count * MAX_VERTS) { return; }
    let v = verts[vid];
    if (v.cell_id >= MAX_CELLS) { return; }
    let c = cells[v.cell_id];
    if (c.alive != 1u || v.local_idx >= c.ring_n) { return; }

    let b = pos_to_bucket(v.pos, params.patch_um, VGRID_DIM);
    let slot = atomicAdd(&v_counts[b], 1u);
    if (slot < VBUCKET_CAP) {
        v_items[b * VBUCKET_CAP + slot] = vid;
    }
    if (v.adhesion_partner != INVALID_ID) {
        atomicAdd(&roul_counts[v.cell_id], 1u);
    }
}
