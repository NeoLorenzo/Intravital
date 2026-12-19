// 128x80 Spatial Hash for the 800x500 um Still Microscope Slide

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> rbcs: array<Rbc3D>;
@group(0) @binding(2) var<storage, read_write> g_counts: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> g_items: array<u32>;

@compute @workgroup_size(256)
fn clear_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < GRID_CELLS) {
        atomicStore(&g_counts[i], 0u);
    }
}

@compute @workgroup_size(256)
fn insert_rbcs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cid = gid.x;
    if (cid >= params.rbc_count) { return; }
    let c = rbcs[cid];
    if (c.state.x != 1u) { return; }

    let gx = u32(clamp(i32(floor((c.pos_r.x / max(params.world_w, 1.0)) * f32(GRID_W))), 0, i32(GRID_W) - 1));
    let gy = u32(clamp(i32(floor((c.pos_r.y / max(params.world_h, 1.0)) * f32(GRID_H))), 0, i32(GRID_H) - 1));
    let b = gy * GRID_W + gx;
    let slot = atomicAdd(&g_counts[b], 1u);
    if (slot < BUCKET_CAP) {
        g_items[b * BUCKET_CAP + slot] = cid;
    }
}
