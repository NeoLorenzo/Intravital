// 160x100 Spatial Hash (5.0 um buckets for 800x500 um Still Slide OR 240x240 um Heart Zoom Window)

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

    let w = select(params.world_w, ZOOM_PATCH_UM, params.sim_mode == 1u);
    let h = select(params.world_h, ZOOM_PATCH_UM, params.sim_mode == 1u);
    let b = world_to_bucket(c.pos_r.xy, w, h);
    let slot = atomicAdd(&g_counts[b], 1u);
    if (slot < BUCKET_CAP) {
        g_items[b * BUCKET_CAP + slot] = cid;
    }
}
