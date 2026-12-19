// 160x100 Spatial Hash (5.0 um buckets over 800x500 um microscope slide)
// + 2-way RBC-to-plasma momentum deposition for real hydrodynamic wakes!

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> rbcs: array<Rbc3D>;
@group(0) @binding(2) var<storage, read_write> g_counts: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> g_items: array<u32>;
@group(0) @binding(4) var<storage, read_write> wake_x: array<atomic<i32>>;
@group(0) @binding(5) var<storage, read_write> wake_y: array<atomic<i32>>;

@compute @workgroup_size(256)
fn clear_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < GRID_CELLS) {
        atomicStore(&g_counts[i], 0u);
        atomicStore(&wake_x[i], 0);
        atomicStore(&wake_y[i], 0);
    }
}

@compute @workgroup_size(256)
fn insert_rbcs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cid = gid.x;
    if (cid >= params.rbc_count) { return; }
    let c = rbcs[cid];
    if (c.state.x != 1u) { return; }

    let b = slide_to_bucket(c.pos_r.xy, params.slide_w, params.slide_h);
    let slot = atomicAdd(&g_counts[b], 1u);
    if (slot < BUCKET_CAP) {
        g_items[b * BUCKET_CAP + slot] = cid;
    }

    // 2-way hydrodynamic wake: deposit scaled cell velocity into local plasma bucket (fixed-point x100)
    let vx_i = clamp(i32(c.vel_int.x * 100.0), -8000, 8000);
    let vy_i = clamp(i32(c.vel_int.y * 100.0), -8000, 8000);
    atomicAdd(&wake_x[b], vx_i);
    atomicAdd(&wake_y[b], vy_i);
}
