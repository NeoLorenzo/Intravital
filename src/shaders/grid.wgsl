// Spatial Hash:
// - Mode 0 (Still Slide): 128x80 across 800x500 um (6.25 x 6.25 um/cell)
// - Mode 1 (21:1 Vessel): 128x16 across active 760x64 um band (5.94 x 4.00 um/cell)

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
    var gy = 0u;
    if (params.sim_mode == 1u) {
        let y_rel = c.pos_r.y - (VESSEL_CENTER_Y_UM - VESSEL_GRID_HALF_H_UM);
        let yn = y_rel / (2.0 * VESSEL_GRID_HALF_H_UM);
        gy = u32(clamp(i32(floor(yn * f32(VESSEL_GRID_H))), 0, i32(VESSEL_GRID_H) - 1));
    } else {
        gy = u32(clamp(i32(floor((c.pos_r.y / max(params.world_h, 1.0)) * f32(GRID_H))), 0, i32(GRID_H) - 1));
    }
    let b = gy * GRID_W + gx;
    let slot = atomicAdd(&g_counts[b], 1u);
    if (slot < BUCKET_CAP) {
        g_items[b * BUCKET_CAP + slot] = cid;
    }
}
