// Live Cellular & Nanoscale RBC Population Telemetry.

struct StatsAtomic {
    intact_rbcs: atomic<u32>,
    hemolyzed_rbcs: atomic<u32>,
    rouleaux_rbcs: atomic<u32>,
    sickled_rbcs: atomic<u32>,

    sum_o2_x1000: atomic<u32>,
    sum_stretch_x1000: atomic<u32>,
    nano_poly_hb: atomic<u32>,
    nano_sum_o2_x1000: atomic<u32>,

    crenated_rbcs: atomic<u32>,
    _p0: atomic<u32>,
    _p1: atomic<u32>,
    _p2: atomic<u32>,
}

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> cells: array<RbcCell>;
@group(0) @binding(2) var<storage, read> nano: array<NanoMol>;
@group(0) @binding(3) var<storage, read_write> stats: StatsAtomic;

@compute @workgroup_size(1)
fn stats_clear() {
    atomicStore(&stats.intact_rbcs, 0u);
    atomicStore(&stats.hemolyzed_rbcs, 0u);
    atomicStore(&stats.rouleaux_rbcs, 0u);
    atomicStore(&stats.sickled_rbcs, 0u);
    atomicStore(&stats.sum_o2_x1000, 0u);
    atomicStore(&stats.sum_stretch_x1000, 0u);
    atomicStore(&stats.nano_poly_hb, 0u);
    atomicStore(&stats.nano_sum_o2_x1000, 0u);
    atomicStore(&stats.crenated_rbcs, 0u);
}

@compute @workgroup_size(64)
fn stats_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cid = gid.x;
    if (cid >= params.rbc_count) { return; }
    let c = cells[cid];
    if (c.alive == 1u) {
        atomicAdd(&stats.intact_rbcs, 1u);
        if (c.rouleaux_links > 0u) { atomicAdd(&stats.rouleaux_rbcs, 1u); }
        if (c.physio.w > 0.25) { atomicAdd(&stats.sickled_rbcs, 1u); }
        if (c.geom.y > 0.25) { atomicAdd(&stats.crenated_rbcs, 1u); }
        atomicAdd(&stats.sum_o2_x1000, u32(clamp(c.physio.x * 1000.0, 0.0, 1000.0)));
        atomicAdd(&stats.sum_stretch_x1000, u32(clamp(max(0.0, c.physio.z - 1.0) * 10000.0, 0.0, 5000.0)));
    } else {
        atomicAdd(&stats.hemolyzed_rbcs, 1u);
    }
}

@compute @workgroup_size(256)
fn stats_nano(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= params.nano_count) { return; }
    let m = nano[pid];
    if (m.kind == 0u) {
        if (m.poly_flag != 0u) { atomicAdd(&stats.nano_poly_hb, 1u); }
        atomicAdd(&stats.nano_sum_o2_x1000, u32(clamp(m.o2_bound * 1000.0, 0.0, 1000.0)));
    }
}
