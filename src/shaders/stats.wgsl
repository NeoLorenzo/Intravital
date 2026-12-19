// Live 10,000-RBC 3D Microscope Slide + Nanoscale Telemetry Reduction.

struct StatsAtomic {
    intact_rbcs: atomic<u32>,
    hemolyzed_rbcs: atomic<u32>,
    rouleaux_rbcs: atomic<u32>,
    sickled_rbcs: atomic<u32>,

    crenated_rbcs: atomic<u32>,
    edge_on_rbcs: atomic<u32>,
    sum_o2_x1000: atomic<u32>,
    sum_speed_x100: atomic<u32>,

    nano_poly_hb: atomic<u32>,
    nano_sum_o2_x1000: atomic<u32>,
    total_contacts: atomic<u32>,
    _p0: atomic<u32>,
}

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> rbcs: array<Rbc3D>;
@group(0) @binding(2) var<storage, read> nano: array<NanoMol>;
@group(0) @binding(3) var<storage, read_write> stats: StatsAtomic;

@compute @workgroup_size(1)
fn stats_clear() {
    atomicStore(&stats.intact_rbcs, 0u);
    atomicStore(&stats.hemolyzed_rbcs, 0u);
    atomicStore(&stats.rouleaux_rbcs, 0u);
    atomicStore(&stats.sickled_rbcs, 0u);
    atomicStore(&stats.crenated_rbcs, 0u);
    atomicStore(&stats.edge_on_rbcs, 0u);
    atomicStore(&stats.sum_o2_x1000, 0u);
    atomicStore(&stats.sum_speed_x100, 0u);
    atomicStore(&stats.nano_poly_hb, 0u);
    atomicStore(&stats.nano_sum_o2_x1000, 0u);
    atomicStore(&stats.total_contacts, 0u);
}

@compute @workgroup_size(128)
fn stats_rbcs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cid = gid.x;
    if (cid >= params.rbc_count) { return; }
    let c = rbcs[cid];
    if (c.state.x == 1u) {
        atomicAdd(&stats.intact_rbcs, 1u);
        if (c.state.y >= 1u) { atomicAdd(&stats.rouleaux_rbcs, 1u); }
        if (c.physio.z > 0.35) { atomicAdd(&stats.sickled_rbcs, 1u); }
        if (c.physio.w > 0.28) { atomicAdd(&stats.crenated_rbcs, 1u); }
        if (abs(c.axis_sw.z) < 0.45) { atomicAdd(&stats.edge_on_rbcs, 1u); }
        atomicAdd(&stats.sum_o2_x1000, u32(clamp(c.physio.x, 0.0, 1.0) * 1000.0));
        atomicAdd(&stats.sum_speed_x100, u32(clamp(length(c.vel_int.xyz), 0.0, 200.0) * 100.0));
        atomicAdd(&stats.total_contacts, c.state.z);
    } else if (c.state.x == 2u) {
        atomicAdd(&stats.hemolyzed_rbcs, 1u);
    }
}

@compute @workgroup_size(256)
fn stats_nano(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= NANO_HB_COUNT) { return; }
    let m = nano[pid];
    if (m.poly_flag != 0u) { atomicAdd(&stats.nano_poly_hb, 1u); }
    atomicAdd(&stats.nano_sum_o2_x1000, u32(clamp(m.o2_bound, 0.0, 1.0) * 1000.0));
}
