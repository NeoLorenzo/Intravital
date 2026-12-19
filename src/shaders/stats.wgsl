// Live Telemetry Reduction (Still Microscope Slide + 120 mm Human Heart Hemodynamics).

struct StatsAtomic {
    intact_rbcs: atomic<u32>,
    rouleaux_rbcs: atomic<u32>,
    edge_on_rbcs: atomic<u32>,
    indented_rbcs: atomic<u32>,

    sum_o2_x1000: atomic<u32>,
    sum_speed_x100: atomic<u32>,
    total_contacts: atomic<u32>,
    max_parcel_mm_s: atomic<u32>,

    mean_parcel_mm_s: atomic<u32>,
    _p0: atomic<u32>,
    _p1: atomic<u32>,
    _p2: atomic<u32>,
}

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> rbcs: array<Rbc3D>;
@group(0) @binding(2) var<storage, read> parcels: array<FlowParcel>;
@group(0) @binding(3) var<storage, read_write> stats: StatsAtomic;

@compute @workgroup_size(1)
fn stats_clear() {
    atomicStore(&stats.intact_rbcs, 0u);
    atomicStore(&stats.rouleaux_rbcs, 0u);
    atomicStore(&stats.edge_on_rbcs, 0u);
    atomicStore(&stats.indented_rbcs, 0u);
    atomicStore(&stats.sum_o2_x1000, 0u);
    atomicStore(&stats.sum_speed_x100, 0u);
    atomicStore(&stats.total_contacts, 0u);
    atomicStore(&stats.max_parcel_mm_s, 0u);
    atomicStore(&stats.mean_parcel_mm_s, 0u);
}

@compute @workgroup_size(128)
fn stats_rbcs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cid = gid.x;
    if (cid >= params.rbc_count) { return; }
    let c = rbcs[cid];
    if (c.state.x == 1u) {
        atomicAdd(&stats.intact_rbcs, 1u);
        if (c.state.y >= 1u) { atomicAdd(&stats.rouleaux_rbcs, 1u); }
        if (abs(c.axis_atp.z) < 0.45) { atomicAdd(&stats.edge_on_rbcs, 1u); }
        if (c.indent.w > 0.08) { atomicAdd(&stats.indented_rbcs, 1u); }
        atomicAdd(&stats.sum_o2_x1000, u32(clamp(c.vel_o2.w, 0.0, 1.0) * 1000.0));
        atomicAdd(&stats.sum_speed_x100, u32(clamp(length(c.vel_o2.xyz), 0.0, 200.0) * 100.0));
        atomicAdd(&stats.total_contacts, c.state.z);
    }
}

@compute @workgroup_size(256)
fn stats_parcels(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= params.parcel_count) { return; }
    let spd = u32(clamp(length(parcels[pid].vel_mm_s), 0.0, 2000.0));
    atomicMax(&stats.max_parcel_mm_s, spd);
    atomicAdd(&stats.mean_parcel_mm_s, spd);
}
