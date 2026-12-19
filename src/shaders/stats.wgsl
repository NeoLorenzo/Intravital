// Live Red Blood Cell Population & Crowded Molecular Telemetry.

struct StatsAtomic {
    intact_rbcs: atomic<u32>,
    hemolyzed_rbcs: atomic<u32>,
    rouleaux_rbcs: atomic<u32>,
    sickled_rbcs: atomic<u32>,

    total_hb: atomic<u32>,
    spilled_hb: atomic<u32>,
    polymerized_hb: atomic<u32>,
    total_atp: atomic<u32>,

    sum_o2_x1000: atomic<u32>,
    sum_stretch_x1000: atomic<u32>,
    sum_integrity_x1000: atomic<u32>,
    total_platelets: atomic<u32>,

    total_plasma: atomic<u32>,
    _p0: atomic<u32>,
    _p1: atomic<u32>,
    _p2: atomic<u32>,
}

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> cells: array<RbcCell>;
@group(0) @binding(2) var<storage, read> mols: array<Molecule>;
@group(0) @binding(3) var<storage, read_write> stats: StatsAtomic;

@compute @workgroup_size(1)
fn stats_clear() {
    atomicStore(&stats.intact_rbcs, 0u);
    atomicStore(&stats.hemolyzed_rbcs, 0u);
    atomicStore(&stats.rouleaux_rbcs, 0u);
    atomicStore(&stats.sickled_rbcs, 0u);
    atomicStore(&stats.total_hb, 0u);
    atomicStore(&stats.spilled_hb, 0u);
    atomicStore(&stats.polymerized_hb, 0u);
    atomicStore(&stats.total_atp, 0u);
    atomicStore(&stats.sum_o2_x1000, 0u);
    atomicStore(&stats.sum_stretch_x1000, 0u);
    atomicStore(&stats.sum_integrity_x1000, 0u);
    atomicStore(&stats.total_platelets, 0u);
    atomicStore(&stats.total_plasma, 0u);
}

@compute @workgroup_size(64)
fn stats_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cid = gid.x;
    if (cid >= params.rbc_count) { return; }
    let c = cells[cid];
    if (c.alive == 1u) {
        atomicAdd(&stats.intact_rbcs, 1u);
        if (c.rouleaux_links > 0u) {
            atomicAdd(&stats.rouleaux_rbcs, 1u);
        }
        if (c.physio.w > 0.25) {
            atomicAdd(&stats.sickled_rbcs, 1u);
        }
        atomicAdd(&stats.sum_o2_x1000, u32(clamp(c.physio.x * 1000.0, 0.0, 1000.0)));
        atomicAdd(&stats.sum_stretch_x1000, u32(clamp(max(0.0, c.physio.z - 1.0) * 10000.0, 0.0, 5000.0)));
        atomicAdd(&stats.sum_integrity_x1000, u32(clamp(c.integrity * 1000.0, 0.0, 1000.0)));
    } else {
        atomicAdd(&stats.hemolyzed_rbcs, 1u);
    }
}

@compute @workgroup_size(256)
fn stats_mols(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= params.particle_count) { return; }
    let m = mols[pid];
    if (m.kind == KIND_HB) {
        atomicAdd(&stats.total_hb, 1u);
        if (m.host_cell >= MAX_CELLS) {
            atomicAdd(&stats.spilled_hb, 1u);
        }
        if ((m.flags & 1u) != 0u) {
            atomicAdd(&stats.polymerized_hb, 1u);
        }
    } else if (m.kind == KIND_ATP) {
        atomicAdd(&stats.total_atp, 1u);
    } else if (m.kind == KIND_PLATELET) {
        atomicAdd(&stats.total_platelets, 1u);
    } else if (m.kind == KIND_PLASMA) {
        atomicAdd(&stats.total_plasma, 1u);
    }
}
