// 6-Iteration Periodic PBD Inextensible Lipid-Bilayer & Incompressible Osmotic Area Solver
// for 1,024 true-scale 7.82 um Red Blood Cells inside the 240x240 um active cellular window.

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> cells: array<RbcCell>;
@group(0) @binding(2) var<storage, read_write> verts: array<MembraneVert>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cid = gid.x;
    if (cid >= params.rbc_count) { return; }

    let c = cells[cid];
    if (c.alive != 1u) { return; }

    let n = clamp(c.ring_n, 12u, MAX_VERTS);
    let base_v = cid * MAX_VERTS;
    let sz = params.patch_um;
    let p_ref = verts[base_v].pos;

    var p: array<vec2<f32>, 24>;
    var p_orig: array<vec2<f32>, 24>;
    for (var k = 0u; k < n; k = k + 1u) {
        let rel = wrap_delta(verts[base_v + k].pos - p_ref, sz);
        p[k] = rel;
        p_orig[k] = rel;
    }

    let rest_len = REST_EDGE_UM * c.shape.w;
    let target_a = max(c.target_area, 12.0);

    for (var iter = 0u; iter < 6u; iter = iter + 1u) {
        // 1. Inextensible lipid-bilayer edge-length projection
        for (var k = 0u; k < n; k = k + 1u) {
            let kn = (k + 1u) % n;
            let d = p[kn] - p[k];
            let len = length(d);
            if (len > 1e-4) {
                let err = len - rest_len;
                let w_c = select(0.38, 0.49, err > 0.0);
                let corr = (d / len) * (err * w_c);
                p[k] += corr;
                p[kn] -= corr;
            }
        }

        // 2. Exact incompressible osmotic area projection
        var area2 = 0.0;
        var perim = 0.0;
        for (var k = 0u; k < n; k = k + 1u) {
            let kn = (k + 1u) % n;
            area2 += p[k].x * p[kn].y - p[kn].x * p[k].y;
            perim += length(p[kn] - p[k]);
        }
        let area = abs(area2) * 0.5;
        let orient = select(-1.0, 1.0, area2 >= 0.0);
        let d_nrm = clamp((target_a - area) / max(perim, 4.0), -0.35, 0.35) * 0.44;

        for (var k = 0u; k < n; k = k + 1u) {
            let km = (k + n - 1u) % n;
            let kp = (k + 1u) % n;
            let e_prev = p[k] - p[km];
            let e_next = p[kp] - p[k];
            let nrm = (vec2<f32>(e_prev.y, -e_prev.x) + vec2<f32>(e_next.y, -e_next.x)) * orient;
            let nl = length(nrm);
            if (nl > 1e-4) {
                p[k] += (nrm / nl) * d_nrm;
            }
        }
    }

    for (var k = 0u; k < n; k = k + 1u) {
        var mv = verts[base_v + k];
        let delta_p = p[k] - p_orig[k];
        mv.pos = wrap_patch(p_ref + p[k], sz);
        mv.vel = clamp(mv.vel + delta_p * (0.42 / max(params.dt, 0.01)), vec2<f32>(-35.0), vec2<f32>(35.0));
        verts[base_v + k] = mv;
    }
}
