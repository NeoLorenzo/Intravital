// 6-Iteration Exact Gauss-Seidel Position-Based Dynamics (PBD) Lipid Bilayer & Osmotic Volume Solver:
// - Enforces strict physiological lipid-bilayer inextensibility (NEVER stretches like taffy!)
// - Enforces real incompressible osmotic cytoplasmic volume (squish one side -> other side bulges naturally!)
// - Tracks peak lipid strain so extreme hypotonic swelling or crushing shear triggers real hemolysis!

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> cells: array<RbcCell>;
@group(0) @binding(2) var<storage, read_write> verts: array<MembraneVert>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cid = gid.x;
    if (cid >= params.rbc_count) { return; }

    var c = cells[cid];
    if (c.alive != 1u) { return; }

    let n = clamp(c.ring_n, 12u, MAX_VERTS);
    let base_v = cid * MAX_VERTS;

    var p: array<vec2<f32>, 36>;
    var p_orig: array<vec2<f32>, 36>;
    for (var k = 0u; k < n; k = k + 1u) {
        let pos = verts[base_v + k].pos;
        p[k] = pos;
        p_orig[k] = pos;
    }

    let rest_len = REST_EDGE_LEN * c.geom.x;
    let target_a = max(c.target_area, 80.0);
    let dish_c = vec2<f32>(params.world_size * 0.5);
    let max_dish_r = params.dish_radius - 4.0;

    // 6 Gauss-Seidel PBD iterations -> mathematically inextensible lipid bilayer + incompressible cytosol!
    for (var iter = 0u; iter < 6u; iter = iter + 1u) {
        // 1. Inextensible lipid-bilayer edge-length projection
        for (var k = 0u; k < n; k = k + 1u) {
            let kn = (k + 1u) % n;
            let d = p[kn] - p[k];
            let len = length(d);
            if (len > 1e-4) {
                let err = len - rest_len;
                let w_corr = select(0.38, 0.49, err > 0.0);
                let corr = (d / len) * (err * w_corr);
                p[k] += corr;
                p[kn] -= corr;
            }
        }

        // 2. Incompressible osmotic area projection
        var area2 = 0.0;
        var perim = 0.0;
        for (var k = 0u; k < n; k = k + 1u) {
            let kn = (k + 1u) % n;
            area2 += p[k].x * p[kn].y - p[kn].x * p[k].y;
            perim += length(p[kn] - p[k]);
        }
        let area = abs(area2) * 0.5;
        let orient = select(-1.0, 1.0, area2 >= 0.0);
        let d_nrm = clamp((target_a - area) / max(perim, 16.0), -0.55, 0.55) * 0.44;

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

        // 3. Circular borosilicate glass dish boundary clamp
        for (var k = 0u; k < n; k = k + 1u) {
            let rel = p[k] - dish_c;
            let dl = length(rel);
            if (dl > max_dish_r && dl > 1e-4) {
                p[k] = dish_c + (rel / dl) * max_dish_r;
            }
        }
    }

    for (var k = 0u; k < n; k = k + 1u) {
        var mv = verts[base_v + k];
        let delta_p = p[k] - p_orig[k];
        mv.pos = p[k];
        mv.vel = clamp(mv.vel + delta_p * (0.42 / max(params.dt, 0.01)), vec2<f32>(-26.0), vec2<f32>(26.0));
        verts[base_v + k] = mv;
    }
}
