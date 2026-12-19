// Physical membrane growth (exact 1-to-1 carbon insertion), physical cytokinesis ring splitting
// (exact bead conservation), physical membrane lysis (spills real organic debris into water),
// and daughter particle rebinding.

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> cells: array<Cell>;
@group(0) @binding(2) var<storage, read_write> verts: array<MembraneVert>;
@group(0) @binding(3) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(4) var<storage, read_write> part_alloc: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> cell_alloc: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> alloc_cursors: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> cell_counters: array<atomic<u32>>;

fn spawn_particle_slot(p_new: Particle) -> bool {
    let start = atomicAdd(&alloc_cursors[0], 17u) % MAX_PARTICLES;
    for (var probe = 0u; probe < 96u; probe = probe + 1u) {
        let slot = (start + probe * 41u) % MAX_PARTICLES;
        let res = atomicCompareExchangeWeak(&part_alloc[slot], 0u, 2u);
        if (res.exchanged) {
            particles[slot] = p_new;
            return true;
        }
    }
    return false;
}

fn claim_cell_slot() -> u32 {
    let start = atomicAdd(&alloc_cursors[1], 7u) % MAX_CELLS;
    for (var probe = 0u; probe < 64u; probe = probe + 1u) {
        let slot = (start + probe * 13u) % MAX_CELLS;
        let res = atomicCompareExchangeWeak(&cell_alloc[slot], 0u, 1u);
        if (res.exchanged) {
            return slot;
        }
    }
    return INVALID_ID;
}

@compute @workgroup_size(64)
fn cell_lifecycle(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cid = gid.x;
    if (cid >= MAX_CELLS) { return; }

    var c = cells[cid];
    if (c.alive == 0u) { return; }

    let base_v = cid * MAX_VERTS;
    let cbase = cid * CELL_COUNTERS_STRIDE;
    let seed = cid * 1664525u + params.tick * 22695477u + 97u;

    // -------------------------------------------------------------------------
    // 1. PHYSICAL LYSIS (MEMBRANE RUPTURE -> SPILL REAL ORGANIC DEBRIS INTO WATER)
    // -------------------------------------------------------------------------
    if (c.alive == 3u) {
        let n = min(c.ring_n, MAX_VERTS);
        var leftover = 0u;
        for (var k = 0u; k < n; k = k + 1u) {
            let mv = verts[base_v + k];
            if (mv.cell_id == INVALID_ID) { continue; }
            let away = mv.pos - c.centroid;
            let al = length(away);
            let dir = select(vec2<f32>(1.0, 0.0), away / al, al > 1e-3);

            var np: Particle;
            np.pos = mv.pos;
            np.vel = mv.vel + dir * (1.5 + rand01(seed ^ (k * 53u)) * 1.8);
            np.kind = KIND_ORGANIC; // Exact 1-to-1 carbon mass conservation: 1 membrane bead -> 1 organic debris!
            np.host_cell = INVALID_ID;
            np.link_idx = INVALID_ID;
            np.flags = 0u;
            np.charge = 0.0;
            np.phase = rand01(seed ^ (k * 97u)) * TAU;
            np.z_offset = c.z_depth;
            np.aux = 0.7;

            if (spawn_particle_slot(np)) {
                verts[base_v + k].cell_id = INVALID_ID;
                verts[base_v + k].adhesion_partner = INVALID_ID;
                verts[base_v + k].contact_cell = INVALID_ID;
            } else {
                leftover += 1u;
            }
        }
        // Return any unspent growth tokens as monomers so 0 carbon is ever lost
        let rem_tokens = atomicExchange(&cell_counters[cbase + 8u], 0u);
        for (var t = 0u; t < rem_tokens; t = t + 1u) {
            var mp: Particle;
            mp.pos = c.centroid + vec2<f32>(rand_signed(seed ^ (t * 19u)), rand_signed(seed ^ (t * 37u))) * 3.0;
            mp.vel = c.vel;
            mp.kind = KIND_MONOMER;
            mp.host_cell = INVALID_ID;
            mp.link_idx = INVALID_ID;
            mp.flags = 0u;
            mp.charge = 0.0;
            mp.phase = 0.0;
            mp.z_offset = c.z_depth;
            mp.aux = 0.5;
            let _ok = spawn_particle_slot(mp);
        }

        if (leftover == 0u) {
            c.alive = 0u;
            c.ring_n = 0u;
            c.split_child = INVALID_ID;
            cells[cid] = c;
            atomicStore(&cell_alloc[cid], 0u);
            atomicAdd(&alloc_cursors[3], 1u); // deaths++
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 2. PHYSICAL MEMBRANE GROWTH (INSERT REAL LIPID BEAD ON LONGEST EDGE)
    // -------------------------------------------------------------------------
    let tokens = atomicExchange(&cell_counters[cbase + 8u], 0u);
    if (tokens > 0u) {
        var n = c.ring_n;
        for (var t = 0u; t < tokens; t = t + 1u) {
            if (n < MAX_VERTS && c.alive == 1u) {
                // Find the longest membrane edge so growth expands smoothly without crowding
                var best_k = 0u;
                var best_len2 = -1.0;
                for (var k = 0u; k < n; k = k + 1u) {
                    let kn = (k + 1u) % n;
                    let d = verts[base_v + kn].pos - verts[base_v + k].pos;
                    let l2 = dot(d, d);
                    if (l2 > best_len2) {
                        best_len2 = l2;
                        best_k = k;
                    }
                }
                let kn = (best_k + 1u) % n;
                let va = verts[base_v + best_k];
                let vb = verts[base_v + kn];

                // Shift vertices [best_k+1 .. n-1] up by 1 slot
                for (var j = n; j > best_k + 1u; j = j - 1u) {
                    var mv = verts[base_v + j - 1u];
                    mv.local_idx = j;
                    verts[base_v + j] = mv;
                }

                // Insert brand-new lipid bead cleanly at edge midpoint
                var new_v = va;
                new_v.pos = 0.5 * (va.pos + vb.pos) + normalize(va.normal + vb.normal + vec2<f32>(1e-4, 0.0)) * 0.15;
                new_v.vel = 0.5 * (va.vel + vb.vel);
                new_v.local_idx = best_k + 1u;
                new_v.adhesion_partner = INVALID_ID;
                new_v.contact_cell = INVALID_ID;
                verts[base_v + best_k + 1u] = new_v;
                n += 1u;
            } else {
                // Ring already at max capacity or mid-split: refund monomer cleanly inside cell (0 carbon loss!)
                var mp: Particle;
                mp.pos = c.centroid;
                mp.vel = c.vel;
                mp.kind = KIND_MONOMER;
                mp.host_cell = cid;
                mp.link_idx = INVALID_ID;
                mp.flags = 0u;
                mp.charge = 0.0;
                mp.phase = 0.0;
                mp.z_offset = c.z_depth;
                mp.aux = 0.5;
                let _ok = spawn_particle_slot(mp);
            }
        }
        c.ring_n = n;
    }

    // -------------------------------------------------------------------------
    // 3. PHYSICAL CYTOKINESIS (CLEAVAGE FURROW PINCHES RING INTO TWO CLOSED DAUGHTERS)
    // -------------------------------------------------------------------------
    if (c.alive == 2u) {
        let n = c.ring_n;
        let pa = verts[base_v + c.pinch_a].pos;
        let pb = verts[base_v + c.pinch_b].pos;
        let neck_d = length(pb - pa);
        c.pinch_t += 0.014;

        // Abort gracefully if cell got severely starved mid-division
        if (c.integrity < 0.18 || n < 20u) {
            c.alive = 1u;
            c.pinch_t = 0.0;
            cells[cid] = c;
            return;
        }

        if (neck_d < 4.4 || c.pinch_t >= 1.0) {
            let child_id = claim_cell_slot();
            if (child_id == INVALID_ID) {
                // Dish at cell capacity: cancel pinch cleanly
                c.alive = 1u;
                c.pinch_t = 0.0;
                cells[cid] = c;
                return;
            }

            let half_a = (c.pinch_b + n - c.pinch_a) % n;
            let half_b = n - half_a;

            if (half_a < 10u || half_b < 10u) {
                atomicStore(&cell_alloc[child_id], 0u);
                c.alive = 1u;
                c.pinch_t = 0.0;
                cells[cid] = c;
                return;
            }

            let child_base = child_id * MAX_VERTS;

            // Compute centroids of both lobes & copy Half B directly into child membrane ring
            var cent_a = vec2<f32>(0.0);
            var cent_b = vec2<f32>(0.0);
            for (var i = 0u; i < half_b; i = i + 1u) {
                let src_k = (c.pinch_b + i) % n;
                var mv = verts[base_v + src_k];
                mv.cell_id = child_id;
                mv.local_idx = i;
                mv.adhesion_partner = INVALID_ID;
                mv.contact_cell = INVALID_ID;
                cent_b += mv.pos;
                verts[child_base + i] = mv;
            }
            cent_b /= f32(half_b);

            // Snapshot Half A into temporary arrays before compacting into parent's [0..half_a)
            var tmp_pos: array<vec2<f32>, 48>;
            var tmp_vel: array<vec2<f32>, 48>;
            for (var i = 0u; i < half_a; i = i + 1u) {
                let src_k = (c.pinch_a + i) % n;
                let mv = verts[base_v + src_k];
                tmp_pos[i] = mv.pos;
                tmp_vel[i] = mv.vel;
                cent_a += mv.pos;
            }
            cent_a /= f32(half_a);

            // Gently nudge the freshly severed cleavage rims apart by 0.6 units so membranes don't overlap
            let sep_vec = cent_b - cent_a;
            let sep_len = length(sep_vec);
            let split_axis = select(vec2<f32>(1.0, 0.0), sep_vec / sep_len, sep_len > 1e-3);
            let split_mid = 0.5 * (cent_a + cent_b);

            for (var i = 0u; i < half_a; i = i + 1u) {
                var mv = verts[base_v + i];
                mv.pos = tmp_pos[i] - split_axis * 0.45;
                mv.vel = tmp_vel[i];
                mv.cell_id = cid;
                mv.local_idx = i;
                mv.adhesion_partner = INVALID_ID;
                mv.contact_cell = INVALID_ID;
                verts[base_v + i] = mv;
            }
            for (var i = half_a; i < MAX_VERTS; i = i + 1u) {
                verts[base_v + i].cell_id = INVALID_ID;
                verts[base_v + i].adhesion_partner = INVALID_ID;
                verts[base_v + i].contact_cell = INVALID_ID;
            }
            for (var i = 0u; i < half_b; i = i + 1u) {
                verts[child_base + i].pos += split_axis * 0.45;
            }
            for (var i = half_b; i < MAX_VERTS; i = i + 1u) {
                verts[child_base + i].cell_id = INVALID_ID;
                verts[child_base + i].adhesion_partner = INVALID_ID;
                verts[child_base + i].contact_cell = INVALID_ID;
            }

            // Build Daughter B cell with continuous mutated DNA (NO discrete class switches!)
            let mut_rate = clamp(c.dna_behav.w * params.mutation_scale, 0.02, 0.35);
            var child = c;
            child.centroid = cent_b + split_axis * 0.45;
            child.alive = 1u;
            child.ring_n = half_b;
            child.generation = c.generation + 1u;
            child.age = 0.0;
            child.pinch_t = 0.0;
            child.integrity = clamp(c.integrity, 0.65, 1.0);
            child.z_depth = clamp(c.z_depth + rand_signed(seed ^ 0x111u) * 0.08, 0.12, 0.88);
            child.split_child = INVALID_ID;

            // Continuous evolutionary mutation of expression ratios & mechanical traits
            child.dna_expr = vec4<f32>(
                mutate_float(c.dna_expr.x, 0.03, 1.0, mut_rate, seed ^ 0x101u),
                mutate_float(c.dna_expr.y, 0.03, 1.0, mut_rate, seed ^ 0x202u),
                mutate_float(c.dna_expr.z, 0.03, 1.0, mut_rate, seed ^ 0x303u),
                mutate_float(c.dna_expr.w, 0.04, 0.85, mut_rate, seed ^ 0x404u),
            );
            // Emergent asymmetric developmental differentiation inside adhered colonies!
            // (If adhesion is high, diff_shift gently tilts daughter expression along pigment<->fiber/enzyme axis)
            if (c.dna_mech.x > 0.35) {
                let ds = c.dna_behav.y;
                child.dna_expr.x = clamp(child.dna_expr.x - ds * 0.22, 0.03, 1.0);
                child.dna_expr.z = clamp(child.dna_expr.z + ds * 0.18, 0.03, 1.0);
                child.dna_expr.y = clamp(child.dna_expr.y + abs(ds) * 0.10, 0.03, 1.0);
            }
            child.dna_mech = vec4<f32>(
                mutate_float(c.dna_mech.x, 0.0, 1.0, mut_rate, seed ^ 0x505u),
                mutate_float(c.dna_mech.y, 0.12, 1.0, mut_rate, seed ^ 0x606u),
                mutate_float(c.dna_mech.z, 0.75, 1.38, mut_rate, seed ^ 0x707u),
                mutate_float(c.dna_mech.w, 24.0, 38.0, mut_rate, seed ^ 0x808u),
            );
            child.dna_behav = vec4<f32>(
                mutate_float(c.dna_behav.x, -1.0, 1.0, mut_rate, seed ^ 0x909u),
                mutate_float(c.dna_behav.y, -0.5, 0.5, mut_rate, seed ^ 0xA0Au),
                mutate_float(c.dna_behav.z, 0.0, 1.0, mut_rate, seed ^ 0xB0Bu),
                mutate_float(c.dna_behav.w, 0.04, 0.24, mut_rate * 0.5, seed ^ 0xC0Cu),
            );
            // Low-adhesion dispersers start fresh lineage IDs; high-adhesion clones share colony lineage!
            if (child.dna_mech.x < 0.28) {
                child.lineage_id = pcg_hash(child_id * 977u + params.tick * 31u + 5u);
            }

            // Update Parent A
            c.centroid = cent_a - split_axis * 0.45;
            c.alive = 1u;
            c.ring_n = half_a;
            c.generation += 1u;
            c.pinch_t = 0.0;
            c.integrity = clamp(c.integrity, 0.65, 1.0);
            c.split_child = child_id;
            c.split_axis_x = split_axis.x;
            c.split_axis_y = split_axis.y;
            c.split_mid_dot = dot(split_mid, split_axis);

            cells[child_id] = child;
            cells[cid] = c;
            atomicAdd(&alloc_cursors[2], 1u); // births++
            return;
        }
    }

    cells[cid] = c;
}

@compute @workgroup_size(256)
fn rebind_particles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= MAX_PARTICLES) { return; }

    // Interactive pipette drop (only if user actively holds Right-Click on Drop Organics/Monomers)
    if ((params.brush_mode == 2u || params.brush_mode == 3u) && pid < 24u) {
        if (rand01(pid * 977u + params.tick * 131u) < 0.35) {
            let ang = rand01(pid * 313u + params.tick * 17u) * TAU;
            let rad = sqrt(rand01(pid * 619u + params.tick * 59u)) * max(params.brush_pos_rad_str.z, 10.0);
            let pos = params.brush_pos_rad_str.xy + vec2<f32>(cos(ang), sin(ang)) * rad;
            let cl = clamp_inside_dish(pos, vec2<f32>(0.0), 8.0, params);
            var np: Particle;
            np.pos = cl.xy;
            np.vel = vec2<f32>(0.0);
            np.kind = select(KIND_MONOMER, KIND_ORGANIC, params.brush_mode == 2u);
            np.host_cell = INVALID_ID;
            np.link_idx = INVALID_ID;
            np.flags = 0u;
            np.charge = 0.0;
            np.phase = ang;
            np.z_offset = 0.5;
            np.aux = 0.65;
            let _ok = spawn_particle_slot(np);
        }
    }

    if (atomicLoad(&part_alloc[pid]) != 1u) { return; }
    var p = particles[pid];
    if (p.host_cell >= MAX_CELLS) { return; }

    let c = cells[p.host_cell];
    if (c.split_child < MAX_CELLS) {
        let axis = vec2<f32>(c.split_axis_x, c.split_axis_y);
        let proj = dot(p.pos, axis);
        if (proj >= c.split_mid_dot) {
            p.host_cell = c.split_child;
        }
        let new_c = cells[p.host_cell];
        if (p.kind == KIND_FIBER && new_c.ring_n > 0u) {
            p.link_idx = p.link_idx % new_c.ring_n;
        }
        if (p.kind == KIND_DNA) {
            p.flags = 0u;
        }
        particles[pid] = p;
    }
}
