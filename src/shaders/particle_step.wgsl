// Physically simulated sub-cellular molecules, organelles, cytoskeletal fibers & DNA strands.
// Zero hardcoded cell types: every visual & functional property emerges from real particle interactions.

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
@group(0) @binding(2) var<storage, read> verts: array<MembraneVert>;
@group(0) @binding(3) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(4) var<storage, read_write> part_alloc: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> alloc_cursors: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> vert_counts: array<u32>;
@group(0) @binding(7) var<storage, read> vert_items: array<u32>;
@group(0) @binding(8) var<storage, read> part_counts: array<u32>;
@group(0) @binding(9) var<storage, read> part_items: array<u32>;
@group(0) @binding(10) var<storage, read_write> vert_impulse: array<atomic<i32>>;
@group(0) @binding(11) var<storage, read_write> cell_counters: array<atomic<u32>>;
@group(0) @binding(12) var<storage, read> fluid_vel: array<vec4<f32>>;

fn sample_fluid(pos: vec2<f32>) -> vec2<f32> {
    let f = (pos / params.world_size) * f32(params.fluid_res) - vec2<f32>(0.5);
    let x0 = clamp(i32(floor(f.x)), 0, i32(params.fluid_res) - 1);
    let y0 = clamp(i32(floor(f.y)), 0, i32(params.fluid_res) - 1);
    let x1 = min(x0 + 1, i32(params.fluid_res) - 1);
    let y1 = min(y0 + 1, i32(params.fluid_res) - 1);
    let tx = clamp(f.x - f32(x0), 0.0, 1.0);
    let ty = clamp(f.y - f32(y0), 0.0, 1.0);
    let r = params.fluid_res;
    let v00 = fluid_vel[u32(y0) * r + u32(x0)].xy;
    let v10 = fluid_vel[u32(y0) * r + u32(x1)].xy;
    let v01 = fluid_vel[u32(y1) * r + u32(x0)].xy;
    let v11 = fluid_vel[u32(y1) * r + u32(x1)].xy;
    return mix(mix(v00, v10, tx), mix(v01, v11, tx), ty);
}

fn add_vert_impulse(vid: u32, f: vec2<f32>) {
    let ix = clamp(i32(f.x * 256.0), -4096, 4096);
    let iy = clamp(i32(f.y * 256.0), -4096, 4096);
    if (ix != 0) { atomicAdd(&vert_impulse[vid * 2u], ix); }
    if (iy != 0) { atomicAdd(&vert_impulse[vid * 2u + 1u], iy); }
}

// Lock-free 4-state allocation of a free particle slot (0 -> 2 = newly spawned)
fn try_spawn_atp(pos: vec2<f32>, vel: vec2<f32>, host: u32, z_off: f32, seed: u32) -> bool {
    let start = atomicAdd(&alloc_cursors[0], 13u) % MAX_PARTICLES;
    for (var probe = 0u; probe < 28u; probe = probe + 1u) {
        let slot = (start + probe * 37u) % MAX_PARTICLES;
        let res = atomicCompareExchangeWeak(&part_alloc[slot], 0u, 2u);
        if (res.exchanged) {
            var np: Particle;
            np.pos = pos;
            np.vel = vel;
            np.kind = KIND_ATP;
            np.host_cell = host;
            np.link_idx = INVALID_ID;
            np.flags = 0u;
            np.charge = 1.0;
            np.phase = rand01(seed) * TAU;
            np.z_offset = z_off;
            np.aux = 0.72;
            particles[slot] = np;
            return true;
        }
    }
    return false;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= MAX_PARTICLES) { return; }

    // Only process steady-state live particles (state == 1)
    if (atomicLoad(&part_alloc[pid]) != 1u) { return; }

    var p = particles[pid];
    if (p.kind == KIND_EMPTY) {
        atomicStore(&part_alloc[pid], 3u);
        return;
    }

    let seed = pid * 747796405u + params.tick * 2891336453u + 19u;
    let brownian_dir = vec2<f32>(rand_signed(seed), rand_signed(seed ^ 0x9E3779B9u));

    // =========================================================================
    // CASE A: FREE MOLECULE / DEBRIS IN OPEN PETRI DISH WATER
    // =========================================================================
    if (p.host_cell >= MAX_CELLS) {
        // Any stray ATP spilled into open water hydrolyzes quickly (pure energy, 0 carbon mass)
        if (p.kind == KIND_ATP) {
            p.charge -= 0.12;
            if (p.charge <= 0.0) {
                atomicStore(&part_alloc[pid], 3u);
                return;
            }
        }
        // Any stray organelle released into open water degrades into Organic Debris (mass 1 -> 1)
        if (p.kind >= KIND_PIGMENT) {
            p.kind = KIND_ORGANIC;
            p.link_idx = INVALID_ID;
        }

        let u_fluid = sample_fluid(p.pos);
        // Free molecules diffuse with Brownian motion + 2D water micro-currents
        let diff_str = select(3.6, 5.2, p.kind == KIND_MONOMER);
        var f = (u_fluid - p.vel) * 3.8 + brownian_dir * diff_str;

        // Interactive pipette: stir water vortex
        if (params.brush_mode == 1u) {
            let to_b = p.pos - params.brush_pos_rad_str.xy;
            let bd = length(to_b);
            let br = max(params.brush_pos_rad_str.z, 12.0);
            if (bd < br && bd > 1.0) {
                let tang = vec2<f32>(-to_b.y, to_b.x) / bd;
                f += tang * ((1.0 - bd / br) * params.brush_pos_rad_str.w * 24.0);
            }
        }

        // Check nearby membrane vertices for physical transmembrane uptake or outer bounce
        let gx0 = clamp(i32(floor((p.pos.x / params.world_size) * f32(params.grid_dim))), 0, i32(params.grid_dim) - 1);
        let gy0 = clamp(i32(floor((p.pos.y / params.world_size) * f32(params.grid_dim))), 0, i32(params.grid_dim) - 1);

        var imported = false;
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            if (imported) { break; }
            let gy = gy0 + dy;
            if (gy < 0 || gy >= i32(params.grid_dim)) { continue; }
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                if (imported) { break; }
                let gx = gx0 + dx;
                if (gx < 0 || gx >= i32(params.grid_dim)) { continue; }
                let b = u32(gy) * params.grid_dim + u32(gx);
                let cnt = min(vert_counts[b], BUCKET_CAP);
                for (var s = 0u; s < cnt; s = s + 1u) {
                    let vid = vert_items[b * BUCKET_CAP + s];
                    let mv = verts[vid];
                    if (mv.cell_id >= MAX_CELLS) { continue; }
                    let diff = p.pos - mv.pos;
                    let d2 = dot(diff, diff);
                    if (d2 > 36.0) { continue; }

                    let host_c = cells[mv.cell_id];
                    if (host_c.alive != 1u && host_c.alive != 2u) { continue; }

                    let internal_load = host_c.counts_b.y + host_c.counts_b.z;
                    let max_load = host_c.ring_n + 20u;
                    let is_pore = mv.pore_flag >= 0.5;
                    let softness = 1.0 - clamp(host_c.dna_mech.y, 0.15, 1.0);

                    // Subtle boundary-layer diffusion draw toward active transporter pores & phagocytic edges!
                    if (d2 > 14.0 && d2 < 36.0 && internal_load < max_load) {
                        let d = sqrt(d2);
                        let pull_w = select(0.5, 1.8, is_pore || (p.kind == KIND_ORGANIC && host_c.counts_a.y > 0u));
                        f -= (diff / d) * pull_w;
                    }

                    // Monomers enter readily through membrane transporter pores;
                    // Organic debris enters via soft phagocytic membranes or enzyme-active pores!
                    var uptake_prob = 0.0;
                    if (p.kind == KIND_MONOMER && internal_load < max_load) {
                        uptake_prob = select(0.20, 0.72, is_pore);
                    } else if (p.kind == KIND_ORGANIC && internal_load < max_load) {
                        let enz_drive = select(0.08, 0.62, host_c.counts_a.y > 0u);
                        uptake_prob = enz_drive * (0.55 + softness * 0.95) * select(0.75, 1.4, is_pore);
                    }

                    if (uptake_prob > 0.0 && d2 < 18.0 && rand01(seed ^ (vid * 17u)) < uptake_prob) {
                        // Physically pull molecule across the lipid bilayer into cytoplasm!
                        p.host_cell = mv.cell_id;
                        p.pos = mix(mv.pos, host_c.centroid, 0.24);
                        p.vel = host_c.vel;
                        imported = true;
                        break;
                    } else if (d2 < 6.2 && d2 > 1e-5) {
                        // Bounce off exterior membrane surface
                        let d = sqrt(d2);
                        f += (diff / d) * ((2.5 - d) * 10.0);
                    }
                }
            }
        }

        if (!imported) {
            // Mild free-particle steric spacing so organic clouds look natural and fluffy
            let b0 = pos_to_bucket(p.pos, params.world_size, params.grid_dim);
            let pcnt = min(part_counts[b0], BUCKET_CAP);
            for (var s = 0u; s < pcnt; s = s + 1u) {
                let opid = part_items[b0 * BUCKET_CAP + s];
                if (opid == pid) { continue; }
                let op = particles[opid];
                if (op.host_cell != INVALID_ID) { continue; }
                let diff = p.pos - op.pos;
                let d2 = dot(diff, diff);
                if (d2 > 1e-4 && d2 < 4.0) {
                    let d = sqrt(d2);
                    f += (diff / d) * ((2.0 - d) * 3.5);
                }
            }

            p.vel = p.vel + f * params.dt;
            let spd = length(p.vel);
            if (spd > 11.0) { p.vel *= (11.0 / spd); }
            let cl = clamp_inside_dish(p.pos + p.vel * params.dt, p.vel, 5.0, params);
            p.pos = cl.xy;
            p.vel = cl.zw;
        }

        particles[pid] = p;
        return;
    }

    // =========================================================================
    // CASE B: INTERNAL SUB-CELLULAR MACHINERY LIVING INSIDE A SOFT MEMBRANE
    // =========================================================================
    let cid = p.host_cell;
    let c = cells[cid];

    // If host cell ruptured/lysed, spill particle physically into the open Petri dish water!
    if (c.alive == 0u || c.alive == 3u) {
        p.host_cell = INVALID_ID;
        p.link_idx = INVALID_ID;
        if (p.kind == KIND_ATP) {
            atomicStore(&part_alloc[pid], 3u);
            return;
        }
        if (p.kind >= KIND_PIGMENT) {
            p.kind = KIND_ORGANIC; // Dead organelle becomes organic debris (exact mass 1 -> 1)
        }
        // Gentle outward lysis burst away from ruptured center
        let away = p.pos - c.centroid;
        let al = length(away);
        let burst = select(brownian_dir, away / al, al > 1e-3);
        p.vel = c.vel + burst * (1.8 + rand01(seed) * 2.4);
        particles[pid] = p;
        return;
    }

    let n = clamp(c.ring_n, 8u, MAX_VERTS);
    let base_v = cid * MAX_VERTS;
    let expr = normalize_expr(c.dna_expr);

    // 1. Cytoplasmic viscosity + Brownian thermal motion + real cytoskeletal cytoplasmic streaming (cyclosis!)
    let k_cyto_brown = select(2.2, 4.8, p.kind <= KIND_ATP);
    var force = (c.vel - p.vel) * 4.5 + brownian_dir * k_cyto_brown;

    if (c.counts_a.z > 0u && p.kind != KIND_FIBER) {
        let rel_c = p.pos - c.centroid;
        let rl = length(rel_c);
        let eq_r = max(sqrt(c.area / PI), 4.0);
        let r_frac = clamp(rl / eq_r, 0.0, 1.2);
        let stream_str = min(f32(c.counts_a.z) * 0.24, 1.8) * (0.45 + c.metabolic_flash * 0.8);
        // Fountain cyclosis: subtle forward flow in core, returning cortical circulation around inner rim!
        if (rl > 0.4) {
            let perp_pol = vec2<f32>(-c.polarity.y, c.polarity.x);
            let side_sign = select(-1.0, 1.0, dot(rel_c, perp_pol) >= 0.0);
            let tang = vec2<f32>(-rel_c.y, rel_c.x) / rl * side_sign;
            let fountain = mix(c.polarity, tang, smoothstep(0.28, 0.72, r_frac));
            force += fountain * stream_str;
        }
    }

    // 2. Local cytoplasmic neighborhood scan (steric packing + real chemical collisions!)
    let b0 = pos_to_bucket(p.pos, params.world_size, params.grid_dim);
    let gx0 = clamp(i32(floor((p.pos.x / params.world_size) * f32(params.grid_dim))), 0, i32(params.grid_dim) - 1);
    let gy0 = clamp(i32(floor((p.pos.y / params.world_size) * f32(params.grid_dim))), 0, i32(params.grid_dim) - 1);

    var found_atp_pid = INVALID_ID;
    var found_enzyme = false;
    var crowding = 0.0;

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        let gy = gy0 + dy;
        if (gy < 0 || gy >= i32(params.grid_dim)) { continue; }
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let gx = gx0 + dx;
            if (gx < 0 || gx >= i32(params.grid_dim)) { continue; }
            let b = u32(gy) * params.grid_dim + u32(gx);
            let cnt = min(part_counts[b], BUCKET_CAP);
            for (var s = 0u; s < cnt; s = s + 1u) {
                let opid = part_items[b * BUCKET_CAP + s];
                if (opid == pid) { continue; }
                let op = particles[opid];
                if (op.host_cell != cid) { continue; }

                let diff = p.pos - op.pos;
                let d2 = dot(diff, diff);
                if (d2 > 49.0 || d2 < 1e-5) { continue; }

                // Organelle-organelle steric crowding so internal machinery spreads realistically
                let min_sep = select(2.35, 1.35, p.kind <= KIND_ATP || op.kind <= KIND_ATP);
                if (d2 < min_sep * min_sep) {
                    let d = sqrt(d2);
                    force += (diff / d) * ((min_sep - d) * 6.5);
                    crowding += 1.0;
                }

                // Chemical collision detection inside cytoplasm
                if (op.kind == KIND_ATP && d2 < 36.0 && found_atp_pid == INVALID_ID) {
                    if (atomicLoad(&part_alloc[opid]) == 1u) {
                        found_atp_pid = opid;
                    }
                }
                if (op.kind == KIND_ENZYME && d2 < 42.0) {
                    found_enzyme = true;
                }
            }
        }
    }

    // 3. REAL PHYSICAL WORK BY EACH SUB-CELLULAR MACHINERY KIND
    // -------------------------------------------------------------------------
    if (p.kind == KIND_PIGMENT) {
        // Light-harvesting chlorophyll/thylakoid complex: absorbs dish light -> emits real ATP packets!
        let local_light = dish_light_at(p.pos, params);
        // Realistic optical self-shading when too many pigments pack tightly together
        let shade = 1.0 / (1.0 + crowding * 0.22 + f32(c.counts_a.x) * 0.025);
        p.charge += local_light * shade * 0.068;
        p.aux = clamp(0.45 + p.charge * 0.55, 0.35, 1.0);

        // Gently prefer outer cortical cytoplasm where light enters (realistic parietal distribution!)
        let from_c = p.pos - c.centroid;
        let fl = length(from_c);
        if (fl > 0.5 && fl < 12.0) {
            force += (from_c / fl) * 0.75;
        }

        if (p.charge >= 1.0 && c.counts_b.x < c.ring_n * 2u) {
            let emit_v = c.vel + brownian_dir * 3.5;
            if (try_spawn_atp(p.pos + brownian_dir * 0.6, emit_v, cid, p.z_offset, seed ^ 0x1234567u)) {
                p.charge = 0.0;
            } else {
                p.charge = 0.85;
            }
        }
    } else if (p.kind == KIND_ORGANIC) {
        // Engulfed organic fragment: digested on physical contact with an ENZYME -> MONOMER + ATP!
        let can_digest = found_enzyme || (c.counts_a.y > 0u && rand01(seed ^ 0x777u) < 0.085);
        if (can_digest) {
            p.kind = KIND_MONOMER; // Exact 1-to-1 carbon mass conservation!
            p.aux = 0.7;
            // Release chemical bond energy as 1-2 real ATP packets!
            let _ok1 = try_spawn_atp(p.pos + brownian_dir * 0.5, c.vel - brownian_dir * 2.5, cid, p.z_offset, seed ^ 0x555u);
            if (rand01(seed ^ 0x888u) < 0.65) {
                let _ok2 = try_spawn_atp(p.pos - brownian_dir * 0.5, c.vel + brownian_dir * 2.5, cid, p.z_offset, seed ^ 0x999u);
            }
        }
    } else if (p.kind == KIND_MONOMER) {
        // Internal carbon building block: meets a real ATP packet -> builds membrane OR new machinery!
        if (found_atp_pid != INVALID_ID && c.alive == 1u) {
            let roll = rand01(seed ^ 0x333u);
            if (roll < 0.36) {
                // Atomically consume that exact ATP packet (1 -> 3)
                let cas = atomicCompareExchangeWeak(&part_alloc[found_atp_pid], 1u, 3u);
                if (cas.exchanged) {
                    let n_total_org = c.counts_a.x + c.counts_a.y + c.counts_a.z + c.counts_a.w;
                    let target_org = u32(f32(n) * 0.92);

                    // Decide whether to incorporate monomer into membrane growth or internal machinery
                    let want_membrane = (n < MAX_VERTS - 1u) && (n_total_org >= target_org || rand01(seed ^ 0x444u) < 0.44);
                    if (want_membrane) {
                        // Commit exact 1-for-1 carbon transfer: MONOMER -> +1 membrane bead!
                        atomicAdd(&cell_counters[cid * CELL_COUNTERS_STRIDE + 8u], 1u);
                        atomicStore(&part_alloc[pid], 3u);
                        return;
                    } else {
                        // Synthesize a new sub-cellular organelle IN-PLACE according to continuous DNA!
                        let need_dna = (c.counts_a.w < 8u) || (c.ring_n >= u32(c.dna_mech.w) - 4u && c.counts_a.w < 12u);
                        let synth_r = rand01(seed ^ 0x666u);
                        if (need_dna && synth_r < 0.24) {
                            p.kind = KIND_DNA;
                            p.link_idx = INVALID_ID;
                            p.flags = select(0u, 1u, c.counts_a.w >= 6u);
                            p.aux = 0.85;
                        } else {
                            // Pure continuous weighted draw across Pigment / Enzyme / Fiber
                            let w_sum = expr.x + expr.y + expr.z;
                            let r_expr = rand01(seed ^ 0x7777u) * max(w_sum, 0.001);
                            if (r_expr < expr.x) {
                                p.kind = KIND_PIGMENT;
                                p.charge = 0.2;
                                p.aux = 0.7;
                            } else if (r_expr < expr.x + expr.y) {
                                p.kind = KIND_ENZYME;
                                p.aux = 0.75;
                            } else {
                                p.kind = KIND_FIBER;
                                p.link_idx = u32(rand01(seed ^ 0x8888u) * f32(n)) % n;
                                p.charge = 0.5;
                                p.aux = 0.8;
                            }
                        }
                    }
                }
            }
        }
    } else if (p.kind == KIND_ATP) {
        // Real energy carrier: diffuses fast, pays membrane maintenance, decays cleanly if unused
        p.charge -= 0.0028;
        if (p.charge <= 0.0) {
            atomicStore(&part_alloc[pid], 3u);
            return;
        }
        p.aux = clamp(0.4 + p.charge * 0.6, 0.2, 1.0);
    } else if (p.kind == KIND_ENZYME) {
        // Catabolic enzyme vesicle: gently patrols cytoplasm
        p.phase += params.dt * 2.0;
        p.aux = 0.72 + 0.18 * sin(p.phase);
    } else if (p.kind == KIND_FIBER) {
        // Cytoskeletal actin-myosin motor node: physically tethered to an inner membrane vertex!
        let k_tether = p.link_idx % n;
        let tv = verts[base_v + k_tether];
        let to_tether = tv.pos - p.pos;
        let tl = length(to_tether);

        // Recharge contractile stroke by grabbing a real nearby ATP packet!
        if (p.charge < 0.35 && found_atp_pid != INVALID_ID) {
            let cas = atomicCompareExchangeWeak(&part_alloc[found_atp_pid], 1u, 3u);
            if (cas.exchanged) {
                p.charge = min(p.charge + 1.0, 1.4);
            }
        }

        // Tether elastic spring keeps fiber anchored inside the cortical cortex near its membrane vertex
        let anchor_pt = tv.pos - tv.normal * 2.6;
        let to_anchor = anchor_pt - p.pos;
        force += to_anchor * 5.5;

        // When charged with real ATP, drive coherent peristaltic pseudopod waves along the flexing membrane!
        if (p.charge > 0.04) {
            p.phase += params.dt * 3.6;
            p.charge = max(0.0, p.charge - 0.0080);
            let align = dot(tv.normal, c.polarity);
            let wave = 0.58 + 0.42 * sin(f32(k_tether) * 0.55 - params.time * 3.4 + p.phase * 0.3);
            let softness = 1.25 - 0.55 * clamp(c.dna_mech.y, 0.15, 1.0);
            let stroke = align * wave * 5.2 * softness;
            let mem_push = tv.normal * stroke + c.polarity * (wave * 2.4 * softness);
            add_vert_impulse(base_v + k_tether, mem_push);
            // Equal-and-opposite cytoplasmic streaming recoil on the fiber itself!
            force -= mem_push * 0.28;
            p.aux = clamp(0.55 + abs(wave) * 0.45, 0.4, 1.0);
        } else {
            p.aux = 0.35;
        }
    } else if (p.kind == KIND_DNA) {
        // Real coiled DNA chromatin strand: gently stays near cell core, separates into two lobes during mitosis!
        var core_target = c.centroid;
        if (c.alive == 2u) {
            // Pull strand copy 0 and strand copy 1 toward the two opposite daughter lobes!
            let pa = verts[base_v + c.pinch_a].pos;
            let pb = verts[base_v + c.pinch_b].pos;
            let neck = pb - pa;
            let nl = length(neck);
            let sep_dir = select(vec2<f32>(1.0, 0.0), vec2<f32>(-neck.y, neck.x) / nl, nl > 1e-3);
            let side = select(-1.0, 1.0, (p.flags & 1u) != 0u);
            core_target = c.centroid + sep_dir * (side * (3.5 + c.pinch_t * 6.0));
        }
        let to_core = core_target - p.pos;
        force += to_core * 1.45;

        // Polymer backbone spring to next DNA bead in the same cell's chromatin strand
        if (p.link_idx < MAX_PARTICLES) {
            let np = particles[p.link_idx];
            if (np.kind == KIND_DNA && np.host_cell == cid && np.flags == p.flags) {
                let dlink = np.pos - p.pos;
                let dl = length(dlink);
                if (dl > 1e-4) {
                    let rest_dna = 2.0;
                    force += (dlink / dl) * ((dl - rest_dna) * 7.5);
                }
            }
        }
        p.aux = 0.85;
    }

    // 4. Integrate velocity & position
    p.vel = p.vel + force * params.dt;
    let max_v = select(8.5, 13.0, p.kind == KIND_ATP);
    let spd = length(p.vel);
    if (spd > max_v) { p.vel *= (max_v / spd); }
    p.pos = p.pos + p.vel * params.dt;

    // 5. EXACT POLYGON MEMBRANE CONTAINMENT + GAP-JUNCTION TRANSFER + MEMBRANE ATP CREDIT
    var inside = false;
    var min_d2 = 1e9;
    var best_q = p.pos;
    var best_k = 0u;

    for (var k = 0u; k < n; k = k + 1u) {
        let kn = (k + 1u) % n;
        let a = verts[base_v + k].pos;
        let b_pt = verts[base_v + kn].pos;

        // Exact ray-casting winding test
        if (((a.y > p.pos.y) != (b_pt.y > p.pos.y)) &&
            (p.pos.x < (b_pt.x - a.x) * (p.pos.y - a.y) / ((b_pt.y - a.y) + 1e-6) + a.x)) {
            inside = !inside;
        }

        // Nearest point on segment (a, b_pt)
        let ab = b_pt - a;
        let ab2 = dot(ab, ab);
        var t = 0.0;
        if (ab2 > 1e-6) {
            t = clamp(dot(p.pos - a, ab) / ab2, 0.0, 1.0);
        }
        let q = a + ab * t;
        let d2 = dot(p.pos - q, p.pos - q);
        if (d2 < min_d2) {
            min_d2 = d2;
            best_q = q;
            best_k = k;
        }
    }

    let min_d = sqrt(min_d2);
    let kn_best = (best_k + 1u) % n;
    let v_best = verts[base_v + best_k];
    let n_out = v_best.normal;

    if (!inside || min_d < 1.35) {
        // Real physical ATP delivery to the membrane when ATP collides with the inner bilayer!
        if (p.kind == KIND_ATP) {
            // Check emergent intercellular gap-junction sharing first!
            if (v_best.adhesion_partner != INVALID_ID && c.dna_behav.z > 0.25 && rand01(seed ^ 0xBABAu) < c.dna_behav.z * 0.45) {
                let partner_v = verts[v_best.adhesion_partner];
                let ncid = partner_v.cell_id;
                if (ncid < MAX_CELLS && ncid != cid) {
                    let nc = cells[ncid];
                    if ((nc.alive == 1u || nc.alive == 2u) && nc.counts_b.x + 1u < c.counts_b.x) {
                        // Hop physically across the docked cadherin gap-junction into neighbor cell!
                        p.host_cell = ncid;
                        p.pos = mix(partner_v.pos, nc.centroid, 0.25);
                        p.vel = nc.vel;
                        particles[pid] = p;
                        return;
                    }
                }
            }
            // Otherwise donate ATP energy to repair/maintain this cell's membrane integrity!
            if (c.integrity < 0.94 && rand01(seed ^ 0xDADAu) < 0.42) {
                let credit = u32(clamp(p.charge * 1000.0, 200.0, 1000.0));
                atomicAdd(&cell_counters[cid * CELL_COUNTERS_STRIDE + 10u], credit);
                atomicStore(&part_alloc[pid], 3u);
                return;
            }
        }

        // Emergent gap-junction sharing of surplus MONOMER between adhered multicellular neighbors!
        if (p.kind == KIND_MONOMER && v_best.adhesion_partner != INVALID_ID && c.dna_behav.z > 0.3) {
            let partner_v = verts[v_best.adhesion_partner];
            let ncid = partner_v.cell_id;
            if (ncid < MAX_CELLS && ncid != cid) {
                let nc = cells[ncid];
                if ((nc.alive == 1u || nc.alive == 2u) && nc.counts_b.y + 2u < c.counts_b.y && rand01(seed ^ 0xCAFEu) < 0.25) {
                    p.host_cell = ncid;
                    p.pos = mix(partner_v.pos, nc.centroid, 0.25);
                    p.vel = nc.vel;
                    particles[pid] = p;
                    return;
                }
            }
        }

        // Push particle smoothly back inside the membrane & impart real internal pressure to membrane vertices
        let safe_inset = 1.45;
        if (!inside) {
            // Pull back gently toward interior side of nearest edge (fallback toward centroid if pinched)
            let to_c = c.centroid - best_q;
            let tcl = length(to_c);
            let inward = select(-n_out, to_c / tcl, tcl > 0.5);
            p.pos = best_q + inward * safe_inset;
            p.vel = p.vel * 0.4 + inward * 1.4;
            add_vert_impulse(base_v + best_k, -inward * 0.45);
            add_vert_impulse(base_v + kn_best, -inward * 0.45);
        } else {
            let push = (safe_inset - min_d);
            p.pos -= n_out * (push * 0.55);
            let vn = dot(p.vel, n_out);
            if (vn > 0.0) {
                p.vel -= n_out * (1.35 * vn);
            }
            add_vert_impulse(base_v + best_k, n_out * (push * 0.35));
            add_vert_impulse(base_v + kn_best, n_out * (push * 0.35));
        }
    }

    particles[pid] = p;
}
