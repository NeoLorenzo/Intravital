# Primordial

A GPU-accelerated 2D **bottom-up sub-cellular soft-body life simulation** inside a **sealed circular borosilicate glass Petri dish**, rendered with pure-geometry **DIC (Differential Interference Contrast)**, **Real Darkfield**, and **Phase-Contrast** microscopy optics in **Rust + `wgpu`**.

![Real Darkfield Sub-Cellular Microscopy Close-up](docs/darkfield.png)

![DIC Brightfield Sub-Cellular Microscopy Close-up](docs/closeup.png)

![Full Sealed Borosilicate Glass Petri Dish (Macro DIC)](docs/macro.png)

**Zero hardcoded cell types. Zero fake painted shader textures.** Every cell is an actual **deformable elastic lipid-bilayer membrane ring** (`16–48` physically linked vertices with osmotic turgor pressure, bending stiffness, and vertex-to-edge soft contact) enclosing **tens of thousands of real physically simulated sub-cellular parts** — coiled DNA chromatin strands, light-harvesting pigment complexes, digestive enzyme vesicles, tethered actin-myosin contractile fibers, drifting ATP energy packets, and free environmental molecules coupled to a live **2D incompressible GPU micro-fluid field**.

## Performance & Conservation (RTX 4070 Laptop GPU, Vulkan)

- **4,000-tick closed-dish run (`49,152` membrane vertex capacity + `65,536` sub-cellular particles + `256×256` 7-iteration incompressible Stokes fluid):** `0.429 ms/tick` (**2,332 ticks/sec**)
- **Exact integer carbon conservation:** **`+0` (`0.00%`) drift** across 4,000 ticks (`37,174 → 37,174` total carbon atoms across 183 physical divisions and 28 membrane lyses)
- **Emergent multicellularity:** `415` soft-body cells (`68.9%` adhered into flexing multicellular clusters docked by physical cadherin bridges sharing real ATP & monomer packets)

## Architecture (Sub-Cellular Soft-Body Physics & Pure-Geometry Optics)

- **Deformable Lipid-Bilayer Soft Bodies (No Rigid Circles):**
  - Each cell's membrane is a closed polygon of physically simulated lipid beads driven by Hookean edge springs, 3-point bending stiffness, exact shoelace-area osmotic turgor pressure, intra-cell self-avoidance, and exact vertex-to-neighbor-edge contact flattening.
  - Rendered via mitered smooth **Catmull-Rom cubic spline** ribbons with active transporter pores and physical intercellular cadherin cross-bridges.
- **100% Real Simulated Internal Machinery (No Fake Shader Textures):**
  - **DNA Chromatin Strands (`KIND_DNA`):** Flexible linked polymer chains floating inside each cell that duplicate and separate to opposite poles during mitosis.
  - **Light-Harvesting Complexes (`KIND_PIGMENT`):** Translucent olive thylakoid granules that absorb condenser light and physically emit **ATP packets** right at their position.
  - **Catabolic Enzyme Vesicles (`KIND_ENZYME`):** Warm amber vesicles that physically collide with engulfed **Organic Debris** and digest it into reusable **Carbon Monomers** + **ATP**.
  - **Cytoskeletal Actin-Myosin Fibers (`KIND_FIBER`):** Tethered directly to inner membrane vertices; consume drifting **ATP packets** to pull/push the flexing membrane, creating real pseudopods, crawling, and fluid wakes.
  - **ATP Packets (`KIND_ATP`):** Real mobile energy carriers diffusing through cytoplasm, powering biosynthesis/fibers/membrane repair, and physically crossing docked cadherin gap-junctions into neighbor cells.
- **Physical Growth, Cytokinesis & Lysis (Exact 1-for-1 Carbon Accounting):**
  - Absorbed `MONOMER` + `ATP` either inserts a brand-new lipid bead onto the longest membrane edge or synthesizes a new organelle in-place according to continuous evolving DNA expression weights.
  - At division size, a real contractile cleavage furrow pinches opposite membrane vertices (following Hertwig's rule perpendicular to the long axis) until the ring splits cleanly into two closed daughter rings with zero bead loss.
  - Starved cells rupture (`lysis`), releasing every membrane bead and internal organelle back into the Petri dish water as real drifting **Organic Debris** clouds.
- **4 Pure-Geometry Optical Lenses (`1–4`):**
  - `1: DIC Brightfield` · `2: Real Optical Darkfield` · `3: Phase-Contrast` · `4: 2D Micro-Fluid Currents & Vorticity`

## Running

```bash
cargo run --release
```

### Controls
- **Left-Mouse Drag:** Pan microscope slide
- **Scroll Wheel:** Full zoom (entire sealed circular Petri dish down to individual ATP sparks & actin tethers)
- **Click Cell:** Inspect its live physical sub-cellular inventory & continuous evolved DNA profile
- **Right-Mouse Drag:** Micro-Pipette (*Stir Fluid*, *Drop Organics*, *Drop Monomers*, *Lamp Spotlight*)
- **1–4:** Switch Optical Lens · **Space:** Pause/Play · **H:** Toggle HUD

### Headless GPU Benchmark & Optical Capture

```bash
cargo run --release -- --bench 4000 --initial 260 --screenshot docs/macro.png --closeup docs/closeup.png --darkfield docs/darkfield.png
```

## License

MIT
