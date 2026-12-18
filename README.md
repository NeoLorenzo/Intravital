# Primordial

A GPU-accelerated 2D emergent cellular life & multicellular morphogenesis simulation inside a **sealed circular borosilicate glass Petri dish**, rendered with real **DIC (Differential Interference Contrast)**, **Phase-Contrast**, and **Optical Darkfield** microscopy optics in **Rust + `wgpu`**.

![DIC Optical Microscopy Close-up](docs/closeup.png)

![Real Darkfield Microscopy Close-up](docs/darkfield.png)

![Full Sealed Glass Petri Dish (DIC Brightfield)](docs/macro.png)

Every cell carries a compact **4-mode developmental DNA program** inside a closed physical and chemical Petri dish. **Light is the only external input** — total carbon/matter inside the glass dish is strictly conserved and cycles continuously between **Inorganic Minerals (CO₂)**, **Living Biomass**, and **Organic Detritus**, coupled to a live **2D GPU micro-fluid velocity field**.

## Performance (RTX 4070 Laptop GPU, Vulkan)

- **Open-water multicellular dish (3k–6k cells + 256×256 2D micro-fluid + 512×512 closed-mass advection/diffusion):** `0.30 ms/tick` (**3,308 ticks/sec**)
- **Dense multicellular ecosystem (19k live cells + 12,300+ tissue bonds + fluid + chemistry):** `0.55 ms/tick` (**1,826 ticks/sec**)

## Architecture (Phase 3 — Optical Microscopy, Developmental Body Plans & Micro-Fluid)

- **Photorealistic Optical Microscope Renderer (3-Pass GPU G-Buffer):**
  - **Additive 3D Optical Phase-Thickness Splatting:** Smoothly fuses bonded multicellular tissues and translucent whipping flagella into continuous refractive liquid-glass bodies.
  - **Hardware Depth-Buffer Voronoi Cell Partitioning:** Renders exact flat polygonal plant/epithelial cell walls where bonded cells press together — zero overlapping Venn-diagram circles.
  - **4 Real Optical Lenses:** `1: DIC Brightfield` (Nomarski 3D relief shading in illuminated water), `2: Phase-Contrast` (authentic phase halos & dark refractive organelles), `3: Real Darkfield` (silvery translucent edge scatter, no neon), `4: 2D Fluid Wake & Chemistry` (live micro-vortices + minerals + organic floc).
- **5 Discrete Strictly Specialized Cell Types (4-Mode Developmental State Machine in DNA):**
  - **Photocyte:** Packed with irregular olive chloroplast granules; turns Light + Minerals into Biomass, *cannot swim*.
  - **Flagellocyte:** Sleek teardrop swimmer with whipping rear flagellum & bacterial run-and-tumble chemotaxis; *cannot photosynthesize* (must be fed through vascular gap junctions!).
  - **Myocyte:** Striated contractile muscle hinge that rhythmically pulses bond rest-lengths and bends chained tissue in peristaltic waves.
  - **Decomposer:** Soft amoeboid saprotroph with pseudopods and digestive vacuoles that recycles dead Organic Detritus back into Inorganic Minerals.
  - **Stem / Germ Cell:** Large translucent reproductive mother cell with asymmetric nucleus that builds clonal multicellular body plans and buds mutated dispersal spores.
- **2D GPU Micro-Fluid Solver (`256 × 256`):**
  - Swimming flagella and flexing muscles inject opposite momentum jets (Newton's 3rd law), creating swirling micro-vortices that gently pull nearby cells and advect dissolved organic plumes.
- **Strict Sealed-Dish Conservation of Matter:**
  - Circular reflective glass Petri dish (`R = 960`) with zero toroidal wrapping, zero infinite nutrient wells, and zero magic evaporation.

## Running

```bash
cargo run --release
```

### Controls
- **Left-Mouse Drag:** Pan microscope slide
- **Scroll Wheel:** Full zoom (entire circular glass Petri dish down to individual chloroplasts & flagella)
- **Click Cell:** Highlight full organism & inspect its 4-mode developmental DNA program
- **Right-Mouse Drag:** Micro-Tool (*Stir Water Vortex*, *Drop Organics*, *Drop Minerals*, *Lamp Spotlight*)
- **1–4:** Switch Optical Lens (*DIC*, *Phase-Contrast*, *Darkfield*, *Fluid/Chem*) · **Space:** Pause/Play · **H:** Toggle HUD

### Headless GPU Benchmark & Optical Capture

```bash
cargo run --release -- --bench 6000 --initial 3200 --screenshot docs/macro.png --closeup docs/closeup.png --darkfield docs/darkfield.png
```

## License

MIT
