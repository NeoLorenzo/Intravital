# Primordial

A GPU-accelerated 2D emergent cellular life & multicellular morphogenesis simulation inside a **sealed circular borosilicate glass Petri dish**, rendered with real **DIC (Differential Interference Contrast)**, **Phase-Contrast**, and **Optical Darkfield** microscopy optics in **Rust + `wgpu`**.

![DIC Optical Microscopy Close-up](docs/closeup.png)

![Real Darkfield Microscopy Close-up](docs/darkfield.png)

![Full Sealed Glass Petri Dish (DIC Brightfield)](docs/macro.png)

Every cell carries a compact **4-mode developmental DNA program** inside a closed physical and chemical Petri dish. **Light is the only external input** — total carbon/matter inside the glass dish is strictly conserved and cycles continuously between **Inorganic Minerals (CO₂)**, **Living Biomass**, and **Organic Detritus**, coupled to a live **2D GPU micro-fluid velocity field**.

## Performance (RTX 4070 Laptop GPU, Vulkan)

- **6,000-tick closed-dish multicellular run (3.2k → 12.7k peak / 10.9k live cells, 69.5% multicellular, 5,600+ tissue bonds + 11-iteration 256×256 incompressible Stokes fluid + 512×512 closed-mass advection/diffusion):** `0.336 ms/tick` (**2,978 ticks/sec**)
- **Closed-dish mass conservation:** `< 0.25%` drift across 5,500+ simulated ticks (`Minerals ⇄ Living Biomass ⇄ Organic Detritus`)

## Architecture (Optical Microscopy, Developmental Morphogenesis & Stokes Micro-Fluid)

- **Photorealistic Optical Microscope Renderer (3-Pass GPU G-Buffer):**
  - **Depth-Partitioned Refractive Tissue:** Hardware depth-buffer Voronoi partitioning with subtle organic septa curvature and recessed cell-to-cell junctions; unbonded cells never fuse into shared metaballs.
  - **True Spatial Depth-of-Field & Diffraction Optics:** Focal-plane depth (`z`) drives variable-radius 5-tap spatial optical blur, screen-pixel diffraction-limited silver Darkfield rims (~1.5px regardless of cell radius), eyepiece Köhler illumination, Tyndall pico-silt scatter, and shadowed borosilicate glass caustics.
  - **Smooth Cytokinesis & Ghost-Membrane Lysis:** Dividing cells smoothly pinch apart via cleavage furrow and elongate over 30 ticks; dying cells rupture into fading ghost membranes as their cytoplasmic contents dissolve into organic detritus.
  - **4 Real Optical Lenses:** `1: DIC Brightfield` (zoom-normalized Nomarski 3D relief shading), `2: Phase-Contrast` (authentic phase halos & dark refractive organelles), `3: Real Darkfield` (diffraction-limited silvery rims & luminous centerline flagella), `4: 2D Fluid Wake & Chemistry` (live micro-vortices + minerals + organic floc).
- **5 Discrete Strictly Specialized Cell Types (4-Mode Developmental State Machine in DNA):**
  - **Photocyte:** Parietal olive-green chloroplast clouds; turns Light + Minerals into Biomass, *cannot swim*, self-shades in dense mats.
  - **Flagellocyte:** Sleek teardrop swimmer with pinned whip-wave rear flagellum & gradient chemotaxis; *cannot photosynthesize* (sustained through degree-safe vascular gap junctions!).
  - **Myocyte:** Spindle-shaped contractile muscle cell with traveling undulatory waves and anisotropic slender-body Stokes drag (`drag_perp > drag_para`), overcoming Purcell's Scallop Theorem to drive worm-like swimming.
  - **Decomposer:** Asymmetric amoeboid saprotroph with domain-warped pseudopods and digestive vacuoles that recycles dead Organic Detritus back into Inorganic Minerals.
  - **Stem / Germ Cell:** Large translucent reproductive mother cell with chromatin-textured nucleus that builds stiffened branching/filamentous multicellular body plans and buds mutated dispersal spores.
- **Incompressible 2D GPU Micro-Fluid Solver (`256 × 256`):**
  - Semi-Lagrangian advection + **11-iteration Jacobi pressure projection** for genuine divergence-free Stokeslet wakes and vortices; swimming flagella and undulatory muscles inject reciprocal momentum jets, coupled with universal Stokes-Einstein Brownian tremor and no-slip glass boundary walls.
- **Strict Sealed-Dish Conservation of Matter:**
  - Circular borosilicate glass Petri dish (`R = 960`) with zero toroidal wrapping, zero infinite nutrient wells, and realistic depletion halos around stationary biofilms.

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
