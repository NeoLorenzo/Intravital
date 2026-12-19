# Primordial

A GPU-accelerated, first-principles **Red Blood Cell (Erythrocyte) Biophysics Simulation** inside a **sealed circular borosilicate glass Petri dish** (`Rust + wgpu + egui`).

![Full Circular Glass Petri Dish — 420 Soft-Body Red Blood Cells](docs/macro.png)

![Crowded Red Blood Cell Interiors & Rouleaux Flattening (Physical Blood View)](docs/closeup.png)

![Molecular Cutaway — Lipid-Spectrin Cortex, Packed Hemoglobin & ATP Chaos](docs/darkfield.png)

Every Red Blood Cell is physically constructed from real cellular components — an **inextensible 36-node PBD lipid bilayer**, a **cortical spectrin–actin elastic meshwork**, and a **wall-to-wall ~330 mg/mL macromolecularly crowded interior** of ~107 colliding hemoglobin tetramers + glycolytic ATP packets — swirling inside a **`256×256` incompressible 2D GPU circular fluid current**.

*(The earlier bottom-up protocell evolution engine is preserved on branch `archive/protocells`.)*

## Performance (RTX 4070 Laptop GPU, Vulkan)

- **420 real deformable PBD Red Blood Cells (`15,120` membrane nodes) + `65,536` physically colliding molecules (`44,940` hemoglobin tetramers, `5,040` spectrin junctions, `5,880` ATP, `240` platelets, `9,436` plasma molecules) + `256×256` incompressible circular fluid solver:** `0.381 ms/tick` (**2,624 ticks/sec**)

## First-Principles RBC Construction & Live Perturbation Lab

- **Inextensible Lipid Bilayer + Spectrin–Actin Cortex:** 6-iteration GPU Position-Based Dynamics (PBD) enforces inextensible membrane perimeter and incompressible osmotic volume, coupled with ATP-powered cortical spectrin flickering and exact non-circular edge contact flattening.
- **True Macromolecular Crowding (~35–40% Volume Fraction):** ~107 real hemoglobin tetramers per cell constantly collide and undergo hindered Brownian motion inside the flexing membrane (`256×256` GPU spatial hash) — zero hollow empty-water interiors.
- **Cooperative Hill-Curve Oxygen Binding ($n_H = 2.8$):** Every hemoglobin molecule binds/releases dissolved $\text{O}_2$, shifting smoothly from bright arterial scarlet (oxy-Hb) to deep venous burgundy-plum (deoxy-Hb).
- **Live Physiological & Pathological Experiments:**
  - **Circular Petri Dish Current (`0–26`):** Laminar annular swirl moves cells, flexes membranes in shear, and peels apart stacks.
  - **Osmolarity / Tonicity (`0.52–1.60`):** Hypotonic plasma swells RBCs taut until **real mechanical/osmotic hemolysis** ruptures the lipid wall and spills ~107 hemoglobin molecules into the Petri dish; hypertonic plasma shrinks & **crenates** cells into echinocytes.
  - **Emergent HbS Sickle-Cell Polymerization:** Enable `HbS Sickle Gene` + lower $\text{O}_2$ (or toggle the Spatial $\text{O}_2$ Gradient) to watch deoxygenated hemoglobin physically polymerize into rigid intracellular rods that warp soft round RBCs into rigid sickles from the inside out — and un-sickle when carried back into oxygenated plasma!
  - **Fibrinogen / Rouleaux Stacking & Spectrin Stiffness:** Watch cells dock into flexing flat-walled Rouleaux chains in slow currents or test membrane fragility.

## Running

```bash
cargo run --release
```

### Controls
- **Left-Mouse Drag:** Pan · **Scroll Wheel:** Full zoom (entire circular Petri dish down to individual colliding hemoglobin molecules)
- **Click RBC:** Follow & inspect its real live physical state (Hb count, O₂ saturation, HbS rods, ATP, stretch, osmotic area, integrity)
- **Right-Mouse Drag:** Micro-Pipette (*Stir Vortex*, *Hypoxic O₂ Sink*, *Shear Poke*)
- **1–3:** Switch View (*Physical Blood*, *Molecular Cutaway*, *Fluid & O₂ Field*) · **Space:** Pause/Play · **H:** Toggle HUD

## License

MIT
