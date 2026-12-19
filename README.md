# Primordial

**GPU-accelerated 3D wet-mount microscope slide simulation of 10,000 live interacting human red blood cells (erythrocytes) — continuously zoomable from the entire coverslip chamber (`800 × 500 µm`) straight inside any single cell's `5.5 nm` hemoglobin interior.**

Built in **Rust + `wgpu` (Vulkan / DX12 / Metal) + `egui`**.

> Looking for the earlier bottom-up emergent protocell evolution engine? It is preserved on the [`archive/protocells`](https://github.com/NeoLorenzo/Primordial/tree/archive/protocells) branch.

---

## Live 3D Wet-Mount Blood Slide (Zero Fake Tiling)

Every single one of the **`10,000` human red blood cells** (`7.82 µm` diameter, `2.52 µm` thick) and **`8,192` platelets & chylomicrons** inside the `800 × 500 × 16 µm` glass slide/coverslip chamber is an independent, physically simulated 3D body on the GPU:

- **Exact 3D Anisotropic Biconcave-Disc Physics:** Edge-to-edge contacts collide at `7.82 µm`, face-to-face contacts nest at `2.52 µm`, and off-axis collisions transfer real 3D rotational torque so cells genuinely bump, tip, roll, and tumble in 3D space.
- **True 3D Coin-Stack Rouleaux:** Fibrinogen bridging aligns disc normals parallel and nests flat faces together into sinuous, flexible 3D poker-chip stacks that bend and break apart under shear.
- **2-Way Coupled Plasma Hydrodynamics (`160 × 100` Navier–Stokes):** Moving RBCs inject momentum wakes back into the plasma, while Poiseuille depth shear drives 3D Jeffery-orbit tumbling and parachute cupping. Switch anytime between **Wet-Mount Drift**, **Still (Brownian only)**, and **Capillary Flow**.
- **3D Ray-Marched Evans–Fung + Multi-Layer Beer–Lambert Optics:** Every RBC evaluates its exact 3D biconcave optical path length (`0.81 µm` central pallor dimple → `2.56 µm` torus rim → `~7 µm` edge-on dumbbell) with true multi-layer spectral light transmittance ($I = I_0 e^{-\sum \mu_i L_i}$). Switch live between **Brightfield + DIC**, **Phase Contrast**, and **Darkfield** optics.
- **Seamless Zoom Straight Inside Any RBC (`5.5 nm` Hemoglobin):** Keep scrolling into any cell (or press `4`) to cross-fade smoothly into a literal **1:1 `330 mg/mL` (`270M Hb/RBC`) `400 × 400 × 25 nm` GPU molecular box** simulating **`12,000` real `5.5 nm` $\alpha_2\beta_2$ hemoglobin tetramers** + **`1,600` `1.2 nm` ATP shuttles** + `70 nm` spectrin–actin meshwork.
- **Live Pathophysiology:** Cooperative Hill $\text{O}_2$ curve (arterial scarlet ↔ venous burgundy), Van 't Hoff osmotic swelling & hemolysis into ghost shells (`Hypotonic Burst`), hypertonic echinocyte crenation (`Hypertonic`), and deoxy-HbS crescent sickling + nanoscale fiber crystallization (`Sickle Crisis`).

### GPU Verification Renders (RTX 4070 · Vulkan · `0.240 ms/tick` · `4,166 ticks/sec`)

| 40× Live Wet-Mount Field (`Brightfield + DIC`) | 100× Close-Up (`3D Rouleaux Coins & Dumbbells`) |
|---|---|
| ![40x Live Wet-Mount Blood Slide](docs/slide_field.png) | ![100x Close-Up 3D Rouleaux](docs/slide_closeup.png) |

| Phase Contrast Microscopy | Darkfield Live-Blood Microscopy |
|---|---|
| ![Phase Contrast Blood Slide](docs/slide_phase.png) | ![Darkfield Blood Slide](docs/slide_darkfield.png) |

| 10× Full Coverslip Slide (`10,000` Unique RBCs) | Inside Any RBC (`1:1 330 mg/mL 5.5 nm Hemoglobin`) |
|---|---|
| ![Full 800x500 um Slide with 10,000 RBCs](docs/slide_full.png) | ![Inside RBC 5.5nm Hemoglobin](docs/nano.png) |

---

## Controls

- **Scroll Wheel:** Continuous zoom from full coverslip slide (`800 µm`) → live cells (`7.82 µm`) → inside any RBC (`5.5 nm`), anchored under the cursor.
- **Left-Drag / Click:** Pan anywhere on the slide; click any RBC to inspect its 3D tilt, Z-depth, contacts, hemoglobin load (`~270M`), $\text{O}_2$ saturation, and integrity.
- **Right-Drag:** Micro-pipette tool (`Push/Stir`, `Hypoxic Drop`, or `Hypotonic Burst` wave).
- **Keys:** `1`–`4` magnification presets · `O` cycle optics (`Brightfield` / `Phase Contrast` / `Darkfield`) · `Space` pause/resume · `H` toggle HUD.

---

## Build & Run

Requires [Rust](https://rustup.rs/) and a Vulkan / DX12 / Metal GPU.

```bash
cargo run --release
```

Headless GPU benchmark + multi-view PNG capture:

```bash
cargo run --release -- --bench 600 --capture docs
```

## License

MIT
