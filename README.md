# Primordial

**GPU-accelerated true 3-scale biophysical simulation of human red blood cells (erythrocytes) — continuously zoomable across 7 orders of magnitude (`90 mm` Petri dish → `7.82 µm` soft-body cells → `5.5 nm` hemoglobin molecules).**

Built in **Rust + `wgpu` (Vulkan / DX12 / Metal) + `egui`**.

> Looking for the earlier bottom-up emergent protocell evolution engine? It is preserved on the [`archive/protocells`](https://github.com/NeoLorenzo/Primordial/tree/archive/protocells) branch.

---

## True Real-World Scale (3 Seamless GPU Scales)

A single `~50 µL` drop of human blood (`~10 mm` wide) sitting in the center of a standard **`90 mm` Petri dish** contains **`~250,000,000` red blood cells**, and **every single red blood cell** holds **`~270,000,000` hemoglobin tetramers** (`330 mg/mL`, each `5.5 nm` across). No GPU can simulate $6.75 \times 10^{16}$ discrete molecules simultaneously, so **Primordial** couples three physically exact, real-unit GPU simulations using `f64` camera coordinates for sub-nanometer precision:

| Scale | Field of View | What Runs Live on the GPU |
|---|---|---|
| **1. Macroscale** | `90 mm` → `1 mm` | Standard `90 mm` borosilicate glass Petri dish with **one `10 mm` (`~50 µL`, `~250M` RBC) crimson blood drop** dead-center and its translucent straw-amber plasma meniscus rim (tints pink during hemolysis). |
| **2. Cellular** | `500 µm` → `5 µm` | Seamless `240 × 240 µm` periodic GPU active window of **`540` true-scale `7.82 µm` deformable PBD Red Blood Cells** (`24` linked lipid-spectrin membrane vertices/cell, Chaikin C¹-smoothed) + `4,096` plasma platelets & Brownian chylomicrons. Smooth `330 mg/mL` Evans–Fung biconcave optical absorption, Hill-curve oxy/deoxy color, 1–30 Hz ATP membrane flicker, fibrinogen Rouleaux stacking, Van 't Hoff osmosis/hemolysis, drop-edge evaporation crenation, and HbS sickling. |
| **3. Nanoscale** | `1.5 µm` → `30 nm` | Zoom straight **inside any RBC** into a literal **1:1 true-density `400 × 400 × 25 nm` slab** simulating **`12,000` real `5.5 nm` $\alpha_2\beta_2$ hemoglobin tetramers** (exact `330 mg/mL = 270M Hb/RBC` packing density!) + **`1,600` `1.2 nm` ATP / 2,3-BPG shuttles** + `70 nm` triangular spectrin–actin cortical meshwork, with excluded-volume Goodsell crowding and real deoxy-HbS fiber crystallization under hypoxia. |

### Verification Captures (RTX 4070 · Vulkan · `0.315 ms/tick` · `3,177 ticks/sec`)

| Scale 1: `90 mm` Petri Dish + `10 mm` Blood Drop | Scale 2: Blood Drop Meniscus Edge (`~550 µm`) |
|---|---|
| ![90mm Petri dish with 10mm blood drop](docs/macro.png) | ![Blood drop meniscus edge transition](docs/edge.png) |

| Scale 2: `7.82 µm` Soft-Body Biconcave RBCs (`~80 µm`) | Scale 3: Inside RBC — 1:1 `5.5 nm` Hemoglobin (`~230 nm`) |
|---|---|
| ![True-scale 7.82 um red blood cells](docs/cells.png) | ![1:1 330 mg/mL 5.5 nm hemoglobin tetramers inside RBC](docs/nano.png) |

---

## Controls & Experiments

- **Scroll Wheel:** Continuous zoom across 7 orders of magnitude (`90 mm` → `5.5 nm`), anchored under the cursor.
- **Left-Drag:** Pan anywhere across the dish, drop edge, cells, or nanoscale interior.
- **Click an RBC:** Inspect its diameter, area, hemoglobin load (`~270M`), $\text{O}_2$ saturation, HbS polymerization, and membrane integrity.
- **Right-Drag:** Stir pipette or inject local hypoxic micro-drop (at cellular scale).
- **1-Click Scale Teleports (or keys `1`–`5`):** `90 mm Dish`, `10 mm Drop`, `Drop Edge`, `7.8 µm RBCs`, `5.5 nm Inside RBC`.
- **Currents OFF by default:** Realistic still drop of blood; toggle **Circular Dish Current** on whenever you want shear flow.
- **Physiological Perturbation Presets:** `Healthy (290 mOsm)`, `Hypotonic Burst` (osmotic swelling → rupture into ghost membranes), `Hypertonic` (echinocyte crenation), `Sickle Crisis` (low $\text{O}_2$ + HbS gene → crescent sickling & nanoscale deoxy-HbS fiber crystallization), and `Rouleaux` (high fibrinogen stacking).
- **`Space`:** Pause / resume · **`H`:** Toggle HUD.

---

## Build & Run

Requires [Rust](https://rustup.rs/) and a Vulkan / DX12 / Metal GPU.

```bash
cargo run --release
```

Headless GPU benchmark + 4-scale PNG verification capture:

```bash
cargo run --release -- --bench 1200 --capture docs
```

## License

MIT
