# Primordial

**GPU-accelerated 3D biophysical simulation of human red blood cells (erythrocytes) and a true-scale `120 mm` anatomical 4-chamber human heart — running on exact real-time wall-clock timing (`0.1×` to `16×`) with seamless zoom from whole-organ hemodynamics straight down to individual `7.82 µm` 3D red blood cells.**

Built in **Rust + `wgpu` (Vulkan / DX12 / Metal) + `egui`**.

> Looking for the earlier bottom-up emergent protocell evolution engine? It is preserved on the [`archive/protocells`](https://github.com/NeoLorenzo/Primordial/tree/archive/protocells) branch.

---

## Two Modes

### 1. True-Scale `120 mm` Anatomical Human Heart & Great Vessels (`24,000` Hemodynamic Flow Parcels + Seamless `7.82 µm` RBC Zoom)
A real-scale anatomical frontal cross-section of a beating human heart driven by exact wall-clock timing (`72 BPM = 0.8333 s/beat` on a real stopwatch, adjustable `35–160 BPM` and `0.1×`–`16×` speed):
- **Anatomical Wall Asymmetry & 3D Depth Layering:** `11 mm` thick Left Ventricular free wall, solid `9.5 mm` muscular interventricular septum, thin `4.5 mm` Right Ventricular wall, `3 mm` atria, contour-following striated myocardium, trabeculae carneae, and conical papillary muscles. The **Ascending Aorta**, **Aortic Arch**, and **3 Superior Branches** (Brachiocephalic, Left Common Carotid, Left Subclavian) pass cleanly in front of the **Pulmonary Trunk & Left/Right Pulmonary Arteries**, while the **Descending Thoracic Aorta** and **Inferior Vena Cava** pass behind the chambers.
- **Exact Wiggers Cardiac Cycle & 4 Animated Valves:** `Atrial Systole (P)` → `Isovolumetric Contraction (S1 LUB)` → `Rapid / Reduced Ejection` → `Isovolumetric Relaxation (S2 DUB)` → `Rapid Passive Filling` → `Diastasis`, with tapered curved fibrous leaflets (**Tricuspid**, **Pulmonary**, **Mitral**, **Aortic**) and delicate fan-like **chordae tendineae** that open and shut in sync with LV/Aortic pressures (`122/80 mmHg`).
- **Seamless Multi-Scale Zoom (`mm ↔ µm`):** Scroll deep into any heart chamber, valve, or great vessel and the continuous crimson blood flow cross-fades seamlessly into true-scale `7.82 µm` 3D biconcave red blood cells advected at the local vessel velocity.

### 2. High-Performance Still Microscope Slide (`10,000` 3D RBCs + `8,192` Platelets)
A static wet-mount human blood slide (`800 × 500 × 16 µm`) tuned to modern erythrocyte biophysics, optimized to **`~1.1 ms/frame (~900 FPS)`** at `1440×900` on an RTX 4070:
- **Analytical + Tight-Slab 3D Evans–Fung Optics:** Single-evaluation closed-form transmittance for near-flat discs paired with tight oblate-ellipsoid Z-slab ray-marching for tilted/edge-on cells, Beer–Lambert hemoglobin absorption ($I = I_0 e^{-\sum \mu_i L_i}$), hardware `Depth32Float` front-surface DIC, and adjustable optical focus plane (`Focus Z`).
- **Soft-Body Biophysics:** Elastic contact indentation with `~150 ms` recovery, 4-mode ATP+thermal membrane flickering (`10–50 nm`), natural RDW/MCHC diversity + rare reticulocytes, low-Reynolds lubrication, reversible Rouleaux stacking, and adjustable dissolved $\text{O}_2$ saturation.
- **3 Microscopy Optics Modes (`O`):** `Brightfield + DIC`, `Phase Contrast`, and `Darkfield`.

### GPU Verification Captures (RTX 4070 · Vulkan)

| `120 mm` Human Heart · Rapid Systolic Ejection (`0.12 ms/frame`) | `120 mm` Human Heart · Diastolic Filling & Valves Close-Up |
|---|---|
| ![120 mm Human Heart Systole](docs/heart_systole.png) | ![120 mm Human Heart Diastole & Valves](docs/heart_diastole.png) |

| Seamless Zoom Inside Ascending Aorta (`7.82 µm` True-Scale RBCs) | Still Microscope Slide · `10,000` 3D RBCs (`1.09 ms/frame`) |
|---|---|
| ![Seamless Zoom Into Aortic RBCs](docs/heart_zoom_rbcs.png) | ![Still Microscope Slide 10,000 RBCs](docs/slide_field.png) |

---

## Controls

- **`Tab` (or top HUD tabs):** Switch between **120 mm Human Heart** and **Microscope Slide**.
- **Real-Time Speed Bar (`[` / `]` or HUD buttons):** `0.1×` · `0.25×` · `1× Real` · `2×` · `4×` · `8×` · `16×`.
- **Scroll Wheel:** Zoom smoothly across 4 orders of magnitude (`mm ↔ µm`) · **`Shift + Scroll`:** Adjust microscope focal plane (`Focus Z` on Still Slide).
- **Left-Drag / Click:** Pan camera · click any RBC on the Still Slide to inspect its diameter, 3D tilt, contact indentation, hemoglobin concentration, and $\text{O}_2$ saturation.
- **Right-Drag (Still Slide):** Gentle micro-pipette push.
- **Keys:** `1` Full view · `2` Chambers / 40× · `3` Valves / 100× · `4` Dive straight into `7.82 µm` RBCs inside the Ascending Aorta · `O` cycle optics · `Space` pause/resume · `H` toggle HUD.

---

## Build & Run

```bash
cargo run --release
```

Headless GPU benchmark, exact `72 BPM` timing check, and PNG capture:

```bash
cargo run --release -- --bench 2 --capture docs
```

## License

MIT
