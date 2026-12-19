# Primordial

**GPU-accelerated 2D Navier–Stokes closed-loop human circulatory system + 3D biophysical human red blood cell (erythrocyte) microscope slide — running on exact real-time wall-clock timing (`0.1×` to `16×`).**

Built in **Rust + `wgpu` (Vulkan / DX12 / Metal) + `egui`**.

> Looking for the earlier bottom-up emergent protocell evolution engine? It is preserved on the [`archive/protocells`](https://github.com/NeoLorenzo/Primordial/tree/archive/protocells) branch.

---

## Two Modes

### 1. Closed-Loop Human Circulatory System (Real GPU 2D Navier–Stokes CFD)
A complete, visible closed double-loop circulatory system (`340 × 210 mm`) powered by an incompressible 2D Navier–Stokes solver (`512 × 320 × 2` Eulerian grid with a 3D Pulmonary Overpass layer behind the Ascending Aorta) and `48,000` passive blood flow streamlines:
- **Real Fluid-Structure Interaction (FSI) Heart Valves:** All 4 curved biological valve leaflets (**Tricuspid**, **Pulmonary**, **Mitral**, **Aortic**) open and coapt smoothly into curved domes driven directly by the **live Navier–Stokes trans-valvular pressure difference ($\Delta P$)** — no hardcoded timer animations.
- **Sculpted 4-Chamber Heart & Complete Closed Double Loop:** Asymmetric `10.5 mm` LV wall, solid `9 mm` curved interventricular septum, thin `4.5 mm` RV wall, bulbous Sinuses of Valsalva, and delicate chordae tendineae. Blood flows physically out of the LV through the Aortic Arch, Upper & Lower multi-branch Systemic Vascular Beds, and Vena Cava back into the RA, and out of the RV through the Pulmonary Overpass behind the Aorta, Pulmonary Vascular Bed, and Pulmonary Veins back into the LA.
- **Real Emergent Hemodynamics & Live Scientific Views (`V`):** Genuine systolic pressure waves, diastolic filling vortices, Sinuses of Valsalva eddies, and Windkessel arterial damping. Toggle between **Natural Blood**, **Velocity PIV**, and **Live Pressure Field (`mmHg`)**.
- **Exact Real-Time Wall-Clock Timing (`0.1×`–`16×`):** `72 BPM` beats at an exact `0.8333 s/beat` on a real stopwatch (`35–160 BPM` adjustable).

### 2. Smooth, High-Performance Still Microscope Slide (`10,000` 3D RBCs + `6,144` Platelets)
A jitter-free static wet-mount human blood slide (`800 × 500 × 16 µm`) with exact exponential Stokes damping and smooth physiological Brownian drift:
- **Analytical + Tight-Slab 3D Evans–Fung Optics:** Closed-form single-evaluation transmittance for flat discs paired with tight oblate-ellipsoid Z-slab ray-marching for tilted/edge-on cells, Beer–Lambert hemoglobin absorption ($I = I_0 e^{-\sum \mu_i L_i}$), hardware `Depth32Float` front-surface DIC, and adjustable optical focus plane (`Focus Z`).
- **Soft-Body Biophysics:** Overdamped elastic contact indentation with `~150 ms` recovery, subtle physiological ATP membrane breathing, natural RDW/MCHC diversity + rare reticulocytes, reversible Rouleaux stacking, and adjustable dissolved $\text{O}_2$ saturation.
- **3 Microscopy Optics Modes (`O`):** `Brightfield + DIC`, `Phase Contrast`, and `Darkfield`.

### GPU Verification Captures (RTX 4070 · Vulkan)

| Closed-Loop Circulatory System · Systole (`2.74 ms/frame` CFD) | Live Navier–Stokes Pressure Field (`LV 122 / Ao 60 / RV 28 mmHg`) |
|---|---|
| ![Closed-Loop Navier-Stokes Systole](docs/circ_systole.png) | ![Live Navier-Stokes Pressure Field](docs/circ_pressure.png) |

| Heart & Pressure-Driven Valves · Diastolic Filling Vortex | Smooth Still Microscope Slide · `10,000` 3D RBCs (`2.22 ms/frame`) |
|---|---|
| ![Heart Valves & Diastolic Vortex](docs/heart_valves_diastole.png) | ![Still Microscope Slide 10,000 RBCs](docs/slide_field.png) |

---

## Controls

- **`Tab` (or top HUD tabs):** Switch between **Closed-Loop Heart (CFD)** and **Microscope Slide**.
- **Real-Time Speed Bar (`[` / `]` or HUD buttons):** `0.1×` · `0.25×` · `1× Real` · `2×` · `4×` · `8×` · `16×`.
- **`V` (Circulatory Mode):** Cycle fluid view (`Blood` / `Velocity PIV` / `Pressure Field`).
- **Scroll Wheel:** Zoom smoothly · **`Shift + Scroll`:** Adjust microscope focal plane (`Focus Z` on Still Slide).
- **Left-Drag / Click:** Pan camera · click any RBC on the Still Slide to inspect its biophysics.
- **Right-Drag (Still Slide):** Gentle micro-pipette push.
- **Keys:** `1` Full view · `2` Heart / 40× · `3` Valves / 100× · `O` cycle slide optics · `Space` pause/resume · `H` toggle HUD.

---

## Build & Run

```bash
cargo run --release
```

Headless GPU benchmark, exact `72 BPM` timing & valve FSI verification, and PNG capture:

```bash
cargo run --release -- --bench 2 --capture docs
```

## License

MIT
