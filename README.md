# Primordial

**GPU-accelerated 3D biophysical simulation of human red blood cells (erythrocytes) — featuring a pure still microscope slide (`10,000` live 3D cells) and a closed human double-loop circulatory system powered by a beating 4-chamber heart with one-way valves and real $\text{O}_2$ gas exchange.**

Built in **Rust + `wgpu` (Vulkan / DX12 / Metal) + `egui`**.

> Looking for the earlier bottom-up emergent protocell evolution engine? It is preserved on the [`archive/protocells`](https://github.com/NeoLorenzo/Primordial/tree/archive/protocells) branch.

---

## Two Modes

### 1. Still Microscope Slide (`10,000` 3D RBCs + `8,192` Platelets)
A pure static wet-mount blood slide (`800 × 500 × 16 µm`) tuned to modern erythrocyte biophysics:
- **2-Pass Front-Surface + Beer–Lambert Optics:** Exact multi-layer hemoglobin light transmittance ($I = I_0 e^{-\sum \mu_i L_i}$, calibrated to `330 g/L` pale amber-rose single-disc extinction deepening to ruby where cells stack or turn edge-on) paired with a hardware `Depth32Float` front-surface DIC pass (zero X-ray ghosting).
- **Adjustable Optical Focus Plane (`Z`):** Real microscope depth-of-field bokeh blur & Becke refractive line shift for cells above or below the focal plane (`Shift + Scroll` or Focus Z slider).
- **Soft-Body Contact Indentation & Viscoelasticity:** Touching membranes flatten realistic elastic contact facets with `~150 ms` recovery, 4-mode ATP+thermal flickering (`10–50 nm`), natural human RDW/MCHC diversity + rare polychromatic reticulocytes, low-Reynolds (`Re ≈ 10⁻⁴`) squeeze-film lubrication, and physiologically calibrated `2–6 pN` (`~3 k_B T`) reversible Rouleaux stacking.
- **3 Microscopy Optics Modes (`O`):** `Brightfield + DIC`, `Phase Contrast`, and `Darkfield`.

### 2. Human Double-Loop Circulatory System (`8,600` Flowing 3D RBCs)
A closed planar pulmonary + systemic vascular circuit (`1,200 × 760 × 24 µm`) built for future plaque, clotting, and immune/viral simulations:
- **Live Beating 4-Chamber Heart (`72 BPM`, adjustable `35–160 BPM`):** Muscular ventricles visibly contract during systole (36% of cycle) and relax during diastole (64%), synchronized with four **animated one-way leaflet valves** (Mitral, Aortic, Tricuspid, Pulmonary) that physically block backflow.
- **Pulsatile Windkessel Flow & Parachute Squeezing:** Strong systolic pressure surges in the Aorta & Pulmonary Artery damp smoothly into steady capillary & venous return flow; RBCs elongate and cup into parachutes/slippers as they squeeze through narrow tissue and lung capillaries.
- **Live Physiological $\text{O}_2$ Cycling:** Bright arterial scarlet blood (`~97% O₂`) pumped by the Left Heart unloads oxygen across the 3 systemic tissue capillary beds into deep venous burgundy (`~64% O₂`), returns via the Vena Cava to the Right Heart, and re-oxygenates back to bright scarlet across the 3 lung alveolar capillary beds.

### GPU Verification Captures (RTX 4070 · Vulkan)

| Still Slide · 40× Brightfield (`0.24 ms/tick`) | Still Slide · 100× Close-Up (`Focus Plane + Soft Indentation`) |
|---|---|
| ![40x Still Brightfield RBCs](docs/slide_field.png) | ![100x Close-Up 3D RBCs](docs/slide_closeup.png) |

| Still Slide · Phase Contrast | Circulatory System · Full Double Loop (`0.30 ms/tick`) |
|---|---|
| ![Phase Contrast RBCs](docs/slide_phase.png) | ![Double-Loop Human Circulatory System](docs/circ_full.png) |

| Beating Heart & One-Way Valves | Tissue Capillaries (`O₂` Unloading & Parachutes) |
|---|---|
| ![Beating Heart & Valves](docs/circ_heart.png) | ![Tissue Capillaries](docs/circ_capillaries.png) |

---

## Controls

- **`Tab` (or top HUD tabs):** Switch between **Microscope Slide** and **Circulatory System**.
- **Scroll Wheel:** Zoom smoothly · **`Shift + Scroll`:** Adjust microscope focal plane (`Focus Z`).
- **Left-Drag / Click:** Pan camera · click any RBC to inspect its diameter, 3D tilt, contact indentation, hemoglobin concentration, and $\text{O}_2$ saturation.
- **Right-Drag:** Gentle micro-pipette push.
- **Keys:** `O` cycle optics (`Brightfield` / `Phase` / `Darkfield`) · `1`–`4` jump views · `Space` pause/resume · `H` toggle HUD.

---

## Build & Run

```bash
cargo run --release
```

Headless GPU benchmark + dual-mode PNG capture:

```bash
cargo run --release -- --bench 600 --capture docs
```

## License

MIT
