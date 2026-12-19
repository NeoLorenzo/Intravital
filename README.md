# Primordial

**Hyper-realistic, GPU-accelerated 3D biophysical simulation of living human red blood cells (erythrocytes) — featuring a pure wet-mount Microscope Slide (`10,000` 3D cells) and a true-scale `21:1` Straight Side-Cut Capillary / Arteriole (`760 × 36 µm`, `3,200` flowing 3D cells) with interactive plaques, vasodilation, and vasoconstriction.**

Built in **Rust + `wgpu` (Vulkan / DX12 / Metal) + `egui`**.

> Looking for the earlier bottom-up emergent protocell evolution engine? It is preserved on the [`archive/protocells`](https://github.com/NeoLorenzo/Primordial/tree/archive/protocells) branch.

---

## Two Views

### 1. Straight `21:1` Side-Cut Capillary / Arteriole (`760 × 36 µm`, `3,200` Flowing 3D RBCs)
A real micrometer-scale straight cylindrical human microvessel at exact physiological arteriolar hematocrit (`~37%`, `3,200` individual `7.82 µm` 3D biconcave RBCs):
- **Real Microvascular Fluid Mechanics:** Pulsatile cardiac Windkessel flow (`72 BPM`, `0.1×`–`8×` wall-clock speed), exact **Hagen–Poiseuille $Q \propto R^4$** hydraulic resistance, **Venturi jet acceleration $(R_0/R)^2$** and radial streamline funneling through stenoses, **Fåhræus–Lindqvist axial lift** (forming the real `~2–3 µm` cell-free plasma layer along the endothelium), 3D **Jeffery tumbling**, and shear-induced **parachute / slipper deformation**.
- **Interactive Vasoconstriction & Vasodilation:** Contract the smooth muscle wall down to `~16 µm` (visibly thickening the Tunica Media and slashing flow $Q$ via $R^4$) or dilate up to `~54 µm`.
- **Interactive Atherosclerotic Plaques & Blockages:** Right-drag directly on the upper or lower endothelial wall to sculpt sub-endothelial lipid/fibrous plaques (`Shift + Right-Drag` to clear), or test instant focal stenosis presets (`60%` / `80%`).

### 2. Hyper-Realistic Living Wet-Mount Microscope Slide (`10,000` 3D RBCs)
A static wet-mount human blood slide (`800 × 500 × 16 µm`) running at **`1.57 ms/frame (~637 FPS)`** on an RTX 4070:
- **Zero-Flicker World-Space 3D Evans–Fung Optics:** Singularity-free world-space biconcave disc evaluation (18-step tight oblate-ellipsoid ray-march + 4-step bisection + 6-tap central-difference normals), smooth weighted soft-body contact indentation, and continuous bilinear sub-pixel Depth-of-Field bokeh (`Focus Z`).
- **True Unstained Wet-Mount Optical Physics:** Physically calibrated `330 g/L` oxyhemoglobin/deoxyhemoglobin Beer–Lambert absorption (delicate translucent pale amber-straw single discs deepening naturally to rich cherry-ruby only when stacked in Rouleaux or viewed edge-on), refractive Becke outer halo, and **real biconcave diverging-lens focal-plane inversion** when racking `Focus Z`.
- **4 Real Microscopy Modes (`O`):** `Unstained Brightfield`, `Nomarski DIC`, `Phase Contrast`, and `Darkfield`.

### GPU Verification Captures (RTX 4070 · Vulkan)

| Still Slide · Unstained Brightfield (`1.57 ms/frame` · `~637 FPS`) | Still Slide · Nomarski DIC 3D Relief (`100×` Close-Up) |
|---|---|
| ![Unstained Brightfield 10,000 RBCs](docs/slide_field.png) | ![Nomarski DIC 3D RBCs](docs/slide_dic.png) |

| Straight `21:1` Vessel (`760 × 36 µm` · `3,200` Flowing 3D RBCs) | `68%` Focal Atherosclerotic Plaque (Venturi Jet & Parachutes) |
|---|---|
| ![Straight 21:1 Vessel Full View](docs/vessel_full.png) | ![Atherosclerotic Plaque Stenosis](docs/vessel_plaque.png) |

---

## Controls

- **`Tab` (or top HUD tabs):** Switch between **Capillary / Vessel (21:1)** and **Microscope Slide**.
- **`O` (or HUD):** Cycle microscopy optics (`Brightfield` / `Nomarski DIC` / `Phase Contrast` / `Darkfield`).
- **Scroll Wheel:** Zoom smoothly · **`Shift + Scroll`:** Rack fine-focus knob (`Focus Z`) to observe real biconcave focal-plane lens inversion.
- **Left-Drag / Click:** Pan camera · click any RBC to inspect its diameter, speed, 3D tilt, contact indentation, hemoglobin, and $\text{O}_2$ saturation.
- **Right-Drag:**
  - *Vessel Mode:* Sculpt atherosclerotic plaque on the upper or lower wall (`Shift + Right-Drag` erases).
  - *Slide Mode:* Gentle micro-pipette push.
- **Keys:** `1`–`3` camera presets · `[` / `]` speed (`0.1×`–`8×` real-time) · `Space` pause/resume · `H` toggle HUD.

---

## Build & Run

```bash
cargo run --release
```

Headless GPU benchmark and PNG capture:

```bash
cargo run --release -- --bench 2 --capture docs
```

## License

MIT
