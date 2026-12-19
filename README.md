# Primordial

**Scientifically calibrated, GPU-accelerated 3D biophysical simulation of living human red blood cells (erythrocytes) — featuring a pure wet-mount Microscope Slide (`10,000` 3D cells) and a true-scale `21:1` Straight Side-Cut Arteriole (`760 × 36 µm`, physiological Pries–Secomb `H_T = 33.5%`) with interactive focal lesions, vasodilation, and vasoconstriction.**

Built in **Rust + `wgpu` (Vulkan / DX12 / Metal) + `egui`**.

> Looking for the earlier bottom-up emergent protocell evolution engine? It is preserved on the [`archive/protocells`](https://github.com/NeoLorenzo/Primordial/tree/archive/protocells) branch.

---

## Two Views

### 1. Straight `21:1` Side-Cut Arteriole (`760 × 36 µm`, `H_T = 33.5%`)
A micrometer-scale straight cylindrical human arteriole running at true physiological speeds and shear rates (`~3.9 mm/s` mean, `~970 s⁻¹` wall shear, `Re ≈ 0.057` Stokes creeping regime), viewed by default at **`0.08×` high-speed intravital camera slow-motion**:
- **Microvascular Hemorheology:** Damped arteriolar Windkessel pulse (`72 BPM`, `PI ≈ 0.26`, Womersley `α ≈ 0.03`), exact **elliptical Boussinesq/Poiseuille resistance** $R_{\text{rel}} = R_0^4 (r_y^2 + r_z^2) / (2 r_y^3 r_z^3)$, **non-Newtonian blunted plug profile** ($k = 2.85$, true no-slip wall), **divergence-free continuity acceleration** around lesions (`8.25 mm/s` throat peak at `68%` focal stenosis with post-stenotic shear-induced dispersion), dynamic **Fåhræus–Lindqvist cell-free plasma layer** (`~2–3 µm`) with glycocalyx exclusion, exact 3D **Jeffery tumbling** ($\tfrac{1}{2}\nabla\times\mathbf{u} + B\,\mathbf{n}\times\mathbf{E}\mathbf{n}$, $B = -0.805$), capillary-number swinging/tank-treading, and downstream-aligned **parachute / slipper deformation**.
- **Interactive Vasoconstriction & Vasodilation:** Smooth muscle tone (`0.45×–1.50×`, `16–54 µm` lumen) with **exact cross-sectional Tunica Media area conservation**, organic irregular buckling of the **Internal Elastic Lamina (IEL)** on constriction, and **dynamic `H_T = 33.5%` RBC pool scaling** (`864` constricted → `2,755` healthy → up to `6,400` dilated).
- **Arteriolar Wall Histology & Pathology Modes:** Unified optical-property wall rendering across all 4 microscopy modes: staggered **endothelial nuclear bumps**, **fenestrated IEL**, **soft ovoid cross-sectioned circumferential smooth muscle cells** with eccentric nuclei, wavy fBm **adventitia collagen bundles**, and two pathologies:
  - *Atheroma (scaled illustrative demo):* stratified collagenous fibrous cap, foam cells, clustered translucent needle-shaped cholesterol clefts, microcalcification flecks, and outward Glagov remodeling. *(Scale note: real necrotic atheromas form in ≥ 1 mm arteries; hyaline arteriolosclerosis is the authentic `36 µm` pathology.)*
  - *Hyaline Arteriolosclerosis (`36 µm`):* homogeneous glassy sub-endothelial wall thickening.
- **Interactive Sculpting:** Right-drag directly on the upper or lower wall to sculpt lesions (`Shift + Right-Drag` to clear), or apply instant `60%` / `80%` stenosis presets.

### 2. Living Wet-Mount Microscope Slide (`10,000` 3D RBCs)
A static wet-mount human blood slide (`800 × 500 × 16 µm`) running at **`~2.5–3.5 ms/frame` (`~285–400 FPS`)** at `1440×900` on an RTX 4070:
- **Zero-Flicker World-Space 3D Evans–Fung Optics:** Singularity-free world-space Evans & Fung (1972) evaluation (`V = 94.08 µm³`, `2.57 µm` rim, `0.81 µm` dimple), Gaussian **RDW-CV `≈ 12.9%`**, exact piecewise-linear 26-step ray-marcher + 4-step bisection + 6-tap central-difference normals, volume-conserving elongation/squash, dual-face axial flattening, smooth lateral soft-body contact indentation, and **foreground-masked 16-tap Vogel disk bokeh (`Focus Z`)**.
- **True Polychromatic Spectral Hemoglobin & Wet-Mount Optics:** CPU-precomputed `128×128` **Prahl OMLC spectral Beer–Lambert LUT** (`400–700 nm` incl. `414 nm` HbO₂ & `430 nm` Hb Soret peaks, `3200 K` tungsten-halogen SPD, `CIE 1931` → linear sRGB → exact sRGB gamma), additive `(L_oxy, L_deoxy)` path-length buffers, **correct Becke line direction** (inward above focus, outward below), and **biconcave diverging-lens focal-plane inversion**.
- **Reversible Curved Rouleaux:** Neu & Meiselman `40 nm` depletion gap, shear-rate-governed disaggregation, dual-face flattening, Y-branching at stasis, and realistic physiological settling.
- **4 Coherent Microscopy Modes (`O`):** `Unstained Brightfield`, optical-sectioned `Nomarski DIC` (front-surface Wollaston shear, zero X-ray overlap), Zernike positive `Phase Contrast` (`Δφ = 0.765 · L` + `1.2 µm` diffraction halo), and hollow `Darkfield`.

### GPU Verification Captures (RTX 4070 · Vulkan · `1440×900`)

| Still Slide · Unstained Brightfield (Prahl Spectral LUT) | Still Slide · Nomarski DIC (Optical-Sectioned 3D Relief) |
|---|---|
| ![Unstained Brightfield 10,000 RBCs](docs/slide_field.png) | ![Nomarski DIC 3D RBCs](docs/slide_dic.png) |

| Still Slide · Zernike Positive Phase Contrast | Still Slide · Optical Darkfield |
|---|---|
| ![Phase Contrast RBCs](docs/slide_phase.png) | ![Darkfield RBCs](docs/slide_darkfield.png) |

| Straight `21:1` Arteriole (`760 × 36 µm` · CFL visible) | Mid-Vessel `100×` Nomarski DIC (Cross-Sectioned SMCs & IEL) |
|---|---|
| ![Straight 21:1 Arteriole Full View](docs/vessel_full.png) | ![Mid-Vessel Nomarski DIC Histology](docs/vessel_dic.png) |

| `68%` Focal Atheroma (`8.25 mm/s` Throat · Cholesterol Clefts) | Vasoconstricted `0.56×` (`Q = 9.8%` · Buckled IEL) |
|---|---|
| ![Focal Atheroma Stenosis](docs/vessel_plaque.png) | ![Vasoconstricted Arteriole Buckled IEL](docs/vessel_constrict.png) |

---

## Controls

- **`Tab` (or top HUD tabs):** Switch between **Capillary / Vessel (21:1)** and **Microscope Slide**.
- **`O` (or HUD):** Cycle microscopy optics (`Brightfield` / `Nomarski DIC` / `Phase Contrast` / `Darkfield`).
- **Scroll Wheel:** Zoom smoothly · **`Shift + Scroll`:** Rack fine-focus knob (`Focus Z`) to inspect Becke lines & biconcave lens inversion.
- **Left-Drag / Click:** Pan camera · click any RBC to inspect its diameter, speed, 3D tilt, contact indentation, hemoglobin, and $\text{O}_2$ saturation.
- **Right-Drag:**
  - *Vessel Mode:* Sculpt lesion on the upper or lower wall (`Shift + Right-Drag` erases).
  - *Slide Mode:* Gentle micro-pipette push.
- **Keys:** `1`–`3` camera presets · `[` / `]` speed (`0.04×`–`4×`, default `0.08×` high-speed cam in vessel) · `Space` pause/resume · `H` toggle HUD.

---

## Build & Run

```bash
cargo run --release
```

Headless unit test, GPU benchmark, and PNG capture:

```bash
cargo test --release
cargo run --release -- --bench 2 --capture docs
```

## License

MIT
