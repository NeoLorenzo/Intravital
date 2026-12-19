# Primordial

**Scientifically calibrated, GPU-accelerated 3D biophysical simulation of living human red blood cells (erythrocytes) — featuring a finite `760 × 36 µm` (`21:1`) Side-Cut Arteriole with continuous infinite blood flow, `100%` total occlusion stasis/jamming, local vasospasm/vasodilation, and a pure wet-mount Microscope Slide (`10,000` 3D cells).**

Built in **Rust + `wgpu` (Vulkan / DX12 / Metal) + `egui`**.

> Looking for the earlier bottom-up emergent protocell evolution engine? It is preserved on the [`archive/protocells`](https://github.com/NeoLorenzo/Primordial/tree/archive/protocells) branch.

---

## Two Views

### 1. Finite `21:1` Side-Cut Arteriole (`760 × 36 µm`, `H_T = 33.5%`)
A finite `760 µm` micrometer-scale human arteriole (`x ∈ [0, 760] µm`) framed inside a beveled perfusion-chamber tissue window with **continuous infinite blood flow** entering smoothly at the left arterial inlet (`x = 0`) and exiting cleanly at the right outlet (`x = 760`) — zero tiling, zero repeating plaques:
- **Microvascular Hemorheology:** Damped arteriolar Windkessel pulse (`72 BPM`, `PI ≈ 0.30`, Womersley `α ≈ 0.03`), exact **elliptical Boussinesq/Poiseuille resistance** $R_{\text{rel}} = R_0^4 (r_y^2 + r_z^2) / (2 r_y^3 r_z^3)$, **non-Newtonian blunted plug profile** ($k = 2.85$, true no-slip wall), **3D continuity funneling** ($u_x, u_y, u_z$) around lesions & focal tone changes (`7.89 mm/s` throat peak, `4,918 s⁻¹` peak shear at `68%` focal stenosis), dynamic **Fåhræus–Lindqvist cell-free plasma layer** (`~2–3 µm`) balanced against **Zydney–Colton outward collisional diffusion**, shear-compressed glycocalyx, exact 3D **Jeffery tumbling** ($B = -0.805$), capillary-number swinging/tank-treading, and strongly bowed downstream-aligned **parachute / slipper RBCs**.
- **Full `100%` Total Occlusion & Stasis Jamming:** Both the focal stenosis slider (`0%–100%`) and right-click plaque brush close the lumen completely to **`0.00 µm`**, where upper and lower fibrous caps meet flush along a dark endothelial kissing seam. Hydraulic conductance drops smoothly to **`Q = 0.00%` (complete stasis)**; a decaying arterial pressure-head creep piles upstream RBCs into a dense dark-crimson plug tapering right into the mouth of the seal while stagnant downstream blood forms **spontaneous rouleaux** (`1,676` cells at stasis). Erasing/reopening immediately restores full flow and flushes the plug.
- **Per-Segment Local Vasoconstriction & Vasodilation (`128` bins):** Paint focal **vasospasm** (`0.35×`, `12.6 µm`) or **micro-aneurysm dilation** (`1.55×`, `55.8 µm` inside `64 µm` `Depth32Float`) anywhere along the vessel. One-shot elastic wall-tone radial stretching, area-weighted slot activation (`7,000`-cell pool), and 3D continuity keep RBCs filling the **entire dilated lumen right up to the `~2–3 µm` CFL**.
- **Arteriolar Wall Histology & Pathology Modes:** Corrugated endothelium riding seamlessly on the buckled **Internal Elastic Lamina (IEL)** during vasospasm, seamless jittered **circumferential smooth muscle cells** (constant axial pitch, exact radial area conservation), wavy fBm **adventitia collagen bundles**, living intravital skeletal-muscle parenchyma (oblique myofibers + deep defocused crossing venule), and two pathologies:
  - *Atheroma (scaled illustrative demo):* curving fibrous cap, packed circular vacuolated foam macrophages, sharp refractile cholesterol needle clefts with dark optical borders, microcalcification flecks, and Glagov remodeling. *(Scale note: real necrotic atheromas form in ≥ 1 mm arteries; hyaline arteriolosclerosis is the authentic `36 µm` pathology.)*
  - *Hyaline Arteriolosclerosis (`36 µm`):* homogeneous glassy sub-endothelial wall thickening.
- **Explicit Right-Click Brush Tool Selector:** Choose **Add Plaque**, **Remove Plaque**, **Constrict Wall**, or **Dilate Wall** directly in the HUD (color-coded brush cursor; `Shift + Right-Drag` quick-inverts; **Reset Wall** clears plaque & tone).

### 2. Living Wet-Mount Microscope Slide (`10,000` 3D RBCs)
A static wet-mount human blood slide (`800 × 500 × 16 µm`) with grounded coverslip settling:
- **Zero-Flicker World-Space 3D Evans–Fung Optics:** Singularity-free Evans & Fung (1972) evaluation (`V = 94.08 µm³`, `2.57 µm` rim, `0.81 µm` dimple), Gaussian **RDW-CV `≈ 12.9%`**, exact **Evans–Fung convex-hull `disc_extent()`** + Jacobi PBD excluded-volume projection + 8-pass startup relaxation, 28-step ray-marcher + 4-step bisection, cell-local echinocyte crenation, dual-face axial flattening, smooth lateral indentation, and **foreground-masked 16-tap Vogel disk bokeh (`Focus Z`)**.
- **Non-Clipping Scientific CMOS Spectral Hemoglobin & Wet-Mount Optics:** CPU-precomputed `128×128` **Prahl OMLC spectral Beer–Lambert LUT** (`400–700 nm`, `2.5 nm` step, `0–128 µm` range, `414`/`430` Soret + `542`/`555`/`576`/`590` Q-bands, `3200 K` tungsten-halogen lamp, non-negative CMOS Bayer RGB filter curves eliminating `XYZ→sRGB` `r > 1.0` clipping!), **per-cell Snell/Fresnel rim optical depth** across ALL overlapping cells, subtle high-NA lateral chromatic aberration, Poisson shot noise, **paired dark + bright Becke lines**, and **biconcave diverging-lens focal inversion**.
- **Tight Curved & Branched Rouleaux:** Matched `~30–40 nm` depletion gap (zero poker-chip tire gaps!), sinuous `5–12`-cell curved chains, Y/T branching, shear-rate disaggregation (Neu & Meiselman), and grounded coverslip settling.
- **4 Coherent Microscopy Modes (`O`):** `Unstained Brightfield`, soft pearlescent bias-retarded sinusoidal `Nomarski DIC` (`sin²` OPD interference), strictly monochrome `546 nm` 2-scale Fourier Zernike positive `Phase Contrast` (authentic shade-off & phase reversal), and hollow `Cardioid Darkfield` (isotropic silver-pearl front rims + depth-tested dancing blue-white Tyndall chylomicrons!).

### GPU Verification Captures (RTX 4070 · Vulkan · `1440×900`)

| Still Slide · Unstained Brightfield (CMOS Spectral LUT) | Still Slide · Nomarski DIC (Sinusoidal 3D Relief) |
|---|---|
| ![Unstained Brightfield 10,000 RBCs](docs/slide_field.png) | ![Nomarski DIC 3D RBCs](docs/slide_dic.png) |

| Still Slide · 546 nm Zernike Positive Phase Contrast | Still Slide · Cardioid Darkfield (+ Tyndall Chylomicrons) |
|---|---|
| ![Phase Contrast RBCs](docs/slide_phase.png) | ![Darkfield RBCs](docs/slide_darkfield.png) |

| Finite `21:1` Arteriole (`760 × 36 µm` · Living Parenchyma) | Mid-Vessel `100×` Nomarski DIC (Seamless SMCs & IEL) |
|---|---|
| ![Finite 21:1 Arteriole Full View](docs/vessel_full.png) | ![Mid-Vessel Nomarski DIC Histology](docs/vessel_dic.png) |

| `68%` Focal Atheroma (`7.89 mm/s` Throat · `4,918 s⁻¹`) | Finite `[0, 760 µm]` Endpoints (Zero Tiling!) |
|---|---|
| ![Focal Atheroma Stenosis](docs/vessel_plaque.png) | ![Finite Vessel Endpoints](docs/vessel_endpoints.png) |

| `100%` Total Occlusion (`0.00 µm` · `Q = 0.00%` Stasis) | Local Dilation (`1.50×`) + Local Vasospasm (`0.48×`) |
|---|---|
| ![Total Occlusion Kissing Seam and RBC Jamming](docs/vessel_occluded.png) | ![Local Vasodilation and Vasospasm](docs/vessel_dilate.png) |

| Vasoconstricted `0.56×` (Corrugated Endothelium & IEL) |
|---|
| ![Vasoconstricted Arteriole Buckled IEL](docs/vessel_constrict.png) |

---

## Controls

- **`Tab` (or top HUD tabs):** Switch between **Capillary / Vessel (21:1)** and **Microscope Slide**.
- **`O` (or HUD):** Cycle microscopy optics (`Brightfield` / `Nomarski DIC` / `Phase Contrast` / `Darkfield`).
- **Scroll Wheel:** Zoom smoothly · **`Shift + Scroll`:** Rack fine-focus knob (`Focus Z`).
- **Left-Drag / Click:** Pan camera · click any RBC to inspect its diameter, speed, 3D tilt, contact indentation, hemoglobin, and $\text{O}_2$ saturation.
- **Right-Drag:**
  - *Vessel Mode:* Applies the selected **Right-Click Brush Tool** (`Add Plaque`, `Remove Plaque`, `Constrict Wall`, `Dilate Wall`; `Shift + Right-Drag` inverts tool).
  - *Slide Mode:* Gentle micro-pipette push.
- **Keys:** `1`–`3` camera presets · **`[` / `]`** speed (**`0.01×`–`4×`**, plus logarithmic fine slider; default `0.08×` high-speed cam in vessel) · `Space` pause/resume · `H` toggle HUD.

---

## Build & Run

```bash
cargo run --release
```

Headless unit test, GPU benchmark, and 11-shot PNG capture:

```bash
cargo test --release
cargo run --release -- --bench 2 --capture docs
```

## License

MIT
