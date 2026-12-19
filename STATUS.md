# Primordial — Project Status & Handoff

- **Repo:** `C:\Users\thene\.gemini\antigravity\scratch\primordial` (`https://github.com/NeoLorenzo/Primordial`, branch `main`)
- **Stack:** Rust + `wgpu` (Vulkan) + `egui`, verified on NVIDIA GeForce RTX 4070 Laptop GPU.
- **Rust toolchain note (Windows PowerShell):** Always prepend `$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH";` before `cargo`. If the app window is open, move `target\release\primordial.exe` to `primordial.old.exe` before rebuilding.

## Current Scope (Strictly Locked by User)
Two focused cell-scale views only (NO heart model, NO white blood cells):
1. **Finite `21:1` Side-Cut Arteriole (`760 × 36 µm`, `x ∈ [0, 760]`):** Zero tiling/wrapping (`clamp()` on `plaque_bins` & `tone_bins`, non-wrapping spatial grid, fragment clipping at `0` / `760`, beveled perfusion-chamber optical cut edges), continuous infinite flux-weighted blood flow entering at `x = 0` and exiting at `x = 760`, **full `100%` total occlusion** (`0.00 µm` kissing seam, `Q = 0.00%` stasis, decaying upstream pressure-head compaction plug tapering into the seam, `1,676` stasis rouleaux cells, clean flush on reopen), **`128`-bin local vasoconstriction/vasodilation** (`tone_bins[128]`, `0.35×..1.55×`, `64 µm` `Depth32Float`, `7,000`-cell pool), **full radial RBC filling** on global & local dilation (one-shot affine radial stretch + area-weighted slot activation + 3D continuity `u_x, u_y, u_z` + Zydney–Colton outward diffusion), **Right-Click Brush Tool Selector** (`Add Plaque`, `Remove Plaque`, `Constrict Wall`, `Dilate Wall` + `Shift+Right-Drag` invert + `Reset Wall`), **speed down to `0.01×`** (8 presets + logarithmic fine slider + `[`/`]`), corrugated endothelium riding directly on buckled IEL, seamless jittered circumferential SMCs (constant axial pitch), upgraded atheroma (vacuolated foam macrophages, dark-bordered cholesterol needle clefts), and living intravital skeletal-muscle parenchyma.
2. **Still Microscope Slide (`800 × 500 × 16 µm`, `10,000` 3D RBCs):** Non-clipping `128×128` **scientific CMOS Bayer Prahl OMLC spectral Beer–Lambert LUT** (`400–700 nm`, `2.5 nm` step, `0–128 µm`, monotonic R/G/B with zero `XYZ→sRGB` `r > 1.0` clipping), per-cell Snell/Fresnel rim optical depth across ALL overlapping cells, exact Evans–Fung convex-hull `disc_extent()` + Jacobi PBD + 8-pass startup relaxation, tight `~30–40 nm` sinuous curved & Y-branched rouleaux (`52.1%`), grounded coverslip settling, cell-local echinocyte crenation, paired Becke lines, lateral chromatic aberration, Poisson shot noise, soft pearlescent bias-retarded sinusoidal **Nomarski DIC**, strictly monochrome `546 nm` 2-scale Fourier **Zernike positive Phase Contrast**, and hollow **Cardioid Darkfield** with depth-tested twinkling silver-blue **Tyndall chylomicrons**.

## Latest Verification Benchmarks & Captures (RTX 4070 · Vulkan)
- Build: `cargo build --release` — **0 warnings**.
- Tests: `cargo test --release` — **1 passed, 0 failed** (`sample_hb_transmittance_monotonic_no_clipping`).
- Headless verify & capture command:
  ```powershell
  .\target\release\primordial.exe --bench 2 --capture docs
  ```
- Uncontended RTX 4070 peak (prior to concurrent open window): `0.24 ms/frame` Still Slide compute (`70×` real-time), `2.03 ms/frame` (`~494 FPS`) `1440×900` render, `0.20 ms/frame` Vessel compute.
- Final pass run (with concurrent open Primordial window + exact convex-hull `disc_extent` + depth-tested darkfield chylomicrons):
  - Still Slide: `10,000` RBCs, `rouleaux=5211 (52.1%)`, `O2=96.9%`, `~89 FPS` shared GPU.
  - Healthy `21:1` Vessel (`0.08×`): `RBCs=2755 (H_T=33.5%)`, `peak=5.39 mm/s`, `avg=3.43 mm/s`, `shear=970 s^-1`, `Re=0.057`, `Q=100%`.
  - `68%` Focal Atheroma: `min_lumen=11.5 µm`, `RBCs=2528 (H_T=33.5%)`, `Q=51.9%`, `peak_throat=7.89 mm/s`, `peak_shear=4918 s^-1`, `parachutes=12`, `Re=0.030`.
  - `100%` Total Occlusion: `min_lumen=0.00 µm`, `Q=0.00%`, `seal=[362.2..403.8] µm`, `RBCs=2398`, `avg=0.021 mm/s`, `rouleaux=1676`.
  - Flush After Reopen: `min_lumen=36.0 µm`, `Q=100.0%`, `peak=5.28 mm/s`, `avg=3.28 mm/s`.
  - Local Dilate (`1.50×`) + Spasm (`0.48×`): `min_lumen=17.3 µm`, `RBCs=2916 (H_T=33.5%)`, `Q=50.9%`, `peak_shear=4416 s^-1`.
  - Vasoconstricted `0.56×`: `min_lumen=20.2 µm`, `RBCs=864 (H_T=33.5%)`, `Q=9.8%`, `shear=170 s^-1`.
- 11 Captures in `docs/`: `slide_field.png`, `slide_dic.png`, `slide_phase.png`, `slide_darkfield.png`, `vessel_full.png`, `vessel_dic.png`, `vessel_plaque.png`, `vessel_endpoints.png`, `vessel_occluded.png`, `vessel_dilate.png`, `vessel_constrict.png`.

## Key Files
- `src/optics.rs` — Non-clipping scientific CMOS Bayer Prahl OMLC spectral Beer–Lambert LUT (`128×128`, `0–128 µm`, `2.5 nm` step, `3200 K` lamp).
- `src/types.rs` — GPU structs & constants (`VesselBrushTool`, `VESSEL_RBCS_CAP = 7_000`, `VESSEL_DEPTH_UM = 64.0`, `BUCKET_CAP = 48`, `TONE_MIN = 0.35`, `TONE_MAX = 1.55`, `SEAL_MIN_RY_UM = 1.35`).
- `src/sim.rs` — Finite non-wrapping `paint_plaque` / `paint_tone`, `128`-bin `tone_bins` + `gpu_tone_prev` stretch tracking, `100%` occlusion seal detection & `occl_compaction`, peak throat shear, 8-pass slide overlap relaxation, longer curved Y-branched rouleaux seeding.
- `src/renderer.rs` — `fs_absorb` + `Depth32Float` `fs_front` + `tex_hb_lut` compositor + depth-tested `pls_df_pipe` for Cardioid Darkfield chylomicrons.
- `src/app.rs` & `src/main.rs` — `0.01×–4×` speed presets & log slider, `0–100%` stenosis + `100% Occlude`, Right-Click Brush Tool Selector, `Reset Wall`, total-occlusion stasis indicator, stuck-drag release safeguard, 11-shot headless verification.
- `src/shaders/common.wgsl` — Shared structs & Windkessel pulse (`wrap_x_delta` removed).
- `src/shaders/grid.wgsl` — `128×80` slide / `128×16` vessel (`VESSEL_GRID_HALF_H_UM = 36.0`, `BUCKET_CAP = 48`).
- `src/shaders/rbc_step.wgsl` — Exact Evans–Fung convex-hull `disc_extent`, finite grid, 3D continuity (`u_x, u_y, u_z`), affine radial stretch, slot activation, PBD separation, seal barrier & stasis rouleaux boost.
- `src/shaders/plasma_step.wgsl` — Finite clamped streamlines, radial stretch, seal barrier, inlet respawn.
- `src/shaders/render_rbc3d.wgsl` — 28-step ray-marcher, finite `[0, 760]` clip, tight gated rouleaux flattening (`k = 0.10`), per-cell Snell/Fresnel `.b` rim depth, stronger parachutes, cell-local echinocyte crenation.
- `src/shaders/render_particles.wgsl` — Depth-tested Tyndall silver-blue chylomicrons in Cardioid Darkfield only.
- `src/shaders/render_composite.wgsl` — Coherent Brightfield/DIC/Phase/Darkfield optics, finite perfusion-aperture boundaries, corrugated endothelium/IEL, seamless SMCs, kissing occlusion seam, living parenchyma, color-coded brush rings.
- `src/shaders/stats.wgsl` — Live GPU telemetry reduction.

## Important Constraints
- Never add AI attribution in git commits, PRs, or docs.
- NVIDIA Vulkan safety: never return a WGSL struct containing `bool`, and never dynamically index a WGSL `let` array.
- Done means checked: `0` warnings, unit tests + GPU verification run, and visually inspect every captured PNG via `read_file`.
