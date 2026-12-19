# Primordial — Project Status & Handoff

- **Repo:** `C:\Users\thene\.gemini\antigravity\scratch\primordial` (`https://github.com/NeoLorenzo/Primordial`, branch `main`)
- **Stack:** Rust + `wgpu` (Vulkan) + `egui`, verified on NVIDIA GeForce RTX 4070 Laptop GPU.
- **Rust toolchain note (Windows PowerShell):** Always prepend `$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH";` before `cargo`. If the app window is open, move `target\release\primordial.exe` to `primordial.old.exe` before rebuilding.

## Current Scope (Strictly Locked by User)
Two focused cell-scale views only (NO heart model, NO white blood cells yet):
1. **Straight `21:1` Side-Cut Arteriole (`760 × 36 µm`):** Pries–Secomb `H_T = 33.5%` dynamic pool scaling (`864` constricted / `2,755` healthy / up to `6,400` dilated), `3.9 mm/s` mean physiological flow (`~970 s⁻¹` wall shear, `Re ≈ 0.057` Stokes regime, default `0.08×` high-speed cam), damped arteriolar Windkessel pulse (`72 BPM`, `PI ≈ 0.26`), exact elliptical Boussinesq/Poiseuille resistance, non-Newtonian blunted plug profile (`k = 2.85`, true no-slip), continuity acceleration (`8.25 mm/s` throat peak at `68%` focal stenosis) + smooth post-stenotic shear-induced dispersion, dynamic Fåhræus–Lindqvist CFL (`~2–3 µm`) + shear-compressed glycocalyx, exact 3D Jeffery tumbling (`B = -0.805`) + `Ca` tank-treading/swinging + downstream-signed parachutes, area-conserving Tunica Media (`16–54 µm` lumen inside `60 µm` `world_depth`), organic buckled fenestrated IEL, soft ovoid cross-sectioned SMCs, endothelial nuclear bumps, wavy adventitial collagen, and two pathologies (`Atheroma` scaled illustrative demo vs `Hyaline Arteriolosclerosis` authentic `36 µm` pathology).
2. **Still Microscope Slide (`800 × 500 × 16 µm`):** `10,000` 3D Evans–Fung RBCs (`V = 94.08 µm³`, Gaussian `RDW-CV ≈ 12.9%`), singularity-free world-space 26-step ray-marcher (exact `f_out` exit remainder, generous `H_b`), volume-conserving elongation/squash, dual-face axial flattening (`deform.y`), smooth lateral indentation, foreground-masked 16-tap Vogel disk bokeh (`Focus Z`), CPU-precomputed `128×128` **Prahl OMLC spectral Beer–Lambert LUT** (`400–700 nm` incl. `414`/`430 nm` Soret peaks, `3200 K` halogen → linear sRGB → exact sRGB gamma), corrected Becke line & diverging-lens inversion, reversible curved Rouleaux (`40 nm` depletion gap, shear-rate breakup, Y-branching, physiological settling), and 4 optically coherent microscopy modes (`Unstained Brightfield`, optical-sectioned `Nomarski DIC`, Zernike positive `Phase Contrast`, hollow `Darkfield`).

## Latest Verification Benchmarks & Captures (RTX 4070 · Vulkan)
- Build: `cargo build --release` — **0 warnings**.
- Tests: `cargo test --release` — **1 passed, 0 failed**.
- Headless verify & capture command:
  ```powershell
  .\target\release\primordial.exe --bench 2 --capture docs
  ```
- Still Slide (`10,000` RBCs): `0.26–0.37 ms/frame` compute (`45–64×` real-time), `2.48–3.51 ms/frame` (`~285–404 FPS`) `1440×900` render (`rouleaux=37.2%`, `indented=2499`, `O2=96.9%`).
- Straight `21:1` Arteriole (`0.08×` high-speed cam): `0.21–0.29 ms/frame` compute, `RBCs=2755 (H_T=33.5%)`, `peak=5.42 mm/s`, `avg=3.94 mm/s`, `shear=970 s^-1`, `Re=0.057`, `Q=100%`.
- `68%` Focal Atheroma: `min_lumen=12.2 µm`, `RBCs=2533 (H_T=33.5%)`, `Q=54.5%`, `peak_throat=8.25 mm/s`, `Re=0.010`.
- Vasoconstricted `0.56×`: `min_lumen=20.2 µm`, `RBCs=864 (H_T=33.5%)`, `Q=9.8%` (`0.56⁴`), `shear=170 s^-1`.
- Captures in `docs/`: `slide_field.png`, `slide_dic.png`, `slide_phase.png`, `slide_darkfield.png`, `vessel_full.png`, `vessel_dic.png`, `vessel_plaque.png`, `vessel_constrict.png`.

## Key Files
- `src/optics.rs` — Prahl OMLC spectral Beer–Lambert LUT builder (`128×128` RGBA16F, `400–700 nm`, `414`/`430 nm` Soret peaks, `3200 K` halogen white balance).
- `src/types.rs` — All GPU structs & constants (`Rbc3D`, `Plasma3D`, `SimParams`, `CameraUniforms`, `PLAQUE_BINS = 128`, `VESSEL_DEPTH_UM = 60.0`, `VESSEL_TARGET_HT = 0.335`).
- `src/sim.rs` — GPU compute orchestration, exact elliptical Poiseuille conductance, dynamic `H_T` pool scaling, Gaussian RDW, curved Rouleaux seeding, tight substepping (`<= 1/600 s` vessel, `<= 1/120 s` slide).
- `src/renderer.rs` — 2-pass optical renderer (`fs_absorb` additive oxy/deoxy paths + hardware `Depth32Float` `fs_front` + `tex_hb_lut` linear→sRGB composite).
- `src/app.rs` & `src/main.rs` — `egui` HUD (with `Atheroma (scaled)` vs `Hyaline (36 µm)` pathology toggle, `0.08×` cam default, shear/`Re`/`H_T` telemetry), headless tests & 8-shot PNG capture.
- `src/shaders/common.wgsl` — Shared structs & damped arteriolar Windkessel pulse (`PI ≈ 0.26`).
- `src/shaders/grid.wgsl` — `128×80` slide hash / `128×16` active-band vessel hash.
- `src/shaders/rbc_step.wgsl` — 3D RBC mechanics (`k_drag = 220`, blunted plug `k = 2.85`, CFL lift, Jeffery + `Ca` TT/swinging, downstream parachutes, shear-rate Rouleaux, post-stenotic dispersion).
- `src/shaders/plasma_step.wgsl` — Divergence-free plasma chylomicron streamlines (optical `.b` channel only).
- `src/shaders/render_rbc3d.wgsl` — World-space Evans–Fung 26-step ray-marcher, volume-conserving deform, dual-face flattening, `(L_oxy, L_deoxy, ret_w, L_total)`.
- `src/shaders/render_particles.wgsl` — `fs_absorb`-only `.b` plasma specks.
- `src/shaders/render_composite.wgsl` — Linear→sRGB compositor, 16-tap Vogel bokeh, coherent Brightfield/DIC/Phase/Darkfield optics, unified arteriolar wall & plaque histology.
- `src/shaders/stats.wgsl` — Live GPU telemetry reduction (`50,000 µm/s` ceiling).

## Realism Audit Summary (Fixed in This Upgrade)
- Fixed all 16 original mathematical/rendering bugs (ray-marcher `f_out - 0.5` bias, missing linear→sRGB gamma, vessel `dy` grid misses, `43.2 µm` dilation depth clip, `124–195%` constricted `H_T`, elliptical Poiseuille conductance formula, unmasked `lens_sign` halo, Rouleaux `target_sp < eq_dist` fighting, 50% backward parachutes, speed-based Rouleaux breakup, middle-rouleau indentation cancellation, `H_b` rim clipping, substep/Euler clamping, missing `plasma_step` `u_y`, wall-poking RBCs, `2400 µm/s` speed ceiling) plus `k_drag = 220` Stokes tracking and unsharp-mask throat speckling.

## Important Constraints
- Never add AI attribution in git commits, PRs, or docs.
- NVIDIA Vulkan safety: never return a WGSL struct containing `bool`, and never dynamically index a WGSL `let` array.
- Done means checked: `0` warnings, unit tests + GPU verification run, and visually inspect every captured PNG via `read_file`.
