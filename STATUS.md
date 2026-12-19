# Primordial — Project Status & Handoff

- **Repo:** `C:\Users\thene\.gemini\antigravity\scratch\primordial` (`https://github.com/NeoLorenzo/Primordial`, branch `main`)
- **Stack:** Rust + `wgpu` (Vulkan) + `egui`, verified on NVIDIA GeForce RTX 4070 Laptop GPU.
- **Rust toolchain note (Windows PowerShell):** Always prepend `$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH";` before `cargo`. If the app window is open, move `target\release\primordial.exe` to `primordial.old.exe` before rebuilding.

## Current Scope (Strictly Locked by User)
Two focused cell-scale views only (NO heart model, NO white blood cells yet):
1. **Straight `21:1` Side-Cut Vessel / Arteriole (`760 × 36 µm`):** `3,200` real `7.82 µm` 3D RBCs (`~37%` microvascular hematocrit), pulsatile `72 BPM` Windkessel flow (`0.1×`–`8×` real-time speed), Hagen–Poiseuille $Q \propto R^4$ resistance, Venturi acceleration $(R_0/R)^2$ & streamline funneling around plaques, Fåhræus–Lindqvist axial lift, Jeffery tumbling, parachute cupping, interactive vasodilation/vasoconstriction (`16–54 µm`), and right-drag interactive plaque sculpting.
2. **Still Microscope Slide (`800 × 500 × 16 µm`):** `10,000` 3D biconcave RBCs, world-space singularity-free 18-step oblate-ellipsoid ray-marcher + 4-step bisection + 6-tap central-difference normals, continuous `FilterMode::Linear` sub-pixel `Focus Z` bokeh, 4 microscopy optics modes (`Unstained Brightfield`, `Nomarski DIC`, `Phase Contrast`, `Darkfield`), reversible Rouleaux stacking, soft-body contact indentation, and `Dissolved O₂` control.

## Current Baseline Benchmarks & Captures (RTX 4070, commit `0d9012a`)
- Build: `cargo build --release` — **0 warnings**.
- Headless verify & capture command:
  ```powershell
  .\target\release\primordial.exe --bench 2 --capture docs
  ```
- Still Slide: `0.27 ms/frame` compute, `1.57 ms/frame (~637 FPS)` `1440×900` render (`docs/slide_field.png`, `docs/slide_dic.png`).
- Straight `21:1` Vessel: `0.26 ms/frame` compute (`docs/vessel_full.png`, `docs/vessel_plaque.png` with `68%` focal plaque).

## Key Files
- `src/types.rs` — All GPU structs & constants (`Rbc3D`, `Plasma3D`, `SimParams`, `CameraUniforms`, `PLAQUE_BINS = 128`).
- `src/sim.rs` — GPU compute orchestration, exact wall-clock substepping (`<= 1/120 s`), Hagen–Poiseuille $R^4$ integration, interactive plaque painting.
- `src/renderer.rs` — 2-pass optical renderer (`fs_absorb` Beer–Lambert + hardware `Depth32Float` `fs_front` + continuous bilinear composite).
- `src/app.rs` & `src/main.rs` — `egui` HUD, interactive camera/plaque/focus controls, headless benchmark & PNG capture.
- `src/shaders/common.wgsl` — Shared structs & Windkessel pulse math.
- `src/shaders/grid.wgsl` — `128 × 80` spatial hash.
- `src/shaders/rbc_step.wgsl` — 3D RBC mechanics for Slide + Straight `21:1` Vessel.
- `src/shaders/plasma_step.wgsl` — Subtle plasma chylomicrons (optical depth only).
- `src/shaders/render_rbc3d.wgsl` — World-space Evans–Fung ray-marcher & Beer–Lambert hemoglobin optics.
- `src/shaders/render_particles.wgsl` — `fs_absorb`-only plasma specks.
- `src/shaders/render_composite.wgsl` — Wet-mount microscopy optics (Brightfield / DIC / Phase / Darkfield) + vessel histology & plaque rendering.
- `src/shaders/stats.wgsl` — Live GPU telemetry reduction.

## Important Constraints
- Never add AI attribution in git commits, PRs, or docs.
- NVIDIA Vulkan safety: never return a WGSL struct containing `bool`, and never dynamically index a WGSL `let` array.
- Done means checked: `0` warnings, GPU verification run, and visually inspect every captured PNG via `read_file`.
