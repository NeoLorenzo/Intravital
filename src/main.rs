mod app;
mod renderer;
mod sim;
mod types;

use crate::renderer::MicroscopeRenderer;
use crate::sim::Simulation;
use crate::types::*;
use std::time::Instant;

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let args: Vec<String> = std::env::args().collect();
    let mut bench_ticks: Option<u32> = None;
    let mut initial_cells: u32 = 260;
    let mut seed: u64 = 42;
    let mut screenshot_path: Option<String> = None;
    let mut closeup_path: Option<String> = None;
    let mut darkfield_path: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--bench" => {
                i += 1;
                if i < args.len() { bench_ticks = args[i].parse().ok(); }
            }
            "--initial" => {
                i += 1;
                if i < args.len() {
                    if let Ok(v) = args[i].parse() { initial_cells = v; }
                }
            }
            "--seed" => {
                i += 1;
                if i < args.len() {
                    if let Ok(v) = args[i].parse() { seed = v; }
                }
            }
            "--screenshot" => {
                i += 1;
                if i < args.len() { screenshot_path = Some(args[i].clone()); }
            }
            "--closeup" => {
                i += 1;
                if i < args.len() { closeup_path = Some(args[i].clone()); }
            }
            "--darkfield" => {
                i += 1;
                if i < args.len() { darkfield_path = Some(args[i].clone()); }
            }
            _ => {}
        }
        i += 1;
    }

    if let Some(ticks) = bench_ticks {
        run_headless_bench(ticks, initial_cells, seed, screenshot_path, closeup_path, darkfield_path);
    } else if let Err(e) = app::App::new(initial_cells, seed).run() {
        eprintln!("Primordial error: {e}");
        std::process::exit(1);
    }
}

fn run_headless_bench(
    ticks: u32,
    initial_cells: u32,
    seed: u64,
    screenshot_path: Option<String>,
    closeup_path: Option<String>,
    darkfield_path: Option<String>,
) {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("No GPU adapter found");

    let info = adapter.get_info();
    println!("GPU: {} ({:?})", info.name, info.backend);

    let mut limits = wgpu::Limits::default();
    limits.max_storage_buffers_per_shader_stage =
        adapter.limits().max_storage_buffers_per_shader_stage.min(16);
    limits.max_buffer_size = adapter.limits().max_buffer_size.min(512 * 1024 * 1024);

    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("bench_device"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .expect("request_device failed");

    let mut sim = Simulation::new(&device, &queue, initial_cells, seed);
    let s0 = sim.read_stats(&device, &queue, true);
    let initial_carbon = s0.total_carbon;
    println!(
        "Tick     0 | cells={:4} (div={:2} adh={:4}) | CARBON={:6} | Lip={:5} Pig={:4} Enz={:4} Fib={:4} DNA={:4} ATP={:4} Mon={:5} Org={:5}",
        s0.live_cells, s0.dividing_cells, s0.adhered_cells, s0.total_carbon,
        s0.total_membrane_beads, s0.count_pigment, s0.count_enzyme, s0.count_fiber, s0.count_dna,
        s0.count_atp, s0.count_monomer, s0.count_organic,
    );

    let sample_interval = (ticks / 8).clamp(50, 500);
    let t_start = Instant::now();
    let mut done = 0u32;
    while done < ticks {
        let step = sample_interval.min(ticks - done);
        sim.step_batch(&device, &queue, step);
        done += step;
        let s = sim.read_stats(&device, &queue, true);
        let drift = s.total_carbon as i64 - initial_carbon as i64;
        println!(
            "Tick {:5} | cells={:4} (div={:2} adh={:4} +{} -{}) | CARBON={:6} ({:+}) | Lip={:5} Pig={:4} Enz={:4} Fib={:4} DNA={:4} ATP={:4} Mon={:5} Org={:5} | gen={}",
            done,
            s.live_cells, s.dividing_cells, s.adhered_cells, s.births, s.deaths,
            s.total_carbon, drift,
            s.total_membrane_beads, s.count_pigment, s.count_enzyme, s.count_fiber, s.count_dna,
            s.count_atp, s.count_monomer, s.count_organic, s.max_generation,
        );
    }
    device.poll(wgpu::Maintain::Wait);
    let elapsed = t_start.elapsed().as_secs_f64();
    let ms_per_tick = (elapsed * 1000.0) / (ticks.max(1) as f64);
    println!(
        "Benchmark complete: {} ticks in {:.3}s ({:.3} ms/tick, {:.0} ticks/sec)",
        ticks,
        elapsed,
        ms_per_tick,
        ticks as f64 / elapsed.max(1e-6)
    );

    let focus = sim
        .find_featured_cluster(&device, &queue)
        .map(|(pos, count, lin)| {
            println!("Featured cluster: {count} cells (lineage #{lin}) at ({:.1}, {:.1})", pos[0], pos[1]);
            pos
        })
        .unwrap_or(DISH_CENTER);

    if screenshot_path.is_some() || closeup_path.is_some() || darkfield_path.is_some() {
        let mut renderer = MicroscopeRenderer::new(&device, &sim, wgpu::TextureFormat::Rgba8Unorm, 1600, 1000);

        if let Some(path) = screenshot_path {
            let cam = CameraUniforms {
                center: DISH_CENTER,
                viewport: [1600.0, 1000.0],
                zoom: 0.45,
                world_size: WORLD_SIZE,
                dish_radius: DISH_RADIUS,
                time: sim.params.time,
                lens_mode: 0,
                fluid_res: FLUID_RES,
                selected_cell: INVALID_ID,
                selected_lineage: INVALID_ID,
                show_fluid_overlay: 1.0,
                optical_contrast: 1.05,
                brush_active: 0.0,
                _pad0: 0.0,
                brush_pos_rad: [0.0, 0.0, 0.0, sim.params.lamp_angle],
            };
            renderer
                .render_to_png(&device, &queue, &sim, &cam, 1600, 1000, &path)
                .expect("macro screenshot failed");
            println!("Saved DIC full Petri dish render -> {path}");
        }

        if let Some(path) = closeup_path {
            let cam = CameraUniforms {
                center: focus,
                viewport: [1600.0, 1000.0],
                zoom: 9.2, // Close enough to see flexing lipid bilayers, DNA strands, fibers, pigment & ATP!
                world_size: WORLD_SIZE,
                dish_radius: DISH_RADIUS,
                time: sim.params.time,
                lens_mode: 0,
                fluid_res: FLUID_RES,
                selected_cell: INVALID_ID,
                selected_lineage: INVALID_ID,
                show_fluid_overlay: 1.0,
                optical_contrast: 1.12,
                brush_active: 0.0,
                _pad0: 0.0,
                brush_pos_rad: [0.0, 0.0, 0.0, sim.params.lamp_angle],
            };
            renderer
                .render_to_png(&device, &queue, &sim, &cam, 1600, 1000, &path)
                .expect("closeup screenshot failed");
            println!("Saved DIC close-up sub-cellular render -> {path}");
        }

        if let Some(path) = darkfield_path {
            let cam = CameraUniforms {
                center: focus,
                viewport: [1600.0, 1000.0],
                zoom: 9.2,
                world_size: WORLD_SIZE,
                dish_radius: DISH_RADIUS,
                time: sim.params.time,
                lens_mode: 1, // Real Optical Darkfield!
                fluid_res: FLUID_RES,
                selected_cell: INVALID_ID,
                selected_lineage: INVALID_ID,
                show_fluid_overlay: 1.0,
                optical_contrast: 1.15,
                brush_active: 0.0,
                _pad0: 0.0,
                brush_pos_rad: [0.0, 0.0, 0.0, sim.params.lamp_angle],
            };
            renderer
                .render_to_png(&device, &queue, &sim, &cam, 1600, 1000, &path)
                .expect("darkfield screenshot failed");
            println!("Saved Real Darkfield close-up sub-cellular render -> {path}");
        }
    }
}
