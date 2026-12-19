mod app;
mod renderer;
mod sim;
mod types;

use crate::renderer::BloodRenderer;
use crate::sim::Simulation;
use crate::types::*;
use std::time::Instant;

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let args: Vec<String> = std::env::args().collect();
    let mut bench_ticks: Option<u32> = None;
    let mut rbc_count: u32 = 420;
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
            "--rbcs" => {
                i += 1;
                if i < args.len() {
                    if let Ok(v) = args[i].parse() { rbc_count = v; }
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
        run_headless_bench(ticks, rbc_count, seed, screenshot_path, closeup_path, darkfield_path);
    } else if let Err(e) = app::App::new(rbc_count, seed).run() {
        eprintln!("Primordial error: {e}");
        std::process::exit(1);
    }
}

fn run_headless_bench(
    ticks: u32,
    rbc_count: u32,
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

    let mut sim = Simulation::new(&device, &queue, rbc_count, seed);
    let s0 = sim.read_stats(&device, &queue, true);
    println!(
        "Tick     0 | RBCs={:3} intact ({:2} burst, {:3} rouleaux) | Hb={:5} ({} spilled) | O2={:5.1}% | ATP={} | Plt={} | Plasma={}",
        s0.intact_rbcs, s0.hemolyzed_rbcs, s0.rouleaux_rbcs, s0.total_hb, s0.spilled_hb,
        s0.mean_o2_pct, s0.total_atp, s0.total_platelets, s0.total_plasma
    );

    let sample = (ticks / 6).clamp(100, 500);
    let t_start = Instant::now();
    let mut done = 0u32;
    while done < ticks {
        let step = sample.min(ticks - done);
        sim.step_batch(&device, &queue, step);
        done += step;
        let s = sim.read_stats(&device, &queue, true);
        println!(
            "Tick {:5} | RBCs={:3} intact ({:2} burst, {:3} rouleaux, {:2} sickle) | Hb={:5} ({} spilled) | O2={:5.1}% | Stretch=+{:.2}%",
            done, s.intact_rbcs, s.hemolyzed_rbcs, s.rouleaux_rbcs, s.sickled_rbcs,
            s.total_hb, s.spilled_hb, s.mean_o2_pct, s.mean_stretch_pct * 0.1
        );
    }
    device.poll(wgpu::Maintain::Wait);
    let elapsed = t_start.elapsed().as_secs_f64();
    println!(
        "Benchmark complete: {} ticks in {:.3}s ({:.3} ms/tick, {:.0} ticks/sec)",
        ticks, elapsed, (elapsed * 1000.0) / ticks.max(1) as f64, ticks as f64 / elapsed.max(1e-6)
    );

    let focus = sim.find_featured_rbc_cluster(&device, &queue);
    println!("Featured RBC cluster at ({:.1}, {:.1})", focus[0], focus[1]);

    if screenshot_path.is_some() || closeup_path.is_some() || darkfield_path.is_some() {
        let mut renderer = BloodRenderer::new(&device, &sim, wgpu::TextureFormat::Rgba8Unorm, 1600, 1000);

        if let Some(path) = screenshot_path {
            let cam = CameraUniforms {
                center: DISH_CENTER,
                viewport: [1600.0, 1000.0],
                zoom: 0.45,
                world_size: WORLD_SIZE,
                dish_radius: DISH_RADIUS,
                time: sim.params.time,
                view_mode: 0,
                fluid_res: FLUID_RES,
                selected_cell: INVALID_ID,
                o2_gradient_mode: sim.params.o2_gradient_mode,
                dish_oxygen: sim.params.dish_oxygen,
                contrast: 1.05,
                brush_active: 0.0,
                _pad0: 0.0,
                brush_pos_rad: [0.0; 4],
            };
            renderer.render_to_png(&device, &queue, &sim, &cam, 1600, 1000, &path).expect("macro failed");
            println!("Saved full Petri dish render -> {path}");
        }

        if let Some(path) = closeup_path {
            let cam = CameraUniforms {
                center: focus,
                viewport: [1600.0, 1000.0],
                zoom: 7.5,
                world_size: WORLD_SIZE,
                dish_radius: DISH_RADIUS,
                time: sim.params.time,
                view_mode: 0,
                fluid_res: FLUID_RES,
                selected_cell: INVALID_ID,
                o2_gradient_mode: sim.params.o2_gradient_mode,
                dish_oxygen: sim.params.dish_oxygen,
                contrast: 1.08,
                brush_active: 0.0,
                _pad0: 0.0,
                brush_pos_rad: [0.0; 4],
            };
            renderer.render_to_png(&device, &queue, &sim, &cam, 1600, 1000, &path).expect("closeup failed");
            println!("Saved crowded RBC interior close-up -> {path}");
        }

        if let Some(path) = darkfield_path {
            let cam = CameraUniforms {
                center: focus,
                viewport: [1600.0, 1000.0],
                zoom: 7.5,
                world_size: WORLD_SIZE,
                dish_radius: DISH_RADIUS,
                time: sim.params.time,
                view_mode: 1, // Molecular Cutaway dark stage!
                fluid_res: FLUID_RES,
                selected_cell: INVALID_ID,
                o2_gradient_mode: sim.params.o2_gradient_mode,
                dish_oxygen: sim.params.dish_oxygen,
                contrast: 1.12,
                brush_active: 0.0,
                _pad0: 0.0,
                brush_pos_rad: [0.0; 4],
            };
            renderer.render_to_png(&device, &queue, &sim, &cam, 1600, 1000, &path).expect("darkfield failed");
            println!("Saved molecular cutaway close-up -> {path}");
        }
    }
}
