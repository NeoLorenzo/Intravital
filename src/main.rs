mod app;
mod renderer;
mod sim;
mod types;

use app::build_camera_uniforms;
use renderer::SlideRenderer;
use sim::Simulation;
use std::time::Instant;
use types::*;

fn run_headless(ticks: u32, capture_dir: Option<String>) {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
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
    limits.max_storage_buffers_per_shader_stage = 8;
    limits.max_buffer_size = 512 * 1024 * 1024;
    limits.max_storage_buffer_binding_size = 256 * 1024 * 1024;

    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("headless_device"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .expect("Failed to create GPU device");

    let w = 1440u32;
    let h = 900u32;

    // 1. Verify MODE 0: PURE STILL MICROSCOPE SLIDE (10,000 realistic 3D RBCs)
    let mut sim = Simulation::new(&device, &queue, 2026_0701, SimMode::StillSlide);
    let t0 = Instant::now();
    sim.step_batch(&device, &queue, ticks);
    device.poll(wgpu::Maintain::Wait);
    let dt_slide = t0.elapsed().as_secs_f64();
    let st_slide = sim.read_stats(&device, &queue);

    println!(
        "[Still Slide] {ticks} ticks (10,000 3D RBCs) in {:.3}s ({:.3} ms/tick | {:.0} ticks/sec)",
        dt_slide,
        (dt_slide * 1000.0) / ticks.max(1) as f64,
        ticks as f64 / dt_slide.max(1e-6)
    );
    println!(
        "  intact={} rouleaux={} ({:.1}%) edge_on={} indented={} contacts/cell={:.2} O2={:.1}%",
        st_slide.intact_rbcs,
        st_slide.rouleaux_rbcs,
        (st_slide.rouleaux_rbcs as f32 / st_slide.intact_rbcs.max(1) as f32) * 100.0,
        st_slide.edge_on_rbcs,
        st_slide.indented_rbcs,
        st_slide.mean_contacts,
        st_slide.mean_o2_pct
    );

    let mut renderer = SlideRenderer::new(&device, &sim, wgpu::TextureFormat::Rgba8Unorm, w, h);

    if let Some(ref dir) = capture_dir {
        let cam_field = build_camera_uniforms(400.0, 250.0, 10.5, 8.0, w as f32, h as f32, &sim.params, 0);
        renderer.render_to_png(&device, &queue, &sim, &cam_field, w, h, &format!("{dir}/slide_field.png")).expect("slide_field");
        println!("Saved {dir}/slide_field.png");

        let cam_close = build_camera_uniforms(400.0, 250.0, 26.0, 8.0, w as f32, h as f32, &sim.params, 0);
        renderer.render_to_png(&device, &queue, &sim, &cam_close, w, h, &format!("{dir}/slide_closeup.png")).expect("slide_closeup");
        println!("Saved {dir}/slide_closeup.png");

        let cam_phase = build_camera_uniforms(400.0, 250.0, 12.0, 8.0, w as f32, h as f32, &sim.params, 1);
        renderer.render_to_png(&device, &queue, &sim, &cam_phase, w, h, &format!("{dir}/slide_phase.png")).expect("slide_phase");
        println!("Saved {dir}/slide_phase.png");
    }

    // 2. Verify MODE 1: HUMAN DOUBLE-LOOP CIRCULATORY SYSTEM (Beating Heart + Valves + Lungs + Tissue!)
    sim.set_mode_and_reset(&device, &queue, SimMode::Circulatory, 2026_0702);
    let t1 = Instant::now();
    sim.step_batch(&device, &queue, ticks);
    device.poll(wgpu::Maintain::Wait);
    let dt_circ = t1.elapsed().as_secs_f64();
    let st_circ = sim.read_stats(&device, &queue);

    println!(
        "[Circulatory] {ticks} ticks (5,600 3D RBCs, 72 BPM Heart) in {:.3}s ({:.3} ms/tick | {:.0} ticks/sec)",
        dt_circ,
        (dt_circ * 1000.0) / ticks.max(1) as f64,
        ticks as f64 / dt_circ.max(1e-6)
    );
    println!(
        "  intact={} arterial(O2+)={} venous(O2-)={} avg_flow={:.1} um/s indented={} mean_O2={:.1}%",
        st_circ.intact_rbcs,
        st_circ.arterial_rbcs,
        st_circ.venous_rbcs,
        st_circ.mean_speed_um_s,
        st_circ.indented_rbcs,
        st_circ.mean_o2_pct
    );

    if let Some(ref dir) = capture_dir {
        // Full double-loop circulatory system overview
        let cam_full = build_camera_uniforms(600.0, 380.0, 1.12, 12.0, w as f32, h as f32, &sim.params, 0);
        renderer.render_to_png(&device, &queue, &sim, &cam_full, w, h, &format!("{dir}/circ_full.png")).expect("circ_full");
        println!("Saved {dir}/circ_full.png");

        // Close-up of the Beating Heart + Animated One-Way Valves!
        let cam_heart = build_camera_uniforms(600.0, 380.0, 4.2, 12.0, w as f32, h as f32, &sim.params, 0);
        renderer.render_to_png(&device, &queue, &sim, &cam_heart, w, h, &format!("{dir}/circ_heart.png")).expect("circ_heart");
        println!("Saved {dir}/circ_heart.png");

        // Close-up of Tissue Capillaries (O2 unloading: arterial scarlet -> venous burgundy!)
        let cam_tiss = build_camera_uniforms(1015.0, 380.0, 4.8, 12.0, w as f32, h as f32, &sim.params, 0);
        renderer.render_to_png(&device, &queue, &sim, &cam_tiss, w, h, &format!("{dir}/circ_capillaries.png")).expect("circ_capillaries");
        println!("Saved {dir}/circ_capillaries.png");
    }
}

fn main() {
    env_logger::init();
    let args: Vec<String> = std::env::args().collect();

    let mut bench_ticks: Option<u32> = None;
    let mut capture_dir: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--bench" => {
                bench_ticks = args.get(i + 1).and_then(|s| s.parse().ok()).or(Some(500));
                i += 2;
            }
            "--capture" => {
                capture_dir = args.get(i + 1).cloned().or(Some("docs".to_string()));
                i += 2;
            }
            _ => i += 1,
        }
    }

    if let Some(ticks) = bench_ticks {
        run_headless(ticks, capture_dir);
    } else if capture_dir.is_some() {
        run_headless(500, capture_dir);
    } else {
        app::run_window();
    }
}
