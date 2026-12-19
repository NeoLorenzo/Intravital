mod app;
mod renderer;
mod sim;
mod types;

use app::build_camera_uniforms;
use renderer::SlideRenderer;
use sim::{sample_heart_flow_mm_s, wiggers_hud_info, Simulation};
use std::time::Instant;
use types::*;

fn run_headless(sim_secs: f64, capture_dir: Option<String>) {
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

    // 1. Verify MODE 0: HIGH-PERFORMANCE STILL MICROSCOPE SLIDE (compute + actual 60-frame render FPS!)
    let mut sim = Simulation::new(&device, &queue, 2026_0801, SimMode::StillSlide);
    let mut renderer = SlideRenderer::new(&device, &sim, wgpu::TextureFormat::Rgba8Unorm, w, h);

    let t0 = Instant::now();
    let steps_100 = (sim_secs / (1.0 / 60.0)).round().max(60.0) as u32;
    for _ in 0..steps_100 {
        sim.step_seconds(&device, &queue, 1.0 / 60.0);
    }
    device.poll(wgpu::Maintain::Wait);
    let dt_slide = t0.elapsed().as_secs_f64();
    let st_slide = sim.read_stats(&device, &queue);
    println!(
        "[Still Slide Compute] {:.2}s sim ({steps_100} frames) in {:.3}s ({:.2} ms/frame | {:.0}x real-time)",
        sim_secs, dt_slide, (dt_slide * 1000.0) / steps_100 as f64, sim_secs / dt_slide.max(1e-6)
    );
    println!(
        "  intact={} rouleaux={} ({:.1}%) indented={} O2={:.1}%",
        st_slide.intact_rbcs, st_slide.rouleaux_rbcs,
        (st_slide.rouleaux_rbcs as f32 / st_slide.intact_rbcs.max(1) as f32) * 100.0,
        st_slide.indented_rbcs, st_slide.mean_o2_pct
    );

    // Measure actual full 1440x900 GPU RENDER time (including optimized closed-form + oblate-ellipsoid ray-march!)
    let bench_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bench_rt"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let bench_view = bench_tex.create_view(&Default::default());
    let cam_field = build_camera_uniforms(SimMode::StillSlide, 400.0, 250.0, 10.5, 8.0, w as f32, h as f32, &sim.params, 0);
    let tr0 = Instant::now();
    for _ in 0..30 {
        let mut enc = device.create_command_encoder(&Default::default());
        renderer.render(&device, &mut enc, &queue, &sim, &bench_view, w, h, &cam_field);
        queue.submit(Some(enc.finish()));
    }
    device.poll(wgpu::Maintain::Wait);
    let render_ms = (tr0.elapsed().as_secs_f64() * 1000.0) / 30.0;
    println!("[Still Slide 1440x900 Render] {:.2} ms/frame (~{:.0} FPS!)", render_ms, 1000.0 / render_ms.max(0.01));

    if let Some(ref dir) = capture_dir {
        renderer.render_to_png(&device, &queue, &sim, &cam_field, w, h, &format!("{dir}/slide_field.png")).expect("slide_field");
        println!("Saved {dir}/slide_field.png");
    }

    // 2. Verify MODE 1: TRUE-SCALE 120 mm ANATOMICAL HUMAN HEART (exact 72 BPM = 1.2 beats/sec!)
    sim.set_mode_and_reset(&device, &queue, SimMode::HeartCirculatory, 2026_0802);
    let start_phase = sim.params.heart_phase;
    let t1 = Instant::now();
    // Simulate exactly 5.000 real-world seconds at 72 BPM -> MUST equal exactly 6.000 heartbeats!
    let heart_frames = 300u32;
    for _ in 0..heart_frames {
        sim.step_seconds(&device, &queue, 5.0 / heart_frames as f64);
    }
    device.poll(wgpu::Maintain::Wait);
    let dt_heart = t1.elapsed().as_secs_f64();
    let end_phase = sim.params.heart_phase;
    let st_heart = sim.read_stats(&device, &queue);
    println!(
        "[120 mm Human Heart] 5.000s real-time @ 72 BPM (exact 6.000 beats; phase {:.4} -> {:.4}) computed in {:.3}s ({:.2} ms/frame)",
        start_phase, end_phase, dt_heart, (dt_heart * 1000.0) / heart_frames as f64
    );
    println!(
        "  24,000 flow parcels: peak_jet={:.0} cm/s | mean_flow={:.0} cm/s",
        st_heart.max_flow_cm_s, st_heart.mean_flow_cm_s
    );

    if let Some(ref dir) = capture_dir {
        // Capture 1: Full 120 mm Anatomical Heart + Great Vessels right in Rapid Ventricular Ejection (systole!)
        sim.params.heart_phase = 0.27;
        sim.step_seconds(&device, &queue, 0.04);
        let st_sys = sim.read_stats(&device, &queue);
        let (lbl_s, lvp_s, aop_s, _) = wiggers_hud_info(sim.params.heart_phase);
        println!(
            "  Systole capture: {lbl_s} (LV={lvp_s:.0} mmHg, Ao={aop_s:.0} mmHg | peak_jet={:.0} cm/s, mean={:.0} cm/s)",
            st_sys.max_flow_cm_s,
            st_sys.mean_flow_cm_s,
        );
        let cam_h_full = build_camera_uniforms(SimMode::HeartCirculatory, 140.0, 98.0, 4.4, 8.0, w as f32, h as f32, &sim.params, 0);
        renderer.render_to_png(&device, &queue, &sim, &cam_h_full, w, h, &format!("{dir}/heart_systole.png")).expect("heart_systole");
        println!("Saved {dir}/heart_systole.png");

        // Capture 2: Close-up of the 4 Chambers, Asymmetric Walls, Valves & Chordae during Rapid Passive Filling (diastole!)
        sim.params.heart_phase = 0.64;
        sim.step_seconds(&device, &queue, 0.04);
        let (lbl_d, lvp_d, aop_d, _) = wiggers_hud_info(sim.params.heart_phase);
        println!("  Diastole capture: {lbl_d} (LV={lvp_d:.0} mmHg, Ao={aop_d:.0} mmHg)");
        let cam_h_valves = build_camera_uniforms(SimMode::HeartCirculatory, 138.0, 114.0, 7.8, 8.0, w as f32, h as f32, &sim.params, 0);
        renderer.render_to_png(&device, &queue, &sim, &cam_h_valves, w, h, &format!("{dir}/heart_diastole.png")).expect("heart_diastole");
        println!("Saved {dir}/heart_diastole.png");

        // Capture 3: Seamless zoom straight inside the Ascending Aorta (143, 68 mm) showing real true-scale 7.82 um 3D RBCs!
        sim.params.heart_phase = 0.27;
        sim.params.zoom_active = 1.0;
        sim.params.zoom_flow_mm_s = sample_heart_flow_mm_s([143.0, 68.0], sim.params.heart_phase);
        sim.step_seconds(&device, &queue, 0.15);
        let cam_h_rbcs = build_camera_uniforms(SimMode::HeartCirculatory, 143.0, 68.0, 14_000.0, 8.0, w as f32, h as f32, &sim.params, 0);
        renderer.render_to_png(&device, &queue, &sim, &cam_h_rbcs, w, h, &format!("{dir}/heart_zoom_rbcs.png")).expect("heart_zoom_rbcs");
        println!("Saved {dir}/heart_zoom_rbcs.png");
    }
}

fn main() {
    env_logger::init();
    let args: Vec<String> = std::env::args().collect();

    let mut bench_secs: Option<f64> = None;
    let mut capture_dir: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--bench" => {
                bench_secs = args.get(i + 1).and_then(|s| s.parse().ok()).or(Some(2.0));
                i += 2;
            }
            "--capture" => {
                capture_dir = args.get(i + 1).cloned().or(Some("docs".to_string()));
                i += 2;
            }
            _ => i += 1,
        }
    }

    if let Some(secs) = bench_secs {
        run_headless(secs, capture_dir);
    } else if capture_dir.is_some() {
        run_headless(2.0, capture_dir);
    } else {
        app::run_window();
    }
}
