mod app;
mod renderer;
mod sim;
mod types;

use crate::app::build_camera_uniforms;
use crate::renderer::SlideRenderer;
use crate::sim::Simulation;
use crate::types::*;
use std::time::Instant;

fn run_headless(seconds: f64, capture_dir: Option<String>) {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("GPU adapter");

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
    .expect("GPU device");

    let w = 1440u32;
    let h = 900u32;

    // 1. Verify MODE 0: HYPER-REALISTIC STILL MICROSCOPE SLIDE (10,000 3D RBCs, Zero Flicker!)
    let mut sim = Simulation::new(&device, &queue, 2026_1001, SimMode::StillSlide);
    let mut renderer = SlideRenderer::new(&device, &sim, wgpu::TextureFormat::Rgba8Unorm, w, h);

    let frames = (seconds * 60.0).round().max(30.0) as u32;
    let t0 = Instant::now();
    for _ in 0..frames {
        sim.step_seconds(&device, &queue, 1.0 / 60.0);
    }
    device.poll(wgpu::Maintain::Wait);
    let dt_slide = t0.elapsed().as_secs_f64();
    let st_slide = sim.read_stats(&device, &queue);
    println!(
        "[Still Slide Compute] {:.2}s sim ({frames} frames) in {:.3}s ({:.2} ms/frame | {:.0}x real-time)",
        seconds, dt_slide, (dt_slide * 1000.0) / frames as f64, seconds / dt_slide
    );
    println!(
        "  intact={} rouleaux={} ({:.1}%) indented={} O2={:.1}%",
        st_slide.intact_rbcs,
        st_slide.rouleaux_rbcs,
        st_slide.rouleaux_rbcs as f32 / st_slide.intact_rbcs.max(1) as f32 * 100.0,
        st_slide.indented_rbcs,
        st_slide.mean_o2_pct
    );

    let cam_slide = build_camera_uniforms(SimMode::StillSlide, 400.0, 250.0, 12.0, 8.0, w as f32, h as f32, &sim.params, 0);
    let tex_bench = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bench_rt"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view_bench = tex_bench.create_view(&Default::default());
    let t_r = Instant::now();
    for _ in 0..30 {
        renderer.render_to_view(&device, &queue, &sim, &cam_slide, &view_bench, w, h);
    }
    device.poll(wgpu::Maintain::Wait);
    let ms_render = (t_r.elapsed().as_secs_f64() * 1000.0) / 30.0;
    println!("[Still Slide 1440x900 Render] {:.2} ms/frame (~{:.0} FPS!)", ms_render, 1000.0 / ms_render.max(0.01));

    if let Some(ref dir) = capture_dir {
        renderer.render_to_png(&device, &queue, &sim, &cam_slide, w, h, &format!("{dir}/slide_field.png")).expect("slide_field");
        println!("Saved {dir}/slide_field.png");
        let cam_dic = build_camera_uniforms(SimMode::StillSlide, 400.0, 250.0, 20.0, 8.0, w as f32, h as f32, &sim.params, 1);
        renderer.render_to_png(&device, &queue, &sim, &cam_dic, w, h, &format!("{dir}/slide_dic.png")).expect("slide_dic");
        println!("Saved {dir}/slide_dic.png");
    }

    // 2. Verify MODE 1: STRAIGHT 21:1 SIDE-CUT VESSEL / CAPILLARY (3,200 3D RBCs, Plaques & Flow!)
    sim.set_mode_and_reset(&device, &queue, SimMode::ArterioleVessel, 2026_1002);
    let t1 = Instant::now();
    for _ in 0..frames {
        sim.step_seconds(&device, &queue, 1.0 / 60.0);
    }
    device.poll(wgpu::Maintain::Wait);
    let dt_v = t1.elapsed().as_secs_f64();
    let st_v = sim.read_stats(&device, &queue);
    println!(
        "[21:1 Vessel Healthy Compute] {:.2}s sim in {:.3}s ({:.2} ms/frame) | RBCs={} | peak={:.0} um/s | avg={:.0} um/s | Q={:.0}%",
        seconds, dt_v, (dt_v * 1000.0) / frames as f64, st_v.intact_rbcs, st_v.max_speed_um_s, st_v.mean_speed_um_s, sim.params.flow_q_scale * 100.0
    );

    if let Some(ref dir) = capture_dir {
        let cam_v_full = build_camera_uniforms(SimMode::ArterioleVessel, 380.0, VESSEL_CENTER_Y_UM as f64, 1.92, sim.params.world_depth * 0.5, w as f32, h as f32, &sim.params, 0);
        renderer.render_to_png(&device, &queue, &sim, &cam_v_full, w, h, &format!("{dir}/vessel_full.png")).expect("vessel_full");
        println!("Saved {dir}/vessel_full.png");

        // Now apply a 68% Focal Atherosclerotic Plaque and run 1.0s to verify Venturi jet & Parachute squeezing!
        sim.set_focal_plaque(&queue, 0.68);
        for _ in 0..60 {
            sim.step_seconds(&device, &queue, 1.0 / 60.0);
        }
        let st_pl = sim.read_stats(&device, &queue);
        println!(
            "[21:1 Vessel 68% Plaque] min_lumen={:.1} um | Q={:.0}% | peak_throat={:.0} um/s | parachutes={}",
            sim.params.min_lumen_um, sim.params.flow_q_scale * 100.0, st_pl.max_speed_um_s, st_pl.parachutes
        );
        let cam_pl = build_camera_uniforms(SimMode::ArterioleVessel, 380.0, VESSEL_CENTER_Y_UM as f64, 8.8, sim.params.world_depth * 0.5, w as f32, h as f32, &sim.params, 0);
        renderer.render_to_png(&device, &queue, &sim, &cam_pl, w, h, &format!("{dir}/vessel_plaque.png")).expect("vessel_plaque");
        println!("Saved {dir}/vessel_plaque.png");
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
