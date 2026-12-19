mod app;
mod renderer;
mod sim;
mod types;

use crate::app::build_camera_uniforms;
use crate::renderer::SlideRenderer;
use crate::sim::{cardiac_phase_label, Simulation};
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

    // 1. Verify MODE 0: SMOOTH HIGH-PERFORMANCE STILL MICROSCOPE SLIDE
    let mut sim = Simulation::new(&device, &queue, 2026_0901, SimMode::StillSlide);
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

    let cam_slide = build_camera_uniforms(SimMode::StillSlide, 400.0, 250.0, 10.5, 8.0, w as f32, h as f32, &sim.params, 0, 0);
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
    }

    // 2. Verify MODE 1: CLOSED-LOOP 2D NAVIER-STOKES CIRCULATORY SYSTEM (exact 72 BPM = 1.2 beats/sec!)
    sim.set_mode_and_reset(&device, &queue, SimMode::HeartCirculatory, 2026_0902);
    let start_phase = sim.params.heart_phase;
    let t1 = Instant::now();
    // Simulate 2.500s real-time @ 72 BPM = exact 3.000 beats!
    let heart_frames = 150u32;
    for _ in 0..heart_frames {
        sim.step_seconds(&device, &queue, 2.5 / heart_frames as f64);
    }
    device.poll(wgpu::Maintain::Wait);
    let dt_heart = t1.elapsed().as_secs_f64();
    let end_phase = sim.params.heart_phase;
    let st_heart = sim.read_stats(&device, &queue);
    println!(
        "[Closed-Loop Navier-Stokes CFD] 2.500s real-time @ 72 BPM (exact 3.000 beats; phase {:.4} -> {:.4}) in {:.3}s ({:.2} ms/frame)",
        start_phase, end_phase, dt_heart, (dt_heart * 1000.0) / heart_frames as f64
    );
    println!(
        "  48,000 tracers: peak_jet={:.0} cm/s | mean_flow={:.0} cm/s",
        st_heart.max_flow_cm_s, st_heart.mean_flow_cm_s
    );
    println!(
        "  Live Pressures: LV={:.0} Ao={:.0} RV={:.0} PA={:.0} mmHg | Valves FSI: Tr={:.0}% Pu={:.0}% Mi={:.0}% Ao={:.0}%",
        st_heart.valves.chamber_p[0], st_heart.valves.chamber_p[1],
        st_heart.valves.chamber_p[2], st_heart.valves.chamber_p[3],
        st_heart.valves.open_frac[0] * 100.0, st_heart.valves.open_frac[1] * 100.0,
        st_heart.valves.open_frac[2] * 100.0, st_heart.valves.open_frac[3] * 100.0,
    );

    if let Some(ref dir) = capture_dir {
        // Advance naturally to Rapid Ventricular Ejection (phase ~ 0.28)
        let mut guard = 0u32;
        while !(sim.params.heart_phase >= 0.26 && sim.params.heart_phase <= 0.31) && guard < 120 {
            sim.step_seconds(&device, &queue, 1.0 / 60.0);
            guard += 1;
        }
        let st_sys = sim.read_stats(&device, &queue);
        let lbl_s = cardiac_phase_label(sim.params.heart_phase);
        println!(
            "  Systole ({lbl_s}): LV={:.0} Ao={:.0} RV={:.0} PA={:.0} mmHg | Valves Tr={:.0}% Pu={:.0}% Mi={:.0}% Ao={:.0}% | jet={:.0} cm/s",
            st_sys.valves.chamber_p[0], st_sys.valves.chamber_p[1],
            st_sys.valves.chamber_p[2], st_sys.valves.chamber_p[3],
            st_sys.valves.open_frac[0] * 100.0, st_sys.valves.open_frac[1] * 100.0,
            st_sys.valves.open_frac[2] * 100.0, st_sys.valves.open_frac[3] * 100.0,
            st_sys.max_flow_cm_s
        );
        let cam_full = build_camera_uniforms(SimMode::HeartCirculatory, 170.0, 105.0, 4.1, 8.0, w as f32, h as f32, &sim.params, 0, 0);
        renderer.render_to_png(&device, &queue, &sim, &cam_full, w, h, &format!("{dir}/circ_systole.png")).expect("circ_systole");
        println!("Saved {dir}/circ_systole.png");

        let cam_pres = build_camera_uniforms(SimMode::HeartCirculatory, 170.0, 105.0, 4.1, 8.0, w as f32, h as f32, &sim.params, 0, 2);
        renderer.render_to_png(&device, &queue, &sim, &cam_pres, w, h, &format!("{dir}/circ_pressure.png")).expect("circ_pressure");
        println!("Saved {dir}/circ_pressure.png");

        // Advance naturally to Rapid Passive Filling (phase ~ 0.65)
        let mut guard2 = 0u32;
        while !(sim.params.heart_phase >= 0.63 && sim.params.heart_phase <= 0.68) && guard2 < 120 {
            sim.step_seconds(&device, &queue, 1.0 / 60.0);
            guard2 += 1;
        }
        let st_dia = sim.read_stats(&device, &queue);
        let lbl_d = cardiac_phase_label(sim.params.heart_phase);
        println!(
            "  Diastole ({lbl_d}): LV={:.0} Ao={:.0} RV={:.0} PA={:.0} mmHg | Valves Tr={:.0}% Pu={:.0}% Mi={:.0}% Ao={:.0}% | jet={:.0} cm/s",
            st_dia.valves.chamber_p[0], st_dia.valves.chamber_p[1],
            st_dia.valves.chamber_p[2], st_dia.valves.chamber_p[3],
            st_dia.valves.open_frac[0] * 100.0, st_dia.valves.open_frac[1] * 100.0,
            st_dia.valves.open_frac[2] * 100.0, st_dia.valves.open_frac[3] * 100.0,
            st_dia.max_flow_cm_s
        );
        let cam_valves = build_camera_uniforms(SimMode::HeartCirculatory, 168.0, 108.0, 8.2, 8.0, w as f32, h as f32, &sim.params, 0, 0);
        renderer.render_to_png(&device, &queue, &sim, &cam_valves, w, h, &format!("{dir}/heart_valves_diastole.png")).expect("heart_valves_diastole");
        println!("Saved {dir}/heart_valves_diastole.png");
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
