mod app;
mod renderer;
mod sim;
mod types;

use app::build_camera_uniforms;
use renderer::SlideRenderer;
use sim::Simulation;
use std::time::Instant;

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

    let mut sim = Simulation::new(&device, &queue, 2026_0612);

    let t0 = Instant::now();
    sim.step_batch(&device, &queue, ticks);
    device.poll(wgpu::Maintain::Wait);
    let elapsed = t0.elapsed().as_secs_f64();
    let stats = sim.read_stats(&device, &queue);

    println!(
        "Ran {ticks} ticks (10,000 3D RBCs + 8,192 platelets + 13,600 nano mols) in {:.3}s ({:.3} ms/tick | {:.0} ticks/sec)",
        elapsed,
        (elapsed * 1000.0) / ticks.max(1) as f64,
        ticks as f64 / elapsed.max(1e-6)
    );
    println!(
        "Live Wet-Mount Slide: intact={} burst={} rouleaux={} edge_on={} contacts/cell={:.2} avg_spd={:.1} um/s O2={:.1}%",
        stats.intact_rbcs,
        stats.hemolyzed_rbcs,
        stats.rouleaux_rbcs,
        stats.edge_on_rbcs,
        stats.mean_contacts,
        stats.mean_speed_um_s,
        stats.mean_o2_pct
    );

    if let Some(dir) = capture_dir {
        let w = 1440u32;
        let h = 900u32;
        let mut renderer = SlideRenderer::new(&device, &sim, wgpu::TextureFormat::Rgba8Unorm, w, h);

        // 1. 40x Live Wet-Mount Field (~145 um FOV, Brightfield + DIC) — teeming 3D RBCs, Rouleaux stacks, dumbbells & platelets!
        let cam_field = build_camera_uniforms(400.0, 250.0, 10.0, w as f32, h as f32, &sim.params, &stats, 0);
        let p_field = format!("{dir}/slide_field.png");
        renderer.render_to_png(&device, &queue, &sim, &cam_field, w, h, &p_field).expect("render field");
        println!("Saved {p_field}");

        // 2. 100x Oil-Immersion Close-Up (~56 um FOV, Brightfield + DIC) — crystal-clear 3D biconcave optical thickness & Rouleaux coins!
        let cam_close = build_camera_uniforms(400.0, 250.0, 26.0, w as f32, h as f32, &sim.params, &stats, 0);
        let p_close = format!("{dir}/slide_closeup.png");
        renderer.render_to_png(&device, &queue, &sim, &cam_close, w, h, &p_close).expect("render closeup");
        println!("Saved {p_close}");

        // 3. 10x Full Glass Coverslip Slide (~860 um FOV) — ALL 10,000 unique interacting RBCs + coverslip bevel edges!
        let cam_full = build_camera_uniforms(400.0, 250.0, 1.62, w as f32, h as f32, &sim.params, &stats, 0);
        let p_full = format!("{dir}/slide_full.png");
        renderer.render_to_png(&device, &queue, &sim, &cam_full, w, h, &p_full).expect("render full");
        println!("Saved {p_full}");

        // 4. Phase Contrast + Darkfield optics views of the exact same live field!
        let cam_phase = build_camera_uniforms(400.0, 250.0, 12.0, w as f32, h as f32, &sim.params, &stats, 1);
        let p_phase = format!("{dir}/slide_phase.png");
        renderer.render_to_png(&device, &queue, &sim, &cam_phase, w, h, &p_phase).expect("render phase");
        println!("Saved {p_phase}");

        let cam_dark = build_camera_uniforms(400.0, 250.0, 12.0, w as f32, h as f32, &sim.params, &stats, 2);
        let p_dark = format!("{dir}/slide_darkfield.png");
        renderer.render_to_png(&device, &queue, &sim, &cam_dark, w, h, &p_dark).expect("render darkfield");
        println!("Saved {p_dark}");

        // 5. Zoom Straight Inside an Intact RBC (5.5 nm 1:1 330 mg/mL Hemoglobin Tetramers)
        let rbc_pos = sim
            .find_nearest_intact_rbc(&device, &queue, [400.0, 250.0], 80.0, true)
            .map(|(p, _, _)| p)
            .unwrap_or([400.0, 250.0]);
        let cam_nano = build_camera_uniforms(rbc_pos[0], rbc_pos[1], 6_200.0, w as f32, h as f32, &sim.params, &stats, 0);
        let p_nano = format!("{dir}/nano.png");
        renderer.render_to_png(&device, &queue, &sim, &cam_nano, w, h, &p_nano).expect("render nano");
        println!("Saved {p_nano} (inside RBC at [{:.1}, {:.1}] um)", rbc_pos[0], rbc_pos[1]);
    }

    // Biophysical Perturbation Probes (Sickle Crisis & Hypotonic Hemolysis)
    sim.params.sickle_mutation = 1.0;
    sim.params.slide_oxygen = 0.14;
    sim.params.nano_o2 = 0.14;
    sim.params.nano_sickle = 1.0;
    sim.step_batch(&device, &queue, 250);
    let s_sickle = sim.read_stats(&device, &queue);
    println!(
        "Probe Sickle Crisis (HbS=1.0, O2=0.14): sickled_rbcs={} nano_HbS_poly={:.1}% O2={:.1}%",
        s_sickle.sickled_rbcs, s_sickle.nano_poly_pct, s_sickle.mean_o2_pct
    );

    sim.reset(&device, &queue, 2026_0613);
    sim.params.tonicity = 0.50;
    sim.step_batch(&device, &queue, 250);
    let s_hypo = sim.read_stats(&device, &queue);
    println!(
        "Probe Hypotonic Burst (tonicity=0.50): intact={} hemolyzed={}",
        s_hypo.intact_rbcs, s_hypo.hemolyzed_rbcs
    );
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
