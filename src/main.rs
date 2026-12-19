mod app;
mod renderer;
mod sim;
mod types;

use app::build_camera_uniforms;
use renderer::MultiscaleRenderer;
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

    let mut sim = Simulation::new(&device, &queue, 2026_0501);

    let t0 = Instant::now();
    sim.step_batch(&device, &queue, ticks);
    device.poll(wgpu::Maintain::Wait);
    let elapsed = t0.elapsed().as_secs_f64();
    let stats = sim.read_stats(&device, &queue);

    println!(
        "Ran {ticks} ticks in {:.3}s ({:.3} ms/tick | {:.0} ticks/sec)",
        elapsed,
        (elapsed * 1000.0) / ticks.max(1) as f64,
        ticks as f64 / elapsed.max(1e-6)
    );
    println!(
        "Healthy Drop (currents=OFF): intact={} burst={} rouleaux={} sickled={} crenated={} O2={:.1}% stretch={:.1}% nano_O2={:.1}% nano_HbS={:.1}%",
        stats.intact_rbcs,
        stats.hemolyzed_rbcs,
        stats.rouleaux_rbcs,
        stats.sickled_rbcs,
        stats.crenated_rbcs,
        stats.mean_o2_pct,
        stats.mean_stretch_pct,
        stats.nano_o2_pct,
        stats.nano_poly_pct
    );

    if let Some(dir) = capture_dir {
        let w = 1440u32;
        let h = 900u32;
        let mut renderer = MultiscaleRenderer::new(&device, &sim, wgpu::TextureFormat::Rgba8Unorm, w, h);

        // 1. Scale 1: Full 90 mm borosilicate Petri dish with ONE 10 mm blood drop right in center
        let cam_macro = build_camera_uniforms(0.0, 0.0, 0.0086, w as f32, h as f32, &sim.params, &stats, 0, 0.0);
        let p_macro = format!("{dir}/macro.png");
        renderer.render_to_png(&device, &queue, &sim, &cam_macro, w, h, &p_macro).expect("render macro");
        println!("Saved {p_macro}");

        // 2. Scale 2 (Core): ~80 um view inside the blood drop (true-scale 7.82 um flexing RBCs + platelets)
        let cam_cells = build_camera_uniforms(0.0, 0.0, 18.0, w as f32, h as f32, &sim.params, &stats, 0, 0.0);
        let p_cells = format!("{dir}/cells.png");
        renderer.render_to_png(&device, &queue, &sim, &cam_cells, w, h, &p_cells).expect("render cells");
        println!("Saved {p_cells}");

        // 3. Scale 3 (Inside RBC): ~230 nm view centered directly on an intact RBC's real centroid!
        let rbc_pos = sim
            .find_nearest_intact_rbc(&device, &queue, [0.0, 0.0], 40.0)
            .map(|(p, _, _)| p)
            .unwrap_or([0.0, 0.0]);
        let cam_nano = build_camera_uniforms(rbc_pos[0], rbc_pos[1], 6_200.0, w as f32, h as f32, &sim.params, &stats, 0, 0.0);
        let p_nano = format!("{dir}/nano.png");
        renderer.render_to_png(&device, &queue, &sim, &cam_nano, w, h, &p_nano).expect("render nano");
        println!("Saved {p_nano} (centered on intact RBC at [{:.2}, {:.2}] um)", rbc_pos[0], rbc_pos[1]);

        // 4. Scale 2 (Drop Edge): ~550 um view straddling the curved 5,000 um blood drop meniscus -> plasma halo -> empty glass!
        let edge_x = DROP_RADIUS_UM + 260.0;
        let patch = CELL_PATCH_UM as f64;
        sim.params.patch_origin_um = [((edge_x / patch).floor() * patch) as f32, 0.0];
        sim.step_batch(&device, &queue, 12);
        let stats_edge = sim.read_stats(&device, &queue);
        let cam_edge = build_camera_uniforms(edge_x, 0.0, 2.6, w as f32, h as f32, &sim.params, &stats_edge, 0, 0.0);
        let p_edge = format!("{dir}/edge.png");
        renderer.render_to_png(&device, &queue, &sim, &cam_edge, w, h, &p_edge).expect("render edge");
        println!("Saved {p_edge}");
    }

    // Biophysical Perturbation Verification Probes (Sickle Crisis & Hypotonic Hemolysis)
    sim.params.patch_origin_um = [0.0, 0.0];
    sim.params.sickle_mutation = 1.0;
    sim.params.dish_oxygen = 0.16;
    sim.params.nano_o2 = 0.16;
    sim.params.nano_sickle = 1.0;
    sim.step_batch(&device, &queue, 300);
    let s_sickle = sim.read_stats(&device, &queue);
    println!(
        "Probe Sickle Crisis (HbS=1.0, O2=0.16): sickled_rbcs={} nano_HbS_poly={:.1}% O2={:.1}%",
        s_sickle.sickled_rbcs, s_sickle.nano_poly_pct, s_sickle.mean_o2_pct
    );

    sim.reset(&device, &queue, 2026_0502);
    sim.params.tonicity = 0.56;
    sim.step_batch(&device, &queue, 350);
    let s_hypo = sim.read_stats(&device, &queue);
    println!(
        "Probe Hypotonic Burst (tonicity=0.56): intact={} hemolyzed={} stretch={:.1}%",
        s_hypo.intact_rbcs, s_hypo.hemolyzed_rbcs, s_hypo.mean_stretch_pct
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
                bench_ticks = args.get(i + 1).and_then(|s| s.parse().ok()).or(Some(600));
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
        run_headless(600, capture_dir);
    } else {
        app::run_window();
    }
}
