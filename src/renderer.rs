use crate::optics::{build_hb_lut_rgba16f, HB_LUT_SIZE};
use crate::sim::Simulation;
use crate::types::*;
use wgpu::util::DeviceExt;

struct RenderTargets {
    width: u32,
    height: u32,
    _absorb_tex: wgpu::Texture,
    absorb_view: wgpu::TextureView,
    _front_tex: wgpu::Texture,
    front_view: wgpu::TextureView,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    comp_bg: wgpu::BindGroup,
}

pub struct SlideRenderer {
    cam_buf: wgpu::Buffer,
    lin_sampler: wgpu::Sampler,
    _hb_lut_tex: wgpu::Texture,
    hb_lut_view: wgpu::TextureView,
    rbc_absorb_pipe: wgpu::RenderPipeline,
    rbc_front_pipe: wgpu::RenderPipeline,
    pls_df_pipe: wgpu::RenderPipeline,
    comp_pipe: wgpu::RenderPipeline,

    rbc_bgs: [wgpu::BindGroup; 2],
    plasma_bg: wgpu::BindGroup,

    bgl_comp: wgpu::BindGroupLayout,
    targets: RenderTargets,
    pub target_format: wgpu::TextureFormat,
}

impl SlideRenderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sim: &Simulation,
        target_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let init_cam = CameraUniforms {
            cam_um: [VESSEL_LEN_UM * 0.5, VESSEL_CENTER_Y_UM],
            viewport: [width.max(1) as f32, height.max(1) as f32],
            world_size_um: [VESSEL_LEN_UM, VESSEL_STAGE_H_UM],
            px_per_um: 2.0,
            world_depth_um: VESSEL_DEPTH_UM,
            focus_z_um: VESSEL_DEPTH_UM * 0.5,
            dof_strength: 0.0,
            time: 0.0,
            optics_mode: 0,
            sim_mode: 1,
            selected_rbc: INVALID_ID,
            brush_pos_x: 0.0,
            brush_pos_y: 0.0,
            brush_rad_um: 36.0,
            brush_mode: 0,
            vessel_tone: 1.0,
            heart_phase: 0.2,
            vessel_pathology: 0,
            flow_q_scale: 1.0,
            min_lumen_um: VESSEL_BASE_R_UM * 2.0,
            seal_x_start: -1.0,
        };
        let cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("camera_uniforms"),
            contents: bytemuck::bytes_of(&init_cam),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let hb_lut_bytes = build_hb_lut_rgba16f();
        let hb_lut_tex = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("hb_spectral_lut"),
                size: wgpu::Extent3d {
                    width: HB_LUT_SIZE as u32,
                    height: HB_LUT_SIZE as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &hb_lut_bytes,
        );
        let hb_lut_view = hb_lut_tex.create_view(&Default::default());

        let lin_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("lin_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let common = include_str!("shaders/common.wgsl");
        let load = |label: &str, body: &str| {
            let src = format!("{common}\n{body}");
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };

        let rbc_sh = load("render_rbc3d", include_str!("shaders/render_rbc3d.wgsl"));
        let pls_sh = load("render_particles", include_str!("shaders/render_particles.wgsl"));
        let comp_sh = load("render_composite", include_str!("shaders/render_composite.wgsl"));

        let u_ent = |b: u32| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let ro_buf = |b: u32, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: vis,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let tex_ent = |b: u32| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };

        let bgl_rbc = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_rbc"),
            entries: &[u_ent(0), ro_buf(1, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let bgl_pls = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_pls"),
            entries: &[u_ent(0), ro_buf(1, wgpu::ShaderStages::VERTEX)],
        });
        let bgl_comp = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_comp"),
            entries: &[
                u_ent(0),
                tex_ent(1),
                tex_ent(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                ro_buf(4, wgpu::ShaderStages::FRAGMENT),
                tex_ent(5),
                ro_buf(6, wgpu::ShaderStages::FRAGMENT),
            ],
        });

        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
        };
        let depth_st = wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        };

        let mk_rp = |label: &str, bgl: &wgpu::BindGroupLayout, module: &wgpu::ShaderModule, fs: &str, fmt: wgpu::TextureFormat, blend: Option<wgpu::BlendState>, depth: Option<wgpu::DepthStencilState>| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[bgl],
                push_constant_ranges: &[],
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState { module, entry_point: Some("vs_main"), buffers: &[], compilation_options: Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(fs),
                    targets: &[Some(wgpu::ColorTargetState { format: fmt, blend, write_mask: wgpu::ColorWrites::ALL })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: depth,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };

        let depth_ro = wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        };
        let rbc_absorb_pipe = mk_rp("rbc_absorb", &bgl_rbc, &rbc_sh, "fs_absorb", wgpu::TextureFormat::Rgba16Float, Some(additive), None);
        let rbc_front_pipe = mk_rp("rbc_front", &bgl_rbc, &rbc_sh, "fs_front", wgpu::TextureFormat::Rgba16Float, None, Some(depth_st));
        let pls_df_pipe = mk_rp("pls_df", &bgl_pls, &pls_sh, "fs_darkfield", target_format, Some(additive), Some(depth_ro));
        let comp_pipe = mk_rp("comp_pipe", &bgl_comp, &comp_sh, "fs_main", target_format, None, None);

        let mk_bg2 = |label: &str, layout: &wgpu::BindGroupLayout, b1: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: b1.as_entire_binding() },
                ],
            })
        };

        let rbc_bgs = [
            mk_bg2("rbc_bg_a", &bgl_rbc, &sim.rbcs_a),
            mk_bg2("rbc_bg_b", &bgl_rbc, &sim.rbcs_b),
        ];
        let plasma_bg = mk_bg2("plasma_bg", &bgl_pls, &sim.plasma_buf);

        let targets = Self::create_targets(device, &bgl_comp, &cam_buf, &lin_sampler, &hb_lut_view, sim, width.max(1), height.max(1));

        Self {
            cam_buf,
            lin_sampler,
            _hb_lut_tex: hb_lut_tex,
            hb_lut_view,
            rbc_absorb_pipe,
            rbc_front_pipe,
            pls_df_pipe,
            comp_pipe,
            rbc_bgs,
            plasma_bg,
            bgl_comp,
            targets,
            target_format,
        }
    }

    fn create_targets(
        device: &wgpu::Device,
        bgl_comp: &wgpu::BindGroupLayout,
        cam_buf: &wgpu::Buffer,
        lin_sampler: &wgpu::Sampler,
        hb_lut_view: &wgpu::TextureView,
        sim: &Simulation,
        width: u32,
        height: u32,
    ) -> RenderTargets {
        let mk_tex = |label: &str, format: wgpu::TextureFormat| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            (tex, view)
        };
        let (_absorb_tex, absorb_view) = mk_tex("absorb_tex", wgpu::TextureFormat::Rgba16Float);
        let (_front_tex, front_view) = mk_tex("front_tex", wgpu::TextureFormat::Rgba16Float);
        let (_depth_tex, depth_view) = mk_tex("depth_tex", wgpu::TextureFormat::Depth32Float);

        let comp_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("comp_bg"),
            layout: bgl_comp,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&absorb_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&front_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(lin_sampler) },
                wgpu::BindGroupEntry { binding: 4, resource: sim.plaque_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(hb_lut_view) },
                wgpu::BindGroupEntry { binding: 6, resource: sim.tone_buf.as_entire_binding() },
            ],
        });

        RenderTargets {
            width,
            height,
            _absorb_tex,
            absorb_view,
            _front_tex,
            front_view,
            _depth_tex,
            depth_view,
            comp_bg,
        }
    }

    pub fn resize(&mut self, device: &wgpu::Device, sim: &Simulation, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.targets.width != w || self.targets.height != h {
            self.targets = Self::create_targets(device, &self.bgl_comp, &self.cam_buf, &self.lin_sampler, &self.hb_lut_view, sim, w, h);
        }
    }

    pub fn encode_render(
        &mut self,
        device: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        sim: &Simulation,
        target_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        cam: &CameraUniforms,
    ) {
        self.resize(device, sim, width, height);
        queue.write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(cam));

        let rbc_bg = &self.rbc_bgs[sim.rbc_ping];
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("absorb_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.absorb_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.rbc_absorb_pipe);
            rp.set_bind_group(0, rbc_bg, &[]);
            rp.draw(0..6, 0..sim.params.rbc_count);
        }
        {
            // ONLY RBCs write to tex_front + Depth32Float -> ZERO speck depth corruption!
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("front_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.front_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.rbc_front_pipe);
            rp.set_bind_group(0, rbc_bg, &[]);
            rp.draw(0..6, 0..sim.params.rbc_count);
        }
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("composite_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.comp_pipe);
            rp.set_bind_group(0, &self.targets.comp_bg, &[]);
            rp.draw(0..3, 0..1);
        }
        // Dancing Tyndall silver-blue chylomicrons depth-tested against RBC Depth32Float in Cardioid Darkfield!
        if cam.optics_mode == 3 {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("darkfield_particles_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.pls_df_pipe);
            rp.set_bind_group(0, &self.plasma_bg, &[]);
            rp.draw(0..6, 0..sim.params.plasma_count);
        }
    }

    pub fn render_to_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sim: &Simulation,
        cam: &CameraUniforms,
        target_view: &wgpu::TextureView,
        width: u32,
        height: u32,
    ) {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("render_frame") });
        self.encode_render(device, &mut enc, queue, sim, target_view, width, height, cam);
        queue.submit(Some(enc.finish()));
    }

    pub fn render_to_png(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sim: &Simulation,
        cam: &CameraUniforms,
        width: u32,
        height: u32,
        path: &str,
    ) -> Result<(), String> {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("png_out"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        self.render_to_view(device, queue, sim, cam, &view, width, height);

        let bpr_unaligned = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let bpr = ((bpr_unaligned + align - 1) / align) * align;
        let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("png_readback"),
            size: (bpr as u64) * (height as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &read_buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(height) } },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        queue.submit(Some(enc.finish()));

        let slice = read_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("{e:?}"))?;

        let raw = slice.get_mapped_range();
        let mut rgba = vec![0u8; (width * height * 4) as usize];
        let is_bgra = matches!(self.target_format, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb);
        for y in 0..height as usize {
            let src = &raw[y * bpr as usize..y * bpr as usize + (width as usize * 4)];
            let dst = &mut rgba[y * width as usize * 4..(y + 1) * width as usize * 4];
            if is_bgra {
                for px in 0..width as usize {
                    dst[px * 4] = src[px * 4 + 2];
                    dst[px * 4 + 1] = src[px * 4 + 1];
                    dst[px * 4 + 2] = src[px * 4];
                    dst[px * 4 + 3] = 255;
                }
            } else {
                dst.copy_from_slice(src);
                for px in 0..width as usize {
                    dst[px * 4 + 3] = 255;
                }
            }
        }
        drop(raw);
        read_buf.unmap();

        if let Some(parent) = std::path::Path::new(path).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        image::save_buffer(path, &rgba, width, height, image::ColorType::Rgba8).map_err(|e| e.to_string())
    }
}
