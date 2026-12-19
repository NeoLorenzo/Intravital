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
    _parcel_tex: wgpu::Texture,
    parcel_view: wgpu::TextureView,
    comp_bg: wgpu::BindGroup,
}

pub struct SlideRenderer {
    cam_buf: wgpu::Buffer,
    rbc_absorb_pipe: wgpu::RenderPipeline,
    rbc_front_pipe: wgpu::RenderPipeline,
    pls_absorb_pipe: wgpu::RenderPipeline,
    pls_front_pipe: wgpu::RenderPipeline,
    parcel_pipe: wgpu::RenderPipeline,
    comp_pipe: wgpu::RenderPipeline,

    rbc_bgs: [wgpu::BindGroup; 2],
    plasma_bg: wgpu::BindGroup,
    parcel_bg: wgpu::BindGroup,

    bgl_comp: wgpu::BindGroupLayout,
    targets: RenderTargets,
    pub target_format: wgpu::TextureFormat,
}

impl SlideRenderer {
    pub fn new(
        device: &wgpu::Device,
        sim: &Simulation,
        target_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let init_cam = CameraUniforms {
            cam_um: [SLIDE_W_UM * 0.5, SLIDE_H_UM * 0.5],
            viewport: [width.max(1) as f32, height.max(1) as f32],
            heart_cam_mm: [HEART_WORLD_W_MM * 0.5, HEART_WORLD_H_MM * 0.5],
            world_size_um: [SLIDE_W_UM, SLIDE_H_UM],
            px_per_um: 10.5,
            px_per_mm: 4.2,
            cell_blend: 1.0,
            world_depth_um: SLIDE_DEPTH_UM,
            focus_z_um: SLIDE_DEPTH_UM * 0.5,
            dof_strength: 1.0,
            time: 0.0,
            optics_mode: 0,
            sim_mode: 0,
            heart_phase: 0.0,
            heart_bpm: 72.0,
            selected_rbc: INVALID_ID,
            brush_pos_x: 0.0,
            brush_pos_y: 0.0,
            brush_rad_um: 36.0,
            brush_mode: 0,
            periodic_rbcs: 0,
            _p0: 0,
            _p1: 0,
            _p2: 0,
        };
        let cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("camera_uniforms"),
            contents: bytemuck::bytes_of(&init_cam),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let common = include_str!("shaders/common.wgsl");
        let heart = include_str!("shaders/heart_anatomy.wgsl");
        let load = |label: &str, body: &str, with_heart: bool| {
            let src = if with_heart {
                format!("{common}\n{heart}\n{body}")
            } else {
                format!("{common}\n{body}")
            };
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };

        let rbc_sh = load("render_rbc3d", include_str!("shaders/render_rbc3d.wgsl"), false);
        let pls_sh = load("render_particles", include_str!("shaders/render_particles.wgsl"), false);
        let prc_sh = load("render_parcels", include_str!("shaders/render_parcels.wgsl"), false);
        let comp_sh = load("render_composite", include_str!("shaders/render_composite.wgsl"), true);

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
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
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
        let bgl_prc = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_prc"),
            entries: &[u_ent(0), ro_buf(1, wgpu::ShaderStages::VERTEX)],
        });
        let bgl_comp = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_comp"),
            entries: &[u_ent(0), tex_ent(1), tex_ent(2), tex_ent(3)],
        });

        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
        };
        let depth_less = Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });

        let mk_pipe = |label: &str, bgl: &wgpu::BindGroupLayout, sh: &wgpu::ShaderModule, fs_entry: &str, blend: Option<wgpu::BlendState>, ds: Option<wgpu::DepthStencilState>, fmt: wgpu::TextureFormat| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[bgl],
                push_constant_ranges: &[],
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState { module: sh, entry_point: Some("vs_main"), buffers: &[], compilation_options: Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: sh,
                    entry_point: Some(fs_entry),
                    targets: &[Some(wgpu::ColorTargetState { format: fmt, blend, write_mask: wgpu::ColorWrites::ALL })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: ds,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };

        let rbc_absorb_pipe = mk_pipe("rbc_absorb", &bgl_rbc, &rbc_sh, "fs_absorb", Some(additive), None, wgpu::TextureFormat::Rgba16Float);
        let rbc_front_pipe  = mk_pipe("rbc_front",  &bgl_rbc, &rbc_sh, "fs_front",  None, depth_less.clone(), wgpu::TextureFormat::Rgba16Float);
        let pls_absorb_pipe = mk_pipe("pls_absorb", &bgl_pls, &pls_sh, "fs_absorb", Some(additive), None, wgpu::TextureFormat::Rgba16Float);
        let pls_front_pipe  = mk_pipe("pls_front",  &bgl_pls, &pls_sh, "fs_front",  None, depth_less, wgpu::TextureFormat::Rgba16Float);
        let parcel_pipe     = mk_pipe("parcel_pipe",&bgl_prc, &prc_sh, "fs_main",   Some(additive), None, wgpu::TextureFormat::Rgba16Float);
        let comp_pipe       = mk_pipe("comp_pipe",  &bgl_comp,&comp_sh,"fs_main",   None, None, target_format);

        let (ra, rb) = sim.rbcs_buffers();
        let mk_rbc_bg = |buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_rbc"),
                layout: &bgl_rbc,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: buf.as_entire_binding() },
                ],
            })
        };
        let rbc_bgs = [mk_rbc_bg(ra), mk_rbc_bg(rb)];

        let plasma_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_pls"),
            layout: &bgl_pls,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: sim.plasma_buffer().as_entire_binding() },
            ],
        });
        let parcel_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_prc"),
            layout: &bgl_prc,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: sim.parcels_buffer().as_entire_binding() },
            ],
        });

        let targets = Self::create_targets(device, &bgl_comp, &cam_buf, width.max(1), height.max(1));

        Self {
            cam_buf,
            rbc_absorb_pipe,
            rbc_front_pipe,
            pls_absorb_pipe,
            pls_front_pipe,
            parcel_pipe,
            comp_pipe,
            rbc_bgs,
            plasma_bg,
            parcel_bg,
            bgl_comp,
            targets,
            target_format,
        }
    }

    fn create_targets(
        device: &wgpu::Device,
        bgl_comp: &wgpu::BindGroupLayout,
        cam_buf: &wgpu::Buffer,
        width: u32,
        height: u32,
    ) -> RenderTargets {
        let mk = |label: &str, fmt: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: fmt,
                usage,
                view_formats: &[],
            })
        };
        let u_rt = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let absorb_tex = mk("tex_absorb", wgpu::TextureFormat::Rgba16Float, u_rt);
        let front_tex = mk("tex_front", wgpu::TextureFormat::Rgba16Float, u_rt);
        let depth_tex = mk("tex_depth", wgpu::TextureFormat::Depth32Float, wgpu::TextureUsages::RENDER_ATTACHMENT);
        let parcel_tex = mk("tex_parcels", wgpu::TextureFormat::Rgba16Float, u_rt);

        let absorb_view = absorb_tex.create_view(&Default::default());
        let front_view = front_tex.create_view(&Default::default());
        let depth_view = depth_tex.create_view(&Default::default());
        let parcel_view = parcel_tex.create_view(&Default::default());

        let comp_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_comp"),
            layout: bgl_comp,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&absorb_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&front_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&parcel_view) },
            ],
        });

        RenderTargets {
            width,
            height,
            _absorb_tex: absorb_tex,
            absorb_view,
            _front_tex: front_tex,
            front_view,
            _depth_tex: depth_tex,
            depth_view,
            _parcel_tex: parcel_tex,
            parcel_view,
            comp_bg,
        }
    }

    pub fn ensure_size(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.targets.width != w || self.targets.height != h {
            self.targets = Self::create_targets(device, &self.bgl_comp, &self.cam_buf, w, h);
        }
    }

    pub fn render(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        sim: &Simulation,
        target_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        cam: &CameraUniforms,
    ) {
        self.ensure_size(device, width, height);
        queue.write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(cam));

        let rp_idx = sim.rbc_ping;
        let rbc_instances = if cam.periodic_rbcs != 0 { 720 * 9 } else { sim.params.rbc_count };

        // Pass 1A: Beer-Lambert Multi-Layer Absorption (only when cellular scale is visible!)
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("absorb_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.absorb_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            if cam.cell_blend > 0.005 {
                rp.set_pipeline(&self.rbc_absorb_pipe);
                rp.set_bind_group(0, &self.rbc_bgs[rp_idx], &[]);
                rp.draw(0..6, 0..rbc_instances);

                if cam.sim_mode == 0 {
                    rp.set_pipeline(&self.pls_absorb_pipe);
                    rp.set_bind_group(0, &self.plasma_bg, &[]);
                    rp.draw(0..6, 0..sim.params.plasma_count);
                }
            }
        }

        // Pass 1B: Hardware Depth-Tested Front-Surface-Only Pass (kills X-ray ghosting!)
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("front_depth_pass"),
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
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            if cam.cell_blend > 0.005 {
                rp.set_pipeline(&self.rbc_front_pipe);
                rp.set_bind_group(0, &self.rbc_bgs[rp_idx], &[]);
                rp.draw(0..6, 0..rbc_instances);

                if cam.sim_mode == 0 {
                    rp.set_pipeline(&self.pls_front_pipe);
                    rp.set_bind_group(0, &self.plasma_bg, &[]);
                    rp.draw(0..6, 0..sim.params.plasma_count);
                }
            }
        }

        // Pass 1C: 24,000 Hemodynamic Blood Flow Streaks inside the 120 mm Human Heart
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("parcel_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.parcel_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            if cam.sim_mode == 1 && cam.cell_blend < 0.96 {
                rp.set_pipeline(&self.parcel_pipe);
                rp.set_bind_group(0, &self.parcel_bg, &[]);
                rp.draw(0..6, 0..sim.params.parcel_count);
            }
        }

        // Pass 2: Master Compositor (Still Slide OR 120 mm Anatomical Heart + Seamless Zoom to 7.82 um RBCs!)
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("composite_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            rp.set_pipeline(&self.comp_pipe);
            rp.set_bind_group(0, &self.targets.comp_bg, &[]);
            rp.draw(0..3, 0..1);
        }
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
        let out_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("png_out"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&Default::default());

        let mut enc = device.create_command_encoder(&Default::default());
        self.render(device, &mut enc, queue, sim, &out_view, width, height, cam);

        let bpp = 4u32;
        let unpadded = width * bpp;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = ((unpadded + align - 1) / align) * align;

        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("png_rb"),
            size: (padded * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &out_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: Some(height) },
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        queue.submit(Some(enc.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("{e:?}"))?;

        let data = slice.get_mapped_range();
        let mut rgba = vec![0u8; (width * height * 4) as usize];
        for y in 0..height as usize {
            let src = &data[y * padded as usize..y * padded as usize + unpadded as usize];
            let dst = &mut rgba[y * unpadded as usize..(y + 1) * unpadded as usize];
            dst.copy_from_slice(src);
        }
        drop(data);
        readback.unmap();

        if let Some(parent) = std::path::Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        image::save_buffer(path, &rgba, width, height, image::ColorType::Rgba8).map_err(|e| e.to_string())?;
        Ok(())
    }
}
