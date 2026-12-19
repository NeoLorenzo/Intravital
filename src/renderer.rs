use crate::sim::Simulation;
use crate::types::*;
use wgpu::util::DeviceExt;

struct RenderTargets {
    width: u32,
    height: u32,
    _geom_tex: wgpu::Texture,
    geom_view: wgpu::TextureView,
    _color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    _nano_tex: wgpu::Texture,
    nano_view: wgpu::TextureView,
    _nano_depth_tex: wgpu::Texture,
    nano_depth_view: wgpu::TextureView,
    comp_bg: wgpu::BindGroup,
}

pub struct MultiscaleRenderer {
    cam_buf: wgpu::Buffer,
    cell_pipe: wgpu::RenderPipeline,
    plasma_pipe: wgpu::RenderPipeline,
    nano_pipe: wgpu::RenderPipeline,
    comp_pipe: wgpu::RenderPipeline,

    cell_bgs: [wgpu::BindGroup; 2], // indexed by sim.vert_ping
    plasma_bg: wgpu::BindGroup,
    nano_bg: wgpu::BindGroup,

    bgl_comp: wgpu::BindGroupLayout,
    targets: RenderTargets,
    pub target_format: wgpu::TextureFormat,
}

impl MultiscaleRenderer {
    pub fn new(
        device: &wgpu::Device,
        sim: &Simulation,
        target_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let init_cam = CameraUniforms {
            dish_cam_um: [0.0, 0.0],
            viewport: [width.max(1) as f32, height.max(1) as f32],
            cell_cam_local_um: [CELL_PATCH_UM * 0.5; 2],
            nano_cam_local_nm: [NANO_BOX_NM * 0.5; 2],
            px_per_um: 0.0095,
            dish_radius_um: DISH_RADIUS_UM as f32,
            drop_radius_um: DROP_RADIUS_UM as f32,
            plasma_rim_um: PLASMA_RIM_UM as f32,
            cell_blend: 0.0,
            nano_blend: 0.0,
            time: 0.0,
            view_mode: 0,
            dish_oxygen: 0.90,
            hemolysis_frac: 0.0,
            tonicity: 1.0,
            selected_cell: INVALID_ID,
            patch_um: CELL_PATCH_UM,
            nano_box_nm: NANO_BOX_NM,
            sickle_frac: 0.0,
            brush_active: 0.0,
        };
        let cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("camera_uniforms"),
            contents: bytemuck::bytes_of(&init_cam),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let common = include_str!("shaders/common.wgsl");
        let load = |label: &str, body: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(format!("{common}\n{body}").into()),
            })
        };
        let cell_sh = load("render_cytoplasm", include_str!("shaders/render_cytoplasm.wgsl"));
        let pls_sh = load("render_particles", include_str!("shaders/render_particles.wgsl"));
        let nano_sh = load("render_nano", include_str!("shaders/render_nano.wgsl"));
        let comp_sh = load("render_composite", include_str!("shaders/render_composite.wgsl"));

        let u_ent = |b: u32| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let ro_buf = |b: u32, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: vis,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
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

        let bgl_cell = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_cell"),
            entries: &[
                u_ent(0),
                ro_buf(1, wgpu::ShaderStages::VERTEX_FRAGMENT),
                ro_buf(2, wgpu::ShaderStages::VERTEX_FRAGMENT),
            ],
        });
        let bgl_pls = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_pls"),
            entries: &[u_ent(0), ro_buf(1, wgpu::ShaderStages::VERTEX)],
        });
        let bgl_nano = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_nano"),
            entries: &[u_ent(0), ro_buf(1, wgpu::ShaderStages::VERTEX)],
        });
        let bgl_comp = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_comp"),
            entries: &[u_ent(0), tex_ent(1), tex_ent(2), tex_ent(3)],
        });

        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let mrt = [
            Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: Some(additive),
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: Some(additive),
                write_mask: wgpu::ColorWrites::ALL,
            }),
        ];

        let pl_cell = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_cell"),
            bind_group_layouts: &[&bgl_cell],
            push_constant_ranges: &[],
        });
        let cell_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cell_pipe"),
            layout: Some(&pl_cell),
            vertex: wgpu::VertexState { module: &cell_sh, entry_point: Some("vs_main"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState { module: &cell_sh, entry_point: Some("fs_main"), targets: &mrt, compilation_options: Default::default() }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let pl_pls = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_pls"),
            bind_group_layouts: &[&bgl_pls],
            push_constant_ranges: &[],
        });
        let plasma_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("plasma_pipe"),
            layout: Some(&pl_pls),
            vertex: wgpu::VertexState { module: &pls_sh, entry_point: Some("vs_main"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState { module: &pls_sh, entry_point: Some("fs_main"), targets: &mrt, compilation_options: Default::default() }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let pl_nano = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_nano"),
            bind_group_layouts: &[&bgl_nano],
            push_constant_ranges: &[],
        });
        let nano_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("nano_pipe"),
            layout: Some(&pl_nano),
            vertex: wgpu::VertexState { module: &nano_sh, entry_point: Some("vs_main"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &nano_sh,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let pl_comp = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_comp"),
            bind_group_layouts: &[&bgl_comp],
            push_constant_ranges: &[],
        });
        let comp_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("comp_pipe"),
            layout: Some(&pl_comp),
            vertex: wgpu::VertexState { module: &comp_sh, entry_point: Some("vs_main"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &comp_sh,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let (va, vb) = sim.verts_buffers();
        let mk_cell_bg = |vbuf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_cell"),
                layout: &bgl_cell,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: sim.cells_buffer().as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: vbuf.as_entire_binding() },
                ],
            })
        };
        let cell_bgs = [mk_cell_bg(va), mk_cell_bg(vb)];
        let plasma_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_pls"),
            layout: &bgl_pls,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: sim.plasma_buffer().as_entire_binding() },
            ],
        });
        let nano_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_nano"),
            layout: &bgl_nano,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: sim.nano_buffer().as_entire_binding() },
            ],
        });

        let targets = Self::create_targets(device, &bgl_comp, &cam_buf, width.max(1), height.max(1));

        Self {
            cam_buf,
            cell_pipe,
            plasma_pipe,
            nano_pipe,
            comp_pipe,
            cell_bgs,
            plasma_bg,
            nano_bg,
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
        let geom_tex = mk("tex_geom", wgpu::TextureFormat::Rgba16Float, u_rt);
        let color_tex = mk("tex_color", wgpu::TextureFormat::Rgba16Float, u_rt);
        let nano_tex = mk("tex_nano", wgpu::TextureFormat::Rgba8Unorm, u_rt);
        let nano_depth_tex = mk("tex_nano_depth", wgpu::TextureFormat::Depth32Float, wgpu::TextureUsages::RENDER_ATTACHMENT);

        let geom_view = geom_tex.create_view(&Default::default());
        let color_view = color_tex.create_view(&Default::default());
        let nano_view = nano_tex.create_view(&Default::default());
        let nano_depth_view = nano_depth_tex.create_view(&Default::default());

        let comp_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_comp"),
            layout: bgl_comp,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&geom_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&color_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&nano_view) },
            ],
        });

        RenderTargets {
            width,
            height,
            _geom_tex: geom_tex,
            geom_view,
            _color_tex: color_tex,
            color_view,
            _nano_tex: nano_tex,
            nano_view,
            _nano_depth_tex: nano_depth_tex,
            nano_depth_view,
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

        let vp = sim.vert_ping;

        // Pass 1: Scale 2 Cellular Layer (7.82 um PBD RBCs + Platelets/Plasma)
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cellular_pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.geom_view,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.color_view,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    }),
                ],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            if cam.cell_blend > 0.005 {
                rp.set_pipeline(&self.cell_pipe);
                rp.set_bind_group(0, &self.cell_bgs[vp], &[]);
                // 3x3 tiled copies of MAX_CELLS so panning anywhere across the 10mm drop is seamless!
                rp.draw(0..6, 0..(MAX_CELLS * 9));

                rp.set_pipeline(&self.plasma_pipe);
                rp.set_bind_group(0, &self.plasma_bg, &[]);
                rp.draw(0..6, 0..(MAX_PLASMA * 9));
            }
        }

        // Pass 2: Scale 3 Nanoscale Molecular Layer (12,000 real 5.5nm Hb tetramers + 1,600 ATP)
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("nano_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.nano_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.nano_depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            if cam.nano_blend > 0.005 {
                rp.set_pipeline(&self.nano_pipe);
                rp.set_bind_group(0, &self.nano_bg, &[]);
                rp.draw(0..6, 0..(NANO_TOTAL_MOLS * 9));
            }
        }

        // Pass 3: Master 3-Scale Continuous Zoom Compositor (90mm Dish -> 7.8um RBCs -> 5.5nm Hb!)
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
            wgpu::TexelCopyTextureInfo {
                texture: &out_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(height),
                },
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
        image::save_buffer(path, &rgba, width, height, image::ColorType::Rgba8)
            .map_err(|e| e.to_string())?;
        Ok(())
    }
}
