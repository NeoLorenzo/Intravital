use crate::sim::Simulation;
use crate::types::*;
use wgpu::util::DeviceExt;

struct OpticalTargets {
    width: u32,
    height: u32,
    _optical_tex: wgpu::Texture,
    optical_view: wgpu::TextureView,
    _albedo_tex: wgpu::Texture,
    albedo_view: wgpu::TextureView,
    comp_bgs: [wgpu::BindGroup; 2], // indexed by sim.fluid_ping
}

pub struct MicroscopeRenderer {
    cam_buf: wgpu::Buffer,
    cyto_pipe: wgpu::RenderPipeline,
    mem_pipe: wgpu::RenderPipeline,
    fil_pipe: wgpu::RenderPipeline,
    part_pipe: wgpu::RenderPipeline,
    comp_pipe: wgpu::RenderPipeline,

    cyto_bgs: [wgpu::BindGroup; 2], // indexed by sim.vert_ping
    mem_bgs: [wgpu::BindGroup; 2],  // indexed by sim.vert_ping
    part_bg: wgpu::BindGroup,

    bgl_comp: wgpu::BindGroupLayout,
    targets: OpticalTargets,
    pub target_format: wgpu::TextureFormat,
}

impl MicroscopeRenderer {
    pub fn new(
        device: &wgpu::Device,
        sim: &Simulation,
        target_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let init_cam = CameraUniforms {
            center: DISH_CENTER,
            viewport: [width.max(1) as f32, height.max(1) as f32],
            zoom: 0.44,
            world_size: WORLD_SIZE,
            dish_radius: DISH_RADIUS,
            time: 0.0,
            lens_mode: 0,
            fluid_res: FLUID_RES,
            selected_cell: INVALID_ID,
            selected_lineage: INVALID_ID,
            show_fluid_overlay: 1.0,
            optical_contrast: 1.05,
            brush_active: 0.0,
            _pad0: 0.0,
            brush_pos_rad: [0.0, 0.0, 0.0, -0.65],
        };

        let cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("camera_uniforms"),
            contents: bytemuck::bytes_of(&init_cam),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let common = include_str!("shaders/common.wgsl");
        let cyto_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render_cytoplasm"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{common}\n{}", include_str!("shaders/render_cytoplasm.wgsl")).into(),
            ),
        });
        let mem_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render_membranes"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{common}\n{}", include_str!("shaders/render_membranes.wgsl")).into(),
            ),
        });
        let part_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render_particles"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{common}\n{}", include_str!("shaders/render_particles.wgsl")).into(),
            ),
        });
        let comp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render_composite"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{common}\n{}", include_str!("shaders/render_composite.wgsl")).into(),
            ),
        });

        let uniform_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let ro_buf = |binding: u32, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vis,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bgl_cyto = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_cyto"),
            entries: &[
                uniform_entry(0),
                ro_buf(1, wgpu::ShaderStages::VERTEX_FRAGMENT),
                ro_buf(2, wgpu::ShaderStages::VERTEX_FRAGMENT),
            ],
        });
        let bgl_mem = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_mem"),
            entries: &[
                uniform_entry(0),
                ro_buf(1, wgpu::ShaderStages::VERTEX),
                ro_buf(2, wgpu::ShaderStages::VERTEX),
                ro_buf(3, wgpu::ShaderStages::VERTEX),
                ro_buf(4, wgpu::ShaderStages::VERTEX),
            ],
        });
        let bgl_part = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_part"),
            entries: &[
                uniform_entry(0),
                ro_buf(1, wgpu::ShaderStages::VERTEX),
                ro_buf(2, wgpu::ShaderStages::VERTEX),
                ro_buf(3, wgpu::ShaderStages::VERTEX),
            ],
        });
        let bgl_comp = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_comp"),
            entries: &[
                uniform_entry(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                ro_buf(3, wgpu::ShaderStages::FRAGMENT),
            ],
        });

        let additive_blend = wgpu::BlendState {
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

        let mrt_targets = [
            Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: Some(additive_blend),
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: Some(additive_blend),
                write_mask: wgpu::ColorWrites::ALL,
            }),
        ];

        let pl_cyto = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_cyto"),
            bind_group_layouts: &[&bgl_cyto],
            push_constant_ranges: &[],
        });
        let pl_mem = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_mem"),
            bind_group_layouts: &[&bgl_mem],
            push_constant_ranges: &[],
        });
        let pl_part = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_part"),
            bind_group_layouts: &[&bgl_part],
            push_constant_ranges: &[],
        });
        let pl_comp = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_comp"),
            bind_group_layouts: &[&bgl_comp],
            push_constant_ranges: &[],
        });

        let cyto_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cyto_pipe"),
            layout: Some(&pl_cyto),
            vertex: wgpu::VertexState {
                module: &cyto_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &cyto_shader,
                entry_point: Some("fs_main"),
                targets: &mrt_targets,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let mem_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mem_pipe"),
            layout: Some(&pl_mem),
            vertex: wgpu::VertexState {
                module: &mem_shader,
                entry_point: Some("vs_bridges"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &mem_shader,
                entry_point: Some("fs_main"),
                targets: &mrt_targets,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let fil_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fil_pipe"),
            layout: Some(&pl_mem),
            vertex: wgpu::VertexState {
                module: &mem_shader,
                entry_point: Some("vs_filaments"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &mem_shader,
                entry_point: Some("fs_main"),
                targets: &mrt_targets,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let part_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("part_pipe"),
            layout: Some(&pl_part),
            vertex: wgpu::VertexState {
                module: &part_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &part_shader,
                entry_point: Some("fs_main"),
                targets: &mrt_targets,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let comp_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("comp_pipe"),
            layout: Some(&pl_comp),
            vertex: wgpu::VertexState {
                module: &comp_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &comp_shader,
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
        let make_cyto_bg = |verts: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_cyto"),
                layout: &bgl_cyto,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: sim.cells_buffer().as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: verts.as_entire_binding() },
                ],
            })
        };
        let make_mem_bg = |verts: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_mem"),
                layout: &bgl_mem,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: sim.cells_buffer().as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: verts.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: sim.particles_buffer().as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: sim.part_alloc_buffer().as_entire_binding() },
                ],
            })
        };

        let cyto_bgs = [make_cyto_bg(va), make_cyto_bg(vb)];
        let mem_bgs = [make_mem_bg(va), make_mem_bg(vb)];
        let part_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_part"),
            layout: &bgl_part,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: sim.cells_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: sim.particles_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: sim.part_alloc_buffer().as_entire_binding() },
            ],
        });

        let targets = Self::create_targets(device, &bgl_comp, &cam_buf, sim, width.max(1), height.max(1));

        Self {
            cam_buf,
            cyto_pipe,
            mem_pipe,
            fil_pipe,
            part_pipe,
            comp_pipe,
            cyto_bgs,
            mem_bgs,
            part_bg,
            bgl_comp,
            targets,
            target_format,
        }
    }

    fn create_targets(
        device: &wgpu::Device,
        bgl_comp: &wgpu::BindGroupLayout,
        cam_buf: &wgpu::Buffer,
        sim: &Simulation,
        width: u32,
        height: u32,
    ) -> OpticalTargets {
        let make_tex = |label: &str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let optical_tex = make_tex("tex_optical");
        let albedo_tex = make_tex("tex_albedo");
        let optical_view = optical_tex.create_view(&Default::default());
        let albedo_view = albedo_tex.create_view(&Default::default());

        let (fa, fb) = sim.fluid_buffers();
        let make_comp_bg = |fluid: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_comp"),
                layout: bgl_comp,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&optical_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&albedo_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: fluid.as_entire_binding() },
                ],
            })
        };
        let comp_bgs = [make_comp_bg(fa), make_comp_bg(fb)];

        OpticalTargets {
            width,
            height,
            _optical_tex: optical_tex,
            optical_view,
            _albedo_tex: albedo_tex,
            albedo_view,
            comp_bgs,
        }
    }

    pub fn ensure_size(&mut self, device: &wgpu::Device, sim: &Simulation, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.targets.width != w || self.targets.height != h {
            self.targets = Self::create_targets(device, &self.bgl_comp, &self.cam_buf, sim, w, h);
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
        self.ensure_size(device, sim, width, height);
        queue.write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(cam));

        let vp = sim.vert_ping;
        let fp = sim.fluid_ping;

        // Passes 1-3: Pure-geometry optical splatting into (tex_optical, tex_albedo)
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("optical_geometry_pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.optical_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.albedo_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });

            // Pass 1: Concave-safe exact polygon-SDF cytoplasm gel & grazing-angle Fresnel lipid bilayer
            rp.set_pipeline(&self.cyto_pipe);
            rp.set_bind_group(0, &self.cyto_bgs[vp], &[]);
            rp.draw(0..6, 0..MAX_CELLS);

            // Pass 2A: Delicate cadherin intercellular adhesion bridges
            rp.set_pipeline(&self.mem_pipe);
            rp.set_bind_group(0, &self.mem_bgs[vp], &[]);
            rp.draw(0..6, 0..TOTAL_VERTS);

            // Pass 2B: Real cytoskeletal actin-myosin tether filaments & coiled DNA strands
            rp.set_pipeline(&self.fil_pipe);
            rp.set_bind_group(0, &self.mem_bgs[vp], &[]);
            rp.draw(0..6, 0..MAX_PARTICLES);

            // Pass 3: Real sub-cellular organelles, ATP packets & free water molecules
            rp.set_pipeline(&self.part_pipe);
            rp.set_bind_group(0, &self.part_bg, &[]);
            rp.draw(0..6, 0..MAX_PARTICLES);
        }

        // Pass 4: Optical Microscope Compositor (DIC / Darkfield / Phase-Contrast / Fluid)
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("optical_composite_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });

            rp.set_pipeline(&self.comp_pipe);
            rp.set_bind_group(0, &self.targets.comp_bgs[fp], &[]);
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
            label: Some("png_out_tex"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&Default::default());

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("png_render_enc"),
        });
        self.render(device, &mut enc, queue, sim, &out_view, width, height, cam);

        let bytes_per_pixel = 4u32;
        let unpadded_bpr = width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = ((unpadded_bpr + align - 1) / align) * align;

        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("png_readback"),
            size: (padded_bpr * height) as u64,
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
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        queue.submit(Some(enc.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("{e:?}"))?;

        let data = slice.get_mapped_range();
        let mut rgba = vec![0u8; (width * height * 4) as usize];
        for y in 0..height as usize {
            let src = &data[y * padded_bpr as usize..y * padded_bpr as usize + unpadded_bpr as usize];
            let dst = &mut rgba[y * unpadded_bpr as usize..(y + 1) * unpadded_bpr as usize];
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
