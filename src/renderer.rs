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
    comp_bgs: [wgpu::BindGroup; 2], // indexed by sim.fluid_ping
}

pub struct BloodRenderer {
    cam_buf: wgpu::Buffer,
    cyto_pipe: wgpu::RenderPipeline,
    bridge_pipe: wgpu::RenderPipeline,
    spectrin_pipe: wgpu::RenderPipeline,
    mol_pipe: wgpu::RenderPipeline,
    comp_pipe: wgpu::RenderPipeline,

    cyto_bgs: [wgpu::BindGroup; 2], // indexed by sim.vert_ping
    mem_bgs: [wgpu::BindGroup; 2],  // indexed by sim.vert_ping
    mol_bg: wgpu::BindGroup,

    bgl_comp: wgpu::BindGroupLayout,
    targets: RenderTargets,
    pub target_format: wgpu::TextureFormat,
}

impl BloodRenderer {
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
            zoom: 0.45,
            world_size: WORLD_SIZE,
            dish_radius: DISH_RADIUS,
            time: 0.0,
            view_mode: 0,
            fluid_res: FLUID_RES,
            selected_cell: INVALID_ID,
            o2_gradient_mode: 0,
            dish_oxygen: 0.88,
            contrast: 1.05,
            brush_active: 0.0,
            _pad0: 0.0,
            brush_pos_rad: [0.0; 4],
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
        let cyto_sh = load("render_cytoplasm", include_str!("shaders/render_cytoplasm.wgsl"));
        let mem_sh = load("render_membranes", include_str!("shaders/render_membranes.wgsl"));
        let mol_sh = load("render_particles", include_str!("shaders/render_particles.wgsl"));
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

        let bgl_cyto = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_cyto"),
            entries: &[
                u_ent(0),
                ro_buf(1, wgpu::ShaderStages::VERTEX_FRAGMENT),
                ro_buf(2, wgpu::ShaderStages::VERTEX_FRAGMENT),
            ],
        });
        let bgl_mem = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_mem"),
            entries: &[
                u_ent(0),
                ro_buf(1, wgpu::ShaderStages::VERTEX),
                ro_buf(2, wgpu::ShaderStages::VERTEX),
                ro_buf(3, wgpu::ShaderStages::VERTEX),
            ],
        });
        let bgl_mol = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_mol"),
            entries: &[
                u_ent(0),
                ro_buf(1, wgpu::ShaderStages::VERTEX),
                ro_buf(2, wgpu::ShaderStages::VERTEX),
            ],
        });
        let bgl_comp = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_comp"),
            entries: &[
                u_ent(0),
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

        let mk_pipe = |label: &str, bgl: &wgpu::BindGroupLayout, sh: &wgpu::ShaderModule, vs: &str| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[bgl],
                push_constant_ranges: &[],
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: sh,
                    entry_point: Some(vs),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: sh,
                    entry_point: Some("fs_main"),
                    targets: &mrt,
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };

        let cyto_pipe = mk_pipe("cyto_pipe", &bgl_cyto, &cyto_sh, "vs_main");
        let bridge_pipe = mk_pipe("bridge_pipe", &bgl_mem, &mem_sh, "vs_bridges");
        let spectrin_pipe = mk_pipe("spectrin_pipe", &bgl_mem, &mem_sh, "vs_spectrin");
        let mol_pipe = mk_pipe("mol_pipe", &bgl_mol, &mol_sh, "vs_main");

        let pl_comp = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_comp"),
            bind_group_layouts: &[&bgl_comp],
            push_constant_ranges: &[],
        });
        let comp_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("comp_pipe"),
            layout: Some(&pl_comp),
            vertex: wgpu::VertexState {
                module: &comp_sh,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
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
        let mk_cyto_bg = |vbuf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_cyto"),
                layout: &bgl_cyto,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: sim.cells_buffer().as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: vbuf.as_entire_binding() },
                ],
            })
        };
        let mk_mem_bg = |vbuf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_mem"),
                layout: &bgl_mem,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: sim.cells_buffer().as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: vbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: sim.mols_buffer().as_entire_binding() },
                ],
            })
        };

        let cyto_bgs = [mk_cyto_bg(va), mk_cyto_bg(vb)];
        let mem_bgs = [mk_mem_bg(va), mk_mem_bg(vb)];
        let mol_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_mol"),
            layout: &bgl_mol,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: sim.cells_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: sim.mols_buffer().as_entire_binding() },
            ],
        });

        let targets = Self::create_targets(device, &bgl_comp, &cam_buf, sim, width.max(1), height.max(1));

        Self {
            cam_buf,
            cyto_pipe,
            bridge_pipe,
            spectrin_pipe,
            mol_pipe,
            comp_pipe,
            cyto_bgs,
            mem_bgs,
            mol_bg,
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
    ) -> RenderTargets {
        let mk = |label: &str| {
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
        let geom_tex = mk("tex_geom");
        let color_tex = mk("tex_color");
        let geom_view = geom_tex.create_view(&Default::default());
        let color_view = color_tex.create_view(&Default::default());

        let (fa, fb) = sim.fluid_buffers();
        let mk_comp_bg = |fbuf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_comp"),
                layout: bgl_comp,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&geom_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&color_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: fbuf.as_entire_binding() },
                ],
            })
        };
        let comp_bgs = [mk_comp_bg(fa), mk_comp_bg(fb)];

        RenderTargets {
            width,
            height,
            _geom_tex: geom_tex,
            geom_view,
            _color_tex: color_tex,
            color_view,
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

        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("blood_geom_pass"),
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

            // Pass 1: Real Chaikin-smoothed flexing RBC bodies & double-leaflet lipid bilayers
            rp.set_pipeline(&self.cyto_pipe);
            rp.set_bind_group(0, &self.cyto_bgs[vp], &[]);
            rp.draw(0..6, 0..sim.params.rbc_count);

            // Pass 2A: Fibrinogen rouleaux contact links
            rp.set_pipeline(&self.bridge_pipe);
            rp.set_bind_group(0, &self.mem_bgs[vp], &[]);
            rp.draw(0..6, 0..(sim.params.rbc_count * MAX_VERTS));

            // Pass 2B: Real cortical spectrin-actin elastic meshwork
            rp.set_pipeline(&self.spectrin_pipe);
            rp.set_bind_group(0, &self.mem_bgs[vp], &[]);
            rp.draw(0..12, 0..sim.params.particle_count);

            // Pass 3: 62,400 crowded Hemoglobin tetramers, Spectrin nodes, ATP, Platelets & Plasma
            rp.set_pipeline(&self.mol_pipe);
            rp.set_bind_group(0, &self.mol_bg, &[]);
            rp.draw(0..6, 0..sim.params.particle_count);
        }

        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("blood_composite_pass"),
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
