use crate::sim::Simulation;
use crate::types::*;
use wgpu::util::DeviceExt;

struct OpticalTargets {
    width: u32,
    height: u32,
    _thick_tex: wgpu::Texture,
    thick_view: wgpu::TextureView,
    _int_a_tex: wgpu::Texture,
    int_a_view: wgpu::TextureView,
    _int_b_tex: wgpu::Texture,
    int_b_view: wgpu::TextureView,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    comp_bgs: [wgpu::BindGroup; 2], // matches sim.ping
}

pub struct MicroscopeRenderer {
    cam_buf: wgpu::Buffer,
    thick_cell_pipe: wgpu::RenderPipeline,
    thick_bond_pipe: wgpu::RenderPipeline,
    voronoi_cell_pipe: wgpu::RenderPipeline,
    comp_pipe: wgpu::RenderPipeline,
    gbuf_bgs: [wgpu::BindGroup; 2], // matches sim.ping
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
            lens_mode: 0, // Default: Real DIC (Differential Interference Contrast) brightfield!
            field_res: FIELD_RES,
            fluid_res: FLUID_RES,
            selected_cell: INVALID_CELL,
            selected_organism: INVALID_CELL,
            show_fields: 1.0,
            optical_contrast: 1.0,
            brush_active: 0.0,
            brush_pos_rad: [0.0, 0.0, 0.0, -0.65],
        };

        let cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("camera_uniforms"),
            contents: bytemuck::bytes_of(&init_cam),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let common = include_str!("shaders/common.wgsl");
        let gbuf_src = format!("{common}\n{}", include_str!("shaders/render_gbuf.wgsl"));
        let comp_src = format!("{common}\n{}", include_str!("shaders/render_composite.wgsl"));

        let gbuf_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render_gbuf_shader"),
            source: wgpu::ShaderSource::Wgsl(gbuf_src.into()),
        });
        let comp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render_comp_shader"),
            source: wgpu::ShaderSource::Wgsl(comp_src.into()),
        });

        // G-Buffer bind group layout (cam + cells + genomes + bonds)
        let bgl_gbuf = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_gbuf"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        // Composite bind group layout (cam + fields + fluid + opt_thickness + opt_interior)
        let bgl_comp = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_comp"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let pl_gbuf = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_gbuf"),
            bind_group_layouts: &[&bgl_gbuf],
            push_constant_ranges: &[],
        });
        let pl_comp = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_comp"),
            bind_group_layouts: &[&bgl_comp],
            push_constant_ranges: &[],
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

        let thick_cell_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("thick_cell_pipe"),
            layout: Some(&pl_gbuf),
            vertex: wgpu::VertexState {
                module: &gbuf_shader,
                entry_point: Some("vs_thick_cell"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &gbuf_shader,
                entry_point: Some("fs_thick_cell"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(additive_blend),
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

        let thick_bond_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("thick_bond_pipe"),
            layout: Some(&pl_gbuf),
            vertex: wgpu::VertexState {
                module: &gbuf_shader,
                entry_point: Some("vs_thick_bond"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &gbuf_shader,
                entry_point: Some("fs_thick_bond"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(additive_blend),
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

        let voronoi_cell_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("voronoi_cell_pipe"),
            layout: Some(&pl_gbuf),
            vertex: wgpu::VertexState {
                module: &gbuf_shader,
                entry_point: Some("vs_voronoi_cell"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &gbuf_shader,
                entry_point: Some("fs_voronoi_cell"),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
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

        let comp_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("comp_pipe"),
            layout: Some(&pl_comp),
            vertex: wgpu::VertexState {
                module: &comp_shader,
                entry_point: Some("vs_comp"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &comp_shader,
                entry_point: Some("fs_comp"),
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

        let (cells_a, cells_b) = sim.cells_buffers();
        let (bonds_a, bonds_b) = sim.bonds_buffers();
        let genomes = sim.genomes_buffer();

        let make_gbuf_bg = |cells: &wgpu::Buffer, bonds: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_gbuf"),
                layout: &bgl_gbuf,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: cam_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cells.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: genomes.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: bonds.as_entire_binding(),
                    },
                ],
            })
        };

        let gbuf_bgs = [make_gbuf_bg(cells_a, bonds_a), make_gbuf_bg(cells_b, bonds_b)];
        let targets = Self::create_targets(device, sim, &cam_buf, &bgl_comp, width.max(1), height.max(1));

        Self {
            cam_buf,
            thick_cell_pipe,
            thick_bond_pipe,
            voronoi_cell_pipe,
            comp_pipe,
            gbuf_bgs,
            bgl_comp,
            targets,
            target_format,
        }
    }

    fn create_targets(
        device: &wgpu::Device,
        sim: &Simulation,
        cam_buf: &wgpu::Buffer,
        bgl_comp: &wgpu::BindGroupLayout,
        width: u32,
        height: u32,
    ) -> OpticalTargets {
        let size = wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        };
        let make_color_tex = |label: &str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };

        let thick_tex = make_color_tex("opt_thickness");
        let thick_view = thick_tex.create_view(&Default::default());
        let int_a_tex = make_color_tex("opt_int_a");
        let int_a_view = int_a_tex.create_view(&Default::default());
        let int_b_tex = make_color_tex("opt_int_b");
        let int_b_view = int_b_tex.create_view(&Default::default());
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("opt_voronoi_depth"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&Default::default());

        let (fields_a, fields_b) = sim.fields_buffers();
        let (fluid_a, fluid_b) = sim.fluid_buffers();

        let make_comp_bg = |fields: &wgpu::Buffer, fluid: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_comp"),
                layout: bgl_comp,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: cam_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: fields.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: fluid.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&thick_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&int_a_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&int_b_view),
                    },
                ],
            })
        };

        let comp_bgs = [make_comp_bg(fields_a, fluid_a), make_comp_bg(fields_b, fluid_b)];

        OpticalTargets {
            width: size.width,
            height: size.height,
            _thick_tex: thick_tex,
            thick_view,
            _int_a_tex: int_a_tex,
            int_a_view,
            _int_b_tex: int_b_tex,
            int_b_view,
            _depth_tex: depth_tex,
            depth_view,
            comp_bgs,
        }
    }

    pub fn ensure_size(&mut self, device: &wgpu::Device, sim: &Simulation, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.targets.width != w || self.targets.height != h {
            self.targets = Self::create_targets(device, sim, &self.cam_buf, &self.bgl_comp, w, h);
        }
    }

    pub fn render_into(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        sim: &Simulation,
        cam: &CameraUniforms,
        width: u32,
        height: u32,
    ) {
        self.ensure_size(device, sim, width, height);
        queue.write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(cam));
        let gbg = &self.gbuf_bgs[sim.ping];
        let cbg = &self.targets.comp_bgs[sim.ping];

        // Pass 1: Additive 3D optical phase-thickness (fuses bonded organisms + translucent flagella!)
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("optical_thickness_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.thick_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_bind_group(0, gbg, &[]);
            pass.set_pipeline(&self.thick_bond_pipe);
            pass.draw(0..6, 0..(MAX_CELLS * MAX_BONDS));

            pass.set_pipeline(&self.thick_cell_pipe);
            pass.draw(0..6, 0..MAX_CELLS);
        }

        // Pass 2: 2-Target Hardware Depth-Buffer Voronoi cell partitioning + unbled pigments + organelles
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("voronoi_interior_pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.int_a_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.int_b_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_bind_group(0, gbg, &[]);
            pass.set_pipeline(&self.voronoi_cell_pipe);
            pass.draw(0..6, 0..MAX_CELLS);
        }

        // Pass 3: Full-screen real DIC / Phase-Contrast / Darkfield / Fluid-Wake optical composite!
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("optical_composite_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_bind_group(0, cbg, &[]);
            pass.set_pipeline(&self.comp_pipe);
            pass.draw(0..3, 0..1);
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
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen_capture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());

        let bytes_per_pixel = 4u32;
        let unpadded_bpr = width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = ((unpadded_bpr + align - 1) / align) * align;

        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("png_staging"),
            size: (padded_bpr * height) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("png_capture_enc"),
        });
        self.render_into(device, queue, &mut enc, &view, sim, cam, width, height);
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| format!("map recv failed: {e}"))?
            .map_err(|e| format!("map failed: {e:?}"))?;

        let data = slice.get_mapped_range();
        let mut rgba = vec![0u8; (width * height * 4) as usize];
        let is_bgra = matches!(
            self.target_format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );

        for y in 0..height as usize {
            let src_row =
                &data[y * padded_bpr as usize..y * padded_bpr as usize + unpadded_bpr as usize];
            let dst_row = &mut rgba[y * unpadded_bpr as usize..(y + 1) * unpadded_bpr as usize];
            if is_bgra {
                for x in 0..width as usize {
                    let i = x * 4;
                    dst_row[i] = src_row[i + 2];
                    dst_row[i + 1] = src_row[i + 1];
                    dst_row[i + 2] = src_row[i];
                    dst_row[i + 3] = 255;
                }
            } else {
                dst_row.copy_from_slice(src_row);
                for x in 0..width as usize {
                    dst_row[x * 4 + 3] = 255;
                }
            }
        }
        drop(data);
        staging.unmap();

        image::save_buffer(path, &rgba, width, height, image::ColorType::Rgba8)
            .map_err(|e| format!("save_buffer failed: {e}"))
    }
}
