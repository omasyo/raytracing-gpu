use wgpu::util::DeviceExt;

use crate::{
    camera::Camera,
    gpu::GpuContext,
    scene::{ImageData, Scene},
};

pub struct Renderer {
    output_texture: wgpu::Texture,
    output_view: wgpu::TextureView,

    camera: Camera,
    camera_buffer: wgpu::Buffer,

    compute_pipeline: wgpu::ComputePipeline,
    compute_bind_group: wgpu::BindGroup,
    compute_bgl: wgpu::BindGroupLayout,

    scene_bind_group: wgpu::BindGroup,
    _spheres_buffer: wgpu::Buffer,
    _materials_buffer: wgpu::Buffer,
    _quads_buffer: wgpu::Buffer,
    _nodes_buffer: wgpu::Buffer,
    _prim_refs_buffer: wgpu::Buffer,
    _textures_buffer: wgpu::Buffer,
    _perlin_rand_vec_buffer: wgpu::Buffer,
    _perlin_perm_buffer: wgpu::Buffer,
    _transforms_buffer: wgpu::Buffer,
    _scene_texture: wgpu::Texture,
    _scene_sampler: wgpu::Sampler,

    blit_pipeline: wgpu::RenderPipeline,
    blit_bind_group: wgpu::BindGroup,
    blit_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,

    width: u32,
    height: u32,

    frame_index: u32,
}

impl Renderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: &wgpu::SurfaceConfiguration,
        scene: Scene,
    ) -> Renderer {
        let compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("raytrace.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/raytrace.wgsl").into()),
        });
        let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blit.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/blit.wgsl").into()),
        });

        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera uniform"),
            size: std::mem::size_of::<crate::camera::CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let compute_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("compute bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let spheres_buffer = upload_storage(device, "spheres", &scene.spheres);
        let materials_buffer = upload_storage(device, "materials", &scene.materials);
        let quads_buffer = upload_storage(device, "quads", &scene.quads);
        let nodes_buffer = upload_storage(device, "nodes", &scene.nodes);
        let prim_refs_buffer = upload_storage(device, "prim_refs", &scene.prim_refs);

        let (scene_texture, scene_tex_view, scene_sampler) =
            create_scene_texture(device, queue, scene.image.as_ref());

        let textures_buffer = upload_storage(device, "textures", &scene.textures);
        let perlin_rand_vec_buffer =
            upload_storage(device, "perlin rand vec", &scene.perlin_rand_vec);
        let perlin_perm_buffer = upload_storage(device, "perlin perm", &scene.perlin_perm);
        let transforms_buffer = upload_storage(device, "transforms", &scene.transforms);

        let storage_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding: binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene bgl"),
            entries: &[
                storage_entry(0),
                storage_entry(1),
                storage_entry(2),
                storage_entry(3),
                storage_entry(4),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                storage_entry(7),
                storage_entry(8),
                storage_entry(9),
                storage_entry(10),
            ],
        });

        let scene_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene bind group"),
            layout: &scene_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: spheres_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: materials_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: quads_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: nodes_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: prim_refs_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&scene_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&scene_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: textures_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: perlin_rand_vec_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: perlin_perm_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: transforms_buffer.as_entire_binding(),
                },
            ],
        });

        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("compute pipeline"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("compute pipeline layout"),
                    bind_group_layouts: &[Some(&compute_bgl), Some(&scene_bgl)],
                    immediate_size: 0,
                }),
            ),
            module: &compute_shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blit bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blit pipeline"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("blit pipeline layout"),
                    bind_group_layouts: &[Some(&blit_bgl)],
                    immediate_size: 0,
                }),
            ),
            vertex: wgpu::VertexState {
                module: &blit_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &blit_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor::default());

        let (output_texture, output_view, compute_bind_group, blit_bind_group) =
            Self::create_targets(
                device,
                config.width,
                config.height,
                &compute_bgl,
                &blit_bgl,
                &sampler,
                &camera_buffer,
            );

        Renderer {
            output_texture,
            output_view,
            camera: scene.camera,
            camera_buffer,
            compute_pipeline,
            compute_bind_group,
            compute_bgl,
            scene_bind_group,
            _spheres_buffer: spheres_buffer,
            _materials_buffer: materials_buffer,
            _quads_buffer: quads_buffer,
            _nodes_buffer: nodes_buffer,
            _prim_refs_buffer: prim_refs_buffer,
            _textures_buffer: textures_buffer,
            _perlin_rand_vec_buffer: perlin_rand_vec_buffer,
            _perlin_perm_buffer: perlin_perm_buffer,
            _transforms_buffer: transforms_buffer,
            _scene_texture: scene_texture,
            _scene_sampler: scene_sampler,
            blit_pipeline,
            blit_bind_group,
            blit_bgl,
            sampler,
            width: config.width,
            height: config.height,
            frame_index: 0,
        }
    }

    pub fn resize(&mut self, device: &wgpu::Device, config: &wgpu::SurfaceConfiguration) {
        if config.width == 0 || config.height == 0 {
            return;
        }
        let (output_texture, output_view, compute_bind_group, blit_bind_group) =
            Self::create_targets(
                device,
                config.width,
                config.height,
                &self.compute_bgl,
                &self.blit_bgl,
                &self.sampler,
                &self.camera_buffer,
            );
        self.output_texture = output_texture;
        self.output_view = output_view;
        self.compute_bind_group = compute_bind_group;
        self.blit_bind_group = blit_bind_group;
        self.width = config.width;
        self.height = config.height;
        self.reset_accumulation();
    }

    pub fn reset_accumulation(&mut self) {
        self.frame_index = 0;
    }

    pub fn frame_index(&self) -> u32 {
        self.frame_index
    }

    pub fn camera(&self) -> &Camera {
        &self.camera
    }

    pub fn set_camera(&mut self, camera: Camera) {
        self.camera = camera;
        self.reset_accumulation();
    }

    pub fn save_png(&self, ctx: &GpuContext, path: &str) {
        let width = self.width;
        let height = self.height;

        let unpadded = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = unpadded.div_ceil(align) * align;

        let staging = ctx.device.create_buffer(&wgpu::wgt::BufferDescriptor {
            label: Some("png readback"),
            size: (padded as u64) * (height as u64),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::wgt::CommandEncoderDescriptor {
                label: Some("png copy"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.output_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        ctx.queue.submit(std::iter::once(encoder.finish()));

        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = ctx.device.poll(wgpu::wgt::PollType::wait_indefinitely());

        match rx.recv() {
            Ok(Ok(())) => {}
            _ => {
                log::error!("PNG readback: buffer mapping failed");
                return;
            }
        }

        let Ok(data) = staging.slice(..).get_mapped_range() else {
            log::error!("PNG readback: faled to get mapped range");
            return;
        };
        let mut pixels = Vec::with_capacity((width * height * 4) as usize);
        for row in 0..height as usize {
            let start = row * padded as usize;
            let row_bytes = &data[start..(start + unpadded as usize)];
            for px in row_bytes.chunks_exact(4) {
                pixels.push(linear_to_srgb_byte(px[0]));
                pixels.push(linear_to_srgb_byte(px[1]));
                pixels.push(linear_to_srgb_byte(px[2]));
                pixels.push(px[3]);
            }
        }
        drop(data);
        staging.unmap();

        match image::RgbaImage::from_raw(width, height, pixels) {
            Some(img) => match img.save(path) {
                Ok(()) => log::info!("saved {path} ({width}x{height})"),
                Err(e) => log::error!("failed to write {path}: {e}"),
            },
            None => log::error!("PNG readback: pixel buffer wrong size"),
        }
    }

    fn create_targets(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        compute_bgl: &wgpu::BindGroupLayout,
        blit_bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        camera_buffer: &wgpu::Buffer,
    ) -> (
        wgpu::Texture,
        wgpu::TextureView,
        wgpu::BindGroup,
        wgpu::BindGroup,
    ) {
        let texture = device.create_texture(&wgpu::wgt::TextureDescriptor {
            label: Some("output texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let accum_buffer = device.create_buffer(&wgpu::wgt::BufferDescriptor {
            label: Some("accum buffer"),
            size: ((width * height * 16) as u64)
                .min(device.limits().max_storage_buffer_binding_size),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let compute_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("compute bind group"),
            layout: compute_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: camera_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: accum_buffer.as_entire_binding(),
                },
            ],
        });

        let blit_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit bind group"),
            layout: blit_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });

        (texture, view, compute_bind_group, blit_bind_group)
    }

    pub fn render(&mut self, ctx: &GpuContext) {
        let Some(frame) = ctx.acquire_frame() else {
            return;
        };

        let surface_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let camera_uniform = self
            .camera
            .uniform(self.width, self.height, self.frame_index);
        ctx.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&camera_uniform));

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame encoder"),
            });

        {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("raytrace compute pass"),
                timestamp_writes: None,
            });
            compute_pass.set_pipeline(&self.compute_pipeline);
            compute_pass.set_bind_group(0, &self.compute_bind_group, &[]);
            compute_pass.set_bind_group(1, &self.scene_bind_group, &[]);

            let wg_x = self.width.div_ceil(8);
            let wg_y = self.height.div_ceil(8);
            compute_pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("blit pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &surface_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            render_pass.set_pipeline(&self.blit_pipeline);
            render_pass.set_bind_group(0, &self.blit_bind_group, &[]);
            render_pass.draw(0..3, 0..1);
        }

        ctx.queue.submit(std::iter::once(encoder.finish()));
        ctx.queue.present(frame);

        self.frame_index += 1;
    }
}

fn create_scene_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    image: Option<&ImageData>,
) -> (wgpu::Texture, wgpu::TextureView, wgpu::Sampler) {
    let dummy = [255, 0, 255, 255];

    let (width, height, pixels): (u32, u32, &[u8]) = match image {
        Some(img) => (img.width, img.height, &img.pixels),
        None => (1, 1, &dummy),
    };

    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scene texture"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * width),
            rows_per_image: Some(height),
        },
        size,
    );

    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    });

    (texture, view, sampler)
}

fn upload_storage<T: bytemuck::Pod + bytemuck::Zeroable>(
    device: &wgpu::Device,
    label: &str,
    data: &[T],
) -> wgpu::Buffer {
    let mut owned = data.to_vec();
    if owned.is_empty() {
        owned.push(T::zeroed());
    }
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(&owned),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

fn linear_to_srgb_byte(v: u8) -> u8 {
    let c = v as f32 / 255.0;
    let s = if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}
