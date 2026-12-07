use wgpu_test::{
    apply, gpu_test, image::ReadbackBuffers, GpuTestConfiguration, TestParameters, TestingContext,
};

fn pixel(bytes: &[u8], x: usize, y: usize) -> [u8; 4] {
    let offset = (y * 64 + x) * 4;
    bytes[offset..offset + 4].try_into().unwrap()
}

async fn mesh_command_index_direct_resources_no_arrays(ctx: TestingContext) {
    let device = &ctx.device;
    assert!(ctx
        .device_features
        .contains(wgpu::Features::EXPERIMENTAL_MESH_SHADER));
    assert!(ctx
        .device_features
        .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT));
    assert!(!ctx
        .device_features
        .contains(wgpu::Features::TEXTURE_BINDING_ARRAY));

    let direct_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("direct sampled resources without binding arrays"),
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
    let records_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("task records for draw ordinal indexing"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::TASK,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ordinal ICB pipeline with direct fragment resources only"),
        bind_group_layouts: &[Some(&direct_layout), Some(&records_layout)],
        immediate_size: 0,
    });
    let shader = device.create_shader_module(wgpu::include_wgsl!(
        "mesh_command_index_direct_resources.wgsl"
    ));
    let pipeline = device.create_mesh_pipeline(&wgpu::MeshPipelineDescriptor {
        label: Some("direct-resource ordinal mesh ICB without binding arrays"),
        layout: Some(&pipeline_layout),
        task: Some(wgpu::TaskState {
            module: &shader,
            entry_point: Some("task_indexed"),
            compilation_options: Default::default(),
        }),
        mesh: wgpu::MeshState {
            module: &shader,
            entry_point: Some("mesh_with_task"),
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fragment_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: Default::default(),
        multiview: None,
        cache: None,
    });

    let create_mask = |label: &'static str, pixels: &[u8; 8]| {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: 2,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        ctx.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 2,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        texture
    };
    let original_mask = create_mask("linear original mask", &[255, 255, 255, 255, 0, 0, 0, 255]);
    let replacement_mask = create_mask(
        "nearest replacement mask",
        &[0, 0, 0, 255, 255, 255, 255, 255],
    );
    let original_view = original_mask.create_view(&Default::default());
    let replacement_view = replacement_mask.create_view(&Default::default());
    let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("argument-buffer linear sampler, no texture array feature"),
        min_filter: wgpu::FilterMode::Linear,
        mag_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    });
    let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("replacement argument-buffer nearest sampler"),
        min_filter: wgpu::FilterMode::Nearest,
        mag_filter: wgpu::FilterMode::Nearest,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    });
    let original_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("original direct texture and linear sampler"),
        layout: &direct_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&original_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&linear_sampler),
            },
        ],
    });
    let replacement_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("replacement direct texture and nearest sampler"),
        layout: &direct_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&replacement_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&nearest_sampler),
            },
        ],
    });

    let args = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("GPU-generated task mesh arguments"),
        size: 192,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
        mapped_at_creation: false,
    });
    let counts = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("GPU-generated mesh draw count"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
        mapped_at_creation: false,
    });
    let records = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("GPU-generated draw ordinal records"),
        size: 320,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let replacement_records = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("unused records required by shared GPU argument producer"),
        size: 320,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let producer_shader =
        device.create_shader_module(wgpu::include_wgsl!("command_index_args.wgsl"));
    let producer_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("GPU producer for mesh args, count and ordinal records"),
        layout: None,
        module: &producer_shader,
        entry_point: Some("generate_args"),
        compilation_options: Default::default(),
        cache: None,
    });
    let producer_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("GPU mesh args/count/ordinal producer bindings"),
        layout: &producer_pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: args.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: counts.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: records.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: replacement_records.as_entire_binding(),
            },
        ],
    });
    let records_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("task ordinal record binding"),
        layout: &records_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: records.as_entire_binding(),
        }],
    });
    let targets = [0, 1].map(|index| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(if index == 0 {
                "original direct mask counted target"
            } else {
                "replacement direct mask counted target"
            }),
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    });
    let readbacks = [&targets[0], &targets[1]].map(|target| ReadbackBuffers::new(device, target));
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("GPU-generated ordinal counted direct sampler replay"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("generate mesh args/count/ordinal records on the GPU"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&producer_pipeline);
        pass.set_bind_group(0, &producer_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    for (index, (target, resource_group)) in targets
        .iter()
        .zip([&original_group, &replacement_group])
        .enumerate()
    {
        let view = target.create_view(&Default::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(if index == 0 {
                "counted ordinal draw with linear direct sampler"
            } else {
                "counted ordinal draw with replacement nearest sampler"
            }),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, resource_group, &[]);
        pass.set_bind_group(1, &records_group, &[]);
        pass.multi_draw_mesh_tasks_indirect_count(&args, 64, &counts, 4, 4);
    }
    readbacks[0].copy_from(device, &mut encoder, &targets[0]);
    readbacks[1].copy_from(device, &mut encoder, &targets[1]);
    ctx.queue.submit([encoder.finish()]);
    ctx.async_poll(wgpu::PollType::wait_indefinitely())
        .await
        .unwrap();
    assert!(
        device
            .get_internal_counters()
            .hal
            .indirect_command_buffer_memory
            .read()
            > 0,
        "counted direct-resource test must execute through a Metal ICB"
    );
    let original = readbacks[0].retrieve(&ctx, wgpu::TextureAspect::All).await;
    let replacement = readbacks[1].retrieve(&ctx, wgpu::TextureAspect::All).await;
    assert_eq!(pixel(original.all(), 51, 32), [64, 0, 0, 255]);
    assert_eq!(pixel(replacement.all(), 51, 32), [255, 0, 0, 255]);
}

#[apply(gpu_test!)]
pub static MESH_COMMAND_INDEX_DIRECT_RESOURCES_NO_ARRAYS: GpuTestConfiguration =
    GpuTestConfiguration::new()
        .parameters(
            TestParameters::default()
                .features(
                    wgpu::Features::EXPERIMENTAL_MESH_SHADER
                        | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT,
                )
                .limits(wgpu::Limits::default().using_recommended_minimum_mesh_shader_values())
                .disable_mtl_shader_validation()
                .skip(wgpu_test::FailureCase::backend(!wgpu::Backends::METAL)),
        )
        .run_async(mesh_command_index_direct_resources_no_arrays);
