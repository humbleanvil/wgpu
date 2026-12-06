use wgpu::util::DeviceExt;
use wgpu_test::{
    apply, gpu_test, image::ReadbackBuffers, GpuTestConfiguration, GpuTestInitializer,
    TestParameters, TestingContext,
};

pub fn all_tests(tests: &mut Vec<GpuTestInitializer>) {
    tests.extend([
        MESH_PIPELINE_BASIC_MESH,
        MESH_PIPELINE_BASIC_TASK_MESH,
        MESH_PIPELINE_BASIC_MESH_FRAG,
        MESH_PIPELINE_BASIC_TASK_MESH_FRAG,
        MESH_DRAW,
        MESH_DRAW_NO_TASK,
        MESH_DRAW_DIVERGENT,
        MESH_DRAW_INDIRECT,
        MESH_MULTI_DRAW_INDIRECT,
        MESH_MULTI_DRAW_INDIRECT_COLOR_READBACK,
        MESH_MULTI_DRAW_INDIRECT_COUNT,
        MESH_COMMAND_INDEX_REPLAY,
        MESH_PIPELINE_BASIC_MESH_NO_DRAW,
        MESH_PIPELINE_BASIC_TASK_MESH_FRAG_NO_DRAW,
    ]);
}

fn create_depth(
    device: &wgpu::Device,
) -> (wgpu::Texture, wgpu::TextureView, wgpu::DepthStencilState) {
    let image_size = wgpu::Extent3d {
        width: 64,
        height: 64,
        depth_or_array_layers: 1,
    };
    let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: image_size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let depth_view = depth_texture.create_view(&Default::default());
    let state = wgpu::DepthStencilState {
        format: wgpu::TextureFormat::Depth32Float,
        depth_write_enabled: Some(true),
        depth_compare: Some(wgpu::CompareFunction::Less), // 1.
        stencil: wgpu::StencilState::default(),           // 2.
        bias: wgpu::DepthBiasState::default(),
    };
    (depth_texture, depth_view, state)
}

struct MeshPipelineTestInfo {
    use_task: bool,
    use_frag: bool,
    draw: bool,
    divergent: bool,
}

fn mesh_pipeline_build(ctx: &TestingContext, info: MeshPipelineTestInfo) {
    let device = &ctx.device;
    let (_depth_image, depth_view, depth_state) = create_depth(device);

    let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    let pipeline = device.create_mesh_pipeline(&wgpu::MeshPipelineDescriptor {
        label: None,
        layout: Some(&layout),
        task: info.use_task.then_some(wgpu::TaskState {
            module: &shader,
            entry_point: Some("ts_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        mesh: wgpu::MeshState {
            module: &shader,
            entry_point: Some(if info.divergent && info.use_task {
                "ms_divergent"
            } else if info.use_task {
                "ms_main"
            } else {
                "ms_no_ts"
            }),
            compilation_options: Default::default(),
        },
        fragment: info.use_frag.then_some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(depth_state),
        multisample: Default::default(),
        multiview: None,
        cache: None,
    });
    if info.draw {
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.draw_mesh_tasks(1, 1, 1);
        }
        ctx.queue.submit(Some(encoder.finish()));
        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
    }
}

#[derive(PartialEq, Eq, Clone, Copy)]
pub enum DrawType {
    #[allow(dead_code)]
    Standard,
    Indirect,
    MultiIndirect,
    MultiIndirectCount,
}

fn mesh_draw(ctx: &TestingContext, draw_type: DrawType, info: MeshPipelineTestInfo) {
    let device = &ctx.device;
    let (_depth_image, depth_view, depth_state) = create_depth(device);

    let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    let pipeline = device.create_mesh_pipeline(&wgpu::MeshPipelineDescriptor {
        label: None,
        layout: Some(&layout),
        task: info.use_task.then_some(wgpu::TaskState {
            module: &shader,
            entry_point: Some("ts_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        mesh: wgpu::MeshState {
            module: &shader,
            entry_point: Some(if info.divergent && info.use_task {
                "ms_divergent"
            } else if info.use_task {
                "ms_main"
            } else {
                "ms_no_ts"
            }),
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(depth_state),
        multisample: Default::default(),
        multiview: None,
        cache: None,
    });
    let buffer = match draw_type {
        DrawType::Standard => None,
        DrawType::Indirect | DrawType::MultiIndirect | DrawType::MultiIndirectCount => Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                usage: wgpu::BufferUsages::INDIRECT,
                contents: bytemuck::bytes_of(&[1u32; 4]),
            }),
        ),
    };
    let count_buffer = match draw_type {
        DrawType::MultiIndirectCount => Some(device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: None,
                usage: wgpu::BufferUsages::INDIRECT,
                contents: bytemuck::bytes_of(&[1u32; 1]),
            },
        )),
        _ => None,
    };
    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        match draw_type {
            DrawType::Standard => pass.draw_mesh_tasks(1, 1, 1),
            DrawType::Indirect => pass.draw_mesh_tasks_indirect(buffer.as_ref().unwrap(), 0),
            DrawType::MultiIndirect => {
                pass.multi_draw_mesh_tasks_indirect(buffer.as_ref().unwrap(), 0, 1)
            }
            DrawType::MultiIndirectCount => pass.multi_draw_mesh_tasks_indirect_count(
                buffer.as_ref().unwrap(),
                0,
                count_buffer.as_ref().unwrap(),
                0,
                1,
            ),
        }
    }
    ctx.queue.submit(Some(encoder.finish()));
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
}

async fn mesh_multi_draw_indirect_color_readback(ctx: TestingContext) {
    let device = &ctx.device;
    let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    let pipeline = device.create_mesh_pipeline(&wgpu::MeshPipelineDescriptor {
        label: None,
        layout: Some(&layout),
        task: Some(wgpu::TaskState {
            module: &shader,
            entry_point: Some("ts_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        mesh: wgpu::MeshState {
            module: &shader,
            entry_point: Some("ms_main"),
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: None,
        multisample: Default::default(),
        multiview: None,
        cache: None,
    });

    // Enough draws to take Metal's ICB path (`ICB_MIN_DRAW_COUNT`).
    let indirect_args = [wgpu::util::DispatchIndirectArgs { x: 1, y: 1, z: 1 }; 512];
    let indirect_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        usage: wgpu::BufferUsages::INDIRECT,
        contents: bytemuck::cast_slice(&indirect_args),
    });

    let texture_size = wgpu::Extent3d {
        width: 64,
        height: 64,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: texture_size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let texture_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let readback = ReadbackBuffers::new(device, &texture);

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &texture_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    // Transparent black, so an untouched target reads back as
                    // all zeros and the assertion below cannot pass vacuously.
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
        pass.multi_draw_mesh_tasks_indirect(&indirect_buffer, 0, indirect_args.len() as u32);
    }

    readback.copy_from(device, &mut encoder, &texture);
    ctx.queue.submit([encoder.finish()]);

    assert!(
        !readback.are_zero(&ctx).await,
        "multi_draw_mesh_tasks_indirect should render something over the transparent clear"
    );
}

fn default_gpu_test_config(draw_type: DrawType) -> GpuTestConfiguration {
    let params = TestParameters::default();
    // Metal's shader validation layer (MTL_SHADER_VALIDATION=1, which the
    // harness enables) makes GPU-generated mesh commands in indirect command
    // buffers execute without drawing anything on macOS 26+ / Apple9, and
    // reports nothing; the same commands draw correctly without it. That
    // holds with every inherited bind count at 31 too, so it isn't a bind
    // count the commands read past. Multi-draws can be lowered to ICBs on
    // Metal, so they run without shader validation, as the ray-tracing tests
    // already do.
    let params = match draw_type {
        DrawType::MultiIndirect | DrawType::MultiIndirectCount => {
            params.disable_mtl_shader_validation()
        }
        DrawType::Standard | DrawType::Indirect => params,
    };
    GpuTestConfiguration::new().parameters(
        params
            .instance_flags(wgpu::InstanceFlags::GPU_BASED_VALIDATION)
            .features(
                wgpu::Features::EXPERIMENTAL_MESH_SHADER
                    | wgpu::Features::PASSTHROUGH_SHADERS
                    | match draw_type {
                        DrawType::Standard | DrawType::Indirect | DrawType::MultiIndirect => {
                            wgpu::Features::empty()
                        }
                        DrawType::MultiIndirectCount => wgpu::Features::MULTI_DRAW_INDIRECT_COUNT,
                    },
            )
            .limits(wgpu::Limits::default().using_recommended_minimum_mesh_shader_values())
            .skip(wgpu_test::FailureCase {
                backends: None,
                // Skip Mesa because LLVMPIPE has what is believed to be a driver bug
                vendor: Some(0x10005),
                adapter: None,
                driver: None,
                reasons: vec![],
                behavior: wgpu_test::FailureBehavior::Ignore,
            }),
    )
}

#[apply(gpu_test!)]
pub static MESH_PIPELINE_BASIC_MESH: GpuTestConfiguration =
    default_gpu_test_config(DrawType::Standard).run_sync(|ctx| {
        mesh_pipeline_build(
            &ctx,
            MeshPipelineTestInfo {
                use_task: false,
                use_frag: false,
                draw: true,
                divergent: false,
            },
        );
    });
#[apply(gpu_test!)]
pub static MESH_PIPELINE_BASIC_TASK_MESH: GpuTestConfiguration =
    default_gpu_test_config(DrawType::Standard).run_sync(|ctx| {
        mesh_pipeline_build(
            &ctx,
            MeshPipelineTestInfo {
                use_task: true,
                use_frag: false,
                draw: true,
                divergent: false,
            },
        );
    });
#[apply(gpu_test!)]
pub static MESH_PIPELINE_BASIC_MESH_FRAG: GpuTestConfiguration =
    default_gpu_test_config(DrawType::Standard).run_sync(|ctx| {
        mesh_pipeline_build(
            &ctx,
            MeshPipelineTestInfo {
                use_task: false,
                use_frag: true,
                draw: true,
                divergent: false,
            },
        );
    });
#[apply(gpu_test!)]
pub static MESH_PIPELINE_BASIC_TASK_MESH_FRAG: GpuTestConfiguration =
    default_gpu_test_config(DrawType::Standard).run_sync(|ctx| {
        mesh_pipeline_build(
            &ctx,
            MeshPipelineTestInfo {
                use_task: true,
                use_frag: true,
                draw: true,
                divergent: false,
            },
        );
    });
#[apply(gpu_test!)]
pub static MESH_PIPELINE_BASIC_MESH_NO_DRAW: GpuTestConfiguration =
    default_gpu_test_config(DrawType::Standard).run_sync(|ctx| {
        mesh_pipeline_build(
            &ctx,
            MeshPipelineTestInfo {
                use_task: false,
                use_frag: false,
                draw: false,
                divergent: false,
            },
        );
    });
#[apply(gpu_test!)]
pub static MESH_PIPELINE_BASIC_TASK_MESH_FRAG_NO_DRAW: GpuTestConfiguration =
    default_gpu_test_config(DrawType::Standard).run_sync(|ctx| {
        mesh_pipeline_build(
            &ctx,
            MeshPipelineTestInfo {
                use_task: true,
                use_frag: true,
                draw: false,
                divergent: false,
            },
        );
    });

// Mesh draw
#[apply(gpu_test!)]
pub static MESH_DRAW: GpuTestConfiguration =
    default_gpu_test_config(DrawType::Standard).run_sync(|ctx| {
        mesh_draw(
            &ctx,
            DrawType::Standard,
            MeshPipelineTestInfo {
                use_task: true,
                use_frag: true,
                draw: true,
                divergent: false,
            },
        );
    });
#[apply(gpu_test!)]
pub static MESH_DRAW_NO_TASK: GpuTestConfiguration = default_gpu_test_config(DrawType::Standard)
    .run_sync(|ctx| {
        mesh_draw(
            &ctx,
            DrawType::Standard,
            MeshPipelineTestInfo {
                use_task: false,
                use_frag: true,
                draw: true,
                divergent: false,
            },
        );
    });
#[apply(gpu_test!)]
pub static MESH_DRAW_DIVERGENT: GpuTestConfiguration = default_gpu_test_config(DrawType::Standard)
    .run_sync(|ctx| {
        mesh_draw(
            &ctx,
            DrawType::Standard,
            MeshPipelineTestInfo {
                use_task: false,
                use_frag: true,
                draw: true,
                divergent: true,
            },
        );
    });
#[apply(gpu_test!)]
pub static MESH_DRAW_INDIRECT: GpuTestConfiguration = default_gpu_test_config(DrawType::Indirect)
    .run_sync(|ctx| {
        mesh_draw(
            &ctx,
            DrawType::Indirect,
            MeshPipelineTestInfo {
                use_task: true,
                use_frag: true,
                draw: true,
                divergent: false,
            },
        );
    });
#[apply(gpu_test!)]
pub static MESH_MULTI_DRAW_INDIRECT: GpuTestConfiguration =
    default_gpu_test_config(DrawType::MultiIndirect).run_sync(|ctx| {
        mesh_draw(
            &ctx,
            DrawType::MultiIndirect,
            MeshPipelineTestInfo {
                use_task: true,
                use_frag: true,
                draw: true,
                divergent: false,
            },
        );
    });
#[apply(gpu_test!)]
pub static MESH_MULTI_DRAW_INDIRECT_COLOR_READBACK: GpuTestConfiguration =
    default_gpu_test_config(DrawType::MultiIndirect)
        .run_async(mesh_multi_draw_indirect_color_readback);
#[apply(gpu_test!)]
pub static MESH_MULTI_DRAW_INDIRECT_COUNT: GpuTestConfiguration =
    default_gpu_test_config(DrawType::MultiIndirectCount).run_sync(|ctx| {
        mesh_draw(
            &ctx,
            DrawType::MultiIndirectCount,
            MeshPipelineTestInfo {
                use_task: true,
                use_frag: true,
                draw: true,
                divergent: false,
            },
        );
    });

fn mesh_command_index_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    task: bool,
    ordinal: bool,
) -> wgpu::RenderPipeline {
    device.create_mesh_pipeline(&wgpu::MeshPipelineDescriptor {
        label: Some(if task {
            "mesh command ordinal with task stage"
        } else {
            "mesh command ordinal mesh-only"
        }),
        layout: Some(layout),
        task: task.then_some(wgpu::TaskState {
            module: shader,
            entry_point: Some("task_indexed"),
            compilation_options: Default::default(),
        }),
        mesh: wgpu::MeshState {
            module: shader,
            entry_point: Some(if task {
                "mesh_with_task"
            } else if ordinal {
                "mesh_indexed"
            } else {
                "mesh_plain"
            }),
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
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
    })
}

fn mesh_command_index_shader(device: &wgpu::Device) -> wgpu::ShaderModule {
    let shader_error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = device.create_shader_module(wgpu::include_wgsl!("command_index.wgsl"));
    let shader_info = pollster::block_on(shader.get_compilation_info());
    let shader_error = pollster::block_on(shader_error_scope.pop());
    assert!(
        shader_error.is_none(),
        "mesh command index WGSL failed: {:#?}",
        shader_info.messages
    );
    shader
}

fn mesh_command_index_target(device: &wgpu::Device) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mesh command ordinal readback target"),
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
}

fn mesh_command_index_pass(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::RenderPipeline,
    bind_groups: [&wgpu::BindGroup; 3],
    mesh_record_offset: u32,
    diagnostics_offset: u32,
    indirect_args: &wgpu::Buffer,
    indirect_offset: u64,
    count_buffer: &wgpu::Buffer,
    count_offset: u64,
    target: &wgpu::Texture,
) {
    let view = target.create_view(&Default::default());
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("mesh command ordinal counted pass"),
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
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_groups[0], &[]);
    pass.set_bind_group(1, bind_groups[1], &[]);
    pass.set_bind_group(2, bind_groups[2], &[mesh_record_offset, diagnostics_offset]);
    pass.multi_draw_mesh_tasks_indirect_count(
        indirect_args,
        indirect_offset,
        count_buffer,
        count_offset,
        4,
    );
}

fn mesh_command_index_direct_pass(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::RenderPipeline,
    bind_groups: [&wgpu::BindGroup; 3],
    target: &wgpu::Texture,
) {
    let view = target.create_view(&Default::default());
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("ordinary direct mesh control pass"),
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
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_groups[0], &[]);
    pass.set_bind_group(1, bind_groups[1], &[]);
    pass.set_bind_group(2, bind_groups[2], &[0, 0]);
    pass.draw_mesh_tasks(1, 1, 1);
}

fn assert_mesh_command_index_direct_refused(
    device: &wgpu::Device,
    pipeline: &wgpu::RenderPipeline,
    bind_groups: [&wgpu::BindGroup; 3],
    target: &wgpu::Texture,
) {
    wgpu_test::fail(
        device,
        || {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("refuse direct draw for ordinal-reading pipeline"),
            });
            let view = target.create_view(&Default::default());
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("refused direct mesh command ordinal pass"),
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
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_groups[0], &[]);
            pass.set_bind_group(1, bind_groups[1], &[]);
            pass.set_bind_group(2, bind_groups[2], &[0, 0]);
            pass.draw_mesh_tasks(1, 1, 1);
            drop(pass);
            let _ = encoder.finish();
        },
        Some("requires counted mesh-task multi-draw"),
    );
}

fn assert_mesh_command_index_bundle_draws_refused(
    device: &wgpu::Device,
    pipeline: &wgpu::RenderPipeline,
    indirect_args: &wgpu::Buffer,
) {
    for indirect in [false, true] {
        wgpu_test::fail(
            device,
            || {
                let mut encoder =
                    device.create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
                        color_formats: &[Some(wgpu::TextureFormat::Rgba8Unorm)],
                        sample_count: 1,
                        ..Default::default()
                    });
                encoder.set_pipeline(pipeline);
                if indirect {
                    encoder.draw_indirect(indirect_args, 112);
                } else {
                    encoder.draw(0..3, 0..1);
                }
                let _ = encoder.finish(&wgpu::RenderBundleDescriptor::default());
            },
            Some("requires counted mesh-task multi-draw"),
        );
    }
}

fn mesh_command_index_ordinary_draw(
    pass: &mut wgpu::RenderPass<'_>,
    pipeline: &wgpu::RenderPipeline,
    bind_groups: [&wgpu::BindGroup; 3],
    bundle: Option<&wgpu::RenderBundle>,
) {
    if let Some(bundle) = bundle {
        pass.execute_bundles([bundle]);
    } else {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_groups[0], &[]);
        pass.set_bind_group(1, bind_groups[1], &[]);
        pass.set_bind_group(2, bind_groups[2], &[0, 0]);
        pass.draw_mesh_tasks(1, 1, 1);
    }
}

fn mesh_command_index_ordinal_draw(
    pass: &mut wgpu::RenderPass<'_>,
    pipeline: &wgpu::RenderPipeline,
    bind_groups: [&wgpu::BindGroup; 3],
    args: &wgpu::Buffer,
    counts: &wgpu::Buffer,
) {
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_groups[0], &[]);
    pass.set_bind_group(1, bind_groups[1], &[]);
    pass.set_bind_group(2, bind_groups[2], &[0, 0]);
    pass.multi_draw_mesh_tasks_indirect_count(args, 112, counts, 12, 4);
}

fn assert_mesh_command_index_mixed_order_refused(
    device: &wgpu::Device,
    ordinal_pipeline: &wgpu::RenderPipeline,
    ordinary_pipeline: &wgpu::RenderPipeline,
    bind_groups: [&wgpu::BindGroup; 3],
    target: &wgpu::Texture,
    args: &wgpu::Buffer,
    counts: &wgpu::Buffer,
) {
    let bundle_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ordinary vertex draw for mixed render-bundle validation"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
                @vertex
                fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
                    let positions = array<vec2f, 3>(
                        vec2f(-0.75, -0.75),
                        vec2f(0.75, -0.75),
                        vec2f(0.0, 0.75),
                    );
                    return vec4f(positions[index], 0.0, 1.0);
                }

                @fragment
                fn fs() -> @location(0) vec4f {
                    return vec4f(0.0, 1.0, 0.0, 1.0);
                }
            "#
            .into(),
        ),
    });
    let bundle_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("ordinary pipeline for mixed render-bundle validation"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &bundle_shader,
            entry_point: Some("vs"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &bundle_shader,
            entry_point: Some("fs"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        multiview_mask: None,
        cache: None,
    });
    let mut bundle_encoder =
        device.create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
            color_formats: &[Some(wgpu::TextureFormat::Rgba8Unorm)],
            sample_count: 1,
            ..Default::default()
        });
    bundle_encoder.set_pipeline(&bundle_pipeline);
    bundle_encoder.draw(0..3, 0..1);
    let ordinary_bundle = bundle_encoder.finish(&wgpu::RenderBundleDescriptor::default());

    for (ordinal_first, use_bundle) in [(false, false), (true, false), (false, true), (true, true)]
    {
        wgpu_test::fail(
            device,
            || {
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("refuse mixed ordinary and ordinal draws"),
                });
                let view = target.create_view(&Default::default());
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("refused mixed ordinary and ordinal pass"),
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

                let ordinary_bundle = use_bundle.then_some(&ordinary_bundle);
                if ordinal_first {
                    mesh_command_index_ordinal_draw(
                        &mut pass,
                        ordinal_pipeline,
                        bind_groups,
                        args,
                        counts,
                    );
                    mesh_command_index_ordinary_draw(
                        &mut pass,
                        ordinary_pipeline,
                        bind_groups,
                        ordinary_bundle,
                    );
                } else {
                    mesh_command_index_ordinary_draw(
                        &mut pass,
                        ordinary_pipeline,
                        bind_groups,
                        ordinary_bundle,
                    );
                    mesh_command_index_ordinal_draw(
                        &mut pass,
                        ordinal_pipeline,
                        bind_groups,
                        args,
                        counts,
                    );
                }
                drop(pass);
                let _ = encoder.finish();
            },
            Some("cannot mix ordinal and ordinary draws"),
        );
    }
}

fn assert_mesh_command_index_limit_refused(
    device: &wgpu::Device,
    pipeline: &wgpu::RenderPipeline,
    bind_groups: [&wgpu::BindGroup; 3],
    target: &wgpu::Texture,
    args: &wgpu::Buffer,
    counts: &wgpu::Buffer,
) {
    wgpu_test::fail(
        device,
        || {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("refuse oversized mesh ordinal range"),
            });
            let view = target.create_view(&Default::default());
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("refused oversized mesh command ordinal pass"),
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
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_groups[0], &[]);
            pass.set_bind_group(1, bind_groups[1], &[]);
            pass.set_bind_group(2, bind_groups[2], &[0, 0]);
            pass.multi_draw_mesh_tasks_indirect_count(args, 16, counts, 0, 4097);
            drop(pass);
            let _ = encoder.finish();
        },
        Some("exceeds the experiment limit"),
    );
}

fn mesh_command_index_pixel(bytes: &[u8], x: usize, y: usize) -> [u8; 4] {
    let index = (y * 64 + x) * 4;
    bytes[index..index + 4].try_into().unwrap()
}

async fn mesh_command_index_replay(ctx: TestingContext) {
    use std::num::{NonZeroU32, NonZeroU64};
    use wgpu::{BindingResource, BindingType, BufferBindingType, SamplerBindingType, ShaderStages};

    const MATERIAL_COUNT: u32 = 96;
    const RECORD_BYTES: u64 = 64;
    const DIAGNOSTIC_BYTES: u64 = 32;
    const DIAGNOSTIC_BUFFER_BYTES: u64 = 2048;

    let device = &ctx.device;
    let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("camera frame group"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::FRAGMENT,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: NonZeroU64::new(16),
            },
            count: None,
        }],
    });
    let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("native material texture and sampler arrays"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: NonZeroU32::new(MATERIAL_COUNT),
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Sampler(SamplerBindingType::Filtering),
                count: NonZeroU32::new(1),
            },
        ],
    });
    let mesh_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("native mesh runtime records and writable diagnostics"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::TASK | ShaderStages::MESH,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(16),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: ShaderStages::TASK | ShaderStages::MESH | ShaderStages::FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(4),
                },
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("camera/material/mesh ordinal layout"),
        bind_group_layouts: &[
            Some(&frame_layout),
            Some(&material_layout),
            Some(&mesh_layout),
        ],
        immediate_size: 0,
    });

    let frame_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("camera frame constants"),
        contents: bytemuck::cast_slice(&[1.0f32; 4]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let frame_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("camera frame group"),
        layout: &frame_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: frame_buffer.as_entire_binding(),
        }],
    });

    let colors = [
        [0, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 0, 0, 255],
    ];
    let mut material_textures = Vec::with_capacity(MATERIAL_COUNT as usize);
    let mut material_views = Vec::with_capacity(MATERIAL_COUNT as usize);
    for index in 0..MATERIAL_COUNT {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("native material texture array element"),
            size: wgpu::Extent3d {
                width: 1,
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
        let color = colors.get(index as usize).unwrap_or(&colors[0]);
        ctx.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            color,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        material_views.push(texture.create_view(&Default::default()));
        material_textures.push(texture);
    }
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("native material sampler array element"),
        min_filter: wgpu::FilterMode::Nearest,
        mag_filter: wgpu::FilterMode::Nearest,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    });
    let material_view_refs = material_views.iter().collect::<Vec<_>>();
    let sampler_refs = [&sampler];
    let material_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("native material arrays"),
        layout: &material_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureViewArray(&material_view_refs),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: BindingResource::SamplerArray(&sampler_refs),
            },
        ],
    });
    let direct_resource_layout =
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ordinary pipeline direct texture group for shrink control"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::MESH,
                    ty: BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::MESH,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
    let direct_resource_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ordinary direct texture resources later removed by pipeline shrink"),
        layout: &direct_resource_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&material_views[0]),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    });

    let record_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("GPU-generated runtime mesh rows with sparse reordered logical IDs"),
        size: RECORD_BYTES * 20,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let diagnostic_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("runtime writable mesh diagnostics"),
        size: DIAGNOSTIC_BUFFER_BYTES,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    {
        let mut mapped = diagnostic_buffer.slice(..).get_mapped_range_mut().unwrap();
        mapped.copy_from_slice(&[0; DIAGNOSTIC_BUFFER_BYTES as usize]);
    }
    diagnostic_buffer.unmap();
    let mesh_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("native mesh resources"),
        layout: &mesh_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &record_buffer,
                    offset: 0,
                    size: NonZeroU64::new(RECORD_BYTES),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &diagnostic_buffer,
                    offset: 0,
                    size: NonZeroU64::new(DIAGNOSTIC_BYTES),
                }),
            },
        ],
    });
    let mesh_group_wide = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("larger runtime mesh record window for layout-shrink diagnostic"),
        layout: &mesh_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &record_buffer,
                    offset: 0,
                    size: NonZeroU64::new(RECORD_BYTES * 2),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &diagnostic_buffer,
                    offset: 0,
                    size: NonZeroU64::new(DIAGNOSTIC_BYTES),
                }),
            },
        ],
    });
    let replacement_record_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("GPU-generated replacement runtime mesh rows"),
        size: RECORD_BYTES * 20,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let replacement_mesh_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("replacement native mesh resources"),
        layout: &mesh_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &replacement_record_buffer,
                    offset: 0,
                    size: NonZeroU64::new(RECORD_BYTES),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &diagnostic_buffer,
                    offset: 0,
                    size: NonZeroU64::new(DIAGNOSTIC_BYTES),
                }),
            },
        ],
    });

    let shader = mesh_command_index_shader(device);

    // Narrow mesh DrawIndex remains independent from the general vertex
    // capability. These are valid entry points individually; linking the
    // standalone mesh DrawIndex entry after a task stage must fail specifically
    // with the active-stage restriction.
    wgpu_test::fail(
        device,
        || {
            let _ = device.create_mesh_pipeline(&wgpu::MeshPipelineDescriptor {
                label: Some("reject mesh DrawIndex after active Task stage"),
                layout: Some(&layout),
                task: Some(wgpu::TaskState {
                    module: &shader,
                    entry_point: Some("task_indexed"),
                    compilation_options: Default::default(),
                }),
                mesh: wgpu::MeshState {
                    module: &shader,
                    entry_point: Some("mesh_indexed"),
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
        },
        Some("DrawId cannot be used in a mesh shader in a pipeline with a task shader"),
    );

    for (label, source) in [(
        "narrow mesh DrawIndex capability does not admit vertex DrawIndex",
        r#"
                enable draw_index;
                @vertex
                fn vertex_wrongly_reads_index(@builtin(draw_index) index: u32)
                    -> @builtin(position) vec4f {
                    return vec4f(f32(index), 0.0, 0.0, 1.0);
                }
            "#,
    )] {
        wgpu_test::fail(
            device,
            || {
                device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                })
            },
            None,
        );
    }

    let task_pipeline = mesh_command_index_pipeline(device, &layout, &shader, true, true);
    let mesh_only_pipeline = mesh_command_index_pipeline(device, &layout, &shader, false, true);
    let ordinary_pipeline = mesh_command_index_pipeline(device, &layout, &shader, false, false);
    let ordinary_shrink_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ordinary layout with an extra direct resource group"),
        bind_group_layouts: &[
            Some(&frame_layout),
            Some(&material_layout),
            Some(&mesh_layout),
            Some(&direct_resource_layout),
        ],
        immediate_size: 0,
    });
    let ordinary_shrink_pipeline =
        mesh_command_index_pipeline(device, &ordinary_shrink_layout, &shader, false, false);

    let indirect_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("GPU-generated mesh argument blocks"),
        size: 160,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
        mapped_at_creation: false,
    });
    let count_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("GPU-generated counted-mesh counts"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
        mapped_at_creation: false,
    });
    let args_shader = device.create_shader_module(wgpu::include_wgsl!("command_index_args.wgsl"));
    let args_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("GPU-generated mesh argument/count producer"),
        layout: None,
        module: &args_shader,
        entry_point: Some("generate_args"),
        compilation_options: Default::default(),
        cache: None,
    });
    let args_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("GPU-generated mesh arguments and counts"),
        layout: &args_pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: indirect_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: count_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: record_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: replacement_record_buffer.as_entire_binding(),
            },
        ],
    });

    let targets = [
        mesh_command_index_target(device),
        mesh_command_index_target(device),
        mesh_command_index_target(device),
        mesh_command_index_target(device),
        mesh_command_index_target(device),
        mesh_command_index_target(device),
    ];
    let readbacks = targets
        .iter()
        .map(|texture| ReadbackBuffers::new(device, texture))
        .collect::<Vec<_>>();
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("mesh command ordinal command buffer"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("generate mesh args/counts on GPU"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&args_pipeline);
        pass.set_bind_group(0, &args_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    let groups = [&frame_group, &material_group, &mesh_group];
    let replacement_groups = [&frame_group, &material_group, &replacement_mesh_group];
    mesh_command_index_pass(
        &mut encoder,
        &task_pipeline,
        groups,
        0,
        0,
        &indirect_buffer,
        16,
        &count_buffer,
        0,
        &targets[0],
    );
    // The full-count false path must execute slot 3 after the zero-grid hole at
    // slot 2 and expose logical ID 1 (green). This makes the hole observable.
    mesh_command_index_pass(
        &mut encoder,
        &task_pipeline,
        groups,
        0,
        256,
        &indirect_buffer,
        64,
        &count_buffer,
        4,
        &targets[1],
    );
    mesh_command_index_pass(
        &mut encoder,
        &task_pipeline,
        groups,
        0,
        0,
        &indirect_buffer,
        112,
        &count_buffer,
        8,
        &targets[2],
    );
    // Pipeline switch and a second non-zero argument/count origin; local slot
    // zero reads a different record set and must restart its ordinal at zero.
    mesh_command_index_pass(
        &mut encoder,
        &mesh_only_pipeline,
        replacement_groups,
        256,
        0,
        &indirect_buffer,
        112,
        &count_buffer,
        12,
        &targets[3],
    );
    // The compatible groups survive an ordinary-to-ordinal pipeline layout
    // shrink when no ordinary draw has run in this ordinal-only pass.
    {
        let view = targets[5].create_view(&Default::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ordinal-only compatible pipeline layout shrink"),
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
        pass.set_pipeline(&ordinary_shrink_pipeline);
        pass.set_bind_group(0, &frame_group, &[]);
        pass.set_bind_group(1, &material_group, &[]);
        pass.set_bind_group(2, &mesh_group_wide, &[256, 768]);
        pass.set_bind_group(3, &direct_resource_group, &[]);
        pass.set_pipeline(&task_pipeline);
        pass.multi_draw_mesh_tasks_indirect_count(&indirect_buffer, 112, &count_buffer, 12, 4);
    }
    mesh_command_index_direct_pass(&mut encoder, &ordinary_pipeline, groups, &targets[4]);
    assert_mesh_command_index_mixed_order_refused(
        device,
        &task_pipeline,
        &ordinary_pipeline,
        groups,
        &targets[5],
        &indirect_buffer,
        &count_buffer,
    );
    for (readback, target) in readbacks.iter().zip(&targets) {
        readback.copy_from(device, &mut encoder, target);
    }
    let diagnostic_readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("diagnostic readback"),
        size: DIAGNOSTIC_BUFFER_BYTES,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_buffer_to_buffer(
        &diagnostic_buffer,
        0,
        &diagnostic_readback,
        0,
        DIAGNOSTIC_BUFFER_BYTES,
    );
    assert_mesh_command_index_direct_refused(device, &mesh_only_pipeline, groups, &targets[0]);
    assert_mesh_command_index_bundle_draws_refused(device, &task_pipeline, &indirect_buffer);
    assert_mesh_command_index_limit_refused(
        device,
        &task_pipeline,
        groups,
        &targets[0],
        &indirect_buffer,
        &count_buffer,
    );
    ctx.queue.submit([encoder.finish()]);

    drop(frame_group);
    drop(material_group);
    drop(mesh_group);
    drop(mesh_group_wide);
    drop(replacement_mesh_group);
    drop(frame_buffer);
    drop(material_textures);
    drop(material_views);
    drop(sampler);
    drop(record_buffer);
    drop(replacement_record_buffer);
    drop(diagnostic_buffer);
    drop(indirect_buffer);
    drop(count_buffer);
    drop(args_group);
    drop(args_pipeline);
    drop(task_pipeline);
    drop(mesh_only_pipeline);
    drop(ordinary_pipeline);
    drop(shader);
    drop(layout);
    drop(frame_layout);
    drop(material_layout);
    drop(mesh_layout);
    drop(targets);

    let mut images = Vec::with_capacity(readbacks.len());
    for readback in &readbacks {
        images.push(readback.retrieve(&ctx, wgpu::TextureAspect::All).await);
    }
    diagnostic_readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |_| {});
    ctx.async_poll(wgpu::PollType::wait_indefinitely())
        .await
        .unwrap();
    let diagnostics: [u32; 512] = {
        let mapped = diagnostic_readback.slice(..).get_mapped_range().unwrap();
        *bytemuck::from_bytes(&mapped)
    };
    diagnostic_readback.unmap();

    let expected_red = [255, 0, 0, 255];
    let expected_green = [0, 255, 0, 255];
    let expected_blue = [0, 0, 255, 255];
    let expected_clear = [0, 0, 0, 0];
    let first = images[0].all();
    assert_eq!(mesh_command_index_pixel(first, 51, 32), expected_red);
    assert_eq!(mesh_command_index_pixel(first, 38, 32), expected_blue);
    assert_eq!(mesh_command_index_pixel(first, 26, 32), expected_clear);

    let full = images[1].all();
    assert_eq!(mesh_command_index_pixel(full, 51, 32), expected_red);
    assert_eq!(mesh_command_index_pixel(full, 38, 32), expected_blue);
    assert_eq!(mesh_command_index_pixel(full, 26, 32), expected_green);
    assert_eq!(mesh_command_index_pixel(full, 13, 32), expected_clear);
    assert!(images[2].all().iter().all(|byte| *byte == 0));
    assert_eq!(
        mesh_command_index_pixel(images[3].all(), 38, 32),
        expected_blue
    );
    assert_eq!(
        mesh_command_index_pixel(images[3].all(), 26, 32),
        expected_clear
    );
    assert_eq!(
        mesh_command_index_pixel(images[4].all(), 26, 32),
        expected_green
    );
    assert_eq!(
        mesh_command_index_pixel(images[4].all(), 38, 32),
        expected_clear
    );
    assert_eq!(
        mesh_command_index_pixel(images[5].all(), 51, 32),
        expected_red
    );

    assert_eq!(&diagnostics[..4], [4, 0, 4, 0]);
    assert_eq!(&diagnostics[64..68], [4, 0, 4, 4]);
    assert_eq!(diagnostics[192], 8);
    assert_eq!(diagnostics[196], 3);
}

#[apply(gpu_test!)]
pub static MESH_COMMAND_INDEX_REPLAY: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .instance_flags(wgpu::InstanceFlags::GPU_BASED_VALIDATION)
            .features(
                wgpu::Features::EXPERIMENTAL_MESH_SHADER
                    | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
                    | wgpu::Features::TEXTURE_BINDING_ARRAY
                    | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
            )
            .limits(wgpu::Limits {
                max_binding_array_elements_per_shader_stage: 97,
                max_binding_array_sampler_elements_per_shader_stage: 1,
                ..wgpu::Limits::default().using_recommended_minimum_mesh_shader_values()
            })
            .disable_mtl_shader_validation()
            .skip(wgpu_test::FailureCase::backend(!wgpu::Backends::METAL)),
    )
    .run_async(mesh_command_index_replay);
