use wgpu::util::DeviceExt;
use wgpu_test::{
    apply, gpu_test, image::ReadbackBuffers, GpuTestConfiguration, TestParameters, TestingContext,
};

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
            entry_point: Some(if ordinal {
                "task_indexed"
            } else {
                "task_plain"
            }),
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

fn mesh_command_index_blue_depth_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
) -> wgpu::RenderPipeline {
    device.create_mesh_pipeline(&wgpu::MeshPipelineDescriptor {
        label: Some("pooled ICB PSO refresh fragment/depth discriminator"),
        layout: Some(layout),
        task: Some(wgpu::TaskState {
            module: shader,
            entry_point: Some("task_indexed"),
            compilation_options: Default::default(),
        }),
        mesh: wgpu::MeshState {
            module: shader,
            entry_point: Some("mesh_with_task"),
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fragment_blue"),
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
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview: None,
        cache: None,
    })
}

fn mesh_command_index_msaa_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
) -> wgpu::RenderPipeline {
    device.create_mesh_pipeline(&wgpu::MeshPipelineDescriptor {
        label: Some("mesh command ordinal with resolve attachment"),
        layout: Some(layout),
        task: Some(wgpu::TaskState {
            module: shader,
            entry_point: Some("task_indexed"),
            compilation_options: Default::default(),
        }),
        mesh: wgpu::MeshState {
            module: shader,
            entry_point: Some("mesh_with_task"),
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
        multisample: wgpu::MultisampleState {
            count: 4,
            ..Default::default()
        },
        multiview: None,
        cache: None,
    })
}

fn mesh_command_index_mrt_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
) -> wgpu::RenderPipeline {
    device.create_mesh_pipeline(&wgpu::MeshPipelineDescriptor {
        label: Some("task mesh ordinal color ID depth pipeline"),
        layout: Some(layout),
        task: Some(wgpu::TaskState {
            module: shader,
            entry_point: Some("task_indexed"),
            compilation_options: Default::default(),
        }),
        mesh: wgpu::MeshState {
            module: shader,
            entry_point: Some("mesh_with_task"),
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fragment_id"),
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::R32Uint,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview: None,
        cache: None,
    })
}

const STANDARD_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 1] = [wgpu::VertexAttribute {
    format: wgpu::VertexFormat::Float32x2,
    offset: 0,
    shader_location: 0,
}];
const STANDARD_INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 1] = [wgpu::VertexAttribute {
    format: wgpu::VertexFormat::Uint32,
    offset: 0,
    shader_location: 1,
}];

fn standard_vertex_buffers() -> [Option<wgpu::VertexBufferLayout<'static>>; 2] {
    [
        Some(wgpu::VertexBufferLayout {
            array_stride: 8,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &STANDARD_VERTEX_ATTRIBUTES,
        }),
        Some(wgpu::VertexBufferLayout {
            array_stride: 4,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &STANDARD_INSTANCE_ATTRIBUTES,
        }),
    ]
}

fn mesh_command_index_standard_mrt_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
) -> wgpu::RenderPipeline {
    let shader_error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ordinary vertex MRT draw with material and depth"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
                enable wgpu_binding_array;
                @group(0) @binding(0) var materials: binding_array<texture_2d<f32>>;
                @group(0) @binding(1) var material_samplers: binding_array<sampler>;
                struct VertexInput { @location(0) position: vec2f }
                struct InstanceInput { @location(1) material_id: u32 }
                struct Output {
                    @builtin(position) position: vec4f,
                    @location(0) @interpolate(flat) material_id: u32,
                }
                struct FragmentOutput {
                    @location(0) color: vec4f,
                    @location(1) logical_id: u32,
                }
                @vertex
                fn vs(vertex: VertexInput, instance: InstanceInput) -> Output {
                    var output: Output;
                    output.position = vec4f(vertex.position, 0.75, 1.0);
                    output.material_id = instance.material_id;
                    return output;
                }
                @fragment
                fn fs(input: Output) -> FragmentOutput {
                    var output: FragmentOutput;
                    output.color = textureSample(
                        materials[input.material_id], material_samplers[0], vec2f(0.5, 0.5));
                    output.logical_id = 777u;
                    return output;
                }
            "#
            .into(),
        ),
    });
    let shader_info = pollster::block_on(shader.get_compilation_info());
    let shader_error = pollster::block_on(shader_error_scope.pop());
    assert!(
        shader_error.is_none(),
        "ordinary MRT shader validation failed: {shader_error:#?}; messages: {:#?}",
        shader_info.messages
    );
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("ordinary vertex MRT draw with material and depth"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs"),
            buffers: &standard_vertex_buffers(),
            compilation_options: Default::default(),
        },
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs"),
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::R32Uint,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ],
            compilation_options: Default::default(),
        }),
        multiview_mask: None,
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
    mesh_command_index_ordinal_draw_at_offsets(
        pass,
        pipeline,
        bind_groups,
        args,
        counts,
        112,
        12,
        4,
    );
}

fn mesh_command_index_ordinal_draw_at_offsets(
    pass: &mut wgpu::RenderPass<'_>,
    pipeline: &wgpu::RenderPipeline,
    bind_groups: [&wgpu::BindGroup; 3],
    args: &wgpu::Buffer,
    counts: &wgpu::Buffer,
    args_offset: u64,
    count_offset: u64,
    max_count: u32,
) {
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_groups[0], &[]);
    pass.set_bind_group(1, bind_groups[1], &[]);
    pass.set_bind_group(2, bind_groups[2], &[0, 0]);
    pass.multi_draw_mesh_tasks_indirect_count(args, args_offset, counts, count_offset, max_count);
}

#[derive(Clone, Copy)]
enum OrdinaryMixedDraw<'a> {
    MeshDirect {
        pipeline: &'a wgpu::RenderPipeline,
        groups: [&'a wgpu::BindGroup; 3],
    },
    MeshIndirect {
        pipeline: &'a wgpu::RenderPipeline,
        groups: [&'a wgpu::BindGroup; 3],
        args: &'a wgpu::Buffer,
    },
    Vertex {
        pipeline: &'a wgpu::RenderPipeline,
        resources: StandardVertexResources<'a>,
        kind: OrdinaryVertexDraw<'a>,
    },
}

#[derive(Clone, Copy)]
enum OrdinaryVertexDraw<'a> {
    Direct,
    Indirect(&'a wgpu::Buffer),
    Indexed,
    IndexedIndirect(&'a wgpu::Buffer),
}

#[derive(Clone, Copy)]
struct StandardVertexResources<'a> {
    material_group: &'a wgpu::BindGroup,
    vertices: &'a wgpu::Buffer,
    instances: &'a wgpu::Buffer,
    indices: &'a wgpu::Buffer,
}

fn set_standard_vertex_state(
    pass: &mut wgpu::RenderPass<'_>,
    pipeline: &wgpu::RenderPipeline,
    resources: StandardVertexResources<'_>,
) {
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, resources.material_group, &[]);
    pass.set_vertex_buffer(0, resources.vertices.slice(..));
    pass.set_vertex_buffer(1, resources.instances.slice(..));
}

fn record_ordinary_mixed_draw(pass: &mut wgpu::RenderPass<'_>, draw: OrdinaryMixedDraw<'_>) {
    match draw {
        OrdinaryMixedDraw::MeshDirect { pipeline, groups } => {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, groups[0], &[]);
            pass.set_bind_group(1, groups[1], &[]);
            pass.set_bind_group(2, groups[2], &[0, 0]);
            pass.draw_mesh_tasks(1, 1, 1);
        }
        OrdinaryMixedDraw::MeshIndirect {
            pipeline,
            groups,
            args,
        } => {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, groups[0], &[]);
            pass.set_bind_group(1, groups[1], &[]);
            pass.set_bind_group(2, groups[2], &[0, 0]);
            pass.draw_mesh_tasks_indirect(args, 112);
        }
        OrdinaryMixedDraw::Vertex {
            pipeline,
            resources,
            kind,
        } => {
            set_standard_vertex_state(pass, pipeline, resources);
            match kind {
                OrdinaryVertexDraw::Direct => pass.draw(0..3, 0..1),
                OrdinaryVertexDraw::Indirect(args) => pass.draw_indirect(args, 0),
                OrdinaryVertexDraw::Indexed => {
                    pass.set_index_buffer(resources.indices.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..3, 0, 0..1);
                }
                OrdinaryVertexDraw::IndexedIndirect(args) => {
                    pass.set_index_buffer(resources.indices.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed_indirect(args, 160);
                }
            }
        }
    }
}

fn mesh_command_index_mixed_order(
    encoder: &mut wgpu::CommandEncoder,
    ordinal_first: bool,
    ordinal_pipeline: &wgpu::RenderPipeline,
    ordinary_draw: OrdinaryMixedDraw<'_>,
    bind_groups: [&wgpu::BindGroup; 3],
    target: &wgpu::Texture,
    args: &wgpu::Buffer,
    counts: &wgpu::Buffer,
) {
    let view = target.create_view(&Default::default());
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("ordinary single draw and ordinal mesh draw"),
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
    if ordinal_first {
        mesh_command_index_ordinal_draw(&mut pass, ordinal_pipeline, bind_groups, args, counts);
        record_ordinary_mixed_draw(&mut pass, ordinary_draw);
    } else {
        record_ordinary_mixed_draw(&mut pass, ordinary_draw);
        mesh_command_index_ordinal_draw(&mut pass, ordinal_pipeline, bind_groups, args, counts);
    }
}

fn assert_mesh_command_index_ordinary_bundle_mixed_refused(
    device: &wgpu::Device,
    ordinal_pipeline: &wgpu::RenderPipeline,
    ordinary_pipeline: &wgpu::RenderPipeline,
    groups: [&wgpu::BindGroup; 3],
    vertex_resources: StandardVertexResources<'_>,
    target: &wgpu::Texture,
    args: &wgpu::Buffer,
    counts: &wgpu::Buffer,
) {
    let mut bundle_encoder =
        device.create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
            color_formats: &[Some(wgpu::TextureFormat::Rgba8Unorm)],
            sample_count: 1,
            ..Default::default()
        });
    bundle_encoder.set_pipeline(ordinary_pipeline);
    bundle_encoder.set_bind_group(0, vertex_resources.material_group, &[]);
    bundle_encoder.set_vertex_buffer(0, vertex_resources.vertices.slice(..));
    bundle_encoder.set_vertex_buffer(1, vertex_resources.instances.slice(..));
    bundle_encoder.draw(0..3, 0..1);
    let ordinary_bundle = bundle_encoder.finish(&wgpu::RenderBundleDescriptor::default());

    for ordinal_first in [false, true] {
        wgpu_test::fail(
            device,
            || {
                let mut encoder =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                let view = target.create_view(&Default::default());
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ordinary bundle and ordinal mixed refusal"),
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
                if ordinal_first {
                    mesh_command_index_ordinal_draw(
                        &mut pass,
                        ordinal_pipeline,
                        groups,
                        args,
                        counts,
                    );
                    pass.execute_bundles([&ordinary_bundle]);
                } else {
                    pass.execute_bundles([&ordinary_bundle]);
                    mesh_command_index_ordinal_draw(
                        &mut pass,
                        ordinal_pipeline,
                        groups,
                        args,
                        counts,
                    );
                }
                drop(pass);
                let _ = encoder.finish();
            },
            Some("unsupported combination of draw modes"),
        );
    }
}

fn assert_mesh_command_index_ordinary_multi_mixed_refused(
    device: &wgpu::Device,
    ordinal_pipeline: &wgpu::RenderPipeline,
    ordinary_pipeline: &wgpu::RenderPipeline,
    groups: [&wgpu::BindGroup; 3],
    vertex_resources: StandardVertexResources<'_>,
    target: &wgpu::Texture,
    args: &wgpu::Buffer,
    counts: &wgpu::Buffer,
) {
    for ordinal_first in [false, true] {
        wgpu_test::fail(
            device,
            || {
                let mut encoder =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                let view = target.create_view(&Default::default());
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ordinary multi and ordinal mixed refusal"),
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
                let ordinary = |pass: &mut wgpu::RenderPass<'_>| {
                    set_standard_vertex_state(pass, ordinary_pipeline, vertex_resources);
                    pass.multi_draw_indirect_count(args, 0, counts, 0, 1);
                };
                if ordinal_first {
                    mesh_command_index_ordinal_draw(
                        &mut pass,
                        ordinal_pipeline,
                        groups,
                        args,
                        counts,
                    );
                    ordinary(&mut pass);
                } else {
                    ordinary(&mut pass);
                    mesh_command_index_ordinal_draw(
                        &mut pass,
                        ordinal_pipeline,
                        groups,
                        args,
                        counts,
                    );
                }
                drop(pass);
                let _ = encoder.finish();
            },
            Some("unsupported combination of draw modes"),
        );
    }
}

fn assert_mesh_command_index_immediate_mixed_refused(
    device: &wgpu::Device,
    ordinal_pipeline: &wgpu::RenderPipeline,
    ordinary_pipeline: &wgpu::RenderPipeline,
    groups: [&wgpu::BindGroup; 3],
    vertex_resources: StandardVertexResources<'_>,
    target: &wgpu::Texture,
    args: &wgpu::Buffer,
    counts: &wgpu::Buffer,
) {
    for ordinal_first in [false, true] {
        wgpu_test::fail(
            device,
            || {
                let mut encoder =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                let view = target.create_view(&Default::default());
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ordinary immediate data and ordinal mixed refusal"),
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
                let ordinary = |pass: &mut wgpu::RenderPass<'_>| {
                    set_standard_vertex_state(pass, ordinary_pipeline, vertex_resources);
                    pass.set_immediates(0, &[0u8; 4]);
                    pass.draw(0..3, 0..1);
                };
                if ordinal_first {
                    mesh_command_index_ordinal_draw(
                        &mut pass,
                        ordinal_pipeline,
                        groups,
                        args,
                        counts,
                    );
                    ordinary(&mut pass);
                } else {
                    ordinary(&mut pass);
                    mesh_command_index_ordinal_draw(
                        &mut pass,
                        ordinal_pipeline,
                        groups,
                        args,
                        counts,
                    );
                }
                drop(pass);
                let _ = encoder.finish();
            },
            Some("unsupported combination of draw modes"),
        );
    }
}

fn mesh_command_index_mixed_alternating_order(
    encoder: &mut wgpu::CommandEncoder,
    ordinal_first: bool,
    ordinal_pipeline: &wgpu::RenderPipeline,
    ordinary_mesh_pipeline: &wgpu::RenderPipeline,
    standard_pipeline: &wgpu::RenderPipeline,
    bind_groups: [&wgpu::BindGroup; 3],
    vertex_resources: StandardVertexResources<'_>,
    target: &wgpu::Texture,
    args: &wgpu::Buffer,
    counts: &wgpu::Buffer,
) {
    let view = target.create_view(&Default::default());
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("repeated mixed draws with viewport and scissor changes"),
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
    let ordinal = |pass: &mut wgpu::RenderPass<'_>| {
        mesh_command_index_ordinal_draw(pass, ordinal_pipeline, bind_groups, args, counts);
    };
    let ordinary_mesh = |pass: &mut wgpu::RenderPass<'_>| {
        pass.set_viewport(0.0, 0.0, 32.0, 64.0, 0.0, 1.0);
        pass.set_scissor_rect(0, 0, 1, 1);
        mesh_command_index_ordinary_draw(pass, ordinary_mesh_pipeline, bind_groups, None);
        pass.set_viewport(0.0, 0.0, 64.0, 64.0, 0.0, 1.0);
        pass.set_scissor_rect(0, 0, 64, 64);
    };
    let standard = |pass: &mut wgpu::RenderPass<'_>| {
        set_standard_vertex_state(pass, standard_pipeline, vertex_resources);
        pass.draw(0..3, 0..1);
    };
    if ordinal_first {
        ordinal(&mut pass);
        ordinary_mesh(&mut pass);
        ordinal(&mut pass);
        standard(&mut pass);
        ordinal(&mut pass);
    } else {
        ordinary_mesh(&mut pass);
        ordinal(&mut pass);
        standard(&mut pass);
        ordinal(&mut pass);
    }
    drop(pass);
}

fn mesh_command_index_standard_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
) -> wgpu::RenderPipeline {
    mesh_command_index_standard_pipeline_with_layout(device, layout)
}

fn mesh_command_index_standard_pipeline_with_layout(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ordinary vertex draw mixed with mesh command ordinal"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
                enable wgpu_binding_array;
                @group(0) @binding(0) var materials: binding_array<texture_2d<f32>>;
                @group(0) @binding(1) var material_samplers: binding_array<sampler>;
                struct VertexInput { @location(0) position: vec2f }
                struct InstanceInput { @location(1) material_id: u32 }
                struct Output {
                    @builtin(position) position: vec4f,
                    @location(0) @interpolate(flat) material_id: u32,
                }
                @vertex
                fn vs(vertex: VertexInput, instance: InstanceInput) -> Output {
                    var output: Output;
                    output.position = vec4f(vertex.position, 0.0, 1.0);
                    output.material_id = instance.material_id;
                    return output;
                }
                @fragment
                fn fs(input: Output) -> @location(0) vec4f {
                    return textureSample(
                        materials[input.material_id], material_samplers[0], vec2f(0.5, 0.5));
                }
            "#
            .into(),
        ),
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("ordinary vertex pipeline mixed with mesh command ordinal"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs"),
            buffers: &standard_vertex_buffers(),
            compilation_options: Default::default(),
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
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
    })
}

fn mesh_command_index_mixed_mrt_order(
    encoder: &mut wgpu::CommandEncoder,
    ordinal_first: bool,
    ordinal_pipeline: &wgpu::RenderPipeline,
    standard_pipeline: &wgpu::RenderPipeline,
    bind_groups: [&wgpu::BindGroup; 3],
    vertex_resources: StandardVertexResources<'_>,
    color: &wgpu::TextureView,
    ids: &wgpu::TextureView,
    depth: &wgpu::TextureView,
    args: &wgpu::Buffer,
    counts: &wgpu::Buffer,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("task mesh ordinal and ordinary MRT depth ordering"),
        color_attachments: &[
            Some(wgpu::RenderPassColorAttachment {
                view: color,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            }),
            Some(wgpu::RenderPassColorAttachment {
                view: ids,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            }),
        ],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth,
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
    let standard_draw = |pass: &mut wgpu::RenderPass<'_>| {
        set_standard_vertex_state(pass, standard_pipeline, vertex_resources);
        pass.draw(0..3, 0..1);
    };
    if ordinal_first {
        mesh_command_index_ordinal_draw_at_offsets(
            &mut pass,
            ordinal_pipeline,
            bind_groups,
            args,
            counts,
            16,
            0,
            4,
        );
        standard_draw(&mut pass);
    } else {
        standard_draw(&mut pass);
        mesh_command_index_ordinal_draw_at_offsets(
            &mut pass,
            ordinal_pipeline,
            bind_groups,
            args,
            counts,
            16,
            0,
            4,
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
    assert!(device.supports_mesh_command_index_mixed_draws());
    assert!(device.mesh_command_index_count_limit().is_some());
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
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Sampler(SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
                count: None,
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
    let suffix_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("later fragment uniform group shifts ordinal handle slots"),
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
    let wide_ordinal_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ordinal layout with later fragment buffer shifting handle slots"),
        bind_group_layouts: &[
            Some(&frame_layout),
            Some(&material_layout),
            Some(&mesh_layout),
            Some(&suffix_layout),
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
    let suffix_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("later fragment uniform for ordinal slot transition"),
        contents: bytemuck::cast_slice(&[0.0f32; 4]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let suffix_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("later fragment group for ordinal slot transition"),
        layout: &suffix_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: suffix_buffer.as_entire_binding(),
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
    let direct_mask_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("direct mask linear sampler distinct from material sampler"),
        min_filter: wgpu::FilterMode::Linear,
        mag_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    });
    let direct_mask = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("nonuniform direct mask for ordinal resource replay"),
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
            texture: &direct_mask,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &[255, 255, 255, 255, 0, 0, 0, 255],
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
    let direct_mask_view = direct_mask.create_view(&Default::default());
    let replacement_direct_mask = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("replacement nonuniform direct mask for ordinal resource replay"),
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
            texture: &replacement_direct_mask,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &[0, 0, 0, 255, 255, 255, 255, 255],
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
    let replacement_direct_mask_view = replacement_direct_mask.create_view(&Default::default());
    let ordinal_winner = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("direct Rgba32Uint winner payload for ordinal resource replay"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Uint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &ordinal_winner,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&[1u32, 2, 3, 0x8000_0001]),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(16),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    let ordinal_winner_view = ordinal_winner.create_view(&Default::default());
    let mismatched_winner = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("same canonical winner with mismatched physical work and triangle"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Uint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &mismatched_winner,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&[1u32, 2, 99, 0x8000_0007]),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(16),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    let mismatched_winner_view = mismatched_winner.create_view(&Default::default());
    let shadow_array = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("direct depth 2D array for ordinal resource replay"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 2,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
    });
    let shadow_layer_views = [0, 1].map(|base_array_layer| {
        shadow_array.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer,
            array_layer_count: Some(1),
            ..Default::default()
        })
    });
    let shadow_array_view = shadow_array.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        base_array_layer: 0,
        array_layer_count: Some(2),
        ..Default::default()
    });
    let field_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("direct unfilterable 3D field for ordinal resource replay"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &field_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&[0.75f32]),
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
    let field_texture_view = field_texture.create_view(&Default::default());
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
            wgpu::BindGroupEntry {
                binding: 2,
                resource: BindingResource::TextureView(&direct_mask_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: BindingResource::Sampler(&direct_mask_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: BindingResource::TextureView(&ordinal_winner_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: BindingResource::TextureView(&shadow_array_view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: BindingResource::TextureView(&field_texture_view),
            },
        ],
    });
    let mismatched_winner_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("material resources with same-ID mismatched winner payload"),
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
            wgpu::BindGroupEntry {
                binding: 2,
                resource: BindingResource::TextureView(&direct_mask_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: BindingResource::Sampler(&direct_mask_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: BindingResource::TextureView(&mismatched_winner_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: BindingResource::TextureView(&shadow_array_view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: BindingResource::TextureView(&field_texture_view),
            },
        ],
    });
    let replacement_direct_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("replacement direct texture and nearest sampler for counted replay"),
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
            wgpu::BindGroupEntry {
                binding: 2,
                resource: BindingResource::TextureView(&replacement_direct_mask_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: BindingResource::Sampler(&sampler),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: BindingResource::TextureView(&ordinal_winner_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: BindingResource::TextureView(&shadow_array_view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: BindingResource::TextureView(&field_texture_view),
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
    let suffix_transition_diagnostics = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("isolated diagnostics for compatible prefix layout transition"),
        size: DIAGNOSTIC_BUFFER_BYTES,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let suffix_transition_mesh_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("isolated mesh resources for compatible prefix layout transition"),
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
                    buffer: &suffix_transition_diagnostics,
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
    let msaa_pipeline = mesh_command_index_msaa_pipeline(device, &layout, &shader);
    let wide_ordinal_pipeline =
        mesh_command_index_pipeline(device, &wide_ordinal_layout, &shader, true, true);
    let task_plain_pipeline = mesh_command_index_pipeline(device, &layout, &shader, true, false);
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

    let unsupported_ordinal_group =
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("unsupported storage texture in ordinal resource layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            }],
        });
    let unsupported_ordinal_layout =
        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ordinal pipeline layout with unsupported storage texture"),
            bind_group_layouts: &[
                Some(&frame_layout),
                Some(&material_layout),
                Some(&mesh_layout),
                Some(&unsupported_ordinal_group),
            ],
            immediate_size: 0,
        });
    let unsupported_scope = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let _unsupported_pipeline =
        mesh_command_index_pipeline(device, &unsupported_ordinal_layout, &shader, true, true);
    let unsupported_error = pollster::block_on(unsupported_scope.pop())
        .expect("storage textures are refused for counted mesh resource replay");
    assert!(
        format!("{unsupported_error:?}").contains("mesh command ordinal"),
        "unexpected counted mesh layout refusal: {unsupported_error:?}"
    );

    let indirect_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("GPU-generated mesh argument blocks"),
        size: 192,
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
        mesh_command_index_target(device),
        mesh_command_index_target(device),
        mesh_command_index_target(device),
        mesh_command_index_target(device),
        mesh_command_index_target(device),
        mesh_command_index_target(device),
        mesh_command_index_target(device),
        mesh_command_index_target(device),
        mesh_command_index_target(device),
        mesh_command_index_target(device),
        mesh_command_index_target(device),
        mesh_command_index_target(device),
        mesh_command_index_target(device),
        mesh_command_index_target(device),
        mesh_command_index_target(device),
        mesh_command_index_target(device),
        mesh_command_index_target(device),
    ];
    let make_attachment = |format, label| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    let attachment_targets = [
        [
            make_attachment(wgpu::TextureFormat::Rgba8Unorm, "mixed MRT color 0"),
            make_attachment(wgpu::TextureFormat::R32Uint, "mixed MRT logical ID 0"),
            make_attachment(wgpu::TextureFormat::Depth32Float, "mixed MRT depth 0"),
        ],
        [
            make_attachment(wgpu::TextureFormat::Rgba8Unorm, "mixed MRT color 1"),
            make_attachment(wgpu::TextureFormat::R32Uint, "mixed MRT logical ID 1"),
            make_attachment(wgpu::TextureFormat::Depth32Float, "mixed MRT depth 1"),
        ],
    ];
    let readbacks = targets
        .iter()
        .map(|texture| ReadbackBuffers::new(device, texture))
        .collect::<Vec<_>>();
    let layout_shrink_target = mesh_command_index_target(device);
    let layout_shrink_readback = ReadbackBuffers::new(device, &layout_shrink_target);
    let suffix_transition_target = mesh_command_index_target(device);
    let suffix_transition_readback = ReadbackBuffers::new(device, &suffix_transition_target);
    let resolve_target = mesh_command_index_target(device);
    let resolve_readback = ReadbackBuffers::new(device, &resolve_target);
    let mismatched_winner_target = mesh_command_index_target(device);
    let mismatched_winner_readback = ReadbackBuffers::new(device, &mismatched_winner_target);
    let sampler_replacement_target = mesh_command_index_target(device);
    let sampler_replacement_readback = ReadbackBuffers::new(device, &sampler_replacement_target);
    let msaa_target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("four-sample ordinal color attachment with resolve"),
        size: wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 4,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let attachment_readbacks = attachment_targets
        .iter()
        .map(|attachments| {
            [
                ReadbackBuffers::new(device, &attachments[0]),
                ReadbackBuffers::new(device, &attachments[1]),
                ReadbackBuffers::new(device, &attachments[2]),
            ]
        })
        .collect::<Vec<_>>();
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("mesh command ordinal command buffer"),
    });
    for (view, depth) in shadow_layer_views.iter().zip([0.75, 0.5]) {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("initialize direct depth array layer"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(depth),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("generate mesh args/counts on GPU"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&args_pipeline);
        pass.set_bind_group(0, &args_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    {
        let view = suffix_transition_target.create_view(&Default::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("compatible prefix handle replay after ordinal slot shift"),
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
        pass.set_pipeline(&wide_ordinal_pipeline);
        pass.set_bind_group(0, &frame_group, &[]);
        pass.set_bind_group(1, &material_group, &[]);
        pass.set_bind_group(2, &suffix_transition_mesh_group, &[0, 0]);
        pass.set_bind_group(3, &suffix_group, &[]);
        pass.multi_draw_mesh_tasks_indirect_count(&indirect_buffer, 16, &count_buffer, 8, 4);
        pass.set_pipeline(&task_pipeline);
        pass.multi_draw_mesh_tasks_indirect_count(&indirect_buffer, 64, &count_buffer, 4, 4);
    }
    suffix_transition_readback.copy_from(device, &mut encoder, &suffix_transition_target);

    {
        let view = msaa_target.create_view(&Default::default());
        let resolve_view = resolve_target.create_view(&Default::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("counted mesh ICB with active MSAA resolve attachment"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: Some(&resolve_view),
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
        pass.set_pipeline(&msaa_pipeline);
        pass.set_bind_group(0, &frame_group, &[]);
        pass.set_bind_group(1, &material_group, &[]);
        pass.set_bind_group(2, &suffix_transition_mesh_group, &[0, 0]);
        pass.multi_draw_mesh_tasks_indirect_count(&indirect_buffer, 64, &count_buffer, 4, 4);
    }
    resolve_readback.copy_from(device, &mut encoder, &resolve_target);

    {
        let view = mismatched_winner_target.create_view(&Default::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("same canonical winner rejects mismatched physical work and triangle"),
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
        pass.set_pipeline(&task_pipeline);
        pass.set_bind_group(0, &frame_group, &[]);
        pass.set_bind_group(1, &mismatched_winner_group, &[]);
        pass.set_bind_group(2, &suffix_transition_mesh_group, &[0, 0]);
        pass.multi_draw_mesh_tasks_indirect_count(&indirect_buffer, 64, &count_buffer, 4, 4);
    }
    mismatched_winner_readback.copy_from(device, &mut encoder, &mismatched_winner_target);

    {
        let view = sampler_replacement_target.create_view(&Default::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("counted replay after direct mask texture and sampler replacement"),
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
        pass.set_pipeline(&task_pipeline);
        pass.set_bind_group(0, &frame_group, &[]);
        pass.set_bind_group(1, &replacement_direct_group, &[]);
        pass.set_bind_group(2, &suffix_transition_mesh_group, &[0, 0]);
        pass.multi_draw_mesh_tasks_indirect_count(&indirect_buffer, 64, &count_buffer, 4, 4);
    }
    sampler_replacement_readback.copy_from(device, &mut encoder, &sampler_replacement_target);

    let groups = [&frame_group, &material_group, &mesh_group];
    let replacement_groups = [&frame_group, &material_group, &replacement_mesh_group];
    let standard_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ordinary vertex material group layout"),
        bind_group_layouts: &[Some(&material_layout)],
        immediate_size: 0,
    });
    let standard_pipeline = mesh_command_index_standard_pipeline(device, &standard_layout);
    let immediate_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ordinary immediate mixed-draw refusal layout"),
        bind_group_layouts: &[Some(&material_layout)],
        immediate_size: 4,
    });
    let immediate_pipeline =
        mesh_command_index_standard_pipeline_with_layout(device, &immediate_layout);
    let standard_indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ordinary indexed mixed draw indices"),
        contents: bytemuck::cast_slice(&[0u16, 1, 2]),
        usage: wgpu::BufferUsages::INDEX,
    });
    let standard_vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ordinary mixed vertex draw positions"),
        contents: bytemuck::cast_slice(&[[-0.95f32, -0.75], [-0.10, -0.75], [-0.55, 0.75]]),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let standard_mrt_vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ordinary MRT overlap positions for depth ordering"),
        contents: bytemuck::cast_slice(&[[-2.0f32, -2.0], [2.0, -2.0], [0.0, 4.0]]),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let standard_instances = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ordinary mixed instance material index"),
        contents: bytemuck::cast_slice(&[1u32]),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let standard_resources = StandardVertexResources {
        material_group: &material_group,
        vertices: &standard_vertices,
        instances: &standard_instances,
        indices: &standard_indices,
    };
    let standard_mrt_resources = StandardVertexResources {
        material_group: &material_group,
        vertices: &standard_mrt_vertices,
        instances: &standard_instances,
        indices: &standard_indices,
    };
    let standard_mrt_pipeline = mesh_command_index_standard_mrt_pipeline(device, &standard_layout);
    let ordinal_mrt_pipeline = mesh_command_index_mrt_pipeline(device, &layout, &shader);
    let pooled_pipeline = mesh_command_index_blue_depth_pipeline(device, &layout, &shader);
    let pooled_depth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("pooled ICB PSO refresh depth attachment"),
        size: wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let pooled_depth_view = pooled_depth.create_view(&Default::default());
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
    // Dynamic offset 256 selects producer row 16 (logical/material ID 3), and
    // offset 768 isolates diagnostics. Args 112 plus counts 12 select one
    // non-empty command, so only its red triangle should reach this target.
    {
        let view = layout_shrink_target.create_view(&Default::default());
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
    layout_shrink_readback.copy_from(device, &mut encoder, &layout_shrink_target);
    mesh_command_index_direct_pass(&mut encoder, &ordinary_pipeline, groups, &targets[4]);
    let mixed_draws = [
        (
            5,
            OrdinaryMixedDraw::MeshDirect {
                pipeline: &ordinary_pipeline,
                groups,
            },
        ),
        (
            7,
            OrdinaryMixedDraw::Vertex {
                pipeline: &standard_pipeline,
                resources: standard_resources,
                kind: OrdinaryVertexDraw::Direct,
            },
        ),
        (
            10,
            OrdinaryMixedDraw::Vertex {
                pipeline: &standard_pipeline,
                resources: standard_resources,
                kind: OrdinaryVertexDraw::Indirect(&indirect_buffer),
            },
        ),
        (
            12,
            OrdinaryMixedDraw::MeshIndirect {
                pipeline: &ordinary_pipeline,
                groups,
                args: &indirect_buffer,
            },
        ),
        (
            14,
            OrdinaryMixedDraw::Vertex {
                pipeline: &standard_pipeline,
                resources: standard_resources,
                kind: OrdinaryVertexDraw::Indexed,
            },
        ),
        (
            16,
            OrdinaryMixedDraw::MeshDirect {
                pipeline: &task_plain_pipeline,
                groups,
            },
        ),
        (
            18,
            OrdinaryMixedDraw::Vertex {
                pipeline: &standard_pipeline,
                resources: standard_resources,
                kind: OrdinaryVertexDraw::IndexedIndirect(&indirect_buffer),
            },
        ),
    ];
    for (target_index, ordinary_draw) in mixed_draws {
        for (index, ordinal_first) in [false, true].into_iter().enumerate() {
            mesh_command_index_mixed_order(
                &mut encoder,
                ordinal_first,
                &mesh_only_pipeline,
                ordinary_draw,
                groups,
                &targets[target_index + index],
                &indirect_buffer,
                &count_buffer,
            );
        }
    }
    for (index, ordinal_first) in [false, true].into_iter().enumerate() {
        mesh_command_index_mixed_alternating_order(
            &mut encoder,
            ordinal_first,
            &task_pipeline,
            &ordinary_pipeline,
            &standard_pipeline,
            groups,
            standard_resources,
            &targets[20 + index],
            &indirect_buffer,
            &count_buffer,
        );
    }
    for (index, ordinal_first) in [false, true].into_iter().enumerate() {
        let attachments = &attachment_targets[index];
        let views = [
            attachments[0].create_view(&Default::default()),
            attachments[1].create_view(&Default::default()),
            attachments[2].create_view(&Default::default()),
        ];
        mesh_command_index_mixed_mrt_order(
            &mut encoder,
            ordinal_first,
            &ordinal_mrt_pipeline,
            &standard_mrt_pipeline,
            groups,
            standard_mrt_resources,
            &views[0],
            &views[1],
            &views[2],
            &indirect_buffer,
            &count_buffer,
        );
    }
    for (readback, target) in readbacks.iter().zip(&targets) {
        readback.copy_from(device, &mut encoder, target);
    }
    for (readbacks, attachments) in attachment_readbacks.iter().zip(&attachment_targets) {
        for (readback, texture) in readbacks.iter().zip(attachments) {
            readback.copy_from(device, &mut encoder, texture);
        }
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
    assert_mesh_command_index_ordinary_bundle_mixed_refused(
        device,
        &task_pipeline,
        &standard_pipeline,
        groups,
        standard_resources,
        &targets[0],
        &indirect_buffer,
        &count_buffer,
    );
    assert_mesh_command_index_ordinary_multi_mixed_refused(
        device,
        &task_pipeline,
        &standard_pipeline,
        groups,
        standard_resources,
        &targets[0],
        &indirect_buffer,
        &count_buffer,
    );
    assert_mesh_command_index_immediate_mixed_refused(
        device,
        &task_pipeline,
        &immediate_pipeline,
        groups,
        standard_resources,
        &targets[0],
        &indirect_buffer,
        &count_buffer,
    );
    assert_mesh_command_index_limit_refused(
        device,
        &task_pipeline,
        groups,
        &targets[0],
        &indirect_buffer,
        &count_buffer,
    );
    ctx.queue.submit([encoder.finish()]);

    ctx.async_poll(wgpu::PollType::wait_indefinitely())
        .await
        .unwrap();
    let retained_icb_bytes = device
        .get_internal_counters()
        .hal
        .indirect_command_buffer_memory
        .read();
    assert!(retained_icb_bytes > 0);

    let mut pooled_encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("pooled ICB PSO refresh second submission"),
    });
    {
        let view = targets[9].create_view(&Default::default());
        let mut pass = pooled_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("different PSO on reused ordinal ICB"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &pooled_depth_view,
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
        pass.set_pipeline(&pooled_pipeline);
        pass.set_bind_group(0, &frame_group, &[]);
        pass.set_bind_group(1, &material_group, &[]);
        pass.set_bind_group(2, &mesh_group, &[0, 0]);
        pass.multi_draw_mesh_tasks_indirect_count(&indirect_buffer, 112, &count_buffer, 12, 4);
    }
    readbacks[9].copy_from(device, &mut pooled_encoder, &targets[9]);
    ctx.queue.submit([pooled_encoder.finish()]);
    ctx.async_poll(wgpu::PollType::wait_indefinitely())
        .await
        .unwrap();
    assert_eq!(
        device
            .get_internal_counters()
            .hal
            .indirect_command_buffer_memory
            .read(),
        retained_icb_bytes,
        "equal-capacity ordinal submission reuses a completed ICB allocation"
    );

    let mut mixed_pooled_encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("pooled standalone ordinal mixed with ordinary vertex draw"),
    });
    mesh_command_index_mixed_order(
        &mut mixed_pooled_encoder,
        true,
        &mesh_only_pipeline,
        OrdinaryMixedDraw::Vertex {
            pipeline: &standard_pipeline,
            resources: standard_resources,
            kind: OrdinaryVertexDraw::Direct,
        },
        groups,
        &targets[22],
        &indirect_buffer,
        &count_buffer,
    );
    readbacks[22].copy_from(device, &mut mixed_pooled_encoder, &targets[22]);
    ctx.queue.submit([mixed_pooled_encoder.finish()]);

    // Drop every source handle while this pooled mixed submission is in
    // flight. The queued generation and render commands must retain their
    // pipeline, ordinal table, indirect/count buffers, bind groups and inputs.
    drop(frame_group);
    drop(material_group);
    drop(mesh_group);
    drop(mesh_group_wide);
    drop(replacement_mesh_group);
    drop(direct_resource_group);
    drop(frame_buffer);
    drop(material_textures);
    drop(material_views);
    drop(sampler);
    drop(direct_mask_sampler);
    drop(direct_mask_view);
    drop(direct_mask);
    drop(replacement_direct_group);
    drop(replacement_direct_mask_view);
    drop(replacement_direct_mask);
    drop(ordinal_winner_view);
    drop(ordinal_winner);
    drop(mismatched_winner_group);
    drop(mismatched_winner_view);
    drop(mismatched_winner);
    drop(shadow_layer_views);
    drop(shadow_array_view);
    drop(shadow_array);
    drop(field_texture_view);
    drop(field_texture);
    drop(suffix_buffer);
    drop(suffix_group);
    drop(suffix_transition_mesh_group);
    drop(suffix_transition_diagnostics);
    drop(suffix_layout);
    drop(wide_ordinal_pipeline);
    drop(wide_ordinal_layout);
    drop(resolve_target);
    drop(mismatched_winner_target);
    drop(sampler_replacement_target);
    drop(record_buffer);
    drop(replacement_record_buffer);
    drop(diagnostic_buffer);
    drop(indirect_buffer);
    drop(count_buffer);
    drop(args_shader);
    drop(args_group);
    drop(args_pipeline);
    drop(task_pipeline);
    drop(msaa_pipeline);
    drop(msaa_target);
    drop(task_plain_pipeline);
    drop(immediate_pipeline);
    drop(immediate_layout);
    drop(standard_indices);
    drop(standard_vertices);
    drop(standard_mrt_vertices);
    drop(standard_instances);
    drop(standard_layout);
    drop(standard_pipeline);
    drop(standard_mrt_pipeline);
    drop(ordinal_mrt_pipeline);
    drop(pooled_pipeline);
    drop(pooled_depth_view);
    drop(pooled_depth);
    drop(mesh_only_pipeline);
    drop(ordinary_pipeline);
    drop(ordinary_shrink_pipeline);
    drop(ordinary_shrink_layout);
    drop(unsupported_ordinal_group);
    drop(unsupported_ordinal_layout);
    drop(shader);
    drop(layout);
    drop(frame_layout);
    drop(material_layout);
    drop(mesh_layout);
    drop(direct_resource_layout);
    drop(targets);
    drop(layout_shrink_target);
    drop(attachment_targets);

    ctx.async_poll(wgpu::PollType::wait_indefinitely())
        .await
        .unwrap();
    assert_eq!(
        device
            .get_internal_counters()
            .hal
            .indirect_command_buffer_memory
            .read(),
        retained_icb_bytes,
        "equal-capacity mixed submission reuses the pooled ordinal ICB"
    );

    let mut images = Vec::with_capacity(readbacks.len());
    for readback in &readbacks {
        images.push(readback.retrieve(&ctx, wgpu::TextureAspect::All).await);
    }
    let layout_shrink_image = layout_shrink_readback
        .retrieve(&ctx, wgpu::TextureAspect::All)
        .await;
    let suffix_transition_image = suffix_transition_readback
        .retrieve(&ctx, wgpu::TextureAspect::All)
        .await;
    let resolve_image = resolve_readback
        .retrieve(&ctx, wgpu::TextureAspect::All)
        .await;
    let mismatched_winner_image = mismatched_winner_readback
        .retrieve(&ctx, wgpu::TextureAspect::All)
        .await;
    let sampler_replacement_image = sampler_replacement_readback
        .retrieve(&ctx, wgpu::TextureAspect::All)
        .await;
    let mut attachment_images = Vec::with_capacity(attachment_readbacks.len());
    for readbacks in &attachment_readbacks {
        attachment_images.push([
            readbacks[0].retrieve(&ctx, wgpu::TextureAspect::All).await,
            readbacks[1].retrieve(&ctx, wgpu::TextureAspect::All).await,
            readbacks[2].retrieve(&ctx, wgpu::TextureAspect::All).await,
        ]);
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

    let expected_red = [64, 0, 0, 255];
    let expected_red_unmasked = [255, 0, 0, 255];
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
    assert_eq!(
        mesh_command_index_pixel(images[5].all(), 26, 32),
        expected_green
    );
    assert_eq!(
        mesh_command_index_pixel(images[6].all(), 51, 32),
        expected_red
    );
    assert_eq!(
        mesh_command_index_pixel(images[6].all(), 26, 32),
        expected_green
    );
    for image in [&images[7], &images[8]] {
        assert_eq!(mesh_command_index_pixel(image.all(), 51, 32), expected_red);
        assert_eq!(
            mesh_command_index_pixel(image.all(), 20, 32),
            expected_green
        );
    }
    for image in [&images[10], &images[11]] {
        assert_eq!(mesh_command_index_pixel(image.all(), 51, 32), expected_red);
        assert_eq!(
            mesh_command_index_pixel(image.all(), 20, 32),
            expected_green
        );
    }
    for image in [&images[12], &images[13]] {
        assert_eq!(mesh_command_index_pixel(image.all(), 51, 32), expected_red);
        assert_eq!(
            mesh_command_index_pixel(image.all(), 26, 32),
            expected_green
        );
    }
    for image in [&images[14], &images[15]] {
        assert_eq!(mesh_command_index_pixel(image.all(), 51, 32), expected_red);
        assert_eq!(
            mesh_command_index_pixel(image.all(), 20, 32),
            expected_green
        );
    }
    for image in [&images[16], &images[17]] {
        assert_eq!(mesh_command_index_pixel(image.all(), 51, 32), expected_red);
        assert_eq!(
            mesh_command_index_pixel(image.all(), 26, 32),
            expected_green
        );
    }
    for image in [&images[18], &images[19]] {
        assert_eq!(mesh_command_index_pixel(image.all(), 51, 32), expected_red);
        assert_eq!(
            mesh_command_index_pixel(image.all(), 20, 32),
            expected_green
        );
    }
    for image in [&images[20], &images[21]] {
        assert_eq!(mesh_command_index_pixel(image.all(), 51, 32), expected_red);
        assert_eq!(
            mesh_command_index_pixel(image.all(), 20, 32),
            expected_green
        );
    }
    assert_eq!(
        mesh_command_index_pixel(images[9].all(), 51, 32),
        expected_blue
    );
    assert_eq!(
        mesh_command_index_pixel(images[22].all(), 51, 32),
        expected_red
    );
    assert_eq!(
        mesh_command_index_pixel(images[22].all(), 20, 32),
        expected_green
    );
    assert_eq!(
        mesh_command_index_pixel(layout_shrink_image.all(), 51, 32),
        expected_red,
        "wide dynamic binding selects logical/material ID 3 at x=51"
    );
    assert_eq!(
        mesh_command_index_pixel(suffix_transition_image.all(), 51, 32),
        expected_red,
        "prefix handle slots are remapped after a compatible suffix changes the layout"
    );
    assert_eq!(
        mesh_command_index_pixel(resolve_image.all(), 51, 32),
        expected_red,
        "counted mesh ICB resources remain active through multisample resolve"
    );
    assert_eq!(
        mesh_command_index_pixel(mismatched_winner_image.all(), 51, 32),
        expected_clear,
        "same canonical identity with mismatched physical work and triangle is rejected"
    );
    assert_eq!(
        mesh_command_index_pixel(sampler_replacement_image.all(), 51, 32),
        expected_red_unmasked,
        "replacement texture and nearest sampler contribute 1.0 instead of the original linear 0.25"
    );
    for (x, y) in [(38, 32), (20, 32), (26, 32), (51, 16)] {
        assert_eq!(
            mesh_command_index_pixel(layout_shrink_image.all(), x, y),
            expected_clear,
            "wide dynamic binding leaves unrelated sample ({x}, {y}) clear"
        );
    }
    for (index, attachments) in attachment_images.iter().enumerate() {
        let id_at = |x: usize, y: usize| {
            let offset = (y * 64 + x) * 4;
            u32::from_ne_bytes(attachments[1].all()[offset..offset + 4].try_into().unwrap())
        };
        let depth_at = |x: usize, y: usize| {
            let offset = (y * 64 + x) * 4;
            f32::from_ne_bytes(attachments[2].all()[offset..offset + 4].try_into().unwrap())
        };
        // The standard triangle covers the ordinal ID-3 triangle at x=51 at
        // the same depth. Less keeps the first writer, exposing draw order.
        if index == 0 {
            assert_eq!(
                mesh_command_index_pixel(attachments[0].all(), 51, 32),
                expected_green
            );
            assert_eq!(id_at(51, 32), 777);
        } else {
            assert_eq!(
                mesh_command_index_pixel(attachments[0].all(), 51, 32),
                expected_red_unmasked
            );
            assert_eq!(id_at(51, 32), 3);
        }
        assert_eq!(depth_at(51, 32), 0.75);
        // ID 2 is nearer than the ordinary surface and wins in either order.
        assert_eq!(
            mesh_command_index_pixel(attachments[0].all(), 38, 32),
            expected_blue,
            "frontmost logical ID/depth at x=38 is {}/{}",
            id_at(38, 32),
            depth_at(38, 32)
        );
        assert_eq!(id_at(38, 32), 2);
        assert_eq!(depth_at(38, 32), 0.0);
        // x=20 is outside every ordinal triangle and retains the ordinary draw.
        assert_eq!(
            mesh_command_index_pixel(attachments[0].all(), 20, 32),
            expected_green
        );
        assert_eq!(id_at(20, 32), 777);
        assert_eq!(depth_at(20, 32), 0.75);
    }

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
                    | wgpu::Features::IMMEDIATES
                    | wgpu::Features::TEXTURE_BINDING_ARRAY
                    | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
            )
            .limits(wgpu::Limits {
                max_binding_array_elements_per_shader_stage: 97,
                max_binding_array_sampler_elements_per_shader_stage: 1,
                max_immediate_size: 4,
                ..wgpu::Limits::default().using_recommended_minimum_mesh_shader_values()
            })
            .disable_mtl_shader_validation()
            .skip(wgpu_test::FailureCase::backend(!wgpu::Backends::METAL)),
    )
    .run_async(mesh_command_index_replay);
