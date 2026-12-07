enable wgpu_mesh_shader;
enable draw_index;

struct Payload {
    logical_id: u32,
}

struct VertexOutput {
    @builtin(position) position: vec4f,
}

struct PrimitiveOutput {
    @builtin(triangle_indices) indices: vec3u,
}

struct MeshOutput {
    @builtin(vertices) vertices: array<VertexOutput, 3>,
    @builtin(primitives) primitives: array<PrimitiveOutput, 1>,
    @builtin(vertex_count) vertex_count: u32,
    @builtin(primitive_count) primitive_count: u32,
}

@group(0) @binding(0) var direct_mask: texture_2d<f32>;
@group(0) @binding(1) var direct_mask_sampler: sampler;
@group(1) @binding(0) var<storage, read> records: array<u32>;

var<task_payload> payload: Payload;
var<workgroup> mesh_output: MeshOutput;

@task
@payload(payload)
@workgroup_size(1)
fn task_indexed(@builtin(draw_index) command_index: u32) -> @builtin(mesh_task_size) vec3u {
    payload.logical_id = records[command_index * 4u];
    return vec3u(1u, 1u, 1u);
}

@mesh(mesh_output)
@payload(payload)
@workgroup_size(1)
fn mesh_with_task() {
    let center_x = f32(payload.logical_id) * 0.4 - 0.6;
    mesh_output.vertex_count = 3u;
    mesh_output.primitive_count = 1u;
    mesh_output.vertices[0].position = vec4f(center_x - 0.15, -0.15, 0.0, 1.0);
    mesh_output.vertices[1].position = vec4f(center_x + 0.15, -0.15, 0.0, 1.0);
    mesh_output.vertices[2].position = vec4f(center_x, 0.15, 0.0, 1.0);
    mesh_output.primitives[0].indices = vec3u(0u, 1u, 2u);
}

@fragment
fn fragment_main() -> @location(0) vec4f {
    let mask = textureSample(direct_mask, direct_mask_sampler, vec2f(0.625, 0.5));
    return vec4f(mask.r, 0.0, 0.0, 1.0);
}
