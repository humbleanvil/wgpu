enable wgpu_mesh_shader;
enable wgpu_binding_array;
enable draw_index;

struct Frame {
    multiplier: vec4f,
}

struct MeshRecord {
    logical_id: u32,
    material_id: u32,
    _padding: vec2u,
}

struct TaskPayload {
    logical_id: u32,
    material_id: u32,
}

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) @interpolate(flat) material_id: u32,
    @location(1) @interpolate(flat) logical_id: u32,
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

@group(0) @binding(0) var<uniform> frame: Frame;

@group(1) @binding(0)
var materials: binding_array<texture_2d<f32>>;
@group(1) @binding(1)
var material_samplers: binding_array<sampler>;
@group(1) @binding(2) var direct_mask: texture_2d<f32>;
@group(1) @binding(3) var direct_mask_sampler: sampler;
@group(1) @binding(4) var ordinal_winner: texture_2d<u32>;
@group(1) @binding(5) var shadow_array: texture_depth_2d_array;
@group(1) @binding(6) var field_texture: texture_3d<f32>;

@group(2) @binding(0) var<storage, read> mesh_records: array<MeshRecord>;
@group(2) @binding(6) var<storage, read_write> diagnostics: array<u32>;

var<task_payload> payload: TaskPayload;
var<workgroup> mesh_output: MeshOutput;

fn write_mesh(logical_id: u32, material_id: u32) {
    let center_x = f32(logical_id) * 0.4 - 0.6;
    mesh_output.vertex_count = 3;
    mesh_output.primitive_count = 1;
    let depth = select(0.0, 0.75, logical_id == 3u);
    mesh_output.vertices[0].position = vec4f(center_x - 0.15, -0.15, depth, 1.0);
    mesh_output.vertices[1].position = vec4f(center_x + 0.15, -0.15, depth, 1.0);
    mesh_output.vertices[2].position = vec4f(center_x, 0.15, depth, 1.0);
    mesh_output.vertices[0].material_id = material_id;
    mesh_output.vertices[1].material_id = material_id;
    mesh_output.vertices[2].material_id = material_id;
    mesh_output.vertices[0].logical_id = logical_id;
    mesh_output.vertices[1].logical_id = logical_id;
    mesh_output.vertices[2].logical_id = logical_id;
    mesh_output.primitives[0].indices = vec3u(0, 1, 2);
}

@task
@payload(payload)
@workgroup_size(1)
fn task_indexed(@builtin(draw_index) command_index: u32) -> @builtin(mesh_task_size) vec3u {
    let record_count = arrayLength(&mesh_records);
    let record = mesh_records[command_index];
    diagnostics[command_index] = record_count;
    diagnostics[4u + command_index] = record.logical_id;
    payload.logical_id = record.logical_id;
    payload.material_id = record.material_id;
    return vec3u(1, 1, 1);
}

@task
@payload(payload)
@workgroup_size(1)
fn task_plain() -> @builtin(mesh_task_size) vec3u {
    let record = mesh_records[3u];
    payload.logical_id = record.logical_id;
    payload.material_id = record.material_id;
    return vec3u(1, 1, 1);
}

@mesh(mesh_output)
@payload(payload)
@workgroup_size(1)
fn mesh_with_task() {
    write_mesh(payload.logical_id, payload.material_id);
}

@mesh(mesh_output)
@workgroup_size(1)
fn mesh_indexed(@builtin(draw_index) command_index: u32) {
    let record_count = arrayLength(&mesh_records);
    let record = mesh_records[command_index];
    diagnostics[command_index] = record_count;
    write_mesh(record.logical_id, record.material_id);
}

@mesh(mesh_output)
@workgroup_size(1)
fn mesh_plain() {
    let record = mesh_records[3];
    write_mesh(record.logical_id, record.material_id);
}

@fragment
fn fragment_main(vertex: VertexOutput) -> @location(0) vec4f {
    let sampled = textureSample(
        materials[vertex.material_id],
        material_samplers[0],
        vec2f(0.5, 0.5));
    let mask = textureSample(direct_mask, direct_mask_sampler, vec2f(0.625, 0.5));
    let winner = textureLoad(ordinal_winner, vec2i(0, 0), 0);
    let near_shadow = textureLoad(shadow_array, vec2i(0, 0), 0, 0);
    let far_shadow = textureLoad(shadow_array, vec2i(0, 0), 1, 0);
    let field = textureLoad(field_texture, vec3i(0, 0, 0), 0).x;
    let exact_winner = winner.x == 1u
        && winner.y == 2u
        && winner.z == 3u
        && (winner.w & 0x7fffffffu) == 1u
        && (winner.w >> 31u) == 1u
        && near_shadow == 0.75
        && far_shadow == 0.5
        && field > 0.5;
    let direct_mask_factor = select(1.0, mask.r, vertex.logical_id == 3u);
    return sampled
        * frame.multiplier
        * vec4f(direct_mask_factor, direct_mask_factor, direct_mask_factor, 1.0)
        * select(vec4f(0.0), vec4f(1.0), exact_winner);
}

@fragment
fn fragment_blue(_vertex: VertexOutput) -> @location(0) vec4f {
    return vec4f(0.0, 0.0, 1.0, 1.0);
}

struct FragmentIdOutput {
    @location(0) color: vec4f,
    @location(1) logical_id: u32,
}

@fragment
fn fragment_id(vertex: VertexOutput) -> FragmentIdOutput {
    let sampled = textureSample(
        materials[vertex.material_id],
        material_samplers[0],
        vec2f(0.5, 0.5));
    var output: FragmentIdOutput;
    output.color = sampled * frame.multiplier;
    output.logical_id = vertex.logical_id;
    return output;
}
