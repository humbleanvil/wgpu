// Non-inheriting mesh ICB generation for pipelines that read the experimental
// first-active-stage mesh command ordinal. Descriptor buffers are replayed per
// command, and the hidden index slot points at this call's GPU-written ordinal
// table. Stage values are task/object=0, mesh=1, fragment=2.

#include <metal_stdlib>
#include <metal_command_buffer>
using namespace metal;

struct WgpuIcbArguments {
    command_buffer icb [[id(0)]];
    render_pipeline_state pipeline_state [[id(1)]];
};

struct WgpuDispatchIndirectArgs {
    uint x;
    uint y;
    uint z;
};

struct WgpuMeshThreadgroupSizes {
    uint object_x;
    uint object_y;
    uint object_z;
    uint mesh_x;
    uint mesh_y;
    uint mesh_z;
};

struct WgpuCommandLocalBinding {
    const device float4* resource;
    uint stage;
    uint slot;
};

struct WgpuMeshIndexLocation {
    uint stage;
    uint slot;
};

kernel void wgpu_generate_mesh_mdi_icb_indexed(
    device WgpuIcbArguments& icb_args [[buffer(0)]],
    const device WgpuDispatchIndirectArgs* draw_args [[buffer(1)]],
    constant WgpuMeshThreadgroupSizes& sizes [[buffer(2)]],
    constant uint& draw_count [[buffer(8)]],
    const device WgpuCommandLocalBinding* bindings [[buffer(4)]],
    constant uint& binding_count [[buffer(5)]],
    constant WgpuMeshIndexLocation& index_location [[buffer(6)]],
    device uint* command_indices [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= draw_count) {
        return;
    }

    // The slot ordinal belongs to the command position, even when its
    // dispatch is empty and the corresponding ICB command is reset.
    command_indices[tid] = tid;
    const WgpuDispatchIndirectArgs args = draw_args[tid];
    render_command cmd(icb_args.icb, tid);
    if (args.x == 0 || args.y == 0 || args.z == 0) {
        cmd.reset();
        return;
    }

    cmd.set_render_pipeline_state(icb_args.pipeline_state);
    for (uint i = 0; i < binding_count; ++i) {
        const WgpuCommandLocalBinding binding = bindings[i];
        switch (binding.stage) {
            case 0: cmd.set_object_buffer(binding.resource, binding.slot); break;
            case 1: cmd.set_mesh_buffer(binding.resource, binding.slot); break;
            case 2: cmd.set_fragment_buffer(binding.resource, binding.slot); break;
            default: break;
        }
    }

    const device uint* command_index = command_indices + tid;
    switch (index_location.stage) {
        case 0: cmd.set_object_buffer(command_index, index_location.slot); break;
        case 1: cmd.set_mesh_buffer(command_index, index_location.slot); break;
        default: break;
    }
    cmd.draw_mesh_threadgroups(
        uint3(args.x, args.y, args.z),
        uint3(sizes.object_x, sizes.object_y, sizes.object_z),
        uint3(sizes.mesh_x, sizes.mesh_y, sizes.mesh_z));
}
