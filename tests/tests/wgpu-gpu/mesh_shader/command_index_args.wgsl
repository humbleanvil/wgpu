@group(0) @binding(0) var<storage, read_write> args: array<u32>;
@group(0) @binding(1) var<storage, read_write> counts: array<u32>;
@group(0) @binding(2) var<storage, read_write> records: array<u32>;
@group(0) @binding(3) var<storage, read_write> replacement_records: array<u32>;

fn set_args(byte_offset: u32, x: u32, y: u32, z: u32) {
    let word = byte_offset / 4u;
    args[word] = x;
    args[word + 1u] = y;
    args[word + 2u] = z;
}

fn set_draw_args(byte_offset: u32, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32) {
    let word = byte_offset / 4u;
    args[word] = vertex_count;
    args[word + 1u] = instance_count;
    args[word + 2u] = first_vertex;
    args[word + 3u] = first_instance;
}

fn set_indexed_draw_args(byte_offset: u32, index_count: u32, instance_count: u32, first_index: u32, base_vertex: i32, first_instance: u32) {
    let word = byte_offset / 4u;
    args[word] = index_count;
    args[word + 1u] = instance_count;
    args[word + 2u] = first_index;
    args[word + 3u] = bitcast<u32>(base_vertex);
    args[word + 4u] = first_instance;
}

@compute @workgroup_size(1)
fn generate_args() {
    let main_ids = array<u32, 4>(3u, 0u, 2u, 1u);
    let replacement_ids = array<u32, 4>(2u, 3u, 0u, 1u);
    for (var i = 0u; i < 20u; i += 1u) {
        records[i * 4u] = 0u;
        records[i * 4u + 1u] = 0u;
        records[i * 4u + 2u] = 0u;
        records[i * 4u + 3u] = 0u;
        replacement_records[i * 4u] = 0u;
        replacement_records[i * 4u + 1u] = 0u;
        replacement_records[i * 4u + 2u] = 0u;
        replacement_records[i * 4u + 3u] = 0u;
    }
    for (var i = 0u; i < 4u; i += 1u) {
        records[i * 4u] = main_ids[i];
        records[i * 4u + 1u] = main_ids[i];
        replacement_records[(i + 16u) * 4u] = replacement_ids[i];
        replacement_records[(i + 16u) * 4u + 1u] = replacement_ids[i];
    }
    records[64u] = 3u;
    records[65u] = 3u;
    // Command offsets are deliberately not aligned to the 12-byte record stride.
    // Each call's arguments are laid out from its exact byte origin.
    set_args(16u, 1u, 1u, 1u);
    set_args(28u, 0u, 1u, 1u);
    set_args(40u, 1u, 1u, 1u);
    set_args(52u, 1u, 1u, 1u);

    set_args(64u, 1u, 1u, 1u);
    set_args(76u, 0u, 1u, 1u);
    set_args(88u, 1u, 1u, 1u);
    set_args(100u, 1u, 1u, 1u);

    set_args(112u, 1u, 1u, 1u);
    set_args(124u, 1u, 1u, 1u);
    set_args(136u, 1u, 1u, 1u);
    set_args(148u, 1u, 1u, 1u);
    set_draw_args(0u, 3u, 1u, 0u, 0u);
    set_indexed_draw_args(160u, 3u, 1u, 0u, 0, 0u);
    counts[0] = 3u;
    counts[1] = 4u;
    counts[2] = 0u;
    counts[3] = 1u;
}
