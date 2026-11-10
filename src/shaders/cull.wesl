struct CornData { offset: vec3<f32>, scale: f32, rotation: vec2<f32>, uuid: u32, enabled: u32 }
struct Cull {
    world_from_field: mat4x4<f32>,
    planes: array<vec4<f32>, 6>,
    camera_radius: vec4<f32>,
    // count, LOD count, chunk count, frustum enabled
    dimensions: vec4<u32>,
    mesh_offsets: vec4<u32>,
}
struct Indirect { index_count: u32, instance_count: u32, first_index: u32, base_vertex: i32, first_instance: u32 }
@group(0) @binding(0) var<uniform> config: Cull;
@group(0) @binding(1) var<storage, read> instances: array<CornData>;
// The three prefix arrays: per-instance, per-256 instances, per-256 chunks.
@group(0) @binding(2) var<storage, read_write> votes: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> prefixes: array<u32>;
@group(0) @binding(4) var<storage, read_write> parents: array<u32>;
@group(0) @binding(5) var<storage, read_write> totals: array<u32>;
@group(0) @binding(6) var<storage, read_write> indirect: array<Indirect>;
@group(0) @binding(7) var<storage, read_write> compacted: array<CornData>;
// Transition cutoffs followed by max_distance; this matches PreparedCornMaterial.
@group(0) @binding(8) var<storage, read> cutoffs: array<f32>;
var<workgroup> scratch: array<u32, 256>;
// Blelloch exclusive scan: 256 elements, 128 threads, O(n) work.
fn exclusive_scan(lane: u32) -> u32 {
    workgroupBarrier();
    for (var stride = 1u; stride < 256u; stride *= 2u) {
        let index = (lane + 1u) * stride * 2u - 1u;
        if index < 256u { scratch[index] += scratch[index - stride]; }
        workgroupBarrier();
    }
    let total = scratch[255u];
    workgroupBarrier();
    if lane == 0u { scratch[255u] = 0u; }
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride /= 2u) {
        let index = (lane + 1u) * stride * 2u - 1u;
        if index < 256u {
            let left = scratch[index - stride];
            scratch[index - stride] = scratch[index];
            scratch[index] += left;
        }
        workgroupBarrier();
    }
    return total;
}
fn choose_lod(id: u32) -> u32 {
    if id >= config.dimensions.x { return config.dimensions.y; }
    let stalk = instances[id];
    if stalk.enabled == 0u { return config.dimensions.y; }
    let center = (config.world_from_field * vec4<f32>(stalk.offset, 1.0)).xyz;
    let radius = config.camera_radius.w * abs(stalk.scale);
    if !all(abs(center) <= vec3<f32>(3.402823e38)) || !(radius <= 3.402823e38) { return config.dimensions.y; }
    let distance = length(center - config.camera_radius.xyz);
    let max_distance = cutoffs[arrayLength(&cutoffs) - 1u];
    if distance > max_distance + radius { return config.dimensions.y; }
    if config.dimensions.w != 0u {
        for (var p = 0u; p < 6u; p++) {
            let plane = config.planes[p];
            if dot(plane, vec4<f32>(center, 1.0)) < -radius * length(plane.xyz) { return config.dimensions.y; }
        }
    }
    var lod = 0u;
    while lod + 1u < config.dimensions.y {
        // Missing cutoffs extend to max_distance, just like the CPU resolver.
        var cutoff = max_distance;
        if lod + 1u < arrayLength(&cutoffs) { cutoff = cutoffs[lod]; }
        if distance < cutoff { break; }
        lod++;
    }
    return lod;
}
@compute @workgroup_size(128)
fn vote(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let chunk = group.x + group.y * groups.x;
    // This branch is uniform within a workgroup, including padded dispatches.
    if chunk >= config.dimensions.z { return; }
    let first = chunk * 256u + lane;
    let second = first + 128u;
    let chosen_a = choose_lod(first); let chosen_b = choose_lod(second);
    var prefix_a = 0u; var prefix_b = 0u;
    for (var lod = 0u; lod < config.dimensions.y; lod++) {
        scratch[lane] = u32(chosen_a == lod);
        scratch[lane + 128u] = u32(chosen_b == lod);
        let total = exclusive_scan(lane);
        if chosen_a == lod { prefix_a = scratch[lane]; }
        if chosen_b == lod { prefix_b = scratch[lane + 128u]; }
        if lane == 0u { prefixes[lod * config.dimensions.z + chunk] = total; }
        workgroupBarrier();
    }
    if first < config.dimensions.x { votes[first] = vec2<u32>(chosen_a, prefix_a); }
    if second < config.dimensions.x { votes[second] = vec2<u32>(chosen_b, prefix_b); }
}
@compute @workgroup_size(1)
fn finalize() {
    var start = 0u;
    for (var lod = 0u; lod < config.dimensions.y; lod++) {
        indirect[lod].instance_count = totals[lod];
        indirect[lod].first_instance = start;
        indirect[lod].first_index += config.mesh_offsets.x;
        indirect[lod].base_vertex = i32(config.mesh_offsets.y);
        start += totals[lod];
    }
}
fn scatter(id: u32) {
    if id >= config.dimensions.x { return; }
    let vote = votes[id];
    if vote.x >= config.dimensions.y { return; }
    let chunk = id / 256u;
    let parent_count = (config.dimensions.z + 255u) / 256u;
    let destination = indirect[vote.x].first_instance + vote.y
        + prefixes[vote.x * config.dimensions.z + chunk]
        + parents[vote.x * parent_count + chunk / 256u];
    var stalk = instances[id]; stalk.enabled = vote.x;
    compacted[destination] = stalk;
}
@compute @workgroup_size(128)
fn compact(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let first = (group.x + group.y * groups.x) * 256u + lane;
    scatter(first); scatter(first + 128u);
}
