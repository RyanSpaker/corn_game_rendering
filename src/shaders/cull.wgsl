struct Instance { offset: vec3<f32>, scale: f32, rotation: vec2<f32>, uuid: u32, enabled: u32 }
struct Cull {
    world_from_field: mat4x4<f32>,
    planes: array<vec4<f32>, 6>,
    camera_radius: vec4<f32>,
    // count, lod_count, workgroup count, frustum enabled
    dimensions: vec4<u32>,
    // index allocation offset, vertex allocation offset, padding
    mesh_offsets: vec4<u32>,
    distance: vec4<f32>,
}
struct Indirect { index_count: u32, instance_count: u32, first_index: u32, base_vertex: i32, first_instance: u32 }
@group(0) @binding(0) var<uniform> config: Cull;
@group(0) @binding(1) var<storage, read> instances: array<Instance>;
@group(0) @binding(2) var<storage, read_write> votes: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> counts: array<u32>;
@group(0) @binding(4) var<storage, read_write> offsets: array<u32>;
@group(0) @binding(5) var<storage, read_write> totals: array<u32>;
@group(0) @binding(6) var<storage, read_write> indirect: array<Indirect>;
@group(0) @binding(7) var<storage, read_write> compacted: array<Instance>;
@group(0) @binding(8) var<storage, read> cutoffs: array<f32>;
var<workgroup> scan: array<u32, 128>;

@compute @workgroup_size(128)
fn vote(@builtin(global_invocation_id) invocation: vec3<u32>, @builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {
    let id = invocation.x;
    var chosen = config.dimensions.y;
    if id < config.dimensions.x {
        let stalk = instances[id];
        let center = (config.world_from_field * vec4<f32>(stalk.offset, 1.0)).xyz;
        let radius = config.camera_radius.w * stalk.scale;
        let distance = length(center - config.camera_radius.xyz);
        var visible = stalk.enabled != 0u;
        if config.distance.x > 0.0 && distance > config.distance.x + radius { visible = false; }
        if config.dimensions.w != 0u {
            for (var p = 0u; p < 6u; p++) {
                let plane = config.planes[p];
                if dot(plane, vec4<f32>(center, 1.0)) < -radius * length(plane.xyz) { visible = false; }
            }
        }
        if visible {
            chosen = 0u;
            while chosen + 1u < config.dimensions.y && distance >= cutoffs[chosen] { chosen++; }
        }
    }
    var prefix = 0u;
    for (var lod = 0u; lod < config.dimensions.y; lod++) {
        let value = select(0u, 1u, chosen == lod);
        scan[lane] = value;
        workgroupBarrier();
        for (var step = 1u; step < 128u; step *= 2u) {
            var add = 0u;
            if lane >= step { add = scan[lane - step]; }
            workgroupBarrier();
            scan[lane] += add;
            workgroupBarrier();
        }
        if chosen == lod { prefix = scan[lane] - value; }
        if lane == 127u { counts[lod * config.dimensions.z + group.x] = scan[lane]; }
        workgroupBarrier();
    }
    if id < config.dimensions.x { votes[id] = vec2<u32>(chosen, prefix); }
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

@compute @workgroup_size(128)
fn compact(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let id = invocation.x;
    if id >= config.dimensions.x { return; }
    let vote = votes[id];
    if vote.x >= config.dimensions.y { return; }
    let destination = indirect[vote.x].first_instance + offsets[vote.x * config.dimensions.z + id / 128u] + vote.y;
    var stalk = instances[id]; stalk.enabled = vote.x;
    compacted[destination] = stalk;
}
