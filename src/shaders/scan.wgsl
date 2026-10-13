struct Scan { dimensions: vec4<u32> } // input count, output group count, lods
@group(0) @binding(0) var<uniform> config: Scan;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
@group(0) @binding(3) var<storage, read_write> sums: array<u32>;
var<workgroup> scratch: array<u32, 128>;
@compute @workgroup_size(128)
fn scan(@builtin(global_invocation_id) invocation: vec3<u32>, @builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {
    let id = invocation.x; let lod = group.y;
    var value = 0u;
    if id < config.dimensions.x { value = input[lod * config.dimensions.x + id]; }
    scratch[lane] = value;
    workgroupBarrier();
    for (var step = 1u; step < 128u; step *= 2u) {
        var add = 0u;
        if lane >= step { add = scratch[lane - step]; }
        workgroupBarrier(); scratch[lane] += add; workgroupBarrier();
    }
    if id < config.dimensions.x { output[lod * config.dimensions.x + id] = scratch[lane] - value; }
    if lane == 127u { sums[lod * config.dimensions.y + group.x] = scratch[lane]; }
}
// Traverse down the hierarchy after scanning the root, making each child
// prefix global. `input` is the parent's globally scanned output.
@compute @workgroup_size(128)
fn add_offsets(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let id = invocation.x; let lod = invocation.y;
    if id < config.dimensions.x {
        output[lod * config.dimensions.x + id] += input[lod * config.dimensions.y + id / 128u];
    }
}
