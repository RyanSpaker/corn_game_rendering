struct Scan { dimensions: vec4<u32> } // value count, chunk count, LOD count
@group(0) @binding(0) var<uniform> config: Scan;
@group(0) @binding(1) var<storage, read_write> values: array<u32>;
@group(0) @binding(2) var<storage, read_write> totals: array<u32>;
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
@compute @workgroup_size(128)
fn scan(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {
    let first = group.x * 256u + lane;
    let second = first + 128u;
    let base = group.y * config.dimensions.x;
    scratch[lane] = 0u; scratch[lane + 128u] = 0u;
    if first < config.dimensions.x { scratch[lane] = values[base + first]; }
    if second < config.dimensions.x { scratch[lane + 128u] = values[base + second]; }
    let total = exclusive_scan(lane);
    if first < config.dimensions.x { values[base + first] = scratch[lane]; }
    if second < config.dimensions.x { values[base + second] = scratch[lane + 128u]; }
    if lane == 0u { totals[group.y * config.dimensions.y + group.x] = total; }
}
