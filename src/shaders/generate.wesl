import super::corn::{CornData, get_random};

struct Generation {
    // even columns, odd columns, count, seed
    dimensions: vec4<u32>,
    spacing_jitter: vec4<f32>,
    scale_range: vec4<f32>,
    origin: vec4<f32>,
}
@group(0) @binding(0) var<uniform> config: Generation;
@group(0) @binding(1) var<storage, read_write> instances: array<CornData>;

@compute @workgroup_size(128)
fn generate(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let id = (group.x + group.y * groups.x) * 128u + lane;
    if id >= config.dimensions.z { return; }
    let pair_width = config.dimensions.x + config.dimensions.y;
    let pair = id / pair_width;
    let within = id % pair_width;
    let odd = within >= config.dimensions.x;
    let row = pair * 2u + u32(odd);
    let col = select(within, within - config.dimensions.x, odd);
    let seed = id ^ config.dimensions.w;
    var x = f32(col); var z = f32(row);
    @if(HEXAGONAL) {
        x += f32(u32(odd)) * 0.5; z *= 0.8660254;
    }
    let spacing = config.spacing_jitter.xy;
    let jitter = config.spacing_jitter.z;
    let angle = get_random(seed + 3u) * 6.283185307179586;
    instances[id] = CornData(
        config.origin.xyz + vec3<f32>(
            x * spacing.x + (get_random(seed) - 0.5) * jitter * spacing.x, 
            0.0,
            z * spacing.y + (get_random(seed + 1u) - 0.5) * jitter * spacing.y
        ),
        config.scale_range.x + get_random(seed + 2u) * (config.scale_range.y - config.scale_range.x),
        vec2<f32>(sin(angle), cos(angle)), 
        id, 
        1u
    );
}
