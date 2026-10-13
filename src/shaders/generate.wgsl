struct Instance { offset: vec3<f32>, scale: f32, rotation: vec2<f32>, uuid: u32, enabled: u32 }
struct Generation { dimensions: vec4<u32>, spacing_jitter: vec4<f32>, scale_range: vec4<f32> }
@group(0) @binding(0) var<uniform> config: Generation;
@group(0) @binding(1) var<storage, read_write> instances: array<Instance>;
fn hash(value: u32) -> u32 {
    var x = value; x ^= x >> 16u; x *= 0x7feb352du;
    x ^= x >> 15u; x *= 0x846ca68bu; return x ^ (x >> 16u);
}
fn random(value: u32) -> f32 { return f32(hash(value) & 0x00ffffffu) / 16777216.0; }
@compute @workgroup_size(128)
fn generate(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let id = invocation.x;
    if id >= config.dimensions.z { return; }
    let row = id / config.dimensions.x; let col = id % config.dimensions.x;
    let seed = id ^ config.dimensions.w;
    var x = f32(col); var z = f32(row);
#ifdef HEXAGONAL
    x += f32(row & 1u) * 0.5; z *= 0.8660254;
#endif
    let spacing = config.spacing_jitter.xy;
    let jitter = config.spacing_jitter.z;
    let angle = random(seed + 3u) * 6.283185307179586;
    instances[id] = Instance(vec3<f32>(x * spacing.x + (random(seed) - 0.5) * jitter * spacing.x, 0.0, z * spacing.y + (random(seed + 1u) - 0.5) * jitter * spacing.y), mix(config.scale_range.x, config.scale_range.y, random(seed + 2u)), vec2<f32>(sin(angle), cos(angle)), id, 1u);
}
