// Mirrors data::CornData (32 bytes).
struct CornData { offset: vec3<f32>, scale: f32, rotation: vec2<f32>, uuid: u32, enabled: u32 }
struct Generation {
    // even columns, odd columns, count, seed
    dimensions: vec4<u32>,
    spacing_jitter: vec4<f32>,
    scale_range: vec4<f32>,
    origin: vec4<f32>,
}
@group(0) @binding(0) var<uniform> config: Generation;
@group(0) @binding(1) var<storage, read_write> instances: array<CornData>;
fn hash(value: u32) -> u32 {
    var x = value; x ^= x >> 16u; x *= 0x7feb352du;
    x ^= x >> 15u; x *= 0x846ca68bu; return x ^ (x >> 16u);
}
fn random(value: u32) -> f32 { return f32(hash(value) & 0x00ffffffu) / 16777216.0; }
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
    let angle = random(seed + 3u) * 6.283185307179586;
    instances[id] = CornData(
        config.origin.xyz + vec3<f32>(
            x * spacing.x + (random(seed) - 0.5) * jitter * spacing.x, 
            0.0,
            z * spacing.y + (random(seed + 1u) - 0.5) * jitter * spacing.y
        ),
        config.scale_range.x + random(seed + 2u) * (config.scale_range.y - config.scale_range.x),
        vec2<f32>(sin(angle), cos(angle)), 
        id, 
        1u
    );
}
