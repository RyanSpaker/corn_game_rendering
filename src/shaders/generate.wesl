import super::corn::{CornData, get_random, TAU};

struct Generation {
    origin: vec3<f32>,
    jitter: f32,
    // x,z distance between stalks. For hexagonal, x is distance/2, z is sqrt(3)/2 distance
    step: vec2<f32>,
    // minimum, range width
    scale_range: vec2<f32>,
    count: u32,
    width: u32,
    seed: u32,
    _padding: u32,
    image_origin: vec2<f32>,
    image_scale: vec2<f32>
}
@group(0) @binding(0) var<uniform> config: Generation;
@group(0) @binding(1) var<storage, read_write> instances: array<CornData>;

@if(IMAGE_CARVE) {
    @group(0) @binding(2) var image: texture_2d<f32>;
    @group(0) @binding(3) var image_sampler: sampler;
}


@compute @workgroup_size(128)
fn generate(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    var id: u32 = (group.x + group.y * groups.x) * 128u + lane;
    if id >= config.count {return;}
    @if(HEXAGONAL) {
        let row = id*2u/config.width;
        // every other original column adds 1, if the width is even
        let col = id*2u%config.width + (row%2u)*((config.width+1u)%2u);
        let jitter_scale = vec2<f32>(config.step.x*config.jitter);
    }@else{
        let row = id/config.width;
        let col = id%config.width;
        let jitter_scale = config.step*config.jitter;
    }
    let pos = vec2<f32>(f32(col), f32(row))*config.step;
    let seed = id^config.seed;
    let jitter = jitter_scale*(vec2<f32>(get_random(seed), get_random(seed+1u))*2.0 - 1.0);
    let angle = get_random(seed+2u)*TAU;
    let scale = config.scale_range.x + get_random(seed+3u)*config.scale_range.y;
    let uuid = id;
    @if(IMAGE_CARVE) {
        let uv = config.image_origin + pos*config.image_scale;
        let color = textureSampleLevel(image, image_sampler, uv, 0.0).r;
        let rendered = u32(color>0.5);
    }@else{
        let rendered = 1u;
    }
    instances[id] = CornData(
        config.origin + vec3<f32>(
            pos.x+jitter.x,
            0.0,
            pos.y+jitter.y
        ),
        scale,
        vec2<f32>(sin(angle), cos(angle)),
        uuid,
        rendered
    );
}
