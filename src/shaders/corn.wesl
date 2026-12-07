struct CornData { 
    offset: vec3<f32>, 
    scale: f32, 
    rotation: vec2<f32>, 
    uuid: u32, 
    enabled: u32 
}

struct Indirect { 
    index_count: u32, 
    instance_count: u32, 
    first_index: u32, 
    base_vertex: i32, 
    first_instance: u32 
}

const TAU: f32 = 6.283185307179586;

fn hash(value: u32) -> u32 {
    var x = value; x ^= x >> 16u; x *= 0x7feb352du;
    x ^= x >> 15u; x *= 0x846ca68bu; return x ^ (x >> 16u);
}

fn get_random(value: u32) -> f32 { 
    return f32(hash(value) & 0x00ffffffu) / 16777216.0; 
}
