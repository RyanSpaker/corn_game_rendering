struct Draw { clip_from_field: mat4x4<f32>, color: vec4<f32>, flags: vec4<u32> }
@group(0) @binding(0) var<uniform> config: Draw;
struct Vertex {
    @location(0) position: vec3<f32>,
    @location(1) offset_scale: vec4<f32>,
    @location(2) rotation: vec2<f32>,
    @location(3) lod: u32,
}
struct Output { 
    @builtin(position) position: vec4<f32>, 
#ifdef DEBUG 
    @location(0) @interpolate(flat) lod: u32 
#endif
}
@vertex
fn vertex(vertex: Vertex) -> Output {
    let p = vertex.position * vertex.offset_scale.w;
    let rotation = vertex.rotation;
    let local = vec3<f32>(p.x * rotation.y + p.z * rotation.x, p.y, -p.x * rotation.x + p.z * rotation.y) + vertex.offset_scale.xyz;
    return Output(
        config.clip_from_field * vec4<f32>(local, 1.0), 
        vertex.lod
    );
}
@fragment
fn fragment(vertex: Output) -> @location(0) vec4<f32> {
    if config.flags.x != 0u {
        let colors = array<vec3<f32>, 6>(vec3<f32>(0.1, 0.8, 0.2), vec3<f32>(0.2, 0.4, 1.0), vec3<f32>(1.0, 0.8, 0.1), vec3<f32>(1.0, 0.3, 0.1), vec3<f32>(0.7, 0.1, 0.9), vec3<f32>(0.1, 0.9, 0.9));
        return vec4<f32>(colors[vertex.lod % 6u], 1.0);
    }
    return vec4<f32>(config.color.rgb, 1.0);
}
