struct Material { color: vec4<f32> }
struct ViewMesh { mesh_to_clip: mat4x4<f32> }

@group(0) @binding(0) var<uniform> view_mesh: ViewMesh;
@group(1) @binding(0) var<uniform> material: Material;

struct Vertex {
    @location(0) position: vec3<f32>,
    // Mirrors CornData, including fields preserved by compaction.
    @location(1) offset: vec3<f32>,
    @location(2) scale: f32,
    @location(3) rotation: vec2<f32>,
    @location(4) uuid: u32,
    @location(5) enabled: u32,
}

struct Output {
    @builtin(position) position: vec4<f32>,
#ifdef DEBUG_LOD_COLORS
    @location(0) @interpolate(flat) lod: u32,
#endif
}
@vertex
fn vertex(vertex: Vertex) -> Output {
    let p = vertex.position * vertex.scale;
    let r = vertex.rotation;
    let local = vec3<f32>(p.x * r.y + p.z * r.x, p.y, -p.x * r.x + p.z * r.y) + vertex.offset;
    var output: Output;
    output.position = config.clip_from_field * vec4<f32>(local, 1.0);
#ifdef DEBUG_LOD_COLORS
    output.lod = vertex.enabled;
#endif
    return output;
}
@fragment
fn fragment(vertex: Output) -> @location(0) vec4<f32> {
#ifdef DEBUG_LOD_COLORS
    let colors = array<vec3<f32>, 6>(vec3<f32>(0.1, 0.8, 0.2), vec3<f32>(0.2, 0.4, 1.0), vec3<f32>(1.0, 0.8, 0.1), vec3<f32>(1.0, 0.3, 0.1), vec3<f32>(0.7, 0.1, 0.9), vec3<f32>(0.1, 0.9, 0.9));
    return vec4<f32>(colors[vertex.lod % 6u], config.color.a);
#else
    return config.color;
#endif
}
