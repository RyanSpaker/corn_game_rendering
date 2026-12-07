import bevy_pbr::render::{
    mesh_view_bindings::view,
    mesh_functions::get_world_from_local,
};

struct Field { mesh_index: vec4<u32> }
@group(2) @binding(10) var<uniform> field: Field;

struct Vertex {
    @location(0) position: vec3<f32>,
    @location(8) offset: vec3<f32>,
    @location(9) scale: f32,
    @location(10) rotation: vec2<f32>,
}
struct Output {
    @builtin(position) position: vec4<f32>,
    @if(UNCLIPPED_DEPTH_ORTHO_EMULATION)
    @location(0) unclipped_depth: f32,
}

@vertex
fn vertex(input: Vertex) -> Output {
    let p = input.position * input.scale;
    let local = vec3<f32>(
        p.x * input.rotation.y + p.z * input.rotation.x,
        p.y,
        -p.x * input.rotation.x + p.z * input.rotation.y,
    ) + input.offset;
    let world = get_world_from_local(field.mesh_index.x) * vec4<f32>(local, 1.0);
    var output: Output;
    output.position = view.clip_from_world * world;
    @if(UNCLIPPED_DEPTH_ORTHO_EMULATION) {
        output.unclipped_depth = output.position.z;
        output.position.z = min(output.position.z, 1.0);
    }
    return output;
}

// Match Bevy's directional shadow depth clamping on devices without depth clip control.
@if(UNCLIPPED_DEPTH_ORTHO_EMULATION)
@fragment
fn fragment(input: Output) -> @builtin(frag_depth) f32 {
    return input.unclipped_depth;
}
