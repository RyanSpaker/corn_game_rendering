import bevy_pbr::render::{
    mesh_view_bindings::view,
    mesh_bindings::mesh,
    mesh_functions::{get_world_from_local, mesh_normal_local_to_world},
    pbr_types::pbr_input_new,
    pbr_functions::{calculate_view, apply_pbr_lighting, main_pass_post_lighting_processing},
};

struct Field { mesh_index: vec4<u32> }
@group(2) @binding(10) var<uniform> field: Field;
struct Material { 
    color: vec4<f32>,
    roughness: f32,
    metallic: f32,
    reflectance: f32,
    _padding: f32
}
@group(3) @binding(0) var<uniform> material: Material;
@if(TEXTURE){
    @group(3) @binding(1) var texture: texture_multisampled_2d<f32>;
    @group(3) @binding(2) var texture_sampler: sampler;
}

struct Vertex {
    @location(0) position: vec3<f32>,
    @if(VERTEX_NORMALS)
    @location(1) normal: vec3<f32>,
    @if(VERTEX_UVS)
    @location(2) uv: vec2<f32>,

    @location(8) offset: vec3<f32>,
    @location(9) scale: f32,
    @location(10) rotation: vec2<f32>,
    @location(11) uuid: u32,
    @location(12) lod: u32,
}
struct Output {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
    @if(VERTEX_NORMALS)
    @location(1) world_normal: vec3<f32>,
    @if(VERTEX_UVS)
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) lod: u32,
    @location(4) @interpolate(flat) instance: u32,
}
fn rotate_y(p: vec3<f32>, rotation: vec2<f32>) -> vec3<f32> {
    return vec3<f32>(p.x * rotation.y + p.z * rotation.x, p.y, -p.x * rotation.x + p.z * rotation.y);
}
fn hsv_to_rgb(c: vec3<f32>) -> vec3<f32> {
    let k = vec4<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
    let p = abs(fract(c.xxx + k.xyz) * 6.0 - k.www);
    return c.z * mix(k.xxx, clamp(p - k.xxx, vec3<f32>(0.0), vec3<f32>(1.0)), c.y);
}
@vertex
fn vertex(input: Vertex) -> Output {
    let local = rotate_y(input.position * input.scale, input.rotation) + input.offset;
    var output: Output;
    output.world_position = get_world_from_local(field.mesh_index.x) * vec4<f32>(local, 1.0);
    output.position = view.clip_from_world * output.world_position;
    @if(VERTEX_NORMALS)
    output.world_normal = mesh_normal_local_to_world(
        rotate_y(input.normal * sign(input.scale), input.rotation), 
        field.mesh_index.x
    );
    @if(VERTEX_UVS)
    output.uv = input.uv;
    output.lod = input.lod;
    output.instance = input.uuid;
    return output;
}

fn standard_fragment(input: Output, is_front: bool) -> vec4<f32>{
    var pbr = pbr_input_new();
    pbr.material.base_color = material.color;
    pbr.material.metallic = material.metallic;
    pbr.material.reflectance = vec3<f32>(material.reflectance);
    pbr.material.perceptual_roughness = material.roughness;
    pbr.world_position = input.world_position;
    pbr.frag_coord = input.position;
    @if(VERTEX_NORMALS)
    pbr.world_normal = normalize(select(-input.world_normal, input.world_normal, is_front));
    @else
    // Imported meshes without normals still receive flat, two-sided lighting.
    pbr.world_normal = normalize(cross(dpdy(input.world_position.xyz), dpdx(input.world_position.xyz)));
    @if(VERTEX_UVS && TEXTURE){
        pbr.material.base_color *= textureSampleBias(texture, texture_sampler, input.uv, view.mip_bias);
    }
    pbr.N = pbr.world_normal;
    pbr.flags = mesh[field.mesh_index.x].flags;
    pbr.is_orthographic = view.clip_from_view[3].w == 1.0;
    pbr.V = calculate_view(input.world_position, pbr.is_orthographic);
    return main_pass_post_lighting_processing(pbr, apply_pbr_lighting(pbr));
}

@fragment
fn fragment(input: Output, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    @if(DEBUG_LOD_COLORS) {
        let colors = array<vec3<f32>, 6>(vec3<f32>(0.1, 0.8, 0.2), vec3<f32>(0.2, 0.4, 1.0), vec3<f32>(1.0, 0.8, 0.1), vec3<f32>(1.0, 0.3, 0.1), vec3<f32>(0.7, 0.1, 0.9), vec3<f32>(0.1, 0.9, 0.9));
        return vec4<f32>(colors[input.lod % 6u], material.color.a);
    } @elif(DEBUG_INSTANCE_COLORS) {
        return vec4<f32>(hsv_to_rgb(vec3<f32>(f32(input.instance % 10000u) / 10000.0, 1.0, 1.0)), 1.0);
    } @else {
        return standard_fragment(input, is_front);
    }
}
