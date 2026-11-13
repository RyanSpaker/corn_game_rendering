import bevy_pbr::render::mesh_view_bindings; // Bindgroups 0 and 1 set as mesh view bindings
import bevy_pbr::render::mesh_bindings; // Bindgroup 2 for Mesh metadata and Mesh Uniforms
import bevy_pbr::render::skinning; // Bindgroup 2 skinning data
import bevy_pbr::render::morph; // Bindgroup 2 morph data
import bevy_pbr::lightmap; // Bindgroup 2 lightmapping



@if(VERTEX_GENERATION)
struct Generation {
    dimensions: vec4<u32>,
    spacing_jitter: vec4<f32>,
    scale_range: vec4<f32>,
    origin: vec4<f32>,
}
struct Field { 
    mesh_index: vec4<u32>, 
    @if(VERTEX_GENERATION) 
    generation: Generation 
}
@group(2) @binding(10) var<uniform> field: Field;

struct Material { color: vec4<f32> }
@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> material: Material;

struct Vertex {
    @builtin(instance_index) instance: u32,
    // Mesh
    @location(0) position: vec3<f32>,
    // Instance
    @if(!VERTEX_GENERATION) {
        @location(1) offset: vec3<f32>,
        @location(2) scale: f32,
        @location(3) rotation: vec2<f32>,
        @location(4) uuid: u32,
        @location(5) enabled: u32,
    }
}
struct Output {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) lod: u32,
    @location(1) @interpolate(flat) instance: u32,
}
fn hash(value: u32) -> u32 {
    var x = value; x ^= x >> 16u; x *= 0x7feb352du;
    x ^= x >> 15u; x *= 0x846ca68bu; return x ^ (x >> 16u);
}
fn random(value: u32) -> f32 { return f32(hash(value) & 0x00ffffffu) / 16777216.0; }
fn hsv_to_rgb(c: vec3<f32>) -> vec3<f32> {
    let K = vec4<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
    let p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
    return c.z * mix(K.xxx, clamp(p - K.xxx, vec3<f32>(0.0), vec3<f32>(1.0)), c.y);
}
@vertex
fn vertex(input: Vertex) -> Output {
    var offset = input.offset;
    var scale = input.scale;
    var rotation = input.rotation;
    @if(VERTEX_GENERATION) {
        let config = field.generation;
        let within = input.instance % (config.dimensions.x + config.dimensions.y);
        let odd = within >= config.dimensions.x;
        let row = input.uuid / (config.dimensions.x + config.dimensions.y) * 2u + u32(odd);
        let col = select(within, within - config.dimensions.x, odd);
        let seed = input.uuid ^ config.dimensions.w;
        let angle = random(seed + 3u) * 6.283185307179586;
        offset = config.origin.xyz + vec3<f32>(
            (f32(col) + f32(u32(odd)) * 0.5) * config.spacing_jitter.x + (random(seed) - 0.5) * config.spacing_jitter.z * config.spacing_jitter.x,
            0.0,
            f32(row) * config.spacing_jitter.y * 0.8660254 + (random(seed + 1u) - 0.5) * config.spacing_jitter.z * config.spacing_jitter.y);
        scale = config.scale_range.x + random(seed + 2u) * (config.scale_range.y - config.scale_range.x);
        rotation = vec2<f32>(sin(angle), cos(angle));
    }
    let p = input.position * scale;
    let local = vec3<f32>(p.x * rotation.y + p.z * rotation.x, p.y, -p.x * rotation.x + p.z * rotation.y) + offset;
    // Bevy stores affine transforms as three transposed vec4 rows.
    let mesh = mesh[field.mesh_index.x];
    let point = vec4<f32>(local, 1.0);
    let world = vec4<f32>(dot(mesh.world_from_local[0], point), dot(mesh.world_from_local[1], point), dot(mesh.world_from_local[2], point), 1.0);
    var output: Output;
    output.position = view.clip_from_world * world;
    output.lod = input.enabled;
    output.instance = input.instance;
    return output;
}
@fragment
fn fragment(input: Output) -> @location(0) vec4<f32> {
    @if(DEBUG_LOD_COLORS) {
        let colors = array<vec3<f32>, 6>(vec3<f32>(0.1, 0.8, 0.2), vec3<f32>(0.2, 0.4, 1.0), vec3<f32>(1.0, 0.8, 0.1), vec3<f32>(1.0, 0.3, 0.1), vec3<f32>(0.7, 0.1, 0.9), vec3<f32>(0.1, 0.9, 0.9));
        return vec4<f32>(colors[input.lod % 6u], material.color.a);
    }
    @if(!DEBUG_LOD_COLORS && DEBUG_INSTANCE_COLORS) { 
        let hue = f32(input.instance%10000)/10000.0;
        return vec4<f32>(hsv_to_rgb(vec3<f32>(hue, 1.0, 1.0)), 1.0);
    }
    @if(!DEBUG_LOD_COLORS && !DEBUG_INSTANCE_COLORS){
        return material.color; 
    }
}
