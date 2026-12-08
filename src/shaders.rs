use crate::{
    uniforms::{CornData, CornIndirect, CornMaterialUniform, CullUniform, DrawFieldUniform, GenerationUniform, ScanUniform}, 
    util::validation::SystemFeatures
};
use bevy::{
    asset::{embedded_asset, load_embedded_asset}, 
    mesh::{MeshVertexBufferLayoutRef, MissingVertexAttributeError, VertexBufferLayout}, 
    pbr::{MeshPipeline, MeshPipelineKey, MeshPipelineSystems}, 
    platform::collections::HashMap, 
    prelude::*, 
    render::{RenderApp, RenderStartup, init_gpu_resource, render_resource::*, renderer::RenderDevice}, 
    shader::{ShaderDefVal, load_shader_library},
};

pub enum BindingTypes {
    Uniform(bool, u64),
    StorageRW(bool, u64),
    StorageRO(bool, u64),
    Texture2d,
    Sampler(bool)
}
impl BindingTypes {
    pub fn uniform_of<T: Sized>() -> Self{
        Self::Uniform(false, size_of::<T>() as u64)
    }
    pub fn storage_rw_of<T: Sized>() -> Self{
        Self::StorageRW(false, size_of::<T>() as u64)
    }
    pub fn storage_ro_of<T: Sized>() -> Self{
        Self::StorageRO(false, size_of::<T>() as u64)
    }
    
    pub fn to_entry(&self, binding: u32, visibility: ShaderStages) -> BindGroupLayoutEntry {
        let (has_dynamic_offset, min_binding_size) = match self {
            Self::Uniform(hdo, mbs) | 
            Self::StorageRO(hdo, mbs) | 
            Self::StorageRW(hdo, mbs) => (
                *hdo,
                if *mbs == 0 {None} 
                else {BufferSize::new(*mbs)},
            ),
            _ => (false, None)
        };
        BindGroupLayoutEntry {
            binding,
            visibility,
            count: None,
            ty: match self {
                Self::Uniform(_, _) => BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset,
                    min_binding_size,
                },
                Self::StorageRW(_, _) => BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset,
                    min_binding_size,
                },
                Self::StorageRO(_, _) => BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset,
                    min_binding_size,
                },
                Self::Texture2d => BindingType::Texture { 
                    sample_type: TextureSampleType::Float { filterable: true }, 
                    view_dimension: TextureViewDimension::D2, 
                    multisampled: false 
                },
                Self::Sampler(filtering) => BindingType::Sampler(
                    if *filtering {SamplerBindingType::Filtering} 
                    else {SamplerBindingType::NonFiltering}
                )
            },
        }
    }
}
pub fn to_layout_desc_sequential(
    name: &'static str,
    visibility: ShaderStages,
    entries: &[BindingTypes],
) -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: format!("{}::layout", name).into(),
        entries: entries
            .iter()
            .enumerate()
            .map(|(i, entry)| entry.to_entry(i as u32, visibility))
            .collect(),
    }
}
pub fn to_layout_desc(
    name: &'static str,
    visibility: ShaderStages,
    entries: &[(BindingTypes, u32)],
) -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: format!("{}::layout", name).into(),
        entries: entries
            .iter()
            .map(|(entry, i)| entry.to_entry(*i, visibility))
            .collect(),
    }
}

pub fn get_attributes_seq(start: u32, elements: &[VertexFormat]) -> Vec<VertexAttribute>{
    let mut offset = 0;
    let mut attrs = Vec::with_capacity(elements.len());
    for (i, format) in elements.iter().enumerate(){
        attrs.push(VertexAttribute{
            format: *format,
            offset: offset,
            shader_location: i as u32 +start
        });
        offset += format.size();
    }
    attrs
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DrawKey {
    // For View layout
    pub mesh_key: MeshPipelineKey,
    // Debug modes
    pub lod_debug: bool,
    pub wireframe: bool,
    pub instance_debug: bool,
    pub textured: bool
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CornLayout{
    Generate{image: bool},
    Cull,
    Scan,
    DrawMaterial{textured: bool},
    DrawMesh
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComputeKey{
    Generate{hexagonal: bool, image: bool},
    Scan,
    Vote,
    Finalize,
    Compact
}

#[derive(Resource)]
pub struct CornPipelineCache {
    generate_shader: Handle<Shader>,
    cull_shader: Handle<Shader>,
    scan_shader: Handle<Shader>,
    draw_shader: Handle<Shader>,

    layouts: HashMap<CornLayout, BindGroupLayout>,

    mesh_pipeline: MeshPipeline,
}
impl CornPipelineCache{
    pub fn mesh_layout(&self) -> &BindGroupLayout {&self.layouts[&CornLayout::DrawMesh]}
    pub fn layout(&self, layout: CornLayout) -> &BindGroupLayout{
        self.layouts.get(&layout).expect(format!("Layout: {:?} was not initialized", layout).as_str())
    }
}
impl FromWorld for CornPipelineCache {
    fn from_world(world: &mut World) -> Self {
        world.init_resource::<SystemFeatures>();
        let server = world.resource::<AssetServer>();
        let cache = world.resource::<PipelineCache>();
        let features = world.resource::<SystemFeatures>();

        let mut corn_cache = Self{
            generate_shader: get_generate_shader(server),
            cull_shader: get_cull_shader(server),
            scan_shader: get_scan_shader(server),
            draw_shader: get_draw_shader(server),
            layouts: HashMap::with_capacity(5),
            mesh_pipeline: world.resource::<MeshPipeline>().clone()
        };

        if features.gpu_generation{
            corn_cache.layouts.insert(
                CornLayout::Generate{image: true}, 
                cache.get_bind_group_layout(&get_generate_layout(true))
            );
            corn_cache.layouts.insert(
                CornLayout::Generate{image: false}, 
                cache.get_bind_group_layout(&get_generate_layout(false))
            );
        }
        if features.gpu_compaction{
            corn_cache.layouts.insert(
                CornLayout::Scan, 
                cache.get_bind_group_layout(&get_scan_layout())
            );
            corn_cache.layouts.insert(
                CornLayout::Cull, 
                cache.get_bind_group_layout(&get_cull_layout())
            );     
        }

        corn_cache.layouts.insert(
            CornLayout::DrawMaterial{textured: true}, 
            cache.get_bind_group_layout(&get_material_layout(true))
        );
        corn_cache.layouts.insert(
            CornLayout::DrawMaterial{textured: false}, 
            cache.get_bind_group_layout(&get_material_layout(false))
        );
        corn_cache.layouts.insert(
            CornLayout::DrawMesh, 
            cache.get_bind_group_layout(&get_mesh_layout(world.resource::<MeshPipeline>()))
        );

        corn_cache
    }
}
impl SpecializedMeshPipeline for CornPipelineCache {
    type Key = DrawKey;
    fn specialize(
        &self,
        key: DrawKey,
        layout: &MeshVertexBufferLayoutRef,
    ) -> Result<RenderPipelineDescriptor, SpecializedMeshPipelineError> {
        get_draw_pipeline(
            &self.mesh_pipeline,
            key,
            layout,
            self.draw_shader.clone(),
        )
    }
}
impl SpecializedComputePipeline for CornPipelineCache{
    type Key = ComputeKey;
    fn specialize(&self, key: Self::Key) -> ComputePipelineDescriptor {
        use ComputeKey::*;
        match key{
            Generate{hexagonal, image} => get_generate_pipeline(hexagonal, image, self.generate_shader.clone()),
            Scan => get_scan_pipeline(self.scan_shader.clone()),
            Vote => get_vote_pipeline(self.cull_shader.clone()),
            Finalize => get_finalize_pipeline(self.cull_shader.clone()),
            Compact => get_compact_pipeline(self.cull_shader.clone())
        }
    }
}

// Generate
pub fn get_generate_shader(asset_server: &AssetServer) -> Handle<Shader>{
    load_embedded_asset!(asset_server, "shaders/generate.wesl")
}
pub fn get_generate_layout(image: bool) -> BindGroupLayoutDescriptor{
    let bindings: &[BindingTypes] = if image {&[
        BindingTypes::uniform_of::<GenerationUniform>(),
        BindingTypes::storage_rw_of::<CornData>(),
        BindingTypes::Texture2d,
        BindingTypes::Sampler(true)
    ]} else {&[
        BindingTypes::uniform_of::<GenerationUniform>(),
        BindingTypes::storage_rw_of::<CornData>()
    ]};
    to_layout_desc_sequential("corn::generate::layout", ShaderStages::COMPUTE, bindings)
    
}
pub fn get_generate_pipeline(hexagonal: bool, image: bool, shader: Handle<Shader>) -> ComputePipelineDescriptor{
    ComputePipelineDescriptor { 
        label: Some("corn::generate::pipeline".into()), 
        layout: vec![get_generate_layout(image)], 
        shader, 
        shader_defs: vec![ShaderDefVal::Bool("HEXAGONAL".into(), hexagonal), ShaderDefVal::Bool("IMAGE_CARVE".into(), image)], 
        entry_point: Some("generate".into()), 
        zero_initialize_workgroup_memory: false,
        ..default()
    }
}
// Cull
pub fn get_cull_shader(asset_server: &AssetServer) -> Handle<Shader>{
    load_embedded_asset!(asset_server, "shaders/cull.wesl")
}
pub fn get_cull_layout() -> BindGroupLayoutDescriptor{
    to_layout_desc_sequential("corn::generate::layout", ShaderStages::COMPUTE, &[
        BindingTypes::uniform_of::<CullUniform>(),
        BindingTypes::storage_ro_of::<CornData>(),
        BindingTypes::storage_rw_of::<UVec2>(),
        BindingTypes::storage_rw_of::<u32>(),
        BindingTypes::storage_rw_of::<u32>(),
        BindingTypes::storage_rw_of::<u32>(),
        BindingTypes::storage_rw_of::<CornIndirect>(),
        BindingTypes::storage_rw_of::<CornData>(),
        BindingTypes::storage_ro_of::<f32>()
    ])
}
pub fn get_vote_pipeline(shader: Handle<Shader>) -> ComputePipelineDescriptor{
    ComputePipelineDescriptor{
        label: Some("corn::cull::vote::pipeline".into()),
        layout: vec![get_cull_layout()],
        shader,
        entry_point: Some("vote".into()),
        zero_initialize_workgroup_memory: true,
        ..default()
    }
}
pub fn get_finalize_pipeline(shader: Handle<Shader>) -> ComputePipelineDescriptor{
    ComputePipelineDescriptor{
        label: Some("corn::cull:finalize::pipeline".into()),
        layout: vec![get_cull_layout()],
        shader,
        entry_point: Some("finalize".into()),
        zero_initialize_workgroup_memory: false,
        ..default()
    }
}
pub fn get_compact_pipeline(shader: Handle<Shader>) -> ComputePipelineDescriptor{
    ComputePipelineDescriptor{
        label: Some("corn::cull:compact::pipeline".into()),
        layout: vec![get_cull_layout()],
        shader,
        entry_point: Some("compact".into()),
        zero_initialize_workgroup_memory: false,
        ..default()
    }
}
// Scan
pub fn get_scan_shader(asset_server: &AssetServer) -> Handle<Shader>{
    load_embedded_asset!(asset_server, "shaders/scan.wesl")
}
pub fn get_scan_layout() -> BindGroupLayoutDescriptor{
    to_layout_desc_sequential("corn::scan::layout", ShaderStages::COMPUTE, &[
        BindingTypes::uniform_of::<ScanUniform>(),
        BindingTypes::storage_rw_of::<u32>(),
        BindingTypes::storage_rw_of::<u32>()
    ])
}
pub fn get_scan_pipeline(shader: Handle<Shader>) -> ComputePipelineDescriptor {
    ComputePipelineDescriptor { 
        label: Some("corn::scan::pipeline".into()), 
        layout: vec![get_scan_layout()], 
        shader, 
        entry_point: Some("scan".into()), 
        zero_initialize_workgroup_memory: true, 
        ..default()
    }
}
// Draw
pub fn get_draw_shader(asset_server: &AssetServer) -> Handle<Shader>{
    load_embedded_asset!(asset_server, "shaders/draw.wesl")
}
pub fn get_material_layout(textured: bool) -> BindGroupLayoutDescriptor{
    if textured{
        to_layout_desc_sequential("corn::draw::material::layout", ShaderStages::FRAGMENT, &[
            BindingTypes::uniform_of::<CornMaterialUniform>(),
            BindingTypes::Texture2d,
            BindingTypes::Sampler(true)
        ])
    }else {
        to_layout_desc_sequential("corn::draw::material::layout", ShaderStages::FRAGMENT, &[
            BindingTypes::uniform_of::<CornMaterialUniform>()
        ])
    }
    
}
pub fn get_mesh_layout(mesh_pipeline: &MeshPipeline) -> BindGroupLayoutDescriptor {
    let mut layout = mesh_pipeline.mesh_layouts.model_only.clone();
    layout.label = "corn::draw::mesh::layout".into();
    layout.entries.push(
        BindingTypes::uniform_of::<DrawFieldUniform>()
        .to_entry(10, ShaderStages::VERTEX_FRAGMENT)
    );
    layout
}
pub fn get_mesh_bindgroup(
    device: &RenderDevice,
    layout: &BindGroupLayout,
    mesh: BindingResource<'_>,
    metadata: &Buffer,
    field: &Buffer,
) -> BindGroup {
    device.create_bind_group(
        "corn::draw::mesh::bindgroup",
        layout,
        &[
            BindGroupEntry {
                binding: 0,
                resource: mesh,
            },
            BindGroupEntry {
                binding: 9,
                resource: metadata.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 10,
                resource: field.as_entire_binding(),
            },
        ],
    )
}
pub fn get_instance_layout() -> VertexBufferLayout {
    VertexBufferLayout {
        array_stride: CornData::BYTES,
        step_mode: VertexStepMode::Instance,
        attributes: get_attributes_seq(8, CornData::attributes())
    }
}
pub fn get_vertex_layout(mesh_ref: &MeshVertexBufferLayoutRef, uv: bool) -> Result<VertexBufferLayout, MissingVertexAttributeError> {
    let mut attributes = vec![Mesh::ATTRIBUTE_POSITION.at_shader_location(0)];
    if mesh_ref.0.contains(Mesh::ATTRIBUTE_NORMAL) {
        attributes.push(Mesh::ATTRIBUTE_NORMAL.at_shader_location(1));
    }
    if mesh_ref.0.contains(Mesh::ATTRIBUTE_UV_0) && uv {
        attributes.push(Mesh::ATTRIBUTE_UV_0.at_shader_location(2));
    }
    mesh_ref.0.get_layout(&attributes)
}
/// Let PBR specialize its view layouts and shader definitions from the view
/// key, including lighting, tonemapping and uniform-buffer fallbacks.
pub fn get_draw_pipeline(
    mesh_pipeline: &MeshPipeline,
    key: DrawKey,
    layout: &MeshVertexBufferLayoutRef,
    shader: Handle<Shader>,
) -> Result<RenderPipelineDescriptor, SpecializedMeshPipelineError> {
    let mut descriptor = mesh_pipeline.specialize(key.mesh_key, layout)?;
    descriptor.label = Some("corn::draw::pipeline".into());
    descriptor.layout[2] = get_mesh_layout(mesh_pipeline);
    descriptor.layout.push(get_material_layout(key.textured));
    // Erase SKINNED shaderdef since we don't support skinning yet
    remove_shader_defs(&mut descriptor, "SKINNED");
    // PBR enables UV inputs from the mesh, but corn only binds them for textures.
    // Keep both shader stages consistent with the vertex buffer layout below.
    if !key.textured {
        remove_shader_defs(&mut descriptor, "VERTEX_UVS_A");
    }
    descriptor.vertex.buffers = vec![get_vertex_layout(layout, key.textured)?, get_instance_layout()];
    if key.textured && !layout.0.contains(Mesh::ATTRIBUTE_UV_0) {
        warn!("Corn Model does not posses uv attribute, thus it cannot use textures.");
    }
    descriptor.vertex.shader = shader.clone();
    descriptor.vertex.entry_point = Some("vertex".into());
    let defs: Vec<ShaderDefVal> = vec![
        ShaderDefVal::Bool("DEBUG_LOD_COLORS".into(), key.lod_debug),
        ShaderDefVal::Bool("DEBUG_INSTANCE_COLORS".into(), key.instance_debug),
        ShaderDefVal::Bool("TEXTURE".into(), key.textured)
    ];
    let fragment = descriptor.fragment.as_mut().unwrap();
    fragment.shader = shader;
    fragment.entry_point = Some("fragment".into());
    fragment.shader_defs.extend(defs);
    descriptor.primitive.cull_mode = None;
    descriptor.primitive.polygon_mode = if key.wireframe {
        PolygonMode::Line
    } else {
        PolygonMode::Fill
    };
    Ok(descriptor)
}
fn remove_shader_defs(desc: &mut RenderPipelineDescriptor, name: &str) {
    desc.vertex.shader_defs.retain(|def| match def{
        ShaderDefVal::Bool(n, _) => n != name, 
        _ => true
    });
    desc.fragment.as_mut().unwrap().shader_defs.retain(|def| match def{
        ShaderDefVal::Bool(n, _) => n != name, 
        _ => true
    });
}

pub fn install(app: &mut App){
    load_shader_library!(app, "shaders/corn.wesl");
    embedded_asset!(app, "shaders/generate.wesl");
    embedded_asset!(app, "shaders/cull.wesl");
    embedded_asset!(app, "shaders/scan.wesl");
    embedded_asset!(app, "shaders/draw.wesl");
    embedded_asset!(app, "shaders/shadow.wesl");
    app.sub_app_mut(RenderApp)
        .init_resource::<SpecializedMeshPipelines<CornPipelineCache>>()
        .init_resource::<SpecializedComputePipelines<CornPipelineCache>>()
        .add_systems(
            RenderStartup,
            init_gpu_resource::<CornPipelineCache>.after(MeshPipelineSystems),
        );
}


