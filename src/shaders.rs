use crate::{
    uniforms::{CornData, CornIndirect, CornMaterialUniform, CullUniform, DrawFieldUniform, GenerationUniform, ScanUniform}, 
    util::validation::{GPU_COMPACTION_REQS, GPU_GENERATION_REQS, SystemFeatures}
};
use bevy::{
    asset::{embedded_asset, load_embedded_asset}, 
    mesh::{MeshVertexBufferLayoutRef, MissingVertexAttributeError, VertexBufferLayout}, 
    pbr::{MeshPipeline, MeshPipelineKey, MeshPipelineSystems}, 
    platform::collections::HashMap, prelude::*, 
    render::{RenderApp, RenderStartup, init_gpu_resource, render_resource::*, renderer::RenderDevice}, 
    shader::{ShaderDefVal, load_shader_library},
};

pub enum BindingTypes {
    Uniform(bool, u64),
    StorageRW(bool, u64),
    StorageRO(bool, u64),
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
            Self::Uniform(hdo, mbs) | Self::StorageRO(hdo, mbs) | Self::StorageRW(hdo, mbs) => {
                (
                    *hdo,
                    if *mbs == 0 {
                        None
                    } else {
                        BufferSize::new(*mbs)
                    },
                )
            }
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

/// Draw specialization is independent of generation and compaction backends.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DrawKey {
    // For View layout
    pub mesh_key: MeshPipelineKey,
    // Debug modes
    pub lod_debug: bool,
    pub wireframe: bool,
    pub instance_debug: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CornLayout{
    Generate,
    Cull,
    Scan,
    DrawMaterial,
}
impl CornLayout{
    pub fn add_layout(&self, cache: &PipelineCache, layouts: &mut HashMap<Self, BindGroupLayout>){
        let layout = match self{
            Self::Generate => cache.get_bind_group_layout(&get_generate_layout()),
            Self::Cull => cache.get_bind_group_layout(&get_cull_layout()),
            Self::Scan => cache.get_bind_group_layout(&get_scan_layout()),
            Self::DrawMaterial => cache.get_bind_group_layout(&get_material_layout())
        };
        layouts.insert(*self, layout);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CornComputePipeline{
    Generate{hexagonal: bool},
    Scan,
    Vote,
    Finalize,
    Compact
}

#[derive(Resource)]
pub struct CornPipelineCache {
    layouts: HashMap<CornLayout, BindGroupLayout>,
    pipelines: HashMap<CornComputePipeline, CachedComputePipelineId>,

    draw_shader: Handle<Shader>,
    mesh_pipeline: MeshPipeline,
    mesh_layout: BindGroupLayout,
    mesh_layout_desc: BindGroupLayoutDescriptor,
}
impl CornPipelineCache{
    fn queue_generate_pipelines(&mut self, cache: &PipelineCache, server: &AssetServer){
        let generate_shader = get_generate_shader(server);
        self.pipelines.extend([(
            CornComputePipeline::Generate { hexagonal: true }, 
            cache.queue_compute_pipeline(get_generate_pipeline(true, generate_shader.clone()))
        ), (
            CornComputePipeline::Generate { hexagonal: false }, 
            cache.queue_compute_pipeline(get_generate_pipeline(false, generate_shader))
        )].into_iter());
    }
    fn queue_compact_pipelines(&mut self, cache: &PipelineCache, server: &AssetServer){
        let cull_shader = get_cull_shader(server);
        let [vote, finalize, compact] = get_cull_pipelines(cull_shader);
        let scan_shader = get_scan_shader(server);
        let scan_pipeline = get_scan_pipeline(scan_shader);
        self.pipelines.extend([
            (CornComputePipeline::Vote, cache.queue_compute_pipeline(vote)),
            (CornComputePipeline::Finalize, cache.queue_compute_pipeline(finalize)),
            (CornComputePipeline::Compact, cache.queue_compute_pipeline(compact)),
            (CornComputePipeline::Scan, cache.queue_compute_pipeline(scan_pipeline)),
        ].into_iter());
    }
    pub fn get_layout(&self, layout: CornLayout) -> Option<&BindGroupLayout>{
        self.layouts.get(&layout)
    }
    pub fn layout(&self, layout: CornLayout) -> &BindGroupLayout{
        self.layouts.get(&layout).expect(format!("Layout: {:?} was not initialized", layout).as_str())
    }
    pub fn get_compute_pipeline(&self, pipeline: CornComputePipeline) -> Option<&CachedComputePipelineId>{
        self.pipelines.get(&pipeline)
    }
    pub fn compute_pipeline(&self, pipeline: CornComputePipeline) -> &CachedComputePipelineId{
        self.pipelines.get(&pipeline).expect(format!("Pipeline: {:?} was not initialized", pipeline).as_str())
    }
    pub fn mesh_layout(&self) -> &BindGroupLayout {&self.mesh_layout}
    pub fn mesh_layout_desc(&self) -> &BindGroupLayoutDescriptor {&self.mesh_layout_desc}
}
impl FromWorld for CornPipelineCache {
    fn from_world(world: &mut World) -> Self {
        world.init_resource::<SystemFeatures>();
        let server = world.resource::<AssetServer>();
        let cache = world.resource::<PipelineCache>();
        let features = world.resource::<SystemFeatures>();

        let mesh_layout_desc = get_mesh_layout(&world.resource::<MeshPipeline>());
        let mut corn_cache = Self{
            layouts: HashMap::with_capacity(4),
            pipelines: HashMap::with_capacity(6),
            mesh_pipeline: world.resource::<MeshPipeline>().clone(),
            mesh_layout: cache.get_bind_group_layout(&mesh_layout_desc),
            mesh_layout_desc,
            draw_shader: get_draw_shader(server),
        };

        if features.is_supported(GPU_GENERATION_REQS.iter()) {
            CornLayout::Generate.add_layout(cache, &mut corn_cache.layouts);
            corn_cache.queue_generate_pipelines(cache, server);
        }
        if features.is_supported(GPU_COMPACTION_REQS.iter()){
            CornLayout::Scan.add_layout(cache, &mut corn_cache.layouts);
            CornLayout::Cull.add_layout(cache, &mut corn_cache.layouts);
            corn_cache.queue_compact_pipelines(cache, server);            
        }

        corn_cache.layouts.insert(
            CornLayout::DrawMaterial, 
            cache.get_bind_group_layout(&get_material_layout())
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
            self.mesh_layout_desc.clone(),
            self.draw_shader.clone(),
        )
    }
}

// Generate
pub fn get_generate_shader(asset_server: &AssetServer) -> Handle<Shader>{
    load_embedded_asset!(asset_server, "shaders/generate.wesl")
}
pub fn get_generate_layout() -> BindGroupLayoutDescriptor{
    to_layout_desc_sequential("corn::generate::layout", ShaderStages::COMPUTE, &[
        BindingTypes::uniform_of::<GenerationUniform>(),
        BindingTypes::storage_rw_of::<CornData>()
    ])
}
pub fn get_generate_pipeline(hexagonal: bool, shader: Handle<Shader>) -> ComputePipelineDescriptor{
    ComputePipelineDescriptor { 
        label: Some("corn::generate::pipeline".into()), 
        layout: vec![get_generate_layout()], 
        shader, 
        shader_defs: vec![ShaderDefVal::Bool("HEXAGONAL".into(), hexagonal)], 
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
pub fn get_cull_pipelines(shader: Handle<Shader>) -> [ComputePipelineDescriptor; 3]{
    let vote = ComputePipelineDescriptor{
        label: Some("corn::cull::vote::pipeline".into()),
        layout: vec![get_cull_layout()],
        shader,
        entry_point: Some("vote".into()),
        zero_initialize_workgroup_memory: true,
        ..default()
    };
    let mut finalize = vote.clone(); 
    finalize.label = Some("corn::cull:finalize::pipeline".into());
    finalize.entry_point = Some("finalize".into());
    finalize.zero_initialize_workgroup_memory = false;
    let mut compact = finalize.clone();
    compact.label = Some("corn::cull:compact::pipeline".into());
    compact.entry_point = Some("compact".into());
    [vote, finalize, compact]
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
pub fn get_material_layout() -> BindGroupLayoutDescriptor{
    to_layout_desc_sequential("corn::draw::material::layout", ShaderStages::FRAGMENT, &[
        BindingTypes::uniform_of::<CornMaterialUniform>()
    ])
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
pub fn get_vertex_layout(mesh_ref: &MeshVertexBufferLayoutRef) -> Result<VertexBufferLayout, MissingVertexAttributeError> {
    let mut attributes = vec![Mesh::ATTRIBUTE_POSITION.at_shader_location(0)];
    if mesh_ref.0.contains(Mesh::ATTRIBUTE_NORMAL) {
        attributes.push(Mesh::ATTRIBUTE_NORMAL.at_shader_location(1));
    }
    mesh_ref.0.get_layout(&attributes)
}
/// Let PBR specialize its view layouts and shader definitions from the view
/// key, including lighting, tonemapping and uniform-buffer fallbacks.
pub fn get_draw_pipeline(
    mesh_pipeline: &MeshPipeline,
    key: DrawKey,
    layout: &MeshVertexBufferLayoutRef,
    mesh_layout: BindGroupLayoutDescriptor,
    shader: Handle<Shader>,
) -> Result<RenderPipelineDescriptor, SpecializedMeshPipelineError> {
    let mut descriptor = mesh_pipeline.specialize(key.mesh_key, layout)?;
    descriptor.label = Some("corn::draw::pipeline".into());
    descriptor.layout[2] = mesh_layout;
    descriptor.layout.push(get_material_layout());
    // Erase SKINNED shaderdef since we don't support skinning yet
    remove_shader_defs(&mut descriptor, "SKINNED");
    descriptor.vertex.buffers = vec![get_vertex_layout(layout)?, get_instance_layout()];
    descriptor.vertex.shader = shader.clone();
    descriptor.vertex.entry_point = Some("vertex".into());
    let defs: Vec<ShaderDefVal> = vec![
        ShaderDefVal::Bool("DEBUG_LOD_COLORS".into(), key.lod_debug),
        ShaderDefVal::Bool("DEBUG_INSTANCE_COLORS".into(), key.instance_debug)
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
    app.sub_app_mut(RenderApp)
        .init_resource::<SpecializedMeshPipelines<CornPipelineCache>>()
        .add_systems(
            RenderStartup,
            init_gpu_resource::<CornPipelineCache>.after(MeshPipelineSystems),
        );
}


