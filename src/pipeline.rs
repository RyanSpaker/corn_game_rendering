//! Corn Rendering Pipeline
use bevy::{
    asset::AsAssetId, mesh::MeshVertexBufferLayoutRef, pbr::MeshPipelineSystems, prelude::*, render::{GpuResourceAppExt, RenderApp, RenderStartup, render_asset::{PrepareAssetError, RenderAsset}, render_resource::*},
};

use crate::{CornFieldError, data::shaders::*, validation::{CornValidator, ValidatedRenderAssetPlugin}};

#[derive(Component, Reflect, Debug, Clone)]
#[reflect(Component)]
pub struct CornPipeline(pub Handle<CornPipelineConfig>);
impl AsAssetId for CornPipeline{
    type Asset = CornPipelineConfig;
    fn as_asset_id(&self) -> AssetId<Self::Asset> {
        self.0.id()
    }
}

/// Structural choices shared by any number of fields. Changes apply at runtime.
#[derive(Asset, Reflect, Debug, Clone, PartialEq, Eq, Hash, Default)]
#[reflect(Clone)]
pub struct CornPipelineConfig {
    /// Layout of the instances
    pub layout: CornLayout,
    /// Method used to generate instances
    pub generator: CornGenerator,
    /// Backend used for Instance generation
    pub generation_backend: CornBackend,
    /// Backend used for frustum culling and lod grouping
    pub compact_backend: CornBackend,
    /// Draw command used by the renderer
    pub draw_mode: CornDrawMode,
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Reflect)]
pub enum CornLayout {
    /// Honeycomb Layout
    Hexagonal,
    /// Grid Layout
    Rectangular,
    /// No Specific Layout. Used for Manual Instance Specification
    #[default]
    None,
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Reflect)]
pub enum CornGenerator {
    /// Instances are generated once and stored in an instance buffer
    #[default]
    PreGenerated,
    /// Instances are generated per frame
    Procedural{
        /// Whether to use a prepass as opposed to generating instances in the vertex shader
        prepass: bool
    }
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Reflect)]
pub enum CornBackend {
    #[default]
    Auto,
    /// Complete the async CPU routine on the render thread in the current frame.
    Cpu,
    /// Run CPU work on Bevy's AsyncComputeTaskPool without waiting for completion.
    CpuAsync,
    /// Run work inside of a compute shader
    Gpu,
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Reflect)]
pub enum CornDrawMode {
    /// Chooses best supported option, MultiDraw if gpu suppport allows, Direct otherwise
    #[default]
    Auto,
    /// multi_draw_indexed_indirect
    MultiDraw,
    /// draw_indexed_indirect
    IndividualIndirect,
    /// draw_indexed
    Direct,
}

impl CornValidator for CornPipelineConfig{
    fn internally_valid(&self) -> Result<(), crate::CornFieldError> {
        // match layout and generator
        match (self.layout, self.generator) {
            (CornLayout::None, CornGenerator::Procedural {..}) |
            (CornLayout::Rectangular, CornGenerator::Procedural { prepass: false }) => {
                return Err(CornFieldError::GeneratorLayoutMismatch);
            },
            _ => {}
        };
        // match compaction backend with draw command
        match (self.compact_backend, self.draw_mode) {
            (CornBackend::Cpu | CornBackend::CpuAsync, CornDrawMode::IndividualIndirect | CornDrawMode::MultiDraw) |
            (CornBackend::Gpu, CornDrawMode::Direct) => {
                return Err(CornFieldError::CompactDrawModeMismatch);
            },
            _ => {}
        };
        Ok(())
    }
}
impl RenderAsset for CornPipelineConfig{
    type SourceAsset = Self;
    type Param = ();
    fn prepare_asset(
        source_asset: Self::SourceAsset,
        id: AssetId<Self::SourceAsset>,
        _: &mut bevy::ecs::system::SystemParamItem<Self::Param>,
        _: Option<&Self>,
    ) -> Result<Self, PrepareAssetError<Self::SourceAsset>>
    {
        // Don't prepare if id is invalid, means it failed validation during extraction.
        if id == AssetId::invalid() {return Err(PrepareAssetError::AsBindGroupError(AsBindGroupError::RetryNextUpdate));}
        Ok(source_asset)
    }
}

/// Key containing all needed information to compile a Draw pipeline
/// Derived from each Field-View pair.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DrawKey {
    // Mesh Key
    pub topology: PrimitiveTopology,
    pub strip_index_format: Option<IndexFormat>,
    // View Key
    pub msaa_samples: u32,
    pub target_format: TextureFormat,
    // Material Key
    pub debug: bool,
    pub wireframe: bool
    // Pipeline Config Key
}

/// RenderApp resource that loads and stores render resources used by the corn pipeline
#[derive(Resource)]
pub struct CornPipelineCache{
    pub generate_layout: BindGroupLayout,
    pub cull_layout: BindGroupLayout,
    pub scan_layout: BindGroupLayout,
    pub draw_layout: BindGroupLayout,
    pub draw_shader: Handle<Shader>,
    /// Hexagonal, Rectangular
    pub generate_pipelines: [CachedComputePipelineId; 2],
    // Vote, Finalize, Compact
    pub cull_pipelines: [CachedComputePipelineId; 3],
    pub scan_pipelines: CachedComputePipelineId,
}
impl FromWorld for CornPipelineCache{
    fn from_world(world: &mut World) -> Self {
        let asset_server = world.resource::<AssetServer>();
        let cache = world.resource::<PipelineCache>();
        let (draw_layout, draw_shader) = get_draw_resources(&cache, &asset_server);
        let generate_pipelines = [
            GENERATE_SHADER.get_compute_pipelines(&cache, &asset_server, ShaderDefs::Generate{hexagonal: true}.into())[0],
            GENERATE_SHADER.get_compute_pipelines(&cache, &asset_server, ShaderDefs::Generate{hexagonal: false}.into())[0]
        ];
        Self { 
            generate_layout: GENERATE_SHADER.get_bindgroup_layout(&cache), 
            cull_layout: CULL_SHADER.get_bindgroup_layout(&cache), 
            scan_layout: SCAN_SHADER.get_bindgroup_layout(&cache), 
            generate_pipelines,
            cull_pipelines: CULL_SHADER.get_compute_pipelines(&cache, &asset_server, ShaderDefs::Cull.into()), 
            scan_pipelines: SCAN_SHADER.get_compute_pipelines(&cache, &asset_server, ShaderDefs::Scan.into())[0], 
            draw_layout, draw_shader
        }
    }
}
impl SpecializedMeshPipeline for CornPipelineCache{
    type Key = DrawKey;
    fn specialize(
        &self,
        DrawKey{
            topology, strip_index_format, 
            msaa_samples, target_format, 
            debug, wireframe
        }: Self::Key,
        layout: &MeshVertexBufferLayoutRef,
    ) -> Result<RenderPipelineDescriptor, SpecializedMeshPipelineError>
    {
        Ok(get_draw_pipeline_desc(
            self.draw_shader.clone(),
            ShaderDefs::Draw { debug }.into(),
            get_draw_vertex_layout(layout)?,
            PrimitiveState{
                topology,
                cull_mode: None,
                polygon_mode: if wireframe {PolygonMode::Line} else {PolygonMode::Fill},
                strip_index_format,
                ..default()
            },
            Some(DepthStencilState {
                format: bevy::core_pipeline::core_3d::CORE_3D_DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::GreaterEqual),
                stencil: default(),
                bias: default(),
            }),
            MultisampleState {count: msaa_samples, ..default()},
            ColorTargetState{
                format: target_format,
                blend: None,
                write_mask: ColorWrites::ALL,
            }
        ))
    }
}

/// Setup PipelineCache in RenderApp
pub fn install(app: &mut App){
    app
        .register_type::<CornPipeline>()
        .register_type::<CornPipelineConfig>()
        .init_asset::<CornPipelineConfig>()
        .register_asset_reflect::<CornPipelineConfig>()
        .add_plugins(ValidatedRenderAssetPlugin::<CornPipelineConfig>::default())
    .sub_app_mut(RenderApp)
        .init_resource::<SpecializedMeshPipelines<CornPipelineCache>>()
        .init_gpu_resource::<CornPipelineCache>();
}
