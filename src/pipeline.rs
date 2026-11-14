//! Corn Rendering Pipeline
use crate::{data::shaders::*, util::validation::{GPU_COMPACTION_REQS, GPU_GENERATION_REQS, SystemFeatures}};
use bevy::{
    asset::AsAssetId, mesh::MeshVertexBufferLayoutRef, pbr::{MeshPipeline, MeshPipelineKey, MeshPipelineSystems}, platform::collections::HashMap, prelude::*, render::{
        RenderApp, RenderStartup, init_gpu_resource,
        render_asset::{PrepareAssetError, RenderAsset, RenderAssetPlugin},
        render_resource::*,
    },
};

#[derive(Component, Reflect, Debug, Clone)]
#[reflect(Component)]
pub struct CornPipeline(pub Handle<CornPipelineConfig>);
impl AsAssetId for CornPipeline {
    type Asset = CornPipelineConfig;
    fn as_asset_id(&self) -> AssetId<Self::Asset> {
        self.0.id()
    }
}

/// Structural choices shared by any number of fields. Changes apply at runtime.
#[derive(Asset, Reflect, Debug, Clone, PartialEq, Eq, Hash, Default)]
#[reflect(Clone)]
pub struct CornPipelineConfig {
    /// Method used to generate instances
    pub generator: CornGenerator,
    /// Backend used for Instance generation
    pub generation_backend: GenerationBackend,
    /// Data path used by the render code
    pub draw_mode: CornDrawMode,
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Reflect)]
pub enum CornGenerator {
    /// Instances are generated once and stored in an instance buffer
    #[default]
    PreGenerated,
    /// Instances are generated per frame in a prepass compute shader
    ProceduralPrepass,
    /// TODO: vertex-stage generation is not implemented. Fields selecting this mode are invalid.
    ProceduralVertex,
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Reflect)]
pub enum GenerationBackend {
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
    /// Chooses best supported option, Gpu multi, Gpu non multi, Cpu async, Cpu non async
    #[default]
    Auto,
    /// Run prepasses on the cpu and upload data to gpu per frame.
    Cpu {
        /// Whether the prepass should be asynchronous across potentially multiple frames.
        run_async: bool,
    },
    /// Do work on the gpu
    Gpu {
        /// Whether to use multi_draw_indirect as opposed to individual_draw_indirect
        multi_draw: bool,
    },
}

impl RenderAsset for CornPipelineConfig {
    type SourceAsset = Self;
    type Param = ();
    fn prepare_asset(
        source_asset: Self::SourceAsset,
        _: AssetId<Self::SourceAsset>,
        _: &mut bevy::ecs::system::SystemParamItem<Self::Param>,
        _: Option<&Self>,
    ) -> Result<Self, PrepareAssetError<Self::SourceAsset>> {
        Ok(source_asset)
    }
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
    DrawMaterial
}
impl CornLayout{
    pub fn add_layout(&self, cache: &PipelineCache, layouts: &mut HashMap<Self, BindGroupLayout>){
        let layout = match self{
            Self::Generate => GENERATE_SHADER.get_bindgroup_layout(cache),
            Self::Cull => CULL_SHADER.get_bindgroup_layout(cache),
            Self::Scan => SCAN_SHADER.get_bindgroup_layout(cache),
            Self::DrawMaterial => cache.get_bind_group_layout(&draw_material_layout())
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
    mesh_layout: BindGroupLayoutDescriptor,
}
impl CornPipelineCache{
    fn queue_generate_pipelines(&mut self, cache: &PipelineCache, server: &AssetServer){
        self.pipelines.extend([(
            CornComputePipeline::Generate { hexagonal: true }, 
            GENERATE_SHADER.get_compute_pipelines(cache, server, ShaderDefs::Generate { hexagonal: true }.into())[0]
        ), (
            CornComputePipeline::Generate { hexagonal: false }, 
            GENERATE_SHADER.get_compute_pipelines(cache, server, ShaderDefs::Generate { hexagonal: false }.into())[0]
        )].into_iter());
    }
    fn queue_compact_pipelines(&mut self, cache: &PipelineCache, server: &AssetServer){
        let cull_pipelines = CULL_SHADER.get_compute_pipelines(cache, server, vec![]);
        let scan_pipeline = SCAN_SHADER.get_compute_pipelines(cache, server, vec![])[0];
        self.pipelines.extend([
            (CornComputePipeline::Vote, cull_pipelines[0]),
            (CornComputePipeline::Finalize, cull_pipelines[1]),
            (CornComputePipeline::Compact, cull_pipelines[2]),
            (CornComputePipeline::Scan, scan_pipeline),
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
    pub fn mesh_layout(&self) -> &BindGroupLayoutDescriptor {&self.mesh_layout}
}
impl FromWorld for CornPipelineCache {
    fn from_world(world: &mut World) -> Self {
        world.init_resource::<SystemFeatures>();
        let server = world.resource::<AssetServer>();
        let cache = world.resource::<PipelineCache>();
        let features = world.resource::<SystemFeatures>();

        let mut corn_cache = Self{
            layouts: HashMap::with_capacity(4),
            pipelines: HashMap::with_capacity(6),
            mesh_pipeline: world.resource::<MeshPipeline>().clone(),
            mesh_layout: draw_mesh_layout(&world.resource::<MeshPipeline>().mesh_layouts.model_only),
            draw_shader: draw_shader(server),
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
            cache.get_bind_group_layout(&draw_material_layout())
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
        draw_pipeline(
            &self.mesh_pipeline,
            key,
            layout,
            self.mesh_layout.clone(),
            self.draw_shader.clone(),
        )
    }
}

pub fn install(app: &mut App) {
    app.register_type::<CornPipeline>()
        .register_type::<CornPipelineConfig>()
        .init_asset::<CornPipelineConfig>()
        .register_asset_reflect::<CornPipelineConfig>()
        .add_plugins(RenderAssetPlugin::<CornPipelineConfig>::default())
        .sub_app_mut(RenderApp)
        .init_resource::<SpecializedMeshPipelines<CornPipelineCache>>()
        .add_systems(
            RenderStartup,
            init_gpu_resource::<CornPipelineCache>.after(MeshPipelineSystems),
        );
}
