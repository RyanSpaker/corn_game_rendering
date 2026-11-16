//! Corn Rendering Pipeline
use bevy::{
    asset::AsAssetId, prelude::*, 
    render::render_asset::{PrepareAssetError, RenderAsset, RenderAssetPlugin}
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

pub fn install(app: &mut App) {
    app.register_type::<CornPipeline>()
        .register_type::<CornPipelineConfig>()
        .init_asset::<CornPipelineConfig>()
        .register_asset_reflect::<CornPipelineConfig>()
        .add_plugins(RenderAssetPlugin::<CornPipelineConfig>::default());
}
