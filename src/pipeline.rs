//! Corn Rendering Pipeline
use bevy::{
    asset::AsAssetId, core_pipeline::core_3d::CORE_3D_DEPTH_FORMAT, mesh::{MeshVertexBufferLayoutRef, VertexBufferLayout}, pbr::MeshPipelineKey, prelude::*, render::{
        GpuResourceAppExt, RenderApp, render_asset::{PrepareAssetError, RenderAsset}, render_resource::*, renderer::{RenderAdapter, RenderDevice},
    },
};

use crate::{
    data::{CornData, shaders::*}, validation::ValidatedRenderAssetPlugin,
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
    /// Instances are generated in the Vertex Stage and culled by sending vertices out of the frustum.
    ProceduralVertex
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
    Cpu{
        /// Whether the prepass should be asynchronous across potentially multiple frames.
        run_async: bool
    },
    /// Do work on the gpu
    Gpu{
        /// Whether to use multi_draw_indirect as opposed to individual_draw_indirect
        multi_draw: bool
    }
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
    pub vertex_generate: bool,
    pub instance_debug: bool
}

#[derive(Resource)]
pub struct CornPipelineCache {
    pub generate_layout: BindGroupLayout,
    pub cull_layout: BindGroupLayout,
    pub scan_layout: BindGroupLayout,

    pub view_layout: BindGroupLayoutDescriptor,
    pub mesh_layout: BindGroupLayoutDescriptor,

    pub draw_shader: Handle<Shader>,

    pub generate_pipelines: [CachedComputePipelineId; 2],
    pub cull_pipelines: [CachedComputePipelineId; 3],
    pub scan_pipelines: CachedComputePipelineId,
}
impl FromWorld for CornPipelineCache {
    fn from_world(world: &mut World) -> Self {
        let server = world.resource::<AssetServer>();
        let cache = world.resource::<PipelineCache>();
        let limits = world.resource::<RenderDevice>().limits();
        let adapter = world.resource::<RenderAdapter>();
        let compute = adapter
            .get_downlevel_capabilities()
            .flags
            .contains(DownlevelFlags::COMPUTE_SHADERS)
            && limits.max_storage_buffers_per_shader_stage >= 1
            && limits.max_compute_invocations_per_workgroup >= 128
            && limits.max_compute_workgroup_size_x >= 128;
        let compact = compute
            && limits.max_storage_buffers_per_shader_stage >= 8
            && limits.max_compute_workgroup_storage_size >= 1024;
        Self {
            generate_layout: cache.get_bind_group_layout(&if compute {
                GENERATE_SHADER.get_layout_desc()
            } else {
                BindGroupLayoutDescriptor::new("corn compute unavailable", &[])
            }),
            cull_layout: cache.get_bind_group_layout(&if compact {
                CULL_SHADER.get_layout_desc()
            } else {
                BindGroupLayoutDescriptor::new("corn compute unavailable", &[])
            }),
            scan_layout: cache.get_bind_group_layout(&if compact {
                SCAN_SHADER.get_layout_desc()
            } else {
                BindGroupLayoutDescriptor::new("corn compute unavailable", &[])
            }),
            
            mesh_layout: BindGroupLayoutDescriptor::new(
                "corn_mesh",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::VERTEX,
                    (
                        GpuArrayBuffer::<MeshUniform>::binding_layout(&limits),
                        uniform_buffer::<crate::data::DrawFieldUniform>(false),
                    ),
                ),
            ),
            draw_shader: bevy::asset::load_embedded_asset!(server, "shaders/draw.wesl"),
            generate_pipelines: [true, false].map(|hexagonal| {
                if compute {
                    GENERATE_SHADER.get_compute_pipelines(
                        cache,
                        server,
                        ShaderDefs::Generate { hexagonal }.into(),
                    )[0]
                } else {
                    CachedComputePipelineId::INVALID
                }
            }),
            cull_pipelines: if compact {
                CULL_SHADER.get_compute_pipelines(cache, server, vec![])
            } else {
                [CachedComputePipelineId::INVALID; 3]
            },
            scan_pipelines: if compact {
                SCAN_SHADER.get_compute_pipelines(cache, server, vec![])[0]
            } else {
                CachedComputePipelineId::INVALID
            },
        }
    }
}
impl SpecializedMeshPipeline for CornPipelineCache {
    type Key = DrawKey;
    fn specialize(
        &self,
        key: DrawKey,
        layout: &MeshVertexBufferLayoutRef,
    ) -> Result<RenderPipelineDescriptor, SpecializedMeshPipelineError> {
        let DrawKey { mesh_key, lod_debug, wireframe, vertex_generate, instance_debug } = key;
        let defs = ShaderDefs::Draw { lod_debug, vertex_generate, instance_debug };
        let mesh_buffer_layout = DRAW_SHADER.get_mesh_buffer_layout(layout)?;
        Ok(DRAW_SHADER.get_render_pipeline_desc(
            self.view_layout.clone(), 
            self.mesh_layout.clone(), 
            mesh_buffer_layout, 
            self.draw_shader.clone(), 
            defs, 
            PrimitiveState {
                topology: mesh_key.primitive_topology(),
                strip_index_format: mesh_key.strip_index_format(),
                cull_mode: None,
                polygon_mode: if wireframe {
                    PolygonMode::Line
                } else {
                    PolygonMode::Fill
                },
                ..default()
            }, 
            ColorTargetState {
                format: mesh_key.target_format(),
                blend: None,
                write_mask: ColorWrites::ALL,
            }, 
            MultisampleState {
                count: mesh_key.msaa_samples(),
                ..default()
            }, 
            Some(DepthStencilState {
                format: CORE_3D_DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::GreaterEqual),
                stencil: default(),
                bias: default(),
            })
        ))
    }
}

pub fn install(app: &mut App) {
    app.register_type::<CornPipeline>()
        .register_type::<CornPipelineConfig>()
        .init_asset::<CornPipelineConfig>()
        .register_asset_reflect::<CornPipelineConfig>()
        .sub_app_mut(RenderApp)
        .init_resource::<SpecializedMeshPipelines<CornPipelineCache>>()
        .init_gpu_resource::<CornPipelineCache>();
}
