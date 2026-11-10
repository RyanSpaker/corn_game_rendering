//! Corn Rendering Pipeline
use bevy::{
    asset::AsAssetId,
    mesh::MeshVertexBufferLayoutRef,
    prelude::*,
    render::{
        GpuResourceAppExt, RenderApp,
        render_asset::{PrepareAssetError, RenderAsset},
        render_resource::*,
    },
};

use crate::{
    CornFieldError,
    data::shaders::*,
    validation::{CornValidator, ValidatedRenderAssetPlugin},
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
    Procedural {
        /// Whether to use a prepass as opposed to generating instances in the vertex shader
        prepass: bool,
    },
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

impl CornValidator for CornPipelineConfig {
    fn internally_valid(&self) -> Result<(), crate::CornFieldError> {
        // match layout and generator
        match (self.layout, self.generator) {
            (CornLayout::None, CornGenerator::Procedural { .. })
            | (CornLayout::Rectangular, CornGenerator::Procedural { prepass: false }) => {
                return Err(CornFieldError::GeneratorLayoutMismatch);
            }
            _ => {}
        };
        // match compaction backend with draw command
        match (self.compact_backend, self.draw_mode) {
            (
                CornBackend::Cpu | CornBackend::CpuAsync,
                CornDrawMode::IndividualIndirect | CornDrawMode::MultiDraw,
            )
            | (CornBackend::Gpu, CornDrawMode::Direct) => {
                return Err(CornFieldError::CompactDrawModeMismatch);
            }
            _ => {}
        };
        Ok(())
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
    pub topology: PrimitiveTopology,
    pub strip_index_format: Option<IndexFormat>,
    pub msaa_samples: u32,
    pub target_format: TextureFormat,
    pub debug: bool,
    pub wireframe: bool,
    pub vertex_generation: bool,
    pub instance_debug: bool
}

#[derive(Resource)]
pub struct CornPipelineCache {
    pub generate_layout: BindGroupLayout,
    pub cull_layout: BindGroupLayout,
    pub scan_layout: BindGroupLayout,
    pub draw_layout: BindGroupLayout,
    pub view_layout: BindGroupLayoutDescriptor,
    pub mesh_layout: BindGroupLayoutDescriptor,
    pub draw_shader: Handle<Shader>,
    pub generate_pipelines: [CachedComputePipelineId; 2],
    pub cull_pipelines: [CachedComputePipelineId; 3],
    pub scan_pipelines: CachedComputePipelineId,
}
impl FromWorld for CornPipelineCache {
    fn from_world(world: &mut World) -> Self {
        use bevy::material::bind_group_layout_entries::{
            BindGroupLayoutEntries, binding_types::uniform_buffer,
        };
        use bevy::pbr::MeshUniform;
        use bevy::render::{renderer::RenderDevice, view::ViewUniform};
        let server = world.resource::<AssetServer>();
        let cache = world.resource::<PipelineCache>();
        let limits = world.resource::<RenderDevice>().limits();
        let adapter = world.resource::<bevy::render::renderer::RenderAdapter>();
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
            draw_layout: DRAW_SHADER.get_bindgroup_layout(cache),
            view_layout: BindGroupLayoutDescriptor::new(
                "corn_view",
                &BindGroupLayoutEntries::single(
                    ShaderStages::VERTEX,
                    uniform_buffer::<ViewUniform>(true),
                ),
            ),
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
        use bevy::mesh::{VertexBufferLayout, VertexFormat};
        let defs = vec![
            bevy::shader::ShaderDefVal::Bool("DEBUG_LOD_COLORS".into(), key.debug),
            bevy::shader::ShaderDefVal::Bool("VERTEX_GENERATION".into(), key.vertex_generation),
            bevy::shader::ShaderDefVal::Bool("DEBUG_INSTANCE_COLORS".into(), key.instance_debug),
        ];
        let instances = VertexBufferLayout {
            array_stride: crate::data::CornData::BYTES,
            step_mode: VertexStepMode::Instance,
            attributes: [
                (VertexFormat::Float32x3, 0),
                (VertexFormat::Float32, 12),
                (VertexFormat::Float32x2, 16),
                (VertexFormat::Uint32, 24),
                (VertexFormat::Uint32, 28),
            ]
            .into_iter()
            .enumerate()
            .map(|(i, (format, offset))| VertexAttribute {
                format,
                offset,
                shader_location: i as u32 + 1,
            })
            .collect(),
        };
        Ok(RenderPipelineDescriptor {
            label: Some("corn_draw".into()),
            layout: vec![
                self.view_layout.clone(),
                self.mesh_layout.clone(),
                DRAW_SHADER.get_layout_desc(),
            ],
            vertex: VertexState {
                shader: self.draw_shader.clone(),
                shader_defs: defs.clone(),
                entry_point: Some("vertex".into()),
                buffers: vec![
                    layout
                        .0
                        .get_layout(&[Mesh::ATTRIBUTE_POSITION.at_shader_location(0)])?,
                    instances,
                ],
            },
            primitive: PrimitiveState {
                topology: key.topology,
                strip_index_format: key.strip_index_format,
                cull_mode: None,
                polygon_mode: if key.wireframe {
                    PolygonMode::Line
                } else {
                    PolygonMode::Fill
                },
                ..default()
            },
            depth_stencil: Some(DepthStencilState {
                format: bevy::core_pipeline::core_3d::CORE_3D_DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::GreaterEqual),
                stencil: default(),
                bias: default(),
            }),
            multisample: MultisampleState {
                count: key.msaa_samples,
                ..default()
            },
            fragment: Some(FragmentState {
                shader: self.draw_shader.clone(),
                shader_defs: defs,
                entry_point: Some("fragment".into()),
                targets: vec![Some(ColorTargetState {
                    format: key.target_format,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
            }),
            ..default()
        })
    }
}

pub fn install(app: &mut App) {
    app.register_type::<CornPipeline>()
        .register_type::<CornPipelineConfig>()
        .init_asset::<CornPipelineConfig>()
        .register_asset_reflect::<CornPipelineConfig>()
        .add_plugins(ValidatedRenderAssetPlugin::<CornPipelineConfig>::default())
        .sub_app_mut(RenderApp)
        .init_resource::<SpecializedMeshPipelines<CornPipelineCache>>()
        .init_gpu_resource::<CornPipelineCache>();
}
