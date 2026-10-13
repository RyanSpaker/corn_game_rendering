use crate::field::{CornBackend, CornLayout};
use bevy::{
    mesh::{MeshVertexBufferLayoutRef, VertexBufferLayout},
    prelude::*,
    render::{
        render_resource::*,
        renderer::{RenderAdapter, RenderDevice},
    },
};

pub(super) const WORKGROUP: u32 = 128;
#[derive(Resource)]
pub(super) struct CornPipelines {
    pub generation_layout: BindGroupLayoutDescriptor,
    pub cull_layout: BindGroupLayoutDescriptor,
    pub scan_layout: BindGroupLayoutDescriptor,
    pub draw_layout: BindGroupLayoutDescriptor,
    pub generate: [CachedComputePipelineId; 2],
    pub cull: [CachedComputePipelineId; 3],
    pub scan: [CachedComputePipelineId; 2],
    pub draw_shader: Handle<Shader>,
    pub gpu_supported: bool,
}
fn layout(
    label: &'static str,
    stage: ShaderStages,
    types: &[BufferBindingType],
) -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor::new(
        label,
        &types
            .iter()
            .enumerate()
            .map(|(i, ty)| BindGroupLayoutEntry {
                binding: i as u32,
                visibility: stage,
                ty: BindingType::Buffer {
                    ty: *ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect::<Vec<_>>(),
    )
}
impl FromWorld for CornPipelines {
    fn from_world(world: &mut World) -> Self {
        let device = world.resource::<RenderDevice>();
        let adapter = world.resource::<RenderAdapter>();
        let limits = device.limits();
        let gpu_supported = adapter
            .get_downlevel_capabilities()
            .flags
            .contains(DownlevelFlags::COMPUTE_SHADERS | DownlevelFlags::INDIRECT_EXECUTION)
            && device
                .features()
                .contains(bevy::render::settings::WgpuFeatures::INDIRECT_FIRST_INSTANCE)
            && limits.max_storage_buffers_per_shader_stage >= 8
            && limits.max_compute_workgroup_size_x >= WORKGROUP
            && limits.max_compute_invocations_per_workgroup >= WORKGROUP
            && limits.max_compute_workgroup_storage_size >= WORKGROUP * 4;
        let ro = BufferBindingType::Storage { read_only: true };
        let rw = BufferBindingType::Storage { read_only: false };
        let uniform = BufferBindingType::Uniform;
        let generation_layout = layout("corn generation", ShaderStages::COMPUTE, &[uniform, rw]);
        let cull_layout = layout(
            "corn vote/compact",
            ShaderStages::COMPUTE,
            &[uniform, ro, rw, rw, rw, rw, rw, rw, ro],
        );
        let scan_layout = layout(
            "corn hierarchical scan",
            ShaderStages::COMPUTE,
            &[uniform, ro, rw, rw],
        );
        let draw_layout = layout("corn draw", ShaderStages::VERTEX_FRAGMENT, &[uniform]);
        let server = world.resource::<AssetServer>();
        let gen_shader = server.load("embedded://corn_game_rendering/shaders/generate.wgsl");
        let cull_shader = server.load("embedded://corn_game_rendering/shaders/cull.wgsl");
        let scan_shader = server.load("embedded://corn_game_rendering/shaders/scan.wgsl");
        let draw_shader = server.load("embedded://corn_game_rendering/shaders/draw.wgsl");
        let cache = world.resource::<PipelineCache>();
        let queue = |label: &'static str,
                     shader: &Handle<Shader>,
                     layout: &BindGroupLayoutDescriptor,
                     entry: &'static str,
                     defs| {
            if !gpu_supported {
                return CachedComputePipelineId::INVALID;
            }
            cache.queue_compute_pipeline(ComputePipelineDescriptor {
                label: Some(label.into()),
                layout: vec![layout.clone()],
                shader: shader.clone(),
                shader_defs: defs,
                entry_point: Some(entry.into()),
                zero_initialize_workgroup_memory: true,
                ..default()
            })
        };
        let generate = [
            queue(
                "corn rectangular generation",
                &gen_shader,
                &generation_layout,
                "generate",
                vec![],
            ),
            queue(
                "corn hexagonal generation",
                &gen_shader,
                &generation_layout,
                "generate",
                vec!["HEXAGONAL".into()],
            ),
        ];
        let cull = ["vote", "finalize", "compact"]
            .map(|entry| queue("corn culling", &cull_shader, &cull_layout, entry, vec![]));
        let scan = ["scan", "add_offsets"]
            .map(|entry| queue("corn scan", &scan_shader, &scan_layout, entry, vec![]));
        info!(
            "Corn renderer: GPU scan available={gpu_supported}; adapter={}",
            adapter.get_info().name
        );
        Self {
            generation_layout,
            cull_layout,
            scan_layout,
            draw_layout,
            generate,
            cull,
            scan,
            draw_shader,
            gpu_supported,
        }
    }
}
impl CornPipelines {
    pub fn use_gpu(&self, backend: CornBackend) -> bool {
        self.gpu_supported && backend != CornBackend::Cpu
    }
    pub fn generation_id(&self, layout: CornLayout) -> CachedComputePipelineId {
        self.generate[usize::from(layout == CornLayout::Hexagonal)]
    }
    pub fn ready(&self, cache: &PipelineCache) -> bool {
        self.cull
            .iter()
            .chain(&self.scan)
            .all(|id| cache.get_compute_pipeline(*id).is_some())
    }
}

#[derive(Resource)]
pub(super) struct CornDrawPipeline {
    pub shader: Handle<Shader>,
    pub layout: BindGroupLayoutDescriptor,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct DrawKey {
    pub format: TextureFormat,
    pub samples: u32,
}
impl SpecializedMeshPipeline for CornDrawPipeline {
    type Key = DrawKey;
    fn specialize(
        &self,
        key: Self::Key,
        layout: &MeshVertexBufferLayoutRef,
    ) -> Result<RenderPipelineDescriptor, SpecializedMeshPipelineError> {
        let vertices = layout
            .0
            .get_layout(&[Mesh::ATTRIBUTE_POSITION.at_shader_location(0)])?;
        let instances = VertexBufferLayout {
            array_stride: 32,
            step_mode: VertexStepMode::Instance,
            attributes: vec![
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: 0,
                    shader_location: 1,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x2,
                    offset: 16,
                    shader_location: 2,
                },
                VertexAttribute {
                    format: VertexFormat::Uint32,
                    offset: 28,
                    shader_location: 3,
                },
            ],
        };
        Ok(RenderPipelineDescriptor {
            label: Some("corn stage one draw".into()),
            layout: vec![self.layout.clone()],
            vertex: VertexState {
                shader: self.shader.clone(),
                entry_point: Some("vertex".into()),
                buffers: vec![vertices, instances],
                ..default()
            },
            fragment: Some(FragmentState {
                shader: self.shader.clone(),
                entry_point: Some("fragment".into()),
                targets: vec![Some(ColorTargetState {
                    format: key.format,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                ..default()
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                cull_mode: None,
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
                count: key.samples,
                ..default()
            },
            zero_initialize_workgroup_memory: true,
            ..default()
        })
    }
}
