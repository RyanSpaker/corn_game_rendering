//! Opt-in depth-only shadows reusing the main camera's compaction and LODs.
use bevy::{
    asset::load_embedded_asset,
    camera::visibility::RenderLayers,
    mesh::MeshVertexBufferLayoutRef,
    pbr::{
        LightKeyCache, MeshPipeline, MeshPipelineKey, PrepassPipeline, SetPrepassViewBindGroup,
        SetPrepassViewEmptyBindGroup, Shadow, ShadowBatchSetKey, ShadowBinKey, ShadowView,
    },
    prelude::*,
    render::{
        Extract, ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems,
        init_gpu_resource,
        mesh::{RenderMesh, allocator::MeshAllocator},
        render_asset::RenderAssets,
        render_phase::*,
        render_resource::*,
        sync_world::{MainEntity, RenderEntity},
        view::ExtractedView,
    },
};

use crate::{
    extract::{ExtractedCornField, InvalidCornField},
    field::CornField,
    material::PreparedCornMaterial,
    render::{DrawCornField, SetCornMeshBindGroup},
    shaders::{get_instance_layout, get_mesh_layout},
};

#[derive(Component)]
struct CornShadowVisibility {
    visible: bool,
    layers: RenderLayers,
}

fn extract_shadow_visibility(
    mut commands: Commands,
    fields: Extract<
        Query<(RenderEntity, &InheritedVisibility, Option<&RenderLayers>), With<CornField>>,
    >,
) {
    for (entity, visibility, layers) in &fields {
        commands.entity(entity).insert(CornShadowVisibility {
            visible: visibility.get(),
            layers: layers.cloned().unwrap_or_default(),
        });
    }
}

#[derive(Resource)]
struct CornShadowPipeline {
    mesh: MeshPipeline,
    prepass: PrepassPipeline,
    shader: Handle<Shader>,
}

impl FromWorld for CornShadowPipeline {
    fn from_world(world: &mut World) -> Self {
        Self {
            mesh: world.resource::<MeshPipeline>().clone(),
            prepass: world.resource::<PrepassPipeline>().clone(),
            shader: load_embedded_asset!(world.resource::<AssetServer>(), "shaders/shadow.wesl"),
        }
    }
}

impl SpecializedMeshPipeline for CornShadowPipeline {
    type Key = MeshPipelineKey;

    fn specialize(
        &self,
        key: Self::Key,
        layout: &MeshVertexBufferLayoutRef,
    ) -> Result<RenderPipelineDescriptor, SpecializedMeshPipelineError> {
        // Preserve Bevy's mesh-buffer shader definitions, including uniform-array fallbacks.
        let mut descriptor = self.mesh.specialize(key, layout)?;
        let directional = key.contains(MeshPipelineKey::UNCLIPPED_DEPTH_ORTHO);
        let emulate_depth_clamp = directional && !self.prepass.depth_clip_control_supported;
        descriptor.label = Some("corn::shadow::pipeline".into());
        descriptor.layout = vec![
            self.prepass.view_layout_no_motion_vectors.clone(),
            self.prepass.empty_layout.clone(),
            get_mesh_layout(&self.mesh),
        ];
        descriptor.vertex.shader = self.shader.clone();
        descriptor.vertex.entry_point = Some("vertex".into());
        descriptor.vertex.buffers = vec![
            layout
                .0
                .get_layout(&[Mesh::ATTRIBUTE_POSITION.at_shader_location(0)])?,
            get_instance_layout(),
        ];
        descriptor.vertex.shader_defs.retain(|def| {
            !matches!(def,
                bevy::shader::ShaderDefVal::Bool(name, _) if name == "SKINNED"
            )
        });
        descriptor
            .vertex
            .shader_defs
            .push("PREPASS_PIPELINE".into());
        if emulate_depth_clamp {
            descriptor
                .vertex
                .shader_defs
                .push("UNCLIPPED_DEPTH_ORTHO_EMULATION".into());
        }
        descriptor.fragment = emulate_depth_clamp.then(|| FragmentState {
            shader: self.shader.clone(),
            shader_defs: descriptor.vertex.shader_defs.clone(),
            entry_point: Some("fragment".into()),
            targets: vec![],
            ..default()
        });
        descriptor.primitive.cull_mode = None;
        descriptor.primitive.unclipped_depth = directional && !emulate_depth_clamp;
        Ok(descriptor)
    }
}

type DrawCornShadow = (
    SetItemPipeline,
    SetPrepassViewBindGroup<0>,
    SetPrepassViewEmptyBindGroup<1>,
    SetCornMeshBindGroup<2>,
    DrawCornField<ExtractedCornField>,
);

fn queue_corn_shadows(
    views: Query<(&ExtractedView, &RenderLayers), With<ShadowView>>,
    fields: Query<
        (
            Entity,
            &MainEntity,
            &ExtractedCornField,
            &CornShadowVisibility,
        ),
        Without<InvalidCornField>,
    >,
    materials: Res<RenderAssets<PreparedCornMaterial>>,
    meshes: Res<RenderAssets<RenderMesh>>,
    mesh_allocator: Res<MeshAllocator>,
    light_keys: Res<LightKeyCache>,
    pipeline: Res<CornShadowPipeline>,
    pipeline_cache: Res<PipelineCache>,
    mut specialized: ResMut<SpecializedMeshPipelines<CornShadowPipeline>>,
    mut phases: ResMut<ViewBinnedRenderPhases<Shadow>>,
    draw_functions: Res<DrawFunctions<Shadow>>,
) {
    let draw_function = draw_functions.read().id::<DrawCornShadow>();
    for (view, layers) in &views {
        let Some(phase) = phases.get_mut(&view.retained_view_entity) else {
            continue;
        };
        // Requeue this small opt-in set each frame so material/visibility changes take effect.
        // Leave retained PBR entries in the shared shadow phase alone.
        let previous: Vec<_> = phase
            .non_mesh_items
            .iter()
            .filter(|((key, _), _)| key.draw_function == draw_function)
            .flat_map(|(_, bin)| bin.entities.keys().copied())
            .collect();
        for entity in previous {
            phase.remove(entity);
        }
        let Some(light_key) = light_keys.get(&view.retained_view_entity) else {
            continue;
        };
        for (entity, main, field, visibility) in &fields {
            if !visibility.visible || !layers.intersects(&visibility.layers) || field.draw.is_none()
            {
                continue;
            }
            let Some(material) = materials.get(field.material) else {
                continue;
            };
            if !material.source.cast_shadows {
                continue;
            }
            let Some(mesh) = meshes.get(field.mesh) else {
                continue;
            };
            let Some(slabs) = mesh_allocator.mesh_slabs(&field.mesh) else {
                continue;
            };
            let key = *light_key | MeshPipelineKey::from_bits_retain(mesh.key_bits.bits());
            let pipeline_id =
                match specialized.specialize(&pipeline_cache, &pipeline, key, &mesh.layout) {
                    Ok(id) => id,
                    Err(error) => {
                        error!("Failed to specialize corn shadow pipeline: {error}");
                        continue;
                    }
                };
            phase.add(
                ShadowBatchSetKey {
                    pipeline: pipeline_id,
                    draw_function,
                    material_bind_group_index: None,
                    slabs,
                },
                ShadowBinKey {
                    asset_id: field.model.untyped(),
                },
                (entity, *main),
                InputUniformIndex::default(),
                BinnedRenderPhaseType::NonMesh,
            );
        }
    }
}

pub(crate) fn install(app: &mut App) {
    app.sub_app_mut(RenderApp)
        .init_resource::<SpecializedMeshPipelines<CornShadowPipeline>>()
        .add_render_command::<Shadow, DrawCornShadow>()
        .add_systems(ExtractSchedule, extract_shadow_visibility)
        .add_systems(
            RenderStartup,
            init_gpu_resource::<CornShadowPipeline>.after(bevy::pbr::init_prepass_pipeline),
        )
        .add_systems(
            Render,
            queue_corn_shadows
                .in_set(RenderSystems::QueueMeshes)
                .after(bevy::pbr::queue_shadows),
        );
}
