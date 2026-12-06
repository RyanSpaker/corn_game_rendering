//! Changed-field extraction and ownership of field inputs and source buffers.
use crate::{
    CornFieldError, algorithms::generate::{FieldBase, PathCarver, ShapeCarver, generate_instances}, 
    asset::{CornAsset, CornModel}, field::{CornField, FieldSpacing, LoadedFieldDescView}, 
    material::{CornMaterial, CornMaterialHandle}, pipeline::{CornDrawMode, CornGenerator, CornPipelineConfig, GenerationBackend}, 
    render::{CornDrawInvocation, CornRenderContext, CornRenderDecider}, 
    shaders::{CornLayout, CornPipelineCache}, uniforms::{CornData, GenerationUniform}, 
    util::validation::{Requirement, SystemFeatures}, resource_allocator::*,
};
use bevy::{
    asset::AssetEventSystems, ecs::{entity::EntityHashSet, lifecycle::HookContext, query::ROQueryItem, system::{SystemParamItem, lifetimeless::{Read, SRes}}, world::DeferredWorld}, pbr::{MeshTransforms, MeshUniform}, prelude::*, render::{
        Extract, RenderApp, camera::{DirtySpecializationSystems, DirtySpecializations}, 
        mesh::{RenderMesh, RenderMeshBufferInfo, allocator::MeshAllocator}, 
        render_asset::RenderAssets, render_resource::{BindGroup, BufferSlice, BufferUsages, GpuArrayBufferIndex, IndexFormat}, 
        renderer::RenderDevice, sync_world::{MainEntity, RenderEntity},
    }, tasks::{AsyncComputeTaskPool, Task, block_on}, transform::TransformSystems,
};
use std::sync::Arc;

/*
    Requirements:
    - Code does not panic due to invalid operations or unsupported features
    - Instance data is not recreated on changes that don't influence generation (ex: color)
    - Render invalidation with valid corn generation should allow generation while disabling rendering.
    - Low frame cost
    - Async generation started in extract, polled later in render schedule

    - Instance Data knows its resolved type, its data, and a revision for the field that it generated from. On field change, the InstanceData is recreated (maybe hash parameters?)
    - On pipeline change, instance data is only recreated if its resolved type changes.
*/

pub type ChangedFieldFilter = (
    With<CornField>, With<CornMaterialHandle>, With<CornPipelineConfig>, With<CornModel>,
    Or<(
        Changed<CornField>, Changed<CornPipelineConfig>,
        Changed<CornMaterialHandle>, AssetChanged<CornMaterialHandle>,
        Changed<CornModel>, AssetChanged<CornModel>,
    )>,
);

pub struct CornGenerationConfig{
    pub gpu: bool,
    pub cpu_async: bool,
    
}

// #[derive(Clone, Copy, Debug, PartialEq, Eq)]
// pub struct ResolvedCornConfig {
//     generation: GenerationMethod
// }
// fn resolve(field: &CornField, config: &CornPipelineConfig, features: &SystemFeatures) -> ResolvedCornConfig {
    
//     let gpu_generation = features.gpu_generation
//         && !matches!(
//             config.generation_backend,
//             GenerationBackend::CpuBlocking | GenerationBackend::CpuAsync
//         );
//     let gpu_compaction = features.gpu_compaction
//         && features
//             .is_supported([Requirement::IndirectDraw, Requirement::CustomFirstInstance].iter())
//         && !matches!(config.draw_mode, CornDrawMode::Cpu { .. });
//     let async_compaction = match config.draw_mode {
//         CornDrawMode::Cpu { block } => !block,
//         _ => !gpu_compaction,
//     };
//     ResolvedCornConfig {
//         gpu_generation,
//         async_generation: config.generation_backend == GenerationBackend::CpuAsync,
//         gpu_compaction,
//         async_compaction,
//         draw_mode: if gpu_compaction {
//             CornDrawMode::Gpu {
//                 multi_draw: features.is_supported([Requirement::MultiDraw].iter())
//                     && !matches!(config.draw_mode, CornDrawMode::Gpu { multi_draw: false }),
//             }
//         } else {
//             CornDrawMode::Cpu {
//                 block: !async_compaction,
//             }
//         },
//     }
// }

/// Only draw metadata survives extraction. Descriptions and manual input stay in
/// the main world; task snapshots and deferred uploads own their temporary data.
#[derive(Component)]
#[component(on_remove = remove_field_resources)]
pub struct ExtractedCornField {
    pub model: AssetId<CornAsset>,
    pub mesh: AssetId<Mesh>,
    pub material: AssetId<CornMaterial>,
    // pub resolved: ResolvedCornConfig,
    pub mesh_transforms: MeshTransforms,
    pub radius: f32,
    /// Changes to material/model data must also invalidate CPU compaction caches.
    pub(crate) revision: u64,
}

// Logic to resolve the correct render info from a CornField entity and world resources.
pub struct CornDrawContext<'w>{
    field: &'w ExtractedCornField,
    meshes: &'w RenderAssets<RenderMesh>,
    mesh_allocator: &'w MeshAllocator
}
impl CornRenderDecider for ExtractedCornField{
    type Context<'w> = CornDrawContext<'w>;
    type Param = (
        SRes<RenderAssets<RenderMesh>>,
        SRes<MeshAllocator>,
    );
    type ViewQuery = ();
    type ItemQuery = Read<ExtractedCornField>;

    /// Makes the context struct
    fn build_context<'w>(
        (meshes, mesh_allocator): SystemParamItem<'w, '_, Self::Param>,
        _: ROQueryItem<'w, '_, Self::ViewQuery>, 
        field: ROQueryItem<'w, '_, Self::ItemQuery>
    ) -> CornDrawContext<'w>{
        CornDrawContext{
            field,
            meshes: meshes.into_inner(),
            mesh_allocator: mesh_allocator.into_inner()
        }
    }
}
impl<'w> CornRenderContext<'w> for CornDrawContext<'w>{
    /// Returns whether this field uses an instance buffer when drawing
    fn uses_instance_buffer(&self) -> bool{todo!();}
    /// Finds the instance buffer used for rendering. Returns None if not ready, or not used.
    fn get_instance_buffer(&self) -> Option<BufferSlice<'w>>{todo!();}
    /// Builds the draw invocation using the fields config and relevant components/resources
    fn get_draw_invocation(&self) -> Option<CornDrawInvocation<'w>>{todo!();}
    /// Gets the vertex and index buffers and the index_format, returning None if not ready
    fn get_mesh_buffers(&self) -> Option<(BufferSlice<'w>, BufferSlice<'w>, IndexFormat)>{
        let mesh = self.meshes.get(self.field.mesh)?;
        let vertex = self.mesh_allocator.mesh_vertex_slice(&self.field.mesh)?.buffer.slice(..);
        let index = self.mesh_allocator.mesh_index_slice(&self.field.mesh)?.buffer.slice(..);
        let RenderMeshBufferInfo::Indexed {index_format, ..} = mesh.buffer_info else {return None;};
        Some((vertex, index, index_format))
    }
}

#[derive(Component, Debug)]
pub struct InvalidCornField(pub CornFieldError);

/// Common field buffers, independent of the way the source is produced.
#[derive(Component)]
#[component(on_discard = release_stored_field)]
pub struct StoredCornField {
    pub source: CornResourceId,
    /// Candidate capacity until generation finishes, then the actual length.
    pub count: u32,
    pub generated: bool,
    pub(crate) revision: u64,
    pub(crate) draw_uniform: CornResourceId,
    pub(crate) draw_bindgroup: Option<BindGroup>,
    pub(crate) mesh_index: Option<GpuArrayBufferIndex<MeshUniform>>,
}

/// Retained only by fields using CPU compaction.
#[derive(Component)]
pub struct CpuCornInstances(pub Arc<Vec<CornData>>);

#[derive(Component)]
pub struct CornGenerationTask(pub Task<Vec<CornData>>);

#[derive(Component)]
#[component(on_discard = release_gpu_generation)]
pub struct GpuCornGeneration {
    pub(crate) uniform: CornResourceId,
    pub(crate) bindgroup: CornResourceId,
    pub(crate) hexagonal: bool,
}

#[derive(Component)]
pub(crate) struct ProceduralCornField;

/// Retry dependency resolution without copying unresolved descriptions.
#[derive(Component)]
struct PendingCornField;

fn remove_field_resources(mut world: DeferredWorld, context: HookContext) {
    world.commands().entity(context.entity).remove::<(
        StoredCornField,
        CpuCornInstances,
        CornGenerationTask,
        GpuCornGeneration,
        ProceduralCornField,
        PendingCornField,
        InvalidCornField,
    )>();
}
fn release_stored_field(mut world: DeferredWorld, context: HookContext) {
    let stored = world.get::<StoredCornField>(context.entity).unwrap();
    let buffers = [stored.source, stored.draw_uniform];
    let mut allocator = world.resource_mut::<CornResourceAllocator>();
    for buffer in buffers {
        allocator.deallocate_buffer(&buffer);
    }
}
fn release_gpu_generation(mut world: DeferredWorld, context: HookContext) {
    let generation = world.get::<GpuCornGeneration>(context.entity).unwrap();
    let (uniform, bindgroup) = (generation.uniform, generation.bindgroup);
    let mut allocator = world.resource_mut::<CornResourceAllocator>();
    allocator.deallocate_bindgroup(bindgroup);
    allocator.deallocate_buffer(&uniform);
}

#[derive(Debug, Default, Resource)]
pub struct CornFieldChanges {
    pub changed: EntityHashSet,
    settings_changed: EntityHashSet,
    pub removed: EntityHashSet,
}
fn check_field_changes(
    fields: Query<Entity, ChangedFieldFilter>,
    transforms: Query<Entity, (With<CornField>, Changed<GlobalTransform>)>,
    mut changes: ResMut<CornFieldChanges>,
    mut removed_fields: RemovedComponents<CornField>,
    mut removed_materials: RemovedComponents<CornMaterialHandle>,
    mut removed_pipelines: RemovedComponents<CornPipelineConfig>,
    mut removed_models: RemovedComponents<CornModel>,
) {
    changes.changed.clear();
    changes.changed.extend(fields.iter());
    changes.settings_changed = changes.changed.clone();
    changes.changed.extend(transforms.iter());
    changes.removed.clear();
    changes.removed.extend(
        removed_fields
            .read()
            .chain(removed_materials.read())
            .chain(removed_pipelines.read())
            .chain(removed_models.read()),
    );
    // When FieldDesc gains handles, include their asset changes here and in
    // source-change detection below, alongside the existing model/material filters.
}

/// Keep GPU feature support next to the adapter. Shapes/carvers fall back to the
/// CPU until the shader ABI can represent them; generation itself stays generic.
fn gpu_generation_supported(view: &LoadedFieldDescView<'_>) -> bool {
    matches!(ShapeCarver::from_field(view), ShapeCarver::None)
        && matches!(PathCarver::from_field(view), PathCarver::None)
        && matches!(
            FieldBase::from_field(view),
            FieldBase::Empty
                | FieldBase::Singleton
                | FieldBase::Rect { .. }
                | FieldBase::HexRect { .. }
        )
}

fn source_size(count: u32, storage: bool, device: &RenderDevice) -> Result<u64, CornFieldError> {
    let size = u64::from(count.max(1)) * CornData::BYTES;
    let limits = device.limits();
    if size > limits.max_buffer_size
        || (storage && size > u64::from(limits.max_storage_buffer_binding_size))
    {
        return Err(CornFieldError::BufferLimit);
    }
    Ok(size)
}

// /// Transfer ownership to the allocator, sharing only when CPU compaction needs
// /// the same instances. Empty results keep the minimum-sized allocation.
// pub(crate) fn upload_instances(
//     entity: Entity,
//     stored: &mut StoredCornField,
//     resolved: ResolvedCornConfig,
//     data: Vec<CornData>,
//     commands: &mut Commands,
//     allocator: &mut CornResourceAllocator,
// ) {
//     if !resolved.gpu_generation {
//         if stored.count != data.len() as u32 {
//             stored.count = data.len() as u32;
//             stored.revision += 1;
//         }
//         stored.generated = true;
//     }
//     if !resolved.gpu_compaction {
//         let data = Arc::new(data);
//         if !resolved.gpu_generation && !data.is_empty() {
//             allocator.update_buffer_data(
//                 &stored.source,
//                 Box::new(SharedBufferData(Arc::clone(&data))),
//             );
//         }
//         commands.entity(entity).insert(CpuCornInstances(data));
//     } else if !data.is_empty() {
//         allocator.update_buffer_data(&stored.source, Box::new(data));
//     }
// }

// fn start_cpu_generation(
//     entity: Entity,
//     view: LoadedFieldDescView<'_>,
//     stored: &mut StoredCornField,
//     resolved: ResolvedCornConfig,
//     commands: &mut Commands,
//     allocator: &mut CornResourceAllocator,
// ) {
//     if resolved.async_generation {
//         let snapshot = view.to_owned();
//         commands
//             .entity(entity)
//             .insert(CornGenerationTask(AsyncComputeTaskPool::get().spawn(
//                 async move { generate_instances(snapshot.as_view()).await },
//             )));
//     } else {
//         let data = block_on(generate_instances(view));
//         upload_instances(entity, stored, resolved, data, commands, allocator);
//     }
// }

// fn extract_fields(
//     mut commands: Commands,
//     fields: Extract<
//         Query<(
//             RenderEntity,
//             Ref<CornField>,
//             Ref<CornPipelineConfig>,
//             &CornMaterialHandle,
//             &CornModel,
//             &GlobalTransform,
//         )>,
//     >,
//     changes: Extract<Res<CornFieldChanges>>,
//     images: Extract<Res<Assets<Image>>>,
//     models: Extract<Res<Assets<CornAsset>>>,
//     previous: Query<(
//         &ExtractedCornField,
//         Has<StoredCornField>,
//         Has<PendingCornField>,
//     )>,
//     pending: Query<&MainEntity, With<PendingCornField>>,
//     features: Res<SystemFeatures>,
//     device: Res<RenderDevice>,
//     cache: Res<CornPipelineCache>,
//     mut allocator: ResMut<CornResourceAllocator>,
//     mut dirty: ResMut<DirtySpecializations>,
//     mut revision: Local<u64>,
// ) {
//     let mut changed = changes.changed.clone();
//     changed.extend(pending.iter().map(|entity| entity.id()));
//     for main in changed {
//         let Ok((render, field, config, material, model, transform)) = fields.get(main) else {
//             continue;
//         };
//         let entity = render;
//         let old = previous.get(entity).ok();
//         let rebuild_source = old.is_none()
//             || old.is_some_and(|(_, stored, pending)| !stored || pending)
//             || field.is_changed()
//             || config.is_changed();
//         let mut resolved = resolve(&config, &features);
//         if matches!(*field, CornField::Manual(_)) {
//             resolved.gpu_generation = false;
//         }
//         // Resolve borrowed inputs before creating a task or a shader uniform.
//         let loaded = match &*field {
//             CornField::Generated(desc) if rebuild_source => desc.as_loaded_view(&images),
//             _ => None,
//         };
//         if let Some(view) = &loaded {
//             resolved.gpu_generation &= view.field.is_valid().is_ok() && gpu_generation_supported(view);
//         } else if !rebuild_source {
//             // This also preserves a description-specific GPU fallback.
//             resolved = old.unwrap().0.resolved;
//         }
//         *revision += 1;
//         commands
//             .entity(entity)
//             .insert(ExtractedCornField {
//                 model: model.0.id(),
//                 material: material.0.id(),
//                 resolved,
//                 world_from_field: transform.to_matrix(),
//                 radius: models
//                     .get(model.0.id())
//                     .map_or(0., CornAsset::sphere_radius),
//                 revision: if changes.settings_changed.contains(&main) {
//                     *revision
//                 } else {
//                     old.map_or(*revision, |(field, _, _)| field.revision)
//                 },
//             })
//             .remove::<InvalidCornField>();
//         dirty.changed_renderables.insert(MainEntity::from(main));
//         if !rebuild_source {
//             continue;
//         }
//         // Replacement cancels obsolete tasks and releases old source resources.
//         commands.entity(entity).remove::<(
//             StoredCornField,
//             CpuCornInstances,
//             CornGenerationTask,
//             GpuCornGeneration,
//             ProceduralCornField,
//             PendingCornField,
//         )>();
//         if matches!(*field, CornField::Generated(_)) && loaded.is_none() {
//             commands.entity(entity).insert(PendingCornField);
//             continue;
//         }
//         if config.generator == CornGenerator::ProceduralVertex {
//             commands.entity(entity).insert(InvalidCornField(
//                 CornFieldError::UnsupportedVertexGeneration,
//             ));
//             continue;
//         }
//         let count = match &*field {
//             CornField::Manual(data) => {
//                 u32::try_from(data.len()).map_err(|_| CornFieldError::CountOverflow)
//             }
//             CornField::Generated(_) => loaded.as_ref().unwrap().approx_instances(),
//         };
//         let count = match count {
//             Ok(count) => count,
//             Err(error) => {
//                 commands.entity(entity).insert(InvalidCornField(error));
//                 continue;
//             }
//         };
//         let storage = resolved.gpu_generation || resolved.gpu_compaction;
//         let size = match source_size(count, storage, &device) {
//             Ok(size) => size,
//             Err(error) => {
//                 commands.entity(entity).insert(InvalidCornField(error));
//                 continue;
//             }
//         };
//         let usage = BufferUsages::VERTEX
//             | if storage {
//                 BufferUsages::STORAGE
//             } else {
//                 BufferUsages::empty()
//             };
//         let mut stored = StoredCornField {
//             source: blank_buffer(&mut allocator, "corn instances", size, usage),
//             count,
//             generated: count == 0,
//             revision: 0,
//             draw_uniform: blank_buffer(
//                 &mut allocator,
//                 "corn field draw",
//                 16,
//                 BufferUsages::UNIFORM,
//             ),
//             draw_bindgroup: None,
//             mesh_index: None,
//         };
//         match &*field {
//             CornField::Manual(data) => upload_instances(
//                 entity,
//                 &mut stored,
//                 resolved,
//                 data.clone(),
//                 &mut commands,
//                 &mut allocator,
//             ),
//             CornField::Generated(_) => {
//                 let view = loaded.unwrap();
//                 if resolved.gpu_generation && count > 0 {
//                     let uniform = data_buffer(
//                         &mut allocator,
//                         "corn generation",
//                         Box::new([GenerationUniform::new(view.field, &images).unwrap()]),
//                         BufferUsages::UNIFORM,
//                     );
//                     let bindgroup = bindgroup(
//                         &mut allocator,
//                         "corn generate",
//                         cache.layout(CornLayout::Generate),
//                         &[uniform, stored.source],
//                     );
//                     commands.entity(entity).insert(GpuCornGeneration {
//                         uniform,
//                         bindgroup,
//                         hexagonal: matches!(view.field.spacing, FieldSpacing::Hex(_)),
//                     });
//                 }
//                 if !resolved.gpu_generation || !resolved.gpu_compaction {
//                     start_cpu_generation(
//                         entity,
//                         view,
//                         &mut stored,
//                         resolved,
//                         &mut commands,
//                         &mut allocator,
//                     );
//                 }
//                 if config.generator == CornGenerator::ProceduralPrepass {
//                     commands.entity(entity).insert(ProceduralCornField);
//                 }
//             }
//         }
//         commands.entity(entity).insert(stored);
//     }
// }

// /// Procedural CPU fields need a fresh snapshot only when starting another job.
// /// GPU procedural fields already have their uniforms and need no re-extraction.
// fn extract_procedural_jobs(
//     mut commands: Commands,
//     fields: Extract<Query<&CornField>>,
//     images: Extract<Res<Assets<Image>>>,
//     mut procedural: Query<
//         (
//             Entity,
//             &MainEntity,
//             &ExtractedCornField,
//             &mut StoredCornField,
//         ),
//         (
//             With<ProceduralCornField>,
//             Without<CornGenerationTask>,
//             Without<InvalidCornField>,
//         ),
//     >,
//     mut allocator: ResMut<CornResourceAllocator>,
// ) {
//     for (entity, main, extracted, mut stored) in &mut procedural {
//         if stored.is_added()
//             || (extracted.resolved.gpu_generation && extracted.resolved.gpu_compaction)
//         {
//             continue;
//         }
//         let Ok(CornField::Generated(desc)) = fields.get(main.id()) else {
//             continue;
//         };
//         if let Some(view) = desc.as_loaded_view(&images) {
//             start_cpu_generation(
//                 entity,
//                 view,
//                 &mut stored,
//                 extracted.resolved,
//                 &mut commands,
//                 &mut allocator,
//             );
//         }
//     }
// }

// fn extract_removed_fields(
//     mut commands: Commands,
//     changes: Extract<Res<CornFieldChanges>>,
//     fields: Extract<
//         Query<
//             (),
//             (
//                 With<CornField>,
//                 With<CornMaterialHandle>,
//                 With<CornPipelineConfig>,
//                 With<CornModel>,
//             ),
//         >,
//     >,
//     render_entities: Extract<Query<RenderEntity>>,
//     mut dirty: ResMut<DirtySpecializations>,
// ) {
//     for &main in &changes.removed {
//         // A removed and reinserted component in the same frame is still valid.
//         if fields.get(main).is_ok() {
//             continue;
//         }
//         if let Ok(entity) = render_entities.get(main) {
//             commands.entity(entity).remove::<ExtractedCornField>();
//         }
//         // SyncComponent may already have removed the extracted component.
//         dirty.removed_renderables.insert(MainEntity::from(main));
//     }
// }

// pub fn install(app: &mut App) {
//     app.init_resource::<CornFieldChanges>()
//         .add_systems(
//             PostUpdate,
//             check_field_changes
//                 .after(AssetEventSystems)
//                 .after(TransformSystems::Propagate),
//         )
//         .sub_app_mut(RenderApp)
//         .add_systems(
//             ExtractSchedule,
//             (
//                 (extract_fields, extract_procedural_jobs)
//                     .chain()
//                     .in_set(DirtySpecializationSystems::CheckForChanges),
//                 extract_removed_fields.in_set(DirtySpecializationSystems::CheckForRemovals),
//             ),
//         );
// }

// #[cfg(test)]
// mod tests {
//     use super::*;

//     fn cpu_config() -> ResolvedCornConfig {
//         ResolvedCornConfig {
//             gpu_generation: false,
//             async_generation: true,
//             gpu_compaction: false,
//             async_compaction: false,
//             draw_mode: CornDrawMode::Cpu { block: true },
//         }
//     }

//     #[test]
//     fn changes_track_fields_assets_transforms_and_required_component_removal() {
//         let mut app = App::new();
//         app.add_plugins((MinimalPlugins, AssetPlugin::default(), TransformPlugin))
//             .init_asset::<CornMaterial>()
//             .init_asset::<CornAsset>()
//             .init_resource::<CornFieldChanges>()
//             .add_systems(
//                 PostUpdate,
//                 check_field_changes
//                     .after(AssetEventSystems)
//                     .after(TransformSystems::Propagate),
//             );
//         let material = app
//             .world_mut()
//             .resource_mut::<Assets<CornMaterial>>()
//             .add(CornMaterial::default());
//         let entity = app
//             .world_mut()
//             .spawn((
//                 CornField::default(),
//                 CornPipelineConfig::default(),
//                 CornMaterialHandle(material.clone()),
//                 CornModel(Handle::default()),
//             ))
//             .id();
//         app.update();
//         assert!(
//             app.world()
//                 .resource::<CornFieldChanges>()
//                 .changed
//                 .contains(&entity)
//         );
//         app.update();
//         assert!(
//             app.world()
//                 .resource::<CornFieldChanges>()
//                 .changed
//                 .is_empty()
//         );
//         app.world_mut()
//             .get_mut::<Transform>(entity)
//             .unwrap()
//             .translation
//             .x = 1.;
//         app.update();
//         let changes = app.world().resource::<CornFieldChanges>();
//         assert!(changes.changed.contains(&entity));
//         assert!(!changes.settings_changed.contains(&entity));
//         app.world_mut()
//             .get_mut::<CornPipelineConfig>(entity)
//             .unwrap()
//             .generation_backend = GenerationBackend::CpuAsync;
//         app.update();
//         assert!(
//             app.world()
//                 .resource::<CornFieldChanges>()
//                 .settings_changed
//                 .contains(&entity)
//         );
//         app.world_mut()
//             .resource_mut::<Assets<CornMaterial>>()
//             .get_mut(&material)
//             .unwrap()
//             .max_distance = 3.;
//         app.update();
//         assert!(
//             app.world()
//                 .resource::<CornFieldChanges>()
//                 .changed
//                 .contains(&entity)
//         );
//         app.world_mut()
//             .entity_mut(entity)
//             .remove::<CornPipelineConfig>();
//         app.update();
//         assert!(
//             app.world()
//                 .resource::<CornFieldChanges>()
//                 .removed
//                 .contains(&entity)
//         );
//         assert!(
//             !app.world()
//                 .resource::<CornFieldChanges>()
//                 .changed
//                 .contains(&entity)
//         );
//     }

//     #[test]
//     fn removing_metadata_releases_buffers_cpu_data_and_tasks() {
//         let mut world = World::new();
//         world.init_resource::<CornResourceAllocator>();
//         let (source, draw_uniform) = {
//             let mut allocator = world.resource_mut::<CornResourceAllocator>();
//             (
//                 blank_buffer(&mut allocator, "test source", 32, BufferUsages::VERTEX),
//                 blank_buffer(&mut allocator, "test uniform", 16, BufferUsages::UNIFORM),
//             )
//         };
//         let data = Arc::new(vec![CornData::default()]);
//         let weak = Arc::downgrade(&data);
//         let pool = AsyncComputeTaskPool::get_or_init(bevy::tasks::TaskPool::new);
//         let entity = world
//             .spawn((
//                 ExtractedCornField {
//                     model: Handle::<CornAsset>::default().id(),
//                     material: Handle::<CornMaterial>::default().id(),
//                     resolved: cpu_config(),
//                     world_from_field: Mat4::IDENTITY,
//                     radius: 1.,
//                     revision: 0,
//                 },
//                 StoredCornField {
//                     source,
//                     count: 1,
//                     generated: true,
//                     revision: 0,
//                     draw_uniform,
//                     draw_bindgroup: None,
//                     mesh_index: None,
//                 },
//                 CpuCornInstances(data),
//                 CornGenerationTask(pool.spawn(std::future::pending())),
//             ))
//             .id();
//         world.entity_mut(entity).remove::<ExtractedCornField>();
//         world.flush();
//         assert!(world.get::<StoredCornField>(entity).is_none());
//         assert!(world.get::<CornGenerationTask>(entity).is_none());
//         assert!(world.get::<CpuCornInstances>(entity).is_none());
//         assert!(weak.upgrade().is_none());
//         let allocator = world.resource::<CornResourceAllocator>();
//         assert!(!allocator.buffer_exists(&source));
//         assert!(!allocator.buffer_exists(&draw_uniform));
//     }
// }
