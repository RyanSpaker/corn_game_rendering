//! Resolve changed main-world fields and install their render-world components.
use crate::{
    CornFieldError,
    algorithms::generate::{FieldBase, PathCarver, ShapeCarver},
    asset::{CornAsset, CornModel, PreparedCornAsset},
    compaction::{CpuCompaction, GpuCompaction, MainCompactionCamera, check_capacity, field_view},
    field::{CornField, FieldCarver, LoadedFieldDescView},
    generation::{CpuGeneration, GpuGeneration},
    material::{CornMaterial, CornMaterialHandle, PreparedCornMaterial},
    mesh_binding::CornMeshEntityBinding,
    pipeline::{CornDrawMode, CornGenerator, CornPipelineConfig, GenerationBackend},
    render::{CornDrawInvocation, CornRenderContext, CornRenderDecider, DirectCornDraw},
    resource_allocator::{CornInstanceData, CornResourceAllocator},
    shaders::CornPipelineCache,
    uniforms::{CornData, CornIndirect},
    util::validation::{Requirement, SystemFeatures},
};
use bevy::{
    asset::AssetEventSystems,
    ecs::{
        change_detection::Tick,
        entity::EntityHashSet,
        lifecycle::HookContext,
        query::ROQueryItem,
        system::{
            SystemParam, SystemParamItem,
            lifetimeless::{Read, SRes},
        },
        world::DeferredWorld,
    },
    pbr::{MeshFlags, MeshTransforms},
    prelude::*,
    render::{
        Extract, ExtractSchedule, RenderApp,
        camera::{DirtySpecializationSystems, DirtySpecializations},
        mesh::{RenderMesh, RenderMeshBufferInfo, allocator::MeshAllocator},
        render_asset::{AssetExtractionSystems, RenderAssets},
        render_resource::{BufferSlice, GpuArrayBufferIndex, IndexFormat},
        renderer::RenderDevice,
        settings::WgpuLimits,
        sync_world::{MainEntity, RenderEntity},
    },
    transform::TransformSystems,
};

pub type ChangedFieldFilter = (
    With<CornField>,
    With<CornMaterialHandle>,
    With<CornPipelineConfig>,
    With<CornModel>,
    Or<(
        Changed<CornField>,
        Changed<CornPipelineConfig>,
        Changed<GlobalTransform>,
        Changed<CornMaterialHandle>,
        AssetChanged<CornMaterialHandle>,
        Changed<CornModel>,
        AssetChanged<CornModel>,
    )>,
);

/// Generation choices after device and description-specific fallbacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CornGenerationConfig {
    pub gpu: bool,
    pub cpu_async: bool,
    pub generator: CornGenerator,
}

/// Compaction and draw choices, resolved independently of generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CornDrawConfig {
    pub gpu: bool,
    pub cpu_async: bool,
    pub multi_draw: bool,
}

#[derive(Component)]
#[component(on_remove = remove_field_resources)]
pub struct ExtractedCornField {
    pub model: AssetId<CornAsset>,
    pub mesh: AssetId<Mesh>,
    pub material: AssetId<CornMaterial>,
    pub mesh_transforms: MeshTransforms,
    pub radius: f32,
    /// The main world's CornField::last_changed(), never a render-world tick.
    pub field_tick: Tick,
    pub generation: Option<CornGenerationConfig>,
    pub draw: Option<CornDrawConfig>,
}

/// A generation error does not prevent draw settings from being validated.
#[derive(Component, Debug)]
pub struct InvalidCornGeneration(pub CornFieldError);

/// Invalid drawing disables rendering without cancelling valid generation.
#[derive(Component, Debug)]
pub struct InvalidCornField(pub CornFieldError);

/// Retry unavailable assets, instance readbacks, or the initial camera snapshot.
#[derive(Component)]
struct PendingCornField;

#[derive(Component)]
struct ProceduralCornField;

fn remove_field_resources(mut world: DeferredWorld, context: HookContext) {
    world
        .resource_mut::<CornResourceAllocator>()
        .deallocate_instances(context.entity);
    world.commands().entity(context.entity).try_remove::<(
        CpuGeneration,
        GpuGeneration,
        CpuCompaction,
        GpuCompaction,
        CornMeshEntityBinding,
        PendingCornField,
        ProceduralCornField,
        InvalidCornGeneration,
        InvalidCornField,
    )>();
}

#[derive(Debug, Default, Resource)]
pub struct CornFieldChanges {
    pub changed: EntityHashSet,
    pub removed: EntityHashSet,
    source_changed: EntityHashSet,
    draw_changed: EntityHashSet,
}

fn check_field_changes(
    fields: Query<Entity, ChangedFieldFilter>,
    draw_settings: Query<
        Entity,
        (
            With<CornField>,
            Or<(
                Changed<CornMaterialHandle>,
                AssetChanged<CornMaterialHandle>,
                Changed<CornModel>,
                AssetChanged<CornModel>,
            )>,
        ),
    >,
    dependencies: Query<(Entity, &CornField, &CornModel)>,
    models: Res<Assets<CornAsset>>,
    mut image_events: MessageReader<AssetEvent<Image>>,
    mut mesh_events: MessageReader<AssetEvent<Mesh>>,
    mut changes: ResMut<CornFieldChanges>,
    mut removed_fields: RemovedComponents<CornField>,
    mut removed_materials: RemovedComponents<CornMaterialHandle>,
    mut removed_pipelines: RemovedComponents<CornPipelineConfig>,
    mut removed_models: RemovedComponents<CornModel>,
) {
    changes.changed.clear();
    changes.changed.extend(fields.iter());
    changes.source_changed.clear();
    changes.draw_changed.clear();
    changes.draw_changed.extend(draw_settings.iter());
    let images: bevy::platform::collections::HashSet<_> =
        image_events.read().map(asset_event_id).collect();
    let meshes: bevy::platform::collections::HashSet<_> =
        mesh_events.read().map(asset_event_id).collect();
    if !images.is_empty() || !meshes.is_empty() {
        for (entity, field, model) in &dependencies {
            if let CornField::Generated(desc) = field
                && let FieldCarver::Image { image } = &desc.path_carver
                && images.contains(&image.id())
            {
                changes.changed.insert(entity);
                changes.source_changed.insert(entity);
            }
            if models
                .get(&model.0)
                .is_some_and(|model| meshes.contains(&model.mesh.id()))
            {
                changes.changed.insert(entity);
                changes.draw_changed.insert(entity);
            }
        }
    }
    changes.removed.clear();
    changes.removed.extend(
        removed_fields
            .read()
            .chain(removed_materials.read())
            .chain(removed_pipelines.read())
            .chain(removed_models.read()),
    );
}

fn asset_event_id<A: Asset>(event: &AssetEvent<A>) -> AssetId<A> {
    match *event {
        AssetEvent::Added { id }
        | AssetEvent::Modified { id }
        | AssetEvent::Removed { id }
        | AssetEvent::Unused { id }
        | AssetEvent::LoadedWithDependencies { id } => id,
    }
}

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

fn resolve_generation(
    field: &CornField,
    loaded: Option<LoadedFieldDescView<'_>>,
    config: &CornPipelineConfig,
    features: &SystemFeatures,
    limits: &WgpuLimits,
) -> Result<Option<(CornGenerationConfig, u32)>, CornFieldError> {
    if let CornField::Manual(data) = field {
        let count = u32::try_from(data.len()).map_err(|_| CornFieldError::CountOverflow)?;
        return Ok(Some((
            CornGenerationConfig {
                gpu: false,
                cpu_async: false,
                generator: CornGenerator::PreGenerated,
            },
            count,
        )));
    }
    if config.generator == CornGenerator::ProceduralVertex {
        return Err(CornFieldError::UnsupportedVertexGeneration);
    }
    let CornField::Generated(desc) = field else {
        unreachable!()
    };
    // Invalid descriptions are errors even while their assets are unavailable.
    desc.is_valid()?;
    let Some(loaded) = loaded else {
        return Ok(None);
    };
    let count = loaded.approx_instances()?;
    let groups = u64::from(count.div_ceil(128));
    let dispatch_limit = u64::from(limits.max_compute_workgroups_per_dimension);
    let gpu = features.gpu_generation
        && !matches!(
            config.generation_backend,
            GenerationBackend::CpuBlocking | GenerationBackend::CpuAsync
        )
        && gpu_generation_supported(&loaded)
        && buffer_fits(u64::from(count.max(1)) * CornData::BYTES, true, limits)
        && groups <= dispatch_limit * dispatch_limit;
    Ok(Some((
        CornGenerationConfig {
            gpu,
            cpu_async: !gpu && config.generation_backend != GenerationBackend::CpuBlocking,
            generator: config.generator,
        },
        count,
    )))
}

fn buffer_fits(bytes: u64, storage: bool, limits: &WgpuLimits) -> bool {
    bytes <= limits.max_buffer_size
        && (!storage || bytes <= u64::from(limits.max_storage_buffer_binding_size))
}

fn resolve_draw(
    model: Option<&CornAsset>,
    material: Option<&CornMaterial>,
    index_count: Option<Option<u32>>,
    count: Option<u32>,
    config: &CornPipelineConfig,
    features: &SystemFeatures,
    limits: &WgpuLimits,
) -> Result<Option<CornDrawConfig>, CornFieldError> {
    // Validate each available input before waiting for other dependencies.
    if let Some(material) = material {
        material.internally_valid()?;
    }
    if let Some(model) = model {
        if model.lod_info.is_empty()
            || model.lod_info.len() > u32::MAX as usize
            || !model.sphere_radius().is_finite()
            || model.radius < 0.
            || model.lod_info.iter().any(|lod| {
                lod.index_count == 0
                    || lod.index_count > u32::MAX as usize
                    || lod
                        .index_offset
                        .checked_add(lod.index_count)
                        .is_none_or(|end| end > u32::MAX as usize)
            })
        {
            return Err(CornFieldError::InvalidModel);
        }
        if let Some(index_count) = index_count {
            let Some(index_count) = index_count else {
                return Err(CornFieldError::InvalidModel);
            };
            if model
                .lod_info
                .iter()
                .any(|lod| lod.index_offset + lod.index_count > index_count as usize)
            {
                return Err(CornFieldError::InvalidModel);
            }
        }
    }
    let (Some(model), Some(material), Some(_)) = (model, material, index_count) else {
        return Ok(None);
    };
    let count = count.unwrap_or(0);
    let lods = model.lod_info.len() as u32;
    let gpu = !matches!(config.draw_mode, CornDrawMode::Cpu { .. })
        && features.gpu_compaction
        && features
            .is_supported([Requirement::IndirectDraw, Requirement::CustomFirstInstance].iter())
        && check_capacity(count, lods, limits).is_ok()
        && buffer_fits((material.lod_distances.len() as u64 + 1) * 4, true, limits);
    if !buffer_fits(u64::from(count.max(1)) * CornData::BYTES, gpu, limits)
        || !buffer_fits(
            u64::from(lods) * size_of::<CornIndirect>() as u64,
            gpu,
            limits,
        )
    {
        return Err(CornFieldError::BufferLimit);
    }
    Ok(Some(CornDrawConfig {
        gpu,
        cpu_async: !gpu && !matches!(config.draw_mode, CornDrawMode::Cpu { block: true }),
        multi_draw: gpu
            && features.is_supported([Requirement::MultiDraw].iter())
            && !matches!(config.draw_mode, CornDrawMode::Gpu { multi_draw: false }),
    }))
}

#[derive(SystemParam)]
struct FieldAssets<'w> {
    images: Res<'w, Assets<Image>>,
    models: Res<'w, Assets<CornAsset>>,
    materials: Res<'w, Assets<CornMaterial>>,
    meshes: Res<'w, Assets<Mesh>>,
}

/// Validation, fallback resolution, task creation, and component ownership all
/// happen here. Preparation systems only consume the resulting components.
fn extract_fields(
    mut commands: Commands,
    fields: Extract<
        Query<(
            RenderEntity,
            Ref<CornField>,
            &CornPipelineConfig,
            &CornMaterialHandle,
            &CornModel,
            &GlobalTransform,
        )>,
    >,
    assets: Extract<FieldAssets>,
    changes: Extract<Res<CornFieldChanges>>,
    previous: Query<(
        &ExtractedCornField,
        Has<CpuCompaction>,
        Has<GpuCompaction>,
        Has<CpuGeneration>,
        Has<GpuGeneration>,
        Has<CornMeshEntityBinding>,
    )>,
    retries: Query<MainEntity, Or<(With<PendingCornField>, With<ProceduralCornField>)>>,
    models: Res<RenderAssets<PreparedCornAsset>>,
    materials: Res<RenderAssets<PreparedCornMaterial>>,
    meshes: Res<RenderAssets<RenderMesh>>,
    features: Res<SystemFeatures>,
    device: Res<RenderDevice>,
    cache: Res<CornPipelineCache>,
    main_camera: Res<MainCompactionCamera>,
    mut allocator: ResMut<CornResourceAllocator>,
    mut dirty: ResMut<DirtySpecializations>,
) {
    let mut changed = changes.changed.clone();
    changed.extend(retries.iter());
    let limits = device.limits();
    for main in changed {
        let Ok((entity, field, config, material_handle, model_handle, transform)) =
            fields.get(main)
        else {
            continue;
        };
        let old = previous.get(entity).ok();
        let model = assets.models.get(&model_handle.0);
        let material = assets.materials.get(&material_handle.0);
        let mesh = model.map_or_else(|| Handle::<Mesh>::default().id(), |model| model.mesh.id());
        let loaded = match &*field {
            CornField::Generated(desc) => desc.as_loaded_view(&assets.images),
            CornField::Manual(_) => None,
        };
        let generation = resolve_generation(&field, loaded, config, &features, &limits);
        let count = generation
            .as_ref()
            .ok()
            .and_then(|resolved| resolved.map(|(_, count)| count));
        let index_count = assets
            .meshes
            .get(mesh)
            .map(|mesh| {
                mesh.indices()
                    .and_then(|indices| u32::try_from(indices.len()).ok())
            })
            .or_else(|| {
                meshes.get(mesh).map(|mesh| match mesh.buffer_info {
                    RenderMeshBufferInfo::Indexed { count, .. } => Some(count),
                    _ => None,
                })
            });
        let draw = resolve_draw(
            model,
            material,
            index_count,
            count,
            config,
            &features,
            &limits,
        );
        let mut pending = matches!(generation, Ok(None)) || matches!(draw, Ok(None));
        let resolved_generation = generation
            .as_ref()
            .ok()
            .and_then(|result| result.map(|(config, _)| config));
        let resolved_draw = draw.as_ref().ok().copied().flatten();
        let source_changed = old.is_none_or(|(old, ..)| {
            old.field_tick != field.last_changed() || old.generation != resolved_generation
        }) || changes.source_changed.contains(&main);
        let draw_changed = source_changed
            || old.is_none_or(|(old, ..)| {
                old.model != model_handle.0.id()
                    || old.material != material_handle.0.id()
                    || old.mesh != mesh
                    || old.draw != resolved_draw
            })
            || changes.draw_changed.contains(&main);
        let world_from_local = transform.affine().into();
        let extracted = ExtractedCornField {
            model: model_handle.0.id(),
            mesh,
            material: material_handle.0.id(),
            mesh_transforms: MeshTransforms {
                world_from_local,
                previous_world_from_local: old.map_or(world_from_local, |(field, ..)| {
                    field.mesh_transforms.world_from_local
                }),
                flags: (MeshFlags::SHADOW_RECEIVER
                    | if transform.affine().matrix3.determinant().is_sign_positive() {
                        MeshFlags::SIGN_DETERMINANT_MODEL_3X3
                    } else {
                        MeshFlags::empty()
                    })
                .bits(),
            },
            radius: model.map_or(0., CornAsset::sphere_radius),
            field_tick: field.last_changed(),
            generation: resolved_generation,
            draw: resolved_draw,
        };
        if source_changed {
            commands
                .entity(entity)
                .remove::<(CpuGeneration, GpuGeneration)>();
            allocator.deallocate_instances(entity);
        }
        if draw_changed || resolved_draw.is_none() || resolved_generation.is_none() {
            commands
                .entity(entity)
                .remove::<(CpuCompaction, GpuCompaction)>();
        }
        if resolved_draw.is_none() || resolved_generation.is_none() {
            commands.entity(entity).remove::<CornMeshEntityBinding>();
        }
        commands.entity(entity).remove::<(
            InvalidCornGeneration,
            InvalidCornField,
            PendingCornField,
            ProceduralCornField,
        )>();
        if let Err(error) = generation {
            error!("Corn Field: {} is invalid: {}", entity, error);
            commands.entity(entity).insert(InvalidCornGeneration(error));
        }
        if let Err(error) = draw {
            commands.entity(entity).insert(InvalidCornField(error));
        }
        if let Some(generation) = resolved_generation {
            let gpu_store = resolved_draw.map_or(generation.gpu, |draw| draw.gpu);
            let source_missing = allocator.get_instances(entity).is_none();
            allocator.set_instance_store(entity, gpu_store);
            let procedural = generation.generator == CornGenerator::ProceduralPrepass;
            if procedural {
                commands.entity(entity).insert(ProceduralCornField);
            }
            let running = old.is_some_and(|(_, _, _, cpu, gpu, _)| cpu || gpu);
            let reading_back = matches!(
                allocator.get_instances(entity),
                Some(CornInstanceData::Readback(..))
            );
            // Let CPU drawing take ownership of the first readback before a
            // procedural GPU job replaces it with the next source buffer.
            let can_repeat = !generation.gpu || gpu_store || old.is_some_and(|(_, cpu, ..)| cpu);
            if source_changed
                || source_missing
                || procedural && !running && !reading_back && can_repeat
            {
                match &*field {
                    CornField::Manual(data) => allocator.set_cpu_instances(entity, data.clone()),
                    CornField::Generated(_) => {
                        let loaded = loaded.expect("resolved generation has loaded dependencies");
                        if count == Some(0) {
                            allocator.set_cpu_instances(entity, Vec::<CornData>::new());
                        } else if generation.gpu {
                            commands.entity(entity).insert(GpuGeneration::new(
                                &mut allocator,
                                &cache,
                                loaded,
                                limits.max_compute_workgroups_per_dimension,
                                entity,
                            ));
                        } else {
                            commands.entity(entity).insert(CpuGeneration::new(
                                loaded.to_owned(),
                                !generation.cpu_async,
                            ));
                        }
                    }
                }
            }
            if let Some(draw) = resolved_draw {
                if !old.is_some_and(|(.., binding)| binding) {
                    // Preparation assigns the actual mesh-array index before
                    // uploading the uniform and resolving this bind group.
                    commands.entity(entity).insert(CornMeshEntityBinding::new(
                        &mut allocator,
                        GpuArrayBufferIndex {
                            index: 0,
                            dynamic_offset: None,
                            element_type: default(),
                        },
                        mesh,
                        &cache,
                    ));
                }
                let has_compaction =
                    old.is_some_and(|(_, cpu, gpu, ..)| if draw.gpu { gpu } else { cpu });
                if draw_changed || !has_compaction {
                    if draw.gpu {
                        match (
                            models.get(extracted.model),
                            materials.get(extracted.material),
                        ) {
                            (Some(prepared_model), Some(prepared_material))
                                if Some(&prepared_material.source) == material
                                    && model.is_some_and(|model| {
                                        prepared_model.mesh == mesh
                                            && prepared_model.lod_info == model.lod_info
                                    }) =>
                            {
                                commands.entity(entity).insert(GpuCompaction::new(
                                    &mut allocator,
                                    &cache,
                                    entity,
                                    prepared_model,
                                    prepared_material,
                                ));
                            }
                            _ => pending = true,
                        }
                    } else if let (Some(instances), Some(camera)) = (
                        allocator
                            .get_instances(entity)
                            .and_then(|data| data.cpu_data())
                            .cloned(),
                        &main_camera.0,
                    ) {
                        commands.entity(entity).insert(CpuCompaction::new(
                            &mut allocator,
                            instances,
                            field_view(&extracted, camera),
                            material.unwrap(),
                            &model.unwrap().lod_info,
                            !draw.cpu_async,
                        ));
                    } else {
                        pending = true;
                    }
                }
            }
        }
        if pending {
            commands.entity(entity).insert(PendingCornField);
        }
        commands.entity(entity).insert(extracted);
        dirty.changed_renderables.insert(MainEntity::from(main));
    }
}

fn extract_removed_fields(
    mut commands: Commands,
    changes: Extract<Res<CornFieldChanges>>,
    fields: Extract<
        Query<
            (),
            (
                With<CornField>,
                With<CornMaterialHandle>,
                With<CornPipelineConfig>,
                With<CornModel>,
            ),
        >,
    >,
    render_entities: Extract<Query<RenderEntity>>,
    mut dirty: ResMut<DirtySpecializations>,
) {
    for &main in &changes.removed {
        if fields.contains(main) {
            continue;
        }
        if let Ok(entity) = render_entities.get(main) {
            commands.entity(entity).remove::<ExtractedCornField>();
        }
        dirty.removed_renderables.insert(MainEntity::from(main));
    }
}

/// Rendering reads only the components selected during extraction.
pub struct CornDrawContext<'w> {
    field: &'w ExtractedCornField,
    cpu: Option<&'w CpuCompaction>,
    gpu: Option<&'w GpuCompaction>,
    allocator: &'w CornResourceAllocator,
    meshes: &'w RenderAssets<RenderMesh>,
    mesh_allocator: &'w MeshAllocator,
}
impl CornRenderDecider for ExtractedCornField {
    type Context<'w> = CornDrawContext<'w>;
    type Param = (
        SRes<CornResourceAllocator>,
        SRes<RenderAssets<RenderMesh>>,
        SRes<MeshAllocator>,
    );
    type ViewQuery = ();
    type ItemQuery = (
        Read<ExtractedCornField>,
        Option<Read<CpuCompaction>>,
        Option<Read<GpuCompaction>>,
    );

    fn build_context<'w>(
        (allocator, meshes, mesh_allocator): SystemParamItem<'w, '_, Self::Param>,
        _: ROQueryItem<'w, '_, Self::ViewQuery>,
        (field, cpu, gpu): ROQueryItem<'w, '_, Self::ItemQuery>,
    ) -> CornDrawContext<'w> {
        CornDrawContext {
            field,
            cpu,
            gpu,
            allocator: allocator.into_inner(),
            meshes: meshes.into_inner(),
            mesh_allocator: mesh_allocator.into_inner(),
        }
    }
}
impl<'w> CornRenderContext<'w> for CornDrawContext<'w> {
    fn uses_instance_buffer(&self) -> bool {
        true
    }

    fn get_instance_buffer(&self) -> Option<BufferSlice<'w>> {
        let buffer = if self.field.draw?.gpu {
            let gpu = self.gpu.filter(|gpu| gpu.is_ready())?;
            &gpu.compacted_buffer
        } else {
            let cpu = self.cpu.filter(|cpu| cpu.is_ready())?;
            &cpu.compacted_buffer
        };
        Some(self.allocator.get_buffer(buffer)?.slice(..))
    }

    fn get_draw_invocation(&self) -> Option<CornDrawInvocation<'w>> {
        let draw = self.field.draw?;
        if draw.gpu {
            let gpu = self.gpu.filter(|gpu| gpu.is_ready())?;
            let indirect_buffer = self.allocator.get_buffer(&gpu.indirect_buffer)?;
            Some(if draw.multi_draw {
                CornDrawInvocation::MultiDrawIndirect {
                    indirect_buffer,
                    count: gpu.lod_count(),
                }
            } else {
                CornDrawInvocation::IndividualIndirect {
                    indirect_buffer,
                    offsets: (0..gpu.lod_count())
                        .map(|lod| u64::from(lod) * size_of::<CornIndirect>() as u64)
                        .collect(),
                }
            })
        } else {
            let cpu = self.cpu.filter(|cpu| cpu.is_ready())?;
            let index = self.mesh_allocator.mesh_index_slice(&self.field.mesh)?;
            let vertex = self.mesh_allocator.mesh_vertex_slice(&self.field.mesh)?;
            Some(CornDrawInvocation::Direct(
                cpu.draws()
                    .iter()
                    .map(|draw| DirectCornDraw {
                        base_index: index.range.start + draw.first_index,
                        index_count: draw.index_count,
                        base_vertex: vertex.range.start as i32,
                        base_instance: draw.first_instance,
                        instance_count: draw.instance_count,
                    })
                    .collect(),
            ))
        }
    }

    fn get_mesh_buffers(&self) -> Option<(BufferSlice<'w>, BufferSlice<'w>, IndexFormat)> {
        let mesh = self.meshes.get(self.field.mesh)?;
        let vertex = self
            .mesh_allocator
            .mesh_vertex_slice(&self.field.mesh)?
            .buffer
            .slice(..);
        let index = self
            .mesh_allocator
            .mesh_index_slice(&self.field.mesh)?
            .buffer
            .slice(..);
        let RenderMeshBufferInfo::Indexed { index_format, .. } = mesh.buffer_info else {
            return None;
        };
        Some((vertex, index, index_format))
    }
}

pub fn install(app: &mut App) {
    app.init_resource::<CornFieldChanges>()
        .add_systems(
            PostUpdate,
            check_field_changes
                .after(AssetEventSystems)
                .after(TransformSystems::Propagate),
        )
        .sub_app_mut(RenderApp)
        .add_systems(
            ExtractSchedule,
            (
                extract_fields
                    .in_set(DirtySpecializationSystems::CheckForChanges)
                    .before(AssetExtractionSystems),
                extract_removed_fields.in_set(DirtySpecializationSystems::CheckForRemovals),
            ),
        );
}

#[cfg(test)]
mod tests;
