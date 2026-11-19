//! Corn's retained opaque phase, preparation stages, and Core3d compute prepass.
use crate::{
    algorithms::{
        MAX_CORN_INSTANCES, compact::{CompactionSettings, CompactionView, compact_with, frustum_planes, transform_stretch}, generate::{FieldBase, generate_instances},
    }, asset::{CornAsset, CornModel, PreparedCornAsset}, diagnostics::CornRenderSettings, field::{CornField, FieldSpacing, LoadedFieldDesc}, material::{CornMaterial, CornMaterialHandle, PreparedCornMaterial}, pipeline::{CornDrawMode, CornGenerator, CornPipeline, CornPipelineConfig, GenerationBackend}, shaders::{ComputeKey, CornLayout, CornPipelineCache, DrawKey}, uniforms::{CornData, CornIndirect, CullUniform, DrawFieldUniform, GenerationUniform, ScanUniform}, util::{
        resource_allocator::{
            BufferData, CornBindGroupDesc, CornBindGroupResource, CornBufferDesc,
            CornResourceAllocator, CornResourceId, SharedBufferData,
        },
        validation::{Requirement, SystemFeatures},
    },
};
use bevy::{
    core_pipeline::{
        core_3d::{Opaque3d, Opaque3dBatchSetKey, Opaque3dBinKey, main_opaque_pass_3d},
        schedule::{Core3d, Core3dSystems},
    }, ecs::system::{
        SystemParam, SystemParamItem,
        lifetimeless::{Read, SRes},
    }, extract::MainEntityHashSet, pbr::{
        MeshPipelineKey, MeshTransforms, MeshUniform, SetMeshViewBindGroup,
        SetMeshViewBindingArrayBindGroup, ViewKeyCache,
    }, platform::collections::{HashMap, HashSet}, prelude::*, render::{
        Extract, GpuResourceAppExt, Render, RenderApp, RenderSystems, camera::{DirtySpecializations, PendingQueues}, diagnostic::RecordDiagnostics, extract_resource::ExtractResourcePlugin, material_bind_groups::MaterialBindGroupSlot, mesh::{MeshMetadataFallbackBuffer, RenderMesh, RenderMeshBufferInfo, allocator::MeshAllocator}, render_asset::RenderAssets, render_phase::{
            AddRenderCommand, BinnedRenderPhaseType, DrawFunctions, InputUniformIndex, PhaseItem,
            RenderCommand, RenderCommandResult, SetItemPipeline, TrackedRenderPass,
            ViewBinnedRenderPhases,
        }, render_resource::*, renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery}, sync_world::{MainEntity, RenderEntity}, view::{ExtractedView, RenderVisibleEntities},
    }, tasks::{AsyncComputeTaskPool, Task, block_on, futures::check_ready},
};
use std::sync::Arc;

/// Separate from Bevy PBR's mesh array: an element represents a whole corn field.
#[derive(Resource, Deref, DerefMut)]
pub struct CornMeshUniforms(pub GpuArrayBuffer<MeshUniform>);
impl FromWorld for CornMeshUniforms {
    fn from_world(world: &mut World) -> Self {
        Self(GpuArrayBuffer::new(
            &world.resource::<RenderDevice>().limits(),
        ))
    }
}

#[derive(Component)]
pub struct ExtractedCornField {
    pub model: AssetId<CornAsset>,
    pub material: AssetId<CornMaterial>,
    pub pipeline: AssetId<CornPipelineConfig>,
    pub field: CornField,
    /// Shared immutable snapshot, refreshed only when generation inputs change.
    pub loaded: Option<LoadedFieldDesc>,
    pub world_from_field: Mat4,
    pub radius: f32,
    pub mesh_index: GpuArrayBufferIndex<MeshUniform>,
    pub material_cpu: CornMaterial,
    field_revision: u64,
    needs_preparation: bool,
}

/// A validation failure belongs to the field using the assets, never to extraction.
#[derive(Component, Debug)]
pub struct InvalidCornField(pub crate::CornFieldError);

fn extract_fields(
    mut commands: Commands,
    fields: Extract<
        Query<(
            Entity,
            RenderEntity,
            Ref<CornField>,
            &CornModel,
            &CornMaterialHandle,
            &CornPipeline,
            &GlobalTransform,
        )>,
    >,
    changes: Extract<Res<crate::extract::CornFieldChanges>>,
    models: Extract<Res<Assets<CornAsset>>>,
    materials: Extract<Res<Assets<CornMaterial>>>,
    images: Extract<Res<Assets<Image>>>,
    meshes: Extract<Res<Assets<Mesh>>>,
    mut uniforms: ResMut<CornMeshUniforms>,
    mut previous: Query<(Entity, &mut ExtractedCornField)>,
) {
    uniforms.clear();
    let mut alive: HashSet<Entity> = HashSet::default();
    for (main, entity, field, model, material, pipeline, transform) in &fields {
        alive.insert(entity);
        let world = transform.to_matrix();
        let affine = bevy::math::Affine3::from_mat4(world);
        let uniform = MeshUniform::new(
            &MeshTransforms {
                world_from_local: affine,
                previous_world_from_local: affine,
                flags: bevy::pbr::MeshFlags::SHADOW_RECEIVER.bits(),
            },
            0,
            MaterialBindGroupSlot(0),
            None,
            None,
            None,
            None,
            None
        );
        let mesh_index = uniforms.push(uniform);
        let radius = models
            .get(model.0.id())
            .map_or(0., CornAsset::sphere_radius);
        if let Ok((_, mut extracted)) = previous.get_mut(entity) {
            let retry_load = matches!(*field, CornField::Generated(_)) && extracted.loaded.is_none();
            let generation_changed = field.is_changed() || changes.generation_changed.contains(&main);
            extracted.needs_preparation = changes.changed.contains(&main);
            if field.is_changed() {
                extracted.field = (*field).clone();
                extracted.field_revision += 1;
            }
            if generation_changed || retry_load {
                extracted.loaded = crate::extract::load_field(&field, &images, &meshes);
                extracted.needs_preparation = true;
                if !field.is_changed() && (generation_changed || extracted.loaded.is_some()) {
                    extracted.field_revision += 1;
                }
            }
            if extracted.needs_preparation {
                extracted.material_cpu = materials.get(material.0.id()).cloned().unwrap_or_default();
            }
            extracted.model = model.0.id();
            extracted.material = material.0.id();
            extracted.pipeline = pipeline.0.id();
            extracted.world_from_field = world;
            extracted.radius = radius;
            extracted.mesh_index = mesh_index;
        } else {
            commands.entity(entity).insert(ExtractedCornField {
                field: (*field).clone(),
                loaded: crate::extract::load_field(&field, &images, &meshes),
                model: model.0.id(),
                material: material.0.id(),
                pipeline: pipeline.0.id(),
                world_from_field: world,
                radius,
                mesh_index,
                material_cpu: materials.get(material.0.id()).cloned().unwrap_or_default(),
                field_revision: 0,
                needs_preparation: true,
            });
        }
    }
    // Removal of any required handle must release the field resources as well.
    // SyncComponent removes the extracted component when CornField is removed.
    for (entity, _) in &previous {
        if !alive.contains(&entity) {
            commands
                .entity(entity)
                .remove::<(ExtractedCornField, StoredCornField, InvalidCornField)>();
        }
    }
}

#[derive(Resource, Default, Deref, DerefMut)]
pub struct PendingCornQueues(pub PendingQueues);

#[derive(SystemParam)]
struct CornAssets<'w> {
    models: Res<'w, RenderAssets<PreparedCornAsset>>,
    materials: Res<'w, RenderAssets<PreparedCornMaterial>>,
    pipelines: Res<'w, RenderAssets<CornPipelineConfig>>,
}
#[derive(SystemParam)]
struct CornCaches<'w> {
    cache: Res<'w, CornPipelineCache>,
    pipeline_cache: Res<'w, PipelineCache>,
    specialized: ResMut<'w, SpecializedMeshPipelines<CornPipelineCache>>,
    compute_specialized: ResMut<'w, SpecializedComputePipelines<CornPipelineCache>>
}
fn queue_fields(
    CornCaches { 
        cache, 
        pipeline_cache, 
        mut specialized, 
        mut compute_specialized 
    }: CornCaches,
    draw_functions: Res<DrawFunctions<Opaque3d>>,
    assets: CornAssets,
    meshes: Res<RenderAssets<RenderMesh>>,
    mesh_allocator: Res<MeshAllocator>,
    fields: Query<(
        &ExtractedCornField,
        Option<&StoredCornField>,
        Has<InvalidCornField>,
    )>,
    views: Query<(Entity, &ExtractedView, &RenderVisibleEntities)>,
    view_keys: Res<ViewKeyCache>,
    mut prepasses: ResMut<CornPrepassPhases>,
    dirty: Res<DirtySpecializations>,
    mut phases: ResMut<ViewBinnedRenderPhases<Opaque3d>>,
    mut pending: ResMut<PendingCornQueues>,
    device: Res<RenderDevice>,
    mut mesh_instances_queued_this_iteration_scratch_space: Local<MainEntityHashSet>,
) {
    prepasses.generation.clear();
    prepasses.culling.clear();
    let mut alive: HashSet<_> = HashSet::default();
    let draw_function = draw_functions.read().id::<DrawCorn>();
    for (camera, view, visible) in &views {
        alive.insert(view.retained_view_entity);
        let Some(phase) = phases.get_mut(&view.retained_view_entity) else {
            continue;
        };
        let Some(visible) = visible.get::<CornField>() else {
            continue;
        };
        for &entity in dirty.iter_to_dequeue(view.retained_view_entity, visible) {
            // DirtySpecializations includes changes from every visibility class.
            // Only remove entries owned by this renderer from the shared phase.
            if phase.non_mesh_items.iter().any(|((key, _), bin)| {
                key.draw_function == draw_function && bin.entities.contains_key(&entity)
            }) {
                phase.remove(entity);
            }
        }
        let pending = pending.prepare_for_new_frame(view.retained_view_entity);
        for (&entity, &main) in
            dirty.iter_to_queue(
                view.retained_view_entity, visible, &pending.prev_frame, 
                &mut mesh_instances_queued_this_iteration_scratch_space
            )
        {
            let Ok((field, stored, invalid)) = fields.get(entity) else {
                continue;
            };
            if invalid {
                continue;
            }
            if stored.is_none() {
                pending.current_frame.insert((entity, main));
                continue;
            }
            let (Some(model), Some(material)) = (
                assets.models.get(field.model),
                assets.materials.get(field.material),
            ) else {
                pending.current_frame.insert((entity, main));
                continue;
            };
            let (Some(mesh), Some(slabs)) = (
                meshes.get(model.mesh),
                mesh_allocator.mesh_slabs(&model.mesh),
            ) else {
                pending.current_frame.insert((entity, main));
                continue;
            };
            let Some(view_key) = view_keys.get(&view.retained_view_entity) else {
                pending.current_frame.insert((entity, main));
                continue;
            };
            let index_format = match mesh.buffer_info {
                RenderMeshBufferInfo::Indexed { index_format, .. } => Some(index_format),
                _ => None,
            };
            let key = DrawKey {
                mesh_key: *view_key
                    | MeshPipelineKey::from_primitive_topology_and_strip_index(
                        mesh.primitive_topology(),
                        index_format,
                    ),
                lod_debug: material.debug_lod_colors,
                instance_debug: material.debug_instance_colors,
                wireframe: material.wireframe
                    && device
                        .features()
                        .contains(bevy::render::settings::WgpuFeatures::POLYGON_MODE_LINE),
            };
            match specialized.specialize(&pipeline_cache, &cache, key, &mesh.layout) {
                Ok(pipeline) => phase.add(
                    Opaque3dBatchSetKey {
                        pipeline,
                        draw_function,
                        material_bind_group_index: None,
                        slabs,
                        lightmap_slab: None,
                    },
                    Opaque3dBinKey {
                        asset_id: model.mesh.untyped(),
                    },
                    (entity, main),
                    InputUniformIndex(0),
                    BinnedRenderPhaseType::NonMesh,
                ),
                Err(error) => error!("corn draw specialization: {error}"),
            }
        }
        // Compute phases are frame-local; draw specializations are retained. Queue
        // work for every visible retained draw, even when its pipeline is clean.
        for (&entity, &main) in visible.iter_visible() {
            let Ok((extracted, Some(field), false)) = fields.get(entity) else {
                continue;
            };
            if field.count == 0
                || !phase.non_mesh_items.iter().any(|((key, _), bin)| {
                    key.draw_function == draw_function && bin.entities.contains_key(&main)
                })
            {
                continue;
            }
            if field.generation_bindgroup.is_some() && !field.generated {
                let hexagonal = matches!(
                    extracted.field,
                    CornField::Generated(crate::field::FieldDesc {
                        spacing: FieldSpacing::Hex(_),
                        ..
                    })
                );
                let pipeline = compute_specialized.specialize(
                    &pipeline_cache, &cache, ComputeKey::Generate { hexagonal }
                );
                prepasses
                    .generation
                    .entry(camera)
                    .or_default()
                    .push(CornGeneration {
                        entity,
                        pipeline,
                    });
            }
            if field.resolved.gpu_compaction {
                let vote = compute_specialized.specialize(
                    &pipeline_cache, &cache, ComputeKey::Vote
                );
                let finalize = compute_specialized.specialize(
                    &pipeline_cache, &cache, ComputeKey::Finalize
                );
                let compact = compute_specialized.specialize(
                    &pipeline_cache, &cache, ComputeKey::Compact
                );
                let scan = compute_specialized.specialize(
                    &pipeline_cache, &cache, ComputeKey::Scan
                );
                prepasses
                    .culling
                    .entry(camera)
                    .or_default()
                    .push(CornCulling { entity, vote, finalize, compact, scan });
            }
        }
    }
    pending.expire_stale_views(&alive);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedCornConfig {
    pub gpu_generation: bool,
    pub async_generation: bool,
    pub gpu_compaction: bool,
    pub async_compaction: bool,
    pub draw_mode: CornDrawMode,
}
fn resolve(config: &CornPipelineConfig, features: &SystemFeatures) -> ResolvedCornConfig {
    let compute = features.is_supported(
        [
            Requirement::ComputeShaders,
            Requirement::WorkgroupVolume(128),
            Requirement::WorkgroupSizeX(128),
            Requirement::StoragePerStage(1),
        ]
        .iter(),
    );
    let gpu_generation = compute
        && !matches!(
            config.generation_backend,
            GenerationBackend::Cpu | GenerationBackend::CpuAsync
        );
    let gpu_compaction = compute
        && features.is_supported(
            [
                Requirement::StoragePerStage(8),
                Requirement::IndirectDraw,
                Requirement::CustomFirstInstance,
                Requirement::ComputeWorkgroupBytes(1024),
                Requirement::WorkgroupSizeX(128),
                Requirement::WorkgroupVolume(128),
            ]
            .iter(),
        )
        && !matches!(config.draw_mode, CornDrawMode::Cpu { .. });
    let async_compaction = match config.draw_mode {
        CornDrawMode::Cpu { run_async } => run_async,
        _ => !gpu_compaction,
    };
    ResolvedCornConfig {
        gpu_generation,
        async_generation: config.generation_backend == GenerationBackend::CpuAsync,
        gpu_compaction,
        async_compaction,
        draw_mode: if gpu_compaction {
            CornDrawMode::Gpu {
                multi_draw: features.is_supported([Requirement::MultiDraw].iter())
                    && !matches!(config.draw_mode, CornDrawMode::Gpu { multi_draw: false }),
            }
        } else {
            CornDrawMode::Cpu {
                run_async: async_compaction,
            }
        },
    }
}

/// Managed resources are released on replacement, invalidation, or despawn.
#[derive(Component)]
#[component(on_discard = release_stored_field)]
pub struct StoredCornField {
    pub source: CornResourceId,
    /// Candidate capacity while CPU generation is pending; actual generated
    /// length once it completes. Carving/shape clipping may reduce this count.
    pub count: u32,
    pub resolved: ResolvedCornConfig,
    pub generated: bool,
    pub source_cpu: Option<Arc<Vec<CornData>>>,
    field_revision: u64,
    config: CornPipelineConfig,
    generation_bindgroup: Option<CornResourceId>,
    draw_uniform: CornResourceId,
    draw_bindgroup: Option<BindGroup>,
    task: Option<Task<Result<Vec<CornData>, crate::CornFieldError>>>,
    owned_buffers: Vec<CornResourceId>,
    owned_bindgroups: Vec<CornResourceId>,
    revision: u64,
}

fn store_cpu_generation(
    stored: &mut StoredCornField,
    data: Vec<CornData>,
    allocator: &mut CornResourceAllocator,
    next_revision: &mut u64,
) {
    let data = Arc::new(data);
    if !stored.resolved.gpu_generation && stored.count != data.len() as u32 {
        stored.count = data.len() as u32;
        // View allocations and pending compaction must use the completed size.
        *next_revision += 1;
        stored.revision = *next_revision;
    }
    allocator.update_buffer_data(&stored.source, Box::new(SharedBufferData(Arc::clone(&data))));
    stored.source_cpu = Some(data);
    stored.generated = true;
}

fn release_stored_field(
    mut world: bevy::ecs::world::DeferredWorld,
    context: bevy::ecs::lifecycle::HookContext,
) {
    let stored = world.get::<StoredCornField>(context.entity).unwrap();
    let buffers = stored.owned_buffers.clone();
    let bindgroups = stored.owned_bindgroups.clone();
    let mut allocator = world.resource_mut::<CornResourceAllocator>();
    for bg in bindgroups {
        allocator.deallocate_bindroup(bg);
    }
    for buffer in buffers {
        allocator.deallocate_buffer(&buffer);
    }
}

pub struct ViewCornField {
    pub output: CornResourceId,
    pub indirect: CornResourceId,
    pub ready: bool,
    pub draws: Vec<CornIndirect>,
    pub gpu: bool,
    cull_uniform: CornResourceId,
    cull_bindgroup: Option<CornResourceId>,
    scans: Vec<CornResourceId>,
    owned_buffers: Vec<CornResourceId>,
    owned_bindgroups: Vec<CornResourceId>,
    revision: u64,
    model_template: CornResourceId,
    material_cutoffs: CornResourceId,
    mesh_offsets: (u32, u32),
    lod_count: u32,
    compaction: Arc<CompactionSettings>,
    mesh: AssetId<Mesh>,
    task: Option<Task<(Vec<CornData>, Vec<CornIndirect>)>>,
}
#[derive(Resource, Default, Deref, DerefMut)]
pub struct CornViewFields(pub HashMap<(Entity, Entity), ViewCornField>);

fn data_buffer(
    allocator: &mut CornResourceAllocator,
    label: &'static str,
    data: Box<dyn BufferData>,
    usage: BufferUsages,
) -> CornResourceId {
    allocator.allocate_buffer(CornBufferDesc::Data {
        label: Some(label),
        data,
        usage,
    })
}
fn blank_buffer(
    allocator: &mut CornResourceAllocator,
    label: &'static str,
    size: u64,
    usage: BufferUsages,
) -> CornResourceId {
    allocator.allocate_buffer(CornBufferDesc::Blank {
        label: Some(label),
        size: size.max(4),
        usage: usage | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}
fn bindgroup(
    allocator: &mut CornResourceAllocator,
    label: &'static str,
    layout: &BindGroupLayout,
    buffers: &[CornResourceId],
) -> CornResourceId {
    allocator.allocate_bindgroup(CornBindGroupDesc::new(
        Some(label),
        layout.clone(),
        buffers
            .iter()
            .enumerate()
            .map(|(i, &b)| (i as u32, CornBindGroupResource::ManagedBuffer(b)))
            .collect(),
    ))
}
fn release_view(view: &ViewCornField, allocator: &mut CornResourceAllocator) {
    for &bg in &view.owned_bindgroups {
        allocator.deallocate_bindroup(bg);
    }
    for buffer in &view.owned_buffers {
        allocator.deallocate_buffer(buffer);
    }
}

fn validate_field(
    field: &ExtractedCornField,
    config: &CornPipelineConfig,
    material: &CornMaterial,
    model: &PreparedCornAsset,
    mesh: &RenderMesh,
    resolved: &ResolvedCornConfig,
    limits: &bevy::render::settings::WgpuLimits,
) -> Result<u32, crate::CornFieldError> {
    use crate::CornFieldError;
    material.internally_valid()?;
    if config.generator == CornGenerator::ProceduralVertex {
        return Err(CornFieldError::UnsupportedVertexGeneration);
    }
    let RenderMeshBufferInfo::Indexed {
        count: index_count, ..
    } = mesh.buffer_info
    else {
        return Err(CornFieldError::InvalidModel);
    };
    if model.lod_info.is_empty()
        || model.lod_info.iter().any(|lod| {
            lod.index_count == 0
                || lod
                    .index_offset
                    .checked_add(lod.index_count)
                    .is_none_or(|end| end > index_count as usize)
        })
    {
        return Err(CornFieldError::InvalidModel);
    }
    let count = match &field.field {
        CornField::Manual(_) => field.field.instance_count()? as u32,
        CornField::Generated(_) => {
            let count = FieldBase::from_field(&field.loaded.as_ref().expect("resolved before preparation").as_view()).instance_count();
            if count > MAX_CORN_INSTANCES as u64 {return Err(CornFieldError::CountOverflow);}
            count as u32
        },
    };
    let bytes = u64::from(count.max(1)) * CornData::BYTES;
    let storage_limit = u64::from(limits.max_storage_buffer_binding_size);
    let chunks = u64::from(count.div_ceil(256).max(1));
    let lods = model.lod_info.len() as u64;
    if bytes > limits.max_buffer_size
        || ((resolved.gpu_generation || resolved.gpu_compaction) && bytes > storage_limit)
        || (resolved.gpu_compaction
            && (chunks > 256 * 256
                || chunks.div_ceil(256) > u64::from(limits.max_compute_workgroups_per_dimension)
                || lods > u64::from(limits.max_compute_workgroups_per_dimension)
                || chunks * lods * 4 > storage_limit))
    {
        return Err(CornFieldError::BufferLimit);
    }
    Ok(count)
}

fn prepare_fields(
    mut commands: Commands,
    fields: Query<(
        Entity,
        &MainEntity,
        &ExtractedCornField,
        Option<&mut StoredCornField>,
        Has<InvalidCornField>,
    )>,
    orphans: Query<Entity, (With<StoredCornField>, Without<ExtractedCornField>)>,
    assets: CornAssets,
    meshes: Res<RenderAssets<RenderMesh>>,
    cache: Res<CornPipelineCache>,
    device: Res<RenderDevice>,
    features: Res<SystemFeatures>,
    mut allocator: ResMut<CornResourceAllocator>,
    mut dirty: ResMut<DirtySpecializations>,
    mut next_revision: Local<u64>,
) {
    for entity in &orphans {
        commands
            .entity(entity)
            .remove::<(StoredCornField, InvalidCornField)>();
    }
    for (entity, main, field, stored, invalid) in fields {
        // Missing dependencies stay pending and are retried during extraction.
        // Removing stored work also cancels tasks from the previous snapshot.
        if matches!(field.field, CornField::Generated(_)) && field.loaded.is_none() {
            commands.entity(entity).remove::<(StoredCornField, InvalidCornField)>();
            dirty.changed_renderables.insert(*main);
            continue;
        }
        if invalid && !field.needs_preparation {
            continue;
        }
        let (Some(config), Some(model), Some(material)) = (
            assets.pipelines.get(field.pipeline),
            assets.models.get(field.model),
            assets.materials.get(field.material),
        ) else {
            commands
                .entity(entity)
                .remove::<(StoredCornField, InvalidCornField)>();
            dirty.changed_renderables.insert(*main);
            continue;
        };
        let Some(mesh) = meshes.get(model.mesh) else {
            commands
                .entity(entity)
                .remove::<(StoredCornField, InvalidCornField)>();
            dirty.changed_renderables.insert(*main);
            continue;
        };
        let resolved = resolve(config, &features);
        let changed = field.needs_preparation || stored.is_none();
        let mut count = if changed {
            let result = validate_field(
                field,
                config,
                &material.source,
                model,
                mesh,
                &resolved,
                &device.limits(),
            );
            match result {
                Ok(count) => {
                    commands.entity(entity).remove::<InvalidCornField>();
                    dirty.changed_renderables.insert(*main);
                    count
                }
                Err(error) => {
                    warn!("Invalid corn field {main:?}: {error}");
                    commands
                        .entity(entity)
                        .remove::<StoredCornField>()
                        .insert(InvalidCornField(error));
                    dirty.changed_renderables.insert(*main);
                    continue;
                }
            }
        } else {
            stored.as_ref().unwrap().count
        };
        let draw_data = DrawFieldUniform {
            mesh_index: UVec4::new(field.mesh_index.index, 0, 0, 0),
        };
        if let Some(mut stored) = stored {
            if stored.field_revision == field.field_revision
                && stored.config == *config
                && stored.resolved == resolved
            {
                if changed {
                    *next_revision += 1;
                    stored.revision = *next_revision;
                }
                allocator.update_buffer_data(&stored.draw_uniform, Box::new([draw_data]));
                if let Some(task) = &mut stored.task {
                    if let Some(result) = check_ready(task) {
                        stored.task = None;
                        if let Ok(data) = result {
                            store_cpu_generation(
                                &mut stored, data, &mut allocator, &mut next_revision,
                            );
                        }
                    }
                }
                if config.generator == CornGenerator::ProceduralPrepass
                    && matches!(field.field, CornField::Generated(_))
                {
                    if resolved.gpu_generation {
                        stored.generated = false;
                    } else if stored.task.is_none() {
                        let source_field = field.loaded.as_ref().unwrap().clone();
                        if resolved.async_generation {
                            stored.task = Some(
                                AsyncComputeTaskPool::get()
                                    .spawn(async move { generate_instances(&source_field.as_view()).await }),
                            );
                        } else if let Ok(data) = block_on(generate_instances(&source_field.as_view())) {
                            store_cpu_generation(
                                &mut stored, data, &mut allocator, &mut next_revision,
                            );
                        }
                    }
                }
                continue;
            }
        }
        *next_revision += 1;
        let generation = match &field.field {
            CornField::Generated(desc) => GenerationUniform::new(desc),
            _ => GenerationUniform::default(),
        };
        let gen_uniform = data_buffer(
            &mut allocator,
            "corn generation",
            Box::new([generation]),
            BufferUsages::UNIFORM,
        );
        let draw_uniform = data_buffer(
            &mut allocator,
            "corn field draw",
            Box::new([draw_data]),
            BufferUsages::UNIFORM,
        );
        let mut owned_buffers = vec![gen_uniform, draw_uniform];
        let mut source_cpu = None;
        let mut task = None;
        let mut generated = false;
        let source = if let CornField::Manual(data) = &field.field {
            let data = Arc::new(data.clone());
            source_cpu = Some(Arc::clone(&data));
            generated = true;
            let source = data_buffer(
                &mut allocator,
                "corn manual instances",
                Box::new(SharedBufferData(data)),
                BufferUsages::VERTEX
                    | BufferUsages::STORAGE
                    | BufferUsages::COPY_DST
                    | BufferUsages::COPY_SRC,
            );
            owned_buffers.push(source);
            source
        } else {
            let source = blank_buffer(
                &mut allocator,
                "corn generated instances",
                u64::from(count.max(1)) * CornData::BYTES,
                BufferUsages::VERTEX | BufferUsages::STORAGE,
            );
            owned_buffers.push(source);
            if !resolved.gpu_generation || !resolved.gpu_compaction {
                let source_field = field.loaded.as_ref().unwrap().clone();
                if resolved.async_generation {
                    task = Some(
                        AsyncComputeTaskPool::get()
                            .spawn(async move { generate_instances(&source_field.as_view()).await }),
                    );
                } else if let Ok(data) = block_on(generate_instances(&source_field.as_view())) {
                    if !resolved.gpu_generation {
                        count = data.len() as u32;
                    }
                    let data = Arc::new(data);
                    allocator.update_buffer_data(&source, Box::new(SharedBufferData(Arc::clone(&data))));
                    source_cpu = Some(data);
                    generated = !resolved.gpu_generation;
                }
            }
            source
        };
        let generation_bindgroup = if resolved.gpu_generation
            && matches!(field.field, CornField::Generated(_))
            && count > 0
        {
            Some(bindgroup(
                &mut allocator,
                "corn generate",
                cache.layout(CornLayout::Generate),
                &[gen_uniform, source],
            ))
        } else {
            None
        };
        commands.entity(entity).insert(StoredCornField {
            source,
            count,
            resolved,
            generated,
            source_cpu,
            field_revision: field.field_revision,
            config: config.clone(),
            generation_bindgroup,
            draw_uniform,
            draw_bindgroup: None,
            task,
            owned_buffers,
            owned_bindgroups: generation_bindgroup.into_iter().collect(),
            revision: *next_revision,
        });
    }
}

fn make_view_field(
    field: &StoredCornField,
    model: &PreparedCornAsset,
    material: &PreparedCornMaterial,
    allocator: &mut CornResourceAllocator,
    cache: &CornPipelineCache,
) -> ViewCornField {
    let count = field.count;
    let lod_count = model.lod_info.len() as u32;
    let output = blank_buffer(
        allocator,
        "corn compacted instances",
        u64::from(count.max(1)) * CornData::BYTES,
        BufferUsages::VERTEX | BufferUsages::STORAGE,
    );
    let indirect = blank_buffer(
        allocator,
        "corn view indirect",
        u64::from(lod_count) * 20,
        BufferUsages::INDIRECT | BufferUsages::STORAGE,
    );
    let cull_uniform = blank_buffer(allocator, "corn cull uniform", 208, BufferUsages::UNIFORM);
    let mut buffers = vec![output, indirect, cull_uniform];
    let mut bindgroups = Vec::new();
    let mut scans = Vec::new();
    let chunks = count.div_ceil(256).max(1);
    let parents = chunks.div_ceil(256);
    let cull_bindgroup = if field.resolved.gpu_compaction && count > 0 {
        let votes = blank_buffer(
            allocator,
            "corn votes",
            u64::from(count) * 8,
            BufferUsages::STORAGE,
        );
        let prefixes = blank_buffer(
            allocator,
            "corn prefixes",
            u64::from(chunks) * u64::from(lod_count) * 4,
            BufferUsages::STORAGE,
        );
        let parent = blank_buffer(
            allocator,
            "corn parent prefixes",
            u64::from(parents) * u64::from(lod_count) * 4,
            BufferUsages::STORAGE,
        );
        let totals = blank_buffer(
            allocator,
            "corn lod totals",
            u64::from(lod_count) * 4,
            BufferUsages::STORAGE,
        );
        buffers.extend([votes, prefixes, parent, totals]);
        for (values, sums, length, groups) in [
            (prefixes, parent, chunks, parents),
            (parent, totals, parents, 1),
        ] {
            let uniform = data_buffer(
                allocator,
                "corn scan uniform",
                Box::new([ScanUniform {
                    dimensions: UVec4::new(length, groups, lod_count, 0),
                }]),
                BufferUsages::UNIFORM,
            );
            buffers.push(uniform);
            let bg = bindgroup(
                allocator,
                "corn scan",
                &cache.layout(CornLayout::Scan),
                &[uniform, values, sums],
            );
            scans.push(bg);
            bindgroups.push(bg);
        }
        let bg = bindgroup(
            allocator,
            "corn cull",
            &cache.layout(CornLayout::Cull),
            &[
                cull_uniform,
                field.source,
                votes,
                prefixes,
                parent,
                totals,
                indirect,
                output,
                material.cutoff_buffer,
            ],
        );
        bindgroups.push(bg);
        Some(bg)
    } else {
        None
    };
    ViewCornField {
        output,
        indirect,
        cull_uniform,
        cull_bindgroup,
        scans,
        owned_buffers: buffers,
        owned_bindgroups: bindgroups,
        ready: false,
        draws: vec![],
        gpu: field.resolved.gpu_compaction,
        revision: field.revision,
        model_template: model.indirect_buffer,
        material_cutoffs: material.cutoff_buffer,
        mesh_offsets: (0, 0),
        lod_count,
        compaction: Arc::new(CompactionSettings::new(&material.source, &model.lod_info)),
        mesh: model.mesh,
        task: None,
    }
}

fn prepare_view_fields(
    views: Query<(Entity, &ExtractedView, &RenderVisibleEntities)>,
    fields: Query<(&ExtractedCornField, &StoredCornField)>,
    assets: CornAssets,
    cache: Res<CornPipelineCache>,
    mesh_allocator: Res<MeshAllocator>,
    phases: Res<ViewBinnedRenderPhases<Opaque3d>>,
    mut view_fields: ResMut<CornViewFields>,
    mut allocator: ResMut<CornResourceAllocator>,
) {
    let mut alive: HashSet<(Entity, Entity)> = HashSet::default();
    for (camera, view, visible) in &views {
        let Some(phase) = phases.get(&view.retained_view_entity) else {
            continue;
        };
        let Some(visible) = visible.get::<CornField>() else {
            continue;
        };
        for (&entity, &main) in visible.iter_visible() {
            if !phase
                .non_mesh_items
                .values()
                .any(|bin| bin.entities.contains_key(&main))
            {
                continue;
            }
            let Ok((extracted, stored)) = fields.get(entity) else {
                continue;
            };
            if stored.count == 0 {
                continue;
            }
            let (Some(model), Some(material)) = (
                assets.models.get(extracted.model),
                assets.materials.get(extracted.material),
            ) else {
                continue;
            };
            if model.lod_info.is_empty() {
                continue;
            }
            let (Some(vertex), Some(index)) = (
                mesh_allocator.mesh_vertex_slice(&model.mesh),
                mesh_allocator.mesh_index_slice(&model.mesh),
            ) else {
                continue;
            };
            let key = (camera, entity);
            alive.insert(key);
            let stale = view_fields.get(&key).is_some_and(|v| {
                v.revision != stored.revision
                    || v.compaction.lods() != model.lod_info
                    || v.mesh != model.mesh
                    || v.model_template != model.indirect_buffer
                    || v.material_cutoffs != material.cutoff_buffer
                    || v.owned_bindgroups
                        .iter()
                        .any(|&bg| !allocator.bindgroup_exists(bg))
            });
            if stale {
                let old = view_fields.remove(&key).unwrap();
                release_view(&old, &mut allocator);
            }
            let state = view_fields.entry(key).or_insert_with(|| {
                make_view_field(stored, model, material, &mut allocator, &cache)
            });
            let mesh_offsets = (index.range.start, vertex.range.start);
            if !state.gpu && state.mesh_offsets != mesh_offsets && !state.draws.is_empty() {
                for draw in &mut state.draws {
                    draw.first_index = draw.first_index - state.mesh_offsets.0 + mesh_offsets.0;
                    draw.base_vertex = mesh_offsets.1 as i32;
                }
                allocator.update_buffer_data(&state.indirect, Box::new(state.draws.clone()));
            }
            state.mesh_offsets = mesh_offsets;
            if state.gpu {
                // The prepass sets readiness after all compute dispatches are recorded.
                state.ready = false;
                let clip = view.clip_from_world.unwrap_or_else(|| {
                    view.clip_from_view * view.world_from_view.to_matrix().inverse()
                });
                let uniform = CullUniform {
                    world_from_field: extracted.world_from_field,
                    planes: frustum_planes(clip),
                    camera_radius: view
                        .world_from_view
                        .translation()
                        .extend(extracted.radius * transform_stretch(extracted.world_from_field)),
                    dimensions: UVec4::new(
                        stored.count,
                        state.lod_count,
                        stored.count.div_ceil(256),
                        u32::from(material.frustum_culling),
                    ),
                    mesh_offsets: UVec4::new(index.range.start, vertex.range.start, 0, 0),
                };
                allocator.update_buffer_data(&state.cull_uniform, Box::new([uniform]));
            } else {
                let Some(instances) = stored.source_cpu.clone() else {
                    continue;
                };
                let clip = view.clip_from_world.unwrap_or_else(|| {
                    view.clip_from_view * view.world_from_view.to_matrix().inverse()
                });
                if state.task.is_none() {
                    let world = extracted.world_from_field;
                    let camera = view.world_from_view.translation();
                    let radius = extracted.radius;
                    let settings = Arc::clone(&state.compaction);
                    let job = async move {
                        compact_with(
                            &instances,
                            CompactionView {
                                world_from_field: world,
                                camera,
                                planes: frustum_planes(clip),
                                radius,
                            },
                            &settings,
                        )
                        .await
                    };
                    if stored.resolved.async_compaction {
                        state.task = Some(AsyncComputeTaskPool::get().spawn(job));
                    } else {
                        let (output, draws) = block_on(job);
                        upload_compacted(state, output, draws, &mut allocator);
                    }
                }
                if let Some(task) = &mut state.task {
                    if let Some((output, draws)) = check_ready(task) {
                        state.task = None;
                        upload_compacted(state, output, draws, &mut allocator);
                    }
                }
            }
        }
    }
    view_fields.retain(|key, state| {
        if alive.contains(key) {
            true
        } else {
            release_view(state, &mut allocator);
            false
        }
    });
}
fn upload_compacted(
    state: &mut ViewCornField,
    output: Vec<CornData>,
    mut draws: Vec<CornIndirect>,
    allocator: &mut CornResourceAllocator,
) {
    for draw in &mut draws {
        draw.first_index += state.mesh_offsets.0;
        draw.base_vertex = state.mesh_offsets.1 as i32;
    }
    if !output.is_empty() {
        allocator.update_buffer_data(&state.output, Box::new(output));
    }
    allocator.update_buffer_data(&state.indirect, Box::new(draws.clone()));
    state.draws = draws;
    state.ready = true;
}

fn prepare_uniforms(
    mut uniforms: ResMut<CornMeshUniforms>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    uniforms.write_buffer(&device, &queue);
}
fn prepare_draw_bindgroups(
    uniforms: Res<CornMeshUniforms>,
    models: Res<RenderAssets<PreparedCornAsset>>,
    mesh_allocator: Res<MeshAllocator>,
    metadata_fallback: Res<MeshMetadataFallbackBuffer>,
    cache: Res<CornPipelineCache>,
    device: Res<RenderDevice>,
    allocator: Res<CornResourceAllocator>,
    mut fields: Query<(&ExtractedCornField, &mut StoredCornField)>,
) {
    for (extracted, mut field) in &mut fields {
        field.draw_bindgroup = uniforms.binding().and_then(|mesh| {
            let model = models.get(extracted.model)?;
            // Uncompressed meshes may have no metadata allocation.
            let metadata = mesh_allocator
                .mesh_metadata_slice(&model.mesh)
                .map(|slice| slice.buffer)
                .unwrap_or(&metadata_fallback.buffer);
            let uniform = allocator.get_buffer(&field.draw_uniform)?;
            Some(crate::shaders::get_mesh_bindgroup(
                &device,
                &cache.mesh_layout(),
                mesh,
                metadata,
                uniform,
            ))
        });
    }
}

fn dispatch_grid(groups: u32, limit: u32) -> (u32, u32) {
    let x = groups.min(limit).max(1);
    (x, groups.div_ceil(x))
}
/// Compute phases have their own items because Bevy's draw phases operate on
/// render passes. They are queued with the opaque phase in `queue_fields`.
#[derive(Resource, Default)]
pub struct CornPrepassPhases {
    pub generation: HashMap<Entity, Vec<CornGeneration>>,
    pub culling: HashMap<Entity, Vec<CornCulling>>,
}
pub struct CornGeneration {
    pub entity: Entity,
    pub pipeline: CachedComputePipelineId,
}
pub struct CornCulling {
    pub entity: Entity,
    pub vote: CachedComputePipelineId,
    pub finalize: CachedComputePipelineId,
    pub compact: CachedComputePipelineId,
    pub scan: CachedComputePipelineId,
}

fn generation_prepass(
    view: ViewQuery<&ExtractedView>,
    phases: Res<CornPrepassPhases>,
    mut fields: Query<&mut StoredCornField>,
    allocator: Res<CornResourceAllocator>,
    pipelines: Res<PipelineCache>,
    device: Res<RenderDevice>,
    settings: Res<CornRenderSettings>,
    mut context: RenderContext,
) {
    let Some(items) = phases.generation.get(&view.entity()) else {
        return;
    };
    let recorder = context.diagnostic_recorder();
    let diagnostics = if settings.performance_logging {
        recorder.as_deref()
    } else {
        None
    };
    for item in items {
        let Ok(mut field) = fields.get_mut(item.entity) else {
            continue;
        };
        // A field shared by several cameras is generated once per frame.
        if field.generated {
            continue;
        }
        let (Some(pipeline), Some(bg)) = (
            pipelines.get_compute_pipeline(item.pipeline),
            field
                .generation_bindgroup
                .and_then(|bg| allocator.get_bindgroup(bg)),
        ) else {
            continue;
        };
        let mut pass = context
            .command_encoder()
            .begin_compute_pass(&ComputePassDescriptor {
                label: Some("corn generate"),
                ..default()
            });
        let span = diagnostics.pass_span(&mut pass, "corn/generate");
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bg, &[]);
        let (x, y) = dispatch_grid(
            field.count.div_ceil(128),
            device.limits().max_compute_workgroups_per_dimension,
        );
        pass.dispatch_workgroups(x, y, 1);
        span.end(&mut pass);
        field.generated = true;
    }
}

fn culling_prepass(
    view: ViewQuery<&ExtractedView>,
    phases: Res<CornPrepassPhases>,
    fields: Query<&StoredCornField>,
    mut view_fields: ResMut<CornViewFields>,
    allocator: Res<CornResourceAllocator>,
    pipelines: Res<PipelineCache>,
    device: Res<RenderDevice>,
    settings: Res<CornRenderSettings>,
    mut context: RenderContext,
) {
    let camera = view.entity();
    let Some(items) = phases.culling.get(&camera) else {
        return;
    };
    let limit = device.limits().max_compute_workgroups_per_dimension;
    let recorder = context.diagnostic_recorder();
    let diagnostics = if settings.performance_logging {
        recorder.as_deref()
    } else {
        None
    };
    for item in items {
        let Ok(field) = fields.get(item.entity) else {
            continue;
        };
        if !field.generated {
            continue;
        }
        let Some(state) = view_fields.get_mut(&(camera, item.entity)) else {
            continue;
        };
        let (Some(vote), Some(finalize), Some(compact), Some(scan)) = (
            pipelines.get_compute_pipeline(item.vote),
            pipelines.get_compute_pipeline(item.finalize),
            pipelines.get_compute_pipeline(item.compact),
            pipelines.get_compute_pipeline(item.scan),
        ) else {
            continue;
        };
        let (Some(cull), Some(scan_a), Some(scan_b), Some(template), Some(indirect)) = (
            state
                .cull_bindgroup
                .and_then(|bg| allocator.get_bindgroup(bg)),
            state
                .scans
                .first()
                .and_then(|&bg| allocator.get_bindgroup(bg)),
            state
                .scans
                .get(1)
                .and_then(|&bg| allocator.get_bindgroup(bg)),
            allocator.get_buffer(&state.model_template),
            allocator.get_buffer(&state.indirect),
        ) else {
            continue;
        };
        let encoder = context.command_encoder();
        // Reset index offsets before finalize adds the current mesh slab offsets.
        encoder.copy_buffer_to_buffer(template, 0, indirect, 0, u64::from(state.lod_count) * 20);
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("corn cull and compact"),
            ..default()
        });
        let span = diagnostics.pass_span(&mut pass, "corn/cull");
        let chunks = field.count.div_ceil(256);
        let (x, y) = dispatch_grid(chunks, limit);
        pass.set_pipeline(vote);
        pass.set_bind_group(0, cull, &[]);
        pass.dispatch_workgroups(x, y, 1);
        pass.set_pipeline(scan);
        pass.set_bind_group(0, scan_a, &[]);
        pass.dispatch_workgroups(chunks.div_ceil(256), state.lod_count, 1);
        pass.set_bind_group(0, scan_b, &[]);
        pass.dispatch_workgroups(1, state.lod_count, 1);
        pass.set_pipeline(finalize);
        pass.set_bind_group(0, cull, &[]);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(compact);
        pass.dispatch_workgroups(x, y, 1);
        span.end(&mut pass);
        state.ready = true;
    }
}

type DrawCorn = (
    SetItemPipeline,
    SetMeshViewBindGroup<0>,
    SetMeshViewBindingArrayBindGroup<1>,
    SetCornMeshBindGroup<2>,
    SetCornMaterialBindGroup<3>,
    DrawCornField,
);

struct SetCornMeshBindGroup<const I: usize>;
impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetCornMeshBindGroup<I> {
    type Param = ();
    type ViewQuery = ();
    type ItemQuery = (Read<ExtractedCornField>, Read<StoredCornField>);
    fn render<'w>(
        _: &P,
        _: (),
        field: Option<(&'w ExtractedCornField, &'w StoredCornField)>,
        _: SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some((extracted, field)) = field else {
            return RenderCommandResult::Skip;
        };
        let Some(bg) = &field.draw_bindgroup else {
            return RenderCommandResult::Skip;
        };
        let offset = extracted
            .mesh_index
            .dynamic_offset
            .map(|offset| offset.get());
        pass.set_bind_group(I, bg, offset.as_slice());
        RenderCommandResult::Success
    }
}

struct SetCornMaterialBindGroup<const I: usize>;
impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetCornMaterialBindGroup<I> {
    type Param = (
        SRes<CornResourceAllocator>,
        SRes<RenderAssets<PreparedCornMaterial>>,
    );
    type ViewQuery = ();
    type ItemQuery = Read<ExtractedCornField>;
    fn render<'w>(
        _: &P,
        _: (),
        field: Option<&'w ExtractedCornField>,
        (allocator, materials): SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some(field) = field else {
            return RenderCommandResult::Skip;
        };
        let Some(material) = materials.into_inner().get(field.material) else {
            return RenderCommandResult::Skip;
        };
        let Some(bg) = allocator.into_inner().get_bindgroup(material.bindgroup) else {
            return RenderCommandResult::Skip;
        };
        pass.set_bind_group(I, bg, &[]);
        RenderCommandResult::Success
    }
}
struct DrawCornField;
impl RenderCommand<Opaque3d> for DrawCornField {
    type Param = (
        SRes<CornResourceAllocator>,
        SRes<CornViewFields>,
        SRes<RenderAssets<PreparedCornAsset>>,
        SRes<RenderAssets<RenderMesh>>,
        SRes<MeshAllocator>,
    );
    type ViewQuery = Entity;
    type ItemQuery = (Read<ExtractedCornField>, Read<StoredCornField>);
    fn render<'w>(
        item: &Opaque3d,
        camera: Entity,
        field: Option<(&'w ExtractedCornField, &'w StoredCornField)>,
        (allocator, states, models, meshes, mesh_allocator): SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let allocator = allocator.into_inner();
        let states = states.into_inner();
        let Some((extracted, field)) = field else {
            return RenderCommandResult::Skip;
        };
        let Some(state) = states.get(&(camera, item.entity())).filter(|v| v.ready) else {
            return RenderCommandResult::Skip;
        };
        let (Some(model), Some(output)) = (
            models.into_inner().get(extracted.model),
            allocator.get_buffer(&state.output),
        ) else {
            return RenderCommandResult::Skip;
        };
        let mesh_allocator = mesh_allocator.into_inner();
        let (Some(mesh), Some(vertex), Some(index)) = (
            meshes.into_inner().get(model.mesh),
            mesh_allocator.mesh_vertex_slice(&model.mesh),
            mesh_allocator.mesh_index_slice(&model.mesh),
        ) else {
            return RenderCommandResult::Skip;
        };
        let RenderMeshBufferInfo::Indexed { index_format, .. } = mesh.buffer_info else {
            return RenderCommandResult::Skip;
        };
        pass.set_vertex_buffer(0, vertex.buffer.slice(..));
        pass.set_vertex_buffer(1, output.slice(..));
        pass.set_index_buffer(index.buffer.slice(..), index_format);
        if !state.gpu {
            for draw in &state.draws {
                if draw.instance_count != 0 {
                    pass.draw_indexed(
                        draw.first_index..draw.first_index + draw.index_count,
                        draw.base_vertex,
                        draw.first_instance..draw.first_instance + draw.instance_count,
                    );
                }
            }
        } else {
            let Some(indirect) = allocator.get_buffer(&state.indirect) else {
                return RenderCommandResult::Skip;
            };
            if field.resolved.draw_mode == (CornDrawMode::Gpu { multi_draw: true }) {
                pass.multi_draw_indexed_indirect(indirect, 0, state.lod_count);
            } else {
                for lod in 0..state.lod_count {
                    pass.draw_indexed_indirect(indirect, u64::from(lod) * 20);
                }
            }
        }
        RenderCommandResult::Success
    }
}

pub fn install(app: &mut App) {
    app.add_plugins(ExtractResourcePlugin::<CornRenderSettings>::default())
        .sub_app_mut(RenderApp)
        .init_gpu_resource::<CornMeshUniforms>()
        .init_gpu_resource::<SystemFeatures>()
        .init_resource::<PendingCornQueues>()
        .init_resource::<CornViewFields>()
        .init_resource::<CornPrepassPhases>()
        .add_render_command::<Opaque3d, DrawCorn>()
        .add_systems(ExtractSchedule, extract_fields)
        .add_systems(
            Render,
            (
                prepare_fields.in_set(RenderSystems::Specialize),
                queue_fields
                    .in_set(RenderSystems::QueueMeshes)
                    .after(bevy::pbr::queue_material_meshes),
                (prepare_view_fields, prepare_uniforms)
                    .chain()
                    .in_set(RenderSystems::PrepareResources)
                    .before(CornResourceAllocator::prepare_buffers),
                prepare_draw_bindgroups
                    .in_set(RenderSystems::PrepareBindGroups)
                    .after(CornResourceAllocator::prepare_bindgroups),
            ),
        )
        .add_systems(
            Core3d,
            (generation_prepass, culling_prepass)
                .chain()
                .in_set(Core3dSystems::Prepass)
                .before(main_opaque_pass_3d),
        );
}
