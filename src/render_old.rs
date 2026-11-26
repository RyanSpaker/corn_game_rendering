//! Corn's retained opaque phase, preparation stages, and Core3d compute prepass.
pub use crate::extract::{
    ExtractedCornField, InvalidCornField, ResolvedCornConfig, StoredCornField,
};
use crate::{
    CornFieldError,
    algorithms::compact::{
        CompactionSettings, CompactionView, compact_with, frustum_planes, transform_stretch,
    },
    asset::PreparedCornAsset,
    diagnostics::CornRenderSettings,
    extract::{
        CornGenerationTask, CpuCornInstances, GpuCornGeneration, ProceduralCornField,
        upload_instances,
    },
    field::CornField,
    material::PreparedCornMaterial,
    pipeline::CornDrawMode,
    shaders::{ComputeKey, CornLayout, CornPipelineCache, DrawKey},
    uniforms::{CornData, CornIndirect, CullUniform, DrawFieldUniform, ScanUniform},
    util::resource_allocator::{
        BufferData, CornBindGroupDesc, CornBindGroupResource, CornBufferDesc,
        CornResourceAllocator, CornResourceId,
    },
};
use bevy::{
    core_pipeline::{
        core_3d::{Opaque3d, Opaque3dBatchSetKey, Opaque3dBinKey, main_opaque_pass_3d},
        schedule::{Core3d, Core3dSystems},
    },
    ecs::system::{
        SystemParam, SystemParamItem,
        lifetimeless::{Read, SRes},
    },
    extract::MainEntityHashSet,
    pbr::{
        MeshPipelineKey, MeshTransforms, MeshUniform, SetMeshViewBindGroup,
        SetMeshViewBindingArrayBindGroup, ViewKeyCache,
    },
    platform::collections::{HashMap, HashSet},
    prelude::*,
    render::{
        GpuResourceAppExt, Render, RenderApp, RenderSystems,
        camera::{DirtySpecializations, PendingQueues},
        diagnostic::RecordDiagnostics,
        extract_resource::ExtractResourcePlugin,
        material_bind_groups::MaterialBindGroupSlot,
        mesh::{
            MeshMetadataFallbackBuffer, RenderMesh, RenderMeshBufferInfo, allocator::MeshAllocator,
        },
        render_asset::RenderAssets,
        render_phase::{
            AddRenderCommand, BinnedRenderPhaseType, DrawFunctions, InputUniformIndex, PhaseItem,
            RenderCommand, RenderCommandResult, SetItemPipeline, TrackedRenderPass,
            ViewBinnedRenderPhases,
        },
        render_resource::*,
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        view::{ExtractedView, RenderVisibleEntities},
    },
    tasks::{AsyncComputeTaskPool, Task, block_on, futures::check_ready},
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

#[derive(Resource, Default, Deref, DerefMut)]
pub struct PendingCornQueues(pub PendingQueues);

#[derive(SystemParam)]
struct CornAssets<'w> {
    models: Res<'w, RenderAssets<PreparedCornAsset>>,
    materials: Res<'w, RenderAssets<PreparedCornMaterial>>,
}
#[derive(SystemParam)]
struct CornCaches<'w> {
    cache: Res<'w, CornPipelineCache>,
    pipeline_cache: Res<'w, PipelineCache>,
    specialized: ResMut<'w, SpecializedMeshPipelines<CornPipelineCache>>,
    compute_specialized: ResMut<'w, SpecializedComputePipelines<CornPipelineCache>>,
}
fn queue_fields(
    mut commands: Commands,
    CornCaches {
        cache,
        pipeline_cache,
        mut specialized,
        mut compute_specialized,
    }: CornCaches,
    draw_functions: Res<DrawFunctions<Opaque3d>>,
    assets: CornAssets,
    meshes: Res<RenderAssets<RenderMesh>>,
    mesh_allocator: Res<MeshAllocator>,
    fields: Query<(
        &ExtractedCornField,
        Option<&StoredCornField>,
        Has<InvalidCornField>,
        Option<&GpuCornGeneration>,
        Has<ProceduralCornField>,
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
        for (&entity, &main) in dirty.iter_to_queue(
            view.retained_view_entity,
            visible,
            &pending.prev_frame,
            &mut mesh_instances_queued_this_iteration_scratch_space,
        ) {
            let Ok((field, stored, invalid, _, _)) = fields.get(entity) else {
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
            // Assets stop at their first consumer; source extraction and CPU
            // generation can already have completed while these assets load.
            let asset_error = material
                .source
                .internally_valid()
                .and_then(|()| check_model(model, mesh));
            if let Err(error) = asset_error {
                commands.entity(entity).insert(InvalidCornField(error));
                continue;
            }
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
            let Ok((extracted, Some(field), false, generation, procedural)) = fields.get(entity)
            else {
                continue;
            };
            if field.count == 0
                || !phase.non_mesh_items.iter().any(|((key, _), bin)| {
                    key.draw_function == draw_function && bin.entities.contains_key(&main)
                })
            {
                continue;
            }
            if let Some(generation) = generation.filter(|_| !field.generated || procedural) {
                let hexagonal = generation.hexagonal;
                let pipeline = compute_specialized.specialize(
                    &pipeline_cache,
                    &cache,
                    ComputeKey::Generate { hexagonal },
                );
                prepasses
                    .generation
                    .entry(camera)
                    .or_default()
                    .push(CornGeneration { entity, pipeline });
            }
            if extracted.resolved.gpu_compaction {
                let vote =
                    compute_specialized.specialize(&pipeline_cache, &cache, ComputeKey::Vote);
                let finalize =
                    compute_specialized.specialize(&pipeline_cache, &cache, ComputeKey::Finalize);
                let compact =
                    compute_specialized.specialize(&pipeline_cache, &cache, ComputeKey::Compact);
                let scan =
                    compute_specialized.specialize(&pipeline_cache, &cache, ComputeKey::Scan);
                prepasses
                    .culling
                    .entry(camera)
                    .or_default()
                    .push(CornCulling {
                        entity,
                        vote,
                        finalize,
                        compact,
                        scan,
                    });
            }
        }
    }
    pending.expire_stale_views(&alive);
}

/// Poll extraction-created jobs before allocating per-view buffers. Completed
/// uploads keep CPU instances only if compaction needs them.
fn prepare_generation(
    mut commands: Commands,
    mut fields: Query<(
        Entity,
        &ExtractedCornField,
        &mut StoredCornField,
        Option<&mut CornGenerationTask>,
        Has<ProceduralCornField>,
        Has<GpuCornGeneration>,
    )>,
    mut allocator: ResMut<CornResourceAllocator>,
) {
    for (entity, extracted, mut stored, task, procedural, gpu) in &mut fields {
        if procedural && gpu {
            stored.generated = false;
        }
        if let Some(mut task) = task {
            if let Some(data) = check_ready(&mut task.0) {
                upload_instances(
                    entity,
                    &mut stored,
                    extracted.resolved,
                    data,
                    &mut commands,
                    &mut allocator,
                );
                commands.entity(entity).remove::<CornGenerationTask>();
            }
        }
    }
}

fn check_model(model: &PreparedCornAsset, mesh: &RenderMesh) -> Result<(), CornFieldError> {
    let RenderMeshBufferInfo::Indexed { count, .. } = mesh.buffer_info else {
        return Err(CornFieldError::InvalidModel);
    };
    if model.lod_info.is_empty()
        || model.lod_info.iter().any(|lod| {
            lod.index_count == 0
                || lod
                    .index_offset
                    .checked_add(lod.index_count)
                    .is_none_or(|end| end > count as usize)
        })
    {
        return Err(CornFieldError::InvalidModel);
    }
    Ok(())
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
    revision: (u64, u64),
    source: CornResourceId,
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

pub(crate) fn data_buffer(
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
pub(crate) fn blank_buffer(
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
pub(crate) fn bindgroup(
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

/// Check view-specific allocations at the point where the LOD count is known.
/// Source-buffer capacity has already been checked during extraction.
fn check_view_capacity(
    count: u32,
    lods: usize,
    gpu: bool,
    limits: &bevy::render::settings::WgpuLimits,
) -> Result<(), CornFieldError> {
    let bytes = u64::from(count.max(1)) * CornData::BYTES;
    let chunks = u64::from(count.div_ceil(256).max(1));
    let lods = lods as u64;
    let indirect = lods * size_of::<CornIndirect>() as u64;
    let storage_limit = u64::from(limits.max_storage_buffer_binding_size);
    let dispatch_limit = u64::from(limits.max_compute_workgroups_per_dimension);
    if bytes > limits.max_buffer_size
        || indirect > limits.max_buffer_size
        || (gpu
            && (bytes > storage_limit
                || indirect > storage_limit
                || chunks > 256 * 256
                || chunks > dispatch_limit * dispatch_limit
                || chunks.div_ceil(256) > dispatch_limit
                || lods > dispatch_limit
                || chunks * lods * 4 > storage_limit
                || u64::from(count) * 8 > storage_limit))
    {
        return Err(CornFieldError::BufferLimit);
    }
    Ok(())
}

fn make_view_field(
    extracted: &ExtractedCornField,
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
    let cull_bindgroup = if extracted.resolved.gpu_compaction && count > 0 {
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
        gpu: extracted.resolved.gpu_compaction,
        revision: (extracted.revision, field.revision),
        source: field.source,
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
    mut commands: Commands,
    device: Res<RenderDevice>,
    views: Query<(Entity, &ExtractedView, &RenderVisibleEntities)>,
    fields: Query<
        (
            &ExtractedCornField,
            &StoredCornField,
            Option<&CpuCornInstances>,
        ),
        Without<InvalidCornField>,
    >,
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
            let Ok((extracted, stored, cpu)) = fields.get(entity) else {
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
            if let Err(error) = check_view_capacity(
                stored.count,
                model.lod_info.len(),
                extracted.resolved.gpu_compaction,
                &device.limits(),
            ) {
                commands.entity(entity).insert(InvalidCornField(error));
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
                v.revision != (extracted.revision, stored.revision)
                    || v.source != stored.source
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
                make_view_field(extracted, stored, model, material, &mut allocator, &cache)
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
                let Some(CpuCornInstances(instances)) = cpu else {
                    continue;
                };
                let instances = Arc::clone(instances);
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
                    if extracted.resolved.async_compaction {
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
    mut fields: Query<(&ExtractedCornField, &mut StoredCornField)>,
    mut allocator: ResMut<CornResourceAllocator>,
) {
    uniforms.clear();
    for (field, mut stored) in &mut fields {
        let affine = bevy::math::Affine3::from_mat4(field.world_from_field);
        let index = uniforms.push(MeshUniform::new(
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
            None,
        ));
        allocator.update_buffer_data(
            &stored.draw_uniform,
            Box::new([DrawFieldUniform {
                mesh_index: UVec4::new(index.index, 0, 0, 0),
            }]),
        );
        stored.mesh_index = Some(index);
    }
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
    mut fields: Query<(&mut StoredCornField, &GpuCornGeneration), Without<InvalidCornField>>,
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
        let Ok((mut field, generation)) = fields.get_mut(item.entity) else {
            continue;
        };
        // A field shared by several cameras is generated once per frame.
        if field.generated {
            continue;
        }
        let (Some(pipeline), Some(bg)) = (
            pipelines.get_compute_pipeline(item.pipeline),
            allocator.get_bindgroup(generation.bindgroup),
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
    fields: Query<&StoredCornField, Without<InvalidCornField>>,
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
        let Some((_, field)) = field else {
            return RenderCommandResult::Skip;
        };
        let Some(bg) = &field.draw_bindgroup else {
            return RenderCommandResult::Skip;
        };
        let Some(index) = &field.mesh_index else {
            return RenderCommandResult::Skip;
        };
        let offset = index.dynamic_offset.map(|offset| offset.get());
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
        let Some((extracted, _)) = field else {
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
            if extracted.resolved.draw_mode == (CornDrawMode::Gpu { multi_draw: true }) {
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
        .init_resource::<PendingCornQueues>()
        .init_resource::<CornViewFields>()
        .init_resource::<CornPrepassPhases>()
        .add_render_command::<Opaque3d, DrawCorn>()
        .add_systems(
            Render,
            (
                queue_fields
                    .in_set(RenderSystems::QueueMeshes)
                    .after(bevy::pbr::queue_material_meshes),
                (prepare_generation, prepare_view_fields, prepare_uniforms)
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

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::ecs::system::RunSystemOnce;

    #[test]
    fn completed_generation_updates_count_and_drops_unneeded_cpu_data() {
        let mut world = World::new();
        world.init_resource::<CornResourceAllocator>();
        let (source, draw_uniform) = {
            let mut allocator = world.resource_mut::<CornResourceAllocator>();
            (
                blank_buffer(&mut allocator, "test source", 32 * 8, BufferUsages::STORAGE),
                blank_buffer(&mut allocator, "test draw", 16, BufferUsages::UNIFORM),
            )
        };
        let resolved = ResolvedCornConfig {
            gpu_generation: false,
            async_generation: true,
            gpu_compaction: true,
            async_compaction: false,
            draw_mode: CornDrawMode::Gpu { multi_draw: false },
        };
        let pool = AsyncComputeTaskPool::get_or_init(bevy::tasks::TaskPool::new);
        let entity = world
            .spawn((
                ExtractedCornField {
                    model: Handle::<crate::asset::CornAsset>::default().id(),
                    material: Handle::<crate::material::CornMaterial>::default().id(),
                    resolved,
                    world_from_field: Mat4::IDENTITY,
                    radius: 1.,
                    revision: 0,
                },
                StoredCornField {
                    source,
                    count: 8,
                    generated: false,
                    revision: 0,
                    draw_uniform,
                    draw_bindgroup: None,
                    mesh_index: None,
                },
                CornGenerationTask(pool.spawn(async { vec![CornData::default(); 2] })),
            ))
            .id();
        for _ in 0..100 {
            world.run_system_once(prepare_generation).unwrap();
            if world.get::<CornGenerationTask>(entity).is_none() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(world.get::<CornGenerationTask>(entity).is_none());
        assert!(world.get::<CpuCornInstances>(entity).is_none());
        let stored = world.get::<StoredCornField>(entity).unwrap();
        assert_eq!(stored.count, 2);
        assert_eq!(stored.revision, 1);
        assert!(stored.generated);
        assert_eq!(stored.source, source);
    }

    #[test]
    fn view_limits_apply_only_to_the_resources_that_use_them() {
        let mut limits = bevy::render::settings::WgpuLimits::default();
        limits.max_buffer_size = 1 << 32;
        limits.max_storage_buffer_binding_size = 1 << 30;
        limits.max_compute_workgroups_per_dimension = 65_535;
        assert!(check_view_capacity(256u32.pow(3), 3, true, &limits).is_ok());
        assert_eq!(
            check_view_capacity(256u32.pow(3) + 1, 3, true, &limits),
            Err(CornFieldError::BufferLimit)
        );
        assert!(check_view_capacity(256u32.pow(3) + 1, 3, false, &limits).is_ok());
        limits.max_compute_workgroups_per_dimension = 1;
        assert_eq!(
            check_view_capacity(257, 1, true, &limits),
            Err(CornFieldError::BufferLimit)
        );
        assert_eq!(
            check_view_capacity(1, 2, true, &limits),
            Err(CornFieldError::BufferLimit)
        );
        assert!(check_view_capacity(257, 2, false, &limits).is_ok());
        limits.max_buffer_size = 31;
        assert_eq!(
            check_view_capacity(1, 1, false, &limits),
            Err(CornFieldError::BufferLimit)
        );
    }
}
