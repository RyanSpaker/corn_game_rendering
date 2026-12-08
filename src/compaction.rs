//! Per-field compaction. All views draw the result classified by the main camera.
use std::sync::Arc;

use bevy::{
    core_pipeline::{Core3d, Core3dSystems},
    ecs::schedule::ScheduleLabel,
    material::descriptor::CachedComputePipelineId,
    prelude::*,
    render::{
        Render, RenderApp, RenderSystems,
        camera::ExtractedCamera,
        diagnostic::RecordDiagnostics,
        extract_component::{ExtractComponent, ExtractComponentPlugin},
        mesh::allocator::MeshAllocator,
        render_asset::RenderAssets,
        render_resource::{
            BufferUsages, ComputePassDescriptor, PipelineCache, SpecializedComputePipelines,
        },
        renderer::{RenderContext, RenderDevice},
        view::ExtractedView,
    },
    tasks::{AsyncComputeTaskPool, Task, block_on, futures::check_ready},
};

use crate::{
    CornFieldError,
    algorithms::compact::{
        CompactionSettings, CompactionView, compact_with, frustum_planes, transform_stretch,
    },
    asset::{CornLOD, PreparedCornAsset},
    diagnostics::CornRenderSettings,
    extract::{ExtractedCornField, InvalidCornField},
    generation::{CpuGeneration, GpuGeneration},
    material::{CornMaterial, PreparedCornMaterial},
    resource_allocator::{
        CornBindGroupDesc, CornBindGroupResource, CornBindgroupHandle, CornBuffer,
        CornBufferHandle, CornInstanceData, CornResourceAllocator,
    },
    shaders::{ComputeKey, CornLayout, CornPipelineCache},
    uniforms::{CornData, CornIndirect, CullUniform, ScanUniform},
};

const CHUNK_SIZE: u32 = 256;

/// Selects the camera used for every field's culling and LOD selection.
/// Without a marker, the first active Core3d camera by order and entity is used.
#[derive(Component, Clone, Copy, Default, ExtractComponent)]
#[extract_app(RenderApp)]
pub struct CornMainCamera;

#[derive(Resource, Default)]
pub(crate) struct MainCompactionCamera(pub(crate) Option<(Vec3, [Vec4; 6])>);

fn select_main_camera(
    views: Query<(
        Entity,
        &ExtractedCamera,
        &ExtractedView,
        Has<CornMainCamera>,
    )>,
    mut main: ResMut<MainCompactionCamera>,
) {
    main.0 = views
        .iter()
        .filter(|(_, camera, _, _)| camera.schedule == Core3d.intern())
        .min_by_key(|(entity, camera, _, marked)| (!*marked, camera.order, entity.to_bits()))
        .map(|(_, _, view, _)| {
            let clip = view.clip_from_world.unwrap_or_else(|| {
                view.clip_from_view * view.world_from_view.to_matrix().inverse()
            });
            (view.world_from_view.translation(), frustum_planes(clip))
        });
}

pub(crate) fn field_view(field: &ExtractedCornField, camera: &(Vec3, [Vec4; 6])) -> CompactionView {
    CompactionView {
        world_from_field: Mat4::from(field.mesh_transforms.world_from_local),
        camera: camera.0,
        planes: camera.1,
        radius: field.radius,
    }
}

fn allocate(allocator: &mut CornResourceAllocator, buffer: CornBuffer) -> CornBufferHandle {
    let id = allocator.allocate_buffer(buffer);
    allocator.get_buffer_handle(&id).unwrap()
}

fn bindgroup(
    allocator: &mut CornResourceAllocator,
    cache: &CornPipelineCache,
    layout: CornLayout,
    resources: Vec<CornBindGroupResource>,
) -> CornBindgroupHandle {
    let id = allocator.allocate_bindgroup(CornBindGroupDesc::new(
        Some("corn::compaction::bindgroup"),
        cache.layout(layout).clone(),
        resources
            .into_iter()
            .enumerate()
            .map(|(index, resource)| (index as u32, resource))
            .collect(),
    ));
    allocator.get_bindgroup_handle(&id).unwrap()
}

/// GPU classification, hierarchical scans, indirect arguments, and stable scatter.
/// Keep this component on the render entity while GPU compaction is selected.
/// Recreate it when the model or material's compaction settings change.
#[derive(Component)]
pub struct GpuCompaction {
    /// Vote, scan, finalize, compact.
    pipelines: Option<[CachedComputePipelineId; 4]>,
    cull_uniform: CornBufferHandle,
    cull_bindgroup: CornBindgroupHandle,
    scan_uniforms: [CornBufferHandle; 2],
    scan_bindgroups: [CornBindgroupHandle; 2],
    /// Retain ownership of scratch allocations referenced by the bind groups.
    _scratch: [CornBufferHandle; 4],
    pub compacted_buffer: CornBufferHandle,
    pub indirect_buffer: CornBufferHandle,
    model_template: CornBufferHandle,
    _cutoffs: CornBufferHandle,
    lod_count: u32,
    frustum_culling: bool,
    count: u32,
    prepared: bool,
    ready: bool,
}

impl GpuCompaction {
    /// Extraction precedes render-asset preparation and only sees last frame's
    /// prepared materials/models. Initialize here, before specialization and
    /// buffer preparation, to dispatch and draw edits in this same frame.
    fn initialize(
        mut commands: Commands,
        fields: Query<(Entity, &ExtractedCornField), (Without<Self>, Without<InvalidCornField>)>,
        models: Res<RenderAssets<PreparedCornAsset>>,
        materials: Res<RenderAssets<PreparedCornMaterial>>,
        mut allocator: ResMut<CornResourceAllocator>,
        cache: Res<CornPipelineCache>,
    ) {
        for (entity, field) in &fields {
            if field.generation.is_none() || !field.draw.is_some_and(|draw| draw.gpu) {
                continue;
            }
            let (Some(model), Some(material)) =
                (models.get(field.model), materials.get(field.material))
            else {
                continue;
            };
            commands.entity(entity).insert(Self::new(
                &mut allocator,
                &cache,
                entity,
                model,
                material,
            ));
        }
    }

    pub fn new(
        allocator: &mut CornResourceAllocator,
        cache: &CornPipelineCache,
        entity: Entity,
        model: &PreparedCornAsset,
        material: &PreparedCornMaterial,
    ) -> Self {
        allocator.set_instance_store(entity, true);
        let lod_count = u32::try_from(model.lod_info.len()).expect("LOD count must fit u32");
        let compacted_buffer = allocate(
            allocator,
            CornBuffer {
                label: Some("corn::compaction::instances"),
                usage: BufferUsages::STORAGE | BufferUsages::VERTEX | BufferUsages::COPY_SRC,
                element_size: CornData::BYTES,
                instance_count_dep: Some(entity),
                conservative: true,
                ..default()
            },
        );
        let indirect_buffer = allocate(
            allocator,
            CornBuffer {
                label: Some("corn::compaction::indirect"),
                usage: BufferUsages::STORAGE
                    | BufferUsages::INDIRECT
                    | BufferUsages::COPY_DST
                    | BufferUsages::COPY_SRC,
                element_size: size_of::<CornIndirect>() as u64,
                element_count: Some(u64::from(lod_count)),
                ..default()
            },
        );
        let cull_uniform = allocate(
            allocator,
            CornBuffer {
                label: Some("corn::compaction::cull_uniform"),
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                element_size: size_of::<CullUniform>() as u64,
                ..default()
            },
        );
        let votes = allocate(
            allocator,
            CornBuffer {
                label: Some("corn::compaction::votes"),
                usage: BufferUsages::STORAGE,
                element_size: size_of::<UVec2>() as u64,
                instance_count_dep: Some(entity),
                conservative: true,
                ..default()
            },
        );
        let [prefixes, parents] = [CHUNK_SIZE, CHUNK_SIZE * CHUNK_SIZE].map(|divisor| {
            allocate(
                allocator,
                CornBuffer {
                    label: Some("corn::compaction::prefixes"),
                    usage: BufferUsages::STORAGE,
                    // Each element contains one prefix for every LOD.
                    element_size: u64::from(lod_count.max(1)) * size_of::<u32>() as u64,
                    instance_count_dep: Some(entity),
                    instance_count_divisor: u64::from(divisor),
                    conservative: true,
                    ..default()
                },
            )
        });
        let totals = allocate(
            allocator,
            CornBuffer {
                label: Some("corn::compaction::totals"),
                usage: BufferUsages::STORAGE,
                element_size: size_of::<u32>() as u64,
                element_count: Some(u64::from(lod_count)),
                ..default()
            },
        );
        let scan_uniforms = [(); 2].map(|_| {
            allocate(
                allocator,
                CornBuffer {
                    label: Some("corn::compaction::scan_uniform"),
                    usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                    element_size: size_of::<ScanUniform>() as u64,
                    ..default()
                },
            )
        });
        let scan_bindgroups = std::array::from_fn(|index| {
            let (values, sums) = [(*prefixes, *parents), (*parents, *totals)][index];
            bindgroup(
                allocator,
                cache,
                CornLayout::Scan,
                vec![
                    CornBindGroupResource::ManagedBuffer(*scan_uniforms[index]),
                    CornBindGroupResource::ManagedBuffer(values),
                    CornBindGroupResource::ManagedBuffer(sums),
                ],
            )
        });
        let cull_bindgroup = bindgroup(
            allocator,
            cache,
            CornLayout::Cull,
            vec![
                CornBindGroupResource::ManagedBuffer(*cull_uniform),
                CornBindGroupResource::InstanceData(entity),
                CornBindGroupResource::ManagedBuffer(*votes),
                CornBindGroupResource::ManagedBuffer(*prefixes),
                CornBindGroupResource::ManagedBuffer(*parents),
                CornBindGroupResource::ManagedBuffer(*totals),
                CornBindGroupResource::ManagedBuffer(*indirect_buffer),
                CornBindGroupResource::ManagedBuffer(*compacted_buffer),
                CornBindGroupResource::ManagedBuffer(*material.cutoff_buffer),
            ],
        );
        Self {
            pipelines: None,
            cull_uniform,
            cull_bindgroup,
            scan_uniforms,
            scan_bindgroups,
            _scratch: [votes, prefixes, parents, totals],
            compacted_buffer,
            indirect_buffer,
            model_template: model.indirect_buffer.clone(),
            _cutoffs: material.cutoff_buffer.clone(),
            lod_count,
            frustum_culling: material.frustum_culling,
            count: 0,
            prepared: false,
            ready: false,
        }
    }

    pub fn is_ready(&self) -> bool {
        self.ready
    }
    pub fn lod_count(&self) -> u32 {
        self.lod_count
    }

    pub fn queue_pipelines(
        mut fields: Query<&mut Self>,
        pipeline_cache: Res<PipelineCache>,
        cache: Res<CornPipelineCache>,
        mut specialized: ResMut<SpecializedComputePipelines<CornPipelineCache>>,
    ) {
        for mut field in &mut fields {
            field.pipelines.get_or_insert_with(|| {
                [
                    ComputeKey::Vote,
                    ComputeKey::Scan,
                    ComputeKey::Finalize,
                    ComputeKey::Compact,
                ]
                .map(|key| specialized.specialize(&pipeline_cache, &cache, key))
            });
        }
    }

    fn prepare(
        mut fields: Query<(Entity, &ExtractedCornField, &mut Self), Without<InvalidCornField>>,
        main: Res<MainCompactionCamera>,
        meshes: Res<MeshAllocator>,
        mut allocator: ResMut<CornResourceAllocator>,
    ) {
        for (entity, field, mut compaction) in &mut fields {
            compaction.ready = false;
            compaction.prepared = false;
            let Some(camera) = &main.0 else {
                continue;
            };
            let Some(count) = allocator.instance_count(entity) else {
                continue;
            };
            let Ok(count) = u32::try_from(count) else {
                continue;
            };
            let (Some(index), Some(vertex)) = (
                meshes.mesh_index_slice(&field.mesh),
                meshes.mesh_vertex_slice(&field.mesh),
            ) else {
                continue;
            };
            compaction.write_view(
                &mut allocator,
                count,
                field_view(field, camera),
                (index.range.start, vertex.range.start),
            );
        }
    }

    fn write_view(
        &mut self,
        allocator: &mut CornResourceAllocator,
        count: u32,
        view: CompactionView,
        mesh_offsets: (u32, u32),
    ) {
        let chunks = count.div_ceil(CHUNK_SIZE).max(1);
        let parents = chunks.div_ceil(CHUNK_SIZE);
        allocator.update_buffer_data(
            &self.cull_uniform,
            Box::new([CullUniform {
                world_from_field: view.world_from_field,
                planes: view.planes,
                camera_radius: view
                    .camera
                    .extend(view.radius * transform_stretch(view.world_from_field)),
                dimensions: UVec4::new(
                    count,
                    self.lod_count,
                    chunks,
                    u32::from(self.frustum_culling),
                ),
                mesh_offsets: UVec4::new(mesh_offsets.0, mesh_offsets.1, 0, 0),
            }]),
        );
        for (uniform, (length, groups)) in self
            .scan_uniforms
            .iter()
            .zip([(chunks, parents), (parents, 1)])
        {
            allocator.update_buffer_data(
                uniform,
                Box::new([ScanUniform {
                    dimensions: UVec4::new(length, groups, self.lod_count, 0),
                }]),
            );
        }
        self.count = count;
        self.ready = false;
        self.prepared = true;
    }

    /// The Core3d schedule runs per camera; `ready` prevents repeated dispatches.
    /// Classification always uses the main camera snapshot uploaded in prepare.
    pub fn culling_prepass(
        mut fields: Query<(Entity, &mut Self), Without<InvalidCornField>>,
        allocator: Res<CornResourceAllocator>,
        pipelines: Res<PipelineCache>,
        device: Res<RenderDevice>,
        settings: Res<CornRenderSettings>,
        mut context: RenderContext,
    ) {
        let recorder = context.diagnostic_recorder();
        let diagnostics = if settings.performance_logging {
            recorder.as_deref()
        } else {
            None
        };
        for (entity, mut field) in &mut fields {
            if field.ready || !field.prepared {
                continue;
            }
            if !matches!(
                allocator.get_instances(entity),
                Some(CornInstanceData::Gpu(_, true))
            ) {
                continue;
            }
            let Some(ids) = field.pipelines else {
                continue;
            };
            let [Some(vote), Some(scan), Some(finalize), Some(compact)] =
                ids.map(|id| pipelines.get_compute_pipeline(id))
            else {
                continue;
            };
            let (Some(cull), [Some(scan_a), Some(scan_b)], Some(template), Some(indirect)) = (
                allocator.get_bindgroup(*field.cull_bindgroup),
                field
                    .scan_bindgroups
                    .each_ref()
                    .map(|bg| allocator.get_bindgroup(**bg)),
                allocator.get_buffer(&field.model_template),
                allocator.get_buffer(&field.indirect_buffer),
            ) else {
                continue;
            };
            let encoder = context.command_encoder();
            // Finalize adds mesh slab offsets; restore the model's local offsets each frame.
            encoder.copy_buffer_to_buffer(
                template,
                0,
                indirect,
                0,
                u64::from(field.lod_count) * size_of::<CornIndirect>() as u64,
            );
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("corn::compaction::pass"),
                ..default()
            });
            let span = diagnostics.pass_span(&mut pass, "corn/cull");
            let chunks = field.count.div_ceil(CHUNK_SIZE).max(1);
            let (x, y) =
                dispatch_grid(chunks, device.limits().max_compute_workgroups_per_dimension);
            pass.set_pipeline(vote);
            pass.set_bind_group(0, cull, &[]);
            pass.dispatch_workgroups(x, y, 1);
            pass.set_pipeline(scan);
            pass.set_bind_group(0, scan_a, &[]);
            pass.dispatch_workgroups(chunks.div_ceil(CHUNK_SIZE), field.lod_count, 1);
            pass.set_bind_group(0, scan_b, &[]);
            pass.dispatch_workgroups(1, field.lod_count, 1);
            pass.set_pipeline(finalize);
            pass.set_bind_group(0, cull, &[]);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(compact);
            pass.dispatch_workgroups(x, y, 1);
            span.end(&mut pass);
            field.ready = true;
        }
    }
}

/// CPU compaction keeps the last completed result while one task runs per entity.
/// Recreate it when the model or material's compaction settings change.
#[derive(Component)]
pub struct CpuCompaction {
    task: Option<Task<(Vec<CornData>, Vec<CornIndirect>)>>,
    settings: Arc<CompactionSettings>,
    source: Arc<Vec<CornData>>,
    block: bool,
    pub compacted_buffer: CornBufferHandle,
    pub indirect_buffer: CornBufferHandle,
    draws: Vec<CornIndirect>,
    mesh_offsets: (u32, u32),
    ready: bool,
}

impl CpuCompaction {
    /// Spawn the initial task using a snapshot of the main camera and field.
    pub fn new(
        allocator: &mut CornResourceAllocator,
        instances: Arc<Vec<CornData>>,
        view: CompactionView,
        material: &CornMaterial,
        lods: &[CornLOD],
        block: bool,
    ) -> Self {
        let settings = Arc::new(CompactionSettings::new(material, lods));
        let task = Some(Self::spawn(instances.clone(), view, settings.clone()));
        let compacted_buffer = allocate(
            allocator,
            CornBuffer {
                label: Some("corn::compaction::cpu_instances"),
                usage: BufferUsages::VERTEX | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                element_size: CornData::BYTES,
                element_count: Some(0),
                conservative: true,
                ..default()
            },
        );
        let indirect_buffer = allocate(
            allocator,
            CornBuffer {
                label: Some("corn::compaction::cpu_indirect"),
                usage: BufferUsages::INDIRECT | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                element_size: size_of::<CornIndirect>() as u64,
                element_count: Some(lods.len() as u64),
                ..default()
            },
        );
        Self {
            task,
            settings,
            source: instances,
            block,
            compacted_buffer,
            indirect_buffer,
            draws: vec![],
            mesh_offsets: (0, 0),
            ready: false,
        }
    }

    fn spawn(
        instances: Arc<Vec<CornData>>,
        view: CompactionView,
        settings: Arc<CompactionSettings>,
    ) -> Task<(Vec<CornData>, Vec<CornIndirect>)> {
        AsyncComputeTaskPool::get()
            .spawn(async move { compact_with(&instances, view, &settings).await })
    }

    pub fn is_ready(&self) -> bool {
        self.ready
    }
    /// Model-local draw ranges; rendering applies the mesh allocator's slab offsets.
    pub fn draws(&self) -> &[CornIndirect] {
        &self.draws
    }

    fn prepare(
        mut fields: Query<
            (Entity, &ExtractedCornField, &mut Self),
            (Without<InvalidCornField>, Without<GpuCompaction>),
        >,
        main: Res<MainCompactionCamera>,
        meshes: Res<MeshAllocator>,
        mut allocator: ResMut<CornResourceAllocator>,
    ) {
        let Some(camera) = &main.0 else {
            return;
        };
        for (entity, field, mut compaction) in &mut fields {
            let instances = allocator
                .get_instances(entity)
                .and_then(CornInstanceData::cpu_data)
                .cloned()
                .or_else(|| {
                    matches!(
                        allocator.get_instances(entity),
                        Some(CornInstanceData::Readback(..))
                    )
                    .then(|| compaction.source.clone())
                });
            let Some(instances) = instances else {
                compaction.task = None;
                compaction.ready = false;
                continue;
            };
            if !Arc::ptr_eq(&instances, &compaction.source) {
                // Replacing source data cancels obsolete work, including same-length edits.
                compaction.task = None;
                compaction.source = instances.clone();
                compaction.ready = false;
            }
            if compaction.task.is_none() {
                compaction.task = Some(Self::spawn(
                    instances.clone(),
                    field_view(field, camera),
                    compaction.settings.clone(),
                ));
            }
            if let (Some(index), Some(vertex)) = (
                meshes.mesh_index_slice(&field.mesh),
                meshes.mesh_vertex_slice(&field.mesh),
            ) {
                let offsets = (index.range.start, vertex.range.start);
                if compaction.mesh_offsets != offsets {
                    compaction.mesh_offsets = offsets;
                    compaction.upload_draws(&mut allocator);
                }
            }
        }
    }

    /// Poll once per render frame, transferring completed output to the allocator.
    pub fn update(
        mut fields: Query<&mut Self, (Without<InvalidCornField>, Without<GpuCompaction>)>,
        mut allocator: ResMut<CornResourceAllocator>,
    ) {
        for mut compaction in &mut fields {
            let result = if compaction.block {
                compaction.task.take().map(block_on)
            } else {
                compaction.task.as_mut().and_then(check_ready)
            };
            if let Some((instances, draws)) = result {
                compaction.task = None;
                // Empty results must clear the logical length of the previous output.
                allocator.update_buffer_data(&compaction.compacted_buffer, Box::new(instances));
                compaction.draws = draws;
                compaction.ready = true;
                compaction.upload_draws(&mut allocator);
            }
        }
    }

    fn upload_draws(&self, allocator: &mut CornResourceAllocator) {
        let mut draws = self.draws.clone();
        for draw in &mut draws {
            draw.first_index += self.mesh_offsets.0;
            draw.base_vertex = self.mesh_offsets.1 as i32;
        }
        allocator.update_buffer_data(&self.indirect_buffer, Box::new(draws));
    }
}

fn dispatch_grid(groups: u32, limit: u32) -> (u32, u32) {
    let x = groups.min(limit);
    (x, groups.div_ceil(x))
}

pub(crate) fn check_capacity(
    count: u32,
    lods: u32,
    limits: &bevy::render::settings::WgpuLimits,
) -> Result<(), CornFieldError> {
    let chunks = u64::from(count.div_ceil(CHUNK_SIZE).max(1));
    let limit = u64::from(limits.max_compute_workgroups_per_dimension);
    let sizes = [
        u64::from(count.max(1)) * CornData::BYTES,
        u64::from(count.max(1)) * size_of::<UVec2>() as u64,
        chunks * u64::from(lods) * size_of::<u32>() as u64,
        u64::from(lods) * size_of::<CornIndirect>() as u64,
    ];
    if lods == 0
        || chunks > u64::from(CHUNK_SIZE * CHUNK_SIZE)
        || chunks > limit * limit
        || chunks.div_ceil(u64::from(CHUNK_SIZE)) > limit
        || u64::from(lods) > limit
        || sizes.into_iter().any(|bytes| {
            bytes > limits.max_buffer_size
                || bytes > u64::from(limits.max_storage_buffer_binding_size)
        })
    {
        Err(CornFieldError::BufferLimit)
    } else {
        Ok(())
    }
}

pub fn install(app: &mut App) {
    app.add_plugins(ExtractComponentPlugin::<CornMainCamera>::default());
    app.sub_app_mut(RenderApp)
        .init_resource::<MainCompactionCamera>()
        .add_systems(
            Render,
            (
                (GpuCompaction::initialize, GpuCompaction::queue_pipelines)
                    .chain()
                    .in_set(RenderSystems::Specialize),
                (
                    select_main_camera,
                    GpuCompaction::prepare,
                    CpuCompaction::prepare,
                    CpuCompaction::update,
                )
                    .chain()
                    .in_set(RenderSystems::PrepareResources)
                    .after(CpuGeneration::update)
                    .before(CornResourceAllocator::prepare_buffers),
            ),
        )
        .add_systems(
            Core3d,
            GpuCompaction::culling_prepass
                .in_set(Core3dSystems::Prepass)
                .after(GpuGeneration::generate_prepass)
                .before(bevy::pbr::per_view_shadow_pass::<{ bevy::pbr::EARLY_SHADOW_PASS }>)
                .before(bevy::pbr::shared_shadow_pass::<{ bevy::pbr::EARLY_SHADOW_PASS }>),
        );
}

#[cfg(test)]
mod tests;
