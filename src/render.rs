//! Corn's retained opaque phase, preparation stages, and Core3d compute prepass.
use crate::{
    algorithms::{
        GenerationGrid, MAX_INSTANCES, compact_instances, frustum_planes, generate_instances,
        transform_stretch,
    }, asset::{CornAsset, CornLOD, CornModel, PreparedCornAsset}, data::{CornData, CornIndirect, CullUniform, DrawFieldUniform, GenerationUniform, ScanUniform}, diagnostics::CornRenderSettings, field::{CornField, RenderCornField}, material::{CornMaterial, CornMaterialHandle, PreparedCornMaterial}, pipeline::{
        CornBackend, CornDrawMode, CornGenerator, CornLayout, CornPipeline, CornPipelineCache,
        CornPipelineConfig, DrawKey,
    }, resource_allocator::{
        BufferData, CornBindGroupDesc, CornBindGroupResource, CornBufferDesc, CornResourceAllocator, CornResourceId,
    }, validation::{InvalidAssets, Requirement, SystemFeatures},
};
use bevy::{
    asset::embedded_path,
    core_pipeline::{
        core_3d::{Opaque3d, Opaque3dBatchSetKey, Opaque3dBinKey, main_opaque_pass_3d},
        schedule::{Core3d, Core3dSystems},
    },
    ecs::system::{
        SystemParam, SystemParamItem,
        lifetimeless::{Read, SRes},
    },
    pbr::{MeshTransforms, MeshUniform},
    platform::collections::{HashMap, HashSet},
    prelude::*,
    render::{
        Extract, GpuResourceAppExt, Render, RenderApp, RenderSystems,
        camera::{DirtySpecializations, PendingQueues},
        diagnostic::RecordDiagnostics,
        extract_resource::{ExtractResource, ExtractResourcePlugin},
        mesh::{RenderMesh, RenderMeshBufferInfo, allocator::MeshAllocator},
        render_asset::RenderAssets,
        render_phase::{
            AddRenderCommand, BinnedRenderPhaseType, DrawFunctions, InputUniformIndex, PhaseItem,
            RenderCommand, RenderCommandResult, SetItemPipeline, TrackedRenderPass,
            ViewBinnedRenderPhases,
        },
        render_resource::*,
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        sync_world::RenderEntity,
        view::{ExtractedView, RenderVisibleEntities, ViewTarget, ViewUniformOffset, ViewUniforms},
    },
    shader::ShaderImport,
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

#[derive(Component)]
pub struct ExtractedCornField {
    pub model: AssetId<CornAsset>,
    pub material: AssetId<CornMaterial>,
    pub pipeline: AssetId<CornPipelineConfig>,
    pub field: CornField,
    pub world_from_field: Mat4,
    pub radius: f32,
    pub mesh_index: GpuArrayBufferIndex<MeshUniform>,
    pub material_cpu: CornMaterial,
    field_revision: u64,
}

/// WESL cannot import Bevy's preprocessed WGSL modules. Keep the actual Bevy
/// declarations, stripping only the surrounding preprocessor/functions.
#[derive(Resource, Clone, ExtractResource)]
pub struct CornShaderBridge {
    pub ready: bool,
    shader: Handle<Shader>,
    batch_size: Option<u32>,
}
fn declaration(source: &str, name: &str) -> String {
    let start = source
        .find(&format!("struct {name} {{"))
        .expect("Bevy uniform declaration missing");
    let end = source[start..]
        .find('}')
        .expect("unterminated Bevy uniform");
    format!("{};\n", &source[start..start + end + 1])
}
fn prepare_wesl_bridge(mut bridge: ResMut<CornShaderBridge>, mut shaders: ResMut<Assets<Shader>>) {
    if bridge.ready || !shaders.contains(bridge.shader.id()) {
        return;
    }
    let find = |path: &str| {
        shaders.iter().find_map(|(_, shader)| {
            (shader.import_path == ShaderImport::Custom(path.into()))
                .then(|| shader.source.as_str().to_owned())
        })
    };
    let (Some(mesh), Some(view)) = (find("bevy_pbr::mesh_types"), find("bevy_render::view")) else {
        return;
    };
    let binding = match bridge.batch_size {
        Some(size) => format!("@group(1) @binding(0) var<uniform> meshes: array<Mesh, {size}>;\n"),
        None => "@group(1) @binding(0) var<storage, read> meshes: array<Mesh>;\n".into(),
    };
    let source = format!(
        "{}{}{}{}{}",
        declaration(&mesh, "Mesh"),
        declaration(&view, "ColorGrading"),
        declaration(&view, "View"),
        binding,
        include_str!("shaders/draw.wesl")
    );
    shaders
        .insert(
            bridge.shader.id(),
            Shader::from_wesl(
                source,
                embedded_path!("shaders/draw.wesl")
                    .to_string_lossy()
                    .into_owned(),
            ),
        )
        .unwrap();
    bridge.ready = true;
}

fn extract_fields(
    mut commands: Commands,
    fields: Extract<
        Query<(
            RenderEntity,
            Ref<CornField>,
            &CornModel,
            &CornMaterialHandle,
            &CornPipeline,
            &GlobalTransform,
        )>,
    >,
    models: Extract<Res<Assets<CornAsset>>>,
    materials: Extract<Res<Assets<CornMaterial>>>,
    mut uniforms: ResMut<CornMeshUniforms>,
    mut previous: Query<(Entity, &mut ExtractedCornField)>,
) {
    uniforms.clear();
    let mut alive: HashSet<Entity> = HashSet::default();
    for (entity, field, model, material, pipeline, transform) in &fields {
        alive.insert(entity);
        let world = transform.to_matrix();
        let affine = bevy::math::Affine3::from_mat4(world);
        let uniform = MeshUniform::new(
            &MeshTransforms {
                world_from_local: affine,
                previous_world_from_local: affine,
                flags: 0,
            },
            0,
            bevy::pbr::MaterialBindGroupSlot(0),
            None,
            None,
            None,
            None,
        );
        let mesh_index = uniforms.push(uniform);
        let radius = models
            .get(model.0.id())
            .map_or(0., CornAsset::sphere_radius);
        let material_cpu = materials.get(material.0.id()).cloned().unwrap_or_default();
        if let Ok((_, mut extracted)) = previous.get_mut(entity) {
            if field.is_changed() {
                extracted.field = (*field).clone();
                extracted.field_revision += 1;
            }
            extracted.model = model.0.id();
            extracted.material = material.0.id();
            extracted.pipeline = pipeline.0.id();
            extracted.world_from_field = world;
            extracted.radius = radius;
            extracted.mesh_index = mesh_index;
            extracted.material_cpu = material_cpu;
        } else {
            commands.entity(entity).insert(ExtractedCornField {
                field: (*field).clone(),
                model: model.0.id(),
                material: material.0.id(),
                pipeline: pipeline.0.id(),
                world_from_field: world,
                radius,
                mesh_index,
                material_cpu,
                field_revision: 0,
            });
        }
    }
    // Removal of any required handle must release the field resources as well.
    // SyncComponent removes RenderCornField when CornField itself is removed.
    for (entity, _) in &previous {
        if !alive.contains(&entity) {
            commands
                .entity(entity)
                .remove::<(ExtractedCornField, StoredCornField)>();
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
    invalid_materials: Res<'w, InvalidAssets<PreparedCornMaterial>>,
    invalid_pipelines: Res<'w, InvalidAssets<CornPipelineConfig>>,
}
fn queue_corn_fields(
    bridge: Res<CornShaderBridge>,
    cache: Res<CornPipelineCache>,
    pipeline_cache: Res<PipelineCache>,
    mut specialized: ResMut<SpecializedMeshPipelines<CornPipelineCache>>,
    draw_functions: Res<DrawFunctions<Opaque3d>>,
    assets: CornAssets,
    meshes: Res<RenderAssets<RenderMesh>>,
    mesh_allocator: Res<MeshAllocator>,
    fields: Query<&ExtractedCornField>,
    views: Query<(&ExtractedView, &RenderVisibleEntities, &Msaa, &ViewTarget)>,
    dirty: Res<DirtySpecializations>,
    mut phases: ResMut<ViewBinnedRenderPhases<Opaque3d>>,
    mut pending: ResMut<PendingCornQueues>,
    device: Res<RenderDevice>,
) {
    let mut alive: HashSet<_> = HashSet::default();
    let draw_function = draw_functions.read().id::<DrawCorn>();
    for (view, visible, msaa, target) in &views {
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
            dirty.iter_to_queue(view.retained_view_entity, visible, &pending.prev_frame)
        {
            let Ok(field) = fields.get(entity) else {
                continue;
            };
            if assets.invalid_materials.contains(field.material)
                || assets.invalid_pipelines.contains(field.pipeline)
            {
                continue;
            }
            let (Some(model), Some(material), Some(config)) = (
                assets.models.get(field.model),
                assets.materials.get(field.material),
                assets.pipelines.get(field.pipeline),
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
            if !bridge.ready {
                pending.current_frame.insert((entity, main));
                continue;
            }
            if !matches!(mesh.buffer_info, RenderMeshBufferInfo::Indexed { .. }) {
                continue;
            }
            let key = DrawKey {
                topology: mesh.primitive_topology(),
                strip_index_format: match mesh.buffer_info {
                    RenderMeshBufferInfo::Indexed { index_format, .. }
                        if matches!(
                            mesh.primitive_topology(),
                            PrimitiveTopology::LineStrip | PrimitiveTopology::TriangleStrip
                        ) =>
                    {
                        Some(index_format)
                    }
                    _ => None,
                },
                msaa_samples: msaa.samples(),
                target_format: target.main_texture_format(),
                debug: material.debug_lod_colors,
                instance_debug: material.debug_instance_colors,
                wireframe: material.wireframe
                    && device
                        .features()
                        .contains(bevy::render::settings::WgpuFeatures::POLYGON_MODE_LINE),
                vertex_generation: matches!(
                    config.generator,
                    CornGenerator::Procedural { prepass: false }
                ),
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
fn resolve(
    config: &CornPipelineConfig,
    device: &RenderDevice,
    features: &SystemFeatures,
) -> ResolvedCornConfig {
    use bevy::render::settings::WgpuFeatures;
    let compute = features.is_supported(
        [
            Requirement::ComputeShaders,
            Requirement::WorkgroupVolume(128),
            Requirement::WorkgroupSizeX(128),
            Requirement::ComputeWorkgroupBytes(1024),
            Requirement::BuffersPerStage(1),
        ]
        .iter(),
    );
    let gpu_generation = compute
        && !matches!(
            config.generation_backend,
            CornBackend::Cpu | CornBackend::CpuAsync
        );
    let gpu_compaction = compute
        && features.is_supported(
            [
                Requirement::BuffersPerStage(8),
                Requirement::IndirectDraw,
                Requirement::CustomFirstInstance,
            ]
            .iter(),
        )
        && device
            .features()
            .contains(WgpuFeatures::INDIRECT_FIRST_INSTANCE)
        && !matches!(
            config.compact_backend,
            CornBackend::Cpu | CornBackend::CpuAsync
        )
        && config.draw_mode != CornDrawMode::Direct;
    ResolvedCornConfig {
        gpu_generation,
        async_generation: config.generation_backend == CornBackend::CpuAsync,
        gpu_compaction,
        async_compaction: config.compact_backend == CornBackend::CpuAsync,
        // Keep GPU compaction when an adapter needs individual indirect draws.
        draw_mode: if !gpu_compaction {
            CornDrawMode::Direct
        } else if config.draw_mode == CornDrawMode::IndividualIndirect
            || !features.supports_multi_draw()
        {
            CornDrawMode::IndividualIndirect
        } else {
            CornDrawMode::MultiDraw
        },
    }
}

/// Managed resources are released on replacement, invalidation, or despawn.
#[derive(Component)]
#[component(on_discard = release_stored_field)]
pub struct StoredCornField {
    pub source: CornResourceId,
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
    lods: Vec<CornLOD>,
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

fn prepare_fields(
    mut commands: Commands,
    fields: Query<(
        Entity,
        &ExtractedCornField,
        &RenderCornField,
        Option<&mut StoredCornField>,
    )>,
    assets: CornAssets,
    cache: Res<CornPipelineCache>,
    device: Res<RenderDevice>,
    features: Res<SystemFeatures>,
    settings: Res<CornRenderSettings>,
    mut allocator: ResMut<CornResourceAllocator>,
    mut next_revision: Local<u64>,
) {
    for (entity, field, render_field, stored) in fields {
        let valid = !assets.invalid_pipelines.contains(field.pipeline)
            && !assets.invalid_materials.contains(field.material);
        let config = assets.pipelines.get(field.pipeline);
        if !valid
            || config.is_none()
            || assets.models.get(field.model).is_none()
            || assets.materials.get(field.material).is_none()
        {
            if stored.is_some() {
                commands.entity(entity).remove::<StoredCornField>();
            }
            continue;
        }
        let config = config.unwrap();
        let resolved = resolve(config, &device, &features);
        let count = match &field.field {
            CornField::Manual(data) => u32::try_from(data.len()).ok(),
            CornField::Generated(desc) => GenerationGrid::new(desc, &config.layout)
                .ok()
                .map(|grid| grid.count),
        };
        let Some(count) = count.filter(|&count| {
            count <= settings.max_instances_per_field.min(MAX_INSTANCES)
                && u64::from(count) * CornData::BYTES <= device.limits().max_buffer_size
                && ((!resolved.gpu_generation && !resolved.gpu_compaction)
                    || u64::from(count) * CornData::BYTES
                        <= u64::from(device.limits().max_storage_buffer_binding_size))
        }) else {
            if stored.is_some() {
                commands.entity(entity).remove::<StoredCornField>();
            }
            continue;
        };
        let generation = match &field.field {
            CornField::Generated(desc) => GenerationUniform::new(desc, &config.layout),
            _ => GenerationUniform::default(),
        };
        let draw_data = DrawFieldUniform {
            mesh_index: UVec4::new(field.mesh_index.index, 0, 0, 0),
            generation,
        };
        if let Some(mut stored) = stored {
            if stored.field_revision == field.field_revision
                && stored.config == *config
                && stored.resolved == resolved
            {
                allocator.update_buffer_data(
                    &stored.draw_uniform,
                    Box::new([draw_data]),
                );
                if let Some(task) = &mut stored.task {
                    if let Some(result) = check_ready(task) {
                        stored.task = None;
                        if let Ok(data) = result {
                            allocator.update_buffer_data(
                                &stored.source,
                                Box::new(data.clone()),
                            );
                            stored.source_cpu = Some(Arc::new(data));
                            stored.generated = true;
                        }
                    }
                }
                if matches!(config.generator, CornGenerator::Procedural { .. })
                    && resolved.gpu_generation
                {
                    stored.generated = false;
                }
                continue;
            }
        }
        *next_revision += 1;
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
        let source = if let RenderCornField::Manual(source) = render_field {
            source_cpu = match &field.field {
                CornField::Manual(data) => Some(Arc::new(data.clone())),
                _ => None,
            };
            generated = true;
            *source
        } else {
            let source = blank_buffer(
                &mut allocator,
                "corn generated instances",
                u64::from(count.max(1)) * CornData::BYTES,
                BufferUsages::VERTEX | BufferUsages::STORAGE,
            );
            owned_buffers.push(source);
            if !resolved.gpu_generation || !resolved.gpu_compaction {
                let source_field = field.field.clone();
                let layout = config.layout;
                if resolved.async_generation {
                    task = Some(
                        AsyncComputeTaskPool::get()
                            .spawn(async move { generate_instances(&source_field, layout).await }),
                    );
                } else if let Ok(data) = block_on(generate_instances(&source_field, layout)) {
                    allocator.update_buffer_data(&source, Box::new(data.clone()));
                    source_cpu = Some(Arc::new(data));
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
                &cache.generate_layout,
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
                Box::new([ScanUniform{
                    dimensions: UVec4::new(length, groups, lod_count, 0)
                }]),
                BufferUsages::UNIFORM,
            );
            buffers.push(uniform);
            let bg = bindgroup(
                allocator,
                "corn scan",
                &cache.scan_layout,
                &[uniform, values, sums],
            );
            scans.push(bg);
            bindgroups.push(bg);
        }
        let bg = bindgroup(
            allocator,
            "corn cull",
            &cache.cull_layout,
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
        lods: model.lod_info.clone(),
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
            if assets.invalid_materials.contains(extracted.material)
                || assets.invalid_pipelines.contains(extracted.pipeline)
                || model.lod_info.is_empty()
            {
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
                    || v.lods != model.lod_info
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
                allocator.update_buffer_data(
                    &state.indirect,
                    Box::new(state.draws.clone())
                );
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
                allocator
                    .update_buffer_data(&state.cull_uniform, Box::new([uniform]));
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
                    let material = extracted.material_cpu.clone();
                    let lods = model.lod_info.clone();
                    let job = async move {
                        compact_instances(
                            &instances,
                            world,
                            camera,
                            &frustum_planes(clip),
                            radius,
                            &material,
                            &lods,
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

#[derive(Resource, Default)]
struct CornViewBindGroup(Option<BindGroup>);
fn prepare_uniforms(
    mut uniforms: ResMut<CornMeshUniforms>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    uniforms.write_buffer(&device, &queue);
}
fn prepare_draw_bindgroups(
    uniforms: Res<CornMeshUniforms>,
    views: Res<ViewUniforms>,
    cache: Res<CornPipelineCache>,
    pipelines: Res<PipelineCache>,
    device: Res<RenderDevice>,
    allocator: Res<CornResourceAllocator>,
    mut view_binding: ResMut<CornViewBindGroup>,
    mut fields: Query<&mut StoredCornField>,
) {
    view_binding.0 = views.uniforms.binding().map(|binding| {
        device.create_bind_group(
            "corn view",
            &pipelines.get_bind_group_layout(&cache.view_layout),
            &[BindGroupEntry {
                binding: 0,
                resource: binding,
            }],
        )
    });
    for mut field in &mut fields {
        field.draw_bindgroup = uniforms.binding().and_then(|mesh| {
            let uniform = allocator.get_buffer(&field.draw_uniform)?;
            Some(device.create_bind_group(
                "corn field mesh",
                &pipelines.get_bind_group_layout(&cache.mesh_layout),
                &[
                    BindGroupEntry {
                        binding: 0,
                        resource: mesh,
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: uniform.as_entire_binding(),
                    },
                ],
            ))
        });
    }
}

fn dispatch_grid(groups: u32, limit: u32) -> (u32, u32) {
    let x = groups.min(limit).max(1);
    (x, groups.div_ceil(x))
}
/// Runs in each camera's Core3d schedule. Generation is shared across cameras;
/// culling and indirect arguments belong to a single field/view pair.
fn corn_prepass(
    view: ViewQuery<&ExtractedView>,
    fields: Query<(Entity, &mut StoredCornField)>,
    mut view_fields: ResMut<CornViewFields>,
    allocator: Res<CornResourceAllocator>,
    cache: Res<CornPipelineCache>,
    pipelines: Res<PipelineCache>,
    device: Res<RenderDevice>,
    settings: Res<CornRenderSettings>,
    mut context: RenderContext,
) {
    let camera = view.entity();
    let limit = device.limits().max_compute_workgroups_per_dimension;
    let diagnostics = context.diagnostic_recorder();
    let diagnostics = if settings.performance_logging {
        diagnostics.as_deref()
    } else {
        None
    };
    for (entity, mut field) in fields {
        let Some(state) = view_fields.get_mut(&(camera, entity)) else {
            continue;
        };
        if !field.generated {
            if let Some(bg) = field
                .generation_bindgroup
                .and_then(|bg| allocator.get_bindgroup(bg))
            {
                let index = usize::from(field.config.layout != CornLayout::Hexagonal);
                let Some(pipeline) =
                    pipelines.get_compute_pipeline(cache.generate_pipelines[index])
                else {
                    continue;
                };
                let mut pass =
                    context
                        .command_encoder()
                        .begin_compute_pass(&ComputePassDescriptor {
                            label: Some("corn generate"),
                            ..default()
                        });
                let span = diagnostics.pass_span(&mut pass, "corn/generate");
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, bg, &[]);
                let (x, y) = dispatch_grid(field.count.div_ceil(128), limit);
                pass.dispatch_workgroups(x, y, 1);
                span.end(&mut pass);
                field.generated = true;
            } else {
                continue;
            }
        }
        if !state.gpu {
            continue;
        }
        let (Some(vote), Some(finalize), Some(compact), Some(scan)) = (
            pipelines.get_compute_pipeline(cache.cull_pipelines[0]),
            pipelines.get_compute_pipeline(cache.cull_pipelines[1]),
            pipelines.get_compute_pipeline(cache.cull_pipelines[2]),
            pipelines.get_compute_pipeline(cache.scan_pipelines),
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

type DrawCorn = (SetItemPipeline, DrawCornField);
struct DrawCornField;
impl RenderCommand<Opaque3d> for DrawCornField {
    type Param = (
        SRes<CornResourceAllocator>,
        SRes<CornViewFields>,
        SRes<CornViewBindGroup>,
        SRes<RenderAssets<PreparedCornAsset>>,
        SRes<RenderAssets<PreparedCornMaterial>>,
        SRes<RenderAssets<RenderMesh>>,
        SRes<MeshAllocator>,
    );
    type ViewQuery = (Entity, Read<ViewUniformOffset>);
    type ItemQuery = (Read<ExtractedCornField>, Read<StoredCornField>);
    fn render<'w>(
        item: &Opaque3d,
        (camera, offset): (Entity, &'w ViewUniformOffset),
        field: Option<(&'w ExtractedCornField, &'w StoredCornField)>,
        (allocator, states, view_binding, models, materials, meshes, mesh_allocator): SystemParamItem<'w, '_, Self::Param>,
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
        let (Some(view_bg), Some(mesh_bg), Some(model), Some(material)) = (
            &view_binding.into_inner().0,
            &field.draw_bindgroup,
            models.into_inner().get(extracted.model),
            materials.into_inner().get(extracted.material),
        ) else {
            return RenderCommandResult::Skip;
        };
        let (Some(material_bg), Some(output)) = (
            allocator.get_bindgroup(material.bindgroup),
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
        pass.set_bind_group(0, view_bg, &[offset.offset]);
        let dynamic: Vec<_> = extracted
            .mesh_index
            .dynamic_offset
            .into_iter()
            .map(|offset| offset.get())
            .collect();
        pass.set_bind_group(1, mesh_bg, &dynamic);
        pass.set_bind_group(2, material_bg, &[]);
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
            if field.resolved.draw_mode == CornDrawMode::MultiDraw {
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
    app.add_plugins((
        ExtractResourcePlugin::<CornShaderBridge>::default(),
        ExtractResourcePlugin::<CornRenderSettings>::default(),
    ))
    .add_systems(
        PostUpdate,
        prepare_wesl_bridge.before(bevy::asset::AssetEventSystems),
    )
    .sub_app_mut(RenderApp)
    .init_gpu_resource::<CornMeshUniforms>()
    .init_gpu_resource::<SystemFeatures>()
    .init_resource::<PendingCornQueues>()
    .init_resource::<CornViewFields>()
    .init_resource::<CornViewBindGroup>()
    .add_render_command::<Opaque3d, DrawCorn>()
    .add_systems(
        ExtractSchedule,
        extract_fields.after(crate::field::extract_corn_fields),
    )
    .add_systems(
        Render,
        (
            // PBR dequeues all changed renderables, including corn. Requeue corn
            // afterwards so it cannot erase our retained entries for the frame.
            queue_corn_fields
                .in_set(RenderSystems::QueueMeshes)
                .after(bevy::pbr::queue_material_meshes),
            (prepare_fields, prepare_view_fields, prepare_uniforms)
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
        corn_prepass
            .in_set(Core3dSystems::Prepass)
            .before(main_opaque_pass_3d),
    );
}

pub fn finish(app: &mut App) {
    let batch_size = GpuArrayBuffer::<MeshUniform>::batch_size(
        &app.sub_app(RenderApp)
            .world()
            .resource::<RenderDevice>()
            .limits(),
    );
    let shader = bevy::asset::load_embedded_asset!(app, "shaders/draw.wesl");
    app.insert_resource(CornShaderBridge {
        shader,
        ready: false,
        batch_size,
    });
}
