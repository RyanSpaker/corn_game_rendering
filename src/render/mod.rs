//! Bevy 0.19 render schedules: prepare -> generation -> scan -> Core3d draw.
// Bevy systems declare their resource/query access through function parameters.
#![allow(clippy::too_many_arguments, clippy::type_complexity)]
mod buffers;
mod pipeline;
use crate::{
    asset::{CornAsset, CornModel, PreparedCornAsset},
    data::CornData,
    diagnostics::CornRenderSettings,
    field::*,
};
use bevy::{
    camera::{MainPassResolutionOverride, Viewport, visibility::RenderLayers},
    core_pipeline::{
        core_3d::{main_opaque_pass_3d, main_transparent_pass_3d},
        schedule::{Core3d, Core3dSystems, camera_driver},
    },
    platform::collections::{HashMap, HashSet},
    prelude::*,
    render::{
        Extract, ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems,
        camera::ExtractedCamera,
        diagnostic::RecordDiagnostics,
        extract_resource::ExtractResourcePlugin,
        mesh::{RenderMesh, RenderMeshBufferInfo, allocator::MeshAllocator},
        render_asset::RenderAssets,
        render_resource::*,
        renderer::{
            RenderContext, RenderDevice, RenderGraph, RenderGraphSystems, RenderQueue, ViewQuery,
        },
        view::{ExtractedView, ViewDepthTexture, ViewTarget},
    },
};
use buffers::*;
use pipeline::*;

#[derive(Clone)]
struct ExtractedField {
    field: CornField,
    config: CornPipelineConfig,
    material: CornMaterial,
    model: AssetId<CornAsset>,
    world_from_field: Mat4,
    radius: f32,
    layers: RenderLayers,
}
#[derive(Resource, Default)]
struct ExtractedCorn(HashMap<Entity, ExtractedField>);

fn extract_fields(
    mut extracted: ResMut<ExtractedCorn>,
    fields: Extract<
        Query<(
            Entity,
            &CornField,
            &CornPipeline,
            &CornMaterialHandle,
            &CornModel,
            &GlobalTransform,
            &InheritedVisibility,
            Option<&RenderLayers>,
        )>,
    >,
    configs: Extract<Res<Assets<CornPipelineConfig>>>,
    materials: Extract<Res<Assets<CornMaterial>>>,
    models: Extract<Res<Assets<CornAsset>>>,
    meshes: Extract<Res<Assets<Mesh>>>,
    mut bounds: Local<HashMap<AssetId<Mesh>, f32>>,
) {
    if meshes.is_changed() {
        bounds.clear();
    }
    extracted.0.clear();
    for (entity, field, config, material, model, transform, visible, layers) in &fields {
        if !visible.get() {
            continue;
        }
        let (Some(config), Some(material), Some(asset)) = (
            configs.get(&config.0),
            materials.get(&material.0),
            models.get(&model.0),
        ) else {
            continue;
        };
        let Some(mesh) = meshes.get(&asset.mesh) else {
            continue;
        };
        let radius = *bounds
            .entry(asset.mesh.id())
            .or_insert_with(|| mesh_radius(mesh).unwrap_or(0.));
        extracted.0.insert(
            entity,
            ExtractedField {
                field: field.clone(),
                config: config.clone(),
                material: material.clone(),
                model: model.0.id(),
                world_from_field: transform.to_matrix(),
                radius,
                layers: layers.cloned().unwrap_or_default(),
            },
        );
    }
}

struct StoredField {
    description: CornField,
    layout: CornLayout,
    count: u32,
    generation: Option<GenerationBuffers>,
    cpu: Vec<CornData>,
    needs_generation: bool,
}
struct ViewField {
    count: u32,
    lod_count: u32,
    gpu: Option<GpuViewBuffers>,
    output: Buffer,
    indirect: Buffer,
    draw_uniform: Buffer,
    draw_bind: BindGroup,
    draw_pipeline: CachedRenderPipelineId,
    mesh: AssetId<Mesh>,
    cpu_indirect: Vec<CornIndirect>,
    ready: bool,
}
#[derive(Resource, Default)]
struct CornBuffers {
    fields: HashMap<Entity, StoredField>,
    views: HashMap<(Entity, Entity), ViewField>,
    frame: u64,
}
fn init_pipelines(world: &mut World) {
    let pipelines = CornPipelines::from_world(world);
    world.insert_resource(CornDrawPipeline {
        shader: pipelines.draw_shader.clone(),
        layout: pipelines.draw_layout.clone(),
    });
    world.insert_resource(pipelines);
    // Device recovery invalidates every buffer and pipeline specialization.
    world.insert_resource(CornBuffers::default());
    world.insert_resource(SpecializedMeshPipelines::<CornDrawPipeline>::default());
}

fn valid_lods(model: &PreparedCornAsset, mesh: &RenderMesh) -> bool {
    let RenderMeshBufferInfo::Indexed { count, .. } = mesh.buffer_info else {
        return false;
    };
    !model.lod_info.is_empty()
        && mesh.primitive_topology() == PrimitiveTopology::TriangleList
        && model.lod_info.iter().all(|lod| {
            lod.index_count > 0
                && lod.index_count.is_multiple_of(3)
                && lod
                    .index_offset
                    .checked_add(lod.index_count)
                    .is_some_and(|end| end <= count as usize)
        })
}

fn prepare_fields(
    extracted: Res<ExtractedCorn>,
    settings: Res<CornRenderSettings>,
    pipelines: Res<CornPipelines>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    cache: Res<PipelineCache>,
    models: Res<RenderAssets<PreparedCornAsset>>,
    meshes: Res<RenderAssets<RenderMesh>>,
    allocator: Res<MeshAllocator>,
    draw: Res<CornDrawPipeline>,
    mut specialized: ResMut<SpecializedMeshPipelines<CornDrawPipeline>>,
    cameras: Query<
        (
            Entity,
            &ExtractedView,
            &ViewTarget,
            &Msaa,
            Option<&RenderLayers>,
        ),
        With<Camera3d>,
    >,
    mut buffers: ResMut<CornBuffers>,
    mut rejected: Local<HashMap<Entity, String>>,
) {
    buffers.frame += 1;
    let log = settings.performance_logging
        && buffers
            .frame
            .is_multiple_of(settings.log_interval_frames.max(1) as u64);
    let start = bevy::platform::time::Instant::now();
    let mut live_fields: HashSet<Entity> = HashSet::default();
    let mut live_views: HashSet<(Entity, Entity)> = HashSet::default();
    for (&entity, field) in &extracted.0 {
        let Some(model) = models.get(field.model) else {
            continue;
        };
        let Some(mesh) = meshes.get(&model.mesh) else {
            continue;
        };
        let gpu = pipelines.use_gpu(field.config.backend);
        let count = match field.field.instance_count() {
            Ok(count) => count,
            Err(err) => {
                reject(&mut rejected, entity, err.to_string());
                continue;
            }
        };
        if count == 0 {
            continue;
        }
        let limits = device.limits();
        let size = count as u64 * CornData::BYTES;
        let lod_count = model.lod_info.len() as u32;
        let indirect_size = lod_count as u64 * 20;
        let group_size = count.div_ceil(WORKGROUP) as u64 * lod_count as u64 * 4;
        if !valid_lods(model, mesh) {
            reject(
                &mut rejected,
                entity,
                "model needs nonempty indexed triangle LOD ranges within the unified mesh".into(),
            );
            continue;
        }
        if count > settings.max_instances_per_field
            || size > limits.max_buffer_size
            || indirect_size > limits.max_buffer_size
            || (gpu
                && (size > limits.max_storage_buffer_binding_size
                    || group_size > limits.max_storage_buffer_binding_size
                    || indirect_size > limits.max_storage_buffer_binding_size
                    || count.div_ceil(WORKGROUP) > limits.max_compute_workgroups_per_dimension
                    || lod_count > limits.max_compute_workgroups_per_dimension))
        {
            reject(
                &mut rejected,
                entity,
                format!(
                    "field of {count} instances/{lod_count} LODs exceeds budget or device buffer/dispatch limits"
                ),
            );
            continue;
        }
        if !field.world_from_field.is_finite() || !field.radius.is_finite() {
            reject(
                &mut rejected,
                entity,
                "field transform or model bounds are nonfinite".into(),
            );
            continue;
        }
        rejected.remove(&entity);
        live_fields.insert(entity);
        let recreate = buffers
            .fields
            .get(&entity)
            .is_none_or(|old| old.count != count || old.generation.is_some() != gpu);
        if recreate {
            buffers.views.retain(|(owner, _), _| *owner != entity);
            buffers.fields.insert(
                entity,
                StoredField {
                    description: field.field.clone(),
                    layout: field.config.layout,
                    count,
                    generation: gpu.then(|| {
                        GenerationBuffers::new(&device, &cache, &pipelines, &field.field, count)
                    }),
                    cpu: if gpu {
                        Vec::new()
                    } else {
                        generate_instances(&field.field, field.config.layout).unwrap()
                    },
                    needs_generation: gpu,
                },
            );
        } else {
            let old = buffers.fields.get_mut(&entity).unwrap();
            if old.description != field.field || old.layout != field.config.layout {
                old.description = field.field.clone();
                old.layout = field.config.layout;
                if let Some(generation) = &old.generation {
                    queue.write_buffer(
                        &generation.uniform,
                        0,
                        bytemuck::bytes_of(&GenerationUniform::new(&field.field, count)),
                    );
                    old.needs_generation = true;
                } else {
                    old.cpu = generate_instances(&field.field, field.config.layout).unwrap();
                }
            }
        }
        let Some(vertex) = allocator.mesh_vertex_slice(&model.mesh.id()) else {
            continue;
        };
        let Some(index) = allocator.mesh_index_slice(&model.mesh.id()) else {
            continue;
        };
        for (camera_entity, view, target, msaa, layers) in &cameras {
            if !field
                .layers
                .intersects(&layers.cloned().unwrap_or_default())
            {
                continue;
            }
            let key = (entity, camera_entity);
            let Ok(draw_pipeline) = specialized.specialize(
                &cache,
                &draw,
                DrawKey {
                    format: target.main_texture_format(),
                    samples: msaa.samples(),
                },
                &mesh.layout,
            ) else {
                continue;
            };
            let recreate = buffers.views.get(&key).is_none_or(|v| {
                v.count != count || v.lod_count != lod_count || v.gpu.is_some() != gpu
            });
            if recreate {
                let output = buffer(
                    &device,
                    "corn compacted instances",
                    size,
                    BufferUsages::VERTEX
                        | BufferUsages::COPY_DST
                        | BufferUsages::COPY_SRC
                        | if gpu {
                            BufferUsages::STORAGE
                        } else {
                            BufferUsages::empty()
                        },
                );
                let indirect = buffer(
                    &device,
                    "corn LOD indirect draws",
                    lod_count as u64 * 20,
                    BufferUsages::COPY_DST
                        | BufferUsages::COPY_SRC
                        | if gpu {
                            BufferUsages::STORAGE | BufferUsages::INDIRECT
                        } else {
                            BufferUsages::empty()
                        },
                );
                let draw_uniform = buffer(
                    &device,
                    "corn draw uniform",
                    size_of::<DrawUniform>() as u64,
                    BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                );
                let draw_bind = bind(&device, &cache, &pipelines.draw_layout, &[&draw_uniform]);
                let gpu_buffers = gpu.then(|| {
                    GpuViewBuffers::new(
                        &device,
                        &cache,
                        &pipelines,
                        &buffers.fields[&entity].generation.as_ref().unwrap().source,
                        &output,
                        &indirect,
                        UVec2::new(count, lod_count),
                    )
                });
                buffers.views.insert(
                    key,
                    ViewField {
                        count,
                        lod_count,
                        gpu: gpu_buffers,
                        output,
                        indirect,
                        draw_uniform,
                        draw_bind,
                        draw_pipeline,
                        mesh: model.mesh.id(),
                        cpu_indirect: Vec::new(),
                        ready: false,
                    },
                );
            }
            let clip = view.clip_from_world.unwrap_or_else(|| {
                view.clip_from_view * view.world_from_view.to_matrix().inverse()
            });
            let planes = frustum_planes(clip);
            let camera = view.world_from_view.translation();
            // Compute CPU data before borrowing the view map mutably.
            let cpu_data = (!gpu).then(|| {
                compact_instances(
                    &buffers.fields[&entity].cpu,
                    field.world_from_field,
                    camera,
                    &planes,
                    field.radius,
                    &field.material,
                    &model.lod_info,
                )
            });
            let v = buffers.views.get_mut(&key).unwrap();
            v.draw_pipeline = draw_pipeline;
            v.mesh = model.mesh.id();
            v.ready = !gpu;
            queue.write_buffer(
                &v.draw_uniform,
                0,
                bytemuck::bytes_of(&DrawUniform {
                    clip_from_field: clip * field.world_from_field,
                    color: field.material.color.to_f32_array(),
                    flags: [field.material.debug_lod_colors as u32, 0, 0, 0],
                }),
            );
            if let Some(gpu) = &v.gpu {
                let max_distance = if field.material.max_distance.is_finite() {
                    field.material.max_distance.max(0.)
                } else {
                    0.
                };
                queue.write_buffer(
                    &gpu.uniform,
                    0,
                    bytemuck::bytes_of(&CullUniform {
                        world_from_field: field.world_from_field,
                        planes,
                        camera_radius: camera
                            .extend(field.radius * transform_stretch(field.world_from_field)),
                        dimensions: [
                            count,
                            lod_count,
                            count.div_ceil(WORKGROUP),
                            field.material.frustum_culling as u32,
                        ],
                        mesh_offsets: [index.range.start, vertex.range.start, 0, 0],
                        distance: Vec4::new(max_distance, 0., 0., 0.),
                    }),
                );
                let distances = field.material.resolved_distances(lod_count as usize);
                if !distances.is_empty() {
                    queue.write_buffer(&gpu.cutoffs, 0, bytemuck::cast_slice(&distances));
                }
            } else if let Some((compacted, mut indirect)) = cpu_data {
                if !compacted.is_empty() {
                    queue.write_buffer(&v.output, 0, bytemuck::cast_slice(&compacted));
                }
                for args in &mut indirect {
                    args.first_index += index.range.start;
                    args.base_vertex = vertex.range.start as i32;
                }
                queue.write_buffer(&v.indirect, 0, bytemuck::cast_slice(&indirect));
                v.cpu_indirect = indirect;
            }
            live_views.insert(key);
        }
    }
    buffers.fields.retain(|e, _| live_fields.contains(e));
    buffers.views.retain(|key, _| live_views.contains(key));
    rejected.retain(|entity, _| extracted.0.contains_key(entity));
    if log {
        let instances: u64 = buffers.fields.values().map(|f| f.count as u64).sum();
        let bytes: u64 = buffers
            .fields
            .values()
            .filter_map(|f| f.generation.as_ref())
            .map(|g| g.source.size() + g.uniform.size())
            .sum::<u64>()
            + buffers
                .views
                .values()
                .map(|v| {
                    v.output.size()
                        + v.indirect.size()
                        + v.draw_uniform.size()
                        + v.gpu.as_ref().map_or(0, GpuViewBuffers::byte_len)
                })
                .sum::<u64>();
        info!(
            "corn frame={} fields={} view_fields={} instances={} gpu_bytes={} prepare_ms={:.3}",
            buffers.frame,
            buffers.fields.len(),
            buffers.views.len(),
            instances,
            bytes,
            start.elapsed().as_secs_f64() * 1000.
        );
    }
}
fn reject(rejected: &mut HashMap<Entity, String>, entity: Entity, reason: String) {
    if rejected.get(&entity) != Some(&reason) {
        warn!("Corn field {entity:?} skipped: {reason}");
        rejected.insert(entity, reason);
    }
}

fn compute_fields(
    mut ctx: RenderContext,
    mut buffers: ResMut<CornBuffers>,
    extracted: Res<ExtractedCorn>,
    models: Res<RenderAssets<PreparedCornAsset>>,
    pipelines: Res<CornPipelines>,
    cache: Res<PipelineCache>,
    settings: Res<CornRenderSettings>,
) {
    if !pipelines.ready(&cache) {
        return;
    }
    let recorder = ctx.diagnostic_recorder();
    let diagnostics = settings
        .performance_logging
        .then_some(recorder.as_deref())
        .flatten();
    for stored in buffers.fields.values_mut() {
        if !stored.needs_generation {
            continue;
        }
        let Some(generation) = &stored.generation else {
            continue;
        };
        let Some(pipeline) = cache.get_compute_pipeline(pipelines.generation_id(stored.layout))
        else {
            continue;
        };
        let mut pass = ctx
            .command_encoder()
            .begin_compute_pass(&ComputePassDescriptor {
                label: Some("corn generate"),
                ..default()
            });
        let span = diagnostics.pass_span(&mut pass, "corn/generate");
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &generation.bind, &[]);
        pass.dispatch_workgroups(stored.count.div_ceil(WORKGROUP), 1, 1);
        span.end(&mut pass);
        drop(pass);
        stored.needs_generation = false;
    }
    // A field generated above is eligible for scan and draw in this same frame.
    let ready: HashSet<Entity> = buffers
        .fields
        .iter()
        .filter_map(|(e, f)| (!f.needs_generation).then_some(*e))
        .collect();
    for ((entity, view_entity), v) in &mut buffers.views {
        let Some(gpu) = &v.gpu else {
            continue;
        };
        if !ready.contains(entity) {
            continue;
        }
        let Some(model) = models.get(extracted.0[entity].model) else {
            continue;
        };
        ctx.command_encoder().copy_buffer_to_buffer(
            &model.indirect_buffer,
            0,
            &v.indirect,
            0,
            v.lod_count as u64 * 20,
        );
        // Separate passes permit pass-level diagnostics and explicit usage transitions.
        {
            let mut pass = ctx
                .command_encoder()
                .begin_compute_pass(&ComputePassDescriptor {
                    label: Some("corn vote"),
                    ..default()
                });
            let span = diagnostics.pass_span(&mut pass, "corn/vote");
            pass.set_pipeline(cache.get_compute_pipeline(pipelines.cull[0]).unwrap());
            pass.set_bind_group(0, &gpu.bind, &[]);
            pass.dispatch_workgroups(v.count.div_ceil(WORKGROUP), 1, 1);
            span.end(&mut pass);
        }
        {
            let mut pass = ctx
                .command_encoder()
                .begin_compute_pass(&ComputePassDescriptor {
                    label: Some("corn scan"),
                    ..default()
                });
            let span = diagnostics.pass_span(&mut pass, "corn/scan");
            pass.set_pipeline(cache.get_compute_pipeline(pipelines.scan[0]).unwrap());
            for level in &gpu.levels {
                pass.set_bind_group(0, &level.scan, &[]);
                pass.dispatch_workgroups(level.count.div_ceil(WORKGROUP), v.lod_count, 1);
            }
            pass.set_pipeline(cache.get_compute_pipeline(pipelines.scan[1]).unwrap());
            for level in gpu.levels.iter().rev().skip(1) {
                pass.set_bind_group(0, level.add.as_ref().unwrap(), &[]);
                pass.dispatch_workgroups(level.count.div_ceil(WORKGROUP), v.lod_count, 1);
            }
            span.end(&mut pass);
        }
        {
            let mut pass = ctx
                .command_encoder()
                .begin_compute_pass(&ComputePassDescriptor {
                    label: Some("corn compact"),
                    ..default()
                });
            let span = diagnostics.pass_span(&mut pass, "corn/compact");
            pass.set_bind_group(0, &gpu.bind, &[]);
            pass.set_pipeline(cache.get_compute_pipeline(pipelines.cull[1]).unwrap());
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(cache.get_compute_pipeline(pipelines.cull[2]).unwrap());
            pass.dispatch_workgroups(v.count.div_ceil(WORKGROUP), 1, 1);
            span.end(&mut pass);
        }
        if settings.performance_logging {
            for lod in 0..v.lod_count {
                diagnostics.record_u32(
                    ctx.command_encoder(),
                    &v.indirect.slice(lod as u64 * 20 + 4..lod as u64 * 20 + 8),
                    format!("corn/{entity:?}/view_{view_entity:?}/lod_{lod}/visible"),
                );
            }
        }
        v.ready = true;
    }
}

fn draw_fields(
    mut ctx: RenderContext,
    view: ViewQuery<(
        &ExtractedCamera,
        &ViewTarget,
        &ViewDepthTexture,
        Option<&MainPassResolutionOverride>,
    )>,
    buffers: Res<CornBuffers>,
    extracted: Res<ExtractedCorn>,
    meshes: Res<RenderAssets<RenderMesh>>,
    allocator: Res<MeshAllocator>,
    cache: Res<PipelineCache>,
    settings: Res<CornRenderSettings>,
) {
    let view_entity = view.entity();
    if !buffers
        .views
        .iter()
        .any(|((_, camera), v)| *camera == view_entity && v.ready)
    {
        return;
    }
    let (camera, target, depth, resolution) = view.into_inner();
    let color = [Some(target.get_color_attachment())];
    let recorder = ctx.diagnostic_recorder();
    let diagnostics = settings
        .performance_logging
        .then_some(recorder.as_deref())
        .flatten();
    let mut pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("corn instanced draw"),
        color_attachments: &color,
        depth_stencil_attachment: Some(depth.get_attachment(StoreOp::Store)),
        ..default()
    });
    let span = diagnostics.pass_span(&mut pass, "corn/draw");
    if let Some(viewport) =
        Viewport::from_viewport_and_override(camera.viewport.as_ref(), resolution)
    {
        pass.set_camera_viewport(&viewport);
    }
    for ((entity, camera), v) in &buffers.views {
        if *camera != view_entity || !v.ready {
            continue;
        }
        let (Some(pipeline), Some(mesh), Some(vertices), Some(indices)) = (
            cache.get_render_pipeline(v.draw_pipeline),
            meshes.get(v.mesh),
            allocator.mesh_vertex_slice(&v.mesh),
            allocator.mesh_index_slice(&v.mesh),
        ) else {
            continue;
        };
        let RenderMeshBufferInfo::Indexed { index_format, .. } = mesh.buffer_info else {
            continue;
        };
        pass.set_render_pipeline(pipeline);
        pass.set_bind_group(0, &v.draw_bind, &[]);
        pass.set_vertex_buffer(0, vertices.buffer.slice(..));
        pass.set_vertex_buffer(1, v.output.slice(..));
        pass.set_index_buffer(indices.buffer.slice(..), index_format);
        if v.gpu.is_some() {
            if extracted.0[entity].config.draw_mode == CornDrawMode::MultiDraw {
                pass.multi_draw_indexed_indirect(&v.indirect, 0, v.lod_count);
            } else {
                for lod in 0..v.lod_count {
                    pass.draw_indexed_indirect(&v.indirect, lod as u64 * 20);
                }
            }
        } else {
            for args in &v.cpu_indirect {
                if args.instance_count == 0 {
                    continue;
                }
                // WebGL has no base-instance: bind the LOD's vertex stream slice
                // and use instance IDs starting at zero for each direct draw.
                pass.set_vertex_buffer(1, v.output.slice(args.first_instance as u64 * 32..));
                pass.draw_indexed(
                    args.first_index..args.first_index + args.index_count,
                    args.base_vertex,
                    0..args.instance_count,
                );
            }
        }
    }
    span.end(&mut pass);
}

pub(super) fn install(app: &mut App) {
    app.add_plugins(ExtractResourcePlugin::<CornRenderSettings>::default());
    let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
        return;
    };
    render_app
        .init_resource::<ExtractedCorn>()
        .add_systems(ExtractSchedule, extract_fields)
        .add_systems(RenderStartup, init_pipelines)
        .add_systems(
            Render,
            prepare_fields.in_set(RenderSystems::PrepareBindGroups),
        )
        .add_systems(
            RenderGraph,
            compute_fields
                .in_set(RenderGraphSystems::Render)
                .before(camera_driver),
        )
        .add_systems(
            Core3d,
            draw_fields
                .in_set(Core3dSystems::MainPass)
                .after(main_opaque_pass_3d)
                .before(main_transparent_pass_3d),
        );
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod gpu_tests;
