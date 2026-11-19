#![recursion_limit = "256"]
//! Headless tests use the real extraction, retained queue, preparation and Core3d schedules.
//! Run with `cargo test --test gpu -- --ignored --test-threads=1` (a software Vulkan adapter works).
use bevy::{
    prelude::*,
    render::{
        RenderApp,
        mesh::allocator::MeshAllocator,
        render_asset::RenderAssets,
        render_resource::*,
        renderer::{RenderDevice, RenderQueue},
        sync_world::RenderEntity,
        view::ExtractedView,
    },
};
use corn_game_rendering::{
    algorithms::compact::{compact_instances, frustum_planes},
    asset::PreparedCornAsset,
    uniforms::{CornData, CornIndirect},
    material::PreparedCornMaterial,
    prelude::*,
    render::{
        CornViewFields, ExtractedCornField, InvalidCornField, PendingCornQueues, StoredCornField,
    },
    util::resource_allocator::CornResourceAllocator,
};
mod support;

fn buffer(device: &RenderDevice, label: &'static str, size: u64, usage: BufferUsages) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}
use bevy::{
    camera::RenderTarget,
    render::{RenderPlugin, pipelined_rendering::PipelinedRenderingPlugin},
    window::WindowPlugin,
    winit::WinitPlugin,
};

fn app() -> App {
    configured_app(false, true)
}
fn configured_app(default_model: bool, synchronous_pipeline_compilation: bool) -> App {
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: None,
                ..default()
            })
            .set(RenderPlugin {
                synchronous_pipeline_compilation,
                ..default()
            })
            .disable::<WinitPlugin>()
            .disable::<bevy::log::LogPlugin>()
            .disable::<bevy::audio::AudioPlugin>()
            .disable::<bevy::gilrs::GilrsPlugin>()
            .disable::<PipelinedRenderingPlugin>(),
    );
    if default_model {
        app.add_plugins(CornAssetPlugin::with_default_model("corn.glb"));
    }
    app.add_plugins(CornRenderingPlugin);
    while app.plugins_state() != bevy::app::PluginsState::Ready {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    app.sub_app(RenderApp)
        .world()
        .resource::<RenderDevice>()
        .wgpu_device()
        .on_uncaptured_error(std::sync::Arc::new(|error| {
            panic!("GPU validation failed: {error}")
        }));
    app
}
fn read(app: &App, source: &Buffer) -> Vec<u8> {
    let world = app.sub_app(RenderApp).world();
    let device = world.resource::<RenderDevice>();
    let queue = world.resource::<RenderQueue>();
    let target = buffer(
        device,
        "test readback",
        source.size(),
        BufferUsages::MAP_READ | BufferUsages::COPY_DST,
    );
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(source, 0, &target, 0, source.size());
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    target.slice(..).map_async(MapMode::Read, move |result| {
        tx.send(result).unwrap();
    });
    device.poll(PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let bytes = target.slice(..).get_mapped_range().unwrap().to_vec();
    target.unmap();
    bytes
}
fn cameras(app: &mut App) -> Vec<Entity> {
    [Vec3::new(0., 5., 20.), Vec3::new(40., 5., 20.)]
        .into_iter()
        .map(|position| {
            let mut image = Image::new_target_texture(64, 64, TextureFormat::Rgba8UnormSrgb, None);
            image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
            let target = app.world_mut().resource_mut::<Assets<Image>>().add(image);
            app.world_mut()
                .spawn((
                    Camera3d::default(),
                    RenderTarget::Image(target.into()),
                    Msaa::Off,
                    Transform::from_translation(position).looking_at(Vec3::ZERO, Vec3::Y),
                ))
                .id()
        })
        .collect()
}
fn verify_pixels(app: &App, camera: Entity) {
    let bytes = read_pixels(app, camera);
    assert!(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .any(|pixel| u16::from(pixel[1]) > u16::from(pixel[0]) + 10
                && u16::from(pixel[1]) > u16::from(pixel[2]) + 10),
        "camera must render green corn pixels"
    );
}
fn read_pixels(app: &App, camera: Entity) -> Vec<u8> {
    let RenderTarget::Image(handle) = app.world().get::<RenderTarget>(camera).unwrap() else {
        panic!("expected image camera");
    };
    let world = app.sub_app(RenderApp).world();
    let image = world
        .resource::<RenderAssets<bevy::render::texture::GpuImage>>()
        .get(&handle.handle)
        .unwrap();
    let device = world.resource::<RenderDevice>();
    let queue = world.resource::<RenderQueue>();
    let target = buffer(
        device,
        "test image readback",
        64 * 256,
        BufferUsages::COPY_DST | BufferUsages::MAP_READ,
    );
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
    encoder.copy_texture_to_buffer(
        image.texture.as_image_copy(),
        TexelCopyBufferInfo {
            buffer: &target,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: Some(64),
            },
        },
        Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    target.slice(..).map_async(MapMode::Read, move |result| {
        tx.send(result).unwrap();
    });
    device.poll(PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let bytes = target.slice(..).get_mapped_range().unwrap().to_vec();
    target.unmap();
    bytes
}

fn wait_ready(app: &mut App, field: Entity, views: usize) {
    for frame in 0..500 {
        app.update();
        let entity = app.world().get::<RenderEntity>(field).unwrap().id();
        let world = app.sub_app(RenderApp).world();
        let states = world.resource::<CornViewFields>();
        let states: Vec<_> = states
            .iter()
            .filter(|((_, owner), _)| *owner == entity)
            .collect();
        // Asset events and extraction can take multiple frames. An already-ready
        // state from before a mutation must not satisfy the next verification.
        if frame >= 4 && states.len() == views && states.iter().all(|(_, state)| state.ready) {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    panic!("corn renderer failed to become ready");
}
fn spawn_field(
    app: &mut App,
) -> (
    Entity,
    Handle<CornPipelineConfig>,
    Handle<CornMaterial>,
    Handle<CornAsset>,
) {
    let mut mesh = Mesh::from(Cuboid::new(0.5, 2., 0.5));
    let part = mesh.clone();
    mesh.merge(&part).unwrap();
    mesh.merge(&part).unwrap();
    let mut model = CornAsset::new(
        Handle::default(),
        (0..3)
            .map(|i| CornLOD {
                index_count: 36,
                index_offset: i * 36,
            })
            .collect(),
        &mesh,
    );
    model.mesh = app.world_mut().resource_mut::<Assets<Mesh>>().add(mesh);
    let model = app
        .world_mut()
        .resource_mut::<Assets<CornAsset>>()
        .add(model);
    let pipeline = app
        .world_mut()
        .resource_mut::<Assets<CornPipelineConfig>>()
        .add(CornPipelineConfig { ..default() });
    let material = app
        .world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .add(CornMaterial {
            lod_distances: vec![8., 16.],
            frustum_culling: false,
            ..default()
        });
    let entity = app
        .world_mut()
        .spawn((
            CornField::Generated(FieldDesc {
                half_extents: Vec2::splat(8.),
                spacing: FieldSpacing::Rect(Vec2::splat(1.0)),
                seed: 71,
                jitter: 0.4,
                ..default()
            }),
            CornModel(model.clone()),
            CornPipeline(pipeline.clone()),
            CornMaterialHandle(material.clone()),
        ))
        .id();
    (entity, pipeline, material, model)
}
fn verify(app: &App, entity: Entity) {
    let entity = app.world().get::<RenderEntity>(entity).unwrap().id();
    let world = app.sub_app(RenderApp).world();
    let field = world.get::<ExtractedCornField>(entity).unwrap();
    let stored = world.get::<StoredCornField>(entity).unwrap();
    let allocator = world.resource::<CornResourceAllocator>();
    let model = world
        .resource::<RenderAssets<PreparedCornAsset>>()
        .get(field.model)
        .unwrap();
    let source = match &field.field {
        CornField::Generated(desc) if stored.resolved.gpu_generation => support::shader_instances(desc),
        _ => bevy::tasks::block_on(support::generate_field(&field.field)).unwrap(),
    };
    assert_eq!(stored.count as usize, source.len(), "completed instance count");
    let bytes = read(app, allocator.get_buffer(&stored.source).unwrap());
    let actual: &[CornData] = bytemuck::cast_slice(&bytes);
    assert_eq!(actual.len(), source.len(), "entire source buffer generated");
    for (actual, expected) in actual.iter().zip(&source) {
        assert_eq!(
            (actual.uuid, actual.enabled),
            (expected.uuid, expected.enabled),
            "source {}, count {}, config {:?}, render field {:?}, generated {}",
            stored.source,
            stored.count,
            stored.resolved,
            &field.field,
            stored.generated
        );
        assert!((actual.offset - expected.offset).length() < 1e-3);
        assert!((actual.rotation - expected.rotation).length() < 1e-4);
        assert!((actual.scale - expected.scale).abs() < 1e-5);
    }
    let mesh_allocator = world.resource::<MeshAllocator>();
    let vertex = mesh_allocator.mesh_vertex_slice(&model.mesh).unwrap();
    let index = mesh_allocator.mesh_index_slice(&model.mesh).unwrap();
    let states: Vec<_> = world
        .resource::<CornViewFields>()
        .iter()
        .filter(|((_, owner), _)| *owner == entity)
        .collect();
    assert!(!states.is_empty(), "verification requires a prepared view");
    for ((camera, owner), state) in states {
        assert_eq!(*owner, entity);
        assert!(state.ready);
        let view = world.get::<ExtractedView>(*camera).unwrap();
        let clip = view
            .clip_from_world
            .unwrap_or_else(|| view.clip_from_view * view.world_from_view.to_matrix().inverse());
        let compaction_source = if state.gpu { &source } else {
            stored.source_cpu.as_ref().expect("CPU compaction retains its own source").as_ref()
        };
        let (expected, mut draws) = bevy::tasks::block_on(compact_instances(
            compaction_source,
            field.world_from_field,
            view.world_from_view.translation(),
            &frustum_planes(clip),
            field.radius,
            &field.material_cpu,
            &model.lod_info,
        ));
        for draw in &mut draws {
            draw.first_index += index.range.start;
            draw.base_vertex = vertex.range.start as i32;
        }
        let bytes = read(app, allocator.get_buffer(&state.indirect).unwrap());
        assert_eq!(bytemuck::cast_slice::<u8, CornIndirect>(&bytes), draws);
        let bytes = read(app, allocator.get_buffer(&state.output).unwrap());
        let actual: &[CornData] = bytemuck::cast_slice(&bytes);
        for (actual, expected) in actual.iter().zip(&expected) {
            assert!(
                (actual.offset - expected.offset).length() < 1e-3,
                "compacted position {}: {:?} != {:?}",
                actual.uuid,
                actual.offset,
                expected.offset
            );
            assert!((actual.rotation - expected.rotation).length() < 1e-4);
            assert!((actual.scale - expected.scale).abs() < 1e-5);
        }
        assert_eq!(
            actual[..expected.len()]
                .iter()
                .map(|v| (v.uuid, v.enabled))
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|v| (v.uuid, v.enabled))
                .collect::<Vec<_>>()
        );
    }
}

#[test]
//#[ignore = "requires a GPU adapter"]
fn headless_pipeline_and_backend_changes() {
    let mut app = app();
    let cameras = cameras(&mut app);
    let (entity, pipeline, material, model) = spawn_field(&mut app);
    wait_ready(&mut app, entity, 2);
    let render = app.world().get::<RenderEntity>(entity).unwrap().id();
    let resolved = app
        .sub_app(RenderApp)
        .world()
        .get::<StoredCornField>(render)
        .unwrap()
        .resolved;
    assert!(
        resolved.gpu_generation && resolved.gpu_compaction,
        "this integration test requires compute and indirect-first-instance support"
    );
    verify(&app, entity);
    verify_pixels(&app, cameras[0]);
    for (generation, draw) in [
        (
            GenerationBackend::Gpu,
            CornDrawMode::Gpu { multi_draw: false },
        ),
        (
            GenerationBackend::Cpu,
            CornDrawMode::Cpu { run_async: false },
        ),
        (GenerationBackend::CpuAsync, CornDrawMode::Auto),
        (
            GenerationBackend::Gpu,
            CornDrawMode::Cpu { run_async: true },
        ),
        (
            GenerationBackend::CpuAsync,
            CornDrawMode::Cpu { run_async: true },
        ),
    ] {
        {
            let mut configs = app.world_mut().resource_mut::<Assets<CornPipelineConfig>>();
            let mut config = configs.get_mut(&pipeline).unwrap();
            config.generation_backend = generation;
            config.draw_mode = draw;
        }
        wait_ready(&mut app, entity, 2);
        verify(&app, entity);
    }
    // A model edit must discard jobs using the previous mesh and LOD metadata.
    let mesh = app
        .world()
        .resource::<Assets<CornAsset>>()
        .get(&model)
        .unwrap()
        .mesh
        .clone();
    let geometry = app
        .world()
        .resource::<Assets<Mesh>>()
        .get(&mesh)
        .unwrap()
        .clone();
    let mesh = app.world_mut().resource_mut::<Assets<Mesh>>().add(geometry);
    {
        let mut models = app.world_mut().resource_mut::<Assets<CornAsset>>();
        let mut model = models.get_mut(&model).unwrap();
        model.mesh = mesh;
        model.lod_info.swap(0, 2);
    }
    wait_ready(&mut app, entity, 2);
    verify(&app, entity);
    // Material updates and transformed fields need fresh culling, without changing mesh pipeline types.
    app.world_mut().get_mut::<Transform>(entity).unwrap().scale = Vec3::new(-2., 0.5, 3.);
    app.world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .get_mut(&material)
        .unwrap()
        .max_distance = 10.;
    for _ in 0..20 {
        app.update();
    }
    wait_ready(&mut app, entity, 2);
    verify(&app, entity);
}

#[test]
//#[ignore = "requires a GPU adapter"]
fn invalid_assets_retry_and_resource_cleanup() {
    let mut app = app();
    cameras(&mut app);
    let (entity, _, material, _) = spawn_field(&mut app);
    wait_ready(&mut app, entity, 2);
    let render = app.world().get::<RenderEntity>(entity).unwrap().id();
    let source = app
        .sub_app(RenderApp)
        .world()
        .get::<StoredCornField>(render)
        .unwrap()
        .source;
    let resources: Vec<_> = app
        .sub_app(RenderApp)
        .world()
        .resource::<CornViewFields>()
        .values()
        .map(|v| (v.output, v.indirect))
        .collect();
    app.world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .get_mut(&material)
        .unwrap()
        .max_distance = f32::NAN;
    for _ in 0..4 {
        app.update();
    }
    let world = app.sub_app(RenderApp).world();
    assert!(world.get::<InvalidCornField>(render).is_some());
    // Invalid source assets are still available in the render world.
    assert!(
        world
            .resource::<RenderAssets<PreparedCornMaterial>>()
            .get(material.id())
            .is_some()
    );
    assert!(world.get::<StoredCornField>(render).is_none());
    assert!(world.resource::<CornViewFields>().is_empty());
    assert!(
        world
            .resource::<PendingCornQueues>()
            .values()
            .all(|q| q.current_frame.is_empty())
    );
    let allocator = world.resource::<CornResourceAllocator>();
    assert!(!allocator.buffer_exists(&source));
    for (output, indirect) in resources {
        assert!(!allocator.buffer_exists(&output));
        assert!(!allocator.buffer_exists(&indirect));
    }
    app.world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .get_mut(&material)
        .unwrap()
        .max_distance = f32::INFINITY;
    wait_ready(&mut app, entity, 2);
    verify(&app, entity);
    app.world_mut()
        .entity_mut(entity)
        .remove::<CornMaterialHandle>();
    for _ in 0..3 {
        app.update();
    }
    assert!(
        app.sub_app(RenderApp)
            .world()
            .get::<StoredCornField>(render)
            .is_none()
    );
    assert!(
        app.sub_app(RenderApp)
            .world()
            .resource::<CornViewFields>()
            .is_empty()
    );
}

#[test]
//#[ignore = "requires a GPU adapter"]
fn hex_procedural_and_scan_boundaries() {
    let mut app = app();
    cameras(&mut app);
    let (entity, pipeline, _, _) = spawn_field(&mut app);
    for generator in [
        CornGenerator::PreGenerated,
        CornGenerator::ProceduralPrepass,
    ] {
        {
            let mut configs = app.world_mut().resource_mut::<Assets<CornPipelineConfig>>();
            let mut config = configs.get_mut(&pipeline).unwrap();
            config.generator = generator;
        }
        app.world_mut()
            .entity_mut(entity)
            .insert(CornField::Generated(FieldDesc {
                half_extents: Vec2::splat(130.),
                spacing: FieldSpacing::Hex(1.),
                ..default()
            }));
        wait_ready(&mut app, entity, 2);
        verify(&app, entity);
    }
    // 65,537 instances cross the first scan's 256-chunk boundary.
    {
        let mut configs = app.world_mut().resource_mut::<Assets<CornPipelineConfig>>();
        let mut config = configs.get_mut(&pipeline).unwrap();
        config.generator = CornGenerator::PreGenerated;
    }
    app.world_mut()
        .entity_mut(entity)
        .insert(CornField::Generated(FieldDesc {
            // Zero extent now selects FieldBase::Empty. A positive extent below
            // the row spacing preserves this fixture's single row.
            half_extents: Vec2::new(32768., 0.1),
            spacing: FieldSpacing::Hex(1.),
            ..default()
        }));
    assert_eq!(app.world().get::<CornField>(entity).unwrap().instance_count().unwrap(), 65_537);
    wait_ready(&mut app, entity, 2);
    verify(&app, entity);
}

#[test]
//#[ignore = "requires a GPU adapter"]
fn delayed_material_manual_resize_and_camera_removal() {
    let mut app = app();
    let cameras = cameras(&mut app);
    let (entity, pipeline, _, _) = spawn_field(&mut app);
    let delayed = app
        .world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .reserve_handle();
    app.world_mut()
        .entity_mut(entity)
        .insert(CornMaterialHandle(delayed.clone()));
    for _ in 0..5 {
        app.update();
    }
    assert!(
        app.sub_app(RenderApp)
            .world()
            .resource::<PendingCornQueues>()
            .values()
            .any(|q| !q.current_frame.is_empty())
    );
    app.world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .insert(
            delayed.id(),
            CornMaterial {
                frustum_culling: false,
                ..default()
            },
        )
        .unwrap();
    wait_ready(&mut app, entity, 2);
    verify(&app, entity);
    // Uploading manual data must survive changes in length and generation mode.
    for draw in [
        CornDrawMode::Gpu { multi_draw: true },
        CornDrawMode::Cpu { run_async: false },
        CornDrawMode::Cpu { run_async: true },
    ] {
        {
            let mut configs = app.world_mut().resource_mut::<Assets<CornPipelineConfig>>();
            let mut config = configs.get_mut(&pipeline).unwrap();
            config.draw_mode = draw;
        }
        for count in [3, 513, 1] {
            let instances = (0..count)
                .map(|id| CornData {
                    offset: Vec3::new(id as f32 * 0.2, 0., 0.),
                    scale: if id % 2 == 0 { 1. } else { -1. },
                    rotation: Vec2::Y,
                    uuid: 10_000 + id,
                    enabled: u32::from(id % 3 != 1),
                })
                .collect();
            app.world_mut()
                .entity_mut(entity)
                .insert(CornField::Manual(instances));
            wait_ready(&mut app, entity, 2);
            verify(&app, entity);
        }
    }
    app.world_mut()
        .entity_mut(entity)
        .insert(CornField::Manual(vec![]));
    for _ in 0..3 {
        app.update();
    }
    assert!(
        app.sub_app(RenderApp)
            .world()
            .resource::<CornViewFields>()
            .is_empty()
    );
    app.world_mut()
        .entity_mut(entity)
        .insert(CornField::Manual(vec![CornData {
            scale: 1.,
            rotation: Vec2::Y,
            enabled: 1,
            ..default()
        }]));
    wait_ready(&mut app, entity, 2);
    app.world_mut().despawn(cameras[1]);
    wait_ready(&mut app, entity, 1);
    verify(&app, entity);
    app.world_mut().despawn(entity);
    for _ in 0..3 {
        app.update();
    }
    assert!(
        app.sub_app(RenderApp)
            .world()
            .resource::<CornViewFields>()
            .is_empty()
    );
}

// Exercise the actual demo setup, including delayed GLTF loading, ordinary PBR
// meshes, default MSAA, and asynchronous pipeline compilation.
#[allow(dead_code)]
mod main_program {
    include!("../src/main.rs");

    pub fn install_scene(app: &mut App) {
        app.add_systems(Startup, setup);
    }
}

#[test]
//#[ignore = "requires a GPU adapter"]
fn main_program_large_field_stays_visible() {
    use bevy::{
        camera::primitives::Aabb,
        core_pipeline::core_3d::Opaque3d,
        render::{render_phase::ViewBinnedRenderPhases, view::RenderVisibleEntities},
    };
    let mut app = configured_app(true, false);
    main_program::install_scene(&mut app);
    app.update();
    let field = app
        .world_mut()
        .query_filtered::<Entity, With<CornField>>()
        .single(app.world())
        .unwrap();
    let camera = app
        .world_mut()
        .query_filtered::<Entity, With<Camera3d>>()
        .single(app.world())
        .unwrap();
    let mut image = Image::new_target_texture(64, 64, TextureFormat::Rgba8UnormSrgb, None);
    image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    let target = app.world_mut().resource_mut::<Assets<Image>>().add(image);
    app.world_mut()
        .entity_mut(camera)
        .insert(RenderTarget::Image(target.into()));
    let material = app
        .world()
        .get::<CornMaterialHandle>(field)
        .unwrap()
        .0
        .clone();
    {
        let mut assets = app.world_mut().resource_mut::<Assets<CornMaterial>>();
        let mut material = assets.get_mut(&material).unwrap();
        material.color = LinearRgba::new(1., 0., 1., 1.);
        // Keep all 3.2 million generated instances and the full scan hierarchy,
        // but bound raster work so this test is practical on software Vulkan.
        material.max_distance = 48.;
        material.frustum_culling = true;
    }
    wait_ready(&mut app, field, 1);
    for frame in 0..8 {
        app.update();
        let render = app.world().get::<RenderEntity>(field).unwrap().id();
        let world = app.sub_app(RenderApp).world();
        let extracted = world
            .get::<ExtractedCornField>(render)
            .expect("field extracted");
        let stored = world
            .get::<StoredCornField>(render)
            .expect("field prepared");
        assert!(stored.count > 1_000_000);
        let bounds = app.world().get::<Aabb>(field).expect("field bounds");
        assert!(bounds.half_extents.x >= 500.);
        let render_camera = app.world().get::<RenderEntity>(camera).unwrap().id();
        let visible = world.get::<RenderVisibleEntities>(render_camera).unwrap();
        assert!(
            visible
                .get::<CornField>()
                .unwrap()
                .iter_visible()
                .any(|(&e, _)| e == render),
            "frame {frame}: field CPU-visible"
        );
        let view = world.get::<ExtractedView>(render_camera).unwrap();
        let phase = world
            .resource::<ViewBinnedRenderPhases<Opaque3d>>()
            .get(&view.retained_view_entity)
            .unwrap();
        assert!(
            phase.non_mesh_items.values().any(|bin| bin
                .entities
                .contains_key(&bevy::render::sync_world::MainEntity::from(field))),
            "frame {frame}: field queued"
        );
        let state = world
            .resource::<CornViewFields>()
            .get(&(render_camera, render))
            .expect("view prepared");
        assert!(state.ready, "frame {frame}: compute ready");
        let allocator = world.resource::<CornResourceAllocator>();
        let bytes = read(&app, allocator.get_buffer(&state.indirect).unwrap());
        let draws: &[CornIndirect] = bytemuck::cast_slice(&bytes);
        let total: u32 = draws.iter().map(|d| d.instance_count).sum();
        assert!(
            total > 0,
            "frame {frame}: culling produced no instances; radius {}",
            extracted.radius
        );
    }
    verify(&app, field);
    let pixels = read_pixels(&app, camera);
    assert!(
        pixels
            .as_chunks::<4>()
            .0
            .iter()
            .any(|p| p[0] > 150 && p[1] < 100 && p[2] > 150),
        "main scene must contain magenta corn pixels"
    );
    for (position, culling) in [
        (Vec3::new(-5., 5., 5.), true),
        (Vec3::new(0., 25.125, 24.75), true),
        (Vec3::new(0., 25.125, 24.75), false),
        (Vec3::new(-5., 5., 5.), true),
    ] {
        *app.world_mut().get_mut::<Transform>(camera).unwrap() =
            Transform::from_translation(position).looking_at(Vec3::ZERO, Vec3::Y);
        app.world_mut()
            .resource_mut::<Assets<CornMaterial>>()
            .get_mut(&material)
            .unwrap()
            .frustum_culling = culling;
        for _ in 0..6 {
            app.update();
        }
        let render = app.world().get::<RenderEntity>(field).unwrap().id();
        let render_camera = app.world().get::<RenderEntity>(camera).unwrap().id();
        let world = app.sub_app(RenderApp).world();
        let view = world.get::<ExtractedView>(render_camera).unwrap();
        let phase = world
            .resource::<ViewBinnedRenderPhases<Opaque3d>>()
            .get(&view.retained_view_entity)
            .unwrap();
        assert!(
            phase.non_mesh_items.values().any(|bin| bin
                .entities
                .contains_key(&bevy::render::sync_world::MainEntity::from(field))),
            "corn stays queued after camera/material change at {position}, culling {culling}"
        );
        assert!(
            world
                .resource::<CornViewFields>()
                .contains_key(&(render_camera, render)),
            "corn view survives camera/material changes"
        );
        let state = world
            .resource::<CornViewFields>()
            .get(&(render_camera, render))
            .unwrap();
        let bytes = read(
            &app,
            world
                .resource::<CornResourceAllocator>()
                .get_buffer(&state.indirect)
                .unwrap(),
        );
        let draws: &[CornIndirect] = bytemuck::cast_slice(&bytes);
        assert!(
            draws.iter().any(|draw| draw.instance_count > 0),
            "nonempty cull at {position}"
        );
        verify(&app, field);
        let pixels = read_pixels(&app, camera);
        let contrast = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| (i16::from(p[0]) - i16::from(p[1])).min(i16::from(p[2]) - i16::from(p[1])))
            .max()
            .unwrap();
        assert!(
            contrast > 10,
            "corn pixels at {position} with culling {culling}, contrast {contrast}"
        );
    }
}

#[test]
//#[ignore = "requires a GPU adapter"]
fn retained_queue_preserves_corn_and_pbr_meshes() {
    use bevy::{
        core_pipeline::core_3d::Opaque3d,
        render::{
            batching::NoAutomaticBatching, render_phase::ViewBinnedRenderPhases,
            sync_world::MainEntity,
        },
    };
    let mut app = app();
    let camera = cameras(&mut app)[0];
    let (field, _, material, _) = spawn_field(&mut app);
    let mesh = app
        .world_mut()
        .resource_mut::<Assets<Mesh>>()
        .add(Cuboid::default());
    let pbr_material = app
        .world_mut()
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial::default());
    let cube = app
        .world_mut()
        .spawn((
            Mesh3d(mesh),
            MeshMaterial3d(pbr_material.clone()),
            NoAutomaticBatching,
            Transform::from_xyz(0., 2., 0.),
        ))
        .id();
    wait_ready(&mut app, field, 2);
    for frame in 0..12 {
        // Simultaneous changes exercise both directions of phase ownership.
        app.world_mut()
            .resource_mut::<Assets<CornMaterial>>()
            .get_mut(&material)
            .unwrap()
            .frustum_culling = frame % 2 == 0;
        app.world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .get_mut(&pbr_material)
            .unwrap()
            .base_color = Color::srgb(frame as f32 / 12., 0., 0.);
        for _ in 0..4 {
            app.update();
        }
        let render_camera = app.world().get::<RenderEntity>(camera).unwrap().id();
        let world = app.sub_app(RenderApp).world();
        let view = world.get::<ExtractedView>(render_camera).unwrap();
        let phase = world
            .resource::<ViewBinnedRenderPhases<Opaque3d>>()
            .get(&view.retained_view_entity)
            .unwrap();
        assert!(
            phase
                .non_mesh_items
                .values()
                .any(|bin| bin.entities.contains_key(&MainEntity::from(field))),
            "frame {frame}: corn retained after edits"
        );
        assert!(
            phase
                .unbatchable_meshes
                .values()
                .any(|bin| bin.entities.contains_key(&MainEntity::from(cube))),
            "frame {frame}: PBR retained after edits"
        );
        verify(&app, field);
        verify_pixels(&app, camera);
    }
    app.world_mut().entity_mut(field).insert(Visibility::Hidden);
    for _ in 0..4 {
        app.update();
    }
    assert!(
        app.sub_app(RenderApp)
            .world()
            .resource::<CornViewFields>()
            .is_empty()
    );
    app.world_mut()
        .entity_mut(field)
        .insert(Visibility::Visible);
    wait_ready(&mut app, field, 2);
    verify(&app, field);
    verify_pixels(&app, camera);
}

#[test]
//#[ignore = "requires a GPU adapter"]
fn frustum_culling_selects_known_instances_after_camera_moves() {
    let mut app = app();
    let cameras = cameras(&mut app);
    app.world_mut().despawn(cameras[1]);
    let camera = cameras[0];
    let (field, pipeline, material, _) = spawn_field(&mut app);
    app.world_mut()
        .resource_mut::<Assets<CornPipelineConfig>>()
        .get_mut(&pipeline)
        .unwrap()
        .draw_mode = CornDrawMode::Auto;
    let positions = [
        Vec3::ZERO,
        Vec3::Z * 20.,
        Vec3::X * 100.,
        Vec3::NEG_Z * 100.,
        Vec3::ZERO,
    ];
    app.world_mut().entity_mut(field).insert(CornField::Manual(
        positions
            .into_iter()
            .enumerate()
            .map(|(id, offset)| CornData {
                offset,
                scale: 1.,
                rotation: Vec2::Y,
                uuid: id as u32,
                enabled: u32::from(id != 4),
            })
            .collect(),
    ));
    {
        let mut assets = app.world_mut().resource_mut::<Assets<CornMaterial>>();
        let mut material = assets.get_mut(&material).unwrap();
        material.frustum_culling = true;
        material.max_distance = 50.;
    }
    for (target, culling, expected) in [
        (Vec3::ZERO, true, vec![0]),
        (Vec3::Z * 20., true, vec![1]),
        (Vec3::Z * 20., false, vec![0, 1]),
        (Vec3::ZERO, true, vec![0]),
    ] {
        *app.world_mut().get_mut::<Transform>(camera).unwrap() =
            Transform::from_xyz(0., 0., 10.).looking_at(target, Vec3::Y);
        app.world_mut()
            .resource_mut::<Assets<CornMaterial>>()
            .get_mut(&material)
            .unwrap()
            .frustum_culling = culling;
        wait_ready(&mut app, field, 1);
        verify(&app, field);
        let render = app.world().get::<RenderEntity>(field).unwrap().id();
        let world = app.sub_app(RenderApp).world();
        let state = world
            .resource::<CornViewFields>()
            .iter()
            .find(|((_, owner), _)| *owner == render)
            .unwrap()
            .1;
        let allocator = world.resource::<CornResourceAllocator>();
        let bytes = read(&app, allocator.get_buffer(&state.indirect).unwrap());
        let draws: &[CornIndirect] = bytemuck::cast_slice(&bytes);
        let count: usize = draws.iter().map(|draw| draw.instance_count as usize).sum();
        let bytes = read(&app, allocator.get_buffer(&state.output).unwrap());
        let instances: &[CornData] = bytemuck::cast_slice(&bytes);
        assert_eq!(
            instances[..count]
                .iter()
                .map(|instance| instance.uuid)
                .collect::<Vec<_>>(),
            expected
        );
        verify_pixels(&app, camera);
    }
}

#[test]
//#[ignore = "requires a GPU adapter"]
fn loaded_model_renders_each_lod() {
    let mut app = app();
    let cameras = cameras(&mut app);
    app.world_mut().despawn(cameras[1]);
    let camera = cameras[0];
    *app.world_mut().get_mut::<Transform>(camera).unwrap() =
        Transform::from_xyz(0., 1., 5.).looking_at(Vec3::Y, Vec3::Y);
    let (field, pipeline, material, _) = spawn_field(&mut app);
    let model: Handle<CornAsset> = app.world().resource::<AssetServer>().load("corn.glb");
    app.world_mut().entity_mut(field).insert((
        CornModel(model.clone()),
        CornField::Manual(vec![CornData {
            scale: 1.,
            rotation: Vec2::Y,
            enabled: 1,
            ..default()
        }]),
    ));
    app.world_mut()
        .resource_mut::<Assets<CornPipelineConfig>>()
        .get_mut(&pipeline)
        .unwrap()
        .draw_mode = CornDrawMode::Auto;
    wait_ready(&mut app, field, 1);
    let lod_count = app
        .world()
        .resource::<Assets<CornAsset>>()
        .get(&model)
        .unwrap()
        .lod_info
        .len();
    for lod in 0..lod_count {
        app.world_mut()
            .resource_mut::<Assets<CornMaterial>>()
            .get_mut(&material)
            .unwrap()
            .lod_distances = (0..lod_count - 1)
            .map(|i| if i < lod { 0. } else { f32::INFINITY })
            .collect();
        wait_ready(&mut app, field, 1);
        verify(&app, field);
        verify_pixels(&app, camera);
    }
}

#[test]
//#[ignore = "requires a GPU adapter"]
fn indirect_draws_render_large_late_lods() {
    let mut app = app();
    let cameras = cameras(&mut app);
    app.world_mut().despawn(cameras[1]);
    let camera = cameras[0];
    let (field, pipeline, material, _) = spawn_field(&mut app);
    app.world_mut()
        .resource_mut::<Assets<CornPipelineConfig>>()
        .get_mut(&pipeline)
        .unwrap()
        .draw_mode = CornDrawMode::Auto;
    app.world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .get_mut(&material)
        .unwrap()
        .lod_distances = vec![0., 0.];
    for count in [65_535, 65_536, 65_537, 213_403] {
        app.world_mut().entity_mut(field).insert(CornField::Manual(
            (0..count)
                .map(|uuid| CornData {
                    scale: 1.,
                    rotation: Vec2::Y,
                    enabled: 1,
                    uuid,
                    ..default()
                })
                .collect(),
        ));
        wait_ready(&mut app, field, 1);
        verify(&app, field);
        verify_pixels(&app, camera);
    }
}

#[test]
//#[ignore = "requires a GPU adapter"]
fn changed_fields_validate_before_queue_and_recover() {
    use bevy::{core_pipeline::core_3d::Opaque3d, render::render_phase::ViewBinnedRenderPhases};
    use corn_game_rendering::render::CornPrepassPhases;
    let mut app = app();
    cameras(&mut app);
    let (field, pipeline, _, _) = spawn_field(&mut app);
    wait_ready(&mut app, field, 2);
    let render = app.world().get::<RenderEntity>(field).unwrap().id();
    let valid = app.world().get::<CornField>(field).unwrap().clone();
    let snapshot = app.sub_app(RenderApp).world().get::<ExtractedCornField>(render)
        .unwrap().loaded.as_ref().unwrap().clone();
    for _ in 0..3 { app.update(); }
    assert!(std::ptr::eq(snapshot.field(), app.sub_app(RenderApp).world()
        .get::<ExtractedCornField>(render).unwrap().loaded.as_ref().unwrap().field()));
    for invalid in [
        FieldDesc {
            spacing: FieldSpacing::Hex(0.),
            ..default()
        },
        FieldDesc {
            half_extents: Vec2::splat(f32::MAX),
            spacing: FieldSpacing::Hex(1.),
            ..default()
        },
    ] {
        app.world_mut()
            .entity_mut(field)
            .insert(CornField::Generated(invalid));
        for _ in 0..4 {
            app.update();
        }
        let world = app.sub_app(RenderApp).world();
        // The original invalid description reaches the render world intact.
        assert_eq!(
            world.get::<ExtractedCornField>(render).unwrap().field,
            CornField::Generated(invalid)
        );
        assert!(world.get::<InvalidCornField>(render).is_some());
        assert!(!std::ptr::eq(snapshot.field(), world.get::<ExtractedCornField>(render)
            .unwrap().loaded.as_ref().unwrap().field()));
        assert!(world.get::<StoredCornField>(render).is_none());
        assert!(world.resource::<CornViewFields>().is_empty());
        let phases = world.resource::<CornPrepassPhases>();
        assert!(phases.generation.values().all(Vec::is_empty));
        assert!(phases.culling.values().all(Vec::is_empty));
        assert!(
            world
                .resource::<ViewBinnedRenderPhases<Opaque3d>>()
                .values()
                .all(|phase| {
                    phase.non_mesh_items.values().all(|bin| {
                        !bin.entities
                            .contains_key(&bevy::render::sync_world::MainEntity::from(field))
                    })
                })
        );
        app.world_mut().entity_mut(field).insert(valid.clone());
        wait_ready(&mut app, field, 2);
    }
    app.world_mut()
        .resource_mut::<Assets<CornPipelineConfig>>()
        .get_mut(&pipeline)
        .unwrap()
        .generator = CornGenerator::ProceduralVertex;
    for _ in 0..4 {
        app.update();
    }
    assert!(matches!(
        app.sub_app(RenderApp)
            .world()
            .get::<InvalidCornField>(render),
        Some(InvalidCornField(
            corn_game_rendering::CornFieldError::UnsupportedVertexGeneration
        ))
    ));
    app.world_mut()
        .resource_mut::<Assets<CornPipelineConfig>>()
        .get_mut(&pipeline)
        .unwrap()
        .generator = CornGenerator::PreGenerated;
    wait_ready(&mut app, field, 2);
    app.world_mut().entity_mut(field).remove::<CornField>();
    for _ in 0..4 {
        app.update();
    }
    assert!(
        app.sub_app(RenderApp)
            .world()
            .get::<StoredCornField>(render)
            .is_none()
    );
    assert!(
        app.sub_app(RenderApp)
            .world()
            .resource::<CornViewFields>()
            .is_empty()
    );
}

#[test]
//[ignore = "requires a GPU adapter"]
fn pbr_lighting_and_draw_variants() {
    let mut app = app();
    let cameras = cameras(&mut app);
    app.world_mut().despawn(cameras[1]);
    let camera = cameras[0];
    let (field, _, material, model) = spawn_field(&mut app);
    app.world_mut()
        .resource_mut::<GlobalAmbientLight>()
        .brightness = 0.;
    let light = app
        .world_mut()
        .spawn((
            DirectionalLight {
                illuminance: 0.,
                ..default()
            },
            Transform::default().looking_to(Vec3::new(0.3, -1., -0.5), Vec3::Y),
        ))
        .id();
    wait_ready(&mut app, field, 1);
    let dark = read_pixels(&app, camera);
    app.world_mut()
        .get_mut::<DirectionalLight>(light)
        .unwrap()
        .illuminance = 20_000.;
    for _ in 0..8 {
        app.update();
    }
    let lit = read_pixels(&app, camera);
    assert!(
        lit.iter()
            .zip(&dark)
            .filter(|(a, b)| **a > b.saturating_add(10))
            .count()
            > 20,
        "corn must respond to the PBR directional light"
    );
    verify_pixels(&app, camera);
    for (lod, instance, msaa) in [
        (true, false, Msaa::Off),
        (false, true, Msaa::Sample4),
        (false, false, Msaa::Off),
    ] {
        {
            let mut materials = app.world_mut().resource_mut::<Assets<CornMaterial>>();
            let mut material = materials.get_mut(&material).unwrap();
            material.debug_lod_colors = lod;
            material.debug_instance_colors = instance;
        }
        app.world_mut().entity_mut(camera).insert(msaa);
        wait_ready(&mut app, field, 1);
        let pixels = read_pixels(&app, camera);
        assert_ne!(pixels, dark, "each draw variant must compile and render");
    }
    // The shader also supports imported meshes without vertex normals.
    let mesh = app
        .world()
        .resource::<Assets<CornAsset>>()
        .get(&model)
        .unwrap()
        .mesh
        .clone();
    let mut geometry = app
        .world()
        .resource::<Assets<Mesh>>()
        .get(&mesh)
        .unwrap()
        .clone();
    geometry.remove_attribute(Mesh::ATTRIBUTE_NORMAL);
    let mesh = app.world_mut().resource_mut::<Assets<Mesh>>().add(geometry);
    app.world_mut()
        .resource_mut::<Assets<CornAsset>>()
        .get_mut(&model)
        .unwrap()
        .mesh = mesh;
    wait_ready(&mut app, field, 1);
    verify_pixels(&app, camera);
}
