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
    algorithms::{compact_instances, frustum_planes, generate_instances},
    asset::PreparedCornAsset,
    data::{CornData, CornIndirect},
    material::PreparedCornMaterial,
    prelude::*,
    render::{CornViewFields, ExtractedCornField, PendingCornQueues, StoredCornField},
    resource_allocator::CornResourceAllocator,
    validation::InvalidAssets,
};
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
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: None,
                ..default()
            })
            .set(RenderPlugin {
                synchronous_pipeline_compilation: true,
                ..default()
            })
            .disable::<WinitPlugin>()
            .disable::<bevy::log::LogPlugin>()
            .disable::<bevy::audio::AudioPlugin>()
            .disable::<bevy::gilrs::GilrsPlugin>()
            .disable::<PipelinedRenderingPlugin>(),
    )
    .add_plugins(CornRenderingPlugin);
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
    let bytes = target.slice(..).get_mapped_range().to_vec();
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
    let bytes = target.slice(..).get_mapped_range();
    assert!(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .any(|pixel| u16::from(pixel[1]) > u16::from(pixel[0]) + 10
                && u16::from(pixel[1]) > u16::from(pixel[2]) + 10),
        "camera must render green corn pixels"
    );
    drop(bytes);
    target.unmap();
}

fn wait_ready(app: &mut App, field: Entity, views: usize) {
    for _ in 0..500 {
        app.update();
        let entity = app.world().get::<RenderEntity>(field).unwrap().id();
        let world = app.sub_app(RenderApp).world();
        let states = world.resource::<CornViewFields>();
        let states: Vec<_> = states
            .iter()
            .filter(|((_, owner), _)| *owner == entity)
            .collect();
        if states.len() == views && states.iter().all(|(_, state)| state.ready) {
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
        .add(CornPipelineConfig {
            layout: CornLayout::Rectangular,
            ..default()
        });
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
                spacing: FieldSpacing::Auto(1.),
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
    let config = world
        .resource::<RenderAssets<CornPipelineConfig>>()
        .get(field.pipeline)
        .unwrap();
    let source = bevy::tasks::block_on(generate_instances(&field.field, config.layout)).unwrap();
    let bytes = read(app, allocator.get_buffer(&stored.source).unwrap());
    let actual: &[CornData] = bytemuck::cast_slice(&bytes);
    for (actual, expected) in actual.iter().zip(&source) {
        assert_eq!(
            (actual.uuid, actual.enabled),
            (expected.uuid, expected.enabled),
            "source {}, count {}, config {:?}, render field {:?}, generated {}",
            stored.source,
            stored.count,
            stored.resolved,
            world.get::<corn_game_rendering::field::RenderCornField>(entity),
            stored.generated
        );
        assert!((actual.offset - expected.offset).length() < 1e-3);
        assert!((actual.rotation - expected.rotation).length() < 1e-4);
        assert!((actual.scale - expected.scale).abs() < 1e-5);
    }
    let mesh_allocator = world.resource::<MeshAllocator>();
    let vertex = mesh_allocator.mesh_vertex_slice(&model.mesh).unwrap();
    let index = mesh_allocator.mesh_index_slice(&model.mesh).unwrap();
    for ((camera, owner), state) in world
        .resource::<CornViewFields>()
        .iter()
        .filter(|((_, owner), _)| *owner == entity)
    {
        assert_eq!(*owner, entity);
        assert!(state.ready);
        let view = world.get::<ExtractedView>(*camera).unwrap();
        let clip = view
            .clip_from_world
            .unwrap_or_else(|| view.clip_from_view * view.world_from_view.to_matrix().inverse());
        let (expected, mut draws) = bevy::tasks::block_on(compact_instances(
            &source,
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
#[ignore = "requires a GPU adapter"]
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
    for (generation, compaction, draw) in [
        (
            CornBackend::Gpu,
            CornBackend::Gpu,
            CornDrawMode::IndividualIndirect,
        ),
        (CornBackend::Cpu, CornBackend::Cpu, CornDrawMode::Direct),
        (CornBackend::CpuAsync, CornBackend::Gpu, CornDrawMode::Auto),
        (
            CornBackend::Gpu,
            CornBackend::CpuAsync,
            CornDrawMode::Direct,
        ),
        (
            CornBackend::CpuAsync,
            CornBackend::CpuAsync,
            CornDrawMode::Direct,
        ),
    ] {
        {
            let mut configs = app.world_mut().resource_mut::<Assets<CornPipelineConfig>>();
            let mut config = configs.get_mut(&pipeline).unwrap();
            config.generation_backend = generation;
            config.compact_backend = compaction;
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
#[ignore = "requires a GPU adapter"]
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
    assert!(
        world
            .resource::<InvalidAssets<PreparedCornMaterial>>()
            .contains(material.id())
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
#[ignore = "requires a GPU adapter"]
fn hex_procedural_and_scan_boundaries() {
    let mut app = app();
    cameras(&mut app);
    let (entity, pipeline, _, _) = spawn_field(&mut app);
    for prepass in [true, false] {
        {
            let mut configs = app.world_mut().resource_mut::<Assets<CornPipelineConfig>>();
            let mut config = configs.get_mut(&pipeline).unwrap();
            config.layout = CornLayout::Hexagonal;
            config.generator = CornGenerator::Procedural { prepass };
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
        config.layout = CornLayout::Rectangular;
        config.generator = CornGenerator::PreGenerated;
    }
    app.world_mut()
        .entity_mut(entity)
        .insert(CornField::Generated(FieldDesc {
            half_extents: Vec2::new(32768., 0.),
            spacing: FieldSpacing::Auto(1.),
            ..default()
        }));
    wait_ready(&mut app, entity, 2);
    verify(&app, entity);
}

#[test]
#[ignore = "requires a GPU adapter"]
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
    for backend in [CornBackend::Gpu, CornBackend::Cpu, CornBackend::CpuAsync] {
        {
            let mut configs = app.world_mut().resource_mut::<Assets<CornPipelineConfig>>();
            let mut config = configs.get_mut(&pipeline).unwrap();
            config.layout = CornLayout::None;
            config.compact_backend = backend;
            config.draw_mode = CornDrawMode::Auto;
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
