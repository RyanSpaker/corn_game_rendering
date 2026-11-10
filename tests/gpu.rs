#![recursion_limit = "256"]
//! Opt-in headless integration tests, exercising the actual Bevy schedules.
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
    algorithms::{
        compact_instances as compact_instances_async, frustum_planes,
        generate_instances as generate_instances_async,
    },
    asset::PreparedCornAsset,
    data::{CornData, CornIndirect},
    material::PreparedCornMaterial,
    pipeline::CornPipelineResources,
    prelude::*,
    render::{ExtractedField, StoredField, ViewField},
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
fn wait_ready(app: &mut App, field: Entity, view_count: usize) {
    for _ in 0..500 {
        app.update();
        let entity = app.world().get::<RenderEntity>(field).unwrap().id();
        let world = app.sub_app(RenderApp).world();
        let mut query = world.try_query::<&ViewField>().unwrap();
        let views: Vec<_> = query.iter(world).filter(|v| v.owner == entity).collect();
        if views.len() == view_count && views.iter().all(|v| v.ready) {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    panic!("corn pipeline did not become ready");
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
fn verify(app: &App, entity: Entity) {
    let entity = app.world().get::<RenderEntity>(entity).unwrap().id();
    let world = app.sub_app(RenderApp).world();
    let f = world.get::<ExtractedField>(entity).unwrap();
    let stored = world.get::<StoredField>(entity).unwrap();
    let reference = generate_instances(&f.field, f.config.layout).unwrap();
    let bytes = read(app, &stored.source);
    let actual: &[CornData] = bytemuck::cast_slice(&bytes);
    assert_eq!(actual.len(), reference.len());
    for (a, b) in actual.iter().zip(&reference) {
        assert_eq!((a.uuid, a.enabled), (b.uuid, b.enabled));
        assert!(
            (a.offset - b.offset).length() < 1e-3,
            "{:?} != {:?}",
            a.offset,
            b.offset
        );
        assert!((a.scale - b.scale).abs() < 1e-5);
        assert!((a.rotation - b.rotation).length() < 1e-4);
    }
    let model = world
        .resource::<RenderAssets<PreparedCornAsset>>()
        .get(f.model)
        .unwrap();
    let material = &world
        .resource::<RenderAssets<PreparedCornMaterial>>()
        .get(f.material)
        .unwrap()
        .material;
    let allocator = world.resource::<MeshAllocator>();
    let vertex = allocator.mesh_vertex_slice(&model.mesh.id()).unwrap();
    let index = allocator.mesh_index_slice(&model.mesh.id()).unwrap();
    let mut query = world.try_query::<&ViewField>().unwrap();
    for v in query.iter(world).filter(|v| v.owner == entity) {
        let view = world.get::<ExtractedView>(v.camera).unwrap();
        let clip = view
            .clip_from_world
            .unwrap_or_else(|| view.clip_from_view * view.world_from_view.to_matrix().inverse());
        let (expected, mut draws) = compact_instances(
            &reference,
            f.world_from_field,
            view.world_from_view.translation(),
            &frustum_planes(clip),
            f.radius,
            material,
            &model.lod_info,
        );
        if !v.ready {
            assert!(expected.is_empty());
            continue;
        }
        for draw in &mut draws {
            draw.first_index += index.range.start;
            draw.base_vertex = vertex.range.start as i32;
        }
        let bytes = read(app, &v.indirect);
        let actual: &[CornIndirect] = bytemuck::cast_slice(&bytes);
        assert_eq!(actual, draws);
        let bytes = read(app, &v.output);
        let actual: &[CornData] = bytemuck::cast_slice(&bytes);
        assert_eq!(
            actual[..expected.len()]
                .iter()
                .map(|a| (a.uuid, a.enabled))
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|a| (a.uuid, a.enabled))
                .collect::<Vec<_>>()
        );
    }
}
fn field(columns: u32, rows: u32, layout: CornLayout) -> CornField {
    CornField::Generated(FieldDesc {
        half_extents: Vec2::new((columns - 1) as f32 * 0.5, (rows - 1) as f32 * 0.5),
        spacing: FieldSpacing::Auto(1.),
        seed: 99,
        jitter: 0.7,
        scale_range: Vec2::new(0.6, 1.8),
        center: Vec3::new(
            if layout == CornLayout::Hexagonal {
                0.25
            } else {
                0.
            },
            0.,
            0.,
        ),
    })
}
fn spawn_field(
    app: &mut App,
) -> (
    Entity,
    Handle<CornPipelineConfig>,
    Handle<CornMaterial>,
    Handle<CornAsset>,
) {
    let mut mesh = Mesh::from(Cuboid::new(0.1, 2., 0.1));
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
            generator: CornGenerator::PreGenerated,
            ..default()
        });
    let material = app
        .world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .add(CornMaterial {
            lod_distances: vec![30., 65.],
            frustum_culling: false,
            ..default()
        });
    let entity = app
        .world_mut()
        .spawn((
            field(257, 257, CornLayout::Rectangular),
            CornModel(model.clone()),
            CornPipeline(pipeline.clone()),
            CornMaterialHandle(material.clone()),
        ))
        .id();
    (entity, pipeline, material, model)
}
#[test]
#[ignore = "requires a GPU adapter: cargo test --test gpu -- --ignored --nocapture"]
fn headless_pipeline() {
    let mut app = app();
    app.world_mut()
        .resource_mut::<CornRenderSettings>()
        .performance_logging = true;
    let cameras = cameras(&mut app);
    let _padding_mesh = app
        .world_mut()
        .resource_mut::<Assets<Mesh>>()
        .add(Cuboid::new(10., 10., 10.));
    app.update();
    let (entity, pipeline, material, model) = spawn_field(&mut app);
    wait_ready(&mut app, entity, 2);
    let render_entity = app.world().get::<RenderEntity>(entity).unwrap().id();
    assert!(
        app.sub_app(RenderApp)
            .world()
            .get::<StoredField>(render_entity)
            .unwrap()
            .uses_gpu_generation()
    );
    verify(&app, entity);
    verify_pixels(&app, cameras[0]);
    // Partial chunks and the 65,536-instance hierarchy boundary, both layouts.
    for (columns, rows, layout) in [
        (1, 1, CornLayout::Hexagonal),
        (127, 1, CornLayout::Rectangular),
        (128, 1, CornLayout::Hexagonal),
        (129, 1, CornLayout::Rectangular),
        (255, 1, CornLayout::Hexagonal),
        (256, 1, CornLayout::Rectangular),
        (257, 1, CornLayout::Hexagonal),
        (65537, 1, CornLayout::Rectangular),
        (257, 257, CornLayout::Hexagonal),
    ] {
        *app.world_mut().get_mut::<CornField>(entity).unwrap() = field(columns, rows, layout);
        app.world_mut()
            .resource_mut::<Assets<CornPipelineConfig>>()
            .get_mut(&pipeline)
            .unwrap()
            .layout = layout;
        app.update();
        verify(&app, entity);
    }
    // Invalid edits retain the last accepted field and its working buffers.
    let old = app
        .sub_app(RenderApp)
        .world()
        .get::<StoredField>(render_entity)
        .unwrap()
        .description
        .clone();
    app.world_mut()
        .entity_mut(entity)
        .insert(CornField::Generated(FieldDesc {
            jitter: f32::NAN,
            ..default()
        }));
    app.world_mut()
        .resource_mut::<Assets<CornPipelineConfig>>()
        .get_mut(&pipeline)
        .unwrap()
        .layout = CornLayout::Rectangular;
    app.update();
    assert_eq!(
        app.sub_app(RenderApp)
            .world()
            .get::<ExtractedField>(render_entity)
            .unwrap()
            .field,
        old
    );
    verify(&app, entity);
    app.world_mut()
        .resource_mut::<Assets<CornPipelineConfig>>()
        .get_mut(&pipeline)
        .unwrap()
        .layout = CornLayout::Hexagonal;
    app.world_mut()
        .entity_mut(entity)
        .insert(field(257, 257, CornLayout::Hexagonal));
    for (generation, compact, mode) in [
        (CornBackend::Cpu, CornBackend::Gpu, CornDrawMode::MultiDraw),
        (
            CornBackend::Gpu,
            CornBackend::Cpu,
            CornDrawMode::IndividualIndirect,
        ),
        (CornBackend::Cpu, CornBackend::Cpu, CornDrawMode::Direct),
        (CornBackend::Gpu, CornBackend::Gpu, CornDrawMode::MultiDraw),
        (CornBackend::Gpu, CornBackend::Gpu, CornDrawMode::Direct),
    ] {
        {
            let mut configs = app.world_mut().resource_mut::<Assets<CornPipelineConfig>>();
            let mut config = configs.get_mut(&pipeline).unwrap();
            config.generation_backend = generation;
            config.compact_backend = compact;
            config.draw_mode = mode;
        }
        app.update();
        verify(&app, entity);
        if mode == CornDrawMode::Direct && compact == CornBackend::Gpu {
            let world = app.sub_app(RenderApp).world();
            for view in world.try_query::<&ViewField>().unwrap().iter(world) {
                assert!(view.uses_gpu_compaction());
                assert!(!view.cpu_indirect.is_empty());
                assert_eq!(
                    view.cpu_indirect,
                    bytemuck::cast_slice::<u8, CornIndirect>(&read(&app, &view.indirect))
                );
            }
            verify_pixels(&app, cameras[0]);
        }
    }
    for debug in [true, false] {
        app.world_mut()
            .resource_mut::<Assets<CornMaterial>>()
            .get_mut(&material)
            .unwrap()
            .debug_lod_colors = debug;
        app.update();
        verify(&app, entity);
        verify_pixels(&app, cameras[0]);
    }
    // Shared material buffer updates, transformed bounds, and all-culled views.
    for distance in [0.01, 80., f32::INFINITY] {
        {
            let mut materials = app.world_mut().resource_mut::<Assets<CornMaterial>>();
            let mut m = materials.get_mut(&material).unwrap();
            m.lod_distances.clear();
            m.max_distance = distance;
            m.frustum_culling = true;
        }
        app.world_mut().get_mut::<Transform>(entity).unwrap().scale = Vec3::new(2., 0.5, 1.);
        app.update();
        verify(&app, entity);
    }
    // Asset modifications mark CornModel changed and update field Aabb.
    let old = *app
        .world()
        .get::<bevy::camera::primitives::Aabb>(entity)
        .unwrap();
    app.world_mut()
        .resource_mut::<Assets<CornAsset>>()
        .get_mut(&model)
        .unwrap()
        .radius *= 2.;
    for _ in 0..3 {
        app.update();
    }
    assert!(
        app.world()
            .get::<bevy::camera::primitives::Aabb>(entity)
            .unwrap()
            .half_extents
            .x
            > old.half_extents.x
    );
    app.world_mut()
        .resource_mut::<Assets<CornAsset>>()
        .get_mut(&model)
        .unwrap()
        .lod_info
        .truncate(1);
    for _ in 0..3 {
        app.update();
    }
    verify(&app, entity);
    // Manual instances retain UUID/disabled state and never need generation.
    let manual = generate_instances(
        &field(257, 1, CornLayout::Rectangular),
        CornLayout::Rectangular,
    )
    .unwrap();
    app.world_mut()
        .entity_mut(entity)
        .insert(CornField::Manual(manual));
    {
        let mut configs = app.world_mut().resource_mut::<Assets<CornPipelineConfig>>();
        let mut config = configs.get_mut(&pipeline).unwrap();
        config.generator = CornGenerator::Manual;
        config.layout = CornLayout::None;
    }
    app.update();
    verify(&app, entity);
    assert!(
        !app.sub_app(RenderApp)
            .world()
            .get::<StoredField>(render_entity)
            .unwrap()
            .uses_gpu_generation()
    );
    app.world_mut()
        .resource_mut::<CornRenderSettings>()
        .max_instances_per_field = 1;
    app.update();
    assert!(
        app.sub_app(RenderApp)
            .world()
            .get::<StoredField>(render_entity)
            .is_none()
    );
    app.world_mut()
        .resource_mut::<CornRenderSettings>()
        .max_instances_per_field = 256u32.pow(3);
    app.update();
    verify(&app, entity);
    let snapshot = app
        .sub_app(RenderApp)
        .world()
        .get::<ExtractedField>(render_entity)
        .unwrap()
        .field
        .clone();
    app.update();
    assert!(std::sync::Arc::ptr_eq(
        &snapshot,
        &app.sub_app(RenderApp)
            .world()
            .get::<ExtractedField>(render_entity)
            .unwrap()
            .field
    ));
    app.world_mut()
        .resource_mut::<Assets<CornPipelineConfig>>()
        .get_mut(&pipeline)
        .unwrap()
        .compact_backend = CornBackend::Cpu;
    app.update();
    verify(&app, entity);
    {
        let mut field = app.world_mut().get_mut::<CornField>(entity).unwrap();
        let CornField::Manual(instances) = &mut *field else {
            unreachable!()
        };
        instances[1].enabled = 0;
        instances[2].uuid = 1_000_000;
    }
    app.update();
    verify(&app, entity);
    app.world_mut()
        .resource_mut::<Assets<CornPipelineConfig>>()
        .get_mut(&pipeline)
        .unwrap()
        .compact_backend = CornBackend::Gpu;
    app.update();
    verify(&app, entity);
    app.world_mut()
        .entity_mut(entity)
        .insert(Visibility::Hidden);
    app.update();
    assert!(
        app.sub_app(RenderApp)
            .world()
            .get::<StoredField>(render_entity)
            .is_none()
    );
    app.world_mut()
        .entity_mut(entity)
        .insert(Visibility::Visible);
    wait_ready(&mut app, entity, 2);
    app.world_mut()
        .entity_mut(entity)
        .insert(bevy::camera::visibility::RenderLayers::layer(1));
    app.update();
    let world = app.sub_app(RenderApp).world();
    assert_eq!(
        world.try_query::<&ViewField>().unwrap().iter(world).count(),
        0
    );
    app.world_mut()
        .entity_mut(entity)
        .remove::<bevy::camera::visibility::RenderLayers>();
    app.update();
    verify(&app, entity);
    app.world_mut().despawn(cameras[0]);
    app.update();
    let world = app.sub_app(RenderApp).world();
    assert_eq!(
        world.try_query::<&ViewField>().unwrap().iter(world).count(),
        1
    );
    app.world_mut().despawn(entity);
    app.update();
    let world = app.sub_app(RenderApp).world();
    assert_eq!(
        world.try_query::<&ViewField>().unwrap().iter(world).count(),
        0
    );
    assert!(
        app.world()
            .resource::<bevy::diagnostic::DiagnosticsStore>()
            .iter()
            .any(|d| d.path().as_str().contains("corn"))
    );
}
#[test]
#[ignore = "requires a GPU adapter"]
fn pipeline_resources_are_shared_and_released() {
    let mut app = app();
    cameras(&mut app);
    let (first, pipeline, material, model) = spawn_field(&mut app);
    let duplicate = app
        .world_mut()
        .resource_mut::<Assets<CornPipelineConfig>>()
        .add(CornPipelineConfig {
            layout: CornLayout::Rectangular,
            generator: CornGenerator::PreGenerated,
            ..default()
        });
    let second = app
        .world_mut()
        .spawn((
            field(1, 1, CornLayout::Rectangular),
            CornPipeline(duplicate.clone()),
            CornMaterialHandle(material),
            CornModel(model),
        ))
        .id();
    wait_ready(&mut app, first, 2);
    wait_ready(&mut app, second, 2);
    assert_eq!(
        app.sub_app(RenderApp)
            .world()
            .resource::<CornPipelineResources>()
            .live_resource_counts(),
        (4, 3, 1)
    );
    app.world_mut().despawn(first);
    drop(pipeline);
    for _ in 0..5 {
        app.update();
    }
    assert_eq!(
        app.sub_app(RenderApp)
            .world()
            .resource::<CornPipelineResources>()
            .live_resource_counts(),
        (4, 3, 1)
    );
    app.world_mut().despawn(second);
    drop(duplicate);
    for _ in 0..5 {
        app.update();
    }
    assert_eq!(
        app.sub_app(RenderApp)
            .world()
            .resource::<CornPipelineResources>()
            .live_resource_counts(),
        (0, 0, 0)
    );
}

#[test]
#[ignore = "requires a GPU adapter with 512 MiB storage bindings and about 1.2 GiB of free GPU memory"]
fn maximum_instance_scan_and_compaction() {
    let mut app = app();
    app.update();
    let limits = app
        .sub_app(RenderApp)
        .world()
        .resource::<RenderDevice>()
        .limits();
    if limits.max_storage_buffer_binding_size < 512 * 1024 * 1024
        || limits.max_buffer_size < 512 * 1024 * 1024
    {
        eprintln!(
            "Skipping full instance allocation: adapter supports {}-byte storage bindings; 512 MiB required. The maximum_scan_hierarchy test covers the full prefix hierarchy independently.",
            limits.max_storage_buffer_binding_size
        );
        return;
    }
    // Exercise generation and compaction without rasterizing 16 million stalks.
    app.sub_app_mut(RenderApp).add_systems(
        bevy::core_pipeline::schedule::Core3d,
        (|mut views: Query<&mut ViewField>| {
            for mut v in &mut views {
                v.ready = false;
            }
        })
        .before(bevy::core_pipeline::schedule::Core3dSystems::MainPass),
    );
    let cameras = cameras(&mut app);
    app.world_mut().despawn(cameras[1]);
    let (entity, _pipeline, material, _model) = spawn_field(&mut app);
    app.world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .get_mut(&material)
        .unwrap()
        .lod_distances
        .clear();
    app.world_mut()
        .entity_mut(entity)
        .insert(CornField::Generated(FieldDesc {
            half_extents: Vec2::splat(2047.5),
            spacing: FieldSpacing::Auto(1.),
            ..default()
        }));
    // No large CPU oracle allocation: check stable identity at every hierarchy boundary.
    for _ in 0..20 {
        app.update();
        let render = app.world().get::<RenderEntity>(entity).unwrap().id();
        let world = app.sub_app(RenderApp).world();
        let Some(stored) = world.get::<StoredField>(render) else {
            continue;
        };
        if stored.needs_generation {
            continue;
        }
        assert_eq!(stored.count, 256u32.pow(3));
        let Some(view) = world
            .try_query::<&ViewField>()
            .unwrap()
            .iter(world)
            .find(|v| v.owner == render)
        else {
            continue;
        };
        let bytes = read(&app, &view.indirect);
        let draws: &[CornIndirect] = bytemuck::cast_slice(&bytes);
        assert_eq!(draws[0].instance_count, stored.count);
        assert!(
            draws[1..]
                .iter()
                .all(|d| d.instance_count == 0 && d.first_instance == stored.count)
        );
        for id in [0, 127, 128, 255, 256, 65535, 65536, 256u32.pow(3) - 1] {
            let stalk = read_instance(&app, &view.output, id);
            assert_eq!((stalk.uuid, stalk.enabled), (id, 0));
            assert_eq!(
                stalk.offset,
                Vec3::new((id % 4096) as f32 - 2047.5, 0., (id / 4096) as f32 - 2047.5)
            );
        }
        return;
    }
    panic!(
        "maximum-size field was not prepared; the adapter needs 512 MiB storage buffer bindings"
    );
}
fn read_instance(app: &App, source: &Buffer, index: u32) -> CornData {
    let world = app.sub_app(RenderApp).world();
    let device = world.resource::<RenderDevice>();
    let queue = world.resource::<RenderQueue>();
    let target = buffer(
        device,
        "single instance readback",
        CornData::BYTES,
        BufferUsages::MAP_READ | BufferUsages::COPY_DST,
    );
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(
        source,
        index as u64 * CornData::BYTES,
        &target,
        0,
        CornData::BYTES,
    );
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    target.slice(..).map_async(MapMode::Read, move |result| {
        tx.send(result).unwrap();
    });
    device.poll(PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let result = bytemuck::pod_read_unaligned(&target.slice(..).get_mapped_range());
    target.unmap();
    result
}

#[test]
#[ignore = "requires a GPU adapter"]
fn maximum_scan_hierarchy() {
    let mut app = app();
    app.update();
    let world = app.sub_app(RenderApp).world();
    let device = world.resource::<RenderDevice>();
    let adapter = world.resource::<bevy::render::renderer::RenderAdapter>();
    let queue = world.resource::<RenderQueue>();
    let mut cache = PipelineCache::new(device.clone(), adapter.clone(), true);
    cache.set_shader(
        Handle::<Shader>::default().id(),
        Shader::from_wgsl(include_str!("../src/shaders/scan.wgsl"), "corn/scan.wgsl"),
    );
    let layout = BindGroupLayoutDescriptor::new(
        "scan test",
        &[
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 1,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 2,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    );
    let id = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("maximum scan test".into()),
        shader: Handle::default(),
        entry_point: Some("scan".into()),
        layout: vec![layout.clone()],
        ..default()
    });
    cache.process_queue();
    let pipeline = cache.get_compute_pipeline(id).unwrap();
    // 65,536 chunks of 256 instances, split between two LODs and an empty LOD.
    let n = 65536usize;
    let input: Vec<u32> = (0..3 * n)
        .map(|i| match i / n {
            0 => (i % n % 257) as u32,
            1 => 256 - (i % n % 257) as u32,
            _ => 0,
        })
        .collect();
    let values = device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("chunk counts"),
        contents: bytemuck::cast_slice(&input),
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
    });
    let parents = buffer(
        device,
        "parent counts",
        3 * 256 * 4,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC,
    );
    let totals = buffer(
        device,
        "LOD totals",
        3 * 4,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC,
    );
    let configs = [[65536u32, 256, 3, 0], [256u32, 1, 3, 0]].map(|v| {
        device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("scan dimensions"),
            contents: bytemuck::cast_slice(&v),
            usage: BufferUsages::UNIFORM,
        })
    });
    let make_bind = |config: &Buffer, values: &Buffer, totals: &Buffer| {
        device.create_bind_group(
            "scan test",
            &cache.get_bind_group_layout(&layout),
            &[
                BindGroupEntry {
                    binding: 0,
                    resource: config.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: values.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: totals.as_entire_binding(),
                },
            ],
        )
    };
    let bindings = [
        make_bind(&configs[0], &values, &parents),
        make_bind(&configs[1], &parents, &totals),
    ];
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bindings[0], &[]);
        pass.dispatch_workgroups(256, 3, 1);
        pass.set_bind_group(0, &bindings[1], &[]);
        pass.dispatch_workgroups(1, 3, 1);
    }
    queue.submit([encoder.finish()]);
    let bytes = read(&app, &values);
    let prefixes: &[u32] = bytemuck::cast_slice(&bytes);
    let bytes = read(&app, &parents);
    let parent_prefixes: &[u32] = bytemuck::cast_slice(&bytes);
    let bytes = read(&app, &totals);
    let totals: &[u32] = bytemuck::cast_slice(&bytes);
    assert_eq!(totals.iter().sum::<u32>(), 256u32.pow(3));
    for lod in 0..3 {
        let mut expected = 0;
        for i in 0..n {
            assert_eq!(
                prefixes[lod * n + i] + parent_prefixes[lod * 256 + i / 256],
                expected
            );
            expected += input[lod * n + i];
        }
        assert_eq!(totals[lod], expected);
    }
}

fn generate_instances(
    field: &CornField,
    layout: CornLayout,
) -> Result<Vec<CornData>, corn_game_rendering::CornFieldError> {
    bevy::tasks::block_on(generate_instances_async(field, layout))
}
#[allow(clippy::too_many_arguments)]
fn compact_instances(
    instances: &[CornData],
    world: Mat4,
    camera: Vec3,
    planes: &[Vec4; 6],
    radius: f32,
    material: &CornMaterial,
    lods: &[CornLOD],
) -> (Vec<CornData>, Vec<CornIndirect>) {
    bevy::tasks::block_on(compact_instances_async(
        instances, world, camera, planes, radius, material, lods,
    ))
}

#[test]
#[ignore = "requires a GPU adapter"]
fn async_cpu_work_keeps_completed_results_and_rejects_obsolete_jobs() {
    for backend in [CornBackend::CpuAsync, CornBackend::CpuTaskPool] {
        let mut app = app();
        let cameras = cameras(&mut app);
        let (entity, pipeline, _, _) = spawn_field(&mut app);
        {
            let mut configs = app.world_mut().resource_mut::<Assets<CornPipelineConfig>>();
            let mut config = configs.get_mut(&pipeline).unwrap();
            config.generation_backend = backend;
            config.compact_backend = backend;
            config.draw_mode = CornDrawMode::Direct;
        }
        wait_ready(&mut app, entity, 2);
        verify(&app, entity);
        verify_pixels(&app, cameras[0]);
        let render = app.world().get::<RenderEntity>(entity).unwrap().id();
        let completed = cpu_completion_count(&app);
        // Continuous camera changes must not starve a compaction job or hide the last result.
        for _ in 0..110 {
            app.world_mut()
                .get_mut::<Transform>(cameras[0])
                .unwrap()
                .translation
                .x += 0.01;
            app.update();
            let world = app.sub_app(RenderApp).world();
            assert!(
                world
                    .try_query::<&ViewField>()
                    .unwrap()
                    .iter(world)
                    .all(|v| v.ready)
            );
        }
        assert!(cpu_completion_count(&app) > completed);
        let old = app
            .sub_app(RenderApp)
            .world()
            .get::<StoredField>(render)
            .unwrap()
            .description
            .clone();
        let CornField::Generated(mut desc) = *old else {
            unreachable!()
        };
        desc.seed = 123;
        desc.center.x += 20.;
        app.world_mut()
            .entity_mut(entity)
            .insert(CornField::Generated(desc));
        app.update();
        if backend == CornBackend::CpuAsync {
            let world = app.sub_app(RenderApp).world();
            let stored = world.get::<StoredField>(render).unwrap();
            assert!(stored.generation_pending());
            assert!(std::sync::Arc::ptr_eq(&old, &stored.description));
            assert!(
                world
                    .try_query::<&ViewField>()
                    .unwrap()
                    .iter(world)
                    .all(|v| v.ready)
            );
        }
        // Supersede generation before the cooperative job completes.
        desc.seed = 456;
        app.world_mut()
            .entity_mut(entity)
            .insert(CornField::Generated(desc));
        wait_for_current_cpu_result(&mut app, entity);
        verify(&app, entity);
        assert_eq!(
            *app.sub_app(RenderApp)
                .world()
                .get::<StoredField>(render)
                .unwrap()
                .description,
            CornField::Generated(desc)
        );
        // Despawn with outstanding CPU jobs; no detached jobs publish into later entities.
        app.update();
        app.world_mut().despawn(entity);
        app.update();
        let world = app.sub_app(RenderApp).world();
        assert_eq!(
            world.try_query::<&ViewField>().unwrap().iter(world).count(),
            0
        );
    }
}
fn cpu_completion_count(app: &App) -> u64 {
    let world = app.sub_app(RenderApp).world();
    world
        .try_query::<&ViewField>()
        .unwrap()
        .iter(world)
        .map(ViewField::completed_cpu_compactions)
        .sum()
}
fn wait_for_current_cpu_result(app: &mut App, entity: Entity) {
    let render = app.world().get::<RenderEntity>(entity).unwrap().id();
    for _ in 0..500 {
        app.update();
        let world = app.sub_app(RenderApp).world();
        let stored = world.get::<StoredField>(render).unwrap();
        if stored.generation_pending() {
            continue;
        }
        let mut views = world.try_query::<&ViewField>().unwrap();
        if views.iter(world).filter(|v| v.owner == render).count() == 2
            && views.iter(world).filter(|v| v.owner == render).all(|v| {
                v.ready && v.completed_cpu_source_revision() == Some(stored.source_revision())
            })
        {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    panic!("async CPU work did not publish the latest source snapshot");
}

#[test]
#[ignore = "requires a GPU adapter"]
fn async_cpu_and_gpu_stages_can_be_mixed() {
    let mut app = app();
    cameras(&mut app);
    let (entity, pipeline, _, _) = spawn_field(&mut app);
    for (seed, (generation, compact, mode)) in [
        (
            CornBackend::CpuAsync,
            CornBackend::Gpu,
            CornDrawMode::MultiDraw,
        ),
        (
            CornBackend::CpuTaskPool,
            CornBackend::Gpu,
            CornDrawMode::Direct,
        ),
        (
            CornBackend::Gpu,
            CornBackend::CpuAsync,
            CornDrawMode::IndividualIndirect,
        ),
        (
            CornBackend::Gpu,
            CornBackend::CpuTaskPool,
            CornDrawMode::Direct,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        {
            let mut configs = app.world_mut().resource_mut::<Assets<CornPipelineConfig>>();
            let mut config = configs.get_mut(&pipeline).unwrap();
            config.generation_backend = generation;
            config.compact_backend = compact;
            config.draw_mode = mode;
        }
        let CornField::Generated(mut desc) = field(8193, 1, CornLayout::Rectangular) else {
            unreachable!()
        };
        desc.seed = seed as u32;
        app.world_mut()
            .entity_mut(entity)
            .insert(CornField::Generated(desc));
        if compact == CornBackend::Gpu {
            let mut done = false;
            for _ in 0..500 {
                app.update();
                let render = app.world().get::<RenderEntity>(entity).unwrap().id();
                let world = app.sub_app(RenderApp).world();
                let Some(stored) = world.get::<StoredField>(render) else {
                    continue;
                };
                if !stored.generation_pending()
                    && stored.description.as_ref() == &CornField::Generated(desc)
                    && world.try_query::<&ViewField>().unwrap().iter(world).count() == 2
                    && world
                        .try_query::<&ViewField>()
                        .unwrap()
                        .iter(world)
                        .all(|view| view.ready)
                {
                    done = true;
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert!(done, "CPU generation did not feed GPU compaction");
        } else {
            wait_for_current_cpu_result(&mut app, entity);
        }
        verify(&app, entity);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn changing_manual_instances_do_not_starve_async_compaction() {
    let mut app = app();
    cameras(&mut app);
    let (entity, pipeline, _, _) = spawn_field(&mut app);
    let manual = generate_instances(
        &field(8193, 1, CornLayout::Rectangular),
        CornLayout::Rectangular,
    )
    .unwrap();
    app.world_mut()
        .entity_mut(entity)
        .insert(CornField::Manual(manual));
    {
        let mut configs = app.world_mut().resource_mut::<Assets<CornPipelineConfig>>();
        let mut config = configs.get_mut(&pipeline).unwrap();
        config.generator = CornGenerator::Manual;
        config.layout = CornLayout::None;
        config.compact_backend = CornBackend::CpuAsync;
        config.draw_mode = CornDrawMode::Direct;
    }
    wait_ready(&mut app, entity, 2);
    let initial = cpu_completion_count(&app);
    for _ in 0..40 {
        {
            let mut field = app.world_mut().get_mut::<CornField>(entity).unwrap();
            let CornField::Manual(instances) = &mut *field else {
                unreachable!()
            };
            instances[0].offset.x += 0.01;
        }
        app.update();
        let world = app.sub_app(RenderApp).world();
        assert!(
            world
                .try_query::<&ViewField>()
                .unwrap()
                .iter(world)
                .all(|v| v.ready)
        );
    }
    assert!(cpu_completion_count(&app) > initial);
    wait_for_current_cpu_result(&mut app, entity);
    verify(&app, entity);
}
