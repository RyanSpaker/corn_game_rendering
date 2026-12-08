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
    compaction::{CpuCompaction, GpuCompaction},
    extract::{ExtractedCornField, InvalidCornField, InvalidCornGeneration},
    mesh_binding::CornMeshEntityBinding,
    prelude::*,
    resource_allocator::CornResourceAllocator,
    uniforms::{CornData, CornIndirect},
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
    static LOGGING: std::sync::Once = std::sync::Once::new();
    LOGGING.call_once(|| bevy::log::LogPlugin::default().build(&mut app));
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
        app.add_plugins(CornAssetPlugin::with_default_model("corn_uv.glb"));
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
    let cameras: Vec<_> = [Vec3::new(0., 5., 20.), Vec3::new(40., 5., 20.)]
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
        .collect();
    app.world_mut()
        .entity_mut(cameras[0])
        .insert(CornMainCamera);
    cameras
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

fn spawn_field(app: &mut App) -> (Entity, Handle<CornMaterial>, Handle<CornAsset>) {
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
                shape: FieldShape::Rectangular(Vec2::splat(8.)),
                spacing: FieldSpacing::Rect(Vec2::splat(1.0)),
                seed: 71,
                jitter: 0.4,
                ..default()
            }),
            CornModel(model.clone()),
            CornPipelineConfig::default(),
            CornMaterialHandle(material.clone()),
        ))
        .id();
    (entity, material, model)
}

fn render_entity(app: &App, entity: Entity) -> Entity {
    app.world().get::<RenderEntity>(entity).unwrap().id()
}

fn ready(world: &World, entity: Entity) -> bool {
    world
        .get::<GpuCompaction>(entity)
        .is_some_and(GpuCompaction::is_ready)
        || world
            .get::<CpuCompaction>(entity)
            .is_some_and(CpuCompaction::is_ready)
}

fn buffers(
    world: &World,
    entity: Entity,
) -> (
    corn_game_rendering::resource_allocator::CornResourceId,
    corn_game_rendering::resource_allocator::CornResourceId,
) {
    if let Some(state) = world.get::<GpuCompaction>(entity) {
        (*state.compacted_buffer, *state.indirect_buffer)
    } else {
        let state = world
            .get::<CpuCompaction>(entity)
            .expect("compaction prepared");
        (*state.compacted_buffer, *state.indirect_buffer)
    }
}

fn wait_ready(app: &mut App, field: Entity) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    for frame in 0.. {
        app.update();
        let world = app.sub_app(RenderApp).world();
        let entity = render_entity(app, field);
        // Compute can finish before the asynchronously compiled draw pipeline.
        // Subsequent edit assertions must start from an actually rendered frame.
        let mut pipelines = world
            .resource::<corn_game_rendering::render::ViewCornPipelineCache>()
            .values()
            .filter_map(|view| view.get(&bevy::extract::MainEntity::from(field)))
            .peekable();
        let pipelines_ready = pipelines.peek().is_some()
            && pipelines.all(|id| {
                world
                    .resource::<PipelineCache>()
                    .get_render_pipeline(*id)
                    .is_some()
            });
        if frame >= 8
            && pipelines_ready
            && ready(world, entity)
            && world
                .get::<CornMeshEntityBinding>(entity)
                .is_some_and(|binding| {
                    binding
                        .get_binding(world.resource::<CornResourceAllocator>())
                        .is_some()
                })
        {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "corn renderer failed to become ready: generation {:?}, draw {:?}",
            world.get::<InvalidCornGeneration>(entity),
            world.get::<InvalidCornField>(entity)
        );
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

fn verify(app: &App, main: Entity) {
    let entity = render_entity(app, main);
    let world = app.sub_app(RenderApp).world();
    let field = world.get::<ExtractedCornField>(entity).unwrap();
    let allocator = world.resource::<CornResourceAllocator>();
    let model = world
        .resource::<RenderAssets<PreparedCornAsset>>()
        .get(field.model)
        .unwrap();
    let material = app
        .world()
        .resource::<Assets<CornMaterial>>()
        .get(&app.world().get::<CornMaterialHandle>(main).unwrap().0)
        .unwrap();
    let input = app.world().get::<CornField>(main).unwrap();
    let mut source = match input {
        CornField::Generated(desc) if field.generation.unwrap().gpu => {
            support::shader_instances_loaded(
                desc.as_loaded_view(app.world().resource::<Assets<Image>>())
                    .unwrap(),
            )
        }
        CornField::Generated(desc) => bevy::tasks::block_on(
            corn_game_rendering::algorithms::generate::generate_instances(
                desc.as_loaded_view(app.world().resource::<Assets<Image>>())
                    .unwrap(),
            ),
        ),
        _ => bevy::tasks::block_on(support::generate_field(input)).unwrap(),
    };
    assert_eq!(allocator.instance_count(entity), Some(source.len() as u64));
    if let Some(id) = allocator
        .get_instances(entity)
        .and_then(|data| data.buffer_id())
    {
        let bytes = read(app, allocator.get_buffer(&id).unwrap());
        let actual: &[CornData] =
            bytemuck::cast_slice(&bytes[..source.len() * CornData::BYTES as usize]);
        if field.generation.is_some_and(|generation| generation.gpu)
            && let CornField::Generated(desc) = input
            && let Some(view) = desc.as_loaded_view(app.world().resource::<Assets<Image>>())
            && view.carve_image.is_some()
        {
            for (expected, actual) in source.iter_mut().zip(actual) {
                if expected.enabled != actual.enabled {
                    // GPU texture filtering may quantize interpolation weights.
                    // Only threshold-adjacent samples may differ; use the read
                    // source for the independent CPU compaction reference.
                    let sample = support::shader_mask_sample(view, expected.uuid);
                    assert!(
                        (sample - 0.5).abs() <= 1.0 / 255.0,
                        "mask sample {sample} disagrees away from the cutoff at {}",
                        expected.uuid
                    );
                    expected.enabled = actual.enabled;
                }
            }
        }
        assert_instances(actual, &source);
    } else if let Some(actual) = allocator
        .get_instances(entity)
        .and_then(|data| data.cpu_data())
    {
        assert_instances(actual, &source);
    }
    let view = world
        .iter_entities()
        .filter(|entity| entity.contains::<ExtractedView>())
        .filter_map(|entity| {
            entity
                .get::<bevy::render::camera::ExtractedCamera>()
                .map(|camera| (entity, camera.order))
        })
        .min_by_key(|(entity, order)| {
            (
                !entity.contains::<CornMainCamera>(),
                *order,
                entity.id().to_bits(),
            )
        })
        .unwrap()
        .0;
    let view = view.get::<ExtractedView>().unwrap();
    let clip = view
        .clip_from_world
        .unwrap_or_else(|| view.clip_from_view * view.world_from_view.to_matrix().inverse());
    let (expected, mut draws) = bevy::tasks::block_on(compact_instances(
        &source,
        Mat4::from(field.mesh_transforms.world_from_local),
        view.world_from_view.translation(),
        &frustum_planes(clip),
        field.radius,
        material,
        &model.lod_info,
    ));
    let meshes = world.resource::<MeshAllocator>();
    for draw in &mut draws {
        draw.first_index += meshes.mesh_index_slice(&model.mesh).unwrap().range.start;
        draw.base_vertex = meshes.mesh_vertex_slice(&model.mesh).unwrap().range.start as i32;
    }
    let (output, indirect) = buffers(world, entity);
    let bytes = read(app, allocator.get_buffer(&indirect).unwrap());
    assert_eq!(
        bytemuck::cast_slice::<u8, CornIndirect>(&bytes[..draws.len() * size_of::<CornIndirect>()]),
        draws
    );
    let bytes = read(app, allocator.get_buffer(&output).unwrap());
    assert_instances(
        bytemuck::cast_slice(&bytes[..expected.len() * CornData::BYTES as usize]),
        &expected,
    );
}

fn assert_instances(actual: &[CornData], expected: &[CornData]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(
            (actual.uuid, actual.enabled),
            (expected.uuid, expected.enabled)
        );
        assert!((actual.offset - expected.offset).length() < 1e-3);
        assert!((actual.rotation - expected.rotation).length() < 1e-4);
        assert!((actual.scale - expected.scale).abs() < 1e-5);
    }
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn headless_pipeline_and_backend_changes() {
    let mut app = app();
    let cameras = cameras(&mut app);
    let (entity, material, model) = spawn_field(&mut app);
    wait_ready(&mut app, entity);
    let render = app.world().get::<RenderEntity>(entity).unwrap().id();
    assert!(
        app.sub_app(RenderApp)
            .world()
            .get::<GpuCompaction>(render)
            .is_some()
    );
    verify(&app, entity);
    verify_pixels(&app, cameras[0]);
    for (generation, draw) in [
        (
            GenerationBackend::Gpu,
            CornDrawMode::Gpu { multi_draw: false },
        ),
        (
            GenerationBackend::CpuBlocking,
            CornDrawMode::Cpu { block: true },
        ),
        (GenerationBackend::CpuAsync, CornDrawMode::Auto),
        (GenerationBackend::Gpu, CornDrawMode::Cpu { block: false }),
        (
            GenerationBackend::CpuAsync,
            CornDrawMode::Cpu { block: false },
        ),
    ] {
        {
            let mut config = app
                .world_mut()
                .get_mut::<CornPipelineConfig>(entity)
                .unwrap();
            config.generation_backend = generation;
            config.draw_mode = draw;
        }
        wait_ready(&mut app, entity);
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
    wait_ready(&mut app, entity);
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
    wait_ready(&mut app, entity);
    verify(&app, entity);
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn hex_procedural_and_scan_boundaries() {
    let mut app = app();
    cameras(&mut app);
    let (entity, _, _) = spawn_field(&mut app);
    for generator in [
        CornGenerator::PreGenerated,
        CornGenerator::ProceduralPrepass,
    ] {
        {
            let mut config = app
                .world_mut()
                .get_mut::<CornPipelineConfig>(entity)
                .unwrap();
            config.generator = generator;
        }
        app.world_mut()
            .entity_mut(entity)
            .insert(CornField::Generated(FieldDesc {
                shape: FieldShape::Rectangular(Vec2::splat(130.)),
                spacing: FieldSpacing::Hex(1.),
                ..default()
            }));
        wait_ready(&mut app, entity);
        verify(&app, entity);
    }
    // 65,537 instances cross the first scan's 256-chunk boundary.
    {
        let mut config = app
            .world_mut()
            .get_mut::<CornPipelineConfig>(entity)
            .unwrap();
        config.generator = CornGenerator::PreGenerated;
    }
    app.world_mut()
        .entity_mut(entity)
        .insert(CornField::Generated(FieldDesc {
            // Zero extent now selects FieldBase::Empty. A positive extent below
            // the row spacing preserves this fixture's single row.
            shape: FieldShape::Rectangular(Vec2::new(32768., 0.1)),
            spacing: FieldSpacing::Hex(1.),
            ..default()
        }));
    assert_eq!(
        app.world()
            .get::<CornField>(entity)
            .unwrap()
            .instance_count()
            .unwrap(),
        65_537
    );
    wait_ready(&mut app, entity);
    verify(&app, entity);
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn frustum_culling_selects_known_instances_after_camera_moves() {
    let mut app = app();
    let cameras = cameras(&mut app);
    app.world_mut().despawn(cameras[1]);
    let camera = cameras[0];
    let (field, material, _) = spawn_field(&mut app);
    app.world_mut()
        .get_mut::<CornPipelineConfig>(field)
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
        wait_ready(&mut app, field);
        verify(&app, field);
        let render = app.world().get::<RenderEntity>(field).unwrap().id();
        let world = app.sub_app(RenderApp).world();
        let (output, indirect) = buffers(world, render);
        let allocator = world.resource::<CornResourceAllocator>();
        let bytes = read(&app, allocator.get_buffer(&indirect).unwrap());
        let draws: &[CornIndirect] = bytemuck::cast_slice(&bytes);
        let count: usize = draws.iter().map(|draw| draw.instance_count as usize).sum();
        let bytes = read(&app, allocator.get_buffer(&output).unwrap());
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
#[ignore = "requires a Vulkan adapter"]
fn indirect_draws_render_large_late_lods() {
    let mut app = app();
    let cameras = cameras(&mut app);
    app.world_mut().despawn(cameras[1]);
    let camera = cameras[0];
    let (field, material, _) = spawn_field(&mut app);
    app.world_mut()
        .get_mut::<CornPipelineConfig>(field)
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
                    // Keep the entire indirect instance count while avoiding
                    // hundreds of thousands of overlapping rasterized cubes.
                    scale: if uuid == count - 1 { 1. } else { 0. },
                    rotation: Vec2::Y,
                    enabled: 1,
                    uuid,
                    ..default()
                })
                .collect(),
        ));
        wait_ready(&mut app, field);
        verify(&app, field);
        verify_pixels(&app, camera);
    }
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn corn_casts_shadows_with_main_camera_compaction() {
    use bevy::{
        light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap, PointLightShadowMap},
        pbr::{LightEntity, Shadow},
        render::render_phase::ViewBinnedRenderPhases,
    };

    let mut app = app();
    let cameras = cameras(&mut app);
    app.world_mut().despawn(cameras[1]);
    let camera = cameras[0];
    app.world_mut()
        .resource_mut::<DirectionalLightShadowMap>()
        .size = 256;
    app.world_mut().resource_mut::<PointLightShadowMap>().size = 256;
    app.world_mut()
        .resource_mut::<GlobalAmbientLight>()
        .brightness = 0.;
    let (field, material, _) = spawn_field(&mut app);
    app.world_mut().entity_mut(field).insert(CornField::Manual(
        [-2., 0., 2.]
            .into_iter()
            .enumerate()
            .map(|(uuid, x)| CornData {
                offset: Vec3::new(x, 0., 0.),
                scale: 1.,
                rotation: Vec2::Y,
                enabled: 1,
                uuid: uuid as u32,
            })
            .collect(),
    ));
    let floor_mesh = app
        .world_mut()
        .resource_mut::<Assets<Mesh>>()
        .add(Plane3d::default().mesh().size(30., 30.));
    let floor_material = app
        .world_mut()
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::WHITE,
            perceptual_roughness: 1.,
            ..default()
        });
    let floor = app
        .world_mut()
        .spawn((
            Mesh3d(floor_mesh),
            MeshMaterial3d(floor_material),
            bevy::render::batching::NoAutomaticBatching,
            Transform::from_xyz(0., -1.05, 0.),
        ))
        .id();

    for light_kind in 0..3 {
        let transform = Transform::from_xyz(5., 8., 5.).looking_at(Vec3::ZERO, Vec3::Y);
        let light = match light_kind {
            0 => app
                .world_mut()
                .spawn((
                    DirectionalLight {
                        illuminance: 20_000.,
                        shadow_maps_enabled: true,
                        ..default()
                    },
                    CascadeShadowConfigBuilder {
                        num_cascades: 1,
                        maximum_distance: 50.,
                        ..default()
                    }
                    .build(),
                    transform,
                ))
                .id(),
            1 => app
                .world_mut()
                .spawn((
                    SpotLight {
                        intensity: 2_000_000.,
                        range: 50.,
                        shadow_maps_enabled: true,
                        ..default()
                    },
                    transform,
                ))
                .id(),
            _ => app
                .world_mut()
                .spawn((
                    PointLight {
                        intensity: 2_000_000.,
                        range: 50.,
                        shadow_maps_enabled: true,
                        ..default()
                    },
                    transform,
                ))
                .id(),
        };
        // Exercise both compaction/draw backends against the same shadow command.
        app.world_mut()
            .get_mut::<CornPipelineConfig>(field)
            .unwrap()
            .draw_mode = if light_kind == 1 {
            CornDrawMode::Cpu { block: true }
        } else {
            CornDrawMode::Gpu { multi_draw: false }
        };
        wait_ready(&mut app, field);
        let unshadowed = read_pixels(&app, camera);
        app.world_mut()
            .resource_mut::<Assets<CornMaterial>>()
            .get_mut(&material)
            .unwrap()
            .cast_shadows = true;
        wait_ready(&mut app, field);
        let shadowed = read_pixels(&app, camera);
        assert!(
            shadowed
                .iter()
                .zip(&unshadowed)
                .filter(|(a, b)| **a < b.saturating_sub(5))
                .count()
                > 5,
            "light kind {light_kind} must cast visible corn shadows onto the floor"
        );

        let world = app.sub_app(RenderApp).world();
        let field_main = bevy::render::sync_world::MainEntity::from(field);
        let floor_main = bevy::render::sync_world::MainEntity::from(floor);
        let phases = world.resource::<ViewBinnedRenderPhases<Shadow>>();
        let views: Vec<_> = world
            .iter_entities()
            .filter(|entity| entity.contains::<LightEntity>())
            .filter_map(|entity| entity.get::<ExtractedView>())
            .collect();
        assert_eq!(views.len(), if light_kind == 2 { 6 } else { 1 });
        for view in &views {
            let phase = &phases[&view.retained_view_entity];
            assert_eq!(
                phase
                    .non_mesh_items
                    .values()
                    .filter(|bin| bin.entities.contains_key(&field_main))
                    .count(),
                1
            );
        }
        assert!(phases.values().any(|phase| {
            phase
                .unbatchable_meshes
                .values()
                .any(|bin| bin.entities.contains_key(&floor_main))
        }));

        let is_queued = |app: &App| {
            app.sub_app(RenderApp)
                .world()
                .resource::<ViewBinnedRenderPhases<Shadow>>()
                .values()
                .any(|phase| {
                    phase.non_mesh_items.values()
                        .any(|bin| bin.entities.contains_key(&field_main))
                })
        };
        if light_kind == 0 {
            app.world_mut().entity_mut(field).insert(Visibility::Hidden);
            for _ in 0..3 {
                app.update();
            }
            assert!(!is_queued(&app), "hidden fields must stop casting shadows");
            app.world_mut().entity_mut(field).insert((
                Visibility::Visible,
                bevy::camera::visibility::RenderLayers::layer(1),
            ));
            for _ in 0..3 {
                app.update();
            }
            assert!(!is_queued(&app), "light render layers must filter corn shadows");
            app.world_mut().entity_mut(field)
                .remove::<bevy::camera::visibility::RenderLayers>();
            for _ in 0..3 {
                app.update();
            }
            assert!(is_queued(&app), "restored fields must cast shadows again");
        }

        app.world_mut()
            .resource_mut::<Assets<CornMaterial>>()
            .get_mut(&material)
            .unwrap()
            .cast_shadows = false;
        wait_ready(&mut app, field);
        let world = app.sub_app(RenderApp).world();
        assert!(
            world
                .resource::<ViewBinnedRenderPhases<Shadow>>()
                .values()
                .all(|phase| phase
                    .non_mesh_items
                    .values()
                    .all(|bin| !bin.entities.contains_key(&field_main)))
        );
        assert_eq!(
            read_pixels(&app, camera),
            unshadowed,
            "disabling shadows must remove retained draws"
        );
        app.world_mut().despawn(light);
    }
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn pbr_lighting_and_draw_variants() {
    let mut app = app();
    let cameras = cameras(&mut app);
    app.world_mut().despawn(cameras[1]);
    let camera = cameras[0];
    let (field, material, model) = spawn_field(&mut app);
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
    wait_ready(&mut app, field);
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
        wait_ready(&mut app, field);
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
    wait_ready(&mut app, field);
    verify_pixels(&app, camera);
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn material_textures_arriving_late_are_retried_and_rebound() {
    use corn_game_rendering::material::PreparedCornMaterial;
    let mut app = app();
    let camera = cameras(&mut app)[0];
    let (field, material, _) = spawn_field(&mut app);
    wait_ready(&mut app, field);
    let texture = app
        .world_mut()
        .resource_mut::<Assets<Image>>()
        .reserve_handle();
    app.world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .get_mut(&material)
        .unwrap()
        .texture = Some(texture.clone());
    for _ in 0..4 {
        app.update();
    }
    let binding = *app
        .sub_app(RenderApp)
        .world()
        .resource::<RenderAssets<PreparedCornMaterial>>()
        .get(material.id())
        .unwrap()
        .bindgroup;
    assert!(
        app.sub_app(RenderApp)
            .world()
            .resource::<CornResourceAllocator>()
            .get_bindgroup(binding)
            .is_none()
    );
    let mut white = Image::new_target_texture(2, 2, TextureFormat::Rgba8UnormSrgb, None);
    white.data.as_mut().unwrap().fill(255);
    app.world_mut()
        .resource_mut::<Assets<Image>>()
        .insert(texture.id(), white.clone())
        .unwrap();
    app.update();
    verify_pixels(&app, camera);
    let first = app
        .sub_app(RenderApp)
        .world()
        .resource::<CornResourceAllocator>()
        .get_bindgroup(binding)
        .unwrap()
        .id();
    app.update();
    assert_eq!(
        app.sub_app(RenderApp)
            .world()
            .resource::<CornResourceAllocator>()
            .get_bindgroup(binding)
            .unwrap()
            .id(),
        first
    );
    white.resize(Extent3d {
        width: 4,
        height: 4,
        depth_or_array_layers: 1,
    });
    white.data.as_mut().unwrap().fill(255);
    app.world_mut()
        .resource_mut::<Assets<Image>>()
        .insert(texture.id(), white)
        .unwrap();
    app.update();
    verify_pixels(&app, camera);
    assert_ne!(
        app.sub_app(RenderApp)
            .world()
            .resource::<CornResourceAllocator>()
            .get_bindgroup(binding)
            .unwrap()
            .id(),
        first
    );
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn gpu_image_carving_renders_and_updates_in_the_same_frame() {
    let mut app = app();
    let camera = cameras(&mut app)[0];
    let (field, _, _) = spawn_field(&mut app);
    let mut mask = Image::new_target_texture(2, 2, TextureFormat::Rgba8Unorm, None);
    mask.data = Some(vec![
        0, 0, 0, 255, 230, 230, 230, 255, 0, 0, 0, 255, 230, 230, 230, 255,
    ]);
    let image = app.world_mut().resource_mut::<Assets<Image>>().add(mask);
    let CornField::Generated(desc) = &mut *app.world_mut().get_mut::<CornField>(field).unwrap()
    else {
        unreachable!()
    };
    desc.path_carver = FieldCarver::Image {
        image: image.clone(),
    };
    wait_ready(&mut app, field);
    for spacing in [
        FieldSpacing::Rect(Vec2::ONE),
        FieldSpacing::Hex(1.),
        FieldSpacing::Hex(f32::INFINITY),
    ] {
        let CornField::Generated(desc) = &mut *app.world_mut().get_mut::<CornField>(field).unwrap()
        else {
            unreachable!()
        };
        desc.spacing = spacing;
        // Warm each compute variant, then assert each edit without a wait.
        wait_ready(&mut app, field);
        for frame in 0..4 {
            let CornField::Generated(desc) =
                &mut *app.world_mut().get_mut::<CornField>(field).unwrap()
            else {
                unreachable!()
            };
            desc.seed += 1;
            desc.center.x = frame as f32 * 0.1;
            app.update();
            let world = app.sub_app(RenderApp).world();
            assert!(
                world
                    .get::<ExtractedCornField>(render_entity(&app, field))
                    .unwrap()
                    .generation
                    .unwrap()
                    .gpu
            );
            assert!(ready(world, render_entity(&app, field)));
            verify(&app, field);
            if spacing != FieldSpacing::Hex(f32::INFINITY) {
                verify_pixels(&app, camera);
            }
        }
    }
    // Replacing the mask must regenerate against its new GPU texture this frame.
    app.world_mut()
        .resource_mut::<Assets<Image>>()
        .get_mut(&image)
        .unwrap()
        .data
        .as_mut()
        .unwrap()
        .fill(255);
    app.update();
    verify(&app, field);
    verify_pixels(&app, camera);
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn gpu_edits_render_in_the_same_frame() {
    // Warm pipelines once, then exercise edits with normal async compilation.
    let mut app = configured_app(false, false);
    let camera = cameras(&mut app)[0];
    let (field, material, model) = spawn_field(&mut app);
    wait_ready(&mut app, field);
    for frame in 0..6 {
        let CornField::Generated(desc) = &mut *app.world_mut().get_mut::<CornField>(field).unwrap()
        else {
            unreachable!();
        };
        desc.seed += 1;
        desc.shape = FieldShape::Rectangular(Vec2::splat(6. + frame as f32));
        app.update();
        assert!(
            ready(app.sub_app(RenderApp).world(), render_entity(&app, field)),
            "field edit {frame} must be ready immediately"
        );
        verify(&app, field);
        verify_pixels(&app, camera);
    }
    for frame in 0..6 {
        {
            let mut materials = app.world_mut().resource_mut::<Assets<CornMaterial>>();
            let mut material = materials.get_mut(&material).unwrap();
            material.frustum_culling = frame % 2 == 0;
            material.lod_distances = if frame % 2 == 0 {
                vec![7. + frame as f32, 18.]
            } else {
                vec![9.]
            };
            material.roughness = 0.5 + frame as f32 * 0.05;
        }
        app.update();
        assert!(
            ready(app.sub_app(RenderApp).world(), render_entity(&app, field)),
            "material edit {frame} must be ready immediately"
        );
        verify(&app, field);
        verify_pixels(&app, camera);
    }
    let replacement = app
        .world()
        .resource::<Assets<CornMaterial>>()
        .get(&material)
        .unwrap()
        .clone();
    let replacement = app
        .world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .add(replacement);
    app.world_mut()
        .entity_mut(field)
        .insert(CornMaterialHandle(replacement));
    app.world_mut()
        .resource_mut::<Assets<CornAsset>>()
        .get_mut(&model)
        .unwrap()
        .lod_info
        .swap(0, 2);
    app.update();
    assert!(ready(
        app.sub_app(RenderApp).world(),
        render_entity(&app, field)
    ));
    verify(&app, field);
    verify_pixels(&app, camera);
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn async_carving_keeps_the_previous_gpu_source_visible() {
    use corn_game_rendering::{generation::CpuGeneration, resource_allocator::CornInstanceData};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    let mut app = app();
    let camera = cameras(&mut app)[0];
    let (field, _, _) = spawn_field(&mut app);
    app.world_mut()
        .get_mut::<CornPipelineConfig>(field)
        .unwrap()
        .generation_backend = GenerationBackend::CpuAsync;
    wait_ready(&mut app, field);
    let render = render_entity(&app, field);
    let source = app
        .sub_app(RenderApp)
        .world()
        .resource::<CornResourceAllocator>()
        .get_instances(render)
        .unwrap()
        .buffer_id()
        .unwrap();
    let output = buffers(app.sub_app(RenderApp).world(), render);
    let observed = Arc::new(AtomicUsize::new(0));
    let observed_system = observed.clone();
    app.sub_app_mut(RenderApp).add_systems(
        bevy::render::Render,
        (move |fields: Query<&GpuCompaction, With<CpuGeneration>>, allocator: Res<CornResourceAllocator>| {
            if let Ok(compaction) = fields.get(render) {
                assert!(matches!(allocator.get_instances(render), Some(CornInstanceData::Gpu(id, true)) if *id == source));
                assert_eq!((*compaction.compacted_buffer, *compaction.indirect_buffer), output);
                assert!(compaction.is_ready(), "retain the completed draw while CPU generation is pending");
                observed_system.fetch_add(1, Ordering::Relaxed);
            }
        })
            .after(bevy::render::RenderSystems::ExtractCommands)
            .before(CpuGeneration::update),
    );
    let mut image = Image::new_target_texture(2, 2, TextureFormat::Rgba8UnormSrgb, None);
    image.data.as_mut().unwrap().fill(255);
    let image = app.world_mut().resource_mut::<Assets<Image>>().add(image);
    let CornField::Generated(desc) = &mut *app.world_mut().get_mut::<CornField>(field).unwrap()
    else {
        unreachable!();
    };
    desc.path_carver = FieldCarver::Image { image };
    desc.shape = FieldShape::Rectangular(Vec2::splat(10.));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        app.update();
        verify_pixels(&app, camera);
        let world = app.sub_app(RenderApp).world();
        let generation = world
            .get::<ExtractedCornField>(render)
            .unwrap()
            .generation
            .unwrap();
        assert!(
            !generation.gpu && generation.cpu_async,
            "explicit async CPU generation remains selected"
        );
        if world.get::<CpuGeneration>(render).is_none() {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "CPU replacement did not finish"
        );
    }
    assert!(observed.load(Ordering::Relaxed) > 0);
    verify(&app, field);
}

#[test]
#[ignore = "requires a Vulkan adapter"]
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
    let (field, material, _) = spawn_field(&mut app);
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
    wait_ready(&mut app, field);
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
    let render_camera = render_entity(&app, camera);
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
            .all(|bin| !bin.entities.contains_key(&MainEntity::from(field)))
    );
    app.world_mut()
        .entity_mut(field)
        .insert(Visibility::Visible);
    wait_ready(&mut app, field);
    verify(&app, field);
    verify_pixels(&app, camera);
}

// Reuse the actual demo scene so GLTF loading, ordinary PBR meshes, MSAA,
// asynchronous pipeline compilation, and the large field stay covered together.
#[allow(dead_code)]
mod main_program {
    include!("../src/main.rs");

    pub fn install_scene(app: &mut bevy::prelude::App) {
        app.add_systems(bevy::prelude::Startup, setup);
    }
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn main_program_large_field_stays_visible() {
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
        let mut materials = app.world_mut().resource_mut::<Assets<CornMaterial>>();
        let mut material = materials.get_mut(&material).unwrap();
        material.color = LinearRgba::new(1., 0., 1., 1.);
        // Preserve the complete instance stream and scan hierarchy; bound only
        // raster work so this regression also runs on software Vulkan.
        material.max_distance = 12.;
    }
    wait_ready(&mut app, field);
    assert!(
        app.sub_app(RenderApp)
            .world()
            .get::<ExtractedCornField>(render_entity(&app, field))
            .unwrap()
            .generation
            .unwrap()
            .gpu,
        "the demo's image-carved field must use GPU generation"
    );
    verify(&app, field);
    {
        use bevy::core_pipeline::core_3d::Opaque3d;
        use bevy::render::render_phase::ViewBinnedRenderPhases;
        use corn_game_rendering::render::ViewCornPipelineCache;
        let world = app.sub_app(RenderApp).world();
        let view = world
            .get::<ExtractedView>(render_entity(&app, camera))
            .unwrap();
        let phase = world
            .resource::<ViewBinnedRenderPhases<Opaque3d>>()
            .get(&view.retained_view_entity)
            .unwrap();
        assert!(
            phase.non_mesh_items.values().any(|bin| bin
                .entities
                .contains_key(&bevy::extract::MainEntity::from(field))),
            "main field must be queued"
        );
        for id in world.resource::<ViewCornPipelineCache>()[&view.retained_view_entity].values() {
            assert!(
                world
                    .resource::<PipelineCache>()
                    .get_render_pipeline(*id)
                    .is_some(),
                "draw pipeline must be compiled"
            );
        }
    }
    for (position, culling) in [
        (Vec3::new(-5., 5., 5.), true),
        (Vec3::new(50., 5., 50.), true),
        (Vec3::new(50., 5., 50.), false),
    ] {
        *app.world_mut().get_mut::<Transform>(camera).unwrap() =
            Transform::from_translation(position)
                .looking_at(position + Vec3::new(1., -0.5, -1.), Vec3::Y);
        app.world_mut()
            .resource_mut::<Assets<CornMaterial>>()
            .get_mut(&material)
            .unwrap()
            .frustum_culling = culling;
        app.update();
        assert!(ready(
            app.sub_app(RenderApp).world(),
            render_entity(&app, field)
        ));
        verify(&app, field);
        let pixels = read_pixels(&app, camera);
        assert!(
            pixels
                .as_chunks::<4>()
                .0
                .iter()
                .any(|p| i16::from(p[0]) - i16::from(p[1]) > 10
                    && i16::from(p[2]) - i16::from(p[1]) > 10),
            "corn must remain visible at {position} with frustum culling {culling}"
        );
    }
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn invalid_fields_recover_and_removals_release_resources() {
    let mut app = app();
    cameras(&mut app);
    let (entity, material, _) = spawn_field(&mut app);
    wait_ready(&mut app, entity);
    let render = render_entity(&app, entity);
    let (output, indirect) = buffers(app.sub_app(RenderApp).world(), render);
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
    assert!(!ready(world, render));
    let allocator = world.resource::<CornResourceAllocator>();
    assert!(!allocator.buffer_exists(&output));
    assert!(!allocator.buffer_exists(&indirect));
    app.world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .get_mut(&material)
        .unwrap()
        .max_distance = f32::INFINITY;
    wait_ready(&mut app, entity);
    verify(&app, entity);
    app.world_mut()
        .get_mut::<CornPipelineConfig>(entity)
        .unwrap()
        .generator = CornGenerator::ProceduralVertex;
    for _ in 0..4 {
        app.update();
    }
    assert!(
        app.sub_app(RenderApp)
            .world()
            .get::<InvalidCornGeneration>(render)
            .is_some()
    );
    app.world_mut()
        .get_mut::<CornPipelineConfig>(entity)
        .unwrap()
        .generator = CornGenerator::PreGenerated;
    wait_ready(&mut app, entity);
    let (output, indirect) = buffers(app.sub_app(RenderApp).world(), render);
    app.world_mut().entity_mut(entity).remove::<CornField>();
    for _ in 0..4 {
        app.update();
    }
    let world = app.sub_app(RenderApp).world();
    assert!(world.get::<ExtractedCornField>(render).is_none());
    let allocator = world.resource::<CornResourceAllocator>();
    assert!(allocator.get_instances(render).is_none());
    assert!(!allocator.buffer_exists(&output));
    assert!(!allocator.buffer_exists(&indirect));
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn loaded_model_renders_each_lod() {
    let mut app = app();
    let cameras = cameras(&mut app);
    app.world_mut().despawn(cameras[1]);
    let camera = cameras[0];
    *app.world_mut().get_mut::<Transform>(camera).unwrap() =
        Transform::from_xyz(0., 1., 5.).looking_at(Vec3::Y, Vec3::Y);
    let (field, material, _) = spawn_field(&mut app);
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
    wait_ready(&mut app, field);
    let lod_count = app
        .world()
        .resource::<Assets<CornAsset>>()
        .get(&model)
        .unwrap()
        .lod_info
        .len();
    assert_eq!(lod_count, 6);
    for lod in 0..lod_count {
        app.world_mut()
            .resource_mut::<Assets<CornMaterial>>()
            .get_mut(&material)
            .unwrap()
            .lod_distances = (0..lod_count - 1)
            .map(|i| if i < lod { 0. } else { f32::INFINITY })
            .collect();
        wait_ready(&mut app, field);
        verify(&app, field);
        verify_pixels(&app, camera);
    }
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn delayed_material_manual_resize_and_camera_removal() {
    let mut app = app();
    let cameras = cameras(&mut app);
    let (field, _, _) = spawn_field(&mut app);
    let delayed = app
        .world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .reserve_handle();
    app.world_mut()
        .entity_mut(field)
        .insert(CornMaterialHandle(delayed.clone()));
    for _ in 0..5 {
        app.update();
    }
    let render = render_entity(&app, field);
    assert!(
        app.sub_app(RenderApp)
            .world()
            .get::<ExtractedCornField>(render)
            .unwrap()
            .draw
            .is_none()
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
    wait_ready(&mut app, field);
    verify(&app, field);
    for draw in [
        CornDrawMode::Gpu { multi_draw: true },
        CornDrawMode::Cpu { block: true },
        CornDrawMode::Cpu { block: false },
    ] {
        app.world_mut()
            .get_mut::<CornPipelineConfig>(field)
            .unwrap()
            .draw_mode = draw;
        for count in [3, 513, 1, 0, 3] {
            app.world_mut().entity_mut(field).insert(CornField::Manual(
                (0..count)
                    .map(|uuid| CornData {
                        offset: Vec3::new(uuid as f32 * 0.2, 0., 0.),
                        scale: if uuid % 2 == 0 { 1. } else { -1. },
                        rotation: Vec2::Y,
                        uuid: 10_000 + uuid,
                        enabled: u32::from(uuid % 3 != 1),
                    })
                    .collect(),
            ));
            wait_ready(&mut app, field);
            verify(&app, field);
        }
    }
    // The remaining camera takes over classification when the marked main
    // camera disappears. Compaction remains owned by the field.
    app.world_mut().despawn(cameras[0]);
    wait_ready(&mut app, field);
    verify(&app, field);
    verify_pixels(&app, cameras[1]);
    let (output, indirect) = buffers(app.sub_app(RenderApp).world(), render);
    app.world_mut().despawn(field);
    for _ in 0..3 {
        app.update();
    }
    let allocator = app
        .sub_app(RenderApp)
        .world()
        .resource::<CornResourceAllocator>();
    assert!(allocator.get_instances(render).is_none());
    assert!(!allocator.buffer_exists(&output));
    assert!(!allocator.buffer_exists(&indirect));
}
