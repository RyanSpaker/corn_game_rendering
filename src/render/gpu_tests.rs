//! Opt-in headless integration tests, exercising the actual Bevy schedules.
use super::*;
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
            .disable::<bevy::audio::AudioPlugin>()
            .disable::<bevy::gilrs::GilrsPlugin>()
            .disable::<PipelinedRenderingPlugin>(),
    )
    .add_plugins(crate::CornRenderingPlugin);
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
        let world = app.sub_app(RenderApp).world();
        let buffers = world.resource::<CornBuffers>();
        let views: Vec<_> = buffers
            .views
            .iter()
            .filter(|((e, _), _)| *e == field)
            .map(|(_, v)| v)
            .collect();
        if views.len() == view_count
            && views.iter().all(|v| {
                v.ready
                    && world
                        .resource::<PipelineCache>()
                        .get_render_pipeline(v.draw_pipeline)
                        .is_some()
            })
        {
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
            .any(|pixel| pixel[1] > pixel[0] + 10 && pixel[1] > pixel[2] + 10),
        "camera must render green corn pixels"
    );
    drop(bytes);
    target.unmap();
}
fn verify(app: &App, entity: Entity) {
    let world = app.sub_app(RenderApp).world();
    let fields = world.resource::<ExtractedCorn>();
    let f = &fields.0[&entity];
    let buffers = world.resource::<CornBuffers>();
    let stored = &buffers.fields[&entity];
    let reference = generate_instances(&f.field, f.config.layout).unwrap();
    if let Some(generation) = &stored.generation {
        let bytes = read(app, &generation.source);
        let actual: &[CornData] = bytemuck::cast_slice(&bytes);
        assert_eq!(actual.len(), reference.len());
        for (a, b) in actual.iter().zip(&reference) {
            assert_eq!((a.uuid, a.enabled), (b.uuid, b.enabled));
            assert!((a.offset - b.offset).length() < 1e-4);
            assert!((a.scale - b.scale).abs() < 1e-5);
            assert!((a.rotation - b.rotation).length() < 1e-4);
        }
    }
    let models = world.resource::<RenderAssets<PreparedCornAsset>>();
    let model = models.get(f.model).unwrap();
    let allocator = world.resource::<MeshAllocator>();
    let vertex = allocator.mesh_vertex_slice(&model.mesh.id()).unwrap();
    let index = allocator.mesh_index_slice(&model.mesh.id()).unwrap();
    let mut query = world.try_query::<&ExtractedView>().unwrap();
    for ((owner, view_entity), v) in &buffers.views {
        if *owner != entity {
            continue;
        }
        let view = query.get(world, *view_entity).unwrap();
        let clip = view
            .clip_from_world
            .unwrap_or_else(|| view.clip_from_view * view.world_from_view.to_matrix().inverse());
        let (expected, mut draws) = compact_instances(
            &reference,
            f.world_from_field,
            view.world_from_view.translation(),
            &frustum_planes(clip),
            f.radius,
            &f.material,
            &model.lod_info,
        );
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

#[test]
#[ignore = "requires a GPU adapter; run cargo test --lib headless_pipeline -- --ignored --nocapture"]
fn headless_pipeline() {
    let mut app = app();
    app.world_mut()
        .resource_mut::<CornRenderSettings>()
        .performance_logging = true;
    let cameras = cameras(&mut app);
    // Upload a different mesh first so the corn uses nonzero allocator offsets.
    let _padding_mesh = app
        .world_mut()
        .resource_mut::<Assets<Mesh>>()
        .add(Cuboid::new(10., 10., 10.));
    app.update();
    let mut mesh = Mesh::from(Cuboid::new(0.1, 2., 0.1));
    let part = mesh.clone();
    mesh.merge(&part).unwrap();
    mesh.merge(&part).unwrap();
    let mesh = app.world_mut().resource_mut::<Assets<Mesh>>().add(mesh);
    let model = app
        .world_mut()
        .resource_mut::<Assets<CornAsset>>()
        .add(CornAsset {
            mesh,
            lod_info: (0..3)
                .map(|i| crate::asset::CornLOD {
                    index_count: 36,
                    index_offset: i * 36,
                })
                .collect(),
        });
    let pipeline = app
        .world_mut()
        .resource_mut::<Assets<CornPipelineConfig>>()
        .add(CornPipelineConfig::default());
    let material = app
        .world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .add(CornMaterial {
            lod_distances: vec![30., 65.],
            max_distance: 0.,
            frustum_culling: false,
            ..default()
        });
    let entity = app
        .world_mut()
        .spawn(CornFieldBundle::new(
            CornField {
                columns: 129,
                rows: 129,
                ..default()
            },
            model.clone(),
            pipeline.clone(),
            material.clone(),
        ))
        .id();
    wait_ready(&mut app, entity, 2);
    assert!(
        app.sub_app(RenderApp)
            .world()
            .resource::<CornBuffers>()
            .fields[&entity]
            .generation
            .is_some(),
        "adapter must enable compute/indirect-first-instance for this test"
    );
    // 16641 items => more than 128 vote blocks, exercising upward/downward scans.
    verify(&app, entity);
    verify_pixels(&app, cameras[0]);
    {
        let world = app.sub_app(RenderApp).world();
        let model_asset = world
            .resource::<RenderAssets<PreparedCornAsset>>()
            .get(model.id())
            .unwrap();
        let allocator = world.resource::<MeshAllocator>();
        assert!(
            allocator
                .mesh_vertex_slice(&model_asset.mesh.id())
                .unwrap()
                .range
                .start
                > 0
        );
        assert!(
            allocator
                .mesh_index_slice(&model_asset.mesh.id())
                .unwrap()
                .range
                .start
                > 0
        );
    }
    let fresh = app
        .world_mut()
        .spawn(CornFieldBundle::new(
            CornField {
                columns: 129,
                rows: 1,
                ..default()
            },
            model.clone(),
            pipeline.clone(),
            material.clone(),
        ))
        .id();
    app.update();
    assert_eq!(
        app.sub_app(RenderApp)
            .world()
            .resource::<CornBuffers>()
            .views
            .keys()
            .filter(|(e, _)| *e == fresh)
            .count(),
        2
    );
    assert!(
        app.sub_app(RenderApp)
            .world()
            .resource::<CornBuffers>()
            .views
            .iter()
            .filter(|((e, _), _)| *e == fresh)
            .all(|(_, view)| view.ready)
    );
    verify(&app, fresh);
    app.world_mut().despawn(fresh);
    app.update();
    for (columns, rows, layout) in [
        (1, 1, CornLayout::Hexagonal),
        (127, 1, CornLayout::Rectangular),
        (128, 1, CornLayout::Hexagonal),
        (129, 1, CornLayout::Rectangular),
        (129, 129, CornLayout::Hexagonal),
    ] {
        *app.world_mut()
            .entity_mut(entity)
            .get_mut::<CornField>()
            .unwrap() = CornField {
            columns,
            rows,
            seed: 99,
            jitter: 0.7,
            scale_range: Vec2::new(0.6, 1.8),
            ..default()
        };
        app.world_mut()
            .resource_mut::<Assets<CornPipelineConfig>>()
            .get_mut(&pipeline)
            .unwrap()
            .layout = layout;
        // With compiled shaders, the edited field is generated/scanned in one update.
        app.update();
        verify(&app, entity);
    }
    // Material edits and transformed bounds, including all-culled and one LOD.
    for distance in [0.01, 40., 0.] {
        {
            let mut materials = app.world_mut().resource_mut::<Assets<CornMaterial>>();
            let mut m = materials.get_mut(&material).unwrap();
            m.max_distance = distance;
            m.frustum_culling = true;
        }
        app.world_mut()
            .entity_mut(entity)
            .get_mut::<Transform>()
            .unwrap()
            .scale = Vec3::new(2., 0.5, 1.);
        app.update();
        verify(&app, entity);
    }
    app.world_mut()
        .resource_mut::<Assets<CornPipelineConfig>>()
        .get_mut(&pipeline)
        .unwrap()
        .draw_mode = CornDrawMode::IndividualIndirect;
    app.update();
    verify(&app, entity);
    verify_pixels(&app, cameras[0]);
    // Exercise CPU direct draws with multiple nonzero base-instance groups.
    app.world_mut()
        .resource_mut::<Assets<CornPipelineConfig>>()
        .get_mut(&pipeline)
        .unwrap()
        .backend = CornBackend::Cpu;
    app.update();
    verify(&app, entity);
    verify_pixels(&app, cameras[0]);
    app.world_mut()
        .resource_mut::<Assets<CornPipelineConfig>>()
        .get_mut(&pipeline)
        .unwrap()
        .backend = CornBackend::Auto;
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
    app.world_mut()
        .entity_mut(entity)
        .insert(Visibility::Hidden);
    app.update();
    assert!(
        !app.sub_app(RenderApp)
            .world()
            .resource::<CornBuffers>()
            .fields
            .contains_key(&entity)
    );
    app.world_mut()
        .entity_mut(entity)
        .insert(Visibility::Visible);
    app.update();
    verify(&app, entity);
    app.world_mut()
        .entity_mut(entity)
        .insert(RenderLayers::layer(1));
    app.update();
    assert!(
        app.sub_app(RenderApp)
            .world()
            .resource::<CornBuffers>()
            .views
            .is_empty()
    );
    app.world_mut().entity_mut(entity).remove::<RenderLayers>();
    app.update();
    verify(&app, entity);
    app.world_mut()
        .resource_mut::<CornRenderSettings>()
        .max_instances_per_field = 1;
    app.update();
    assert!(
        app.sub_app(RenderApp)
            .world()
            .resource::<CornBuffers>()
            .fields
            .is_empty()
    );
    app.world_mut()
        .resource_mut::<CornRenderSettings>()
        .max_instances_per_field = 4_000_000;
    app.update();
    verify(&app, entity);
    assert!(
        app.world()
            .resource::<bevy::diagnostic::DiagnosticsStore>()
            .iter()
            .any(|diagnostic| diagnostic.path().as_str().contains("corn")),
        "corn performance diagnostics must reach the main world"
    );
    app.world_mut()
        .entity_mut(entity)
        .get_mut::<CornField>()
        .unwrap()
        .columns = 0;
    app.update();
    assert!(
        !app.sub_app(RenderApp)
            .world()
            .resource::<CornBuffers>()
            .fields
            .contains_key(&entity)
    );
    app.world_mut()
        .entity_mut(entity)
        .get_mut::<CornField>()
        .unwrap()
        .columns = 3;
    app.update();
    verify(&app, entity);
    app.world_mut().despawn(cameras[0]);
    app.update();
    assert_eq!(
        app.sub_app(RenderApp)
            .world()
            .resource::<CornBuffers>()
            .views
            .len(),
        1
    );
    app.world_mut().despawn(entity);
    app.update();
    assert!(
        app.sub_app(RenderApp)
            .world()
            .resource::<CornBuffers>()
            .views
            .is_empty()
    );
}
