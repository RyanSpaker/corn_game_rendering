use super::*;
use crate::{
    asset::CornLOD,
    field::{FieldDesc, FieldShape, FieldSpacing},
};
use bevy::tasks::{AsyncComputeTaskPool, TaskPool};
use std::sync::Arc;

#[test]
fn changes_include_assets_transforms_carving_images_and_removals() {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, AssetPlugin::default(), TransformPlugin))
        .init_asset::<CornMaterial>()
        .init_asset::<CornAsset>()
        .init_asset::<Image>()
        .init_asset::<Mesh>()
        .init_resource::<CornFieldChanges>()
        .add_systems(
            PostUpdate,
            check_field_changes
                .after(AssetEventSystems)
                .after(TransformSystems::Propagate),
        );
    let image = app
        .world_mut()
        .resource_mut::<Assets<Image>>()
        .add(Image::default());
    let material = app
        .world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .add(CornMaterial::default());
    let entity = app
        .world_mut()
        .spawn((
            CornField::Generated(FieldDesc {
                path_carver: FieldCarver::Image {
                    image: image.clone(),
                },
                ..default()
            }),
            CornPipelineConfig::default(),
            CornModel(Handle::default()),
            CornMaterialHandle(material.clone()),
        ))
        .id();
    app.update();
    assert!(
        app.world()
            .resource::<CornFieldChanges>()
            .changed
            .contains(&entity)
    );
    app.update();
    assert!(
        app.world()
            .resource::<CornFieldChanges>()
            .changed
            .is_empty()
    );
    app.world_mut()
        .get_mut::<Transform>(entity)
        .unwrap()
        .translation
        .x = 1.;
    app.update();
    let changes = app.world().resource::<CornFieldChanges>();
    assert!(changes.changed.contains(&entity));
    assert!(!changes.source_changed.contains(&entity));
    assert!(!changes.draw_changed.contains(&entity));
    app.world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .get_mut(&material)
        .unwrap()
        .max_distance = 3.;
    app.update();
    assert!(
        app.world()
            .resource::<CornFieldChanges>()
            .draw_changed
            .contains(&entity)
    );
    assert!(
        !app.world()
            .resource::<CornFieldChanges>()
            .source_changed
            .contains(&entity)
    );
    app.world_mut()
        .resource_mut::<Assets<Image>>()
        .get_mut(&image)
        .unwrap()
        .data = Some(vec![0; 4]);
    app.update();
    assert!(
        app.world()
            .resource::<CornFieldChanges>()
            .source_changed
            .contains(&entity)
    );
    app.world_mut()
        .entity_mut(entity)
        .remove::<CornPipelineConfig>();
    app.update();
    assert!(
        app.world()
            .resource::<CornFieldChanges>()
            .removed
            .contains(&entity)
    );
    assert!(
        !app.world()
            .resource::<CornFieldChanges>()
            .changed
            .contains(&entity)
    );
}

#[test]
fn removal_cancels_generation_and_releases_instance_ownership() {
    AsyncComputeTaskPool::get_or_init(TaskPool::new);
    let mut world = World::new();
    world.init_resource::<CornResourceAllocator>();
    let entity = world.spawn_empty().id();
    let data = Arc::new(vec![CornData::default()]);
    let weak = Arc::downgrade(&data);
    world
        .resource_mut::<CornResourceAllocator>()
        .set_cpu_instances(entity, data);
    world.entity_mut(entity).insert((
        ExtractedCornField {
            model: Handle::<CornAsset>::default().id(),
            mesh: Handle::<Mesh>::default().id(),
            material: Handle::<CornMaterial>::default().id(),
            mesh_transforms: MeshTransforms {
                world_from_local: GlobalTransform::IDENTITY.affine().into(),
                previous_world_from_local: GlobalTransform::IDENTITY.affine().into(),
                flags: 0,
            },
            radius: 0.,
            field_tick: Tick::new(42),
            generation: None,
            draw: None,
        },
        CpuGeneration::new(
            crate::field::LoadedFieldDesc {
                field: FieldDesc::default(),
                carve_image: None,
            },
            false,
        ),
        PendingCornField,
        ProceduralCornField,
    ));
    world.entity_mut(entity).remove::<ExtractedCornField>();
    world.flush();
    assert!(weak.upgrade().is_none());
    assert!(
        world
            .resource::<CornResourceAllocator>()
            .get_instances(entity)
            .is_none()
    );
    assert!(world.get::<CpuGeneration>(entity).is_none());
    assert!(world.get::<PendingCornField>(entity).is_none());
    assert!(world.get::<ProceduralCornField>(entity).is_none());
}

#[test]
fn unsupported_shader_descriptions_use_cpu_generation() {
    for (shape, spacing, supported) in [
        (FieldShape::Empty, FieldSpacing::default(), true),
        (
            FieldShape::Rectangular(Vec2::ONE),
            FieldSpacing::Rect(Vec2::ONE),
            true,
        ),
        (
            FieldShape::Rectangular(Vec2::ONE),
            FieldSpacing::Hex(1.),
            true,
        ),
        (FieldShape::Circular(1.), FieldSpacing::Hex(1.), false),
        (FieldShape::Hexagon(1.), FieldSpacing::Hex(1.), false),
        (
            FieldShape::Rectangular(Vec2::ONE),
            FieldSpacing::Random(20),
            false,
        ),
    ] {
        let desc = FieldDesc {
            shape,
            spacing,
            ..default()
        };
        assert_eq!(
            gpu_generation_supported(&LoadedFieldDescView::try_new(&desc).unwrap()),
            supported
        );
    }
    let desc = FieldDesc {
        shape: FieldShape::Rectangular(Vec2::ONE),
        spacing: FieldSpacing::Hex(0.5),
        path_carver: FieldCarver::Image {
            image: Handle::default(),
        },
        ..default()
    };
    let image = Image::default();
    assert!(!gpu_generation_supported(&LoadedFieldDescView {
        field: &desc,
        carve_image: Some(&image),
    }));
}

fn gpu_app() -> App {
    use bevy::{
        render::{RenderPlugin, pipelined_rendering::PipelinedRenderingPlugin},
        window::WindowPlugin,
        winit::WinitPlugin,
    };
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
            .disable::<bevy::log::LogPlugin>()
            .disable::<PipelinedRenderingPlugin>(),
    )
    .add_plugins(crate::CornRenderingPlugin);
    app.finish();
    app.cleanup();
    app
}

fn advance(app: &mut App, frames: usize) {
    for _ in 0..frames {
        // Supply a main-view snapshot without creating an unrelated render target.
        app.sub_app_mut(RenderApp)
            .world_mut()
            .resource_mut::<MainCompactionCamera>()
            .0 = Some((Vec3::ZERO, [Vec4::ZERO; 6]));
        app.update();
    }
}

fn spawn_field(
    app: &mut App,
    field: CornField,
    config: CornPipelineConfig,
) -> (Entity, Handle<CornMaterial>, Handle<CornAsset>) {
    let geometry = Mesh::from(Cuboid::default());
    let mut model = CornAsset::new(
        Handle::default(),
        vec![CornLOD {
            index_count: geometry.indices().unwrap().len(),
            index_offset: 0,
        }],
        &geometry,
    );
    model.mesh = app.world_mut().resource_mut::<Assets<Mesh>>().add(geometry);
    let model = app
        .world_mut()
        .resource_mut::<Assets<CornAsset>>()
        .add(model);
    let material = app
        .world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .add(CornMaterial::default());
    let entity = app
        .world_mut()
        .spawn((
            field,
            config,
            CornModel(model.clone()),
            CornMaterialHandle(material.clone()),
        ))
        .id();
    (entity, material, model)
}

fn render_entity(app: &App, main: Entity) -> Entity {
    app.world().get::<RenderEntity>(main).unwrap().id()
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn extraction_preserves_sources_and_validates_generation_and_draw_independently() {
    let mut app = gpu_app();
    let (entity, material, model) = spawn_field(
        &mut app,
        CornField::Generated(FieldDesc {
            shape: FieldShape::Rectangular(Vec2::ONE),
            spacing: FieldSpacing::Rect(Vec2::ONE),
            ..default()
        }),
        CornPipelineConfig {
            generation_backend: GenerationBackend::CpuBlocking,
            draw_mode: CornDrawMode::Cpu { block: true },
            ..default()
        },
    );
    advance(&mut app, 4);
    let render = render_entity(&app, entity);
    let world = app.sub_app(RenderApp).world();
    let tick = app
        .world()
        .entity(entity)
        .get_change_ticks::<CornField>()
        .unwrap()
        .changed;
    assert_eq!(
        world.get::<ExtractedCornField>(render).unwrap().field_tick,
        tick
    );
    assert!(world.get::<CpuCompaction>(render).is_some());
    let source = world
        .resource::<CornResourceAllocator>()
        .get_instances(render)
        .unwrap()
        .cpu_data()
        .unwrap()
        .clone();
    assert_eq!(source.len(), 9);
    // Color, transform, model, and draw-mode changes preserve the generation source.
    app.world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .get_mut(&material)
        .unwrap()
        .color = LinearRgba::RED;
    app.world_mut()
        .get_mut::<Transform>(entity)
        .unwrap()
        .translation
        .x = 2.;
    app.world_mut()
        .resource_mut::<Assets<CornAsset>>()
        .get_mut(&model)
        .unwrap()
        .radius = 2.;
    app.world_mut()
        .get_mut::<CornPipelineConfig>(entity)
        .unwrap()
        .draw_mode = CornDrawMode::Cpu { block: false };
    advance(&mut app, 3);
    let world = app.sub_app(RenderApp).world();
    assert_eq!(
        world.get::<ExtractedCornField>(render).unwrap().field_tick,
        tick
    );
    assert!(Arc::ptr_eq(
        &source,
        world
            .resource::<CornResourceAllocator>()
            .get_instances(render)
            .unwrap()
            .cpu_data()
            .unwrap()
    ));
    app.world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .get_mut(&material)
        .unwrap()
        .max_distance = -1.;
    app.world_mut()
        .get_mut::<CornField>(entity)
        .unwrap()
        .set_if_neq(CornField::Generated(FieldDesc {
            shape: FieldShape::Rectangular(Vec2::splat(2.)),
            spacing: FieldSpacing::Rect(Vec2::ONE),
            ..default()
        }));
    advance(&mut app, 3);
    let world = app.sub_app(RenderApp).world();
    assert!(matches!(
        world.get::<InvalidCornField>(render),
        Some(InvalidCornField(CornFieldError::InvalidCutoffs))
    ));
    assert!(world.get::<InvalidCornGeneration>(render).is_none());
    assert!(world.get::<CpuCompaction>(render).is_none());
    assert_eq!(
        world
            .resource::<CornResourceAllocator>()
            .instance_count(render),
        Some(25)
    );
    // Both errors are retained when both sides are invalid.
    app.world_mut()
        .get_mut::<CornPipelineConfig>(entity)
        .unwrap()
        .generator = CornGenerator::ProceduralVertex;
    advance(&mut app, 1);
    let world = app.sub_app(RenderApp).world();
    assert!(world.get::<InvalidCornField>(render).is_some());
    assert!(matches!(
        world.get::<InvalidCornGeneration>(render),
        Some(InvalidCornGeneration(
            CornFieldError::UnsupportedVertexGeneration
        ))
    ));
    assert!(
        world
            .resource::<CornResourceAllocator>()
            .get_instances(render)
            .is_none()
    );
    app.world_mut()
        .get_mut::<CornPipelineConfig>(entity)
        .unwrap()
        .generator = CornGenerator::PreGenerated;
    app.world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .get_mut(&material)
        .unwrap()
        .max_distance = f32::INFINITY;
    advance(&mut app, 3);
    assert!(
        app.sub_app(RenderApp)
            .world()
            .get::<CpuCompaction>(render)
            .is_some()
    );
    let current_tick = app
        .sub_app(RenderApp)
        .world()
        .get::<ExtractedCornField>(render)
        .unwrap()
        .field_tick;
    assert_ne!(current_tick, tick);
    app.world_mut().entity_mut(entity).remove::<CornField>();
    advance(&mut app, 1);
    let world = app.sub_app(RenderApp).world();
    assert!(world.get::<ExtractedCornField>(render).is_none());
    assert!(world.get::<CpuCompaction>(render).is_none());
    assert!(
        world
            .resource::<CornResourceAllocator>()
            .get_instances(render)
            .is_none()
    );
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn pending_assets_retry_and_gpu_components_are_created_only_after_validation() {
    let mut app = gpu_app();
    let (entity, material, _) = spawn_field(
        &mut app,
        CornField::Generated(FieldDesc {
            shape: FieldShape::Rectangular(Vec2::ONE),
            spacing: FieldSpacing::Rect(Vec2::ONE),
            ..default()
        }),
        CornPipelineConfig::default(),
    );
    // CPU generation can complete with a missing draw dependency.
    app.world_mut()
        .get_mut::<CornPipelineConfig>(entity)
        .unwrap()
        .generation_backend = GenerationBackend::CpuBlocking;
    let missing = app
        .world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .reserve_handle();
    app.world_mut()
        .get_mut::<CornMaterialHandle>(entity)
        .unwrap()
        .0 = missing.clone();
    advance(&mut app, 3);
    let render = render_entity(&app, entity);
    let world = app.sub_app(RenderApp).world();
    assert!(world.get::<PendingCornField>(render).is_some());
    assert_eq!(
        world
            .resource::<CornResourceAllocator>()
            .instance_count(render),
        Some(9)
    );
    app.world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .insert(missing.id(), CornMaterial::default())
        .unwrap();
    advance(&mut app, 3);
    let world = app.sub_app(RenderApp).world();
    assert!(world.get::<GpuCompaction>(render).is_some());
    assert!(world.get::<PendingCornField>(render).is_none());
    assert!(world.get::<CpuGeneration>(render).is_none());
    // A supported GPU generator is installed by extraction, even with invalid drawing.
    app.world_mut()
        .get_mut::<CornMaterialHandle>(entity)
        .unwrap()
        .0 = material.clone();
    app.world_mut()
        .resource_mut::<Assets<CornMaterial>>()
        .get_mut(&material)
        .unwrap()
        .max_distance = -1.;
    app.world_mut()
        .get_mut::<CornPipelineConfig>(entity)
        .unwrap()
        .generation_backend = GenerationBackend::Gpu;
    advance(&mut app, 1);
    let world = app.sub_app(RenderApp).world();
    assert!(world.get::<GpuGeneration>(render).is_some());
    assert!(world.get::<InvalidCornField>(render).is_some());
    assert!(world.get::<GpuCompaction>(render).is_none());
    assert!(
        world
            .get::<ExtractedCornField>(render)
            .unwrap()
            .generation
            .unwrap()
            .gpu
    );
    // Empty GPU fields do not dispatch or divide by zero.
    app.world_mut()
        .get_mut::<CornField>(entity)
        .unwrap()
        .set_if_neq(CornField::Generated(FieldDesc::default()));
    advance(&mut app, 1);
    let world = app.sub_app(RenderApp).world();
    assert!(world.get::<GpuGeneration>(render).is_none());
    assert_eq!(
        world
            .resource::<CornResourceAllocator>()
            .instance_count(render),
        Some(0)
    );
    // Resolve a late carving image, then change the dependency without touching
    // CornField. The field tick stays fixed while generation is invalidated.
    let image = app
        .world_mut()
        .resource_mut::<Assets<Image>>()
        .reserve_handle();
    *app.world_mut().get_mut::<CornField>(entity).unwrap() = CornField::Generated(FieldDesc {
        shape: FieldShape::FromCarver,
        spacing: FieldSpacing::Rect(Vec2::ONE),
        path_carver: FieldCarver::Image {
            image: image.clone(),
        },
        ..default()
    });
    app.world_mut()
        .get_mut::<CornPipelineConfig>(entity)
        .unwrap()
        .generation_backend = GenerationBackend::CpuBlocking;
    advance(&mut app, 1);
    assert!(
        app.sub_app(RenderApp)
            .world()
            .get::<PendingCornField>(render)
            .is_some()
    );
    let mut carve_image = Image::new_target_texture(
        2,
        2,
        bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb,
        None,
    );
    carve_image.data.as_mut().unwrap().fill(255);
    app.world_mut()
        .resource_mut::<Assets<Image>>()
        .insert(image.id(), carve_image)
        .unwrap();
    advance(&mut app, 3);
    let world = app.sub_app(RenderApp).world();
    let field_tick = world.get::<ExtractedCornField>(render).unwrap().field_tick;
    assert_eq!(
        world
            .resource::<CornResourceAllocator>()
            .instance_count(render),
        Some(9)
    );
    app.world_mut()
        .resource_mut::<Assets<Image>>()
        .get_mut(&image)
        .unwrap()
        .resize(bevy::render::render_resource::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        });
    app.world_mut()
        .resource_mut::<Assets<Image>>()
        .get_mut(&image)
        .unwrap()
        .data
        .as_mut()
        .unwrap()
        .fill(255);
    advance(&mut app, 3);
    let world = app.sub_app(RenderApp).world();
    assert_eq!(
        world.get::<ExtractedCornField>(render).unwrap().field_tick,
        field_tick
    );
    assert_eq!(
        world
            .resource::<CornResourceAllocator>()
            .instance_count(render),
        Some(25)
    );
    app.world_mut()
        .entity_mut(entity)
        .remove::<CornPipelineConfig>();
    advance(&mut app, 1);
    let world = app.sub_app(RenderApp).world();
    assert!(world.get::<ExtractedCornField>(render).is_none());
    assert!(
        world
            .resource::<CornResourceAllocator>()
            .get_instances(render)
            .is_none()
    );
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn gpu_generation_and_cpu_drawing_complete_readbacks_for_procedural_fields() {
    use bevy::{camera::RenderTarget, render::render_resource::TextureFormat};
    let mut app = gpu_app();
    let target = app
        .world_mut()
        .resource_mut::<Assets<Image>>()
        .add(Image::new_target_texture(
            32,
            32,
            TextureFormat::Rgba8UnormSrgb,
            None,
        ));
    app.world_mut().spawn((
        Camera3d::default(),
        RenderTarget::Image(target.into()),
        Transform::from_xyz(0., 3., 6.).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    let (entity, _, _) = spawn_field(
        &mut app,
        CornField::Generated(FieldDesc {
            shape: FieldShape::Rectangular(Vec2::ONE),
            spacing: FieldSpacing::Rect(Vec2::ONE),
            ..default()
        }),
        CornPipelineConfig {
            generation_backend: GenerationBackend::Gpu,
            draw_mode: CornDrawMode::Cpu { block: true },
            generator: CornGenerator::ProceduralPrepass,
        },
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        app.update();
        let render = render_entity(&app, entity);
        let world = app.sub_app(RenderApp).world();
        if world
            .get::<CpuCompaction>(render)
            .is_some_and(CpuCompaction::is_ready)
        {
            let allocator = world.resource::<CornResourceAllocator>();
            let binding = world.get::<CornMeshEntityBinding>(render).unwrap();
            assert!(binding.get_binding(allocator).is_some());
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "GPU generation/CPU draw never became ready"
        );
        std::thread::yield_now();
    }
    for _ in 0..8 {
        app.update();
        let render = render_entity(&app, entity);
        assert!(
            app.sub_app(RenderApp)
                .world()
                .get::<CpuCompaction>(render)
                .unwrap()
                .is_ready()
        );
    }
}
