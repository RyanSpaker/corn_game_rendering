use super::*;
use bevy::{
    core_pipeline::Core3d,
    ecs::system::RunSystemOnce,
    render::{
        camera::ExtractedCamera,
        sync_world::MainEntity,
        view::{ExtractedView, RetainedViewEntity},
    },
};

fn camera(world: &mut World, order: isize, position: Vec3, clip: Option<Mat4>) -> Entity {
    let entity = world.spawn_empty().id();
    world.entity_mut(entity).insert((
        ExtractedCamera {
            target: None,
            physical_viewport_size: None,
            physical_target_size: None,
            viewport: None,
            schedule: Core3d.intern(),
            order,
            output_mode: default(),
            msaa_writeback: default(),
            clear_color: default(),
            sorted_camera_index_for_target: 0,
            exposure: 1.,
            hdr: false,
        },
        ExtractedView {
            retained_view_entity: RetainedViewEntity::new(MainEntity::from(entity), None, 0),
            clip_from_view: Mat4::IDENTITY,
            world_from_view: GlobalTransform::from_translation(position),
            clip_from_world: clip,
            target_format: bevy::render::render_resource::TextureFormat::Rgba8Unorm,
            viewport: UVec4::ZERO,
            color_grading: default(),
            invert_culling: false,
        },
    ));
    entity
}

#[test]
fn one_main_camera_supplies_both_position_and_frustum() {
    let mut world = World::new();
    world.init_resource::<MainCompactionCamera>();
    let fallback = camera(&mut world, -1, Vec3::X, None);
    let main = camera(
        &mut world,
        3,
        Vec3::Y,
        Some(Mat4::from_scale(Vec3::splat(2.))),
    );
    world.run_system_once(select_main_camera).unwrap();
    assert_eq!(
        world.resource::<MainCompactionCamera>().0.unwrap().0,
        Vec3::X
    );
    world.entity_mut(main).insert(CornMainCamera);
    world.run_system_once(select_main_camera).unwrap();
    let (position, planes) = world.resource::<MainCompactionCamera>().0.unwrap();
    assert_eq!(position, Vec3::Y);
    assert_eq!(planes, frustum_planes(Mat4::from_scale(Vec3::splat(2.))));
    world.despawn(main);
    world.despawn(fallback);
    world.run_system_once(select_main_camera).unwrap();
    assert!(world.resource::<MainCompactionCamera>().0.is_none());
}

#[test]
fn cpu_tasks_upload_lod_ranges_and_clear_empty_results() {
    AsyncComputeTaskPool::get_or_init(bevy::tasks::TaskPool::new);
    let mut world = World::new();
    world.init_resource::<CornResourceAllocator>();
    let material = CornMaterial {
        lod_distances: vec![5.],
        frustum_culling: false,
        ..default()
    };
    let lods = [
        CornLOD {
            index_count: 6,
            index_offset: 0,
        },
        CornLOD {
            index_count: 3,
            index_offset: 6,
        },
    ];
    let instances = Arc::new(
        [10., 0., 20., 2.]
            .into_iter()
            .enumerate()
            .map(|(uuid, x)| CornData {
                offset: Vec3::X * x,
                scale: 1.,
                rotation: Vec2::Y,
                uuid: uuid as u32,
                enabled: 1,
            })
            .collect::<Vec<_>>(),
    );
    let view = CompactionView {
        world_from_field: Mat4::IDENTITY,
        camera: Vec3::ZERO,
        planes: [Vec4::ZERO; 6],
        radius: 0.,
    };
    let compaction = CpuCompaction::new(
        &mut world.resource_mut::<CornResourceAllocator>(),
        instances,
        view,
        &material,
        &lods,
        false,
    );
    assert!(compaction.task.is_some());
    let output = compaction.compacted_buffer.clone();
    let indirect = compaction.indirect_buffer.clone();
    let entity = world.spawn(compaction).id();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !world.get::<CpuCompaction>(entity).unwrap().is_ready() {
        world.run_system_once(CpuCompaction::update).unwrap();
        assert!(
            std::time::Instant::now() < deadline,
            "CPU task did not finish"
        );
        std::thread::yield_now();
    }
    let compaction = world.get::<CpuCompaction>(entity).unwrap();
    assert!(compaction.task.is_none());
    assert_eq!(
        compaction
            .draws()
            .iter()
            .map(|d| (d.instance_count, d.first_instance))
            .collect::<Vec<_>>(),
        [(2, 0), (2, 2)]
    );
    assert_eq!(
        world
            .resource::<CornResourceAllocator>()
            .buffer_element_count(&output),
        Some(4)
    );
    world.run_system_once(CpuCompaction::update).unwrap();
    assert!(world.get::<CpuCompaction>(entity).unwrap().task.is_none());
    let mut compaction = world.get_mut::<CpuCompaction>(entity).unwrap();
    compaction.block = true;
    compaction.task = Some(AsyncComputeTaskPool::get().spawn(async { (vec![], vec![]) }));
    world.run_system_once(CpuCompaction::update).unwrap();
    let allocator = world.resource::<CornResourceAllocator>();
    assert_eq!(allocator.buffer_element_count(&output), Some(0));
    assert_eq!(allocator.buffer_element_count(&indirect), Some(0));
    assert!(
        world
            .get::<CpuCompaction>(entity)
            .unwrap()
            .draws()
            .is_empty()
    );
}

#[test]
fn capacity_checks_scan_hierarchy_and_device_limits() {
    let limits = bevy::render::settings::WgpuLimits {
        max_buffer_size: 1 << 30,
        max_storage_buffer_binding_size: 1 << 30,
        max_compute_workgroups_per_dimension: 65535,
        ..default()
    };
    assert!(check_capacity(0, 2, &limits).is_ok());
    assert!(check_capacity(65537, 2, &limits).is_ok());
    assert!(check_capacity(CHUNK_SIZE.pow(3), 2, &limits).is_ok());
    assert_eq!(
        check_capacity(CHUNK_SIZE.pow(3) + 1, 2, &limits),
        Err(CornFieldError::BufferLimit)
    );
    assert_eq!(
        check_capacity(1, 0, &limits),
        Err(CornFieldError::BufferLimit)
    );
    let tiny = bevy::render::settings::WgpuLimits {
        max_storage_buffer_binding_size: 32,
        ..limits
    };
    assert_eq!(
        check_capacity(2, 2, &tiny),
        Err(CornFieldError::BufferLimit)
    );
    assert_eq!(dispatch_grid(65536, 65535), (65535, 2));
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
            .disable::<PipelinedRenderingPlugin>(),
    )
    .add_plugins(crate::CornRenderingPlugin);
    app.finish();
    app.cleanup();
    app.update();
    app
}

fn read(world: &World, buffer: &bevy::render::render_resource::Buffer) -> Vec<u8> {
    use bevy::render::{render_resource::*, renderer::RenderQueue};
    let device = world.resource::<RenderDevice>();
    let staging = device.create_buffer(&BufferDescriptor {
        label: Some("compaction test readback"),
        size: buffer.size(),
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    world.resource::<RenderQueue>().submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    staging
        .slice(..)
        .map_async(MapMode::Read, move |result| tx.send(result).unwrap());
    device.poll(PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let bytes = staging.slice(..).get_mapped_range().unwrap().to_vec();
    staging.unmap();
    bytes
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn gpu_prepass_matches_cpu_across_scan_boundaries_and_runs_once_per_frame() {
    use bevy::render::{
        render_resource::*,
        renderer::{FlushCommands, PendingCommandBuffers},
    };
    let mut app = gpu_app();
    let material = CornMaterial {
        lod_distances: vec![5., 15.],
        ..default()
    };
    let lods: Vec<_> = [6, 3, 3]
        .into_iter()
        .enumerate()
        .map(|(i, count)| CornLOD {
            index_count: count,
            index_offset: i * 6,
        })
        .collect();
    let world = app.sub_app_mut(RenderApp).world_mut();
    let entity = world.spawn_empty().id();
    let compaction = world.resource_scope(|world, mut allocator: Mut<CornResourceAllocator>| {
        let cache = world.resource::<CornPipelineCache>();
        let model = PreparedCornAsset {
            mesh: Handle::<Mesh>::default().id(),
            lod_info: lods.clone(),
            indirect_buffer: allocate(
                &mut allocator,
                CornBuffer {
                    usage: BufferUsages::COPY_SRC,
                    ..CornBuffer::from_data(
                        Box::new(
                            lods.iter()
                                .map(|lod| CornIndirect {
                                    index_count: lod.index_count as u32,
                                    first_index: lod.index_offset as u32,
                                    ..default()
                                })
                                .collect::<Vec<_>>(),
                        ),
                        size_of::<CornIndirect>() as u64,
                    )
                },
            ),
        };
        let cutoff_buffer = allocate(
            &mut allocator,
            CornBuffer::from_data(Box::new([5_f32, 15., f32::INFINITY]), 4),
        );
        let uniform_buffer = allocate(&mut allocator, CornBuffer::default());
        let prepared = PreparedCornMaterial {
            source: material.clone(),
            cutoff_buffer,
            uniform_buffer,
            bindgroup: bindgroup(&mut allocator, cache, CornLayout::DrawMaterial{textured: false}, vec![]),
            cutoff_count: 3,
            frustum_culling: true,
            debug_lod_colors: false,
            debug_instance_colors: false,
            wireframe: false,
            textured: false
        };
        GpuCompaction::new(&mut allocator, cache, entity, &model, &prepared)
    });
    world.entity_mut(entity).insert(compaction);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        app.update();
        let world = app.sub_app(RenderApp).world();
        let field = world.get::<GpuCompaction>(entity).unwrap();
        if field.pipelines.is_some_and(|ids| {
            ids.iter().all(|id| {
                world
                    .resource::<PipelineCache>()
                    .get_compute_pipeline(*id)
                    .is_some()
            })
        }) {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "compute pipelines did not compile"
        );
        std::thread::yield_now();
    }
    let world = app.sub_app_mut(RenderApp).world_mut();
    let view = CompactionView {
        world_from_field: Mat4::from_scale(Vec3::new(1., 2., 1.)),
        camera: Vec3::ZERO,
        planes: frustum_planes(Mat4::from_scale(Vec3::splat(0.05))),
        radius: 0.2,
    };
    for count in [0, 257, 65537, 2] {
        let instances: Vec<_> = (0..count)
            .map(|uuid| CornData {
                offset: Vec3::new((uuid % 30) as f32 + 0.25, 0., 0.),
                scale: 1.,
                rotation: Vec2::Y,
                uuid,
                enabled: u32::from(uuid % 7 != 0),
            })
            .collect();
        let (expected, mut expected_draws) = block_on(compact_with(
            &instances,
            view,
            &CompactionSettings::new(&material, &lods),
        ));
        for draw in &mut expected_draws {
            draw.first_index += 13;
            draw.base_vertex = 7;
        }
        world
            .resource_mut::<CornResourceAllocator>()
            .set_cpu_instances(entity, instances);
        for _ in 0..2 {
            let mut field = world.entity_mut(entity).take::<GpuCompaction>().unwrap();
            field.write_view(
                &mut world.resource_mut::<CornResourceAllocator>(),
                count,
                view,
                (13, 7),
            );
            let output_id = *field.compacted_buffer;
            let indirect_id = *field.indirect_buffer;
            world.entity_mut(entity).insert(field);
            world
                .run_system_once(CornResourceAllocator::prepare_buffers)
                .unwrap();
            world
                .run_system_once(CornResourceAllocator::prepare_bindgroups)
                .unwrap();
            let source = world
                .resource::<CornResourceAllocator>()
                .get_instances(entity)
                .unwrap()
                .buffer_id()
                .unwrap();
            world
                .resource_mut::<CornResourceAllocator>()
                .set_gpu_instances(entity, source, false);
            world
                .run_system_once(GpuCompaction::culling_prepass)
                .unwrap();
            assert!(!world.get::<GpuCompaction>(entity).unwrap().is_ready());
            world
                .resource_mut::<CornResourceAllocator>()
                .set_instances_written(entity);
            world
                .run_system_once(GpuCompaction::culling_prepass)
                .unwrap();
            assert!(world.get::<GpuCompaction>(entity).unwrap().is_ready());
            let commands = world.resource::<PendingCommandBuffers>().len();
            world
                .run_system_once(GpuCompaction::culling_prepass)
                .unwrap();
            assert_eq!(world.resource::<PendingCommandBuffers>().len(), commands);
            world
                .run_system_once(|mut flush: FlushCommands| flush.flush())
                .unwrap();
            let allocator = world.resource::<CornResourceAllocator>();
            let bytes = read(world, allocator.get_buffer(&output_id).unwrap());
            let actual: &[CornData] =
                bytemuck::cast_slice(&bytes[..expected.len() * CornData::BYTES as usize]);
            assert_eq!(
                actual, expected,
                "compacted instances, source count {count}"
            );
            let bytes = read(world, allocator.get_buffer(&indirect_id).unwrap());
            let actual: &[CornIndirect] = bytemuck::cast_slice(&bytes);
            assert_eq!(
                actual, expected_draws,
                "indirect arguments, source count {count}"
            );
        }
    }
    let field = world.get::<GpuCompaction>(entity).unwrap();
    let output = *field.compacted_buffer;
    let indirect = *field.indirect_buffer;
    let binding = *field.cull_bindgroup;
    world.entity_mut(entity).remove::<GpuCompaction>();
    world
        .run_system_once(CornResourceAllocator::prepare_buffers)
        .unwrap();
    let allocator = world.resource::<CornResourceAllocator>();
    assert!(!allocator.buffer_exists(&output));
    assert!(!allocator.buffer_exists(&indirect));
    assert!(!allocator.bindgroup_exists(binding));

    let instances = Arc::new(vec![CornData {
        offset: Vec3::X,
        scale: 1.,
        enabled: 1,
        ..default()
    }]);
    let (expected, _) = block_on(compact_with(
        &instances,
        view,
        &CompactionSettings::new(&material, &lods),
    ));
    let cpu = CpuCompaction::new(
        &mut world.resource_mut::<CornResourceAllocator>(),
        instances,
        view,
        &material,
        &lods,
        true,
    );
    let output = *cpu.compacted_buffer;
    world.spawn(cpu);
    world.run_system_once(CpuCompaction::update).unwrap();
    world
        .run_system_once(CornResourceAllocator::prepare_buffers)
        .unwrap();
    let buffer = world
        .resource::<CornResourceAllocator>()
        .get_buffer(&output)
        .unwrap();
    assert!(buffer.usage().contains(BufferUsages::VERTEX));
    let bytes = read(world, buffer);
    assert_eq!(bytemuck::cast_slice::<u8, CornData>(&bytes), expected);
}
