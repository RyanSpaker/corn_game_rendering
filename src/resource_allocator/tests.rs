use std::sync::{Arc, OnceLock};

use bevy::{
    ecs::system::RunSystemOnce,
    prelude::*,
    render::{
        mesh::{
            MeshMetadataFallbackBuffer,
            allocator::{MeshAllocator, MeshAllocatorSettings},
        },
        render_resource::*,
        renderer::{RenderDevice, RenderQueue, initialize_renderer},
        settings::{Backends, RenderResources, WgpuSettings},
    },
    tasks::block_on,
};

use super::*;
use crate::{mesh_binding::CornMeshUniforms, uniforms::CornData};

pub(super) fn instances(count: usize) -> Vec<CornData> {
    (0..count)
        .map(|uuid| CornData {
            uuid: uuid as u32,
            enabled: 1,
            scale: 1.,
            ..default()
        })
        .collect()
}

#[test]
fn data_implementations_report_bytes_and_clone_correctly() {
    let data: Box<dyn BufferData> = Box::new(vec![2_u32, 5, 8]);
    assert_eq!(data.len(), 12);
    assert_eq!(
        data.clone().as_bytes(),
        bytemuck::cast_slice::<_, u8>(&[2_u32, 5, 8])
    );
    let array: Box<dyn BufferData> = Box::new([2_u16, 3]);
    assert_eq!(array.len(), 4);
    assert_eq!(array.clone().as_bytes(), array.as_bytes());
    let shared = Arc::new(vec![7_u32, 8]);
    let data: Box<dyn BufferData> = Box::new(SharedBufferData(shared.clone()));
    let cloned = data.clone();
    assert_eq!(Arc::strong_count(&shared), 3);
    assert_eq!(cloned.len(), 8);
    assert_eq!(cloned.as_bytes(), data.as_bytes());
    assert!(BufferData::is_empty(&Vec::<u32>::new()));
}

#[test]
fn buffer_from_data_derives_count_and_updates_in_elements() {
    let mut buffer = CornBuffer::from_data(Box::new([1_u32, 2, 3]), 4);
    assert_eq!(buffer.element_count, Some(3));
    assert_eq!(buffer.logical_size(), Some(12));
    assert!(!buffer.is_ready());
    assert!(!buffer.update(Box::new([9_u32, 8])));
    assert_eq!(buffer.element_count, Some(2));
    assert_eq!(buffer.size(), Some(8));
    buffer.set_count(7);
    assert!(buffer.data.is_none());
    assert_eq!(buffer.logical_size(), Some(28));
    let empty = CornBuffer::from_data(Box::new(Vec::<u32>::new()), 4);
    assert_eq!(empty.element_count, Some(0));
    assert_eq!(empty.logical_size(), Some(0));
}

#[test]
#[should_panic(expected = "element_size must be positive")]
fn zero_element_size_is_rejected() {
    CornBuffer::from_data(Box::new([0_u32]), 0);
}

#[test]
#[should_panic(expected = "whole elements")]
fn partial_elements_are_rejected() {
    CornBuffer::from_data(Box::new([0_u8; 3]), 2);
}

#[test]
#[should_panic(expected = "buffer size overflow")]
fn overflowing_buffer_size_is_rejected() {
    CornBuffer {
        element_size: 8,
        element_count: Some(u64::MAX),
        ..default()
    }
    .logical_size();
}

#[test]
fn descriptor_compatibility_and_reservation() {
    let mut allocator = CornResourceAllocator::default();
    let reserved = allocator.reserve_buffer();
    assert!(!allocator.buffer_exists(&reserved));
    allocator.insert_buffer(
        reserved,
        CornBufferDesc::Data {
            label: Some("data"),
            data: Box::new([3_u32]),
            element_size: 4,
            usage: BufferUsages::UNIFORM,
        },
    );
    assert!(allocator.buffer_exists(&reserved));
    assert_eq!(allocator.buffer_size(&reserved), Some(4));
    assert!(!allocator.buffer_ready(&reserved));
    assert!(allocator.get_buffer(&reserved).is_none());
    assert!(allocator.get_buffer_handle(&999).is_none());
    allocator.insert_buffer(
        100,
        CornBufferDesc::Blank {
            label: None,
            element_count: 6,
            element_size: 4,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        },
    );
    assert!(allocator.reserve_buffer() > 100);
    allocator.deallocate_buffer(&reserved);
    assert!(!allocator.buffer_exists(&reserved));
    assert_eq!(allocator.buffer_size(&reserved), None);
}

#[test]
fn last_handle_drop_and_reacquisition_are_safe() {
    let mut allocator = CornResourceAllocator::default();
    let id = allocator.allocate_buffer(CornBuffer::default());
    let handle = allocator.get_buffer_handle(&id).unwrap();
    let clone = handle.clone();
    assert_eq!(*handle, id);
    drop(handle);
    allocator.collect_dropped();
    assert!(allocator.buffer_exists(&id));
    drop(clone);
    let revived = allocator.get_buffer_handle(&id).unwrap();
    allocator.collect_dropped();
    assert!(allocator.buffer_exists(&id));
    drop(revived);
    allocator.collect_dropped();
    assert!(!allocator.buffer_exists(&id));
    assert!(allocator.reserve_buffer() > id);
    // Dropping a handle after the allocator was destroyed must not panic.
    let id = allocator.allocate_buffer(CornBuffer::default());
    let handle = allocator.get_buffer_handle(&id).unwrap();
    drop(allocator);
    drop(handle);
}

#[test]
fn dependent_counts_follow_cpu_gpu_and_removal() {
    let entity = World::new().spawn_empty().id();
    let mut allocator = CornResourceAllocator::default();
    let dependent = allocator.allocate_buffer(CornBuffer {
        element_size: 16,
        instance_count_dep: Some(entity),
        ..default()
    });
    assert_eq!(allocator.buffer_element_count(&dependent), None);
    allocator.set_cpu_instances(entity, instances(5));
    assert_eq!(allocator.buffer_element_count(&dependent), Some(5));
    assert_eq!(allocator.buffer_size(&dependent), Some(80));
    allocator.set_cpu_instances(entity, instances(2));
    assert_eq!(allocator.buffer_element_count(&dependent), Some(2));
    allocator.set_instance_store(entity, true);
    assert_eq!(allocator.instance_count(entity), Some(2));
    let source = allocator
        .get_instances(entity)
        .unwrap()
        .buffer_id()
        .unwrap();
    allocator.update_buffer_data(&source, Box::new(instances(7)));
    assert_eq!(allocator.buffer_element_count(&dependent), Some(7));
    allocator.set_instance_store(entity, false);
    assert_eq!(allocator.buffer_element_count(&dependent), Some(7));
    allocator.deallocate_instances(entity);
    assert_eq!(allocator.buffer_element_count(&dependent), None);
    assert!(!allocator.buffer_exists(&source));
    allocator.set_cpu_instances(entity, instances(0));
    assert_eq!(allocator.buffer_element_count(&dependent), Some(0));
}

#[test]
fn dependency_can_be_retargeted_replaced_and_detached() {
    let mut world = World::new();
    let a = world.spawn_empty().id();
    let b = world.spawn_empty().id();
    let mut allocator = CornResourceAllocator::default();
    allocator.set_cpu_instances(a, instances(3));
    allocator.set_cpu_instances(b, instances(6));
    let id = allocator.allocate_buffer(CornBuffer {
        instance_count_dep: Some(a),
        ..default()
    });
    allocator.set_buffer_instance_dependency(&id, b);
    allocator.set_cpu_instances(a, instances(9));
    assert_eq!(allocator.buffer_element_count(&id), Some(6));
    allocator.update_buffer_data(&id, Box::new([1_u8; 2]));
    assert_eq!(allocator.buffer_element_count(&id), Some(6));
    allocator.insert_buffer(
        id,
        CornBuffer {
            instance_count_dep: Some(a),
            ..default()
        },
    );
    allocator.set_cpu_instances(b, instances(11));
    assert_eq!(allocator.buffer_element_count(&id), Some(9));
    allocator.set_buffer_count(&id, 4);
    allocator.set_cpu_instances(a, instances(12));
    assert_eq!(allocator.buffer_element_count(&id), Some(4));
    allocator.deallocate_buffer(&id);
    allocator.set_cpu_instances(a, instances(1));
}

#[test]
fn cpu_upload_initializes_reserved_gpu_storage_and_reuses_id() {
    let entity = World::new().spawn_empty().id();
    let mut allocator = CornResourceAllocator::default();
    allocator.set_instance_store(entity, true);
    let id = allocator
        .get_instances(entity)
        .unwrap()
        .buffer_id()
        .unwrap();
    assert!(!allocator.buffer_exists(&id));
    allocator.set_cpu_instances(entity, instances(3));
    assert_eq!(
        allocator.get_instances(entity).unwrap().buffer_id(),
        Some(id)
    );
    assert!(allocator.buffer_exists(&id));
    assert_eq!(allocator.instance_count(entity), Some(3));
    allocator.set_cpu_instances(entity, instances(4));
    assert_eq!(allocator.instance_count(entity), Some(4));
    allocator.set_gpu_instances(entity, id, false);
    assert!(allocator.buffer_exists(&id));
    allocator.set_instance_store(entity, false);
    allocator.set_instances_written(entity);
    allocator.set_instance_store(entity, true);
    assert!(matches!(
        allocator.get_instances(entity),
        Some(CornInstanceData::Gpu(_, true))
    ));
}

// These tests use an actual headless GPU, including software Vulkan. Run with:
// cargo test --lib resource_allocator -- --ignored --test-threads=1
pub(super) fn gpu_world() -> World {
    static GPU: OnceLock<RenderResources> = OnceLock::new();
    let gpu = GPU.get_or_init(|| {
        block_on(initialize_renderer(
            Backends::VULKAN,
            None,
            &WgpuSettings::default(),
        ))
    });
    let mut world = World::new();
    world.insert_resource(gpu.0.clone());
    world.insert_resource(gpu.1.clone());
    world.insert_resource(gpu.3.clone());
    world.init_resource::<CornResourceAllocator>();
    world.init_resource::<CornMeshUniforms>();
    world.init_resource::<bevy::render::render_asset::RenderAssets<bevy::render::texture::GpuImage>>();
    world.init_resource::<MeshAllocatorSettings>();
    world.init_resource::<MeshAllocator>();
    world.insert_resource(MeshMetadataFallbackBuffer {
        slab_id: default(),
        buffer: gpu.0.create_buffer(&BufferDescriptor {
            label: None,
            size: 16,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        }),
    });
    world
}
pub(super) fn prepare(world: &mut World) {
    world
        .run_system_once(CornResourceAllocator::prepare_buffers)
        .unwrap();
    world
        .run_system_once(CornResourceAllocator::prepare_bindgroups)
        .unwrap();
}
pub(super) fn layout(world: &World) -> BindGroupLayout {
    world.resource::<RenderDevice>().create_bind_group_layout(
        Some("allocator tests"),
        &[BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    )
}
pub(super) fn read(world: &World, source: &Buffer) -> Vec<u8> {
    let device = world.resource::<RenderDevice>();
    let queue = world.resource::<RenderQueue>();
    let staging = device.create_buffer(&BufferDescriptor {
        label: None,
        size: source.size(),
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(source, 0, &staging, 0, source.size());
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    staging.slice(..).map_async(MapMode::Read, move |result| {
        tx.send(result).unwrap();
    });
    device.poll(PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let bytes = staging.slice(..).get_mapped_range().unwrap().to_vec();
    staging.unmap();
    bytes
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn gpu_upload_resize_and_conservative_capacity() {
    let mut world = gpu_world();
    let id = world
        .resource_mut::<CornResourceAllocator>()
        .allocate_buffer(CornBuffer {
            conservative: true,
            ..CornBuffer::from_data(Box::new([1_u32, 2, 3, 4]), 4)
        });
    prepare(&mut world);
    let original = world
        .resource::<CornResourceAllocator>()
        .get_buffer(&id)
        .unwrap()
        .clone();
    assert_eq!(
        read(&world, &original),
        bytemuck::cast_slice::<_, u8>(&[1_u32, 2, 3, 4])
    );
    assert!(
        !world
            .resource_mut::<CornResourceAllocator>()
            .update_buffer_data(&id, Box::new([8_u32, 9]))
    );
    prepare(&mut world);
    let allocator = world.resource::<CornResourceAllocator>();
    assert_eq!(allocator.buffer_element_count(&id), Some(2));
    assert_eq!(allocator.buffer_size(&id), Some(16));
    assert_eq!(allocator.get_buffer(&id).unwrap().id(), original.id());
    assert_eq!(
        &read(&world, &original)[..8],
        bytemuck::cast_slice::<_, u8>(&[8_u32, 9])
    );
    assert!(
        !world
            .resource_mut::<CornResourceAllocator>()
            .set_buffer_count(&id, 4)
    );
    assert!(
        world
            .resource_mut::<CornResourceAllocator>()
            .set_buffer_count(&id, 5)
    );
    prepare(&mut world);
    assert_ne!(
        world
            .resource::<CornResourceAllocator>()
            .get_buffer(&id)
            .unwrap()
            .id(),
        original.id()
    );
    let exact = world
        .resource_mut::<CornResourceAllocator>()
        .allocate_buffer(CornBuffer::from_data(Box::new([1_u32; 4]), 4));
    prepare(&mut world);
    assert!(
        world
            .resource_mut::<CornResourceAllocator>()
            .set_buffer_count(&exact, 2)
    );
    prepare(&mut world);
    assert_eq!(
        world
            .resource::<CornResourceAllocator>()
            .buffer_size(&exact),
        Some(8)
    );
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn gpu_raw_buffer_upload_alignment_and_empty_buffers() {
    let mut world = gpu_world();
    let raw = world
        .resource::<RenderDevice>()
        .create_buffer(&BufferDescriptor {
            label: None,
            size: 16,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
    let raw_id = raw.id();
    let wrapped = CornBuffer::from_buffer(raw, 4);
    assert_eq!(wrapped.element_count, Some(4));
    let id = world
        .resource_mut::<CornResourceAllocator>()
        .allocate_buffer(wrapped);
    prepare(&mut world);
    assert_eq!(
        world
            .resource::<CornResourceAllocator>()
            .get_buffer(&id)
            .unwrap()
            .id(),
        raw_id
    );
    assert!(
        world
            .resource_mut::<CornResourceAllocator>()
            .update_buffer_data(&id, Box::new([1_u32; 4]))
    );
    prepare(&mut world);
    assert_ne!(
        world
            .resource::<CornResourceAllocator>()
            .get_buffer(&id)
            .unwrap()
            .id(),
        raw_id
    );
    let bytes = world
        .resource_mut::<CornResourceAllocator>()
        .allocate_buffer(CornBuffer::from_data(Box::new([1_u8, 2, 3]), 1));
    let empty = world
        .resource_mut::<CornResourceAllocator>()
        .allocate_buffer(CornBuffer::from_data(Box::new(Vec::<u32>::new()), 4));
    prepare(&mut world);
    world
        .resource_mut::<CornResourceAllocator>()
        .update_buffer_data(&bytes, Box::new([7_u8, 8, 9]));
    prepare(&mut world);
    let allocator = world.resource::<CornResourceAllocator>();
    assert_eq!(
        read(&world, allocator.get_buffer(&bytes).unwrap()),
        [7, 8, 9, 0]
    );
    assert!(allocator.buffer_ready(&empty));
    assert_eq!(allocator.buffer_element_count(&empty), Some(0));
    assert_eq!(allocator.buffer_size(&empty), Some(4));
    let mapped = world
        .resource_mut::<CornResourceAllocator>()
        .allocate_buffer(CornBuffer {
            element_size: 4,
            mac: true,
            ..default()
        });
    prepare(&mut world);
    let buffer = world
        .resource::<CornResourceAllocator>()
        .get_buffer(&mapped)
        .unwrap();
    buffer
        .slice(..)
        .get_mapped_range_mut()
        .unwrap()
        .copy_from_slice(bytemuck::bytes_of(&42_u32));
    buffer.unmap();
    assert_eq!(read(&world, buffer), bytemuck::bytes_of(&42_u32));
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn gpu_bindgroups_wait_rebuild_and_follow_instance_storage() {
    let mut world = gpu_world();
    let layout = layout(&world);
    let entity = world.spawn_empty().id();
    let (source, group) = {
        let mut allocator = world.resource_mut::<CornResourceAllocator>();
        let source = allocator.reserve_buffer();
        let group = allocator.allocate_bindgroup(CornBindGroupDesc::new(
            None,
            layout.clone(),
            vec![(0, CornBindGroupResource::ManagedBuffer(source))],
        ));
        (source, group)
    };
    prepare(&mut world);
    assert!(
        world
            .resource::<CornResourceAllocator>()
            .get_bindgroup(group)
            .is_none()
    );
    world
        .resource_mut::<CornResourceAllocator>()
        .insert_buffer(source, CornBuffer::from_data(Box::new([1_u32; 4]), 4));
    prepare(&mut world);
    let first = world
        .resource::<CornResourceAllocator>()
        .get_bindgroup(group)
        .unwrap()
        .id();
    world
        .resource_mut::<CornResourceAllocator>()
        .update_buffer_data(&source, Box::new([2_u32; 4]));
    prepare(&mut world);
    assert_eq!(
        world
            .resource::<CornResourceAllocator>()
            .get_bindgroup(group)
            .unwrap()
            .id(),
        first
    );
    world
        .resource_mut::<CornResourceAllocator>()
        .update_buffer_data(&source, Box::new([3_u32; 8]));
    prepare(&mut world);
    assert_ne!(
        world
            .resource::<CornResourceAllocator>()
            .get_bindgroup(group)
            .unwrap()
            .id(),
        first
    );
    let instance_group = {
        let mut allocator = world.resource_mut::<CornResourceAllocator>();
        allocator.set_cpu_instances(entity, instances(3));
        allocator.allocate_bindgroup(CornBindGroupDesc::new(
            None,
            layout,
            vec![(0, CornBindGroupResource::InstanceData(entity))],
        ))
    };
    prepare(&mut world);
    assert!(
        world
            .resource::<CornResourceAllocator>()
            .get_bindgroup(instance_group)
            .is_none()
    );
    world
        .resource_mut::<CornResourceAllocator>()
        .set_instance_store(entity, true);
    prepare(&mut world);
    let first = world
        .resource::<CornResourceAllocator>()
        .get_bindgroup(instance_group)
        .unwrap()
        .id();
    world
        .resource_mut::<CornResourceAllocator>()
        .set_cpu_instances(entity, instances(5));
    prepare(&mut world);
    assert_ne!(
        world
            .resource::<CornResourceAllocator>()
            .get_bindgroup(instance_group)
            .unwrap()
            .id(),
        first
    );
    world
        .resource_mut::<CornResourceAllocator>()
        .set_instance_store(entity, false);
    prepare(&mut world);
    assert!(
        world
            .resource::<CornResourceAllocator>()
            .bindgroup_exists(instance_group)
    );
    assert!(
        world
            .resource::<CornResourceAllocator>()
            .get_bindgroup(instance_group)
            .is_none()
    );
    world
        .resource_mut::<CornResourceAllocator>()
        .set_instance_store(entity, true);
    prepare(&mut world);
    assert!(
        world
            .resource::<CornResourceAllocator>()
            .get_bindgroup(instance_group)
            .is_some()
    );
    world
        .resource_mut::<CornResourceAllocator>()
        .deallocate_buffer(&source);
    assert!(
        !world
            .resource::<CornResourceAllocator>()
            .bindgroup_exists(group)
    );
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn gpu_dependent_conservative_buffer_keeps_bindgroup_on_shrink() {
    let mut world = gpu_world();
    let entity = world.spawn_empty().id();
    let layout = layout(&world);
    let (buffer, group) = {
        let mut allocator = world.resource_mut::<CornResourceAllocator>();
        let buffer = allocator.allocate_buffer(CornBuffer {
            element_size: 16,
            instance_count_dep: Some(entity),
            conservative: true,
            ..default()
        });
        let group = allocator.allocate_bindgroup(CornBindGroupDesc::new(
            None,
            layout,
            vec![(0, CornBindGroupResource::ManagedBuffer(buffer))],
        ));
        (buffer, group)
    };
    prepare(&mut world);
    assert!(
        !world
            .resource::<CornResourceAllocator>()
            .buffer_ready(&buffer)
    );
    world
        .resource_mut::<CornResourceAllocator>()
        .set_cpu_instances(entity, instances(8));
    prepare(&mut world);
    let first = world
        .resource::<CornResourceAllocator>()
        .get_bindgroup(group)
        .unwrap()
        .id();
    world
        .resource_mut::<CornResourceAllocator>()
        .set_cpu_instances(entity, instances(2));
    prepare(&mut world);
    let allocator = world.resource::<CornResourceAllocator>();
    assert_eq!(allocator.buffer_element_count(&buffer), Some(2));
    assert_eq!(allocator.buffer_size(&buffer), Some(128));
    assert_eq!(allocator.get_bindgroup(group).unwrap().id(), first);
    world
        .resource_mut::<CornResourceAllocator>()
        .set_cpu_instances(entity, instances(9));
    prepare(&mut world);
    assert_ne!(
        world
            .resource::<CornResourceAllocator>()
            .get_bindgroup(group)
            .unwrap()
            .id(),
        first
    );
    world
        .resource_mut::<CornResourceAllocator>()
        .deallocate_instances(entity);
    prepare(&mut world);
    assert!(
        world
            .resource::<CornResourceAllocator>()
            .get_bindgroup(group)
            .is_none()
    );
    world
        .resource_mut::<CornResourceAllocator>()
        .set_cpu_instances(entity, instances(1));
    prepare(&mut world);
    assert!(
        world
            .resource::<CornResourceAllocator>()
            .get_bindgroup(group)
            .is_some()
    );
}

#[test]
fn count_dependencies_propagate_through_instance_sources() {
    let mut world = World::new();
    let a = world.spawn_empty().id();
    let b = world.spawn_empty().id();
    let mut allocator = CornResourceAllocator::default();
    allocator.set_cpu_instances(a, instances(3));
    let source = allocator.allocate_buffer(CornBuffer {
        element_size: CornData::BYTES,
        instance_count_dep: Some(a),
        ..default()
    });
    allocator.set_gpu_instances(b, source, false);
    let dependent = allocator.allocate_buffer(CornBuffer {
        element_size: 16,
        instance_count_dep: Some(b),
        ..default()
    });
    assert_eq!(allocator.instance_count(b), Some(3));
    allocator.set_cpu_instances(a, instances(6));
    assert_eq!(allocator.instance_count(b), Some(6));
    assert_eq!(allocator.buffer_element_count(&dependent), Some(6));
    allocator.deallocate_instances(a);
    assert_eq!(allocator.instance_count(b), None);
    assert_eq!(allocator.buffer_element_count(&dependent), None);
}

#[test]
fn rounded_instance_dependencies_follow_workgroup_boundaries() {
    let entity = World::new().spawn_empty().id();
    let mut allocator = CornResourceAllocator::default();
    let prefixes = allocator.allocate_buffer(CornBuffer {
        element_size: 12,
        instance_count_dep: Some(entity),
        instance_count_divisor: 256,
        ..default()
    });
    let parents = allocator.allocate_buffer(CornBuffer {
        element_size: 12,
        instance_count_dep: Some(entity),
        instance_count_divisor: 65536,
        ..default()
    });
    assert_eq!(allocator.buffer_element_count(&prefixes), None);
    for (count, chunks, groups) in [(0, 0, 0), (256, 1, 1), (257, 2, 1), (65537, 257, 2)] {
        allocator.queue_gpu_instances(entity, count);
        assert_eq!(allocator.buffer_element_count(&prefixes), Some(chunks));
        assert_eq!(allocator.buffer_element_count(&parents), Some(groups));
    }
    allocator.update_buffer_data(&prefixes, Box::new([1_u32; 6]));
    assert_eq!(allocator.buffer_element_count(&prefixes), Some(257));
    allocator.deallocate_instances(entity);
    assert_eq!(allocator.buffer_element_count(&prefixes), None);
    allocator.set_cpu_instances(entity, instances(257));
    assert_eq!(allocator.buffer_element_count(&prefixes), Some(2));
    allocator.set_buffer_count(&prefixes, 7);
    allocator.set_cpu_instances(entity, instances(2));
    assert_eq!(allocator.buffer_element_count(&prefixes), Some(7));
    allocator.set_buffer_instance_dependency(&prefixes, entity);
    assert_eq!(allocator.buffer_element_count(&prefixes), Some(1));
}

#[test]
#[should_panic(expected = "cyclic instance count dependency")]
fn count_dependencies_cannot_cycle_through_existing_instances() {
    let entity = World::new().spawn_empty().id();
    let mut allocator = CornResourceAllocator::default();
    let source = allocator.queue_gpu_instances(entity, 3);
    allocator.set_buffer_instance_dependency(&source, entity);
}

#[test]
#[should_panic(expected = "cyclic instance count dependency")]
fn setting_an_instance_source_cannot_create_a_count_cycle() {
    let entity = World::new().spawn_empty().id();
    let mut allocator = CornResourceAllocator::default();
    let source = allocator.allocate_buffer(CornBuffer {
        element_size: CornData::BYTES,
        instance_count_dep: Some(entity),
        ..default()
    });
    allocator.set_gpu_instances(entity, source, false);
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn gpu_manually_resolved_counts_wake_waiting_bindgroups() {
    let mut world = gpu_world();
    let layout = layout(&world);
    for upload in [false, true] {
        let (buffer, group) = {
            let mut allocator = world.resource_mut::<CornResourceAllocator>();
            let buffer = allocator.allocate_buffer(CornBuffer {
                element_size: 4,
                element_count: None,
                ..default()
            });
            let group = allocator.allocate_bindgroup(CornBindGroupDesc::new(
                None,
                layout.clone(),
                vec![(0, CornBindGroupResource::ManagedBuffer(buffer))],
            ));
            (buffer, group)
        };
        prepare(&mut world);
        assert!(
            world
                .resource::<CornResourceAllocator>()
                .get_bindgroup(group)
                .is_none()
        );
        if upload {
            world
                .resource_mut::<CornResourceAllocator>()
                .update_buffer_data(&buffer, Box::new([1_u32; 4]));
        } else {
            world
                .resource_mut::<CornResourceAllocator>()
                .set_buffer_count(&buffer, 4);
        }
        prepare(&mut world);
        assert!(
            world
                .resource::<CornResourceAllocator>()
                .get_bindgroup(group)
                .is_some()
        );
    }
}
