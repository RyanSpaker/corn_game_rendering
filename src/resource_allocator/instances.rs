use std::sync::Arc;

use bevy::{
    platform::collections::{HashMap, HashSet},
    prelude::*,
    render::{
        render_resource::*,
        renderer::{RenderDevice, RenderQueue},
    },
    tasks::{Task, futures::check_ready},
};
use crossbeam_channel::{Receiver, Sender};

use super::{BufferData, CornBuffer, CornResourceAllocator, CornResourceId, SharedBufferData};
use crate::uniforms::CornData;

pub trait CpuCornData {
    type BD: BufferData + 'static;
    fn as_buffer_data(self) -> Box<Self::BD>;
    fn as_cpu_data(self) -> Arc<Vec<CornData>>;
}
impl CpuCornData for Vec<CornData> {
    type BD = Self;
    fn as_buffer_data(self) -> Box<Self::BD> {
        Box::new(self)
    }
    fn as_cpu_data(self) -> Arc<Vec<CornData>> {
        Arc::new(self)
    }
}
impl CpuCornData for Arc<Vec<CornData>> {
    type BD = SharedBufferData<CornData>;
    fn as_buffer_data(self) -> Box<Self::BD> {
        Box::new(SharedBufferData(self))
    }
    fn as_cpu_data(self) -> Arc<Vec<CornData>> {
        self
    }
}

/// The data of an instance buffer.
#[derive(Clone, Debug)]
pub enum CornInstanceData {
    /// Data will stored on the cpu, but has not been uploaded yet.
    AwaitingCpu,
    /// Data stored on the cpu as a vec
    Cpu(Arc<Vec<CornData>>),
    /// Data stored on the gpu as a buffer, and whether the data is written yet
    Gpu(CornResourceId, bool),
    /// Data awaiting a readback to the cpu, and whether the data is ready for readback (in the case of gpu generation).
    Readback(CornResourceId, bool),
}
impl CornInstanceData {
    /// Returns whether the data is configured for gpu storing.
    pub fn is_gpu_store(&self) -> bool {
        match self {
            Self::Cpu(_) | Self::Readback(_, _) | Self::AwaitingCpu => false,
            Self::Gpu(_, _) => true,
        }
    }
    /// Returns the buffer used for instances, if gpu storing is in use.
    pub fn buffer_id(&self) -> Option<CornResourceId> {
        match self {
            Self::Gpu(buffer, _) => Some(*buffer),
            _ => None,
        }
    }
    /// Returns the cpu data used for instances, if cpu storing is in use.
    pub fn cpu_data(&self) -> Option<&Arc<Vec<CornData>>> {
        match self {
            Self::Cpu(data) => Some(data),
            _ => None,
        }
    }
    /// Sets the written boolean on the instance data
    pub fn set_gpu_written(&mut self, is_written: bool) {
        match self {
            Self::Gpu(_, written) | Self::Readback(_, written) => *written = is_written,
            _ => {}
        }
    }
    /// Sets the written boolean on the instance data
    pub fn set_gpu_buffer(&mut self, buffer: CornResourceId) {
        match self {
            Self::Gpu(stored, _) => *stored = buffer,
            _ => {}
        }
    }
    /// Sets the cpu data, returns a stale buffer if it was reading back
    pub fn set_cpu_data(&mut self, data: Arc<Vec<CornData>>) -> Option<CornResourceId> {
        let buffer = match self {
            Self::Readback(buffer, _) => Some(*buffer),
            _ => None,
        };
        *self = Self::Cpu(data);
        buffer
    }
    /// returns the readback buffer if applicable
    pub fn get_readback_buffer(&mut self) -> Option<CornResourceId> {
        match self {
            Self::Readback(buffer, _) => Some(*buffer),
            _ => None,
        }
    }
}

struct ReadbackResult {
    entity: Entity,
    revision: u64,
    data: Result<Vec<CornData>, String>,
}

pub(super) struct CornInstances {
    pub(super) entries: HashMap<Entity, CornInstanceData>,
    buffer_entities: HashMap<CornResourceId, HashSet<Entity>>,
    tasks: HashMap<Entity, (u64, Task<Vec<CornData>>)>,
    readbacks: HashSet<Entity>,
    in_flight: HashMap<Entity, u64>,
    revisions: HashMap<Entity, u64>,
    next_revision: u64,
    cpu_receiver: Receiver<ReadbackResult>,
    cpu_sender: Sender<ReadbackResult>,
}
impl Default for CornInstances {
    fn default() -> Self {
        let (cpu_sender, cpu_receiver) = crossbeam_channel::unbounded();
        Self {
            cpu_receiver,
            cpu_sender,
            entries: default(),
            buffer_entities: default(),
            tasks: default(),
            readbacks: default(),
            in_flight: default(),
            revisions: default(),
            next_revision: 0,
        }
    }
}
impl CornInstanceData {
    pub(super) fn source_buffer(&self) -> Option<CornResourceId> {
        match self {
            Self::Gpu(id, _) | Self::Readback(id, _) => Some(*id),
            _ => None,
        }
    }
}
impl CornInstances {
    fn revise(&mut self, entity: Entity) -> u64 {
        self.next_revision = self
            .next_revision
            .checked_add(1)
            .expect("instance revision exhausted");
        self.revisions.insert(entity, self.next_revision);
        self.in_flight.remove(&entity);
        self.readbacks.remove(&entity);
        self.next_revision
    }
    pub(super) fn has_in_flight_readbacks(&self) -> bool {
        !self.in_flight.is_empty()
    }
    fn refresh_readback(&mut self, entity: Entity) {
        if matches!(
            self.entries.get(&entity),
            Some(CornInstanceData::Readback(_, true))
        ) {
            self.revise(entity);
            self.readbacks.insert(entity);
        }
    }
}
impl CornResourceAllocator {
    pub fn get_instances(&self, entity: Entity) -> Option<&CornInstanceData> {
        self.instances.entries.get(&entity)
    }

    /// Counts logical instances, including GPU destinations still awaiting generation.
    pub fn instance_count(&self, entity: Entity) -> Option<u64> {
        match self.instances.entries.get(&entity)? {
            CornInstanceData::Cpu(data) => Some(data.len() as u64),
            CornInstanceData::AwaitingCpu => None,
            data => {
                let size = self
                    .buffers
                    .entries
                    .get(&data.source_buffer()?)?
                    .logical_size()?;
                assert!(
                    size.is_multiple_of(CornData::BYTES),
                    "instance buffer contains partial instances"
                );
                Some(size / CornData::BYTES)
            }
        }
    }
    fn instance_count_changed(&mut self, entity: Entity) {
        let mut pending = vec![entity];
        while let Some(entity) = pending.pop() {
            let count = self.instance_count(entity);
            let changed = self
                .buffers
                .update_instance_count(entity, count, &mut self.bindgroups);
            for (buffer, invalidated) in changed {
                let entities: Vec<_> = self
                    .instances
                    .buffer_entities
                    .get(&buffer)
                    .into_iter()
                    .flatten()
                    .copied()
                    .collect();
                for entity in entities {
                    if invalidated {
                        self.bindgroups.invalidate_instance(entity);
                    }
                    self.instances.refresh_readback(entity);
                    pending.push(entity);
                }
            }
        }
    }
    pub(super) fn instances_buffer_changed(&mut self, id: CornResourceId, invalidate: bool) {
        let entities: Vec<_> = self
            .instances
            .buffer_entities
            .get(&id)
            .into_iter()
            .flatten()
            .copied()
            .collect();
        for entity in entities {
            self.instances.refresh_readback(entity);
            if invalidate {
                self.bindgroups.invalidate_instance(entity);
            }
            self.instance_count_changed(entity);
        }
    }
    fn replace_instances(&mut self, entity: Entity, data: CornInstanceData) {
        self.instances.revise(entity);
        self.instances.tasks.remove(&entity);
        let old = self.instances.entries.insert(entity, data);
        let current = &self.instances.entries[&entity];
        let buffer = current.source_buffer();
        let old_buffer = old.as_ref().and_then(CornInstanceData::source_buffer);
        let binding_changed =
            old.as_ref().and_then(CornInstanceData::buffer_id) != current.buffer_id();
        if let Some(old_buffer) = old_buffer
            && let Some(entities) = self.instances.buffer_entities.get_mut(&old_buffer)
        {
            entities.remove(&entity);
            if entities.is_empty() {
                self.instances.buffer_entities.remove(&old_buffer);
            }
        }
        if let Some(buffer) = buffer {
            self.instances
                .buffer_entities
                .entry(buffer)
                .or_default()
                .insert(entity);
        }
        if matches!(current, CornInstanceData::Readback(_, true)) {
            self.instances.readbacks.insert(entity);
        }
        if binding_changed {
            self.bindgroups.invalidate_instance(entity);
        }
        if let Some(old_buffer) = old_buffer.filter(|old| Some(*old) != buffer) {
            // Another entity can explicitly share the same instance buffer.
            if !self.instances.buffer_entities.contains_key(&old_buffer) {
                self.deallocate_buffer(&old_buffer);
            }
        }
        self.instance_count_changed(entity);
    }
    pub fn set_cpu_instances(&mut self, entity: Entity, data: impl CpuCornData) {
        let data = data.as_cpu_data();
        if let Some(buffer) = self
            .instances
            .entries
            .get(&entity)
            .and_then(CornInstanceData::buffer_id)
        {
            if self.buffer_exists(&buffer) {
                self.update_buffer_data(&buffer, Box::new(SharedBufferData(data)));
            } else {
                self.insert_buffer(buffer, Self::instance_buffer(data));
            }
            self.replace_instances(entity, CornInstanceData::Gpu(buffer, true));
        } else {
            self.replace_instances(entity, CornInstanceData::Cpu(data));
        }
    }
    fn instance_buffer(data: Arc<Vec<CornData>>) -> CornBuffer {
        CornBuffer {
            label: Some("corn::instances"),
            usage: BufferUsages::STORAGE
                | BufferUsages::VERTEX
                | BufferUsages::COPY_SRC
                | BufferUsages::COPY_DST,
            ..CornBuffer::from_data(Box::new(SharedBufferData(data)), CornData::BYTES)
        }
    }
    pub fn set_gpu_instances(&mut self, entity: Entity, buffer: CornResourceId, is_written: bool) {
        assert!(
            self.buffer_exists(&buffer),
            "instance buffer ID does not exist"
        );
        let mut source = buffer;
        while let Some(dependency) = self
            .buffers
            .entries
            .get(&source)
            .and_then(|buffer| buffer.instance_count_dep)
        {
            assert_ne!(dependency, entity, "cyclic instance count dependency");
            let Some(next) = self
                .get_instances(dependency)
                .and_then(CornInstanceData::source_buffer)
            else {
                break;
            };
            source = next;
        }
        let cpu_store = self
            .instances
            .entries
            .get(&entity)
            .is_some_and(|data| !data.is_gpu_store());
        self.replace_instances(
            entity,
            if cpu_store {
                CornInstanceData::Readback(buffer, is_written)
            } else {
                CornInstanceData::Gpu(buffer, is_written)
            },
        );
    }
    pub fn queue_gpu_instances(&mut self, entity: Entity, instance_count: u32) -> CornResourceId {
        let buffer = self.allocate_buffer(CornBuffer {
            label: Some("corn::instances"),
            usage: BufferUsages::STORAGE
                | BufferUsages::VERTEX
                | BufferUsages::COPY_SRC
                | BufferUsages::COPY_DST,
            element_size: CornData::BYTES,
            element_count: Some(u64::from(instance_count)),
            ..default()
        });
        self.set_gpu_instances(entity, buffer, false);
        buffer
    }
    pub fn set_instances_written(&mut self, entity: Entity) {
        let Some(instances) = self.instances.entries.get_mut(&entity) else {
            return;
        };
        instances.set_gpu_written(true);
        if matches!(instances, CornInstanceData::Readback(_, _))
            && !self.instances.in_flight.contains_key(&entity)
        {
            self.instances.readbacks.insert(entity);
        }
    }
    pub fn set_instance_store(&mut self, entity: Entity, gpu_store: bool) {
        let old = self.instances.entries.get(&entity).cloned();
        if old
            .as_ref()
            .is_some_and(|data| data.is_gpu_store() == gpu_store)
        {
            return;
        }
        let data = match (old, gpu_store) {
            (Some(CornInstanceData::Gpu(buffer, written)), false) => {
                CornInstanceData::Readback(buffer, written)
            }
            (Some(CornInstanceData::Readback(buffer, written)), true) => {
                CornInstanceData::Gpu(buffer, written)
            }
            (Some(CornInstanceData::Cpu(data)), true) => {
                let buffer = self.allocate_buffer(Self::instance_buffer(data));
                CornInstanceData::Gpu(buffer, true)
            }
            (_, true) => CornInstanceData::Gpu(self.reserve_buffer(), false),
            (_, false) => CornInstanceData::AwaitingCpu,
        };
        self.replace_instances(entity, data);
    }
    /// Releases instance storage and cancels pending uploads/readbacks for the entity.
    pub fn deallocate_instances(&mut self, entity: Entity) {
        self.replace_instances(entity, CornInstanceData::AwaitingCpu);
        self.instances.entries.remove(&entity);
        self.instances.revisions.remove(&entity);
    }
    pub fn upload_cpu_task(&mut self, entity: Entity, task: Task<Vec<CornData>>) {
        let revision = self.instances.revise(entity);
        self.instances.tasks.insert(entity, (revision, task));
    }
    pub fn poll_async(&mut self) {
        let mut completed = Vec::new();
        self.instances.tasks.retain(|entity, (revision, task)| {
            if let Some(data) = check_ready(task) {
                completed.push((*entity, *revision, data));
                false
            } else {
                true
            }
        });
        for (entity, revision, data) in completed {
            if self.instances.revisions.get(&entity) == Some(&revision) {
                self.set_cpu_instances(entity, data);
            }
        }
        while let Ok(result) = self.instances.cpu_receiver.try_recv() {
            if self.instances.revisions.get(&result.entity) != Some(&result.revision)
                || self.instances.in_flight.get(&result.entity) != Some(&result.revision)
            {
                continue;
            }
            self.instances.in_flight.remove(&result.entity);
            match result.data {
                Ok(data) => self.set_cpu_instances(result.entity, data),
                Err(error) => {
                    warn!("Corn instance readback failed: {error}");
                    self.instances.readbacks.insert(result.entity);
                }
            }
        }
    }
    /// Copies after rendering. Only logical bytes are copied, even for conservative
    /// buffers; all copies share one encoder and mapping callbacks never block.
    pub fn readback_instances(
        allocator: ResMut<Self>,
        device: Res<RenderDevice>,
        queue: Res<RenderQueue>,
    ) {
        allocator.into_inner().start_readbacks(&device, &queue);
    }
    fn start_readbacks(&mut self, device: &RenderDevice, queue: &RenderQueue) {
        if self.instances.readbacks.is_empty() {
            return;
        }
        let requested = std::mem::take(&mut self.instances.readbacks);
        let mut encoder = None;
        let mut mappings = Vec::new();
        for entity in requested {
            let Some(CornInstanceData::Readback(buffer, true)) =
                self.instances.entries.get(&entity)
            else {
                continue;
            };
            let Some(source) = self
                .buffers
                .entries
                .get(buffer)
                .filter(|buffer| buffer.is_ready())
            else {
                self.instances.readbacks.insert(entity);
                continue;
            };
            let size = source.logical_size().unwrap();
            assert!(
                size.is_multiple_of(CornData::BYTES),
                "instance buffer contains partial instances"
            );
            let revision = self.instances.revisions[&entity];
            self.instances.in_flight.insert(entity, revision);
            if size == 0 {
                let _ = self.instances.cpu_sender.send(ReadbackResult {
                    entity,
                    revision,
                    data: Ok(Vec::new()),
                });
                continue;
            }
            let staging = device.create_buffer(&BufferDescriptor {
                label: Some("corn::instance_readback"),
                size,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            encoder
                .get_or_insert_with(|| {
                    device.create_command_encoder(&CommandEncoderDescriptor {
                        label: Some("corn::instance_readbacks"),
                    })
                })
                .copy_buffer_to_buffer(source.get_buffer().unwrap(), 0, &staging, 0, size);
            mappings.push((entity, revision, staging));
        }
        if let Some(encoder) = encoder {
            queue.submit([encoder.finish()]);
        }
        for (entity, revision, staging) in mappings {
            let sender = self.instances.cpu_sender.clone();
            let mapped = staging.clone();
            staging.slice(..).map_async(MapMode::Read, move |result| {
                let data = result.map_err(|error| error.to_string()).and_then(|()| {
                    let bytes = mapped
                        .slice(..)
                        .get_mapped_range()
                        .map_err(|error| error.to_string())?;
                    Ok(bytes
                        .chunks_exact(CornData::BYTES as usize)
                        .map(bytemuck::pod_read_unaligned)
                        .collect())
                });
                mapped.unmap();
                let _ = sender.send(ReadbackResult {
                    entity,
                    revision,
                    data,
                });
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource_allocator::tests::{gpu_world, instances, prepare};
    use bevy::{
        ecs::system::RunSystemOnce,
        tasks::{AsyncComputeTaskPool, TaskPool},
    };

    #[test]
    fn stale_readbacks_and_mapping_errors_do_not_overwrite_instances() {
        let entity = World::new().spawn_empty().id();
        let mut allocator = CornResourceAllocator::default();
        allocator.set_instance_store(entity, false);
        let source = allocator.queue_gpu_instances(entity, 3);
        allocator.set_instances_written(entity);
        let revision = allocator.instances.revisions[&entity];
        allocator.instances.in_flight.insert(entity, revision);
        allocator.set_cpu_instances(entity, instances(7));
        allocator
            .instances
            .cpu_sender
            .send(ReadbackResult {
                entity,
                revision,
                data: Ok(instances(3)),
            })
            .unwrap();
        allocator.poll_async();
        assert_eq!(allocator.instance_count(entity), Some(7));
        assert!(!allocator.buffer_exists(&source));

        allocator.queue_gpu_instances(entity, 4);
        allocator.set_instances_written(entity);
        let revision = allocator.instances.revisions[&entity];
        allocator.instances.in_flight.insert(entity, revision);
        allocator.instances.readbacks.remove(&entity);
        allocator
            .instances
            .cpu_sender
            .send(ReadbackResult {
                entity,
                revision,
                data: Err("test map error".into()),
            })
            .unwrap();
        allocator.poll_async();
        assert_eq!(allocator.instance_count(entity), Some(4));
        assert!(allocator.instances.readbacks.contains(&entity));
        assert!(!allocator.instances.in_flight.contains_key(&entity));
        let source = allocator.instances.entries[&entity]
            .source_buffer()
            .unwrap();
        allocator.instances.in_flight.insert(entity, revision);
        allocator.update_buffer_data(&source, Box::new(instances(5)));
        allocator
            .instances
            .cpu_sender
            .send(ReadbackResult {
                entity,
                revision,
                data: Ok(instances(4)),
            })
            .unwrap();
        allocator.poll_async();
        assert_eq!(allocator.instance_count(entity), Some(5));
        assert!(matches!(
            allocator.get_instances(entity),
            Some(CornInstanceData::Readback(_, _))
        ));
        allocator.deallocate_instances(entity);
        allocator
            .instances
            .cpu_sender
            .send(ReadbackResult {
                entity,
                revision,
                data: Ok(instances(4)),
            })
            .unwrap();
        allocator.poll_async();
        assert!(allocator.get_instances(entity).is_none());
    }

    #[test]
    fn completed_cpu_tasks_are_uploaded_and_newer_data_cancels_tasks() {
        let pool = AsyncComputeTaskPool::get_or_init(TaskPool::new);
        let entity = World::new().spawn_empty().id();
        let mut allocator = CornResourceAllocator::default();
        allocator.upload_cpu_task(entity, pool.spawn(async { instances(6) }));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while allocator.instance_count(entity) != Some(6) {
            allocator.poll_async();
            assert!(
                std::time::Instant::now() < deadline,
                "CPU task did not finish"
            );
            std::thread::yield_now();
        }
        allocator.upload_cpu_task(entity, pool.spawn(async { instances(2) }));
        allocator.set_cpu_instances(entity, instances(8));
        allocator.poll_async();
        assert_eq!(allocator.instance_count(entity), Some(8));
        assert!(allocator.instances.tasks.is_empty());
        allocator.upload_cpu_task(entity, pool.spawn(async { instances(1) }));
        allocator.deallocate_instances(entity);
        allocator.poll_async();
        assert!(allocator.get_instances(entity).is_none());
    }

    fn finish_readbacks(world: &mut World) {
        world
            .resource::<RenderDevice>()
            .poll(PollType::wait_indefinitely())
            .unwrap();
        world.resource_mut::<CornResourceAllocator>().poll_async();
    }

    #[test]
    #[ignore = "requires a Vulkan adapter"]
    fn gpu_readback_copies_only_logical_instances_and_handles_empty_data() {
        let mut world = gpu_world();
        let entity = world.spawn_empty().id();
        let source = {
            let mut allocator = world.resource_mut::<CornResourceAllocator>();
            let source = allocator.allocate_buffer(CornBuffer {
                conservative: true,
                ..CornBuffer::from_data(Box::new(instances(5)), CornData::BYTES)
            });
            allocator.set_gpu_instances(entity, source, true);
            source
        };
        prepare(&mut world);
        world
            .resource_mut::<CornResourceAllocator>()
            .update_buffer_data(&source, Box::new(instances(2)));
        world
            .resource_mut::<CornResourceAllocator>()
            .set_instance_store(entity, false);
        prepare(&mut world);
        assert_eq!(
            world
                .resource::<CornResourceAllocator>()
                .buffer_size(&source),
            Some(5 * CornData::BYTES)
        );
        world
            .run_system_once(CornResourceAllocator::readback_instances)
            .unwrap();
        finish_readbacks(&mut world);
        let allocator = world.resource::<CornResourceAllocator>();
        assert_eq!(
            allocator
                .get_instances(entity)
                .unwrap()
                .cpu_data()
                .unwrap()
                .as_ref(),
            &instances(2)
        );
        assert!(!allocator.buffer_exists(&source));

        let empty = world
            .resource_mut::<CornResourceAllocator>()
            .queue_gpu_instances(entity, 0);
        world
            .resource_mut::<CornResourceAllocator>()
            .set_instances_written(entity);
        prepare(&mut world);
        world
            .run_system_once(CornResourceAllocator::readback_instances)
            .unwrap();
        finish_readbacks(&mut world);
        assert_eq!(
            world
                .resource::<CornResourceAllocator>()
                .instance_count(entity),
            Some(0)
        );
        assert!(
            !world
                .resource::<CornResourceAllocator>()
                .buffer_exists(&empty)
        );
    }

    #[test]
    #[ignore = "requires a Vulkan adapter"]
    fn gpu_unwritten_readbacks_wait_and_in_flight_results_can_be_cancelled() {
        let mut world = gpu_world();
        let entity = world.spawn_empty().id();
        {
            let mut allocator = world.resource_mut::<CornResourceAllocator>();
            allocator.set_instance_store(entity, false);
            allocator.queue_gpu_instances(entity, 3);
        }
        prepare(&mut world);
        world
            .run_system_once(CornResourceAllocator::readback_instances)
            .unwrap();
        assert!(
            world
                .resource::<CornResourceAllocator>()
                .instances
                .in_flight
                .is_empty()
        );
        world
            .resource_mut::<CornResourceAllocator>()
            .set_instances_written(entity);
        world
            .run_system_once(CornResourceAllocator::readback_instances)
            .unwrap();
        assert!(
            world
                .resource::<CornResourceAllocator>()
                .instances
                .in_flight
                .contains_key(&entity)
        );
        world
            .resource_mut::<CornResourceAllocator>()
            .set_cpu_instances(entity, instances(9));
        finish_readbacks(&mut world);
        assert_eq!(
            world
                .resource::<CornResourceAllocator>()
                .instance_count(entity),
            Some(9)
        );
    }
}
