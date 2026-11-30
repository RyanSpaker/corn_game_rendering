use std::sync::Arc;
use bevy::{
    platform::collections::{HashMap, HashSet}, prelude::*, render::{
        render_resource::*,
        renderer::{RenderDevice, RenderQueue},
    }, tasks::{Task, block_on},
};
use crossbeam_channel::{Receiver, Sender};
use crate::{resource_allocator::{CornBufferDesc, SharedBufferData}, uniforms::CornData};
use super::{CornResourceId, CornResourceAllocator, buffer::{BufferData, CornBuffer}};

pub trait CpuCornData{
    type BD: BufferData+'static;
    fn as_buffer_data(self) -> Box<Self::BD>;
    fn as_cpu_data(self) -> Arc<Vec<CornData>>;
}
impl CpuCornData for Vec<CornData>{
    type BD = Self;
    fn as_buffer_data(self) -> Box<Self::BD> {
        Box::new(self)
    }
    fn as_cpu_data(self) -> Arc<Vec<CornData>> {
        Arc::new(self)
    }
}
impl CpuCornData for Arc<Vec<CornData>>{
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
    Readback(CornResourceId, bool)
}
impl CornInstanceData {
    /// Returns whether the data is configured for gpu storing.
    pub fn is_gpu_store(&self) -> bool{
        match self{
            Self::Cpu(_) | Self::Readback(_,_) | Self::AwaitingCpu => false,
            Self::Gpu(_,_) => true
        }
    }
    /// Returns the buffer used for instances, if gpu storing is in use.
    pub fn buffer_id(&self) -> Option<CornResourceId>{
        match self{
            Self::Gpu(buffer, _) => Some(*buffer),
            _ => None
        }
    }
    /// Returns the cpu data used for instances, if cpu storing is in use.
    pub fn cpu_data(&self) -> Option<&Arc<Vec<CornData>>> {
        match self{
            Self::Cpu(data) => Some(data),
            _ => None
        }
    }
    /// Sets the written boolean on the instance data
    pub fn set_gpu_written(&mut self, is_written: bool) {
        match self{
            Self::Gpu(_, written) | Self::Readback(_, written) => *written = is_written,
            _ => {}
        }
    }
    /// Sets the written boolean on the instance data
    pub fn set_gpu_buffer(&mut self, buffer: CornResourceId) {
        match self{
            Self::Gpu(stored, _) => *stored = buffer,
            _ => {}
        }
    }
    /// Sets the cpu data, returns a stale buffer if it was reading back
    pub fn set_cpu_data(&mut self, data: Arc<Vec<CornData>>) -> Option<CornResourceId> {
        let buffer = match self{
            Self::Readback(buffer, _) => Some(*buffer),
            _ => None
        };
        *self = Self::Cpu(data);
        buffer
    }
    /// returns the readback buffer if applicable
    pub fn get_readback_buffer(&mut self) -> Option<CornResourceId>{
        match self{
            Self::Readback(buffer, _) => Some(*buffer),
            _ => None
        }
    }
}

pub struct CornInstances {
    pub(super) entries: HashMap<Entity, CornInstanceData>,
    tasks: HashMap<Entity, Task<Vec<CornData>>>,
    readbacks: HashSet<Entity>,
    cpu_receiver: Receiver<(Entity, Vec<CornData>)>,
    cpu_sender: Sender<(Entity, Vec<CornData>)>,
}
impl Default for CornInstances{
    fn default() -> Self {
        let (cpu_sender, cpu_receiver) = crossbeam_channel::unbounded();
        Self{cpu_receiver, cpu_sender, entries: default(), tasks: default(), readbacks: default()}
    }
}
impl CornResourceAllocator{
    /// Sets the instances for an entity from cpu data
    pub fn set_cpu_instances(&mut self, entity: Entity, data: impl CpuCornData){
        let Some(instances) = self.instances.entries.get_mut(&entity) else{
            self.instances.entries.insert(entity, CornInstanceData::Cpu(data.as_cpu_data())); 
            return;
        };
        if let Some(buffer) = instances.buffer_id() {
            instances.set_gpu_written(true);
            self.update_buffer_data(&buffer, data.as_buffer_data());
        }else{
            if let Some(buffer) = instances.set_cpu_data(data.as_cpu_data()) {
                self.deallocate_buffer(&buffer);
            }
            self.instances.readbacks.remove(&entity);
        }
    }
    /// Sets the instances for an entity from a buffer of instances.
    pub fn set_gpu_instances(&mut self, entity: Entity, buffer: CornResourceId, is_written: bool){
        let Some(instances) = self.instances.entries.get_mut(&entity) else{
            self.instances.entries.insert(entity, CornInstanceData::Gpu(buffer, is_written));
            return;
        };
        if let Some(old_buffer) = instances.buffer_id(){
            instances.set_gpu_buffer(buffer);
            instances.set_gpu_written(is_written);
            self.deallocate_buffer(&old_buffer);
            self.bindgroups.invalidate_instance(entity);
        }else{
            // setup readback
            let maybe_stale = instances.get_readback_buffer();
            *instances = CornInstanceData::Readback(buffer, is_written);
            if let Some(stale) = maybe_stale{
                self.deallocate_buffer(&stale);
            }
            if is_written {self.instances.readbacks.insert(entity);}
        }
    }
    /// Creates an empty buffer with instance_count spots for corn and sets the instance data to reference this buffer.
    pub fn queue_gpu_instances(&mut self, entity: Entity, instance_count: u32) -> CornResourceId{
        let buffer = self.buffers.allocate_buffer(CornBufferDesc::Blank { 
            label: Some("corn::instances"), 
            size: instance_count as u64*size_of::<CornData>() as u64, 
            usage: BufferUsages::STORAGE | BufferUsages::VERTEX | BufferUsages::COPY_SRC | BufferUsages::COPY_DST, 
            mapped_at_creation: false 
        });
        self.set_gpu_instances(entity, buffer, false);
        buffer
    }
    /// Sets the written status of the entities instance data.
    pub fn set_instances_written(&mut self, entity: Entity) {
        let CornInstances { entries, readbacks, .. } = &mut self.instances;
        let Some(instances) = entries.get_mut(&entity) else {return;};
        match instances{
            CornInstanceData::Gpu(_, is_written) => *is_written = true,
            CornInstanceData::Readback(_, is_written) => {
                *is_written = true;
                readbacks.insert(entity);
            },
            _ => {}
        }
    }
    /// Sets or initializes the instance storage method for a specific entity.
    pub fn set_instance_store(&mut self, entity: Entity, gpu_store: bool) {
        let Some(store) = self.instances.entries.get_mut(&entity) else {
            self.instances.entries.insert(entity, if gpu_store {
                CornInstanceData::Gpu(self.buffers.reserve(), false)
            } else {
                CornInstanceData::AwaitingCpu
            });
            return;
        };
        if store.is_gpu_store() == gpu_store {return;}
        if store.is_gpu_store() {
            // setup readback
            let &mut CornInstanceData::Gpu(buffer, is_written) = store else {panic!();};
            *store = CornInstanceData::Readback(buffer, is_written);
            if is_written{self.instances.readbacks.insert(entity);}
            self.bindgroups.deallocate_instance(entity);
        }else {
            // upload
            let buffer = store.get_readback_buffer().unwrap_or_else(|| self.buffers.reserve());
            let mut old = CornInstanceData::Gpu(buffer, false);
            std::mem::swap(store, &mut old);
            match old {
                CornInstanceData::Readback(_, is_written) => store.set_gpu_written(is_written),
                CornInstanceData::Cpu(data) => {
                    self.update_buffer_data(&buffer, Box::new(SharedBufferData(data)));
                },
                _ => {}
            }
            self.bindgroups.invalidate_instance(entity);
        }
    }
    /// Inserts an async task to be polled once per frame and uploaded as cpu instances, when finished
    pub fn upload_cpu_task(&mut self, entity: Entity, task: Task<Vec<CornData>>){
        self.instances.tasks.insert(entity, task);
    } 
    /// Polls the tracked tasks, uploading the data of the finished tasks
    pub fn poll_async(&mut self) {
        let mut data: Vec<(Entity, Vec<CornData>)> = vec![];
        self.instances.tasks.retain(|entity, task| {
            if task.is_finished() {
                let result = block_on(task);
                data.push((*entity, result));
                false
            } else {
                true
            }
        });
        for (entity, data) in data{
            self.set_cpu_instances(entity, data);
        }
        while let Ok((entity, data)) = self.instances.cpu_receiver.try_recv(){
            self.set_cpu_instances(entity, data);
        }
    }

    /// Copies after render submission so generation in this frame is visible.
    /// All requested copies share one encoder/submission; mapping is asynchronous.
    pub fn readback_instances(
        allocator: ResMut<Self>,
        device: Res<RenderDevice>,
        queue: Res<RenderQueue>,
        mut waiting: Local<HashSet<Entity>>,
    ) {
        let allocator = allocator.into_inner();
        if allocator.instances.readbacks.is_empty() {return;}
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("corn::instance_readbacks"),
        });
        let mut mappings = Vec::new();
        for entity in allocator.instances.readbacks.drain() {
            let Some(CornInstanceData::Readback(buffer, is_written)) = allocator.instances.entries.get(&entity) 
                else {continue;};
            if !is_written {continue;}
            let Some(CornBuffer::Prepared(source)) = allocator.buffers.entries.get(buffer) else {
                waiting.insert(entity);
                continue;
            };
            if !source.size().is_multiple_of(CornData::BYTES as u64) {panic!("Instance buffer was not sized correctly, cannot readback buffer.");}
            let staging = device.create_buffer(&BufferDescriptor {
                label: Some("corn::instance_readback"),
                size: source.size(),
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });            
            encoder.copy_buffer_to_buffer(source, 0, &staging, 0, source.size());
            mappings.push((entity, staging));
        }
        allocator.instances.readbacks.extend(waiting.drain());
        queue.submit([encoder.finish()]);
        for (entity, staging) in mappings {
            let sender = allocator.instances.cpu_sender.clone();
            let mapped = staging.clone();
            staging.slice(..).map_async(MapMode::Read, move |_| {
                let bytes = mapped.slice(..).get_mapped_range()
                    .expect("Async mapping the readback buffer should not fail");
                // Alignment is fine since BufferView is 16 byte aligned
                let cpu: Vec<CornData> = bytemuck::cast_slice(&bytes).to_vec();
                sender.send((entity, cpu));
            });
        }
    }
}
