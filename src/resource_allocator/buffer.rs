use std::sync::{Arc, Weak};
use bevy::{
    prelude::*,
    platform::collections::{HashMap, HashSet, hash_map::Entry}, 
    render::{
        render_resource::*,
        renderer::{RenderDevice, RenderQueue},
    },
};
use bytemuck::Pod;
use crossbeam_channel::{Receiver, Sender, TryRecvError};
use super::{CornResourceHandle, CornResourceId, HandleDropIter};

/// Handle to a buffer, on drop of all handles, the corresponding resource is automatically dropped
#[derive(Debug, Clone)]
pub struct CornBufferHandle(Arc<CornResourceHandle>);
impl std::ops::Deref for CornBufferHandle{
    type Target = CornResourceId;
    fn deref(&self) -> &Self::Target {&self.0.id}
}

/// Handles the creation and management of Buffers
pub struct CornBuffers {
    pub(super) entries: HashMap<CornResourceId, CornBuffer>,
    next_id: CornResourceId,
    pending: HashSet<CornResourceId>,
    deallocate: Receiver<CornResourceId>,
    handle_sender: Sender<CornResourceId>,
    weak_handles: HashMap<CornResourceId, Weak<CornResourceHandle>>
}
impl Default for CornBuffers{
    fn default() -> Self {
        let (handle_sender, deallocate) = crossbeam_channel::unbounded();
        Self{entries: default(), next_id: 0, pending: default(), handle_sender, deallocate, weak_handles: default()}
    }
}
impl CornBuffers {
    /// Reserves a buffer id to use
    pub fn reserve(&mut self) -> CornResourceId {
        let id = self.next_id; self.next_id += 1;
        self.entries.insert(id, CornBuffer::Empty);
        id
    }
    /// Allocates a buffer from a desc and returns its id.
    pub fn allocate_buffer(&mut self, desc: CornBufferDesc) -> CornResourceId {
        let id = self.reserve();
        self.insert_buffer(id, desc);
        id
    }
    /// Produces a handle for a specific buffer
    pub fn get_handle(&mut self, id: &CornResourceId) -> Option<CornBufferHandle>{
        if !self.entries.contains_key(id) {None}
        else {
            let CornBuffers{
                weak_handles, 
                handle_sender, 
                ..
            } = self;
            match weak_handles.entry(*id) {
                Entry::Occupied(mut entry) => {
                    if let Some(handle) = entry.get().upgrade() {
                        Some(CornBufferHandle(handle))
                    } else {
                        let handle = Arc::new(CornResourceHandle { 
                            id: *id, 
                            drop_sender: handle_sender.clone() 
                        });
                        entry.insert(Arc::<CornResourceHandle>::downgrade(&handle));
                        Some(CornBufferHandle(handle))
                    }
                }
                Entry::Vacant(entry) => {
                    let handle = Arc::new(CornResourceHandle { 
                        id: *id, 
                        drop_sender: handle_sender.clone() 
                    });
                    entry.insert(Arc::<CornResourceHandle>::downgrade(&handle));
                    Some(CornBufferHandle(handle))
                }
            }
        }
    }
    /// Checks whether an id refers to a cached buffer
    pub fn buffer_exists(&self, id: &CornResourceId) -> bool {self.entries.contains_key(id)}
    /// grabs the buffer if it has been created.
    pub fn get_buffer(&self, id: &CornResourceId) -> Option<&Buffer>{
        self.entries.get(id).and_then(CornBuffer::get_buffer)
    }
    /// Returns the size of the buffer
    pub fn buffer_size(&self, id: &CornResourceId) -> Option<u64>{
        self.entries.get(id).and_then(|buffer| {buffer.size()})
    }
    /// Returns whether the buffer if fully prepared.
    pub fn buffer_ready(&self, id: &CornResourceId) -> bool{
        match self.entries.get(id) {
            Some(CornBuffer::Prepared(_)) => true,
            _ => false
        }
    }

    pub(super) fn insert_buffer(&mut self, id: CornResourceId, desc: CornBufferDesc) {
        self.entries.insert(id, CornBuffer::Unprepared(desc));
        self.pending.insert(id);
    }
    pub(super) fn deallocate_buffer(&mut self, id: &CornResourceId){
        self.entries.remove(id);
        self.pending.remove(id);
    }
    pub(super) fn update_buffer_data(&mut self, id: &CornResourceId, data: Box<dyn BufferData>) -> bool{
        let Some(buffer) = self.entries.get_mut(id) 
        else {panic!("Tried to update buffer id that does not exist");};
        self.pending.insert(*id);
        buffer.update(data)
    }
    /// Returns an iterator over all buffers whose handles have been dropped. \
    /// consuming the iterator calls deallocate on self and returns the deallocated id.
    pub(super) fn poll_deallocate<'a>(&'a mut self) -> HandleDropIter<'a, Self>{
        HandleDropIter{
            deallocator: self,
            poller: Box::new(|this| {
                let id = match this.deallocate.try_recv(){
                    Ok(id) => id,
                    Err(TryRecvError::Empty) => {return None;},
                    Err(TryRecvError::Disconnected) => {panic!("CornBuffer's Handle channel was disconnected.")}
                };
                this.deallocate_buffer(&id);
                Some(id)
            })
        }
    }
    /// Allocates all pending buffers
    pub(super) fn prepare_buffers(&mut self, device: &RenderDevice, queue: &RenderQueue) {
        let Self{entries, pending, ..} = self;
        for id in pending.drain(){
            match entries.get_mut(&id){
                None => panic!("Cached unprepared corn buffer id not found in buffer map"),
                Some(buffer) => buffer.prepare(device, queue),
            }
        }
    }
}

#[derive(Default, Clone)]
pub(super) enum CornBuffer {
    #[default] Empty,
    Unprepared(CornBufferDesc),
    Stale {
        buffer: Buffer,
        offset: u64,
        data: Box<dyn BufferData>,
    },
    Prepared(Buffer),
}
impl CornBuffer {
    pub(super) fn size(&self) -> Option<u64> {
        match self {
            Self::Empty => None,
            Self::Unprepared(desc) => Some(desc.size()),
            Self::Prepared(buffer) | Self::Stale { buffer, .. } => Some(buffer.size()),
        }
    }

    pub(super) fn get_buffer(&self) -> Option<&Buffer> {
        match self {
            Self::Prepared(buffer) | Self::Stale { buffer, .. } => Some(buffer),
            _ => None,
        }
    }

    pub(super) fn prepare(&mut self, device: &RenderDevice, queue: &RenderQueue) {
        match self {
            Self::Unprepared(desc) => *self = Self::Prepared(desc.create_buffer(device)),
            Self::Stale { buffer, offset, data } => {
                if !data.as_bytes().is_empty() {
                    queue.write_buffer(buffer, *offset, data.as_bytes());
                }
                *self = Self::Prepared(buffer.clone());
            }
            _ => {}
        }
    }

    pub(super) fn update(&mut self, data: Box<dyn BufferData>) -> bool {
        match self {
            Self::Empty => panic!("Supply a descriptor before updating an empty buffer"),
            Self::Unprepared(desc) => {
                *desc = CornBufferDesc::Data {
                    label: desc.label(),
                    usage: desc.usage(),
                    data,
                };
                false
            }
            Self::Prepared(buffer) | Self::Stale { buffer, .. } => {
                if buffer.size() != data.len() as u64
                    || !buffer.usage().contains(BufferUsages::COPY_DST)
                {
                    *self = Self::Unprepared(CornBufferDesc::Data {
                        label: None,
                        usage: buffer.usage(),
                        data,
                    });
                    true
                } else {
                    *self = Self::Stale {
                        buffer: buffer.clone(),
                        offset: 0,
                        data,
                    };
                    false
                }
            }
        }
    }
}

pub trait BufferData: Send + Sync {
    fn as_bytes(&self) -> &[u8];
    /// Length in bytes, not elements.
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {self.len() == 0}
    fn clone_box(&self) -> Box<dyn BufferData>;
}
impl<T: Pod + Send + Sync> BufferData for Vec<T> {
    fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(self)
    }
    fn len(&self) -> usize {
        self.as_slice().len() * size_of::<T>()
    }
    fn clone_box(&self) -> Box<dyn BufferData> {
        Box::new(self.clone())
    }
}
pub struct SharedBufferData<T>(pub Arc<Vec<T>>);
impl<T: Pod + Send + Sync> BufferData for SharedBufferData<T> {
    fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(self.0.as_slice())
    }
    fn len(&self) -> usize {
        self.0.as_slice().len() * size_of::<T>()
    }
    fn clone_box(&self) -> Box<dyn BufferData> {
        Box::new(Self(Arc::clone(&self.0)))
    }
}
impl<T: Pod + Send + Sync, const N: usize> BufferData for [T; N] {
    fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(self)
    }
    fn len(&self) -> usize {
        size_of::<Self>()
    }
    fn clone_box(&self) -> Box<dyn BufferData> {
        Box::new(*self)
    }
}
impl Clone for Box<dyn BufferData> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

#[derive(Clone)]
pub enum CornBufferDesc {
    Blank {
        label: Option<&'static str>,
        size: u64,
        usage: BufferUsages,
        mapped_at_creation: bool,
    },
    Data {
        label: Option<&'static str>,
        data: Box<dyn BufferData>,
        usage: BufferUsages,
    },
}
impl CornBufferDesc {
    pub fn usage(&self) -> BufferUsages {
        match self {
            Self::Blank { usage, .. } | Self::Data { usage, .. } => *usage,
        }
    }
    pub fn label(&self) -> Option<&'static str> {
        match self {
            Self::Blank { label, .. } | Self::Data { label, .. } => *label,
        }
    }
    pub fn size(&self) -> u64 {
        match self {
            Self::Blank { size, .. } => *size,
            Self::Data { data, .. } => data.len() as u64,
        }
    }
    pub fn create_buffer(&self, device: &RenderDevice) -> Buffer {
        match self {
            Self::Blank {
                label,
                size,
                usage,
                mapped_at_creation,
            } => device.create_buffer(&BufferDescriptor {
                label: *label,
                size: *size,
                usage: *usage,
                mapped_at_creation: *mapped_at_creation,
            }),
            Self::Data { label, data, usage } => {
                device.create_buffer_with_data(&BufferInitDescriptor {
                    label: *label,
                    contents: data.as_bytes(),
                    usage: *usage | BufferUsages::COPY_DST,
                })
            }
        }
    }
}

