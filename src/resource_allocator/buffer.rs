use std::sync::Arc;

use bevy::{
    platform::collections::{HashMap, HashSet},
    prelude::*,
    render::{
        render_resource::*,
        renderer::{RenderDevice, RenderQueue},
    },
};
use bytemuck::Pod;

use super::{CornResourceAllocator, CornResourceHandle, CornResourceId, HandleManager};

/// The last handle dropping releases the buffer and its managed bind groups.
#[derive(Debug, Clone)]
pub struct CornBufferHandle(Arc<CornResourceHandle>);
impl std::ops::Deref for CornBufferHandle {
    type Target = CornResourceId;
    fn deref(&self) -> &Self::Target {
        &self.0.id
    }
}

#[derive(Default)]
pub(super) struct CornBuffers {
    pub(super) entries: HashMap<CornResourceId, CornBuffer>,
    next_id: CornResourceId,
    pending: HashSet<CornResourceId>,
    instance_dependencies: HashMap<Entity, HashSet<CornResourceId>>,
    handles: HandleManager,
}
impl CornResourceAllocator {
    pub fn reserve_buffer(&mut self) -> CornResourceId {
        let id = self.buffers.next_id;
        self.buffers.next_id = id.checked_add(1).expect("buffer IDs exhausted");
        id
    }

    pub fn allocate_buffer(&mut self, buffer: impl Into<CornBuffer>) -> CornResourceId {
        let id = self.reserve_buffer();
        self.insert_buffer(id, buffer);
        id
    }

    /// Replaces a buffer while preserving its ID and handles.
    pub fn insert_buffer(&mut self, id: CornResourceId, buffer: impl Into<CornBuffer>) {
        let mut buffer = buffer.into();
        buffer.validate();
        if let Some(entity) = buffer.instance_count_dep {
            self.check_count_dependency(id, entity);
        }
        self.buffers.next_id = self
            .buffers
            .next_id
            .max(id.checked_add(1).expect("buffer IDs exhausted"));
        self.buffers.remove(&id);
        if let Some(entity) = buffer.instance_count_dep {
            buffer.element_count = buffer.count_from_instances(self.instance_count(entity));
            self.buffers
                .instance_dependencies
                .entry(entity)
                .or_default()
                .insert(id);
        }
        self.buffers.entries.insert(id, buffer);
        self.buffers.pending.insert(id);
        self.buffer_changed(id);
    }

    pub fn get_buffer_handle(&mut self, id: &CornResourceId) -> Option<CornBufferHandle> {
        self.buffers
            .entries
            .contains_key(id)
            .then(|| CornBufferHandle(self.buffers.handles.get_handle(*id)))
    }
    pub fn buffer_exists(&self, id: &CornResourceId) -> bool {
        self.buffers.entries.contains_key(id)
    }
    pub fn get_buffer(&self, id: &CornResourceId) -> Option<&Buffer> {
        self.buffers.entries.get(id)?.get_buffer()
    }
    /// The GPU allocation size (or the requested size before allocation).
    pub fn buffer_size(&self, id: &CornResourceId) -> Option<u64> {
        self.buffers.entries.get(id)?.size()
    }
    /// Logical elements, which may occupy only part of a conservative allocation.
    pub fn buffer_element_count(&self, id: &CornResourceId) -> Option<u64> {
        self.buffers.entries.get(id)?.element_count
    }
    pub fn buffer_ready(&self, id: &CornResourceId) -> bool {
        self.buffers
            .entries
            .get(id)
            .is_some_and(CornBuffer::is_ready)
    }
    pub fn deallocate_buffer(&mut self, id: &CornResourceId) {
        self.buffers.remove(id);
        self.bindgroups.deallocate_buffer(id);
        self.instances_buffer_changed(*id, true);
    }
    /// Updates bytes and derives the logical count using the buffer's element size.
    /// Returns whether an existing GPU allocation was discarded.
    pub fn update_buffer_data(&mut self, id: &CornResourceId, data: Box<dyn BufferData>) -> bool {
        let dependency = self
            .buffers
            .entries
            .get(id)
            .expect("buffer ID does not exist")
            .instance_count_dep;
        let count = dependency.map(|entity| {
            self.buffers.entries[id].count_from_instances(self.instance_count(entity))
        });
        let buffer = self
            .buffers
            .entries
            .get_mut(id)
            .expect("buffer ID does not exist");
        let was_available = buffer.get_buffer().is_some();
        let reallocated = buffer.update_with_count(data, count);
        let became_allocatable = !was_available && buffer.element_count.is_some();
        self.buffers.pending.insert(*id);
        if reallocated || became_allocatable {
            self.buffer_changed(*id);
        } else {
            self.instances_buffer_changed(*id, false);
        }
        reallocated
    }
    /// Sets a manual count and removes any instance count dependency.
    pub fn set_buffer_count(&mut self, id: &CornResourceId, count: u64) -> bool {
        let buffer = self
            .buffers
            .entries
            .get_mut(id)
            .expect("buffer ID does not exist");
        if let Some(entity) = buffer.instance_count_dep.take() {
            self.buffers
                .instance_dependencies
                .get_mut(&entity)
                .unwrap()
                .remove(id);
        }
        let was_available = buffer.get_buffer().is_some();
        let reallocated = buffer.set_count(count);
        let became_allocatable = !was_available && buffer.element_count.is_some();
        self.buffers.pending.insert(*id);
        if reallocated || became_allocatable {
            self.buffer_changed(*id);
        } else {
            self.instances_buffer_changed(*id, false);
        }
        reallocated
    }
    pub fn set_buffer_instance_dependency(&mut self, id: &CornResourceId, entity: Entity) {
        self.check_count_dependency(*id, entity);
        let count = self.instance_count(entity);
        let buffer = self
            .buffers
            .entries
            .get_mut(id)
            .expect("buffer ID does not exist");
        if let Some(old) = buffer.instance_count_dep.replace(entity) {
            self.buffers
                .instance_dependencies
                .get_mut(&old)
                .unwrap()
                .remove(id);
        }
        self.buffers
            .instance_dependencies
            .entry(entity)
            .or_default()
            .insert(*id);
        buffer.set_optional_count(buffer.count_from_instances(count));
        self.buffers.pending.insert(*id);
        self.buffer_changed(*id);
    }
    fn buffer_changed(&mut self, id: CornResourceId) {
        self.bindgroups.invalidate_buffer(&id);
        self.instances_buffer_changed(id, true);
    }
    fn check_count_dependency(&self, id: CornResourceId, mut entity: Entity) {
        while let Some(source) = self
            .get_instances(entity)
            .and_then(super::CornInstanceData::source_buffer)
        {
            assert_ne!(source, id, "cyclic instance count dependency");
            let Some(dependency) = self
                .buffers
                .entries
                .get(&source)
                .and_then(|buffer| buffer.instance_count_dep)
            else {
                break;
            };
            entity = dependency;
        }
    }
}
impl CornBuffers {
    fn remove(&mut self, id: &CornResourceId) {
        if let Some(buffer) = self.entries.remove(id)
            && let Some(entity) = buffer.instance_count_dep
            && let Some(dependencies) = self.instance_dependencies.get_mut(&entity)
        {
            dependencies.remove(id);
            if dependencies.is_empty() {
                self.instance_dependencies.remove(&entity);
            }
        }
        self.pending.remove(id);
    }
    pub(super) fn dropped(&mut self) -> Option<CornResourceId> {
        self.handles.recv_dropped()
    }
    /// Only visit buffers attached to an entity whose instance data changed.
    pub(super) fn update_instance_count(
        &mut self,
        entity: Entity,
        count: Option<u64>,
        bindgroups: &mut super::bindgroup::CornBindGroups,
    ) -> Vec<(CornResourceId, bool)> {
        let Some(ids) = self.instance_dependencies.get(&entity) else {
            return Vec::new();
        };
        let mut changed = Vec::new();
        for id in ids {
            let buffer = self.entries.get_mut(id).unwrap();
            let count = buffer.count_from_instances(count);
            if buffer.element_count == count {
                continue;
            }
            let was_available = buffer.get_buffer().is_some();
            let discarded = buffer.set_optional_count(count);
            self.pending.insert(*id);
            let invalidated = discarded
                || buffer.buffer.is_none()
                || was_available != buffer.get_buffer().is_some();
            if invalidated {
                bindgroups.invalidate_buffer(id);
            }
            changed.push((*id, invalidated));
        }
        changed
    }
    pub(super) fn prepare_buffers(&mut self, device: &RenderDevice, queue: &RenderQueue) {
        for id in self.pending.drain() {
            if let Some(buffer) = self.entries.get_mut(&id) {
                buffer.prepare(device, queue);
            }
        }
    }
}

/// A deferred GPU buffer. `element_count` is logical length, while `buffer.size()`
/// is capacity. A missing count waits for an instance count dependency to resolve.
#[derive(Clone)]
pub struct CornBuffer {
    pub label: Option<&'static str>,
    pub usage: BufferUsages,
    pub element_size: u64,
    pub element_count: Option<u64>,
    pub instance_count_dep: Option<Entity>,
    /// Round an instance dependency up to groups of this many instances.
    /// For example, 256 allocates one element per compute workgroup.
    pub instance_count_divisor: u64,
    pub buffer: Option<Buffer>,
    /// Pending bytes; released after uploading.
    pub data: Option<Box<dyn BufferData>>,
    /// Mapped at creation. The caller must unmap before GPU use.
    pub mac: bool,
    /// Retain capacity when the logical count decreases.
    pub conservative: bool,
}
impl Default for CornBuffer {
    fn default() -> Self {
        Self {
            label: None,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            element_size: 1,
            element_count: Some(1),
            instance_count_dep: None,
            instance_count_divisor: 1,
            buffer: None,
            data: None,
            mac: false,
            conservative: false,
        }
    }
}
impl CornBuffer {
    pub fn from_buffer(buffer: Buffer, element_size: u64) -> Self {
        let element_count = Self::count_for_size(buffer.size(), element_size);
        Self {
            usage: buffer.usage(),
            buffer: Some(buffer),
            element_size,
            element_count: Some(element_count),
            ..default()
        }
    }
    pub fn from_data(data: Box<dyn BufferData>, element_size: u64) -> Self {
        let element_count = Self::count_for_size(data.len() as u64, element_size);
        Self {
            data: Some(data),
            element_size,
            element_count: Some(element_count),
            ..default()
        }
    }
    fn count_for_size(size: u64, element_size: u64) -> u64 {
        assert!(element_size > 0, "buffer element_size must be positive");
        assert!(
            size.is_multiple_of(element_size),
            "buffer byte length must contain whole elements"
        );
        size / element_size
    }
    fn validate(&self) {
        assert!(
            self.instance_count_divisor > 0,
            "instance_count_divisor must be positive"
        );
        assert!(
            self.element_size > 0,
            "buffer element_size must be positive"
        );
        self.logical_size();
        if let Some(data) = &self.data {
            Self::count_for_size(data.len() as u64, self.element_size);
        }
    }
    fn count_from_instances(&self, count: Option<u64>) -> Option<u64> {
        count.map(|count| count.div_ceil(self.instance_count_divisor))
    }
    pub fn logical_size(&self) -> Option<u64> {
        self.element_count.map(|count| {
            self.element_size
                .checked_mul(count)
                .expect("buffer size overflow")
        })
    }
    pub fn size(&self) -> Option<u64> {
        self.buffer
            .as_ref()
            .map(|buffer| buffer.size())
            .or_else(|| self.logical_size())
    }
    pub fn get_buffer(&self) -> Option<&Buffer> {
        self.element_count.and(self.buffer.as_ref())
    }
    pub fn is_ready(&self) -> bool {
        self.get_buffer().is_some() && self.data.is_none()
    }
    // Keep at least one element so empty storage/vertex buffers can be bound.
    fn allocation_size(&self) -> Option<u64> {
        self.logical_size().map(|size| {
            size.max(self.element_size)
                .checked_add(COPY_BUFFER_ALIGNMENT - 1)
                .expect("buffer size overflow")
                / COPY_BUFFER_ALIGNMENT
                * COPY_BUFFER_ALIGNMENT
        })
    }
    fn discard_incompatible(&mut self) -> bool {
        let Some(buffer) = &self.buffer else {
            return false;
        };
        let size_mismatch = self.allocation_size().is_some_and(|size| {
            size > buffer.size() || (!self.conservative && size != buffer.size())
        });
        if size_mismatch
            || !buffer.usage().contains(self.usage)
            || (self.data.is_some() && !buffer.usage().contains(BufferUsages::COPY_DST))
        {
            self.buffer = None;
            true
        } else {
            false
        }
    }
    /// Sets a blank logical length; a conservative allocation keeps its contents.
    pub fn set_count(&mut self, count: u64) -> bool {
        self.set_optional_count(Some(count))
    }
    fn set_optional_count(&mut self, count: Option<u64>) -> bool {
        self.element_count = count;
        self.data = None;
        self.discard_incompatible()
    }
    pub fn update(&mut self, data: Box<dyn BufferData>) -> bool {
        self.update_with_count(data, None)
    }
    fn update_with_count(&mut self, data: Box<dyn BufferData>, count: Option<Option<u64>>) -> bool {
        let data_count = Self::count_for_size(data.len() as u64, self.element_size);
        self.element_count = count.unwrap_or(Some(data_count));
        assert!(
            self.element_count.is_none_or(|count| data_count <= count),
            "buffer data exceeds its logical size"
        );
        self.data = Some(data);
        self.usage |= BufferUsages::COPY_DST;
        self.discard_incompatible()
    }
    pub(super) fn prepare(&mut self, device: &RenderDevice, queue: &RenderQueue) {
        self.validate();
        let Some(size) = self.allocation_size() else {
            return;
        };
        if let Some(data) = &self.data {
            assert!(
                data.len() as u64 <= self.logical_size().unwrap(),
                "buffer data exceeds its logical size"
            );
            self.usage |= BufferUsages::COPY_DST;
        }
        self.discard_incompatible();
        if self.buffer.is_none() {
            let buffer = device.create_buffer(&BufferDescriptor {
                label: self.label,
                size,
                usage: self.usage,
                mapped_at_creation: self.mac || self.data.is_some(),
            });
            if let Some(data) = self.data.take() {
                if !data.is_empty() {
                    let mut mapped = buffer
                        .slice(..)
                        .get_mapped_range_mut()
                        .expect("new buffer is mapped");
                    mapped.slice(..data.len()).copy_from_slice(data.as_bytes());
                }
                if !self.mac {
                    buffer.unmap();
                }
            }
            self.buffer = Some(buffer);
        } else if let (Some(buffer), Some(data)) = (&self.buffer, self.data.take()) {
            if data.is_empty() {
                return;
            }
            if (data.len() as u64).is_multiple_of(COPY_BUFFER_ALIGNMENT) {
                queue.write_buffer(buffer, 0, data.as_bytes());
            } else {
                let padded_len =
                    (data.len() as u64).div_ceil(COPY_BUFFER_ALIGNMENT) * COPY_BUFFER_ALIGNMENT;
                let mut padded = vec![0; padded_len as usize];
                padded[..data.len()].copy_from_slice(data.as_bytes());
                queue.write_buffer(buffer, 0, &padded);
            }
        }
    }
}

pub trait BufferData: Send + Sync {
    fn as_bytes(&self) -> &[u8];
    /// Length in bytes, not elements.
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn clone_box(&self) -> Box<dyn BufferData>;
}
impl<T: Pod + Send + Sync> BufferData for Vec<T> {
    fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(self)
    }
    fn len(&self) -> usize {
        size_of_val(self.as_slice())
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
        size_of_val(self.0.as_slice())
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
        element_count: u64,
        element_size: u64,
        usage: BufferUsages,
        mapped_at_creation: bool,
    },
    Data {
        label: Option<&'static str>,
        data: Box<dyn BufferData>,
        element_size: u64,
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
            Self::Blank { element_count, element_size, .. } => *element_count**element_size,
            Self::Data { data, .. } => data.len() as u64,
        }
    }
    pub fn create_buffer(&self, device: &RenderDevice) -> Buffer {
        match self {
            Self::Blank {
                label,
                element_count,
                element_size,
                usage,
                mapped_at_creation,
            } => device.create_buffer(&BufferDescriptor {
                label: *label,
                size: *element_count**element_size,
                usage: *usage,
                mapped_at_creation: *mapped_at_creation,
            }),
            Self::Data { label, data, usage, ..} => {
                device.create_buffer_with_data(&BufferInitDescriptor {
                    label: *label,
                    contents: data.as_bytes(),
                    usage: *usage | BufferUsages::COPY_DST,
                })
            }
        }
    }
}

// Compatibility for existing descriptors; new code can supply CornBuffer directly.
impl From<CornBufferDesc> for CornBuffer {
    fn from(desc: CornBufferDesc) -> Self {
        match desc {
            CornBufferDesc::Blank {
                label,
                element_count,
                element_size,
                usage,
                mapped_at_creation,
            } => Self {
                label,
                usage,
                element_count: Some(element_count),
                element_size,
                mac: mapped_at_creation,
                ..default()
            },
            CornBufferDesc::Data { label, data, element_size, usage } => Self {
                label,
                usage: usage | BufferUsages::COPY_DST,
                ..Self::from_data(data, element_size)
            },
        }
    }
}
