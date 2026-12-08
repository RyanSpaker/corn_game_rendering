use super::{
    CornResourceAllocator, CornResourceHandle, CornResourceId,
    buffer::{CornBuffer, CornBufferDesc},
    instances::CornInstanceData,
};
use crate::{mesh_binding::CornMeshUniforms, resource_allocator::HandleManager};
use bevy::{
    ecs::system::SystemParam, platform::collections::{HashMap, HashSet}, prelude::*, render::{
        mesh::{MeshMetadataFallbackBuffer, allocator::MeshAllocator}, render_asset::RenderAssets, render_resource::*, renderer::RenderDevice, texture::GpuImage,
    },
};
use std::sync::Arc;

/// Handle to a bindgroup, on drop of all handles, the corresponding resource is automatically dropped
#[derive(Debug, Clone)]
pub struct CornBindgroupHandle(Arc<CornResourceHandle>);
impl std::ops::Deref for CornBindgroupHandle {
    type Target = CornResourceId;
    fn deref(&self) -> &Self::Target {
        &self.0.id
    }
}

/// Handles the creation and management of bindgroups. Including buffer -> bindgroup coupling.
#[derive(Default)]
pub(super) struct CornBindGroups {
    entries: HashMap<CornResourceId, CornBindGroup>,
    next_id: CornResourceId,
    pending: HashSet<CornResourceId>,
    pending_buffers: HashSet<CornResourceId>,
    /// Bindgroups using unstable bindings which need to be checked each frame
    unstable: HashSet<CornResourceId>,
    /// Set of dependent Bindgroups per Buffer
    buffer_dependencies: HashMap<CornResourceId, HashSet<CornResourceId>>,
    /// Set of dependent Bindgroups of instance buffer, per Entity.
    instance_dependencies: HashMap<Entity, HashSet<CornResourceId>>,

    handles: HandleManager,
}
impl CornBindGroups {
    pub(super) fn collect_dropped(&mut self) {
        while let Some(id) = self.handles.recv_dropped() {
            self.deallocate_bindroup(id);
        }
    }
    /// Sets all bindgroups dependent on the buffer as pending, erasing prepared results.
    pub(super) fn invalidate_buffer(&mut self, id: &CornResourceId) {
        let Some(dependencies) = self.buffer_dependencies.get(id) else {
            return;
        };
        for id in dependencies.iter() {
            if let Some(bindgroup) = self.entries.get_mut(id) {
                bindgroup.bindgroup = None;
                bindgroup.bindings.clear();
                self.pending.insert(*id);
            }
        }
    }
    /// deallocates any dependent bindgroups
    pub(super) fn deallocate_buffer(&mut self, id: &CornResourceId) {
        let Some(dependencies) = self.buffer_dependencies.remove(id) else {
            return;
        };
        for id in dependencies {
            self.deallocate_bindroup(id);
        }
    }
    /// Sets all bindgroups dependent on the entity as pending, erasing prepared results.
    pub(super) fn invalidate_instance(&mut self, entity: Entity) {
        let Some(dependencies) = self.instance_dependencies.get(&entity) else {
            return;
        };
        for id in dependencies.iter() {
            if let Some(bindgroup) = self.entries.get_mut(id) {
                bindgroup.bindgroup = None;
                bindgroup.bindings.clear();
                self.pending.insert(*id);
            }
        }
    }
    /// Stores a desc at an id, updating the various sets
    fn store_bindgroup(&mut self, id: CornResourceId, desc: CornBindGroupDesc) {
        for buffer_id in desc.managed_dependencies.iter().copied() {
            self.buffer_dependencies
                .entry(buffer_id)
                .or_default()
                .insert(id);
        }
        for entity in desc.instance_dependencies.iter().copied() {
            self.instance_dependencies
                .entry(entity)
                .or_default()
                .insert(id);
        }
        if desc.has_unprepared_buffers() {
            self.pending_buffers.insert(id);
        }
        if desc.unstable_bindings {
            self.unstable.insert(id);
        }
        if !desc.has_unprepared_buffers() && !desc.unstable_bindings {
            self.pending.insert(id);
        }
        self.entries.insert(id, CornBindGroup::new(desc));
    }

    /// Produces a handle for a specific buffer
    fn get_handle(&mut self, id: &CornResourceId) -> Option<CornBindgroupHandle> {
        if !self.entries.contains_key(id) {
            None
        } else {
            Some(CornBindgroupHandle(self.handles.get_handle(*id)))
        }
    }
    /// Allocates a new bindgroup returning the id.
    fn allocate_bindgroup(&mut self, desc: CornBindGroupDesc) -> CornResourceId {
        let id = self.next_id;
        self.next_id = id.checked_add(1).expect("bind group IDs exhausted");
        self.store_bindgroup(id, desc);
        id
    }
    /// Inserts an unprepared bindgroup with id into the allocator
    fn insert_bindgroup(&mut self, id: CornResourceId, desc: CornBindGroupDesc) {
        self.next_id = self
            .next_id
            .max(id.checked_add(1).expect("bind group IDs exhausted"));
        self.deallocate_bindroup(id);
        self.store_bindgroup(id, desc);
    }
    /// Destroys an allocated bindgroup from id.
    fn deallocate_bindroup(&mut self, id: CornResourceId) {
        self.pending.remove(&id);
        self.pending_buffers.remove(&id);
        self.unstable.remove(&id);
        let Some(bindgroup) = self.entries.remove(&id) else {
            return;
        };
        for buffer_id in bindgroup.desc.managed_dependencies {
            if let Some(set) = self.buffer_dependencies.get_mut(&buffer_id) {
                set.remove(&id);
                if set.is_empty() {
                    self.buffer_dependencies.remove(&buffer_id);
                }
            }
        }
        for entity in bindgroup.desc.instance_dependencies {
            if let Some(set) = self.instance_dependencies.get_mut(&entity) {
                set.remove(&id);
                if set.is_empty() {
                    self.instance_dependencies.remove(&entity);
                }
            }
        }
    }
    /// Allows for mutating the resources attached to a bindgroup
    fn update_bindgroup_resources(
        &mut self,
        id: &CornResourceId,
        resources: Vec<(u32, CornBindGroupResource)>,
    ) {
        let Some(bg) = self.entries.get(id) else {
            return;
        };
        let desc = CornBindGroupDesc::new(bg.desc.label, bg.desc.layout.clone(), resources);
        self.insert_bindgroup(*id, desc);
    }
    /// Checks if a bindgroup id refers to a cached bindgroup
    fn bindgroup_exists(&self, id: CornResourceId) -> bool {
        self.entries.contains_key(&id)
    }
    /// Gets the bindgroup of the id. returns None if it doesn't exist or if it has not been prepared yet
    fn get_bindgroup(&self, id: CornResourceId) -> Option<&BindGroup> {
        self.entries.get(&id).and_then(|bg| bg.bindgroup.as_ref())
    }

    /// Creates any buffers owned by the bindgroup.
    pub(super) fn prepare_buffers(&mut self, device: &RenderDevice) {
        let Self {
            entries,
            pending_buffers,
            pending,
            ..
        } = self;
        for id in pending_buffers.drain() {
            let Some(entry) = entries.get_mut(&id) else {
                continue;
            };
            entry.desc.prepare_buffers(device);
            if !entry.desc.unstable_bindings {
                pending.insert(id);
            }
        }
    }
    /// Creates the bindgroups, destroys any dropped bindgroup
    pub(super) fn prepare_bindgroups(
        &mut self,
        buffers: &HashMap<CornResourceId, CornBuffer>,
        instances: &HashMap<Entity, CornInstanceData>,
        device: &RenderDevice,
        resources: BindGroupAllocationResources,
    ) {
        self.collect_dropped();
        let Self {
            pending,
            unstable,
            entries,
            ..
        } = self;
        for id in pending
            .drain()
            .filter(|id| !unstable.contains(id))
            .chain(unstable.iter().copied())
        {
            let Some(bindgroup) = entries.get_mut(&id) else {
                continue;
            };
            bindgroup.prepare(buffers, instances, device, &resources);
        }
    }
}

impl CornResourceAllocator {
    pub fn reserve_bindgroup(&mut self) -> CornResourceId {
        let id = self.bindgroups.next_id;
        self.bindgroups.next_id = id.checked_add(1).expect("bind group IDs exhausted");
        id
    }
    pub fn get_bindgroup_handle(&mut self, id: &CornResourceId) -> Option<CornBindgroupHandle> {
        self.bindgroups.get_handle(id)
    }
    pub fn allocate_bindgroup(&mut self, desc: CornBindGroupDesc) -> CornResourceId {
        self.bindgroups.allocate_bindgroup(desc)
    }
    pub fn insert_bindgroup(&mut self, id: CornResourceId, desc: CornBindGroupDesc) {
        self.bindgroups.insert_bindgroup(id, desc);
    }
    pub fn deallocate_bindgroup(&mut self, id: CornResourceId) {
        self.bindgroups.deallocate_bindroup(id);
    }
    pub fn update_bindgroup_resources(
        &mut self,
        id: &CornResourceId,
        resources: Vec<(u32, CornBindGroupResource)>,
    ) {
        self.bindgroups.update_bindgroup_resources(id, resources);
    }
    pub fn bindgroup_exists(&self, id: CornResourceId) -> bool {
        self.bindgroups.bindgroup_exists(id)
    }
    pub fn get_bindgroup(&self, id: CornResourceId) -> Option<&BindGroup> {
        self.bindgroups.get_bindgroup(id)
    }
}

/// Keep actual handles, offsets, and sizes for exact comparison of unstable bindings.
/// Comparing only resource sizes would miss replacement with an equally sized buffer.
#[derive(Clone)]
enum OwnedBinding {
    Buffer{
        buffer: Buffer,
        offset: u64,
        size: Option<BufferSize>,
    },
    TextureView(TextureView),
    Sampler(Sampler),
}
impl OwnedBinding {
    fn matches(&self, binding: &BindingResource) -> bool {
        match (self, binding) {
            (OwnedBinding::Buffer{buffer, offset, size}, BindingResource::Buffer(binding)) => {
                &**buffer == binding.buffer
                    && *offset == binding.offset
                    && *size == binding.size
            }
            (OwnedBinding::TextureView(cached), BindingResource::TextureView(view)) => &**cached == *view,
            (OwnedBinding::Sampler(cached), BindingResource::Sampler(sampler)) => &**cached == *sampler,
            _ => false,
        }
    }
}

#[derive(Clone)]
struct CornBindGroup {
    desc: CornBindGroupDesc,
    bindgroup: Option<BindGroup>,
    bindings: Vec<OwnedBinding>,
}
impl CornBindGroup {
    fn new(desc: CornBindGroupDesc) -> Self {
        Self {
            bindings: Vec::with_capacity(desc.resources.len()),
            desc,
            bindgroup: None,
        }
    }
    fn prepare(
        &mut self,
        buffers: &HashMap<CornResourceId, CornBuffer>,
        instances: &HashMap<Entity, CornInstanceData>,
        device: &RenderDevice,
        resources: &BindGroupAllocationResources,
    ) {
        // Unstable bindings usually keep the same GPU resources. Avoid even the
        // temporary entries allocation on that path.
        if self.bindgroup.is_some()
            && !self.desc.has_unprepared_buffers()
            && self.bindings.len() == self.desc.resources.len()
            && self
                .bindings
                .iter()
                .zip(&self.desc.resources)
                .all(|(cached, (_, resource))| {
                    resource
                        .get_resource(buffers, instances, resources)
                        .is_some_and(|binding| cached.matches(&binding))
                })
        {
            return;
        }
        let Some(entries) = self.desc.resolve(buffers, instances, resources) else {
            self.bindgroup = None;
            self.bindings.clear();
            return;
        };
        let bindings = entries
            .iter()
            .map(|entry| {
                match &entry.resource{
                    BindingResource::Buffer(binding) => OwnedBinding::Buffer{
                        buffer: binding.buffer.clone().into(),
                        offset: binding.offset,
                        size: binding.size,
                    },
                    BindingResource::TextureView(view) => OwnedBinding::TextureView((*view).clone().into()),
                    BindingResource::Sampler(sampler) => OwnedBinding::Sampler((*sampler).clone().into()),
                    _ => unreachable!("Corn bind group resources currently contain only buffers, textureviews, and samplers")
                }
            })
            .collect();
        self.bindgroup =
            Some(device.create_bind_group(self.desc.label, &self.desc.layout, &entries));
        self.bindings = bindings;
    }
}

#[derive(SystemParam)]
pub struct BindGroupAllocationResources<'w> {
    corn_mesh_uniforms: Res<'w, CornMeshUniforms>,
    mesh_allocator: Res<'w, MeshAllocator>,
    fallback_metadata: Res<'w, MeshMetadataFallbackBuffer>,
    gpu_images: Res<'w, RenderAssets<GpuImage>>
}

#[derive(Clone)]
pub struct CornBindGroupDesc {
    label: Option<&'static str>,
    layout: BindGroupLayout,
    resources: Vec<(u32, CornBindGroupResource)>,
    managed_dependencies: HashSet<CornResourceId>,
    instance_dependencies: HashSet<Entity>,
    unprepared_buffers: HashSet<usize>,
    unstable_bindings: bool,
}
impl CornBindGroupDesc {
    pub fn new(
        label: Option<&'static str>,
        layout: BindGroupLayout,
        resources: Vec<(u32, CornBindGroupResource)>,
    ) -> Self {
        let mut managed_dependencies = HashSet::default();
        let mut instance_dependencies = HashSet::default();
        let mut unprepared_buffers = HashSet::default();
        let mut unstable_bindings = false;
        for (i, (_, resource)) in resources.iter().enumerate() {
            match resource {
                CornBindGroupResource::UnpreparedBuffer(_) => {
                    unprepared_buffers.insert(i);
                }
                CornBindGroupResource::ManagedBuffer(id) => {
                    managed_dependencies.insert(*id);
                }
                CornBindGroupResource::InstanceData(entity) => {
                    instance_dependencies.insert(*entity);
                }
                CornBindGroupResource::MeshUniformBuffer
                | CornBindGroupResource::MeshMetadataSlice(_)
                // Images can arrive after this group is first prepared, and
                // asset edits replace their GPU texture views and samplers.
                | CornBindGroupResource::Texture2d(_)
                | CornBindGroupResource::Sampler(_) => {
                    unstable_bindings = true;
                }
                _ => {}
            }
        }
        Self {
            label,
            layout,
            resources,
            managed_dependencies,
            instance_dependencies,
            unprepared_buffers,
            unstable_bindings,
        }
    }

    pub fn create_bindgroup(
        &self,
        allocator: &CornResourceAllocator,
        device: &RenderDevice,
        resources: &BindGroupAllocationResources,
    ) -> Option<BindGroup> {
        let entries = self.resolve(
            &allocator.buffers.entries,
            &allocator.instances.entries,
            resources,
        )?;
        Some(device.create_bind_group(self.label, &self.layout, &entries))
    }

    fn resolve<'a>(
        &'a self,
        buffers: &'a HashMap<CornResourceId, CornBuffer>,
        instances: &'a HashMap<Entity, CornInstanceData>,
        resources: &'a BindGroupAllocationResources,
    ) -> Option<Vec<BindGroupEntry<'a>>> {
        if self.has_unprepared_buffers() {
            return None;
        }
        self.resources
            .iter()
            .map(|(binding, resource)| {
                Some(BindGroupEntry {
                    binding: *binding,
                    resource: resource.get_resource(buffers, instances, resources)?,
                })
            })
            .collect()
    }

    pub fn managed_dependencies(&self) -> &HashSet<CornResourceId> {
        &self.managed_dependencies
    }
    pub fn instance_dependencies(&self) -> &HashSet<Entity> {
        &self.instance_dependencies
    }
    pub fn has_unprepared_buffers(&self) -> bool {
        !self.unprepared_buffers.is_empty()
    }

    pub fn prepare_buffers(&mut self, device: &RenderDevice) {
        for index in self.unprepared_buffers.drain() {
            if let CornBindGroupResource::UnpreparedBuffer(desc) = &self.resources[index].1 {
                self.resources[index].1 =
                    CornBindGroupResource::RawBuffer(desc.create_buffer(device));
            }
        }
    }
}

#[derive(Default, Clone)]
pub enum CornBindGroupResource {
    #[default]
    Empty,
    ManagedBuffer(CornResourceId),
    /// Resolves the entity's current instance buffer, including a pending generation
    /// destination. Dependencies follow the entity across replacement/storage changes.
    InstanceData(Entity),
    RawBuffer(Buffer),
    UnpreparedBuffer(CornBufferDesc),
    MeshUniformBuffer,
    MeshMetadataSlice(AssetId<Mesh>),
    Texture2d(AssetId<Image>),
    Sampler(AssetId<Image>)
}
impl CornBindGroupResource {
    fn get_resource<'a>(
        &'a self,
        buffers: &'a HashMap<CornResourceId, CornBuffer>,
        instances: &'a HashMap<Entity, CornInstanceData>,
        resources: &'a BindGroupAllocationResources,
    ) -> Option<BindingResource<'a>> {
        match self {
            Self::Empty | Self::UnpreparedBuffer(_) => None,
            Self::RawBuffer(buffer) => Some(buffer.as_entire_binding()),
            Self::ManagedBuffer(id) => Some(buffers.get(id)?.get_buffer()?.as_entire_binding()),
            Self::InstanceData(entity) => Some(
                buffers
                    .get(&instances.get(entity)?.buffer_id()?)?
                    .get_buffer()?
                    .as_entire_binding(),
            ),
            Self::MeshUniformBuffer => resources.corn_mesh_uniforms.binding(),
            Self::MeshMetadataSlice(mesh) => {
                resources.mesh_allocator.mesh_slabs(mesh)?;
                Some(
                    resources
                        .mesh_allocator
                        .mesh_metadata_slice(mesh)
                        .map(|slice| slice.buffer)
                        .unwrap_or(&resources.fallback_metadata.buffer)
                        .as_entire_binding(),
                )
            },
            Self::Texture2d(image) => Some(resources.gpu_images.get(*image)?.texture_view.into_binding()),
            Self::Sampler(image) => Some(resources.gpu_images.get(*image)?.sampler.into_binding())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource_allocator::{
        CornBuffer,
        tests::{gpu_world, layout, prepare},
    };

    #[test]
    #[ignore = "requires a Vulkan adapter"]
    fn gpu_resource_updates_remove_old_dependencies_and_dropped_handles() {
        let mut world = gpu_world();
        let layout = layout(&world);
        let entity = world.spawn_empty().id();
        let mut allocator = world.resource_mut::<CornResourceAllocator>();
        let a = allocator.allocate_buffer(CornBuffer::default());
        let b = allocator.allocate_buffer(CornBuffer::default());
        let reserved = allocator.reserve_bindgroup();
        allocator.insert_bindgroup(
            reserved,
            CornBindGroupDesc::new(
                None,
                layout,
                vec![
                    (0, CornBindGroupResource::ManagedBuffer(a)),
                    (1, CornBindGroupResource::InstanceData(entity)),
                ],
            ),
        );
        // Change resources before preparation; the first layout only has binding 0.
        allocator.update_bindgroup_resources(
            &reserved,
            vec![(0, CornBindGroupResource::ManagedBuffer(b))],
        );
        assert!(!allocator.bindgroups.buffer_dependencies.contains_key(&a));
        assert!(
            !allocator
                .bindgroups
                .instance_dependencies
                .contains_key(&entity)
        );
        assert!(allocator.bindgroups.buffer_dependencies[&b].contains(&reserved));
        allocator.deallocate_buffer(&a);
        assert!(allocator.bindgroup_exists(reserved));
        let handle = allocator.get_bindgroup_handle(&reserved).unwrap();
        let clone = handle.clone();
        drop(handle);
        drop(allocator);
        prepare(&mut world);
        assert!(
            world
                .resource::<CornResourceAllocator>()
                .get_bindgroup(reserved)
                .is_some()
        );
        drop(clone);
        prepare(&mut world);
        let allocator = world.resource::<CornResourceAllocator>();
        assert!(!allocator.bindgroup_exists(reserved));
        assert!(!allocator.bindgroups.buffer_dependencies.contains_key(&b));
        assert!(allocator.bindgroups.pending.is_empty());
        assert!(allocator.bindgroups.pending_buffers.is_empty());
    }

    #[test]
    #[ignore = "requires a Vulkan adapter"]
    fn gpu_inline_buffers_and_unstable_resources_reuse_exact_bindings() {
        let mut world = gpu_world();
        let layout = layout(&world);
        let group = world
            .resource_mut::<CornResourceAllocator>()
            .allocate_bindgroup(CornBindGroupDesc::new(
                None,
                layout,
                vec![(
                    0,
                    CornBindGroupResource::UnpreparedBuffer(CornBufferDesc::Data {
                        label: None,
                        usage: BufferUsages::STORAGE,
                        element_size: 4,
                        data: Box::new([1_u32; 4]),
                    }),
                )],
            ));
        prepare(&mut world);
        let first = world
            .resource::<CornResourceAllocator>()
            .get_bindgroup(group)
            .unwrap()
            .id();
        {
            let mut allocator = world.resource_mut::<CornResourceAllocator>();
            allocator.bindgroups.unstable.insert(group);
            allocator
                .bindgroups
                .entries
                .get_mut(&group)
                .unwrap()
                .desc
                .unstable_bindings = true;
            allocator.bindgroups.pending.insert(group);
        }
        prepare(&mut world);
        assert_eq!(
            world
                .resource::<CornResourceAllocator>()
                .get_bindgroup(group)
                .unwrap()
                .id(),
            first
        );
        let replacement = world
            .resource::<RenderDevice>()
            .create_buffer(&BufferDescriptor {
                label: None,
                size: 16,
                usage: BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
        world
            .resource_mut::<CornResourceAllocator>()
            .bindgroups
            .entries
            .get_mut(&group)
            .unwrap()
            .desc
            .resources[0]
            .1 = CornBindGroupResource::RawBuffer(replacement);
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
            .deallocate_bindgroup(group);
        assert!(
            world
                .resource::<CornResourceAllocator>()
                .bindgroups
                .unstable
                .is_empty()
        );
    }
}
