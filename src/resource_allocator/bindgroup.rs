use std::sync::{Arc, Weak};
use bevy::{
    prelude::*, ecs::system::SystemParam, 
    platform::collections::{HashMap, HashSet, hash_map::Entry}, 
    render::{
        mesh::{MeshMetadataFallbackBuffer, allocator::MeshAllocator},
        render_resource::*,
        renderer::RenderDevice,
    },
};
use crossbeam_channel::{Receiver, Sender};
use crate::mesh_binding::CornMeshUniforms;
use super::{CornResourceHandle, CornResourceId, CornResourceAllocator, buffer::{CornBufferDesc, CornBuffer}, instances::CornInstanceData};


/// Handle to a bindgroup, on drop of all handles, the corresponding resource is automatically dropped
#[derive(Debug, Clone)]
pub struct CornBindgroupHandle(Arc<CornResourceHandle>);
impl std::ops::Deref for CornBindgroupHandle{
    type Target = CornResourceId;
    fn deref(&self) -> &Self::Target {&self.0.id}
}

/// Handles the creation and management of bindgroups. Including buffer -> bindgroup coupling.
pub struct CornBindGroups {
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

    deallocate: Receiver<CornResourceId>,
    handle_sender: Sender<CornResourceId>,
    weak_handles: HashMap<CornResourceId, Weak<CornResourceHandle>>
}
impl Default for CornBindGroups{
    fn default() -> Self {
        let (handle_sender, deallocate) = crossbeam_channel::unbounded();
        Self {
            entries: default(),
            next_id: 0,
            pending: default(),
            pending_buffers: default(),
            unstable: default(),
            buffer_dependencies: default(),
            instance_dependencies: default(),
            deallocate,
            handle_sender,
            weak_handles: default()
        }
    }
}
impl CornBindGroups {
    /// Sets all bindgroups dependent on the buffer as pending, erasing prepared results.
    pub(super) fn invalidate_buffer(&mut self, id: &CornResourceId){
        let Some(dependencies) = self.buffer_dependencies.get(id)
            else {return;};
        for id in dependencies.iter(){
            if let Some(bindgroup) = self.entries.get_mut(id){
                bindgroup.bindgroup = None;
                bindgroup.bindings.clear();
                self.pending.insert(*id);
            }
        }
    }
    /// deallocates any dependent bindgroups
    pub(super) fn deallocate_buffer(&mut self, id: &CornResourceId){
        let Some(dependencies) = self.buffer_dependencies.remove(id)
            else {return;};
        for id in dependencies{self.deallocate_bindroup(id);}
    }
    /// Sets all bindgroups dependent on the entity as pending, erasing prepared results.
    pub(super) fn invalidate_instance(&mut self, entity: Entity) {
        let Some(dependencies) = self.instance_dependencies.get(&entity)
            else {return;};
        for id in dependencies.iter(){
            if let Some(bindgroup) = self.entries.get_mut(id){
                bindgroup.bindgroup = None;
                bindgroup.bindings.clear();
                self.pending.insert(*id);
            }
        }
    }
    /// Deallocates all bindgroups dependent on an instance buffer
    pub(super) fn deallocate_instance(&mut self, entity: Entity) {
        let Some(dependencies) = self.instance_dependencies.remove(&entity)
            else {return;};
        for id in dependencies{self.deallocate_bindroup(id);}
    }
    /// Stores a desc at an id, updating the various sets
    fn store_bindgroup(&mut self, id: CornResourceId, desc: CornBindGroupDesc){
        for buffer_id in desc.managed_dependencies.iter().copied(){
            self.buffer_dependencies.entry(buffer_id).or_default().insert(id);
        }
        for entity in desc.instance_dependencies.iter().copied(){
            self.instance_dependencies.entry(entity).or_default().insert(id);
        }
        if desc.has_unprepared_buffers() {self.pending_buffers.insert(id);}
        if desc.unstable_bindings {self.unstable.insert(id);}
        if !desc.has_unprepared_buffers() && !desc.unstable_bindings {self.pending.insert(id);} 
        self.entries.insert(id, CornBindGroup::new(desc));
    }

    /// Produces a handle for a specific buffer
    pub fn get_handle(&mut self, id: &CornResourceId) -> Option<CornBindgroupHandle>{
        if !self.entries.contains_key(id) {None}
        else {
            let Self{
                weak_handles, 
                handle_sender, 
                ..
            } = self;
            match weak_handles.entry(*id) {
                Entry::Occupied(mut entry) => {
                    if let Some(handle) = entry.get().upgrade() {
                        Some(CornBindgroupHandle(handle))
                    } else {
                        let handle = Arc::new(CornResourceHandle { 
                            id: *id, 
                            drop_sender: handle_sender.clone() 
                        });
                        entry.insert(Arc::<CornResourceHandle>::downgrade(&handle));
                        Some(CornBindgroupHandle(handle))
                    }
                }
                Entry::Vacant(entry) => {
                    let handle = Arc::new(CornResourceHandle { 
                        id: *id, 
                        drop_sender: handle_sender.clone() 
                    });
                    entry.insert(Arc::<CornResourceHandle>::downgrade(&handle));
                    Some(CornBindgroupHandle(handle))
                }
            }
        }
    }
    /// Allocates a new bindgroup returning the id.
    pub fn allocate_bindgroup(&mut self, desc: CornBindGroupDesc) -> CornResourceId{
        let id = self.next_id; self.next_id += 1;
        self.store_bindgroup(id, desc);
        id
    }
    /// Inserts an unprepared bindgroup with id into the allocator
    pub fn insert_bindgroup(&mut self, id: CornResourceId, desc: CornBindGroupDesc){
        self.deallocate_bindroup(id);
        self.store_bindgroup(id, desc);
    }
    /// Destroys an allocated bindgroup from id.
    pub fn deallocate_bindroup(&mut self, id: CornResourceId){
        self.pending.remove(&id);
        self.pending_buffers.remove(&id);
        self.unstable.remove(&id);
        let Some(bindgroup) = self.entries.remove(&id) else {return;};
        for buffer_id in bindgroup.desc.managed_dependencies{
            if let Some(set) = self.buffer_dependencies.get_mut(&buffer_id){
                set.remove(&id);
            }
        }
        for entity in bindgroup.desc.instance_dependencies{
            if let Some(set) = self.instance_dependencies.get_mut(&entity){
                set.remove(&id);
            }
        }
    }
    /// Allows for mutating the resources attached to a bindgroup
    pub fn update_bindgroup_resources(&mut self, id: CornResourceId, resources: Vec<(u32, CornBindGroupResource)>) {
        let Some(bg) = self.entries.remove(&id) else {return;};
        let CornBindGroupDesc{label, layout, ..} = bg.desc;
        let desc = CornBindGroupDesc::new(label, layout, resources);
        self.insert_bindgroup(id, desc);
    }
    /// Checks if a bindgroup id refers to a cached bindgroup
    pub fn bindgroup_exists(&self, id: CornResourceId) -> bool {self.entries.contains_key(&id)}
    /// Gets the bindgroup of the id. returns None if it doesn't exist or if it has not been prepared yet
    pub fn get_bindgroup(&self, id: CornResourceId) -> Option<&BindGroup>{
        self.entries.get(&id)
            .and_then(|bg| bg.bindgroup.as_ref())
    }
    
    /// Creates any buffers owned by the bindgroup.
    pub(super) fn prepare_buffers(&mut self, device: &RenderDevice){
        let Self{entries, pending_buffers, pending, ..} = self;
        for id in pending_buffers.drain(){
            let Some(entry) = entries.get_mut(&id) else {continue;};
            entry.desc.prepare_buffers(&device);
            if !entry.desc.unstable_bindings {pending.insert(id);}
        }
    }
    /// Creates the bindgroups, destroys any dropped bindgroup
    pub(super) fn prepare_bindgroups(
        &mut self,
        buffers: &HashMap<CornResourceId, CornBuffer>,
        instances: &HashMap<Entity, CornInstanceData>,
        device: &RenderDevice,
        resources: BindGroupAllocationResources
    ){
        while let Ok(bindgroup) = self.deallocate.try_recv(){
            self.deallocate_bindroup(bindgroup);
        }
        let Self{pending, unstable, entries, ..} = self;
        for id in pending.drain().chain(unstable.iter().copied()){
            let Some(bindgroup) = entries.get_mut(&id) else {continue;};
            bindgroup.prepare(buffers, instances, device, &resources);
        }
    }
}

/// Keep actual handles, offsets, and sizes for exact comparison of unstable bindings.
/// Comparing only resource sizes would miss replacement with an equally sized buffer.
#[derive(Clone)]
struct OwnedBufferBinding {
    buffer: Buffer,
    offset: u64,
    size: Option<BufferSize>,
}
impl OwnedBufferBinding {
    fn matches(&self, binding: &BindingResource) -> bool {
        match binding{
            BindingResource::Buffer(binding) => {
                &*self.buffer == binding.buffer && 
                self.offset == binding.offset && 
                self.size == binding.size
            }
            _ => {false}
        }
    }
}

#[derive(Clone)]
struct CornBindGroup {
    desc: CornBindGroupDesc,
    bindgroup: Option<BindGroup>,
    bindings: Vec<OwnedBufferBinding>
}
impl CornBindGroup {
    fn new(desc: CornBindGroupDesc) -> Self{
        Self{bindings: Vec::with_capacity(desc.resources.len()), desc, bindgroup: None}
    }
    fn prepare(
        &mut self,
        buffers: &HashMap<CornResourceId, CornBuffer>,
        instances: &HashMap<Entity, CornInstanceData>,
        device: &RenderDevice,
        resources: &BindGroupAllocationResources,
    ) {
        let Some(entries) = self.desc.resolve(buffers, instances, resources) else {
            self.bindgroup = None;
            self.bindings = vec![];
            return;
        };
        if self.bindgroup.is_some() && 
            self.bindings.len() == entries.len() && 
            self.bindings.iter().zip(&entries).all(
                |(cached, entry)| cached.matches(&entry.resource)
            ) 
        {return;}
        let bindings = entries
            .iter()
            .map(|entry| {
                let BindingResource::Buffer(binding) = &entry.resource else {
                    unreachable!("Corn bind group resources currently contain only buffers");
                };
                OwnedBufferBinding {
                    buffer: binding.buffer.clone().into(),
                    offset: binding.offset,
                    size: binding.size,
                }
            })
            .collect();
        self.bindgroup = Some(device.create_bind_group(self.desc.label, &self.desc.layout, &entries));
        self.bindings = bindings;
    }
}

#[derive(SystemParam)]
pub struct BindGroupAllocationResources<'w> {
    corn_mesh_uniforms: Res<'w, CornMeshUniforms>,
    mesh_allocator: Res<'w, MeshAllocator>,
    fallback_metadata: Res<'w, MeshMetadataFallbackBuffer>,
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
                | CornBindGroupResource::MeshMetadataSlice(_) => {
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
        if self.has_unprepared_buffers() {return None;}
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
                self.resources[index].1 = CornBindGroupResource::RawBuffer(desc.create_buffer(device));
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
            Self::ManagedBuffer(id) => Some(buffers
                .get(id)?
                .get_buffer()?
                .as_entire_binding()),
            Self::InstanceData(entity) => Some(buffers
                .get(&instances.get(entity)?.buffer_id()?)?
                .get_buffer()?
                .as_entire_binding()),
            Self::MeshUniformBuffer => resources.corn_mesh_uniforms.binding(),
            Self::MeshMetadataSlice(mesh) => {
                resources.mesh_allocator.mesh_slabs(mesh)?;
                Some(resources
                    .mesh_allocator
                    .mesh_metadata_slice(mesh)
                    .map(|slice| slice.buffer)
                    .unwrap_or(&resources.fallback_metadata.buffer)
                    .as_entire_binding())
            }
        }
    }
}

