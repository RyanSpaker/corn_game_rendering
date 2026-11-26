use bevy::{
    asset::UntypedAssetId, ecs::system::SystemParam, platform::collections::{HashMap, HashSet}, prelude::*, render::{Render, RenderApp, RenderSystems, mesh::{MeshMetadataFallbackBuffer, allocator::MeshAllocator}, render_resource::*, renderer::{RenderDevice, RenderQueue}}
};
use bytemuck::Pod;

use crate::mesh_binding::CornMeshUniforms;

/// An index into the hashmaps of CornRenderAllocator. used to describe both bindgroups and buffers, with ids overlapping between them.
pub type CornResourceId = usize;

/// Render Resource which handles the creation of render resources (bind group, buffers).
/// It allows systems to queue the creation of a resource at any point, with the resource creation delayed until the correct render set.
#[derive(Default, Resource)]
pub struct CornResourceAllocator{
    /// Set of all cached buffers
    buffers: HashMap<CornResourceId, CornBuffer>,
    /// Next id to be given out as a buffer id
    next_buffer_id: CornResourceId,
    /// List of unprepared buffer indices
    unprepared_buffers: HashSet<CornResourceId>,

    /// A tracked map of buffer ids owned by an asset id, used by the unload method of render asset to free up stale resources.
    owned_buffers: HashMap<UntypedAssetId, HashSet<CornResourceId>>,
    
    /// Set of all cached bindgroups
    bindgroups: HashMap<CornResourceId, CornBindGroup>,
    /// Next id to be given out as a bindgroup id
    next_bindgroup_id: CornResourceId,
    /// Set of bindgroups with unprepared buffers in them
    unprepared_buffer_bindgroups: HashSet<CornResourceId>,
    /// List of unprepared bindgroup indices
    unprepared_bindgroups: HashSet<CornResourceId>,
    /// Set of bindgroups needing pre frame generation due to unstable resources.
    unstable_bindgroups: HashSet<CornResourceId>,
    /// Map from buffer id to a list of bindgroups that depend on that buffer
    dependencies: HashMap<CornResourceId, HashSet<CornResourceId>>,
    /// A tracked map of buffer ids owned by an asset id, used by the unload method of render asset to free up stale resources.
    owned_bindgroups: HashMap<UntypedAssetId, HashSet<CornResourceId>>,
}
impl CornResourceAllocator{
    /// Adds a set of buffers as owned by an asset
    pub fn add_owned_buffers(&mut self, id: UntypedAssetId, buffers: impl IntoIterator<Item = CornResourceId>){
        if let Some(owned) = self.owned_buffers.get_mut(&id) {
            owned.extend(buffers.into_iter());
        }else {
            self.owned_buffers.insert(id, buffers.into_iter().collect());
        }
    }
    /// Adds a set of bindgroups as owned by an asset
    pub fn add_owned_bindgroups(&mut self, id: UntypedAssetId, bindgroups: impl IntoIterator<Item = CornResourceId>){
        if let Some(owned) = self.owned_bindgroups.get_mut(&id) {
            owned.extend(bindgroups.into_iter());
        }else {
            self.owned_bindgroups.insert(id, bindgroups.into_iter().collect());
        }
    }
    /// Deallocates all owned resources of an asset
    pub fn deallocate_owned_resources(&mut self, id: UntypedAssetId){
        if let Some(buffers) = self.owned_buffers.remove(&id){
            for buffer in buffers {self.deallocate_buffer(&buffer);}
        }
        if let Some(bindgroups) = self.owned_bindgroups.remove(&id) {
            for bindgroup in bindgroups {self.deallocate_bindroup(bindgroup);}
        }
    }
    
    /// Queues an allocation of a buffer
    pub fn allocate_buffer(&mut self, desc: CornBufferDesc) -> CornResourceId{
        let id = self.next_buffer_id;
        self.next_buffer_id += 1;
        self.insert_buffer(id, desc);
        id
    }
    /// Inserts an unprepared buffer with id into the allocator
    pub fn insert_buffer(&mut self, id: CornResourceId, desc: CornBufferDesc){
        self.buffers.insert(id, CornBuffer::Unprepared(desc));
        self.unprepared_buffers.insert(id);
        // destroy dependent bindgroups and have them become unprepared again
        if let Some(set) = self.dependencies.get(&id){
            for bindgroup_id in set.iter(){
                let Some(bindgroup) = self.bindgroups.get_mut(bindgroup_id) else {continue;};
                bindgroup.set_stale();
                self.unprepared_bindgroups.insert(*bindgroup_id);
            }
        }
    }
    /// Deallocates a buffer
    pub fn deallocate_buffer(&mut self, id: &CornResourceId){
        self.buffers.remove(id);
        self.unprepared_buffers.remove(id);
        // deallocate any dependent bindgroups
        if let Some(set) = self.dependencies.remove(id){
            for bindgroup_id in set{
                self.deallocate_bindroup(bindgroup_id);
            }
        }
    }
    /// Resets the buffer to use data, reinitializing the buffer only if it's length changed.
    /// Returns true if it's length changed
    pub fn update_buffer_data(&mut self, id: &CornResourceId, data: Box<dyn BufferData>) -> bool{
        let Some(buffer) = self.buffers.get_mut(id) 
        else {panic!("Tried to update buffer id that does not exist");};
        self.unprepared_buffers.insert(*id);
        let reinit = buffer.update(data);
        if reinit {
            // mark stale
            if let Some(set) = self.dependencies.get(id){
                for bindgroup_id in set.iter(){
                    let Some(bindgroup) = self.bindgroups.get_mut(bindgroup_id) else {continue;};
                    bindgroup.set_stale();
                    self.unprepared_bindgroups.insert(*bindgroup_id);
                }
            }
        }
        reinit
    }
    /// checks if a buffer id refers to a cached buffer
    pub fn buffer_exists(&self, id: &CornResourceId) -> bool {self.buffers.contains_key(id)}
    /// Gets the buffer corresponding to the id. If it doesn't exist, or has not been prepared yet, return None
    pub fn get_buffer(&self, id: &CornResourceId) -> Option<&Buffer>{
        self.buffers.get(id).and_then(CornBuffer::get_buffer)
    }
    /// Gets the length of the buffer
    pub fn buffer_size(&self, id: &CornResourceId) -> Option<u64>{
        self.buffers.get(id).and_then(|buffer| {buffer.size()})
    }
    /// Whether the buffer is fully ready for use
    pub fn buffer_ready(&self, id: &CornResourceId) -> bool{
        match self.buffers.get(id) {
            Some(CornBuffer::Prepared(_)) => true,
            _ => false
        }
    }
    /// System which prepares all non-prepared buffers
    pub fn prepare_buffers(
        allocator: ResMut<CornResourceAllocator>,
        device: Res<RenderDevice>,
        queue: Res<RenderQueue>
    ){
        let CornResourceAllocator { 
            buffers,
            unprepared_buffers,
            unprepared_buffer_bindgroups,
            bindgroups,
            ..
        } = allocator.into_inner();
        for id in unprepared_buffers.drain(){
            match buffers.get_mut(&id){
                None => panic!("Cached unprepared corn buffer id not found in buffer map"),
                Some(buffer) => buffer.prepare(&device, &queue),
            }
        }
        for id in unprepared_buffer_bindgroups.drain(){
            match bindgroups.get_mut(&id){
                None => panic!("Cached unprepared bindgroup id with unprepared buffer not found in bindgroup map"),
                Some(bindgroup) => bindgroup.prepare_buffers(&device),
            }
        }
    }
    
    /// Queues an allocation of a bindgroup
    pub fn allocate_bindgroup(&mut self, desc: CornBindGroupDesc) -> CornResourceId{
        let id = self.next_bindgroup_id;
        self.next_bindgroup_id += 1;
        self.insert_bindgroup(id, desc);
        id
    }
    /// Inserts an unprepared bindgroup with id into the allocator
    pub fn insert_bindgroup(&mut self, id: CornResourceId, desc: CornBindGroupDesc){
        self.deallocate_bindroup(id);
        for buffer_id in desc.managed_dependencies.iter(){
            self.dependencies.entry(*buffer_id).or_default().insert(id);
        }
        if desc.has_unprepared_buffers() {self.unprepared_buffer_bindgroups.insert(id);}
        if desc.unstable_bindings {self.unstable_bindgroups.insert(id);}
        self.bindgroups.insert(id, CornBindGroup::Unprepared(desc));
        self.unprepared_bindgroups.insert(id);
    }
    /// Allows for mutating the resources attached to a bindgroup
    pub fn update_bindgroup_resources(&mut self, id: CornResourceId, resources: Vec<(u32, CornBindGroupResource)>) {
        let Some(bg) = self.bindgroups.remove(&id) else {return;};
        let desc = match bg {
            CornBindGroup::Prepared {desc, ..} | CornBindGroup::Unprepared(desc) => desc,
            _ => panic!("Tried to update Empty bindgroup")
        };
        for buffer_id in desc.managed_dependencies(){
            if let Some(set) = self.dependencies.get_mut(buffer_id){
                set.remove(&id);
            }
        }
        let CornBindGroupDesc{label, layout, ..} = desc;
        let desc = CornBindGroupDesc::new(label, layout, resources);
        self.insert_bindgroup(id, desc);
    }
    /// Destroys an allocated bindgroup from id.
    pub fn deallocate_bindroup(&mut self, id: CornResourceId){
        self.unprepared_buffer_bindgroups.remove(&id);
        self.unprepared_bindgroups.remove(&id);
        self.unstable_bindgroups.remove(&id);
        let Some(bindgroup) = self.bindgroups.remove(&id) else {return;};
        let Some(desc) = bindgroup.desc() else {return;};
        for buffer_id in desc.managed_dependencies(){
            if let Some(set) = self.dependencies.get_mut(buffer_id){
                set.remove(&id);
            }
        }
    }
    /// Checks if a bindgroup id refers to a cached bindgroup
    pub fn bindgroup_exists(&self, id: CornResourceId) -> bool {self.bindgroups.contains_key(&id)}
    /// Gets the bindgroup of the id. returns None if it doesn't exist or if it has not been prepared yet
    pub fn get_bindgroup(&self, id: CornResourceId) -> Option<&BindGroup>{
        self.bindgroups.get(&id).and_then(|bg| match bg{
            CornBindGroup::Prepared { bindgroup, .. } => Some(bindgroup),
            _ => None
        })
    }
    /// System which prepares all bindgroups
    pub fn prepare_bindgroups(
        allocator: ResMut<CornResourceAllocator>,
        device: Res<RenderDevice>,
        resources: BindGroupAllocationResources,
        mut failed: Local<HashSet<CornResourceId>>
    ){
        let CornResourceAllocator {
            buffers,
            bindgroups, 
            unprepared_bindgroups, 
            unstable_bindgroups,
            ..
        } = allocator.into_inner();
        unprepared_bindgroups.extend(unstable_bindgroups.iter().copied());
        for id in unprepared_bindgroups.drain(){
            let Some(bindgroup) = bindgroups.get_mut(&id) else {continue;};
            if !bindgroup.prepare(buffers, &device, &resources) {failed.insert(id);}
        }
        unprepared_bindgroups.extend(failed.drain());
    }
}

#[derive(Default, Clone)]
enum CornBuffer{
    #[default] Empty,
    Unprepared(CornBufferDesc),
    Stale{
        buffer: Buffer,
        offset: u64,
        data: Box<dyn BufferData>
    },
    Prepared(Buffer)
}
impl CornBuffer{
    fn size(&self) -> Option<u64>{
        match self{
            Self::Empty => None,
            Self::Unprepared(desc) => Some(desc.size()),
            Self::Prepared(buffer) => Some(buffer.size()),
            Self::Stale { buffer, ..} => Some(buffer.size())
        }
    }
    fn get_buffer(&self) -> Option<&Buffer>{
        match self{
            Self::Prepared(buffer) | Self::Stale { buffer, .. } => Some(buffer),
            _ => None
        }
    }
    fn prepare(&mut self, device: &RenderDevice, queue: &RenderQueue){
        if let CornBuffer::Prepared {..} = self {return;}
        match self{
            CornBuffer::Unprepared(desc) => *self = CornBuffer::Prepared(desc.create_buffer(device)),
            CornBuffer::Stale { buffer, offset, data } => {
                queue.write_buffer(buffer, *offset, data.as_bytes());
                *self = Self::Prepared(buffer.to_owned())
            },
            CornBuffer::Empty => panic!("Tried to prepare Empty buffer"),
            _ => {}
        };
    }
    /// Changes data of buffer, reinitializing if length changed. returns true if it became unprepared.
    fn update(&mut self, data: Box<dyn BufferData>) -> bool {
        let mut reinit = false;
        match self{
            CornBuffer::Empty => panic!("Cannot update empty buffer"),
            CornBuffer::Unprepared(desc) => *desc = CornBufferDesc::Data { 
                label: desc.label(), data, usage: desc.usage() 
            },
            CornBuffer::Prepared(buffer) | CornBuffer::Stale { buffer, ..} => {
                if buffer.size() != data.len() as u64{
                    reinit = true;
                    *self = CornBuffer::Unprepared(CornBufferDesc::Data { label: None, data, usage: buffer.usage() });
                } else {
                    *self = CornBuffer::Stale { buffer: buffer.clone(), offset: 0, data }
                }
            }
        }
        reinit
    }
}

pub trait BufferData: Send+Sync{
    fn as_bytes(&self) -> &[u8];
    fn len(&self) -> usize;
    fn clone_box(&self) -> Box<dyn BufferData>;
}
impl<T: Pod+Clone+Send+Sync> BufferData for Vec<T>{
    fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(self)
    }
    fn len(&self) -> usize {
        self.len()*size_of::<T>()
    }
    fn clone_box(&self) -> Box<dyn BufferData> {
        Box::new(self.clone())
    }
}
/// Share CPU generation results with deferred uploads without copying instances.
/// The wrapper keeps BufferData's byte length distinct from Vec's element count.
pub struct SharedBufferData<T>(pub std::sync::Arc<Vec<T>>);
impl<T: Pod+Send+Sync+'static> BufferData for SharedBufferData<T> {
    fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(self.0.as_slice())
    }
    fn len(&self) -> usize {
        self.0.as_slice().len() * size_of::<T>()
    }
    fn clone_box(&self) -> Box<dyn BufferData> {
        Box::new(Self(std::sync::Arc::clone(&self.0)))
    }
}
impl<T: Pod+Clone+Send+Sync> BufferData for [T; 1]{
    fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(self)
    }
    fn len(&self) -> usize {
        size_of::<T>()
    }
    fn clone_box(&self) -> Box<dyn BufferData> {
        Box::new(self.clone())
    }
}

impl Clone for Box<dyn BufferData>{
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

/// Description of a buffer to be created
#[derive(Clone)]
pub enum CornBufferDesc{
    Blank{
        label: Option<&'static str>,
        size: u64,
        usage: BufferUsages,
        mapped_at_creation: bool,
    },
    Data{
        label: Option<&'static str>,
        data: Box<dyn BufferData>,
        usage: BufferUsages,
    }
}
impl CornBufferDesc{
    pub fn usage(&self) -> BufferUsages{
        match self{
            Self::Blank {usage, ..} => *usage, 
            Self::Data {usage, ..} => *usage
        }
    }
    pub fn label(&self) -> Option<&'static str>{
        match self{
            Self::Blank {label, ..} => *label, 
            Self::Data {label, ..} => *label
        }
    }
    pub fn size(&self) -> u64{
        match self{
            Self::Blank {size, ..} => *size, 
            Self::Data {data, ..} => data.len() as u64
        }
    }
    pub fn create_buffer(&self, render_device: &RenderDevice) -> Buffer{
        match self{
            &Self::Blank { 
                label, 
                size, 
                usage, 
                mapped_at_creation 
            } => render_device.create_buffer(&BufferDescriptor { 
                label, 
                size, 
                usage, 
                mapped_at_creation 
            }),
            Self::Data { 
                label, 
                data, 
                usage 
            } => render_device.create_buffer_with_data(&BufferInitDescriptor {
                label: *label, 
                contents: data.as_bytes(), 
                usage: *usage | BufferUsages::COPY_DST
            })
        }
    }
}

#[derive(Default, Clone)]
enum CornBindGroup{
    #[default] Empty,
    Unprepared(CornBindGroupDesc),
    Prepared{
        bindgroup: BindGroup,
        desc: CornBindGroupDesc
    }
}
impl CornBindGroup{
    /// Attempts to prepare this bindgroup, returns true if successful (or already prepared)
    fn prepare(
        &mut self, 
        buffers: &HashMap<CornResourceId, CornBuffer>, 
        device: &RenderDevice,
        resources: &BindGroupAllocationResources
    ) -> bool {
        let mut success = true;
        *self = match std::mem::take(self){
            CornBindGroup::Unprepared(desc) | CornBindGroup::Prepared {desc, ..} => {
                if let Some(bindgroup) = desc.create_bindgroup_with_buffers(buffers, device, resources) {
                    CornBindGroup::Prepared { bindgroup, desc }
                } else {
                    success = false;
                    CornBindGroup::Unprepared(desc)
                }
            },
            CornBindGroup::Empty => panic!("Tried to prepare Empty bindgroup"),
        };
        success
    }
    fn desc(&self) -> Option<&CornBindGroupDesc> {
        match self{
            Self::Empty => None,
            Self::Prepared {desc, ..} | Self::Unprepared(desc) => Some(desc)
        }
    }
    fn prepare_buffers(&mut self, device: &RenderDevice){
        let CornBindGroup::Unprepared(desc) = self else {return;};
        desc.prepare_buffers(device);
    }
    fn set_stale(&mut self){
        *self = match std::mem::take(self){
            Self::Prepared {desc, ..} => Self::Unprepared(desc),
            default => default
        };
    }
}

#[derive(SystemParam)]
pub struct BindGroupAllocationResources<'w>{
    corn_mesh_uniforms: Res<'w, CornMeshUniforms>,
    mesh_allocator: Res<'w, MeshAllocator>,
    fallback_metadata: Res<'w, MeshMetadataFallbackBuffer>
}

/// Description of a bindgroup to be created
#[derive(Clone)]
pub struct CornBindGroupDesc{
    label: Option<&'static str>,
    layout: BindGroupLayout,
    /// List of (binding, resource)
    resources: Vec<(u32, CornBindGroupResource)>,
    managed_dependencies: HashSet<CornResourceId>,
    unprepared_buffers: HashSet<usize>,
    unstable_bindings: bool,
}
impl CornBindGroupDesc{
    /// Creates a new desc
    pub fn new(
        label: Option<&'static str>, 
        layout: BindGroupLayout, 
        resources: Vec<(u32, CornBindGroupResource)>
    ) -> Self {
        let mut managed_dependencies = HashSet::default();
        let mut unprepared_buffers = HashSet::default();
        let mut unstable_bindings = false;
        for (i, (_, res)) in resources.iter().enumerate(){
            match res{
                CornBindGroupResource::UnpreparedBuffer(_) => {unprepared_buffers.insert(i);},
                CornBindGroupResource::ManagedBuffer(id) => {managed_dependencies.insert(*id);},
                CornBindGroupResource::MeshUniformBuffer | CornBindGroupResource::MeshMetadataSlice(_) => {unstable_bindings = true;},
                _ => {}
            };
        }
        Self{label, layout, resources, managed_dependencies, unprepared_buffers, unstable_bindings}
    }
    /// Attempts to create a bindgroup from this descriptor. Resolves stored resources into their binding. 
    /// Returns None if resources have not been initialized yet.
    pub fn create_bindgroup(&self, allocator: &CornResourceAllocator, device: &RenderDevice, resources: &BindGroupAllocationResources) -> Option<BindGroup>{
        self.create_bindgroup_with_buffers(&allocator.buffers, device, resources)
    }
    // Only the buffer map is needed, so preparation can borrow bindgroups separately.
    fn create_bindgroup_with_buffers(
        &self, 
        buffers: &HashMap<CornResourceId, CornBuffer>, 
        device: &RenderDevice,
        allocation_resources: &BindGroupAllocationResources,
    ) -> Option<BindGroup>{
        if !self.unprepared_buffers.is_empty() {return None;}
        let mut resources = Vec::with_capacity(self.resources.len());
        for (binding, resource) in self.resources.iter(){
            let Some(resource) = resource.get_resource(buffers, &allocation_resources) else{return None;};
            resources.push(BindGroupEntry{
                binding: *binding,
                resource
            });
        }
        Some(device.create_bind_group(
            self.label,
            &self.layout,
            &resources
        ))
    }
    pub fn managed_dependencies(&self) -> &HashSet<CornResourceId>{&self.managed_dependencies}
    pub fn has_unprepared_buffers(&self) -> bool{!self.unprepared_buffers.is_empty()}
    /// Creates any UnpreparedBuffers in this descriptors resources set, and turns them into RawBuffer
    pub fn prepare_buffers(&mut self, device: &RenderDevice) {
        let Self {resources, unprepared_buffers, ..} = self;
        for i in unprepared_buffers.drain() {
            let Some((_, resource)) = resources.get_mut(i) else {continue;};
            if let CornBindGroupResource::UnpreparedBuffer(desc) = resource{
                let buffer = desc.create_buffer(device);
                *resource = CornBindGroupResource::RawBuffer(buffer);
            }
        }
    }
}

#[derive(Default, Clone)]
pub enum CornBindGroupResource{
    #[default] Empty,
    ManagedBuffer(CornResourceId),
    RawBuffer(Buffer),
    UnpreparedBuffer(CornBufferDesc),
    /// References an index of the CornMeshUniforms resource
    MeshUniformBuffer,
    /// References a slice of the MeshMetadata buffer
    MeshMetadataSlice(AssetId<Mesh>),

    // TODO: More resource types like images and samplers and what not
}
impl CornBindGroupResource{
    fn get_resource<'a>(
        &'a self, 
        buffers: &'a HashMap<CornResourceId, CornBuffer>,
        BindGroupAllocationResources { 
            corn_mesh_uniforms, 
            mesh_allocator, 
            fallback_metadata 
        }: &'a BindGroupAllocationResources
    ) -> Option<BindingResource<'a>>{
        match self{
            Self::Empty => None,
            Self::UnpreparedBuffer(_) => None, // unprepared buffers are converted into one of the other types in RenderSet::PrepareBuffers
            Self::RawBuffer(buffer) => Some(buffer.as_entire_binding()),
            Self::ManagedBuffer(id) => buffers.get(id).and_then(CornBuffer::get_buffer).map(|b| b.as_entire_binding()),
            Self::MeshUniformBuffer => corn_mesh_uniforms.binding(),
            Self::MeshMetadataSlice(mesh) => {
                if mesh_allocator.mesh_slabs(mesh).is_some() {
                    Some(mesh_allocator.mesh_metadata_slice(mesh)
                        .map(|slice| slice.buffer)
                        .unwrap_or(&fallback_metadata.buffer)
                        .as_entire_binding())
                } else {
                    None
                }
            }
        }
    }
}

pub fn install(app: &mut App) {
    app.sub_app_mut(RenderApp)
        .init_resource::<CornResourceAllocator>()
        .add_systems(Render, (
            CornResourceAllocator::prepare_buffers.in_set(RenderSystems::PrepareResources),
            CornResourceAllocator::prepare_bindgroups.in_set(RenderSystems::PrepareBindGroups)
        ));
}
