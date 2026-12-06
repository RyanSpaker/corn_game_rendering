pub mod buffer;
pub mod bindgroup;
pub mod instances;

use std::sync::{Arc, Weak};

use bevy::{
    platform::collections::{HashMap, hash_map::Entry}, prelude::*, render::{
        Render, RenderApp, RenderSystems, renderer::{RenderDevice, RenderQueue},
    },
};
use crossbeam_channel::{Receiver, Sender};

pub use self::{
    buffer::{CornBufferHandle, CornBuffers, CornBufferDesc, BufferData, SharedBufferData},
    bindgroup::{CornBindGroupDesc, CornBindGroupResource, CornBindgroupHandle, CornBindGroups},
    instances::CornInstances
};

/// Buffer and bind group IDs have separate namespaces. IDs are never reused.
pub type CornResourceId = usize;

#[derive(Debug)]
struct CornResourceHandle{
    id: CornResourceId,
    drop_sender: Sender<CornResourceId>
}
impl Drop for CornResourceHandle{
    fn drop(&mut self) {
        self.drop_sender.send(self.id);
    }
}
pub struct HandleDropIter<'a> {
    deallocator: &'a mut HandleManager,
}
impl<'a> Iterator for HandleDropIter<'a>{
    type Item = CornResourceId;

    fn next(&mut self) -> Option<Self::Item> {
        self.deallocator.recv_dropped()
    }
}

struct HandleManager{
    drop_reciever: Receiver<CornResourceId>,
    drop_sender: Sender<CornResourceId>,
    weak_handles: HashMap<CornResourceId, Weak<CornResourceHandle>>
}
impl Default for HandleManager{
    fn default() -> Self {
        let (drop_sender, drop_reciever) = crossbeam_channel::unbounded();
        Self{drop_reciever, drop_sender, weak_handles: default()}
    }
}
impl HandleManager{
    fn get_dropped<'a>(&'a mut self) -> HandleDropIter<'a>{
        HandleDropIter { deallocator: self }
    }
    fn recv_dropped(&mut self) -> Option<CornResourceId>{
        self.drop_reciever.try_recv().ok()
    }
    fn get_handle(&mut self, id: CornResourceId) -> Arc<CornResourceHandle>{
        let HandleManager{
            weak_handles, 
            drop_sender, 
            ..
        } = self;
        match weak_handles.entry(id) {
            Entry::Occupied(mut entry) => {
                if let Some(handle) = entry.get().upgrade() {
                    handle
                } else {
                    let handle = Arc::new(CornResourceHandle { 
                        id, 
                        drop_sender: drop_sender.clone() 
                    });
                    entry.insert(Arc::<CornResourceHandle>::downgrade(&handle));
                    handle
                }
            }
            Entry::Vacant(entry) => {
                let handle = Arc::new(CornResourceHandle { 
                    id,
                    drop_sender: drop_sender.clone() 
                });
                entry.insert(Arc::<CornResourceHandle>::downgrade(&handle));
                handle
            }
        }
    }
}


/// Queues render resources for the appropriate prepare sets. Instance storage is
/// selected by extraction; generation can subsequently supply either CPU or GPU data.
#[derive(Default, Resource)]
pub struct CornResourceAllocator {
    pub buffers: CornBuffers,
    pub bindgroups: CornBindGroups,
    pub instances: CornInstances,
}
impl CornResourceAllocator {
    /// Inserts a buffer into the allocator. Marks dependent bindgroups for recreation.
    pub fn insert_buffer(&mut self, id: CornResourceId, desc: CornBufferDesc) {
        self.buffers.insert_buffer(id, desc);
        self.bindgroups.invalidate_buffer(&id);
    }
    /// Removes a buffer and its managed bind groups.
    pub fn deallocate_buffer(&mut self, id: &CornResourceId) {
        self.buffers.deallocate_buffer(id);
        self.bindgroups.deallocate_buffer(id);
    }
    /// Updates bytes, preserving the GPU allocation when its size and usage permit.
    /// Returns whether a new allocation is required.
    pub fn update_buffer_data(&mut self, id: &CornResourceId, data: Box<dyn BufferData>) -> bool {
        let reallocated = self.buffers.update_buffer_data(id, data);
        if reallocated {self.bindgroups.invalidate_buffer(id);}
        reallocated
    }

    /// Visits only queued buffers, inline buffers, uploads, and readback completions.
    pub fn prepare_buffers(
        allocator: ResMut<Self>,
        device: Res<RenderDevice>,
        queue: Res<RenderQueue>,
    ) {
        let allocator = allocator.into_inner();
        allocator.poll_async();

        // if !allocator.instances.in_flight.is_empty() {
        //     // Poll once without waiting; browser callbacks are driven by the event loop.
        //     if let Err(error) = device.poll(PollType::Poll) {
        //         warn!("Corn instance readback polling failed: {error}");
        //     }
        // }
        // allocator.finish_readbacks();
        // // allocator.instances.upload_data();

        let Self{buffers, bindgroups, ..} = allocator;
        for buffer in buffers.poll_deallocate(){
            bindgroups.deallocate_buffer(&buffer);
        }
        buffers.prepare_buffers(&device, &queue);
        bindgroups.prepare_buffers(&device);
    }

    /// Static missing resources sleep until a dependency changes. Unstable resources
    /// are checked each frame, but their bind groups are reused if bindings match.
    pub fn prepare_bindgroups(
        allocator: ResMut<Self>,
        device: Res<RenderDevice>,
        resources: bindgroup::BindGroupAllocationResources,
    ) {
        let Self {
            buffers,
            bindgroups,
            instances,
            ..
        } = allocator.into_inner();
        bindgroups.prepare_bindgroups(&buffers.entries, &instances.entries, &device, resources);
    }
}

pub fn install(app: &mut App) {
    app.sub_app_mut(RenderApp)
        .init_resource::<CornResourceAllocator>()
        .add_systems(
            Render,
            (
                CornResourceAllocator::prepare_buffers.in_set(RenderSystems::PrepareResources),
                CornResourceAllocator::prepare_bindgroups.in_set(RenderSystems::PrepareBindGroups),
                CornResourceAllocator::readback_instances.in_set(RenderSystems::Cleanup),
            ),
        );
}
