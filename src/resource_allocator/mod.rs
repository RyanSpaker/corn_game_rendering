pub mod bindgroup;
pub mod buffer;
pub mod instances;

#[cfg(test)]
mod tests;

use std::sync::{Arc, Weak};

use bevy::{
    platform::collections::{HashMap, hash_map::Entry},
    prelude::*,
    render::{
        Render, RenderApp, RenderSystems,
        renderer::{RenderDevice, RenderQueue},
    },
};
use crossbeam_channel::{Receiver, Sender};

pub use self::{
    bindgroup::{CornBindGroupDesc, CornBindGroupResource, CornBindgroupHandle},
    buffer::{BufferData, CornBuffer, CornBufferDesc, CornBufferHandle, SharedBufferData},
    instances::{CornInstanceData, CpuCornData},
};

/// Buffer and bind group IDs have separate namespaces. IDs are never reused.
pub type CornResourceId = usize;

#[derive(Debug)]
struct CornResourceHandle {
    id: CornResourceId,
    drop_sender: Sender<CornResourceId>,
}
impl Drop for CornResourceHandle {
    fn drop(&mut self) {
        let _ = self.drop_sender.send(self.id);
    }
}
struct HandleManager {
    drop_reciever: Receiver<CornResourceId>,
    drop_sender: Sender<CornResourceId>,
    weak_handles: HashMap<CornResourceId, Weak<CornResourceHandle>>,
}
impl Default for HandleManager {
    fn default() -> Self {
        let (drop_sender, drop_reciever) = crossbeam_channel::unbounded();
        Self {
            drop_reciever,
            drop_sender,
            weak_handles: default(),
        }
    }
}
impl HandleManager {
    fn recv_dropped(&mut self) -> Option<CornResourceId> {
        while let Ok(id) = self.drop_reciever.try_recv() {
            // A handle may have been reacquired before the drop queue was drained.
            if self
                .weak_handles
                .get(&id)
                .is_some_and(|handle| handle.strong_count() > 0)
            {
                continue;
            }
            self.weak_handles.remove(&id);
            return Some(id);
        }
        None
    }
    fn get_handle(&mut self, id: CornResourceId) -> Arc<CornResourceHandle> {
        let HandleManager {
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
                        drop_sender: drop_sender.clone(),
                    });
                    entry.insert(Arc::<CornResourceHandle>::downgrade(&handle));
                    handle
                }
            }
            Entry::Vacant(entry) => {
                let handle = Arc::new(CornResourceHandle {
                    id,
                    drop_sender: drop_sender.clone(),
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
    buffers: buffer::CornBuffers,
    bindgroups: bindgroup::CornBindGroups,
    instances: instances::CornInstances,
}
impl CornResourceAllocator {
    /// Visits only queued buffers, inline buffers, uploads, and readback completions.
    pub fn prepare_buffers(
        allocator: ResMut<Self>,
        device: Res<RenderDevice>,
        queue: Res<RenderQueue>,
    ) {
        let allocator = allocator.into_inner();
        allocator.collect_dropped();
        if allocator.instances.has_in_flight_readbacks()
            && let Err(error) = device.poll(bevy::render::render_resource::PollType::Poll)
        {
            warn!("Corn instance readback polling failed: {error}");
        }
        allocator.poll_async();

        let Self {
            buffers,
            bindgroups,
            ..
        } = allocator;
        buffers.prepare_buffers(&device, &queue);
        bindgroups.prepare_buffers(&device);
    }

    fn collect_dropped(&mut self) {
        while let Some(id) = self.buffers.dropped() {
            self.deallocate_buffer(&id);
        }
        self.bindgroups.collect_dropped();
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
