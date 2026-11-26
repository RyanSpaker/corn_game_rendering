use std::sync::Arc;
use bevy::{ecs::change_detection::Tick, prelude::*, render::{RenderSystems, render_resource::{Buffer, BufferUsages}}};
use crate::{field::{CornField, LoadedFieldDesc}, uniforms::CornData, util::resource_allocator::{CornBufferDesc, CornResourceAllocator, CornResourceId, SharedBufferData}};

/*
    Wants:
    - Single copy of data where it needs to be, either cpu or gpu
    - Easy switching between generation and compaction backends, without expensive recompiles

    Problems:
    - Different generation methods output to different types
    - Different compaction backends read from diffferent types
    - Transfering between types takes time


    Use cases:
    - GPU generate + CPU compact: gpu generates in prepass, populates buffer, buffer readback and stored in arc, next frame cpu compact started. 1 Frame Delay
    - Gpu generate + gpu compact: generate prepass creates buffer, is immediately used by compact prepass, 0 frame delay
    - cpu generate + cpu compact: generate async task spawned, finishes by prepare, produces arc of data, consumed by compact task, 0? frame delay
    - cpu generate + gpu compact: generate async task spawned, produces arc by prepare, after is loaded into buffer during prepare and used in gpu compact prepass, 0? frame delay

    Solution:
    - Generation places data where it wants.
    - Extraction decides whether to insert an adapter component which translates the output of generation to a seperate form
    - Compaction reads from either generation out or adapter out
    - Adapter consumes generation output, with generation output being an option.

    Problems:
    - Cannot switch easily, once the adapter consumes the output, the adapter has consumed the output. (Make the adapter convertible?)


    CPU generation: on task finish in update poll, take vec of positions, upload it to instance data.
    Gpu Generation: on extract, when generation buffer is created, place it in the instance data store?
        in the generation prepass, once generated, notify the instance data?

    Requirements:
    - Easy to upload data from either a buffer or an Vec
    - Easy to acquire data when ready from the resource using the configured store type
    - Easy to use the buffer in bindgroups with auto bindgroup syncing
    
    Component:
    - requires 
*/

#[derive(Debug, Default, Clone, Component)]
pub struct InstanceData{
    /// Whether the data should be stored on the gpu or cpu
    gpu_store: bool,
    data: InstanceDataStore
}
impl InstanceData{
    pub fn store_cpu(&mut self, data: Vec<CornData>){
        if !self.gpu_store {self.data = InstanceDataStore::Cpu(Arc::new(data));}
        else {
            self.data = InstanceDataStore::Uploading(data);
        }
    }
    fn prepare_instance_data(
        mut data: Query<&mut Self>,
        allocator: CornResourceAllocator,
    ){
        for instance_data in data.iter_mut(){
            if matches!(instance_data.data, InstanceDataStore::Uploading(_)) {
                RenderSystems
            }
        }
    }
}

#[derive(Debug, Default, Clone)]
pub enum InstanceDataStore{
    #[default] None,
    Cpu(Arc<Vec<CornData>>),
    Uploading(Vec<CornData>),
    Gpu{
        buffer: Buffer,
        ready: bool
    },
}

/// Instance buffer used to store instances on the gpu.
#[derive(Debug, Clone, Component)]
pub struct CornGenerationBuffer(CornResourceId);

/// Instances manually specified, stored on the gpu.
#[derive(Debug, Clone, Component)]
pub struct ManualInstances(CornResourceId);

/// Instances manually specified, stored on the cpu.
#[derive(Debug, Clone, Component)]
pub struct ManualCpuInstances(Arc<Vec<CornData>>);


/// Functionality for all methods of generation. Describe how to extract a corn field into a CornGeneration component
pub trait CornGenerationMethod{
    fn build_generation(field: &Ref<CornField>) -> CornGeneration<Self>;
}

pub struct CornGeneration<M: CornGenerationMethod>{
    revision: Tick,
    hash: Option<u128>,
    method: M
}

#[derive(Debug, Clone, Component)]
pub struct GenerationData{
    gpu_store: bool,
    buffer: Option<CornResourceId>,
    delete_on_map: bool,
    data: Option<Arc<Vec<CornData>>>,
    transfering: bool
}
impl GenerationData{
    
}
pub fn update_generation_data(
    mut data: Query<&mut GenerationData>,
    allocator: ResMut<CornResourceAllocator>
) {
    for data in data.iter_mut(){
        if !data.transfering {continue;}

        let GenerationData{
            gpu_store, 
            buffer, 
            data, 
            delete_on_map, 
            transfering
        } = data.into_inner();

        if *gpu_store && let Some(data) = data.take(){
            if let Some(buffer_id) = buffer {
                allocator.update_buffer_data(buffer_id, Box::new(SharedBufferData(data)));
            }else {
                let buffer_id = allocator.allocate_buffer(CornBufferDesc::Data { 
                    label: Some("corn::instance_buffer"), 
                    data: Box::new(SharedBufferData(data)), 
                    usage: BufferUsages::VERTEX | BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST
                });
                *buffer = Some(buffer_id);
            }
        } else if !*gpu_store && let Some(buffer_id) = buffer{

        }
    }
}

pub enum CornFieldInstances{
    /// Cpu Local vector of corn data. For use in cpu side compaction
    CpuVec(Arc<Vec<CornData>>),
    /// A simple buffer of resources, filled on creation. For use with manual corn field without cpu side compaction.
    Buffer(CornResourceId),
    /// A corn field that has been loaded
    CpuGeneration(LoadedFieldDesc),
    /// A corn field to be generated 
    GpuGeneration(Buffer)
}