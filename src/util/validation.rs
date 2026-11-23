use bevy::{
    prelude::*, render::{
        GpuResourceAppExt, RenderApp, render_resource::DownlevelFlags, renderer::{RenderAdapter, RenderDevice}, settings::WgpuFeatures,
    },
};
use Requirement::*;

pub const GPU_GENERATION_REQS: [Requirement; 4] = [
    ComputeShaders,
    StoragePerStage(1),
    WorkgroupVolume(128),
    WorkgroupSizeX(128)
];

pub const GPU_COMPACTION_REQS: [Requirement; 5] = [
    ComputeShaders,
    StoragePerStage(8),
    WorkgroupVolume(128),
    WorkgroupSizeX(128),
    ComputeWorkgroupBytes(1024)
];

pub enum Requirement {
    /// Use of Compute Shaders
    ComputeShaders,
    /// Use of Indirect Draw commands
    IndirectDraw,
    /// Ability to set first instance in an indirect draw command
    CustomFirstInstance,
    /// Ability to use multidraw
    MultiDraw,
    /// Max buffers in a single stage
    StoragePerStage(u32),
    /// Max size of workgroup x dimension
    WorkgroupSizeX(u32),
    /// Max product of workgroup dimensions
    WorkgroupVolume(u32),
    /// Max workgroup bytes in a compute shader
    ComputeWorkgroupBytes(u32),
}
impl Requirement {
    fn is_supported(&self, features: &SystemFeatures) -> bool {
        match self {
            Self::ComputeShaders => features.compute_shaders,
            Self::IndirectDraw => features.indirect_execution,
            Self::CustomFirstInstance => features.indirect_first_instance,
            Self::MultiDraw => features.multi_draw,
            Self::StoragePerStage(count) => features.max_storage_buffers_per_shader_stage >= *count,
            Self::WorkgroupSizeX(count) => features.max_compute_workgroup_size_x >= *count,
            Self::WorkgroupVolume(count) => {
                features.max_compute_invocations_per_workgroup >= *count
            }
            Self::ComputeWorkgroupBytes(count) => {
                features.max_compute_workgroup_storage_size >= *count
            }
        }
    }
}

#[derive(Debug, Resource)]
pub(crate) struct SystemFeatures {
    // Computed limits
    pub gpu_generation: bool,
    pub gpu_compaction: bool,
    // Cloned Limits
    compute_shaders: bool,
    indirect_execution: bool,
    indirect_first_instance: bool,
    multi_draw: bool,
    max_storage_buffers_per_shader_stage: u32,
    max_compute_workgroup_size_x: u32,
    max_compute_invocations_per_workgroup: u32,
    max_compute_workgroup_storage_size: u32,
}
impl SystemFeatures {
    pub fn new(device: &RenderDevice, adapter: &RenderAdapter) -> Self {
        let limits = device.limits();
        let adapter_flags = adapter.get_downlevel_capabilities().flags;
        let device_flags = device.features();
        let mut features = Self {
            gpu_compaction: false,
            gpu_generation: false,
            compute_shaders: adapter_flags.contains(DownlevelFlags::COMPUTE_SHADERS),
            indirect_execution: adapter_flags.contains(DownlevelFlags::INDIRECT_EXECUTION),
            indirect_first_instance: device_flags.contains(WgpuFeatures::INDIRECT_FIRST_INSTANCE),
            // Lavapipe/llvmpipe can drop later LODs in large multi-draws even
            // though individual indirect draws of the same buffers succeed.
            multi_draw: !adapter
                .get_info()
                .name
                .to_ascii_lowercase()
                .contains("llvmpipe"),
            max_storage_buffers_per_shader_stage: limits.max_storage_buffers_per_shader_stage,
            max_compute_workgroup_size_x: limits.max_compute_workgroup_size_x,
            max_compute_invocations_per_workgroup: limits.max_compute_invocations_per_workgroup,
            max_compute_workgroup_storage_size: limits.max_compute_workgroup_storage_size,
        };
        features.gpu_generation = features.is_supported(GPU_GENERATION_REQS.iter());
        features.gpu_compaction = features.is_supported(GPU_COMPACTION_REQS.iter());
        features
    }
    pub fn is_supported<'a>(
        &self,
        mut requirements: impl Iterator<Item = &'a Requirement>,
    ) -> bool {
        requirements.all(|req| req.is_supported(self))
    }
}
impl FromWorld for SystemFeatures {
    fn from_world(world: &mut World) -> Self {
        Self::new(
            world.resource::<RenderDevice>(),
            world.resource::<RenderAdapter>(),
        )
    }
}

pub fn install(app: &mut App){
    app.sub_app_mut(RenderApp)
        .init_gpu_resource::<SystemFeatures>();
}
