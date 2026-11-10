use std::marker::PhantomData;
use bevy::{
    platform::collections::HashSet, prelude::*, render::{
        Extract, RenderApp, render_asset::{AssetExtractionSystems, ExtractedAssets, RenderAsset, RenderAssetPlugin}, 
        render_resource::DownlevelFlags, renderer::{RenderAdapter, RenderDevice}, settings::WgpuFeatures, 
    }
};
use crate::CornFieldError;

pub enum Requirement{
    /// Use of Compute Shaders
    ComputeShaders,
    /// Use of Indirect Draw commands
    IndirectDraw,
    /// Ability to set first instance in an indirect draw command
    CustomFirstInstance,
    /// Max buffers in a single stage
    BuffersPerStage(u32),
    /// Max size of workgroup x dimension
    WorkgroupSizeX(u32),
    /// Max product of workgroup dimensions
    WorkgroupVolume(u32),
    /// Max workgroup bytes in a compute shader
    ComputeWorkgroupBytes(u32)
}
impl Requirement{
    fn is_supported(&self, features: &SystemFeatures) -> bool{
        match self{
            Self::ComputeShaders => features.compute_shaders,
            Self::IndirectDraw => features.indirect_execution,
            Self::CustomFirstInstance => features.indirect_first_instance,
            Self::BuffersPerStage(count) => features.max_storage_buffers_per_shader_stage >= *count,
            Self::WorkgroupSizeX(count) => features.max_compute_workgroup_size_x >= *count,
            Self::WorkgroupVolume(count) => features.max_compute_invocations_per_workgroup >= *count,
            Self::ComputeWorkgroupBytes(count) => features.max_compute_workgroup_storage_size >= *count
        }
    }
}

#[derive(Debug, Resource)]
pub(crate) struct SystemFeatures{
    compute_shaders: bool,
    indirect_execution: bool,
    indirect_first_instance: bool,
    multi_draw: bool,
    max_storage_buffers_per_shader_stage: u32,
    max_compute_workgroup_size_x: u32,
    max_compute_invocations_per_workgroup: u32,
    max_compute_workgroup_storage_size: u32,
}
impl SystemFeatures{
    fn new(device: &RenderDevice, adapter: &RenderAdapter) -> Self{
        let limits = device.limits();
        let adapter_flags = adapter.get_downlevel_capabilities().flags;
        let device_flags = device.features();
        Self{
            compute_shaders: adapter_flags.contains(DownlevelFlags::COMPUTE_SHADERS),
            indirect_execution: adapter_flags.contains(DownlevelFlags::INDIRECT_EXECUTION),
            indirect_first_instance: device_flags.contains(WgpuFeatures::INDIRECT_FIRST_INSTANCE),
            // Lavapipe/llvmpipe can drop later LODs in large multi-draws even
            // though individual indirect draws of the same buffers succeed.
            multi_draw: !adapter.get_info().name.to_ascii_lowercase().contains("llvmpipe"),
            max_storage_buffers_per_shader_stage: limits.max_storage_buffers_per_shader_stage,
            max_compute_workgroup_size_x: limits.max_compute_workgroup_size_x,
            max_compute_invocations_per_workgroup: limits.max_compute_invocations_per_workgroup,
            max_compute_workgroup_storage_size: limits.max_compute_workgroup_storage_size
        }
    }
    pub fn is_supported<'a>(&self, mut requirements: impl Iterator<Item=&'a Requirement>) -> bool{
        requirements.all(|req| req.is_supported(self))
    }
    pub fn supports_multi_draw(&self) -> bool {
        self.multi_draw
    }
}
impl FromWorld for SystemFeatures {
    fn from_world(world: &mut World) -> Self {
        Self::new(world.resource::<RenderDevice>(), world.resource::<RenderAdapter>())
    }
}


pub trait CornValidator{
    fn internally_valid(&self) -> Result<(), CornFieldError> {Ok(())}
}

/// Resource which tracks the id of all invalid assets. \
/// Useful to determine if the lack of an asset in RenderAssets<A> is due to loading or because it is invalid.
#[derive(Debug, Resource)]
pub struct InvalidAssets<A: RenderAsset>{
    invalid: HashSet<AssetId<A::SourceAsset>>
}
impl<A: RenderAsset> Default for InvalidAssets<A>{
    fn default() -> Self {Self { invalid: HashSet::new() }}
}
impl<A: RenderAsset> InvalidAssets<A> {
    pub fn contains(&self, id: AssetId<A::SourceAsset>) -> bool {
        self.invalid.contains(&id)
    }
}

/// Prunes the ExtractedAssets<PreparedCornMaterial> struct to only extract valid materials
fn validate_materials<A: RenderAsset>(
    extracted_assets: ResMut<ExtractedAssets<A>>,
    assets: Extract<Res<Assets<A::SourceAsset>>>,
    mut invalid: ResMut<InvalidAssets<A>>,
    mut local_invalid: Local<Vec<AssetId<A::SourceAsset>>>
) where A::SourceAsset: CornValidator {
    invalid.invalid.retain(|id| assets.contains(*id));
    local_invalid.clear();
    // Find all extracted materials that are not valid
    for (id, _) in extracted_assets.extracted.iter(){
        let Some(asset) = assets.get(*id) else {local_invalid.push(*id); continue;};
        if let Err(e) = asset.internally_valid() {
            error!("Corn Asset {}, was invalid: {}", *id, e);
            local_invalid.push(*id);
        } else {
            invalid.invalid.remove(id);
        }
    }
    if local_invalid.is_empty() {return;}
    // Clear out invalid ids
    let ExtractedAssets{
        added,
        modified,
        removed,
        extracted
    } = extracted_assets.into_inner();
    for id in local_invalid.drain(..){
        invalid.invalid.insert(id);
        added.remove(&id); modified.remove(&id); removed.insert(id);
        // The rejected source must never reach RenderAsset::prepare_asset.
    }
    extracted.retain(|(id, _)| !invalid.invalid.contains(id));
}

/// Custom render asset plugin which only extracts internally valid render assets and keeps a list of invalid asset id's in the render app
#[derive(Debug)]
pub struct ValidatedRenderAssetPlugin<A: RenderAsset> where A::SourceAsset: CornValidator{
    _type: PhantomData<A>
}
impl<A: RenderAsset> Default for ValidatedRenderAssetPlugin<A> where A::SourceAsset: CornValidator{
    fn default() -> Self {Self{_type: PhantomData::default()}}
}
impl<A: RenderAsset> Plugin for ValidatedRenderAssetPlugin<A> where A::SourceAsset: CornValidator{
    fn build(&self, app: &mut App) {
        app
            .add_plugins(RenderAssetPlugin::<A>::default())
        .sub_app_mut(RenderApp)
            .init_resource::<InvalidAssets<A>>()
            .add_systems(ExtractSchedule, validate_materials::<A>.after(AssetExtractionSystems));
    }
}
