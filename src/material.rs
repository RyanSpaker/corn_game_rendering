use bevy::{
    asset::AsAssetId, ecs::system::{SystemParamItem, lifetimeless::{SRes, SResMut}}, prelude::*, render::{
        render_asset::{PrepareAssetError, RenderAsset}, render_resource::{AsBindGroupError, BufferUsages}
    }
};
use crate::{
    CornFieldError, data::CornMaterialUniform, pipeline::CornPipelineCache, resource_allocator::*, validation::{CornValidator, ValidatedRenderAssetPlugin}
};

#[derive(Component, Reflect, Debug, Clone)]
#[reflect(Component)]
pub struct CornMaterialHandle(pub Handle<CornMaterial>);
impl AsAssetId for CornMaterialHandle{
    type Asset = CornMaterial;
    fn as_asset_id(&self) -> AssetId<Self::Asset> {
        self.0.id()
    }
}

/// Data used for rendering a corn field
#[derive(Asset, Reflect, Debug, Clone, PartialEq)]
#[reflect(Clone)]
pub struct CornMaterial {
    pub color: LinearRgba,
    /// World-space transition distances.
    pub lod_distances: Vec<f32>,
    /// Maximum distance to render corn
    pub max_distance: f32,
    /// Whether to frustum cull the corn instances
    pub frustum_culling: bool,
    /// Visually distinct LOD groups
    pub debug_lod_colors: bool,
    /// Visually distinct instance index
    pub debug_instance_colors: bool,
    /// Debug Wireframe view
    pub wireframe: bool,
}
impl Default for CornMaterial {
    fn default() -> Self {
        Self {
            color: LinearRgba::new(0.25, 0.6, 0.08, 1.0),
            lod_distances: vec![5., 20., 40., 80., 160., 500., 1000.],
            max_distance: f32::INFINITY,
            frustum_culling: true,
            debug_lod_colors: false,
            wireframe: false,
            debug_instance_colors: false
        }
    }
}
impl CornValidator for CornMaterial{
    fn internally_valid(&self) -> Result<(), CornFieldError> {
        if !(self.max_distance >= 0.) || self.lod_distances.iter().any(|v| !(*v >= 0.)){
            Err(CornFieldError::InvalidCutoffs)
        } else {
            Ok(())
        }
    }
}

/// RenderApp version of a CornMaterial, holds the buffers, bindgroups, and pipeline controls
#[derive(Debug, Clone)]
pub struct PreparedCornMaterial{
    pub cutoff_buffer: CornResourceId,
    pub uniform_buffer: CornResourceId,
    pub bindgroup: CornResourceId,
    /// LOD cutoffs + 1 for max distance
    pub cutoff_count: usize,
    pub frustum_culling: bool,
    pub debug_lod_colors: bool,
    pub debug_instance_colors: bool,
    pub wireframe: bool
}
impl RenderAsset for PreparedCornMaterial{
    type SourceAsset = CornMaterial;
    type Param = (
        SResMut<CornResourceAllocator>,
        SRes<CornPipelineCache>
    );
    
    // vec4<f32> and array<f32, lod_count+1>
    fn byte_len(source_asset: &Self::SourceAsset) -> Option<usize> {
        Some(
            size_of::<CornMaterialUniform>() +
            size_of::<f32>()*(source_asset.lod_distances.len()+1)
        )
    }
    
    fn prepare_asset(
        source_asset: Self::SourceAsset,
        id: AssetId<Self::SourceAsset>,
        (
            allocator,
            pipelines
        ): &mut SystemParamItem<Self::Param>,
        previous_asset: Option<&Self>,
    ) -> Result<Self, PrepareAssetError<Self::SourceAsset>> {
        // Don't prepare if id is invalid, means it failed validation during extraction.
        if id == AssetId::invalid() {return Err(PrepareAssetError::AsBindGroupError(AsBindGroupError::RetryNextUpdate));}
        let CornMaterial { 
            mut lod_distances, 
            max_distance,
            color, 
            frustum_culling, 
            debug_lod_colors, 
            wireframe ,
            debug_instance_colors
        } = source_asset;
        lod_distances.sort_by(f32::total_cmp);
        lod_distances.push(max_distance);
        let cutoff_count = lod_distances.len();
        let color = CornMaterialUniform::from(color);
        let (cutoff_buffer, bindgroup, uniform_buffer) = if let Some(PreparedCornMaterial { 
            cutoff_buffer, bindgroup, uniform_buffer, ..
        }) = previous_asset{
            allocator.update_buffer_data(cutoff_buffer, Box::new(lod_distances));
            allocator.update_buffer_data(uniform_buffer, Box::new([color]));
            (*cutoff_buffer, *bindgroup, *uniform_buffer)
        } else {
            let cb = allocator.allocate_buffer(CornBufferDesc::Data { 
                label: Some("CornMaterial Cutoff Buffer"), 
                data: Box::new(lod_distances), 
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST 
            });
            let ub = allocator.allocate_buffer(CornBufferDesc::Data { 
                label: Some("CornMaterial Uniform Buffer"), 
                data: Box::new([color]), 
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST
            });
            let bg = allocator.allocate_bindgroup(CornBindGroupDesc::new(
                Some("CornMaterial BindGroup"), 
                pipelines.draw_layout.clone(), 
                vec![(0, CornBindGroupResource::ManagedBuffer(ub))]
            ));
            // Record ownership
            allocator.add_owned_buffers(id.untyped(), [cb, ub]);
            allocator.add_owned_bindgroups(id.untyped(), [bg]);
            (cb, bg, ub)
        };

        Ok(Self{
            cutoff_buffer,
            uniform_buffer,
            bindgroup,
            frustum_culling,
            debug_lod_colors,
            wireframe,
            cutoff_count,
            debug_instance_colors
        })
    }

    fn unload_asset(
        id: AssetId<Self::SourceAsset>,
        (allocator, _): &mut SystemParamItem<Self::Param>,
    ) {
        allocator.deallocate_owned_resources(id.untyped());
    }
}

/// Adds CornMaterial functionality to the app. 
pub fn install(app: &mut App) {
    app
        .register_type::<CornMaterial>()
        .register_type::<CornMaterialHandle>()
        .init_asset::<CornMaterial>()
        .register_asset_reflect::<CornMaterial>()
        .add_plugins(ValidatedRenderAssetPlugin::<PreparedCornMaterial>::default());
}
