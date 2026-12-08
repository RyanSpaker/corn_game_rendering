use crate::{
    CornFieldError, resource_allocator::{CornBufferHandle, bindgroup::CornBindgroupHandle}, shaders::{CornLayout, CornPipelineCache}, uniforms::CornMaterialUniform, resource_allocator::*
};
use bevy::{
    asset::AsAssetId, ecs::system::{
        SystemParamItem,
        lifetimeless::{SRes, SResMut},
    }, prelude::*, render::{
        render_asset::{PrepareAssetError, RenderAsset, RenderAssetPlugin},
        render_resource::BufferUsages,
    },
};

#[derive(Component, Reflect, Debug, Clone)]
#[reflect(Component)]
pub struct CornMaterialHandle(pub Handle<CornMaterial>);
impl AsAssetId for CornMaterialHandle {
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
    pub texture: Option<Handle<Image>>,
    pub metallic: f32,
    pub roughness: f32,
    pub reflectance: f32,
    /// World-space transition distances.
    pub lod_distances: Vec<f32>,
    /// Maximum distance to render corn
    pub max_distance: f32,
    /// Whether to frustum cull the corn instances
    pub frustum_culling: bool,
    /// Cast shadows using the main camera's compacted instances and LODs.
    pub cast_shadows: bool,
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
            texture: None,
            metallic: 0.5,
            roughness: 1.0,
            reflectance: 0.0,
            lod_distances: vec![5., 20., 40., 80., 160., 500., 1000.],
            max_distance: f32::INFINITY,
            frustum_culling: true,
            cast_shadows: false,
            debug_lod_colors: false,
            wireframe: false,
            debug_instance_colors: false,
        }
    }
}
impl CornMaterial {
    pub fn internally_valid(&self) -> Result<(), CornFieldError> {
        if !(self.max_distance >= 0.) || self.lod_distances.iter().any(|v| !(*v >= 0.)) {
            Err(CornFieldError::InvalidCutoffs)
        } else {
            Ok(())
        }
    }
}

/// RenderApp version of a CornMaterial, holds the buffers, bindgroups, and pipeline controls
#[derive(Debug, Clone)]
pub struct PreparedCornMaterial {
    pub source: CornMaterial,
    pub cutoff_buffer: CornBufferHandle,
    pub uniform_buffer: CornBufferHandle,
    pub bindgroup: CornBindgroupHandle,
    /// LOD cutoffs + 1 for max distance
    pub cutoff_count: usize,
    pub frustum_culling: bool,
    pub textured: bool,
    pub debug_lod_colors: bool,
    pub debug_instance_colors: bool,
    pub wireframe: bool,
}
impl RenderAsset for PreparedCornMaterial {
    type SourceAsset = CornMaterial;
    type Param = (SResMut<CornResourceAllocator>, SRes<CornPipelineCache>);

    // vec4<f32> and array<f32, lod_count+1>
    fn byte_len(source_asset: &Self::SourceAsset) -> Option<usize> {
        Some(
            size_of::<CornMaterialUniform>()
                + size_of::<f32>() * (source_asset.lod_distances.len() + 1),
        )
    }

    fn prepare_asset(
        source_asset: Self::SourceAsset,
        _: AssetId<Self::SourceAsset>,
        (allocator, pipelines): &mut SystemParamItem<Self::Param>,
        previous_asset: Option<&Self>,
    ) -> Result<Self, PrepareAssetError<Self::SourceAsset>> {
        let source = source_asset.clone();
        let CornMaterial {
            mut lod_distances,
            max_distance,
            color,
            texture,
            roughness,
            metallic,
            reflectance,
            frustum_culling,
            debug_lod_colors,
            wireframe,
            debug_instance_colors,
            ..
        } = source_asset;
        lod_distances.sort_by(f32::total_cmp);
        lod_distances.push(max_distance);
        let textured = texture.is_some();
        let cutoff_count = lod_distances.len();
        let color = CornMaterialUniform{
            color: color.to_vec4(),
            roughness,
            metallic,
            reflectance,
            ..default()
        };
        let (cutoff_buffer, uniform_buffer) = if let Some(PreparedCornMaterial {
            cutoff_buffer,
            uniform_buffer,
            ..
        }) = previous_asset
        {
            allocator.update_buffer_data(cutoff_buffer, Box::new(lod_distances));
            allocator.update_buffer_data(uniform_buffer, Box::new([color]));
            (cutoff_buffer.clone(), uniform_buffer.clone())
        } else {
            let cb = allocator.allocate_buffer(CornBuffer {
                label: Some("CornMaterial Cutoff Buffer"),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                ..CornBuffer::from_data(Box::new(lod_distances), size_of::<f32>() as u64)
            });
            let ub = allocator.allocate_buffer(CornBuffer {
                label: Some("CornMaterial Uniform Buffer"),
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                ..CornBuffer::from_data(Box::new([color]), size_of::<CornMaterialUniform>() as u64)
            });
            let cb = allocator.get_buffer_handle(&cb).unwrap();
            let ub = allocator.get_buffer_handle(&ub).unwrap();
            (cb, ub)
        };
        let bindgroup = if let Some(PreparedCornMaterial {source, bindgroup, ..}) = previous_asset {
            let matches = match (&source.texture, &texture) {
                (None, None) => true,
                (Some(tex_old), Some(tex_new)) => {tex_old.id() == tex_new.id()}
                _ => false
            };
            if !matches{
                let resources = if let Some(texture) = &texture {vec![
                    (0, CornBindGroupResource::ManagedBuffer(*uniform_buffer)),
                    (1, CornBindGroupResource::Texture2d(texture.id())),
                    (2, CornBindGroupResource::Sampler(texture.id()))
                ]} else {vec![
                    (0, CornBindGroupResource::ManagedBuffer(*uniform_buffer))
                ]};
                allocator.update_bindgroup_resources(bindgroup, resources);
            }
            bindgroup.clone()
        } else {
            let resources = if let Some(texture) = texture {vec![
                (0, CornBindGroupResource::ManagedBuffer(*uniform_buffer)),
                (1, CornBindGroupResource::Texture2d(texture.id())),
                (2, CornBindGroupResource::Sampler(texture.id()))
            ]} else {vec![
                (0, CornBindGroupResource::ManagedBuffer(*uniform_buffer))
            ]};
            let bg = allocator.allocate_bindgroup(CornBindGroupDesc::new(
                Some("corn::material::bindgroup"),
                pipelines.layout(CornLayout::DrawMaterial{textured}).clone(),
                resources,
            ));
            allocator.get_bindgroup_handle(&bg).unwrap()
        };

        Ok(Self {
            textured,
            source,
            cutoff_buffer,
            uniform_buffer,
            bindgroup,
            frustum_culling,
            debug_lod_colors,
            wireframe,
            cutoff_count,
            debug_instance_colors,
        })
    }
}

/// Adds CornMaterial functionality to the app.
pub fn install(app: &mut App) {
    app.register_type::<CornMaterial>()
        .register_type::<CornMaterialHandle>()
        .init_asset::<CornMaterial>()
        .register_asset_reflect::<CornMaterial>()
        .add_plugins(RenderAssetPlugin::<PreparedCornMaterial>::default());
}
