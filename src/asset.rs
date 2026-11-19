//! # Corn Model Asset Pipeline
//! - The corn asset should be a gltf with a .corn extension.
//! - The gltf should have the corn model alone, seperated into LODs, with the LOD mesh(es) being a child of the LOD.

use bevy::camera::primitives::{Aabb, MeshAabb};
use bevy::camera::visibility::VisibilitySystems::CalculateBounds;
use bevy::ecs::system::lifetimeless::SResMut;
use bevy::tasks::futures_lite::future::yield_now;
use bevy::{
    asset::{
        AsAssetId, AssetLoader, AssetPath, ErasedAssetLoader, ErasedLoadedAsset, LoadContext,
        LoadedAsset, MissingAssetLoaderForTypeIdError,
        io::{Reader, embedded::GetAssetServer},
    },
    ecs::system::SystemParamItem,
    gltf::GltfLoaderSettings,
    mesh::MeshMergeError,
    platform::collections::HashMap,
    prelude::*,
    render::{
        render_asset::{PrepareAssetError, RenderAsset, RenderAssetPlugin},
        render_resource::BufferUsages,
    },
    tasks::block_on,
};
use std::sync::{Arc, OnceLock};
use thiserror::Error;

use crate::algorithms::{
    bounds::{generated_bounds, manual_bounds},
};
use crate::util::asset_query::AssetOf;
use crate::field::CornField;
use crate::util::resource_allocator::{CornBufferDesc, CornResourceAllocator, CornResourceId};

/// Adds all corn asset loading and processing functionality
#[derive(Debug, Default, Clone)]
pub struct CornAssetPlugin {
    pub default_corn_model: Option<AssetPath<'static>>,
}
impl CornAssetPlugin {
    pub fn with_default_model(path: impl Into<AssetPath<'static>>) -> Self {
        Self {
            default_corn_model: Some(path.into()),
        }
    }
}
impl Plugin for CornAssetPlugin {
    fn build(&self, app: &mut App) {
        // CornAssetPlugin is also usable without the renderer/ImagePlugin.
        if !app.world().contains_resource::<Assets<Image>>() {
            app.init_asset::<Image>();
        }
        app
            .register_type::<CornModel>()
            .register_type::<CornAsset>()
            .init_asset::<CornAsset>()
            .register_asset_reflect::<CornAsset>()
            .add_plugins(RenderAssetPlugin::<PreparedCornAsset>::default())
            .add_systems(PostUpdate, update_field_bounds.in_set(CalculateBounds));
    }
    fn finish(&self, app: &mut App) {
        if let Some(path) = self.default_corn_model.clone() {
            DefaultCornModel::register_default(path, app);
        }
        let loader = CornAssetLoader::from_asset_server(app.get_asset_server()).unwrap();
        app.register_asset_loader(loader);
    }
}

/// Component to attach corn model assets to corn fields
#[derive(Debug, Clone, PartialEq, Reflect, Component)]
#[reflect(Component)]
pub struct CornModel(pub Handle<CornAsset>);
impl AsAssetId for CornModel {
    type Asset = CornAsset;
    fn as_asset_id(&self) -> AssetId<Self::Asset> {
        self.0.id()
    }
}

/// Tag Component that loads the default corn model asset on add
#[derive(Debug, Clone, PartialEq, Reflect, Component)]
#[reflect(Component)]
#[component(storage = "SparseSet")]
pub struct DefaultCornModel;
static DEFAULT_MODEL_PARAMS: OnceLock<(AssetPath<'static>, AssetServer)> = OnceLock::new();
impl DefaultCornModel {
    fn register_default(path: AssetPath<'static>, app: &mut App) {
        DEFAULT_MODEL_PARAMS
            .set((path, app.get_asset_server().clone()))
            .unwrap();
        app.register_required_components_with::<DefaultCornModel, CornModel>(|| {
            let (path, server) = DEFAULT_MODEL_PARAMS.get().unwrap();
            CornModel(server.load(path))
        });
    }
}

/// Asset containing the corn mesh and LOD index info. \
/// Loaded from a corn model gltf where lods are grouped into containers
#[derive(Debug, Clone, PartialEq, Asset, Reflect)]
#[reflect(Clone)]
pub struct CornAsset {
    pub mesh: Handle<Mesh>,
    pub lod_info: Vec<CornLOD>,
    /// Maximum distance of any vertex from the model's Y axis.
    pub radius: f32,
    pub aabb: Aabb,
}
impl CornAsset {
    pub fn new(mesh: Handle<Mesh>, lod_info: Vec<CornLOD>, geometry: &Mesh) -> Self {
        let aabb = geometry
            .get_aabb()
            .unwrap_or(Aabb::from_min_max(Vec3::ZERO, Vec3::ZERO));
        let radius = geometry
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .and_then(|v| v.as_float3())
            .map(|vertices| {
                vertices
                    .iter()
                    .map(|p| Vec2::new(p[0], p[2]).length())
                    .fold(0_f32, f32::max)
            })
            .unwrap_or(0.);
        Self {
            mesh,
            lod_info,
            radius,
            aabb,
        }
    }
    pub fn sphere_radius(&self) -> f32 {
        Vec2::new(
            self.radius,
            self.aabb.min().y.abs().max(self.aabb.max().y.abs()),
        )
        .length()
    }
}

/// Per Corn Model LOD index info
#[derive(Debug, Clone, PartialEq, Reflect)]
pub struct CornLOD {
    pub index_count: usize,
    pub index_offset: usize,
}

/// Custom asset loader for Corn Models. Loads the gltf and unifies the meshes into a single mesh.
#[derive(TypePath)]
struct CornAssetLoader {
    gltf_loader: Arc<dyn ErasedAssetLoader>,
}
impl CornAssetLoader {
    fn from_asset_server(
        asset_server: &AssetServer,
    ) -> Result<Self, MissingAssetLoaderForTypeIdError> {
        let gltf_loader = block_on(asset_server.get_asset_loader_with_asset_type::<Gltf>())?;
        Ok(Self { gltf_loader })
    }
    async fn build_asset(
        gltf_asset: LoadedAsset<Gltf>,
        load_context: &mut LoadContext<'_>,
    ) -> Result<CornAsset, CornAssetLoadError> {
        let gltf = gltf_asset.get();
        let Some(scene) = gltf.default_scene.as_ref() else {
            return Err(CornAssetLoadError::NoDefaultScene);
        };
        let world = &gltf_asset
            .get_labeled_by_id(scene.id())
            .unwrap()
            .get::<WorldAsset>()
            .unwrap()
            .world;
        // Find lods
        let mut mesh_query = world.try_query::<(&ChildOf, &Mesh3d)>().unwrap();
        let mut parent_query = world.try_query::<&ChildOf>().unwrap();
        let mut lods: HashMap<Entity, Vec<AssetId<Mesh>>> = HashMap::default();
        for (ChildOf(parent), Mesh3d(mesh)) in mesh_query.iter(world) {
            let Ok(ChildOf(lod)) = parent_query.get(world, *parent) else {
                continue;
            };
            lods.entry(*lod).or_default().push(mesh.id());
        }
        // Calculate Vtx counts, sort lods
        let mut lods: Vec<(Vec<&Mesh>, usize)> =
            Vec::from_iter(lods.into_values().map(|handles| {
                let meshes: Vec<&Mesh> = handles
                    .into_iter()
                    .map(|handle| {
                        gltf_asset
                            .get_labeled_by_id(handle)
                            .unwrap()
                            .get::<Mesh>()
                            .unwrap()
                    })
                    .collect();
                let index_count = meshes
                    .iter()
                    .map(|mesh| mesh.indices().unwrap().len())
                    .sum();
                (meshes, index_count)
            }));
        lods.sort_by(|(_, a), (_, b)| b.cmp(a));
        // Merge lods, construct lod info
        if lods.is_empty() {
            return Err(CornAssetLoadError::NoMeshesFound);
        }
        yield_now().await; // Yield after initial lod finding work
        let mut unified_mesh = lods[0].0.pop().unwrap().clone();
        let mut lod_info: Vec<CornLOD> = vec![];
        let mut index_offset = 0;
        for (meshes, index_count) in lods {
            for mesh in meshes {
                unified_mesh.merge(mesh)?;
                yield_now().await; // Yield after merging each mesh into the unified mesh
            }
            lod_info.push(CornLOD {
                index_count,
                index_offset,
            });
            index_offset += index_count;
        }
        // Push mesh, return asset
        let mut asset = CornAsset::new(Handle::default(), lod_info, &unified_mesh);
        let mesh = load_context.add_labeled_asset("UnifiedMesh", unified_mesh);
        asset.mesh = mesh;
        // Return asset
        Ok(asset)
    }
}
impl AssetLoader for CornAssetLoader {
    type Asset = CornAsset;
    type Error = CornAssetLoadError;
    type Settings = GltfLoaderSettings;
    async fn load(
        &self,
        reader: &mut dyn Reader,
        settings: &Self::Settings,
        load_context: &mut LoadContext<'_>,
    ) -> Result<Self::Asset, Self::Error> {
        let gltf_asset: ErasedLoadedAsset = self
            .gltf_loader
            .load(reader, settings, load_context.begin_labeled_asset())
            .await?;
        let gltf_asset: LoadedAsset<Gltf> = gltf_asset
            .downcast()
            .map_err(|_| CornAssetLoadError::GltfDowncastError)?;
        let asset = Self::build_asset(gltf_asset, load_context).await?;
        Ok(asset)
    }
    fn extensions(&self) -> &[&str] {
        &["corn", "gltf", "glb"]
    }
}

/// Error type for when loading a corn mesh from a gltf fails.
#[derive(Debug, Error)]
pub enum CornAssetLoadError {
    #[error("Failed to load corn gltf: {0}")]
    GltfError(BevyError),
    #[error("Erased loaded gltf asset failed to downcast")]
    GltfDowncastError,
    #[error("Corn Gltf is missing a default scene")]
    NoDefaultScene,
    #[error("Failed to merge meshes: {0}")]
    MeshMergeError(#[from] MeshMergeError),
    #[error("Failed to find any meshes in gltf")]
    NoMeshesFound,
}
impl From<BevyError> for CornAssetLoadError {
    fn from(value: BevyError) -> Self {
        Self::GltfError(value)
    }
}

/// Render Asset containing corn model render data
#[derive(Debug, Clone)]
pub struct PreparedCornAsset {
    pub mesh: AssetId<Mesh>,
    pub lod_info: Vec<CornLOD>,
    pub indirect_buffer: CornResourceId,
}
impl RenderAsset for PreparedCornAsset {
    type SourceAsset = CornAsset;
    type Param = SResMut<CornResourceAllocator>;
    fn prepare_asset(
        source_asset: CornAsset,
        asset_id: AssetId<CornAsset>,
        allocator: &mut SystemParamItem<Self::Param>,
        previous_asset: Option<&Self>,
    ) -> Result<Self, PrepareAssetError<CornAsset>> {
        let CornAsset { mesh, lod_info, .. } = source_asset;
        let data: Vec<u32> = lod_info
            .iter()
            .flat_map(
                |CornLOD {
                     index_count,
                     index_offset,
                 }| [*index_count as u32, 0, *index_offset as u32, 0, 0],
            )
            .collect();
        // Create indirect buffer
        // Don't reallocate if not needed
        let indirect_buffer = if let Some(asset) = previous_asset {
            allocator.update_buffer_data(&asset.indirect_buffer, Box::new(data));
            asset.indirect_buffer
        } else {
            let buffer = allocator.allocate_buffer(CornBufferDesc::Data { 
                label: Some("Corn Asset Indirect Buffer"), 
                data: Box::new(data),
                usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST
            });
            allocator.add_owned_buffers(asset_id.untyped(), [buffer]);
            buffer
        };

        Ok(Self {
            mesh: mesh.id(),
            lod_info,
            indirect_buffer,
        })
    }
    fn byte_len(source_asset: &CornAsset) -> Option<usize> {
        Some(source_asset.lod_info.len() * 20)
    }

    fn unload_asset(
        id: AssetId<Self::SourceAsset>,
        allocator: &mut SystemParamItem<Self::Param>,
    ) {
        allocator.deallocate_owned_resources(id.untyped());
    }
}

/// Updates a Corn Fields Aabb by using the corn models aabb and the fields extents
fn update_field_bounds(
    mut commands: Commands,
    images: Res<Assets<Image>>,
    meshes: Res<Assets<Mesh>>,
    fields: Query<(
        Entity, &CornField, AssetOf<CornModel>
    ), Or<(
        Changed<CornField>, Changed<CornModel>, 
        AssetChanged<CornModel>,
        Without<Aabb>
    )>>
) {
    let mut values = Vec::with_capacity(fields.count());
    for (entity, field, model) in fields.into_iter() {
        // compute bounds
        let bounds = match field {
            CornField::Manual(instances) => manual_bounds(instances, model),
            CornField::Generated(desc) => desc.as_loaded_view(&images, &meshes).and_then(|view| {
                generated_bounds(&view, model)
            }),
        };
        let Some(bounds) = bounds else {
            commands.entity(entity).remove::<Aabb>();
            continue;
        };
        values.push((entity, bounds));
    }
    commands.insert_batch(values);
}

#[cfg(test)]
mod test {
    use super::*;
    use bevy::{
        asset::LoadState,
        gltf::GltfPlugin,
        image::{CompressedImageFormatSupport, CompressedImageFormats},
        log::LogPlugin,
        mesh::MeshPlugin,
        world_serialization::WorldSerializationPlugin,
    };

    fn create_app() -> App {
        let mut app = App::new();
        app.add_plugins((
            LogPlugin::default(),
            TaskPoolPlugin::default(),
            AssetPlugin {
                file_path: concat!(env!("CARGO_MANIFEST_DIR"), "/tests/assets").into(),
                ..default()
            },
            WorldSerializationPlugin,
            MeshPlugin,
            GltfPlugin::default(),
            CornAssetPlugin::default(),
        ));
        app.insert_resource(CompressedImageFormatSupport(CompressedImageFormats::all()));
        app.init_asset::<crate::pipeline::CornPipelineConfig>();
        app.finish();
        app.cleanup();
        app
    }
    const LARGE_ITERATION_COUNT: usize = 10000;

    fn run_app_until(app: &mut App, mut predicate: impl FnMut(&mut World) -> Option<()>) {
        for _ in 0..LARGE_ITERATION_COUNT {
            app.update();
            if predicate(app.world_mut()).is_some() {
                return;
            }
        }

        panic!("Ran out of loops to return `Some` from `predicate`");
    }

    fn load_corn_model(app: &mut App, path: &'static str) -> Handle<CornAsset> {
        app.update();
        let asset_server = app.get_asset_server().clone();
        let handle = asset_server.load(path);
        let id = handle.id();
        app.update();
        run_app_until(app, |_world| {
            let load_state = asset_server.get_load_state(id).unwrap();
            match load_state {
                LoadState::Loaded => Some(()),
                LoadState::Failed(err) => panic!("{err}"),
                _ => None,
            }
        });
        handle
    }

    #[test]
    fn corn_asset_load() {
        let mut app = create_app();
        let handle = load_corn_model(&mut app, "test_corn.glb");
        // Ensure data is created correctly
        let corn_assets = app.world().resource::<Assets<CornAsset>>();
        let meshes = app.world().resource::<Assets<Mesh>>();
        let asset = corn_assets
            .get(handle.id())
            .expect("Failed to get corn asset after loading");
        let mesh = meshes
            .get(asset.mesh.id())
            .expect("Faield to get mesh from loaded corn asset");
        let indices = mesh.indices().expect("Loaded corn mesh lacked indices");
        assert_eq!(indices.len(), 19401);
        assert_eq!(asset.lod_info.len(), 6);
        let mut sum = 0;
        for (
            i,
            CornLOD {
                index_count,
                index_offset,
            },
        ) in asset.lod_info.iter().enumerate()
        {
            assert_eq!(
                sum,
                *index_offset,
                "LOD {}'s index offset: {}, should equal the sum of prior LOD's index count: {} from {:?}",
                i,
                *index_offset,
                sum,
                asset
                    .lod_info
                    .iter()
                    .take(i)
                    .cloned()
                    .collect::<Vec<CornLOD>>()
            );
            sum += *index_count;
        }
        assert_eq!(
            indices.len(),
            sum,
            "Sum of LOD index count: {} from {:?}, should equal unified mesh index count: {:?}",
            sum,
            asset.lod_info,
            indices.len()
        );
    }
}
