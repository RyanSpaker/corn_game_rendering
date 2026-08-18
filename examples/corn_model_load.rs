use bevy::{camera_controller::free_camera::{FreeCamera, FreeCameraPlugin}, color::palettes::css::*, platform::collections::HashMap, prelude::*};
use bevy_inspector_egui::{bevy_egui::EguiPlugin, quick::WorldInspectorPlugin};
use corn_game_rendering::asset::{CornAsset, CornAssetPlugin, CornModel, DefaultCornModel};

pub fn main() -> AppExit{
    App::new()
        .add_plugins((
            DefaultPlugins, 
            EguiPlugin::default(), 
            WorldInspectorPlugin::new(),
            FreeCameraPlugin
        ))
        .add_plugins(CornAssetPlugin::with_default_model("corn.glb"))
        .add_systems(Startup, spawn_scene)
        .add_systems(Update, spawn_corn_mesh.run_if(on_message::<AssetEvent<CornAsset>>))
        .run()
}

fn spawn_corn_mesh(
    mut message_reader: MessageReader<AssetEvent<CornAsset>>,
    assets: Res<Assets<CornAsset>>,
    entities: Query<(Entity, &CornModel), Without<Mesh3d>>,
    mut commands: Commands
){
    let mut loaded_meshes: HashMap<AssetId<CornAsset>, Handle<Mesh>> = HashMap::default();
    for message in message_reader.read(){
        match message{
            AssetEvent::LoadedWithDependencies { id } => {
                let mesh = assets.get(*id).unwrap().mesh.clone();
                loaded_meshes.insert(*id, mesh);
            },
            AssetEvent::Modified { id } => {
                let mesh = assets.get(*id).unwrap().mesh.clone();
                loaded_meshes.insert(*id, mesh);
            },
            _ => {}
        }
    }
    if loaded_meshes.is_empty() {return;}
    for (entity, CornModel(id)) in entities.into_iter(){
        let Some(mesh) = loaded_meshes.get(&id.id()) else {continue;};
        commands.entity(entity).insert(Mesh3d(mesh.clone()));
    }
}

fn spawn_scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>
){
    commands.spawn((
        DefaultCornModel,
        Transform::default(),
        MeshMaterial3d(materials.add(StandardMaterial::from_color(GREEN)))
    ));
    commands.spawn((
        Camera3d::default(), 
        Transform::from_xyz(5.0, 5.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y), 
        FreeCamera::default()
    ));
    commands.spawn((
        DirectionalLight{
            shadow_maps_enabled: true,
            ..Default::default()
        },
        Transform::IDENTITY.looking_at(Vec3::NEG_ONE, Vec3::Y)
    ));
    commands.spawn((
        Transform::default(),
        Mesh3d(meshes.add(Plane3d::new(Vec3::Y, Vec2::ONE*100.0))),
        MeshMaterial3d(materials.add(StandardMaterial::from_color(BURLYWOOD)))
    ));
    commands.spawn((
        Transform::from_xyz(-1.0, 0.5, 0.0),
        Mesh3d(meshes.add(Cuboid::new(1.0, 1.0, 1.0))),
        MeshMaterial3d(materials.add(StandardMaterial::from_color(RED)))
    ));
}