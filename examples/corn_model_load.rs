use bevy::prelude::*;
use bevy_inspector_egui::{bevy_egui::EguiPlugin, quick::WorldInspectorPlugin};
use corn_game_rendering::asset::{CornAssetPlugin, DefaultCornModel};

pub fn main() -> AppExit{
    App::new()
        .add_plugins((DefaultPlugins, EguiPlugin::default(), WorldInspectorPlugin::new()))
        .add_plugins(CornAssetPlugin::with_default_model("corn.glb"))
        .add_systems(Startup, spawn_corn_model)
        .run()
}

fn spawn_corn_model(mut commands: Commands){
    commands.spawn(DefaultCornModel);
    commands.spawn((Camera3d::default(), Transform::default()));
}