//! `cargo run --example corn_fields`; I toggles inspector, C CPU/GPU, L LOD colors.
mod support;
use bevy::{
    camera_controller::free_camera::{FreeCamera, FreeCameraPlugin},
    input::common_conditions::input_toggle_active,
    prelude::*,
};
use bevy_inspector_egui::{bevy_egui::EguiPlugin, quick::WorldInspectorPlugin};
use corn_game_rendering::prelude::*;
fn main() -> AppExit {
    App::new()
        .add_plugins((
            DefaultPlugins,
            CornRenderingPlugin,
            FreeCameraPlugin,
            EguiPlugin::default(),
            WorldInspectorPlugin::new().run_if(input_toggle_active(false, KeyCode::KeyI)),
        ))
        .add_systems(Startup, setup)
        .add_systems(Update, controls)
        .run()
}
fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut models: ResMut<Assets<CornAsset>>,
    mut configs: ResMut<Assets<CornPipelineConfig>>,
    mut materials: ResMut<Assets<CornMaterial>>,
) {
    let model = support::model(&mut meshes, &mut models);
    let material = materials.add(CornMaterial {
        lod_distances: vec![15., 45.],
        debug_lod_colors: true,
        ..default()
    });
    for (layout, x) in [(CornLayout::Rectangular, -70.), (CornLayout::Hexagonal, 5.)] {
        let mut bundle = CornFieldBundle::new(
            CornField {
                columns: 64,
                rows: 64,
                ..default()
            },
            model.clone(),
            configs.add(CornPipelineConfig {
                layout,
                ..default()
            }),
            material.clone(),
        );
        bundle.transform.translation = Vec3::new(x, 0., -32.);
        commands.spawn((Name::new(format!("{layout:?} field")), bundle));
    }
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(0., 8., 35.).looking_at(Vec3::ZERO, Vec3::Y),
        FreeCamera::default(),
    ));
    info!(
        "I: inspector; C: switch CPU/Auto; L: LOD colors. Edit CornField and asset parameters live."
    );
}
fn controls(
    keys: Res<ButtonInput<KeyCode>>,
    mut configs: ResMut<Assets<CornPipelineConfig>>,
    mut materials: ResMut<Assets<CornMaterial>>,
) {
    if keys.just_pressed(KeyCode::KeyC) {
        for (_, config) in configs.iter_mut() {
            config.backend = if config.backend == CornBackend::Cpu {
                CornBackend::Auto
            } else {
                CornBackend::Cpu
            };
        }
    }
    if keys.just_pressed(KeyCode::KeyL) {
        for (_, material) in materials.iter_mut() {
            material.debug_lod_colors = !material.debug_lod_colors;
        }
    }
}
