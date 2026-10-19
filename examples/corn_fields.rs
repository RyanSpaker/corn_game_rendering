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
    let model = CornModel(support::model(&mut meshes, &mut models));
    let material = CornMaterialHandle(materials.add(CornMaterial {
        lod_distances: vec![15., 45.],
        debug_lod_colors: true,
        ..default()
    }));
    for (layout, x) in [(CornLayout::Rectangular, -70.), (CornLayout::Hexagonal, 5.)] {
        commands.spawn((
            Name::new(format!("{layout:?} field")),
            Transform::from_translation(Vec3::new(x, 0., -32.)),
            CornField::Generated(FieldDesc { 
                half_extents: Vec2::ONE*32., 
                spacing: match layout {
                    CornLayout::Hexagonal => FieldSpacing::Hex(1.0), 
                    CornLayout::Rectangular => FieldSpacing::Rect(Vec2::ONE), 
                    CornLayout::None => panic!()
                }, 
                ..Default::default() 
            }),
            model.clone(),
            material.clone(),
            CornPipeline(configs.add(CornPipelineConfig{
                layout, generator: CornGenerator::PreGenerated, ..Default::default()
            }))
        ));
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
            config.compact_backend = if config.compact_backend == CornBackend::Cpu {
                CornBackend::Auto
            } else {
                CornBackend::Cpu
            };
            config.generation_backend = if config.generation_backend == CornBackend::Cpu {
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
