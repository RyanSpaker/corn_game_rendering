//! Debug runner: --cpu --hex --individual --side=1024. P toggles logging.
mod support;
use bevy::{
    camera_controller::free_camera::{FreeCamera, FreeCameraPlugin},
    diagnostic::{FrameTimeDiagnosticsPlugin, LogDiagnosticsPlugin},
    prelude::*,
};
use corn_game_rendering::prelude::*;
fn main() -> AppExit {
    App::new()
        .add_plugins((
            DefaultPlugins,
            CornRenderingPlugin,
            FreeCameraPlugin,
            FrameTimeDiagnosticsPlugin::default(),
            LogDiagnosticsPlugin::default(),
        ))
        .insert_resource(CornRenderSettings {
            performance_logging: true,
            ..default()
        })
        .add_systems(Startup, setup)
        .add_systems(Update, toggle_logging)
        .run()
}
fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut models: ResMut<Assets<CornAsset>>,
    mut configs: ResMut<Assets<CornPipelineConfig>>,
    mut materials: ResMut<Assets<CornMaterial>>,
) {
    let args: Vec<_> = std::env::args().collect();
    let side = args
        .iter()
        .find_map(|s| s.strip_prefix("--side=").and_then(|s| s.parse().ok()))
        .unwrap_or(512);
    let config = CornPipelineConfig {
        layout: if args.iter().any(|a| a == "--hex") {
            CornLayout::Hexagonal
        } else {
            CornLayout::Rectangular
        },
        backend: if args.iter().any(|a| a == "--cpu") {
            CornBackend::Cpu
        } else {
            CornBackend::Auto
        },
        draw_mode: if args.iter().any(|a| a == "--individual") {
            CornDrawMode::IndividualIndirect
        } else {
            CornDrawMode::MultiDraw
        },
    };
    commands.spawn(CornFieldBundle::new(
        CornField {
            columns: side,
            rows: side,
            spacing: Vec2::ONE*0.1,
            ..default()
        },
        support::model(&mut meshes, &mut models),
        configs.add(config),
        materials.add(CornMaterial::default()),
    ));
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(side as f32 * 0.5, 6., side as f32 * 0.5)
            .looking_to(Vec3::new(0., -0.1, -1.), Vec3::Y),
        FreeCamera::default(),
    ));
}
fn toggle_logging(keys: Res<ButtonInput<KeyCode>>, mut settings: ResMut<CornRenderSettings>) {
    if keys.just_pressed(KeyCode::KeyP) {
        settings.performance_logging = !settings.performance_logging;
    }
}
