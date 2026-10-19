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

    let cpu = args.iter().any(|a| a == "--cpu");
    let gen_cpu = args.iter().any(|a| a == "--gen-cpu") || cpu;
    let comp_cpu = args.iter().any(|a| a == "--comp-cpu") || cpu;
    let hex = args.iter().any(|a| a == "--hex");
    let indiv = args.iter().any(|a| a == "--individual");

    let config = CornPipelineConfig {
        layout: if hex {
            CornLayout::Hexagonal
        } else {
            CornLayout::Rectangular
        },
        generator: CornGenerator::PreGenerated,
        generation_backend: if gen_cpu {
            CornBackend::Cpu
        } else {
            CornBackend::Auto
        },
        compact_backend: if comp_cpu {
            CornBackend::Cpu
        } else {
            CornBackend::Auto
        },
        draw_mode: if indiv {
            CornDrawMode::IndividualIndirect
        } else {
            CornDrawMode::MultiDraw
        },
    };
    commands.spawn((
        CornField::Generated(FieldDesc { 
            half_extents: Vec2::ONE*side as f32,
            spacing: if hex {FieldSpacing::Hex(1.0)} else {FieldSpacing::Rect(Vec2::ONE)},
            ..Default::default()
        }),
        CornModel(support::model(&mut meshes, &mut models)),
        CornPipeline(configs.add(config)),
        CornMaterialHandle(materials.add(CornMaterial::default())),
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
