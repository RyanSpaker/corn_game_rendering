//! Debug runner: --cpu, --cpu-async, --direct, --hex. P toggles logging.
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
            CornDiagnosticsPlugin,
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

    let cpu = backend(&args, "", CornBackend::Auto);
    let generation_backend = backend(&args, "gen-", cpu);
    let compact_backend = backend(&args, "comp-", cpu);
    let hex = args.iter().any(|a| a == "--hex");
    let indiv = args.iter().any(|a| a == "--individual");

    let config = CornPipelineConfig {
        layout: if hex {
            CornLayout::Hexagonal
        } else {
            CornLayout::Rectangular
        },
        generator: CornGenerator::PreGenerated,
        generation_backend,
        compact_backend,
        draw_mode: if args.iter().any(|a| a == "--direct")
            || matches!(compact_backend, CornBackend::Cpu | CornBackend::CpuAsync)
        {
            CornDrawMode::Direct
        } else if indiv {
            CornDrawMode::IndividualIndirect
        } else {
            CornDrawMode::MultiDraw
        },
    };
    commands.spawn((
        CornField::Generated(FieldDesc {
            half_extents: Vec2::splat((side as f32 - 1.) * 0.5),
            spacing: if hex {
                FieldSpacing::Hex(1.0)
            } else {
                FieldSpacing::Rect(Vec2::ONE)
            },
            ..Default::default()
        }),
        CornModel(support::model(&mut meshes, &mut models)),
        CornPipeline(configs.add(config)),
        CornMaterialHandle(materials.add(CornMaterial {
            lod_distances: vec![15., 45.],
            ..default()
        })),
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

fn backend(args: &[String], prefix: &str, fallback: CornBackend) -> CornBackend {
    for (flag, backend) in [
        ("cpu-async", CornBackend::CpuAsync),
        ("cpu", CornBackend::Cpu),
        ("gpu", CornBackend::Gpu),
    ] {
        if args.iter().any(|arg| *arg == format!("--{prefix}{flag}")) {
            return backend;
        }
    }
    fallback
}
