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

    let cpu = backend(&args, "", GenerationBackend::Auto);
    let generation_backend = backend(&args, "gen-", cpu);
    let compact_backend = backend(&args, "comp-", cpu);
    let hex = args.iter().any(|a| a == "--hex");
    let indiv = args.iter().any(|a| a == "--individual");

    let config = CornPipelineConfig {
        generator: CornGenerator::PreGenerated,
        generation_backend,
        draw_mode: if args.iter().any(|a| a == "--direct")
            || matches!(
                compact_backend,
                GenerationBackend::Cpu | GenerationBackend::CpuAsync
            ) {
            CornDrawMode::Cpu {
                run_async: compact_backend == GenerationBackend::CpuAsync,
            }
        } else if indiv {
            CornDrawMode::Gpu { multi_draw: false }
        } else {
            CornDrawMode::Gpu { multi_draw: true }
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
        DirectionalLight::default(),
        Transform::default().looking_to(Vec3::new(1., -1., -1.), Vec3::Y),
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

fn backend(args: &[String], prefix: &str, fallback: GenerationBackend) -> GenerationBackend {
    for (flag, backend) in [
        ("cpu-async", GenerationBackend::CpuAsync),
        ("cpu", GenerationBackend::Cpu),
        ("gpu", GenerationBackend::Gpu),
    ] {
        if args.iter().any(|arg| *arg == format!("--{prefix}{flag}")) {
            return backend;
        }
    }
    fallback
}
