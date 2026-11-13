//! `cargo run --example corn_fields`; I toggles inspector, C cycles backends, L LOD colors.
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
    for (spacing, x) in [
        (FieldSpacing::Rect(Vec2::ONE), -70.),
        (FieldSpacing::Hex(1.), 5.),
    ] {
        commands.spawn((
            Name::new(format!("{spacing:?} field")),
            Transform::from_translation(Vec3::new(x, 0., -32.)),
            CornField::Generated(FieldDesc {
                half_extents: Vec2::ONE * 32.,
                spacing,
                ..Default::default()
            }),
            model.clone(),
            material.clone(),
            CornPipeline(configs.add(CornPipelineConfig {
                generator: CornGenerator::PreGenerated,
                ..Default::default()
            })),
        ));
    }
    commands.spawn((
        Name::new("Manual corn instances"),
        CornField::Manual(
            (0..5)
                .map(|id| CornData {
                    offset: Vec3::new(id as f32 - 2., 0., 0.),
                    scale: 1.,
                    rotation: Vec2::Y,
                    uuid: 10_000 + id,
                    enabled: u32::from(id != 2),
                })
                .collect(),
        ),
        Transform::from_xyz(0., 0., 20.),
        model,
        material,
        CornPipeline(configs.add(CornPipelineConfig::default())),
    ));
    commands.spawn((
        DirectionalLight::default(),
        Transform::default().looking_to(Vec3::new(1., -1., -1.), Vec3::Y),
    ));
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(0., 8., 35.).looking_at(Vec3::ZERO, Vec3::Y),
        FreeCamera::default(),
    ));
    info!(
        "I: inspector; C: cycle GPU/CPU/async CPU; L: LOD colors. Edit CornField and asset parameters live."
    );
}
fn controls(
    keys: Res<ButtonInput<KeyCode>>,
    mut configs: ResMut<Assets<CornPipelineConfig>>,
    mut materials: ResMut<Assets<CornMaterial>>,
) {
    if keys.just_pressed(KeyCode::KeyC) {
        for (_, config) in configs.iter_mut() {
            let (generation, draw) = match config.draw_mode {
                CornDrawMode::Auto | CornDrawMode::Gpu { .. } => (
                    GenerationBackend::Cpu,
                    CornDrawMode::Cpu { run_async: false },
                ),
                CornDrawMode::Cpu { run_async: false } => (
                    GenerationBackend::CpuAsync,
                    CornDrawMode::Cpu { run_async: true },
                ),
                CornDrawMode::Cpu { run_async: true } => {
                    (GenerationBackend::Auto, CornDrawMode::Auto)
                }
            };
            config.generation_backend = generation;
            config.draw_mode = draw;
        }
    }
    if keys.just_pressed(KeyCode::KeyL) {
        for (_, material) in materials.iter_mut() {
            material.debug_lod_colors = !material.debug_lod_colors;
        }
    }
}
