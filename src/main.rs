use bevy::{camera_controller::free_camera::{FreeCamera, FreeCameraPlugin}, color::palettes::css::*, input::common_conditions::input_toggle_active, prelude::*};
use bevy_inspector_egui::{bevy_egui::EguiPlugin, quick::WorldInspectorPlugin};
use corn_game_rendering::{CornRenderingPlugin, asset::{CornAssetPlugin, DefaultCornModel}, field::{CornBackend, CornDrawMode, CornField, CornLayout, CornMaterial, CornMaterialHandle, CornPipeline, CornPipelineConfig}};

fn main() -> AppExit{
    App::new()
        .add_plugins((
            DefaultPlugins,
            EguiPlugin::default(), 
            WorldInspectorPlugin::new().run_if(input_toggle_active(false, KeyCode::KeyI)),
            CornAssetPlugin::with_default_model("corn.glb"),
            CornRenderingPlugin,
            FreeCameraPlugin
        ))
        .add_systems(Startup, setup)
        .run()
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut configs: ResMut<Assets<CornPipelineConfig>>,
    mut corn_mats: ResMut<Assets<CornMaterial>>,
){
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(-5.0, 5.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
        FreeCamera::default()
    ));
    commands.spawn((
        DirectionalLight{
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::default().looking_at(Vec3::new(1.0, -1.0, -1.0), Vec3::Y)
    ));
    commands.spawn((
        Transform::from_xyz(0.0, 0.5, 0.0),
        Mesh3d(meshes.add(Cuboid::default())),
        MeshMaterial3d(materials.add(StandardMaterial{
            base_color: RED.into(),
            metallic: 0.0,
            reflectance: 0.5,
            ..default()
        }))
    ));
    commands.spawn((
        Transform::from_scale(Vec3::new(100.0, 1.0, 100.0)),
        Mesh3d(meshes.add(Plane3d::new(Vec3::Y, Vec2::ONE))),
        MeshMaterial3d(materials.add(StandardMaterial{
            base_color: GREEN.into(),
            metallic: 0.5,
            reflectance: 0.5,
            ..default()
        }))
    ));
    commands.spawn((
        CornField{
            columns: 1000,
            rows: 1000,
            spacing: Vec2::ONE*0.6,
            jitter: 0.1, scale_range: Vec2::new(0.9, 1.1),
            seed: 0
        },
        CornPipeline(configs.add(CornPipelineConfig{
            layout: CornLayout::Hexagonal,
            backend: CornBackend::Auto,
            draw_mode: CornDrawMode::MultiDraw
        })),
        CornMaterialHandle(corn_mats.add(CornMaterial{
            color: GREEN.into(),
            lod_distances: vec![5.0, 10.0, 20.0, 100.0, 500.0],
            max_distance: 1000.0,
            frustum_culling: true,
            debug_lod_colors: true
        })),
        DefaultCornModel
    ));
}
