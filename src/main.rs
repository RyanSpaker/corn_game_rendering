use bevy::{
    camera_controller::free_camera::{FreeCamera, FreeCameraPlugin},
    color::palettes::css::*,
    input::common_conditions::input_toggle_active,
    prelude::*,
};
use bevy_inspector_egui::{bevy_egui::EguiPlugin, quick::WorldInspectorPlugin};
use corn_game_rendering::{field::FieldShape, prelude::*};

fn main() -> AppExit {
    App::new()
        .add_plugins((
            DefaultPlugins,
            EguiPlugin::default(),
            WorldInspectorPlugin::new().run_if(input_toggle_active(false, KeyCode::KeyI)),
            CornAssetPlugin::with_default_model("corn_uv.glb"),
            CornRenderingPlugin,
            FreeCameraPlugin,
        ))
        .add_systems(Startup, setup)
        .run()
}

fn setup(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut corn_mats: ResMut<Assets<CornMaterial>>,
) {
    commands.spawn((
        CornMainCamera,
        Camera3d::default(),
        Transform::from_xyz(-5.0, 5.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
        FreeCamera::default(),
    ));
    commands.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::default().looking_at(Vec3::new(1.0, -1.0, -1.0), Vec3::Y),
    ));
    commands.spawn((
        Transform::from_xyz(0.0, 0.5, 0.0),
        Mesh3d(meshes.add(Cuboid::default())),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: RED.into(),
            metallic: 0.0,
            reflectance: 0.5,
            ..default()
        })),
    ));
    commands.spawn((
        Transform::from_scale(Vec3::new(100.0, 1.0, 100.0)),
        Mesh3d(meshes.add(Plane3d::new(Vec3::Y, Vec2::ONE))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: GREEN.into(),
            metallic: 0.5,
            reflectance: 0.5,
            ..default()
        })),
    ));
    commands.spawn((
        CornField::Generated(FieldDesc {
            shape: FieldShape::Rectangular(Vec2::ONE*100.0),
            spacing: FieldSpacing::Hex(0.6),
            path_carver: FieldCarver::Image { image: asset_server.load("maze_small.png") },
            ..default()
        }),
        CornPipelineConfig {
            generator: CornGenerator::PreGenerated,
            draw_mode: CornDrawMode::Gpu { multi_draw: true },
            ..Default::default()
        },
        CornMaterialHandle(corn_mats.add(CornMaterial {
            cast_shadows: false,
            color: GREEN.into(),
            texture: Some(asset_server.load("test_texture.png")),
            metallic: 0.5,
            reflectance: 0.0,
            roughness: 1.0,
            lod_distances: vec![5.0, 10.0, 20.0, 100.0, 500.0],
            max_distance: 1000.0,
            frustum_culling: true,
            debug_lod_colors: false,
            debug_instance_colors: false,
            wireframe: false,
        })),
        DefaultCornModel,
    ));
}
