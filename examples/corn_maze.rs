//! `cargo run --example corn_maze`
//! WASD: walk, Shift: sprint, hold RMB: look, F: fly/walk, I: inspector.
//! In fly mode, Space/Ctrl ascend/descend. Escape releases the mouse.
use bevy::{
    camera::Exposure, input::mouse::AccumulatedMouseMotion, light::CascadeShadowConfigBuilder, pbr::AreaLightLuts, prelude::*, window::{CursorGrabMode, CursorOptions, PrimaryWindow},
};
use bevy_inspector_egui::{
    bevy_egui::{EguiPlugin, input::EguiWantsInput},
    quick::WorldInspectorPlugin,
};
use corn_game_rendering::prelude::*;

const EYE_HEIGHT: f32 = 1.7;
const GROUND_HALF_SIZE: f32 = 60.0;

#[derive(Component, Reflect, Default)]
#[reflect(Component)]
struct Player {
    fly: bool,
    yaw: f32,
    pitch: f32,
}

#[derive(Resource, Default)]
struct InspectorOpen(bool);

fn main() -> AppExit {
    App::new()
        .insert_resource(ClearColor(Color::BLACK))
        .insert_resource(GlobalAmbientLight {
            color: Color::srgb(0.45, 0.55, 0.85),
            brightness: 0.04,
            ..default()
        })
        .init_resource::<InspectorOpen>()
        .register_type::<Player>()
        .add_plugins((
            DefaultPlugins.set(WindowPlugin {
                primary_window: Some(Window {
                    title: "Moonlit corn maze | WASD move · RMB look · F fly · I inspector".into(),
                    ..default()
                }),
                ..default()
            }),
            CornRenderingPlugin,
            EguiPlugin::default(),
            WorldInspectorPlugin::new().run_if(|open: Res<InspectorOpen>| open.0),
        ))
        .add_systems(Startup, setup)
        .add_systems(Update, player_controller)
        .run()
}

fn setup(
    mut commands: Commands,
    server: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut corn_materials: ResMut<Assets<CornMaterial>>,
) {
    commands.spawn((
        Name::new("Hexagonal corn maze (0.5 m spacing)"),
        CornField::Generated(FieldDesc {
            shape: FieldShape::Rectangular(Vec2::splat(30.0)),
            spacing: FieldSpacing::Hex(0.5),
            path_carver: FieldCarver::Image {
                image: server.load("maze_small.png"),
            },
            scale_range: Vec2::new(1.2, 1.3),
            seed: 42,
            ..default()
        }),
        CornModel(server.load("corn.glb")),
        CornMaterialHandle(corn_materials.add(CornMaterial {
            cast_shadows: true,
            // Keep off-screen stalks in the shared shadow instance stream.
            frustum_culling: false,
            max_distance: 150.0,
            lod_distances: vec![12.0, 25.0, 45.0, 75.0],
            ..default()
        })),
        CornPipelineConfig {
            generation_backend: GenerationBackend::Gpu,
            ..default()
        },
    ));
    commands.spawn((
        Name::new("Ground"),
        Mesh3d(meshes.add(Plane3d::new(Vec3::Y, Vec2::splat(GROUND_HALF_SIZE)))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.18, 0.12, 0.065),
            perceptual_roughness: 1.0,
            ..default()
        })),
    ));
    commands.spawn((
        Name::new("Moonlight"),
        DirectionalLight {
            color: Color::srgb(0.65, 0.75, 1.0),
            illuminance: 0.3,
            shadow_maps_enabled: true,
            ..default()
        },
        CascadeShadowConfigBuilder {
            maximum_distance: 90.0,
            first_cascade_far_bound: 12.0,
            ..default()
        }
        .build(),
        Transform::default().looking_to(Vec3::new(-0.6, -0.7, -0.4), Vec3::Y),
    ));

    // The camera is the player's eye. Walking stays on the flat ground, while
    // flying uses the full view direction. No physics dependency is needed.
    commands
        .spawn((
            Name::new("Player (F toggles fly mode)"),
            Player::default(),
            CornMainCamera,
            Camera3d::default(),
            Exposure { ev100: 0.0 },
            Transform::from_xyz(0.0, EYE_HEIGHT, 31.0),
        ))
        .with_children(|parent| {
            parent.spawn((
                Name::new("Player Spotlight"),
                SpotLight{
                    color: Color::WHITE,
                    intensity: 10.0,
                    range: 20.0,
                    radius: 0.0,
                    shadow_maps_enabled: false,
                    ..Default::default()
                },
                Transform::from_xyz(0.0, 10.0, 0.0).looking_to(Vec3::NEG_Y, Vec3::NEG_Z)
            ));
            parent.spawn((
                Name::new("Player flashlight"),
                SpotLight {
                    color: Color::srgb(1.0, 0.9, 0.75),
                    intensity: 350.0,
                    range: 25.0,
                    inner_angle: 12.0_f32.to_radians(),
                    outer_angle: 24.0_f32.to_radians(),
                    shadow_maps_enabled: true,
                    shadow_depth_bias: 0.01,
                    shadow_normal_bias: 0.2,
                    ..default()
                },
                // Child transforms keep the beam attached to the view in both modes.
                Transform::from_xyz(0.18, -0.15, -0.25)
                    .looking_to(Vec3::new(0.0, -0.08, -1.0), Vec3::Y),
            ));
        });
    info!(
        "WASD: walk; Shift: sprint; hold RMB: look; F: fly/walk; \
         Space/Ctrl: fly up/down; I: inspector (pauses controls); Esc: release mouse."
    );
}

fn player_controller(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    egui: Res<EguiWantsInput>,
    mut inspector: ResMut<InspectorOpen>,
    mut window: Single<(&Window, &mut CursorOptions), With<PrimaryWindow>>,
    mut player: Single<(&mut Transform, &mut Player)>,
) {
    let (window, cursor) = &mut *window;
    let (transform, controller) = &mut *player;
    if keys.just_pressed(KeyCode::KeyI) && !egui.wants_keyboard_input() {
        inspector.0 = !inspector.0;
    }
    let paused = !window.focused || inspector.0 || egui.wants_any_input();
    if paused || keys.just_pressed(KeyCode::Escape) || mouse.just_released(MouseButton::Right) {
        cursor.grab_mode = CursorGrabMode::None;
        cursor.visible = true;
    }
    if paused {
        return;
    }
    if keys.just_pressed(KeyCode::KeyF) {
        controller.fly = !controller.fly;
        info!(
            "Camera mode: {}",
            if controller.fly { "fly" } else { "walk" }
        );
    }
    if mouse.just_pressed(MouseButton::Right) {
        cursor.grab_mode = CursorGrabMode::Locked;
        cursor.visible = false;
    }
    if cursor.grab_mode != CursorGrabMode::None {
        controller.yaw -= motion.delta.x * 0.002;
        controller.pitch = (controller.pitch - motion.delta.y * 0.002).clamp(-1.54, 1.54);
        transform.rotation = Quat::from_euler(EulerRot::YXZ, controller.yaw, controller.pitch, 0.0);
    }
    let axis =
        |positive, negative| f32::from(keys.pressed(positive)) - f32::from(keys.pressed(negative));
    let input = Vec3::new(
        axis(KeyCode::KeyD, KeyCode::KeyA),
        axis(KeyCode::Space, KeyCode::ControlLeft),
        axis(KeyCode::KeyW, KeyCode::KeyS),
    );
    let rotation = if controller.fly {
        transform.rotation
    } else {
        Quat::from_rotation_y(controller.yaw)
    };
    let mut movement = rotation * Vec3::new(input.x, 0.0, -input.z);
    if controller.fly {
        movement += Vec3::Y * input.y;
    }
    let speed = if keys.pressed(KeyCode::ShiftLeft) {
        8.0
    } else {
        3.0
    };
    transform.translation += movement.normalize_or_zero() * speed * time.delta_secs();
    // Grounding and a boundary keep the walker on the finite ground plane.
    if !controller.fly {
        transform.translation.y = EYE_HEIGHT;
        let limit = GROUND_HALF_SIZE - 0.5;
        transform.translation.x = transform.translation.x.clamp(-limit, limit);
        transform.translation.z = transform.translation.z.clamp(-limit, limit);
    }
}
