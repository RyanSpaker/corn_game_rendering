//! Optional on-screen view of Bevy's corn render diagnostics.
use crate::diagnostics::CornRenderSettings;
use bevy::{diagnostic::DiagnosticsStore, prelude::*};

/// Add after CornRenderingPlugin to enable recording and display corn timings
/// and visible counts. The text entity can be hidden with `Visibility`.
pub struct CornDiagnosticsPlugin;
#[derive(Component)]
pub struct CornDiagnosticsOverlay;
impl Plugin for CornDiagnosticsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<CornRenderSettings>();
        app.world_mut()
            .resource_mut::<CornRenderSettings>()
            .performance_logging = true;
        app.add_systems(Startup, spawn_overlay)
            .add_systems(Update, update_overlay);
    }
}
fn spawn_overlay(mut commands: Commands) {
    commands.spawn((
        CornDiagnosticsOverlay,
        Text::new("Corn renderer: waiting for diagnostics"),
        TextFont {
            font_size: bevy::text::FontSize::Px(14.),
            ..default()
        },
        TextColor(Color::WHITE),
        Node {
            position_type: PositionType::Absolute,
            left: px(12),
            top: px(12),
            padding: UiRect::all(px(8)),
            ..default()
        },
        BackgroundColor(Color::srgba(0., 0., 0., 0.75)),
    ));
}
fn update_overlay(
    diagnostics: Res<DiagnosticsStore>,
    settings: Res<CornRenderSettings>,
    mut text: Query<&mut Text, With<CornDiagnosticsOverlay>>,
) {
    let mut rows: Vec<_> = diagnostics
        .iter()
        .filter(|d| d.path().as_str().contains("corn/"))
        .filter_map(|d| {
            d.smoothed()
                .map(|value| format!("{}: {:.3}{}", d.path().as_str(), value, d.suffix))
        })
        .collect();
    rows.sort();
    let display = if !settings.performance_logging {
        "Corn diagnostics paused".into()
    } else if rows.is_empty() {
        "Corn renderer: waiting for diagnostics".into()
    } else {
        rows.join("\n")
    };
    for mut text in &mut text {
        if text.0 != display {
            text.0.clone_from(&display);
        }
    }
}
