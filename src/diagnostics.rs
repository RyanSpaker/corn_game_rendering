use bevy::{extract::extract_resource::ExtractResourcePlugin, prelude::*, render::{RenderApp, extract_resource::ExtractResource}};

/// Inspector-editable quality budget and logging. CPU/GPU pass times and GPU
/// counts are also published to DiagnosticsStore by RenderDiagnosticsPlugin.
#[derive(Resource, Reflect, Clone, ExtractResource)]
#[reflect(Resource)] #[extract_app(RenderApp)]
pub struct CornRenderSettings {
    pub max_instances_per_field: u32,
    pub performance_logging: bool,
    pub log_interval_frames: u32,
}
impl Default for CornRenderSettings {
    fn default() -> Self {
        Self {
            max_instances_per_field: 256_u32.pow(3),
            performance_logging: false,
            log_interval_frames: 120,
        }
    }
}

pub fn install(app: &mut App){
    app
        .register_type::<CornRenderSettings>()
        .init_resource::<CornRenderSettings>()
        .add_plugins(ExtractResourcePlugin::<CornRenderSettings, RenderApp>::default());
}

