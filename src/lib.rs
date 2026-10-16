#![doc = include_str!("../README.md")]
#![recursion_limit = "256"]
pub mod asset;
pub mod asset_query;
pub mod data;
pub mod diagnostics;
pub mod field;
mod inspector;
mod render;

use bevy::{asset::embedded_asset, prelude::*, render::diagnostic::RenderDiagnosticsPlugin};

/// Add after DefaultPlugins. The model loader is installed if not already present.
#[derive(Default)]
pub struct CornRenderingPlugin;
impl Plugin for CornRenderingPlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<asset::CornAssetPlugin>() {
            app.add_plugins(asset::CornAssetPlugin::default());
        }
        if !app.is_plugin_added::<RenderDiagnosticsPlugin>() {
            app.add_plugins(RenderDiagnosticsPlugin);
        }
        embedded_asset!(app, "shaders/generate.wgsl");
        embedded_asset!(app, "shaders/cull.wgsl");
        embedded_asset!(app, "shaders/scan.wgsl");
        embedded_asset!(app, "shaders/draw.wgsl");
        app.init_asset::<field::CornPipelineConfig>()
            .register_asset_reflect::<field::CornPipelineConfig>()
            .init_asset::<field::CornMaterial>()
            .register_asset_reflect::<field::CornMaterial>()
            .register_type::<field::CornField>()
            .register_type::<field::CornPipeline>()
            .register_type::<field::CornMaterialHandle>()
            .register_type::<asset::CornModel>()
            .register_type::<diagnostics::CornRenderSettings>()
            .init_resource::<diagnostics::CornRenderSettings>();
        inspector::register(app);
        render::install(app);
    }
}

pub mod prelude {
    pub use crate::{
        CornRenderingPlugin,
        asset::{CornAsset, CornAssetPlugin, CornLOD, CornModel},
        diagnostics::CornRenderSettings,
        field::{
            CornBackend, CornDrawMode, CornField, CornFieldBundle, CornLayout, CornMaterial,
            CornMaterialHandle, CornPipeline, CornPipelineConfig,
        },
    };
}
