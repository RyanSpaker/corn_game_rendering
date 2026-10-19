#![doc = include_str!("../README.md")]
#![recursion_limit = "256"]
pub mod asset;
pub mod asset_query;
pub mod data;
pub mod pipeline;
pub mod field;
pub mod material;
pub mod algorithms;
mod diagnostics;
mod inspector;
// mod render;

use bevy::{asset::embedded_asset, prelude::*, render::diagnostic::RenderDiagnosticsPlugin};
use thiserror::Error;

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
        app.init_asset::<pipeline::CornPipelineConfig>()
            .register_asset_reflect::<pipeline::CornPipelineConfig>()
            .init_asset::<material::CornMaterial>()
            .register_asset_reflect::<material::CornMaterial>()
            .register_type::<field::CornField>()
            .register_type::<pipeline::CornPipeline>()
            .register_type::<material::CornMaterialHandle>()
            .register_type::<asset::CornModel>()
            .register_type::<diagnostics::CornRenderSettings>()
            .init_resource::<diagnostics::CornRenderSettings>();
        inspector::register(app);
        // render::install(app);
    }
}

pub mod prelude {
    pub use crate::{
        CornRenderingPlugin,
        asset::{CornAsset, CornLOD, CornModel, DefaultCornModel, CornAssetPlugin},
        diagnostics::CornRenderSettings,
        field::{CornField, FieldDesc, FieldSpacing},
        pipeline::{CornPipeline, CornPipelineConfig, CornLayout, CornGenerator, CornBackend, CornDrawMode},
        material::{CornMaterial, CornMaterialHandle},
    };
}

#[derive(Debug, Error, PartialEq)]
pub enum CornFieldError {
    #[error("field instance count overflows u32")]
    CountOverflow,
    #[error("Invalid Field Description")]
    InvalidFieldDesc,
    #[error("Corn Field LOD Cutoffs are invalid, must be not NAN, >0, and must contain no more than lod count-1")]
    InvalidCutoffs
}
