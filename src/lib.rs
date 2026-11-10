#![doc = include_str!("../README.md")]
#![recursion_limit = "256"]
pub mod algorithms;
pub mod asset;
pub mod asset_query;
//mod buffers;
//mod cpu_tasks;
//mod readback;
pub mod data;
pub mod diagnostics;
pub mod diagnostics_overlay;
pub mod field;
mod inspector;
pub mod material;
pub mod pipeline;
pub mod validation;
pub mod extract;
pub mod resource_allocator;
pub mod render;

use bevy::{asset::embedded_asset, prelude::*, render::diagnostic::RenderDiagnosticsPlugin };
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
        embedded_asset!(app, "shaders/generate.wesl");
        embedded_asset!(app, "shaders/cull.wesl");
        embedded_asset!(app, "shaders/scan.wesl");
        embedded_asset!(app, "shaders/draw.wesl");

        field::instal(app);
        material::install(app);
        pipeline::install(app);
        resource_allocator::install(app);
        extract::install(app);
        inspector::register(app);
        diagnostics::install(app);
        render::install(app);
    }
    fn finish(&self, app: &mut App) {
        render::finish(app);
    }
}

pub mod prelude {
    pub use crate::{
        CornRenderingPlugin,
        asset::{CornAsset, CornAssetPlugin, CornLOD, CornModel, DefaultCornModel},
        data::CornData,
        diagnostics::CornRenderSettings,
        diagnostics_overlay::CornDiagnosticsPlugin,
        field::{CornField, FieldDesc, FieldSpacing},
        material::{CornMaterial, CornMaterialHandle},
        pipeline::{
            CornBackend, CornDrawMode, CornGenerator, CornLayout, CornPipeline, CornPipelineConfig,
        },
    };
}

#[derive(Debug, Error, PartialEq)]
pub enum CornFieldError {
    #[error("field instance count overflows u32")]
    CountOverflow,
    #[error("Invalid Field Description")]
    InvalidFieldDesc,
    #[error("Corn Field LOD Cutoffs or max distance is invalid, must not be NAN and >= 0")]
    InvalidCutoffs,
    #[error("Chosen CornGenerator does not support the chosen CornLayout")]
    GeneratorLayoutMismatch,
    #[error("Chosen Compact CornBackend and CornDrawMode do not work together. CPU backend must use Direct, GPU backend must use Indirect")]
    CompactDrawModeMismatch
}
