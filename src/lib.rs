#![doc = include_str!("../README.md")]
#![recursion_limit = "256"]
pub mod algorithms;
pub mod asset;
pub mod uniforms;
pub mod diagnostics;
pub mod extract;
pub mod field;
pub mod material;
pub mod pipeline;
pub mod render;
pub mod util;
pub mod shaders;
mod dev;

use bevy::{asset::embedded_asset, prelude::*, render::diagnostic::RenderDiagnosticsPlugin, shader::load_shader_library};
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
        load_shader_library!(app, "shaders/corn.wesl");
        embedded_asset!(app, "shaders/generate.wesl");
        embedded_asset!(app, "shaders/cull.wesl");
        embedded_asset!(app, "shaders/scan.wesl");
        embedded_asset!(app, "shaders/draw.wesl");

        util::validation::install(app);
        util::resource_allocator::install(app);

        field::install(app);
        material::install(app);
        pipeline::install(app);
        extract::install(app);
        diagnostics::install(app);
        render::install(app);
        shaders::install(app);
        
        dev::inspector::register(app);
    }
}

pub mod prelude {
    pub use crate::{
        CornRenderingPlugin,
        asset::{CornAsset, CornAssetPlugin, CornLOD, CornModel, DefaultCornModel},
        uniforms::CornData,
        diagnostics::CornRenderSettings,
        dev::diagnostics_overlay::CornDiagnosticsPlugin,
        field::{CornField, FieldDesc, FieldSpacing},
        material::{CornMaterial, CornMaterialHandle},
        pipeline::{
            CornDrawMode, CornGenerator, CornPipeline, CornPipelineConfig, GenerationBackend,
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
    #[error("vertex-stage corn generation is not implemented")]
    UnsupportedVertexGeneration,
    #[error("field buffers exceed the render device limits")]
    BufferLimit,
    #[error("corn model must contain indexed geometry and valid LOD ranges")]
    InvalidModel,
}
