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
pub mod mesh_binding;
pub mod resource_allocator;
pub mod generation;
pub mod compaction;
mod shadow;
mod dev;

use bevy::{prelude::*, render::diagnostic::RenderDiagnosticsPlugin};
use thiserror::Error;

use crate::field::InvalidFieldDesc;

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

        util::validation::install(app);
        resource_allocator::install(app);
        field::install(app);
        material::install(app);
        pipeline::install(app);
        generation::install(app);
        compaction::install(app);
        extract::install(app);
        diagnostics::install(app);
        render::install(app);
        shaders::install(app);
        mesh_binding::install(app);
        shadow::install(app);
        dev::inspector::register(app);
    }
}

pub mod prelude {
    pub use crate::{
        CornRenderingPlugin,
        compaction::CornMainCamera,
        asset::{CornAsset, CornAssetPlugin, CornLOD, CornModel, DefaultCornModel},
        uniforms::CornData,
        diagnostics::CornRenderSettings,
        dev::diagnostics_overlay::CornDiagnosticsPlugin,
        field::{CornField, FieldCarver, FieldDesc, FieldShape, FieldSpacing, LoadedFieldDesc, LoadedFieldDescView},
        material::{CornMaterial, CornMaterialHandle},
        pipeline::{
            CornDrawMode, CornGenerator, CornPipelineConfig, GenerationBackend,
        },
    };
}

#[derive(Debug, Error, PartialEq)]
pub enum CornFieldError {
    #[error("field instance count overflows u32")]
    CountOverflow,
    #[error("carving requires a readable image or a valid triangle mesh and finite positive scale")]
    InvalidCarveAsset,
    #[error("Invalid Field Description")]
    InvalidFieldDesc(#[from] InvalidFieldDesc),
    #[error("Corn Field LOD Cutoffs or max distance is invalid, must not be NAN and >= 0")]
    InvalidCutoffs,
    #[error("vertex-stage corn generation is not implemented")]
    UnsupportedVertexGeneration,
    #[error("field buffers exceed the render device limits")]
    BufferLimit,
    #[error("corn model must contain indexed geometry and valid LOD ranges")]
    InvalidModel,
    #[error("FieldDesc could not be loaded without the images assets due to its path carver, and thus instances cannot be estimated.")]
    FailedToLoadFieldDesc
}
