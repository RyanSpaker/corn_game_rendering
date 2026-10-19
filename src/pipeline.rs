//! Corn Rendering Pipeline
use bevy::prelude::*;


#[derive(Component, Reflect, Debug, Clone)]
#[reflect(Component)]
pub struct CornPipeline(pub Handle<CornPipelineConfig>);

/// Structural choices shared by any number of fields. Changes apply at runtime.
#[derive(Asset, Reflect, Debug, Clone, PartialEq, Eq, Hash, Default)]
#[reflect(Clone)]
pub struct CornPipelineConfig {
    /// Layout of the instances
    pub layout: CornLayout,
    /// Method used to generate instances
    pub generator: CornGenerator,
    /// Backend used for Instance generation
    pub generation_backend: CornBackend,
    /// Backend used for frustum culling and lod grouping
    pub compact_backend: CornBackend,
    /// Draw command used by the renderer
    pub draw_mode: CornDrawMode,
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Reflect)]
pub enum CornLayout {
    /// Honeycomb Layout
    Hexagonal,
    /// Grid Layout
    Rectangular,
    /// No Specific Layout. Used for Manual Instance Specification
    #[default]
    None,
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Reflect)]
pub enum CornGenerator{
    /// Manually Specified instances
    #[default]
    Manual,
    /// Pre-computed via a field descriptor
    PreGenerated,
    /// Generated per frame via a field descriptor
    Procedural{
        /// Whether to generate instances in a prepass, as opposed to in the vertex shader
        prepass: bool
    }
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Reflect)]
pub enum CornBackend {
    #[default]
    Auto,
    Cpu,
    Gpu,
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Reflect)]
pub enum CornDrawMode {
    /// multi_draw_indexed_indirect
    #[default]
    MultiDraw,
    /// draw_indexed_indirect
    IndividualIndirect,
    /// draw_indexed
    Direct,
}


