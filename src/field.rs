//! Main-world API and deterministic stage-one reference algorithms.
use crate::{CornFieldError, algorithms::{MAX_CORN_INSTANCES, generate::FieldBase}, uniforms::CornData};
use bevy::{
    camera::visibility::{VisibilityClass, add_visibility_class},
    prelude::*,
    render::{
        RenderApp,
        sync_component::{SyncComponent, SyncComponentPlugin},
    },
};

/// Corn Field Description Component
/// - Describes how instances are positioned
#[derive(Debug, Clone, PartialEq, Component, Reflect)]
#[reflect(Component)]
#[component(on_add = add_visibility_class::<CornField>)]
#[require(Transform, Visibility, VisibilityClass)]
pub enum CornField {
    /// Manually Specified Corn Instances
    Manual(Vec<CornData>),
    /// Auto Generated Corn Instances
    Generated(FieldDesc),
}
impl Default for CornField {
    fn default() -> Self {
        Self::Manual(vec![])
    }
}
impl CornField {
    pub fn instance_count(&self) -> Result<usize, CornFieldError> {
        match self {
            Self::Manual(instances) => {
                let count = instances.len();
                if count > u32::MAX as usize {
                    return Err(CornFieldError::CountOverflow);
                }
                Ok(count)
            }
            Self::Generated(desc) => {
                LoadedFieldDescView::new(desc).approx_instances().map(|count| count as usize)
            }
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Reflect)]
pub struct FieldDesc {
    /// Distance from center to sides. Half of width and length; Must be finite, and non-negative.
    pub half_extents: Vec2,
    /// Offset from entity location to use as the center of the corn field
    pub center: Vec3,
    /// Distance between corn stalks, Must be >0.0, infinity means single corn stalk on a dimension.
    pub spacing: FieldSpacing,
    /// Fraction of spacing used for independent X/Z position jitter must be finite.
    pub jitter: f32,
    /// Range of vertical scaling for the corn. must be finite, with x <= y
    pub scale_range: Vec2,
    /// Seed used for instance generation
    pub seed: u32,
}
impl Default for FieldDesc {
    fn default() -> Self {
        Self {
            half_extents: Vec2::ZERO,
            center: Vec3::ZERO,
            spacing: FieldSpacing::default(),
            jitter: 0.,
            scale_range: Vec2::ONE,
            seed: 0,
        }
    }
}
impl FieldDesc {
    pub fn is_valid(&self) -> bool {
        self.half_extents.is_finite()
        && self.half_extents.cmpge(Vec2::ZERO).all()

        && self.center.is_finite()

        && self.spacing.is_valid()

        && self.jitter.is_finite()

        && self.scale_range.is_finite()
        && self.scale_range.y >= self.scale_range.x            
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Reflect)]
pub enum FieldSpacing {
    /// Distance between adjacent corn stalks in hexagonal layout
    Hex(f32),
    /// X and Z distance between adjacent corn stalks in rectangular layout
    Rect(Vec2),
}
impl Default for FieldSpacing {
    fn default() -> Self {
        Self::Hex(f32::INFINITY)
    }
}
impl FieldSpacing {
    pub fn as_rect(&self) -> Self {
        match self {
            Self::Rect(spacing) => Self::Rect(*spacing),
            Self::Hex(radius) => Self::Rect(Vec2::splat(*radius)),
        }
    }
    pub fn as_hex(&self) -> Self {
        match self {
            Self::Rect(spacing) => Self::Hex(spacing.element_sum() * 0.5),
            Self::Hex(radius) => Self::Hex(*radius),
        }
    }
    pub fn is_valid(&self) -> bool {
        match self {
            Self::Hex(radius) => *radius > 0.0,
            Self::Rect(Vec2 { x, y }) => *x > 0.0 && *y > 0.0,
        }
    }
    pub fn to_vec2(&self) -> Vec2 {
        match self {
            Self::Hex(r) => Vec2::splat(*r),
            Self::Rect(v) => *v,
        }
    }
}

impl SyncComponent<RenderApp> for CornField {
    type Target = crate::render::ExtractedCornField;
}

pub fn install(app: &mut App) {
    app.register_type::<CornField>()
        .add_plugins(SyncComponentPlugin::<CornField>::default());
}

/// A borrowed description with all asset dependencies resolved in the main world.
/// Queries and algorithms borrow this view; it must not outlive its asset stores.
#[derive(Debug, Clone, Copy)]
pub struct LoadedFieldDescView<'a> {
    field: &'a FieldDesc,
    carve_image: Option<&'a Image>,
    carve_mesh: Option<&'a Mesh>,
}
impl FieldDesc {
    /// Resolve dependencies before extraction. Today descriptions have no handles,
    /// so this always succeeds. Future handles must be looked up here with `?`;
    /// an unavailable asset is pending, not an invalid field.
    pub fn as_loaded_view<'a>(
        &'a self,
        _images: &'a Assets<Image>,
        _meshes: &'a Assets<Mesh>,
    ) -> Option<LoadedFieldDescView<'a>> {
        Some(LoadedFieldDescView::new(self))
    }

    /// Deep-copy dependencies once, when the description or a dependency changes.
    pub fn clone_loaded(
        &self,
        images: &Assets<Image>,
        meshes: &Assets<Mesh>,
    ) -> Option<LoadedFieldDesc> {
        self.as_loaded_view(images, meshes)
            .map(|view| view.to_owned())
    }
}
impl<'a> LoadedFieldDescView<'a> {
    /// Asset-free adapter for the current FieldDesc schema.
    pub fn new(field: &'a FieldDesc) -> Self {
        Self {
            field,
            carve_image: None,
            carve_mesh: None,
        }
    }
    pub fn field(&self) -> &'a FieldDesc {
        self.field
    }
    pub fn carve_image(&self) -> Option<&'a Image> {
        self.carve_image
    }
    pub fn carve_mesh(&self) -> Option<&'a Mesh> {
        self.carve_mesh
    }
    pub fn approx_instances(&self) -> Result<u32, CornFieldError>{
        if !self.field.is_valid() {return Err(CornFieldError::InvalidFieldDesc);}
        let count = FieldBase::from_field(self).instance_count();
        if count > MAX_CORN_INSTANCES as u64 {Err(CornFieldError::CountOverflow)}
        else {Ok(count as u32)}
    }
    /// Snapshot borrowed assets for a task that may outlive this frame.
    pub fn to_owned(&self) -> LoadedFieldDesc {
        LoadedFieldDesc(std::sync::Arc::new(LoadedFieldData {
            field: *self.field,
            carve_image: self.carve_image.cloned(),
            carve_mesh: self.carve_mesh.cloned(),
        }))
    }
}

/// Immutable, shared task input. Cloning this type only increments an Arc count.
/// Replace the snapshot on change; never mutate a description independently of
/// its resolved assets. Cache derived carvers alongside it when handles arrive.
#[derive(Debug, Clone, Component)]
pub struct LoadedFieldDesc(std::sync::Arc<LoadedFieldData>);
#[derive(Debug)]
struct LoadedFieldData {
    field: FieldDesc,
    carve_image: Option<Image>,
    carve_mesh: Option<Mesh>,
}
impl LoadedFieldDesc {
    pub fn as_view(&self) -> LoadedFieldDescView<'_> {
        LoadedFieldDescView {
            field: &self.0.field,
            carve_image: self.0.carve_image.as_ref(),
            carve_mesh: self.0.carve_mesh.as_ref(),
        }
    }
    pub fn field(&self) -> &FieldDesc {
        &self.0.field
    }
    pub fn carve_image(&self) -> Option<&Image> {
        self.0.carve_image.as_ref()
    }
    pub fn carve_mesh(&self) -> Option<&Mesh> {
        self.0.carve_mesh.as_ref()
    }
}
