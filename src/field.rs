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
use thiserror::Error;

#[derive(Debug, Error, PartialEq)]
pub enum InvalidFieldDesc{
    #[error("Shape size not in range, must be finite")]
    InvalidShape,
    #[error("Center Offset value not in range, must be finite")]
    InvalidCenterOffset,
    #[error("Spacing not in range (0, inf)")]
    InvalidSpacing,
    #[error("Jitter not in range, must be finite")]
    InvalidJitter,
    #[error("Scale range invalid, must be finite with y >= x")]
    InvalidScaleRange,
    #[error("Selected Shape does not support selected Spacing")]
    ShapeSpacingMismatch,
    #[error("FromCarver shape requires a PathCarver")]
    ShapeCarverMismatch
}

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
                desc.is_valid()?;
                let Some(base) = FieldBase::try_from_field(desc) else {
                    return Err(CornFieldError::FailedToLoadFieldDesc);
                };
                let count = base.instance_count();
                if count > MAX_CORN_INSTANCES as u64 {Err(CornFieldError::CountOverflow)}
                else {Ok(count as usize)}
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Reflect)]
pub struct FieldDesc {
    /// Shape of the corn field
    pub shape: FieldShape,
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
    /// Resource used to carve out instances
    pub path_carver: FieldCarver,
}
impl Default for FieldDesc {
    fn default() -> Self {
        Self {
            shape: FieldShape::Empty,
            center: Vec3::ZERO,
            spacing: FieldSpacing::default(),
            jitter: 0.,
            scale_range: Vec2::ONE,
            seed: 0,
            path_carver: FieldCarver::None
        }
    }
}
impl FieldDesc {
    pub fn is_valid(&self) -> Result<(), InvalidFieldDesc> {
        if !self.shape.is_valid() {Err(InvalidFieldDesc::InvalidShape)}
        else if matches!((&self.shape, &self.spacing), (FieldShape::Hexagon(_), FieldSpacing::Rect(_))) {
            Err(InvalidFieldDesc::ShapeSpacingMismatch)
        } else if !self.center.is_finite() {
            Err(InvalidFieldDesc::InvalidCenterOffset)
        } else if !self.spacing.is_valid() {
            Err(InvalidFieldDesc::InvalidSpacing)
        } else if !self.jitter.is_finite() {
            Err(InvalidFieldDesc::InvalidJitter)
        } else if !self.scale_range.is_finite() || self.scale_range.y < self.scale_range.x {
            Err(InvalidFieldDesc::InvalidScaleRange)
        } else if matches!((&self.shape, &self.path_carver), (FieldShape::FromCarver, FieldCarver::None)){
            Err(InvalidFieldDesc::ShapeCarverMismatch)
        } else if matches!((self.spacing, self.shape), (FieldSpacing::Random(_), FieldShape::Hexagon(_))) {
            Err(InvalidFieldDesc::ShapeSpacingMismatch)
        } else {
            Ok(())
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Reflect)]
pub enum FieldShape{
    Empty,
    Rectangular(Vec2),
    Circular(f32),
    Hexagon(f32),
    FromCarver,
}
impl FieldShape{
    pub fn is_valid(&self) -> bool {
        match self{
            Self::Empty | Self::FromCarver => true,
            Self::Circular(r) | Self::Hexagon(r) => r.is_finite() && *r>= 0.0,
            Self::Rectangular(half) => half.is_finite() && half.cmpge(Vec2::ZERO).all()
        }
    }
}

#[derive(Debug, Default, Clone, PartialEq, Reflect)]
pub enum FieldCarver{
    #[default] None,
    /// Fit an image over the field's X/Z extents; black carves paths, white keeps corn.
    Image{image: Handle<Image>},
}

#[derive(Debug, Clone, Copy, PartialEq, Reflect)]
pub enum FieldSpacing {
    /// Distance between adjacent corn stalks in hexagonal layout
    Hex(f32),
    /// X and Z distance between adjacent corn stalks in rectangular layout
    Rect(Vec2),
    /// Uniformly places instances in the field. specifies number of instances
    Random(u32)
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
            Self::Random(_) => Self::Rect(Vec2::ONE),
        }
    }
    pub fn as_hex(&self) -> Self {
        match self {
            Self::Rect(spacing) => Self::Hex(spacing.element_sum() * 0.5),
            Self::Hex(radius) => Self::Hex(*radius),
            Self::Random(_) => Self::Hex(1.0),
        }
    }
    pub fn is_valid(&self) -> bool {
        match self {
            Self::Hex(radius) => *radius > 0.0,
            Self::Rect(Vec2 { x, y }) => *x > 0.0 && *y > 0.0,
            Self::Random(_) => true
        }
    }
    pub fn to_vec2(&self) -> Vec2 {
        match self {
            Self::Hex(r) => Vec2::splat(*r),
            Self::Rect(v) => *v,
            Self::Random(_) => Vec2::ONE // use one so that jitter still does something in random spacing
        }
    }
}

impl SyncComponent<RenderApp> for CornField {
    type Target = crate::extract::ExtractedCornField;
}

pub fn install(app: &mut App) {
    app.register_type::<CornField>()
        .add_plugins(SyncComponentPlugin::<CornField>::default());
}

/// A borrowed description with all asset dependencies resolved in the main world.
/// Queries and algorithms borrow this view; it must not outlive its asset stores.
#[derive(Debug, Clone, Copy)]
pub struct LoadedFieldDescView<'a> {
    pub field: &'a FieldDesc,
    pub carve_image: Option<&'a Image>,
}
impl FieldDesc {
    /// Resolve image dependencies before extraction. An unavailable image is
    /// pending, not an invalid field.
    pub fn as_loaded_view<'a>(
        &'a self,
        images: &'a Assets<Image>,
    ) -> Option<LoadedFieldDescView<'a>> {
        LoadedFieldDescView::new(self, images)
    }

    /// Deep-copy dependencies once, when the description or a dependency changes.
    pub fn clone_loaded(
        &self,
        images: &Assets<Image>,
    ) -> Option<LoadedFieldDesc> {
        self.as_loaded_view(images)
            .map(|view| view.to_owned())
    }
}
impl<'a> LoadedFieldDescView<'a> {
    pub fn new(field: &'a FieldDesc, images: &'a Assets<Image>) -> Option<Self> {
        let carve_image = match &field.path_carver{
            FieldCarver::None => None,
            FieldCarver::Image { image } => {
                if let Some(image) = images.get(image.id()) {Some(image)}
                else {return None;} // fail
            }
        };
        Some(Self{field, carve_image})
    }
    pub fn try_new(field: &'a FieldDesc) -> Option<Self> {
        if let FieldCarver::Image {..} = field.path_carver {return None;}
        Some(Self{field, carve_image: None})
    }
    
    pub fn approx_instances(&self) -> Result<u32, CornFieldError>{
        self.field.is_valid()?;
        let count = FieldBase::from_field(self).instance_count();
        if count > MAX_CORN_INSTANCES as u64 {Err(CornFieldError::CountOverflow)}
        else {Ok(count as u32)}
    }
    /// Snapshot borrowed assets for a task that may outlive this frame.
    pub fn to_owned(&self) -> LoadedFieldDesc {
        LoadedFieldDesc{
            field: self.field.clone(),
            carve_image: self.carve_image.cloned(),
        }
    }
    pub fn get_carver_half_extents(&self) -> Result<Vec2, InvalidFieldDesc>{
        if let Some(image) = self.carve_image {
            Ok(image.size_f32()*0.5)
        } else {
            Err(InvalidFieldDesc::ShapeCarverMismatch)
        }
    }

    pub fn get_carve_image_handle(&self) -> Option<&Handle<Image>> {
        if let FieldCarver::Image { image } = &self.field.path_carver {
            Some(image)
        } else {None}
    }
}

/// Owned task input, including a snapshot of any resolved carving image.
/// Replace the snapshot when its description or dependencies change.
#[derive(Debug, Clone, Component)]
pub struct LoadedFieldDesc{
    pub field: FieldDesc,
    pub carve_image: Option<Image>,
}
impl LoadedFieldDesc {
    pub fn as_view(&self) -> LoadedFieldDescView<'_> {
        LoadedFieldDescView {
            field: &self.field,
            carve_image: self.carve_image.as_ref(),
        }
    }
}
