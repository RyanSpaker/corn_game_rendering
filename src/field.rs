//! Main-world API and deterministic stage-one reference algorithms.
use crate::{CornFieldError, algorithms::calculate_instances, data::CornData};
use bevy::prelude::*;

/// Corn Field Description Component
/// - Describes how instances are positioned
#[derive(Debug, Clone, PartialEq, Component, Reflect)]
#[reflect(Component)] #[require(Transform, Visibility)]
pub enum CornField{
    /// Manually Specified Corn Instances
    Manual(Vec<CornData>),
    /// Auto Generated Corn Instances
    Generated(FieldDesc)
}
impl Default for CornField{fn default() -> Self {Self::Manual(vec![])}}
#[derive(Debug, Default, Clone, Copy, PartialEq, Reflect)]
pub struct FieldDesc{
    /// Distance from center to sides. Half of width and length;
    pub half_extents: Vec2,
    /// Offset from entity location to use as the center of the corn field
    pub center: Vec3,
    /// Distance between corn stalks, must match pipeline layout. Must be >0.0, infinity means single corn stalk on a dimension.
    pub spacing: FieldSpacing,
    /// Fraction of spacing used for independent X/Z position jitter (0..=1).
    pub jitter: f32,
    /// Range of vertical scaling for the corn
    pub scale_range: Vec2,
    /// Seed used for instance generation
    pub seed: u32,
}
#[derive(Debug, Clone, Copy, PartialEq, Reflect)]
pub enum FieldSpacing{
    /// Treated as Hex(v), or Rect(Vec2(v, v)) depending on the pipeline
    Auto(f32),
    /// Distance between adjacent corn stalks in hexagonal layout
    Hex(f32),
    /// X and Z distance between adjacent corn stalks in rectangular layout
    Rect(Vec2)
}
impl Default for FieldSpacing{fn default() -> Self {Self::Auto(f32::INFINITY)}}
impl FieldSpacing{
    pub fn as_rect(&self) -> Self{
        match self{
            Self::Rect(spacing) => Self::Rect(*spacing),
            Self::Hex(radius) | Self::Auto(radius) => Self::Rect(Vec2::splat(*radius)),
        }
    }
    pub fn as_hex(&self) -> Self{
        match self{
            Self::Rect(spacing) => Self::Hex(spacing.element_sum()*0.5),
            Self::Hex(radius) | Self::Auto(radius) => Self::Hex(*radius)
        }
    }
    pub fn is_valid(&self) -> bool {
        match self{
            Self::Auto(radius) | Self::Hex(radius) => *radius > 0.0,
            Self::Rect(Vec2 { x, y }) => *x > 0.0 && *y > 0.0,
        }
    }
}
impl CornField{
    pub fn instance_count(&self) -> Result<usize, CornFieldError>{
        match self{
            CornField::Manual(vec) => Ok(vec.len()),
            CornField::Generated(FieldDesc { 
                half_extents, 
                spacing,
                ..
            }) => {
                if !half_extents.is_finite() || half_extents.x < 0.0 || half_extents.y < 0.0 {return Err(CornFieldError::InvalidFieldDesc);}
                if !spacing.is_valid() {return Err(CornFieldError::InvalidFieldDesc);}
                Ok(calculate_instances(half_extents, spacing))
            }
        }
    }
}

