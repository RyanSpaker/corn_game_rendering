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
    pub half_extents: Vec2,
    pub center: Vec3,
    pub spacing: FieldSpacing,
    /// Fraction of spacing used for independent X/Z position jitter (0..=1).
    pub jitter: f32,
    pub scale_range: Vec2,
    pub seed: u32,
}
#[derive(Debug, Clone, Copy, PartialEq, Reflect)]
pub enum FieldSpacing{
    /// Distance between adjacent corn stalks in hexagonal layout
    Hex(f32),
    /// X and Z distance between adjacent corn stalks in rectangular layout
    Rect(Vec2)
}
impl Default for FieldSpacing{fn default() -> Self {Self::Hex(0.6)}}
impl FieldSpacing{
    pub fn as_rect(&self) -> Self{
        match self{
            Self::Rect(spacing) => Self::Rect(*spacing),
            Self::Hex(radius) => Self::Rect(Vec2::ONE*radius)
        }
    }
    pub fn as_hex(&self) -> Self{
        match self{
            Self::Rect(spacing) => Self::Hex(0.5*(spacing.x+spacing.y)),
            Self::Hex(radius) => Self::Hex(*radius)
        }
    }
    pub fn is_valid(&self) -> bool {
        match self{
            Self::Hex(radius) => radius.is_finite() && *radius > 0.0,
            Self::Rect(spacing) => spacing.is_finite() && spacing.x > 0.0 && spacing.y > 0.0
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

