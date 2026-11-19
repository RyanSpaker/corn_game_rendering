//! Conservative model bounds. Carving can only shrink a field, so is ignored.
use crate::{
    algorithms::generate::FieldBase, asset::CornAsset, field::LoadedFieldDescView, uniforms::CornData,
};
use bevy::{camera::primitives::Aabb, prelude::*};

pub fn generated_bounds(
    field: &LoadedFieldDescView<'_>,
    model: &CornAsset,
) -> Option<Aabb> {
    let desc = field.field();
    field.approx_instances().ok()?;
    // Horizontal
    let base_extents = FieldBase::from_field(field).half_extents();
    let spacing = desc.spacing.to_vec2();
    let jitter_dist = Vec2::new(
        if spacing.x.is_finite() {spacing.x} else {0.0},
        if spacing.y.is_finite() {spacing.y} else {0.0},
    )*desc.jitter.abs();
    let model_dist = model.radius * desc.scale_range.y.abs().max(desc.scale_range.x.abs());
    let flat_extents = base_extents+jitter_dist+model_dist;
    // Vertical
    let y = [
        model.aabb.min().y * desc.scale_range.x,
        model.aabb.min().y * desc.scale_range.y,
        model.aabb.max().y * desc.scale_range.x,
        model.aabb.max().y * desc.scale_range.y,
    ];
    let min_y = y.iter().copied().fold(f32::INFINITY, f32::min);
    let max_y = y.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let center_y = (max_y+min_y)*0.5;
    let half_y = (max_y-min_y)*0.5;
    let center = Vec3A::new(desc.center.x, desc.center.y+center_y, desc.center.z);
    let half_extents = Vec3A::new(flat_extents.x, half_y, flat_extents.y);
    if !center.is_finite() || !half_extents.is_finite() {return None;}
    Some(Aabb{center, half_extents})
}

pub fn manual_bounds(instances: &[CornData], model: &CornAsset) -> Option<Aabb> {
    if instances.len() > u32::MAX as usize {
        return None;
    }
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    let mut any = false;
    for i in instances.iter().filter(|i| i.enabled != 0) {
        if !i.offset.is_finite() || !i.scale.is_finite() {
            return None;
        }
        any = true;
        let radial = model.radius * i.scale.abs();
        let y = Vec2::new(model.aabb.min().y * i.scale, model.aabb.max().y * i.scale);
        min = min.min(i.offset + Vec3::new(-radial, y.min_element(), -radial));
        max = max.max(i.offset + Vec3::new(radial, y.max_element(), radial));
    }
    if !any {
        min = Vec3::ZERO;
        max = Vec3::ZERO;
    }
    if !min.is_finite() || !max.is_finite() {return None;}
    Some(Aabb::from_min_max(min, max))
}

