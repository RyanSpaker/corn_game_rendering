use std::ops::Div;

use bevy::{camera::primitives::Aabb, math::{Mat3, Mat4, Vec2, Vec3, Vec4}, mesh::Mesh};

use crate::{CornFieldError, asset::CornLOD, data::{CornData, CornIndirect}, field::{CornField, FieldSpacing}, material::CornMaterial, pipeline::CornLayout};

pub(crate) fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}
fn random(x: u32) -> f32 {
    (hash(x) & 0x00ff_ffff) as f32 / 16777216.
}

/// Requires spacing to be finite, positive, and non-zero. half_extents must be positive and finite.
pub fn calculate_instances(half_extents: &Vec2, spacing: &FieldSpacing) -> usize{
    let x = half_extents.x as f64 * 2.0;
    let y = half_extents.x as f64 * 2.0;
    match spacing{
        FieldSpacing::Rect(spacing) => {
            let x_count = (x/spacing.x as f64) as usize + 1;
            let y_count = (y/spacing.y as f64) as usize + 1;
            x_count*y_count
        },
        FieldSpacing::Hex(radius) => {
            let r = *radius as f64;
            let double_x_count = (2.0*x/r) as usize + 1;
            let x_count_a = (double_x_count+1)/2; // even rows
            let x_count_b = double_x_count/2; // odd rows
            let y_count = (2.0*y/(r*3.0_f64.sqrt())) as usize + 1;
            let total = ((y_count+1)/2)*x_count_a + (y_count/2)*x_count_b;
            total
        }
    }
    
}

/// CPU fallback and test oracle; hash arithmetic is identical to WGSL.
pub fn generate_instances(
    field: &CornField,
    layout: CornLayout,
) -> Result<Vec<CornData>, CornFieldError> {
    todo!()
    // let count = field.instance_count()?;
    // Ok((0..count)
    //     .map(|id| {
    //         let row = id / field.columns;
    //         let col = id % field.columns;
    //         let seed = id ^ field.seed;
    //         let hex = layout == CornLayout::Hexagonal;
    //         let x = (col as f32 + if hex { (row & 1) as f32 * 0.5 } else { 0. }) * field.spacing.x;
    //         let z = row as f32 * field.spacing.y * if hex { 0.8660254 } else { 1. };
    //         let angle = random(seed.wrapping_add(3)) * std::f32::consts::TAU;
    //         CornData {
    //             offset: Vec3::new(
    //                 x + (random(seed) - 0.5) * field.jitter * field.spacing.x,
    //                 0.,
    //                 z + (random(seed.wrapping_add(1)) - 0.5) * field.jitter * field.spacing.y,
    //             ),
    //             scale: field.scale_range.x
    //                 + random(seed.wrapping_add(2)) * (field.scale_range.y - field.scale_range.x),
    //             rotation: Vec2::new(angle.sin(), angle.cos()),
    //             uuid: id,
    //             enabled: 1,
    //         }
    //     })
    //     .collect())
}

/// Unnormalized inward planes for Bevy's 0..1 reVece-Z clip volume. A zero
/// normal at an infinite far plane is valid and never rejects an instance.
pub fn frustum_planes(clip_from_world: Mat4) -> [Vec4; 6] {
    let m = clip_from_world.transpose();
    [
        m.w_axis + m.x_axis,
        m.w_axis - m.x_axis,
        m.w_axis + m.y_axis,
        m.w_axis - m.y_axis,
        m.z_axis,
        m.w_axis - m.z_axis,
    ]
}
/// Upper bound on linear transform stretch, including nonuniform scale/shear.
pub(crate) fn transform_stretch(m: Mat4) -> f32 {
    let a = Mat3::from_mat4(m);
    let col = a.x_axis.abs() + a.y_axis.abs() + a.z_axis.abs();
    let row = a.transpose().x_axis.abs() + a.transpose().y_axis.abs() + a.transpose().z_axis.abs();
    (col.max_element() * row.max_element()).sqrt()
}
pub(crate) fn mesh_radius(mesh: &Mesh) -> Option<f32> {
    use bevy::camera::primitives::MeshAabb;
    let Aabb {
        center,
        half_extents,
    } = mesh.compute_aabb()?;
    Some(center.length() + half_extents.length())
}

/// Stable LOD grouping with conservative sphere/frustum tests. Distances and
/// radius are world-space. Compacted `enabled` stores the LOD for debug coloring.
pub fn compact_instances(
    instances: &[CornData],
    world_from_field: Mat4,
    camera: Vec3,
    planes: &[Vec4; 6],
    radius: f32,
    material: &CornMaterial,
    lods: &[CornLOD],
) -> (Vec<CornData>, Vec<CornIndirect>) {
    todo!()
    // let cutoffs = material.resolved_distances(lods.len());
    // let stretch = transform_stretch(world_from_field);
    // let mut groups = vec![Vec::new(); lods.len()];
    // for instance in instances {
    //     if instance.enabled == 0 || groups.is_empty() {
    //         continue;
    //     }
    //     let center = world_from_field.transform_point3(instance.offset);
    //     let r = radius * instance.scale * stretch;
    //     let distance = center.distance(camera);
    //     if material.max_distance.is_finite()
    //         && material.max_distance > 0.
    //         && distance > material.max_distance + r
    //     {
    //         continue;
    //     }
    //     if material.frustum_culling
    //         && planes
    //             .iter()
    //             .any(|p| p.dot(center.extend(1.)) < -r * p.truncate().length())
    //     {
    //         continue;
    //     }
    //     let lod = cutoffs.partition_point(|cutoff| distance >= *cutoff);
    //     let mut instance = *instance;
    //     instance.enabled = lod as u32;
    //     groups[lod].push(instance);
    // }
    // let mut compacted = Vec::new();
    // let mut indirect = Vec::new();
    // for (lod, group) in lods.iter().zip(groups) {
    //     indirect.push(CornIndirect {
    //         index_count: lod.index_count as u32,
    //         instance_count: group.len() as u32,
    //         first_index: lod.index_offset as u32,
    //         base_vertex: 0,
    //         first_instance: compacted.len() as u32,
    //     });
    //     compacted.extend(group);
    // }
    // (compacted, indirect)
}
