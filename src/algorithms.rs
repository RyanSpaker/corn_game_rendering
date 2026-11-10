//! Deterministic CPU generation and culling, also used as the GPU test oracle.
use crate::{
    CornFieldError,
    asset::{CornAsset, CornLOD},
    data::{CornData, CornIndirect},
    field::{CornField, FieldDesc, FieldSpacing},
    material::CornMaterial,
    pipeline::{CornLayout, CornPipelineConfig},
};
use bevy::{
    camera::primitives::Aabb,
    math::{Mat3, Mat4, Vec2, Vec3, Vec4},
    prelude::*,
};

/// Maximum work between cooperative suspension points.
pub(crate) const CPU_CHUNK: usize = 2048;

pub const MAX_INSTANCES: u32 = 256 * 256 * 256;

/// Resolved rectangular rows or alternating long/short hexagonal rows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GenerationGrid {
    pub columns: u32,
    pub odd_columns: u32,
    pub count: u32,
    pub spacing: Vec2,
    pub origin: Vec3,
}
impl GenerationGrid {
    pub fn new(desc: &FieldDesc, layout: &CornLayout) -> Result<Self, CornFieldError> {
        if !desc.half_extents.is_finite()
            || desc.half_extents.min_element() < 0.
            || !desc.center.is_finite()
            || !desc.spacing.is_valid()
            || !desc.jitter.is_finite()
            || !(0. ..=1.).contains(&desc.jitter)
            || !desc.scale_range.is_finite()
            || desc.scale_range.x <= 0.
            || desc.scale_range.y < desc.scale_range.x
        {
            return Err(CornFieldError::InvalidFieldDesc);
        }
        let spacing = match (layout, desc.spacing) {
            (CornLayout::Rectangular, FieldSpacing::Auto(v)) => Vec2::splat(v),
            (CornLayout::Rectangular, FieldSpacing::Rect(v)) => v,
            (CornLayout::Hexagonal, FieldSpacing::Auto(v) | FieldSpacing::Hex(v)) => Vec2::splat(v),
            _ => return Err(CornFieldError::InvalidFieldDesc),
        };
        let axis_count = |width: f64, step: f64| -> Result<u32, CornFieldError> {
            let count = (width / step).floor() + 1.;
            if count > u32::MAX as f64 {
                return Err(CornFieldError::CountOverflow);
            }
            Ok(count as u32)
        };
        let width = desc.half_extents.as_dvec2() * 2.;
        let columns = axis_count(width.x, spacing.x as f64)?;
        let rows = axis_count(
            width.y,
            spacing.y as f64
                * if matches!(layout, CornLayout::Hexagonal) {
                    3_f64.sqrt() * 0.5
                } else {
                    1.
                },
        )?;
        let odd_columns = if matches!(layout, CornLayout::Hexagonal) && spacing.x.is_finite() {
            if width.x < spacing.x as f64 * 0.5 {
                0
            } else {
                axis_count(width.x - spacing.x as f64 * 0.5, spacing.x as f64)?
            }
        } else {
            columns
        };
        let count = u64::from(rows.div_ceil(2)) * u64::from(columns)
            + u64::from(rows / 2) * u64::from(odd_columns);
        let count = u32::try_from(count).map_err(|_| CornFieldError::CountOverflow)?;
        if count > MAX_INSTANCES {
            return Err(CornFieldError::CountOverflow);
        }
        let origin = desc.center
            - Vec3::new(
                if spacing.x.is_finite() {
                    desc.half_extents.x
                } else {
                    0.
                },
                0.,
                if spacing.y.is_finite() {
                    desc.half_extents.y
                } else {
                    0.
                },
            );
        Ok(Self {
            columns,
            odd_columns,
            count,
            spacing: Vec2::new(
                if spacing.x.is_finite() { spacing.x } else { 0. },
                if spacing.y.is_finite() { spacing.y } else { 0. },
            ),
            origin,
        })
    }
}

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

pub fn compute_bounds(
    field: &CornField,
    model: &CornAsset,
    pipeline: &CornPipelineConfig,
) -> Option<Aabb> {
    let model_min_y = model.aabb.min().y;
    let model_max_y = model.aabb.max().y;
    let (min, max) = match &*field {
        CornField::Manual(instances) => {
            if field.instance_count().is_err() {
                return None;
            }
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = Vec3::splat(f32::NEG_INFINITY);
            for i in instances {
                if i.enabled == 0 {
                    continue;
                }
                let radial = model.radius * i.scale.abs();
                let y = Vec2::new(model_min_y * i.scale, model_max_y * i.scale);
                min = min.min(i.offset + Vec3::new(-radial, y.min_element(), -radial));
                max = max.max(i.offset + Vec3::new(radial, y.max_element(), radial));
            }
            if !instances.iter().any(|i| i.enabled != 0) {
                (Vec3::ZERO, Vec3::ZERO)
            } else {
                (min, max)
            }
        }
        CornField::Generated(desc) => {
            let Ok(grid) = GenerationGrid::new(desc, &pipeline.layout) else {
                return None;
            };
            let radial = model.radius * desc.scale_range.y;
            let jitter = grid.spacing * desc.jitter * 0.5;
            let extents = desc.half_extents + jitter + Vec2::splat(radial);
            let y = [
                model_min_y * desc.scale_range.x,
                model_min_y * desc.scale_range.y,
                model_max_y * desc.scale_range.x,
                model_max_y * desc.scale_range.y,
            ];
            (
                desc.center
                    + Vec3::new(
                        -extents.x,
                        y.iter().copied().fold(f32::INFINITY, f32::min),
                        -extents.y,
                    ),
                desc.center
                    + Vec3::new(
                        extents.x,
                        y.iter().copied().fold(f32::NEG_INFINITY, f32::max),
                        extents.y,
                    ),
            )
        }
    };
    if min.is_finite() && max.is_finite() {
        Some(Aabb::from_min_max(min, max))
    } else {
        None
    }
}

/// Auto spacing uses a rectangular layout when no pipeline is available.
pub fn calculate_instances(half_extents: &Vec2, spacing: &FieldSpacing) -> usize {
    GenerationGrid::new(
        &FieldDesc {
            half_extents: *half_extents,
            spacing: *spacing,
            ..default()
        },
        if matches!(spacing, FieldSpacing::Hex(_)) {
            &CornLayout::Hexagonal
        } else {
            &CornLayout::Rectangular
        },
    )
    .map_or(usize::MAX, |grid| grid.count as usize)
}

/// Deterministic generation with cooperative suspension between bounded chunks.
pub async fn generate_instances(
    field: &CornField,
    layout: CornLayout,
) -> Result<Vec<CornData>, CornFieldError> {
    let CornField::Generated(desc) = field else {
        field.instance_count()?;
        let CornField::Manual(instances) = field else {
            unreachable!()
        };
        let mut result = Vec::with_capacity(instances.len());
        for chunk in instances.chunks(CPU_CHUNK) {
            result.extend_from_slice(chunk);
            bevy::tasks::futures_lite::future::yield_now().await;
        }
        return Ok(result);
    };
    let grid = GenerationGrid::new(desc, &layout)?;
    if grid.count > MAX_INSTANCES {
        return Err(CornFieldError::CountOverflow);
    }
    let mut result = Vec::with_capacity(grid.count as usize);
    for id in 0..grid.count {
        let pair_width = grid.columns + grid.odd_columns;
        let pair = id / pair_width;
        let within = id % pair_width;
        let odd = within >= grid.columns;
        let row = pair * 2 + u32::from(odd);
        let col = if odd { within - grid.columns } else { within };
        let seed = id ^ desc.seed;
        let hex = layout == CornLayout::Hexagonal;
        let x = (col as f32 + if hex && odd { 0.5 } else { 0. }) * grid.spacing.x;
        let z = row as f32 * grid.spacing.y * if hex { 0.8660254 } else { 1. };
        let angle = random(seed.wrapping_add(3)) * std::f32::consts::TAU;
        result.push(CornData {
            offset: grid.origin
                + Vec3::new(
                    x + (random(seed) - 0.5) * desc.jitter * grid.spacing.x,
                    0.,
                    z + (random(seed.wrapping_add(1)) - 0.5) * desc.jitter * grid.spacing.y,
                ),
            scale: desc.scale_range.x
                + random(seed.wrapping_add(2)) * (desc.scale_range.y - desc.scale_range.x),
            rotation: Vec2::new(angle.sin(), angle.cos()),
            uuid: id,
            enabled: 1,
        });
        if (id as usize + 1).is_multiple_of(CPU_CHUNK) {
            bevy::tasks::futures_lite::future::yield_now().await;
        }
    }
    Ok(result)
}

/// Unnormalized inward planes for Bevy's 0..1 reverse-Z clip volume. A zero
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
/// Sorted transitions, extended to the model's LOD count. Extra transitions
/// are ignored; the final LOD always exists even past the last cutoff.
pub fn resolve_lod_distances(material: &CornMaterial, lod_count: usize) -> Vec<f32> {
    let mut cutoffs = material.lod_distances.clone();
    cutoffs.sort_by(f32::total_cmp);
    cutoffs.resize(lod_count.saturating_sub(1), material.max_distance);
    cutoffs
}

/// Stable counting-sort compaction: one classification pass and one scatter
/// pass, using O(instances + LODs) memory without per-LOD instance vectors.
#[allow(clippy::too_many_arguments)]
pub async fn compact_instances(
    instances: &[CornData],
    world_from_field: Mat4,
    camera: Vec3,
    planes: &[Vec4; 6],
    radius: f32,
    material: &CornMaterial,
    lods: &[CornLOD],
) -> (Vec<CornData>, Vec<CornIndirect>) {
    if lods.is_empty() {
        return (vec![], vec![]);
    }
    let cutoffs = resolve_lod_distances(material, lods.len());
    let radius = radius * transform_stretch(world_from_field);
    let plane_lengths = planes.map(|plane| plane.truncate().length());
    let mut counts = vec![0u32; lods.len()];
    let mut votes = Vec::with_capacity(instances.len());
    for (index, instance) in instances.iter().enumerate() {
        if index > 0 && index.is_multiple_of(CPU_CHUNK) {
            bevy::tasks::futures_lite::future::yield_now().await;
        }
        let center = world_from_field.transform_point3(instance.offset);
        let r = radius * instance.scale.abs();
        let distance = center.distance(camera);
        let visible = instance.enabled != 0
            && center.is_finite()
            && r.is_finite()
            && distance <= material.max_distance + r
            && (!material.frustum_culling
                || planes
                    .iter()
                    .zip(plane_lengths)
                    .all(|(p, length)| p.dot(center.extend(1.)) >= -r * length));
        let lod = if visible {
            cutoffs
                .iter()
                .take_while(|&&cutoff| distance >= cutoff)
                .count()
        } else {
            lods.len()
        };
        votes.push(lod);
        if visible {
            counts[lod] += 1;
        }
    }
    let mut start = 0;
    let indirect: Vec<_> = lods
        .iter()
        .zip(&counts)
        .map(|(lod, &count)| {
            let draw = CornIndirect {
                index_count: lod.index_count as u32,
                instance_count: count,
                first_index: lod.index_offset as u32,
                base_vertex: 0,
                first_instance: start,
            };
            start += count;
            draw
        })
        .collect();
    let mut cursors: Vec<_> = indirect
        .iter()
        .map(|draw| draw.first_instance as usize)
        .collect();
    let mut output = vec![CornData::default(); start as usize];
    for (index, (instance, lod)) in instances.iter().zip(votes).enumerate() {
        if index > 0 && index.is_multiple_of(CPU_CHUNK) {
            bevy::tasks::futures_lite::future::yield_now().await;
        }
        if lod == lods.len() {
            continue;
        }
        let mut instance = *instance;
        instance.enabled = lod as u32;
        output[cursors[lod]] = instance;
        cursors[lod] += 1;
    }
    (output, indirect)
}
