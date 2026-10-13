//! Main-world API and deterministic stage-one reference algorithms.
use crate::{
    asset::{CornAsset, CornLOD, CornModel},
    data::CornData,
};
use bevy::{camera::primitives::Aabb, prelude::*};
use thiserror::Error;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Reflect)]
pub enum CornLayout {
    #[default]
    Rectangular,
    Hexagonal,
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
    #[default]
    MultiDraw,
    IndividualIndirect,
}

/// Structural choices shared by any number of fields. Changes apply at runtime.
#[derive(Asset, Reflect, Debug, Clone, PartialEq, Eq, Hash, Default)]
#[reflect(Clone)]
pub struct CornPipelineConfig {
    pub layout: CornLayout,
    pub backend: CornBackend,
    pub draw_mode: CornDrawMode,
}

/// Stage one uses flat color; texture/lighting data belongs here in later stages.
#[derive(Asset, Reflect, Debug, Clone, PartialEq)]
#[reflect(Clone)]
pub struct CornMaterial {
    pub color: LinearRgba,
    /// World-space transition distances. For N mesh LODs only N-1 are used.
    pub lod_distances: Vec<f32>,
    /// Zero disables distance culling.
    pub max_distance: f32,
    pub frustum_culling: bool,
    pub debug_lod_colors: bool,
}
impl Default for CornMaterial {
    fn default() -> Self {
        Self {
            color: LinearRgba::new(0.25, 0.6, 0.08, 1.0),
            lod_distances: vec![20., 40., 80., 160., 320.],
            max_distance: 500.,
            frustum_culling: true,
            debug_lod_colors: false,
        }
    }
}
impl CornMaterial {
    /// Ignore invalid entries, sort/deduplicate, truncate extras and extend missing
    /// transitions by doubling the last distance (starting at 20 world units).
    pub fn resolved_distances(&self, lod_count: usize) -> Vec<f32> {
        let mut values: Vec<_> = self
            .lod_distances
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v > 0.)
            .collect();
        values.sort_by(f32::total_cmp);
        values.dedup();
        values.truncate(lod_count.saturating_sub(1));
        while values.len() < lod_count.saturating_sub(1) {
            values.push(values.last().map_or(20., |v| (*v * 2.).min(f32::MAX)));
        }
        values
    }
}

/// A finite grid, in field-local X/Z space, with deterministic stalk variation.
/// Add this, `CornModel`, `CornPipeline`, and `CornMaterialHandle` to one entity.
/// `Transform` and `Visibility` are supplied automatically.
#[derive(Component, Reflect, Debug, Clone, PartialEq)]
#[reflect(Component)]
#[require(Transform, Visibility)]
pub struct CornField {
    pub columns: u32,
    pub rows: u32,
    pub spacing: Vec2,
    /// Fraction of spacing used for independent X/Z position jitter (0..=1).
    pub jitter: f32,
    pub scale_range: Vec2,
    pub seed: u32,
}
impl Default for CornField {
    fn default() -> Self {
        Self {
            columns: 128,
            rows: 128,
            spacing: Vec2::ONE,
            jitter: 0.2,
            scale_range: Vec2::new(0.8, 1.2),
            seed: 0,
        }
    }
}
#[derive(Component, Reflect, Debug, Clone)]
#[reflect(Component)]
pub struct CornPipeline(pub Handle<CornPipelineConfig>);
#[derive(Component, Reflect, Debug, Clone)]
#[reflect(Component)]
pub struct CornMaterialHandle(pub Handle<CornMaterial>);

/// Convenience bundle, with no per-stalk ECS entities or Mesh3d required.
#[derive(Bundle)]
pub struct CornFieldBundle {
    pub field: CornField,
    pub model: CornModel,
    pub pipeline: CornPipeline,
    pub material: CornMaterialHandle,
    pub transform: Transform,
}
impl CornFieldBundle {
    pub fn new(
        field: CornField,
        model: Handle<CornAsset>,
        pipeline: Handle<CornPipelineConfig>,
        material: Handle<CornMaterial>,
    ) -> Self {
        Self {
            field,
            model: CornModel(model),
            pipeline: CornPipeline(pipeline),
            material: CornMaterialHandle(material),
            transform: Transform::IDENTITY,
        }
    }
}

#[derive(Debug, Error, PartialEq)]
pub enum CornFieldError {
    #[error("field instance count overflows u32")]
    CountOverflow,
    #[error(
        "spacing must be finite and positive, jitter in [0,1], and scale range finite, positive and ordered"
    )]
    InvalidParameters,
}
impl CornField {
    pub fn instance_count(&self) -> Result<u32, CornFieldError> {
        if !self.spacing.is_finite()
            || self.spacing.min_element() <= 0.
            || !self.jitter.is_finite()
            || !(0. ..=1.).contains(&self.jitter)
            || !self.scale_range.is_finite()
            || self.scale_range.x <= 0.
            || self.scale_range.y < self.scale_range.x
        {
            return Err(CornFieldError::InvalidParameters);
        }
        self.columns
            .checked_mul(self.rows)
            .ok_or(CornFieldError::CountOverflow)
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

/// CPU fallback and test oracle; hash arithmetic is identical to WGSL.
pub fn generate_instances(
    field: &CornField,
    layout: CornLayout,
) -> Result<Vec<CornData>, CornFieldError> {
    let count = field.instance_count()?;
    Ok((0..count)
        .map(|id| {
            let row = id / field.columns;
            let col = id % field.columns;
            let seed = id ^ field.seed;
            let hex = layout == CornLayout::Hexagonal;
            let x = (col as f32 + if hex { (row & 1) as f32 * 0.5 } else { 0. }) * field.spacing.x;
            let z = row as f32 * field.spacing.y * if hex { 0.8660254 } else { 1. };
            let angle = random(seed.wrapping_add(3)) * std::f32::consts::TAU;
            CornData {
                offset: Vec3::new(
                    x + (random(seed) - 0.5) * field.jitter * field.spacing.x,
                    0.,
                    z + (random(seed.wrapping_add(1)) - 0.5) * field.jitter * field.spacing.y,
                ),
                scale: field.scale_range.x
                    + random(seed.wrapping_add(2)) * (field.scale_range.y - field.scale_range.x),
                rotation: Vec2::new(angle.sin(), angle.cos()),
                uuid: id,
                enabled: 1,
            }
        })
        .collect())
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
pub(crate) fn mesh_radius(mesh: &Mesh) -> Option<f32> {
    use bevy::camera::primitives::MeshAabb;
    let Aabb {
        center,
        half_extents,
    } = mesh.compute_aabb()?;
    Some(center.length() + half_extents.length())
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CornIndirect {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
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
    let cutoffs = material.resolved_distances(lods.len());
    let stretch = transform_stretch(world_from_field);
    let mut groups = vec![Vec::new(); lods.len()];
    for instance in instances {
        if instance.enabled == 0 || groups.is_empty() {
            continue;
        }
        let center = world_from_field.transform_point3(instance.offset);
        let r = radius * instance.scale * stretch;
        let distance = center.distance(camera);
        if material.max_distance.is_finite()
            && material.max_distance > 0.
            && distance > material.max_distance + r
        {
            continue;
        }
        if material.frustum_culling
            && planes
                .iter()
                .any(|p| p.dot(center.extend(1.)) < -r * p.truncate().length())
        {
            continue;
        }
        let lod = cutoffs.partition_point(|cutoff| distance >= *cutoff);
        let mut instance = *instance;
        instance.enabled = lod as u32;
        groups[lod].push(instance);
    }
    let mut compacted = Vec::new();
    let mut indirect = Vec::new();
    for (lod, group) in lods.iter().zip(groups) {
        indirect.push(CornIndirect {
            index_count: lod.index_count as u32,
            instance_count: group.len() as u32,
            first_index: lod.index_offset as u32,
            base_vertex: 0,
            first_instance: compacted.len() as u32,
        });
        compacted.extend(group);
    }
    (compacted, indirect)
}
