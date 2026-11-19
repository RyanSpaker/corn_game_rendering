use crate::{
    algorithms::ASYNC_CPU_CHUNK,
    asset::CornLOD,
    material::CornMaterial,
    uniforms::{CornData, CornIndirect},
};
use bevy::prelude::*;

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

/// Material/model-dependent data prepared once per change, shared by view jobs.
#[derive(Debug)]
pub struct CompactionSettings {
    lods: Vec<CornLOD>,
    cutoffs: Vec<f32>,
    max_distance: f32,
    frustum_culling: bool,
}
impl CompactionSettings {
    pub fn new(material: &CornMaterial, lods: &[CornLOD]) -> Self {
        Self {
            lods: lods.to_vec(),
            cutoffs: resolve_lod_distances(material, lods.len()),
            max_distance: material.max_distance,
            frustum_culling: material.frustum_culling,
        }
    }
    pub fn lods(&self) -> &[CornLOD] {
        &self.lods
    }
}

/// Small per-job camera/transform snapshot. No assets or variable-sized data.
#[derive(Clone, Copy, Debug)]
pub struct CompactionView {
    pub world_from_field: Mat4,
    pub camera: Vec3,
    pub planes: [Vec4; 6],
    pub radius: f32,
}

/// Default visibility/LOD classifier, independent of stable scatter.
pub async fn compact_with(
    instances: &[CornData],
    view: CompactionView,
    settings: &CompactionSettings,
) -> (Vec<CornData>, Vec<CornIndirect>) {
    let radius = view.radius * transform_stretch(view.world_from_field);
    let plane_lengths = view.planes.map(|p| p.truncate().length());
    compact_by(instances, &settings.lods, |instance| {
        let center = view.world_from_field.transform_point3(instance.offset);
        let r = radius * instance.scale.abs();
        let distance = center.distance(view.camera);
        let visible = instance.enabled != 0
            && center.is_finite()
            && r.is_finite()
            && distance <= settings.max_distance + r
            && (!settings.frustum_culling
                || view
                    .planes
                    .iter()
                    .zip(plane_lengths)
                    .all(|(p, length)| p.dot(center.extend(1.)) >= -r * length));
        visible.then(|| {
            settings
                .cutoffs
                .iter()
                .take_while(|&&cutoff| distance >= cutoff)
                .count()
        })
    })
    .await
}

/// Compatibility adapter; retained render jobs cache CompactionSettings instead.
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
    compact_with(
        instances,
        CompactionView {
            world_from_field,
            camera,
            planes: *planes,
            radius,
        },
        &CompactionSettings::new(material, lods),
    )
    .await
}

/// Stable counting-sort compaction using O(instances + LODs) memory. A classifier
/// selects a LOD or None. Out-of-range LODs are discarded. Classification and
/// scatter both yield in bounded chunks, even when no instances survive.
pub async fn compact_by(
    instances: &[CornData],
    lods: &[CornLOD],
    mut classify: impl FnMut(&CornData) -> Option<usize>,
) -> (Vec<CornData>, Vec<CornIndirect>) {
    if lods.is_empty() {
        return (vec![], vec![]);
    }
    assert!(
        instances.len() <= u32::MAX as usize,
        "instance count must fit indirect draws"
    );
    let mut counts = vec![0u32; lods.len()];
    let mut votes = Vec::with_capacity(instances.len());
    for (index, instance) in instances.iter().enumerate() {
        if index > 0 && index.is_multiple_of(ASYNC_CPU_CHUNK) {
            bevy::tasks::futures_lite::future::yield_now().await;
        }
        let lod = classify(instance)
            .filter(|&lod| lod < lods.len())
            .unwrap_or(lods.len());
        votes.push(lod);
        if lod < lods.len() {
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
        if index > 0 && index.is_multiple_of(ASYNC_CPU_CHUNK) {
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
