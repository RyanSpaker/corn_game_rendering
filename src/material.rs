use bevy::prelude::*;

#[derive(Component, Reflect, Debug, Clone)]
#[reflect(Component)]
pub struct CornMaterialHandle(pub Handle<CornMaterial>);

/// Stage one uses flat color; texture/lighting data belongs here in later stages.
#[derive(Asset, Reflect, Debug, Clone, PartialEq)]
#[reflect(Clone)]
pub struct CornMaterial {
    pub color: LinearRgba,
    /// World-space transition distances. For N mesh LODs, Nth cuttoff is used as max render distance.
    pub lod_distances: Vec<f32>,
    pub frustum_culling: bool,
    pub debug_lod_colors: bool,
}
impl Default for CornMaterial {
    fn default() -> Self {
        Self {
            color: LinearRgba::new(0.25, 0.6, 0.08, 1.0),
            lod_distances: vec![5., 20., 40., 80., 160., 320., 1000.],
            frustum_culling: true,
            debug_lod_colors: false,
        }
    }
}
impl CornMaterial {
    /// Ignore invalid entries, sort/deduplicate, truncate extras and extend missing with inf.
    pub fn resolved_distances(&self, lod_count: usize) -> Vec<f32> {
        let mut values: Vec<_> = self
            .lod_distances
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v > 0.)
            .collect();
        values.sort_by(f32::total_cmp);
        values.dedup();
        values.truncate(lod_count);
        while values.len() < lod_count {values.push(f32::INFINITY);}
        values
    }
}
