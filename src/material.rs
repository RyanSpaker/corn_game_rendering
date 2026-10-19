use bevy::prelude::*;

use crate::CornFieldError;

#[derive(Component, Reflect, Debug, Clone)]
#[reflect(Component)]
pub struct CornMaterialHandle(pub Handle<CornMaterial>);

/// Data used for rendering a corn field
#[derive(Asset, Reflect, Debug, Clone, PartialEq)]
#[reflect(Clone)]
pub struct CornMaterial {
    pub color: LinearRgba,
    /// World-space transition distances.
    pub lod_distances: Vec<f32>,
    /// Maximum distance to render corn
    pub max_distance: f32,
    pub frustum_culling: bool,
    pub debug_lod_colors: bool,
}
impl Default for CornMaterial {
    fn default() -> Self {
        Self {
            color: LinearRgba::new(0.25, 0.6, 0.08, 1.0),
            lod_distances: vec![5., 20., 40., 80., 160., 320.],
            max_distance: f32::INFINITY,
            frustum_culling: true,
            debug_lod_colors: false,
        }
    }
}
impl CornMaterial {
    /// validate entries, extend to lod_count-1 using max_distance
    pub fn resolved_distances(&self, lod_count: usize) -> Result<Vec<f32>, CornFieldError> {
        let mut values: Vec<_> = self
            .lod_distances
            .iter()
            .copied()
            .collect();
        if values.iter().any(|v| v.is_nan() || *v <= 0.) {return Err(CornFieldError::InvalidCutoffs);}
        if values.len() >= lod_count {return Err(CornFieldError::InvalidCutoffs);}
        values.sort_by(f32::total_cmp);
        while values.len() < lod_count-1 {values.push(self.max_distance);}
        Ok(values)
    }
}
