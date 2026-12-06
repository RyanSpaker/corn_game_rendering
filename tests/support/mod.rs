#![allow(dead_code)]
use bevy::prelude::*;
use corn_game_rendering::{
    CornFieldError,
    algorithms::generate::generate_instances,
    field::{CornField, FieldDesc, FieldSpacing, LoadedFieldDescView},
    uniforms::{CornData, GenerationUniform},
};

pub async fn generate_field(field: &CornField) -> Result<Vec<CornData>, CornFieldError> {
    match field {
        CornField::Manual(instances) => Ok(instances.clone()),
        CornField::Generated(desc) => {
            let view =
                LoadedFieldDescView::try_new(desc).ok_or(CornFieldError::FailedToLoadFieldDesc)?;
            view.approx_instances()?;
            Ok(generate_instances(view).await)
        }
    }
}

/// Reference for the unchanged generate.wesl ABI. CPU randomization is now a
/// separate algorithm, so GPU results must not be compared to CPU generation.
pub fn shader_instances(desc: &FieldDesc) -> Vec<CornData> {
    let uniform = GenerationUniform::new(&LoadedFieldDescView::try_new(desc).unwrap()).unwrap();
    let columns = uniform.dimensions.x;
    let odd_columns = uniform.dimensions.y;
    let hex = matches!(desc.spacing, FieldSpacing::Hex(_));
    (0..uniform.dimensions.z)
        .map(|id| {
            let pair = id / (columns + odd_columns);
            let within = id % (columns + odd_columns);
            let odd = within >= columns;
            let row = pair * 2 + u32::from(odd);
            let col = if odd { within - columns } else { within };
            let x = col as f32 + if hex && odd { 0.5 } else { 0. };
            let z = row as f32 * if hex { 0.8660254 } else { 1. };
            let seed = id ^ desc.seed;
            let angle = random(seed.wrapping_add(3)) * std::f32::consts::TAU;
            CornData {
                offset: uniform.origin.truncate()
                    + Vec3::new(
                        (x + (random(seed) - 0.5) * desc.jitter) * uniform.spacing_jitter.x,
                        0.,
                        (z + (random(seed.wrapping_add(1)) - 0.5) * desc.jitter)
                            * uniform.spacing_jitter.y,
                    ),
                scale: desc.scale_range.x
                    + random(seed.wrapping_add(2)) * (desc.scale_range.y - desc.scale_range.x),
                rotation: Vec2::new(angle.sin(), angle.cos()),
                uuid: id,
                enabled: 1,
            }
        })
        .collect()
}
fn random(mut value: u32) -> f32 {
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb352d);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846ca68b);
    value ^= value >> 16;
    (value & 0x00ff_ffff) as f32 / 16777216.
}
