#![allow(dead_code)]

use bevy::prelude::*;
use corn_game_rendering::{
    CornFieldError,
    algorithms::{generate::generate_instances, random, TAU},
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
    let config = GenerationUniform::new(&LoadedFieldDescView::try_new(desc).unwrap()).unwrap();
    let hex = matches!(desc.spacing, FieldSpacing::Hex(_));
    (0..config.count).map(|mut id| {
        let col; let row; let jitter_scale;
        if hex {
            id *= 2;
            row = id / config.width;
            // every other original column adds 1, if the width is even
            col = id%config.width + (row%2)*((config.width+1)%2);
            jitter_scale = Vec2::splat(config.step.x*config.jitter);
        } else {
            row = id/config.width;
            col = id%config.width;
            jitter_scale = config.step*config.jitter;
        }
        let pos = Vec2::new(col as f32, row as f32)*config.step;
        let seed = id^config.seed;
        let jitter = jitter_scale*(Vec2::new(random(seed), random(seed+1))*2.0 - 1.0);
        let angle = random(seed+2)*TAU;
        let scale = config.scale_range.x + random(seed+3)*config.scale_range.y;
        CornData{
            offset: config.origin + Vec3::new(
                pos.x+jitter.x,
                0.0,
                pos.y+jitter.y
            ),
            scale,
            rotation: Vec2::new(angle.sin(), angle.cos()),
            uuid: id,
            enabled: 1
        }
    }).collect()
}
