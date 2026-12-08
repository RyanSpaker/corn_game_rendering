#![allow(dead_code)]

use bevy::prelude::*;
use corn_game_rendering::{
    CornFieldError,
    algorithms::{TAU, generate::generate_instances, random},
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

/// Shader generation reference. CPU generation uses separate randomization.
pub fn shader_instances(desc: &FieldDesc) -> Vec<CornData> {
    shader_instances_loaded(LoadedFieldDescView::try_new(desc).unwrap())
}

pub fn shader_instances_loaded(view: LoadedFieldDescView<'_>) -> Vec<CornData> {
    let desc = view.field;
    let config = GenerationUniform::new(&view).unwrap();
    let hex = matches!(desc.spacing, FieldSpacing::Hex(_));
    (0..config.count)
        .map(|id| {
            let col;
            let row;
            let jitter_scale;
            if hex {
                let index = id * 2;
                row = index / config.width;
                // every other original column adds 1, if the width is even
                col = index % config.width + (row % 2) * ((config.width + 1) % 2);
                jitter_scale = Vec2::splat(config.step.x * config.jitter);
            } else {
                row = id / config.width;
                col = id % config.width;
                jitter_scale = config.step * config.jitter;
            }
            let pos = Vec2::new(col as f32, row as f32) * config.step;
            let seed = id ^ config.seed;
            let jitter = jitter_scale * (Vec2::new(random(seed), random(seed + 1)) * 2.0 - 1.0);
            let angle = random(seed + 2) * TAU;
            let scale = config.scale_range.x + random(seed + 3) * config.scale_range.y;
            CornData {
                offset: config.origin + Vec3::new(pos.x + jitter.x, 0.0, pos.y + jitter.y),
                scale,
                rotation: Vec2::new(angle.sin(), angle.cos()),
                uuid: id,
                enabled: view.carve_image.map_or(1, |image| {
                    let uv = config.image_origin + pos * config.image_scale;
                    u32::from(sample_mask(image, uv) > 0.5)
                }),
            }
        })
        .collect()
}

// Texture sampling reference for the clamp-to-edge masks used by GPU fixtures.
pub fn shader_mask_sample(view: LoadedFieldDescView<'_>, id: u32) -> f32 {
    let config = GenerationUniform::new(&view).unwrap();
    let (row, col) = if matches!(view.field.spacing, FieldSpacing::Hex(_)) {
        let index = id * 2;
        let row = index / config.width;
        (
            row,
            index % config.width + (row % 2) * ((config.width + 1) % 2),
        )
    } else {
        (id / config.width, id % config.width)
    };
    sample_mask(
        view.carve_image.unwrap(),
        config.image_origin + Vec2::new(col as f32, row as f32) * config.step * config.image_scale,
    )
}

fn sample_mask(image: &Image, uv: Vec2) -> f32 {
    use bevy::image::{ImageFilterMode, ImageSampler};
    let size = image.size();
    let pixel = |x: i32, y: i32| {
        image
            .get_color_at(
                x.clamp(0, size.x as i32 - 1) as u32,
                y.clamp(0, size.y as i32 - 1) as u32,
            )
            .unwrap()
            .to_linear()
            .red
    };
    let linear = match &image.sampler {
        ImageSampler::Default => true,
        ImageSampler::Descriptor(desc) => desc.mag_filter == ImageFilterMode::Linear,
    };
    if !linear {
        let texel = (uv * size.as_vec2()).floor().as_ivec2();
        return pixel(texel.x, texel.y);
    }
    let texel = uv * size.as_vec2() - Vec2::splat(0.5);
    let base = texel.floor().as_ivec2();
    let fraction = texel - texel.floor();
    let lower = pixel(base.x, base.y) * (1. - fraction.x) + pixel(base.x + 1, base.y) * fraction.x;
    let upper =
        pixel(base.x, base.y + 1) * (1. - fraction.x) + pixel(base.x + 1, base.y + 1) * fraction.x;
    lower * (1. - fraction.y) + upper * fraction.y
}
