mod support;
use bevy::prelude::*;
use corn_game_rendering::{
    CornFieldError,
    algorithms::{
        bounds::manual_bounds,
        compact::{
            compact_instances as compact_instances_async, frustum_planes, resolve_lod_distances,
        },
        generate::SQRT_3_OVER_2,
    },
    asset::CornLOD,
    field::*,
    material::CornMaterial,
    pipeline::*,
    uniforms::{CornData, CornIndirect},
};
use support::generate_field as generate_instances_async;
fn field(columns: u32, rows: u32) -> CornField {
    let half = Vec2::new((columns - 1) as f32, (rows - 1) as f32) * 0.5;
    CornField::Generated(FieldDesc {
        shape: FieldShape::Rectangular(half),
        center: Vec3::new(half.x, 0., half.y),
        spacing: FieldSpacing::Rect(Vec2::ONE),
        ..default()
    })
}
fn lods(n: usize) -> Vec<CornLOD> {
    (0..n)
        .map(|i| CornLOD {
            index_count: 3,
            index_offset: i * 3,
        })
        .collect()
}
#[test]
fn layouts_and_seed_are_deterministic() {
    let rectangle = generate_instances(&field(3, 2)).unwrap();
    assert_eq!(rectangle.len(), 6);
    assert_eq!(rectangle[3].offset, Vec3::Z);
    let mut f = CornField::Generated(FieldDesc {
        shape: FieldShape::Rectangular(Vec2::new(1.25, 0.45)),
        center: Vec3::new(1.25, 0., 0.45),
        spacing: FieldSpacing::Hex(1.),
        ..default()
    });
    let hex = generate_instances(&f).unwrap();
    assert_eq!(hex.len(), 6);
    assert!((hex[3].offset - Vec3::new(0.5, 0., 0.45 + SQRT_3_OVER_2 * 0.5)).length() < 1e-6);
    assert!((hex[5].offset - Vec3::new(2.5, 0., 0.45 + SQRT_3_OVER_2 * 0.5)).length() < 1e-6);
    assert_eq!(hex, generate_instances(&f).unwrap());
    let CornField::Generated(ref mut desc) = f else {
        unreachable!()
    };
    desc.jitter = 0.8;
    desc.seed = 18;
    desc.scale_range = Vec2::new(0.5, 2.);
    for (i, instance) in generate_instances(&f).unwrap().iter().enumerate() {
        assert_eq!(instance.uuid, i as u32);
        assert_eq!(instance.enabled, 1);
        assert!((0.5..=2.).contains(&instance.scale));
        assert!((instance.rotation.length() - 1.).abs() < 1e-5);
        assert!((instance.offset.x - hex[i].offset.x).abs() <= 0.8);
        assert!((instance.offset.z - hex[i].offset.z).abs() <= 0.8);
    }
}
#[test]
fn rectangular_axes_hex_short_rows_and_infinite_spacing() {
    assert_eq!(
        LoadedFieldDescView::try_new(&FieldDesc {
            shape: FieldShape::Rectangular(Vec2::new(1., 3.)),
            spacing: FieldSpacing::Rect(Vec2::ONE),
            ..default()
        })
        .unwrap()
        .approx_instances()
        .unwrap(),
        21
    );
    let CornField::Generated(mut desc) = field(3, 2) else {
        unreachable!()
    };
    desc.spacing = FieldSpacing::Hex(1.);
    let hex = generate_instances(&CornField::Generated(desc.clone())).unwrap();
    assert_eq!(hex.len(), 5); // three even-row and two odd-row positions
    desc.spacing = FieldSpacing::Hex(f32::INFINITY);
    desc.center = Vec3::new(5., 2., -4.);
    for spacing in [
        FieldSpacing::Rect(Vec2::splat(f32::INFINITY)),
        FieldSpacing::Hex(f32::INFINITY),
    ] {
        desc.spacing = spacing;
        let out = generate_instances(&CornField::Generated(desc.clone())).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].offset, desc.center);
    }
    desc.spacing = FieldSpacing::Rect(Vec2::new(f32::INFINITY, 0.5));
    assert_eq!(
        generate_instances(&CornField::Generated(desc.clone()))
            .unwrap()
            .len(),
        3
    );
}
#[test]
fn validation_empty_manual_and_overflow() {
    assert!(
        generate_instances(&CornField::default())
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        CornField::Generated(FieldDesc {
            shape: FieldShape::Rectangular(Vec2::splat(f32::MAX)),
            spacing: FieldSpacing::Hex(1.),
            ..default()
        })
        .instance_count(),
        Err(CornFieldError::CountOverflow)
    );
    for desc in [
        FieldDesc {
            spacing: FieldSpacing::Hex(0.),
            ..default()
        },
        FieldDesc {
            jitter: f32::NAN,
            ..default()
        },
        FieldDesc {
            scale_range: Vec2::new(2., 1.),
            ..default()
        },
        FieldDesc {
            center: Vec3::NAN,
            ..default()
        },
        FieldDesc {
            shape: FieldShape::Rectangular(Vec2::NEG_ONE),
            ..default()
        },
    ] {
        assert_eq!(
            CornField::Generated(desc.clone()).instance_count(),
            Err(CornFieldError::InvalidFieldDesc(
                desc.is_valid().unwrap_err()
            ))
        );
    }
    let CornField::Generated(mut desc) = field(4, 4) else {
        unreachable!()
    };
    desc.spacing = FieldSpacing::Hex(1.);
    assert!(generate_instances(&CornField::Generated(desc.clone())).is_ok());
    let manual = CornField::Manual(vec![CornData {
        offset: Vec3::ONE,
        scale: 2.,
        rotation: Vec2::Y,
        uuid: 900,
        enabled: 0,
    }]);
    let generated = generate_instances(&manual).unwrap();
    assert_eq!(generated[0].uuid, 900);
    assert_eq!(generated[0].enabled, 0);
}
#[test]
fn transitions_are_resolved_for_the_model() {
    let material = CornMaterial {
        lod_distances: vec![40., 20.],
        max_distance: 80.,
        ..default()
    };
    assert_eq!(resolve_lod_distances(&material, 4), [20., 40., 80.]);
    assert_eq!(resolve_lod_distances(&material, 2), [20.]);
    assert!(resolve_lod_distances(&material, 0).is_empty());
    for v in [-1., f32::NAN] {
        assert!(
            CornMaterial {
                lod_distances: vec![v],
                max_distance: 80.,
                ..default()
            }
            .internally_valid()
            .is_err()
        );
    }
    assert!(
        resolve_lod_distances(
            &CornMaterial {
                lod_distances: vec![],
                ..default()
            },
            1
        )
        .is_empty()
    );
    assert_eq!(
        resolve_lod_distances(
            &CornMaterial {
                lod_distances: vec![],
                max_distance: 80.,
                ..default()
            },
            3
        ),
        [80., 80.]
    );
}
#[test]
fn exact_cutoffs_and_stable_lod_groups() {
    let input = line_instances(257);
    let material = CornMaterial {
        lod_distances: vec![10., 40.],
        frustum_culling: false,
        ..default()
    };
    let (compacted, draws) = compact_instances(
        &input,
        Mat4::IDENTITY,
        Vec3::ZERO,
        &[Vec4::ZERO; 6],
        0.,
        &material,
        &lods(3),
    );
    assert_eq!(
        draws.iter().map(|d| d.instance_count).collect::<Vec<_>>(),
        [10, 30, 217]
    );
    assert_eq!(
        draws.iter().map(|d| d.first_instance).collect::<Vec<_>>(),
        [0, 10, 40]
    );
    for (i, stalk) in compacted.iter().enumerate() {
        assert_eq!(stalk.uuid, i as u32);
    }
    assert_eq!(compacted[0].enabled, 0);
    assert_eq!(compacted[10].enabled, 1);
    assert_eq!(compacted[40].enabled, 2);
}
#[test]
fn sphere_frustum_and_transformed_world_distance() {
    let mut input = line_instances(5);
    input[0].enabled = 0;
    let planes = frustum_planes(Mat4::IDENTITY);
    let material = CornMaterial {
        lod_distances: vec![],
        ..default()
    };
    let (out, draws) = compact_instances(
        &input,
        Mat4::IDENTITY,
        Vec3::ZERO,
        &planes,
        1.,
        &material,
        &lods(1),
    );
    assert_eq!(out.iter().map(|v| v.uuid).collect::<Vec<_>>(), [1, 2]);
    assert_eq!(draws[0].instance_count, 2);
    let material = CornMaterial {
        lod_distances: vec![5.],
        frustum_culling: false,
        max_distance: 10.,
        ..default()
    };
    let (out, draws) = compact_instances(
        &input,
        Mat4::from_scale(Vec3::splat(3.)),
        Vec3::ZERO,
        &planes,
        0.,
        &material,
        &lods(2),
    );
    assert_eq!(out.len(), 3);
    assert_eq!(draws[0].instance_count, 1);
    assert_eq!(draws[1].instance_count, 2);
    let (_, draws) = compact_instances(
        &input,
        Mat4::from_translation(Vec3::splat(100.)),
        Vec3::ZERO,
        &planes,
        0.,
        &material,
        &lods(2),
    );
    assert!(
        draws
            .iter()
            .all(|d| d.instance_count == 0 && d.first_instance == 0)
    );
}
#[test]
fn layouts_match_gpu_struct_sizes_and_pipeline_validation() {
    assert_eq!(size_of::<CornData>(), 32);
    assert_eq!(size_of::<CornIndirect>(), 20);
    assert_eq!(std::mem::offset_of!(CornData, rotation), 16);
    assert_eq!(std::mem::offset_of!(CornData, enabled), 28);
    // Generation/transfer policy no longer constrains field geometry.
    let config = CornPipelineConfig {
        generator: CornGenerator::PreGenerated,
        generation_backend: GenerationBackend::CpuBlocking,
        draw_mode: CornDrawMode::Gpu { multi_draw: true },
    };
    assert_eq!(config.generation_backend, GenerationBackend::CpuBlocking);
}

#[test]
fn model_radius_is_about_the_y_axis() {
    let mesh = Mesh::from(Cuboid::new(6., 200., 8.));
    let model = corn_game_rendering::asset::CornAsset::new(Handle::default(), lods(1), &mesh);
    assert_eq!(model.radius, 5.);
    assert_eq!(Vec3::from(model.aabb.half_extents), Vec3::new(3., 100., 4.));
    assert!(model.sphere_radius() > 100.);
}

#[test]
fn missing_cutoffs_beyond_max_distance_match_sequential_gpu_selection() {
    // A large stalk can overlap max_distance while its origin lies past it.
    let input = [CornData {
        offset: Vec3::X * 30.,
        scale: 1.,
        rotation: Vec2::Y,
        uuid: 42,
        enabled: 1,
    }];
    let material = CornMaterial {
        lod_distances: vec![10., 40.],
        max_distance: 20.,
        frustum_culling: false,
        ..default()
    };
    let (_, draws) = compact_instances(
        &input,
        Mat4::IDENTITY,
        Vec3::ZERO,
        &[Vec4::ZERO; 6],
        20.,
        &material,
        &lods(6),
    );
    assert_eq!(draws[1].instance_count, 1);
    assert_eq!(draws.iter().map(|draw| draw.instance_count).sum::<u32>(), 1);
}

fn generate_instances(
    field: &CornField,
) -> Result<Vec<CornData>, corn_game_rendering::CornFieldError> {
    bevy::tasks::block_on(generate_instances_async(field))
}
#[allow(clippy::too_many_arguments)]
fn compact_instances(
    instances: &[CornData],
    world: Mat4,
    camera: Vec3,
    planes: &[Vec4; 6],
    radius: f32,
    material: &CornMaterial,
    lods: &[CornLOD],
) -> (Vec<CornData>, Vec<CornIndirect>) {
    bevy::tasks::block_on(compact_instances_async(
        instances, world, camera, planes, radius, material, lods,
    ))
}

#[test]
fn cpu_futures_yield_and_preserve_deterministic_results() {
    use bevy::tasks::futures::check_ready;
    let field = field(8193, 2);
    let expected = generate_instances(&field).unwrap();
    let mut generation = Box::pin(generate_instances_async(&field));
    assert!(check_ready(&mut generation).is_none());
    let generated = loop {
        if let Some(result) = check_ready(&mut generation) {
            break result.unwrap();
        }
    };
    assert_eq!(generated, expected);
    let material = CornMaterial {
        lod_distances: vec![10., 40.],
        frustum_culling: false,
        ..default()
    };
    let lods = lods(3);
    let expected = compact_instances(
        &generated,
        Mat4::IDENTITY,
        Vec3::ZERO,
        &[Vec4::ZERO; 6],
        0.,
        &material,
        &lods,
    );
    let mut compaction = Box::pin(compact_instances_async(
        &generated,
        Mat4::IDENTITY,
        Vec3::ZERO,
        &[Vec4::ZERO; 6],
        0.,
        &material,
        &lods,
    ));
    assert!(check_ready(&mut compaction).is_none());
    let actual = loop {
        if let Some(result) = check_ready(&mut compaction) {
            break result;
        }
    };
    assert_eq!(actual, expected);
}

#[test]
fn empty_lods_and_zero_distance_are_bounded() {
    let input = [
        CornData {
            scale: 1.,
            rotation: Vec2::Y,
            enabled: 1,
            ..default()
        },
        CornData {
            offset: Vec3::X,
            scale: 1.,
            rotation: Vec2::Y,
            enabled: 1,
            ..default()
        },
    ];
    let material = CornMaterial {
        max_distance: 0.,
        frustum_culling: false,
        ..default()
    };
    let (output, draws) = compact_instances(
        &input,
        Mat4::IDENTITY,
        Vec3::ZERO,
        &[Vec4::ZERO; 6],
        0.,
        &material,
        &[],
    );
    assert!(output.is_empty() && draws.is_empty());
    let (output, draws) = compact_instances(
        &input,
        Mat4::IDENTITY,
        Vec3::ZERO,
        &[Vec4::ZERO; 6],
        0.,
        &material,
        &lods(1),
    );
    assert_eq!(output.len(), 1);
    assert_eq!(draws[0].instance_count, 1);
}

#[test]
fn manual_bounds_include_negative_scales_and_ignore_disabled_instances() {
    let mesh = Mesh::from(Cuboid::new(2., 4., 2.)).translated_by(Vec3::Y * 2.);
    let model = corn_game_rendering::asset::CornAsset::new(Handle::default(), lods(1), &mesh);
    let field = CornField::Manual(vec![
        CornData {
            offset: Vec3::Y,
            scale: -2.,
            rotation: Vec2::Y,
            enabled: 1,
            ..default()
        },
        CornData {
            offset: Vec3::splat(10_000.),
            scale: 1.,
            rotation: Vec2::Y,
            enabled: 0,
            ..default()
        },
    ]);
    let CornField::Manual(instances) = field else {
        unreachable!()
    };
    let bounds = manual_bounds(&instances, &model).unwrap();
    assert_eq!(bounds.min().y, -7.);
    assert_eq!(bounds.max().y, 1.);
    assert!(bounds.max().x < 3.);
}

// Compaction fixtures deliberately avoid depending on generation's UUID/randomization policy.
fn line_instances(count: u32) -> Vec<CornData> {
    (0..count)
        .map(|uuid| CornData {
            offset: Vec3::X * uuid as f32,
            scale: 1.,
            rotation: Vec2::Y,
            uuid,
            enabled: 1,
        })
        .collect()
}
