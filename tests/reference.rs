use bevy::prelude::*;
use corn_game_rendering::{CornFieldError, algorithms::{compact_instances, frustum_planes, generate_instances}, asset::CornLOD, data::{CornData, CornIndirect}, field::*, material::CornMaterial, pipeline::CornLayout};
fn field(columns: u32, rows: u32) -> CornField {
    CornField {
        columns,
        rows,
        jitter: 0.,
        scale_range: Vec2::ONE,
        ..default()
    }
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
    let f = field(3, 2);
    let rectangle = generate_instances(&f, CornLayout::Rectangular).unwrap();
    let hex = generate_instances(&f, CornLayout::Hexagonal).unwrap();
    assert_eq!(rectangle.len(), 6);
    assert_eq!(rectangle[3].offset, Vec3::Z);
    assert_eq!(hex[3].offset, Vec3::new(0.5, 0., 0.8660254));
    assert_eq!(hex[5].offset, Vec3::new(2.5, 0., 0.8660254));
    assert_eq!(hex, generate_instances(&f, CornLayout::Hexagonal).unwrap());
    let mut varied = f.clone();
    varied.jitter = 0.8;
    varied.seed = 18;
    varied.scale_range = Vec2::new(0.5, 2.);
    for (i, instance) in generate_instances(&varied, CornLayout::Hexagonal)
        .unwrap()
        .iter()
        .enumerate()
    {
        assert_eq!(instance.uuid, i as u32);
        assert_eq!(instance.enabled, 1);
        assert!((0.5..=2.).contains(&instance.scale));
        assert!((instance.rotation.length() - 1.).abs() < 1e-5);
        assert!((instance.offset.x - hex[i].offset.x).abs() <= 0.4);
        assert!((instance.offset.z - hex[i].offset.z).abs() <= 0.4);
    }
}
#[test]
fn validation_and_empty_grids() {
    assert!(
        generate_instances(&field(0, 8), CornLayout::Rectangular)
            .unwrap()
            .is_empty()
    );
    assert!(
        generate_instances(&field(8, 0), CornLayout::Hexagonal)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        field(u32::MAX, 2).instance_count(),
        Err(CornFieldError::CountOverflow)
    );
    for invalid in [
        CornField {
            spacing: Vec2::ZERO,
            ..default()
        },
        CornField {
            jitter: f32::NAN,
            ..default()
        },
        CornField {
            scale_range: Vec2::new(2., 1.),
            ..default()
        },
    ] {
        assert_eq!(
            invalid.instance_count(),
            Err(CornFieldError::InvalidFieldDesc)
        );
    }
}
#[test]
fn transitions_are_resolved_for_the_model() {
    let material = CornMaterial {
        lod_distances: vec![40., f32::NAN, -1., 20., 20., f32::INFINITY],
        ..default()
    };
    assert!(material.resolved_distances(0).is_empty());
    assert!(material.resolved_distances(1).is_empty());
    assert_eq!(material.resolved_distances(2), [20.]);
    assert_eq!(material.resolved_distances(5), [20., 40., 80., 160.]);
    assert_eq!(
        CornMaterial {
            lod_distances: vec![],
            ..default()
        }
        .resolved_distances(3),
        [20., 40.]
    );
}
#[test]
fn exact_cutoffs_and_stable_lod_groups() {
    let input = generate_instances(&field(129, 1), CornLayout::Rectangular).unwrap();
    let material = CornMaterial {
        lod_distances: vec![10., 40., 1000.0],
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
        [10, 30, 89]
    );
    assert_eq!(
        draws.iter().map(|d| d.first_instance).collect::<Vec<_>>(),
        [0, 10, 40]
    );
    for (i, stalk) in compacted.iter().enumerate() {
        assert_eq!(stalk.uuid, i as u32);
    }
    assert_eq!(compacted[10].enabled, 1);
    assert_eq!(compacted[40].enabled, 2);
}
#[test]
fn sphere_frustum_and_transformed_world_distance() {
    let mut input = generate_instances(&field(5, 1), CornLayout::Rectangular).unwrap();
    input[0].enabled = 0;
    let planes = frustum_planes(Mat4::IDENTITY);
    let material = CornMaterial {
        max_distance: 0.,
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
fn layouts_match_gpu_struct_sizes() {
    assert_eq!(size_of::<CornData>(), 32);
    assert_eq!(size_of::<CornIndirect>(), 20);
    assert_eq!(std::mem::offset_of!(CornData, rotation), 16);
    assert_eq!(std::mem::offset_of!(CornData, enabled), 28);
}
