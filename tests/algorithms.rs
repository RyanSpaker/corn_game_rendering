mod support;
use bevy::{
    asset::RenderAssetUsages,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
    tasks::{block_on, futures::check_ready},
};
use corn_game_rendering::{
    CornFieldError,
    algorithms::{
        MAX_CORN_INSTANCES,
        bounds::generated_bounds,
        compact::compact_by,
        generate::{FieldBase, PathCarver, SQRT_3_OVER_2, ShapeCarver, generate_instances},
    },
    asset::{CornAsset, CornLOD},
    field::{FieldDesc, FieldShape, FieldSpacing, LoadedFieldDescView},
    uniforms::{CornData, GenerationUniform},
};
fn desc(spacing: FieldSpacing) -> FieldDesc {
    FieldDesc {
        shape: FieldShape::Rectangular(Vec2::splat(3.)),
        spacing,
        ..default()
    }
}

#[test]
fn grid_iterators_match_counts_and_center_the_fitted_grid() {
    for half_extents in [
        Vec2::ZERO,
        Vec2::new(0., 2.),
        Vec2::new(0.1, 2.),
        Vec2::new(1.25, 0.45),
        Vec2::new(1.1, 2.3),
    ] {
        for spacing in [
            FieldSpacing::Hex(1.),
            FieldSpacing::Hex(f32::INFINITY),
            FieldSpacing::Rect(Vec2::new(0.5, 1.)),
            FieldSpacing::Rect(Vec2::new(f32::INFINITY, 1.)),
            FieldSpacing::Rect(Vec2::INFINITY),
        ] {
            let desc = FieldDesc {
                shape: FieldShape::Rectangular(half_extents),
                spacing,
                ..default()
            };
            let view = LoadedFieldDescView::try_new(&desc).unwrap();
            let base = FieldBase::from_field(&view);
            let count = base.instance_count() as usize;
            let bounds = base.half_extents();
            // Bound collection so a broken Singleton iterator fails instead of hanging.
            let points: Vec<_> = base.into_iter().take(count + 1).collect();
            assert_eq!(points.len(), count);
            for (i, point) in points.iter().enumerate() {
                assert!(point.is_finite());
                assert!(point.abs().cmple(bounds + 1e-6).all());
                assert!(!points[..i].contains(point));
            }
            assert_eq!(view.approx_instances().unwrap() as usize, count);
        }
    }
    let points: Vec<_> = FieldBase::new_rect(&Vec2::new(1.2, 1.4), Vec2::ONE)
        .into_iter()
        .collect();
    assert_eq!(points.len(), 9);
    assert_eq!(points[0], Vec2::splat(-1.));
    assert_eq!(points[8], Vec2::ONE);
    assert!(matches!(
        FieldBase::new_rect(&Vec2::ONE, Vec2::ONE),
        FieldBase::Rect { .. }
    ));
}

#[test]
fn hexagon_ring_count_includes_the_center_ring() {
    let mut previous = vec![];
    for rings in 0..8 {
        let base = FieldBase::Hexagon { spacing: 2., rings };
        let expected = if rings == 0 {
            0
        } else {
            1 + 3 * rings * (rings - 1)
        } as usize;
        assert_eq!(base.instance_count() as usize, expected);
        let bounds = base.half_extents();
        let points: Vec<_> = base.into_iter().take(expected + 1).collect();
        assert_eq!(points.len(), expected);
        assert_eq!(points[..previous.len()], previous);
        for (i, point) in points.iter().enumerate() {
            assert!(point.abs().cmple(bounds + 1e-5).all());
            assert!(!points[..i].contains(point));
        }
        previous = points;
    }
}

#[test]
fn random_bases_are_seeded_bounded_and_have_the_requested_count() {
    for circle in [false, true] {
        let make = |seed| {
            if circle {
                FieldBase::RandomCircle {
                    seed,
                    radius: 3.,
                    instances: 100,
                }
            } else {
                FieldBase::RandomSquare {
                    seed,
                    half_extents: Vec2::new(2., 3.),
                    instances: 100,
                }
            }
        };
        let points: Vec<_> = make(42).into_iter().collect();
        assert_eq!(points.len(), make(42).instance_count() as usize);
        assert_eq!(points, make(42).into_iter().collect::<Vec<_>>());
        assert_ne!(points, make(43).into_iter().collect::<Vec<_>>());
        for point in points {
            assert!(point.abs().cmple(make(42).half_extents()).all());
            if circle {
                assert!(point.length() <= 3.);
            }
        }
    }
}

#[test]
fn shape_and_image_carver_use_the_new_predicates() {
    assert!(ShapeCarver::None.contains(&Vec2::splat(100.)));
    assert!(ShapeCarver::Circle(2.).contains(&Vec2::new(0., 2.)));
    assert!(!ShapeCarver::Circle(2.).contains(&Vec2::new(2., 2.)));
    let desc = desc(FieldSpacing::Rect(Vec2::ONE));
    let mut view = LoadedFieldDescView::try_new(&desc).unwrap();
    assert!(!PathCarver::None.should_carve(&view, &Vec2::ZERO));
    let image = Image::new(
        Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        vec![
            0, 0, 0, 255, 255, 255, 255, 255, 0, 0, 0, 255, 255, 255, 255, 255,
        ],
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::MAIN_WORLD,
    );
    view.carve_image = Some(&image);
    for carve_outside in [false, true] {
        let mask = PathCarver::Image {
            origin: Vec2::new(3., 5.),
            pixels_per_unit: Vec2::new(2., 1.),
            carve_on: Color::WHITE,
            keep_on: Color::BLACK,
            carve_outside,
        };
        assert!(!mask.should_carve(&view, &Vec2::new(3.125, 5.5)));
        assert!(mask.should_carve(&view, &Vec2::new(3.375, 5.5)));
        assert_eq!(mask.should_carve(&view, &Vec2::splat(100.)), carve_outside);
    }
}

#[test]
fn generation_yields_and_bounds_cover_signed_scales_and_jitter() {
    let model = CornAsset::new(
        Handle::default(),
        vec![],
        &Mesh::from(Cuboid::new(2., 4., 2.)),
    );
    for spacing in [
        FieldSpacing::Hex(0.1),
        FieldSpacing::Rect(Vec2::splat(0.1)),
        FieldSpacing::Hex(f32::INFINITY),
    ] {
        for jitter in [-1., 0., 1.] {
            let desc = FieldDesc {
                center: Vec3::new(7., 2., -6.),
                jitter,
                scale_range: Vec2::new(-2., 1.),
                ..desc(spacing)
            };
            let view = LoadedFieldDescView::try_new(&desc).unwrap();
            let bounds = generated_bounds(&view, &model).unwrap();
            let mut job = Box::pin(generate_instances(view));
            if view.approx_instances().unwrap() > 2048 {
                assert!(check_ready(&mut job).is_none());
            }
            let output = block_on(job);
            assert_eq!(output.len(), view.approx_instances().unwrap() as usize);
            for instance in output {
                let extent = Vec3::new(model.radius, 2., model.radius) * instance.scale.abs();
                // Bounds and vertex extents use different floating-point operation orders.
                assert!(
                    (instance.offset - extent + Vec3::splat(1e-5))
                        .cmpge(bounds.min().into())
                        .all(),
                    "spacing {spacing:?}, jitter {jitter}: {instance:?}, bounds {bounds:?}"
                );
                assert!(
                    (instance.offset + extent - Vec3::splat(1e-5))
                        .cmple(bounds.max().into())
                        .all(),
                    "spacing {spacing:?}, jitter {jitter}: {instance:?}, bounds {bounds:?}"
                );
            }
        }
    }
    let input = vec![CornData::default(); 8193];
    let lods = [CornLOD {
        index_count: 3,
        index_offset: 0,
    }];
    let mut job = Box::pin(compact_by(&input, &lods, |_| None));
    assert!(check_ready(&mut job).is_none());
    let (output, draws) = block_on(job);
    assert!(output.is_empty());
    assert_eq!(draws[0].instance_count, 0);
}

#[test]
fn loaded_count_enforces_the_instance_limit_before_generation() {
    let desc = FieldDesc {
        shape: FieldShape::Rectangular(Vec2::splat(2047.5)),
        ..desc(FieldSpacing::Rect(Vec2::ONE))
    };
    assert_eq!(
        LoadedFieldDescView::try_new(&desc)
            .unwrap()
            .approx_instances(),
        Ok(MAX_CORN_INSTANCES)
    );
    for half_extents in [Vec2::splat(2048.), Vec2::splat(f32::MAX)] {
        let desc = FieldDesc {
            shape: FieldShape::Rectangular(half_extents),
            ..desc.clone()
        };
        let view = LoadedFieldDescView::try_new(&desc).unwrap();
        assert_eq!(view.approx_instances(), Err(CornFieldError::CountOverflow));
    }
}

#[test]
fn generation_uniform_encodes_the_new_base_for_the_existing_shader() {
    for (spacing, half, expected_dimensions, expected_spacing, origin) in [
        (
            FieldSpacing::Rect(Vec2::new(0.5, 1.)),
            Vec2::new(1.2, 2.3),
            UVec3::new(5, 5, 25),
            Vec2::new(0.5, 1.),
            Vec2::new(-1., -2.),
        ),
        (
            FieldSpacing::Hex(1.),
            Vec2::new(1.1, 1.),
            UVec3::new(3, 2, 8),
            Vec2::ONE,
            Vec2::new(-1., -SQRT_3_OVER_2),
        ),
        (
            FieldSpacing::Hex(1.),
            Vec2::new(1.25, 0.45),
            UVec3::new(3, 3, 6),
            Vec2::ONE,
            Vec2::new(-1.25, -SQRT_3_OVER_2 * 0.5),
        ),
        (
            FieldSpacing::Hex(1.),
            Vec2::new(0.1, 2.),
            UVec3::new(1, 0, 3),
            Vec2::ONE,
            Vec2::new(0., -SQRT_3_OVER_2 * 2.),
        ),
        (
            FieldSpacing::Rect(Vec2::INFINITY),
            Vec2::ONE,
            UVec3::ONE,
            Vec2::ZERO,
            Vec2::ZERO,
        ),
        (
            FieldSpacing::Rect(Vec2::new(f32::INFINITY, 1.)),
            Vec2::ONE,
            UVec3::new(1, 1, 3),
            Vec2::Y,
            Vec2::new(0., -1.),
        ),
        (
            FieldSpacing::Rect(Vec2::ONE),
            Vec2::ZERO,
            UVec3::ZERO,
            Vec2::ZERO,
            Vec2::ZERO,
        ),
    ] {
        let desc = FieldDesc {
            shape: FieldShape::Rectangular(half),
            spacing,
            center: Vec3::new(7., 2., -6.),
            seed: 42,
            scale_range: Vec2::new(-2., 3.),
            ..default()
        };
        let uniform =
            GenerationUniform::new(&LoadedFieldDescView::try_new(&desc).unwrap()).unwrap();
        assert_eq!(uniform.dimensions, expected_dimensions.extend(42));
        assert_eq!(uniform.spacing_jitter.xy(), expected_spacing);
        assert_eq!(uniform.scale_range.xy(), desc.scale_range);
        assert_eq!(
            uniform.origin.truncate(),
            desc.center + Vec3::new(origin.x, 0., origin.y)
        );
        let sites: Vec<_> = FieldBase::from_field(&LoadedFieldDescView::try_new(&desc).unwrap())
            .into_iter()
            .collect();
        let gpu = support::shader_instances(&desc);
        assert_eq!(sites.len(), gpu.len());
        for (site, instance) in sites.iter().zip(gpu) {
            assert!(
                (instance.offset - desc.center - Vec3::new(site.x, 0., site.y)).length() < 1e-5
            );
        }
        let jittered_desc = FieldDesc {
            jitter: -0.75,
            ..desc
        };
        let jittered =
            GenerationUniform::new(&LoadedFieldDescView::try_new(&jittered_desc).unwrap()).unwrap();
        assert_eq!(jittered.spacing_jitter.z, -0.75);
    }
}

#[test]
fn custom_compaction_is_stable_and_ignores_invalid_lod_votes() {
    let input: Vec<_> = (0..10)
        .map(|uuid| CornData {
            uuid,
            enabled: 1,
            ..default()
        })
        .collect();
    let lods = [
        CornLOD {
            index_count: 3,
            index_offset: 0,
        },
        CornLOD {
            index_count: 6,
            index_offset: 3,
        },
    ];
    let (output, draws) = block_on(compact_by(&input, &lods, |i| Some((i.uuid % 3) as usize)));
    assert_eq!(
        output.iter().map(|i| i.uuid).collect::<Vec<_>>(),
        [0, 3, 6, 9, 1, 4, 7]
    );
    assert_eq!(draws[0].instance_count, 4);
    assert_eq!(draws[1].first_instance, 4);
    assert_eq!(draws[1].instance_count, 3);
}

#[test]
fn loaded_snapshots_outlive_asset_borrows() {
    let desc = desc(FieldSpacing::Rect(Vec2::ONE));
    let owned = {
        let images = Assets::<Image>::default();
        desc.clone_loaded(&images).unwrap()
    };
    let cloned = owned.clone();
    assert_eq!(owned.field, cloned.field);
    let expected =
        block_on(corn_game_rendering::algorithms::generate::generate_instances(owned.as_view()));
    drop(owned);
    assert_eq!(
        expected,
        block_on(corn_game_rendering::algorithms::generate::generate_instances(cloned.as_view()))
    );
}

#[test]
fn deferred_uploads_share_instance_storage_and_report_bytes() {
    use corn_game_rendering::resource_allocator::{BufferData, SharedBufferData};
    use std::sync::Arc;
    let instances = Arc::new(vec![CornData::default(); 3]);
    let upload = SharedBufferData(Arc::clone(&instances));
    let cloned = upload.clone_box();
    assert_eq!(instances.len(), 3);
    assert_eq!(upload.len(), 3 * size_of::<CornData>());
    assert_eq!(cloned.as_bytes().as_ptr(), instances.as_ptr().cast::<u8>());
}
