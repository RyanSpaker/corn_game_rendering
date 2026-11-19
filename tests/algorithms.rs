use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
    tasks::{block_on, futures::check_ready},
};
use corn_game_rendering::{
    CornFieldError,
    algorithms::{
        bounds::generated_bounds,
        compact::compact_by,
    },
    asset::{CornAsset, CornLOD},
    field::{FieldDesc, FieldSpacing, LoadedFieldDescView},
    uniforms::CornData,
};

fn desc(spacing: FieldSpacing) -> FieldDesc {
    FieldDesc {
        half_extents: Vec2::splat(3.),
        spacing,
        ..default()
    }
}

#[test]
fn rectangle_and_circle_accept_both_layouts_and_bounds_include_jitter() {
    let mesh = Mesh::from(Cuboid::new(2., 4., 2.));
    let model = CornAsset::new(Handle::default(), vec![], &mesh);
    for spacing in [
        FieldSpacing::Rect(Vec2::new(0.5, 1.)),
        FieldSpacing::Hex(0.5),
    ] {
        for shape in [
            FieldShape::Rect {
                half_extents: Vec2::new(3., 2.),
            },
            FieldShape::Circle { radius: 3. },
        ] {
            let mut desc = desc(spacing);
            desc.center = Vec3::new(7., 2., -6.);
            let view = LoadedFieldDescView::new(&desc);
            let shape = shape.resolve(spacing, None).unwrap();
            let plain = block_on(generate_with(&view, shape, no_carve)).unwrap();
            assert!(!plain.is_empty());
            assert!(plain.len() <= candidate_count(&view, shape).unwrap() as usize);
            for instance in &plain {
                let p = instance.offset - desc.center;
                assert!(shape.contains(Vec2::new(p.x, p.z)));
            }
            desc.jitter = 1.;
            desc.scale_range = Vec2::new(0.5, 2.);
            let view = LoadedFieldDescView::new(&desc);
            let bounds = generated_bounds(&view, shape, &model).unwrap();
            for instance in block_on(generate_with(&view, shape, no_carve)).unwrap() {
                let extent = Vec3::new(model.radius, 2., model.radius) * instance.scale;
                assert!((instance.offset - extent).cmpge(bounds.min().into()).all());
                assert!((instance.offset + extent).cmple(bounds.max().into()).all());
            }
        }
    }
}

#[test]
fn hex_rings_have_unique_sites_and_complete_ring_prefixes() {
    let desc = desc(FieldSpacing::Hex(2.));
    let view = LoadedFieldDescView::new(&desc);
    let mut previous = vec![];
    for rings in 0..8 {
        let shape = FieldShape::Hexagon { rings }
            .resolve(desc.spacing, None)
            .unwrap();
        let instances = block_on(generate_with(&view, shape, no_carve)).unwrap();
        assert_eq!(instances.len(), (1 + 3 * rings * (rings + 1)) as usize);
        assert_eq!(instances[..previous.len()], previous);
        assert_eq!(instances[0].offset, desc.center);
        for (i, instance) in instances.iter().enumerate() {
            assert_eq!(instance.uuid, i as u32);
            assert!(
                instances[..i]
                    .iter()
                    .all(|other| other.offset != instance.offset)
            );
            let p = instance.offset.abs();
            assert!(p.x <= shape.bounds().half_extents.x + 1e-5);
            assert!(p.z <= shape.bounds().half_extents.y + 1e-5);
        }
        previous = instances;
    }
    assert!(
        FieldShape::Hexagon { rings: 1 }
            .resolve(FieldSpacing::Rect(Vec2::ONE), None)
            .is_err()
    );
    assert!(
        FieldShape::Hexagon { rings: 1 }
            .resolve(FieldSpacing::Hex(f32::INFINITY), None)
            .is_err()
    );
    let shape = FieldShape::Hexagon { rings: u32::MAX }
        .resolve(desc.spacing, None)
        .unwrap();
    assert_eq!(
        candidate_count(&view, shape),
        Err(CornFieldError::CountOverflow)
    );
}

#[test]
fn carving_keeps_candidate_identity_and_random_attributes() {
    let mut desc = desc(FieldSpacing::Hex(0.5));
    desc.jitter = 0.8;
    desc.seed = 42;
    let view = LoadedFieldDescView::new(&desc);
    let shape = FieldShape::Circle { radius: 3. }
        .resolve(desc.spacing, None)
        .unwrap();
    let plain = block_on(generate_with(&view, shape, no_carve)).unwrap();
    let carved = block_on(generate_with(&view, shape, |p| p.x > 0.)).unwrap();
    let expected: Vec<_> = plain.into_iter().filter(|i| i.offset.x <= 0.).collect();
    assert_eq!(carved, expected);
    assert!(
        carved
            .windows(2)
            .any(|pair| pair[1].uuid > pair[0].uuid + 1)
    );
}

#[test]
fn fully_rejected_generation_and_compaction_still_yield() {
    for spacing in [FieldSpacing::Rect(Vec2::splat(0.1)), FieldSpacing::Hex(0.1)] {
        let desc = desc(spacing);
        let view = LoadedFieldDescView::new(&desc);
        let shape = FieldShape::Rect {
            half_extents: desc.half_extents,
        }
        .resolve(spacing, None)
        .unwrap();
        let mut job = Box::pin(generate_with(&view, shape, |_| true));
        assert!(check_ready(&mut job).is_none());
        assert!(block_on(job).unwrap().is_empty());
    }
    let desc = desc(FieldSpacing::Hex(1.));
    let view = LoadedFieldDescView::new(&desc);
    let shape = FieldShape::Hexagon { rings: 30 }
        .resolve(desc.spacing, None)
        .unwrap();
    let mut job = Box::pin(generate_with(&view, shape, |_| true));
    assert!(check_ready(&mut job).is_none());
    assert!(block_on(job).unwrap().is_empty());
    let input = vec![CornData::default(); 8193];
    let lods = [CornLOD {
        index_count: 3,
        index_offset: 0,
    }];
    let mut job = Box::pin(compact_by(&input, &lods, |_| None));
    assert!(check_ready(&mut job).is_none());
    let (out, draws) = block_on(job);
    assert!(out.is_empty());
    assert_eq!(draws[0].instance_count, 0);
}

fn mask_image() -> Image {
    Image::new(
        Extent3d {
            width: 2,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        vec![0, 0, 0, 255, 255, 255, 255, 255],
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::MAIN_WORLD,
    )
}

#[test]
fn image_scaling_auto_bounds_and_stretching() {
    let image = mask_image();
    let carver = ImageCarver::scaled(&image, Vec2::new(2., 4.), Vec2::new(10., 20.)).unwrap();
    assert_eq!(
        carver.bounds(),
        FieldBounds {
            center: Vec2::new(10., 20.),
            half_extents: Vec2::splat(2.)
        }
    );
    assert!(!carver.carves(Vec2::new(9., 20.)));
    assert!(carver.carves(Vec2::new(11., 20.)));
    assert!(!carver.carves(Vec2::new(13., 20.)));
    let desc = desc(FieldSpacing::Rect(Vec2::ONE));
    let view = LoadedFieldDescView::new(&desc);
    let shape = FieldShape::Auto
        .resolve(desc.spacing, Some(carver.bounds()))
        .unwrap();
    let all = block_on(generate_with(&view, shape, no_carve)).unwrap();
    assert_eq!(all.len(), 25);
    assert_eq!(all[0].offset, Vec3::new(8., 0., 18.));
    let carved = block_on(generate_with(&view, shape, |p| carver.carves(p))).unwrap();
    assert_eq!(carved.len(), 10);
    let circle = FieldShape::Circle { radius: 5. }
        .resolve(desc.spacing, None)
        .unwrap();
    let stretched = ImageCarver::stretched(&image, circle.bounds()).unwrap();
    let out = block_on(generate_with(&view, circle, |p| stretched.carves(p))).unwrap();
    assert!(!out.is_empty());
    assert!(
        out.iter()
            .all(|i| i.offset.x < 0. && Vec2::new(i.offset.x, i.offset.z).length() <= 5.)
    );
    assert!(FieldShape::Auto.resolve(desc.spacing, None).is_err());
    assert!(ImageCarver::scaled(&image, Vec2::ZERO, Vec2::ZERO).is_err());
    let mut unavailable = image.clone();
    unavailable.data = None;
    assert!(ImageCarver::scaled(&unavailable, Vec2::ONE, Vec2::ZERO).is_err());
}

#[test]
fn mesh_projection_handles_indexing_winding_scale_and_offset() {
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::MAIN_WORLD,
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_POSITION,
        vec![[0., 7., 0.], [2., -4., 0.], [0., 8., 2.]],
    );
    for indices in [vec![0, 1, 2], vec![2, 1, 0]] {
        mesh.insert_indices(Indices::U32(indices));
        let carver = MeshCarver::new(&mesh, 2., Vec2::new(3., 5.)).unwrap();
        assert_eq!(
            carver.bounds(),
            FieldBounds {
                center: Vec2::new(5., 7.),
                half_extents: Vec2::splat(2.)
            }
        );
        assert!(carver.carves(Vec2::new(4., 6.)));
        assert!(carver.carves(Vec2::new(3., 5.)));
        assert!(!carver.carves(Vec2::new(6., 8.))); // in bounds, outside triangle
        let auto = FieldShape::Auto
            .resolve(FieldSpacing::Hex(1.), Some(carver.bounds()))
            .unwrap();
        assert_eq!(auto.bounds(), carver.bounds());
    }
    mesh.insert_indices(Indices::U32(vec![0, 1, 9]));
    assert!(MeshCarver::new(&mesh, 1., Vec2::ZERO).is_err());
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
fn loaded_snapshot_clones_share_data_and_outlive_asset_borrows() {
    let desc = desc(FieldSpacing::Rect(Vec2::ONE));
    let owned = {
        let images = Assets::<Image>::default();
        let meshes = Assets::<Mesh>::default();
        desc.clone_loaded(&images, &meshes).unwrap()
    };
    let cloned = owned.clone();
    assert!(std::ptr::eq(owned.field(), cloned.field()));
    let expected =
        block_on(corn_game_rendering::algorithms::generate::generate_instances(&owned.as_view()))
            .unwrap();
    drop(owned);
    assert_eq!(
        expected,
        block_on(corn_game_rendering::algorithms::generate::generate_instances(&cloned.as_view()))
            .unwrap()
    );
}

#[test]
fn deferred_uploads_share_instance_storage_and_report_bytes() {
    use corn_game_rendering::util::resource_allocator::{BufferData, SharedBufferData};
    use std::sync::Arc;
    let instances = Arc::new(vec![CornData::default(); 3]);
    let upload = SharedBufferData(Arc::clone(&instances));
    let cloned = upload.clone_box();
    assert_eq!(instances.len(), 3);
    assert_eq!(upload.len(), 3 * size_of::<CornData>());
    assert_eq!(cloned.as_bytes().as_ptr(), instances.as_ptr().cast::<u8>());
}
