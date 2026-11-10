use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use corn_game_rendering::prelude::*;
/// Self-contained toy stalk with three geometry LODs; no external assets needed.
pub fn model(meshes: &mut Assets<Mesh>, models: &mut Assets<CornAsset>) -> Handle<CornAsset> {
    let mut high = Mesh::from(Cuboid::new(0.08, 2., 0.08)).translated_by(Vec3::Y);
    for side in [-1., 1.] {
        high.merge(
            &Mesh::from(Cuboid::new(0.8, 0.08, 0.22))
                .rotated_by(Quat::from_rotation_z(side * 0.35))
                .translated_by(Vec3::new(side * 0.35, 1.3, 0.)),
        )
        .unwrap();
    }
    let medium = Mesh::from(Cuboid::new(0.12, 2., 0.12)).translated_by(Vec3::Y);
    // Preserve attribute compatibility for merge, including normals and UVs.
    let mut low = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::all());
    low.insert_attribute(
        Mesh::ATTRIBUTE_POSITION,
        vec![[-0.15, 0., 0.], [0.15, 0., 0.], [0., 2., 0.]],
    );
    low.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0., 0., 1.]; 3]);
    low.insert_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0., 0.], [1., 0.], [0.5, 1.]]);
    low.insert_indices(Indices::U32(vec![0, 1, 2]));
    let counts = [
        high.indices().unwrap().len(),
        medium.indices().unwrap().len(),
        3,
    ];
    high.merge(&medium).unwrap();
    high.merge(&low).unwrap();
    let mut offset = 0;
    let lod_info = counts
        .into_iter()
        .map(|index_count| {
            let lod = CornLOD {
                index_count,
                index_offset: offset,
            };
            offset += index_count;
            lod
        })
        .collect();
    let model = CornAsset::new(Handle::default(), lod_info, &high);
    models.add(CornAsset {
        mesh: meshes.add(high),
        ..model
    })
}
