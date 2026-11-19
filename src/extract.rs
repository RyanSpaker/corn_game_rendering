use crate::{
    asset::CornModel, field::CornField, material::CornMaterialHandle, pipeline::CornPipeline,
};
use bevy::{
    asset::AssetEventSystems,
    ecs::entity::EntityHashSet,
    prelude::*,
    render::{
        Extract, RenderApp,
        camera::{DirtySpecializationSystems, DirtySpecializations},
        sync_world::MainEntity,
    },
    utils::Parallel,
};

/// Resolve while main-world CPU assets are accessible, then snapshot once for
/// render tasks. Call on field/dependency changes or while dependencies are
/// pending. Future FieldDesc handles must also participate in check_field_changes
/// (including asset modification/removal), and bounds invalidation in asset.rs.
pub(crate) fn load_field(
    field: &CornField,
    images: &Assets<Image>,
    meshes: &Assets<Mesh>,
) -> Option<crate::field::LoadedFieldDesc> {
    match field {
        CornField::Manual(_) => None,
        CornField::Generated(desc) => desc.clone_loaded(images, meshes),
    }
}

#[derive(Debug, Default, Resource)]
pub struct CornFieldChanges {
    pub changed: Vec<Entity>,
    /// Changes requiring a new loaded snapshot. Keep separate from material,
    /// model and pipeline changes, which only require render preparation.
    /// Future image/mesh dependency events should add their owning fields here
    /// as well as to `changed`.
    pub generation_changed: EntityHashSet,
    pub removed: EntityHashSet,
}
impl CornFieldChanges {
    pub fn clear(&mut self) {
        self.changed.clear();
        self.generation_changed.clear();
        self.removed.clear();
    }
}

fn check_field_changes(
    generation_changed: Query<Entity, Changed<CornField>>,
    needs_specialization: Query<
        Entity,
        (
            With<CornField>,
            With<CornMaterialHandle>,
            With<CornPipeline>,
            With<CornModel>,
            Or<(
                Changed<CornField>,
                Changed<CornMaterialHandle>,
                AssetChanged<CornMaterialHandle>,
                Changed<CornPipeline>,
                AssetChanged<CornPipeline>,
                Changed<CornModel>,
                AssetChanged<CornModel>,
            )>,
        ),
    >,
    mut par_local_changed: Local<Parallel<Vec<Entity>>>,
    mut field_changes: ResMut<CornFieldChanges>,
    mut removed_fields: RemovedComponents<CornField>,
    mut removed_materials: RemovedComponents<CornMaterialHandle>,
    mut removed_pipelines: RemovedComponents<CornPipeline>,
    mut removed_models: RemovedComponents<CornModel>,
) {
    field_changes.clear();
    field_changes
        .generation_changed
        .extend(generation_changed.iter());

    field_changes.removed.extend(
        removed_fields
            .read()
            .chain(removed_materials.read())
            .chain(removed_pipelines.read())
            .chain(removed_models.read()),
    );

    needs_specialization.par_iter().for_each(|entity| {
        par_local_changed.borrow_local_mut().push(entity);
    });
    par_local_changed.drain_into(&mut field_changes.changed);
}

fn extract_changed_fields(
    changes: Extract<Res<CornFieldChanges>>,
    mut dirty_specializations: ResMut<DirtySpecializations>,
) {
    dirty_specializations
        .changed_renderables
        .extend(changes.changed.iter().map(|e| MainEntity::from(*e)));
}

fn extract_removed_fields(
    changes: Extract<Res<CornFieldChanges>>,
    mut dirty_specializations: ResMut<DirtySpecializations>,
) {
    dirty_specializations
        .removed_renderables
        .extend(changes.removed.iter().map(|e| MainEntity::from(*e)));
}

pub fn install(app: &mut App) {
    app.init_resource::<CornFieldChanges>()
        .add_systems(PostUpdate, check_field_changes.after(AssetEventSystems))
        .sub_app_mut(RenderApp)
        .add_systems(
            ExtractSchedule,
            (
                extract_changed_fields.in_set(DirtySpecializationSystems::CheckForChanges),
                extract_removed_fields.in_set(DirtySpecializationSystems::CheckForRemovals),
            ),
        );
}
