use bevy::{
    asset::{AsAssetId, Assets}, 
    ecs::{component::ComponentId, query::*, resource::IS_RESOURCE},
    utils::DebugName
};
use std::{any::type_name, marker::PhantomData};

/// Query Param for automatically resolving AsAssetId Components to their loaded assets
pub struct AssetOf<T: AsAssetId>(PhantomData<T>);

pub struct AssetFetch<'w, T: AsAssetId>{
    component: <&'static T as WorldQuery>::Fetch<'w>,
    assets: &'w Assets<T::Asset>
}
impl<'w, T: AsAssetId> Clone for AssetFetch<'w, T>{
    fn clone(&self) -> Self {
        Self{component: self.component, assets: self.assets}
    }
}

pub struct AssetState<T: AsAssetId>{
    component: <&'static T as WorldQuery>::State,
    res_id: ComponentId,
}

unsafe impl<T: AsAssetId> WorldQuery for AssetOf<T>{
    type Fetch<'w> = AssetFetch<'w, T>;
    type State = AssetState<T>;

    fn shrink_fetch<'wlong: 'wshort, 'wshort>(fetch: Self::Fetch<'wlong>) -> Self::Fetch<'wshort> {
        AssetFetch{
            component: <&T as WorldQuery>::shrink_fetch(fetch.component),
            assets: fetch.assets
        }
    }

    unsafe fn init_fetch<'w>(
        world: bevy::ecs::world::unsafe_world_cell::UnsafeWorldCell<'w>,
        state: &Self::State,
        last_run: bevy::ecs::change_detection::Tick,
        this_run: bevy::ecs::change_detection::Tick,
    ) -> Self::Fetch<'w> {
        let component = unsafe { <&T as WorldQuery>::init_fetch(world, &state.component, last_run, this_run) };
        let assets = unsafe { world.get_resource::<Assets<T::Asset>>()
            .unwrap_or_else(|| panic!(
                "Assets<{0}> resource not found — did you register the asset type with `app.init_asset::<{0}>()`?", 
                type_name::<T::Asset>()
            )) };
        Self::Fetch{component, assets}
    }

    const IS_DENSE: bool = <&T as WorldQuery>::IS_DENSE;

    unsafe fn set_archetype<'w>(
        fetch: &mut Self::Fetch<'w>,
        state: &Self::State,
        archetype: &'w bevy::ecs::archetype::Archetype,
        table: &'w bevy::ecs::storage::Table,
    ) {
        unsafe { <&T as WorldQuery>::set_archetype(&mut fetch.component, &state.component, archetype, table) };
    }

    fn update_archetypes(state: &mut Self::State, world: bevy::ecs::world::unsafe_world_cell::UnsafeWorldCell) {
        <&T as WorldQuery>::update_archetypes(&mut state.component, world);
    }

    unsafe fn set_table<'w>(
        fetch: &mut Self::Fetch<'w>,
        state: &Self::State,
        table: &'w bevy::ecs::storage::Table,
    ) {
        unsafe { <&T as WorldQuery>::set_table(&mut fetch.component, &state.component, table) };
    }

    fn update_component_access(state: &Self::State, access: &mut bevy::ecs::query::FilteredAccess) {
        <&T as WorldQuery>::update_component_access(&state.component, access);
    }

    fn init_state(world: &mut bevy::ecs::world::World) -> Self::State {
        let component = <&T as WorldQuery>::init_state(world);
        let res_id = world.component_id::<Assets<T::Asset>>()
            .unwrap_or_else(|| panic!(
                "Assets<{0}> resource not found — did you register the asset type with `app.init_asset::<{0}>()`?", 
                type_name::<T::Asset>()
            ));
        Self::State{component, res_id}
    }

    fn get_state(components: &bevy::ecs::component::Components) -> Option<Self::State> {
        let component = <&T as WorldQuery>::get_state(components)?;
        let res_id = components.component_id::<Assets<T::Asset>>()?;
        Some(Self::State{component, res_id})
    }

    fn matches_component_set(
        state: &Self::State,
        set_contains_id: &impl Fn(bevy::ecs::component::ComponentId) -> bool,
    ) -> bool {
        <&T as WorldQuery>::matches_component_set(&state.component, set_contains_id)
    }

    fn init_nested_access(
        state: &Self::State,
        system_name: Option<&str>,
        access: &mut FilteredAccessSet,
        _world: bevy::ecs::world::unsafe_world_cell::UnsafeWorldCell,
    ) {
        let mut filter = FilteredAccess::default();
        filter.add_read(state.res_id);
        filter.and_with(IS_RESOURCE);
        if access.get_conflicts_single(&filter).is_empty(){
            access.add(filter);
            return
        }
        panic!(
            "error[B0002]: AssetOf<{}> in system {:?} conflicts with a previous system parameter. Consider removing the duplicate access. See: https://bevy.org/learn/errors/b0002", 
            DebugName::type_name::<T>(), 
            system_name
        );
    }
}
unsafe impl<T: AsAssetId> QueryData for AssetOf<T>{
    type ReadOnly = Self;
    type Item<'w, 's> = &'w T::Asset;
    
    const IS_READ_ONLY: bool = true;
    const IS_ARCHETYPAL: bool = false;
    
    fn shrink<'wlong: 'wshort, 'wshort, 's>(
        item: Self::Item<'wlong, 's>,
    ) -> Self::Item<'wshort, 's> {
        item
    }
    
    unsafe fn fetch<'w, 's>(
        state: &'s Self::State,
        fetch: &mut Self::Fetch<'w>,
        entity: bevy::ecs::entity::Entity,
        table_row: bevy::ecs::storage::TableRow,
    ) -> Option<Self::Item<'w, 's>> {
        let component = unsafe { <&T as QueryData>::fetch(&state.component, &mut fetch.component, entity, table_row) }?;
        fetch.assets.get(component.as_asset_id())
    }
    
    fn iter_access(state: &Self::State) -> impl Iterator<Item = EcsAccessType<'_>> {
        <&T as QueryData>::iter_access(&state.component)
    }
}
unsafe impl<T: AsAssetId> ReadOnlyQueryData for AssetOf<T>{}
unsafe impl<T: AsAssetId> IterQueryData for AssetOf<T>{}

#[cfg(test)]
mod test{
    use super::*;
    use bevy::{asset::{RenderAssetUsages, io::embedded::GetAssetServer}, ecs::system::RunSystemOnce, mesh::{MeshPlugin, PrimitiveTopology}, prelude::*, tasks::block_on};

    fn build_app() -> App{
        let mut app = App::new();
        app.add_plugins((
            TaskPoolPlugin::default(),
            AssetPlugin::default(),
            MeshPlugin,
        ));
        app.finish();
        app.cleanup();
        app
    }

    fn spawn_singleton_mesh(app: &mut App) {
        let mut mesh = Mesh::new(PrimitiveTopology::PointList, RenderAssetUsages::all());
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, vec![Vec3::ZERO]);
        let handle = app.get_asset_server().add(mesh);
        app.world_mut().spawn(Mesh3d(handle.clone()));
        app.update();
        block_on(app.get_asset_server().wait_for_asset(&handle)).unwrap();
        app.update();
    }

    #[test]
    fn test_asset_param(){
        let mut app = build_app();
        spawn_singleton_mesh(&mut app);
        app.world_mut().run_system_once(|
            query: Single<&Mesh3d>,
            assets: Res<Assets<Mesh>>
        | {
            println!("Standard system success");
            assets.get(query.id()).expect("Failed to find mesh in asset server");
        }).unwrap();
        app.world_mut().run_system_once(|
            query: Single<AssetOf<Mesh3d>>    
        |{
            let mesh = query.into_inner();
            assert!(mesh.attributes().count() == 1, "Mesh was inserted with 1 attribute but was retrieved with {} attributes", mesh.attributes().count());
            let attribute = mesh.attribute(Mesh::ATTRIBUTE_POSITION).expect("Failed to find the position attribute on inserted mesh");
            assert!(attribute.len() == 1, "Mesh had {} vertex positions instead of 1", attribute.len());
            let data = Vec3::from_array(attribute.as_float3().unwrap()[0]);
            assert!(data == Vec3::ZERO, "Mesh vertex position was not 0 as expected: {}", data);
        }).unwrap();
    }

}
