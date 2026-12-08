use std::{marker::PhantomData, ops::Range};
use bevy::{
    prelude::*, mesh::MeshVertexBufferLayoutRef, 
    core_pipeline::core_3d::{Opaque3d, Opaque3dBatchSetKey, Opaque3dBinKey}, 
    ecs::{query::{ROQueryItem, ReadOnlyQueryData}, system::{SystemParam, SystemParamItem, lifetimeless::{Read, SRes}}}, 
    extract::{MainEntity, MainEntityHashMap, MainEntityHashSet}, 
    material::{descriptor::CachedRenderPipelineId, specialize::SpecializedMeshPipelineError}, 
    pbr::{MATERIAL_BIND_GROUP_INDEX, MeshPipelineKey, SetMeshViewBindGroup, SetMeshViewBindingArrayBindGroup, ViewKeyCache}, 
    platform::{collections::{HashMap, HashSet}, hash::FixedHasher}, 
    render::{
        Render, RenderApp, RenderSystems, 
        camera::{DirtySpecializations, PendingQueues}, 
        mesh::{RenderMesh, allocator::MeshAllocator}, 
        render_asset::RenderAssets, render_phase::*, 
        render_resource::{Buffer, BufferSlice, IndexFormat, PipelineCache, SpecializedMeshPipelines},
        view::{ExtractedView, RenderVisibilityRanges, RenderVisibleEntities, RetainedViewEntity}
    }
};
use crate::{
    extract::{ExtractedCornField, InvalidCornField}, 
    field::CornField, material::PreparedCornMaterial, 
    mesh_binding::CornMeshEntityBinding, 
    shaders::{CornPipelineCache, DrawKey}, 
    resource_allocator::CornResourceAllocator
};

/// Stores the CachedRenderPipelineId for each view and field entity
#[derive(Resource, Deref, DerefMut, Default)]
pub struct ViewCornPipelineCache(#[deref] HashMap<RetainedViewEntity, MainEntityHashMap<CachedRenderPipelineId>>);
impl ViewCornPipelineCache{
    pub fn clear_stale(&mut self, dirty_specializations: &DirtySpecializations, view: &RetainedViewEntity){
        let Some(cache) = self.get_mut(view) else {return;};
        if dirty_specializations.must_wipe_specializations_for_view(*view) {
            cache.clear();
        } else {
            for &renderable_entity in dirty_specializations.iter_to_despecialize() {
                cache.remove(&renderable_entity);
            }
        }
    }
}

#[derive(Resource, Default, Deref, DerefMut)]
pub struct PendingCornQueues(pub PendingQueues);

#[derive(SystemParam)]
struct SpecializeCornFields<'w, 's> {
    fields: Query<'w, 's, (&'static ExtractedCornField, Has<InvalidCornField>)>,
    materials: Res<'w, RenderAssets<PreparedCornMaterial>>,
    meshes: Res<'w, RenderAssets<RenderMesh>>
}
impl<'w, 's> SpecializeCornFields<'w, 's>{
    /// Grabs the resources associated with a corn field. \
    /// returns whether to retry specialization next frame on error.
    pub fn get_field(&self, entity: Entity) -> Result<(&PreparedCornMaterial, &RenderMesh), bool>{
        let Ok((field, invalid)) = self.fields.get(entity) else {
            error!("Failed to find ExtractedCornField on changed field");
            return Err(false);
        };
        if invalid {return Err(false);} // do not add to pending if invalid
        Ok((
            self.materials.get(field.material).ok_or(true)?, 
            self.meshes.get(field.mesh).ok_or(true)?
        ))
    }
}

#[derive(SystemParam)]
struct CornPipelineCaches<'w> {
    cache: Res<'w, CornPipelineCache>,
    pipeline_cache: Res<'w, PipelineCache>,
    specialized: ResMut<'w, SpecializedMeshPipelines<CornPipelineCache>>,
}
impl<'w> CornPipelineCaches<'w>{
    pub fn specialize(&mut self, draw_key: DrawKey, layout: &MeshVertexBufferLayoutRef) -> Result<CachedRenderPipelineId, SpecializedMeshPipelineError>{
        self.specialized.specialize(&self.pipeline_cache, &self.cache, draw_key, layout)
    }
}

struct SpecializationWorkItem {
        visible_entity: MainEntity,
        retained_view_entity: RetainedViewEntity,
        draw_key: DrawKey,
        layout: MeshVertexBufferLayoutRef,
    }

/// Creates the render pipeline for all changed fields that need specialization if their assets are loaded. \
/// Populates PendingCornQueues and ViewCornPipelineCache
fn specialize_corn_draws(
    views: Query<(&ExtractedView, &RenderVisibleEntities)>,
    phases: Res<ViewBinnedRenderPhases<Opaque3d>>,
    view_keys: Res<ViewKeyCache>,
    dirty_specializations: Res<DirtySpecializations>,
    mut pending_corn_queues: ResMut<PendingCornQueues>,
    mut view_corn_cache: ResMut<ViewCornPipelineCache>,
    render_visibility_ranges: Res<RenderVisibilityRanges>,
    mut pipeline_caches: CornPipelineCaches,
    field_data: SpecializeCornFields,
    mut work_items: Local<Vec<SpecializationWorkItem>>,
    mut all_views: Local<HashSet<RetainedViewEntity, FixedHasher>>,
) {
    work_items.clear();
    all_views.clear();

    for (view, visible_entities) in &views {
        all_views.insert(view.retained_view_entity);

        if !phases.contains_key(&view.retained_view_entity) {continue;}
        let Some(view_key) = view_keys.get(&view.retained_view_entity) 
            else {continue;};
        let Some(render_visible_mesh_entities) = visible_entities.get::<CornField>() 
            else {continue;};

        view_corn_cache.clear_stale(&dirty_specializations, &view.retained_view_entity);
        let maybe_view_cache = view_corn_cache.get(&view.retained_view_entity);

        // Initialize the pending queues.
        let view_pending_queue = pending_corn_queues.prepare_for_new_frame(view.retained_view_entity);

        // Now process all meshes that need to be specialized.
        for (render_entity, visible_entity) in dirty_specializations.iter_to_specialize(
            view.retained_view_entity,
            render_visible_mesh_entities,
            &view_pending_queue.prev_frame,
        ) {
            if maybe_view_cache.is_some_and(|cache| {
                cache.contains_key(visible_entity)
            }) {continue;}

            let (material, mesh) = match field_data.get_field(*render_entity){
                Ok(data) => data,
                Err(pending) => {
                    if pending {view_pending_queue.current_frame.insert((*render_entity, *visible_entity));}
                    continue;
                }
            };

            let mut mesh_key = *view_key | MeshPipelineKey::from_bits_retain(mesh.key_bits.bits());

            if render_visibility_ranges.entity_has_crossfading_visibility_ranges(*visible_entity) {
                mesh_key |= MeshPipelineKey::VISIBILITY_RANGE_DITHER;
            }

            work_items.push(SpecializationWorkItem {
                visible_entity: *visible_entity,
                retained_view_entity: view.retained_view_entity,
                draw_key: DrawKey{
                    mesh_key,
                    lod_debug: material.debug_lod_colors,
                    wireframe: material.wireframe,
                    instance_debug: material.debug_instance_colors,
                    textured: material.textured,
                },
                layout: mesh.layout.clone(),
            });
        }
    }

    pending_corn_queues.expire_stale_views(&all_views);

    for SpecializationWorkItem { 
        visible_entity, 
        retained_view_entity, 
        draw_key, 
        layout 
    } in work_items.drain(..) {
        match pipeline_caches.specialize(draw_key, &layout){
            Ok(pipeline_id) => {
                view_corn_cache.entry(retained_view_entity).or_default().insert(visible_entity, pipeline_id);
            },
            Err(e) => {
                error!("Failed to specialize Corn Draw Pipeline: {}", e);
            }
        }
    }

    view_corn_cache.retain(|view, _| all_views.contains(view));
}

/// For each view, iterates over all the fields visible from that view and adds
/// them to [`Opaque3d`]'s [`ViewBinnedRenderPhases`].
fn queue_corn_draws(
    mesh_allocator: Res<MeshAllocator>,
    mut opaque_render_phases: ResMut<ViewBinnedRenderPhases<Opaque3d>>,
    mut pending_corn_queues: ResMut<PendingCornQueues>,
    views: Query<(
        &ExtractedView,
        &RenderVisibleEntities,
    )>,
    specialized_corn_pipelines: ResMut<ViewCornPipelineCache>,
    dirty_specializations: Res<DirtySpecializations>,
    draw_functions: Res<DrawFunctions<Opaque3d>>,
    fields: Query<(&ExtractedCornField, Has<InvalidCornField>)>,
    mut mesh_instances_queued_this_iteration_scratch_space: Local<MainEntityHashSet>,
) {
    let draw_function = draw_functions.read().id::<DrawCorn>();
    for (view, visible_entities) in &views {
        let Some(opaque_phase) = opaque_render_phases.get_mut(&view.retained_view_entity)
            else {continue;};

        let Some(view_corn_pipelines) = specialized_corn_pipelines.get(&view.retained_view_entity)
            else {continue;};

        let Some(render_visible_mesh_entities) = visible_entities.get::<CornField>()
            else {continue;};

        // First, remove meshes that need to be respecialized, and those that were removed, from the bins.
        for &main_entity in dirty_specializations.iter_to_dequeue(
            view.retained_view_entity, 
            render_visible_mesh_entities
        ) {
            // DirtySpecializations contains changes for every renderer sharing
            // this phase. Remove only entries owned by the corn draw command.
            if opaque_phase.non_mesh_items.iter().any(|((key, _), bin)| {
                key.draw_function == draw_function && bin.entities.contains_key(&main_entity)
            }) {
                opaque_phase.remove(main_entity);
            }
        }

        // Fetch the pending mesh material queues for this view.
        let view_pending_queue = pending_corn_queues.get_mut(&view.retained_view_entity)
            .expect("View pending corn queues should have been created in `specialize_corn_draws`");

        // Now iterate through all newly-visible entities and those needing respecialization.
        for (render_entity, visible_entity) in dirty_specializations.iter_to_queue(
            view.retained_view_entity,
            render_visible_mesh_entities,
            &view_pending_queue.prev_frame,
            &mut mesh_instances_queued_this_iteration_scratch_space,
        ) {
            let Some(pipeline_id) = view_corn_pipelines.get(visible_entity).copied()
                else {continue;};
            
            let Ok((field, invalid)) = fields.get(*render_entity)
                else {error!("Failed to find ExtractedCornField on changed field"); continue;};
            if invalid {continue;}
            let (model, mesh) = (field.model, field.mesh);

            // Fetch the slabs that this mesh resides in.
            let Some(mesh_slabs) = mesh_allocator.mesh_slabs(&mesh) 
                else {continue;};

            let batch_set_key = Opaque3dBatchSetKey {
                pipeline: pipeline_id,
                draw_function,
                material_bind_group_index: Some(MATERIAL_BIND_GROUP_INDEX as u32),
                slabs: mesh_slabs,
                lightmap_slab: None
            };
            let bin_key = Opaque3dBinKey {asset_id: model.untyped()};
            opaque_phase.add(
                batch_set_key,
                bin_key,
                (*render_entity, *visible_entity),
                InputUniformIndex::default(),
                BinnedRenderPhaseType::NonMesh
            );
        }
    }
}

/// Draw command used for corn fields
type DrawCorn = (
    SetItemPipeline,
    SetMeshViewBindGroup<0>,
    SetMeshViewBindingArrayBindGroup<1>,
    SetCornMeshBindGroup<2>,
    SetCornMaterialBindGroup<3>,
    DrawCornField<ExtractedCornField>,
);

/// Gets and sets the MeshEntity Bindgroup from the resource allocator and CornMeshEntityBinding component
pub(crate) struct SetCornMeshBindGroup<const I: usize>;
impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetCornMeshBindGroup<I> {
    type Param = SRes<CornResourceAllocator>;
    type ViewQuery = ();
    type ItemQuery = Read<CornMeshEntityBinding>;
    fn render<'w>(
        _: &P,
        _: (),
        field: Option<&'w CornMeshEntityBinding>,
        allocator: SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some(binding) = field else {return RenderCommandResult::Skip;};
        let Some(bg) = binding.get_binding(allocator.into_inner()) else {return RenderCommandResult::Skip};
        let offset = binding.get_offset();
        pass.set_bind_group(I, bg, offset.as_slice());
        RenderCommandResult::Success
    }
}

/// Gets and sets the material bindgroup from the extract corn material
struct SetCornMaterialBindGroup<const I: usize>;
impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetCornMaterialBindGroup<I> {
    type Param = (
        SRes<CornResourceAllocator>,
        SRes<RenderAssets<PreparedCornMaterial>>,
    );
    type ViewQuery = ();
    type ItemQuery = Read<ExtractedCornField>;
    fn render<'w>(
        _: &P,
        _: (),
        field: Option<&'w ExtractedCornField>,
        (allocator, materials): SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some(field) = field 
            else {return RenderCommandResult::Skip;};
        let Some(material) = materials.into_inner().get(field.material) 
            else {return RenderCommandResult::Skip;};
        let Some(bg) = allocator.into_inner().get_bindgroup(*material.bindgroup)
            else {return RenderCommandResult::Skip;};
        pass.set_bind_group(I, bg, &[]);
        RenderCommandResult::Success
    }
}

/// Trait used for building the world context necessary for rendering
pub trait CornRenderDecider{
    type Context<'w>: CornRenderContext<'w>;
    type Param: SystemParam + 'static;
    type ViewQuery: ReadOnlyQueryData;
    type ItemQuery: ReadOnlyQueryData;

    fn build_context<'w>(
        param: SystemParamItem<'w, '_, Self::Param>, 
        view: ROQueryItem<'w, '_, Self::ViewQuery>, 
        item: ROQueryItem<'w, '_, Self::ItemQuery>
    ) -> Self::Context<'w>;
}
/// Type that contains the world context necessary to get the rendering info for a single Corn Field
pub trait CornRenderContext<'w>{
    /// Returns whether this field uses an instance buffer when drawing
    fn uses_instance_buffer(&self) -> bool;
    /// Finds the instance buffer used for rendering. Returns None if not ready, or not used.
    fn get_instance_buffer(&self) -> Option<BufferSlice<'w>>;
    /// Builds the draw invocation using the fields config and relevant components/resources
    fn get_draw_invocation(&self) -> Option<CornDrawInvocation<'w>>;
    /// Gets the vertex and index buffers and the index_format, returning None if not ready
    fn get_mesh_buffers(&self) -> Option<(BufferSlice<'w>, BufferSlice<'w>, IndexFormat)>;
}

/// Draws the CornField using the correct command and buffers
#[derive(Debug, Default, Clone)]
pub struct DrawCornField<D: CornRenderDecider>(PhantomData<D>);
impl<P: PhaseItem, D: CornRenderDecider> RenderCommand<P> for DrawCornField<D> {
    type Param = D::Param;
    type ViewQuery = D::ViewQuery;
    type ItemQuery = D::ItemQuery;
    fn render<'w>(
        _: &P,
        view: ROQueryItem<'w, '_, Self::ViewQuery>,
        field: Option<ROQueryItem<'w, '_, D::ItemQuery>>,
        param: SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some(item) = field 
            else {return RenderCommandResult::Skip;};

        let context = D::build_context(param, view, item);
        
        let Some((vertex, index, index_format)) = context.get_mesh_buffers()
            else {return RenderCommandResult::Skip;};
        
        pass.set_vertex_buffer(0, vertex);
        pass.set_index_buffer(index, index_format);

        if context.uses_instance_buffer() {
            let Some(instance_buffer) = context.get_instance_buffer()
                else {return RenderCommandResult::Skip;};
            pass.set_vertex_buffer(1, instance_buffer);
        }

        match context.get_draw_invocation() {
            None => {return RenderCommandResult::Skip;},
            Some(CornDrawInvocation::MultiDrawIndirect { indirect_buffer, count }) => {
                pass.multi_draw_indexed_indirect(indirect_buffer, 0, count);
            },
            Some(CornDrawInvocation::IndividualIndirect { indirect_buffer, offsets }) => {
                for offset in offsets {
                    pass.draw_indexed_indirect(indirect_buffer, offset);
                }
            },
            Some(CornDrawInvocation::Direct(draws)) => {
                for draw in draws{
                    pass.draw_indexed(draw.indices(), draw.base_vertex, draw.instances());
                }
            }
        }
        RenderCommandResult::Success
    }
}

/// Data used to invoke the draw shader. Dependent on the pipeline config of the CornField
pub enum CornDrawInvocation<'a>{
    MultiDrawIndirect{
        indirect_buffer: &'a Buffer,
        count: u32
    },
    IndividualIndirect{
        indirect_buffer: &'a Buffer,
        offsets: Vec<u64>
    },
    Direct(Vec<DirectCornDraw>)
}

/// Data used to do a direct draw call
pub struct DirectCornDraw{
    pub base_index: u32,
    pub index_count: u32,
    pub base_vertex: i32,
    pub base_instance: u32,
    pub instance_count: u32
}
impl DirectCornDraw{
    pub fn indices(&self) -> Range<u32>{
        self.base_index..(self.base_index+self.index_count)
    }
    pub fn instances(&self) -> Range<u32>{
        self.base_instance..(self.base_instance+self.instance_count)
    }
}

pub fn install(app: &mut App){
    app.sub_app_mut(RenderApp)
        .init_resource::<PendingCornQueues>()
        .init_resource::<ViewCornPipelineCache>()
        .add_render_command::<Opaque3d, DrawCorn>()
        .add_systems(Render, (
            specialize_corn_draws.in_set(RenderSystems::Specialize),
            // PBR also dequeues globally dirty entities, including corn fields.
            // Restore our changed entries after its retained queue has run.
            queue_corn_draws
                .in_set(RenderSystems::QueueMeshes)
                .after(bevy::pbr::queue_material_meshes)
        ));
}
