use bevy::{core_pipeline::{Core3d, Core3dSystems, core_3d::main_opaque_pass_3d}, material::descriptor::CachedComputePipelineId, prelude::*, render::{Render, RenderApp, RenderSystems, diagnostic::RecordDiagnostics, render_resource::{BufferUsages, ComputePassDescriptor, PipelineCache, SpecializedComputePipelines}, renderer::RenderContext}, tasks::{AsyncComputeTaskPool, Task, block_on, futures::check_ready}};

use crate::{algorithms::generate::generate_instances, diagnostics::CornRenderSettings, field::{FieldCarver, FieldSpacing, LoadedFieldDesc, LoadedFieldDescView}, resource_allocator::{CornBindGroupDesc, CornBindGroupResource, CornBindgroupHandle, CornBuffer, CornBufferHandle, CornResourceAllocator}, shaders::{ComputeKey, CornLayout, CornPipelineCache}, uniforms::{CornData, GenerationUniform}};

#[derive(Debug, Clone, Component)]
pub struct GpuGeneration{
    /// Created on construct, erased on generate.
    _ub: CornBufferHandle,
    /// Created on construct, erased on generate.
    bindgroup: CornBindgroupHandle,
    pipeline: Option<CachedComputePipelineId>,
    dispatch_grid: (u32, u32),
    is_hexagonal: bool,
    is_image_carved: bool,
    is_finished: bool
}
impl GpuGeneration{
    pub fn new(
        allocator: &mut CornResourceAllocator, 
        pipeline_cache: &CornPipelineCache, 
        loaded_field: LoadedFieldDescView,
        dispatch_limit: u32,
        entity: Entity
    ) -> Self{
        let is_hexagonal = matches!(loaded_field.field.spacing, FieldSpacing::Hex(_));
        let carve_image = loaded_field.get_carve_image_handle();
        let data = Box::new([
            GenerationUniform::new(&loaded_field)
            .expect("CornField validated in extract prior to uniform creation")
        ]);
        let uniform_buffer = allocator.allocate_buffer(CornBuffer {
            label: Some("corn::generation::uniform"),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            ..CornBuffer::from_data(data, size_of::<GenerationUniform>() as u64)
        });
        let instance_count = loaded_field.approx_instances().expect("FieldDesc validated in extract");
        let instance_buffer = allocator.queue_gpu_instances(entity, instance_count);
        let resources = if let Some(image) = carve_image {vec![
            (0, CornBindGroupResource::ManagedBuffer(uniform_buffer)),
            (1, CornBindGroupResource::ManagedBuffer(instance_buffer)),
            (2, CornBindGroupResource::Texture2d(image.id())),
            (3, CornBindGroupResource::Sampler(image.id()))
        ]} else {vec![
            (0, CornBindGroupResource::ManagedBuffer(uniform_buffer)),
            (1, CornBindGroupResource::ManagedBuffer(instance_buffer))
        ]};
        let bindgroup = allocator.allocate_bindgroup(CornBindGroupDesc::new(
            Some("corn::generation::bindgroup"), 
            pipeline_cache.layout(CornLayout::Generate{image: carve_image.is_some()}).clone(), 
            resources
        ));
        let _ub = allocator.get_buffer_handle(&uniform_buffer).unwrap();
        let bindgroup = allocator.get_bindgroup_handle(&bindgroup).unwrap();
        let groups = instance_count.div_ceil(128).max(1);
        let dispatch_x = groups.min(dispatch_limit);
        let dispatch_y = groups.div_ceil(dispatch_x);

        Self{_ub, is_hexagonal, is_image_carved: carve_image.is_some(), bindgroup, is_finished: false, pipeline: None, dispatch_grid: (dispatch_x, dispatch_y)}
    }
    /// Specializes the generate pipeline for the current generation work.
    pub fn queue_pipelines(
        mut fields: Query<&mut GpuGeneration>,
        pipeline_cache: Res<PipelineCache>,
        corn_cache: Res<CornPipelineCache>,
        mut specialized_pipelines: ResMut<SpecializedComputePipelines<CornPipelineCache>>
    ){
        for GpuGeneration {
            pipeline, 
            is_hexagonal, 
            is_image_carved,
            ..
        } in fields.iter_mut().map(|item| item.into_inner()){
            if pipeline.is_some() {continue;}
            let key = ComputeKey::Generate { hexagonal: *is_hexagonal, image: *is_image_carved};
            let id = specialized_pipelines.specialize(&pipeline_cache, &corn_cache, key);
            *pipeline = Some(id);
        }
    }
    /// Render prepass which generates the instances and informs the allocator
    pub fn generate_prepass(
        mut fields: Query<(Entity, &mut GpuGeneration)>,
        mut allocator: ResMut<CornResourceAllocator>,
        pipelines: Res<PipelineCache>,
        settings: Res<CornRenderSettings>,
        mut context: RenderContext,
    ){
        let recorder = context.diagnostic_recorder();
        let diagnostics = if settings.performance_logging {
            recorder.as_deref()
        } else {None};

        for (entity, GpuGeneration { 
            bindgroup, 
            pipeline,
            dispatch_grid,
            is_finished, 
            ..
        }) in fields.iter_mut().map(|(entity, item)| (entity, item.into_inner())) {
            if *is_finished {continue;}

            let Some(pipeline_id) = pipeline else {continue};
            let Some(pipeline) = pipelines.get_compute_pipeline(*pipeline_id) else {continue;};
            let Some(bindgroup) = allocator.get_bindgroup(**bindgroup) else {continue;};

            let mut pass = context
                .command_encoder()
                .begin_compute_pass(&ComputePassDescriptor {
                    label: Some("corn::generation::pass"),
                    ..default()
                });
            let span = diagnostics.pass_span(&mut pass, "corn/generate");
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bindgroup, &[]);
            pass.dispatch_workgroups(dispatch_grid.0, dispatch_grid.1, 1);
            span.end(&mut pass);
            *is_finished = true;
            allocator.set_instances_written(entity);
        }
    }
    /// Removes GpuGeneration components that have finished, deallocating the resources.
    pub fn cleanup(
        mut commands: Commands,
        fields: Query<(Entity, &GpuGeneration)>
    ){
        for (entity, generation) in fields.iter(){
            if !generation.is_finished {continue;}
            commands.entity(entity).remove::<GpuGeneration>();
        }
    }
}

#[derive(Debug, Component)]
pub struct CpuGeneration{
    task: Option<Task<Vec<CornData>>>,
    block: bool
}
impl CpuGeneration{
    /// creates a new cpu generation component from a loaded desc, by spawning the async task
    pub fn new(
        loaded_field: LoadedFieldDesc,
        block: bool,
    ) -> Self{
        Self{
            task: Some(AsyncComputeTaskPool::get().spawn(async move {generate_instances(loaded_field.as_view()).await})),
            block
        }
    }
    /// Polls the cpu generation task, uploading finished tasks. Despawns the components of finished tasks
    pub fn update(
        fields: Query<(Entity, &mut CpuGeneration)>,
        mut allocator: ResMut<CornResourceAllocator>,
        mut commands: Commands
    ){
        for (entity, mut field) in fields{
            let block = field.block;
            match (&mut field.task, block) {
                (None, _) => {
                    commands.entity(entity).remove::<CpuGeneration>(); 
                },
                (Some(task), false) => {
                    let Some(data) = check_ready(task) else {continue;};
                    allocator.set_cpu_instances(entity, data);
                    commands.entity(entity).remove::<CpuGeneration>(); 
                },
                (Some(_), true) => {
                    let data = block_on(field.task.take().unwrap());
                    allocator.set_cpu_instances(entity, data);
                    commands.entity(entity).remove::<CpuGeneration>(); 
                },
            }
        }
    }
}

pub fn install(app: &mut App){
    app.sub_app_mut(RenderApp)
        .add_systems(Render, (
            GpuGeneration::queue_pipelines.in_set(RenderSystems::Specialize),
            GpuGeneration::cleanup.in_set(RenderSystems::Cleanup),
            CpuGeneration::update.in_set(RenderSystems::Prepare).before(CornResourceAllocator::prepare_buffers)
        ))
        .add_systems(
            Core3d,
            GpuGeneration::generate_prepass.in_set(Core3dSystems::Prepass).before(main_opaque_pass_3d)
        );
}
