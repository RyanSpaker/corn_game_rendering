use bevy::{material::descriptor::CachedComputePipelineId, prelude::*, render::render_resource::BufferUsages};
use crate::resource_allocator::{CornBindgroupHandle, CornBufferHandle, CornResourceAllocator, CornResourceId};

#[derive(Component)]
pub struct GpuCompaction{
    /// vote, scan, finalize, compact
    pipelines: Option<[CachedComputePipelineId; 4]>,
    cull_uniform: CornBufferHandle,
    cull_bindgroup: CornBindgroupHandle,
    scan_bindgroup: CornBindgroupHandle,
    compacted_buffer: CornBufferHandle,
}
impl GpuCompaction{
    pub fn new(
        allocator: &mut CornResourceAllocator,
        instance_buffer: CornResourceId
    ) -> Self{
        let compacted_buffer = allocator.buffers.allocate_unsized(
            Some("corn::compaction::compacted_buffer"),
            BufferUsages::STORAGE | BufferUsages::VERTEX | BufferUsages::COPY_DST,
            Some(instance_buffer)
        );
        let compacted_buffer = allocator.get_buffer_handle(&compacted_buffer);
        
    }
}

fn culling_prepass(
    view: ViewQuery<&ExtractedView>,
    phases: Res<CornPrepassPhases>,
    fields: Query<&StoredCornField, Without<InvalidCornField>>,
    mut view_fields: ResMut<CornViewFields>,
    allocator: Res<CornResourceAllocator>,
    pipelines: Res<PipelineCache>,
    device: Res<RenderDevice>,
    settings: Res<CornRenderSettings>,
    mut context: RenderContext,
) {
    let camera = view.entity();
    let Some(items) = phases.culling.get(&camera) else {
        return;
    };
    let limit = device.limits().max_compute_workgroups_per_dimension;
    let recorder = context.diagnostic_recorder();
    let diagnostics = if settings.performance_logging {
        recorder.as_deref()
    } else {
        None
    };
    for item in items {
        let Ok(field) = fields.get(item.entity) else {
            continue;
        };
        if !field.generated {
            continue;
        }
        let Some(state) = view_fields.get_mut(&(camera, item.entity)) else {
            continue;
        };
        let (Some(vote), Some(finalize), Some(compact), Some(scan)) = (
            pipelines.get_compute_pipeline(item.vote),
            pipelines.get_compute_pipeline(item.finalize),
            pipelines.get_compute_pipeline(item.compact),
            pipelines.get_compute_pipeline(item.scan),
        ) else {
            continue;
        };
        let (Some(cull), Some(scan_a), Some(scan_b), Some(template), Some(indirect)) = (
            state
                .cull_bindgroup
                .and_then(|bg| allocator.get_bindgroup(bg)),
            state
                .scans
                .first()
                .and_then(|&bg| allocator.get_bindgroup(bg)),
            state
                .scans
                .get(1)
                .and_then(|&bg| allocator.get_bindgroup(bg)),
            allocator.get_buffer(&state.model_template),
            allocator.get_buffer(&state.indirect),
        ) else {
            continue;
        };
        let encoder = context.command_encoder();
        // Reset index offsets before finalize adds the current mesh slab offsets.
        encoder.copy_buffer_to_buffer(template, 0, indirect, 0, u64::from(state.lod_count) * 20);
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("corn cull and compact"),
            ..default()
        });
        let span = diagnostics.pass_span(&mut pass, "corn/cull");
        let chunks = field.count.div_ceil(256);
        let (x, y) = dispatch_grid(chunks, limit);
        pass.set_pipeline(vote);
        pass.set_bind_group(0, cull, &[]);
        pass.dispatch_workgroups(x, y, 1);
        pass.set_pipeline(scan);
        pass.set_bind_group(0, scan_a, &[]);
        pass.dispatch_workgroups(chunks.div_ceil(256), state.lod_count, 1);
        pass.set_bind_group(0, scan_b, &[]);
        pass.dispatch_workgroups(1, state.lod_count, 1);
        pass.set_pipeline(finalize);
        pass.set_bind_group(0, cull, &[]);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(compact);
        pass.dispatch_workgroups(x, y, 1);
        span.end(&mut pass);
        state.ready = true;
    }
}