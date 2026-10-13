use super::pipeline::{CornPipelines, WORKGROUP};
use crate::field::CornField;
use bevy::{
    prelude::*,
    render::{render_resource::*, renderer::RenderDevice},
};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct GenerationUniform {
    dimensions: [u32; 4],
    spacing_jitter: [f32; 4],
    scale_range: [f32; 4],
}
impl GenerationUniform {
    pub fn new(f: &CornField, count: u32) -> Self {
        Self {
            dimensions: [f.columns, f.rows, count, f.seed],
            spacing_jitter: [f.spacing.x, f.spacing.y, f.jitter, 0.],
            scale_range: [f.scale_range.x, f.scale_range.y, 0., 0.],
        }
    }
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct CullUniform {
    pub world_from_field: Mat4,
    pub planes: [Vec4; 6],
    pub camera_radius: Vec4,
    pub dimensions: [u32; 4],
    pub mesh_offsets: [u32; 4],
    pub distance: Vec4,
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct DrawUniform {
    pub clip_from_field: Mat4,
    pub color: [f32; 4],
    pub flags: [u32; 4],
}

pub(super) fn buffer(
    device: &RenderDevice,
    label: &'static str,
    size: u64,
    usage: BufferUsages,
) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: size.max(4),
        usage,
        mapped_at_creation: false,
    })
}
pub(super) fn uniform<T: bytemuck::Pod>(
    device: &RenderDevice,
    label: &'static str,
    data: &T,
) -> Buffer {
    device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::bytes_of(data),
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    })
}
pub(super) fn bind(
    device: &RenderDevice,
    cache: &PipelineCache,
    layout: &BindGroupLayoutDescriptor,
    buffers: &[&Buffer],
) -> BindGroup {
    device.create_bind_group(
        layout.label.as_ref(),
        &cache.get_bind_group_layout(layout),
        &buffers
            .iter()
            .enumerate()
            .map(|(binding, buffer)| BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect::<Vec<_>>(),
    )
}
pub(super) struct GenerationBuffers {
    pub source: Buffer,
    pub uniform: Buffer,
    pub bind: BindGroup,
}
impl GenerationBuffers {
    pub fn new(
        device: &RenderDevice,
        cache: &PipelineCache,
        pipelines: &CornPipelines,
        field: &CornField,
        count: u32,
    ) -> Self {
        let source = buffer(
            device,
            "corn persistent instances",
            count as u64 * 32,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        );
        let uniform = uniform(
            device,
            "corn generation config",
            &GenerationUniform::new(field, count),
        );
        let bind = bind(
            device,
            cache,
            &pipelines.generation_layout,
            &[&uniform, &source],
        );
        Self {
            source,
            uniform,
            bind,
        }
    }
}
/// Counts and prefixes for each level are LOD-major, with 128 items per block.
/// Every level is retained so downward propagation supports any dispatch size.
pub(super) struct ScanLevel {
    pub count: u32,
    pub input: Buffer,
    pub output: Buffer,
    pub sums: Buffer,
    pub scan: BindGroup,
    pub add: Option<BindGroup>,
    pub _config: Buffer,
}
pub(super) struct GpuViewBuffers {
    pub uniform: Buffer,
    pub cutoffs: Buffer,
    pub bind: BindGroup,
    pub levels: Vec<ScanLevel>,
    pub _votes: Buffer,
}
impl GpuViewBuffers {
    pub fn new(
        device: &RenderDevice,
        cache: &PipelineCache,
        pipelines: &CornPipelines,
        source: &Buffer,
        output: &Buffer,
        indirect: &Buffer,
        dimensions: UVec2,
    ) -> Self {
        let UVec2 {
            x: count,
            y: lod_count,
        } = dimensions;
        let storage = BufferUsages::STORAGE;
        let votes = buffer(device, "corn votes", count as u64 * 8, storage);
        let uniform = buffer(
            device,
            "corn cull uniform",
            size_of::<CullUniform>() as u64,
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        );
        let cutoffs = buffer(
            device,
            "corn LOD transitions",
            lod_count.max(1) as u64 * 4,
            storage | BufferUsages::COPY_DST,
        );
        let mut levels: Vec<ScanLevel> = Vec::new();
        let mut n = count.div_ceil(WORKGROUP);
        let mut input = buffer(
            device,
            "corn group counts",
            n as u64 * lod_count as u64 * 4,
            storage,
        );
        loop {
            let groups = n.div_ceil(WORKGROUP);
            let output = buffer(
                device,
                "corn scan prefixes",
                n as u64 * lod_count as u64 * 4,
                storage,
            );
            let sums = buffer(
                device,
                "corn scan sums",
                groups as u64 * lod_count as u64 * 4,
                storage,
            );
            let config = uniform_fn(device, &[n, groups, lod_count, 0]);
            let scan = bind(
                device,
                cache,
                &pipelines.scan_layout,
                &[&config, &input, &output, &sums],
            );
            levels.push(ScanLevel {
                count: n,
                input,
                output,
                sums: sums.clone(),
                scan,
                add: None,
                _config: config,
            });
            if groups == 1 {
                break;
            }
            input = sums;
            n = groups;
        }
        for i in 0..levels.len() - 1 {
            levels[i].add = Some(bind(
                device,
                cache,
                &pipelines.scan_layout,
                &[
                    &levels[i]._config,
                    &levels[i + 1].output,
                    &levels[i].output,
                    &levels[i].input,
                ],
            ));
        }
        let bind = bind(
            device,
            cache,
            &pipelines.cull_layout,
            &[
                &uniform,
                source,
                &votes,
                &levels[0].input,
                &levels[0].output,
                &levels.last().unwrap().sums,
                indirect,
                output,
                &cutoffs,
            ],
        );
        Self {
            uniform,
            cutoffs,
            bind,
            levels,
            _votes: votes,
        }
    }
    pub fn byte_len(&self) -> u64 {
        self.uniform.size()
            + self.cutoffs.size()
            + self._votes.size()
            + self
                .levels
                .iter()
                .map(|l| l.input.size() + l.output.size() + l._config.size())
                .sum::<u64>()
            + self.levels.last().unwrap().sums.size()
    }
}
fn uniform_fn(device: &RenderDevice, data: &[u32; 4]) -> Buffer {
    uniform(device, "corn scan dimensions", data)
}
