use bevy::{pbr::MeshUniform, prelude::*, render::{GpuResourceAppExt, Render, RenderApp, RenderSystems, material_bind_groups::MaterialBindGroupSlot, render_resource::{BindGroup, BufferUsages, GpuArrayBuffer, GpuArrayBufferIndex}, renderer::{RenderDevice, RenderQueue}}};
use crate::{extract::{ExtractedCornField, InvalidCornField}, shaders::CornPipelineCache, uniforms::DrawFieldUniform, resource_allocator::{CornBindGroupDesc, CornBindGroupResource, CornBindgroupHandle, CornBuffer, CornBufferHandle, CornResourceAllocator}};

/// Separate from Bevy PBR's mesh array: an element represents a whole corn field.
#[derive(Resource, Deref, DerefMut)]
pub struct CornMeshUniforms(pub GpuArrayBuffer<MeshUniform>);
impl FromWorld for CornMeshUniforms {
    fn from_world(world: &mut World) -> Self {
        Self(GpuArrayBuffer::new(
            &world.resource::<RenderDevice>().limits(),
        ))
    }
}

#[derive(Clone, Component)]
pub struct CornMeshEntityBinding{
    index: GpuArrayBufferIndex<MeshUniform>,
    index_buffer: CornBufferHandle,
    binding: CornBindgroupHandle,
    mesh: AssetId<Mesh>
}
impl CornMeshEntityBinding{
    pub fn new(
        allocator: &mut CornResourceAllocator, 
        index: GpuArrayBufferIndex<MeshUniform>,
        mesh: AssetId<Mesh>,
        cache: &CornPipelineCache
    ) -> Self{
        let index_buffer = allocator.allocate_buffer(CornBuffer {
            label: Some("corn::draw::mesh::index_buffer"),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            ..CornBuffer::from_data(Box::new([DrawFieldUniform{mesh_index: UVec4::splat(index.index)}]), size_of::<DrawFieldUniform>() as u64)
        });
        let binding = allocator.allocate_bindgroup(CornBindGroupDesc::new(
            Some("corn::draw::mesh::bindgroup"), 
            cache.mesh_layout().clone(), 
            vec![
                (0, CornBindGroupResource::MeshUniformBuffer),
                (9, CornBindGroupResource::MeshMetadataSlice(mesh)),
                (10, CornBindGroupResource::ManagedBuffer(index_buffer))
            ]
        ));
        let index_buffer = allocator.get_buffer_handle(&index_buffer).unwrap();
        let binding = allocator.get_bindgroup_handle(&binding).unwrap();
        Self{index_buffer, binding, index, mesh}
    }
    pub fn update(&mut self, allocator: &mut CornResourceAllocator, index: GpuArrayBufferIndex<MeshUniform>, mesh: AssetId<Mesh>){
        self.write_index(allocator, index);
        if self.mesh != mesh {
            self.update_mesh(allocator, mesh);
            self.mesh = mesh;
        }
    }
    pub fn write_index(&mut self, allocator: &mut CornResourceAllocator, index: GpuArrayBufferIndex<MeshUniform>){
        allocator.update_buffer_data(&self.index_buffer, Box::new([DrawFieldUniform{mesh_index: UVec4::splat(index.index)}]));
        self.index = index;
    }
    pub fn update_mesh(&self, allocator: &mut CornResourceAllocator, mesh: AssetId<Mesh>){
        allocator.update_bindgroup_resources(&self.binding, vec![
            (0, CornBindGroupResource::MeshUniformBuffer),
            (9, CornBindGroupResource::MeshMetadataSlice(mesh)),
            (10, CornBindGroupResource::ManagedBuffer(*self.index_buffer))
        ]);
    }
    pub fn get_offset(&self) -> Option<u32> {
        self.index.dynamic_offset.map(|offset| offset.get())
    }
    pub fn get_binding<'a>(&self, allocator: &'a CornResourceAllocator) -> Option<&'a BindGroup> {
        allocator.get_bindgroup(*self.binding)
    }
}

/// System which updates the MeshEntity binding component of render entity CornFields. \
/// Should run after extract and before prepare_buffer or prepare_bindgroup
fn update_mesh_entity_bindings(
    fields: Query<(&ExtractedCornField, &mut CornMeshEntityBinding), Without<InvalidCornField>>,
    allocator: ResMut<CornResourceAllocator>,
    mut mesh_uniforms: ResMut<CornMeshUniforms>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
){
    mesh_uniforms.clear();
    let allocator = allocator.into_inner();
    for (field, mut binding) in fields{
        let index = mesh_uniforms.push(MeshUniform::new(
            &field.mesh_transforms,
            0,
            MaterialBindGroupSlot(0),
            None,
            None,
            None,
            None,
            None,
        ));
        binding.update(allocator, index, field.mesh);
    }
    mesh_uniforms.write_buffer(&device, &queue);
}

pub fn install(app: &mut App){
    app.sub_app_mut(RenderApp)
        .init_gpu_resource::<CornMeshUniforms>()
        .add_systems(Render, update_mesh_entity_bindings.after(RenderSystems::ExtractCommands).before(RenderSystems::PrepareResources));
}
