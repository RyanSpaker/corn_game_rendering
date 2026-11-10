//! Code representations of Shaders and Shader Structs

use bevy::{prelude::*, render::render_resource::ShaderType};
use bytemuck::{Pod, Zeroable};

use crate::{algorithms::GenerationGrid, field::FieldDesc, pipeline::CornLayout};

/// shader type holding generation information
#[repr(C)]
#[derive(Clone, Default, Copy, Pod, Zeroable)]
pub struct GenerationUniform {
    dimensions: UVec4,
    spacing_jitter: Vec4,
    scale_range: Vec4,
    origin: Vec4,
}
impl GenerationUniform {
    pub fn new(desc: &FieldDesc, layout: &CornLayout) -> Self {
        let grid = GenerationGrid::new(desc, layout).expect("validated during extraction");
        Self {
            dimensions: UVec4::new(grid.columns, grid.odd_columns, grid.count, desc.seed),
            spacing_jitter: Vec4::new(grid.spacing.x, grid.spacing.y, desc.jitter, 0.),
            scale_range: Vec4::new(desc.scale_range.x, desc.scale_range.y, 0., 0.),
            origin: grid.origin.extend(0.),
        }
    }
}

/// Struct representing the Per Corn Stalk data on  the GPU
#[derive(Default, Clone, Copy, Pod, Zeroable, Debug, ShaderType, PartialEq, Reflect)]
#[repr(C)]
pub struct CornData{
    /// Offset from the origin for this piece of corn.
    pub offset: Vec3,
    /// Scale of this corn stalk
    pub scale: f32,
    /// Rotation of this corn stalk in the form <sin(theta), cos(theta)>
    pub rotation: Vec2,
    /// an id, not used by most corn fields, but can be used to signify special traits
    pub uuid: u32,
    /// whether or not the corn piece should be rendered
    pub enabled: u32,
}
impl CornData{
    pub const BYTES: u64 = 32;
}

#[derive(Default, Clone, Copy, Pod, Zeroable, Debug, PartialEq, Reflect)]
#[repr(C)]
pub struct CornData16{
    pub offset: UVec2,
    pub scale: u16, // Read as an f16 in shaders
    pub rotation: u16, // Stored as f16 in shaders but casted to u32 before use
    pub flags: u32
}
impl CornData16{
    pub const BYTES: u64 = 16;
}

#[derive(Default, Clone, Copy, Pod, Zeroable, Debug, PartialEq, Reflect)]
#[repr(C)]
pub struct CornData8{
    pub offset: u32, // two tightly packed u16's
    pub scale: u16, // Read as an f16 in shaders
    pub rotation_flags: u16 // Stored as an f16 in shaders but casted as two packed u8's, one for rotation index and one for flags
}
impl CornData8{
    pub const BYTES: u64 = 8;
}

#[derive(Default, Clone, Copy, Pod, Zeroable, Debug, ShaderType, PartialEq, Reflect)]
#[repr(C)]
pub struct CornData4{
    // Read as packed u24 for linearized offset, u3 for 8 scale sizes, u4 for 16 rotations, and a single bit for enabled/disabled, 
    pub data: u32
}
impl CornData4{
    pub const BYTES: u64 = 4;
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CornIndirect {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CornMaterialUniform{
    color: Vec4
}
impl From<LinearRgba> for CornMaterialUniform{
    fn from(value: LinearRgba) -> Self {
        Self{color: value.to_vec4()}
    }
}
impl CornMaterialUniform{
    pub fn to_bytes(self) -> Vec<u8>{
        bytemuck::cast_vec(vec![self.color])
    }
}

pub mod shaders{
    use std::num::NonZero;

    use bevy::{
        asset::embedded_path, material::descriptor::*, mesh::{MeshVertexBufferLayoutRef, VertexBufferLayout, VertexFormat}, prelude::*, render::render_resource::*, shader::ShaderDefVal
    };

    enum BindingTypes{
        Uniform(bool, u64),
        StorageRW(bool, u64),
        StorageRO(bool, u64),
    }
    impl BindingTypes{
        pub fn to_entry(&self, binding: u32, visibility: ShaderStages) -> BindGroupLayoutEntry{
            let (has_dynamic_offset, min_binding_size) = match self {
                Self::Uniform(hdo, mbs) |
                Self::StorageRO(hdo, mbs) |
                Self::StorageRW(hdo, mbs) => (*hdo, if *mbs==0 {None} else {Some(NonZero::new(*mbs).unwrap())})
            };
            BindGroupLayoutEntry { binding, visibility, count: None, ty: match self {
                Self::Uniform(_, _) => {BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset, min_binding_size }}
                Self::StorageRW(_, _) => {BindingType::Buffer { ty: BufferBindingType::Storage { read_only: false }, has_dynamic_offset, min_binding_size }}
                Self::StorageRO(_, _) => {BindingType::Buffer { ty: BufferBindingType::Storage { read_only: true }, has_dynamic_offset, min_binding_size }}
            }}
        }
    }
    fn to_layout_desc<const N: usize>(name: &'static str, visibility: ShaderStages, entries: &[BindingTypes; N]) -> BindGroupLayoutDescriptor{
        BindGroupLayoutDescriptor{
            label: format!("{}::layout", name).into(),
            entries: entries.iter().enumerate().map(|(i, entry)| {
                entry.to_entry(i as u32, visibility)
            }).collect()
        }
    }

    /// Enum representing all of the ShaderDefValues available for each shader
    #[derive(Debug, Clone, Copy)]
    pub enum ShaderDefs{
        Generate{hexagonal: bool},
        Cull, Scan,
        Draw{debug: bool}
    }
    impl Into<Vec<ShaderDefVal>> for ShaderDefs{
        fn into(self) -> Vec<ShaderDefVal> {
            match self{
                Self::Generate { hexagonal } if hexagonal => vec!["HEXAGONAL".into()],
                Self::Draw { debug } if debug => vec!["DEBUG_LOD_COLORS".into()],
                _ => vec![]
            }
        }
    }

    pub struct ShaderDesc<const M: usize, const N: usize = 1>{
        name: &'static str,
        /// List of (entry point, zero init workspace). one for each pipeline compiled from a shader
        compute_pipelines: [(&'static str, bool); N],
        path: &'static str,
        layout_entries: [BindingTypes; M],
        immediate_size: u32,
        stages: ShaderStages
    }
    impl<const M: usize, const N: usize> ShaderDesc<M, N>{
        pub fn get_layout_desc(&self) -> BindGroupLayoutDescriptor{
            to_layout_desc(self.name, self.stages, &self.layout_entries)
        }
        pub fn get_bindgroup_layout(&self, cache: &PipelineCache) -> BindGroupLayout{
            cache.get_bind_group_layout(&self.get_layout_desc())
        }
        pub fn get_compute_pipelines(&self, cache: &PipelineCache, asset_server: &AssetServer, shader_defs: Vec<ShaderDefVal>) -> [CachedComputePipelineId; N]{
            let shader = asset_server.load(embedded_path!(self.path));
            self.compute_pipelines.map(|(entry, zero_init)| {
                cache.queue_compute_pipeline(ComputePipelineDescriptor { 
                    label: Some(format!("{}::{entry}::pipeline", self.name).into()), 
                    layout: vec![self.get_layout_desc()], 
                    immediate_size: self.immediate_size, 
                    shader: shader.clone(), 
                    shader_defs: shader_defs.clone(), 
                    entry_point: Some(entry.into()), 
                    zero_initialize_workgroup_memory: zero_init 
                })
            })
        }
    }

    pub const GENERATE_SHADER: ShaderDesc<2> = ShaderDesc{
        name: "corn_generate",
        compute_pipelines: [("generate", false)],
        path: "shaders/generate.wgsl",
        layout_entries: [BindingTypes::Uniform(false, 64), BindingTypes::StorageRW(false, 32)],
        immediate_size: 0,
        stages: ShaderStages::COMPUTE
    };

    pub const CULL_SHADER: ShaderDesc<9, 3> = ShaderDesc{
        name: "corn_cull",
        compute_pipelines: [("vote", true), ("finalize", false), ("compact", false)],
        path: "shaders/cull.wgsl",
        layout_entries: [
            BindingTypes::Uniform(false, 208), 
            BindingTypes::StorageRO(false, 32), 
            BindingTypes::StorageRW(false, 8), 
            BindingTypes::StorageRW(false, 4), 
            BindingTypes::StorageRW(false, 4), 
            BindingTypes::StorageRW(false, 4), 
            BindingTypes::StorageRW(false, 20), 
            BindingTypes::StorageRW(false, 32), 
            BindingTypes::StorageRO(false, 8)
        ],
        immediate_size: 0,
        stages: ShaderStages::COMPUTE
    };

    pub const SCAN_SHADER: ShaderDesc<3> = ShaderDesc{
        name: "corn_scan",
        compute_pipelines: [("scan", true)],
        path: "shaders/scan.wgsl",
        layout_entries: [BindingTypes::Uniform(false, 16), BindingTypes::StorageRW(false, 4), BindingTypes::StorageRW(false, 4)],
        immediate_size: 0,
        stages: ShaderStages::COMPUTE
    };

    pub const DRAW_SHADER: ShaderDesc<1, 0> = ShaderDesc{
        name: "corn_draw",
        compute_pipelines: [],
        path: "shaders/draw.wgsl",
        layout_entries: [BindingTypes::Uniform(false, 80)],
        immediate_size: 0,
        stages: ShaderStages::VERTEX_FRAGMENT
    };
    pub const DRAW_VIEW_LAYOUT: [BindingTypes; 1] = [BindingTypes::Uniform(true, 64)];
    
    pub fn get_draw_vertex_layout(mesh_layout: &MeshVertexBufferLayoutRef) -> Result<VertexBufferLayout, SpecializedMeshPipelineError>{
       Ok(mesh_layout.0.get_layout(&[Mesh::ATTRIBUTE_POSITION.at_shader_location(0)])?)
    }
    pub fn get_draw_resources(
        cache: &PipelineCache,
        asset_server: &AssetServer
    ) -> (BindGroupLayout, Handle<Shader>){
        let shader = asset_server.load(embedded_path!(DRAW_SHADER.path));
        let layout = cache.get_bind_group_layout(&DRAW_SHADER.get_layout_desc());
        (layout, shader)
    }
    pub fn get_draw_pipeline_desc(
        shader: Handle<Shader>,
        shader_defs: Vec<ShaderDefVal>,
        vertex_layout: VertexBufferLayout,
        primitive: PrimitiveState,
        depth_stencil: Option<DepthStencilState>,
        multisample: MultisampleState,
        target: ColorTargetState
    ) -> RenderPipelineDescriptor{
        let instances = VertexBufferLayout {
            array_stride: crate::data::CornData::BYTES,
            step_mode: VertexStepMode::Instance,
            attributes: vec![
                VertexAttribute {
                    format: VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 1,
                },
                VertexAttribute {
                    format: VertexFormat::Float32,
                    offset: 12,
                    shader_location: 2,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x2,
                    offset: 16,
                    shader_location: 3,
                },
                VertexAttribute {
                    format: VertexFormat::Uint32,
                    offset: 24,
                    shader_location: 4,
                },
                VertexAttribute {
                    format: VertexFormat::Uint32,
                    offset: 28,
                    shader_location: 5,
                },
            ],
        };
        RenderPipelineDescriptor { 
            label: Some(format!("{}::pipeline", DRAW_SHADER.name).into()), 
            layout: vec![DRAW_SHADER.get_layout_desc()], 
            immediate_size: DRAW_SHADER.immediate_size, 
            vertex: VertexState { 
                shader: shader.clone(), 
                shader_defs: shader_defs.clone(), 
                entry_point: None, 
                buffers: vec![vertex_layout, instances] 
            }, 
            primitive, 
            depth_stencil,
            multisample, 
            fragment: Some(FragmentState{
                shader: shader.clone(), shader_defs: shader_defs.clone(), entry_point: None, targets: vec![Some(target)]
            }), 
            zero_initialize_workgroup_memory: false 
        }
    }

}
