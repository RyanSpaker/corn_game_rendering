//! Code representations of Shaders and Shader Structs

use bevy::{mesh::VertexFormat, prelude::*, render::render_resource::ShaderType};
use bytemuck::{Pod, Zeroable};
use crate::{algorithms::GenerationGrid, field::FieldDesc};

/// shader type holding generation information
#[repr(C)]
#[derive(Clone, Default, Copy, Pod, Zeroable, Debug, ShaderType)]
pub struct GenerationUniform {
    pub dimensions: UVec4,
    pub spacing_jitter: Vec4,
    pub scale_range: Vec4,
    pub origin: Vec4,
}
impl GenerationUniform {
    pub fn new(desc: &FieldDesc) -> Self {
        let grid = GenerationGrid::new(desc).expect("validated during preparation");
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
pub struct CornData {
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
impl CornData {
    pub const BYTES: u64 = 32;
    pub const ATTRIBUTES: [(VertexFormat, u64); 5] = [
        (VertexFormat::Float32x3, 0),
        (VertexFormat::Float32, 12),
        (VertexFormat::Float32x2, 16),
        (VertexFormat::Float32, 24),
        (VertexFormat::Float32, 28)
    ];
}

#[derive(Default, Clone, Copy, Pod, Zeroable, Debug, PartialEq, Reflect)]
#[repr(C)]
pub struct CornData16 {
    pub offset: UVec2,
    pub scale: u16,    // Read as an f16 in shaders
    pub rotation: u16, // Stored as f16 in shaders but casted to u32 before use
    pub flags: u32,
}
impl CornData16 {
    pub const BYTES: u64 = 16;
}

#[derive(Default, Clone, Copy, Pod, Zeroable, Debug, PartialEq, Reflect)]
#[repr(C)]
pub struct CornData8 {
    pub offset: u32,         // two tightly packed u16's
    pub scale: u16,          // Read as an f16 in shaders
    pub rotation_flags: u16, // Stored as an f16 in shaders but casted as two packed u8's, one for rotation index and one for flags
}
impl CornData8 {
    pub const BYTES: u64 = 8;
}

#[derive(Default, Clone, Copy, Pod, Zeroable, Debug, ShaderType, PartialEq, Reflect)]
#[repr(C)]
pub struct CornData4 {
    // Read as packed u24 for linearized offset, u3 for 8 scale sizes, u4 for 16 rotations, and a single bit for enabled/disabled,
    pub data: u32,
}
impl CornData4 {
    pub const BYTES: u64 = 4;
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable, ShaderType)]
pub struct CornIndirect {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable, ShaderType)]
pub struct CornMaterialUniform {
    color: Vec4,
}

/// Per-view classification parameters. Radius includes the field transform's stretch.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, ShaderType)]
pub struct CullUniform {
    pub world_from_field: Mat4,
    pub planes: [Vec4; 6],
    pub camera_radius: Vec4,
    pub dimensions: UVec4,
    pub mesh_offsets: UVec4,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, ShaderType)]
pub struct ScanUniform {
    pub dimensions: UVec4,
}

/// Mesh array index followed by the vertex generator's parameters.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, ShaderType)]
pub struct DrawFieldUniform {
    pub mesh_index: UVec4,
    pub generation: GenerationUniform,
}
impl From<LinearRgba> for CornMaterialUniform {
    fn from(value: LinearRgba) -> Self {
        Self {
            color: value.to_vec4(),
        }
    }
}
impl CornMaterialUniform {
    pub fn to_bytes(self) -> Vec<u8> {
        bytemuck::bytes_of(&self.color).to_vec()
    }
}

/// Shader descriptions shared by allocation and pipeline specialization.
pub mod shaders {
    use bevy::{
        asset::{AssetPath, embedded_path}, mesh::{MeshVertexAttribute, MeshVertexBufferLayoutRef, MissingVertexAttributeError, VertexAttributeDescriptor, VertexBufferLayout}, prelude::*, render::render_resource::*, shader::ShaderDefVal,
    };
    use crate::data::CornData;

    #[derive(Debug, Clone, Copy)]
    pub enum ShaderDefs {
        Generate { hexagonal: bool },
        Cull,
        Scan,
        Draw { lod_debug: bool, vertex_generate: bool, instance_debug: bool },
    }
    impl From<ShaderDefs> for Vec<ShaderDefVal> {
        fn from(value: ShaderDefs) -> Self {
            match value {
                ShaderDefs::Generate { hexagonal } => {
                    vec![ShaderDefVal::Bool("HEXAGONAL".into(), hexagonal)]
                }
                ShaderDefs::Draw { lod_debug, vertex_generate, instance_debug } => {
                    vec![
                        ShaderDefVal::Bool("DEBUG_LOD_COLORS".into(), lod_debug),
                        ShaderDefVal::Bool("VERTEX_GENERATION".into(), vertex_generate),
                        ShaderDefVal::Bool("DEBUG_INSTANCE_COLORS".into(), instance_debug)
                    ]
                }
                _ => vec![],
            }
        }
    }
    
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
                Self::StorageRW(hdo, mbs) => (*hdo, if *mbs==0 {None} else {BufferSize::new(*mbs)})
            };
            BindGroupLayoutEntry { binding, visibility, count: None, ty: match self {
                Self::Uniform(_, _) => {BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset, min_binding_size }}
                Self::StorageRW(_, _) => {BindingType::Buffer { ty: BufferBindingType::Storage { read_only: false }, has_dynamic_offset, min_binding_size }}
                Self::StorageRO(_, _) => {BindingType::Buffer { ty: BufferBindingType::Storage { read_only: true }, has_dynamic_offset, min_binding_size }}
            }}
        }
    }
    fn to_layout_desc(name: &'static str, visibility: ShaderStages, entries: &[BindingTypes]) -> BindGroupLayoutDescriptor{
        BindGroupLayoutDescriptor{
            label: format!("{}::layout", name).into(),
            entries: entries.iter().enumerate().map(|(i, entry)| {
                entry.to_entry(i as u32, visibility)
            }).collect()
        }
    }

    pub struct ComputeShaderDesc<const BINDINGS: usize, const COMPUTE_PASSES: usize = 1> {
        pub name: &'static str,
        pub path: &'static str,
        entries: [BindingTypes; BINDINGS],
        compute_pipelines: [(&'static str, bool); COMPUTE_PASSES], 
    }
    impl<const M: usize, const N: usize> ComputeShaderDesc<M, N> {
        pub fn get_layout_desc(&self) -> BindGroupLayoutDescriptor {
            to_layout_desc(
                self.name, 
                ShaderStages::COMPUTE,
                &self.entries
            )
        }
        pub fn get_bindgroup_layout(&self, cache: &PipelineCache) -> BindGroupLayout {
            cache.get_bind_group_layout(&self.get_layout_desc())
        }
        pub fn get_compute_pipelines(
            &self,
            cache: &PipelineCache,
            server: &AssetServer,
            defs: Vec<ShaderDefVal>,
        ) -> [CachedComputePipelineId; N] {
            let shader: Handle<Shader> = server
                .load(AssetPath::from_path_buf(embedded_path!(self.path)).with_source("embedded"));
            self.compute_pipelines.map(|(entry, zero)| {
                cache.queue_compute_pipeline(ComputePipelineDescriptor {
                    label: Some(format!("{}::{entry}", self.name).into()),
                    layout: vec![self.get_layout_desc()],
                    shader: shader.clone(),
                    shader_defs: defs.clone(),
                    entry_point: Some(entry.into()),
                    zero_initialize_workgroup_memory: zero,
                    ..default()
                })
            })
        }
    }
    
    pub const GENERATE_SHADER: ComputeShaderDesc<2> = ComputeShaderDesc {
        name: "corn_generate",
        path: "shaders/generate.wesl",
        entries: [
            BindingTypes::Uniform(false, 64),
            BindingTypes::StorageRW(false, 32)
        ],
        compute_pipelines: [("generate", false)],
    };

    pub const CULL_SHADER: ComputeShaderDesc<9, 3> = ComputeShaderDesc {
        name: "corn_cull",
        path: "shaders/cull.wesl",
        entries: [
            BindingTypes::Uniform(false, 208),
            BindingTypes::StorageRO(false, 32),
            BindingTypes::StorageRW(false, 8),
            BindingTypes::StorageRW(false, 4),
            BindingTypes::StorageRW(false, 4),
            BindingTypes::StorageRW(false, 4),
            BindingTypes::StorageRW(false, 20),
            BindingTypes::StorageRW(false, 32),
            BindingTypes::StorageRO(false, 4),
        ],
        compute_pipelines: [("vote", true), ("finalize", false), ("compact", false)],
    };

    pub const SCAN_SHADER: ComputeShaderDesc<3> = ComputeShaderDesc {
        name: "corn_scan",
        path: "shaders/scan.wesl",
        entries: [
            BindingTypes::Uniform(false, 16), 
            BindingTypes::StorageRW(false, 4), 
            BindingTypes::StorageRW(false, 4)
        ],
        compute_pipelines: [("scan", true)],
    };

    pub struct RenderShaderDesc<const BINDINGS: usize, const V: usize, const I: usize> {
        pub name: &'static str,
        pub path: &'static str,
        material_entries: fn(ShaderDefs)->Vec<BindingTypes>,
        /// List of vertex buffer attributes, Assumed to use first V locations
        vertex_layout: [MeshVertexAttribute; V],
        /// Format, offset for instance buffer attributes, assumed to use locations V..V+I
        instance_layout: [(VertexFormat, u64); I]
    }
    impl<const B: usize, const V: usize, const I: usize> RenderShaderDesc<B, V, I> {
        pub fn get_material_layout_desc(&self, defs: ShaderDefs) -> BindGroupLayoutDescriptor {
            to_layout_desc(
                self.name, 
                ShaderStages::VERTEX_FRAGMENT,
                &(self.material_entries)(defs)
            )
        }
        pub fn get_mesh_buffer_layout(&self, layout_ref: &MeshVertexBufferLayoutRef) -> Result<VertexBufferLayout, MissingVertexAttributeError>{
            let layouts: Vec<VertexAttributeDescriptor> = self.vertex_layout.iter()
                .enumerate()
                .map(|(i, attr)| attr.at_shader_location(i as u32)).collect();
            layout_ref.0.get_layout(&layouts)
        }
        pub fn get_instance_buffer_layout(&self) -> VertexBufferLayout{
            VertexBufferLayout{
                array_stride: CornData::BYTES,
                step_mode: VertexStepMode::Instance,
                attributes: CornData::ATTRIBUTES.iter()
                    .copied()
                    .enumerate()
                    .map(|(i, (format, offset))| VertexAttribute { 
                        format, offset, shader_location: i as u32
                    })
                    .collect()
            }
        }
        pub fn get_render_pipeline_desc(
            &self,
            view_layout: BindGroupLayoutDescriptor,
            mesh_layout: BindGroupLayoutDescriptor,
            mesh_buffer_layout: VertexBufferLayout,
            shader: Handle<Shader>,
            defs: ShaderDefs,
            primitive: PrimitiveState,
            target: ColorTargetState,
            multisample: MultisampleState,
            depth_stencil: Option<DepthStencilState>
        ) -> RenderPipelineDescriptor {
            RenderPipelineDescriptor { 
                label: Some(format!("{}::draw", self.name).into()), 
                layout: vec![
                    view_layout, // view layout
                    self.get_material_layout_desc(defs), // material layout
                    mesh_layout, // mesh layout
                ], 
                vertex: VertexState { 
                    shader: shader.clone(), 
                    shader_defs: defs.into(), 
                    entry_point: None, 
                    buffers: vec![
                        mesh_buffer_layout,
                        self.get_instance_buffer_layout()
                    ]
                }, 
                primitive,
                depth_stencil, 
                multisample, 
                fragment: Some(FragmentState { 
                    shader, 
                    shader_defs: defs.into(), 
                    entry_point: None, 
                    targets: vec![Some(target)] 
                }), 
                zero_initialize_workgroup_memory: false,
                ..default()
            }
        }
    }

    pub const DRAW_SHADER: RenderShaderDesc<1, 1, 5> = RenderShaderDesc {
        name: "corn_material",
        path: "shaders/draw.wesl",
        material_entries: |_| {
            vec![BindingTypes::Uniform(false, 16)]
        },
        vertex_layout: [Mesh::ATTRIBUTE_POSITION],
        instance_layout: CornData::ATTRIBUTES
    };
}
