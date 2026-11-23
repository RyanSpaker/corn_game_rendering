//! Code representations of Shaders and Shader Structs

use crate::{
    algorithms::generate::FieldBase,
    field::{FieldDesc, LoadedFieldDescView},
};
use bevy::{mesh::VertexFormat, prelude::*, render::render_resource::ShaderType};
use bytemuck::{Pod, Zeroable};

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
    pub const BYTES: u64 = size_of::<Self>() as u64;

    pub fn attributes() -> &'static [VertexFormat] {
        &[
            VertexFormat::Float32x3,
            VertexFormat::Float32,
            VertexFormat::Float32x2,
            VertexFormat::Uint32,
            VertexFormat::Uint32,
        ]
    }

    pub fn attributes_16() -> &'static [(VertexFormat, u64)] {
        &[
            (VertexFormat::Uint32x2, 0),
            (VertexFormat::Float16, 8),
            (VertexFormat::Float16, 10),
            (VertexFormat::Uint32, 12),
        ]
    }

    pub fn attributes_8() -> &'static [(VertexFormat, u64)] {
        &[
            (VertexFormat::Uint32, 0), // x,z offset u16's
            (VertexFormat::Uint32, 4), // scale, rotation u16's
        ]
    }

    pub fn attributes_4() -> &'static [(VertexFormat, u64)] {
        &[
            // Read as packed u24 for linearized offset, u3 for 8 scale sizes, u4 for 16 rotations, and a single bit for enabled/disabled
            (VertexFormat::Uint32, 0),
        ]
    }
}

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
    pub fn new(desc: &FieldDesc, images: &Assets<Image>) -> Option<Self> {
        // Adapter for the existing rectangular-field shader ABI. New CPU
        // shapes/carvers must not be routed here until shaders support them.
        let view = LoadedFieldDescView::new(desc, images)?;
        let count = view
            .approx_instances()
            .expect("validated during preparation");
        let (columns, odd_columns, spacing, origin) = match FieldBase::from_field(&view) {
            FieldBase::Empty => (0, 0, Vec2::ZERO, Vec2::ZERO),
            FieldBase::Singleton => (1, 1, Vec2::ZERO, Vec2::ZERO),
            FieldBase::Rect {
                origin,
                spacing,
                dimensions,
            } => (dimensions.x, dimensions.x, spacing, origin),
            FieldBase::HexRect {
                origin,
                spacing,
                dimensions,
            } => {
                // FieldBase stores a checkerboard with half-column spacing;
                // the shader stores alternating full-spacing row lengths.
                (
                    dimensions.x.div_ceil(2),
                    dimensions.x / 2,
                    Vec2::splat(spacing.x * 2.0),
                    origin,
                )
            }
            _ => unreachable!("FieldDesc currently only produces rectangular field bases"),
        };
        Some(Self {
            dimensions: UVec4::new(columns, odd_columns, count, desc.seed),
            spacing_jitter: Vec4::new(spacing.x, spacing.y, desc.jitter, 0.),
            scale_range: Vec4::new(desc.scale_range.x, desc.scale_range.y, 0., 0.),
            origin: (desc.center + Vec3::new(origin.x, 0.0, origin.y)).extend(0.0),
        })
    }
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

/// Index of the field transform in the corn mesh uniform array.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, ShaderType)]
pub struct DrawFieldUniform {
    pub mesh_index: UVec4,
}
