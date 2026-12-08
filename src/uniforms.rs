//! Code representations of Shaders and Shader Structs

use crate::{
    algorithms::generate::FieldBase,
    field::{LoadedFieldDescView},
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
    pub origin: Vec3,
    pub jitter: f32,
    pub step: Vec2,
    pub scale_range: Vec2,
    pub count: u32,
    pub width: u32,
    pub seed: u32,
    _padding: u32,
    pub image_origin: Vec2,
    pub image_scale: Vec2
}
impl GenerationUniform {
    pub fn new(view: &LoadedFieldDescView) -> Option<Self> {
        let count = view.approx_instances().expect("Validated during extract");
        let (dimensions, spacing, origin) = match FieldBase::from_field(view){
            FieldBase::Singleton => (UVec2::ONE, Vec2::ZERO, Vec2::ZERO),
            FieldBase::Rect { dimensions, origin, spacing } => (dimensions, spacing, origin),
            FieldBase::HexRect { origin, spacing, dimensions } => (dimensions, spacing, origin),
            FieldBase::Empty => panic!("An empty corn field cannot be generated on the GPU"),
            default => panic!("GPU Generation not supported for {:?}", default)
        };
        let (image_origin, image_scale) = match view.carve_image {
            Some(image) => {
                // Map grid endpoints to texel centers. A singleton axis samples
                // the image center without producing an infinite scale.
                let span = dimensions.saturating_sub(UVec2::ONE).as_vec2()*spacing;
                let texel = image.size_f32().recip();
                let axis = |span: f32, texel: f32| {
                    if span > 0.0 {(0.5*texel, (1.0-texel)/span)}
                    else {(0.5, 0.0)}
                };
                let (x, sx) = axis(span.x, texel.x);
                let (y, sy) = axis(span.y, texel.y);
                (Vec2::new(x, y), Vec2::new(sx, sy))
            },
            None => (Vec2::ZERO, Vec2::ZERO)
        };
        Some(Self{
            origin: view.field.center + Vec3::new(origin.x, 0.0, origin.y),
            jitter: view.field.jitter,
            step: spacing,
            scale_range: Vec2::new(view.field.scale_range.x, view.field.scale_range.y - view.field.scale_range.x),
            count: count as u32,
            width: dimensions.x,
            seed: view.field.seed,
            _padding: 0,
            image_origin, image_scale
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
    pub color: Vec4,
    pub roughness: f32,
    pub metallic: f32,
    pub reflectance: f32,
    pub _padding: f32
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
