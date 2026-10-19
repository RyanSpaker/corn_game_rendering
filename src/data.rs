//! Code representations of Shaders and Shader Structs

use bevy::{prelude::*, render::render_resource::ShaderType};
use bytemuck::{Pod, Zeroable};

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
