//! CPU-only WESL compilation and Naga validation, including every draw variant.
use bevy::render::render_resource::ShaderType;
use corn_game_rendering::data::{CullUniform, DrawFieldUniform, GenerationUniform, ScanUniform};

fn compile(source: &str, flags: &[(&str, bool)]) {
    let root = wesl::syntax::ModulePath::from_path("/corn.wesl");
    let mut resolver = wesl::VirtualResolver::new();
    resolver.add_module(root.clone(), source.into());
    let mut options = wesl::CompileOptions {
        imports: true,
        condcomp: true,
        lower: true,
        ..Default::default()
    };
    for &(key, value) in flags {
        options.features.flags.insert(key.into(), value.into());
    }
    let wgsl = wesl::compile(&root, &resolver, &wesl::EscapeMangler, &options)
        .unwrap()
        .to_string();
    let module = naga::front::wgsl::parse_str(&wgsl)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&wgsl)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("{error:#?}\n{wgsl}"));
}
#[test]
fn compute_shaders_validate() {
    for hex in [true, false] {
        compile(
            include_str!("../src/shaders/generate.wesl"),
            &[("HEXAGONAL", hex)],
        );
    }
    compile(include_str!("../src/shaders/cull.wesl"), &[]);
    compile(include_str!("../src/shaders/scan.wesl"), &[]);
}
#[test]
fn draw_bindings_and_vertex_formats_match_shader_contract() {
    use bevy::{
        pbr::MeshUniform,
        render::{
            mesh::MeshMetadata, render_resource::*, settings::WgpuLimits,
            storage_buffers_are_unsupported,
        },
    };
    use corn_game_rendering::data::shaders::{
        draw_instance_layout, draw_material_layout, draw_mesh_layout,
    };
    for limits in [
        WgpuLimits::default(),
        WgpuLimits::downlevel_webgl2_defaults(),
    ] {
        let metadata = if storage_buffers_are_unsupported(&limits) {
            binding_types::uniform_buffer_sized(
                false,
                BufferSize::new(size_of::<MeshMetadata>() as u64),
            )
        } else {
            binding_types::storage_buffer_read_only::<MeshMetadata>(false)
        };
        let base = BindGroupLayoutDescriptor::new(
            "mesh",
            &BindGroupLayoutEntries::with_indices(
                ShaderStages::VERTEX,
                (
                    (
                        0,
                        GpuArrayBuffer::<MeshUniform>::binding_layout(&limits)
                            .visibility(ShaderStages::VERTEX_FRAGMENT),
                    ),
                    (9, metadata),
                ),
            ),
        );
        let mesh = draw_mesh_layout(&base);
        assert_eq!(mesh.entries[0], base.entries[0]);
        assert_eq!(mesh.entries[1], base.entries[1]);
        assert_eq!(mesh.entries[2].binding, 10);
        assert_eq!(mesh.entries.len(), 3);
    }
    let material = draw_material_layout();
    assert_eq!(material.entries[0].binding, 0);
    let instances = draw_instance_layout();
    assert_eq!(instances.attributes[0].shader_location, 8);
    assert_eq!(instances.attributes[3].format, VertexFormat::Uint32);
    assert_eq!(instances.attributes[4].format, VertexFormat::Uint32);
}
#[test]
fn host_uniform_layouts_match_shaders() {
    assert_eq!(GenerationUniform::min_size().get(), 64);
    assert_eq!(CullUniform::min_size().get(), 208);
    assert_eq!(ScanUniform::min_size().get(), 16);
    assert_eq!(DrawFieldUniform::min_size().get(), 16);
    assert_eq!(size_of::<GenerationUniform>(), 64);
    assert_eq!(size_of::<CullUniform>(), 208);
    assert_eq!(size_of::<DrawFieldUniform>(), 16);
}
