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
fn draw_variants_validate() {
    // The integration tests use Bevy's complete shader declarations via the
    // bridge. This fixture isolates draw logic and both GPU-array binding modes.
    for binding in [
        "@group(1) @binding(0) var<storage, read> meshes: array<Mesh>;",
        "@group(1) @binding(0) var<uniform> meshes: array<Mesh, 64>;",
    ] {
        let source = format!(
            "struct Mesh {{ world_from_local: mat3x4<f32> }}\nstruct View {{ clip_from_world: mat4x4<f32> }}\n{binding}\n{}",
            include_str!("../src/shaders/draw.wesl")
        );
        for debug in [true, false] {
            for generation in [true, false] {
                compile(
                    &source,
                    &[
                        ("DEBUG_LOD_COLORS", debug),
                        ("VERTEX_GENERATION", generation),
                    ],
                );
            }
        }
    }
}
#[test]
fn host_uniform_layouts_match_shaders() {
    assert_eq!(GenerationUniform::min_size().get(), 64);
    assert_eq!(CullUniform::min_size().get(), 208);
    assert_eq!(ScanUniform::min_size().get(), 16);
    assert_eq!(DrawFieldUniform::min_size().get(), 80);
    assert_eq!(size_of::<GenerationUniform>(), 64);
    assert_eq!(size_of::<CullUniform>(), 208);
    assert_eq!(size_of::<DrawFieldUniform>(), 80);
}
