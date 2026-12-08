//! CPU-only WESL compilation and Naga validation of the compute shaders.

fn compile(source: &str, flags: &[(&str, bool)]) {
    let root = wesl::syntax::ModulePath::from_path("/test.wesl");
    let mut resolver = wesl::resolver::VirtualResolver::new();
    resolver.add_module(root.clone(), source.into());
    resolver.add_module(
        wesl::syntax::ModulePath::from_path("/corn.wesl"),
        include_str!("../src/shaders/corn.wesl").into(),
    );
    let mut options = wesl::CompileOptions {
        imports: true,
        condcomp: true,
        lower: true,
        ..Default::default()
    };
    for &(key, value) in flags {
        options.features.flags.insert(key.into(), value.into());
    }
    let wgsl = wesl::compile(&root, &options, &resolver)
        .unwrap_or_else(|e| panic!("Compiling: {}, with: {:?}, failed: {}", source, flags, e))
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
        for image in [true, false] {
            compile(
                include_str!("../src/shaders/generate.wesl"),
                &[("HEXAGONAL", hex), ("IMAGE_CARVE", image)],
            );
        }
    }
    compile(include_str!("../src/shaders/cull.wesl"), &[]);
    compile(include_str!("../src/shaders/scan.wesl"), &[]);
}
