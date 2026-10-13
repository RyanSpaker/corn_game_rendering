# Instanced corn — stage one

Bevy 0.19.1 renderer for finite, pregenerated rectangular and hexagonal corn
fields. One field entity owns a persistent 32-byte-per-stalk buffer; GPU
vote/scan compaction culls and groups it independently for each 3D camera. The
unified LOD mesh is drawn with indexed instancing. Generation, scan, and drawing
run in that order in the same render frame once assets and pipelines are ready.

## Run

```sh
cargo run --example corn_fields
cargo run --example corn_benchmark -- --side=1024 --hex
cargo run --example corn_benchmark -- --side=256 --cpu
cargo run --example corn_benchmark -- --individual
```

These examples create a small three-LOD stalk model in code and need no files in
`assets`. In `corn_fields`, I opens the inspector, C switches CPU/Auto, and L
switches LOD colors. The inspector exposes the field components, pipeline and
material assets, transforms, and `CornRenderSettings`. The benchmark's P key
switches corn performance recording; Bevy's frame diagnostics remain enabled.
The older `corn_model_load` example uses your local `assets/corn.glb`.

## Main-world API

```rust,no_run,standalone_crate
use bevy::prelude::*;
use corn_game_rendering::prelude::*;

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, CornRenderingPlugin))
        .add_systems(Startup, setup)
        .run();
}

fn setup(
    mut commands: Commands,
    server: Res<AssetServer>,
    mut configs: ResMut<Assets<CornPipelineConfig>>,
    mut materials: ResMut<Assets<CornMaterial>>,
) {
    let config = configs.add(CornPipelineConfig {
        layout: CornLayout::Hexagonal,
        ..default()
    });
    let material = materials.add(CornMaterial {
        lod_distances: vec![15.0, 40.0, 100.0],
        ..default()
    });
    commands.spawn(CornFieldBundle::new(
        CornField { columns: 256, rows: 256, seed: 42, ..default() },
        server.load("corn.glb"),
        config,
        material,
    ));
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(20.0, 8.0, 40.0)
            .looking_at(Vec3::ZERO, Vec3::Y),
    ));
}
```

Install `CornAssetPlugin::with_default_model(...)` before `CornRenderingPlugin`
if using `DefaultCornModel`; otherwise the rendering plugin adds the model loader
itself. Fields do not need `Mesh3d`, a standard material, or entities for each
stalk. `CornField` supplies required transform and visibility components.
`CornFieldBundle.transform` positions the whole field. Parent transforms,
visibility, and `RenderLayers` work normally. The grid starts at local (0,0,0).

`CornPipelineConfig` owns layout and backend/draw strategy; it can be shared by
many fields. `CornMaterial` owns color, world-space LOD transition distances,
maximum draw distance, frustum culling, and LOD debug coloring. `CornField` owns
rows, columns, spacing, seed, jitter, and scale range. Changes to generation
parameters regenerate the persistent data. Transform, camera, and material
changes update culling/drawing without regenerating stalks. Asset handle changes,
LOD-count changes, field resizing, removals, and camera removals are handled.

Rectangular spacing is X/Z row spacing. Hexagonal placement offsets odd rows by
half the X spacing and multiplies Z spacing by sqrt(3)/2; with equal spacing this
forms a triangular lattice (hexagonal neighborhoods). Jitter is a fraction of
spacing, constrained to [0,1]. Generation uses a reproducible integer hash and
independent random values for position, scale, and Y rotation.

### LOD policy and bounds

For N mesh LODs, N-1 material transition distances are used. Invalid/nonpositive
values are discarded; valid entries are sorted and deduplicated. Excess entries
are ignored. Missing entries double the last transition, starting at 20 units
when none is supplied. At a transition, the next LOD is selected. The final LOD
extends to `max_distance` (zero disables distance culling). An empty grid draws
nothing. Invalid dimensions/parameters, malformed LOD ranges, and allocation or
dispatch limits produce a deduplicated warning and skip the field.

Culling tests a conservative sphere about each stalk origin, computed from the
unified mesh's bounding box and enlarged for stalk scale and the field's world
transform, including nonuniform scale and shear. Frustum planes use Bevy's
reverse-Z, 0..1 clip volume and support an infinite far plane. Distances are
measured in world units. Mesh assets must retain `RenderAssetUsages::MAIN_WORLD`
for bounds extraction (the supplied loader and examples do).

## Render integration

The shaders are embedded in the crate, so no shader file installation is needed.
The implementation uses Bevy 0.19's rendering schedules:

1. `ExtractSchedule` resolves field handles and visibility into a render-world
   snapshot. Models use the existing `PreparedCornAsset` render asset.
2. `RenderSystems::PrepareBindGroups` validates sizes, reuses buffers, updates
   uniforms, and specializes drawing for the target's mesh layout, format, and
   MSAA sample count. Per-field generation buffers and per-field/per-view scan
   buffers are allocated directly, without a deferred-command frame delay.
3. The root `RenderGraph` runs corn compute before `camera_driver`. Generation
   runs only for new/edited fields. Each view copies the model's indirect
   template, votes with frustum and distance tests, performs a hierarchical
   exclusive scan, writes LOD counts/base instances and current mesh allocator
   offsets, then scatters the instances in stable LOD order.
4. The `Core3d` corn pass runs between the main opaque and transparent passes,
   sharing the camera's color/depth attachments, viewport, reverse-Z depth test,
   and MSAA configuration. It therefore participates in depth occlusion and
   subsequent tonemapping/postprocessing.

Scan blocks contain 128 items. The first pass stores an exclusive local prefix
for each visible instance and one count per LOD/block. Each higher level scans
block sums until a single block remains, then propagates prefixes back down.
There is no fixed limit on the number of hierarchy levels or mesh LODs beyond
device limits. GPU counts remain on the GPU for rendering.

`CornDrawMode::MultiDraw` calls `multi_draw_indexed_indirect` over all LODs; wgpu
can emulate this with individual indirect draws when native multi-draw is
unavailable. `IndividualIndirect` explicitly loops over the LOD commands for
comparisons. `CornBackend::Auto` and `Gpu` prefer GPU execution when the device
supports compute, indirect execution, `INDIRECT_FIRST_INSTANCE`, and eight
storage buffers per compute stage. Otherwise both select the CPU fallback.
`Cpu` forces deterministic CPU generation/culling and direct indexed instancing.
WebGL's lack of base instance is handled by rebinding the LOD's instance slice.
Bevy's mesh allocator handles devices that lack base vertex.

## Browser and native targets

Native rendering uses Bevy/wgpu on Windows, macOS and Linux. WebGPU selects the
GPU path where the required device features are enabled; WebGL2 selects the CPU
path because it has no compute or indirect execution. The same field/material
API and draw shader serve both paths. CPU culling is substantially slower for
large fields, so reduce the field size, draw distance and LOD quality on WebGL.

Disable dynamic linking for wasm (or static native builds):

```sh
CARGO_PROFILE_DEV_CODEGEN_BACKEND=llvm cargo check --lib \
  --target wasm32-unknown-unknown --no-default-features --features webgl
CARGO_PROFILE_DEV_CODEGEN_BACKEND=llvm cargo check --lib \
  --target wasm32-unknown-unknown --no-default-features --features webgpu
CARGO_PROFILE_DEV_CODEGEN_BACKEND=llvm cargo build --example corn_fields \
  --target wasm32-unknown-unknown --no-default-features --features webgpu
```

Use your usual Bevy wasm packaging/HTTP serving workflow for browser execution.
Select one browser backend per build; Bevy's WebGPU feature takes precedence
when both are enabled. The LLVM override avoids the repository's native-only
Cranelift development backend. The flake supplies the native driver libraries.

## Performance recording and budgets

`CornRenderSettings.performance_logging` defaults to false. When enabled, the
renderer records `corn/generate`, `corn/vote`, `corn/scan`, `corn/compact`, and
`corn/draw` pass timing through Bevy's `RenderDiagnosticsPlugin`. The
`DiagnosticsStore` receives CPU timings and GPU timings/statistics when supported
by the backend/features. Per-field, per-camera, per-LOD visible counts are copied
asynchronously into diagnostics; drawing never waits for a count readback.
`LogDiagnosticsPlugin` can print these diagnostic values.

At `log_interval_frames` (default 120), corn also logs field/view counts, source
instance counts, allocated GPU bytes and CPU preparation time. The
`max_instances_per_field` budget defaults to four million and is independently
checked against enabled device buffer, storage binding, and compute dispatch
limits. Lowering it releases fields above the new budget. Changing it back lets
them render again. Additional cameras each need a full compacted buffer plus
scan scratch; source instances are shared. The compacted stream is also 32 bytes
per stalk. Variable packing, animation, lighting/shadows, textures, deferred
shading, billboards and other roadmap stages are intentionally left for later.

## Validation

```sh
cargo check --all-targets
cargo test --all-targets
cargo test --doc
# Requires a GPU adapter (a Vulkan software adapter is sufficient):
cargo test --lib headless_pipeline -- --ignored --nocapture
```

The regular suite includes a tracked GLB fixture, reference generation and
culling tests, deterministic jitter/scale, empty/invalid grids, transition
normalization, boundary distances, stable grouping, transforms, disabled
instances, and GPU struct layout checks. The opt-in headless integration test
executes the real Bevy pipeline and reads generated, compacted, and indirect
buffers to compare them with the reference. It covers partial blocks, multiple
scan levels, both layouts, two cameras, runtime regeneration in one update,
material edits, transformed frustum culling, one-LOD model edits, CPU fallback,
both draw modes, visibility/render layers, allocation budgets, zero-sized grids,
and cleanup. It also reads the camera target to verify that
corn pixels were rendered. GPU tests are opt-in so ordinary tests do not require
a display or adapter.
