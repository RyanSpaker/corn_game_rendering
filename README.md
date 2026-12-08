# Instanced corn

Bevy 0.20.1 rendering for generated and manually specified corn fields. Each field
owns a persistent instance stream and compaction result. All cameras draw the
instances selected by the main corn camera.

```sh
cargo run
cargo run --example corn_fields
cargo run --example corn_model_load
cargo run --example corn_maze
cargo run --example corn_benchmark -- --side=1024 --hex
cargo run --example corn_benchmark -- --side=256 --cpu
cargo run --example corn_benchmark -- --individual
cargo run --example corn_benchmark -- --cpu-async --direct
cargo run --example corn_benchmark -- --gen-cpu-async --comp-gpu
```

The field and benchmark examples create models in code. In `corn_fields`, I toggles
the inspector, C cycles GPU/blocking CPU/async CPU backends, and L toggles LOD colors.
The main program and `corn_model_load` load `assets/corn.glb`.

`corn_maze` loads `corn.glb` and `maze_small.png` into a hexagonal field with
0.5 m stalk spacing, ground, faint moonlight shadows, and a shadow-casting player
flashlight. WASD walks at eye height, Shift sprints, and holding the right mouse
button looks around. F toggles flying (Space/Ctrl moves up/down); returning to
walking grounds the player. I toggles the world inspector and pauses movement;
Escape releases the mouse. This small controller follows a flat ground plane
and does not collide with corn stalks.

## Main-world API

```rust,no_run
use bevy::prelude::*;
use corn_game_rendering::prelude::*;

fn setup(
    mut commands: Commands,
    server: Res<AssetServer>,
    mut materials: ResMut<Assets<CornMaterial>>,
) {
    commands.spawn((
        CornField::Generated(FieldDesc {
            shape: FieldShape::Rectangular(Vec2::splat(128.0)),
            spacing: FieldSpacing::Hex(1.0),
            seed: 42,
            ..default()
        }),
        CornPipelineConfig::default(),
        CornMaterialHandle(materials.add(CornMaterial {
            lod_distances: vec![15.0, 40.0],
            max_distance: 200.0,
            ..default()
        })),
        CornModel(server.load("corn.glb")),
    ));
    commands.spawn((
        CornMainCamera,
        Camera3d::default(),
        Transform::from_xyz(0.0, 5.0, 20.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}
```

Add `CornRenderingPlugin` after `DefaultPlugins`. It installs the model loader
unless `CornAssetPlugin` was already added. Install
`CornAssetPlugin::with_default_model(...)` first to use `DefaultCornModel`.
`CornPipelineConfig` is a component on each field; edit it through a query to
change backends or generation modes at runtime. Materials and models are assets.
Fields require transform and visibility components automatically; no `Mesh3d`
or standard material is needed. Parent transforms, visibility, render layers,
target formats, and MSAA use Bevy's normal view pipeline.

Mark a camera with `CornMainCamera` to select its position and frustum for culling
and LOD classification. Without a marker, the first active Core3d camera by order
and entity is used. Additional cameras share this classification.

`FieldDesc.shape` selects `Empty` (the default), `Rectangular(half_extents)`,
`Circular(radius)`, `Hexagon(radius)`, or `FromCarver`. `FieldDesc.center` offsets
positions from the entity origin. `FieldSpacing::Rect` and `FieldSpacing::Hex`
select grid spacing; `Random(count)` selects seeded random positions in rectangular
or circular fields. Hexagonal fields require hexagonal spacing. Zero extents
produce an empty grid; infinite spacing selects centered singleton axes.
Jitter and signed scale ranges must be finite, with the scale range ordered.

`FieldCarver::Image` resolves an image dependency; `FromCarver` uses its dimensions
for the base extents. Image masks fit the generated grid's X/Z extents: black
pixels carve paths and white pixels keep corn, using bilinear sampling. Image
carving supports GPU generation for rectangular and hexagonal grids.
Missing image assets remain pending and are retried; image edits invalidate
instance generation.

Manual fields use `CornField::Manual(Vec<CornData>)`. Offsets, scale, sine/cosine
rotation, UUID, and enabled flags are preserved. Disabled instances are omitted
by compaction. Material distances must be nonnegative and non-NaN. Transitions
are sorted; missing transitions use `max_distance`, and excess transitions are
ignored. Exact transition distances select the next LOD. Infinity is unlimited.
Instance bounding spheres overlapping the maximum distance or a frustum plane
remain visible, including nonuniform scale and shear.

## Rendering and ownership

`extract.rs` validates changed descriptions and dependencies, resolves supported
backends, and installs the render-world generation and compaction components.
`InvalidCornGeneration` and `InvalidCornField` report generation and drawing errors
independently. Pending assets and readbacks are retried. Field changes cancel
obsolete tasks and replace their owned resources.

`render.rs` specializes and queues retained `Opaque3d` items alongside Bevy PBR
meshes. Corn queues after PBR and removes only entries owned by the corn draw
command. Changed fields, assets, and view settings trigger specialization again.
`CornMeshUniforms` owns a corn-specific `GpuArrayBuffer<MeshUniform>` with an index
for each field and dynamic offsets on devices requiring uniform arrays.

The draw shader imports Bevy PBR lighting and post-lighting functions. Bind groups
0 and 1 come from PBR; group 2 extends the model mesh layout with a field uniform
at binding 10; group 3 contains the corn material. Shader layouts and pipeline
descriptions live in `shaders.rs`; mesh bindings live in `mesh_binding.rs`.
`CornResourceAllocator` manages deferred buffers, bind groups, instance storage,
and asynchronous GPU readbacks. Reallocated dependencies rebuild bind groups.

Generation and compaction run before the Core3d opaque pass. GPU compaction is
initialized from the current frame's prepared material and model, so edits can be
drawn in the same frame. Async CPU generation with GPU drawing keeps the previous
source visible until the replacement is uploaded. GPU compaction uses
voting, hierarchical scans, indirect arguments, and stable scatter. The two-level
prefix hierarchy supports up to **256³ = 16,777,216 instances**. Dispatches span two
dimensions to respect workgroup-count limits. Instance data uses 32 bytes per
instance in each source/output stream; buffer limits and scan capacity are
validated before allocation.

`PreGenerated` retains its source; `ProceduralPrepass` regenerates continuously.
`ProceduralVertex` is not implemented and produces a generation error. The draw
shader consumes prepared instances. On llvmpipe, multi-draw requests fall back to
individual indirect draws because large later LODs can disappear in multi-draw.

`GenerationBackend` selects generation independently of drawing:

| Backend | Execution |
| --- | --- |
| `Auto` / `Gpu` | Compute for supported descriptions and devices; CPU otherwise. |
| `CpuBlocking` | Complete the async CPU routine on the render thread. |
| `CpuAsync` | Run on Bevy's `AsyncComputeTaskPool` and poll for completion. |

`CornDrawMode::Cpu { block }` selects CPU compaction and direct drawing; `block`
controls whether to wait for the compaction task each frame. Async compaction
retains its last completed result while the next snapshot runs.
`CornDrawMode::Gpu { multi_draw }` selects GPU compaction and indirect drawing.
`Auto` selects a supported path. GPU generation with CPU drawing uses asynchronous
readbacks of the generated source.

Set `CornMaterial::cast_shadows = true` to render corn into shadow maps for lights
with shadows enabled. This is off by default. The depth-only shadow shader reuses
the main camera's compacted instances and their selected LODs for each directional
cascade, point-light face, and spot-light shadow view. Hidden fields and light
render layers are respected. Instances culled by the main camera also disappear
from shadows; this path does not perform separate shadow compaction.

## CPU field algorithms

Algorithms consume a borrowed `LoadedFieldDescView` or an owned `LoadedFieldDesc`
snapshot for background work. Use `LoadedFieldDescView::try_new` for descriptions
without asset dependencies, or `FieldDesc::as_loaded_view(&images)` to resolve them.
Call `approx_instances()` to validate descriptions and capacity before generation.
`generate_instances` takes the loaded view by value and returns a `Vec<CornData>`.

`FieldBase` supplies grids, hexagonal rings, singleton/empty layouts, and seeded
random circles/squares. `ShapeCarver` filters base positions before jitter;
`PathCarver` filters jittered positions, with bilinear image sampling and
configurable carve/keep colors. These can also be composed directly:

```rust
use bevy::prelude::*;
use corn_game_rendering::algorithms::generate::{FieldBase, ShapeCarver};

let base = FieldBase::new_hexrect(&Vec2::splat(10.0), 1.0);
let shape = ShapeCarver::Circle(10.0);
let sites: Vec<Vec2> = base.into_iter()
    .filter(|point| shape.contains(point))
    .collect();
assert!(!sites.is_empty());
```

Bounds are conservative over signed scales and jitter. Compaction provides stable
scatter through `compact_by` and visibility/LOD selection through `compact_with`.
CPU algorithms yield between bounded chunks. GPU generation currently supports
rectangular grid bases with optional image carving; other descriptions fall back to CPU.
CPU and GPU generation use separate randomization conventions, so integration
tests compare each backend with its own reference.

## Validation

```sh
cargo check --all-targets
cargo test --all-targets
cargo test --doc
# Headless tests; a Vulkan software adapter is sufficient:
cargo test --lib -- --ignored --test-threads=1
cargo test --test gpu -- --ignored --test-threads=1
```

CPU tests cover deterministic generation, bounds, cutoffs, stable compaction,
cooperative yielding, shader layouts, and actual compute WESL compilation/Naga
validation. Module-private extraction and compaction tests live beside their
implementations. GPU tests compile draw variants with the complete PBR imports,
compare source/output buffers and indirect arguments, and check rendered pixels.
They cover backend changes, shared main-camera culling, invalid-asset recovery,
resource cleanup, scan boundaries, retained PBR/corn phase ownership, loaded GLTF
LODs, and the main program's textured, image-carved scene. Main-scene raster distance
is capped for software Vulkan while retaining the complete source and scans.

Enable `CornRenderSettings.performance_logging` for compute-pass diagnostics;
`CornDiagnosticsPlugin` displays them. Disable dynamic linking for portable
static builds or wasm. Override the native Cranelift configuration with
`CARGO_PROFILE_DEV_CODEGEN_BACKEND=llvm` when needed.
