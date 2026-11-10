# Instanced corn

Bevy 0.19.1 rendering for rectangular and hexagonal corn fields and manually
specified instances. Each field has a persistent instance stream; each camera
has independent culling, stable LOD compaction, and indexed instancing.

```sh
cargo run --example corn_fields
cargo run --example corn_benchmark -- --side=1024 --hex
cargo run --example corn_benchmark -- --side=256 --cpu
cargo run --example corn_benchmark -- --individual
cargo run --example corn_benchmark -- --cpu-async --direct
cargo run --example corn_benchmark -- --gen-cpu-async --comp-gpu
```

The field and benchmark examples create their models in code. In `corn_fields`,
I toggles the inspector, C cycles GPU/CPU/async CPU backends, and L toggles LOD
colors. The `corn_model_load` example loads `assets/corn.glb`.

## Main-world API

```rust,no_run
use bevy::prelude::*;
use corn_game_rendering::prelude::*;

fn setup(
    mut commands: Commands,
    server: Res<AssetServer>,
    mut configs: ResMut<Assets<CornPipelineConfig>>,
    mut materials: ResMut<Assets<CornMaterial>>,
) {
    commands.spawn((
        CornField::Generated(FieldDesc {
            half_extents: Vec2::splat(128.0),
            spacing: FieldSpacing::Auto(1.0),
            seed: 42,
            ..default()
        }),
        CornPipeline(configs.add(CornPipelineConfig {
            layout: CornLayout::Hexagonal,
            ..default()
        })),
        CornMaterialHandle(materials.add(CornMaterial {
            lod_distances: vec![15.0, 40.0],
            max_distance: 200.0,
            ..default()
        })),
        CornModel(server.load("corn.glb")),
    ));
}
```

Add `CornRenderingPlugin` after `DefaultPlugins`. It installs the model loader
unless `CornAssetPlugin` was already added. Install
`CornAssetPlugin::with_default_model(...)` first to use `DefaultCornModel`.
Fields require transform and visibility components automatically; no `Mesh3d`
or standard material is needed. Parent transforms, visibility, render layers,
multiple cameras, target formats, and MSAA use Bevy's normal view pipeline.

`FieldDesc.center` offsets the field center from its entity origin.
`half_extents` describe half the X/Z dimensions. Rectangular grids include their
minimum boundary and subsequent positions within the extents. Hexagonal rows
alternate between long and short rows; odd rows start half a spacing later,
with row spacing `sqrt(3)/2` times neighbor spacing. `FieldSpacing::Auto` follows
the pipeline layout; explicit `Rect` or `Hex` spacing must match it. Infinite
spacing produces one centered position on that dimension. Jitter is in `[0,1]`;
scales must be finite, positive, and ordered.

Manual fields use `CornField::Manual(Vec<CornData>)` and the default pipeline
(`PreGenerated`, `None` layout). Offsets, scale, sine/cosine rotation, UUID, and
enabled flags are preserved. Disabled instances are omitted by compaction.

Material distances must be nonnegative and non-NaN. Transitions are sorted;
missing transitions use `max_distance`, and transitions beyond the model's LOD
count are ignored. Exact transition distances select the next LOD. Infinity is
unlimited. Instance bounding spheres overlapping the maximum distance or a
frustum plane remain visible, including nonuniform scale and shear.

## Rendering and ownership

`render.rs` connects extraction, queueing, preparation, and drawing. Corn fields
are retained `Opaque3d` phase items alongside Bevy PBR meshes. Queueing reads
`DirtySpecializations` and Bevy's visibility change lists. Assets still loading
are retried with a corn-specific `PendingQueues`; `InvalidAssets` prevents
invalid materials and pipeline configurations from being retried indefinitely.
Corn queues after PBR and removes only its own entries from the shared phase,
so asset and camera changes cannot discard another renderer's retained draws.

`CornMeshUniforms` owns a corn-specific `GpuArrayBuffer<MeshUniform>`. Each field
gets an array index, with dynamic offsets on devices requiring uniform arrays.
The draw shader binds this array and Bevy's `ViewUniforms`, using the current
mesh allocator vertex/index offsets. Since Bevy's WESL compiler cannot import
its WGSL libraries directly, a shader bridge takes the actual `Mesh`, `View`,
and `ColorGrading` declarations from the loaded Bevy shader assets. All corn
shaders use WESL, including conditional compilation for debug LOD colors and
vertex generation.

Resource preparation handles CPU generation, async tasks, compute buffers,
uniform uploads, and bind groups. Deferred buffer/bind-group requests use
`CornResourceAllocator`. Field replacement and removal release owned resources;
per-view resources are released when a field becomes invisible or a camera is
removed. Reallocated dependencies cause bind groups to be rebuilt.

The custom `Core3d` prepass runs before the opaque pass. It generates fields,
then votes, scans, finalizes indirect arguments, and compacts each camera's
stream. `PreGenerated` retains its generated source; `Procedural` runs generation
for each frame. Hexagonal `Procedural { prepass: false }` also evaluates the
instance transform in the vertex shader; culling still requires a source stream.
On llvmpipe, multi-draw requests fall back to individual indirect draws because
large later LODs can disappear in multi-draw; GPU generation and compaction remain enabled.

The two-level prefix hierarchy supports up to **256³ = 16,777,216 instances**.
A 128-thread workgroup processes 256 instances using a Blelloch scan. Two more
scans resolve chunk and parent prefixes before stable scatter. Dispatches span
two dimensions to respect workgroup-count limits. Source/output buffers require
32 bytes per instance; device binding limits and the configured instance budget
are checked before allocating a field.

Generation and compaction backends are independent:

| Backend | Execution |
| --- | --- |
| `Auto` / `Gpu` | Compute when required device capabilities are available; CPU otherwise. |
| `Cpu` | Complete the async CPU algorithm on the render thread. |
| `CpuAsync` | Run on Bevy's `AsyncComputeTaskPool` and poll for completion. |

CPU algorithms yield between bounded chunks. Async jobs retain the last
completed compaction while the next snapshot runs. Field/configuration edits
cancel obsolete generation and compaction resources. GPU generation with CPU
compaction also maintains a CPU source stream. Direct drawing selects CPU
compaction; GPU compaction uses multi-draw or individual indirect commands.
Explicit CPU compaction with an indirect draw mode, or GPU compaction with
`Direct`, is rejected by the existing pipeline validator.

## Validation

```sh
cargo check --all-targets
cargo test --all-targets
cargo test --doc
# Headless integration tests; a Vulkan software adapter is sufficient:
cargo test --test gpu -- --ignored --nocapture --test-threads=1
```

CPU tests cover deterministic generation, bounds, cutoffs, stable compaction,
cooperative yielding, shader layouts, and WESL compilation/Naga validation.
Headless tests compare GPU source data, indirect arguments, stable compaction,
and rendered pixels against CPU results, including runtime backend changes,
multiple cameras, invalid-asset recovery, resource cleanup, and scan boundaries.
Regressions also cover PBR/corn phase ownership, known frustum selections, every
loaded GLTF LOD, and the main program's 3.2-million-instance scene. The main-scene
test caps raster distance at 48 meters to keep software Vulkan practical while
checking the complete source buffer and compaction hierarchy.

Enable `CornRenderSettings.performance_logging` for compute-pass diagnostics;
`CornDiagnosticsPlugin` displays them. Disable dynamic linking for portable
static builds or wasm. The native Cranelift configuration can be overridden
with `CARGO_PROFILE_DEV_CODEGEN_BACKEND=llvm`.
