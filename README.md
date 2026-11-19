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
            spacing: FieldSpacing::Hex(1.0),
            seed: 42,
            ..default()
        }),
        CornPipeline(configs.add(CornPipelineConfig {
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
with row spacing `sqrt(3)/2` times neighbor spacing. `FieldSpacing::Rect` and
`FieldSpacing::Hex` select the layout independently of the pipeline. Infinite
spacing produces one centered position on that dimension. Jitter is in `[0,1]`;
scales must be finite, positive, and ordered.

Manual fields use `CornField::Manual(Vec<CornData>)` and the default pipeline
(`PreGenerated`). Offsets, scale, sine/cosine rotation, UUID, and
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
are retried with a corn-specific `PendingQueues`. Extraction copies components
and assets without validation. `prepare_fields` validates changed fields in the
render world and attaches `InvalidCornField` on failure. `queue_fields` removes
invalid specializations and only specializes valid dirty fields. Fixing a field
or one of its assets triggers validation and queueing again. Corn queues after
PBR and removes only its own entries from the shared opaque phase.

`CornMeshUniforms` owns a corn-specific `GpuArrayBuffer<MeshUniform>`. Each field
gets an array index, with dynamic offsets on devices requiring uniform arrays.
The WGSL draw shader imports Bevy's PBR lighting and post-lighting functions.
Bind groups 0 and 1 come from PBR; group 2 extends
`MeshPipeline.mesh_layouts.model_only` with the field uniform at binding 10;
group 3 contains the corn material. Pipeline descriptions, layouts, and mesh
bind-group creation live in `data.rs`, with runtime resources passed as arguments.
`MeshPipelineKey` supplies PBR's view-dependent layouts and shader definitions.
The compute shaders remain WESL.

Resource preparation handles CPU generation, async tasks, compute buffers,
uniform uploads, and bind groups. Deferred buffer/bind-group requests use
`CornResourceAllocator`. Field replacement and removal release owned resources;
per-view resources are released when a field becomes invisible or a camera is
removed. Reallocated dependencies cause bind groups to be rebuilt.

`queue_fields` also populates custom generation and culling compute phases.
They execute in `Core3d` before the opaque pass: generation is shared across
cameras, followed by per-camera voting, scans, indirect arguments, and compaction.
`PreGenerated` retains its source; `ProceduralPrepass` regenerates each frame.
`ProceduralVertex` is a TODO and currently marks the field invalid. The draw
shader only consumes prepared instance data.
On llvmpipe, multi-draw requests fall back to individual indirect draws because
large later LODs can disappear in multi-draw; GPU generation and compaction remain enabled.

The two-level prefix hierarchy supports up to **256³ = 16,777,216 instances**.
A 128-thread workgroup processes 256 instances using a Blelloch scan. Two more
scans resolve chunk and parent prefixes before stable scatter. Dispatches span
two dimensions to respect workgroup-count limits. Source/output buffers require
32 bytes per instance; device binding limits and scan capacity
are checked before allocating a field.

`GenerationBackend` selects generation independently of drawing:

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
`CornDrawMode::Cpu { run_async }` selects CPU compaction and direct drawing;
`CornDrawMode::Gpu { multi_draw }` selects GPU compaction and indirect drawing.
`Auto` resolves a supported path. Unsupported GPU capabilities fall back to CPU.

### CPU field algorithms

`CornField` and `FieldDesc` retain their current schema. Algorithms consume a
`LoadedFieldDescView`, borrowing resolved assets, or an immutable `LoadedFieldDesc`
snapshot for background work. Extraction calls `FieldDesc::clone_loaded` while
main-world assets are accessible and retains the snapshot until the field changes.
Cloning that snapshot shares an `Arc`; camera movement and procedural generation
do not copy its assets. Bounds queries use a borrowed view without copying assets.
Generation output is also shared between CPU compaction and deferred GPU uploads.

The algorithm modules separate these responsibilities:

- `shape`: rectangles, circles, complete hexagonal rings, and `Auto` rectangles
  inferred from transformed image/mesh bounds. Hexagonal shapes require hex spacing.
- `generate`: separate rectangular-row, staggered-hex-row, and axial-ring walkers.
  `generate_with` accepts a resolved shape and a carve predicate. Returning `true`
  removes the candidate. Shape clipping precedes jitter; carving samples the jittered
  X/Z position relative to `FieldDesc.center`. Surviving candidates keep their UUID
  and random attributes, even when earlier candidates are removed.
- `carve`: image sampling with scale/offset or stretching over shape bounds, plus
  mesh triangles projected onto X/Z. Image scale is field units per pixel; mesh
  scale multiplies mesh coordinates. Images use nearest-neighbor sampling; the
  default mask removes linear red × alpha >= 0.5, with custom channels/thresholds
  available through `sample`. Mesh masks cover the union of projected triangles.
  Prepare mesh masks once on asset changes and share them with recurring jobs.
- `bounds`: conservative bounds including jitter, model radius and scale, ignoring
  carving. Count queries are O(1), exact for rectangular fields/rings and conservative
  envelope estimates for circles. Use generation's returned length as the final count.
- `compact`: configurable stable scatter via `compact_by`, with visibility and LOD
  selection in `compact_with`. Rendering caches `CompactionSettings` on changes;
  each job copies only its small camera/transform snapshot and shares the settings.

For example, algorithms can already generate a circular field with an image mask:

```rust,no_run
use bevy::prelude::*;
use corn_game_rendering::{field::*, algorithms::{generate::generate_with,
    shape::FieldShape, carve::ImageCarver}};

async fn circular_field(desc: &FieldDesc, image: &Image) {
    let view = LoadedFieldDescView::new(desc);
    let shape = FieldShape::Circle { radius: 10. }.resolve(desc.spacing, None).unwrap();
    let mask = ImageCarver::stretched(image, shape.bounds()).unwrap();
    let instances = generate_with(&view, shape, |point| mask.carves(point)).await.unwrap();
}
```

The current `FieldDesc` adapter still selects a rectangle without carving. When
asset handles are added, resolve them in `as_loaded_view`, returning `None` until
all CPU asset data is available. Add dependency modification/removal events to
extraction and bounds invalidation, rebuild the owned snapshot and prepared masks
on those events, and select shape/carver parameters in the adapter. Pending fields
are retried and obsolete render tasks are discarded. The current GPU uniform adapter
only represents the existing rectangular field shapes; new shapes/carvers must use
CPU generation until corresponding shaders are implemented. No shader changes are
part of this algorithm refactor.

## Validation

```sh
cargo check --all-targets
cargo test --all-targets
cargo test --doc
# Headless integration tests; a Vulkan software adapter is sufficient:
cargo test --test gpu -- --ignored --nocapture --test-threads=1
```

CPU tests cover deterministic generation, bounds, cutoffs, stable compaction,
cooperative yielding, shader layouts, and compute WESL compilation/Naga validation. GPU tests compile
the draw shader with the complete Bevy PBR imports.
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
