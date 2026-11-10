# Instanced corn

Bevy 0.19.1 rendering for generated rectangular/hexagonal fields and manually
specified instances. Each field owns a persistent `CornData` buffer; each camera
gets independent culling, stable LOD compaction, and indexed instancing.

```sh
cargo run --example corn_fields
cargo run --example corn_benchmark -- --side=1024 --hex
cargo run --example corn_benchmark -- --side=256 --cpu
cargo run --example corn_benchmark -- --individual
cargo run --example corn_benchmark -- --cpu-task-pool --direct
cargo run --example corn_benchmark -- --gen-cpu-async --comp-cpu-task-pool
cargo run --example corn_benchmark -- --comp-gpu --direct
```

The field and benchmark examples create their models in code. In `corn_fields`,
I toggles the inspector, C cycles GPU/CPU/cooperative/task-pool backends, and L toggles LOD colors. The
benchmark displays render diagnostics; P pauses/resumes recording. The
`corn_model_load` example uses `assets/corn.glb`.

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
            generator: CornGenerator::PreGenerated,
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
Fields require no `Mesh3d` or standard material. Their required components supply
transform and visibility, and the renderer registers Bevy's render entity sync.
Parent transforms, visibility, render layers, multiple cameras, target formats,
and MSAA are supported.

`FieldDesc.center` offsets the field center from its entity origin.
`half_extents` describe half the X/Z dimensions. Rectangular grids include their
minimum boundary and all subsequent positions that fit within the extents.
Hexagonal rows alternate between long and short rows; odd rows start half a
spacing later, and row spacing is `sqrt(3)/2` times neighbor spacing.
`FieldSpacing::Auto` follows the pipeline layout. Explicit `Rect` or `Hex`
spacing must match it. Infinite spacing produces a single centered position on
that dimension. Jitter is a fraction in `[0,1]`; scales must be finite, positive,
and ordered. CPU and GPU generation use the same deterministic integer hash.

For manual fields, use `CornField::Manual(Vec<CornData>)` with the default
`CornPipelineConfig` (`Manual` generator, `None` layout). Instances upload
directly, retaining offsets, scale, sine/cosine rotation, UUID, and enabled flag.
No generation pipeline is compiled. Enabled instances may still be culled and
compacted on either backend. Empty manual fields release their rendering buffers.

For N model LODs, supply at most N−1 positive, non-NaN transition distances.
Distances are sorted; missing transitions use `max_distance`. The final LOD
extends to that separate maximum distance. Infinity is unlimited; zero disables
distance culling. Exact transition distances select the next LOD. The inspector
edits the maximum separately and colors the final LOD up to that boundary.

`CornAsset::new(mesh_handle, lod_info, &mesh)` computes the model's radius about
the Y axis and its local `Aabb`. The loader uses it automatically. Mesh changes
refresh these bounds; model asset events mark referencing `CornModel` components
changed. Systems in `VisibilitySystems::CalculateBounds` add/update field `Aabb`
components when fields, models, or layout choices change. Rendering uses these
bounds for field rejection, followed by conservative per-instance sphere tests,
including transform scale/shear and Bevy's reverse-Z frustum planes.

## Rendering and ownership

All renderer modules live directly in `src/`; pipeline creation lives in
`pipeline.rs`. Extraction validates descriptions, manual data, component/config
compatibility, material cutoffs, bounds, budgets, and device limits. Invalid edits
emit deduplicated warnings and retain the previous valid render-world field.
Removing a field, hiding it, or removing a camera releases its associated buffers.

`CornPipelineConfig` resolves to `CornPipelineKey`. Its `PreparedCornPipeline`
render asset owns reference-counted shader/compute resources. Weak registries
share identical resources across configs and release them after their final
owner disappears. Only requested generation variants and compaction/scan shaders
are compiled. Draw pipelines specialize on mesh layout, target format, MSAA, and
the material's debug-color flag; debug colors use a WGSL compile definition.
Scoped Bevy pipeline caches provide shader preprocessing/validation without
pinning unused pipelines in Bevy's permanent cache. First-use compilation is
synchronous. Device recovery recreates the registries and prepared assets.

`PreparedCornMaterial` owns one shared GPU distance buffer containing the maximum
and sorted transitions. Color, debug-color, and frustum changes reuse that buffer.
Field and per-view buffers are components on render entities, with view entities
parented to their field for automatic cleanup.

The root render graph generates edited fields before the camera driver, then
votes, scans, finalizes indirect commands, and compacts each visible view.
The corn draw pass runs between Core3d's opaque and transparent passes and shares
its depth and color attachments. Generation, compaction and drawing can run in
the same frame.

The prefix hierarchy supports up to **256³ = 16,777,216 instances**:

1. A 128-thread workgroup processes 256 instances using a work-efficient
   Blelloch scan, saving local prefixes and one count per LOD/chunk.
2. Another scan replaces chunk counts with local prefixes and writes parent
   totals. At maximum size there are 65,536 chunks and 256 parents per LOD.
3. A final 128-thread scan processes those parent totals. Compaction adds the
   instance, chunk, and parent prefixes to obtain stable final destinations.

Dispatches for generation/voting/compaction span two dimensions to avoid the
65,535-workgroup limit on one axis. There is no downward offset propagation.
GPU indirect commands receive the mesh allocator's current vertex/index offsets.
The source and compacted streams each use 32 bytes per instance. Full-size GPU
fields require at least 512 MiB storage bindings and enough memory for both
streams, votes, and each additional camera's buffers. Lower device limits are
validated before allocation. The default instance budget is 256³.

Generation and compaction backends are independent. `Auto` and `Gpu` use the GPU
when compute, indirect execution, first-instance support, and eight storage
bindings are available; otherwise they use the CPU. GPU generation with CPU
compaction also maintains a CPU reference stream, scheduled with the CPU
compaction backend. Backend selection is independent of draw mode, including
GPU compaction with `Direct` draws.

CPU generation and compaction are async functions that yield after bounded
chunks of work. Their execution policy is selected independently for each stage:

| Backend | Execution |
| --- | --- |
| `Cpu` | Run the async routine to completion on the render thread in the same frame. |
| `CpuAsync` | Poll one bounded chunk per frame on the render thread. |
| `CpuTaskPool` | Run on Bevy's `AsyncComputeTaskPool`; poll only for completion. |

Tasks belong to field/view components. There is at most one generation job per
field and one compaction job per view. Unchanged input arrays are shared with
jobs through `Arc`; buffers continue drawing the last completed compaction
while the next job runs. Camera and transform changes do not continually restart
jobs. Compaction jobs finish coherent snapshots even if camera, material,
transform or instance data changes continuously; the next job captures the latest
inputs. Backend switches and structural buffer/geometry changes reset affected
jobs. Field edits cancel obsolete generation jobs;
completed generations replace the active source atomically. Structural buffer
resizes wait for a matching compaction before drawing the new stream. Mesh
allocator offsets are refreshed even while jobs are pending. Dropping entities
cancels their jobs. Completed results still upload to the GPU on the render thread.
Public `algorithms::generate_instances` and `compact_instances` must be awaited.

`Direct` draws indexed instance slices. With GPU compaction, native rendering
submits compute and reads the compacted LOD draw-argument buffer back to the CPU
before that frame's draw pass. This deliberately introduces a GPU/CPU stall.
Browser mapping cannot block the event loop, so WebGPU direct draws retain a
matching instance snapshot until its arguments arrive and keep drawing the
previous completed snapshot meanwhile. Other modes use multi-draw or individual
indirect draws without this readback. WebGL uses CPU compaction/direct draws;
it can use either async CPU policy as well.

The benchmark accepts `--cpu`, `--cpu-async`, `--cpu-task-pool`, and `--gpu` for
both stages. Prefix the option with `gen-` or `comp-` to override a single stage
(e.g. `--gen-cpu-task-pool --comp-gpu`). `--direct` selects direct draws.

## Diagnostics and validation

Set `CornRenderSettings.performance_logging` to record generation, voting, scan,
compaction, and draw timings through Bevy's render diagnostics. GPU timings and
per-LOD visible counts are available when supported. Add `CornDiagnosticsPlugin`
after the rendering plugin to enable recording and display the corn diagnostics
on screen. `CornDiagnosticsOverlay` identifies the text entity for customization.
Periodic logs report field/view counts, instance counts, and allocated GPU bytes.

```sh
cargo check --all-targets
cargo test --all-targets
cargo test --doc
# Headless GPU tests; a Vulkan software adapter can run the normal-size tests:
cargo test --test gpu -- --ignored --nocapture --test-threads=1
```

GPU tests compare generated data, indirect arguments, stable compaction, and
rendered pixels against the CPU reference. They cover chunk/hierarchy boundaries,
both layouts, independent backends, shader variants, multiple cameras, runtime
edits, invalid-field retention, model bounds updates, manual uploads, cleanup,
and shared pipeline release. Async CPU tests cover bounded yielding, completed
buffer retention during camera movement, cancellation of superseded generations,
and eventual publication with both CPU async policies. GPU/direct tests verify
read-back draw arguments and rendered pixels. The maximum hierarchy test scans
counts for all 256³ instances using small buffers. The full instance allocation test reports a
skip when the adapter cannot bind 512 MiB storage buffers.

Disable dynamic linking for portable static builds or wasm, and select one
browser backend (`webgl` or `webgpu`) per build. The repository's native Cranelift
configuration can be overridden with `CARGO_PROFILE_DEV_CODEGEN_BACKEND=llvm`.
