# Resource Allocator Design

## Overview
The resource allocator is a RenderApp resource whose job is to handle render resources such as buffers, bindgroups, and instance data.
It should simplify the inherent complications arrising from these resources, allowing the render logic to specify the schema of these resources, without needing to worry about the actual creation and maintenance.

### Goals
- Allows specifying buffer and bindgroup descriptions, and declaring these resources before actual creation occurs, with the resources automatically being created in the right SystemSet.
- Automatically recreates bindgroups if their underlying resources are changed.
- Allows specifying bindgroup resources idiomatically, rather than through direct BindingResource types.
- Provides ways to express resource ownership, with deallocation occurring automatically on drop of owning values.
- Handles the storage of instance data, with a way to configure whether instances are stored on the CPU or GPU. Data should be providable from either side, with automatic translation occurring. Per frame uploading of instances should be possible except in readback scenarios.
- Optional Conservative buffer mode, where buffers are not recreated if they are longer than needed.
- Way to configure element count dependencies, where the element count of one buffer depends on the instance count of an entity.

## API and preparation

Call resource operations on `CornResourceAllocator`, for example `reserve_buffer`,
`allocate_buffer`, `get_buffer_handle`, `allocate_bindgroup`, and `get_instances`.
Its collections are private so mutations consistently update dependency tracking.
`CornBufferDesc` remains accepted as an adapter for older callers.

`CornBuffer::from_data(data, element_size)` derives the element count from the byte
length; partial elements and zero element sizes are rejected.
`CornBuffer::from_buffer(buffer, element_size)` adopts an existing GPU allocation.
Construct blank or dependent buffers with the struct's fields and `..default()`:

```rust,ignore
let scratch = allocator.allocate_buffer(CornBuffer {
    label: Some("corn::scratch"),
    element_size: 16,
    instance_count_dep: Some(entity),
    conservative: true,
    ..default()
});
```

Element counts describe logical length. GPU capacity is aligned and keeps at least
one element for empty buffers. Conservative buffers retain capacity on shrink and
regrowth within capacity. Data updates reuse writable allocations; incompatible
usage or growth requires replacement. `set_buffer_count` detaches an entity count
dependency; `set_buffer_instance_dependency` attaches or retargets one. Dependencies
can set `instance_count_divisor` to allocate `ceil(instance_count / divisor)` elements,
for example one prefix vector per 256 instances in GPU compaction. The default is 1.
Dependencies
wait when an entity has no known count, and track CPU data, GPU destinations,
readbacks, and chained dependencies. Cycles are rejected.

Preparation visits pending buffers and affected static bind groups. Only external
mesh bindings require polling each frame; unchanged bindings reuse their bind group
without allocating a temporary entries vector. Handle drops release resources in
preparation; reacquiring a handle before cleanup preserves the resource.

CPU/GPU storage transitions preserve entity bind group descriptions for later
resolution. GPU readbacks batch copies, transfer only logical instances, and use
revisions to ignore completions superseded by newer data or removal. Mapping is
polled without blocking. Failed mappings can retry on a later frame.

## Validation

Run `cargo test --lib` for CPU behavior and normal library tests. Headless GPU tests
cover uploads, resizing, bind group invalidation/reuse, ownership, and readback:

```sh
cargo test --lib resource_allocator -- --ignored --test-threads=1
```

These tests require a Vulkan adapter; Mesa's software Vulkan adapter also works.
