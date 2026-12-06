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

## Components

### Buffers
- Buffers are stored in a map from an id(CornResourceId) to a buffer object.
- 