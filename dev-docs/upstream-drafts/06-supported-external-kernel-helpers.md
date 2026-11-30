# Support the existing helpers for external command-graph kernels

Status: draft, not filed. Target: `@luma.gl/graph` 10.0.0.

## Problem and current entry points

An analysis library can declare its own WebGPU compute nodes alongside built-in operations on a
`GPUCommandGraph`. A kernel author needs the same dispatch geometry, packed layout checks and
logical binding calculations as the built-in operations. `@luma.gl/graph/gpu-core` exports the
following helpers in 10.0.0. Their published declarations carry `@internal`, which leaves their
availability and behavior outside the supported API contract.

| Export                                                                                    | What the kernel author needs                                                                                                                                                                                |
| ----------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GPUBoundedDispatchLayout`, `getBoundedDispatchLayout`, `getBoundedInvocationIndexSource` | Plan a dispatch above the per-axis limit and generate a matching linear index for WGSL. The same layout drives both the dispatch and the shader.                                                            |
| `validatePackedView`, `validatePackedUint32View`                                          | Reject views whose format, stride, row width or offset violate the shader's array layout. A valid graph view may still have interleaved rows.                                                               |
| `doGraphDataViewsOverlap`                                                                 | Reject overlapping input and output spans on the same logical buffer before declaring an out-of-place kernel.                                                                                               |
| `getViewBindingRange`                                                                     | Validate and budget the aligned binding at graph construction using only the logical view. `getViewBinding` needs a physical buffer resolver, and `getViewElementOffset` supplies only the prefix in words. |

## Reproduction using published entry points

Pass an application-created WebGPU `Device` to `inspectKernelInputs`. The example declares
logical buffers and views and generates WGSL. It requires no physical allocation, compilation,
submission or readback. The small synthetic per-axis limit exposes the dispatch spill with 129 rows.

```typescript
import {Buffer, type Device} from '@luma.gl/core';
import {
  GPUCommandGraph,
  doGraphDataViewsOverlap,
  getBoundedDispatchLayout,
  getBoundedInvocationIndexSource,
  getViewBindingRange,
  getViewElementOffset,
  validatePackedUint32View,
  validatePackedView,
  type GPUBoundedDispatchLayout
} from '@luma.gl/graph/gpu-core';

export function inspectKernelInputs(device: Device) {
  const elementCount = 129;
  const workgroupSize = 8;
  const layout: GPUBoundedDispatchLayout = getBoundedDispatchLayout(
    'custom-kernel',
    elementCount,
    workgroupSize,
    4
  );
  const graph = new GPUCommandGraph(device);
  const storage = graph.createTransientBuffer({
    id: 'storage',
    byteLength: 1024,
    usage: Buffer.STORAGE
  });
  const flagStorage = graph.createTransientBuffer({
    id: 'flags',
    byteLength: elementCount * 4,
    usage: Buffer.STORAGE
  });
  const values = graph.createDataView(storage, {
    format: 'float32',
    length: elementCount,
    byteOffset: 260
  });
  const flags = graph.createDataView(flagStorage, {
    format: 'uint32',
    length: elementCount
  });
  const stridedValues = graph.createDataView(storage, {
    format: 'float32',
    length: 2,
    byteOffset: 260,
    byteStride: 8
  });
  const overlappingOutput = graph.createDataView(storage, {
    format: 'float32',
    length: 1,
    byteOffset: 264
  });
  const adjacentOutput = graph.createDataView(storage, {
    format: 'float32',
    length: 1,
    byteOffset: 776
  });

  validatePackedView(values, ['float32'], 'values');
  validatePackedUint32View(flags, 'flags');
  let stridedRejected = false;
  try {
    validatePackedView(stridedValues, ['float32'], 'strided values');
  } catch (error) {
    stridedRejected =
      error instanceof Error && error.message.startsWith('strided values must be packed');
  }
  let wrongFlagFormatRejected = false;
  try {
    validatePackedUint32View(values, 'flags');
  } catch (error) {
    wrongFlagFormatRejected =
      error instanceof Error && error.message.startsWith('flags must be packed');
  }

  const range = getViewBindingRange(values);
  const elementOffset = getViewElementOffset(values);
  const wgsl = `
    @group(0) @binding(0) var<storage, read> values: array<f32>;
    @group(0) @binding(1) var<storage, read_write> flags: array<u32>;
    @compute @workgroup_size(${workgroupSize})
    fn main(@builtin(workgroup_id) workgroupId: vec3u,
            @builtin(local_invocation_index) localInvocationIndex: u32) {
      ${getBoundedInvocationIndexSource(layout, workgroupSize)}
      if (index >= ${elementCount}u) { return; }
      flags[index] = select(0u, 1u, values[${elementOffset}u + index] > 0.0);
    }
  `;

  return {
    layout,
    wgsl,
    range,
    elementOffset,
    stridedRejected,
    wrongFlagFormatRejected,
    overlaps: doGraphDataViewsOverlap(values, overlappingOutput),
    touches: doGraphDataViewsOverlap(values, adjacentOutput)
  };
}
```

The layout is `{x: 4, y: 4, z: 2}`. The first lane at workgroup `(0, 0, 1)` has linear index 128. The shader guards the padded lanes after row 128. Both packed validators accept the packed
inputs, and `stridedRejected` and `wrongFlagFormatRejected` are `true`. The view's logical span is
`[260, 776)`. The range returned for the storage binding is `{offset: 256, size: 520}`, with
`elementOffset` equal to 1.
`overlaps` is `true` and `touches` is `false`. This predicate concerns logical spans on one
handle. Physical aliasing across handles remains subject to the graph's own rules.

## Requested contract and acceptance

Remove `@internal` from the seven named exports above and document their current behavior as
supported API. Keep the entry point, signatures and runtime behavior. In particular, document
the dispatch helper's workgroup-size constraints and the WGSL identifiers supplied by the caller,
the packed validators' layout requirements, and the distinct meanings of logical overlap and
aligned binding range.

1. Resolve all seven exports through `@luma.gl/graph/gpu-core` in ESM and CommonJS consumers.
   Verify the published declarations omit the tags on the requested exports.
2. Verify the example's layout, linear index and padded exit guard. Also cover zero rows and
   rejection when the dispatch exceeds the supplied per-axis limit.
3. Verify accepted packed views and rejection of strided values and wrongly formatted flags.
   Compare overlapping, adjacent and empty views on one handle. Check the aligned range and
   element offset before a physical buffer is resolved.

A supported public replacement could also satisfy these cases if it accepts logical views at
declaration time. Supporting the existing exports would let external kernel authors keep using
the same implementation as the built-in operations.
