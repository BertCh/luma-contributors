# Support a logical storage binding range query for graph kernels

Unfiled proposal for `@luma.gl/graph` and `@luma.gl/core` 10.0.4.

## Request

Support `getViewBindingRange` through `@luma.gl/graph/api` with its existing arguments
and return shape. The entry exports it today, but its declaration and result type carry
`@internal`. Document the aligned byte offset and size, including the empty-view rule.
A kernel author should be able to compare the result with the logical buffer capacity
and `device.limits.maxStorageBufferBindingSize` before allocating scratch or adding nodes.

A packed view of 129 float32 values starting at byte 260 spans 516 bytes. The binding
starts at byte 256 and needs 520 bytes. A 516-byte binding budget would admit the
payload and reject the actual binding. `getViewElementOffset` reports a one-word prefix.
It gives the same prefix for a strided view and an empty view at the same offset.

## Reproduction with supported APIs

Call `inspectBindingRanges(device)` with a WebGPU device. The example declares a logical
import without a default allocation. It then supplies one 1 KiB buffer to observe the
ranges through `getViewBinding`. Each call needs a physical resolver. No graph compilation,
submission or readback is needed.

```typescript
import {Buffer, type Device} from '@luma.gl/core/api';
import {GPUCommandGraph, getViewBinding, getViewElementOffset} from '@luma.gl/graph/api';

export function inspectBindingRanges(device: Device) {
  const graph = new GPUCommandGraph(device);
  const descriptor = {id: 'values', byteLength: 1024, usage: Buffer.STORAGE};
  const storage = graph.importBuffer(descriptor);
  const layouts = [
    {byteOffset: 256, length: 129},
    {byteOffset: 260, length: 129},
    {byteOffset: 260, length: 2, byteStride: 8},
    {byteOffset: 260, length: 0}
  ];
  const views = layouts.map(layout =>
    graph.createDataView(storage, {format: 'float32', ...layout})
  );
  const buffer = device.createBuffer(descriptor);
  try {
    let resolutions = 0;
    const ranges = views.map(view => {
      const {offset, size} = getViewBinding(view, () => {
        resolutions++;
        return buffer;
      });
      return {offset, size, prefixWords: getViewElementOffset(view)};
    });
    return {ranges, resolutions};
  } finally {
    buffer.destroy();
    graph.destroy();
  }
}
```

On 10.0.4 the resolver runs four times.

| View | Binding offset in bytes | Binding size in bytes | Prefix in words |
| --- | --- | --- | --- |
| Aligned packed | 256 | 516 | 0 |
| Packed with prefix | 256 | 520 | 1 |
| Two four-byte rows at stride eight | 256 | 16 | 1 |
| Empty with prefix | 256 | 8 | 1 |

## Acceptance

1. Publish supported declarations for the query and its result. Check both ESM and
   CommonJS consumers against the package entry point.
2. Obtain the same offsets and sizes for the four logical views before the call to
   `device.createBuffer`. No resolver should be necessary. Repeat with transient storage.
3. Preserve the prefix and the final row's width. The strided binding includes the gap
   between rows and ends at the last row's end. Empty views reserve one row after the
   prefix, so an empty view at byte 260 needs at least 264 backing bytes.
4. Keep capacity checks in the caller and in `getViewBinding`. The range query can report
   a required size even when the logical buffer is too small to bind.

Dispatch planning, packed layout validation and physical alias checks are separate requests.
