# Certified float32 decisions

See the [API index](../README.md) for the other analysis entry points.

## `GPUCertifiedDecision`

Use `GPUCertifiedDecision` to certify orientation, incircle or threshold signs on the GPU.
The output records a sign for every certified row and a stable list of source row IDs to
recheck on the CPU. The GPU uses float32 error bounds. Rounding can change which rows need
rechecking across backends.

Set `kind` and the view layouts when constructing the graph. Use
`getGPUCertifiedDecisionParameterValues(kind, values)` to pack the raw float32 words into a
`uint32` view. Rewrite the contents of `parameters` between runs. The spatial context is
compile-time and defaults to native planar coordinates.

| Kind | Words per row | Layout | Positive sign |
| --- | --- | --- | --- |
| `orientation` | 6 | first x/y, second x/y, third x/y | Counterclockwise turn. |
| `incircle` | 8 | first x/y, second x/y, third x/y, query x/y | Inside the circle for counterclockwise vertices. Reversing vertex order flips the sign. A collinear triple has a signed determinant. The circle interpretation requires a noncollinear triple. |
| `threshold` | 4 | estimate, threshold, estimateError, thresholdError | The underlying estimate operand exceeds the underlying threshold operand. |

Project or subtract an origin before packing geometry, and retain the resulting original
coordinates for CPU rechecking. A `Float64Array` marks each inexact conversion to
float32, including overflow, with the raw quiet NaN word `0x7fc00000`. One marker defers the
whole row. A `Float32Array` provides a zero-copy word view and declares that its coordinates
are the source values. Callers preparing geometry words directly must mark inexact conversions.

Threshold rows use a `Float32Array`. Supply nonnegative float32 upper bounds on the absolute
error of both encoded estimates, including upstream estimation and conversion error. The row
`[2, 1, 0.25, 0.125]` encloses the operands in `[1.75, 2.25]` and `[0.875, 1.125]`, so the GPU
can certify a positive sign. Touching or overlapping intervals go to recheck.

Allocate one `sint32` decision per source row, a `uint32` ID view with the desired capacity and
five separate scalar `uint32` status views. Keep the input separate from outputs and the output
logical ranges disjoint. Aligned binding ranges must be disjoint within a dispatch. With an
empty batch the status-only dispatch binds all five scalars. Unbound zero-length views may
begin at the end of their graph buffer.

| Destination | Meaning |
| --- | --- |
| `output.decisions` | `-1` or `1` is certified. `2` (`CERTIFIED_DECISION_UNCERTAIN`) requests a recheck. Extra rows remain untouched. |
| `output.uncertain.ids` | Retained source row indices in ascending order. Read only the live prefix. |
| `output.uncertain.status.count` | Number of IDs in the live prefix. |
| `output.uncertain.status.requiredCount` | Total rows that need fallback. |
| `output.uncertain.status.overflow` | One when the destination capacity omitted at least one ID. |
| `output.status.unresolvedCount` | Total rows needing fallback, including omitted IDs. |
| `output.status.complete` | One when every row already has a certified sign, including an empty batch. |

```ts
import type {Device} from '@luma.gl/core';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUCertifiedDecision,
  GPUParameterBuffer,
  getGPUCertifiedDecisionParameterValues,
  type GPUCertifiedDecisionOutput
} from '@luma-contributors/analysis/analysis-core';

declare const device: Device;
declare const graph: GPUCommandGraph;
declare const output: GPUCertifiedDecisionOutput;

const words = getGPUCertifiedDecisionParameterValues('threshold', Float32Array.of(2, 1, 0.25, 0.125));
const parameterBuffer = new GPUParameterBuffer(device, {
  id: 'certified-threshold-parameters',
  format: 'uint32',
  length: words.length,
  values: words
});
graph.add(new GPUCertifiedDecision({
  kind: 'threshold',
  parameters: parameterBuffer.importToGraph(graph),
  output
}));
```

### CPU recheck

After submission, read back `requiredCount`, `count` and the live ID prefix. Pass the ID
prefix, unclamped `requiredCount`, source row count and source-row callback to
`recheckCertifiedDecisionsOnCPU(ids, requiredCount, rowCount, recheck)`. For thresholds, call
`getCertifiedThresholdDecisionOnCPU` on the original operands. For geometry, call
`getCertifiedOrientationDecisionOnCPU` or `getCertifiedIncircleDecisionOnCPU` on the original
coordinates. The shared CPU predicates resolve cancellation with integer arithmetic. True
ties return zero. Nonfinite inputs remain unresolved.

Apply the sparse patches at the returned IDs in input order: `decisions[index]` patches
`ids[index]`. Recheck `status.uncertainCount` counts the retained rows resolved, including
ties, and `status.unresolvedCount` counts remaining rows, including omitted IDs. If the
compact ID list overflowed, increase its capacity and resubmit to get the omitted IDs.

### Known limits

- The maximum batch holds `MAXIMUM_CERTIFIED_DECISION_ROW_COUNT` (4,194,304) rows. Aligned
  binding sizes must also fit the device limits.
- The GPU admits zero or coordinate magnitudes in `[2^-8, 2^20]` for geometry. This keeps
  determinant intermediates normal and finite. Out-of-range coordinates, inexact encodings,
  and signs inside the computed error bound are deferred.
- The GPU admits zero or magnitudes in `[2^-100, 2^100]` for threshold operands and radii.
  Negative nonzero radii and nonfinite encodings are deferred. Supply original operands for
  the host comparison.
- The predicate stage has one invocation per row, followed by published stable compaction and
  bounded output publication. The contributor declares at most 11 command nodes. Readback
  and rechecking are explicit caller operations.

The [extended-precision findings](https://github.com/visgl/luma-contributors/blob/master/dev-docs/findings.md#extended-precision-fp64)
describe the loss from narrowing large absolute coordinates before subtraction. A suitable
local frame can keep exact encodings within the GPU filter's envelope. The CPU fallback
uses the original coordinates in that frame for rows the float32 bound cannot certify.

### Binding-free WGSL

Concatenate `CERTIFIED_DECISION_WGSL` with the kernel declarations.
`certifiedOrientationDecision(first, second, third)` and
`certifiedIncircleDecision(first, second, third, query)` take `vec2u` raw coordinate words.
`certifiedThresholdDecision(words)` takes a `vec4u` threshold row. All return the graph
contributor's signed codes. Preserve exceptional encodings and mark inexact geometry
conversions with a NaN word.

Computation lens coverage is pending.

{/* lens:GPUCertifiedDecision */}

{/* parameters: GPUCertifiedDecision generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUCertifiedDecision` parameters

Import from `@luma-contributors/analysis/analysis-core`: `GPUCertifiedDecision`.

- Packer: `getGPUCertifiedDecisionParameterValues(kind, values)`, writes the `uint32` parameter view.
  - `kind` (`GPUCertifiedDecisionKind`)
  - `values` (`Float32Array | Float64Array`)

{/* /parameters */}
