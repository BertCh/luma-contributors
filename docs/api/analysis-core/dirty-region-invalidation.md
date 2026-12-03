# Dirty-region invalidation

## `GPUDirtyRegionInvalidation`

Add `GPUDirtyRegionInvalidation` from `@luma-contributors/analysis/analysis-core` to a
caller-owned command graph with `graph.add(producer)`. It refreshes an ordered chain of local
raster stages after an edit to one common pixel grid. Stage order, per-stage radii, WGSL and view
layouts are fixed when you construct the contributor. View contents can change on every replay.

### Inputs and persistent caches

Set `width` and `height` to the grid dimensions and declare a `radius` per stage. The integer
radius bounds influence along either axis in pixels. A pointwise stage uses radius zero. Supply
WGSL defining `fn recomputeDirtyCell(column: u32, row: u32, cellIndex: u32)`. The shader can use
`RASTER_WIDTH`, `RASTER_HEIGHT` and each binding's element offset, named `<name>Offset`.
Use the raster's native row order and handle affine-aware calculations, validity, nodata and
raster edges in the stage. A wrapped or global dependency requires a radius that covers the
distant influence. A published `GPURasterHaloStage.requiredHalo` can supply a conservative
scalar radius where its footprint applies.

Each `kind: 'raster'` binding contains exactly `width * height` packed scalar rows. Use a
read-only `kind: 'auxiliary'` binding for a nonempty parameter or lookup view. Each writable
binding must be an imported persistent raster cache. A stage can read external inputs and
earlier caches. Keep a single graph handle for each writable physical allocation. The
per-cell function must deterministically overwrite that cell in every writable cache from
its inputs. It can read clean halo cells. Barriers, reads from later caches and dependencies
on neighbors written in the same pass fall outside this contract.

### Replay

Before the first encoding, pack `[0, 0, width, height]` into the five-word `uint32` parameter
buffer to seed all caches. Keep those imports between submissions. For later edits, pass a
half-open `[minimumColumn, minimumRow, maximumColumn, maximumRow]` covering every changed cell
since the caches were current. When only a stage parameter changes, pass the full raster and
the zero-based `firstStage` whose inputs changed. Reseed the chain if its caches are replaced.

```ts
import {
  GPUDirtyRegionInvalidation,
  getGPUDirtyRegionInvalidationParameterValues,
  type GPUDirtyRegionInvalidationProps
} from '@luma-contributors/analysis/analysis-core';
import type {Buffer} from '@luma.gl/core';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';

declare const graph: GPUCommandGraph;
declare const props: GPUDirtyRegionInvalidationProps;
declare const parameters: Buffer; // backing storage for props.parameters at byte offset zero

graph.add(new GPUDirtyRegionInvalidation(props));
parameters.write(getGPUDirtyRegionInvalidationParameterValues([0, 0, props.width, props.height]));
// Encode and submit the seed pass. For later encodings, write the edited bounds:
// parameters.write(getGPUDirtyRegionInvalidationParameterValues([6, 7, 10, 11]));
```

### Plan outputs and limits

The GPU clips the edit to the raster, dilates the exact rectangle once per stage, and clips again.
Each selected 8×8 tile runs one indirect workgroup. Partial edge tiles skip out-of-grid lanes.
Tile rounding stays local to dispatch. Subsequent stages use the exact rectangle. A selected tile
may recompute unchanged cells. Deterministic, complete per-cell writes produce the same cached
values as full recomputation when the edit and radii cover every actual dependency.

| Caller-owned output | Meaning |
| --- | --- |
| `output.stages[i].pixelBounds` | Four half-open `uint32` edges, or four zeros for an empty region. |
| `output.stages[i].tileMask` | One `uint32` flag per tile in row-major order, with `ceil(width / 8) * ceil(height / 8)` rows. |
| `output.stages[i].status.count` | Exact tile count for stage `i`. |
| `output.status.complete` | One for a well-formed edit plan, including a valid empty edit. |
| `output.status.invalidCount` | One for reversed raw bounds or a `firstStage` outside the chain. Otherwise zero. |

Status fields are one-word `uint32` views. Empty or wholly out-of-raster edits and malformed
edits clear the bounds, masks and counts and preserve the caches. Cover any edits skipped by
a malformed plan in the next valid submission. Completion certifies the plan. Cache freshness
depends on the caller's edit and stage contracts.

The contributor supports up to 33,554,432 cells and 1–64 stages. A stage can bind up to seven
caller buffers plus the internal bounds binding, subject to the graph device's binding limits.
Its radius can range from zero to the larger raster dimension.

The focal mean, unit-grid Sobel slope and threshold fixture uses clamped edges and finite input
magnitudes up to `1e17` to keep the raw Sobel norm within float32 range. The GPU spec compares
its incremental caches word for word with full dispatch of the same kernels. Its separate
comparison with published full-grid operators accounts for rounding near the threshold.

{/* lens:GPUDirtyRegionInvalidation */}

Computation lens coverage is pending a pack operator, formula, edit-and-replay scenario,
directives and a captured record.

{/* parameters: GPUDirtyRegionInvalidation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUDirtyRegionInvalidation` parameters

Import from `@luma-contributors/analysis/analysis-core`: `GPUDirtyRegionInvalidation`.

- Packer: `getGPUDirtyRegionInvalidationParameterValues(pixelBounds, firstStage?)`, writes the `uint32` parameter view.
  - `pixelBounds` (`GPURasterPixelBounds`)
  - `firstStage` (`number`)

{/* /parameters */}
