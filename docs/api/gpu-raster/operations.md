---
title: Raster analysis operations
description: Index of the raster analysis contributors in @luma-contributors/analysis/raster-analysis.
---

# Raster analysis reference

`@luma-contributors/analysis/raster-analysis` holds the raster analysis contributors that luma.gl
does not provide. Raster storage and residency, analytical overviews, pixel operations, statistics,
filters and morphology, connected components, region measurements and contours are owned by
luma.gl: see [`@luma.gl/graph/gpu-raster`](https://luma.gl/docs/api-reference/experimental/gpu-raster).
This entry composes with those operations through `GPUCommandGraph`; it does not wrap or replace them.

Each contributor declares work into a caller-owned graph and never compiles, submits or reads back.

## Choose a neighborhood statistic

```ts
import {GPUFocalStatistics} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {GPURasterFocalPairs, GPURasterRankFilter} from '@luma-contributors/analysis/raster-analysis';
```

| Task and import above | Missing center | Physical edge and support |
| --- | --- | --- |
| Moving mean, sum, extrema or population standard deviation: `GPUFocalStatistics` | Can fill a missing center from valid neighbors; center propagation is a per-frame option | Clips the window and skips invalid neighbors |
| Covariance, correlation or regression: `GPURasterFocalPairs` | Can fill by default; `propagateCenterNoData: true` requires both center values | Clips by default (`borderMode: 'nodata'`, `noDataPolicy: 'ignore'`); only jointly valid pairs participate |
| Median or rank: `GPURasterRankFilter` | Preserves a missing center even with `noDataPolicy: 'ignore'` | Clamps by default, repeating physical-edge samples |

For predictor `[1,NaN,3]`, radius 1 and omitted invalid neighbors, the center moving mean is 2;
the center rank stays invalid. Paired with response `[2,NaN,6]`, the two surviving pairs give
sample covariance 4 and regression slope 2 (center propagation disabled). A paired statistic
is not a moving mean of a single band.

`GPUFocalStatistics.maximumRadius` is a construction-time pixel radius in 0–64; its per-frame
`radius` is clamped to that maximum. `requiredHalo` is the maximum, even when today's radius is
smaller. Focal pairs and rank filters instead fix `radius` at construction in 0–8 and advertise
that radius as `requiredHalo`. Expand every input band and mask by the advertised halo,
execute on the expanded tile, and crop to the core. Apply border policies only at the physical
domain edge; clamping at internal tile boundaries changes the statistic.
See [spatial focal parameters](../gpu-spatial-analysis/operators-statistics.md#gpufocalstatistics),
[paired statistics](./focal-pairs.md), and [rank filtering](./expansion.md#operations-and-contracts).

## `planRasterWindows`

Import `planRasterWindows` from `@luma-contributors/analysis/raster-analysis` to divide one affine
raster level into disjoint output cores under a declared byte budget. The helper plans on the
host. The caller owns window reads, padding, allocation, graph execution and result publication.
Set `halo` to the complete receptive field in level pixels, as one radius or
`[horizontal, vertical]`. For sequential stencil passes, add their radii along each axis.

The planner grows the largest fitting square within the grid and optional axis caps, then grows
width and height in that order. It retries height-first when the first shape yields an unsafe
window count. The slot reservation uses a conservative footprint that can exceed any actual
window's charge when the lattice intersects the raster edges. The final row and column shrink
to the edge. Call `getWindow(index)` with row-major indices from zero to `windowCount - 1`.

Read the half-open `availablePixelBounds` and write only the half-open `corePixelBounds`.
`paddedPixelBounds` describes the full halo and can extend beyond the raster. `padding` is
`[left, top, right, bottom]` in cells, and `coreOffsetInInput` locates the core inside the
selected input allocation. `inputLayout: 'clipped'` is the default. Use `'padded'` to allocate
the virtual halo and fill it according to the operation's border policy.

To compose with luma.gl's `GPURasterTileHaloAssembler`, declare one unique `input.bandIds` entry
per `input.bandByteWidths` entry in the same order. Then pass `window.haloRequest` to
`assembler.plan()`. With band IDs omitted, use the window geometry directly. The source level
must share the grid's level-pixel domain and origin, and its selected bands must match the
declared sample and validity widths. The source's tiles can have different dimensions from the
planned cores.

The translated grids retain the affine basis, pixel interpretation and frozen CRS metadata.
The basis can be rotated, sheared or signed. At level zero, `levelZeroOrigin` is translated
from the supplied origin or `[0, 0]`. At an overview level the value is cleared for windows
that move the origin. Derive it using the source's explicit downsample if a later operation
requires it.

### Byte budget

| Charge | Footprint |
| --- | --- |
| `input` | Packed band values and declared validity over the clipped or padded input allocation. |
| `output` | Packed band values and declared validity over the owned core. |
| `scratch` | Fixed bytes per slot, plus declared rates per input cell, clipped input cell or core cell. |
| `readback` | Packed staging values and their own declared validity over the owned core. |
| `sharedByteLength` | Live bytes charged once across all slots. |

Each validity plane costs four bytes per cell. A numeric plane count can describe layouts
where only some bands carry separate validity. Declare full-window intermediates and
coexisting decoded copies as scratch. Include alignment and transfer padding in scratch or
shared bytes. `reservedByteLength` is `sharedByteLength` plus `reservedSlotByteLengths.totalByteLength`
times `concurrentSlots`, even if there are fewer windows. Each window reports its own exact
declared charges. Keep a slot reserved until all of its charged work and transfers release it.
The caller checks device binding limits and manages source-cache residency, transport and
submission.

On a 7 × 5 grid, a `[2, 1]` halo, one float32 band and one shared validity plane for input,
output and readback, and `scratch.bytesPerInputCell: 8`, a budget of 1,088 bytes across two
slots gives 3 × 2 cores and nine windows. Each slot reserves 544 bytes for up to 28 input
cells at 16 bytes each and six core cells at 16 bytes each.

Grid axes and halo radii must fit uint32, and each materialized input is limited to
4,294,967,295 cells. The byte budget and window count must fit JavaScript's safe-integer range.
The affine must have a finite nonzero determinant and yield finite window origins. Planning
throws if the requested slots cannot each accommodate a one-cell core under the conservative
reservation.

## Choose a page

| Page | Use it for |
| --- | --- |
| [Analysis contributors](/docs/api/gpu-raster/operations-analysis) | Zonal statistics, stretches, isolines, distance and cost surfaces, rasterization, change detection, and flow textures. |
| [Patch metrics and sieving](/docs/api/gpu-raster/raster-patches) | Per-patch area and perimeter, and small-patch removal over dense labels. |
| [Raster, terrain and geometry expansion](/docs/api/gpu-raster/expansion) | Continuous-surface preparation, reprojection, directed walking cost and bounded topology. |
| [Fill nodata](/docs/api/gpu-raster/fill-nodata) | Four-quadrant nodata filling. |
| [Tile reprojection](/docs/api/gpu-raster/tile-reprojection) | Explicit tile reprojection. |
| [Fractional zonal distribution](/docs/api/gpu-raster/fractional-zonal-distribution) and [categorical statistics](/docs/api/gpu-raster/fractional-categorical-statistics) | Weighted distributions and composition with observed support. |
| [Focal pairs](/docs/api/gpu-raster/focal-pairs) | Paired-valid covariance, correlation and local regression. |
| [Label surface nets](/docs/api/gpu-raster/label-surface-nets) | Shared triangle interfaces between labels in a 3D categorical lattice. |
| [Raster diffusion](/docs/api/gpu-raster/raster-diffusion) | Explicit or implicit diffusion of a persistent scalar field with optional sources and sinks. |
| [Acoustic wave propagation](/docs/api/gpu-raster/acoustic-wave-field) | Pressure and velocity on a planar sound-speed raster with optional receiver traces. |
| [Physarum transport network](/docs/api/gpu-raster/physarum-network) | Agents deposit and reinforce a shared trail raster across time steps. |
| [Spectral indices](/docs/api/gpu-raster/spectral-indices) | Calibrated NDWI, NBR, EVI and SAVI. |
| [Remote sensing](/docs/api/gpu-raster/remote-sensing) | Remote-sensing contributors. |

## Choose a task

### Raster analysis: Start and choose

- [Raster analysis operations](./operations.md)

- [GPURaster analysis contributors](./operations-analysis.md)

### Raster analysis: Prepare surfaces and geometry

- [Raster, terrain and geometry expansion](./expansion.md)

- [Raster contrast equalization](./contrast-equalization.md)

- [Nodata filling](./fill-nodata.md)

- [GPURasterTileReprojection](./tile-reprojection.md)

- [Label surface nets](./label-surface-nets.md)

- [Raster operation recordings](./expansion-lenses.md)

### Raster analysis: Summarize zones and local structure

- [GPURasterFractionalZonalDistribution](./fractional-zonal-distribution.md)

- [GPURasterFractionalCategoricalStatistics](./fractional-categorical-statistics.md)

- [Focal cross-band statistics](./focal-pairs.md)

- [Raster patch metrics and sieving](./raster-patches.md)

- [Raster object classification](./remote-sensing.md#addrasterobjectclassificationrecipe)

- [GPUIsolines: seam-safe tiles and vector overlays](./isolines-tiles.md)

- [Spectral raster filtering](./spectral-filter.md)

### Raster analysis: Compare spectra and embeddings

- [Calibrated spectral indices](./spectral-indices.md)

- [Embedding raster codecs](./raster-embedding-codecs.md)

- [Embedding rasters](./raster-embeddings.md)

- [Bounded remote-sensing contributors](./remote-sensing.md)

- [Raster cloud masking](./remote-sensing.md#gpurastercloudmask)

- [Monocular depth](./monocular-depth.md)
- [Multiview depth](./multiview-depth.md)
- [Calibrated plane-sweep depth](./plane-sweep-depth.md)

- [Promptable image segmentation](./segment-anything.md)
- [SAM 2.1 promptable image segmentation](./segment-anything-2.md)
- [SAM 2.1 promptable video segmentation](./segment-anything-2.md#gpuvideosegmentanything2)
- [Promptable video segmentation](./segment-anything.md#gpuvideosegmentanything)
- [Tiled instance segmentation](./segment-anything.md#addinstancesegmentationrecipe)
- [TinyCLIP text and image embeddings](./segment-anything.md#gputinyclipencoder)
- [Text-grounded instance extraction](./segment-anything.md#addtinyclippromptextractionrecipe)
- [Sparse image feature matching](./image-feature-match.md)
- [Depth-assisted frame odometry](./depth-odometry.md)
- [Monocular metric image geometry](./image-geometry.md)
- [Dense image features](./image-dense-features.md)
- [Image skyline detection](./image-skyline.md)
- [Depth-guided image dehazing](./image-haze-fit.md)
- [Sky segmentation and guided filtering](./sky-segmentation.md)

### Raster analysis: Compress surfaces

- [Raster block compression](#gpurasterblockcodec)
- [Raster wavelet transform](./operations-analysis.md#gpurasterwavelettransform)
- [Raster neural fields](./neural-field.md)
- [Raster reconstruction error](./representation-error.md)

### Raster analysis: Analyze time and transport

- [Raster time series](./raster-time-series.md)

- [Raster change monitoring](./raster-change-monitoring.md)

- [Raster EOF analysis and lagged correlation](./raster-eof-analysis.md)

- [Raster optical flow](./optical-flow.md)
- [BootsTAPIR video point tracking](./video-point-tracking.md)
- [Flow-map and particle diagnostics](./flow-map-and-particle-diagnostics.md)

## Related pages

- [Raster analysis overview](/docs/api/gpu-raster)
- [GPU Terrain](/docs/api/gpu-terrain)
- [luma.gl GPU Core](https://luma.gl/docs/api-reference/experimental/gpu-core)

## `GPURasterBlockCodec`

Import `GPURasterBlockCodec` from `@luma-contributors/analysis/raster-analysis`. Use
`getGPURasterBlockCodecLayout({width, height})` to size the caller-owned views. Add the codec with `mode: 'encode'` to the command graph to write `output.compressed` and
`output.maximumError`. Add one with `mode: 'decode'` to consume the compressed view and write
`output.values` and `output.validity`. Both modes can share a command graph with their default IDs.
Reuse the original width and height on decode, and retain the original affine, pixel interpretation,
and other grid metadata when attaching the decoded band. The codec consumes only dimensions and
keeps source row order. Per-frame updates change view contents, including the sentinel word. Mode,
dimensions, view layouts, and optional port presence are fixed at construction. Encode and decode
each use one dispatch with no scratch.

To use a finite raw sentinel, allocate a `GPUParameterBuffer` with format `'uint32'`, length
`GPU_RASTER_BLOCK_CODEC_PARAMETER_LENGTH`, and values from
`getGPURasterBlockCodecParameterValues({noDataValue})`. Pass its imported view as `parameters`. For
a band with a finite metadata sentinel, initialize the parameter from `band.noDataValue`. Update the
same buffer with the packer to change the sentinel on replay. With no parameter view, zero validity
and nonfinite samples still mark NoData. An omitted packer setting or a NaN sentinel disables
finite-sentinel matching.

### `GPURasterBlockCodecOperation`

For a `GPUGraph`, use `GPURasterBlockCodecOperation` with logical names in place of input and output
views. Encode publishes the named block words and per-block error, and optionally a named one-row
approximation flag. Decode consumes the same block value and publishes named values and validity.
Each port uses a single packed chunk. The graph declares the exact output lengths from the raster
dimensions.

### Block layout and sampling

The codec uses 16 bytes per 4×4 block. A full block occupies one quarter of its original 64 float32
value bytes before accounting for the separate error view. Edge blocks still use 16 bytes, so the
ratio depends on the raster dimensions. The two stored values are binary32 extrema in raster units,
and the explicit mode comes from a header bit. The variant uses its own storage layout and requires
ordinary GPU storage buffers. The endpoint and index organization is based on BC4. [Direct3D BC4 format reference][bc4-format]

| Word | Field |
| --- | --- |
| 0 | Minimum valid input value as binary32 bits |
| 1 | Maximum valid input value as binary32 bits |
| 2 | Index bits 0–31 |
| 3 | Index bits 32–47 in bits 0–15, six-level flag in bit 16, refinement selector in bits 17–18, and zero in bits 19–31 |

Blocks and slots are stored in row-major order. Slot `s` uses index bits `3s` through `3s + 2`,
least significant bit first. Selector 0 uses the stored extrema. Selector 1 moves the lower
endpoint toward the upper endpoint by 1/32 of the span. Selector 2 moves the upper endpoint toward
the lower endpoint by the same fraction. Each move performs a binary32 blend of 1/8 of the span
followed by a 1/4 blend of that shift. Selector 3 is reserved. Each blend rounds the exact weighted
sum once to nearest-even binary32.

- Eight-level blocks use codes 0 and 1 for the effective low and high endpoints. Codes 2–7 are the
  six interior levels at fractions 1/7 through 6/7.
- Six-level blocks use codes 0 and 1 for the effective endpoints and codes 2–5 for the four interior
  levels at fractions 1/5 through 4/5. Code 6 stores the exact source extremum displaced by the
  trim. With selector 0 it duplicates the source minimum. The untrimmed endpoint retains the other
  exact source extremum. Code 7 represents NoData.
- Zero validity, nonfinite source values, and matches to the optional raw sentinel are NoData.
  Signed zeros canonicalize to positive zero. Missing cells decode to quiet NaN bits `0x7fc00000`
  and validity 0. All other cells decode with validity 1. An all-NoData block has both endpoint
  words zero, all codes 7, and maximum error zero.
- Edge padding uses code 0 in eight-level mode and code 7 in six-level mode. Padding never affects
  the mode, extrema, or error. The caller keeps the original raster dimensions.
- Each cell takes the code with the smallest exact absolute distance to the binary32 palette levels.
  Exact ties go to the smaller code. The encoder chooses the candidate with the smallest maximum
  exact distance across valid cells. Ties prefer the baseline, then the lower trim, then the upper
  trim. The encoder rounds the published maximum error upward to binary32, so it bounds the error
  for every valid cell in the block. If supplied, `output.status.approximation` is set to 1 on
  each encode even when the block stream happens to be exact.
- The integer arithmetic implements binary32 rounding, preserving subnormal values in storage and
  keeping the result independent of shader float fusion and flushing. A shader that converts
  returned bits to `f32` for subsequent calculations follows its device's float execution rules.
  [WGSL floating-point evaluation][wgsl-floating-point]

For one in-bounds sample, include `RASTER_BLOCK_CODEC_SAMPLE_WGSL` in a compute kernel. The address
helper returns the block index and the cell's slot. Read the four words once and decode the
requested slot.

```wgsl
let address = getRasterBlockCodecAddress(column, row, blockColumns);
let base = wordsOffset + 4u * address.x;
let result = sampleRasterBlockCodec(
  vec4<u32>(words[base], words[base + 1u], words[base + 2u], words[base + 3u]),
  address.y
);
```

The function returns `valueBits` and `validity`. The full decode route uses the same function.
Decode expects words from this codec with the matching dimensions. The format carries no grid
metadata or integrity check.

Use [`GPURasterBlockCompressedStatistics`](./operations-analysis.md#gpurasterblockcompressedstatistics)
for zonal and focal summaries or bilinear samples of an encoded raster.

The grid needs positive integer dimensions and at most 1,073,741,823 cells. The device can impose
lower storage-binding, allocation and dispatch limits. The input band must use identity calibration
(`scale = 1`, `offset = 0` if supplied). Views may contain trailing capacity, which remains
untouched. Read inputs and write outputs use distinct physical buffers within each operation. Output
binding ranges must be disjoint. One device storage binding must cover each view including its
aligned prefix. Use independent tiles for rasters that exceed a binding limit.

The [reconstruction error lens](./representation-error.md#comparing-codec-size-and-error)
compares block and neural tile codec payload sizes and reconstruction error on one synthetic
raster.

[bc4-format]: https://learn.microsoft.com/en-us/windows/win32/direct3d10/d3d10-graphics-programming-guide-resources-block-compression#bc4
[wgsl-floating-point]: https://www.w3.org/TR/2026/CRD-WGSL-20261021/#floating-point-evaluation

{/* lens:GPURasterBlockCodec */}

{/* parameters: GPURasterBlockCodec generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterBlockCodec` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterBlockCodec`.

- Packer: `getGPURasterBlockCodecParameterValues(settings?)`, writes `GPU_RASTER_BLOCK_CODEC_PARAMETER_LENGTH` (1) `uint32` values.

Parameter-buffer settings packed by `getGPURasterBlockCodecParameterValues`:

| Field | Type | Description |
|---|---|---|
| `noDataValue` (optional) | `number` | A raw sentinel rounded to float32. Omit it or use NaN to filter only nonfinite values. |

{/* /parameters */}


## `GPUAnalysisAwareCodecSelection`

Import `GPUAnalysisAwareCodecSelection` from `@luma-contributors/analysis/raster-analysis`. It
runs a caller-defined task on the source raster and the reconstructed candidates. The smallest
payload whose measured task error meets the inclusive tolerance wins. Candidate order breaks ties.

Supply the source grid and one identity-calibrated packed `float32` buffer band. Its values and
optional `uint32` validity each have exactly `width * height` rows. The grid affine must be finite
and invertible and passes through unchanged. An optional overview level is a nonnegative integer
and an optional level-zero origin has two finite coordinates. Use the validity mask for finite
NoData sentinels. Nonfinite samples are missing.

| Candidate kind | Source of reconstruction | Payload bytes |
| --- | --- | --- |
| `'bc4'` | Built-in BC4-style round trip | Full padded 4 × 4 blocks |
| `'decoded'` | Caller-supplied band from the same source frame and grid | Caller-supplied `encodedByteLength`, including required decoder data |
| `'uncompressed'` | Reuses the reference task result | Packed samples and any explicit validity mask |

For `'decoded'`, declare the round trip before the selector in the same graph and supply the
decoder's one-row `uint32` `status.complete`. Write it on each submission. The payload counts
exclude grid and container metadata. Use `'uncompressed'` when a raw fallback is acceptable.

The task adapter declares its result kind, fixed row count and upper command-node count. Its
`getCommandNodes` method receives the graph, a dedicated scratch ID prefix, the grid, the band,
declared read-only side inputs and the result destinations. Side inputs use packed, fixed-width
formats with four-byte-aligned offsets. The method runs with the captured task as its receiver.
Return nodes that respect band validity, preserve result row identity, and write the result
values, validity and `status.complete` on each submission, including incomplete downstream work.
Result destinations support storage writes and buffer copies. Set `task.copyRaster` when the
adapter copies from raster views and give caller-owned raster values and validity views
`Buffer.COPY_SRC`. The selector adds that usage to its BC4 decoded views in this mode.

| Task kind | Error metric | Missing rows |
| --- | --- | --- |
| `'statistic'` | Maximum absolute difference between float32 statistic values, in the task's units | Nonfinite values or zero validity are missing. A row present on only one side gives infinite error. |
| `'classification'` | Mismatched labels divided by the number of rows present in either result | Label `0xffffffff` or zero validity marks a missing row. A row present on only one side counts as a mismatch. |

Rows missing on both sides are excluded. Consult `table.withinTolerance` for the exact comparison
against the packed float32 tolerance. The displayed `table.error` is rounded to float32.

| Output | Meaning |
| --- | --- |
| `table.encodedByteLength` | Payload bytes for each candidate, in input order. |
| `table.error` | Rounded task error. An unscorable comparison has NaN error. |
| `table.count`, `table.validity` | Compared rows and score validity. Empty unions and incomplete task or codec results set both fields to zero. |
| `table.withinTolerance` | One when the candidate has a valid score within the packed tolerance. |
| `selectedCandidateIndex` | Candidate index or `0xffffffff` when no measured candidate passes. |
| `status.complete` | One when the tolerance is valid and every candidate was scored. |
| `status.validity` | One when a measured passing candidate was selected. A passing candidate can coexist with an incomplete table. |
| `status.approximation` | One when the selected candidate is lossy. |

All table columns are packed `uint32` except `table.error`, which is `float32`. Size each column
for at least `candidates.length` rows. The index and status views are one-row `uint32` buffers.
Each submission rewrites the reported rows and leaves any trailing capacity untouched. The selector
supports 1–16 candidates, up to 8,388,608 raster cells and up to 8,388,608 task rows. Device binding
and command-node limits also apply. Grid, candidate layout, payload sizes and adapter topology are
fixed. Raster content, task input values and tolerance may change between submissions. Results apply
to the supplied raster and task.

Selector-owned transient buffers prefer the `<selector-id>-internal-` prefix and use the first
free numbered suffix when a preferred ID is occupied. Task adapters receive their dedicated
invocation IDs. Published reductions and adapters manage their own resource IDs. If one of those
declarations fails, use a fresh graph because earlier transients may already be reserved.

### Score a tile core

Set `task.core` to `{column, row, width, height}` to score a half-open rectangle in the supplied
grid. Use integer grid-local coordinates and extents. The core covers columns `[column, column + width)`
and rows `[row, row + height)` and must fit within the grid. An origin at `grid.width` or
`grid.height` requires zero extent on that axis.

Set `task.rowCount` to `grid.width * grid.height`. The adapter writes one result row per cell in
full-grid row-major order and publishes its completion certificate. The selector compares source
and candidate rows at the same core coordinates for direct BC4 and decoded candidates. Focal
windows still read the full supplied raster, including halo cells outside the core. Encoded byte
lengths still account for the full raster. Omit `task.core` to score every task row.

When all required completion certificates pass, `table.count` includes core rows present on either
side of the comparison. If the core has zero width or height, every candidate has NaN `table.error`
and zero `table.count`, `table.validity` and `table.withinTolerance`. The selected index is
`0xffffffff` and all three selection status words are zero.

The selector captures the entire core rectangle as part of the task row mapping. Changing the
origin or extent requires graph redeclaration. Tolerance remains a per-frame parameter.

### Direct BC4 focal tasks

Set `task.compressedFocal` to `{radius: 1, statistic: 'minimum'}` or choose `'maximum'` to
score BC4 candidates directly from their encoded blocks. Set `task.kind` to `'statistic'` and
`task.rowCount` to `grid.width * grid.height`. The radius and statistic are fixed at graph
construction. The integer radius ranges from 0 to 8 pixels, for up to 289 cells per window.
Omitting `task.compressedFocal` selects the decode-then-evaluate route for BC4.

Write one result per grid cell in row-major order. The square window clips to the supplied grid's
outer boundary and skips cells with zero validity or nonfinite values. A missing center can have a
valid extremum when a neighbor participates. An empty window has zero validity.

Keep `task.getCommandNodes` for the dense source and any caller-supplied decoded candidates.
Evaluate the same statistic over the same windows, preserve the original binary32 extrema
including subnormals, and publish `result.status.complete` each submission. A dense GPU adapter
can preserve subnormal extrema by comparing ordered integer keys and writing the selected word.

Give each direct BC4 candidate its own packed one-row `uint32` `status.complete`. Publish it
before the selector reads it on each submission. Write 1 when the dense adapter would complete
on that candidate's decoded band and 0 otherwise. A fixed 1 works for an adapter guaranteed to
complete. This certificate is separate from the source task's completion word and also gates
scoring on the decode-then-evaluate route when supplied. A failed certificate yields NaN task
error and zero count, validity and `withinTolerance` for that candidate.

The selector passes the encoded words and per-block error evidence to
[`GPURasterBlockCompressedStatistics`](./operations-analysis.md#gpurasterblockcompressedstatistics).
It scores the requested extremum and row validity against the dense task result using the same
exact tolerance comparison, candidate order and selection status as on the decode route.
The measured task error comes from comparing the task results. The direct route skips allocating
a decoded band and allocates all six full-grid focal summary views. It requires eight storage
buffer bindings per shader stage and is subject to the selector's cell, row, candidate,
storage and command-node limits above.

{/* lens:GPUAnalysisAwareCodecSelection */}

{/* parameters: GPUAnalysisAwareCodecSelection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUAnalysisAwareCodecSelection` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUAnalysisAwareCodecSelection`.

- Packer: `getGPUAnalysisAwareCodecParameterValues({tolerance})`, writes `GPU_ANALYSIS_AWARE_CODEC_PARAMETER_LENGTH` (1) `float32` values.
  - Input port: `parameters`.
  - This consumer reads only `tolerance`; other settings in the shared layout are ignored.

Parameter-buffer settings packed by `getGPUAnalysisAwareCodecParameterValues`:

| Field | Type | Description |
|---|---|---|
| `tolerance` | `number` | Inclusive finite nonnegative tolerance. Classification requires a packed value in `[0, 1]`. |

{/* /parameters */}
## Geographic area models

Whole-cell `GPURasterZonalStatistics` geographic outputs use the authalic-sphere latitude-strip
formula `R² |Δlongitude (sin(latitudeTop) - sin(latitudeBottom))|`, with
`R = 6371007.180918475` meters. `sum`, `mean`, and `sampleVariance` use those square-meter weights.
`weightSum` reports the total weight. `cellCount` reports the number of assigned cells.

Grid-derived fractional area uses WGS84 ellipsoidal meters per degree at the row center:
`|det(affine)| × (N cos(latitude) π/180) × (M π/180)`, where `N` and `M` are the prime-vertical
and meridional radii of curvature. A fully covered cell can therefore have a different area from
whole-cell zonal weighting. For a .001° square centered at 0° or 80°, fractional divided by
whole-cell area is approximately 0.995530 or 1.008584, respectively. Both formulas are preserved.
The seven-word geographic layout evaluates thin strips relative to the nearer pole at each row,
including rows near the pole opposite the grid origin. Explicit layout 1 needs at least four words;
explicit layout 2 needs at least seven. Omitting the version requires exactly seven words, and
padding never selects a layout.

Caller-supplied `cellAreas` instead define the full-cell area directly, in caller-declared area units
(use square meters when ground area is wanted); the fractional contributors multiply that supplied area by coverage without deriving it from the grid. Covered
and valid areas retain those units, and density/intensive integrals use input units times area.

## Rasterization composition

To consume a possibly overflowing polygon rasterization on the same graph, pass its
`output.status.overflow` as `producerOverflow` to `GPURasterJoin` or
`GPURasterZonalStatistics`, and provide the new `output.status.incomplete` one-word uint32 view.
The guarded route reports 1 for a failed producer frame and suppresses every requested result
column: float columns become NaN and uint32 columns become `0xffffffff`. This includes counts-only
and per-point routes. Empty, complete input keeps ordinary empty-zone results and incomplete 0.
Both the results and incomplete flag reset on subsequent complete encodings. Existing callers
without `producerOverflow` keep their existing route; supplying the guard requires its new status
output so a suppressed per-point assignment cannot be mistaken for an ordinary unassigned point.

Polygon rasterization and join reject overlapping writable result ranges, including scalar status
words and distinct handles importing one physical buffer. Import each physical buffer once.
Aligned, disjoint outputs may share that handle when their dispatch bindings permit it; a join's
point-zone input to aggregation cannot share a physical buffer with its writable count columns.
