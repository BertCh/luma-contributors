---
title: "GPU Spatial Analysis: Cells (DGGS)"
sidebar_label: "Cells (DGGS)"
description: "Cells (DGGS) contributors in @luma-contributors/analysis/gpu-spatial-analysis."
---


# Cells (DGGS)

Import from `@luma-contributors/analysis/gpu-spatial-analysis`.

## Cell system support

S2's measured mismatch fractions against float64 were zero observed through level 10,
`1e-4` at 11, `5e-4` at 12, `.0026` at 15, `.066` at 20, `.26` at 22, `.78` at 24,
and nearly all at levels 26–30. The fixture (`gpu-point-to-cell.spec.ts`, `createPoints(5)`)
has 10,176 equal-area random points in a 10,240-row fixture (64 additional special/fill rows),
rounded to “10,000” in earlier descriptions. This sample does
not prove exact classification at boundaries; choose a level for the required boundary tolerance.
Quadbin row mismatches against float64 Mercator were `0.019%` at zoom 16 and `1.3%` at 26.
Determinism is distinct from agreement with a continuous float64 formula.

The longitude column below describes `longitudePolicy: 'family-default'`.

| Point indexing family | Longitude convention | Precision at the trajectory handoff |
| --- | --- | --- |
| H3 | Periodic longitude reduction | Extended precision improves key agreement; boundary cases still require a tolerance policy |
| S2 | Periodic direction on the sphere | Float32 by default, with the sampled mismatch series above. Double-single at levels 26–30 with a boundary guard. |
| Quadbin | Clips to ±180°, both endpoints map to column zero | Deterministic integer-defined tiles of float32 positions |
| Quadkey | Clips to ±180°, both endpoints map to column zero | Deterministic integer-defined tiles of float32 positions |
| Geohash | Clips to ±180°, preserves the endpoint distinction | Bisection of float32 positions |

A resampled longitude may be unwrapped beyond ±180°. Choose and apply the intended longitude
branch before indexing: clipping that value is not equivalent to periodic wrapping.
Use `longitudePolicy: 'wrap'` on `GPUPointToCell` (and its CPU/operation forms) to bin an
unwrapped trajectory consistently: geohash 190° and −170° at latitude 5° then have the same key.
Use the canonical `precision: 'double-single'` spelling where supported.


Shared cell operators support S2 topology, compaction, grid paths, center covering, outlines,
aggregation, rollup and pyramids. The separate S2 compatibility API retains its own status words
and unit-sphere units (steradians and radians, little-endian keys only).

Use `GPUCellAggregationFamily` (`'quadbin' | 'h3' | 's2'`) for aggregation, rollup and pyramid
inputs, and `GPUCellTopologyFamily` (`'quadbin' | 'h3' | 's2'`) for topology, compaction, grid
paths, covering and outlines. Both types are exported from `@luma-contributors/analysis/gpu-spatial-analysis`.
`GPUCellIndexFamily` additionally includes `'quadkey'` and `'geohash'` for indexing.
These capability types replace the two different types formerly named `GPUCellFamily`.

| Family | Indexing / topology resolution | `GPUCellCover` resolution and containment | `GPUCellCompaction` expansion depth | `GPUCellSetOutline` condition |
| --- | --- | --- | --- | --- |
| H3 | 0–15 | 0–15, center only | At most 11 levels per input cell | Sorted distinct keys |
| Quadbin | 0–26 | 0–26, center, full or intersects | At most 15 levels per input cell | Sorted distinct keys |
| S2 | 0–30 | 0–15, center only | At most 15 levels per input cell | Sorted distinct keys, all at one level |
| quadkey / geohash | Indexing only: zoom 1–29 / length 1–12 | Unsupported | Unsupported | Unsupported |

Topology children are additionally bounded by a 4096-cell output stride; disks and rings accept
a radius at most 8. The expansion depth is `target resolution - input cell resolution`, bounded
by `maximumDepth` (default 8) during uncompaction. Shared S2 covering supports center containment
through level 15, and S2 outlines require all input cells at the same level.

| Operation | H3 | Quadbin | S2 | quadkey / geohash | A5 |
| --- | --- | --- | --- | --- | --- |
| Point to cell | `GPUPointToCell`; optional double-single arithmetic | `GPUPointToCell`, also inside `GPUCellAggregation` | `GPUPointToCell`, optional double-single at levels 26–30 with a boundary guard | `GPUPointToCell` | [`GPUA5PointToCell`](../geospatial.md#gpua5pointtocell) |
| Cell to center / boundary | `GPUCellGeometry` (6 to 10 vertices) | `GPUCellGeometry` | `GPUCellGeometry` | `GPUCellGeometry` | `GPUCellGeometry` |
| Parent | `GPUCellTopology` | `GPUCellTopology` | `GPUCellTopology`; `GPUS2CellHierarchy` compatibility | none | none |
| Children | `GPUCellTopology`, any depth to stride 4096 | same | `GPUCellTopology`, any depth to stride 4096; compatibility `GPUS2CellHierarchy` also provides leaf ranges | none | none |
| k-ring / disk | `GPUCellTopology`, k at most 8 | `GPUCellTopology`, k at most 8 (Chebyshev) | `GPUCellTopology`, k at most 8 (edge steps) | none | none |
| Grid distance / path | `GPUCellGridPath` | `GPUCellGridPath` | `GPUCellGridPath`, levels 0–30 | none | none |
| Compact / uncompact | `GPUCellCompaction` | `GPUCellCompaction` | `GPUCellCompaction`, expansion depth ≤15 | none | none |
| Polyfill / cover | `GPUCellCover` (scales) | `GPUCellCover` (scales) | `GPUCellCover` (center, level ≤15); `GPUS2PolygonCovering` (one polygon; `refinement: 'level-synchronous'` is parallel), `GPUS2CapCovering` (level at most 8, or 15 with `refinement: 'level-synchronous'`) | none | none |
| Aggregation, rollup, pyramid | `GPUCellAggregation` (pre-keyed only), rollup, pyramid | all, including points | `GPUCellAggregation` (pre-keyed only), rollup, pyramid (levels 0–30) | none | none |
| Cell set outline | `GPUCellSetOutline` | `GPUCellSetOutline` | `GPUCellSetOutline` | none | none |
| Cell area, perimeter | `GPUCellMeasures`, metres or km | `GPUCellMeasures`, metres or km | `GPUCellMeasures`, metres or km; `GPUS2CellMeasures` for unit-sphere compatibility | none | none |
| Edge / vertex identities | `GPUH3CellIdentities` | not applicable | none | not applicable | not applicable |

The separate `GPUS2PolygonCovering` and `GPUS2CapCovering` take unit xyz vectors and an optional `spatialContext` (longitude-latitude, great-circle
edges); see [Global coordinates](./global-coordinates.md) for their limits and status words.

For `GPUS2PolygonCovering`, both GPU refinement routes tile **4096 input edges or edge pairs
per invocation** against four cell corners/edges; this is an input-work tile, not a maximum
polygon size. Larger rings combine integer winding partials. Vertex reductions process one
vertex per invocation per stage; range searches take at most 32 bisections. Independently,
GPU traversal stops at level 15 and at `maximumVisitedCells` (default 65,536, maximum
1,048,576 visited cells); the level-synchronous budget bounds retained plus pending frontier
cells. DFS exhaustion keeps its ordered emitted prefix; level-synchronous exhaustion clears
the cover. The CPU maximum level is 30 and an omitted CPU visit budget permits complete
traversal. Tree scratch alone costs 40 bytes per budget cell per configured level (about
40 MiB at the default budget and level 15, 640 MiB at the maximum); preparation, winding and
scan scratch are additional. Node and device budgets still apply; the per-invocation work
bound is not a device timing guarantee.


### `GPUCellAggregation`, `GPUCellRollup`, `GPUCellPyramid`, and `GPUCellLevelSelection`

`GPUCellAggregation`: Aligned chunked inputs use fixed tile sorting scratch controlled by
scratchTileSize. Aggregate padded tile rows are at most 4,294,967,295; packed global aggregate
outputs remain device-binding bounded.

**`GPUCellAggregation`** — Counts and sums rows per Quadbin, H3 or S2 cell into a sorted, capacity-bounded cell table.

::lens{scenario=gpu-spatial-analysis.cell-aggregation rung=result caption="Blue: Quadbin zoom-18 cells shaded by place count · grey: 1,275 Wicker Park places"}

**`GPUCellRollup`** — Reduces a cell table to a coarser resolution by summing child counts and sums, without re-reading the rows.

::lens{scenario=gpu-spatial-analysis.cell-rollup rung=result caption="Grey: 115 zoom-18 cells · blue: 12 zoom-16 parents shaded by summed place count"}

**`GPUCellPyramid`** — Aggregates rows once at the finest resolution, then rolls each level into the next coarser table.

::lens{scenario=gpu-spatial-analysis.cell-pyramid rung=result caption="Grey: zoom-18 level · blue: zoom-16 level of the same pyramid, shaded by place count"}

**`GPUCellLevelSelection`** — Publishes the cell count and first row of a pyramid level chosen by one per-frame index.

::lens{scenario=gpu-spatial-analysis.cell-level-selection rung=result caption="Blue: the selected zoom-17 level, shaded by place count · grey: places"}

Aggregates rows into Quadbin, H3 or S2 cells and builds a zoom pyramid of cell tables. The tables
store 64-bit keys as two `uint32` words in little-endian `(low, high)` order, which is the layout
of Arrow `Uint64` columns and of `GPUH3CellProjection` input. An H3 table feeds the projection directly.

- **Inputs.** `positions` (lng/lat degrees, Quadbin only) are keyed in WGSL. `cells` takes pre-keyed
  Quadbin, H3 or S2 rows as `uint32x2`. The default word order is little-endian. Use `wordOrder:
  'high-low'` for high-word-first inputs. Rows already at `resolution` retain their keys and finer
  rows contribute to their ancestors. Invalid or coarser keys, rows with a NaN coordinate and rows
  with a non-finite value are skipped. H3 validity comes from gpu-dggs `dggs_h3_is_valid_cell_id`.
  Optional `values` and `mask` can change each frame.
- **Coordinate space.** `spatialContext` is checked at construction and exposed as a resolved
  field. `positions` are longitude/latitude degrees (default `{coordinateSpace:
  'longitude-latitude', metric: 'none'}`); a planar context throws, because Quadbin keying is
  defined on degrees. Pre-keyed `cells`, `GPUCellRollup` and `GPUCellPyramid` use a `discrete-grid`
  context (default `gridFamily` is `family`): a given `gridFamily` must equal `family`, and a given
  `gridResolution` (the finest resolution of the input keys) must be at least `resolution`. Nothing
  is measured, so only metric `'none'` is accepted.
- **Cell table** (`GPUCellTable`). Capacity is `cells.length`. Rows `[0, status.count)` hold occupied
  cells in ascending key order. Later rows hold the empty key `0xffffffff` in both words, count 0
  and NaN extremes. Columns: `rowCount`, `fixedPointSum` (signed 64-bit words of
  `roundHalfEven(fround(value * sumScale))`, default scale 65536), `sum` (f32
  `fixedPointSum / sumScale`), `minimum` and `maximum`. On overflow the table keeps the smallest keys
  and sets `status.overflow`. That flag describes only this destination. Supply
  `status.count` and `status.overflow` on every table. Each supplied status view
  must hold exactly one packed `uint32` row. Optional
  `status.candidateOverflow` reports source-table loss and is cleared to zero by raw aggregation.
  Rollup destinations and every coarser pyramid level must provide that scalar; a missing scalar
  is rejected at construction. Forward the whole status when reusing a table as input.
  Final `overflow` and `candidateOverflow` publish in separate dispatches, so their one-word
  views may occupy adjacent words (for example byte offsets 0 and 4) in one buffer. All output
  logical byte ranges must remain disjoint. Fields bound together, such as `count`, `overflow`
  and `requiredCount`, also need disjoint storage binding ranges after device-offset alignment.
  Rollup accumulation also binds `rowCount` and `fixedPointSum` writable together: their aligned ranges
  must be disjoint, including at every coarser pyramid level. For one count at byte 0 and one
  sum at byte 8, the logical ranges are disjoint but a 256-byte device alignment makes the
  sum binding start at 0, overlapping the count binding; construction rejects that layout.
  Raw aggregation writes these columns in separate dispatches and accepts that layout.
  Aggregation, rollup, pyramid and comparison constructors capture declared props, table ports
  and status ports once, including inherited or getter-backed fields; unrelated metadata is
  ignored. Replacing caller fields afterwards
  does not change the declared graph. Buffer contents remain per-frame inputs.
- **Accuracy of sums.** The integer sum is exact and order independent only when each scaled row stays within its row clamp,
  the final signed 64-bit total fits, and no source keys or contributions have been lost; the
  values are not: each row is rounded to the nearest multiple of `1 / sumScale` before it is added.
  With the default 65536 that is an absolute error of up to `2^-17` (7.6e-6) per row, a value
  below it adds 0, and a column of constant `1e-4` sums 6.8% high (`7 / 65536` per row). The
  default suits values of about 0.01 and above. For small or very large values pass
  `sumScale: getGPUCellSumScale(maximumMagnitude, maximumRowCount)` (exported beside
  `GPU_CELL_DEFAULT_SUM_SCALE`): the largest normal float32 power of two, clamped to
  `[2^-126, 2^127]`, that keeps `maximumRowCount` rows of that magnitude at most `2^61` when
  that bound is representable. Positive finite magnitudes, including `Number.MIN_VALUE`, are
  accepted; tiny magnitudes select `2^127`. When that upper cap does not constrain the scale,
  float32 rows within a factor of 32 of the maximum are added without rounding at the default
  row count of `2^31`. When it does, even the maximum can be quantized: the normal float32 value
  `1.25 * 2^-126` scales to 2.5, rounds to even at 2, and decodes as `2^-126` (20% low).
  Use one `sumScale` for every table that is rolled
  up or compared together (`GPUCellAggregation`, `GPUCellRollup`, `GPUCellPyramid`,
  `GPUCellTableCompare`).
- **Roll-up.** `GPUCellRollup` reduces a table to a coarser resolution without re-reading rows
  or sorting. Parent keys truncate the cell path (`cellToParent`), which preserves key order.
  Counts and sums agree with direct aggregation when all contributions are retained and no
  intermediate published signed sum saturates. The
  source table's `overflow` and inherited `candidateOverflow` are combined into the parent's
  `candidateOverflow`; its own `overflow` is set only when parent rows exceed its capacity.
  `requiredCount` counts parents formed from retained source cells, so it is a lower bound on
  the full parent requirement after source loss. Growing only the parent destination cannot
  recover cells already dropped by a finer stage.
- **Pyramid.** `GPUCellPyramid` aggregates once at the finest of `resolutions` (listed finest first),
  rolls each level into the next, writes one table per level to `output.levels` and can write
  per-level counts to `output.levelCounts`. Intermediate
  sums and extremes that a coarser level needs become transients. Each level keeps final and
  inherited loss separate, and inherited loss propagates through all remaining coarser levels.
  Read both loss flags for every displayed level. Either flag means that level is incomplete;
  its `levelCounts` entry still reports the number of retained rows.
- **Level selection.** `GPUCellLevelSelection` reads a per-frame `activeLevel` (one `uint32`) and
  writes that level's `status.count`, first row, and the `instanceCount`/`firstInstance` words of indirect
  draw arguments. Optional `status.requiredCount` receives the same selected count; selection
  performs no further capacity clamp, and the supplied level counts may already be clamped.
  Keep it in a small per-frame graph: switching levels rewrites one word and never
  re-runs the pyramid.
  `pyramid.levelFirstRows` and `getCellTableFirstRow` compute first instances relative to the
  buffer origin and require `cells.byteOffset` to be a multiple of the eight-byte cell row.
  A word-aligned view at byte offset 4 is valid for compute. To draw it, bind the vertex buffer
  at `cells.byteOffset` and use first instance zero.

```ts
import {Buffer, type Device} from '@luma.gl/core';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/api';
import {GPUCellPyramid, GPUCellLevelSelection, type GPUCellTable} from '@luma-contributors/analysis/gpu-spatial-analysis';

export function declareCellPyramid(device: Device) {
  const graph = new GPUCommandGraph(device);
  const selectionGraph = new GPUCommandGraph(device);
  const positionsBuffer = device.createBuffer({data: Float32Array.of(0, 0, 1, 0, 2, 0),
    usage: Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC});
  const positions = graph.createDataView(graph.importBuffer(
    {id: 'positions', byteLength: 24, usage: Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC}, positionsBuffer
  ), {format: 'float32x2', length: 3});
  const resolutions = [18, 14, 10, 6, 2];
  const tables: GPUCellTable[] = resolutions.map((resolution) => ({
    cells: createTransientView(graph, `cells-${resolution}`, 'uint32x2', 3),
    rowCount: createTransientView(graph, `counts-${resolution}`, 'uint32', 3),
    status: {
      count: createTransientView(graph, `count-${resolution}`, 'uint32', 1),
      overflow: createTransientView(graph, `overflow-${resolution}`, 'uint32', 1),
      candidateOverflow: createTransientView(graph, `candidate-${resolution}`, 'uint32', 1)
    }
  }));
  // One caller-owned buffer, imported separately into each graph.
  const countsBuffer = device.createBuffer({byteLength: 20, usage: Buffer.STORAGE | Buffer.COPY_SRC});
  const importCounts = (target: GPUCommandGraph) => target.createDataView(
    target.importBuffer({id: 'level-counts', byteLength: 20, usage: Buffer.STORAGE | Buffer.COPY_SRC}, countsBuffer),
    {format: 'uint32', length: 5}
  );
  graph.add(new GPUCellPyramid({family: 'quadbin', positions, resolutions,
    output: {levels: tables, levelCounts: importCounts(graph)}}));
  const activeLevelBuffer = device.createBuffer({data: Uint32Array.of(0), usage: Buffer.STORAGE | Buffer.COPY_DST});
  const activeLevel = selectionGraph.createDataView(selectionGraph.importBuffer(
    {id: 'active-level', byteLength: 4, usage: Buffer.STORAGE | Buffer.COPY_DST}, activeLevelBuffer
  ), {format: 'uint32', length: 1});
  const count = createTransientView(selectionGraph, 'selected-count', 'uint32', 1);
  const drawArguments = createTransientView(selectionGraph, 'draw', 'uint32', 4);
  selectionGraph.add(new GPUCellLevelSelection({levelCounts: importCounts(selectionGraph), activeLevel,
    output: {status: {count}, drawArguments}}));
  // After executing the producer graph, execute the selection graph for each chosen level index.
  activeLevelBuffer.write(Uint32Array.of(1)); // index 1 selects resolution 14; no recompile
  return {graph, selectionGraph, tables, countsBuffer, activeLevelBuffer, positionsBuffer};
}
```

- **Determinism.** Point keys use only integer arithmetic. The longitude column is exact. The
  latitude row is a fixed-point Mercator (`ln(cos t) - ln(sin t)`, Q0.32 polynomials, exact long
  division), so every adapter and the CPU reference agree bit for bit. f32 polynomials would not
  agree, because WebGPU compilers may fuse `a * b + c` (Metal does). Sorting uses one stable
  `GPUSort` when the key path fits 31 bits (Quadbin ≤ 15, H3 ≤ 8, S2 ≤ 14) and two otherwise. Rows
  accumulate with u32 atomics only: counts, 64-bit sums as two words with a carry, and extremes
  as order-preserving keys.
- **Accuracy.** Compared with the f64 quadbin-py formula, the fixed-point row differs for 0% of
  random points up to resolution 8, 0.01% at 12, 0.1% at 16, 1.1% at 20, 17% at 24 and 55% at
  26. It is never off by more than 1 row up to resolution 22, 2 rows at 24 and 5 rows at 26
  (f32 latitudes are not that precise). The column always matches.
- Aligned chunked inputs use fixed tile scratch; packed aggregate outputs remain device-bound. Forward keying of points is Quadbin only.

#### S2 aggregation and rollup

Set `family: 's2'` and pass packed or chunked S2 CellIds at levels 0–30. Chunk boundaries in
`values` and `mask` must match `cells`. S2 keys default to `{coordinateSpace: 'discrete-grid',
gridFamily: 's2', metric: 'none'}`. For longitude/latitude rows, pass `GPUPointToCell`'s S2
output as `cells`. The [S2 hierarchy](https://s2geometry.io/devguide/s2cell_hierarchy) defines
the face and Hilbert prefix used to form each exact parent ID.

Rollup reads the `source.status.count` live rows. Supply canonical little-endian keys at
`sourceResolution` in ascending unsigned order and choose `0 ≤ resolution ≤ sourceResolution ≤ 30`.
Every output table uses that same word order and unsigned ordering. Table status views hold one
packed `uint32` each. Supply `count` and `overflow` for every table and `candidateOverflow` for
rollup destinations. Rollup rejects `source.status.complete` at construction. Use `overflow` and
`candidateOverflow` to carry source loss. After source loss, `requiredCount` is a lower bound.

Pass a strictly decreasing list such as `resolutions: [30, 15, 0]` to `GPUCellPyramid` and
supply one output table per level. A row coarser than the finest requested level is skipped at
the first stage and never contributes to later levels. The S2 level range admits at most 31
tables, subject to the device's binding limits and the 32,768-command whole-pyramid estimate.
Rollup counts and fixed-point sums match direct aggregation when all contributions are retained
and no intermediate published sum saturates. Request `sumOverflow` on a level to receive its
saturation flag, including saturation inherited from finer levels.

#### How it computes

{/* lens:GPUCellAggregation */}

::lens{scenario=gpu-spatial-analysis.cell-aggregation rung=datum datum=0 caption="The first occupied cell: its key and how many places fell inside"}

::lens{scenario=gpu-spatial-analysis.cell-aggregation rung=formula caption="Cell count is the number of accepted rows keyed into the cell"}

::lens{scenario=gpu-spatial-analysis.cell-aggregation rung=kernel caption="Key, sort, scan segment heads, then atomic adds into table rows"}

::lens{scenario=gpu-spatial-analysis.cell-aggregation rung=graph caption="Keying, radix sort, head scan and the per-cell reduction nodes"}

{/* lens:GPUCellRollup */}

::lens{scenario=gpu-spatial-analysis.cell-rollup rung=datum datum=0 caption="The first parent cell: its count is the sum of its children"}

::lens{scenario=gpu-spatial-analysis.cell-rollup rung=formula caption="Parent counts are integer sums of child counts, so totals are conserved"}

::lens{scenario=gpu-spatial-analysis.cell-rollup rung=kernel caption="Truncate each key to its parent, scan heads, reduce children per parent"}

::lens{scenario=gpu-spatial-analysis.cell-rollup rung=graph caption="One roll-up node reads the source table and writes the parent table"}

{/* lens:GPUCellPyramid */}

::lens{scenario=gpu-spatial-analysis.cell-pyramid rung=datum datum=0 caption="The first zoom-16 cell: its count rolled up through zoom 17"}

::lens{scenario=gpu-spatial-analysis.cell-pyramid rung=formula caption="Each level sums the counts of the finer level below it"}

::lens{scenario=gpu-spatial-analysis.cell-pyramid rung=kernel caption="Aggregation kernels at level 0, roll-up kernels for each coarser level"}

::lens{scenario=gpu-spatial-analysis.cell-pyramid rung=graph caption="One aggregation, two chained roll-ups and the level-count packing node"}

{/* lens:GPUCellLevelSelection */}

::lens{scenario=gpu-spatial-analysis.cell-level-selection rung=datum datum=0 caption="The first cell of the selected zoom-17 level and its count"}

::lens{scenario=gpu-spatial-analysis.cell-level-selection rung=formula caption="The level is the active index clamped to the last level"}

::lens{scenario=gpu-spatial-analysis.cell-level-selection rung=kernel caption="One thread reads the active level and writes its count and first row"}

::lens{scenario=gpu-spatial-analysis.cell-level-selection rung=graph caption="A single selection node beside the pyramid it reads"}

### `GPUPointToCell` and `GPUCellGeometry`

**`GPUPointToCell`** — Keys longitude/latitude points to 64-bit cell keys of a discrete global grid family at one resolution.

::lens{scenario=gpu-spatial-analysis.point-to-cell rung=result caption="Grey: every 4th Wicker Park place · blue: the H3 resolution-9 cell each falls in"}

**`GPUCellGeometry`** — Decodes cell keys to centres and boundary polygons in longitude/latitude degrees.

::lens{scenario=gpu-spatial-analysis.cell-geometry rung=result caption="Blue: H3 resolution-9 cell boundaries · grey: the places they were keyed from"}

Keys points to discrete global grid cells and turns cells back into centres and boundary
polygons. This covers the most common Studio/CARTO preprocessing step ("lng/lat column to H3")
and the geometry needed to draw any DGGS cell column. Keys are 64-bit `uint32x2` little-endian
`(low, high)` words, which is the Arrow `Uint64` layout that `GPUCellAggregation` pre-keyed rows
and `GPUH3CellProjection` read. The zero key means "no cell".

- **Families** (`GPUCellIndexFamily`) and their resolutions:

  | Family | Resolutions | Notes |
  | --- | --- | --- |
  | `'quadbin'` | 0-26 | integer keys, exact |
  | `'h3'` | 0-15 | float32 input: zero mismatches observed through res 4 |
  | `'quadkey'` | 1-29 | packed: length in bits 58-63, base-4 digits |
  | `'geohash'` | 1-12 | packed: length in bits 60-63, base-32 characters, i.e. the lng/lat bit interleave |
  | `'s2'` | levels 0-30 | standard S2CellId |

  The quadkey and geohash packings are the layouts the shadertools `dggs` decoders read.
- **`GPUPointToCell`.**
  - Input is `positions` (lng/lat `float32x2`) and an optional `mask`. Output is `cells` and an
    optional `validity`, one row per input row.
  - Masked and non-finite rows get the zero key. The resolution is compile-time.
  - Rewriting positions or the mask re-encodes without recompiling.
  - `spatialContext` (optional) must be longitude/latitude without a metric, which is also the
    default; planar contexts throw. `GPUCellGeometry` takes cell ids, so it has no `spatialContext`
    prop; its decoded `centers` and `boundaries` are described by `outputSpatialContext`.
- **`GPUCellGeometry`.**
  - Input is `cells` (`wordOrder` option).
  - Outputs are `centers` (lng/lat) and optional `boundaries` with a fixed `maximumVertexCount`
    stride and `vertexCounts`. Families are the five above plus `'a5'`.
  - An invalid key (the zero key included) gets a `NaN` centre, vertex count 0 and zero boundary
    rows. The optional `validity` output (`uint32`, 1 for a valid cell, 0 otherwise) follows luma.gl
    `GPUDGGSCellProjection`, which decodes H3 and A5 centres with the same shader functions but
    writes a zero centre for an invalid cell.
  - The default H3 stride is 10, which stores every vertex in h3-js `cellToBoundary` order,
    including distortion vertices and pentagons. Allocate ten longitude/latitude pairs per cell.
    With an explicit H3 stride of 6 through 9, `vertexCounts` reports the number of stored
    vertices, clipped to the stride.
  - Quadbin, quadkey, geohash and S2 have 4 vertices; A5 has 5.
  - `edgeModel` and `outputSpatialContext.edgeModel` are `'great-circle'` for H3, S2 and A5,
    and `'linear'` for quadbin, quadkey and geohash. Before linear polygon consumers, prepare
    great-circle boundaries with `GPULonLatPolygonPreparation`; see the
    [H3 edge-deviation table](#gpucellsetoutline) below.

```ts
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {GPUPointToCell, GPUCellGeometry} from '@luma-contributors/analysis/gpu-spatial-analysis';

export function addOperatorsCellsExample2(graph: GPUCommandGraph, inputs: {
  positions: NonNullable<ConstructorParameters<typeof GPUPointToCell>[0]['positions']>;
  cells: NonNullable<NonNullable<ConstructorParameters<typeof GPUPointToCell>[0]['output']>['cells']>;
  centers: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellGeometry>[0]['output']>['centers']>;
  // Allocate cells.length * 10 float32x2 pairs for the default H3 stride.
  boundaries: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellGeometry>[0]['output']>['boundaries']>;
  vertexCounts: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellGeometry>[0]['output']>['vertexCounts']>;
}) {
  const {positions, cells, centers, boundaries, vertexCounts} = inputs;
  graph.add(new GPUPointToCell({family: 'h3', resolution: 8, longitudePolicy: 'wrap', precision: 'double-single', positions, output: {cells}}));
  graph.add(new GPUCellGeometry({
    family: 'h3', cells,
    output: {centers, boundaries, vertexCounts}
  }));
}
```

- **Exactness and accuracy.**
  - Quadbin, quadkey and geohash keying is integer-only and equals the BigInt oracles bit for bit
    on every device.
  - The default float32 indexing routes for S2 and H3 use float32 sphere math. Zero mismatches in the coarse-resolution samples are
    observations, not guarantees at arbitrary boundaries. The fixture's edge-neighbour observation
    for S2 holds only through level 22; at finer levels a float32 face coordinate can skip many cells.
    At `(7°, 0°)`, level 30, the float64 face-I coordinate is 628013611, while float32 `st * 2^30`
    in that face region has a spacing of 64: even the nearest grid coordinate differs by 21 columns.
    Use the sampled series above and the application's boundary-error tolerance, rather than a
    universal usable-level recommendation.

    | Family | Observed uniform-point mismatch rate vs float64 (float32 inputs) |
    | --- | --- |
    | H3 vs h3-js | 0 at res 0–4, 1e-4–4e-4 at 5–8, 1e-3 at 9, 2e-3 at 10, 1.8% at 12, 28% at 15 |
    | S2 | 0 observed through 10, 1e-4 at 11, 5e-4 at 12, .0026 at 15, .066 at 20, .26 at 22, .78 at 24; nearly all at 26–30 |

  - Geometry matches h3-js / oracles within about 3e-5 degrees.

#### Fine-resolution S2 point indexing

Use `family: 's2'`, `precision: 'double-single'` and a `resolution` from 26 through 30 to select
the S2 face and cell with double-single intermediates. Float32 remains the default for levels
0–30. Positions are still `float32x2` longitude/latitude pairs in degrees, so input packing
sets a limit on coordinate precision. For chunked input, align the mask, cells and optional
validity with the position chunks.

```ts
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {GPUPointToCell} from '@luma-contributors/analysis/gpu-spatial-analysis';

export function addFineS2PointIndex(
  graph: GPUCommandGraph,
  positions: GraphDataView<'float32x2'>,
  cells: GraphDataView<'uint32x2'>,
  validity: GraphDataView<'uint32'>,
  unresolvedCount: GraphDataView<'uint32'>
) {
  graph.add(new GPUPointToCell({
    family: 's2',
    resolution: 30,
    precision: 'double-single',
    positions,
    output: {cells, validity, status: {unresolvedCount}}
  }));
}
```

The route writes little-endian `uint32x2` S2CellIds. It withholds a key when the gap between the
two largest absolute unit-vector components, or the distance from either normalized `st`
coordinate to the nearest cell edge, rounds to a float32 value at most `2^-38`. Both forms
compute the edge distance relative to `1/2` to retain small offsets. The guard covers exact face
seams, projected grid lines and clamped poles. Withheld rows get the zero key and zero validity.

The optional `output.status.unresolvedCount` is a single packed caller-owned `uint32` row. Each
submission overwrites it with the number of finite, unmasked rows withheld across all chunks.
Requesting the count uses one graph-owned flag word per position and a sum reduction. Its command
estimate uses the reduction depth of each nonempty chunk and the depth of the partial-count merge.
The count may occupy a disjoint range of the key buffer because the writes use separate dispatches.

The CPU twin computes the boundary distances in binary64. The GPU uses double-single
intermediates. Both compare float32-rounded distances, and their intermediate values can differ
close to a rounding cutoff.

#### How it computes

{/* lens:GPUPointToCell */}

::lens{scenario=gpu-spatial-analysis.point-to-cell rung=datum datum=0 caption="Place 0: its longitude/latitude and the H3 key written for it"}

::lens{scenario=gpu-spatial-analysis.point-to-cell rung=kernel caption="One thread per place runs the H3 face, IJK and digit encoder"}

::lens{scenario=gpu-spatial-analysis.point-to-cell rung=graph caption="A single keying node: positions in, 64-bit cell keys out"}

{/* lens:GPUCellGeometry */}

::lens{scenario=gpu-spatial-analysis.cell-geometry rung=datum datum=0 caption="Cell 0: its centre and the six boundary vertices decoded from its key"}

::lens{scenario=gpu-spatial-analysis.cell-geometry rung=kernel caption="One thread per key decodes the centre and boundary vertices into fixed strides"}

::lens{scenario=gpu-spatial-analysis.cell-geometry rung=graph caption="A single decode node: cell keys in, centres, boundaries and counts out"}

### `GPUCellTopology` and `GPUCellCompaction`

`GPUCellCompaction`: Supports H3, Quadbin and S2. S2 levels are 0–30; compaction expansion depth is
at most 15. S2 covering uses level-15 center containment, rather than exact polygon intersection.

**`GPUCellTopology`** — Expands each cell key to its grid disk, ring, parent or children as a fixed-stride row.

::lens{scenario=gpu-spatial-analysis.cell-topology rung=result caption="Blue: the radius-4 disk around the central place, shaded by grid steps from its cell"}

**`GPUCellCompaction`** — Merges complete sibling sets of cells into parents (compact) or expands cells to descendants (uncompact).

::lens{scenario=gpu-spatial-analysis.cell-compaction rung=result caption="Grey: 49 resolution-9 cells, two masked out · blue: the merged set, resolutions 8 and 9"}

Cell topology for Quadbin, H3 and S2 keys stored as `uint32x2` little-endian `(low, high)` words.
`GPUCellCompaction` supports Quadbin, H3 and S2 (levels 0–30; expansion depth at most 15).
This is the Arrow `Uint64` layout used by `GPUCellAggregation`. Inputs also accept
`wordOrder: 'high-low'`. A zero key means "no cell" in every output.

Both consume cell keys, not positions, so neither takes a `spatialContext`.

- **`GPUCellTopology`** writes a fixed fan-out row per input cell, with stride from
  `getCellTopologyStride(family, operation)`:
  - `{type: 'disk', k}`: `gridDisk` / `gridDiskDistances`, sorted by (distance, key). Optional
    `distances` column.
  - `{type: 'ring', k}`: `gridRing`, sorted by key.
  - `{type: 'parent', resolution}`: `cellToParent`.
  - `{type: 'children', resolution, inputResolution}`: `cellToChildren`, in ascending key order.
  - Rows are zero padded and an optional `counts` column gives the valid entries per row. `k` is at
    most 8 and the children stride at most 4096 (H3 depth 4, Quadbin/S2 depth 6). Invalid, masked
    or wrong-resolution rows give zero rows.
- **H3 neighbors are exact.** `H3_NEIGHBOR_WGSL` ports H3's `h3NeighborRotations`: base-cell
  neighbor and rotation tables, class II/III digit carry tables and pentagon clockwise-offset
  faces. Disks and rings are a bounded breadth-first search per thread over the six neighbor
  steps. The search is integer-only and exact across icosahedron faces and pentagons. A pentagon's
  disk has fewer cells, and the rest of the row is zero padded.
- **Quadbin neighborhoods** use Chebyshev distance on tile column and row (`QUADBIN_KRING`
  style). Columns wrap across the antimeridian. Rows are clipped at the poles. A tile that the wrap
  reaches twice at small zoom levels appears once.
- **S2 neighborhoods** count steps across the four edge neighbors, including exact integer
  cube-face transitions through level 30. A diagonal contact is not a step. Disks have stride
  `2k(k+1)+1`, rings `4k` (both 1 at `k = 0`); these are flat square-grid upper bounds, so
  cube corners and small levels leave zero padding. Output order is (distance, key) for disks
  and key for rings. Parents accept mixed levels; children require the declared `inputResolution`
  and enumerate every descendant in ascending Hilbert-key order. `GPUS2CellHierarchy` remains
  available for its compatibility statuses, immediate children, edge-neighbor slots and leaf ranges.
- **`GPUCellCompaction`** handles sets of cells:
  - `{type: 'compact', minimumResolution?}` (`compactCells`): input is cells at one resolution,
    which are sorted unless `sorted: true` and then deduplicated. It replaces every complete
    sibling set by its parent, recursively: 4 children for Quadbin, 7 for an H3 hexagon, and for an
    H3 pentagon 6 at depth 1, `(5 * 7^d + 1) / 6` in general.
  - `{type: 'uncompact', resolution, maximumDepth?}` (`uncompactCells`): count, scan, then emit
    the descendants at `resolution`.
  - Both write a capacity-bounded `{cells, status: {count, requiredCount?, overflow, droppedCount?}}`.
    Compact output is in ascending canonical key order. Uncompact output is ascending when the
    input is in path order.

```ts
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {GPUCellTopology, GPUCellCompaction} from '@luma-contributors/analysis/gpu-spatial-analysis';

export function addOperatorsCellsExample4(graph: GPUCommandGraph, inputs: {
  cells: NonNullable<ConstructorParameters<typeof GPUCellTopology>[0]['cells']>;
  diskCells: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellTopology>[0]['output']>['cells']>;
  distances: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellTopology>[0]['output']>['distances']>;
  counts: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellTopology>[0]['output']>['counts']>;
  source: NonNullable<ConstructorParameters<typeof GPUCellCompaction>[0]['source']>;
  candidateOverflow: GraphDataView<'uint32'>;
  compacted: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellCompaction>[0]['output']>['cells']>;
  count: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUCellCompaction>[0]['output']>['status']>['count']>;
  overflow: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUCellCompaction>[0]['output']>['status']>['overflow']>;
}) {
  const {cells, diskCells, distances, counts, source, candidateOverflow, compacted, count, overflow} = inputs;
  graph.add(new GPUCellTopology({
    family: 'h3', operation: {type: 'disk', k: 2},
    cells, output: {cells: diskCells, distances, counts}   // diskCells.length = rows * 19
  }));
  graph.add(new GPUCellCompaction({
    family: 'h3', operation: {type: 'compact', resolution: 9},
    source, output: {cells: compacted, status: {count, overflow, candidateOverflow}}
  }));
}
```

- **Determinism.** All operations are integer-only, with fixed sort orders. GPU results equal the
  CPU oracles (h3-js and BigInt Quadbin) bit for bit, including padding.

#### How it computes

{/* lens:GPUCellTopology */}

::lens{scenario=gpu-spatial-analysis.cell-topology rung=datum datum=0 caption="Disk cell 0: the input cell itself at grid distance 0"}

::lens{scenario=gpu-spatial-analysis.cell-topology rung=kernel caption="One thread per input cell walks the six neighbour steps breadth first"}

::lens{scenario=gpu-spatial-analysis.cell-topology rung=graph caption="A single topology node: cell keys in, disk cells and distances out"}

{/* lens:GPUCellCompaction */}

::lens{scenario=gpu-spatial-analysis.cell-compaction rung=datum datum=0 caption="Compacted cell 0: the lowest key after sorting and merging"}

::lens{scenario=gpu-spatial-analysis.cell-compaction rung=kernel caption="Sort, deduplicate, then ancestor-completeness checks merge sibling sets"}

::lens{scenario=gpu-spatial-analysis.cell-compaction rung=graph caption="Sort, scan and compaction passes between input cells and the bounded table"}

### `GPUCellGridPath` and `GPUCellMeasures`

`GPUCellGridPath`: Supports H3, Quadbin and S2 paths. Aligned GraphVectorView cell-pair and mask
rows support chunked input; complete fixed-stride paths stay within one output chunk.

**`GPUCellGridPath`** — Computes H3, Quadbin or S2 grid distance and the cells of the grid path between origin and destination cells.

::lens{scenario=gpu-spatial-analysis.cell-grid-path rung=result caption="Grey: 7 origin places · blue: grid-path cell centres to the central place"}

**`GPUCellMeasures`** — Computes the spherical area, perimeter, ordered edge lengths and pentagon flag of H3, S2 and Quadbin cells.

::lens{scenario=gpu-spatial-analysis.cell-measures rung=result caption="Blue: 160 H3 resolution-9 cells by spherical area, 106,248–106,278 m², near-equal here"}

H3/S2/Quadbin grid paths and cell measures, integer-exact where possible.

`GPUCellGridPath` consumes cell keys, so it takes no `spatialContext`.

- **`GPUCellGridPath`** (h3 `grid_distance`, `grid_path_cells`, `are_neighbor_cells`): per pair,
  `origins` and `destinations` (`uint32x2`) give `output.distances` (the H3 `gridDistance`, or
  `GPU_CELL_GRID_DISTANCE_UNDEFINED` = `0xffffffff` where H3 fails: invalid input, resolution mismatch,
  non-adjacent base cells, behind a pentagon's deleted sector, masked), `output.cells` (`gridPathCells`,
  stride `maximumPathLength` up to 256, zero padded) and `output.counts` (the true length `distance + 1`;
  above `maximumPathLength` means overflow, 0 means no path). Omit `cells` for distance only;
  `are_neighbor_cells` is `distance == 1`. It is `cellToLocalIjk` with pentagon rotations and an
  integer cube-round. Known deviations: about 0.2% of random pairs differ from H3 by one adjacent cell at
  exact rounding ties (H3 rounds with double noise), and paths crossing pentagon base cells fail
  (`counts = 0`) in about 6% of those cases. Distances matched h3 4.5.0 on 355 of 355 pairs, failures
  included.
- **`GPUCellMeasures`** (h3 `cell_area`, `edge_length`, `is_pentagon`): `areas` (square meters),
  `perimeters`, `edgeLengths` (stride `maximumEdgeCount` 6 to 10 for H3, 4 to 10 for S2/Quadbin;
  defaults to 6 for H3 and 4 otherwise), `edgeCounts` and `pentagons`. H3 edges follow
  `cellToBoundary`; S2 follows geometry face-UV order `(00, 01, 11, 10)`. Quadbin follows north, east, south,
  west: north/south run along parallels and east/west along meridians. Invalid keys give all-zero
  rows, valid S2/Quadbin cells have four edges and a zero pentagon flag, and edges beyond the
  cell count are zero. `maximumEdgeCount` never truncates `edgeCounts`, areas or perimeters. **Breaking:** outputs used to
  be kilometers; meters are now the default and kilometers need an explicit `units: 'kilometers'`
  (then areas are square kilometers). The sphere is the WGS84 authalic sphere
  (`GPU_EARTH_AUTHALIC_RADIUS_METERS`, replacing the removed `GPU_CELL_MEASURES_EARTH_RADIUS_KM`), and
  the instance's `measures` field is the machine-readable description (`lengthModel: 'great-circle'`,
  `areaModel: 'sphere-polygon'`, units, for H3/S2; `lengthModel: 'sphere-parallel-meridian'` and
  `areaModel: 'sphere-rectangle'` for Quadbin). Cell identifiers carry no coordinates, so the class has no
  `spatialContext`. Single-face hexagons are exact from lattice
  offsets, within 1e-6 relative at resolutions 0 to 15. Pentagons and cells straddling a face edge use f32
  boundary vectors, which resolve about 0.4 m on the ground: measured relative error 6e-7 at resolution 0,
  5e-5 at 3 and 4, at most 5e-4 up to resolution 8 and 2e-2 at 9 and 10 (areas alone: 2e-5 at 4, 1.5e-4 at 8,
  5e-3 at 9 and 10), so treat them as unreliable beyond resolution 10. S2 uses stable local quadratic
  increments through level 30. Quadbin uses hyperbolic difference identities through zoom 26;
  its root cell covers the full Mercator band and excludes the polar caps. Use a relative tolerance
  of 3e-6 for S2/Quadbin GPU measures. The CPU twin `computeCellMeasuresOnCPU` and
  `CPUCellMeasuresOperation` support the same families, units, word orders and output layouts;
  binary64 vector differences serve as an independent S2 evaluation.
  Set `precision: 'double-single'` to use the published luma.gl double-single shader module for H3
  boundary projection, face-edge intersections and spherical-vector differences, including
  pentagons and face-crossing cells above resolution 10. S2 uses double-single quadratic-map
  coordinates and local increments, and Quadbin uses double-single Mercator coordinates and
  hyperbolic functions. The option is compile-time; it changes neither ports nor float32 output
  formats. It defaults to `'float32'`, preserving the existing evaluation. GPU/CPU parity specs
  require relative tolerances of 2e-5 for H3 and 3e-6 for S2/Quadbin. The CPU twin accepts either option and computes
  in binary64 for both. The double-single path costs more arithmetic per row and should be selected when
  the precision is needed. Both graph operation forms
  infer the same default edge stride from `family`. Open: directed edges and vertexes.

#### How it computes

{/* lens:GPUCellGridPath */}

::lens{scenario=gpu-spatial-analysis.cell-grid-path rung=datum datum=0 caption="Pair 0: origin place, grid distance and the cells on its path"}

::lens{scenario=gpu-spatial-analysis.cell-grid-path rung=formula caption="Grid distance is the spread of the cube-coordinate differences"}

::lens{scenario=gpu-spatial-analysis.cell-grid-path rung=kernel caption="Local IJK conversion, distance, then cube-rounded interpolation of path cells"}

::lens{scenario=gpu-spatial-analysis.cell-grid-path rung=graph caption="A single grid-path node: origin and destination keys in, paths out"}

{/* lens:GPUCellMeasures */}

::lens{scenario=gpu-spatial-analysis.cell-measures rung=datum datum=0 caption="Cell 0: area and perimeter, with the hexagon flag"}

::lens{scenario=gpu-spatial-analysis.cell-measures rung=formula caption="Area sums spherical triangles from the cell centre to each edge"}

::lens{scenario=gpu-spatial-analysis.cell-measures rung=kernel caption="One thread per cell decodes the boundary and sums edge lengths and areas"}

::lens{scenario=gpu-spatial-analysis.cell-measures rung=graph caption="A single measures node: cell keys in, areas and perimeters out"}

### `GPUCellCover`

Supports H3, Quadbin and S2. S2 compaction/outline levels are 0–30 and compaction expansion
depth is at most 15. S2 covering is limited to level-15 center containment, rather than exact
polygon intersection.

Polyfills polygons into H3, Quadbin or S2 cells, emitting (feature id, cell) pairs.

::lens{scenario=gpu-spatial-analysis.cell-cover rung=result caption="Grey: 17 community areas · blue: 163 resolution-8 H3 cells whose centres fall inside"}

Polyfills polygons (with holes) into Quadbin, H3 or S2 cells, like CARTO `QUADBIN_POLYFILL` /
`H3_POLYFILL` and h3-js `polygonToCells`. The result is `(feature id, cell)` pairs that feed
`GPUCellAggregation` pre-keyed rows, `GPUKeyLookup` and `GPUCellCompaction`.

Maximum: `candidateCapacity` is at most `getGPUCellCoverMaximumCandidateCapacity(device)` (2^24 on a default device), and with the edge-slab index `positions.length + edgeSlabEntryCapacity` is at most `getGPUCellCoverMaximumEdgeSlabEntryCount(device)` (2^24).

- **Inputs.** Polygon features use the four-level layout: `positions`
  (lng/lat `float32x2`), `featureOffsets`, `polygonOffsets`, `ringOffsets`, and optional
  `featureIds`. Geometry is planar in lng/lat degrees, as in h3-js and turf. Containment is
  even-odd over all rings, decided exactly (exact orientation signs, a cell centre exactly on an edge
  resolved by the shared Simulation-of-Simplicity tie rule of `utils/exact-geometry-wgsl.ts`).
  `spatialContext` defaults to, and must be, longitude/latitude without a
  metric and with linear edges (planar contexts and great-circle edges throw).
- **Antimeridian and poles.** A feature with a non-pole edge whose raw longitude difference exceeds
  180 degrees gets no cells and increments `output.status.invalidCount`; prepare it with
  `GPULonLatPolygonPreparation` first. Pre-split multipolygons and same-pole edges are accepted,
  including split Fiji and Natural-Earth Antarctica. Empty rings contribute no bounds.
  Full-width features enumerate full-width lattices; with `candidateEnumeration: 'bounds'`,
  provision `candidateCapacity` accordingly and inspect `candidateCount` and `candidateOverflow`.
  A feature reaching past the cover's latitude limit
  (89 degrees for H3, 85.051129 for Quadbin) loses its polar cells and is counted in the optional
  legacy `output.status.uncertainCount`. This is missing coverage, not resolved fallback.
  Optional `status.complete` is zero for clipping or rejected features, independently of the
  capacity flags. Without a `complete` destination, those conditions suppress `status.count`
  to zero. Diagnostic selection never controls this behavior. Status is rewritten on every
  encoding, so a clean replay restores completeness and readable output.
- **Containment.**
  - `'center'`: the cell centre is inside the polygon.
  - `'full'`: the cell lies inside the polygon.
  - `'intersects'`: the cell interior meets the polygon.
  - Quadbin supports all three modes. A Quadbin tile is an axis-aligned lng/lat rectangle, so
    `full` and `intersects` are exact edge-versus-open-rectangle tests. H3 supports `'center'`
    only.
- **Candidates.** Quadbin tests the integer-exact tile range of each feature's bounding box. H3
  lays a lng/lat lattice over the bounding box, with spacing below half the minimum H3 inradius at
  that resolution (measured from h3-js; the minimum sits next to a pentagon). The longitude spacing
  is taken at the feature's most equatorward latitude (0 when it spans the equator), so tall
  features are oversampled toward the pole rather than missing cells nearer the equator. Each lattice point
  indexes its cell with `cellIndexH3FromLngLat`. The cell is emitted only from the lattice point
  nearest its centre, so every cell whose centre lies in the polygon is emitted exactly once with
  no sort.
- **Sparse polygons (`candidateEnumeration`).** A thin diagonal polygon (a river, a road buffer, a
  coastline strip) or a sparse multipolygon has a bounding box that is mostly empty, so testing every
  box cell is wasteful and can overflow `candidateCapacity`. Both lattices are axis aligned in
  degree space (Quadbin tile rows are latitude bands, H3 sample rows are constant-latitude lines),
  so per lattice row the cells that can be accepted lie in x intervals that are found by a boundary
  trace plus a scanline fill, and only cells in those intervals are candidates:
  - The boundary trace emits, for every edge and every row its y range touches, the x span of the
    edge part inside the row band. The scanline fill takes the crossings of every edge with the
    row's test line (half-open in y, so a vertex on the line counts once), sorts them by row and x
    (stable radix sorts) and pairs them even-odd over all rings, which gives the interior intervals.
  - Spans and interior intervals are swept per row, grown by a proven f32 slack (a few ulps of
    the crossing, plus half a column for H3, whose accepted centre rounds to the lattice point) and
    converted to disjoint column runs. The exact test, the cell order and the output are unchanged,
    bit for bit, because the intervals contain every cell the test can accept.
  - `candidateEnumeration: 'bounds' | 'scanline' | 'auto'` (compile-time, default `'auto'`). With
    `'auto'` the stage is built when `candidateCapacity` is at least 65536, and each feature picks
    the scanline runs on the GPU when its box has more than four times as many cells as the
    scanline work (twice the rows plus the edge-row slots). A feature that does not fit
    `scanlineSlotCapacity` (default `min(candidateCapacity, 2^20, max(16 * vertices, 16384))`),
    has a non-finite vertex or would enumerate 2^32 candidates keeps its bounding box. The built
    stage runs a fixed set of passes (two sorts and several scans over three events per slot)
    whether or not a feature uses it, so size `scanlineSlotCapacity` to the polygons at hand or use
    `'bounds'` for compact polygons only.
  - `candidateCapacity` counts enumerated candidates, so with the stage it covers far larger
    bounding boxes of thin or sparse polygons. `output.status.candidateCount` (optional) reports the
    unclamped enumerated total.
- **Output.** `{featureIds, cells (uint32x2 little-endian),
  status: {count, requiredCount?, overflow, candidateOverflow, complete?, candidateCount?, invalidCount?, uncertainCount?}}`. `status.overflow` means only that accepted cells exceeded the final
  cell capacity; `status.candidateOverflow` means only candidate-capacity truncation.
  For H3/Quadbin, optional `complete` is 1 only without either capacity loss, latitude clipping
  or rejected antimeridian features. Without that destination, clipping/rejection suppresses
  count to zero. `requiredCount` still sizes accepted retained candidates, not the whole cover
  after any loss. The S2 route rejects `complete`; use its capacity flags and diagnostics.
  Order is by feature, then candidate order; keys may repeat across features.
  Direct counted compaction accepts this order: pass `{cells, status}` as its `source`, including
  `complete` when selected. Its shared loss reader recognizes zero completeness as inherited loss.
  It publishes that loss through its optional `candidateOverflow`, or suppresses count when that
  destination is absent. Its final capacity `overflow` stays separate.
  An outline requires ascending, distinct keys. Prepare the live prefix with counted compaction
  using `minimumResolution: resolution` to sort and deduplicate without merging to coarser cells,
  then pass that counted output to the outline. `GPUCellCompactionInput` and
  `GPUCellSetOutlineInput` name these two public constructor declarations, as illustrated below.
  The pipeline is count, scan, test, scan, write, with no atomic append, so it is deterministic.

```ts
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPUCellCover, GPUCellCompaction, GPUCellSetOutline,
  type GPUCountedCellSource, type GPUCellCompactionInput, type GPUCellSetOutlineInput
} from '@luma-contributors/analysis/gpu-spatial-analysis';

export function addOperatorsCellsExample6(graph: GPUCommandGraph, inputs: {
  positions: NonNullable<ConstructorParameters<typeof GPUCellCover>[0]['positions']>;
  featureOffsets: NonNullable<ConstructorParameters<typeof GPUCellCover>[0]['featureOffsets']>;
  polygonOffsets: NonNullable<ConstructorParameters<typeof GPUCellCover>[0]['polygonOffsets']>;
  ringOffsets: NonNullable<ConstructorParameters<typeof GPUCellCover>[0]['ringOffsets']>;
  featureIds: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellCover>[0]['output']>['featureIds']>;
  cells: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellCover>[0]['output']>['cells']>;
  count: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUCellCover>[0]['output']>['status']>['count']>;
  overflow: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUCellCover>[0]['output']>['status']>['overflow']>;
  candidateOverflow: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUCellCover>[0]['output']>['status']>['candidateOverflow']>;
}) {
  const {positions, featureOffsets, polygonOffsets, ringOffsets, featureIds, cells, count, overflow, candidateOverflow} = inputs;
  graph.add(new GPUCellCover({
    family: 'h3', resolution: 8, containment: 'center',
    positions, featureOffsets, polygonOffsets, ringOffsets,
    candidateCapacity: 1 << 22,
    output: {featureIds, cells, status: {count, overflow, candidateOverflow}}
  }));
}

export function addCountedCoverOutline(graph: GPUCommandGraph, inputs: {
  family: GPUCellCompactionInput['family'];
  resolution: number;
  cover: GPUCountedCellSource;
  sorted: GPUCellCompactionInput['output'];
  outline: GPUCellSetOutlineInput['output'];
}) {
  const {family, resolution, cover, sorted, outline} = inputs;
  const compaction = new GPUCellCompaction({family, source: cover,
    operation: {type: 'compact', resolution, minimumResolution: resolution}, output: sorted});
  graph.add(compaction);
  const boundary = new GPUCellSetOutline({family, source: sorted, output: outline});
  graph.add(boundary);
  return {compaction, boundary};
}
```

- **Accuracy.**
  - Quadbin results equal an f32-faithful CPU oracle at resolutions 3-10 in all modes. Compared
    with an independent f64 centre test there were 0 disagreements.
  - H3 `center` matches h3-js `polygonToCells` exactly at resolutions 3-7. At 8-10 it differs on
    12 of about 75,000 cells. Each of those cells has its centre within 5e-5 degrees of a polygon
    edge, where the f32 centre differs from the f64 one.
  - An f64 simulation of the lattice rule matches h3-js exactly, so the spacing never misses a
    cell.

`output.core` is an optional `uint32` column parallel to `output.featureIds` (the same length): 1 for a core
cell (a Mosaic chip, provably inside the feature) and 0 for a border cell. It works for every containment
and both families. It is conservative: a cell is core only when its center is inside and no polygon edge
enters the cell (for H3, its boundary bounding box) grown by 2e-4 degrees plus 0.1% of the cell size.
Border cells can still lie entirely inside. A join can skip the exact point-in-polygon test for points whose
cell is core.

#### How it computes

{/* lens:GPUCellCover */}

::lens{scenario=gpu-spatial-analysis.cell-cover rung=datum datum=0 caption="Cell 0: its H3 key and the area it covers"}

::lens{scenario=gpu-spatial-analysis.cell-cover rung=kernel caption="Count, scan, test, scan and write passes enumerate and test candidate cells"}

::lens{scenario=gpu-spatial-analysis.cell-cover rung=graph caption="Candidate counting, exact containment and bounded emission as one graph"}

### `GPUCellSetOutline`

Supports H3, Quadbin and S2. S2 compaction/outline levels are 0–30 and compaction expansion
depth is at most 15. S2 covering is limited to level-15 center containment, rather than exact
polygon intersection.

Finds the boundary edges of a sorted H3, Quadbin or S2 cell set and chains them into closed rings.

::lens{scenario=gpu-spatial-analysis.cell-set-outline rung=result caption="Grey: 163 covering H3 cells · blue: one closed ring chained from 140 exposed edges"}

The boundary edges of a set of H3, Quadbin or S2 cells, the `cellsToMultiPolygon` outline. Set `rings` to chain
the edges into closed rings with shells and holes on the GPU ([`GPUSegmentRingAssembly`](#gpusegmentringassembly)).

It consumes cell keys, so it takes no `spatialContext`; the segments and rings it produces are
longitude/latitude degrees. `edgeModel` and `outputSpatialContext.edgeModel` are `'great-circle'`
for H3 and `'linear'` for Quadbin; `outputSpatialContext.metric` is `'none'`.

```ts
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {GPUCellSetOutline} from '@luma-contributors/analysis/gpu-spatial-analysis';

export function addOperatorsCellsExample8(graph: GPUCommandGraph, inputs: {
  source: NonNullable<ConstructorParameters<typeof GPUCellSetOutline>[0]['source']>;
  groups: NonNullable<ConstructorParameters<typeof GPUCellSetOutline>[0]['groups']>;
  rows: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellSetOutline>[0]['output']>['rows']>;
  segmentCells: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellSetOutline>[0]['output']>['cells']>;
  edgeIndices: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellSetOutline>[0]['output']>['edgeIndices']>;
  endpoints: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellSetOutline>[0]['output']>['endpoints']>;
  segmentGroups: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellSetOutline>[0]['output']>['groups']>;
  count: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUCellSetOutline>[0]['output']>['status']>['count']>;
  candidateOverflow: GraphDataView<'uint32'>;
  overflow: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUCellSetOutline>[0]['output']>['status']>['overflow']>;
  requiredCount: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUCellSetOutline>[0]['output']>['status']>['requiredCount']>;
  ringOutput: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellSetOutline>[0]['rings']>['output']>;
}) {
  const {source, groups, rows, segmentCells, edgeIndices, endpoints, segmentGroups, count, overflow, candidateOverflow, requiredCount, ringOutput} = inputs;
  graph.add(new GPUCellSetOutline({
    family: 'h3', source, // source.status carries count, overflow and candidateOverflow
    groups, // optional uint32 label per row: also emit edges between different groups
    output: {rows, cells: segmentCells, edgeIndices, endpoints, groups: segmentGroups, status: {count, overflow, candidateOverflow, requiredCount}},
    rings: {normalizeWinding: true, output: ringOutput} // optional, see below
  }));
}
```

- The output columns share one capacity: `rows` (the input row, also the compact ID column), `cells`,
  `edgeIndices`, `endpoints` (`float32x4`: lng0, lat0, lng1, lat1), optional `groups` and `status` with `count` (clamped),
  `overflow` and optional `requiredCount`.
- An edge is emitted when the neighbor across it is absent, or has a different group label. With `groups`,
  a border between two groups is emitted from both sides, tagged with each side's group.
- Order is by `(input row, edge index)`: classify, inclusive scan, write, with no atomics, so it is
  deterministic.
- H3: edge `e` is the `e`-th edge of `cellToBoundary` (up to 10 slots with distortion vertices, so such an
  edge appears as two segments). The neighbor across it is the H3 neighbor whose center is nearest the
  edge midpoint, a geometric rule validated against h3-js on hexagons, a pentagon disk and distortion
  cells. Quadbin: 0 north, 1 east, 2 south, 3 west; columns wrap, and rows beyond the poles are absent, so
  the map edge is an outline edge.
- Membership is a binary search, so the input must be sorted and distinct. Invalid keys never emit.
- Endpoints are f32 longitude/latitude degrees. H3 cells that straddle the antimeridian keep their
  `cellToBoundary` longitudes, so a segment can span more than 180 degrees. S2 is supported for
  same-level rows at levels 0–30, with exact integer face-transition neighbors; its output edges
  are great-circle arcs. Other families (quadkey, geohash, A5) are not supported. Pass
  `outline.outputSpatialContext` to downstream geometry consumers.
- Segments are directed with the cell interior on a fixed side: `outline.interiorSide` is `'left'` for H3
  (counter-clockwise shells) and `'right'` for Quadbin (clockwise shells).
- `rings: {vertexTolerance?, normalizeWinding?, output: GPUSegmentRingAssemblyOutput}` composes
  `GPUSegmentRingAssembly` after the outline, with `output.endpoints`, `output.status.count` and `output.groups`
  as its inputs, `outputSpatialContext` as its context and `interiorSide` taken from the family. Use `normalizeWinding: true` for
  counter-clockwise shells and clockwise holes in both families. Without `rings`, hole detection and ring
  orientation are left to the caller.
  When local `output.status.overflow` or either `source.status.overflow`/`candidateOverflow`
  is nonzero, nested assembly receives zero segments:
  ring counts and offsets are cleared, and optional polygon assembly is empty. This suppresses a
  closed retained prefix that could silently omit other components. Nested overflow describes
  assembly's own capacity; inspect both outline `overflow` and `candidateOverflow` and the
  producer's loss evidence to distinguish suppression from an empty cell set. Complete frames resume assembly automatically without recompiling.
  Output maps and nested status views are captured at construction. Replacing or mutating the
  caller's maps afterward cannot reconnect the writer, publisher, overflow gate or assembler;
  update per-frame buffer contents through the original views instead.

For an east-west edge of ground length `L` at latitude `phi`, the great-circle arc deviates from
the degree-straight edge by approximately `tan(phi) * L² / (8R)`. For average H3 edge lengths at 45°N:

| H3 resolution | Average edge length | Approximate deviation |
| --- | --- | --- |
| 0 | 1281 km | 32 km |
| 1 | 483 km | 4.6 km |
| 2 | 183 km | 660 m |
| 3 | 69 km | 93 m |
| 4 | 26 km | 13 m |
| 5 | 9.9 km | 1.9 m |

Run outlines of H3 resolution &lt;= 4 through `GPULonLatPolygonPreparation` with
`spatialContext.edgeModel: 'great-circle'` before linear consumers. At resolution >= 5, the
average-edge approximation at 45°N is within 2 m; this is not a global bound (multiply the table's
deviations by about 1.7 at 60°). Preparing preserves the declared great-circle meaning while
producing a linear output context. Global or antimeridian-crossing rings also need preparation.

#### How it computes

{/* lens:GPUCellSetOutline */}

::lens{scenario=gpu-spatial-analysis.cell-set-outline rung=datum datum=0 caption="Exposed edge 0: its owning table row and edge index"}

::lens{scenario=gpu-spatial-analysis.cell-set-outline rung=kernel caption="Neighbour lookup, scan and write passes keep the edges with no neighbour"}

::lens{scenario=gpu-spatial-analysis.cell-set-outline rung=graph caption="Outline classification, edge packing and ring assembly as one graph"}

### `GPUSegmentRingAssembly`

vertexTolerance must round to positive finite float32 (at least 2^-149); caller and scratch bindings
are checked before graph declarations.

Chains directed boundary segments into closed rings with shell and hole classification.

::lens{scenario=gpu-spatial-analysis.segment-ring-assembly rung=result caption="Grey: 17 community areas · blue: one outer shell from 3,184 edges once shared borders cancel"}

Chains directed boundary segments into closed rings on the GPU, the ring-assembly step of
`cellsToMultiPolygon`. It consumes `GPUCellSetOutline` output, or any `float32x4` segment list whose
vertices meet within a tolerance.

`spatialContext` replaces the former `geographic` flag. It defaults to native planar coordinates (**behavior change:** `geographic` defaulted to true). A `longitude-latitude` context with metric `'none'` scales x differences by `cos(latitude)` (clamped at 0.01) when comparing turns at shared vertices; great-circle and other metrics are rejected because ring assembly measures nothing, and `vertexTolerance` stays in position units. For ordinary rings, hole detection uses the exact orientation of the turn at the lowest
vertex (smallest y, then x), falling back to the float32 area sign when that turn is zero. This
keeps the orientation of a sliver ring whose float32 shoelace sum cancels.

The resolved `spatialContext` describes both input and output. For longitude/latitude it preserves
the input `edgeModel`, including omission; both `'linear'` and `'great-circle'` edges are accepted
with metric `'none'`. Pass `outline.outputSpatialContext` when assembling cell outline segments.
Prepare global or antimeridian-crossing rings with `GPULonLatPolygonPreparation` before polygon
consumers, and prepare great-circle rings before consumers that require linear edges.

```ts
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {GPUSegmentRingAssembly} from '@luma-contributors/analysis/gpu-spatial-analysis';

export function addOperatorsCellsExample10(graph: GPUCommandGraph, inputs: {
  endpoints: NonNullable<ConstructorParameters<typeof GPUSegmentRingAssembly>[0]['endpoints']>;
  segmentStatus: NonNullable<ConstructorParameters<typeof GPUSegmentRingAssembly>[0]['segmentStatus']>;
  ringCount: GraphDataView<'uint32'>;
  groups: NonNullable<ConstructorParameters<typeof GPUSegmentRingAssembly>[0]['groups']>;
  ringOffsets: NonNullable<NonNullable<ConstructorParameters<typeof GPUSegmentRingAssembly>[0]['output']>['ringOffsets']>;
  positions: NonNullable<NonNullable<ConstructorParameters<typeof GPUSegmentRingAssembly>[0]['output']>['positions']>;
  ringAreas: NonNullable<NonNullable<ConstructorParameters<typeof GPUSegmentRingAssembly>[0]['output']>['ringAreas']>;
  ringIsHole: NonNullable<NonNullable<ConstructorParameters<typeof GPUSegmentRingAssembly>[0]['output']>['ringIsHole']>;
  ringShells: NonNullable<NonNullable<ConstructorParameters<typeof GPUSegmentRingAssembly>[0]['output']>['ringShells']>;
  ringGroups: NonNullable<NonNullable<ConstructorParameters<typeof GPUSegmentRingAssembly>[0]['output']>['ringGroups']>;
  segmentRings: NonNullable<NonNullable<ConstructorParameters<typeof GPUSegmentRingAssembly>[0]['output']>['segmentRings']>;
  segmentVertices: NonNullable<NonNullable<ConstructorParameters<typeof GPUSegmentRingAssembly>[0]['output']>['segmentVertices']>;
  segmentFlags: NonNullable<NonNullable<ConstructorParameters<typeof GPUSegmentRingAssembly>[0]['output']>['segmentFlags']>;
  polygonPositions: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUSegmentRingAssembly>[0]['output']>['polygons']>['positions']>;
  polygonRingOffsets: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUSegmentRingAssembly>[0]['output']>['polygons']>['ringOffsets']>;
  polygonOffsets: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUSegmentRingAssembly>[0]['output']>['polygons']>['polygonOffsets']>;
  featureOffsets: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUSegmentRingAssembly>[0]['output']>['polygons']>['featureOffsets']>;
  overflow: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUSegmentRingAssembly>[0]['output']>['status']>['overflow']>;
  requiredCount: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUSegmentRingAssembly>[0]['output']>['status']>['requiredCount']>;
  openSegmentCount: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUSegmentRingAssembly>[0]['output']>['status']>['openSegmentCount']>;
  touchingSegmentCount: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUSegmentRingAssembly>[0]['output']>['status']>['touchingSegmentCount']>;
}) {
  const {endpoints, segmentStatus, ringCount, groups, ringOffsets, positions, ringAreas, ringIsHole, ringShells, ringGroups, segmentRings, segmentVertices, segmentFlags, polygonPositions, polygonRingOffsets, polygonOffsets, featureOffsets, overflow, requiredCount, openSegmentCount, touchingSegmentCount} = inputs;
  graph.add(new GPUSegmentRingAssembly({
    endpoints, // float32x4 (x0, y0, x1, y1), e.g. GPUCellSetOutline output.endpoints
    segmentStatus, // producer count, overflow and candidateOverflow, separate from ring status
    groups, // optional uint32 per segment: rings never mix groups
    vertexTolerance: 5e-5, // compile-time Chebyshev matching distance, input units
    interiorSide: 'left', // side of each segment that is filled ('left': counter-clockwise shells)
    normalizeWinding: true, // shells counter-clockwise, holes clockwise (RFC 7946)
    splitTouchingRings: true, // default
    spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}, // cos(lat) in turn comparisons; omit for planar
    output: {
      ringOffsets, // uint32, ringCapacity + 1
      positions, // float32x2, vertex capacity
      ringAreas, ringIsHole, ringShells, ringGroups, // optional, ringCapacity rows
      segmentRings, segmentVertices, segmentFlags, // optional, one row per input segment
      polygons: {kind: 'polygons', positions: polygonPositions, ringOffsets: polygonRingOffsets,
        polygonOffsets, featureOffsets}, // optional four-level polygon port
      status: {count: ringCount, overflow, requiredCount, openSegmentCount, touchingSegmentCount}
    }
  }));
}
```

- **Layout.** GeoArrow style: ring `r` is `positions[ringOffsets[r] .. ringOffsets[r + 1])`, closed (the last
  vertex repeats the first). Rings are ordered by their lowest input segment index; a ring starts at that
  segment and follows its direction (or is reversed by `normalizeWinding`). Offsets past `status.count` repeat the
  final offset.
- **Matching.** Each segment end is matched to segments that start within `vertexTolerance` in the same
  group. Quadbin vertices are bit-exact. H3 vertices of neighboring cells agree within float32 round-off
  (below 5e-5 degrees). Pick a tolerance of at least four times the float32 spacing of the coordinates
  and well below the shortest segment. `GPUCellSetOutline` keeps 5e-5 degrees as its own preset
  (`GPU_CELL_SET_OUTLINE_VERTEX_TOLERANCE`), valid up to H3 resolution 12 and Quadbin zoom 22. Pass about
  a quarter of the shortest edge for finer cells.
- **Shells and holes.** The signed area (shoelace, relative to the first vertex) is compared with
  `interiorSide`. With `'left'`, shells are counter-clockwise. `ringIsHole` flags holes. `ringShells`
  assigns holes to enclosing shells in the same group and shells to themselves. A hole without a
  shell receives `GPU_SEGMENT_RING_ASSEMBLY_NONE`. When both shells contain the hole and one
  bounding box is a proper subset of the other, the shell with the smaller box takes precedence.
  For equal or non-nested boxes, the smaller published absolute area wins. If the published
  magnitudes are equal and nonzero and both shells used the wide shoelace calculation, the smaller
  exact unsigned shoelace magnitude wins. The lowest ring index breaks a remaining tie,
  independently of BVH order. For a tied ordinary shell and wide shell, the ring-index rule can
  choose the larger exact area.
  Until 2026-11-11 the choice was the smallest float32 area among shells larger than the hole,
  which left a hole unowned or gave it to an outer shell when a thin shell and its hole had areas
  that rounded to the wrong order. A BVH over shell boxes rejects whole subtrees whose bounds
  cannot contain the hole box. Its two-word Morton key interleaves every bit of the ordered
  float32 centers, avoiding global-extent quantization so distant shells cannot collapse nearby
  shells into an unresolved key tie. Only candidate shells receive a vertex walk. Containment
  uses a symbolic probe infinitesimally beside the midpoint of the hole's first edge, on the side
  away from the hole, so a hole whose edge runs along another ring can still be assigned.
  A ring of area 0 is an empty walk and is left out of `polygons`. A face thinner than one
  float32 step whose float32 area sums to exactly 0, but which has an exact nonzero turn at a
  lowest vertex it passes once, reports `1.17549435e-38` with the sign of that turn in `ringAreas`
  and is kept.
- **Touching vertices.** When more than one segment starts at a segment's end vertex (Quadbin cells that
  meet at a corner; H3 hexagons never do), the continuation is the outgoing segment that turns tightest
  toward the interior, so regions that touch at a point stay separate rings. The turns
  are ordered exactly: at the shared vertex when every candidate starts on it, and otherwise (a candidate
  matched within `vertexTolerance` but not equal) by the exact signs of the cross products of the segment
  directions `end - start`, computed from the four endpoints. Until 2026-11-11 those signs were taken
  from the float32 differences, which round when the two ends of a segment differ in magnitude; with
  edges about 1e-7 radians apart at a matched vertex that lost rings. Longitude/latitude input is ordered
  by the same exact tests: its turns are measured with longitude differences scaled by the cosine of the
  latitude, a positive scale of one axis, which changes no orientation sign and so no order. An ordinary
  finite comparison uses the float32 pseudo-angle key when the exact predicate cannot certify a sign. A candidate that exactly reverses the incoming segment (and is
  not removed as its paired or cancelled twin) is the tightest turn for either `interiorSide`, so a scene
  and its mirror image with the interior on the other side give the same rings; until 2026-11-11 it was
  the first choice for `'left'` and the last for `'right'`, and a square with a zero-width spike came back
  as two rings with the interior on the left and as one ring with two open segments when mirrored. With `splitTouchingRings` a
  second tracing pass swaps the continuations of segment pairs that end at one vertex and lie on one ring,
  so two holes meeting at a corner, or a hole pinched to its shell, become simple rings. Choices taken
  twice resolve to the lowest segment index. `status.touchingSegmentCount` and `segmentFlags`
  (`GPU_SEGMENT_RING_ASSEMBLY_FLAG_TOUCHING` 1, `_DANGLING` 2, `_CONFLICT` 4) expose the ambiguity.
- **Open chains** (dangling ends, tolerance misses, truncated input) emit no ring and are counted in
  `status.openSegmentCount`.
- **Cancelling pairs.** `cancelOpposingSegments` removes exact `a -> b` and `b -> a` pairs within a group
  before tracing (they are flagged `GPU_SEGMENT_RING_ASSEMBLY_FLAG_CANCELLED`, 8, and not counted as open).
  `GPUIsobandRings` uses it for the edges shared by two cells. `output.polygons.shellGroups` gives the
  group of each polygon's shell. Unused rows hold `0xffffffff`.
- **H3 pentagons.** Rings of three mid-latitude pentagons (resolutions 2, 3 and 5, alone, in disks, as holes
  and open rings) equal h3-js `cellsToMultiPolygon`. The two polar pentagons enclose a pole, so their rings
  have no planar lng/lat orientation.
- **Bounded output.** Rings are written whole, as a prefix: `status.count` is the number written, `status.overflow` is 1
  when ring or vertex capacity dropped rings, and `status.requiredCount` is the full ring count.
- **Polygon layout.** `output.polygons` regroups the rings as GeoArrow polygons (a shell, then its holes;
  the closing vertex dropped; holes without a shell dropped) with GPU-written, flat-padded offsets over
  fixed-length views. Every polygon is one feature, `featureOffsets` is an identity prefix padded with
  `polygonCount`, and optional `shellGroups` carries the shell’s input group. It plugs into
  the `polygons` port of `GPUPointInPolygonJoin` (`positions`, `featureOffsets`, `polygonOffsets`, `ringOffsets`): the join's
  compile-time topology is the ring capacity and unused polygons and rings are empty.
- Deterministic (integer atomics only). The cost is two pointer-jumping phases of `ceil(log2(rows))`
  dispatches each (plus the second tracing pass), a sort and scans. Rings that cross the antimeridian keep
  the input longitudes; use `GPULonLatPolygonPreparation` for global or antimeridian-crossing rings.

#### Extreme finite coordinates

The default `vertexTolerance` is `extent * 2^-21`, where `extent` is the largest
axis difference from the start of the first live segment with two finite
endpoints to any endpoint of a finite live segment. When subtraction could
overflow float32, assembly measures the difference in quarter units and restores
the scale when deriving the tolerance. An explicit tolerance keeps matching in
ordinary groups independent of distant groups. Matching and turn comparisons
use exact significands for extreme and subnormal coordinates. Segments with a
non-finite endpoint are excluded from successor matching and reverse
cancellation and set `status.overflow`.

A ring with any coordinate of magnitude at least `2^46` or with a subnormal
coordinate uses an exact shoelace sum for orientation and area. Written vertices
retain their input float32 bits. The area is rounded to float32, with a signed
minimum normal value for nonzero magnitudes below the normal range. An area
outside the finite float32 range is clamped to the signed largest finite value
and sets `status.overflow = 1`, even when `ringAreas` is omitted. The closed ring
and its offsets remain available within the output capacities.

Wide shell containment uses the symbolic side of the midpoint of the hole's
first edge, including when a subnormal vertex lies away from the ring's bounds.
The signed float32 areas are published in ring order, and `output.polygons` groups
holes with their selected shells.

The shell index stores four float32 bounds and three metadata words per reserved
ring. For shell ownership, the planner can reserve 19 uint32 words per exact area
key slot. The slot count is capped at the smallest of the ring capacity,
`floor(endpoint row count / 3)`, and `floor((position capacity - 1) / 3)`.
The position bound leaves room for a closing vertex. The planner distributes
the key words across the shell record, ring offset and BVH leaf ID bindings
within the device's storage binding and buffer limits. This adds scratch storage
while keeping shell traversal at eight storage bindings. Isoband rings, cell-set
outline, coverage dissolve, polygon overlay and polygonize check the same shell
layout before declaring graph resources when they request shell ownership.

#### How it computes

{/* lens:GPUSegmentRingAssembly */}

::lens{scenario=gpu-spatial-analysis.segment-ring-assembly rung=datum datum=0 caption="Ring 0: its signed area and whether it is a hole"}

::lens{scenario=gpu-spatial-analysis.segment-ring-assembly rung=kernel caption="Vertex matching, pointer jumping and scans link segments into rings"}

::lens{scenario=gpu-spatial-analysis.segment-ring-assembly rung=graph caption="Cancel, match, trace, split touching rings and write as one graph"}

### `GPULineNoding`, `GPUPolygonize` and `GPUMakeValid`

**`GPULineNoding`** — Splits planar linework at crossings, touches and overlaps into atomic segments with source provenance.

::lens{scenario=gpu-spatial-analysis.line-noding rung=result caption="Grey: 223 Wicker Park streets · blue: 294 segments split at every crossing"}

**`GPUPolygonize`** — Builds every bounded polygon face from planar linework, as shapely `polygonize` does.

::lens{scenario=gpu-spatial-analysis.polygonize rung=result caption="Grey: 223 Wicker Park streets · blue: 73 bounded faces, the city blocks"}

**`GPUMakeValid`** — Repairs each polygon feature into valid faces, keeping those covered by an odd number of source rings.

::lens{scenario=gpu-spatial-analysis.make-valid rung=result caption="Blue: 51 kept faces coloured by source park; all 51 parks were already valid"}

These contributors form the bounded planar geometry-topology substrate:

- `GPULineNoding` splits arbitrary finite linework at crossings, touches, both ends of collinear
  overlaps, and repeated vertices. Each atomic `GPUNodedSegmentPort` row carries source feature,
  line/ring, original edge, and normalized start/end parameter provenance. Segment pairs the exact
  predicates cannot certify (no split is made for them) and non-finite input vertices set `candidateOverflow`
  whether or not `output.status.uncertainCount` is wired. Such input sets `candidateOverflow`;
  increasing final segment capacity cannot repair it. `GPULineSplit` reports the same incomplete
  split input in `pieces.status.overflow`.
  Optional `lines.featureOffsets` groups line parts into logical features; empty features retain
  their row. `sourceFeatureIds` uses the feature's optional `sourceIds` value, or its feature row.
  `sourceRingIds` remains the input line-part row and `sourceEdgeIds` the global start-vertex row.
  Each atomic segment retains the splitter's recorded source edge, including overlapping and
  retraced traversals; provenance is not reassigned by geometric proximity. A retraced closing
  edge retains the last ring vertex's row and its own forward parameter interval. Ordinary
  projections retain their original dot-product arithmetic. When the operand exponents indicate
  a risk of overflow or underflow, the projection scales the differences by a common power of two
  and uses a coordinate ratio for an axis-aligned edge. For a horizontal edge from zero to `2^-63`,
  a split at `2^-88` gives the exact parameter `2^-25`.
  Noding inserts intersections across parts without adding a connecting edge between them.
  Snap-rounded noding preserves this same feature/part provenance after routing segments
  through the reported lattice; the feature level changes ownership, not the snap grid.
- `GPUPolygonize` expands each noded segment into two directed edges, assigns deterministic left-face
  ownership, omits the unbounded and zero-area faces, and emits canonical polygon features. It
  emits every bounded face (shapely `polygonize` semantics): the hole of a holed ring comes back as
  its own polygon. Its diagnostics classify source edges as closed-ring, open-chain, cut, dangle,
  and unused.
  Before face traversal, polygonize recursively removes degree-one edges within each group.
  Edges whose endpoints collapse within the vertex tolerance contribute no degree but retain
  their diagnostic rows. With a positive tolerance, pruning treats endpoint contacts as direct incidences: each endpoint
  counts the live endpoints of other edges within the tolerance, never through an intermediate
  endpoint, and an edge is peeled when one endpoint has no remaining contact. Two corners farther
  apart than the tolerance are never identified, so at tolerance 1/8 the triangle
  `(0,0),(3/16,0),(2,4)` keeps its area-3/8 face beside the exterior dangle
  `(3/32,-1/16)->(3/32,-2)` in either source order. Overlapping tolerance neighborhoods preserve
  valid continuations regardless of input order. Its lookup sorts by group and both spatial cell
  coordinates, checking only nine neighboring cells with the true Chebyshev tolerance. Cell keys
  depend on the declared `vertexTolerance` and endpoint coordinates, so adding a distant group
  leaves a group's cell sizes unchanged. The lookup skips distant rows in the same coordinate column.
  Removed edges remain in the noded and directed output rows and receive open-chain, dangle and
  unused bits (`26`), rather than cut bits. Thus an inward spur cannot destroy its square's face,
  and every edge of a three-edge open chain is a dangle, including its middle edge. Duplicate
  geometric edges share a peeling decision and do not artificially increase vertex degree.
  Retraced source edges keep separate diagnostic rows and inherit their traversal owner's flags;
  caller buffer contents are replaced on every submission, including duplicate directed edges.
  Multipart `lines.featureOffsets` makes each logical feature its own polygonization group by
  default. Optional `groupIds` then has one row per logical feature and can combine features
  deliberately. Polygon `sourceIds` carries the group value; noded/directed provenance separately
  carries the input feature's caller ID. Without feature offsets, the existing shared default
  group and per-line `groupIds` contract is unchanged. Both exact and snap-rounded noding routes
  preserve feature grouping and part rows.
- `GPUMakeValid` applies the same pipeline independently to every input polygon feature, then keeps a
  face only when the feature's source rings cover it an odd number of times. The fill rule is source
  parity (even-odd), the GEOS `make_valid` linework method that shapely uses: a valid polygon with a
  hole returns the annulus only (no second polygon filling the hole), an island inside a hole is kept
  as its own polygon, and the doubly covered lens of mutually crossing rings is dropped. It repairs
  self-crossing and mutually crossing rings into bounded polygon faces; dimensional collapse remains
  available through diagnostics rather than being converted to mixed geometry. Parity is probed
  exactly at the symbolic point infinitesimally left of the midpoint of the first edge of each face
  shell (the shared probe of `utils/exact-geometry-wgsl.ts`; strictly inside the face, no rounded
  sample point: the ray's height is the exact midpoint of the edge's two heights, so an edge one
  float32 step tall is handled), one thread per face. Stable sorts order segments by height, then
  exact uint32 source group. Each face binary-searches its group's contiguous leaf range before
  traversing the height BVH; node ranges outside that group are pruned before testing segments.
  Group ID gaps, outliers and float32 collisions therefore do not broaden the candidate search.
  Inclusive height bounds retain edges on the symbolic ray. Candidates on both sides of
  the probe are retained to preserve the uncertainty fallback. A face whose
  orientation cannot be certified is kept. `status.count` is the number of kept polygons. Rings close
  implicitly: the edge from a ring's last vertex back to its first is always part of the boundary,
  whether or not the ring repeats its first vertex. `GPULineNoding` emits no zero-length row for a
  repeated vertex.

All three require an explicit `GPUTopologyPrecisionPolicy`. The current policy uses the shared exact
orientation predicates with an uncertainty counter, float32 coordinate storage, and a caller-chosen
Chebyshev vertex tolerance. For `GPULineNoding`, `requiredCount` is exact when `candidateOverflow` is
zero. For `GPUPolygonize` and `GPUMakeValid`, `status.requiredRingCount` is the unclamped ring-assembly
requirement (every directed face ring, including holes and unbounded walks), for sizing ring capacity
when noding is complete. `status.count` counts written features, after parity filtering for make-valid.
There is no `status.requiredCount`: an exact feature requirement is unknown after ring loss.
Both polygonize and make-valid reject a final `requiredCount` at construction, even when
`requiredRingCount` is also present. Noded and directed statuses retain their own `requiredCount`.
For polygonize, `output.polygons.positions.length` also bounds the intermediate directed-ring
vertex scratch, including each walk's closing vertex and unbounded walks. It must hold those
walks to avoid vertex overflow even when the final bounded polygons need fewer vertices. For
example, two disjoint triangles require 16 scratch vertices (four walks of four vertices) but
publish only six polygon vertices. With only 12 rows, the fourth walk's directed `ringIds` are
`GPU_TOPOLOGY_NONE`, `requiredRingCount` remains four, and final `overflow` is one.
**Breaking (2026-11-17):** rename the former ring-valued `status.requiredCount` to `requiredRingCount`.
Every supplied status view at the top-level, noded and directed destinations must be packed
`uint32` with at least one row; polygonize and make-valid validate these scalars at construction,
before any optional uncertainty destination is replaced internally. Declared status fields,
including inherited fields and retired names, are captured once; the validated views are the
ones bound by the graph. Writable status ranges across all three destinations must be disjoint
when they have different meanings or stages, including `count` and `requiredRingCount`.
The three copies of `uncertainCount` may intentionally share storage, because each publishes
the same count. Sharing an uncertainty counter with a capacity flag is refused at construction.
`overflow` always describes the current port's final capacity: segments for noding, directed edges
for the directed port, and rings/vertices for polygon publication. Directed requirements are twice
the noded segment requirement, so a full directed buffer can still overflow. `candidateOverflow`
reports intermediate loss or uncertainty separately. At polygon publication it includes noded
segment truncation as well as incomplete intersection/snap-rounding candidates. Check both flags
before using geometry or trusting requirements. Every supplied `uncertainCount` destination
(top-level, noded and directed) receives the same count on every submission, including zero.
`GPUMakeValid` refuses `invalidCount`, `iterationCount`, `converged`, `iterationLimitReached`
and `approximation` at all three status destinations: topology repair does not publish those
inherited vocabulary fields. Omit them and inspect `candidateOverflow`, `uncertainCount` and
the per-edge diagnostics for incomplete or collapsed input.
`GPULineNoding`, `GPUSnapRoundedNoding` and `GPUPolygonize` also refuse those five fields
at construction. Their `GPUTopologyStatusPort` exposes only cardinality, capacity and
uncertainty: these fixed-pass operations do not publish validation or iterative solver status.
Make-valid groups internally by feature row and maps retained rows to caller `sourceIds` only at
publication; all uint32 identities, including `0xffffffff`, are accepted in the active prefix.
Make-valid snapshots construction options and nested input/output maps while preserving GPU
view identities. Later mutations of caller maps do not change the contributor's bindings.
No CPU readback or compatibility adapter is involved.

Maximum: `positions` has at most `getGPUSegmentIntersectionMaximumVertexCount(device)` (4194304 on a default device: the 32-byte segment-table row per vertex must fit one storage binding) rows, and the line (or ring) count plus four times `intersectionCapacity` is at most `getGPULineSplitMaximumPieceBound(device)` (4194304 on a default device, the 32-byte piece-table row). Each contributor validates both under its own ID.

Planar only: `spatialContext` defaults to native planar coordinates and a longitude-latitude context throws; project to a planar frame first (`createGPULocalFrame`, `GPULocalFrameProjection`). The resolved context is passed on to the noding and ring-assembly stages.

#### How it computes

{/* lens:GPULineNoding */}

::lens{scenario=gpu-spatial-analysis.line-noding rung=datum datum=0 caption="Noded segment 0: the road and edge it came from"}

::lens{scenario=gpu-spatial-analysis.line-noding rung=kernel caption="Pair intersections, piece scans and provenance reconstruction emit atomic segments"}

::lens{scenario=gpu-spatial-analysis.line-noding rung=graph caption="Line splitting, segment flags, scan and writing as one graph"}

{/* lens:GPUPolygonize */}

::lens{scenario=gpu-spatial-analysis.polygonize rung=datum datum=0 caption="Noded segment 0: its closed-ring, cut or dangle class bits"}

::lens{scenario=gpu-spatial-analysis.polygonize rung=kernel caption="Twin edges, left-face traversal and ring writing build the faces"}

::lens{scenario=gpu-spatial-analysis.polygonize rung=graph caption="Noding, directed edges, ring assembly and diagnostics as one graph"}

{/* lens:GPUMakeValid */}

::lens{scenario=gpu-spatial-analysis.make-valid rung=datum datum=0 caption="Face 0: the source park it was kept for"}

::lens{scenario=gpu-spatial-analysis.make-valid rung=kernel caption="One thread per face probes parity against every noded segment"}

::lens{scenario=gpu-spatial-analysis.make-valid rung=graph caption="Noding, polygonize, parity filter and repacking as one graph"}


### Sum saturation and downstream maps

The per-row limit is `CELL_MAXIMUM_SCALED_VALUE = 2^62 - 2^38` (4611685743549480960).
Even when a final total fits signed64, a scaled row can already have lost magnitude before merging:
with `sumScale: 1`, one retained value `2^62` publishes 4611685743549480960 and sets `sumOverflow`.
Exactness requires every rounded float32 scaled row to fit this row clamp, all retained contributions
to be available, and every published intermediate/final signed sum to fit without saturation.

Tiled aggregation retains a signed 96-bit accumulator through the retained-key merge and
applies final accumulator saturation only once, to signed 64-bit, at final publication.
This final-only rule does not remove the earlier per-row clamp. Tile boundaries do not change
the merged sum of the already clamped/scaled contributions when its final total is representable. A clamped row belonging only to a dropped key does not set the retained
table's `status.sumOverflow`; final `overflow` still reports dropped cells. Pyramids privately
carry saturation through intermediate levels when a downstream sum flag is requested; public
sum flags remain optional. A saturated published fine-level sum cannot later recover cancellation.

Keep three loss domains separate: `sumOverflow` means signed-sum saturation,
`candidateOverflow` means source-table loss, and `overflow` means this destination lost keys.
Forward named source `overflow`, `candidateOverflow` and `sumOverflow` views with a table.
For `measure: 'sum'`, saturation in either source suppresses all occupied numeric comparison
columns to NaN, even without an output sum-status view. Period-comparison recipes allocate
source and comparison sum flags and map suppressed sums to the no-data color. Count comparisons,
retained keys, presence and cardinalities remain usable; the documented empty-tail values remain
unchanged. A complete sum comparison requires all three loss domains clear.

Signed cell sums share the little-endian word/scale layout of
`decodeGPUGroupSum(words, row, sumScale)`: an exact signed `scaledInteger` and its binary64
`value`. Check `sumOverflow` before treating that decoded integer as the unclamped sum.
Plan allocation with `GPUCellPyramid.getExecutionPlan(shape, deviceLimits)`; level counts are
retained counts, not full requirements after loss.

The planner takes numeric shapes without allocating buffers: `rowCount` is the total input
row count, `inputChunkRowCounts` are the ordered chunk lengths (default one chunk), and
`levelCapacities` are allocated cell rows, finest first. `hasValues` declares a value column;
`includeLevelCounts` requests the count slots. `levelColumns` has one selection per level,
using booleans `fixedPointSum`, `sum`, `minimum`, `maximum` and `requiredCount`. Omitting it
conservatively plans every value column when `hasValues` is true, plus required counts;
explicit selections infer the finer-level intermediates needed by coarser levels.

Inspect `feasible`, `constraints`, `bindingRequirements` (bytes and scope), and
`stageRequirements` (storage binding count and workgroup lanes per stage). Both packed and
tiled routes require **256 lanes** within both `maxComputeInvocationsPerWorkgroup` and
`maxComputeWorkgroupSizeX`; storage binding limits also apply (the table stage needs seven,
and finishing all three float columns together needs eight). `GPUCellPyramid.limits` exposes
the numeric contracts. The input domain maximum is **2,147,483,648 rows** across all chunks,
and the power-of-two scratch tile maximum is **1,073,741,824 rows per tile**. The **32,768-command**
budget applies to the conservative whole-pyramid estimate, which includes aggregation, every
rollup, and the parameter upload and dispatch for optional level-count packing. Inspect
`commands.totalUpperBound` in the execution plan before allocating the tables.

Without an explicit tile width, automatic scratch is packed at
`rowCount * 4 <= min(maxStorageBufferBindingSize, maxBufferSize)` and tiled above it;
`scratchMode: 'packed'` forces packed scratch. An explicit `scratchTileSize` in rows selects
tiling when the input is larger, unless packed is forced. Coarser levels remain packed.
An infeasible plan's optional `validAlternative` searches device-derived power-of-two tile
widths independently of a rejected explicit width; inspect feasibility again with the returned
settings. Planning does not validate actual view offsets, aliases, graph ownership or family/
resolution and column relationships; construction and lowering still check them.

For outline and compaction, `requiredCount` sizes the **retained input**, not the complete
source after loss. In a zoom-2 Quadbin world with wrapped longitude, omit tile `(0,0)` from
the 16 cells and the remaining 15 need 10 outline edges; omit tile `(0,1)` instead and they
need 12. All 16 need eight (four north and four south). Three retained siblings
compact to 3 rows, whereas all four siblings compact to 1 row. Recover missing input before
using these requirements to allocate the complete-source result.

```ts
import type {Device} from '@luma.gl/core';
import {GPUCellPyramid, type GPUCellPyramidShape} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {decodeGPUGroupSum} from '@luma-contributors/analysis/dataframe-analysis';

export function planCells(shape: GPUCellPyramidShape, deviceLimits: Device['limits']) {
  return GPUCellPyramid.getExecutionPlan(shape, deviceLimits);
}

export function planCellAllocationExample(deviceLimits: Device['limits']) {
  return planCells({
    rowCount: 16, inputChunkRowCounts: [8, 8], levelCapacities: [16, 4],
    scratchMode: 'auto', scratchTileSize: 8, hasValues: true, includeLevelCounts: true,
    levelColumns: [{fixedPointSum: true}, {fixedPointSum: true, sum: true, requiredCount: true}]
  }, deviceLimits);
}

export function readCellSumExample(status = {
  count: Uint32Array.of(2), overflow: Uint32Array.of(0),
  candidateOverflow: Uint32Array.of(0), sumOverflow: Uint32Array.of(1)
}) {
  // Actual little-endian signed int64 words: row 0 is zero; row 1 is -80.
  const words = Uint32Array.of(0, 0, 0xffffffb0, 0xffffffff);
  const row = 1;
  const sumScale = 16;
  const decoded = decodeGPUGroupSum(words, row, sumScale); // {-80n, -5}
  // Example status readbacks: all two cell rows fit, but their sums saturated upstream.
  const cellsComplete = status.overflow[0] === 0 && status.candidateOverflow[0] === 0;
  const sumSaturated = status.sumOverflow[0] !== 0;
  const fixedPointSumUsable = cellsComplete && row < status.count[0] && !sumSaturated;
  return {...decoded, cellsComplete, sumSaturated, fixedPointSumUsable};
}
```

Here `scaledInteger` is exactly `-80n` and `value` is `-5` in the measure's units. Decoding
cannot undo saturation: `sumSaturated` is true and `fixedPointSumUsable` is false even though
cell-count completeness is true. Saturation is inspected independently even when cells were lost.
Usable fixed-point sums still carry the documented quantization; they do not certify an
unquantized measurement.
The decoder also accepts `Uint8Array` or `ArrayBuffer` buffer readbacks with checked word pairs.
Use `sum` for the float32 column. This decoder reads `fixedPointSum`.

### `GPUCellTableCompare`

Outer-joins two sorted cell tables into one union table of before, after, delta, ratio and z-score columns.

::lens{scenario=gpu-spatial-analysis.cell-table-compare rung=result caption="35 zoom-17 union cells coloured by shops minus restaurants · grey: the places counted"}

`GPUCellTableCompare` outer-joins two sorted cell tables (the outputs of `GPUCellAggregation` or `GPUCellRollup`) into one union table for period-over-period or A-versus-B compare maps. Both tables must use the same grid family and resolution; the contributor cannot check that.

It compares tables keyed by cell, so it takes no `spatialContext`.

Both inputs reject a supplied `status.complete` view at construction. Report input loss with
`status.overflow` and `status.candidateOverflow`. The comparison combines both inputs' loss flags
in its output `status.candidateOverflow`.

```ts
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {GPUCellTableCompare} from '@luma-contributors/analysis/gpu-spatial-analysis';

export function addOperatorsCellsExample12(graph: GPUCommandGraph, inputs: {
  lastMonth: NonNullable<ConstructorParameters<typeof GPUCellTableCompare>[0]['before']>;
  thisMonth: NonNullable<ConstructorParameters<typeof GPUCellTableCompare>[0]['after']>;
  cells: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellTableCompare>[0]['output']>['cells']>;
  presence: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellTableCompare>[0]['output']>['presence']>;
  before: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellTableCompare>[0]['output']>['before']>;
  after: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellTableCompare>[0]['output']>['after']>;
  delta: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellTableCompare>[0]['output']>['delta']>;
  ratio: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellTableCompare>[0]['output']>['ratio']>;
  percentChange: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellTableCompare>[0]['output']>['percentChange']>;
  zScore: NonNullable<NonNullable<ConstructorParameters<typeof GPUCellTableCompare>[0]['output']>['zScore']>;
  count: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUCellTableCompare>[0]['output']>['status']>['count']>;
  overflow: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUCellTableCompare>[0]['output']>['status']>['overflow']>;
  candidateOverflow: NonNullable<NonNullable<NonNullable<ConstructorParameters<typeof GPUCellTableCompare>[0]['output']>['status']>['candidateOverflow']>;
}) {
  const {lastMonth, thisMonth, cells, presence, before, after, delta, ratio, percentChange, zScore, count, overflow, candidateOverflow} = inputs;
  graph.add(new GPUCellTableCompare({
    before: lastMonth, after: thisMonth,
    measure: 'sum', sumScale: 65536,
    output: {cells, presence, before, after, delta, ratio, percentChange, zScore, status: {count, overflow, candidateOverflow}}
  }));
}
```

- `output.cells` holds the union keys ascending (`uint32x2`, little-endian `(low, high)`); its length is the capacity. When the retained-input union is larger, the smallest keys are kept, `status.count` is clamped and `status.overflow` is 1. Required `status.candidateOverflow` receives the OR of both inputs' final and inherited loss; it is separate from destination overflow and is rewritten on every submission. Optional `status.requiredCount` receives the retained-input union requirement, a lower bound on the full union when input cells were lost. For one retained before-cell, an empty after-table and four union slots, source loss gives `count = requiredCount = 1`, `overflow = 0`, `candidateOverflow = 1`. Increase the source capacity to recover the missing cell.
  For an empty before-table and two ascending after-keys with counts `1` and `3`, capacity one
  gives `requiredCount = 2`, `overflow = 1`, and a standardized score of `0` for the first key.
  Capacity two gives `requiredCount = 2`, `overflow = 0`, and scores `[-1, 1]`.
- `presence`: bit 1 (`GPU_CELL_COMPARE_PRESENT_BEFORE`) when the cell is in `before`, bit 2 (`GPU_CELL_COMPARE_PRESENT_AFTER`) when in `after`.
- The two loss flags publish separately and may share a buffer at adjacent word offsets.
  Mapping both flags to the same word is rejected. `count`, `overflow` and `requiredCount`
  publish together and must have nonoverlapping aligned storage binding ranges.
- `before` / `after`: the measure (`rowCount` for `'count'`, or the decoded `fixedPointSum` for `'sum'`), 0 when absent.
- `delta = after - before`, computed with an exact sign and unsigned 64-bit magnitude from the signed integer measures, then rounded once to nearest f32 (ties to even) and divided by `sumScale` for sums. Guard and sticky bits from both integer words decide rounding. Differences outside the signed 64-bit range retain their sign, and large sums with small differences are not lost to f32 cancellation. For example, sums of `-2^62` and `+2^62` at scale 1 produce `+2^63`.
- `ratio = after / before` and `percentChange = 100 * (after - before) / before`, NaN when `before` is 0.
- `zScore`: `'poisson'` (default for counts) is `delta / sqrt(before + after)`, 0 when both are 0. It is a statistic of counts. With `measure: 'sum'`, use it only for sums of non-negative values. A row where `before + after` is negative, or is 0 while the sums differ, gets NaN. For large finite positive sums, the kernel adjusts each operand's exponent before adding them and accounts for that scale in the final quotient.
  `'standardized'` (default for sums) computes `(delta - mean) / sd` using the retained
  ascending-key prefix of the union as the population. Equal finite deltas score 0.
  Full-union scores require complete input tables and enough output capacity. A published
  extent reduction supplies a common power-of-two normalization before the fixed-order
  mean and standard-deviation reductions. Re-encoding is bitwise identical.
- Rows past `status.count` hold the empty key (all ones), presence 0, `before`/`after` 0, and NaN in `delta`, `ratio`, `percentChange` and `zScore`.

The merge is a binary-search merge path with an exclusive scan of matched rows, so every union row is written by exactly one invocation and no atomics are used. Cost is O((n + m) log(n + m)). Table contents are per-frame (re-encode without recompiling); capacities, columns, `measure` and `zScore` are topology.

#### How it computes

{/* lens:GPUCellTableCompare */}

::lens{scenario=gpu-spatial-analysis.cell-table-compare rung=datum datum=0 caption="Union cell 0: restaurants, shops, difference and z-score"}

::lens{scenario=gpu-spatial-analysis.cell-table-compare rung=formula caption="Delta from exact integer difference, ratio, percent change and the Poisson z-score"}

::lens{scenario=gpu-spatial-analysis.cell-table-compare rung=kernel caption="A merge path pairs the two tables and writes each union row once"}

::lens{scenario=gpu-spatial-analysis.cell-table-compare rung=graph caption="Merge, scan, statistics reduction and column writes as one graph"}

### Operation forms: indexing and measures

`GPUPointToCellOperation` / `CPUPointToCellOperation` take logical names for longitude/latitude
`float32x2` positions and an optional uint32 mask, plus `rowCount` and the contributor's family/
resolution settings. They publish uint32x2 `cells` and optional uint32 `validity`, one per row.

For S2 levels 26–30 with `precision: 'double-single'`, either operation can publish
`output.status.unresolvedCount` as a named one-row `uint32` value. A requested count is zero on
empty input. The array helper `computePointToCellOnCPU` returns a numeric
`status.unresolvedCount` when that S2 precision option is selected.

`GPUCellMeasuresOperation` / `CPUCellMeasuresOperation` take a logical uint32x2 `cells` column
and `rowCount`, with the same family, word order, precision and unit settings. Select `areas`,
`perimeters`, `edgeLengths`, `edgeCounts` and `pentagons` by output name; there is no separate
packed status port. Invalid-key results follow the contributor's metric/edge-count contract.
The graph compiler lowers the GPU operation stages directly.

### Counted geometry and value-cube handoffs

Pass a table's live `status.count` into compaction and outlines, together with available
`overflow` and `candidateOverflow` evidence. Never outline spare allocation rows. Nested-ring
assembly can suppress geometry when upstream segments are incomplete; inspect source and
assembly losses before interpreting an empty polygon as an empty cell set.

For a cell-key lookup against a fixed dictionary, `GPUKeyLookup.output.rightRows` is the dictionary
row per event. Bind it to `GPUValueCube.cells`, pass gathered event periods, a float32 value of
one per event and the live event mask, and request `GPUValueCube.output.validCount`. Those counts
are cell-major (`cell * periodCount + period`), not raw dictionary row numbers. For an existing per-slice
table, align every slice to one shared key dictionary and zero-fill absent keys before building
the cube. Transpose from slice-major tables to the cube's declared row-major layout; independent
compact slices cannot be concatenated as though their rows had matching identities.


Counted compaction and outlines take `source: {cells, status: {count, overflow, candidateOverflow}}`.
Publish both `output.status.overflow` and `output.status.candidateOverflow`: local `overflow` means
that destination truncated its retained output; `candidateOverflow` propagates source loss. With
an exposed candidate flag, the retained compact/segment prefix is readable, but incomplete. If the
candidate destination is omitted, source loss suppresses the published count to zero; allocation
rows cannot be treated as a complete result. Required counts describe only retained source keys.
Nested outline rings are suppressed on either source loss flag even when local overflow is zero,
and on local segment overflow. Check both flags before interpreting zero rings as an empty set.

The stop-cube recipe takes `stops.status.overflow`, `stops.status.candidateOverflow`, optional
`sliceStatuses[].overflow`/`.candidateOverflow`, and the weights port's loss fields. Its aggregate
`status.overflow` and `status.candidateOverflow` OR the corresponding upstream losses. Either flag
suppresses counts to zero: the zero-filled cube cannot certify empty observed bins on loss.

## Raster and H3 value exchange

Both contributors take original H3 keys as packed `uint32x2` low/high words by default. Set
`geometry.wordOrder: 'high-low'` for the reverse word order. Set `geometry.boundaryStride` to
the number of `float32x2` slots per row, from 3 to 11 (default 11). Supply the aligned
`geometry.boundaryCounts` view with the live vertex count of each boundary. Use simple
projected rings with every face-crossing vertex. Open and explicitly closed rings are accepted.
Nonadjacent edge crossings or contacts invalidate the supplied ring before area publication or
rasterization. Optional centers must be the projected H3 centers in the same original row order.

Project boundaries and centers into the raster CRS before upload. Use a planar native
`spatialContext` with `frame.crs` matching `grid.coordinateReferenceSystem.authority`. Supply a
positive linear `frame.unit` when the CRS resolver needs one. Areas are in squared projected
coordinate units. Rotated, reflected and sheared affines are supported. To retain local precision,
subtract `localOrigin` in float64 before packing positions. Use that origin with
`getGPURasterCellExchangeParameterValues(grid, localOrigin)` and upload the packet using
`GPUParameterBuffer` from `@luma-contributors/analysis/analysis-core` or an equivalent packed
`parameters` view. A point-pixel affine describes pixel centers. Sampling uses
lower-inclusive, upper-exclusive pixel footprints. Polygon clipping and rasterization can snap
to a boundary within four float32 steps, capped at `1e-5` pixel on nonidentity transforms.

### `GPURasterToH3`

Import `GPURasterToH3` from `@luma-contributors/analysis/gpu-spatial-analysis` and add it to a
command graph. Supply one published `GPURasterBand` and destination views in original H3 row order.
For each fractional row the contributor clips the supplied polygon to pixels and divides the sum
of calibrated value times overlapping pixel area by the valid overlapping area. `cellArea` gives
the full projected polygon area independently of raster placement. `coveredArea` includes no-data
inside the raster, and `validArea` includes only usable pixels. Outside polygons have zero overlap
and a missing mean. The original IDs remain in the caller's `geometry.cells` view.

A nonzero `centerSampling.mask` selects a containing-pixel sample using the unsnapped affine
inverse. All three area outputs are NaN for sampled rows, and `status.approximation` records use
of that route. `status.candidateOverflow` combines indexed-candidate and positive-tuple capacity
loss. Optional `output.coverage.status.candidateOverflow` and `.overflow` distinguish the two.
Either loss withholds results that depend on those tuples. Full projected area, independently
established zero overlap and valid center samples remain available.

The required `status.unresolvedCount` counts unavailable fractional rows caused by pixel-space
geometry loss or a zonal numerical failure. The inherited reducer can withhold a representable
mean if float32 dispersion is unrepresentable. Usable areas remain available, and `status.complete`
clears. Ordinary no-data and outside results can still be complete.

The reference tier accepts up to 65,536 H3 rows. `tupleCapacity` is 1 to 65,536 positive tuples,
and the zonal reducer can make several serial passes of up to `tupleCapacity` in one invocation,
including its median walk. `candidateCapacity` is 0 to 4,194,304, inclusive. Each grid axis is
limited to 2²³. Device storage and dispatch limits can further reduce supported shapes.

{/* lens:GPURasterToH3 */}

{/* parameters: GPURasterToH3 generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPURasterToH3` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPURasterToH3`.

- Packer: `getGPURasterCellExchangeParameterValues(grid, localOrigin?)`, writes `GPU_RASTER_CELL_EXCHANGE_PARAMETER_LENGTH` (8) `float32` values.
  - Input port: `parameters`.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges
  - `localOrigin` (`readonly [number, number]`)

{/* /parameters */}

### `GPUH3ToRaster`

Import `GPUH3ToRaster` from `@luma-contributors/analysis/gpu-spatial-analysis`. Supply one
float32 value for each original H3 row and an optional uint32 `mask`. Zero masks and nonfinite
values exclude rows. To round-trip, pass `GPURasterToH3.output.mean` as `values`, its `validity`
as `mask` and its `status.complete` as `inputComplete`. A supplied `inputComplete` must equal 1
for the burn to publish. Pack the target affine separately when its grid differs. Both grids use
the same projected CRS as the supplied boundaries.

Target pixels take the value from the lowest eligible original row covering their centers, using
half-open scanlines and spans. `cellRows` writes the original winning input row. Unassigned
pixels carry NaN, validity 0 and row `0xffffffff`. If an eligible ring loses pixel-space area or
produces nonfinite pixel coordinates without a certified miss, `status.complete` clears and the
entire output raster is withdrawn with the same sentinels. This happens even when the optional
`status.unresolvedCount` destination is omitted. `status.candidateOverflow` separately reports
insufficient crossing capacity. An invalid affine or incomplete upstream input also withdraws
the output. Center assignment preserves constant intensive values on assigned pixels. Extensive
totals require a fractionally conservative burn.

The reference tier accepts up to 65,536 H3 rows and 2 to 4,194,304 scanline crossings. Each grid
axis is limited to 2²³, and `grid.height * (grid.width + 1)` must fit uint32. The rasterizer fills
each span in one invocation of up to `grid.width` columns. The crossing budget bounds a separate
table. Device storage and dispatch limits can further reduce supported shapes.

The `raster-cell-exchange` fixtures include a projected H3 exactextract mean and count comparison,
a constant-band conservation case and a pixel-center point-in-polygon reference. Run the independent
comparison on the identical projected polygon and raster with `verify-projected-h3.py` in the
test directory.

{/* lens:GPUH3ToRaster */}

{/* parameters: GPUH3ToRaster generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUH3ToRaster` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUH3ToRaster`.

- Packer: `getGPURasterCellExchangeParameterValues(grid, localOrigin?)`, writes `GPU_RASTER_CELL_EXCHANGE_PARAMETER_LENGTH` (8) `float32` values.
  - Input port: `parameters`.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges
  - `localOrigin` (`readonly [number, number]`)

{/* /parameters */}
