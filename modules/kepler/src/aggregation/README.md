# Resident cell aggregation

`GPUKeplerAggregation` reuses `GPUPointDensity` for selected grid and hexagon working sets. It
borrows packed float32 XY source chunks, optional float32 weights, and uint32 selection/validity
masks. Logical lengths must agree; physical chunk boundaries may differ. Inputs must already
be projected into a common planar coordinate system. Rebase coordinates before upload when
float32 cannot distinguish nearby cell boundaries.

```ts
const aggregation = new GPUKeplerAggregation({
  device,
  positions,
  weights,
  selectionMask: explorer.selectionMask,
  validity: validWeightRows,
  statistic: 'sum',
  topology: {
    kind: 'grid',
    origin: [0, 0],
    cellSize: [100, 100],
    gridSize: [100, 100]
  }
});
const encoder = device.createCommandEncoder();
explorer.encode(encoder);
aggregation.encode(encoder);
device.submit(encoder.finish());

// Exact planar footprints; counts hide empty cells without a result download.
const geometry = aggregation.getPolygonGeometry();
const layer = new GPUSolidPolygonLayer({id: 'cells', ...geometry});
// Centers and values may also feed GPUColumnLayer getPosition/getElevation directly.
```

The adapter never submits commands or reads buffers. `prepare()` compiles and allocates scratch
without encoding, so a host can include it in memory admission before rendering. Changing borrowed mask, validity, position,
or weight contents and encoding again reuses the graph and output buffers. Replacing input buffers
or changing topology/statistic requires a new adapter. Destroy the adapter after its GPU work and
dependent layers have finished; borrowed source buffers remain owned by the caller.

Grid origin is its lower-left boundary. Bounds are origin plus cell size times grid size; both
maximum edges are included in the last cell. Hexagons are pointy-top, with odd rows shifted right
by half a hexagon width. Hexagon `(0, 0)` is centered at the lower-left clipping bound. Its radius
is the circumradius in source units. Set hexagon topology `assignment: 'd3'` for d3-hexbin's native
normalized-distance assignment and positive-infinity half-tie rule. The compatibility default
`'cube'` uses nearest-center cube rounding; these rules differ for some interior points, not only
ties. The d3 CPU helper and GPU implementation are checked against an independent d3-hexbin 0.2.2
fixture, including a known interior disagreement and an exactly representable GPU half tie.
Float32 division may still move a point across a boundary compared with a float64 CPU reference.
Aggregate ID is `row * columns + column`, including empty
cells. Polygon row indices and picking IDs refer to these aggregates, not original source rows.

Counts include selected finite in-bounds positions. Zero and negative weights are included.
NaN/infinite weights contribute zero and still count; pass a zero validity mask for missing rows
that should be excluded from count and the mean denominator. Means are `sums / counts`, or zero
for an empty cell. The deterministic existing sum implementation uses fixed-point quantization
and float32 outputs; it is not an exact float64 sum. `counts` are uint32; count-valued `values`
are float32 and lose integer precision above 2^24. `overflow` is a one-word resident flag for
points falling outside the hex lattice. All outputs and optional polygon geometry are owned by
the adapter. The explicit composed mask and the density primitive's key/masked-position scratch
must fit storage bindings; oversized working sets are rejected rather than silently truncated.

`memberLookup` is explicitly `not-materialized`: this adapter does not create aggregate member
lists. Geometry is created once from the fixed lattice and does not rebuild during filtering.
The current column/grid renderers use pixel radii, so their radius props are not equivalent to
world cell dimensions. Use polygon footprints for the latter. Polygons currently have zero
elevation and constant/caller-supplied colors; the scalar outputs remain resident for subsequent
color/elevation computation. The example runtime supplies resident aggregate color classification;
extrusion/elevation channels are explicitly unsupported there. Heatmap smoothing/KDE, arbitrary
aggregation operations and source-member lookup remain separate integration work. Host projection
and origin conventions must match the intended reference; the core operates in the supplied planar
frame. Tests pin origins, clipping, counts, weight policies, d3 assignment, stable identities and
ownership; they do not establish parity for every Kepler layer control or float64 boundary.

## Resident categorical Group By

`compileKeplerGroupBy(graph, props, maximumDataFrameBytes)` is exported by
`@luma-contributors/kepler`. It adds one all-source pass to the supplied `GPUCommandGraph` and
compiles the graph. It uses the same `KeplerGroupByProps` and dedicated caller-owned outputs as
`addKeplerGroupBy`.
Inputs include a source revision, prepared uint32 string-dictionary codes, an optional uint32 key
validity sidecar, and Float32 columns with optional uint32 validity for numeric measures. Each
pass supports up to 67,108,864 source rows, 1,048,576 dictionary slots including the null slot
when present in the window, and 16 measures, subject to device binding limits. `dictionaryCount`
is a global uint32 size. Without `keyWindow` the pass must fit all `dictionaryCount + 1` slots.
Use `planKeplerGroupByPasses` and `mergeKeplerGroupByPasses` for larger slot ranges or measure lists.

Null keys form one group at global slot `dictionaryCount` with key validity zero. When a pass
uses `keyWindow`, add its `start` to the output key words to recover global slots. The readable
prefix contains groups in first source occurrence order. Its length is `status[0]`. The next
three status words count invalid dictionary codes, nonfinite numeric inputs, and observed
nonfinite numeric results. The resident host refuses publication if any of those three counts
is nonzero.

Count includes all rows admitted to the group regardless of the named field’s type or validity.
Numeric reducers skip null values and present NaN or infinity. Present nonfinite inputs are
counted once per numeric source field per pass even on rows outside the key window. A group with
no usable values, or with an observed nonfinite result, has numeric validity zero and a NaN value.
Portable sum and mean require every intermediate sum to fit in Float32. An overflowing
intermediate can yield a finite result word on some backends and escape the output diagnostic.
[WGSL floating-point evaluation](https://www.w3.org/TR/WGSL/#floating-point-evaluation)

When admitted, the published luma.gl dataframe query supplies `COUNT(*)` and compatible `min`
and `max`. Numeric extrema require matching nonempty key and value chunk boundaries and use
the source validity and finite masks. Sum and mean retain the direct `GPUGroupAggregation`
path with the original source partition and Float32 arithmetic. Extrema with mismatched chunks
also use the direct path. Empty passes, passes with no eligible reducers, and passes whose
dataframe estimate exceeds the GPU byte allowance or the 32,768-command cap use the direct path.
The outer execution plan includes the child query’s command, workgroup and invocation
estimates. The query encodes as one step, which the planner can mark as oversized.

Reserve the ordinary pass estimate plus `maximumDataFrameBytes` before compiling. The allowance
is a nonnegative safe integer and must cover a conservative bound on staging buffers, query-owned
vectors and logical child-graph transients before dataframe allocation. After compiling, account
for caller-owned GPU buffers, `compiled.stats.physicalTransientResourceBytes` and the returned
`dataFrameByteLength`. `dataFrameByteLength` accounts for staging buffers, query-owned vectors
and child-graph transients and is zero for a direct-only pass. The resident host reserves readback
and ordinary pass storage first and caps the extra allowance by available session memory, the
ordinary pass estimate and the remaining space under the per-pass working-memory target.

The caller encodes and submits `compiled` and destroys it after dependent work settles. The
compiled graph owns the child query and staging buffers and borrows the supplied views. Use
`addKeplerGroupBy` to add the direct pass to a graph that will be compiled elsewhere.
