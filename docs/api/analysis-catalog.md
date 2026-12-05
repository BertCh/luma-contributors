---
title: Analysis catalog
description: Browse recorded contributor figures and query the analysis operator catalog.
---

# Analysis catalog

Browse the [interactive catalog](/explore/) for contributors across dataframe, spatial analysis,
network, raster and terrain analysis. Contributor cards include examples, parameters and recorded
input/output figures where available. For example, open [point density](/fn/point-density) for its
recorded GPU computation on a small real dataset. Entries without a recording remain discoverable
in the catalog.

The package root, `@luma-contributors/analysis`, exports the lookup functions
`searchGPUAnalysisTasks`, `queryGPUAnalysisOperators`, `getGPUAnalysisOperator`, and
`getGPUAnalysisOperatorForms`, along with their argument and result types. Use
`@luma-contributors/analysis/catalog` for the full operator and capability catalogs, data ontology,
analysis advice, and audit helpers.

Look up one operator by its package entry point and export name.

```ts
import {getGPUAnalysisOperator} from '@luma-contributors/analysis';

const pointDensity = getGPUAnalysisOperator({
  package: '@luma-contributors/analysis/gpu-spatial-analysis',
  exportName: 'GPUPointDensity'
});
console.log(pointDensity?.summary);
```

The Kepler example’s [validation and regression catalog](https://github.com/visgl/luma-contributors/blob/master/examples/deck/kepler-compute/VALIDATION-CATALOG.md) binds the existing GTWR, space-time kriging, Vecchia, applicability, conformal, scoring and FDR contributors with executable forms and diagnostics tables.

Kepler's geometry operations require finite float32 projected XY. Buffer routes additionally
require raw source XY to fit finite float32 before projection, even if a local frame could make an
out-of-range source coordinate fit. Both dissolved and per-feature buffers validate every source
before collection-wide tolerance calculation or GPU workspace allocation. Correct the source coordinates for
this input error. Buffer capacity retries remain available for finite inputs whose arrangement
needs more storage; additional capacity cannot repair NaN, infinity or float32 coordinate overflow.
The geometry validity binding instead retains each offending source row with a
`non-finite-coordinate` diagnostic and still reports valid source rows.

Kepler's native MultiPoint, MultiLineString and MultiPolygon readers consume every GeoArrow chunk
through the public geometry preparation path. Source row order, empty features, actual XY and
cumulative feature, line, polygon and ring offsets are preserved, including zero physical chunks.
The readers accept XY planar geometry of their named family. Float64 coordinates that lose
precision under the default reject-loss policy (for example 0.1) and XYZ input are refused.
The installed Apache Arrow runtime also refuses int64-offset columns because it lacks LargeList.
Spherical edges are refused whether declared at the descriptor top level or in metadata;
conflicting declarations are refused.

Kepler's `polygon-triangles` tables use the same CPU/GPU publication schema. Each counted triangle
retains its source and triangle IDs, including original part indices after empty parts. `degeneracy` is `none`, `line` or `point`, with Polygon,
LineString or Point geometry respectively; the catalog therefore declares mixed geometry.

Kepler's `listCatalogEntries()` lists the full analysis catalog and explicitly qualified binding
extensions. Every row has an `identity` with `package` and `exportName`. Use both fields to join
bindings and lens scenarios and to key UI rows. The network and spatial
`addVisibilityGraphRecipe` exports have separate rows. The `runnable` field reports how an entry
can run in the host, and `reason` describes entries with no runnable route. For entries with
bindings, `engine` reports the execution routes available across those bindings. The `bindingIds`
and `lensScenarioIds` fields identify the registered operations and scenarios for that identity.
`groupCatalogLensScenarios()` returns a map keyed by `JSON.stringify([package, exportName])` for
scenarios with a resolvable identity.

### Kepler binding transport and admission

The Gaussian predictive score, ensemble score and FDR bindings accept native numeric tables as
well as point features. Their input port has `acceptsTable: true`; native transport is
`{type: 'table', table}` through the typed catalog data route (`runDataGpu` for GPU execution).
Feature transport remains a FeatureCollection with numeric properties and optional point geometry.
Native tables declare `rowCount`, matching `columns` and `columnTypes` keys, and that many values
in every column; `geometryColumn` is absent. Required numeric column mappings still apply.
Column-only tables need no synthetic points or geometry vertex count. The binding's
`maximumFeatures` is a total row cap on the table route (2,048 for these validation bindings),
and a feature cap on the feature route; geometry-specific admission applies only to features.
`feature_index` identifies the zero-based input row in either transport, not a caller ID.
Output `geometryFromInput: 'points'` means inherit the selected input's geometry: native tables
remain geometry-free and feature results preserve their point geometry. The older scalar
`geometry` field is a compatibility fallback. Clip output similarly uses
`geometryFromInput: 'features'` to inherit the subject's line or polygon geometry.

Binding parameters accept finite numbers or trimmed decimal/scientific numeric text matching
`^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$`, for example `-0.5`, `.25`, `1.` or `2e-3`.
Scalar numeric parameters reject hexadecimal, binary and octal text, booleans and arrays;
integer parameters additionally require whole numbers. Numeric lists accept arrays of finite
numbers or comma-separated decimal/scientific text, rejecting empty entries. Both explicit spellings of a numeric alias
are validated before comparing them, and conflicting values reject rather than choosing one.
For the generated ten-step FTLE binding, `timeStep` is signed seconds in [-1, 1], excluding zero:
`Math.fround(timeStep * 10)` must also be finite and nonzero. A tiny nonzero double whose duration
rounds to Float32 zero is refused. The flow-map packs the step itself as Float32 too: choose
`Math.fround(timeStep)` finite and nonzero. The current duration-only check can admit `-1e-46`,
which packs to negative zero and cannot advance particles, even though its ten-step duration is
nonzero in Float32. A negative step that remains nonzero in Float32 selects backward integration.

Units follow the selected binding route: geographic metric-grid controls use metres after local
projection; planar controls use coordinate units. Explicit `source-coordinate-units` metadata
means source coordinate units. Legacy `unit: 'crs'` retains the conservative label **CRS units**;
it does not promise metres or a particular projection. Consult each binding's coordinate mode,
column mappings, numeric constraints and capacity limits before executing it.

`result.stages` is optional. Raster embedding PCA and projection supply it with each stage's
CPU/GPU execution location, including the CPU eigensolver. Check for its presence before
iterating. Scoring and FDR results may omit it. When stages are absent, read
`result.dispatchedContributors` if supplied as evidence of actual GPU work; that list
does not reconstruct CPU stages or certify the complete pipeline. If neither field is supplied,
execution-stage evidence is unavailable. A GPU binding may contain CPU stages; do not infer
every stage's location from its engine or reconstruct supplied provenance from contributor names.

Kepler's bucketed CPU DBSCAN route admits at most **20,000 total input points**. The curated
cluster-and-footprint recipe has a separate limit of **6,000 total input points** on both CPU and
GPU routes. These are total-input admission limits, not per-chunk limits or a general GPU DBSCAN
ceiling. The Kepler ICP binding accepts `maximumIterations`, with a default of 10 and a range
of 1–30. The producer's independent default is 20 with range 1–100.

Enabled next actions preserve geometry-free results as typed table text. Keeping a table run
captures its original scalar schema and values in a `source-table` snapshot, including caller
columns named `row_index`; replay does not generate replacement row indices. This source admits
at most 100000 total rows, 64 columns, 1000000 cells and 262144 JSON characters per snapshot;
consuming bindings may enforce smaller row limits. Nonfinite numeric missing-value sentinels and
signed zero survive serialization. The original three host source operations retain their order,
with `source-table` appended.

Saved conflicting spellings open as a blocked editable form. Correct the canonical control or
reset edits before Run; default invocation parsing and every execution route still reject
explicit conflicts.

Find an operation: [spatial](#spatial-analysis-chooser), [network](#network-chooser),
[terrain](#terrain-chooser), [raster](#raster-analysis-chooser),
[dataframe](#dataframe-analysis-chooser), [geospatial](#geospatial-chooser),
[point cloud](#point-cloud-analysis-chooser), [Gaussian splat](#gaussian-splat-analysis-chooser),
or [computation records and views](#computation-records-and-views-chooser).

### Kepler metric sphere selection for Gaussian splats

Kepler's GPU-only `splat-select-sphere` binding uses
[`GPUSplatSelection`](./splat-analysis.md#gpusplatselection) to retain valid Gaussian centres
inside a closed sphere in one decoded local Cartesian scene. Both routes accept 1 through 4,096
input rows (`MAXIMUM_CATALOG_SPLAT_ROWS`), subject to device storage binding limits.

Import `runCatalogResidentSplatSelection` from `@luma-contributors/kepler` and call
`runCatalogResidentSplatSelection({device, signal}, scene, {center, radiusMeters})` for resident
columns. Supply `scene.rowCount`, `scene.metersPerUnit` and one live luma.gl `Buffer` per column
on `device`, with `STORAGE` usage and tightly packed data starting at byte zero.

| Scene column | Packed values per row |
| --- | --- |
| `positions` | Three float32 centre coordinates in scene units |
| `scales` | Three float32 linear one-sigma axis lengths in scene units |
| `rotations` | Four float32 quaternion components in wxyz order |
| `opacities` | One float32 linear opacity |
| `sourceIds` | One uint32 caller ID |
| `mask` (optional) | One uint32 word. Zero excludes the row before Gaussian validity checks. |

For a geometry-free scalar table use
`runCatalogOperationAsync(SPLAT_SELECTION_BINDING, {center, radiusMeters, metersPerUnit}, {scene}, {device, signal})`
with `scene` as a catalog table input (`{type: 'table', table}`). Supply numeric `x`, `y`, `z`,
`scale_x`, `scale_y`, `scale_z`, `rotation_w`, `rotation_x`, `rotation_y`, `rotation_z`, `opacity`
and `source_id` columns. The optional numeric `mask` uses the same uint32 convention. Use
`table.coordinateSystem: 'planar'` or omit the declaration for local Cartesian coordinates.
Workflow table decoding preserves explicit coordinate declarations, so `EPSG:4326` is rejected
by the binding before upload on both the direct table and workflow routes.

Supply three scene-coordinate components in `center` that round to finite float32 values. The
positive `radiusMeters` divided by `metersPerUnit` must round to a positive normal finite float32.
The boundary is inclusive at float32 precision. `metersPerUnit` must be finite and positive, apply
to all three axes and keep finite float32 coordinates finite when converted to meters. Meter
coordinates scale about the scene origin.

| Report table | Contents |
| --- | --- |
| `selected-splats` | Retained centres in ascending `source_row` order, exact `source_id` values through `0xfffffffe`, `validity = 1`, local `x`, `y`, `z` and local `x_meters`, `y_meters`, `z_meters`. The missing ID word `0xffffffff` becomes null. |
| `splat-selection-status` | One row with `row_count`, `count`, `invalid_count` for unmasked invalid Gaussian rows, and `meters_per_unit`. The status row is present for an empty selection. |

Keep caller-owned resident buffers alive with stable contents until the promise settles. The
session owns its scratch and outputs and reads back counts and retained rows. Pass an abort
signal to withhold superseded results. A cancelled run drains submitted work before releasing
its resources and rejecting.

### Kepler network snapping

`network-snap-points` takes Point and MultiPoint features and a LineString or MultiLineString
network. It accepts up to 5,000 point positions, 20,000 line features and 200,000 line vertices.
The built network is limited to 50,000 edges. `maximumSnapDistance` defaults to 100 and accepts
values from 0 to 1,000,000 inclusive. A point exactly at that distance is eligible. Distances use
planar coordinate units or metres in a local azimuthal equidistant frame for `EPSG:4326`.

The `snapped-points` table has one row per input point position, including the parts of a
MultiPoint in input order. `source_id` identifies the caller's point feature. `edge_id` identifies
the built edge, and `edge_source_id` identifies the caller's line feature. `fraction` measures
position along the whole built edge from its first node. Unsnapped rows retain their input
position and carry null edge, fraction and distance fields. An empty network emits these rows
with an empty `dispatchedContributors` list and no `summary.snap_search` field. At the raw GPU
operator boundary the missing-edge word is `0xffffffff`, and missing fractions and distances are `-1`.

Explicit CPU execution and GPU fallback share the same snap adapter. For eligible queries and
segment endpoints that pack exactly into float32, it gives `computeMapMatchingOnCPU` one
disconnected CSR edge per segment and one track per point. The result seeds a host search on the
original projected coordinates. The host checks every segment's bounding box per query and
evaluates candidates whose bounds can match or improve the best distance. It resolves ties by
built-edge order and then segment order. Zero-radius hits require a closed bounding-box hit
and a certified orientation of zero. Queries with nonfinite projected coordinates remain
unsnapped. Coordinates that lose precision in float32 packing use host selection directly.
The `network-flow-aggregation` binding batches both ends of each valid pair through this
adapter. `network-cost-matrix` batches origins followed by destinations. Each uses its own
routing and row mapping.

Automatic execution prefers WebGPU when a device is supplied. The GPU search pads the caller's
radius for float32 roundoff. The host checks zero-radius rows, hits near zero or the caller's
limit, and hits where a competing segment's bounds overlap the candidate's rounding interval.
Other interior hits retain their float32 distance and segment fraction. Even on this path the
host can visit every segment's bounds for a hit. Nonfinite projected topology or magnitudes
above `2 ** 60` require host checks. Extreme float64 differences and products can underflow
or overflow in host distance and fraction calculations.

The shared host search is [`computeNearestSegmentOnCPU`](./gpu-network/operators.md#float64-nearest-segment).
Kepler also rechecks a GPU-selected segment when distinct original endpoints pack to the same
float32 point or when the GPU reports an endpoint and the Float64 projection lies in the interior.

For geographic data, the segment distance and projection are computed in the local search
frame. The whole-edge fraction places the published point on the source polyline using the
same interpolation as shortest paths and service-area slices. Latitude and ordinary longitude
interpolate linearly. Segments that cross the antimeridian interpolate along the wrapped
longitude delta and preserve the source endpoints.

## The operator catalog

The interactive catalog links to recorded runs. The operator catalog is a data model that lists
every exported contributor class and every `add*Recipe` function of all ten entry
points: `analysis-core`, `computation-record`, `gpu-spatial-analysis`, `gpu-network`,
`gpu-terrain`, `raster-analysis`, `dataframe-analysis`, `pointcloud-analysis`, `splat-analysis` and
`geospatial-analysis`. `analysis-core` includes
[`GPUDirtyRegionInvalidation`](./analysis-core/dirty-region-invalidation.md#gpudirtyregioninvalidation),
[`GPUAdaptiveTimeStep`](./analysis-core/fitting-kernels.md#gpuadaptivetimestep),
[`GPUCounterRandomStream`](./analysis-core/fitting-kernels.md#gpucounterrandomstream) and the fitting producers
[`GPUDenseNetwork`](./analysis-core/fitting-kernels.md#gpudensenetwork), [`GPUFittingCoordinateEncoder`](./analysis-core/fitting-kernels.md#gpufittingcoordinateencoder), [`GPUFittingGradientSums`](./analysis-core/fitting-kernels.md#gpufittinggradientsums), [`GPUFittingMinibatchOrder`](./analysis-core/fitting-kernels.md#gpufittingminibatchorder) and
[`GPUAdamStep`](./analysis-core/fitting-kernels.md#gpuadamstep).
[`GPUMultilevelMonteCarlo`](./analysis-core/fitting-kernels.md#gpumultilevelmontecarlo) estimates a finest-model mean from coupled simulations.

[`GPUEnsembleKalmanFilter`](./analysis-core/ensemble-kalman-filter.md#gpuensemblekalmanfilter)
assimilates point observations into a gridded forecast ensemble.

[`GPUParticleFilterLocalization`](./analysis-core/ensemble-kalman-filter.md#gpuparticlefilterlocalization)
updates a planar pose ensemble from odometry and one occupancy or landmark-range observation.

[`GPUEnsembleCMAES`](./analysis-core/fitting-kernels.md#gpuensemblecmaes) fits continuous
parameters when each forward evaluation returns a scalar loss.
[`GPUEnsembleCMAESBatch`](./analysis-core/fitting-kernels.md#gpuensemblecmaesbatch) evaluates
one population and provides matched GPU and CPU graph forms.

[`GPUPoseLeastSquares`](./analysis-core/fitting-kernels.md#gpuposeleastsquares) makes one
robust, damped reprojection attempt per independent calibrated pinhole pose.

[`GPUActiveSet`](./analysis-core/active-sets.md#gpuactiveset) compacts masked rows and prepares
indirect dispatch. [`GPUActiveSetPropagation`](./analysis-core/active-sets.md#gpuactivesetpropagation)
records activation rounds and logical work on an index grid.

[`GPUScenarioEnsemble`](./analysis-core/fitting-kernels.md#gpuscenarioensemble) runs a caller GPU
model over scenario batches and summarizes aligned cells.

[`GPUCertifiedDecision`](./analysis-core/certified-decision.md#gpucertifieddecision) filters packed
orientation, incircle and threshold signs and identifies uncertain rows for CPU rechecking.

The neural compute kernels are available through
[`GPUNeuralKernelSet`](./analysis-core/neural-kernels.md#gpuneuralkernelset) or directly as
[`GPUNeuralActivation`](./analysis-core/neural-kernels.md#gpuneuralactivation),
[`GPUNeuralConvolution`](./analysis-core/neural-kernels.md#gpuneuralconvolution),
[`GPUNeuralDeformableConvolution`](./analysis-core/neural-kernels.md#gpuneuraldeformableconvolution),
[`GPUNeuralDepthwiseConvolution`](./analysis-core/neural-kernels.md#gpuneuraldepthwiseconvolution),
[`GPUNeuralFlashAttention`](./analysis-core/neural-kernels.md#gpuneuralflashattention),
[`GPUNeuralMatMul`](./analysis-core/neural-kernels.md#gpuneuralmatmul),
[`GPUNeuralResidualLayerNorm`](./analysis-core/neural-kernels.md#gpuneuralresiduallayernorm), and
[`GPUNeuralRotaryEmbedding`](./analysis-core/neural-kernels.md#gpuneuralrotaryembedding).
The single-token decode chain uses
[`GPUNeuralKeyValueCache`](./analysis-core/neural-decode.md#gpuneuralkeyvaluecache),
[`GPUNeuralDecodeAttention`](./analysis-core/neural-decode.md#gpuneuraldecodeattention),
[`GPUNeuralMatVec`](./analysis-core/neural-decode.md#gpuneuralmatvec),
[`GPUNeuralRMSNorm`](./analysis-core/neural-decode.md#gpuneuralrmsnorm),
[`GPUNeuralSwiGLU`](./analysis-core/neural-decode.md#gpuneuralswiglu), and
[`GPUNeuralTokenSampling`](./analysis-core/neural-decode.md#gpuneuraltokensampling).
[`GPUPoseRecordConvert`](./analysis-core/camera-geometry.md#gpuposerecordconvert)
converts batches between the shared matrix and quaternion pose formats or inverts matrix poses.

A test fails when an exported contributor or recipe has no entry.

Each operator has a primary capability family (`network-routing`,
`terrain-hydrology`, `raster-focal`, `raster-time-series`, `dataframe-aggregation`,
`pointcloud-ground`), its package, input and output data kinds, an optional one-line `summary`,
`dimensionality` (`'2d+time'` for temporal operators, `'3d'` for point clouds and splat scenes),
and the tests and documentation that cover it.

All 261 original spatial descriptors now have summaries from public TSDoc, with editorial overrides
where the opening documentation is absent or chiefly provenance. Both spatial and all-entry text
queries search these summaries. The static metadata is prepared by
`node scripts/generate-spatial-catalog-summaries.mjs`; review its printed module before updating
`spatial-analysis-operator-summaries.ts`. Text queries use these prepared summaries; route metadata
comes from the source-owned planner records described below.
The type remains optional for other catalog extensions; consumers should fall back to `exportName`
when a record has no summary.

An operator's identity is its full entry-point `package` plus `exportName`. The spatial and network
entry points each export `addVisibilityGraphRecipe`: the spatial CSR recipe builds adjacency and
degree, while the network CSR recipe adds exact or sampled network metrics. Pass both fields to
`getGPUAnalysisOperator` for either recipe. A bare name still resolves when unique and throws when
ambiguous. Catalog records, evidence, limits and arrays are frozen and their types are readonly;
copy a descriptor before adding application-specific fields.

The canonical data-kind tuple and `REUSED_ANALYSIS_OPERATORS` are also frozen at declaration;
mutating them cannot change a later guard or discovery call.

Neither visibility recipe produces polygons. The spatial recipe's CSR mode reports `count`,
`requiredCount`, `overflow`, `candidateOverflow` and `invalidCount`; network CSR adds its network
metric statuses, including `zeroWeightCycle`. The dense reference overload retains its packed
status and result layout.

The website inventory retains each overload's props and return fields. Its checker selects the
contract from the example call's inline literal `mode`; for visibility an omitted mode selects
the reference overload. Required options distinguish overloads when multiple modes allow omission.
Explicit CSR calls are checked against CSR return fields. Overload examples
with an unresolved or unknown mode fail validation. Documentation and same-name lens evidence
use the full entry-point identity. Extraction deduplicates actual re-exports and reports eligible
declarations with missing qualified metadata, including public factories.

`getGPUAnalysisCapabilityCatalog()` derives each family's `operators` and `operatorIdentities` from
the finalized records. Use `operatorIdentities` to retain entry-point information. Historical
`GPU_SPATIAL_ANALYSIS_CAPABILITIES` membership stays unchanged.

Join an operator's `primaryCapability` to the capability's `id`. The capability carries the
discovery domain, pipeline stage and related capability IDs. The website inventory stores the
capability ID as `ontology.capability`.

The all-entry records for `GPUConstrainedDelaunayTriangulation`, `GPUDelaunayTessellation`,
`GPUMinimumBounds` and `GPUPolygonTriangulation` also expose optional `forms.cpu` and `forms.gpu`
identities. For example, the minimum-bounds record links `CPUMinimumBoundsOperation` and
`GPUMinimumBoundsOperation`, each qualified by `@luma-contributors/analysis/gpu-spatial-analysis`.
These are operation forms of the existing contributor, so they add no contributor records.
Polygon triangulation's forms use that public spatial entry even though their implementation
lives in analysis-core. Omitted `forms` means no form metadata was recorded.

### Stability tiers

Every operator and capability record carries a `stability` field. All records are
`'experimental'` today. An experimental API may change or be removed before or after the
alpha without a deprecation period.

A `'stable'` record must meet every part of the R19-22 admission rule.

- An independent correctness oracle.
- A CPU twin or a documented reason for having none.
- A documentation heading for the operator.
- An audited catalog record.
- A translated-scene fixture.
- A completeness fixture.
- Device results on GPUs from two vendors.

### Tier and limits

Every operator has a `tier`:

- `'scale'`: the kernels are parallel over the data and sized by device limits. Limits that still
  exist (for example a neighbor capacity of 64) are listed in `limits`.
- `'reference'`: a single-invocation, exhaustive or small-dense design with a hard maximum size. Use
  these for small problems, oracles and teaching, not for million-row inputs. `limits` lists each
  maximum as `{name, maximum, reason, source}`, where `source` is the file that enforces it, or
  `limitation` describes a serial step that has no numeric maximum.
- `'unknown'`: the execution tier has not been audited. It does not imply a scale implementation.

Of the 593 all-entry catalog records, including helpers, 68 are `scale`, 32 are `reference`,
and 493 are `unknown`. The historical spatial catalog contains 7 `scale`, 11 `reference`, and 243
`unknown` records. The default all-entry query omits helpers and returns 63 `scale`, 32
`reference`, and 491 `unknown` records across the tier filters.

A capability's `outputBound` describes the family. An operator's `cardinality` describes its own
output bound. Across all entries, 56 records are source-sized, 37 fixed-sized, 29 capacity-bounded,
10 mixed, and 461 unspecified. For example, `GPUClassBreaks` writes `maximumClassCount + 1`
break edges, one class count and, when requested, `maximumClassCount` frequency rows.

The operator coordinate field uses `['unspecified']` when it has no authored model. The 33 splat
operators are discoverable as local Cartesian.

For unaudited metadata, `status: 'unknown'` differs from a confirmed empty status list and
`readback: 'unknown'` differs from confirmed `'none'`. Queries can select `'unknown'` for `tier`,
`status` or `readback`; a query for a known status excludes unknown records. Audited exceptions
include K-shortest paths' convergence, iteration and candidate-overflow status and the snapshot
arena's `'explicit-adapter'` readback.

In the all-entry catalog, an audited empty `status` list means no one-row status view under a
catalog status name. It does not rule out per-row or packed code words, solver `code`, or counts
under other names such as `caseInvalidCount`. Unaudited metadata is `'unknown'`, including records
whose source has not been inspected; it must not be read as an audited absence. The
[catalog status source check](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-spatial-analysis/ontology/catalog-status-source.node.spec.ts)
checks named exceptions as well as inspectable output types; it is not an audit of every shader write.

A status list is the union of kinds an operator publishes or forwards, including optional views,
nested table ports and recipe stages. It does not promise that every invocation or mode exposes
every kind. For example:

```ts
import {
  getGPUAnalysisOperator,
  queryGPUAnalysisOperators
} from '@luma-contributors/analysis/catalog';

// Unaudited: the recording contract describes copies, but its catalog status is not audited.
getGPUAnalysisOperator({
  package: '@luma-contributors/analysis/computation-record',
  exportName: 'GPUSnapshotTap'
})?.status; // 'unknown'

// Audited absence of catalog scalar kinds: this operator instead has a status code word.
getGPUAnalysisOperator({
  package: '@luma-contributors/analysis/gpu-spatial-analysis',
  exportName: 'GPUAreaOfApplicability'
})?.status; // []

// Includes GPUCellAggregation, GPUCellRollup and GPUCellPyramid table overflow,
// plus addBuildingTessellationRecipe's local recipe-level and reference per-overlay overflow.
queryGPUAnalysisOperators({status: 'overflow'});
// Includes GPUCellRollup and GPUCellPyramid: inherited source loss reaches these outputs.
queryGPUAnalysisOperators({status: 'candidateOverflow'});
// Selects unaudited records; a query for 'overflow' excludes them.
queryGPUAnalysisOperators({status: 'unknown'});
```

For `addBuildingTessellationRecipe`, local mode exposes the recipe-level flag
`result.status.overflow`, alongside `result.status.count`, `result.status.requiredCount`,
`result.status.candidateOverflow` and `result.status.invalidCount`. The default reference layout
returns one polygon-overlay output per building: `result.outputs[i].status.overflow` diagnoses that
overlay's final capacity, alongside `result.outputs[i].status.count`,
`result.outputs[i].status.candidateOverflow` and `result.outputs[i].status.requiredRingCount`.
The separate `result.outputs[i].boundary.status.requiredCount` is the selected boundary-edge
requirement, not an output feature or geometry ring requirement. A caller-owned overlay may omit
`requiredRingCount` and instead supply optional `result.outputs[i].status.ringCount` (stored rings),
`result.outputs[i].status.uncertainCount` (uncertain intersection pairs) and
`result.outputs[i].status.nodedSegmentRequiredCount` (unclamped noded-piece requirement).
Discovery includes those supplied views as well as the default views. These are per-overlay
polygon/ring and boundary-edge diagnostics, rather than a local recipe-level flag. The reference
recipe's own `result.status` contains packed `sampling` status and per-building `complete` flags.
Thus the mode distinction is the port path and scope, not the existence of all count or overflow
views. Check the selected result shape before reading a catalog-listed kind.

The qualified `gpu-spatial-analysis` identities `addBuildingTessellationReferenceRecipe` and
`addLocalBuildingTessellationRecipe` are also discoverable in the `building-and-street-analysis`
family. Both consume boundary lines, an enclosure polygon, building-ID attributes and parameters;
both produce polygon geometry, attributes and diagnostic summaries. The reference route returns
**dissolved polygon rings** in `result.outputs[i]` with the per-overlay status above. The local
route returns **fixed-stride convex polygon pieces** in `result.outputs.positions` and `result.outputs.cells`,
with packed per-building `result.outputs.buildingStatus` and the five recipe-level scalar views.
Read each `cells` record's first word for that piece's vertex count; its second word is the required
vertex count, followed by source-building and source-sample IDs. A piece can have more than three
vertices. Internal piece edges remain; this representation has no dissolved shell/hole hierarchy.
See the [urban morphology contract](./gpu-spatial-analysis/urban-morphology.md#addbuildingtessellationrecipe--ur01)
for both named imports and output layouts.

The reference route accepts at most 64 buildings, 32 total enclosure vertices and 128 total
boundary samples per call. The local route accepts at most 1,000,000 buildings, 16,777,216 total
samples, 32 total enclosure vertices and 32 enclosure rings per call; per building it admits at
most 32 own samples and 256 candidates, per convex piece at most 128 vertices, and per indexed
query attempt at most 8,192 visited rows. Device storage limits may lower these bounds;
reference overlay capacities and local certification/overflow still apply.

Publisher and forwarding examples use different port scopes:

- `GPUShapeGenerator` publishes optional `vertexCount` at `output.vertexCount`; it appears in
  `queryGPUAnalysisOperators({status: 'vertexCount'})` even when a caller omits that view.
- `GPUCellAggregation` publishes table `output.status.count`, `overflow` and optional `requiredCount`.
  `GPUCellRollup` publishes the same final-output fields and `candidateOverflow` for inherited
  source loss. `GPUCellPyramid` publishes them under `output.levels[i].status`; coarser levels
  carry inherited `candidateOverflow`. A scalar table count is distinct from the packed level-count array.
- `GPUSpatialWeightsTransform` and `GPUSpatialWeightsTranspose` preserve capacity flags under
  `outputWeights.status`. `GPUChunkedSpatialWeightsTransform` also preserves chunk-local capacity
  flags at `outputWeights.chunks[i].weights.status`. When an input supplies `complete`, these
  operators publish the derived matrix-level certificate at `outputWeights.status.complete`.
  Optional `output.status.inputIncomplete` reports a failed input certificate on the current
  submission. Packed transpose excludes input `count` and `requiredCount` because out-of-range
  columns can be dropped. Read `outputWeights.offsets[columnCount]` for the retained slot count.
- `GPUSegmentSnap` has per-line `output.status.candidateOverflow` diagnostics, so its audited
  scalar status list remains `[]`; it is excluded from scalar `candidateOverflow` discovery.
- `GPUEmergingHotSpots` advertises optional `includedCount`: `output.includedCount` is the exact
  included input population (finite bins in included cells), rather than emitted rows or per-cell
  hot/cold slice counts. `GPUEmpiricalBayesRates` and `GPUMultivariateLocalGeary` also publish an optional
  `output.includedCount` population.
- `addSpatialRegressionRecipe` exposes solver `stage.code` in `result.status.stages` for ordinary
  least squares and spatial diagnostics. `stage.status.invalidCount` counts excluded rows in each
  stage's input domain. Optional GWR stages instead expose per-observation `rowCodes`.


Additional status scopes are independent even when their names match:

| Producer and destination | Population or promise |
| --- | --- |
| `addDrainageNetworkRecipe`, `result.status.stages` entry `stage: 'downstream-distance'` | `status.unresolvedCount` counts cells whose downstream distance remains unresolved. |
| `addDrainageNetworkRecipe`, `result.status.stages` entry `stage: 'stream-network'` | `status.unresolvedCount` counts unresolved stream-network cells, separately from the distance population. Do not add the two counts or reinterpret them as successful fallbacks. |
| `addBuildingAdjacencyRecipe` | `result.status.complete` certifies shared-path coverage for the result, including supplied run vertices and candidates. It is not a count or a generic compact-table flag. |
| `GPUIslandAttachment` | Optional `output.status.count` counts emitted CSR links. `candidateOverflow` carries input loss flags and is set when input `requiredCount` exceeds the terminal CSR offset, including when supplied alone. `uncertainCount` counts fallback islands on the grid route and is zero on scan routes. `outputWeights.status.complete` qualifies a supplied input certificate against that certificate and both loss flags. Optional `output.status.inputIncomplete` flags a zero input certificate. |
| `GPUCellLevelSelection` | Mandatory `count` and optional `requiredCount` count the selected level's occupied rows, not input cells or all pyramid levels. |
| `GPUTrajectoryLocations` | Optional `iterationCount` is the configured round budget (`maximumIterations`). Final `converged` and `iterationLimitReached` report stability after that budget; the counter is not an early-stop count. |

`queryGPUAnalysisOperators({status: 'complete'})` includes building adjacency;
`{status: 'unresolvedCount'}` includes drainage; `{status: 'candidateOverflow'}` includes island
attachment; `{status: 'requiredCount'}` includes selected-level rows; `{status: 'iterationCount'}`
includes trajectory locations. These queries describe supported destinations, including optional
ones, rather than asserting that a caller supplied every destination. Trajectory locations has
no historical spatial descriptor; the historical spatial discovery API stays array-valued.

The historical `getGPUSpatialAnalysisOperator` and `queryGPUSpatialAnalysisOperators` keep their
array-only status type and known-kind filters for compatibility. An unaudited descriptor is projected to `[]` in that historical API, so its empty arrays
can mean omitted metadata. The all-entry API retains `'unknown'` for that descriptor and uses
`[]` only with affirmative audit evidence. Known-kind queries exclude unknown records in the
all-entry API; the historical query keeps its array-membership behavior.

A `candidateOverflow` always written as 0 is not listed. Other mode-specific kinds include
`GPUOffsetCurve` with `output.layout: 'compact'` and `addPatchProximityRecipe` with
`mode: 'boundary'`. `GPUOPTICS` publishes its kinds under `output.ports.status`.

Audited compact ports advertise `candidateOverflow` independently of final-capacity `overflow`.
For publishers that count retained candidates before compaction, `requiredCount` is a lower bound
after candidate loss. Check the publisher's contract: visibility CSR instead publishes `0xffffffff`
for an unknown requirement after candidate search exhaustion; never use it as an allocation size.
The [visibility CSR regression](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-spatial-analysis/urban-ecology/visibility-graph-csr.spec.ts),
“CSR failures suppress asymmetric graphs and misleading metrics”, distinguishes four required
directed slots from that unknown sentinel. Polygonize and make-valid publish `requiredRingCount`,
with no feature `requiredCount`. `GPUPolygonPrecisionReduction` also exposes delegated
`output.nodedSegments.status.requiredCount` and `output.directedEdges.status.requiredCount`:
these count noded edges and directed edges respectively, not output features or geometry rings.
Gather publishes clamped `status.count`, final-capacity `overflow`,
optional inherited `candidateOverflow` and optional `matchedCount`, with no `requiredCount`.
Nearest-join `neighborRows` and gather's `neighbors.rows` are original feature rows;
`neighborIds` may be caller identities.

Local Moran, local Geary, hot-spot analysis and global spatial statistics advertise the separate
input-weight `overflow` and `candidateOverflow` flags. Local statistics also publish `invalidCount`.
Point-in-polygon joins expose `candidateOverflow` separately; their top-level `status.overflow`
aggregates BVH, candidate and final-match capacity loss, while `matches.status.overflow` reports
only final-match capacity loss. Optional compact matches publish `matches.status.count` and
`matches.status.overflow`; their `requiredCount` view is optional even when `matches` is supplied.
When supplied, `matches.status.requiredCount` counts retained assignments before final compaction;
it is a lower bound on the full requirement after candidate loss.

Nearest-feature weights publish `outputWeights.status.overflow` and optional
`outputWeights.status.candidateOverflow`; they do not publish `requiredCount`. Local variability
retains the input weights' capacity flags in `status.stages` alongside per-stage `invalidCount`.
Cell-flow topology and surface preparation publish stage `invalidCount`, without an `overflow`
port. Discovery status lists describe these actual output or recipe-stage ports, including optional
ports, rather than inheriting the whole recipe family's status vocabulary.

SKATER, Ward, AZP and Max-p enforce a 32,768 estimated-command-node construction budget. This is
admission for the selected rows and budgets, rather than a universal row cap. SKATER compiles at
most `min(maximumRegionCount - 1, rows - 1)` cuts. Tile reprojection estimates
`3 + 2 * sources.length` nodes, admitting at most 16,382 source tiles under the same budget.

Raster limitations state the selected area and grid conditions: terrain derivatives require
orthogonal axes, and ground cell-size modes require axis alignment. Fractional zonal aggregation
supports uniform planar, ground and explicit cell-area units; explicit `cellAreas` require uniform
mode. Embedding pyramid sums/counts retain original support, including cancelling children;
direction validity is separate from support counts. Evidence may include `additionalTests`
beside its primary `tests` path for distinct supported modes.

For example `GPUNetworkFacilityOptimization` is `'reference'`: it enumerates 2^facilities subsets, or
facilities^demand assignments for the capacitated p-median, and rejects more than 2^20 candidates.
The tier describes the code as it is now. When a contributor is reworked to remove its limit, its entry
in `all-entry-points/operator-annotations.ts` changes with it.

Catalog assembly requires a qualified key whenever an annotation, kind record or question override
refers to an export name shared by multiple entry points. Internal contributor annotations are
maintained separately.

`resolveGPUAnalysisOperatorKinds` checks the qualified kind supplement first when the input
supplies a `package`, then falls back to the bare export name. A nonempty catalog kind list
takes precedence for that side.

Limits for `GPUNetworkInhomogeneousK` apply
in every correction mode: at most 1,024 events, 256 radii, 65,536 nodes, 65,536 edges, 1,048,576
event pairs, and 16,777,216 event-by-node distance rows. Event pairs must also fit the caller's
`maximumPairCount` budget. Their reasons name the enforcing source constants.

`GPUParameterBuffer` is listed because its ID is stable, but it is a helper, not an operation. It has
`role: 'helper'` and is left out of `queryGPUAnalysisOperators` unless `includeHelpers` is true.

### Forms, task search and output plans

Qualified records expose `forms.cpu`, `forms.gpu` and `forms.arrays` where recorded. An array
form names its public `package`, `exportName`, `signature`, `supportedInputs` and `differences`.
Graph and array forms may also carry `contract.signature`, `contract.supportedInputs`,
`contract.defaults`, `contract.limits`, `contract.optionHandling` and `contract.source`.
For example, inspect the qualified `GPUPointToCell` record's `forms.cpu.contract` for the named
operation signature, and `forms.arrays` for `computePointToCellOnCPU`'s packed-array signature.
Source expressions are descriptive; `'unknown'` means undisclosed, including option handling,
and does not certify that no default, limit or validation requirement exists.

Every descriptor returned by `getGPUAnalysisOperatorCatalog` has a `cpuTwin` field. A registered
twin identifies the CPU graph class under `operation` and the standalone function under `compute`.
Both are qualified by `package` and `exportName`. The value `'none'` means there is no registered
CPU graph twin. Independently available array functions remain discoverable under `forms.arrays`.

Use `getGPUAnalysisOperatorForms({package, exportName})` to look up recorded forms, recipe stages
and invocation contracts for that export. Pass a nested CPU, GPU, array or variant identity back
into the lookup to follow it. For example, find the `tiled-builder` variant of `GPURasterRegionGraph`
and then look up `addRasterRegionGraphTiles` to read its `recipeStages`. The lookup returns
`undefined` for an unrecorded identity.

Read those differences before substituting it for a GPU form: omitted CPU budgets, precision,
tie rules and device limits can differ. `forms.variants` describes prepared or chunked alternatives;
`forms.recipeStages` qualifies the stages a recipe declares on the caller's graph and gives their
`appliesWhen` conditions. For example, `addExcessRiskRecipe` lists `GPUEmpiricalBayesRates`, and
`addRasterZonalDistributionRecipe` lists `GPUGroupStatistics` for supplied whole-cell zone
assignments. Preflight mirrors of caller-owned resources are temporary and outside the stage list.
Missing metadata leaves the relationship unspecified.

Import task search and operator lookup from the package root and output planning from the catalog.

```ts
import {getGPUAnalysisOperator, searchGPUAnalysisTasks} from '@luma-contributors/analysis';
import {describeOutputs} from '@luma-contributors/analysis/catalog';

const similarPixels = searchGPUAnalysisTasks('find similar pixels');
const changed = searchGPUAnalysisTasks('change point', {question: 'what-changed'});
const ndvi = searchGPUAnalysisTasks('NDVI');
// NDVI has owner: 'upstream' and identity:
// {package: '@luma.gl/graph/gpu-raster', exportName: 'GPURasterNDVI'}.
for (const result of changed) {
  if (result.owner === 'analysis') {
    const operator = getGPUAnalysisOperator(result.identity);
    // Inspect operator?.forms and operator?.routes before choosing an execution route.
  }
}

const ols = describeOutputs({
  package: '@luma-contributors/analysis/gpu-spatial-analysis',
  exportName: 'GPUOrdinaryLeastSquares'
}, 'default', {predictorCount: 2, rowCount: 100});
const lines = describeOutputs({
  package: '@luma-contributors/analysis/gpu-spatial-analysis',
  exportName: 'GPULineChunk'
}, 'chunk', {lineCapacity: 5, vertexCapacity: 20});
```

`searchGPUAnalysisTasks('find similar pixels')` finds embedding-pixel search;
`searchGPUAnalysisTasks('change point', {question: 'what-changed'})` distinguishes single-change
testing from segmentation. `searchGPUAnalysisTasks('NDVI')` returns an upstream-owned task with
`owner: 'upstream'`; it does not add an upstream producer to the analysis census. Task results
carry qualified `identity`, `questions` and ranking `score`. The question facet selects the
analysis question; it does not change the producer's calculation or defaults.

For `describeOutputs`, sizes, capacities and active lengths count format rows: one `float32x2`
row holds two float32 elements. A declaration describes available ports, including optional
ports; it does not request their allocation. Unknown layouts return
`{declaration: 'absent', outputs: []}`. An empty list in that result is not an audited claim that
the contributor has no outputs. A known layout rejects unknown modes or missing/invalid sizes.

| Qualified producer | Mode and sizes | Allocation and readable result |
| --- | --- | --- |
| `@luma-contributors/analysis/gpu-spatial-analysis:GPUOrdinaryLeastSquares` | `'default'`, `{predictorCount: 2, rowCount: 100}` | Coefficients, standard errors and t statistics recommend capacity 16, accept minimumCapacity 3, and expose activeLength 3 (intercept first). Summary length is 22; optional fitted/residual/prediction arrays have 100 rows. Inspect `output.status.code` before interpreting the fit. |
| `@luma-contributors/analysis/gpu-spatial-analysis:GPULineChunk` | `'chunk'`, `{lineCapacity: 5, vertexCapacity: 20}` | Six offset rows are reserved; read the offset prefix through `output.status.count + 1`. `output.status.overflow` diagnoses truncation. Substring mode uses `lineCount` instead of `lineCapacity`. |

OLS capacity 16 is a maximum reservation recommendation, not a minimum allocation. Data beyond
active prefixes is unspecified unless the domain contract promises clearing. Line counts refer to
emitted lines; the terminal readable line offset bounds the vertex prefix. Solver codes and
matrix-level loss flags are distinct from compact row counts and per-row validity.


OLS predictions are available for finite predictor rows including masked rows or missing responses;
training-only centers are retained. Invalid predictor rows and failed fits produce NaN predictions.
By contrast, `output.fitted` and `output.residuals` are NaN outside valid training rows and on a
failed fit. A masked row with finite predictors can therefore have a usable prediction while its
training-row outputs are missing. These row rules are separate from the model-wide solver code.

For lines, optional `output.sourceLineIndices` has the tail sentinel
`0xffffffff past output.status.count`. Other tails follow their declared rules.
`output.status.requiredVertexCount` counts vertices for retained pieces only. It is a complete
vertex requirement only when `requiredCount === count` (no line-piece loss); with dropped lines,
it is a lower bound and cannot size the complete vertex result by itself.

The printed line example omits `lineCount` and `positionCount`, so both feasibility constraints
report `checked: false`. They do not certify that the input will fit. Supplying
`{lineCapacity: 5, vertexCapacity: 20, lineCount: 2, positionCount: 8}` checks
`lineCount * (lineCapacity + 1)` = 12 and `2 * lineCapacity + positionCount` = 18 against
4,294,967,295; those two constraints then report `checked: true`. Device bindings, per-frame
piece counts and vertex output capacity still need their own checks.

`routes` are descriptive constraints with a `name`, `kind`, `quantity`, `unit`, `scope`,
`appliesWhen`, source and accuracy implications. A `hard-limit` is an enforced ceiling;
`auto-crossover` describes route selection; `allocation` describes storage growth. For example,
the point-density route records binding bytes, while geographic-distribution metadata describes
its group-count crossover. A route without a `planner` has no executable feasibility decision:
its presence does not certify construction or replace the contributor's validation and device
binding checks. Consult the linked domain contract for route-specific limits and completeness.


#### Source-validated route constraints

These rows state individual host-enforced conditions or route decisions. They are not complete
feasibility plans: passing one row does not certify all bindings, output capacity or runtime
completeness. Boundaries and units below are checked against the corresponding source and catalog
route records; GPU numerical qualification is separate.
Class-breaks, prepared/predicate joins, neighbor search, island attachment, weights traces,
rank Markov, geographic distribution, spatial interaction, cell pyramid, point density, kernel
density and expectation-based scan identify qualified public planners. Resolve each identity
in its named package and call `getExecutionPlan` with that producer's shape and device-limit
contract. The exact-storage rows identify
`@luma-contributors/analysis/dataframe-analysis:GPUClassBreaks`. The network-qualified `addVisibilityGraphRecipe.executionPlanner` member accepts CSR
props and the graph; it is separate from spatial visibility adjacency. Descriptive byte
expressions alone never certify whole-request feasibility, and Gaussian auto eligibility is
decided per frame.

| Qualified producer | Condition and subject | Source-enforced boundary, unit and alternative |
| --- | --- | --- |
| `gpu-spatial-analysis:GPUSpatialInteraction` | `auto-dense-pair-crossover`, auto method with doubly constrained grid calibration; domain scope | Dense through 4,096 total flow pairs when origins and destinations are each at most 128; exceeding any selects sparse. Other dense requests reject above these limits. Sparse has separate convergence checks. |
| `gpu-spatial-analysis:GPUGeographicDistribution` | `auto-chunked-crossover`, `reduction: 'auto'`; domain scope | Chunked through 64 groups, sorted above 64; at most 16,777,215 total input rows on either route. Reduction order changes float32 rounding. |
| `gpu-spatial-analysis:GPUSpatialPredicateJoin` | `engine: 'auto'` for intersects/contains/within on non-point singlepart sides | Relate at average-left-vertices times average-right-vertices >= 1,024. Explicit relate output or non-legacy predicates force relate; dwithin has its distance route. |
| `gpu-spatial-analysis:GPUNeighborSearch` | Auto search, or k-nearest output | Auto chooses grid, including longitude/latitude; explicit BVH requires planar coordinates and no times. In k-nearest mode `k <= 256` neighbors per output row; radius mode uses distance support instead. |
| `gpu-spatial-analysis:GPUCellPyramid` | `input rows` on every route; domain scope | At most 2,147,483,648 total input rows. The `tile rows` route separately caps scratchTileSize at 1,073,741,824 rows per tile. Requested level-count scratch needs `resolutions.length * 64 * 4` bytes within both device buffer limits; bindings and command budgets remain separate. |
| `gpu-spatial-analysis:GPUPointDensity` | `workgroup` weighted sums/means requested by statistic or output ports, sumAccumulation auto/workgroup; binding scope | `gridSize[0] * gridSize[1] * 12 <= min(134217728, device.maxStorageBufferBindingSize, device.maxBufferSize)` bytes: at most 11,184,810 whole-grid cells before tighter device limits. Input chunking does not lift this limit. Larger weighted grids require explicit atomic accumulation, whose float rounding is order dependent. |
| `gpu-spatial-analysis:GPUKernelDensity` | Every method's index grid | `(indexGridSize[0] * indexGridSize[1] + 1) * 4` bytes must fit maxStorageBufferBindingSize. Binned is Gaussian-only and has additional padded convolution constraints. |
| `dataframe-analysis:GPUClassBreaks` | Natural breaks enabled, exact mode, `materialized` storage; domain scope | Qualified `GPUClassBreaks` planner: at most 1,024 total value rows. Recompute retains exact dynamic programming with less storage and more work. |
| `dataframe-analysis:GPUClassBreaks` | Natural breaks enabled, exact mode, `recompute` storage (or auto above 1,024); domain scope | Qualified `GPUClassBreaks` planner: at most 8,192 total value rows. Monotone and approximate alternatives can change boundaries. |
| `dataframe-analysis:GPUClassBreaks` | Natural breaks enabled, exact mode, `divide-and-conquer` storage | Qualified `GPUClassBreaks` planner admits up to 16,384 packed source rows. The class capacity is 128 when only natural breaks is compiled and 64 otherwise. Exhaustive split evaluation uses double-single scores and can choose different cuts from the float32 exact routes. |
| `gpu-spatial-analysis:GPUExpectationBasedSpaceTimeScan` | Auto nearest-zone search | Indexed when maximumNeighbors < zone count and <= 65; the producer independently limits maximumNeighbors to 64 and maximumWindowLength to 32. Full scan does not lift either bound. |
| `gpu-terrain:GPUTerrainTiledFlow` | Command budget of the route selected on the graph device | At most 32,768 commands total. For 6,452 one-cell tiles and one sweep, selected resident estimates 12,932 commands; separately named `worstCaseCommandNodeCount` is 32,772. Selected tiled admits 6,451 tiles (32,767 commands), rejects 6,452. |
| `gpu-network:addVisibilityGraphRecipe` | CSR automatic metrics batches | Auto searches smaller feasible whole batches under lane divisibility, allocation/binding bytes and at most 32,768 total recipe commands. Use the network recipe's `executionPlanner` adapter; sampled maximum depth is a lower bound. |
| `raster-analysis:GPURasterFractionalCategoricalStatistics` | Zone/category groups including missing category | `zoneCount * (categoryCapacity + 1) <= 4,294,967,294` for tiled, <= 65,535 for exact; output binding and whole-recipe schedule checks are independent. |
| `raster-analysis:GPURasterFractionalCategoricalStatistics` | Tuple schedule | At most 32,768 estimated commands. Dense IDs admit up to 127 tiles (`8 + 256 * tiles`); a `zoneDictionary` admits up to 125 (`11 + 260 * tiles`). Device bindings apply on both routes. |

Producer packages are `@luma-contributors/analysis/<entry>`. These route records have source
paths, scopes and accuracy implications; only a validated family planner can certify its own
complete set of admission conditions.

The tiled route is available through `GPUClassBreaks` and `GPUClassBreaksOperation`. The Kepler
compute example calls `GPUClassBreaks` directly in an opt-in WebGPU module worker. The worker
fits choropleth thresholds to up to 16,384 packed finite Float32 values and accepts 1–128
requested classes. The resident palette supports 1–63 colors. The worker reports interior
thresholds from the double-single objective, which can yield different cuts under float64
scoring. See [Tiled exact Jenks in the Kepler compute example](./gpu-dataframe-analysis.md#tiled-exact-jenks-in-the-kepler-compute-example).

Local Moran's executed route reports `pValueConstruction`: the CPU reference counts absolute
exceedances once (`upper-tail-count`), whereas the GPU uses `doubled-minimum-tail`. With 19 draws
their attainable floors are 0.05 and 0.10 respectively, including CPU fallback. Point-column
`spacing.invalidCount` includes rejected coordinate pairs before distance sampling; `rowCount`
counts source rows, `pointCount` counts accepted locations and `sampleSize` counts the distance
sample.

### Querying it

```ts
import {
  getGPUAnalysisCapabilityCatalog,
  getGPUAnalysisOperator,
  getGPUAnalysisOperatorCatalog,
  queryGPUAnalysisOperators
} from '@luma-contributors/analysis/catalog';

// Operators with a reference tier or a reference route.
queryGPUAnalysisOperators({tier: 'reference'});

// Temporal operators of the raster entry point.
queryGPUAnalysisOperators({
  package: '@luma-contributors/analysis/raster-analysis',
  dimensionality: '2d+time'
});

// One operator, with its limits.
getGPUAnalysisOperator('GPUNetworkFlow')?.limits;

// A name shared by two entry points needs its import subpath.
getGPUAnalysisOperator({
  package: '@luma-contributors/analysis/gpu-network',
  exportName: 'addVisibilityGraphRecipe'
});
```

`queryGPUAnalysisOperators` also accepts the filters of `queryGPUSpatialAnalysisOperators`
(`primaryCapability`, `input`, `output`, `coordinateModel`, `semantics`, `evidence`, `search`),
plus `status`, `readback` and `tier`. Gaussian random fields are discoverable through both point
and surface inputs and outputs, reflecting their point-sampling and grid modes.

The `tier` filter matches the operator's tier or one of its registered route tiers.
`GPUSegregationChange` is returned by both `scale` and `reference` queries. Its `reference`
route is `person-allocation`, capped at 1,024 units and 1,024 people per period.

`coordinateModel` matches the operator's `coordinateModels` record. `GPUPointBuffer` matches
`planar` and `spherical`, corresponding to native planar and great-circle longitude/latitude
contexts. The `geospatial-transformation` capability lists the models available across its
operators, including `ellipsoidal` for datum grid transformations.

`GPUDatumGridTransform` also accepts an [epoch parameter and a bounded tile working set](./geospatial.md#epoch-aware-datum-grid-transforms)
for caller-decoded corrections.

`GPU_SPATIAL_ANALYSIS_OPERATORS`, `GPU_SPATIAL_ANALYSIS_CAPABILITIES` and the functions that read them
still describe `gpu-spatial-analysis` (and `GPUTerrainPeakProminence`) only. They remain historical
entry-point APIs; the website inventory generator uses `getGPUAnalysisOperatorCatalog()` and
`getGPUAnalysisCapabilityCatalog()` for all entries. Operators of the other entry points come from
`getGPUAnalysisOperatorCatalog()`. The original operators also carry `tier`,
`limits` and `role` now.

Operators added to the catalog after the first families do not repeat the family scale figures
(`representativeSourceRows`, `transientMemory`, `dispatch`); their `evidence` records tests and
documentation, with `status: 'partial'` and `contract: 'unaudited'` until a contract is assigned.

### Discover operations by input and output data type

On Explore, open **Compare inputs and outputs** to browse the thirteen catalog data types.
Rows are inputs and columns are outputs. Open a populated cell to see its operations.

The website catalog's `buildCatalogConversionMatrix(entries)` takes lightweight summaries with
`authoredDataTypes` and matches them to analysis descriptors by entry point and export name.
An optional second argument supplies a different descriptor list. The pure query
`getCatalogConversions(matrix, from, to)` returns the witnesses for one ordered cell, including
their catalog IDs, qualified exports and matched port kinds. The `raster` → `polygons` cell
includes `GPURasterMaskPolygons`. The reverse cell includes `GPUPolygonRasterization`.

Each witness needs matching evidence on both port sides. Audited operators pair ports within
one supported route. An affine transform preserves the input geometry type. Compressed-raster
bilinear sampling consumes points and returns sample values, while its focal route publishes
a raster. The matrix also includes explicit pair relations and independently requestable table
products. `GPUGeoParquetTable` supplies a table → table witness for requested scalar columns,
which have their own validity and completeness alongside the selected geometry family.
Incidental settings, scratch views and companion fields supply no independent route.

Coverage depends on the granularity of the published port kinds and the available route evidence.
The matrix omits entries classified as helpers, including I/O adapters such as
`uploadGeoArrowGeometryPort`, and recognized metadata helpers without operator records.
Other tabular products alongside geometry may require a route audit. Read `matrix.issues` for
unresolved pairs, missing or ambiguous descriptors and facets that could not be matched. A blank
cell marks a gap in catalog evidence for manual review. An operation can require companion inputs.
Check buffer compatibility, conversion fidelity and chain execution against the operation contracts.

### Find a tensor-model contract

Call `getGPUAnalysisModelCapabilityCatalog()` to list the native model contracts. Call
`getGPUAnalysisModelCapability(identity)` to resolve one frozen `GPUAnalysisModelCapability`
record. Prefer a qualified `{package, exportName}` identity in stored plans. Bare names follow
the operator catalog's ambiguity rules and throw when ambiguous. Unknown identities and
operators without a model record return `undefined`.

```ts
import {
  getGPUAnalysisModelCapability,
  getGPUAnalysisOperator
} from '@luma-contributors/analysis/catalog';

const identity = {
  package: '@luma-contributors/analysis/raster-analysis',
  exportName: 'GPURasterPrithviEncoder'
} as const;
const model = getGPUAnalysisModelCapability(identity);
const operator = getGPUAnalysisOperator(identity);
```

Read `coordinateFrame`, ordered `bands`, native `input` and `output` ports, and the `weights`
binding and layout before connecting views. Supply the packed weights, shards or checkpoint
data required by the selected model route. `shapeLimits` lists inclusive bounds on individual
quantities. Apply `shapeRequirements` for joint limits and read `memory` for scratch, caller
budgets and device preflights. For example, RAFT Small limits the input to 65,536 pixels even
though either axis can reach 512. `defaultWeightShardBytes` describes a packing default.

Combine the base ports with the selected `routes` entry and supply every required destination.
Both dense backward routes require parameter and input gradients. Supervised loss also requires
`backward.meanLoss`. Neural-field fit and decode share `status.complete` and
`status.approximation`. Fit adds iteration and invalidity scalars. The embedding head declares
classification fit, regression fit and both inference routes separately. BootsTAPIR requires the
three-word tracking status. Embedding change classification requires completeness and
approximation destinations.

For compact output, `livePrefix` names each result group's count port. Read rows in `[0, count)`
and retain the accompanying status fields. RF-DETR admits 1–300 output rows and
requires count, required count, overflow, completeness and invalid count. Pack its per-frame
parameters with `getGPUImageObjectDetectionParameterValues` in the order `[threshold, a, b, c, d, e, f]`.
XFeat uses separate counts for each image and for the matches, and requires the affine
destinations. Its native invalid count and match completeness are optional.

For SAM 2 handoffs, match `featureSemantic` alongside format and dimensions. The default
image encoder mode adds `no_mem_embed` for image decode. Video prompt and propagation use the
raw features from `embeddingMode: 'video'`. The prompt stage adds the learned vector itself.
Pass both skip maps and the encoder certificate with the embedding. SAM 2 video uses a fixed
1024 × 1024 model canvas, source axes of 1–4,096 pixels, up to 64 prompt points and an imported
bank of 1–7 frames for one object. MobileSAM quantizes calibrated 0–255 RGB before resize.
EfficientTAM resizes calibrated 0–1 RGB in float32 and takes its binary mask alone on the square
model canvas.

For DA3, the caller's frame applies to conditioning cameras. Both image-only and conditioned
routes predict depth and cameras in the model's relative frame and scale. Align those predictions
before metric use. DA3 accepts 1–8 views with common axes of 14–518 pixels in multiples of 14.
Conditioning uses one 3 × 3 intrinsics matrix and one 3 × 4 extrinsics matrix per view, additional
camera-encoder shards, and optional nine-word pose rows for enabled views. See the
[multiview depth contract](./gpu-raster/multiview-depth.md#gpuimagemultiviewdepth).

For Galileo, follow each group's `bandAxes` for values and validity. Space-time cells carry
consecutive acquisitions. For partitioned cloud masking, read probabilities, labels and validity
after final publication. A nonfinal partition exposes running logits at cells with positive
weight sum and the tiling status. The minimum budget includes one tile slot plus 16 correction
bytes per output-window cell. The neural tile codec declares distinct encode and decode ports.
Encode publishes reconstruction, error report and status views. Each decode halo window is
limited to 262,144 output cells, subject to the separate total-resolution cap of 1,048,576 cells.

For batch-one raster composition, supply a `GPUModelCapability` profile for the exact
configured model. Use `validateGPUModelCapability` to check the profile, padded tile and memory
estimate. For example, two interleaved channels from `GPUModelTensorInput` can feed a
two-input `GPUDenseNetwork` with one batch row per pixel. Restore the predictions through
`GPUModelTensorOutput` using the preparation geometry, input validity and prediction certificate.
Native video, prompt, camera and compact-result ports require model-specific wiring. See
[raster model tensor I/O](./gpu-raster/model-tensor.md#model-capability-and-allocation).

## Public class reference targets

Use the entry suffix and export name together. An entry suffix below means
`@luma-contributors/analysis/<entry>`. The package root provides operator lookup. These links supplement the
existing class headings, including producers documented in family sections. They are documentation
navigation targets, separate from the catalog's repository-relative `evidence.documentation`
file paths, which remain suitable for file-existence checks. Same-name exports stay qualified;
the two visibility recipes retain distinct spatial and network contracts:

| Entry | Exports | Reference |
| --- | --- | --- |
| `gpu-spatial-analysis` | `addVisibilityGraphRecipe` | [Spatial adjacency](./gpu-spatial-analysis/urban-morphology.md#addisovistsrecipe-and-addvisibilitygraphrecipe--ur05) |
| `gpu-network` | `addVisibilityGraphRecipe` | [Network metrics](./gpu-network/visibility-graph.md#addvisibilitygraphrecipe) |

### Canonical prose contracts

Recording anchors remain available. These qualified links resolve directly to contract prose,
including grouped contracts, rather than a recording marker or generated Parameters heading.

| Entry | Exports | Reference |
| --- | --- | --- |
| `gpu-network` | `GPUNetworkInhomogeneousK` | [Inputs, outputs and limits](./gpu-spatial-analysis/point-process.md#inhomogeneous-network-k) |
| `gpu-network` | `GPUGraphCoarsening` | [Inputs, outputs and limits](./gpu-network/operators.md#gpugraphcoarsening) |
| `geospatial-analysis` | `GPUGeoParquetTable` | [Inputs, outputs and limits](./geospatial.md#gpugeoparquettable) |
| `gpu-spatial-analysis` | `GPUTileFeatureMerge` | [Inputs, outputs and limits](./gpu-spatial-analysis/operators-geometry.md#gputilefeaturemerge) |
| `geospatial-analysis` | `prepareGeoArrowGeometryPort`, `uploadGeoArrowGeometryPort`, `materializeGeoArrowGeometryPort`, `materializeGPUGeoArrowGeometryPort` | [GeoArrow geometry ports](./geospatial.md#geoarrow-geometry-ports) |
| `geospatial-analysis` | `PartitionedTableScan` | [Inputs, outputs and limits](./geospatial.md#partitionedtablescan) |
| `geospatial-analysis` | `MeshArrowIngress` | [Inputs, outputs and limits](./geospatial.md#mesharrowingress) |
| `geospatial-analysis` | `exportGPUIndexedMeshToOBJ` | [Inputs, outputs and limits](./geospatial.md#exportgpuindexedmeshtoobj) |
| `raster-analysis` | `GPURasterFocalPairs` | [Inputs, outputs and limits](./gpu-raster/focal-pairs.md#focal-cross-band-statistics) |
| `raster-analysis` | `GPURasterConservativeRemapping` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#conservative-remapping-rs03) |
| `raster-analysis` | `GPURasterCurvilinearConservativeRemapping` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#gpurastercurvilinearconservativeremapping) |
| `raster-analysis` | `GPURasterWindow` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#gpurasterwindow) |
| `raster-analysis` | `GPURasterBandCalibration` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#gpurasterbandcalibration) |
| `raster-analysis` | `GPURasterMosaic` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#gpurastermosaic) |
| `raster-analysis` | `GPURasterTopographicCorrection` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#gpurastertopographiccorrection) |
| `raster-analysis` | `GPURasterExportTiles` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#gpurasterexporttiles) |
| `raster-analysis` | `GPURasterOrthorectification` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#gpurasterorthorectification) |
| `raster-analysis` | `RPC00BTransform` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#rpc00btransform) |
| `raster-analysis` | `CPURPCGeographicToPixelOperation` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#cpurpcgeographictopixeloperation) |
| `raster-analysis` | `CPURPCPixelToGeographicOperation` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#cpurpcpixeltogeographicoperation) |
| `raster-analysis` | `addRasterStackAlignmentRecipe` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#addrasterstackalignmentrecipe) |
| `raster-analysis` | `GPURasterTexture` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#glcm-texture-rs04) |
| `raster-analysis` | `GPURasterStructureTensor` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#gpurasterstructuretensor) |
| `raster-analysis` | `GPURasterBackscatter` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#gpurasterbackscatter) |
| `raster-analysis` | `GPURasterLeeSpeckleFilter` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#gpurasterleespecklefilter) |
| `raster-analysis` | `GPUTesseraRadarPack` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#gputesseraradarpack) |
| `raster-analysis` | `GPUGalileoRadarNormalize` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#gpugalileoradarnormalize) |
| `raster-analysis` | `GPURasterTemporal` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#temporal-stacks-rs06) |
| `raster-analysis` | `GPURasterOpticalFlow` | [Inputs, outputs and limits](./gpu-raster/optical-flow.md#gpurasteropticalflow) |
| `raster-analysis` | `GPURasterMaskWarp` | [Inputs, outputs and limits](./gpu-raster/optical-flow.md#gpurastermaskwarp) |
| `raster-analysis` | `GPURasterSceneFlow` | [Inputs, outputs and limits](./gpu-raster/optical-flow.md#gpurastersceneflow) |
| `raster-analysis` | `GPUVideoPointTracking` | [Inputs, outputs and limits](./gpu-raster/video-point-tracking.md#gpuvideopointtracking) |
| `raster-analysis` | `GPURasterMonocularDepth` | [Inputs, outputs and limits](./gpu-raster/monocular-depth.md#gpurastermonoculardepth) |
| `raster-analysis` | `GPUImageMultiviewDepth` | [Inputs, outputs and limits](./gpu-raster/multiview-depth.md#gpuimagemultiviewdepth) |
| `raster-analysis` | `GPUTwoViewTriangulation` | [Inputs, outputs and limits](./gpu-raster/multiview-depth.md#gputwoviewtriangulation) |
| `raster-analysis` | `GPUImagePlaneSweepDepth` | [Inputs, outputs and limits](./gpu-raster/plane-sweep-depth.md#gpuimageplanesweepdepth) |
| `raster-analysis` | `GPUImageSegmentAnything` | [Inputs, outputs and limits](./gpu-raster/segment-anything.md#gpuimagesegmentanything) |
| `raster-analysis` | `GPUImageSegmentAnything2` | [Inputs, outputs and limits](./gpu-raster/segment-anything-2.md#gpuimagesegmentanything2) |
| `raster-analysis` | `GPUVideoSegmentAnything2` | [Inputs, outputs and limits](./gpu-raster/segment-anything-2.md#gpuvideosegmentanything2) |
| `raster-analysis` | `GPUVideoSegmentAnything` | [Inputs, outputs and limits](./gpu-raster/segment-anything.md#gpuvideosegmentanything) |
| `raster-analysis` | `addPromptExtractionImageRecipe` | [Inputs, outputs and limits](./gpu-raster/segment-anything.md#addpromptextractionimagerecipe) |
| `raster-analysis` | `addPromptExtractionRecipe` | [Inputs, outputs and limits](./gpu-raster/segment-anything.md#addpromptextractionrecipe) |
| `raster-analysis` | `GPUImageFeatureMatch` | [Inputs, outputs and limits](./gpu-raster/image-feature-match.md#gpuimagefeaturematch) |
| `raster-analysis` | `GPUImageFeatureMatchLightGlue` | [Inputs, outputs and limits](./gpu-raster/image-feature-match.md#gpuimagefeaturematchlightglue) |
| `raster-analysis` | `GPUDepthOdometry` | [Inputs, outputs and limits](./gpu-raster/depth-odometry.md#gpudepthodometry) |
| `raster-analysis` | `GPUKeyframeSelection` | [Inputs, outputs and limits](./gpu-raster/image-feature-match.md#gpukeyframeselection) |
| `raster-analysis` | `GPUImageGeometryEstimate` | [Inputs, outputs and limits](./gpu-raster/image-geometry.md#gpuimagegeometryestimate) |
| `raster-analysis` | `GPUImageHeightSurface` | [Inputs, outputs and limits](./gpu-raster/image-geometry.md#gpuimageheightsurface) |
| `raster-analysis` | `GPURasterSpatialSuperResolution` | [Inputs, outputs and limits](./gpu-raster/image-geometry.md#gpurasterspatialsuperresolution) |
| `raster-analysis` | `GPUImageDenseFeatures` | [Inputs, outputs and limits](./gpu-raster/image-dense-features.md#gpuimagedensefeatures) |
| `raster-analysis` | `GPUImageObjectDetection` | [Inputs, outputs and limits](./gpu-raster/image-dense-features.md#gpuimageobjectdetection) |
| `raster-analysis` | `GPUDFineObjectDetectionHead` | [Inputs, outputs and limits](./gpu-raster/image-dense-features.md#gpudfineobjectdetectionhead) |
| `raster-analysis` | `GPUModelTensorInput` | [Inputs, outputs and limits](./gpu-raster/model-tensor.md#gpumodeltensorinput) |
| `raster-analysis` | `GPUModelTensorOutput` | [Inputs, outputs and limits](./gpu-raster/model-tensor.md#gpumodeltensoroutput) |
| `raster-analysis` | `GPUModelMaskDecoder` | [Inputs, outputs and limits](./gpu-raster/model-tensor.md#gpumodelmaskdecoder) |
| `raster-analysis` | `GPUTiledInference` | [Inputs, outputs and limits](./gpu-raster/raster-embeddings.md#gputiledinference) |
| `raster-analysis` | `GPURasterCloudMask` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#gpurastercloudmask) |
| `raster-analysis` | `GPURasterPredictionConfidence` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpurasterpredictionconfidence) |
| `raster-analysis` | `GPURasterGaussianExceedance` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpurastergaussianexceedance) |
| `raster-analysis` | `GPURasterChangeSignificance` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpurasterchangesignificance) |
| `raster-analysis` | `GPUImageSkyline` | [Inputs, outputs and limits](./gpu-raster/image-skyline.md#gpuimageskyline) |
| `raster-analysis` | `GPUImageSkySegmentation` | [Inputs, outputs and limits](./gpu-raster/sky-segmentation.md#gpuimageskysegmentation) |
| `raster-analysis` | `GPURasterGuidedFilter` | [Inputs, outputs and limits](./gpu-raster/sky-segmentation.md#gpurasterguidedfilter) |
| `raster-analysis` | `GPUImageHazeFit` | [Inputs, outputs and limits](./gpu-raster/image-haze-fit.md#gpuimagehazefit) |
| `raster-analysis` | `GPURasterRegistration` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#translation-registration-rs07) |
| `raster-analysis` | `GPURasterGCPWarp` | [Inputs, outputs and limits](./gpu-raster/expansion.md#gpurastergcpwarp) |
| `raster-analysis` | `GPURasterDenseDisplacement` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#gpurasterdensedisplacement) |
| `raster-analysis` | `GPURasterSimilarityRegistration` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#gpurastersimilarityregistration) |
| `raster-analysis` | `GPURasterInterferometricCoherence` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#gpurasterinterferometriccoherence) |
| `raster-analysis` | `GPURasterSpectralUnmixing` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#spectral-unmixing-rs10) |
| `raster-analysis` | `GPURasterSpectralClassification` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#gpurasterspectralclassification) |
| `raster-analysis` | `GPURasterEndmemberDiscovery` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#gpurasterendmemberdiscovery) |
| `raster-analysis` | `GPURasterSpectralISRA` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#gpurasterspectralisra) |
| `raster-analysis` | `GPURasterSpectralNMF` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#gpurasterspectralnmf) |
| `raster-analysis` | `GPURasterPansharpen` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#gpurasterpansharpen) |
| `raster-analysis` | `GPURasterDarkObjectCorrection` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#gpurasterdarkobjectcorrection) |
| `raster-analysis` | `GPURasterSeasonalBreak` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#seasonal-decomposition-breaks-and-monitoring-rs11) |
| `raster-analysis` | `GPURasterBFASTBreakpoints` | [Inputs, outputs and limits](./gpu-raster/raster-change-monitoring.md#gpurasterbfastbreakpoints) |
| `raster-analysis` | `GPURasterNDWI` | [Inputs, outputs and limits](./gpu-raster/spectral-indices.md#formula-and-band-contracts) |
| `raster-analysis` | `GPURasterNBR` | [Inputs, outputs and limits](./gpu-raster/spectral-indices.md#formula-and-band-contracts) |
| `raster-analysis` | `GPURasterEVI` | [Inputs, outputs and limits](./gpu-raster/spectral-indices.md#formula-and-band-contracts) |
| `raster-analysis` | `GPURasterSAVI` | [Inputs, outputs and limits](./gpu-raster/spectral-indices.md#formula-and-band-contracts) |
| `raster-analysis` | `GPURasterQualityMask` | [Inputs, outputs and limits](./gpu-raster/spectral-indices.md#gpurasterqualitymask) |
| `gpu-spatial-analysis` | `GPUInstrumentalVariablesCovariance` | [Inputs, outputs and limits](./gpu-spatial-analysis/coverage-statistics.md#iv-covariance-and-robust-spatial-2sls) |
| `gpu-spatial-analysis` | `GPURestrictedRegimeRegression` | [Inputs, outputs and limits](./gpu-spatial-analysis/coverage-statistics.md#regimes-panels-and-sur) |
| `gpu-spatial-analysis` | `GPUProbitRegression` | [Inputs, outputs and limits](./gpu-spatial-analysis/coverage-statistics.md#probit-and-local-collinearity) |
| `gpu-spatial-analysis` | `GPULocalCollinearity` | [Inputs, outputs and limits](./gpu-spatial-analysis/coverage-statistics.md#probit-and-local-collinearity) |
| `gpu-spatial-analysis` | `GPUFuzzyContiguity` | [Inputs, outputs and limits](./gpu-spatial-analysis/coverage-statistics.md#weights-and-spatial-evaluation) |
| `gpu-spatial-analysis` | `GPUIslandAttachment` | [Inputs, outputs and limits](./gpu-spatial-analysis/coverage-statistics.md#weights-and-spatial-evaluation) |
| `gpu-spatial-analysis` | `GPUSpatialCrossValidation` | [Inputs, outputs and limits](./gpu-spatial-analysis/coverage-statistics.md#weights-and-spatial-evaluation) |
| `gpu-spatial-analysis` | `GPUSpatialCrossValidatedOLS` | [Inputs, outputs and limits](./gpu-spatial-analysis/coverage-statistics.md#weights-and-spatial-evaluation) |
| `gpu-spatial-analysis` | `GPUSpatialSyntheticControl` | [Inputs, outputs and limits](./gpu-spatial-analysis/coverage-statistics.md#gpuspatialsyntheticcontrol) |
| `gpu-spatial-analysis` | `GPUSpatialInterferenceSensitivity` | [Inputs, outputs and limits](./gpu-spatial-analysis/coverage-statistics.md#gpuspatialinterferencesensitivity) |
| `gpu-spatial-analysis` | `GPUS2PolygonCovering` | [Inputs, outputs and limits](./gpu-spatial-analysis/global-coordinates.md#adaptive-polygon-covers) |
| `gpu-spatial-analysis` | `GPUSphericalPolygonContains` | [Inputs, outputs and limits](./gpu-spatial-analysis/global-coordinates.md#general-spherical-topology) |
| `gpu-spatial-analysis` | `GPUSphericalPolygonOverlay` | [Inputs, outputs and limits](./gpu-spatial-analysis/global-coordinates.md#general-spherical-topology) |
| `gpu-spatial-analysis` | `GPUSphericalArcOverlay` | [Inputs, outputs and limits](./gpu-spatial-analysis/global-coordinates.md#general-spherical-topology) |
| `gpu-spatial-analysis` | `GPUInhomogeneousPointPattern` | [Inputs, outputs and limits](./gpu-spatial-analysis/point-process.md#intensity-and-polygon-corrections) |
| `gpu-spatial-analysis` | `GPUPointPatternEnvelope` | [Inputs, outputs and limits](./gpu-spatial-analysis/point-process.md#simulation-curves-and-global-tests) |
| `gpu-spatial-analysis` | `GPUPoissonDiskSample` | [Inputs, outputs and limits](./gpu-spatial-analysis/point-process.md#gpupoissondisksample) |
| `gpu-spatial-analysis` | `GPUPoissonDiskSampleElimination` | [Inputs, outputs and limits](./gpu-spatial-analysis/point-process.md#gpupoissondisksampleelimination) |
| `gpu-spatial-analysis` | `GPUSpatialBalancedSample` | [Inputs, outputs and limits](./gpu-spatial-analysis/point-process.md#spatial-probability-sampling) |
| `gpu-spatial-analysis` | `GPUSpatialSampleLocalVariance` | [Inputs, outputs and limits](./gpu-spatial-analysis/point-process.md#gpuspatialsamplelocalvariance) |
| `gpu-spatial-analysis` | `GPUContinuousSurveyResponse` | [Inputs, outputs and limits](./gpu-spatial-analysis/point-process.md#gpucontinuoussurveyresponse) |
| `gpu-spatial-analysis` | `GPUOPTICS` | [Inputs, outputs and limits](./gpu-spatial-analysis/point-process.md#optics-ordering) |
| `gpu-terrain` | `GPUTerrainFlowFractions` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#branching-consumers) |
| `gpu-terrain` | `GPUTerrainPourPointSnap` | [Inputs, outputs and limits](./gpu-terrain/operators.md#gputerrainpourpointsnap) |
| `gpu-terrain` | `GPUTerrainDepressionHierarchy` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#depression-hierarchy-and-stage-curves) |
| `gpu-terrain` | `GPUTerrainCatchmentSummary` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#basin-summaries-and-profiles) |
| `gpu-terrain` | `GPUTerrainDEMCoregistration` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#dem-comparison) |
| `gpu-terrain` | `GPUTerrainDEMDifference` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#gputerraindemdifference) |
| `gpu-spatial-analysis` | `GPULocalGeary` | [Inputs, outputs and limits](./gpu-spatial-analysis/operators-statistics.md#gpulocalgeary) |
| `gpu-spatial-analysis` | `GPUSpatialPearson` | [Inputs, outputs and limits](./gpu-spatial-analysis/operators-statistics.md#gpuspatialpearson-and-gpugammastatistic) |
| `gpu-spatial-analysis` | `GPUGammaStatistic` | [Inputs, outputs and limits](./gpu-spatial-analysis/operators-statistics.md#gpuspatialpearson-and-gpugammastatistic) |
| `gpu-spatial-analysis` | `GPUNearestFeatureWeights` | [Inputs, outputs and limits](./gpu-spatial-analysis/operators-joins.md#gpunearestfeatureweights) |
| `raster-analysis` | `GPURasterFillHoles` | [Inputs, outputs and limits](./gpu-raster/expansion.md#operations-and-contracts) |
| `raster-analysis` | `GPUPolygonAttributeBurn` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpupolygonattributeburn) |
| `raster-analysis` | `GPURasterZonalDistribution` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpurasterzonaldistribution) |
| `raster-analysis` | `GPURasterWindowReduction` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpurasterwindowreduction) |
| `raster-analysis` | `RasterWindowExecution` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#rasterwindowexecution) |
| `raster-analysis` | `GPURasterFractionalZonalDistribution` | [Inputs, outputs and limits](./gpu-raster/fractional-zonal-distribution.md#gpurasterfractionalzonaldistribution) |
| `gpu-spatial-analysis` | `GPUSpatialWeightsAlgebra` | [Inputs, outputs and limits](./gpu-spatial-analysis/operators-weights.md#gpuspatialweightsalgebra) |

| `gpu-terrain` | `GPUTerrainBreach` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#breaching-and-explicit-burning) |
| `gpu-terrain` | `GPUTerrainBranchingFlow` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#branching-consumers) |
| `gpu-terrain` | `GPUTerrainTiledFlow` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#cross-tile-d8-and-branching-accumulation-and-reach-ids) |
| `gpu-terrain` | `TerrainPagedDepressionFill` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#terrainpageddepressionfill) |
| `gpu-terrain` | `TerrainPagedD8Accumulation` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#terrainpagedd8accumulation) |
| `gpu-terrain` | `TerrainPagedBranchingFlow` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#terrainpagedbranchingflow) |
| `gpu-terrain` | `GPUForcingSchedule` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#gpuforcingschedule) |
| `gpu-terrain` | `addTerrainStaticInundationRecipe` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#addterrainstaticinundationrecipe) |
| `gpu-terrain` | `GPUTerrainSurfaceRunoff` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#gputerrainsurfacerunoff) |
| `gpu-terrain` | `createGPUTerrainRunoffCMAESModel` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#creategputerrainrunoffcmaesmodel) |
| `gpu-terrain` | `GPUTerrainRunoffMultilevelMonteCarlo` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#gputerrainrunoffmultilevelmontecarlo) |
| `gpu-terrain` | `GPUTerrainRunoffEnsemble` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#gputerrainrunoffensemble) |
| `gpu-terrain` | `GPUTerrainShallowWaterRunoff` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#gputerrainshallowwaterrunoff) |
| `gpu-terrain` | `GPURasterTracerTransport` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#gpurastertracertransport) |
| `gpu-terrain` | `GPURasterInundationRecord` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#gpurasterinundationrecord) |
| `gpu-terrain` | `GPURasterInfiltration` | [Inputs, outputs and limits](./gpu-terrain/operators.md#gpurasterinfiltration) |
| `gpu-terrain` | `GPUTerrainHydraulicErosion` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#gputerrainhydraulicerosion) |
| `gpu-terrain` | `GPUTerrainSedimentTransport` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#gputerrainsedimenttransport) |
| `gpu-terrain` | `GPUTerrainStreamPowerErosion` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#gputerrainstreampowererosion) |
| `gpu-terrain` | `GPUTerrainRockfallEnsemble` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#gputerrainrockfallensemble) |
| `gpu-terrain` | `GPUTerrainSlopeStability` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#gputerrainslopestability) |
| `gpu-terrain` | `GPUVegetationStandModel` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#gpuvegetationstandmodel) |
| `gpu-terrain` | `GPUTerrainTraversabilityCost` | [Inputs, outputs and limits](./gpu-terrain/operators.md#gputerraintraversabilitycost) |
| `gpu-terrain` | `GPUTerrainAdaptiveMesh` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#gputerrainadaptivemesh) |
| `gpu-terrain` | `GPUTerrainCameraRangeImage` | [Inputs, outputs and limits](./gpu-terrain/operators.md#gputerraincamerarangeimage) |
| `gpu-terrain` | `GPUPhotoTerrainDrape` | [Inputs, outputs and limits](./gpu-terrain/operators.md#gpuphototerraindrape) |
| `gpu-terrain` | `GPUSkylineCameraPose` | [Inputs, outputs and limits](./gpu-terrain/operators.md#gpuskylinecamerapose) |
| `gpu-terrain` | `GPUTerrainNoisePropagation` | [Inputs, outputs and limits](./gpu-terrain/operators.md#gputerrainnoisepropagation) |
| `gpu-terrain` | `GPUTerrainRadioCoverage` | [Inputs, outputs and limits](./gpu-terrain/operators.md#gputerrainradiocoverage) |
| `gpu-terrain` | `GPUSkyVisibilityDilution` | [Inputs, outputs and limits](./gpu-terrain/operators.md#gpuskyvisibilitydilution) |
| `gpu-terrain` | `GPUIncrementalTerrainCastShadow` | [Inputs, outputs and limits](./gpu-terrain/operators.md#gpuincrementalterraincastshadow) |
| `gpu-terrain` | `GPUViewshedCoveragePlacement` | [Inputs, outputs and limits](./gpu-terrain/operators.md#gpuviewshedcoverageplacement) |
| `gpu-terrain` | `addViewshedCoverageMasksRecipe` | [Inputs, outputs and limits](./gpu-terrain/operators.md#addviewshedcoveragemasksrecipe) |
| `raster-analysis` | `GPUSplineTrajectoryFit` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpusplinetrajectoryfit) |
| `gpu-terrain` | `GPUVirtualDepthCamera` | [Inputs, outputs and limits](./gpu-terrain/operators.md#gpuvirtualdepthcamera) |
| `gpu-terrain` | `GPUMeanRadiantTemperature` | [Inputs, outputs and limits](./gpu-terrain/operators.md#gpumeanradianttemperature) |
| `gpu-terrain` | `addMeanRadiantTemperatureRecipe` | [Inputs, outputs and limits](./gpu-terrain/operators.md#addmeanradianttemperaturerecipe) |
| `gpu-terrain` | `addRoofStatisticsRecipe` | [Inputs, outputs and limits](./gpu-terrain/operators.md#addroofstatisticsrecipe) |
| `gpu-terrain` | `addUrbanSunJourneyRecipe` | [Contract](./gpu-terrain/operators.md#addurbansunjourneyrecipe) |
| `gpu-terrain` | `addUrbanSurfaceRecipe` | [Inputs, outputs and limits](./gpu-terrain/operators.md#addurbansurfacerecipe) |
| `raster-analysis` | `GPUCrowdSimulation` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpucrowdsimulation) |
| `raster-analysis` | `GPUMPPIController` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpumppicontroller) |
| `raster-analysis` | `GPURasterFireSpread` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpurasterfirespread) |
| `raster-analysis` | `GPURasterFireSpreadEnsemble` | [Parallel Worlds inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpurasterfirespreadensemble) |
| `raster-analysis` | `GPURasterFireFuel` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpurasterfirefuel) |
| `raster-analysis` | `GPUWeightedVoronoiField` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpuweightedvoronoifield) |
| `raster-analysis` | `GPURasterTerrainWind` | [Inputs, outputs and limits](./gpu-raster/terrain-wind.md#gpurasterterrainwind) |
| `raster-analysis` | `GPUViewFactorHits`, `GPURadiositySolve` | [Inputs, outputs and limits](./gpu-raster/view-factor-radiosity.md) |
| `raster-analysis` | `GPUReactionDiffusion` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpureactiondiffusion) |
| `raster-analysis` | `GPURasterCellularAutomaton` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpurastercellularautomaton) |
| `raster-analysis` | `GPUWaveFunctionCollapse` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpuwavefunctioncollapse) |
| `raster-analysis` | `GPUWaveFunctionCollapsePropagation` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpuwavefunctioncollapsepropagation) |
| `raster-analysis` | `GPUNeuralCellularAutomaton` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpuneuralcellularautomaton) |
| `raster-analysis` | `GPUPhysarumNetwork` | [Inputs, outputs and limits](./gpu-raster/physarum-network.md#gpuphysarumnetwork) |
| `raster-analysis` | `GPUContourBoxplot` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpucontourboxplot) |
| `gpu-network` | `GPUTensorFieldStreetTracing` | [Inputs, outputs and limits](./gpu-network/network-movement-coverage.md#gputensorfieldstreettracing) |
| `gpu-network` | `GPUStreetParcelExtraction` | [Inputs, outputs and limits](./gpu-network/network-movement-coverage.md#gpustreetparcelextraction) |
| `gpu-network` | `GPUSyntheticRoadScene` | [Inputs, outputs and limits](./gpu-network/network-movement-coverage.md#gpusyntheticroadscene) |
| `gpu-network` | `GPUTerrainEdgeCosts` | [Inputs, outputs and limits](./gpu-network/operators.md#gputerrainedgecosts) |
| `gpu-network` | `GPUStreetParcelSubdivision` | [Inputs, outputs and limits](./gpu-network/network-movement-coverage.md#gpustreetparcelsubdivision) |
| `raster-analysis` | `GPURasterMaskPolygons` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpurastermaskpolygons) |
| `raster-analysis` | `GPURasterToPoints` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpurastertopoints) |
| `gpu-spatial-analysis` | `GPURasterMaskPolygonSimplification` | [Inputs, outputs and limits](./gpu-spatial-analysis/operators-geometry.md#gpurastermaskpolygonsimplification) |
| `raster-analysis` | `GPUVolumeIsosurface` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpuvolumeisosurface) |
| `gpu-spatial-analysis` | `GPUMeshSimplification` | [Inputs, outputs and limits](./gpu-spatial-analysis/operators-geometry.md#gpumeshsimplification) |
| `raster-analysis` | `GPUVolumeGradient` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpuvolumegradient) |
| `raster-analysis` | `GPUEmptySpaceSkipField` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpuemptyspaceskipfield) |
| `raster-analysis` | `GPUNestedEmptySpaceSkipTraversal` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpunestedemptyspaceskiptraversal) |
| `raster-analysis` | `GPUVolumeVoxelization` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpuvolumevoxelization) |
| `raster-analysis` | `GPUVolumeOccupancyFusion` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpuvolumeoccupancyfusion) |
| `raster-analysis` | `GPUSemanticVoxelFusion` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpusemanticvoxelfusion) |
| `gpu-spatial-analysis` | `GPUMeshSignedDistanceField`, `GPUMeshSignedDistanceFieldOperation` | [Inputs, outputs and limits](./gpu-spatial-analysis/operators-geometry.md#gpumeshsigneddistancefield) |
| `gpu-spatial-analysis` | `SpatialPerceptionQuery` | [Contract](./gpu-spatial-analysis/spatial-perception-query.md#spatialperceptionquery) |
| `gpu-spatial-analysis` | `GPUQueryScope` | [Contract](./gpu-spatial-analysis/spatial-perception-query.md#gpuqueryscope) |
| `raster-analysis` | `GPULabelSurfaceNets` | [Inputs, outputs and limits](./gpu-raster/label-surface-nets.md#gpulabelsurfacenets) |
| `raster-analysis` | `GPUFlowPathlines` | [Inputs, outputs and limits](./gpu-raster/flow-map-and-particle-diagnostics.md#gpuflowpathlines) |
| `raster-analysis` | `GPUFlowRibbonFrames` | [Inputs, outputs and limits](./gpu-raster/flow-map-and-particle-diagnostics.md#gpuflowribbonframes) |
| `raster-analysis` | `GPUDifferentiableFieldSampling` | [Inputs, outputs and limits](./gpu-raster/flow-map-and-particle-diagnostics.md#gpudifferentiablefieldsampling) |
| `raster-analysis` | `GPUFlowParameterInverse` | [Inputs, outputs and limits](./gpu-raster/flow-map-and-particle-diagnostics.md#gpuflowparameterinverse) |
| `raster-analysis` | `GPULagrangianVortexBoundaries` | [Inputs, outputs and limits](./gpu-raster/flow-map-and-particle-diagnostics.md#gpulagrangianvortexboundaries) |
| `raster-analysis` | `GPUResidenceTime` | [Inputs, outputs and limits](./gpu-raster/flow-map-and-particle-diagnostics.md#gpuresidencetime) |
| `raster-analysis` | `GPUVariationalHyperbolicLCS` | [Inputs, outputs and limits](./gpu-raster/flow-map-and-particle-diagnostics.md#gpuvariationalhyperboliclcs) |
| `raster-analysis` | `GPUParticleFootprint` | [Inputs, outputs and limits](./gpu-raster/flow-map-and-particle-diagnostics.md#gpuparticlefootprint) |
| `raster-analysis` | `GPUVectorFieldTopology` | [Inputs, outputs and limits](./gpu-raster/flow-map-and-particle-diagnostics.md#gpuvectorfieldtopology) |
| `raster-analysis` | `GPUTensorFieldEigen` | [Inputs, outputs and limits](./gpu-raster/flow-map-and-particle-diagnostics.md#gputensorfieldeigen) |
| `raster-analysis` | `GPURasterRankFilter` | [Inputs, outputs and limits](./gpu-raster/expansion.md#operations-and-contracts) |
| `raster-analysis` | `GPURasterFillProvenance` | [Inputs, outputs and limits](./gpu-raster/fill-nodata.md#gpurasterfillprovenance) |
| `raster-analysis` | `GPURasterReconstruction` | [Inputs, outputs and limits](./gpu-raster/expansion.md#operations-and-contracts) |
| `raster-analysis` | `GPURasterSkeleton` | [Inputs, outputs and limits](./gpu-raster/expansion.md#operations-and-contracts) |
| `raster-analysis` | `addRoadExtractionRecipe` | [Inputs, outputs and limits](./gpu-raster/expansion-lenses.md#addroadextractionrecipe) |
| `raster-analysis` | `GPURoadTilePreparation` | [Inputs, outputs and limits](./gpu-raster/expansion.md#gpuroadtilepreparation) |
| `raster-analysis` | `addPreparedRoadExtractionRecipe` | [Inputs, outputs and limits](./gpu-raster/expansion-lenses.md#addpreparedroadextractionrecipe) |
| `raster-analysis` | `GPURoadEndpointStitching` | [Inputs, outputs and limits](./gpu-raster/expansion.md#gpuroadendpointstitching) |
| `gpu-network` | `addRoadExtractionCostMatrix` | [Inputs, outputs and limits](./gpu-raster/expansion-lenses.md#addroadextractioncostmatrix) |
| `raster-analysis` | `GPURasterSkeletonNetwork` | [Inputs, outputs and limits](./gpu-raster/expansion.md#gpurasterskeletonnetwork) |
| `raster-analysis` | `addPhysarumTrailNetworkRecipe` | [Inputs, outputs and limits](./gpu-raster/expansion-lenses.md#addphysarumtrailnetworkrecipe) |
| `raster-analysis` | `GPURasterWatershedSegmentation` | [Inputs, outputs and limits](./gpu-raster/expansion.md#watershed-methods) |
| `raster-analysis` | `addRasterObjectClassificationRecipe` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#addrasterobjectclassificationrecipe) |
| `raster-analysis` | `GPURasterSuperpixels` | [Inputs, outputs and limits](./gpu-raster/expansion.md#gpurastersuperpixels) |
| `raster-analysis` | `GPURPC00BForward` | [Inputs, outputs and limits](./gpu-raster/expansion.md#gpurpc00bforward) |
| `raster-analysis` | `GPUScalarFieldPersistence` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpuscalarfieldpersistence) |
| `raster-analysis` | `GPUSegmentationTopologyCleanup` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gpusegmentationtopologycleanup) |
| `raster-analysis` | `GPUTiledSegmentationTopologyCleanup` | [Inputs, outputs and limits](./gpu-raster/operations-analysis.md#gputiledsegmentationtopologycleanup) |
| `raster-analysis` | `GPUInstanceDeduplication` | [Inputs, outputs and limits](./gpu-raster/raster-patches.md#gpuinstancededuplication) |
| `raster-analysis` | `GPURasterConnectedComponents` | [Inputs, outputs and limits](./gpu-raster/raster-patches.md#gpurasterconnectedcomponents) |
| `raster-analysis` | `GPURasterOccupancyFrontiers` | [Inputs, outputs and limits](./gpu-raster/raster-patches.md#gpurasteroccupancyfrontiers) |
| `raster-analysis` | `GPUTileSeamReconciliation` | [Inputs, outputs and limits](./gpu-raster/raster-patches.md#gputileseamreconciliation) |
| `raster-analysis` | `GPURasterWatershedSeamEvidence` | [Inputs, outputs and limits](./gpu-raster/raster-patches.md#gpurasterwatershedseamevidence) |
| `raster-analysis` | `GPURasterRegionGraph` | [Inputs, outputs and limits](./gpu-raster/remote-sensing.md#region-adjacency-and-merging-rs08) |
| `raster-analysis` | `addInstanceSegmentationRecipe` | [Inputs, outputs and limits](./gpu-raster/segment-anything.md#addinstancesegmentationrecipe) |
| `raster-analysis` | `GPUTinyCLIPEncoder` | [Inputs, outputs and limits](./gpu-raster/segment-anything.md#gputinyclipencoder) |
| `raster-analysis` | `TinyCLIPTokenizer` | [Token IDs, padding and text limits](./gpu-raster/segment-anything.md#gputinyclipencoder) |
| `raster-analysis` | `GPUTinyCLIPDetectionSelection` | [Inputs, outputs and limits](./gpu-raster/segment-anything.md#gputinyclipdetectionselection) |
| `raster-analysis` | `addTinyCLIPPromptExtractionRecipe` | [Inputs, outputs and limits](./gpu-raster/segment-anything.md#addtinyclippromptextractionrecipe) |
| `raster-analysis` | `GPUTextPointing` | [Inputs, outputs and limits](./gpu-raster/text-pointing.md#gputextpointing) |
| `raster-analysis` | `GPUSmolVLM` | [Inputs, outputs and limits](./gpu-raster/smolvlm.md#gpusmolvlm) |
| `raster-analysis` | `GPUSmolVLMDecodeStep` | [Inputs, outputs and limits](./gpu-raster/smolvlm.md#gpusmolvlmdecodestep) |
| `raster-analysis` | `GPUFlorence2` | [Inputs, outputs and limits](./gpu-raster/florence2.md#gpuflorence2) |
| `raster-analysis` | `GPUVideoFrameTensor` | [Inputs, outputs and limits](./gpu-raster/video-frame-tensor.md#gpuvideoframetensor) |
| `raster-analysis` | `GPUSmolVLMFrameTiles` | [Inputs, outputs and limits](./gpu-raster/video-frame-tensor.md#gpusmolvlmframetiles) |
| `raster-analysis` | `VideoFrameReplaySource` | [Inputs, outputs and limits](./gpu-raster/video-frame-tensor.md#videoframereplaysource) |
| `raster-analysis` | `GPUCameraRigFrames` | [Inputs, outputs and limits](./gpu-raster/camera-rig-frames.md#gpucamerarigframes) |
| `raster-analysis` | `CameraRigFrameSynchronizer` | [Inputs, outputs and limits](./gpu-raster/camera-rig-frames.md#camerarigframesynchronizer) |
| `raster-analysis` | `GPURigExtrinsicCalibration` | [Inputs, outputs and limits](./gpu-raster/rig-extrinsic-calibration.md#gpurigextrinsiccalibration) |
| `raster-analysis` | `GPUPointAttributeSample` | [Inputs, outputs and limits](./gpu-raster/point-attribute-sample.md#gpupointattributesample) |
| `raster-analysis` | `GPUCrossViewPointQuery` | [Inputs, outputs and limits](./gpu-raster/cross-view-point-query.md#gpucrossviewpointquery) |
| `raster-analysis` | `GPUEpipolarFeatureSearch` | [Inputs, outputs and limits](./gpu-raster/epipolar-feature-search.md#gpuepipolarfeaturesearch) |
| `raster-analysis` | `GPUDepthUnprojection` | [Inputs, outputs and limits](./gpu-raster/depth-unprojection.md#gpudepthunprojection) |
| `raster-analysis` | `GPUDepthTSDFFusion` | [Inputs, outputs and limits](./gpu-raster/depth-tsdf-fusion.md#gpudepthtsdffusion) |
| `raster-analysis` | `GPUTSDFESDF` | [Inputs, outputs and limits](./gpu-raster/depth-tsdf-fusion.md#gputsdfesdf) |
| `raster-analysis` | `GPUBirdsEyeViewFusion` | [Inputs, outputs and limits](./gpu-raster/birds-eye-view-fusion.md#gpubirdseyeviewfusion) |
| `raster-analysis` | `GPUPlaceRecognition` | [Inputs, outputs and limits](./gpu-raster/place-recognition.md#gpuplacerecognition) |
| `raster-analysis` | `GPULoopPoseCorrespondences` | [Inputs, outputs and limits](./gpu-raster/place-recognition.md#gpuloopposecorrespondences) |
| `raster-analysis` | `GPULoopPoseEdge` | [Inputs, outputs and limits](./gpu-raster/place-recognition.md#gpuloopposeedge) |
| `raster-analysis` | `GPUPoseGraphOptimization` | [Inputs, outputs and limits](./gpu-raster/pose-graph-optimization.md#gpuposegraphoptimization) |
| `raster-analysis` | `GPUDepthReprojection` | [Inputs, outputs and limits](./gpu-raster/depth-reprojection.md#gpudepthreprojection) |
| `raster-analysis` | `GPUObjectPropagation` | [Inputs, outputs and limits](./gpu-raster/object-propagation.md#gpuobjectpropagation) |
| `raster-analysis` | `GPUDepthScaleConsistency` | [Inputs, outputs and limits](./gpu-raster/depth-scale-consistency.md#gpudepthscaleconsistency) |
| `raster-analysis` | `GPUPerceptionMetrics` | [Inputs, outputs and limits](./gpu-raster/perception-metrics.md#gpuperceptionmetrics) |
| `raster-analysis` | `GPUPerceptionLabelMaskStack` | [Inputs, outputs and limits](./gpu-raster/perception-metrics.md#gpuperceptionlabelmaskstack) |
| `raster-analysis` | `GPUPerceptionMaskLabelStack` | [Inputs, outputs and limits](./gpu-raster/perception-metrics.md#gpuperceptionmasklabelstack) |
| `pointcloud-analysis` | `GPUPointCloudRasterize` | [Inputs, outputs and limits](./pointcloud-analysis.md#gpupointcloudrasterize) |
| `pointcloud-analysis` | `COPCPointCloudPages` | [Inputs, outputs and limits](./pointcloud-analysis.md#copcpointcloudpages) |
| `pointcloud-analysis` | `GPUCOPCPageOctree` | [Inputs, outputs and limits](./pointcloud-analysis.md#gpucopcpageoctree) |
| `pointcloud-analysis` | `GPUPointCloudPlotMetrics` | [Inputs, outputs and limits](./pointcloud-analysis.md#gpupointcloudplotmetrics) |
| `gpu-spatial-analysis` | `GPUPointCloudSection` | [Inputs, outputs and limits](./gpu-spatial-analysis/operators-geometry.md#gpupointcloudsection) |
| `pointcloud-analysis` | `GPUPointCloudVoxelCentroids` | [Inputs, outputs and limits](./pointcloud-analysis.md#gpupointcloudvoxelcentroids) |
| `pointcloud-analysis` | `GPUPointCloudGroundHeight` | [Inputs, outputs and limits](./pointcloud-analysis.md#gpupointcloudgroundheight) |
| `pointcloud-analysis` | `GPUPointCloudCoordinateViews` | [Inputs, outputs and limits](./pointcloud-analysis.md#gpupointcloudcoordinateviews) |
| `pointcloud-analysis` | `GPUPointCloudClothGround` | [Inputs, outputs and limits](./pointcloud-analysis.md#gpupointcloudclothground) |
| `pointcloud-analysis` | `GPUPointCloudRuleClassification` | [Inputs, outputs and limits](./pointcloud-analysis.md#gpupointcloudruleclassification) |
| `pointcloud-analysis` | `addPointCloudRuleClassificationRecipe` | [Inputs, outputs and limits](./pointcloud-analysis.md#addpointcloudruleclassificationrecipe) |
| `pointcloud-analysis` | `GPUPointCloudNormalOrientation` | [Inputs, outputs and limits](./pointcloud-analysis.md#gpupointcloudnormalorientation) |
| `pointcloud-analysis` | `LASPointCloud` | [Inputs, outputs and limits](./pointcloud-analysis.md#laspointcloud) |
| `pointcloud-analysis` | `GPUPointCloudPlaneSegmentation` | [Inputs, outputs and limits](./pointcloud-analysis.md#gpupointcloudplanesegmentation) |
| `pointcloud-analysis` | `GPUObjectBoxes3D` | [Inputs, outputs and limits](./pointcloud-analysis/object-boxes-3d.md#gpuobjectboxes3d) |
| `pointcloud-analysis` | `GPUObjectRelations` | [Inputs, outputs and limits](./pointcloud-analysis/object-relations.md#gpuobjectrelations) |
| `pointcloud-analysis` | `GPUObjectTracks3D` | [Inputs, outputs and limits](./pointcloud-analysis/object-tracks-3d.md#gpuobjecttracks3d) |
| `pointcloud-analysis` | `GPUPointTrackPixelCentres` | [Inputs, outputs and limits](./pointcloud-analysis/object-tracks-3d.md#gpupointtrackpixelcentres) |
| `pointcloud-analysis` | `GPUMultiCameraAssociation` | [Inputs, outputs and limits](./pointcloud-analysis/multi-camera-association.md#gpumulticameraassociation) |
| `pointcloud-analysis` | `GPUObjectBoxTransform` | [Inputs, outputs and limits](./pointcloud-analysis/object-box-transform.md#gpuobjectboxtransform) |
| `pointcloud-analysis` | `GPUPerceptionBoxRecordAdapter` | [Inputs, outputs and limits](./pointcloud-analysis/perception-metrics-adapters.md#gpuperceptionboxrecordadapter) |
| `gpu-terrain` | `addPointCloudTreeCrownsRecipe` | [Inputs, outputs and limits](./gpu-terrain/terrain-processing.md#addpointcloudtreecrownsrecipe) |
| `splat-analysis` | `GPUVolumeSplatFit` | [Inputs, outputs and limits](./splat-analysis.md#gpuvolumesplatfit) |
| `splat-analysis` | `GPUVolumeSplatFitSequence` | [Inputs, outputs and limits](./splat-analysis.md#gpuvolumesplatfitsequence) |
| `splat-analysis` | `GPUSplatTrainingStep` | [Inputs, outputs and limits](./splat-analysis.md#gpusplattrainingstep) |
| `splat-analysis` | `GPUSplatTrainingProjection` | [Inputs, outputs and limits](./splat-analysis.md#gpusplattrainingprojection) |
| `splat-analysis` | `GPUSplatTrainingProjectionAdjoint` | [Inputs, outputs and limits](./splat-analysis.md#gpusplattrainingprojectionadjoint) |
| `splat-analysis` | `GPUSplatWalkableSurface` | [Inputs, outputs and limits](./splat-analysis.md#gpusplatwalkablesurface) |
| `splat-analysis` | `GPUSplatClearanceCorridor` | [Inputs, outputs and limits](./splat-analysis.md#gpusplatclearancecorridor) |
| `splat-analysis` | `GPUSplatFeatureLifting` | [Inputs, outputs and limits](./splat-analysis.md#gpusplatfeaturelifting) |
| `splat-analysis` | `GPUSplatCodebookEncode` | [Inputs, outputs and limits](./splat-analysis.md#gpusplatcodebookencode) |
| `splat-analysis` | `GPUSplatCodebookQuery` | [Inputs, outputs and limits](./splat-analysis.md#gpusplatcodebookquery) |
| `splat-analysis` | `GPUSplatSemanticComponents` | [Inputs, outputs and limits](./splat-analysis.md#gpusplatsemanticcomponents) |
| `splat-analysis` | `GPUSplatRelight` | [Inputs, outputs and limits](./splat-analysis.md#gpusplatrelight) |
| `splat-analysis` | `GPUSplatMeasurement` | [Inputs, outputs and limits](./splat-analysis.md#gpusplatmeasurement) |
| `splat-analysis` | `GPUMeshWeld` | [Inputs, outputs and limits](./splat-analysis.md#gpumeshweld) |
| `splat-analysis` | `GPUMeshExpansion` | [Inputs, outputs and limits](./splat-analysis.md#gpumeshexpansion) |
| `splat-analysis` | `GPUSplatToTriplet` | [Inputs, outputs and limits](./splat-analysis.md#gpusplattotriplet) |
| `splat-analysis` | `GPUSplatFromTriplet` | [Inputs, outputs and limits](./splat-analysis.md#gpusplatfromtriplet) |
| `splat-analysis` | `GPUSplatBlockedTransportMorph` | [Inputs, outputs and limits](./splat-analysis.md#gpusplatblockedtransportmorph) |
| `splat-analysis` | `GPUSplatDepthCamera` | [Inputs, outputs and limits](./splat-analysis.md#gpusplatdepthcamera) |
| `splat-analysis` | `GPUSplatDepthCameraOperation` | [Named camera measurements and ray count](./splat-analysis.md#gpusplatdepthcamera) |
| `splat-analysis` | `GPUSplatCrossSectionOperation` | [Named inputs, outputs and limits](./splat-analysis.md#gpusplatcrosssectionoperation) |

### Analysis core producers

| Entry | Exports | Reference |
| --- | --- | --- |
| `analysis-core` | `GPUCertifiedDecision` | [Contract](./analysis-core/certified-decision.md#gpucertifieddecision) |
| `analysis-core` | `GPUActiveSet` | [Contract](./analysis-core/active-sets.md#gpuactiveset) |
| `analysis-core` | `GPUActiveSetPropagation` | [Contract](./analysis-core/active-sets.md#gpuactivesetpropagation) |
| `analysis-core` | `GPUCounterRandomStream` | [Contract](./analysis-core/fitting-kernels.md#gpucounterrandomstream) |
| `analysis-core` | `GPUDirtyRegionInvalidation` | [Contract](./analysis-core/dirty-region-invalidation.md#gpudirtyregioninvalidation) |
| `analysis-core` | `GPUMultilevelMonteCarlo` | [Coupling, sample allocation and limits](./analysis-core/fitting-kernels.md#gpumultilevelmontecarlo) |
| `analysis-core` | `GPUEnsembleKalmanFilter` | [Contract](./analysis-core/ensemble-kalman-filter.md#gpuensemblekalmanfilter) |
| `analysis-core` | `GPUParticleFilterLocalization` | [Contract](./analysis-core/ensemble-kalman-filter.md#gpuparticlefilterlocalization) |
| `analysis-core` | `GPUAdaptiveTimeStep` | [Contract](./analysis-core/fitting-kernels.md#gpuadaptivetimestep) |
| `analysis-core` | `GPUScenarioEnsemble` | [Adapter, buffer layout and fold limits](./analysis-core/fitting-kernels.md#gpuscenarioensemble) |
| `analysis-core` | `GPUDenseNetwork` | [Contract](./analysis-core/fitting-kernels.md#gpudensenetwork) |
| `analysis-core` | `GPUNeuralKernelSet` | [Contract](./analysis-core/neural-kernels.md#gpuneuralkernelset) |
| `analysis-core` | `GPUNeuralActivation` | [Contract](./analysis-core/neural-kernels.md#gpuneuralactivation) |
| `analysis-core` | `GPUNeuralConvolution` | [Contract](./analysis-core/neural-kernels.md#gpuneuralconvolution) |
| `analysis-core` | `GPUNeuralDeformableConvolution` | [Contract](./analysis-core/neural-kernels.md#gpuneuraldeformableconvolution) |
| `analysis-core` | `GPUNeuralDepthwiseConvolution` | [Contract](./analysis-core/neural-kernels.md#gpuneuraldepthwiseconvolution) |
| `analysis-core` | `GPUNeuralFlashAttention` | [Contract](./analysis-core/neural-kernels.md#gpuneuralflashattention) |
| `analysis-core` | `GPUNeuralMatMul` | [Contract](./analysis-core/neural-kernels.md#gpuneuralmatmul) |
| `analysis-core` | `GPUNeuralResidualLayerNorm` | [Contract](./analysis-core/neural-kernels.md#gpuneuralresiduallayernorm) |
| `analysis-core` | `GPUNeuralRotaryEmbedding` | [Contract](./analysis-core/neural-kernels.md#gpuneuralrotaryembedding) |
| `analysis-core` | `GPUFittingCoordinateEncoder` | [Contract](./analysis-core/fitting-kernels.md#gpufittingcoordinateencoder) |
| `analysis-core` | `GPUFittingGradientSums` | [Contract](./analysis-core/fitting-kernels.md#gpufittinggradientsums) |
| `analysis-core` | `GPUFittingMinibatchOrder` | [Contract](./analysis-core/fitting-kernels.md#gpufittingminibatchorder) |
| `analysis-core` | `GPUAdamStep` | [Contract](./analysis-core/fitting-kernels.md#gpuadamstep) |
| `analysis-core` | `GPUEnsembleCMAES` | [Contract](./analysis-core/fitting-kernels.md#gpuensemblecmaes) |
| `analysis-core` | `GPUEnsembleCMAESBatch` | [Contract](./analysis-core/fitting-kernels.md#gpuensemblecmaesbatch) |
| `analysis-core` | `GPUPoseLeastSquares` | [Contract](./analysis-core/fitting-kernels.md#gpuposeleastsquares) |
| `analysis-core` | `GPUNeuralKeyValueCache` | [Contract](./analysis-core/neural-decode.md#gpuneuralkeyvaluecache) |
| `analysis-core` | `GPUNeuralDecodeAttention` | [Contract](./analysis-core/neural-decode.md#gpuneuraldecodeattention) |
| `analysis-core` | `GPUNeuralMatVec` | [Contract](./analysis-core/neural-decode.md#gpuneuralmatvec) |
| `analysis-core` | `GPUNeuralRMSNorm` | [Contract](./analysis-core/neural-decode.md#gpuneuralrmsnorm) |
| `analysis-core` | `GPUNeuralSwiGLU` | [Contract](./analysis-core/neural-decode.md#gpuneuralswiglu) |
| `analysis-core` | `GPUNeuralTokenSampling` | [Contract](./analysis-core/neural-decode.md#gpuneuraltokensampling) |
| `analysis-core` | `BytePairTokenizer` | [Contract](./analysis-core/byte-pair-tokenizer.md#bytepairtokenizer) |
| `analysis-core` | `PerceptionScheduler` | [Contract](./analysis-core/perception-scheduler.md#perceptionscheduler) |
| `analysis-core` | `PerceptionGraphRunner` | [Contract](./analysis-core/perception-scheduler.md#perceptiongraphrunner) |
| `analysis-core` | `GPUPoseRecordConvert` | [Contract](./analysis-core/camera-geometry.md#gpuposerecordconvert) |

### Inverse-problem testing helpers

| Entry | Exports | Reference |
| --- | --- | --- |
| `testing/inverse-problem` | `TwinExperiment` | [Contract](./analysis-core/fitting-kernels.md#twinexperiment) |
| `testing/inverse-problem` | `FiniteDifferenceGradientCheck` | [Contract](./analysis-core/fitting-kernels.md#finitedifferencegradientcheck) |
| `testing/inverse-problem` | `AdjointDotProductCheck` | [Contract](./analysis-core/fitting-kernels.md#adjointdotproductcheck) |

### Producers documented with a family

The linked section describes the named producer's ports, algorithm or supported modes; a generated
Parameters heading alone is not a reference target. Recording taps use the recording contracts.

| Entry | Exports | Reference |
| --- | --- | --- |
| `computation-record` | `GPUSnapshotArena` | [Contract](./computation-record.md#snapshots) |
| `computation-record` | `GPUSnapshotTap` | [Contract](./computation-record.md#snapshots) |
| `computation-record` | `GPUComputationRecorder` | [Contract](./computation-record.md#recording-a-command-graph) |
| `dataframe-analysis` | `GPUProgressiveAggregation` | [Batch state, sampling assumptions and error bounds](./gpu-dataframe-analysis.md#gpuprogressiveaggregation) |
| `dataframe-analysis` | `GPUMinimumCountSuppression` | [Distinct-person eligibility, publication states and recording](./gpu-dataframe-analysis.md#gpuminimumcountsuppression) |
| `dataframe-analysis` | `GPUEnsembleFold` | [Persistent ensemble state and phase contracts](./gpu-dataframe-analysis.md#gpuensemblefold) |
| `dataframe-analysis` | `GPUEnsembleReliability` | [Ensemble calibration diagnostics and limits](./gpu-dataframe-analysis.md#gpuensemblereliability) |
| `gpu-spatial-analysis` | `GPULocalRegressionPrediction` | [GWR, MGWR and GTWR prediction](./gpu-spatial-analysis/operators-regression.md#gpulocalregressionprediction) |
| `gpu-spatial-analysis` | `GPUSpatialLaggedRegression` | [Lagged designs, estimators and limits](./gpu-spatial-analysis/operators-regression.md#gpuspatiallaggedregression) |
| `gpu-spatial-analysis` | `GPUGlobalPoissonGLM` | [Poisson exposure offsets, fit status and limits](./gpu-spatial-analysis/operators-regression.md#gpuglobalpoissonglm) |
| `dataframe-analysis` | `GPUSpatialInteractionGLM` | [Count regression, Fisher standard errors and limits](./gpu-dataframe-analysis.md#gpuspatialinteractionglm) |
| `dataframe-analysis` | `GPUPermutationImportance` | [Predictor adapters, loss metrics and limits](./gpu-dataframe-analysis.md#gpupermutationimportance) |
| `dataframe-analysis` | `GPUForestTraining` | [Binned inputs, exact Gini splits and model layout](./gpu-dataframe-analysis.md#gpuforesttraining) |
| `dataframe-analysis` | `GPUClassificationAgreement` | [Paired labels, confusion matrix, validity and limits](./gpu-dataframe-analysis.md#gpuclassificationagreement) |
| `dataframe-analysis` | `GPUParetoRanking` | [Pareto fronts, weight sensitivity and limits](./gpu-dataframe-analysis.md#gpuparetoranking) |
| `dataframe-analysis` | `GPUAreaAdjustedAccuracy` | [Stratified sampling, area estimates and uncertainty](./gpu-dataframe-analysis.md#gpuareaadjustedaccuracy) |
| `dataframe-analysis` | `GPUColumnCorrelation` | [Pairwise Pearson, counts and validity](./gpu-dataframe-analysis.md#gpucolumncorrelation) |
| `dataframe-analysis` | `GPUColumnPCA` | [Complete-case covariance, scores and fit status](./gpu-dataframe-analysis.md#gpucolumnpca) |
| `gpu-spatial-analysis` | `GPUSegregationChange` | [Shapley decomposition and row permutation nulls](./gpu-spatial-analysis/landscape-ecology.md#gpusegregationchange) |
| `gpu-spatial-analysis` | `CPUPairwiseResistanceOperation` | [Focal-pair resistance and validity](./gpu-spatial-analysis/landscape-ecology.md#cpupairwiseresistanceoperation) |
| `gpu-spatial-analysis` | `CPUResistanceConnectivityOperation` | [Grounded CPU solve and packed status](./gpu-spatial-analysis/landscape-ecology.md#cpuresistanceconnectivityoperation) |
| `gpu-spatial-analysis` | `GPUSegregationCounterfactualTables` | [Two-group replacement tables and reference limits](./gpu-spatial-analysis/landscape-ecology.md#gpusegregationcounterfactualtables) |
| `dataframe-analysis` | `GPUStreamingWindowAggregation` | [Persistent state, window updates and limits](./gpu-dataframe-analysis.md#gpustreamingwindowaggregation) |
| `raster-analysis` | `addStationStackRecipe` | [Fixed-period station stacks and rolling means](./gpu-raster/raster-time-series.md#addstationstackrecipe) |
| `dataframe-analysis` | `GPUStationStackLagDifference` | [Period lag, difference and validity](./gpu-dataframe-analysis.md#gpustationstacklagdifference) |
| `dataframe-analysis` | `GPUStationStackToRows` | [Projection to source-row order](./gpu-dataframe-analysis.md#gpustationstacktorows) |
| `dataframe-analysis` | `GPUAsOfJoin` | [Backward lookup, timestamp ordering and tolerance](./gpu-dataframe-analysis.md#gpuasofjoin) |
| `dataframe-analysis` | `GPUIntervalOverlapJoin` | [Half-open intervals, pair order and capacity](./gpu-dataframe-analysis.md#gpuintervaloverlapjoin) |
| `dataframe-analysis` | `GPUPartitionWindows` | [Partition ordering, rank, row offsets and running totals](./gpu-dataframe-analysis.md#gpupartitionwindows) |
| `dataframe-analysis` | `GPUEmbeddingMixture` | [Diagonal mixture inputs, posteriors and limits](./gpu-dataframe-analysis.md#gpuembeddingmixture) |
| `dataframe-analysis` | `GPUSensitivityIndices` | [Sobol and Morris designs, estimators and limits](./gpu-dataframe-analysis.md#gpusensitivityindices) |
| `gpu-spatial-analysis` | `GPUSpatialPanelErrorRandomEffectsMaximumLikelihood` | [Panel layout, likelihood search and clustered covariance](./gpu-spatial-analysis/operators-regression.md#gpuspatialpanelerrorrandomeffectsmaximumlikelihood) |
| `gpu-spatial-analysis` | `GPUDynamicSpatialPanelRegression` | [First-difference 2SLS, instrument layout and fit diagnostics](./gpu-spatial-analysis/operators-regression.md#gpudynamicspatialpanelregression) |
| `dataframe-analysis` | `GPUSpaceTimeKFunction` | [Dataframe pair-statistics contract](./gpu-spatial-analysis/space-time-density-and-k-function.md#space-time-k-pair-correlation-local-statistics-gpuspacetimekfunction) |
| `dataframe-analysis` | `GPUSpaceTimeDiggleTest` | [Dataframe interaction-test contract](./gpu-spatial-analysis/space-time-density-and-k-function.md#diggle-test-of-space-time-interaction-gpuspacetimediggletest) |
| `geospatial-analysis` | `CPUA5PointToCellOperation` | [Contract](./geospatial.md#a5-point-lookup) |
| `geospatial-analysis` | `GPUA5PointToCell` | [Contract](./geospatial.md#gpua5pointtocell) |
| `geospatial-analysis` | `GPUA5CellAggregation` | [Contract](./geospatial.md#gpua5cellaggregation) |
| `geospatial-analysis` | `GPUS2CoveringMinimization` | [Inputs, outputs and limits](./geospatial.md#gpus2coveringminimization) |
| `gpu-spatial-analysis` | `GPUTransitionDiagnostics` | [Contract](./gpu-spatial-analysis/operators-dynamics.md#gputransitionmatrix) |
| `gpu-spatial-analysis` | `GPURandomPointsOnLine` | [Contract](./gpu-spatial-analysis/operators-density.md#gpudotdensity-and-gpurandompointsinpolygon) |
| `gpu-spatial-analysis` | `GPURoseStatistic` | [Contract](./gpu-spatial-analysis/operators-statistics.md#additional-spatial-statistics-and-bounded-optimization) |
| `gpu-spatial-analysis` | `GPULocationAllocation` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpulocationallocation) |
| `gpu-spatial-analysis` | `GPUSparseFacilityLocation` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpusparsefacilitylocation) |
| `gpu-spatial-analysis` | `GPURegionMask` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuregionstatistics) |
| `gpu-spatial-analysis` | `GPUPickRegionMask` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuregionstatistics) |
| `gpu-spatial-analysis` | `GPULocalRBF` | [Contract](./gpu-spatial-analysis/interpolation-expansion.md#gpulocalrbf-local-radial-basis-interpolation) |
| `gpu-spatial-analysis` | `GPUGlobalRBF` | [Contract](./gpu-spatial-analysis/interpolation-expansion.md#gpuglobalrbf-global-radial-basis-interpolation) |
| `gpu-spatial-analysis` | `GPUGlobalKriging` | [Contract](./gpu-spatial-analysis/interpolation-expansion.md#gpuglobalkriging-indexed-global-covariance-kriging) |
| `gpu-spatial-analysis` | `GPUNaturalNeighbor` | [Contract](./gpu-spatial-analysis/interpolation-expansion.md#gpunaturalneighbor-natural-neighbors) |
| `gpu-spatial-analysis` | `GPUTINGrid` | [Contract](./gpu-spatial-analysis/interpolation-expansion.md#gputingrid) |
| `gpu-spatial-analysis` | `GPUConditionalGaussianSimulation` | [Contract](./gpu-spatial-analysis/interpolation-expansion.md#gpuconditionalgaussiansimulation-conditional-gaussian-simulation) |
| `gpu-spatial-analysis` | `GPUKrigingVarianceReduction` | [Contract](./gpu-spatial-analysis/operators-density.md#gpukrigingvariancereduction) |
| `gpu-spatial-analysis` | `GPUKrigingMutualInformation` | [Contract](./gpu-spatial-analysis/operators-density.md#gpukrigingmutualinformation) |
| `gpu-spatial-analysis` | `GPUProgressiveDensity` | [Batch state and census bounds](./gpu-spatial-analysis/operators-density.md#gpuprogressivedensity) |
| `gpu-spatial-analysis` | `addGPUPredictionReconciliationPolygonInput` | [Polygonizer input adapter](./gpu-spatial-analysis/operators-geometry.md#gpupredictionreconciliation) |
| `gpu-spatial-analysis` | `GPUAZPRegions` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuazpregions) |
| `gpu-spatial-analysis` | `GPUWardRegions` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuwardregions) |
| `gpu-spatial-analysis` | `GPUMaxPRegions` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpumaxpregions) |
| `gpu-spatial-analysis` | `GPUSpatialPanelLagMaximumLikelihood` | [Contract](./gpu-spatial-analysis/coverage-statistics.md#random-and-unit-effects-spatial-lag-maximum-likelihood) |
| `gpu-spatial-analysis` | `GPUTrackSimilaritySearch` | [Contract](./gpu-spatial-analysis/track-similarity-measures.md#lower-bounds-and-pruned-search) |
| `gpu-spatial-analysis` | `GPUTrajectoryKalman` | [Contract](./gpu-network/network-movement-coverage.md#bounded-network-optimization-and-trajectory-analysis) |
| `gpu-spatial-analysis` | `GPUTrajectoryRestriction` | [Contract](./gpu-network/network-movement-coverage.md#bounded-network-optimization-and-trajectory-analysis) |
| `gpu-spatial-analysis` | `GPUNestedInterpolationValidation` | [Contract](./gpu-spatial-analysis/spatial-validation-advanced.md#nested-variogram-and-bandwidth-selection) |
| `gpu-spatial-analysis` | `GPUAreaOfApplicability` | [Contract](./gpu-spatial-analysis/spatial-validation-advanced.md#area-of-applicability) |
| `gpu-network` | `GPUNetworkFlow` | [Contract](./gpu-network/network-movement-coverage.md#bounded-network-optimization-and-trajectory-analysis) |
| `gpu-network` | `GPUNetworkCirculation` | [Contract](./gpu-network/network-movement-coverage.md#gpunetworkcirculation) |
| `gpu-network` | `GPUTrafficAssignment` | [Contract](./gpu-network/network-movement-coverage.md#gputrafficassignment) |
| `gpu-network` | `GPUNetworkTimeRouting` | [Contract](./gpu-network/network-movement-coverage.md#bounded-network-optimization-and-trajectory-analysis) |
| `gpu-network` | `GPULinkClosureCriticality` | [Baseline, closure metrics and limits](./gpu-network/operators.md#gpulinkclosurecriticality) |
| `gpu-network` | `GPUNetworkStopTour` | [Contract](./gpu-network/operators.md#gpunetworkstoptour) |
| `gpu-network` | `addNetworkStopTourLegPathRecipe` | [Contract](./gpu-network/operators.md#addnetworkstoptourlegpathrecipe) |
| `gpu-network` | `GPUNetworkPointRouting` | [Contract](./gpu-network/network-movement-coverage.md#bounded-network-optimization-and-trajectory-analysis) |
| `gpu-network` | `GPUNetworkDeltaSteppingRouting` | [Inputs, outputs and limits](./gpu-network/network-movement-coverage.md#gpunetworkdeltasteppingrouting) |
| `gpu-network` | `GPUVehicleRelocation` | [Inputs, outputs and limits](./gpu-network/network-movement-coverage.md#gpuvehiclerelocation) |
| `gpu-network` | `GPUNetworkFacilityOptimization` | [Contract](./gpu-network/network-movement-coverage.md#bounded-network-optimization-and-trajectory-analysis) |
| `gpu-network` | `GPUCapacitatedPMedian` | [Contract](./gpu-network/network-movement-coverage.md#gpucapacitatedpmedian) |
| `gpu-network` | `GPUNetworkRationalAccess` | [Contract](./gpu-network/network-movement-coverage.md#bounded-network-optimization-and-trajectory-analysis) |
| `gpu-network` | `GPUAlternativeRoutes` | [Contract](./gpu-network/alternative-routes.md#alternative-routes) |
| `gpu-network` | `GPUMapMatchedEdgeVolumes` | [Contract](./gpu-network/map-matched-edge-volumes.md#edge-volumes-of-map-matched-tracks) |
| `gpu-network` | `GPUNetworkStructure` | [Contract](./gpu-network/expansion.md#directed-components-and-undirected-resilience) |
| `gpu-network` | `GPUNetworkAudit` | [Contract](./gpu-network/operators.md#gpunetworkaudit) |
| `gpu-network` | `GPUNetworkStronglyConnectedComponents` | [Contract](./gpu-network/expansion.md#large-graph-strongly-connected-components) |
| `gpu-network` | `GPUNetworkNearestPOIs` | [Contract](./gpu-network/operators.md#gpunetworknearestpois) |
| `gpu-network` | `GPUStreetStatistics` | [Contract](./gpu-network/operators.md#gpustreetstatistics) |
| `gpu-network` | `GPUStreetSimplification` | [Contract](./gpu-network/operators.md#gpustreetsimplification) |
| `gpu-network` | `GPUStreetTurnAngles` | [Contract](./gpu-network/operators.md#gpustreetturnangles) |
| `gpu-network` | `GPUNetworkTraversalAdapter` | [Contract](./gpu-network/operators.md#gpunetworktraversaladapter) |
| `gpu-network` | `GPURiverReaches` | [Contract](./gpu-network/operators.md#gpuriverreaches) |
| `gpu-network` | `GPUGraphSignalFilter` | [Contract](./gpu-network/operators.md#gpugraphsignalfilter) |
| `gpu-network` | `GPUGraphFourier` | [Contract](./gpu-network/operators.md#gpugraphfourier) |
| `gpu-network` | `GPUGraphNeuralOperator` | [Contract](./gpu-network/operators.md#gpugraphneuraloperator) |
| `raster-analysis` | `GPURasterEmbeddingCovariance` | [Contract](./gpu-raster/raster-embeddings.md#pca-to-rgb) |
| `raster-analysis` | `GPUEmbeddingFewShotClassifier` | [Contract](./gpu-raster/raster-embeddings.md#gpuembeddingfewshotclassifier) |
| `raster-analysis` | `GPURasterEmbeddingAnomaly` | [Contract](./gpu-raster/raster-embeddings.md#gpurasterembeddinganomaly) |
| `raster-analysis` | `GPURasterEmbeddingProjection` | [Contract](./gpu-raster/raster-embeddings.md#pca-to-rgb) |
| `raster-analysis` | `GPURasterEmbeddingChangeClassifier` | [Contract](./gpu-raster/raster-embeddings.md#gpurasterembeddingchangeclassifier) |
| `raster-analysis` | `GPURasterEmbeddingHead` | [Contract](./gpu-raster/raster-embeddings.md#gpurasterembeddinghead) |
| `raster-analysis` | `GPURasterTrainingSamples` | [Contract](./gpu-raster/training-samples.md#gpurastertrainingsamples) |
| `raster-analysis` | `GPURasterTrainingFold` | [Contract](./gpu-raster/training-samples.md#gpurastertrainingfold) |
| `raster-analysis` | `GPURasterEmbeddingTrajectory` | [Contract](./gpu-raster/raster-embeddings.md#gpurasterembeddingtrajectory) |
| `raster-analysis` | `GPURasterStandardizedIndexCalibration` | [Contract](./gpu-raster/raster-time-series.md#spi-and-spei) |
| `raster-analysis` | `GPURasterStandardizedIndex` | [Contract](./gpu-raster/raster-time-series.md#spi-and-spei) |
| `raster-analysis` | `GPUTesseraNanoEncoder` | [Contract](./gpu-raster/raster-embeddings.md#gputesserananoencoder) |
| `raster-analysis` | `GPURasterGalileoEncoder` | [Contract](./gpu-raster/raster-embeddings.md#gpurastergalileoencoder) |
| `raster-analysis` | `GPURasterPrithviEncoder` | [Contract](./gpu-raster/raster-embeddings.md#gpurasterprithviencoder) |
| `raster-analysis` | `GPUFourierNeuralOperator` | [Contract](./gpu-raster/raster-embeddings.md#gpufourierneuraloperator) |
| `raster-analysis` | `GPURasterBlockCodec` | [Contract](./gpu-raster/operations.md#gpurasterblockcodec) |
| `raster-analysis` | `GPUAnalysisAwareCodecSelection` | [Contract](./gpu-raster/operations.md#gpuanalysisawarecodecselection) |
| `raster-analysis` | `GPURasterWaveletTransform` | [Contract](./gpu-raster/operations-analysis.md#gpurasterwavelettransform) |
| `raster-analysis` | `GPURasterTemporalWaveletTransform` | [Contract](./gpu-raster/operations-analysis.md#gpurastertemporalwavelettransform) |
| `raster-analysis` | `GPURasterBlockCompressedStatistics` | [Contract](./gpu-raster/operations-analysis.md#gpurasterblockcompressedstatistics) |
| `raster-analysis` | `GPURasterNeuralField` | [Contract](./gpu-raster/neural-field.md#gpurasterneuralfield) |
| `raster-analysis` | `GPURasterNeuralTileCodec` | [Contract](./gpu-raster/neural-field.md#gpurasterneuraltilecodec) |
| `raster-analysis` | `GPURepresentationErrorReport` | [Contract](./gpu-raster/representation-error.md#gpurepresentationerrorreport) |

### Infrastructure reference

These helpers manage host state, allocation or graph integration rather than representing an
independent numerical operator. Recording infrastructure uses the same recording contracts as taps.

| Entry | Exports | Reference |
| --- | --- | --- |
| `computation-record` | `GPUSnapshotArena` | [Contract](./computation-record.md#snapshots) |
| `computation-record` | `GPUComputationRecorder` | [Contract](./computation-record.md#recording-a-command-graph) |
| `computation-record` | `GPUComputationByteLedger` | [Declared storage and explicit transfers](./computation-record.md#declared-storage-and-explicit-transfers) |
| `gpu-spatial-analysis` | `GPURegionStatisticsReadback` | [Contract](#gpuregionstatisticsreadback) |
| `catalog` | `AnalysisGeographicExtentAccumulator` | [Contract](#analysisgeographicextentaccumulator) |
| `raster-analysis` | `FlowFieldViewportTracker` | [Contract](#flowfieldviewporttracker) |
| `raster-analysis` | `planRasterWindows` | [Contract](./gpu-raster/operations.md#planrasterwindows) |
| `analysis-core` | `AnalysisValidationError` | [Contract](#analysisvalidationerror) |
| `analysis-core` | `GPUParameterBuffer` | [Contract](#gpuparameterbuffer) |
| `analysis-core` | `GPUContributorOperation` | [Contract](#gpucontributoroperation) |
| `analysis-core` | `validateGPURepresentationDescriptor` | [Contract](#validategpurepresentationdescriptor) |
| `gpu-network` | `prepareOvertureTransportationExtract` | [Contract](./gpu-network/overture-transportation-extract.md#prepareoverturetransportationextract) |
| `gpu-network` | `prepareOvertureTransportationRouting` | [Contract](./gpu-network/overture-transportation-extract.md#prepareoverturetransportationrouting) |
| `geospatial-analysis` | `exportGeoArrowResult` | [File formats, CRS and provenance](./geospatial.md#exportgeoarrowresult) |
| `analysis-core` | `GPUIndexedMesh` | [Contract and producer mappings](./model.md#gpuindexedmesh) |
| `analysis-core` | `GPURepresentationHandoff` | [Contract](./model.md#gpurepresentationhandoff) |
| `gpu-spatial-analysis` | `selectGPULocalFrame` | [Projection choice, bounds and scale](./gpu-spatial-analysis/operators-lines.md#addlocalframerecipe) |
| `analysis-core` | `validateGPURepresentationFrameCompatibility` | [Contract](#validategpurepresentationframecompatibility) |

#### `AnalysisValidationError`

From `@luma-contributors/analysis/analysis-core`, `AnalysisValidationError` classifies a
construction-time refusal. Inspect `code` and `path` to identify the failed precondition;
`received` preserves the caller's value and `expected` describes the required relationship.
`id` identifies the instance. `contributor` records an explicit producer identity when supplied;
legacy string identities carry that string rather than an inferred class name. The ordinary
error message still begins with the instance ID. Correct the named input before constructing
again; increasing output capacity does not repair an invalid option or malformed input view.

#### `GPUParameterBuffer`

From `analysis-core`, `GPUParameterBuffer` owns a packed `float32`, `uint32` or `sint32` storage
buffer. `importToGraph(graph)` returns its graph view; `write(values, firstElement?)` uploads a
matching typed-array range for subsequent encodings. Destroy compiled graphs that use the buffer
before calling `destroy()`. See [parameter updates](./gpu-spatial-analysis/concepts.md#conventions)
and the [fitting example](./analysis-core/fitting-kernels.md#gpuadamstep).

#### `GPUContributorOperation`

From `analysis-core`, `GPUContributorOperation` adapts a contributor to a named-value `GPUGraph`
operation: it resolves graph inputs and outputs and contributes the GPU command nodes. Use the
concrete domain wrappers listed below, or supply the bridge's contributor factory when authoring
an operation. The [operation forms guide](./operation-forms-and-cpu-twins.md#choosing-cpu-or-gpu)
describes packed-value support and the asynchronous mixed-execution boundary.

#### `validateGPURepresentationDescriptor`

From `@luma-contributors/analysis/analysis-core`,
`validateGPURepresentationDescriptor(id, descriptor, views?, expectedFrame?, scope?)` checks
the declared layout and frame at a representation boundary. Use a `GPURepresentationDescriptor`
to name the representation and declare one or more fields with their format, byte stride,
row domain, value unit and empty-value rule. Use `native` for an unknown local scale. The
descriptor validator checks consistency within its own frame. Supply `expectedFrame` to also
compare the producer and consumer declarations. `scope` defaults to `'all'` for that comparison.

Use `validity` for a field whose presence is controlled by an always-defined `uint32` field in the
same row domain. A zero in that field marks an invalid slot. Use `sentinel` for an exact missing
value and `unspecified` for unreadable storage such as a compact tail. Both `sentinel.value` and
`invalidValue` are decoded values and apply to every lane. Normalized formats require an exact
float32-decoded storage level, such as `Math.fround(128 / 255)` for an 8-bit unsigned normalized
field. Floating formats accept exactly representable values, infinities and NaN. Test a NaN
sentinel with a NaN check.

Raster placement uses the existing pixel interpretation and affine. The cell count must fit
uint32, and the affine must remain invertible in float32. Regular volumes use x-fastest order,
positive safe-integer dimensions with a safe-integer cell count, a finite origin and positive
finite spacing. The volume origin is the first sample for lattice points and the minimum corner
for cell centres.

Omit `views` to validate the declaration alone. Supply a field-keyed view map to also check
format, stride and row byte length. Padded strides are supported when the row contains the
complete declared field. The function returns `void` on success and throws an ID-prefixed error
on refusal. The converter remains responsible for live values, counts, capacities and
completeness. Snapshot any declaration retained for later graph construction.

In the website example, `descriptor.fields.positions.byteStride` sets the declared XYZ stride,
and `views.positions.rowByteLength` sets the row width on the packed output view.

See the [representation conversion matrix](https://github.com/visgl/luma-contributors/blob/master/dev-docs/representation-matrix.md)
for existing routes, layout details and composition limits.

#### `GPUIndexedMesh`

[Mesh layout and consumer mappings](./model.md#gpuindexedmesh).

#### `GPURepresentationHandoff`

[Connecting compatible representations](./model.md#gpurepresentationhandoff).

#### `validateGPURepresentationFrameCompatibility`

Import `validateGPURepresentationFrameCompatibility` from `@luma-contributors/analysis/analysis-core`.
Call it with `(id, frame, expectedFrame, scope?)` to compare coordinate declarations on the host.
Two omitted frames preserve the legacy path. A single frame declaration requires its counterpart.
Both frames must have two or three distinct axes and one unit label per axis. The comparison checks
frame identity, axes in storage order, units, effective origin, CRS and coordinate epoch. Axis and
unit labels compare literally after trimming. Origin coordinates and epochs compare exactly. Each
declared origin, CRS and epoch must have matching effective metadata across the handoff.

The default `'all'` scope includes every axis and the vertical datum. Vertical datum names compare
case-insensitively after trimming, and recognized registry identifiers use math.gl normalization.
Use `'horizontal'` for consumers that read only the first two stored axes. Those lanes must be a
recognized pair (`x/y`, `east/north`, `easting/northing`, `longitude/latitude`, `lon/lat` or
`column/row`). Either order is supported when both declarations use the same order. Horizontal
scope omits height and vertical datum from the comparison and still checks CRS and epoch.

`frame.origin` is the world coordinate of stored zero, in storage order and units. A relative
planar context can supply the XY origin and defaults to `[0, 0]` when it omits the numeric origin.
If both an explicit origin and a relative planar origin are supplied, the horizontal coordinates
must agree in the corresponding storage lanes, including in a full frame with height between
them. A projection centre is compared separately. `frame.epoch` is a finite decimal year for
the coordinates. When both spatial contexts are supplied, their coordinate interpretations must
be compatible. A horizontal datum supplied by either context must match across the handoff.
Planar frame identities, projection centres, execution signatures and the relevant part of the
metadata axis order must agree. A known CRS unit may fill in a missing planar scale. Unresolved
one-sided scale, axis order or execution signature causes refusal.

CRS identifiers from explicit authority, root WKT, root projection JSON and the planar context
must agree when supplied. Math.gl normalizes registry identifiers. Root WKT `AUTHORITY` and `ID`
keywords are matched case-insensitively, and component identifiers are excluded. Across frames,
WKT text compares literally. Projection JSON compares by value with ordered arrays and must form
a JSON tree with finite numbers. Plain CRS records and nested projection JSON from other realms
are accepted. WKT and projection JSON must match when declared even if authority identifiers match.
Supply already aligned coordinates and allow the constructor or validator to refuse a mismatch
before adding GPU work.

#### `GPURegionStatisticsReadback`

From `gpu-spatial-analysis`, `GPURegionStatisticsReadback` owns a staging ring for the packed
region summary. Call `encodeRead` after encoding the computation; a `null` ticket means
backpressure, so drop that frame. After submitting, `read(ticket)` awaits and decodes the summary.
Call `destroy()` when done. See [region summary layout](./gpu-spatial-analysis/operators-statistics.md#gpuregionstatistics).

#### `AnalysisGeographicExtentAccumulator`

From `@luma-contributors/analysis/catalog`,
`AnalysisGeographicExtentAccumulator` accepts longitude/latitude with `add`, or literal edge paths
with `addPath(positions, close)`. `getPlain()` returns source bounds and `getCovering()` returns a
covering longitude arc, possibly with west greater than east across the antimeridian. Both return
`undefined` without finite positions. Edges retain their written longitude intervals; they are not
implicitly replaced by shortest great-circle edges. The accumulator retains intervals and sorts
them when read; it is a host helper, with no GPU dispatch or implicit readback.

#### `FlowFieldViewportTracker`

From `raster-analysis`, `FlowFieldViewportTracker.update(desired, active, timestamp)` reports when
a desired field rectangle has settled for 150 ms. It ignores edge changes within 2% of the active
extent to avoid repeatedly reseeding particles during camera jitter. Keep one tracker across
updates and pass timestamps in milliseconds. It tracks viewport changes only; the caller handles
source and filter bound changes separately. It allocates no GPU buffers.

### Operation forms reference

The following shared sections name the concrete exported forms by their owning entry. In each row,
`CPU*Operation` evaluates CPU arrays for named graph values; `GPU*Operation` resolves named values
to the corresponding GPU contributor. Both take the domain operation props. The exceptional
location-allocation wrapper is `GPULocationAllocationGraphOperation`, paired with
`CPULocationAllocationOperation`; `GPULocationAllocationOperation` is the existing union type
`'p-median' | 'maximum-coverage' | 'set-covering'`.
Use the [operation forms guide](./operation-forms-and-cpu-twins.md#choosing-cpu-or-gpu) for the
packed-value, transfer, precision and execution contract; consult each contributor's family
reference for output layouts, supported modes and limits. This index does not assert equal CPU/GPU
implementation ceilings or bit-identical arithmetic.


#### Operation forms: analysis-core

| Entry point | Public operation forms | Reference | Standalone CPU form |
| --- | --- | --- | --- |
| `analysis-core` | `CPUEnsembleCMAESBatchOperation`, `GPUEnsembleCMAESBatchOperation` | [Domain contract](./analysis-core/fitting-kernels.md#gpuensemblecmaesbatch) | [`computeEnsembleCMAESBatchOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/analysis-core/cma-es/cpu-ensemble-cma-es-batch-operation.ts) |
| `analysis-core` | `CPUPoseLeastSquaresOperation`, `GPUPoseLeastSquaresOperation` | [Domain contract](./analysis-core/fitting-kernels.md#gpuposeleastsquares) | [`computePoseLeastSquaresOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/analysis-core/kernels/pose-least-squares/cpu-pose-least-squares-operation.ts) |
#### Operation forms: gpu-spatial-analysis

Use the [shared lifecycle](./operation-forms-and-cpu-twins.md#choosing-cpu-or-gpu) for transfers and execution. Each qualified row links its domain contract; array links open the exported function’s source signature and precision notes.

| Entry | Exports | Reference | Pure CPU function |
| --- | --- | --- | --- |
| `gpu-spatial-analysis` | `CPUPettittTestOperation`, `GPUPettittTestOperation` | [Domain contract](./gpu-spatial-analysis/change-points-and-expectation-based-scan.md#pettitt-test-gpupettitttest) | [`computePettittTestOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/change-points/cpu-pettitt-test-operation.ts) |
| `gpu-spatial-analysis` | `CPULocationChangePointsOperation`, `GPULocationChangePointsOperation` | [Domain contract](./gpu-spatial-analysis/change-points-and-expectation-based-scan.md#per-location-change-points-gpulocationchangepoints) | [`computeLocationChangePointsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/change-points/cpu-location-change-points-operation.ts) |
| `gpu-spatial-analysis` | `CPUPointToCellOperation`, `GPUPointToCellOperation` | [Domain contract](./gpu-spatial-analysis/operators-cells.md#gpupointtocell-and-gpucellgeometry) | [`computePointToCellOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/cell-indexing/cpu-point-to-cell-operation.ts) |
| `gpu-spatial-analysis` | `CPUCellMeasuresOperation`, `GPUCellMeasuresOperation` | [Domain contract](./gpu-spatial-analysis/operators-cells.md#gpucellgridpath-and-gpucellmeasures) | [`computeCellMeasuresOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/cell-indexing/cpu-cell-measures-operation.ts) |
| `gpu-spatial-analysis` | `CPUS2CapCoveringOperation`, `GPUS2CapCoveringOperation` | [Domain contract](./gpu-spatial-analysis/global-coordinates.md#operation-forms-s2-covers-and-intrinsic-arc-overlay) | [`computeS2CapCoveringOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/cell-topology/cpu-s2-cap-covering-operation.ts) |
| `gpu-spatial-analysis` | `CPUS2PolygonCoveringOperation`, `GPUS2PolygonCoveringOperation` | [Domain contract](./gpu-spatial-analysis/global-coordinates.md#adaptive-polygon-covers) | [`computeS2PolygonCoveringOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/cell-topology/cpu-s2-polygon-covering-operation.ts) |
| `gpu-spatial-analysis` | `CPUDelaunayTessellationOperation`, `GPUDelaunayTessellationOperation` | [Domain contract](./gpu-spatial-analysis/operators-geometry.md#gpudelaunaytessellation-and-gpuvoronoidiagram) | [`computeDelaunayTessellationOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/analysis-core/delaunay-tessellation/cpu-delaunay-tessellation-operation.ts) |
| `gpu-spatial-analysis` | `CPUTransitionDiagnosticsOperation`, `GPUTransitionDiagnosticsOperation` | [Domain contract](./gpu-spatial-analysis/operators-dynamics.md#gputransitionmatrix) | [`computeTransitionDiagnosticsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/distribution-dynamics/cpu-transition-diagnostics-operation.ts) |
| `gpu-spatial-analysis` | `CPURankMarkovOperation`, `GPURankMarkovOperation` | [Domain contract](./gpu-spatial-analysis/coverage-statistics.md#joint-randomization-and-rank-dynamics) | [`computeRankMarkovOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/distribution-dynamics/cpu-rank-markov-operation.ts) |
| `gpu-spatial-analysis` | `CPULocalFrameProjectionOperation`, `GPULocalFrameProjectionOperation` | [Domain contract](./gpu-spatial-analysis/operators-lines.md#geodesic_wgsl-creategpulocalframe-and-gpulocalframeprojection) | [`computeLocalFrameProjectionOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/geometry-measures/cpu-local-frame-projection-operation.ts) |
| `gpu-spatial-analysis` | `CPUGeodesicPairsOperation`, `GPUGeodesicPairsOperation` | [Domain contract](./gpu-spatial-analysis/geodesic-precision.md#gpugeodesicpairs) | [`computeGeodesicPairsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/geometry-measures/cpu-geodesic-pairs-operation.ts) |
| `gpu-spatial-analysis` | `CPUHealpixPointToCellOperation`, `GPUHealpixPointToCellOperation` | [Domain contract](./gpu-spatial-analysis/healpix-cells-dggs-json.md#point-to-cell-gpuhealpixpointtocell) | [`computeHealpixPointToCellOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/healpix-cells/cpu-healpix-point-to-cell-operation.ts) |
| `gpu-spatial-analysis` | `CPULabelPointOperation`, `GPULabelPointOperation` | [Domain contract](./gpu-spatial-analysis/operators-geometry.md#gpulabelpoint) | [`computeLabelPointOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/label-point/cpu-label-point-operation.ts) |
| `gpu-spatial-analysis` | `CPULineSimplificationOperation`, `GPULineSimplificationOperation` | [Domain contract](./gpu-spatial-analysis/operators-lines.md#gpulinesimplification) | [`computeLineSimplificationOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/line-simplification/cpu-line-simplification-operation.ts) |
| `gpu-spatial-analysis` | `CPULocationAllocationOperation`, `GPULocationAllocationGraphOperation` | [Domain contract](./gpu-spatial-analysis/operators-statistics.md#gpulocationallocation) | [`computeLocationAllocationOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/location-allocation/cpu-location-allocation-operation.ts) |
| `gpu-spatial-analysis` | `CPUMapColoringOperation`, `GPUMapColoringOperation` | [Domain contract](./gpu-spatial-analysis/operators-weights.md#gpumapcoloring) | [`computeMapColoringOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/map-coloring/cpu-map-coloring-operation.ts) |
| `gpu-spatial-analysis` | `GPUMeshDifferentialOperatorsOperation` | [Domain contract](./gpu-spatial-analysis/operators-geometry.md#gpumeshdifferentialoperators) | — |
| `gpu-spatial-analysis` | `GPUMeshHelmholtzHodgeOperation` | [Domain contract](./gpu-spatial-analysis/operators-geometry.md#gpumeshhelmholtzhodge) | — |
| `gpu-spatial-analysis` | `GPUMeshSimplificationOperation` | [Domain contract](./gpu-spatial-analysis/operators-geometry.md#gpumeshsimplification) | — |
| `gpu-spatial-analysis` | `CPUMinimumBoundsOperation`, `GPUMinimumBoundsOperation` | [Domain contract](./gpu-spatial-analysis/operators-geometry.md#gpuminimumbounds) | [`computeMinimumBoundsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/minimum-bounds/cpu-minimum-bounds-operation.ts) |
| `gpu-spatial-analysis` | `CPUMultipleTestingAdjustmentOperation`, `GPUMultipleTestingAdjustmentOperation` | [Domain contract](./gpu-spatial-analysis/operators-statistics.md#gpumultipletestingadjustment) | [`computeMultipleTestingAdjustmentOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/multiple-testing/cpu-multiple-testing-adjustment-operation.ts) |
| `gpu-spatial-analysis` | `CPUNeighborhoodSummaryOperation`, `GPUNeighborhoodSummaryOperation` | [Domain contract](./gpu-spatial-analysis/operators-statistics.md#gpuneighborhoodsummary) | [`computeNeighborhoodSummaryOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/neighborhood-summary/cpu-neighborhood-summary-operation.ts) |
| `gpu-spatial-analysis` | `CPUConstrainedDelaunayTriangulationOperation`, `GPUConstrainedDelaunayTriangulationOperation` | [Domain contract](./gpu-raster/expansion.md#operations-and-contracts) | [`computeConstrainedDelaunayTriangulationOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/polygon-triangulation/cpu-constrained-delaunay-triangulation-operation.ts) |
| `gpu-spatial-analysis` | `CPUPolygonTriangulationOperation`, `GPUPolygonTriangulationOperation` | [Domain contract](./gpu-spatial-analysis/operators-geometry.md#gpupolygontriangulation) | [`computePolygonTriangulationOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/analysis-core/polygon-triangulation/cpu-polygon-triangulation-operation.ts) |
| `gpu-spatial-analysis` | `CPUEnsembleScoresOperation`, `GPUEnsembleScoresOperation` | [Domain contract](./gpu-spatial-analysis/scoring-rules.md#gpuensemblescores) | [`computeEnsembleScoresOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/scoring-rules/cpu-ensemble-scores-operation.ts) |
| `gpu-spatial-analysis` | `CPUSinkhornDivergenceOperation`, `GPUSinkhornDivergenceOperation` | [Domain contract](./gpu-spatial-analysis/sinkhorn-divergence.md#gpusinkhorndivergence) | [`computeSinkhornDivergenceOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/optimal-transport/cpu-sinkhorn-divergence-operation.ts) |
| `gpu-spatial-analysis` | `CPUSpaceTimeHawkesOperation`, `GPUSpaceTimeHawkesOperation` | [Domain contract](./gpu-spatial-analysis/space-time-hawkes.md#gpuspacetimehawkes) | [`computeSpaceTimeHawkesOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/space-time-hawkes/cpu-space-time-hawkes-operation.ts) |
| `gpu-spatial-analysis` | `CPUShapeDescriptorsOperation`, `GPUShapeDescriptorsOperation` | [Domain contract](./gpu-spatial-analysis/operators-geometry.md#gpushapedescriptors) | [`computeShapeDescriptorsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/shape-descriptors/cpu-shape-descriptors-operation.ts) |
| `gpu-spatial-analysis` | `CPUMantelTestOperation`, `GPUMantelTestOperation` | [Domain contract](./gpu-spatial-analysis/operators-dynamics.md#gpuknoxtest-and-gpumanteltest) | [`computeMantelTestOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/space-time-tests/cpu-mantel-test-operation.ts) |
| `gpu-spatial-analysis` | `CPUOPTICSOperation`, `GPUOPTICSOperation` | [Domain contract](./gpu-spatial-analysis/point-process.md#optics-ordering) | [`computeOPTICSOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-clustering/cpu-optics-operation.ts) |
| `gpu-spatial-analysis` | `CPUConditionalGaussianSimulationOperation`, `GPUConditionalGaussianSimulationOperation` | [Domain contract](./gpu-spatial-analysis/interpolation-expansion.md#gpuconditionalgaussiansimulation-conditional-gaussian-simulation) | [`computeConditionalGaussianSimulationOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/cpu-conditional-gaussian-simulation-operation.ts) |
| `gpu-spatial-analysis` | `GPULocalKrigingOperation` | [GPU operation contract](./gpu-spatial-analysis/interpolation-expansion.md#gpulocalkrigingoperation) | — |
| `gpu-spatial-analysis` | `GPUIndicatorKrigingOperation` | [GPU operation contract](./gpu-spatial-analysis/operators-density.md#gpuindicatorkrigingoperation) | — |
| `gpu-spatial-analysis` | `GPUTINGridOperation` | [GPU operation contract](./gpu-spatial-analysis/interpolation-expansion.md#gputingridoperation) | — |
| `gpu-spatial-analysis` | `CPUKrigingVarianceReductionOperation`, `GPUKrigingVarianceReductionOperation` | [Domain contract](./gpu-spatial-analysis/operators-density.md#gpukrigingvariancereduction) | [`computeKrigingVarianceReductionOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/variance-reduction-design/cpu-kriging-variance-reduction-operation.ts) |
| `gpu-spatial-analysis` | `CPUKrigingMutualInformationOperation`, `GPUKrigingMutualInformationOperation` | [Domain contract](./gpu-spatial-analysis/operators-density.md#gpukrigingmutualinformation) | [`computeKrigingMutualInformationOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/variance-reduction-design/mutual-information/cpu-kriging-mutual-information-operation.ts) |
| `gpu-spatial-analysis` | `CPUPoissonDiskSampleEliminationOperation`, `GPUPoissonDiskSampleEliminationOperation` | [Domain contract](./gpu-spatial-analysis/point-process.md#gpupoissondisksampleelimination) | [`computePoissonDiskSampleEliminationOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/poisson-disk-sample/sample-elimination/cpu-poisson-disk-sample-elimination-operation.ts) |
| `gpu-spatial-analysis` | `CPUVecchiaFisherScoringOperation`, `GPUVecchiaFisherScoringOperation` | [Domain contract](./gpu-spatial-analysis/vecchia-likelihood.md#gpuvecchiafisherscoring) | [`computeVecchiaFisherScoringOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/cpu-vecchia-fisher-scoring-operation.ts) |
| `gpu-spatial-analysis` | `CPUVecchiaLogLikelihoodOperation`, `GPUVecchiaLogLikelihoodOperation` | [Domain contract](./gpu-spatial-analysis/vecchia-likelihood.md#gpuvecchialoglikelihood) | [`computeVecchiaLogLikelihoodOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/cpu-vecchia-log-likelihood-operation.ts) |
| `gpu-spatial-analysis` | `CPUVecchiaSpaceTimeLogLikelihoodOperation`, `GPUVecchiaSpaceTimeLogLikelihoodOperation` | [Domain contract](./gpu-spatial-analysis/vecchia-likelihood.md#gpuvecchiaspacetimeloglikelihood) | [`computeVecchiaSpaceTimeLogLikelihoodOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/cpu-vecchia-space-time-log-likelihood-operation.ts) |
| `gpu-spatial-analysis` | `CPUWardRegionsOperation`, `GPUWardRegionsOperation` | [Domain contract](./gpu-spatial-analysis/operators-statistics.md#gpuwardregions) | [`computeWardRegionsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/cpu-ward-regions-operation.ts) |
| `gpu-spatial-analysis` | `CPUSkaterRegionsOperation`, `GPUSkaterRegionsOperation` | [Domain contract](./gpu-spatial-analysis/operators-statistics.md#gpuspatialweightsminimumspanningtree-gpuskaterregions-and-gpuregionpartitionevaluation) | [`computeSkaterRegionsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/cpu-skater-regions-operation.ts) |
| `gpu-spatial-analysis` | `CPUAZPRegionsOperation`, `GPUAZPRegionsOperation` | [Domain contract](./gpu-spatial-analysis/operators-statistics.md#gpuazpregions) | [`computeAZPRegionsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/cpu-azp-regions-operation.ts) |
| `gpu-spatial-analysis` | `CPUMaxPRegionsOperation`, `GPUMaxPRegionsOperation` | [Domain contract](./gpu-spatial-analysis/operators-statistics.md#gpumaxpregions) | [`computeMaxPRegionsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/cpu-max-p-regions-operation.ts) |
| `gpu-spatial-analysis` | `CPUOrdinaryLeastSquaresOperation`, `GPUOrdinaryLeastSquaresOperation` | [Domain contract](./gpu-spatial-analysis/operators-regression.md#gpuordinaryleastsquares) | [`computeOrdinaryLeastSquaresOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-ordinary-least-squares-operation.ts) |
| `gpu-spatial-analysis` | `CPUGlobalPoissonGLMOperation`, `GPUGlobalPoissonGLMOperation` | [Domain contract](./gpu-spatial-analysis/operators-regression.md#gpuglobalpoissonglm) | [`computeGlobalPoissonGLMOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/global-glm/cpu-global-poisson-glm-operation.ts) |
| `gpu-spatial-analysis` | `CPURestrictedRegimeRegressionOperation`, `GPURestrictedRegimeRegressionOperation` | [Domain contract](./gpu-spatial-analysis/coverage-statistics.md#regimes-panels-and-sur) | [`computeRestrictedRegimeRegressionOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-restricted-regime-regression-operation.ts) |
| `gpu-spatial-analysis` | `CPUSeeminglyUnrelatedRegressionOperation`, `GPUSeeminglyUnrelatedRegressionOperation` | [Domain contract](./gpu-spatial-analysis/coverage-statistics.md#regimes-panels-and-sur) | [`computeSeeminglyUnrelatedRegressionOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-seemingly-unrelated-regression-operation.ts) |
| `gpu-spatial-analysis` | `CPUSpatialLagImpactsOperation`, `GPUSpatialLagImpactsOperation` | [Domain contract](./gpu-spatial-analysis/operators-regression.md#gpuspatiallagimpacts) | [`computeSpatialLagImpactsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-spatial-lag-impacts-operation.ts) |
| `gpu-spatial-analysis` | `CPUSpatialRegressionDiagnosticsOperation`, `GPUSpatialRegressionDiagnosticsOperation` | [Domain contract](./gpu-spatial-analysis/operators-regression.md#gpuspatialregressiondiagnostics) | [`computeSpatialRegressionDiagnosticsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-spatial-regression-diagnostics-operation.ts) |
| `gpu-spatial-analysis` | `CPUSpatialWeightsTracesOperation`, `GPUSpatialWeightsTracesOperation` | [Domain contract](./gpu-spatial-analysis/operators-regression.md#gpuspatialweightstraces) | [`computeSpatialWeightsTracesOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-spatial-weights-traces-operation.ts) |
| `gpu-spatial-analysis` | `CPUMultiscaleGeographicallyWeightedRegressionOperation`, `GPUMultiscaleGeographicallyWeightedRegressionOperation` | [Domain contract](./gpu-spatial-analysis/operators-regression.md#mgwr-bandwidth-selection-and-limits) | [`computeMultiscaleGeographicallyWeightedRegressionOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-multiscale-geographically-weighted-regression-operation.ts) |
| `gpu-spatial-analysis` | `CPULocalRegressionPredictionOperation`, `GPULocalRegressionPredictionOperation` | [Domain contract](./gpu-spatial-analysis/operators-regression.md#gpulocalregressionprediction) | [`computeLocalRegressionPredictionOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression-capabilities/cpu-local-regression-prediction-operation.ts) |
| `gpu-spatial-analysis` | `CPUSpatialErrorGMOperation`, `GPUSpatialErrorGMOperation` | [Domain contract](./gpu-spatial-analysis/operators-regression.md#gpuspatialerrorgm) | [`computeSpatialErrorGMOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-spatial-error-gm-operation.ts) |
| `gpu-spatial-analysis` | `CPUProbitRegressionOperation`, `GPUProbitRegressionOperation` | [Domain contract](./gpu-spatial-analysis/coverage-statistics.md#probit-and-local-collinearity) | [`computeProbitRegressionOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-probit-regression-operation.ts) |
| `gpu-spatial-analysis` | `CPUSpatialTwoStageLeastSquaresOperation`, `GPUSpatialTwoStageLeastSquaresOperation` | [Domain contract](./gpu-spatial-analysis/operators-regression.md#gpuspatialtwostageleastsquares) | [`computeSpatialTwoStageLeastSquaresOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-spatial-two-stage-least-squares-operation.ts) |
| `gpu-spatial-analysis` | `CPUSpatialErrorMaximumLikelihoodOperation`, `GPUSpatialErrorMaximumLikelihoodOperation` | [Domain contract](./gpu-spatial-analysis/operators-regression.md#gpuspatialerrormaximumlikelihood) | [`computeSpatialErrorMaximumLikelihoodOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-spatial-error-maximum-likelihood-operation.ts) |
| `gpu-spatial-analysis` | `CPUSpatialLagMaximumLikelihoodOperation`, `GPUSpatialLagMaximumLikelihoodOperation` | [Domain contract](./gpu-spatial-analysis/operators-regression.md#gpuspatiallagmaximumlikelihood) | [`computeSpatialLagMaximumLikelihoodOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-spatial-lag-maximum-likelihood-operation.ts) |
| `gpu-spatial-analysis` | `CPUSpatialPanelLagMaximumLikelihoodOperation`, `GPUSpatialPanelLagMaximumLikelihoodOperation` | [Domain contract](./gpu-spatial-analysis/coverage-statistics.md#random-and-unit-effects-spatial-lag-maximum-likelihood) | [`computeSpatialPanelLagMaximumLikelihoodOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-spatial-panel-lag-maximum-likelihood-operation.ts) |
| `gpu-spatial-analysis` | `CPUSpatialSyntheticControlOperation`, `GPUSpatialSyntheticControlOperation` | [Domain contract](./gpu-spatial-analysis/coverage-statistics.md#gpuspatialsyntheticcontrol) | [`computeSpatialSyntheticControlOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/synthetic-control/cpu-spatial-causal-fit.ts), [`computeSpatialDifferenceInDifferencesOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/synthetic-control/cpu-spatial-causal-fit.ts) |
| `gpu-spatial-analysis` | `CPUSpatialInterferenceSensitivityOperation`, `GPUSpatialInterferenceSensitivityOperation` | [Domain contract](./gpu-spatial-analysis/coverage-statistics.md#gpuspatialinterferencesensitivity) | [`computeSpatialInterferenceSensitivityOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/synthetic-control/interference-sensitivity/cpu-spatial-interference-sensitivity-operation.ts) |
| `gpu-spatial-analysis` | `CPUContiguityWeightsOperation`, `GPUContiguityWeightsOperation` | [Domain contract](./gpu-spatial-analysis/operators-weights.md#gpucontiguityweights) | [`computeContiguityWeightsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-weights/cpu-contiguity-weights-operation.ts), [`computePolygonContiguityOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-weights/prepare-polygon-contiguity-topology.ts) |
| `gpu-spatial-analysis` | `CPUSpatialWeightsValidationOperation`, `GPUSpatialWeightsValidationOperation` | [Domain contract](./gpu-spatial-analysis/operators-weights.md#gpuspatialweightsvalidation) | [`computeSpatialWeightsValidationOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-weights/cpu-spatial-weights-validation-operation.ts) |
| `gpu-spatial-analysis` | `CPUSpatialWeightsAlgebraOperation`, `GPUSpatialWeightsAlgebraOperation` | [Domain contract](./gpu-spatial-analysis/operators-weights.md#gpuspatialweightsalgebra) | [`computeSpatialWeightsAlgebraOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-weights/cpu-spatial-weights-algebra-operation.ts) |
| `gpu-spatial-analysis` | `CPUTrackSimilarityOperation`, `GPUTrackSimilarityOperation` | [Domain contract](./gpu-spatial-analysis/operators-lines.md#gputracksimilarity) | [`computeTrackSimilarityOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/track-similarity/cpu-track-similarity-operation.ts) |
| `gpu-spatial-analysis` | `CPUTrajectorySplitOperation`, `GPUTrajectorySplitOperation` | [Domain contract](./gpu-spatial-analysis/movement-semantics.md#gputrajectorysplit) | [`computeTrajectorySplitOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/trajectory-cleaning/cpu-trajectory-split-operation.ts) |
| `gpu-spatial-analysis` | `CPUTrajectoryThinningOperation`, `GPUTrajectoryThinningOperation` | [Domain contract](./gpu-spatial-analysis/movement-semantics.md#gputrajectorythinning) | [`computeTrajectoryThinningOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/trajectory-cleaning/cpu-trajectory-thinning-operation.ts) |
| `gpu-spatial-analysis` | `CPUBrownianBridgeUtilizationOperation`, `GPUBrownianBridgeUtilizationOperation` | [Domain contract](./gpu-spatial-analysis/home-ranges-and-recursions.md#gpubrownianbridgeutilization) | [`computeBrownianBridgeUtilizationOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/trajectory-home-range/cpu-brownian-bridge-utilization-operation.ts) |
| `gpu-spatial-analysis` | `CPUMobilityIndicatorsOperation`, `GPUMobilityIndicatorsOperation` | [Domain contract](./gpu-spatial-analysis/movement-semantics.md#gpumobilityindicators) | [`computeMobilityIndicatorsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/trajectory-mobility/cpu-mobility-indicators-operation.ts) |
| `gpu-spatial-analysis` | `CPUModalSplitOperation`, `GPUModalSplitOperation` | [Domain contract](./gpu-spatial-analysis/movement-semantics.md#gpumodalsplit) | [`computeModalSplitOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/trajectory-mobility/cpu-modal-split-operation.ts) |
| `gpu-spatial-analysis` | `CPUTrajectoryRecursionsOperation`, `GPUTrajectoryRecursionsOperation` | [Domain contract](./gpu-spatial-analysis/home-ranges-and-recursions.md#gputrajectoryrecursions) | [`computeTrajectoryRecursionsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/trajectory-recursion/cpu-trajectory-recursions-operation.ts) |
| `gpu-spatial-analysis` | `CPUTrajectoryStaypointsOperation`, `GPUTrajectoryStaypointsOperation` | [Domain contract](./gpu-spatial-analysis/movement-semantics.md#gputrajectorystaypoints) | [`computeTrajectoryStaypointsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/trajectory-staypoints/cpu-trajectory-staypoints-operation.ts) |
| `gpu-spatial-analysis` | `CPUTrajectoryLocationsOperation`, `GPUTrajectoryLocationsOperation` | [Domain contract](./gpu-spatial-analysis/movement-semantics.md#gputrajectorylocations) | [`computeTrajectoryLocationsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/trajectory-staypoints/cpu-trajectory-locations-operation.ts) |
| `gpu-spatial-analysis` | `CPUTrajectorySegmentsOperation`, `GPUTrajectorySegmentsOperation` | [Domain contract](./gpu-spatial-analysis/movement-semantics.md#gputrajectorysegments) | [`computeTrajectorySegmentsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/trajectory-staypoints/cpu-trajectory-segments-operation.ts) |
| `gpu-spatial-analysis` | `CPUMaximumInscribedCircleOperation`, `GPUMaximumInscribedCircleOperation` | [Domain contract](./gpu-geometry-refinement.md#composition) | [`computeMaximumInscribedCircleOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/geometry-refinement/cpu-maximum-inscribed-circle-operation.ts) |
| `gpu-spatial-analysis` | `CPUNormalizeGeometryOperation`, `GPUNormalizeGeometryOperation` | [Domain contract](./gpu-geometry-refinement.md#gpu-geometry-refinement) | [`computeNormalizeGeometryOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/geometry-refinement/cpu-normalize-geometry-operation.ts) |
| `gpu-spatial-analysis` | `CPUNormalizePolygonsOperation`, `GPUNormalizePolygonsOperation` | [Domain contract](./gpu-geometry-refinement.md#gpu-geometry-refinement) | [`computeNormalizePolygonsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/geometry-refinement/cpu-normalize-polygons-operation.ts) |
| `gpu-spatial-analysis` | `CPUSegmentSnapOperation`, `GPUSegmentSnapOperation` | [Domain contract](./gpu-geometry-refinement.md#gpu-geometry-refinement) | [`computeSegmentSnapOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/geometry-refinement/cpu-segment-snap-operation.ts) |
| `gpu-spatial-analysis` | `CPUConvexStraightSkeletonOperation`, `GPUConvexStraightSkeletonOperation` | [Domain contract](./gpu-geometry-refinement.md#gpu-geometry-refinement) | [`computeConvexStraightSkeletonOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/geometry-refinement/cpu-convex-straight-skeleton-operation.ts) |
| `gpu-spatial-analysis` | `CPULineLoopRemovalOperation`, `GPULineLoopRemovalOperation` | [Domain contract](./gpu-geometry-refinement.md#composition) | [`computeLineLoopRemovalOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/geometry-refinement/cpu-line-loop-removal-operation.ts) |
| `gpu-spatial-analysis` | `CPUOffsetCurveComponentsOperation`, `GPUOffsetCurveComponentsOperation` | [Domain contract](./gpu-geometry-refinement.md#composition) | [`computeOffsetCurveComponentsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/geometry-refinement/cpu-offset-curve-components-operation.ts) |
| `gpu-spatial-analysis` | `CPURatioConcaveHullOperation`, `GPURatioConcaveHullOperation` | [Domain contract](./gpu-geometry-refinement.md#gpu-geometry-refinement) | [`computeRatioConcaveHullOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/geometry-refinement/cpu-ratio-concave-hull-operation.ts) |
| `gpu-spatial-analysis` | `CPUVectorStraightSkeletonOperation`, `GPUVectorStraightSkeletonOperation` | [Domain contract](./gpu-geometry-refinement.md#gpu-geometry-refinement) | [`computeVectorStraightSkeletonOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/geometry-refinement/cpu-vector-straight-skeleton-operation.ts) |
| `gpu-spatial-analysis` | `GPUPopulationSupportAlignmentOperation` | [GPU operation contract](./gpu-spatial-analysis/landscape-ecology.md#gpupopulationsupportalignmentoperation) | [`computePopulationSupportAlignmentOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/landscape-ecology/cpu-population-support-alignment-operation.ts) |
| `gpu-spatial-analysis` | `CPUPopulationSupportAlignmentOperation` | [CPU operation contract](./gpu-spatial-analysis/landscape-ecology.md#cpupopulationsupportalignmentoperation) | [`computePopulationSupportAlignmentOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/landscape-ecology/cpu-population-support-alignment-operation.ts) |
| `gpu-spatial-analysis` | `CPUPairwiseResistanceOperation` | [CPU operation contract](./gpu-spatial-analysis/landscape-ecology.md#cpupairwiseresistanceoperation) | [`computePairwiseResistanceOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/landscape-ecology/resistance-solves/cpu-pairwise-resistance-operation.ts) |
| `gpu-spatial-analysis` | `CPUResistanceConnectivityOperation` | [CPU operation contract](./gpu-spatial-analysis/landscape-ecology.md#cpuresistanceconnectivityoperation) | [`computeResistanceConnectivityOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/landscape-ecology/resistance-solves/cpu-resistance-connectivity-operation.ts) |
| `gpu-spatial-analysis` | `GPUSegregationCounterfactualOperation` | [GPU operation contract](./gpu-spatial-analysis/landscape-ecology.md#gpusegregationcounterfactualoperation) | [`computeSegregationCounterfactualOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/landscape-ecology/segregation-counterfactual-stages/cpu-segregation-counterfactual-operation.ts) |
| `gpu-spatial-analysis` | `CPUSegregationCounterfactualOperation` | [CPU operation contract](./gpu-spatial-analysis/landscape-ecology.md#cpusegregationcounterfactualoperation) | [`computeSegregationCounterfactualOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/landscape-ecology/segregation-counterfactual-stages/cpu-segregation-counterfactual-operation.ts) |
| `gpu-spatial-analysis` | `GPUTwoGroupSegregationChangeOperation` | [GPU operation contract](./gpu-spatial-analysis/landscape-ecology.md#gputwogroupsegregationchangeoperation) | — |
| `gpu-spatial-analysis` | `CPUContinuousSpatialSampleOperation`, `GPUContinuousSpatialSampleOperation` | [Domain contract](./gpu-spatial-analysis/point-process.md#continuous-line-and-area-survey-frames) | [`computeContinuousSpatialSampleOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/point-process/cpu-continuous-spatial-sample-operation.ts) |
| `gpu-spatial-analysis` | `CPUContinuousSurveyResponseOperation`, `GPUContinuousSurveyResponseOperation` | [Domain contract](./gpu-spatial-analysis/point-process.md#gpucontinuoussurveyresponse) | [`computeContinuousSurveyResponseOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/point-process/survey-response/cpu-continuous-survey-response-operation.ts) |
| `gpu-spatial-analysis` | `CPUSpatialBalancedSampleOperation`, `GPUSpatialBalancedSampleOperation` | [Domain contract](./gpu-spatial-analysis/point-process.md#spatial-probability-sampling) | [`computeSpatialBalancedSampleOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/point-process/cpu-spatial-balanced-sample-operation.ts) |
| `gpu-spatial-analysis` | `CPUSpatialSampleLocalVarianceOperation`, `GPUSpatialSampleLocalVarianceOperation` | [Domain contract](./gpu-spatial-analysis/point-process.md#gpuspatialsamplelocalvariance) | [`computeSpatialSampleLocalVarianceOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/point-process/survey-sample/cpu-spatial-sample-local-variance-operation.ts) |
| `gpu-spatial-analysis` | `CPUPointPatternEnvelopeOperation`, `GPUPointPatternEnvelopeOperation` | [Domain contract](./gpu-spatial-analysis/point-process.md#simulation-curves-and-global-tests) | [`computePointPatternEnvelopeOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/point-process/cpu-point-pattern-envelope-operation.ts) |
| `gpu-spatial-analysis` | `CPUTrajectoryKalmanOperation`, `GPUTrajectoryKalmanOperation` | [Domain contract](./gpu-network/network-movement-coverage.md#bounded-network-optimization-and-trajectory-analysis) | [`computeTrajectoryKalmanOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/trajectory-estimation/cpu-trajectory-kalman-operation.ts) |
| `gpu-spatial-analysis` | `CPUTrajectoryRestrictionOperation`, `GPUTrajectoryRestrictionOperation` | [Domain contract](./gpu-network/network-movement-coverage.md#bounded-network-optimization-and-trajectory-analysis) | [`computeTrajectoryRestrictionOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/trajectory-restriction/cpu-trajectory-restriction-operation.ts) |
| `gpu-spatial-analysis` | `CPUSpatialCrossValidationOperation`, `GPUSpatialCrossValidationOperation` | [Domain contract](./gpu-spatial-analysis/coverage-statistics.md#weights-and-spatial-evaluation) | [`computeSpatialCrossValidationOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-validation/cpu-spatial-cross-validation-operation.ts) |
| `gpu-spatial-analysis` | `CPUMultimodalAnalogueSearchOperation`, `GPUMultimodalAnalogueSearchOperation` | [Domain contract](./gpu-spatial-analysis/operators-statistics.md#graph-and-cpu-forms-of-multimodal-analogue-search) | [`computeMultimodalAnalogueSearchOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/analogue-search/cpu-multimodal-analogue-search-operation.ts) |
| `gpu-spatial-analysis` | `CPUNestedInterpolationValidationOperation`, `GPUNestedInterpolationValidationOperation` | [Domain contract](./gpu-spatial-analysis/spatial-validation-advanced.md#nested-variogram-and-bandwidth-selection) | [`computeNestedInterpolationValidationOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-validation/cpu-nested-interpolation-validation-operation.ts) |
| `gpu-spatial-analysis` | `CPUSpatialInteractionOperation`, `GPUSpatialInteractionOperation` | [Domain contract](./gpu-spatial-analysis/coverage-statistics.md#calibrated-spatial-interaction) | [`computeSpatialInteractionOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-interaction/cpu-spatial-interaction-operation.ts) |
| `gpu-spatial-analysis` | `CPUSphericalArcOverlayOperation`, `GPUSphericalArcOverlayOperation` | [Domain contract](./gpu-spatial-analysis/global-coordinates.md#general-spherical-topology) | [`computeSphericalArcOverlayOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/global-coordinates/cpu-spherical-arc-overlay-operation.ts) |

| `gpu-spatial-analysis` | `CPUSpatialPanelErrorMaximumLikelihoodOperation`, `GPUSpatialPanelErrorMaximumLikelihoodOperation` | [Domain contract](./gpu-spatial-analysis/coverage-statistics.md#regimes-panels-and-sur) | [`computeSpatialPanelErrorMaximumLikelihoodOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-spatial-panel-error-maximum-likelihood-operation.ts) |

#### Operation forms: gpu-network

Use the [shared lifecycle](./operation-forms-and-cpu-twins.md#choosing-cpu-or-gpu) for transfers and execution. Each qualified row links its domain contract; array links open the exported function’s source signature and precision notes.

| Entry | Exports | Reference | Pure CPU function |
| --- | --- | --- | --- |
| `gpu-network` | `CPUNetworkTimeRoutingOperation`, `GPUNetworkTimeRoutingOperation` | [Domain contract](./gpu-network/network-movement-coverage.md#bounded-network-optimization-and-trajectory-analysis) | [`computeNetworkTimeRoutingOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-optimization/cpu-network-time-routing-operation.ts) |
| `gpu-network` | `CPUNetworkPointRoutingOperation`, `GPUNetworkPointRoutingOperation` | [Domain contract](./gpu-network/network-movement-coverage.md#bounded-network-optimization-and-trajectory-analysis) | [`computeNetworkPointRoutingOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-optimization/cpu-network-point-routing-operation.ts) |
| `gpu-network` | `CPUNetworkFlowOperation`, `GPUNetworkFlowOperation` | [Domain contract](./gpu-network/network-movement-coverage.md#bounded-network-optimization-and-trajectory-analysis) | [`computeNetworkFlowOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-optimization/cpu-network-flow-operation.ts) |
| `gpu-network` | `CPUNetworkCirculationOperation`, `GPUNetworkCirculationOperation` | [Domain contract](./gpu-network/network-movement-coverage.md#gpunetworkcirculation) | [`computeNetworkCirculationOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-optimization/network-circulation/cpu-network-circulation-operation.ts) |
| `gpu-network` | `CPUTrafficAssignmentOperation`, `GPUTrafficAssignmentOperation` | [Domain contract](./gpu-network/network-movement-coverage.md#gputrafficassignment) | [`computeTrafficAssignmentOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/traffic-assignment/cpu-traffic-assignment-operation.ts) |
| `gpu-network` | `CPUNetworkLouvainOperation`, `GPUNetworkLouvainOperation` | [Domain contract](./gpu-network/network-movement-coverage.md#gpunetworklouvain) | [`computeNetworkLouvainOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-optimization/cpu-network-louvain-operation.ts) |
| `gpu-network` | `CPUNetworkRationalAccessOperation`, `GPUNetworkRationalAccessOperation` | [Domain contract](./gpu-network/network-movement-coverage.md#bounded-network-optimization-and-trajectory-analysis) | [`computeNetworkRationalAccessOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-optimization/cpu-network-rational-access-operation.ts) |
| `gpu-network` | `CPUAlternativeRoutesOperation`, `GPUAlternativeRoutesOperation` | [Domain contract](./gpu-network/alternative-routes.md#alternative-routes) | [`computeAlternativeRoutesOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/alternative-routes/cpu-alternative-routes-operation.ts) |
| `gpu-network` | `CPURadiationFlowModelOperation`, `GPURadiationFlowModelOperation` | [Domain contract](./gpu-network/origin-destination-flow-models.md#gpuradiationflowmodel) | [`computeRadiationFlowModelOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/flow-aggregation/cpu-radiation-flow-model-operation.ts) |
| `gpu-network` | `CPUMapMatchingOperation`, `GPUMapMatchingOperation` | [Domain contract](./gpu-network/operators.md#gpumapmatching) | [`computeMapMatchingOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/map-matching/cpu-map-matching-operation.ts) |
| `gpu-network` | `CPUNetworkCostMatrixOperation`, `GPUNetworkCostMatrixOperation` | [Domain contract](./gpu-network/operators.md#gpunetworkcostmatrix) | [`computeNetworkCostMatrixOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-accessibility/cpu-network-cost-matrix-operation.ts) |
| `gpu-network` | `CPUNetworkStopTourOperation`, `GPUNetworkStopTourOperation` | [Domain contract](./gpu-network/operators.md#gpunetworkstoptour) | [`computeNetworkStopTourOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/stop-tour/cpu-network-stop-tour-operation.ts) |
| `gpu-network` | `CPUNetworkPathExtractionOperation`, `GPUNetworkPathExtractionOperation` | [Domain contract](./gpu-network/operators.md#gpunetworkpathextraction) | [`computeNetworkPathExtractionOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-analysis/cpu-network-path-extraction-operation.ts) |
| `gpu-network` | `CPUNetworkServiceAreasOperation`, `GPUNetworkServiceAreasOperation` | [Domain contract](./gpu-network/operators.md#gpunetworkserviceareas) | [`computeNetworkServiceAreasOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-analysis/cpu-network-service-areas-operation.ts) |
| `gpu-network` | `CPUNetworkCentralityOperation`, `GPUNetworkCentralityOperation` | [Domain contract](./gpu-network/operators.md#gpunetworkcentrality) | [`computeNetworkCentralityOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-centrality/cpu-network-centrality-operation.ts) |
| `gpu-network` | `CPUNetworkCostTableOperation`, `GPUNetworkCostTableOperation` | [Domain contract](./gpu-network/operators.md#gpunetworkcosttable) | [`computeNetworkCostTableOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-cost-table/cpu-network-cost-table-operation.ts) |
| `gpu-network` | `CPUNetworkReachabilityOperation`, `GPUNetworkReachabilityOperation` | [Domain contract](./gpu-network/operators.md#gpunetworkreachability) | [`computeNetworkReachabilityOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-reachability/cpu-network-reachability-operation.ts) |
| `gpu-network` | `CPUNetworkStructureOperation`, `GPUNetworkStructureOperation` | [Domain contract](./gpu-network/expansion.md#directed-components-and-undirected-resilience) | [`computeNetworkStructureOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-structure/cpu-network-structure-operation.ts) |
| `gpu-network` | `CPUNetworkTravelTimePercentilesOperation`, `GPUNetworkTravelTimePercentilesOperation` | [Domain contract](./gpu-network/network-time-geography.md#gpunetworktraveltimepercentiles) | [`computeNetworkTravelTimePercentilesOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-time-geography/cpu-network-travel-time-percentiles-operation.ts) |
| `gpu-network` | `GPUKShortestPathsOperation` | [GPU operation contract](./gpu-network/k-shortest-paths.md#gpukshortestpathsoperation) | [`computeKShortestPathsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/k-shortest-paths/cpu-k-shortest-paths-operation.ts) |
| `gpu-network` | `CPUKShortestPathsOperation` | [CPU operation contract](./gpu-network/k-shortest-paths.md#cpukshortestpathsoperation-and-computekshortestpathsoncpu) | [`computeKShortestPathsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/k-shortest-paths/cpu-k-shortest-paths-operation.ts) |

#### Operation forms: gpu-terrain

Use the [shared lifecycle](./operation-forms-and-cpu-twins.md#choosing-cpu-or-gpu) for transfers and execution. Each qualified row links its domain contract; array links open the exported function’s source signature and precision notes.

| Entry | Exports | Reference | Pure CPU function |
| --- | --- | --- | --- |
| `gpu-terrain` | `CPUTerrainBranchingFlowOperation`, `GPUTerrainBranchingFlowOperation` | [Domain contract](./gpu-terrain/terrain-processing.md#branching-consumers) | [`computeTerrainBranchingFlowOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-terrain/terrain-processing/cpu-terrain-branching-flow-operation.ts) |
| `gpu-terrain` | `CPUTerrainBreachOperation`, `GPUTerrainBreachOperation` | [Domain contract](./gpu-terrain/terrain-processing.md#breaching-and-explicit-burning) | [`computeTerrainBreachOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-terrain/terrain-processing/cpu-terrain-breach-operation.ts) |
| `gpu-terrain` | `CPUTerrainCatchmentSummaryOperation`, `GPUTerrainCatchmentSummaryOperation` | [Domain contract](./gpu-terrain/terrain-processing.md#basin-summaries-and-profiles) | [`computeTerrainCatchmentSummaryOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-terrain/terrain-processing/cpu-terrain-catchment-summary-operation.ts) |
| `gpu-terrain` | `CPUTerrainDepressionHierarchyOperation`, `GPUTerrainDepressionHierarchyOperation` | [Domain contract](./gpu-terrain/terrain-processing.md#depression-hierarchy-and-stage-curves) | [`computeTerrainDepressionHierarchyOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-terrain/terrain-processing/cpu-terrain-depression-hierarchy-operation.ts) |
| `gpu-terrain` | `CPUTerrainFlowDistanceOperation`, `GPUTerrainFlowDistanceOperation` | [Domain contract](./gpu-terrain/terrain-processing.md#hydrology-path-classes) | [`computeTerrainFlowDistanceOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-terrain/hydrology/cpu-terrain-flow-distance-operation.ts) |
| `gpu-terrain` | `CPUTerrainStreamOrderOperation`, `GPUTerrainStreamOrderOperation` | [Domain contract](./gpu-terrain/operators.md#gputerrainstreamorder) | [`computeTerrainStreamOrderOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-terrain/hydrology/cpu-terrain-stream-order-operation.ts) |
| `gpu-terrain` | `CPUTerrainWatershedsOperation`, `GPUTerrainWatershedsOperation` | [Domain contract](./gpu-terrain/operators.md#gputerrainwatersheds) | [`computeTerrainWatershedsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-terrain/hydrology/cpu-terrain-watersheds-operation.ts) |
| `gpu-terrain` | `CPUTerrainFlowOperation`, `GPUTerrainFlowOperation` | [Domain contract](./gpu-terrain/operators.md#gputerrainflow) | [`computeTerrainFlowOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-terrain/hydrology/cpu-terrain-flow-operation.ts) |
| `gpu-terrain` | `CPUProfilePeaksOperation`, `GPUProfilePeaksOperation` | [Domain contract](./gpu-terrain/operators.md#gpuprofilepeaks) | [`computeProfilePeaksOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-terrain/terrain-features/cpu-profile-peaks-operation.ts) |
| `gpu-terrain` | `CPUTerrainPeakProminenceOperation`, `GPUTerrainPeakProminenceOperation` | [Domain contract](./gpu-terrain/operators.md#gputerrainpeakprominence) | [`computeTerrainPeakProminenceOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-terrain/terrain-features/cpu-terrain-peak-prominence-operation.ts) |
| `gpu-terrain` | `CPUSolarPositionOperation`, `GPUSolarPositionOperation` | [Domain contract](./gpu-terrain/operators.md#gpusolarposition) | [`computeSolarPositionOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-terrain/terrain-illumination/cpu-solar-position-operation.ts) |

#### Operation forms: dataframe-analysis

Use the [shared lifecycle](./operation-forms-and-cpu-twins.md#choosing-cpu-or-gpu) for transfers and execution. Each qualified row links its domain contract; array links open the exported function’s source signature and precision notes.

| Entry | Exports | Reference | Pure CPU function |
| --- | --- | --- | --- |
| `dataframe-analysis` | `CPUClassBreaksOperation`, `GPUClassBreaksOperation` | [Domain contract](./gpu-dataframe-analysis.md#gpuclassbreaks) | [`computeClassBreaksOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/dataframe-analysis/column-classification/cpu-class-breaks-operation.ts) |
| `dataframe-analysis` | `CPUColumnQuantilesOperation`, `GPUColumnQuantilesOperation` | [Domain contract](./gpu-dataframe-analysis.md#gpucolumnquantiles) | [`computeColumnQuantilesOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/dataframe-analysis/column-classification/cpu-column-quantiles-operation.ts) |
| `dataframe-analysis` | `CPUInequalityOperation`, `GPUInequalityOperation` | [Domain contract](./gpu-dataframe-analysis.md#gpuinequality) | [`computeInequalityOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/dataframe-analysis/composite-indicators/cpu-inequality-operation.ts) |
| `dataframe-analysis` | `CPUParetoRankingOperation`, `GPUParetoRankingOperation` | [Domain contract](./gpu-dataframe-analysis.md#gpuparetoranking) | [`computeParetoRankingOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/dataframe-analysis/pareto-ranking/cpu-pareto-ranking-operation.ts) |
| `dataframe-analysis` | `CPUVariogramModelFitOperation`, `GPUVariogramModelFitOperation` | [Domain contract](./gpu-dataframe-analysis.md#gpuvariogrammodelfit) | [`computeVariogramModelFitOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/dataframe-analysis/pair-statistics/cpu-variogram-model-fit-operation.ts) |
| `dataframe-analysis` | `CPURipleyEnvelopeOperation`, `GPURipleyEnvelopeOperation` | [Domain contract](./gpu-dataframe-analysis.md#gpuripleyenvelope) | [`computeRipleyEnvelopeOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/dataframe-analysis/pair-statistics/cpu-ripley-envelope-operation.ts) |
| `dataframe-analysis` | `CPUSpaceTimeDiggleTestOperation`, `GPUSpaceTimeDiggleTestOperation` | [Domain contract](./gpu-spatial-analysis/space-time-density-and-k-function.md#diggle-test-of-space-time-interaction-gpuspacetimediggletest) | [`computeSpaceTimeDiggleTestOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/dataframe-analysis/pair-statistics/cpu-space-time-diggle-test-operation.ts) |
| `dataframe-analysis` | `GPUCoregionalizationFitOperation` | [GPU operation contract](./dataframe-analysis/coregionalization-fit.md#gpucoregionalizationfitoperation) | [`computeCoregionalizationFitOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/dataframe-analysis/pair-statistics/cpu-coregionalization-fit-operation.ts) |
| `dataframe-analysis` | `CPUCoregionalizationFitOperation` | [CPU operation contract](./dataframe-analysis/coregionalization-fit.md#cpucoregionalizationfitoperation-and-supplied-kriging-model) | [`computeCoregionalizationFitOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/dataframe-analysis/pair-statistics/cpu-coregionalization-fit-operation.ts) |
| `gpu-spatial-analysis` | `CPUSpatialPanelErrorRandomEffectsMaximumLikelihoodOperation`, `GPUSpatialPanelErrorRandomEffectsMaximumLikelihoodOperation` | [Domain contract](./gpu-spatial-analysis/operators-regression.md#gpuspatialpanelerrorrandomeffectsmaximumlikelihood) | [`computeSpatialPanelErrorRandomEffectsMaximumLikelihoodOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-panel-error/cpu-spatial-panel-error-random-effects-maximum-likelihood-operation.ts) |
| `gpu-spatial-analysis` | `CPUDynamicSpatialPanelRegressionOperation`, `GPUDynamicSpatialPanelRegressionOperation` | [Domain contract](./gpu-spatial-analysis/operators-regression.md#gpudynamicspatialpanelregression) | [`computeDynamicSpatialPanelRegressionOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/dynamic-panel/cpu-dynamic-spatial-panel-regression-operation.ts) |

#### Operation forms: raster-analysis

Use the [shared lifecycle](./operation-forms-and-cpu-twins.md#choosing-cpu-or-gpu) for transfers and execution. Each qualified row links its domain contract; array links open the exported function’s source signature and precision notes.

| Entry | Exports | Reference | Pure CPU function |
| --- | --- | --- | --- |
| `raster-analysis` | `CPUCostDistancePathOperation`, `GPUCostDistancePathOperation` | [Domain contract](./gpu-raster/operations-analysis.md#gpucostdistancepath) | [`computeCostDistancePathOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/cost-distance/cpu-cost-distance-path-operation.ts) |
| `raster-analysis` | `CPURasterWalkingCostOperation`, `GPURasterWalkingCostOperation` | [Domain contract](./gpu-raster/expansion.md#gpurasterwalkingcost-georeference) | [`computeRasterWalkingCostOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/cost-distance/cpu-raster-walking-cost-operation.ts) |
| `raster-analysis` | `CPUCostDistanceOperation`, `GPUCostDistanceOperation` | [Domain contract](./gpu-raster/operations-analysis.md#gpucostdistance) | [`computeCostDistanceOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/cost-distance/cpu-cost-distance-operation.ts) |
| `raster-analysis` | `GPUMPPIControllerOperation` | [GPU operation contract](./gpu-raster/operations-analysis.md#gpumppicontrolleroperation) | — |
| `raster-analysis` | `CPUStreamlinesOperation`, `GPUStreamlinesOperation` | [Domain contract](./gpu-raster/operations-analysis.md#gpustreamlines) | [`computeStreamlinesOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/flow-texture/cpu-streamlines-operation.ts) |
| `raster-analysis` | `CPUIsolinesOperation`, `GPUIsolinesOperation` | [Domain contract](./gpu-raster/operations-analysis.md#gpuisolines) | [`computeIsolinesOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/isolines/cpu-isolines-operation.ts) |
| `raster-analysis` | `CPURasterFractionalZonalDistributionOperation`, `GPURasterFractionalZonalDistributionOperation` | [Domain contract](./gpu-raster/fractional-zonal-distribution.md#gpurasterfractionalzonaldistribution) | [`computeRasterFractionalZonalDistributionOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/raster-zonal-statistics/cpu-raster-fractional-zonal-distribution-operation.ts) |
| `raster-analysis` | `CPURasterFractionalZonalStatisticsOperation`, `GPURasterFractionalZonalStatisticsOperation` | [Domain contract](./gpu-raster/expansion.md#operations-and-contracts) | [`computeRasterFractionalZonalStatisticsOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/raster-zonal-statistics/cpu-raster-fractional-zonal-statistics-operation.ts) |
| `raster-analysis` | `CPURasterRegionGraphOperation`, `GPURasterRegionGraphOperation` | [Domain contract](./gpu-raster/remote-sensing.md#region-adjacency-and-merging-rs08) | [`computeRasterRegionGraphOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/remote-sensing/cpu-raster-region-graph-operation.ts) |
| `raster-analysis` | `CPURPCGeographicToPixelOperation` | [CPU operation contract](./gpu-raster/remote-sensing.md#cpurpcgeographictopixeloperation) | — |
| `raster-analysis` | `CPURPCPixelToGeographicOperation` | [CPU operation contract](./gpu-raster/remote-sensing.md#cpurpcpixeltogeographicoperation) | — |
| `raster-analysis` | `CPUInstanceDeduplicationOperation`, `GPUInstanceDeduplicationOperation` | [Domain contract](./gpu-raster/raster-patches.md#gpuinstancededuplication) | [`computeBoxInstanceDeduplicationOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/instance-deduplication/cpu-instance-deduplication-operation.ts) |
| `raster-analysis` | `CPURasterGeometricMedianCompositeOperation`, `GPURasterGeometricMedianCompositeOperation` | [Domain contract](./gpu-raster/raster-time-series.md#gpurastergeometricmediancomposite) | [`computeRasterGeometricMedianCompositeOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/raster-time-series/cpu-raster-geometric-median-composite-operation.ts) |
| `raster-analysis` | `CPURasterMedoidCompositeOperation`, `GPURasterMedoidCompositeOperation` | [Domain contract](./gpu-raster/raster-time-series.md#gpurastermedoidcomposite) | [`computeRasterMedoidCompositeOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/raster-time-series/cpu-raster-medoid-composite-operation.ts) |
| `raster-analysis` | `CPURasterWatershedSegmentationOperation`, `GPURasterWatershedSegmentationOperation` | [Domain contract](./gpu-raster/expansion.md#watershed-methods) | [`computeRasterWatershedSegmentationOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/raster-watershed/cpu-raster-watershed-segmentation-operation.ts) |
| `raster-analysis` | `GPURasterReconstructionOperation`, `CPURasterReconstructionOperation` | [Domain contract](./gpu-raster/expansion.md#operations-and-contracts) | [`computeRasterReconstructionOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/raster-morphology/cpu-raster-reconstruction-operation.ts) |
| `raster-analysis` | `GPURasterFillHolesOperation`, `CPURasterFillHolesOperation` | [Domain contract](./gpu-raster/expansion.md#operations-and-contracts) | [`computeRasterFillHolesOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/raster-morphology/cpu-raster-fill-holes-operation.ts) |
| `raster-analysis` | `GPURasterEmbeddingChangeClassifierOperation` | [Domain contract](./gpu-raster/raster-embeddings.md#gpurasterembeddingchangeclassifieroperation) | |
| `raster-analysis` | `GPUPointAttributeSampleOperation` | [GPU operation contract](./gpu-raster/point-attribute-sample.md#gpupointattributesampleoperation) | — |
| `raster-analysis` | `GPUCrossViewPointQueryOperation` | [GPU operation contract](./gpu-raster/cross-view-point-query.md#gpucrossviewpointqueryoperation) | — |
| `raster-analysis` | `GPUDepthUnprojectionOperation` | [GPU operation contract](./gpu-raster/depth-unprojection.md#gpudepthunprojectionoperation) | — |
| `raster-analysis` | `GPUDepthReprojectionOperation` | [GPU operation contract](./gpu-raster/depth-reprojection.md#gpudepthreprojectionoperation) | — |

For track association scores from host frame records, see the [HOTA input and scoring contract](./gpu-raster/perception-metrics.md#computeperceptionhotaoncpu) and the exported [`computePerceptionHOTAOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/perception-metrics/perception-hota.ts).

#### Operation forms: pointcloud-analysis

| Entry | Exports | Reference | Pure CPU function |
| --- | --- | --- | --- |
| `pointcloud-analysis` | `GPUPointCloudPlaneSegmentationOperation` | [GPU operation contract](./pointcloud-analysis.md#gpupointcloudplanesegmentationoperation) | — |
| `pointcloud-analysis` | `GPUPointCloudSurfacesOperation` | [Domain contract](./pointcloud-analysis.md#gpupointcloudsurfacesoperation) | |
| `pointcloud-analysis` | `GPUObjectRelationsOperation` | [GPU operation contract](./pointcloud-analysis/object-relations.md#gpuobjectrelationsoperation) | — |
| `pointcloud-analysis` | `GPUObjectTracks3DOperation` | [GPU operation contract](./pointcloud-analysis/object-tracks-3d.md#gpuobjecttracks3doperation) | — |

#### Operation forms: geospatial-analysis

| Entry | Exports | Reference | Pure CPU function |
| --- | --- | --- | --- |
| `geospatial-analysis` | `CPUS2CoveringMinimizationOperation` | [CPU inputs, outputs and limits](./geospatial.md#cpus2coveringminimizationoperation) | [`computeS2CoveringMinimizationOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/geospatial-analysis/s2-adaptive/cpu-s2-covering-minimization-operation.ts) |
| `geospatial-analysis` | `GPUS2CoveringMinimizationOperation` | [Named graph values](./geospatial.md#gpus2coveringminimizationoperation) | [`computeS2CoveringMinimizationOnCPU`](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/geospatial-analysis/s2-adaptive/cpu-s2-covering-minimization-operation.ts) |

## Find an operation

Start with [Selected spatial operator families](./gpu-spatial-analysis/operators.md) for a short
overview, the [tool cross-reference](./gpu-spatial-analysis-cross-reference.md) for GIS names,
or the complete [spatial export index by domain](#spatial-export-index).
The selected family table is not the complete export inventory.

### Choose by question

Every spatial identity below is imported from `@luma-contributors/analysis/gpu-spatial-analysis`.
Other owners are printed explicitly. Choose the row matching your inputs and desired result.

| Question | Qualified export and decision | Contract |
| --- | --- | --- |
| Which points fall in which polygon? | `GPUPointInPolygonJoin` chooses one owning polygon per point; `GPUSpatialPredicateJoin` with `predicate: 'coveredBy'` returns every boundary-inclusive pair. | [Read contract](./gpu-spatial-analysis-cross-reference.md#all-matches-or-one-coverage-zone) |
| Drive-time areas? | `@luma-contributors/analysis/gpu-network`: `GPUNetworkIsochrones` starts from road travel costs; independent point snapping is a separate input step. | [Read contract](./gpu-network/operators.md#gpunetworkisochrones) |
| Hot spots over time? | `GPUEmergingHotSpots` consumes an existing time cube; `addSpaceTimeHotSpotsRecipe` constructs the cube first. | [Read contract](./gpu-spatial-analysis/operators-statistics.md#gpuemerginghotspots) |
| Smooth rates for small populations? | `GPUEmpiricalBayesRates({clampPriorVariance: false})` pools all rows for PySAL parity; read `output.smoothedRates`. `GPUSpatialEmpiricalBayesRates` uses neighborhoods; the spatial form always clamps its local prior variance and has no such option. | [Read contract](./gpu-spatial-analysis/operators-statistics.md#gpuempiricalbayesrates) |
| Viewshed? | `@luma-contributors/analysis/gpu-terrain`: `GPUTerrainViewshed` handles one observer; cumulative visibility combines observers. | [Read contract](./gpu-terrain/operators.md#gputerrainviewshed) |
| Fill holes in a raster? | `@luma-contributors/analysis/raster-analysis`: `GPURasterFillHoles` fills enclosed binary background; `GPURasterFillNoData` interpolates missing measurements. | [Read contract](./gpu-raster/expansion.md#operations-and-contracts) |
| Analyze a Gaussian splat scene? | `@luma-contributors/analysis/splat-analysis` measures depth, elevation, visibility and Gaussian shape and extracts geometry from decoded 3D splats. | [Read contract](./splat-analysis.md) |
| Extract point-cloud ground? | `@luma-contributors/analysis/pointcloud-analysis`: compare `GPUPointCloudGround` with morphological `GPUPointCloudSMRF`; retain neighborhood loss status. | [Read contract](./pointcloud-analysis.md) |
| Filter outliers across point-cloud partitions? | `@luma-contributors/analysis/pointcloud-analysis` pools owned-row moments once and broadcasts the same cutoff and support certificate to every `GPUPointCloudStatisticalFilter`. | [Read contract](./pointcloud-analysis.md#partitioned-statistical-outlier-filtering) |
| Snap GPS traces to roads? | `@luma-contributors/analysis/gpu-network`: `GPUMapMatching` uses ordered tracks; `GPUNetworkSnapping` locates independent points. | [Read contract](./gpu-network/operators.md#gpumapmatching) |
| Where has vegetation declined? | `@luma.gl/graph/gpu-raster`: `GPURasterNDVI` is an upstream image index. Use temporal change monitoring for a trend; one index image does not establish decline. | [Read contract](./gpu-raster/raster-change-monitoring.md) |
| How high above drainage? | `@luma-contributors/analysis/gpu-terrain`: `GPUTerrainHeightAboveDrainage` follows downstream flow, rather than Euclidean nearest-stream distance. | [Read contract](./gpu-terrain/height-above-drainage.md) |
| Find an alternative route? | `@luma-contributors/analysis/gpu-network`: `GPUAlternativeRoutes` returns edge-distinct simple paths; inspect `complete` and distinguish explicit budgets from omitted CPU budgets. | [Read contract](./gpu-network/alternative-routes.md) |
| Compare two tracks? | `GPUTrackSimilarity` measures supplied pairs; `GPUTrackSimilaritySearch` searches candidate tracks with pruning. | [Read contract](./gpu-spatial-analysis/track-similarity-measures.md#lower-bounds-and-pruned-search) |
| Find a change point? | `GPUPettittTest` tests a single change; `GPULocationChangePoints` partitions each location series into multiple segments. | [Read contract](./gpu-spatial-analysis/change-points-and-expectation-based-scan.md#pettitt-test-gpupettitttest) |
| Summarize land cover by polygon? | `@luma-contributors/analysis/raster-analysis`: `GPURasterFractionalCategoricalStatistics` distinguishes observed class area from missing area. | [Read contract](./gpu-raster/fractional-categorical-statistics.md) |
| Find similar pixels? | `@luma-contributors/analysis/raster-analysis`: `GPURasterEmbeddingNearestPixels` searches embedding vectors and reports missing matches. | [Read contract](./gpu-raster/raster-embeddings.md) |

### Spatial export index

Browse spatial contributors and recipes by the domain of their primary catalog capability.
Each row gives the entry point, contract and input or calculation that distinguishes the export.
The tables are checked against the public spatial barrel. Graph operation wrappers appear in
the operation forms reference above.

#### Density and interpolation

| Entry | Exports | Reference | Input or calculation |
| --- | --- | --- | --- |
| `gpu-spatial-analysis` | `GPUAdaptiveBandwidthKernelDensity` | [Contract](./gpu-spatial-analysis/colocation-category-dependence-adaptive-density.md#gpuadaptivebandwidthkerneldensity) | Adaptive-bandwidth (variable-kernel) density estimate on a raster: the bandwidth of each point is wider where the data are sparse and narrower where they are dense. |
| `gpu-spatial-analysis` | `GPUAreaOfApplicability` | [Contract](./gpu-spatial-analysis/spatial-validation-advanced.md#area-of-applicability) | Dissimilarity index and area of applicability (Meyer and Pebesma 2021, "Predicting into unknown space? Estimating the area of applicability of spatial prediction models", Methods in Ecology and Evolution 12(9); definition of the R package CAST 1.2.0). |
| `gpu-spatial-analysis` | `GPUConditionalGaussianSimulation` | [Contract](./gpu-spatial-analysis/interpolation-expansion.md#gpuconditionalgaussiansimulation-conditional-gaussian-simulation) | Exact dense conditioning for at most 4096 observation and query rows combined. |
| `gpu-spatial-analysis` | `GPUConformalPredictionIntervals` | [Contract](./gpu-spatial-analysis/spatial-validation-advanced.md#gpuconformalpredictionintervals) | Split-conformal and CV+ prediction intervals (Vovk et al. |
| `gpu-spatial-analysis` | `GPUEnsembleScores` | [Contract](./gpu-spatial-analysis/scoring-rules.md#gpuensemblescores) | Proper scoring rules of an ensemble forecast (for example conditional simulations) against an observed field: the continuous ranked probability score per site, the energy score and the variogram score of the whole field. |
| `gpu-spatial-analysis` | `GPUFocalStatistics` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpufocalstatistics) | Computes moving-window statistics over a float32 raster: mean, sum, min, max, range, population standard deviation, and the count of valid cells. |
| `gpu-spatial-analysis` | `GPUGaussianPredictiveScores` | [Contract](./gpu-spatial-analysis/scoring-rules.md#gpugaussianpredictivescores) | Gaussian predictive scores with required CRPS and optional negative log density, threshold-event Brier score and central prediction-interval score. |
| `gpu-spatial-analysis` | `GPUGaussianRandomField` | [Contract](./gpu-spatial-analysis/gaussian-random-field.md#gpugaussianrandomfield) | Stationary isotropic Gaussian fields in a native planar frame, without CPU readback. |
| `gpu-spatial-analysis` | `GPUGeoConformalPredictionIntervals` | [Contract](./gpu-spatial-analysis/spatial-validation-advanced.md#gpugeoconformalpredictionintervals) | Spatially weighted (localized) split-conformal intervals, the GeoConformal prediction of Lou, Luo and Meng (2024) built on weighted conformal prediction (Tibshirani, Barber, Candes and Ramdas 2019). |
| `gpu-spatial-analysis` | `GPUIndicatorKriging` | [Contract](./gpu-spatial-analysis/operators-density.md#gpuindicatorkriging) | Ordinary local indicator kriging for declared planar thresholds, with raw and bounded isotonic cumulative estimates and per-lane validity. |
| `gpu-spatial-analysis` | `GPUInverseDistanceWeighting` | [Contract](./gpu-spatial-analysis/operators-density.md#gpuinversedistanceweighting) | Interpolates scattered samples onto a raster with inverse distance weighting, `w = 1 / d^p` (Shepard 1968), or with the optional `'modified-shepard'` taper `w = ((R - d)+ / (R d))^p` (Franke and Nielson 1980), where `R` is the search radius. |
| `gpu-spatial-analysis` | `GPUKernelDensity` | [Contract](./gpu-spatial-analysis/operators-density.md#gpukerneldensity) | Planar kernel density estimate on a raster, with the bandwidth in ground units. |
| `gpu-spatial-analysis` | `GPUKriging` | [Contract](./gpu-spatial-analysis/operators-density.md#gpukriging) | Local ordinary kriging on a raster: for every output cell the `k` nearest samples within the search radius form a `(k + 1) x (k + 1)` ordinary kriging system under a fitted variogram model, solved in the invocation by Gaussian elimination with partial pivoting (Cressie 1993, eq. 3.2.12 to 3.2.16). |
| `gpu-spatial-analysis` | `GPUKrigingMutualInformation` | [Contract](./gpu-spatial-analysis/operators-density.md#gpukrigingmutualinformation) | Scores prospective measurements in nats and greedily selects sites by conditional Gaussian mutual information with latent prediction targets. |
| `gpu-spatial-analysis` | `GPUKrigingVarianceReduction` | [Contract](./gpu-spatial-analysis/operators-density.md#gpukrigingvariancereduction) | Scores prospective measurement sites by the reduction in summed latent simple-kriging variance and greedily selects a budgeted sequence. |
| `gpu-spatial-analysis` | `GPULineDensity` | [Contract](./gpu-spatial-analysis/operators-density.md#gpulinedensity) | Line length per grid cell, and that length divided by the cell area (QGIS "Sum line lengths" per grid cell, PostGIS `ST_Length(ST_Intersection(line, cell))` summed). This is not the QGIS or ArcGIS "Line density" tool, which spreads each line over a circular search radius. |
| `gpu-spatial-analysis` | `GPULineLengthPerPolygon` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpulinelengthperpolygon) | Total line length inside each polygon (QGIS "Sum line lengths", PostGIS `sum(ST_Length(ST_Intersection(line, polygon)))` per polygon), optionally weighted by a per-line value, plus the number of segments that contribute. |
| `gpu-spatial-analysis` | `GPULocalKriging` | [Contract](./gpu-spatial-analysis/operators-density.md#gpulocalkriging) | Local covariance kriging with equilibrated partial-pivot bounded solves. |
| `gpu-spatial-analysis` | `GPULocalRBF` | [Contract](./gpu-spatial-analysis/interpolation-expansion.md#gpulocalrbf-local-radial-basis-interpolation) | One GPU augmented kernel/polynomial solve per query. |
| `gpu-spatial-analysis` | `GPUGlobalRBF` | [Contract](./gpu-spatial-analysis/interpolation-expansion.md#gpuglobalrbf-global-radial-basis-interpolation) | 1024 allocated samples and 128 PCG iterations. Iteration-limited fits publish the last iterate. |
| `gpu-spatial-analysis` | `GPUGlobalKriging` | [Contract](./gpu-spatial-analysis/interpolation-expansion.md#gpuglobalkriging-indexed-global-covariance-kriging) | Indexed planar spherical covariance with a supplied or fitted constant mean, up to 2,048 sample rows, 4,096 query rows, 131,072 directed candidates per relation and 128 PCG iterations per solve. |
| `gpu-spatial-analysis` | `GPUNaturalNeighbor` | [Contract](./gpu-spatial-analysis/interpolation-expansion.md#gpunaturalneighbor-natural-neighbors) | Computes true stolen-Voronoi-area coordinates, independently of triangulation implementation. |
| `gpu-spatial-analysis` | `GPUTINGrid` | [Contract](./gpu-spatial-analysis/interpolation-expansion.md#gputingrid) | Samples a resident planar Delaunay TIN into a row-major raster band with a hull validity mask and scalar loss status. |
| `gpu-spatial-analysis` | `GPUPointDensity` | [Contract](./gpu-spatial-analysis/operators-density.md#gpupointdensity) | Bins points into a square or hexagonal grid and writes per-cell count, sum, mean, a heatmap field, its extent and histogram, and an optional `r32float` texture, all on the GPU. |
| `gpu-spatial-analysis` | `GPUProgressiveDensity` | [Contract](./gpu-spatial-analysis/operators-density.md#gpuprogressivedensity) | Refines cellwise census bounds for rectangular counts and bounded integer sums using the declared unseen rows and per-row cap. |
| `gpu-spatial-analysis` | `GPUSinkhornDivergence` | [Contract](./gpu-spatial-analysis/sinkhorn-divergence.md#gpusinkhorndivergence) | Sinkhorn divergence between two spatial distributions on the same grid (Genevay et al. |
| `gpu-spatial-analysis` | `GPUSpaceTimeKernelDensity` | [Contract](./gpu-spatial-analysis/space-time-density-and-k-function.md#space-time-kernel-density-gpuspacetimekerneldensity) | Space-time kernel density on a voxel cube with a fixed product kernel (sparr 2.3-16 `spattemp.density`, Fernando and Hazelton 2014; fixed bandwidths). |
| `gpu-spatial-analysis` | `GPUSpaceTimeKriging` | [Contract](./gpu-spatial-analysis/operators-density.md#gpuspacetimekriging) | Local space-time kriging with one neighbor search per query, over a per-frame covariance from `SpaceTimeVariogramModel` (the gstat definitions, plus Gneiting). |
| `gpu-spatial-analysis` | `GPUSpaceTimeRelativeRisk` | [Contract](./gpu-spatial-analysis/space-time-density-and-k-function.md#space-time-relative-risk-gpuspacetimerelativerisk) | Compares case and control space-time kernel densities on shared windows, bandwidths and grid support. Probability normalization compares relative distributions; intensity normalization retains population mass. |
| `gpu-spatial-analysis` | `GPUStudyWindowPreparation` | [Contract](./gpu-spatial-analysis/operators-density.md#gpustudywindowpreparation) | Prepares one polygon or multipolygon study window: oriented edges with the interior on the left, area, perimeter, finite-vertex bounds, edge slabs and a compact row-major sampling grid. Consumers accept this handle as `studyWindow`; add it to their graph first. |
| `gpu-spatial-analysis` | `GPUVecchiaFisherScoring` | [Contract](./gpu-spatial-analysis/vecchia-likelihood.md#gpuvecchiafisherscoring) | One Fisher scoring evaluation of a Vecchia likelihood (Guinness 2019): the log-likelihood, its score with respect to `theta = (log sill, log effective range, log nugget)` and the expected information. |
| `gpu-spatial-analysis` | `GPUVecchiaLogLikelihood` | [Contract](./gpu-spatial-analysis/vecchia-likelihood.md#gpuvecchialoglikelihood) | Log-likelihood of a zero-mean Gaussian process under the Vecchia approximation (Vecchia 1988; Datta et al. 2016): `log L = sum_i -1/2 [log 2 pi + log d_i + r_i^2 / d_i]`, where `d_i` and the mean of `r_i = y_i - mean_i` are the kriging conditional variance and mean of site `i` given its earlier conditioning set. |
| `gpu-spatial-analysis` | `GPUVecchiaSpaceTimeLogLikelihood` | [Contract](./gpu-spatial-analysis/vecchia-likelihood.md#gpuvecchiaspacetimeloglikelihood) | Space-time Vecchia log-likelihood over caller-ordered conditioning sets, with the per-frame `SpaceTimeVariogramModel` covariance of `GPUSpaceTimeKriging`. |

#### Discrete global grids

| Entry | Exports | Reference | Input or calculation |
| --- | --- | --- | --- |
| `gpu-spatial-analysis` | `GPUCellAggregation` | [Contract](./gpu-spatial-analysis/operators-cells.md#gpucellaggregation-gpucellrollup-gpucellpyramid-and-gpucelllevelselection) | Bins rows into discrete global grid cells and aggregates them per cell into a compact, sorted, capacity-bounded cell table. |
| `gpu-spatial-analysis` | `GPUCellCompaction` | [Contract](./gpu-spatial-analysis/operators-cells.md#gpucelltopology-and-gpucellcompaction) | Compacts a cell set into its minimal mixed-resolution cover, or expands a mixed-resolution set to one resolution (Quadbin, H3 and S2). |
| `gpu-spatial-analysis` | `GPUCellCover` | [Contract](./gpu-spatial-analysis/operators-cells.md#gpucellcover) | Polyfills polygon features with Quadbin, H3 or S2 cells. |
| `gpu-spatial-analysis` | `GPUCellGeometry` | [Contract](./gpu-spatial-analysis/operators-cells.md#gpupointtocell-and-gpucellgeometry) | Decodes 64-bit cell keys to centers and boundary polygons in longitude/latitude degrees. |
| `gpu-spatial-analysis` | `GPUCellGridPath` | [Contract](./gpu-spatial-analysis/operators-cells.md#gpucellgridpath-and-gpucellmeasures) | Grid distances and paths for H3, Quadbin and S2 cell pairs. |
| `gpu-spatial-analysis` | `GPUCellLevelSelection` | [Contract](./gpu-spatial-analysis/operators-cells.md#gpucellaggregation-gpucellrollup-gpucellpyramid-and-gpucelllevelselection) | Publishes the active pyramid level's count, first row and indirect draw arguments from a per-frame level index, so a layer switches levels by rewriting one `uint32` without rebuilding or re-running the pyramid. Put it in a small per-frame graph next to the draw. |
| `gpu-spatial-analysis` | `GPUCellMeasures` | [Contract](./gpu-spatial-analysis/operators-cells.md#gpucellgridpath-and-gpucellmeasures) | Spherical area, perimeter, edge lengths and pentagon flag of H3, S2 and Quadbin cells. |
| `gpu-spatial-analysis` | `GPUCellPyramid` | [Contract](./gpu-spatial-analysis/operators-cells.md#gpucellaggregation-gpucellrollup-gpucellpyramid-and-gpucelllevelselection) | Builds a zoom pyramid of cell tables: aggregates rows once at the finest level, then rolls each level up into the next coarser one without re-reading the rows. Accepts chunked input rows with matching chunk boundaries, as documented by ; level tables remain single packed outputs. |
| `gpu-spatial-analysis` | `GPUCellRollup` | [Contract](./gpu-spatial-analysis/operators-cells.md#gpucellaggregation-gpucellrollup-gpucellpyramid-and-gpucelllevelselection) | Rolls a sorted cell table up to a coarser resolution without re-reading the source rows. |
| `gpu-spatial-analysis` | `GPUCellSetOutline` | [Contract](./gpu-spatial-analysis/operators-cells.md#gpucellsetoutline) | Boundary edges of a set of H3, S2 or Quadbin cells, the `cellsToMultiPolygon` outline without ring assembly. |
| `gpu-spatial-analysis` | `GPUCellTableCompare` | [Contract](./gpu-spatial-analysis/operators-cells.md#gpucelltablecompare) | Outer-join diff of two sorted cell tables (period-over-period or A-versus-B compare maps). |
| `gpu-spatial-analysis` | `GPUCellTopology` | [Contract](./gpu-spatial-analysis/operators-cells.md#gpucelltopology-and-gpucellcompaction) | Per-cell fixed fan-out topology of Quadbin, H3 and S2 cells: `gridDisk`, `gridDiskDistances`, `gridRing`, `cellToParent` and `cellToChildren`. |
| `gpu-spatial-analysis` | `GPUCellWeights` | [Contract](./gpu-spatial-analysis/operators-weights.md#gpucellweights) | Builds induced H3 disk adjacency with shared CSR for spatial weights and unit-hop routing. |
| `gpu-spatial-analysis` | `GPUH3CellIdentities` | [Contract](./gpu-spatial-analysis/operators-cells.md#cell-system-support) | Exact integer H3 directed edge and canonical vertex identities, including pentagons and faces. |
| `gpu-spatial-analysis` | `GPUH3ToRaster` | [Contract](./gpu-spatial-analysis/operators-cells.md#gpuh3toraster) | Burns intensive values and original H3 row ownership at target pixel centers in a shared projected CRS. |
| `gpu-spatial-analysis` | `GPUHealpixCellAggregation` | [Contract](./gpu-spatial-analysis/healpix-cells-dggs-json.md#aggregation-gpuhealpixcellaggregation) | Aggregates points that `GPUHealpixPointToCell` keyed into HEALPix cells: the distinct cells in key order with `rowCount` and optional `sum`, `minimum` and `maximum` of `values` per cell. |
| `gpu-spatial-analysis` | `GPUHealpixPointToCell` | [Contract](./gpu-spatial-analysis/healpix-cells-dggs-json.md#point-to-cell-gpuhealpixpointtocell) | Converts longitude/latitude points to HEALPix nested cell keys (RTS-08), one row per row, with the same output layout as `GPUPointToCell` (little-endian `(low, high)` words and an optional validity flag; masked and non-finite rows get the zero key). |
| `gpu-spatial-analysis` | `GPUPointToCell` | [Contract](./gpu-spatial-analysis/operators-cells.md#gpupointtocell-and-gpucellgeometry) | Converts longitude/latitude points to 64-bit discrete global grid cell keys, one row per row. |
| `gpu-spatial-analysis` | `GPURasterToH3` | [Contract](./gpu-spatial-analysis/operators-cells.md#gpurastertoh3) | Publishes projected fractional means and support areas or designated center samples in original H3 row order. |
| `gpu-spatial-analysis` | `GPUS2CapCovering` | [Contract](./gpu-spatial-analysis/global-coordinates.md#s2-identity-measurement-and-covers) | Bounded uniform-level spherical-cap covering. The `'uniform'` enumeration is the reference tier for levels up to 8; `refinement: 'level-synchronous'` refines from the six face cells and is parallel over frontier cells. No host readback or hidden refinement scheduler. |
| `gpu-spatial-analysis` | `GPUS2CellHierarchy` | [Contract](./gpu-spatial-analysis/global-coordinates.md#s2-identity-measurement-and-covers) | Exact S2 integer hierarchy at all 31 levels, including mixed-level input batches. |
| `gpu-spatial-analysis` | `GPUS2CellMeasures` | [Contract](./gpu-spatial-analysis/global-coordinates.md#s2-identity-measurement-and-covers) | S2 spherical cell measurements at levels 0–30 using cancellation-free local increments. Per-frame: cells contents. Compile-time: precision, row count and view layouts. With precision 'double-single', uses the published double-single module for projection and local increments. |
| `gpu-spatial-analysis` | `GPUS2PolygonCovering` | [Contract](./gpu-spatial-analysis/global-coordinates.md#adaptive-polygon-covers) | Adaptive mixed-level S2 interior/exterior cover of one polygon, in a bounded GPU traversal. |
| `gpu-spatial-analysis` | `GPUSphericalArcOverlay` | [Contract](./gpu-spatial-analysis/global-coordinates.md#general-spherical-topology) | Bounded reference spherical arc arrangement and ring assembly, including non-hemisphere regions. |
| `gpu-spatial-analysis` | `GPUSphericalConvexContains` | [Contract](./gpu-spatial-analysis/global-coordinates.md#convex-spherical-geometry-and-overlap-weights) | Convex spherical containment with explicit boundary and complement semantics. |
| `gpu-spatial-analysis` | `GPUSphericalConvexIntersection` | [Contract](./gpu-spatial-analysis/global-coordinates.md#convex-spherical-geometry-and-overlap-weights) | Intersection of paired convex spherical polygons contained strictly in an open hemisphere. |
| `gpu-spatial-analysis` | `GPUSphericalPolygonContains` | [Contract](./gpu-spatial-analysis/global-coordinates.md#general-spherical-topology) | Nonconvex spherical winding containment with holes and explicit complementary-region semantics. |
| `gpu-spatial-analysis` | `GPUSphericalPolygonOverlay` | [Contract](./gpu-spatial-analysis/global-coordinates.md#general-spherical-topology) | General nonconvex shell/hole Boolean overlay in a supplied spherical hemisphere chart. |

#### Geometry

| Entry | Exports | Reference | Input or calculation |
| --- | --- | --- | --- |
| `gpu-spatial-analysis` | `GPUAbsolutePoseConsensus` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpuabsoluteposeconsensus) | Fits a world-to-camera pose or a rigid transform from paired observations with outliers. |
| `gpu-spatial-analysis` | `GPUAffineTransform` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpuaffinetransform-gpugeometryorientation-and-gpugeometrycleanup) | Applies 2D affine transforms to many features at once on the GPU (`shapely.affinity.affine_transform`, `translate`, `scale`, `rotate`, `skew`; PostGIS `ST_Affine`, `ST_Translate`, `ST_Scale`, `ST_Rotate`). |
| `gpu-spatial-analysis` | `GPUAntimeridianLineCut` | [Contract](./gpu-spatial-analysis/operators-lines.md#gpuantimeridianlinecut) | Cuts packed longitude/latitude lines at the antimeridian and preserves input line rows. |
| `gpu-spatial-analysis` | `GPUBinaryExtentAgreement` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpubinaryextentagreement) | Computes critical success index and frequency bias for a selected class from four certified binary confusion cells. |
| `gpu-spatial-analysis` | `GPUCanonicalGeometryEquality` | [Contract](./gpu-geometry-refinement.md#gpu-geometry-refinement) | Structural equality of normalized geometry trees, including nested empty collections. |
| `gpu-spatial-analysis` | `GPUCanonicalPolygonEquality` | [Contract](./gpu-geometry-refinement.md#gpu-geometry-refinement) | Structural coordinate equality for GPUNormalizePolygons outputs, without hashing. |
| `gpu-spatial-analysis` | `GPUCartogramQualityReport` | [Contract](./gpu-spatial-analysis/gpu-cartogram-quality-report.md#gpucartogramqualityreport) | Reports area, shape and position errors and transverse crossings for paired planar regions. |
| `gpu-spatial-analysis` | `GPUConcaveHull` | [Contract](./gpu-raster/expansion.md#operations-and-contracts) | Planar alpha-complex hull: retain triangles whose circumradius does not exceed the requested radius, then expose their oriented boundary. |
| `gpu-spatial-analysis` | `GPUConstrainedDelaunayTriangulation` | [Contract](./gpu-raster/expansion.md#operations-and-contracts) | Triangulates polygon shells/holes, then performs bounded Lawson flips of shared interior edges. |
| `gpu-spatial-analysis` | `GPUConvexStraightSkeleton` | [Contract](./gpu-geometry-refinement.md#gpu-geometry-refinement) | Vector wavefront prototype for independent strictly convex polygons. |
| `gpu-spatial-analysis` | `GPUDelaunayTessellation` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpudelaunaytessellation-and-gpuvoronoidiagram) | Builds a planar Delaunay triangulation on the GPU by parallel insertion and flipping. |
| `gpu-spatial-analysis` | `GPUDorlingCartogram` | [Contract](./gpu-spatial-analysis/gpu-dorling-cartogram.md#gpudorlingcartogram) | Planar Dorling circle relaxation, indexed by default above the named cut-over. |
| `gpu-spatial-analysis` | `GPUFeatureConflation` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpufeatureconflation) | Scores planar polygon candidates, selects mutual-best matches, and reports changes and overlap components on both sides. |
| `gpu-spatial-analysis` | `GPUFeatureDisplacement` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpufeaturedisplacement) | Separates conflicting planar point symbols within a per-feature movement cap and reports unresolved pairs. |
| `gpu-spatial-analysis` | `GPUFiniteSizeLyapunovExponent` | [Contract](./gpu-spatial-analysis/finite-size-lyapunov.md#gpufinitesizelyapunovexponent) | Measures first-passage separation rates at a prescribed scale for planar seeds. |
| `gpu-spatial-analysis` | `GPUFlowCartogram` | [Contract](./gpu-spatial-analysis/gpu-flow-cartogram.md#gpuflowcartogram) | Shared planar flow that deforms polygon areas toward target weights and publishes raster displacement. |
| `gpu-spatial-analysis` | `GPUFootprintRegularization` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpufootprintregularization) | Squares near-orthogonal planar footprints within caller tolerances and keeps rejected geometry and source IDs. |
| `gpu-spatial-analysis` | `GPUTransportMorph` | [Contract](./gpu-spatial-analysis/sinkhorn-divergence.md#gputransportmorph) | Displaces weighted points or raster mass along a transport coupling and publishes barycentric maps and mass diagnostics. |
| `gpu-spatial-analysis` | `GPUDotDensity` | [Contract](./gpu-spatial-analysis/operators-density.md#gpudotdensity-and-gpurandompointsinpolygon) | Dasymetric dot-density map: places `value * dotsPerUnit` random dots inside each polygon, per category, without flicker when the dot value changes with zoom. |
| `gpu-spatial-analysis` | `GPUGeodesicDestination` | [Contract](./gpu-spatial-analysis/geodesic-precision.md#gpugeodesicdestination) | Destination points from origins, bearings and distances (turf `destination`, PostGIS `ST_Project`), for example range rings, sector wedges or projected vessel positions. |
| `gpu-spatial-analysis` | `GPUGeodesicPairs` | [Contract](./gpu-spatial-analysis/geodesic-precision.md#gpugeodesicpairs) | Geodesic distance, initial and final bearing, and midpoint between many origin/target pairs (turf `distance`, `bearing`, `midpoint`; PostGIS `ST_Distance(geography)`, `ST_Azimuth`). |
| `gpu-spatial-analysis` | `GPUGeographicDistribution` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpugeographicdistribution) | Geographic distribution statistics (the ArcGIS "Measuring Geographic Distributions" family) for planar points, per group or per masked selection, deterministic on the GPU. |
| `gpu-spatial-analysis` | `GPUGeometryCleanup` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpuaffinetransform-gpugeometryorientation-and-gpugeometrycleanup) | Snaps coordinates to a grid and removes repeated line or polygon vertices on the GPU (`shapely.set_precision(mode='pointwise')`, `shapely.remove_repeated_points`, PostGIS `ST_SnapToGrid`, `ST_RemoveRepeatedPoints`). |
| `gpu-spatial-analysis` | `GPUGeometryMeasures` | [Contract](./gpu-spatial-analysis/operators-lines.md#gpugeometrymeasures-gpugeodesicpairs-and-gpugeodesicdestination) | Measures each line or polygon feature, optionally grouped: length or perimeter, area, centroid, bounds and vertex count. Choose the spatial context and coordinate model before interpreting units. |
| `gpu-spatial-analysis` | `GPUGeometryOrientation` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpuaffinetransform-gpugeometryorientation-and-gpugeometrycleanup) | Reverses rings or orients polygons on the GPU (`shapely.reverse`, `shapely.orient_polygons`, PostGIS `ST_Reverse`, `ST_ForcePolygonCW`, `ST_ForcePolygonCCW`). |
| `gpu-spatial-analysis` | `GPUGeometryQuantization` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpugeometryquantization) | Compresses and decodes planar geometry at multiple levels and measures boundary, area and length error. |
| `gpu-spatial-analysis` | `GPUGreatCircleArcs` | [Contract](./gpu-spatial-analysis/operators-lines.md#gpulinesegmentize-gpugreatcirclearcs-gpulinesmooth-and-gpulinechunk) | Tessellates great-circle arcs between many origin/destination pairs on the GPU (turf `greatCircle`, the CPU step behind flow maps drawn with `PathLayer`). |
| `gpu-spatial-analysis` | `GPUGridGenerator` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpugridgenerator) | Generates square, hexagon, triangle and point grids from an origin and a cell size (turf `squareGrid`, `hexGrid`, `triangleGrid`, `pointGrid`; QGIS "Create grid"; GeoPandas `make_grid`), the "fishnet then join" half of areal aggregation. |
| `gpu-spatial-analysis` | `GPUGroupConcaveHull` | [Contract](./gpu-raster/expansion.md#group-outlines-and-recipes) | Independent alpha complexes for GPU-resident labels. |
| `gpu-spatial-analysis` | `GPULabelConflictGraph` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpulabelconflictgraph) | Finds strictly overlapping label boxes from different features and publishes bounded pairs, degrees and symmetric adjacency. |
| `gpu-spatial-analysis` | `GPULabelPoint` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpulabelpoint) | Pole of inaccessibility (the point of a polygon farthest from its boundary) for many polygons at once, the label anchor of Mapbox `polylabel` and `turf pointOnFeature`-style labeling. |
| `gpu-spatial-analysis` | `GPULinearReferencing` | [Contract](./gpu-spatial-analysis/operators-lines.md#gpulinearreferencing-and-gpulinelocate) | Snaps point queries to polylines and returns the selected line, segment, fraction, foot point, distance and measure. Use GPULineLocate for a position already specified by line and measure. |
| `gpu-spatial-analysis` | `GPULinearNetworkConflation` | [Contract](./gpu-spatial-analysis/operators-lines.md#gpulinearnetworkconflation) | Matches target roads to source roads by covered length and optionally transfers one source attribute. |
| `gpu-spatial-analysis` | `GPULineChunk` | [Contract](./gpu-spatial-analysis/operators-lines.md#gpulinesegmentize-gpugreatcirclearcs-gpulinesmooth-and-gpulinechunk) | Splits lines into fixed-length chunks, or extracts a measure range from every line, on the GPU. |
| `gpu-spatial-analysis` | `GPULineClipByPolygon` | [Contract](./gpu-spatial-analysis/operators-lines.md#gpulineclipbypolygon-and-gpusharedpaths) | Clips linestrings to polygons: GeoPandas `clip(lines, polygons)` and Shapely `intersection(line, polygon)`, or with `mode: 'outside'` Shapely `difference(line, polygon)`. |
| `gpu-spatial-analysis` | `GPULineLocate` | [Contract](./gpu-spatial-analysis/operators-lines.md#gpulinearreferencing-and-gpulinelocate) | Places events along lines by measure (turf `along`, PostGIS `ST_LineInterpolatePoint` and `ST_LocateAlong` with offset): route events, mile markers, vehicles moving along routes. |
| `gpu-spatial-analysis` | `GPULineLoopRemoval` | [Contract](./gpu-geometry-refinement.md#composition) | Chronological loop erasure of noded open curves. |
| `gpu-spatial-analysis` | `GPULineMerge` | [Contract](./gpu-spatial-analysis/operators-lines.md#gpulinesplit-and-gpulinemerge) | Merges linestrings that share endpoints into maximal chains, like Shapely `linemerge` and turf `lineMerge` (undirected, no direction constraint). |
| `gpu-spatial-analysis` | `GPULinePrecisionReduction` | [Contract](./gpu-geometry-refinement.md#gpu-geometry-refinement) | Grid-rounded lines with explicit collapse policy and per-source line status. |
| `gpu-spatial-analysis` | `GPULineSegmentize` | [Contract](./gpu-spatial-analysis/operators-lines.md#gpulinesegmentize-gpugreatcirclearcs-gpulinesmooth-and-gpulinechunk) | Densifies many lines so that no output segment is longer than a per-frame maximum length (turf-style densify, PostGIS `ST_Segmentize`, the CPU tessellation step of arc and line layers). |
| `gpu-spatial-analysis` | `GPULineSimplification` | [Contract](./gpu-spatial-analysis/operators-lines.md#gpulinesimplification) | Per-vertex importance and per-frame tolerance selection for lines and tracks. TD-TR accepts relative float32 or signed Int64 word timestamps. |
| `gpu-spatial-analysis` | `GPULineSmooth` | [Contract](./gpu-spatial-analysis/operators-lines.md#gpulinesegmentize-gpugreatcirclearcs-gpulinesmooth-and-gpulinechunk) | Chaikin corner-cutting smoothing of many lines or rings at once (turf `polygonSmooth`, QGIS Smooth, the usual way to soften generalized boundaries or GPS tracks). |
| `gpu-spatial-analysis` | `GPULineSplit` | [Contract](./gpu-spatial-analysis/operators-lines.md#gpulinesplit-and-gpulinemerge) | Splits linestrings at every point where they cross, touch or overlap each other or themselves (turf `lineSplit` against the union of the lines, and the noding step of `lineIntersect`). |
| `gpu-spatial-analysis` | `GPULocalFrameProjection` | [Contract](./gpu-spatial-analysis/operators-lines.md#geodesic_wgsl-creategpulocalframe-and-gpulocalframeprojection) | Projects GPU-resident longitude/latitude positions into a `createGPULocalFrame` frame on the GPU, so planar operators can consume them without a CPU readback ("project first"). |
| `gpu-spatial-analysis` | `GPULonLatPolygonPreparation` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpulonlatpolygonpreparation) | Prepares short-way longitude/latitude polygons entirely on the GPU: densify, classify, cap, normalize and clip. |
| `gpu-spatial-analysis` | `GPUMapBufferClosing` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpumapbufferclosing) | Closes narrow gaps and notches in bounded planar footprints and pairs closed polygons with original features that share interior area. |
| `gpu-spatial-analysis` | `GPUMapGeneralization` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpumapgeneralization) | Selects representative footprints, aggregates nearby groups with convex hulls, or collapses small and narrow footprints. |
| `gpu-spatial-analysis` | `GPUMaximumInscribedCircle` | [Contract](./gpu-geometry-refinement.md#composition) | Best-first branch-and-bound over all rings of each feature under even-odd fill. |
| `gpu-spatial-analysis` | `GPUMeshDifferentialOperators` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpumeshdifferentialoperators) | Assembles cotangent stiffness and lumped mass and optionally computes gradient, divergence and heat-method distance on a triangle mesh. |
| `gpu-spatial-analysis` | `GPUMeshHelmholtzHodge` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpumeshhelmholtzhodge) | Projects triangle flow onto vertex-potential gradients and publishes a residual field, measured weak residual norm and solve status. |
| `gpu-spatial-analysis` | `GPUMeshMeasures` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpumeshmeasures) | Measures indexed mesh area, referenced bounds, oriented volume and edge incidence from live mesh counts. |
| `gpu-spatial-analysis` | `GPUMeshSampling` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpumeshsampling) | Samples live indexed triangles in proportion to their 3D area and publishes packed XYZ, sample IDs, source triangle rows and barycentric coordinates. |
| `gpu-spatial-analysis` | `GPUMeshSignedDistanceField` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpumeshsigneddistancefield) | Samples an indexed mesh on a 3D grid and reports signed and unsigned distances, winding and sign validity. |
| `gpu-spatial-analysis` | `GPUMeshSimplification` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpumeshsimplification) | Runs one bounded quadric edge collapse round and publishes a compact mesh, provenance, a vertex remap and a conservative displacement bound. |
| `gpu-spatial-analysis` | `GPUMinimumBounds` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpuminimumbounds) | Computes bounding rectangles, circles, diameters and axis-aligned envelopes per feature or label group. Select the required shapes rather than treating a rectangle and a circle as the same extent. |
| `gpu-spatial-analysis` | `GPUMinimumClearance` | [Contract](./gpu-spatial-analysis/operators-validity.md#gpuminimumclearance) | Computes the minimum clearance of every feature: the GPU analog of `shapely.minimum_clearance` and `shapely.minimum_clearance_line` (GEOS `MinimumClearance`). |
| `gpu-spatial-analysis` | `GPUNormalizeGeometry` | [Contract](./gpu-geometry-refinement.md#gpu-geometry-refinement) | Canonicalizes a mixed geometry collection while preserving its structural hierarchy. Use GPUNormalizePolygons for polygon-only inputs and canonical equality when the desired result is a comparison. |
| `gpu-spatial-analysis` | `GPUNormalizePolygons` | [Contract](./gpu-geometry-refinement.md#gpu-geometry-refinement) | Canonical planar polygon serialization, entirely on the GPU. |
| `gpu-spatial-analysis` | `GPUObjectAgreement` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpuobjectagreement) | Scores supplied single-class matches at an exclusive IoU threshold and publishes counts, summed IoU and panoptic quality. |
| `gpu-spatial-analysis` | `GPUObjectLineage` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpuobjectlineage) | Chains adjacent polygon surveys into stable object IDs, directed change events and per-object geometry histories. |
| `gpu-spatial-analysis` | `GPUOffsetCurve` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpuoffsetcurve-and-gpuvertexsnap) | One-sided offset of lines and rings (`shapely.offset_curve`, GeoPandas `offset_curve`, geo `OffsetCurve`-style raw offset). |
| `gpu-spatial-analysis` | `GPUOffsetCurveComponents` | [Contract](./gpu-geometry-refinement.md#composition) | Node raw offsets, remove portions inside the source-distance band, select the requested side and compact multipart components. |
| `gpu-spatial-analysis` | `GPUOutlineGeometry` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpuoutlinegeometry) | Builds render-only buffer geometry for points, lines and rings: for each input vertex a round join disc and a rectangle toward the next vertex, as non-indexed triangles ready to draw (turf `buffer` and `lineOffset` for the picture only). |
| `gpu-spatial-analysis` | `GPUPointCloudSinkhorn` | [Contract](./gpu-spatial-analysis/sinkhorn-divergence.md#gpupointcloudsinkhorn) | Balanced planar point-cloud coupling with streamed pair costs, factorized output and both marginal sums. |
| `gpu-spatial-analysis` | `GPUPointCloudSection` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpupointcloudsection) | Selects points within a planar alignment corridor and publishes chainage, elevation, signed offset and source row. |
| `gpu-spatial-analysis` | `GPUPointLabelPlacement` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpupointlabelplacement) | Places caller-measured label boxes around planar points in priority order with optional obstacles and refinement. |
| `gpu-spatial-analysis` | `GPUPolygonPrecisionReduction` | [Contract](./gpu-geometry-refinement.md#gpu-geometry-refinement) | Hot-pixel noding plus even-odd polygon reconstruction. |
| `gpu-spatial-analysis` | `GPUPolygonTriangulation` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpupolygontriangulation) | Triangulates polygons with holes on the GPU: the Earcut algorithm behind deck.gl's polygon tessellation, comparable to `geo` `TriangulateEarcut` and Sedona `ST_TriangulatePolygon`. |
| `gpu-spatial-analysis` | `GPUPredictionReconciliation` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpupredictionreconciliation) | Compares predicted and reference footprints, reports omissions and changes, and measures object-level and footprint-level agreement. |
| `gpu-spatial-analysis` | `GPURandomPointsInPolygon` | [Contract](./gpu-spatial-analysis/operators-density.md#gpudotdensity-and-gpurandompointsinpolygon) | Places `counts[feature]` uniformly random points inside each polygon feature (holes excluded), optionally thinned by a weight raster. Empty polygons and degenerate rings are skipped on the GPU; zero-area features produce zero points and report requests in `output.status.failedCount`. |
| `gpu-spatial-analysis` | `GPURandomPointsOnLine` | [Contract](./gpu-spatial-analysis/operators-density.md#gpudotdensity-and-gpurandompointsinpolygon) | Places `counts[line]` uniformly random points along each linestring, like GeoPandas `GeoSeries.sample_points(size)` on lines (uniform in arc length) and the line counterpart of . |
| `gpu-spatial-analysis` | `GPURasterMaskPolygonSimplification` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpurastermaskpolygonsimplification) | Simplifies raster polygon boundaries with identical vertex decisions on shared arcs, retaining class and source rows. |
| `gpu-spatial-analysis` | `GPURatioConcaveHull` | [Contract](./gpu-geometry-refinement.md#gpu-geometry-refinement) | Edge-length-ratio hull from Delaunay border erosion. |
| `gpu-spatial-analysis` | `GPURectangleClip` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpurectangleclip) | Clips lines and polygon rings to an axis-aligned rectangle (turf `bboxClip`, Shapely `clip_by_rect`, PostGIS `ST_ClipByBox2D`), with the rectangle read per frame, so a viewport clip runs without recompiling. |
| `gpu-spatial-analysis` | `GPUSegmentSnap` | [Contract](./gpu-geometry-refinement.md#gpu-geometry-refinement) | Snap endpoints to nearest reference vertices, then insert all reference vertices within tolerance of each snapped segment in projection order. |
| `gpu-spatial-analysis` | `GPUShapeDescriptors` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpushapedescriptors) | Per-polygon shape descriptors: Polsby-Popper and Schwartzberg compactness, convexity, elongation and orientation, plus clockwise and sliver flags (momepy and PySAL `esda` compactness, turf `polygonSmooth` diagnostics, PostGIS `ST_IsPolygonCW`, QGIS "Polygon compactness"). |
| `gpu-spatial-analysis` | `GPUShapeGenerator` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpushapegenerator) | Generates circle, sector and ellipse rings around per-feature centers (turf `circle`, `sector`, `ellipse`; the "buffer a point" workload), one invocation per output vertex. |
| `gpu-spatial-analysis` | `GPUTemporalLabelPlacement` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gputemporallabelplacement) | Places screen labels across ordered frames using caller-owned history, priority tiers and appearance and disappearance budgets. |
| `gpu-spatial-analysis` | `GPUSharedPaths` | [Contract](./gpu-spatial-analysis/operators-lines.md#gpulineclipbypolygon-and-gpusharedpaths) | Finds the paths that two sets of linestrings share (Shapely `shared_paths`, GeoPandas has no direct name), with the direction of the right line relative to the left line. |
| `gpu-spatial-analysis` | `GPUSubdividePolygons` | [Contract](./gpu-geometry-refinement.md#gpu-geometry-refinement) | Bounded convex subdivision: triangulate polygon interiors (including holes), then merge edge-adjacent triangles while the union remains convex and within the vertex limit. |
| `gpu-spatial-analysis` | `GPUTileFeatureMerge` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gputilefeaturemerge) | Dissolves clipped tile fragments for one planned feature group and publishes polygon geometry, selected boundaries and overlay status. |
| `gpu-spatial-analysis` | `GPUVectorStraightSkeleton` | [Contract](./gpu-geometry-refinement.md#gpu-geometry-refinement) | Event-driven planar wavefront with explicit linked half-edge topology, reflex splits and hole merges. |
| `gpu-spatial-analysis` | `GPUVertexSnap` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpuoffsetcurve-and-gpuvertexsnap) | Vertex-to-vertex snapping (`shapely.snap`, `shapely.ops.snap`, geo `snap`/Sedona `ST_Snap` subset): every vertex with a reference vertex strictly closer than `tolerance` moves onto the nearest such reference vertex, the lowest reference row winning ties; other vertices are kept bit-for-bit. |
| `gpu-spatial-analysis` | `GPUVoronoiDiagram` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpudelaunaytessellation-and-gpuvoronoidiagram) | Derives clipped planar Voronoi edges and optional source-tagged polygons. Polygon clipping uses float32, with up to 64 neighbors and 69 vertices per closed ring, subject to device binding limits. |

#### Movement

| Entry | Exports | Reference | Input or calculation |
| --- | --- | --- | --- |
| `gpu-spatial-analysis` | `addStopValueCubeRecipe` | [Contract](./gpu-spatial-analysis/movement-semantics.md#stops-to-a-cell-period-cube) | Bins live stops against a stable dictionary. Empty observed bins are zero. Loss suppresses the cube. |
| `gpu-spatial-analysis` | `GPUBrownianBridgeUtilization` | [Contract](./gpu-spatial-analysis/home-ranges-and-recursions.md#gpubrownianbridgeutilization) | Brownian bridge utilization density on a grid. Use [dynamic Brownian motion variance](./gpu-spatial-analysis/home-ranges-and-recursions.md#dynamic-brownian-motion-variance) to fit per-segment variances with sliding-window BIC change points on the CPU. |
| `gpu-spatial-analysis` | `GPUMobilityIndicators` | [Contract](./gpu-spatial-analysis/movement-semantics.md#gpumobilityindicators) | Per-user mobility indicators on staypoints, following the definitions of scikit-mobility 1.3.1 (`individual` measures) and trackintel (`freq_method`, `temporal_tracking_quality`): |
| `gpu-spatial-analysis` | `GPUModalSplit` | [Contract](./gpu-spatial-analysis/movement-semantics.md#gpumodalsplit) | Modal split of triplegs (trackintel `calculate_modal_split`): one thread per track accumulates count, summed haversine or Euclidean length, or summed duration per (track, mode). With `modeSpeedUpperBoundsFloat32`, the mode comes from trackintel's `simple-coarse` speed classes. |
| `gpu-spatial-analysis` | `GPUScalableRadiationFlowModel` | [Contract](./gpu-spatial-analysis/movement-semantics.md#gpuscalableradiationflowmodel) | Expected flows between zones from tiled distance sorting and intervening-population prefixes, up to 4,096 zones. |
| `gpu-spatial-analysis` | `GPUTrackSimilarity` | [Contract](./gpu-spatial-analysis/operators-lines.md#gputracksimilarity) | Computes Hausdorff, discrete Frechet and maximum vertex distance between pairs of lines or polygon boundaries (rings given as closed vertex sequences). |
| `gpu-spatial-analysis` | `GPUTrackSimilaritySearch` | [Contract](./gpu-spatial-analysis/track-similarity-measures.md#lower-bounds-and-pruned-search) | Batched planar threshold search composing the existing tiled dynamic programs. |
| `gpu-spatial-analysis` | `GPUTrajectoryClosestApproach` | [Contract](./gpu-spatial-analysis/operators-lines.md#gputrajectoryclosestapproach) | Finds continuous-time encounters between linearly moving planar tracks with float32 or signed Int64 timestamps, using exact Int64 duration comparisons against the stored float32 gap limit. |
| `gpu-spatial-analysis` | `GPUTrajectoryConvoys` | [Contract](./gpu-spatial-analysis/operators-lines.md#gputrajectoryconvoys) | Finds maximal density-connected groups across consecutive encounter buckets, with bounded output and source coverage status. |
| `gpu-spatial-analysis` | `GPUTrajectoryEncounters` | [Contract](./gpu-spatial-analysis/operators-lines.md#gputrajectoryencounters) | Finds pairs of tracks that come within a distance of each other in the same time bucket, the MobilityDB `tdwithin` question for resampled trajectories. |
| `gpu-spatial-analysis` | `GPUTrajectoryHampel` | [Contract](./gpu-spatial-analysis/movement-semantics.md#gputrajectoryhampel) | Hampel filter per track (the `hampel` package used by PTRAIL). |
| `gpu-spatial-analysis` | `GPUTrajectoryKalman` | [Contract](./gpu-network/network-movement-coverage.md#bounded-network-optimization-and-trajectory-analysis) | Constant-velocity Kalman filter and optional Rauch–Tung–Striebel smoother, parallel across tracks. |
| `gpu-spatial-analysis` | `GPUTrajectoryLocations` | [Contract](./gpu-spatial-analysis/movement-semantics.md#gputrajectorylocations) | Staypoint locations per track with trackintel's `generate_locations` (DBSCAN, `num_samples=1`, `agg_level='user'`) semantics: connected components of the graph joining staypoints of one track within `epsilon` (inclusive, haversine in meters for a great-circle context). |
| `gpu-spatial-analysis` | `GPUTrajectoryMetrics` | [Contract](./gpu-spatial-analysis/operators-lines.md#gputrajectorymetrics) | Computes per-track movement metrics and stop (dwell) detection for GPS-style tracks. |
| `gpu-spatial-analysis` | `GPUTrajectoryOutlierFlags` | [Contract](./gpu-spatial-analysis/movement-semantics.md#gputrajectoryoutlierflags) | Point-centred speed and acceleration outliers (review finding FX-08). |
| `gpu-spatial-analysis` | `GPUTrajectoryPlayhead` | [Contract](./gpu-spatial-analysis/operators-lines.md#gputrajectoryplayhead-and-gputrajectoryresample) | Interpolates every track at a per-frame playhead time: the "current positions" of a trips map. |
| `gpu-spatial-analysis` | `GPUTrajectoryRecursions` | [Contract](./gpu-spatial-analysis/home-ranges-and-recursions.md#gputrajectoryrecursions) | Recursion analysis of trajectories after Bracis, Bildstein and Mueller (Ecography 2018, `recurse::getRecursions`), and a forward first passage time: for the circle of radius `r` around each fix, how often the track returns, how long it stays, and how long it takes to leave. |
| `gpu-spatial-analysis` | `GPUTrajectoryResample` | [Contract](./gpu-spatial-analysis/operators-lines.md#gputrajectoryplayhead-and-gputrajectoryresample) | Resamples every track to a fixed number of samples, the dense input for trajectory similarity, k-means, and smooth fixed-vertex trails. |
| `gpu-spatial-analysis` | `GPUTrajectoryRestriction` | [Contract](./gpu-network/network-movement-coverage.md#bounded-network-optimization-and-trajectory-analysis) | Time/geometry restriction of planar linearly interpolated tracks, with explicit endpoint policy, polygon rings, optional interval union and continuous pairwise within-distance predicates. Positive-duration gaps above a nonzero maximumGap are unknown support, never straight-line bridges. |
| `gpu-spatial-analysis` | `GPUTrajectorySegments` | [Contract](./gpu-spatial-analysis/movement-semantics.md#gputrajectorysegments) | Triplegs and trips from positionfixes and staypoints, with trackintel's `between_staypoints` tripleg rule and `generate_trips` state machine. |
| `gpu-spatial-analysis` | `GPUTrajectorySplit` | [Contract](./gpu-spatial-analysis/movement-semantics.md#gputrajectorysplit) | Splits tracks into segments and rewrites the offsets. `'gap'` and `'value-change'` follow MovingPandas 0.23 (pinned by a committed fixture); `'stop'` is the trackintel tripleg rule: |
| `gpu-spatial-analysis` | `GPUTrajectoryStaypoints` | [Contract](./gpu-spatial-analysis/movement-semantics.md#gputrajectorystaypoints) | Staypoint detection with trackintel's `sliding` semantics (Li et al. 2008), computed in a bounded number of GPU passes. |
| `gpu-spatial-analysis` | `GPUTrajectoryThinning` | [Contract](./gpu-spatial-analysis/movement-semantics.md#gputrajectorythinning) | Minimum-distance and minimum-time generalization with MovingPandas' sequential semantics in a bounded number of passes: the first and last rows of a track are always kept, and each kept row is followed by the first later row at or beyond the tolerance. |
| `gpu-spatial-analysis` | `GPUTrajectoryTrackRelativeTimes` | [Contract](./gpu-spatial-analysis/movement-semantics.md#gputrajectorytrackrelativetimes) | Int64 word timestamps to `float32` ticks after each track's own first row. |
| `gpu-spatial-analysis` | `GPUUtilizationVolumeIsopleths` | [Contract](./gpu-spatial-analysis/home-ranges-and-recursions.md#gpuutilizationvolumeisopleths) | Volume isopleths of a utilization distribution: the cumulative probability volume of every cell when cells are taken from the densest down, each cell's own mass included, and the mask of the `level` isopleth (the home range at that level). |
| `gpu-spatial-analysis` | `GPUZoneEvents` | [Contract](./gpu-spatial-analysis/operators-lines.md#gpuzoneevents) | Detects when trajectories enter and leave polygon zones, with interpolated times. |

#### Proximity

| Entry | Exports | Reference | Input or calculation |
| --- | --- | --- | --- |
| `gpu-spatial-analysis` | `GPUBoundsFilter` | [Contract](./gpu-spatial-analysis/operators-joins.md#gpupairgather-gpuoffsetexpansion-and-gpuboundsfilter) | Selects features whose bounding boxes relate to a per-frame box: a GPU `GeoDataFrame.cx[...]` (bounds level) and `gdf.bounds` comparison. |
| `gpu-spatial-analysis` | `GPUBufferSelection` | [Contract](./gpu-spatial-analysis/operators-joins.md#gpubufferselection) | Selects the points within a per-frame planar distance of point or polyline features. |
| `gpu-spatial-analysis` | `GPUHilbertKeys` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpuhilbertkeys) | Computes 2D Hilbert curve indices for points or feature-box centers within bounds ("Hilbert keys next to `GPUBVH`") and, optionally, the curve-ordered permutation through the gpgpu radix sort. |
| `gpu-spatial-analysis` | `GPUNearestFeatureJoin` | [Contract](./gpu-spatial-analysis/concepts.md#precision-of-longitudelatitude-positions) | Joins queries to their nearest features by planar or great-circle distance. |
| `gpu-spatial-analysis` | `GPUOffsetExpansion` | [Contract](./gpu-spatial-analysis/operators-joins.md#gpupairgather-gpuoffsetexpansion-and-gpuboundsfilter) | Expands an offsets view into one owner index (and local index) per child row: the GPU equivalent of Shapely `get_coordinates(..., return_index=True)`, `get_parts(..., return_index=True)` and GeoPandas `explode(index_parts=True)` index maps. |
| `gpu-spatial-analysis` | `GPUPairGather` | [Contract](./gpu-spatial-analysis/operators-joins.md#gpupairgather-gpuoffsetexpansion-and-gpuboundsfilter) | Merges join output with attribute columns: the dataframe half of GeoPandas `sjoin` and `sjoin_nearest` (`how='inner'` and `how='left'`, `distance_col`). |
| `gpu-spatial-analysis` | `GPUPointInPolygonJoin` | [Contract](./gpu-spatial-analysis/operators-joins.md#spatial-sort-default) | Joins planar points to the polygon features that contain them. |
| `gpu-spatial-analysis` | `GPUSpatialJoinCandidates` | [Contract](./gpu-spatial-analysis/operators-joins.md#gpuspatialjoincandidates) | The bounding-box candidate stage of a spatial join on its own: every `(left, right)` feature pair whose bounding boxes overlap (after expanding the left box by `distance`), sorted by left row and then right row. |
| `gpu-spatial-analysis` | `GPUSpatialJoinPrepared` | [Contract](./gpu-spatial-analysis/operators-joins.md#gpuspatialjoinprepared) | A prepared static right-hand side whose geometry snapshot changes only when invalidated. |
| `gpu-spatial-analysis` | `GPUSpatialPredicateJoin` | [Contract](./gpu-spatial-analysis/operators-joins.md#spatial-context-of-gpuspatialpredicatejoin) | Returns matching feature pairs for the selected spatial predicate. Choose boundary-inclusive coveredBy for every containing polygon; use GPUPointInPolygonJoin when each point needs one owning polygon. |

#### Regional analysis

| Entry | Exports | Reference | Input or calculation |
| --- | --- | --- | --- |
| `gpu-spatial-analysis` | `addBuildingAdjacencyRecipe` | [Contract](./gpu-spatial-analysis/urban-morphology.md#addbuildingadjacencyrecipe--ur03) | Shared-wall adjacency and axial alignment from the existing shared-path topology contributor. |
| `gpu-spatial-analysis` | `addBuildingTessellationRecipe` | [Contract](./gpu-spatial-analysis/urban-morphology.md#addbuildingtessellationrecipe--ur01) | Bounded local route, selected by candidateRadius, or the explicit reference overlay route. |
| `gpu-spatial-analysis` | `addBuildingTessellationReferenceRecipe` | [Contract](./gpu-spatial-analysis/urban-morphology.md#addbuildingtessellationreferencerecipe) | Boundary-sampled reference Voronoi fragments dissolved per building, with an optional simple enclosure clip. |
| `gpu-spatial-analysis` | `addIsovistsRecipe` | [Contract](./gpu-spatial-analysis/urban-morphology.md#addisovistsrecipe-and-addvisibilitygraphrecipe--ur05) | Angularly sampled obstacle isovist polygons, counterclockwise from +X, with an explicit circular range boundary. |
| `gpu-spatial-analysis` | `addLandscapeMetricsRecipe` | [Contract](./gpu-spatial-analysis/landscape-ecology.md#addlandscapemetricsrecipe--ec01) | Named class/landscape metrics from a complete, already labelled categorical raster. |
| `gpu-spatial-analysis` | `addLocalBuildingTessellationRecipe` | [Contract](./gpu-spatial-analysis/urban-morphology.md#addlocalbuildingtessellationrecipe) | Bounded, building-parallel sampled Voronoi tessellation for planar coordinates and convex or simple (possibly holed) enclosures. |
| `gpu-spatial-analysis` | `addPatchProximityRecipe` | [Contract](./gpu-spatial-analysis/landscape-ecology.md#addpatchproximityrecipe--ec02) | Sparse boundary mode omits dense matrices/fields; calls without mode retain the reference layout. |
| `gpu-spatial-analysis` | `addPopulationSupportAlignmentRecipe` | [Contract](./gpu-spatial-analysis/landscape-ecology.md#explicit-support-alignment-and-counterfactual-generation) | Exact ID alignment. Prefer the CPU operation when support data is already on the host. |
| `gpu-spatial-analysis` | `addRasterResistanceConnectivityRecipe` | [Contract](./gpu-spatial-analysis/landscape-ecology.md#addrasterresistanceconnectivityrecipe--ec03-r) | Circuit connectivity across a resistance raster, for one source and one sink. |
| `gpu-spatial-analysis` | `addResistanceConnectivityRecipe` | [Contract](./gpu-spatial-analysis/landscape-ecology.md#addresistanceconnectivityrecipe--ec03-deprecated) | Bounded small-network grounded-Laplacian CG solve, with independently recomputed current residual. |
| `gpu-spatial-analysis` | `addSegregationCounterfactualRecipe` | [Contract](./gpu-spatial-analysis/landscape-ecology.md#segregation-counterfactual-generation) | Generates both replacement orders before the existing Shapley decomposition, without host readback. |
| `gpu-spatial-analysis` | `addSegregationDecompositionRecipe` | [Contract](./gpu-spatial-analysis/landscape-ecology.md#addsegregationdecompositionrecipe--ec04) | Two-factor Shapley decomposition of the dissimilarity-index change, without randomization inference. |
| `gpu-spatial-analysis` | `addSparseResistanceConnectivityRecipe` | [Contract](./gpu-spatial-analysis/landscape-ecology.md#addsparseresistanceconnectivityrecipe--ec03) | Sparse grounded-Laplacian Jacobi-PCG resistance solve with unit current injection, component masking, an independent current-conservation residual and per-edge and per-vertex currents. |
| `gpu-spatial-analysis` | `addStreetProfilesRecipe` | [Contract](./gpu-spatial-analysis/urban-morphology.md#addstreetprofilesrecipe--ur02) | Side-aware first-building profiles; missing sides remain range-censored and never become observed walls. |
| `gpu-spatial-analysis` | `addVisibilityGraphRecipe` | [Contract](./gpu-spatial-analysis/urban-morphology.md#addisovistsrecipe-and-addvisibilitygraphrecipe--ur05) | Spatial CSR mode returns obstacle-blocked adjacency and degree. The same recipe name from `@luma-contributors/analysis/gpu-network` adds network metrics; qualify the import before choosing the result. |
| `gpu-spatial-analysis` | `GPUAZPRegions` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuazpregions) | Bounded deterministic greedy AZP with batched moves. |
| `gpu-spatial-analysis` | `GPUBoundedFacilityAllocation` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuboundedfacilityallocation) | Enumerates all facility subsets (at most 65536), evaluating subsets independently on the GPU. |
| `gpu-spatial-analysis` | `GPUCapacityConstrainedAllocation` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpucapacityconstrainedallocation) | Assigns weighted planar demand to fixed facilities using a power diagram that targets their capacities. |
| `gpu-spatial-analysis` | `GPUConstrainedSingleLinkageRegions` | [Contract](./gpu-spatial-analysis/geographical-detector-redcap-entropy.md#constrained-single-linkage-regions-gpuconstrainedsinglelinkageregions) | Cuts the heaviest edges of the contiguity-constrained single-linkage tree to reach a per-frame region count. Compose the minimum spanning tree with SKATER for the SSD-based REDCAP partition. |
| `gpu-spatial-analysis` | `GPUGroupConvexHull` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpugroupconvexhull) | Convex hull of every label group by Andrew's monotone chain, with an exact orientation predicate. It outlines clusters, hot regions and trajectory footprints. |
| `gpu-spatial-analysis` | `GPUGroupGeometry` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpugroupgeometry) | Per-label geometry summaries over a `uint32` label column: bounds, mean and weighted center, medoid, standard deviational ellipse, count. It is the "cluster, then describe it" step after `GPUDBSCAN` or any classifier. |
| `gpu-spatial-analysis` | `GPUHDBSCAN` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuhdbscan) | HDBSCAN density clustering of planar points, fully on the GPU, matching scikit-learn's `HDBSCAN` with its defaults (`cluster_selection_method='eom'`, `allow_single_cluster=False`, `cluster_selection_epsilon=0`, Euclidean metric) up to a relabeling of the clusters. |
| `gpu-spatial-analysis` | `GPULocalOutlierFactor` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpulocaloutlierfactor) | Local Outlier Factor (Breunig et al. 2000) over a kNN table: the geo crate's `OutlierDetection` and scikit-learn's `LocalOutlierFactor`, whose `-negative_outlier_factor_` the `lof` output matches. |
| `gpu-spatial-analysis` | `GPULocationAllocation` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpulocationallocation) | Deterministic bounded location-allocation over a caller-owned cost matrix. |
| `gpu-spatial-analysis` | `GPUSparseFacilityLocation` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpusparsefacilitylocation) | Fixed-cardinality maximum coverage and cutoff p-median over a GPU-built radius CSR. |
| `gpu-spatial-analysis` | `GPUMaxPRegions` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpumaxpregions) | Parallel multi-seed Max-P regionalization. |
| `gpu-spatial-analysis` | `GPUPickRegionMask` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuregionstatistics) | Converts a capacity-bounded index-picking region result into a deduplicated source-aligned 0/1 mask. The application adds `GPUIndexPickingTarget.addRegionPass` before this contributor; the graph orders the two through the hazard on `picks`. |
| `gpu-spatial-analysis` | `GPUPointMinimumSpanningForest` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpupointminimumspanningforest) | Computes a minimum spanning forest, single-linkage labels and finite H0 pairs over planar kNN candidates or a weighted edge list. |
| `gpu-spatial-analysis` | `GPUPopulationSupportAlignment` | [Contract](./gpu-spatial-analysis/landscape-ecology.md#gpupopulationsupportalignment) | Exact support-ID alignment using two sort/index joins and parallel status reductions. |
| `gpu-spatial-analysis` | `GPURedcapSSDForestCut` | [Contract](./gpu-spatial-analysis/geographical-detector-redcap-entropy.md#gpuredcapssdforestcut) | Scores zero, one or two removed edges of a supplied preorder forest under a float32 SSD rule and a row floor on every resulting region. The two-edge search needs an explicit budget of up to 1,048,576 unordered pairs. |
| `gpu-spatial-analysis` | `GPURedcapSSDRegions` | [Contract](./gpu-spatial-analysis/geographical-detector-redcap-entropy.md#gpuredcapssdregions) | Searches feasible cut masks through 16 rows. Above 16 rows, first-order single linkage scores the uncut minimum spanning forest or one removed edge. |
| `gpu-spatial-analysis` | `GPURegionMask` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuregionstatistics) | Writes a 0/1 source-aligned mask of points inside a per-frame rectangle or even-odd lasso polygon, in world space or in screen pixels through a view-projection transform. |
| `gpu-spatial-analysis` | `GPURegionPartitionEvaluation` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuspatialweightsminimumspanningtree-gpuskaterregions-and-gpuregionpartitionevaluation) | Evaluates a region partition on any label column: within-region and between-region sum of squares, the pseudo-F (Calinski-Harabasz) statistic, region sizes and a contiguity-graph boundary measure. |
| `gpu-spatial-analysis` | `GPURegionStatistics` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuregionstatistics) | Selects points inside a per-frame rectangle, circle, lasso, or pick region and reduces them into counts, value statistics, a histogram, and stable selected IDs. |
| `gpu-spatial-analysis` | `GPURobustFacilityChoice` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpurobustfacilitychoice) | Selects the lowest-scoring supplied decision for minimax regret, upper-tail cost CVaR and expected cost over equally probable scenarios. |
| `gpu-spatial-analysis` | `GPUFacilityScenarioEvaluation` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpufacilityscenarioevaluation) | Evaluates bounded, uncapacitated facility plans with equally probable demand or cost scenarios and returns the original IDs of the winners. |
| `gpu-spatial-analysis` | `GPUSimilarLocations` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpusimilarlocations) | Feature-space nearest neighbors: ranks every row by its weighted Euclidean distance in standardized attribute space to a reference row, or to the mean of several reference rows (the CARTO `FIND_SIMILAR_LOCATIONS` and ArcGIS Similarity Search model). |
| `gpu-spatial-analysis` | `GPUSkaterRegions` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuspatialweightsminimumspanningtree-gpuskaterregions-and-gpuregionpartitionevaluation) | SKATER regionalization: greedy cuts of a minimum spanning forest into spatially contiguous regions that minimise within-region sum of squares (Assunção et al. 2006; PySAL `spopt` Skater). |
| `gpu-spatial-analysis` | `GPUDBSCAN` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpudbscan) | GPU DBSCAN density clustering of two-dimensional planar points. |
| `gpu-spatial-analysis` | `GPUSpatialKMeans` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuspatialkmeans) | Deterministic k-means (Lloyd's algorithm) of planar points. |
| `gpu-spatial-analysis` | `GPUSpatialWeightsMinimumSpanningTree` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuspatialweightsminimumspanningtree-gpuskaterregions-and-gpuregionpartitionevaluation) | Minimum spanning forest over a graph, with edge cost the squared Euclidean distance between the attribute rows of the two neighbors (the metric of SKATER). |
| `gpu-spatial-analysis` | `GPUWardRegions` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuwardregions) | Spatially constrained Ward agglomeration with an explicit merge budget. |
| `gpu-spatial-analysis` | `GPUZonalStatistics` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuzonalstatistics) | Choropleth aggregation: joins points to features and reduces optional per-point values and weights into per-feature statistics, all on the GPU. |

#### Spatial models

The `advanced-spatial-models` opportunity links to the `spatial-inference-and-validation` family
for the available SUR and probit operators. Remaining work includes small-sample SUR inference
and constrained spatial maximum-likelihood probit.

| Entry | Exports | Reference | Input or calculation |
| --- | --- | --- | --- |
| `gpu-spatial-analysis` | `GPUArealInterpolation` | [Contract](./gpu-spatial-analysis/operators-accessibility.md#gpuarealinterpolation) | Area-weighted transfer between two zone systems (the tobler `area_interpolate` and CARTO `ENRICH_POLYGONS` workload) on a common fine raster. |
| `gpu-spatial-analysis` | `GPUAccessibilityInverse` | [Contract](./gpu-spatial-analysis/operators-accessibility.md#gpuaccessibilityinverse) | Fits continuous planar facility coordinates to sampled distances with a smooth nearest-facility model and bounded Adam updates. |
| `gpu-spatial-analysis` | `GPUCatchmentAccessibility` | [Contract](./gpu-spatial-analysis/operators-accessibility.md#gpucatchmentaccessibility) | Two-step and three-step floating catchment area accessibility on any (Euclidean kernel, network-cost kernel, binary band). This is the library's one floating catchment kernel. |
| `gpu-spatial-analysis` | `GPUDynamicSpatialPanelRegression` | [Contract](./gpu-spatial-analysis/operators-regression.md#gpudynamicspatialpanelregression) | Bounded first-difference 2SLS for temporal and spatial lag coefficients in a balanced panel with caller-supplied instruments. |
| `gpu-spatial-analysis` | `GPUFuzzyContiguity` | [Contract](./gpu-spatial-analysis/coverage-statistics.md#weights-and-spatial-evaluation) | Distance-based fuzzy polygon contiguity, including multipart geometry and holes. |
| `gpu-spatial-analysis` | `GPUGeneralizedGeographicallyWeightedRegression` | [Contract](./gpu-spatial-analysis/statistical-expansion.md#generalized-geographically-weighted-regression) | Local Poisson log-link or Bernoulli logit regression with a fixed distance or adaptive neighbor bandwidth. |
| `gpu-spatial-analysis` | `GPUGeographicallyTemporallyWeightedRegression` | [Contract](./gpu-spatial-analysis/operators-regression.md#gpugeographicallytemporallyweightedregression) | Fits a local weighted regression at each observation using spatial and temporal distance. Choose fixed or adaptive bandwidth and a time-distance scale; this differs from spatial-only GWR. |
| `gpu-spatial-analysis` | `GPUGeographicallyWeightedRegression` | [Contract](./gpu-spatial-analysis/operators-regression.md#gpugeographicallyweightedregression) | Geographically weighted regression (Brunsdon, Fotheringham and Charlton 1996; Fotheringham, Brunsdon and Charlton 2002) with automatic bandwidth selection by AICc, as in mgwr and ArcGIS "Geographically Weighted Regression", local inference, and optional great-circle distances. |
| `gpu-spatial-analysis` | `GPUGeographicallyWeightedRegressionNonstationarityTest` | [Contract](./gpu-spatial-analysis/operators-regression.md#gpugeographicallyweightedregressionnonstationaritytest) | Monte Carlo test of the spatial non-stationarity of GWR coefficients (Brunsdon, Fotheringham and Charlton 1999; the permutation test of GWR4 and mgwr `GWRResults.spatial_variability`). |
| `gpu-spatial-analysis` | `GPUGlobalPoissonGLM` | [Contract](./gpu-spatial-analysis/operators-regression.md#gpuglobalpoissonglm) | Global log-link Poisson fit with fixed log exposure, fitted means and rank and iteration status. The GPU supports up to 1,048,576 rows, eight predictors and 128 updates. |
| `gpu-spatial-analysis` | `GPUHuffTradeAreas` | [Contract](./gpu-spatial-analysis/operators-accessibility.md#gpuhufftradeareas) | Huff gravity-model trade areas on any : the probability that demand location `i` patronises facility `j`, `p_ij = A_j^alpha w_ij / sum_k A_k^alpha w_ik`, the modal facility per demand location (its trade area), and the expected demand captured by each facility. |
| `gpu-spatial-analysis` | `GPUInstrumentalVariablesCovariance` | [Contract](./gpu-spatial-analysis/coverage-statistics.md#iv-covariance-and-robust-spatial-2sls) | Centered and scaled IV sandwich covariance: A H' diag(u) K diag(u) H A', where A = (Z'P_H Z)^-1 Z'H(H'H)^-1. |
| `gpu-spatial-analysis` | `GPUIslandAttachment` | [Contract](./gpu-spatial-analysis/coverage-statistics.md#weights-and-spatial-evaluation) | Attaches original empty CSR rows to the nearest usable representative by planar or great-circle distance, retaining original weights and adding binary edges. |
| `gpu-spatial-analysis` | `GPULocalCollinearity` | [Contract](./gpu-spatial-analysis/coverage-statistics.md#probit-and-local-collinearity) | Weighted, centered local predictor VIF surfaces. |
| `gpu-spatial-analysis` | `GPULocalRegressionPrediction` | [Contract](./gpu-spatial-analysis/operators-regression.md#gpulocalregressionprediction) | Predicts at separate locations using fitted GWR or MGWR bandwidths, or at planar locations and relative times using fixed or adaptive GTWR. The dense GPU route allows 4,096 training rows, 65,536 query rows and 8,388,608 pairs, subject to storage-binding limits. |
| `gpu-spatial-analysis` | `GPUMultiscaleGeographicallyTemporallyWeightedRegression` | [Contract](./gpu-spatial-analysis/operators-regression.md#gpumultiscalegeographicallytemporallyweightedregression) | Multiscale GTWR by backfitting (the algorithm of mgtwr `multi_bws`, Wu et al. |
| `gpu-spatial-analysis` | `GPUMultiscaleGeographicallyWeightedRegression` | [Contract](./gpu-spatial-analysis/operators-regression.md#mgwr-bandwidth-selection-and-limits) | Gaussian-response multiscale GWR with per-variable distance bandwidths and optional AICc-weight intervals. |
| `gpu-spatial-analysis` | `GPUMultivariateLocalGearyPermutationTest` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpumultivariatelocalgearypermutationtest) | Per-frame: values, mask, weights and parameter contents (seed and significance). Compile-time: view shapes, variableCount, maximumPermutations, strategy, tile sizes, maximumNeighbors, tail/correction choices and which optional outputs are present. |
| `gpu-spatial-analysis` | `GPUNestedInterpolationValidation` | [Contract](./gpu-spatial-analysis/spatial-validation-advanced.md#nested-variogram-and-bandwidth-selection) | Resident exact nested search with tiled row scores/metrics and a bounded exhaustive neighbor search. Outer test outcomes never affect inner fits or selection. Fold/split indices are runtime parameters; all folds share the same fixed set of shader sources and pipelines. |
| `gpu-spatial-analysis` | `GPUOrdinaryLeastSquares` | [Contract](./gpu-spatial-analysis/operators-regression.md#gpuordinaryleastsquares) | Fits a global regression with an intercept and publishes coefficient inference, model diagnostics and optional row outputs. Predictions cover finite predictor rows; residuals and fitted values cover valid training rows. |
| `gpu-spatial-analysis` | `GPUProbitRegression` | [Contract](./gpu-spatial-analysis/coverage-statistics.md#probit-and-local-collinearity) | Nonspatial binary probit with bounded Fisher scoring and monotone likelihood backtracking. Complete cases, centered/scaled predictors, implicit intercept. The log likelihood and score are row-tile sums merged in a fixed pairwise order, and the line search tolerates likelihood noise relative to /loglik/ and sqrt(rows). |
| `gpu-spatial-analysis` | `GPUPycnophylacticInterpolation` | [Contract](./gpu-spatial-analysis/operators-accessibility.md#gpupycnophylacticinterpolation) | Tobler's pycnophylactic (volume-preserving) interpolation on a raster: a smooth density surface whose mass in every zone equals the zone total. Reference: Tobler, W. R. (1979), "Smooth pycnophylactic interpolation for geographical regions", JASA 74(367), 519-530. |
| `gpu-spatial-analysis` | `GPURankMarkov` | [Contract](./gpu-spatial-analysis/coverage-statistics.md#joint-randomization-and-rank-dynamics) | Ordinal full-rank and geographic-rank transitions follow giddy 2.3.6 by default. Full-rank transitions also support average ties, and either mode can interpolate interior panel gaps. |
| `gpu-spatial-analysis` | `GPURestrictedRegimeRegression` | [Contract](./gpu-spatial-analysis/coverage-statistics.md#regimes-panels-and-sur) | Restricted OLS with any common/varying intercept and slopes, plus the joint nested-model Chow F statistic against fully varying regimes on exactly the same complete observations. |
| `gpu-spatial-analysis` | `GPUSeeminglyUnrelatedRegression` | [Contract](./gpu-spatial-analysis/coverage-statistics.md#regimes-panels-and-sur) | Nonspatial one-step feasible SUR: equation OLS -> JOINT residual covariance -> system GLS. |
| `gpu-spatial-analysis` | `GPUSegregation` | [Contract](./gpu-spatial-analysis/operators-accessibility.md#gpusegregation) | Residential segregation indices over population groups per unit (the PySAL `segregation` package), aspatial or spatial, global or local, and as a multiscale profile. |
| `gpu-spatial-analysis` | `GPUSegregationChange` | [Contract](./gpu-spatial-analysis/landscape-ecology.md#gpusegregationchange) | Uses four population tables on the same support to attribute changes in global or local segregation to population composition and spatial redistribution, with optional permutation inference. |
| `gpu-spatial-analysis` | `GPUSegregationCounterfactualTables` | [Contract](./gpu-spatial-analysis/landscape-ecology.md#gpusegregationcounterfactualtables) | Maps empirical ranks between aligned two-group population tables. Two serial quadratic dispatches support up to 2,048 units. |
| `gpu-spatial-analysis` | `GPUSparseRankMarkov` | [Contract](./gpu-spatial-analysis/coverage-statistics.md#gpusparserankmarkov) | Observed rank transition counts in CSR with exact required-entry and overflow status. Supports up to 65,535 states with linear panel scratch, subject to device limits. |
| `gpu-spatial-analysis` | `GPUSpatialCrossValidatedOLS` | [Contract](./gpu-spatial-analysis/coverage-statistics.md#weights-and-spatial-evaluation) | Repeated resident OLS fits over spatially buffered block folds. |
| `gpu-spatial-analysis` | `GPUSpatialCrossValidation` | [Contract](./gpu-spatial-analysis/coverage-statistics.md#weights-and-spatial-evaluation) | Seeded spatial block holdouts with exact all-pairs planar buffer exclusion. Every valid row appears in exactly one test fold. Invalid rows appear in neither set. This bounded baseline costs O(folds * rows²); it makes no claim to blockCV's balancing or polygon generation. |
| `gpu-spatial-analysis` | `GPUSpatialDurbinImpacts` | [Contract](./gpu-spatial-analysis/operators-regression.md#gpuspatialdurbinimpacts) | Average direct, indirect and total effects from a Durbin ML fit and the normalized moments of its spatial weights. |
| `gpu-spatial-analysis` | `GPUSpatialErrorGM` | [Contract](./gpu-spatial-analysis/operators-regression.md#gpuspatialerrorgm) | Generalized-moments estimator of the spatial error model `y = X b + u`, `u = lambda W u + e`. |
| `gpu-spatial-analysis` | `GPUSpatialErrorMaximumLikelihood` | [Contract](./gpu-spatial-analysis/operators-regression.md#gpuspatialerrormaximumlikelihood) | Maximum-likelihood estimator of the spatial error model `y = X b + u`, `u = lambda W u + e`, `e ~ N(0, s2 I)` (Anselin 1988; spreg `ML_Error` with `method='full'`, whose exact log-determinant is replaced here by a truncated trace series). Nothing is read back. |
| `gpu-spatial-analysis` | `GPUSpatialInteraction` | [Contract](./gpu-spatial-analysis/coverage-statistics.md#calibrated-spatial-interaction) | Calibrated one-covariate Poisson gravity models over a grid or bounded continuous coefficient interval. |
| `gpu-spatial-analysis` | `GPUSpatialInterferenceSensitivity` | [Contract](./gpu-spatial-analysis/coverage-statistics.md#gpuspatialinterferencesensitivity) | Spillover difference-in-differences for up to 16 supplied GPU exposure mappings, with effects, CR1 errors and treatment-by-exposure support. |
| `gpu-spatial-analysis` | `GPUSpatialLagImpacts` | [Contract](./gpu-spatial-analysis/operators-regression.md#gpuspatiallagimpacts) | Average direct, indirect and total impacts of the predictors of a spatial lag model `y = rho W y + X beta + e` (LeSage and Pace 2009), from a fit table and the power traces of `W`. |
| `gpu-spatial-analysis` | `GPUSpatialLagMaximumLikelihood` | [Contract](./gpu-spatial-analysis/operators-regression.md#gpuspatiallagmaximumlikelihood) | Maximum-likelihood estimator of the spatial lag model `y = rho W y + X b + e`, `e ~ N(0, s2 I)` (Anselin 1988; spreg `ML_Lag` with `method='full'`, whose exact log-determinant is replaced here by a truncated trace series). Nothing is read back. |
| `gpu-spatial-analysis` | `GPUSpatialLaggedRegression` | [Contract](./gpu-spatial-analysis/operators-regression.md#gpuspatiallaggedregression) | Appends selected spatially lagged predictors to the design and fits an SLX, spatial Durbin or spatial Durbin error model. |
| `gpu-spatial-analysis` | `GPUSpatialPanelErrorMaximumLikelihood` | [Contract](./gpu-spatial-analysis/coverage-statistics.md#regimes-panels-and-sur) | Fixed-effects spatial-error Gaussian ML: y_it = alpha_i + X_it beta + u_it, u_t = lambda W u_t + epsilon_t. |
| `gpu-spatial-analysis` | `GPUSpatialPanelErrorRandomEffectsMaximumLikelihood` | [Contract](./gpu-spatial-analysis/operators-regression.md#gpuspatialpanelerrorrandomeffectsmaximumlikelihood) | Fits a balanced spatial-error panel with independent unit random intercepts using a bounded likelihood grid search and optional entity- or time-clustered covariance. |
| `gpu-spatial-analysis` | `GPUSpatialPanelLagMaximumLikelihood` | [Contract](./gpu-spatial-analysis/coverage-statistics.md#random-and-unit-effects-spatial-lag-maximum-likelihood) | Balanced spatial lag ML, random or unit effects. |
| `gpu-spatial-analysis` | `GPUSpatialPanelRegression` | [Contract](./gpu-spatial-analysis/statistical-expansion.md#pooled-spatial-panels-and-regimes) | Pooled spatial-lag panel 2SLS: y_t = rho W y_t + X_t beta + intercept + e_t. |
| `gpu-spatial-analysis` | `GPUSpatialRegimeRegression` | [Contract](./gpu-spatial-analysis/statistical-expansion.md#pooled-spatial-panels-and-regimes) | Fully varying spatial-regime OLS: separate intercept and slopes for each supplied region. |
| `gpu-spatial-analysis` | `GPUSpatialRegressionDiagnostics` | [Contract](./gpu-spatial-analysis/operators-regression.md#gpuspatialregressiondiagnostics) | Spatial diagnostics for an ordinary least squares fit (spreg `diagnostics_sp`: `LMtests` and `MoranRes`): LM-lag, LM-error, robust LM-lag, robust LM-error, LM-SARMA, and Moran's I of the residuals with its regression-residual mean, variance, normal z and p-value. This is the GeoDa "fit OLS, then which spatial model?" panel. |
| `gpu-spatial-analysis` | `GPUSpatialSyntheticControl` | [Contract](./gpu-spatial-analysis/coverage-statistics.md#gpuspatialsyntheticcontrol) | Small-panel synthetic control with in-space placebos, or spillover difference-in-differences with clustered standard errors. |
| `gpu-spatial-analysis` | `GPUSpatialTwoStageLeastSquares` | [Contract](./gpu-spatial-analysis/operators-regression.md#gpuspatialtwostageleastsquares) | Spatial two-stage least squares for the lag model `y = rho W y + X b + e` (spreg `GM_Lag` with `w_lags = 1`). The endogenous regressor `W y` is instrumented with `[1, X, W X]` (the lag of every predictor, never of the intercept). |
| `gpu-spatial-analysis` | `GPUSpatialWeightsTraces` | [Contract](./gpu-spatial-analysis/operators-regression.md#gpuspatialweightstraces) | Powers of a spatial weights matrix: the traces `tr(W^q)` and the sums `1' W^q 1` for `q = 1..Q`, the inputs of spatial-lag log-determinants and of direct/indirect/total impacts (see and `GPUSpatialLagImpacts`). |

#### Spatial statistics

| Entry | Exports | Reference | Input or calculation |
| --- | --- | --- | --- |
| `gpu-spatial-analysis` | `addContiguityOrderCorrelogramRecipe` | [Contract](./gpu-spatial-analysis/geographical-detector-redcap-entropy.md#correlogram-over-contiguity-orders-addcontiguityordercorrelogramrecipe) | Spatial correlogram over contiguity orders: global Moran's I with analytic inference for the neighbors at exactly 1, 2, ..., `maximumOrder` steps, each with row-standardised weights (`libpysal` `higher_order` rings and `esda.Moran`). |
| `gpu-spatial-analysis` | `GPUAnalysisContiguityStatistics` | [Contract](./gpu-spatial-analysis/analysis-experience.md#gpuanalysiscontiguitystatistics) | Composes GPUContiguityWeights, GPUSpatialWeightsSummary and GPUColumnQuantiles for AX profiles. |
| `gpu-spatial-analysis` | `GPUAnalysisSpacing` | [Contract](./gpu-spatial-analysis/analysis-experience.md#gpuanalysisspacing) | Full-population spacing through graph-owned sort, scan, reduction and indexed neighbour search. GPUNeighborSearch composes the published GPUGridIndex; no CPU position or status readback occurs. Distinct locations get a second indexed k=1 search, so duplicate-heavy data retains its spacing. |
| `gpu-spatial-analysis` | `GPUAssuncaoReisStandardization` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuassuncaoreisstandardization) | Empirical-Bayes standardized rates of Assuncao and Reis (1999), the transformation behind `esda.Moran_Rate` and `esda.Moran_Local_Rate`. |
| `gpu-spatial-analysis` | `GPUBayesianChangeAccumulation` | [Contract](./gpu-spatial-analysis/change-points-and-expectation-based-scan.md#gpubayesianchangeaccumulation) | Publishes per-epoch disappearance, modification and combined change probabilities from caller-supplied evidence. |
| `gpu-spatial-analysis` | `GPUBYM2ConditionalMode` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpubym2conditionalmode) | Conditional Poisson posterior mode on a connected weighted graph of 2–16 areas, with fixed BYM2 mixing and precision. |
| `gpu-spatial-analysis` | `GPUCategoryPairCounts` | [Contract](./gpu-spatial-analysis/geographical-detector-redcap-entropy.md#spatial-entropy-gpuspatialentropy-and-gpucategorypaircounts) | Counts, over the links of a weights graph, how often a row of category `a` is linked to a row of category `b`, and the rows per category. It is the join-count table of a categorical map and the common input of the spatial entropy and the colocation quotient. |
| `gpu-spatial-analysis` | `GPUChunkedSpatialWeightsAlgebra` | [Contract](./gpu-spatial-analysis/operators-weights.md#gpuchunkedspatialweightsalgebra) | The row-local operations of over chunked weights: `union`, `intersection`, `difference`, `symmetricDifference`, `selfWeight` and `subgraph`. |
| `gpu-spatial-analysis` | `GPUChunkedSpatialWeightsTransform` | [Contract](./gpu-spatial-analysis/operators-weights.md#gpuchunkedspatialweightstransform) | of chunked weights. `row`, `binary` and `kernel` are row-local and run the whole-CSR transform once per chunk. |
| `gpu-spatial-analysis` | `GPUChunkedSpatialWeightsTranspose` | [Contract](./gpu-spatial-analysis/operators-weights.md#gpuchunkedspatialweightstranspose) | Transposes chunked spatial weights into packed or chunked CSR. |
| `gpu-spatial-analysis` | `GPUChunkedSpatialWeightsValidation` | [Contract](./gpu-spatial-analysis/operators-weights.md#gpuchunkedspatialweightsvalidation) | over a chunked CSR. The validation is one implementation that accepts whole or chunked weights (whole weights are a single chunk); this class is the chunked-typed form kept for existing callers, and `new GPUSpatialWeightsValidation({weights})` with chunked weights is equivalent. |
| `gpu-spatial-analysis` | `GPUClassAssignment` | [Contract](./gpu-spatial-analysis/operators-dynamics.md#gpuclassassignment) | Assigns each row of a column the class of the shared breaks, clamped to `0..k-1` (infinities clamp to the end classes). NaN and masked rows get . When `k` is 0 every row gets that value. |
| `gpu-spatial-analysis` | `GPUClassificationFit` | [Contract](./gpu-spatial-analysis/operators-dynamics.md#gpuclassificationfit) | Goodness of fit of a classification, matching mapclassify 2.11 `Classifier.adcm` / `get_adcm()`, `get_gadf()` and `get_tss()`: |
| `gpu-spatial-analysis` | `GPUColocationQuotient` | [Contract](./gpu-spatial-analysis/colocation-category-dependence-adaptive-density.md#gpucolocationquotient) | Colocation quotient of a categorical point (or area) set over a weights graph, after Leslie and Kronenfeld (2011), "The colocation quotient: a new measure of spatial association between categorical subsets of points", Geographical Analysis 43(3). |
| `gpu-spatial-analysis` | `GPUColocationQuotientInference` | [Contract](./gpu-spatial-analysis/colocation-category-dependence-adaptive-density.md#gpucolocationquotientinference) | Tests weighted global and local colocation quotients by fixed-frequency random labeling. |
| `gpu-spatial-analysis` | `GPUContiguityWeights` | [Contract](./gpu-spatial-analysis/operators-weights.md#gpucontiguityweights) | Polygon contiguity weights (the PySAL `Queen` / `Rook` equivalent) written as a CSR whose rows are the polygon FEATURES. |
| `gpu-spatial-analysis` | `GPUContinuousSpatialSample` | [Contract](./gpu-spatial-analysis/point-process.md#continuous-line-and-area-survey-frames) | Continuous random-shift probability sampling. |
| `gpu-spatial-analysis` | `GPUContinuousSurveyResponse` | [Contract](./gpu-spatial-analysis/point-process.md#gpucontinuoussurveyresponse) | Fills primary survey response shortfalls with ordered same-stratum reserves and carries source rows and supplied finite inclusion probabilities. |
| `gpu-spatial-analysis` | `GPUEmergingHotSpots` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuemerginghotspots) | ArcGIS-style emerging hot spot analysis over a dense space-time cube with lattice or CSR neighborhoods. |
| `gpu-spatial-analysis` | `GPUEmpiricalBayesRates` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuempiricalbayesrates) | Global empirical-Bayes rate standardization and smoothing for rate variables, matching PySAL esda `smoothing.assuncao_rate` (used by `Moran_Rate` and `Moran_Local_Rate` with `adjusted=True`) and `smoothing.Empirical_Bayes`. |
| `gpu-spatial-analysis` | `GPUExpectationBasedSpaceTimeScan` | [Contract](./gpu-spatial-analysis/change-points-and-expectation-based-scan.md#expectation-based-scan-gpuexpectationbasedspacetimescan) | Expectation-based space-time scan with Fast Subset Scan (Neill 2012), in the prospective form of surveillance: every time window ends at the last bucket. |
| `gpu-spatial-analysis` | `GPUGammaStatistic` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuspatialpearson-and-gpugammastatistic) | A Gamma-type statistic over directed weighted edges. |
| `gpu-spatial-analysis` | `GPUGeographicalDetector` | [Contract](./gpu-spatial-analysis/geographical-detector-redcap-entropy.md#geographical-detector-gpugeographicaldetector) | Factor detector of the geographical detector (Wang, Li, Christakos et al. 2010; Wang, Zhang and Fu 2016): the q statistic of a stratification of one response variable, with its non-central F statistic and non-centrality parameter. |
| `gpu-spatial-analysis` | `GPUGlobalPermutationTest` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpulocalpermutationtest-and-gpuglobalpermutationtest) | Global permutation inference (esda `p_sim`, `z_sim`) for Moran's I, Geary's C, Getis-Ord General G, bivariate Moran's I and Lee's L, with the reference distribution and its histogram. |
| `gpu-spatial-analysis` | `GPUGlobalSpatialStatistics` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuglobalspatialstatistics) | Global spatial autocorrelation from a CSR and a value column: Moran's I, Geary's C, Getis-Ord General G, bivariate Moran's I and join counts, each with its analytic expectation, variance, z-score and normal p-value (`alternative`, default two-sided). |
| `gpu-spatial-analysis` | `GPUHotSpotAnalysis` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuhotspotanalysis-and-gpulocalmoran) | Getis-Ord Gi* local hot spot analysis on caller-supplied spatial weights. |
| `gpu-spatial-analysis` | `GPUInhomogeneousPointPattern` | [Contract](./gpu-spatial-analysis/point-process.md#intensity-and-polygon-corrections) | Polygon-window intensity, inhomogeneous K and pair correlation with border, translation or isotropic correction. |
| `gpu-spatial-analysis` | `GPUJacquezTest` | [Contract](./gpu-spatial-analysis/operators-dynamics.md#gpunearrepeatknox-gpulocalknox-and-gpujacqueztest) | Jacquez k-nearest-neighbor test for space-time interaction (pointpats `jacquez`): the number `J` of (event, neighbor) pairs where the neighbor is among the `k` nearest events of the event in space (the `neighbors` list) and among its `k` nearest events in time. |
| `gpu-spatial-analysis` | `GPUKnoxTest` | [Contract](./gpu-spatial-analysis/operators-dynamics.md#gpuknoxtest-and-gpumanteltest) | Knox space-time interaction test (pointpats `Knox`): the number `X` of event pairs that are close in space (the `pairs` list) and also close in time (`/t_i - t_j/ <= timeThreshold`), with the classic expectation and a Monte Carlo reference distribution. |
| `gpu-spatial-analysis` | `GPULatticeWeights` | [Contract](./gpu-spatial-analysis/operators-weights.md#gpulatticeweights) | Regular-grid contiguity weights (the PySAL `lat2W` equivalent) written as a CSR. |
| `gpu-spatial-analysis` | `GPULISAMarkov` | [Contract](./gpu-spatial-analysis/operators-dynamics.md#gpuspatialmarkov-and-gpulisamarkov) | LISA Markov (Rey 2001, giddy `LISA_Markov`): transition counts between local Moran quadrants of consecutive periods. Each period runs `GPULocalMoran` on its slice of `values` (moments and significance per period, as esda would per year), and a `GPUTransitionMatrix` counts moves between the states. |
| `gpu-spatial-analysis` | `GPULocalCategoryConfiguration` | [Contract](./gpu-spatial-analysis/colocation-category-dependence-adaptive-density.md#gpulocalcategoryconfiguration) | Tests undirected join counts and the Pearson discrepancy within a neighborhood at fixed local category frequencies. |
| `gpu-spatial-analysis` | `GPULocalCategoryDependence` | [Contract](./gpu-spatial-analysis/colocation-category-dependence-adaptive-density.md#gpulocalcategorydependence) | Local indicators for categorical data (LICD), local composition part: for each row, how many of its neighbours share its category, and how unusual that is against the category's global share. |
| `gpu-spatial-analysis` | `GPULocalGeary` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpulocalgeary) | Local Geary `c_i = sum_j w_ij (z_i - z_j)^2`, where `z` is standardized by the population variance of the analysis rows. |
| `gpu-spatial-analysis` | `GPULocalKnox` | [Contract](./gpu-spatial-analysis/operators-dynamics.md#gpunearrepeatknox-gpulocalknox-and-gpujacqueztest) | Local Knox statistic (pointpats `KnoxLocal`): for every event, the number of its spatial neighbors (the row of the `pairs` list) that are also close in time, `/t_i - t_j/ <= timeThreshold`, with conditional permutation inference per event. |
| `gpu-spatial-analysis` | `GPULocalMoran` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuhotspotanalysis-and-gpulocalmoran) | Local Moran's I (LISA) on caller-supplied spatial weights, with an analytic z-score and HH/LL/HL/LH quadrants. |
| `gpu-spatial-analysis` | `GPULocalPermutationTest` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpulocalpermutationtest-and-gpuglobalpermutationtest) | Conditional-permutation (pseudo p-value) inference for local Moran's I, local Geary (with the optional `classes` output), local Getis-Ord G / G*, local bivariate Moran, Lee's local L and the univariate and bivariate local join counts, all with the same conditional-randomization scheme. |
| `gpu-spatial-analysis` | `GPULocalSpatialHeteroscedasticity` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpulocalspatialheteroscedasticity) | LOSH H_i = weightedMean_j(/y_j - weightedMean_k(y_k)/^a) / mean(residual^a). |
| `gpu-spatial-analysis` | `GPULocationChangePoints` | [Contract](./gpu-spatial-analysis/change-points-and-expectation-based-scan.md#per-location-change-points-gpulocationchangepoints) | Per-location change points by unpruned optimal partitioning (Jackson et al. |
| `gpu-spatial-analysis` | `GPULOSHResidualPermutationTest` | [Contract](./gpu-spatial-analysis/losh-residual-permutation.md#conditional-losh-residual-inference) | Computes descriptive LOSH and tests its fixed normalized residual field by conditional sampling without replacement. |
| `gpu-spatial-analysis` | `GPUMantelTest` | [Contract](./gpu-spatial-analysis/operators-dynamics.md#gpuknoxtest-and-gpumanteltest) | Mantel test of space-time interaction (pointpats `Mantel`): the Pearson correlation `r` between spatial distances `d_ij` and absolute time differences `/t_i - t_j/` over the listed pairs `i < j`, with a Monte Carlo reference from `P` swap-or-not permutations of the times. |
| `gpu-spatial-analysis` | `GPUMapColoring` | [Contract](./gpu-spatial-analysis/operators-weights.md#gpumapcoloring) | Greedy parallel graph coloring of polygon contiguity (Jones-Plassmann, largest degree first), so adjacent polygons never share a color: the classic "map coloring" for choropleth-free categorical maps. |
| `gpu-spatial-analysis` | `GPUMultimodalAnalogueSearch` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpumultimodalanaloguesearch) | Ranks geographic analogues by feature-block distance, with optional spatial filtering and a per-block explanation. |
| `gpu-spatial-analysis` | `GPUMultipleTestingAdjustment` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpumultipletestingadjustment) | Multiple-testing adjustment of per-row p-values on the GPU: Bonferroni, Holm, Benjamini-Hochberg and Benjamini-Yekutieli (see for the exact formulas, which match statsmodels `multipletests`). |
| `gpu-spatial-analysis` | `GPUMultivariateLocalGeary` | [Contract](./gpu-spatial-analysis/statistical-expansion.md#local-variability) | Mean across variables of row-standardized local Geary. |
| `gpu-spatial-analysis` | `GPUNearestFeatureWeights` | [Contract](./gpu-spatial-analysis/operators-joins.md#gpunearestfeatureweights) | Adapter from the k-nearest output of to a CSR: libpysal 4.15 `KNN` / `Graph.build_knn` for features of any kind (points, lines, polygons), with the join's exact geometry distances. |
| `gpu-spatial-analysis` | `GPUNearRepeatKnox` | [Contract](./gpu-spatial-analysis/operators-dynamics.md#gpunearrepeatknox-gpulocalknox-and-gpujacqueztest) | Near-repeat Knox table: for every cell of distance band by time band, the number of event pairs in the cell and a Monte Carlo p-value per cell. The pair counts are exact integers. |
| `gpu-spatial-analysis` | `GPUNeighborhoodSummary` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuneighborhoodsummary) | Per-row summaries of a neighborhood over a CSR: the generalized spatial lag family (momepy `describe`, libpysal `lag_categorical`). |
| `gpu-spatial-analysis` | `GPUNeighborSearch` | [Contract](./gpu-spatial-analysis/operators-weights.md#gpuneighborsearch) | Builds CSR neighborhoods from planar or longitude/latitude points. Choose k-nearest neighbors for fixed neighbor counts or radius mode for distance support; the spatial context defines distance units. |
| `gpu-spatial-analysis` | `GPUObjectLineageChange` | [Contract](./gpu-spatial-analysis/change-points-and-expectation-based-scan.md#gpuobjectlineagechange) | Joins live lineage history to selected object IDs and publishes per-epoch observations and Bayesian change posteriors. |
| `gpu-spatial-analysis` | `GPUOPTICS` | [Contract](./gpu-spatial-analysis/point-process.md#optics-ordering) | Exact bounded OPTICS with deterministic (reachability, input-row) frontier ties. |
| `gpu-spatial-analysis` | `GPUPettittTest` | [Contract](./gpu-spatial-analysis/change-points-and-expectation-based-scan.md#pettitt-test-gpupettitttest) | Pettitt (1979) non-parametric single change point test per location. `U_t = sum_{i<=t} sum_{j>t} sign(x_i - x_j)` runs in exact integers over the finite series (ties contribute 0; NaN is skipped), one invocation and `sliceCount^2` comparisons per cell. The p-value is the usual asymptotic approximation; it is two-sided. |
| `gpu-spatial-analysis` | `GPUPoissonDiskSample` | [Contract](./gpu-spatial-analysis/point-process.md#gpupoissondisksample) | Seeded planar point sampling with minimum spacing and bounded coverage. |
| `gpu-spatial-analysis` | `GPUPoissonDiskSampleElimination` | [Contract](./gpu-spatial-analysis/point-process.md#gpupoissondisksampleelimination) | Weighted elimination over supplied planar candidates, with exact-count status and retained source IDs. |
| `gpu-spatial-analysis` | `GPUPointPatternEnvelope` | [Contract](./gpu-spatial-analysis/point-process.md#simulation-curves-and-global-tests) | Pointwise envelopes and global deviation or extreme-rank tests, with optional extreme-rank-length tie breaking. |
| `gpu-spatial-analysis` | `GPUQuantileLISA` | [Contract](./gpu-spatial-analysis/quantile-lisa.md#gpuquantilelisa) | Univariate or multivariate selected-quantile conditional local join counts. |
| `gpu-spatial-analysis` | `GPURasterFalseDiscoveryRateMask` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpurasterfalsediscoveryratemask) | Field significance of a p-value raster: the multiple-testing adjustment of every tested cell (`GPUMultipleTestingAdjustment`: Bonferroni, Holm, Benjamini-Hochberg, Benjamini-Yekutieli) and a significance mask `adjusted <= alpha`, which is statsmodels' `reject`. |
| `gpu-spatial-analysis` | `GPURoseStatistic` | [Contract](./gpu-spatial-analysis/operators-statistics.md#additional-spatial-statistics-and-bounded-optimization) | Directional or axial Rose statistic for planar line segments. |
| `gpu-spatial-analysis` | `GPUSpaceTimeCrossCorrelation` | [Contract](./gpu-spatial-analysis/space-time-statistics.md#cross-correlation-per-location-gpuspacetimecrosscorrelation) | Time-series cross-correlation per location over a set of lags (STX-02), with false discovery control across locations and lags. |
| `gpu-spatial-analysis` | `GPUSpaceTimeHawkes` | [Contract](./gpu-spatial-analysis/space-time-hawkes.md#gpuspacetimehawkes) | Space-time Hawkes process fitted by expectation-maximization with bounded parent windows (Veen and Schoenberg 2008 for the EM; the exponential-Gaussian kernel is the fixed-kernel special case of the ETAS family, without magnitudes, which are later work). |
| `gpu-spatial-analysis` | `GPUSpaceTimeLocalMoran` | [Contract](./gpu-spatial-analysis/space-time-statistics.md#lagged-and-differential-local-moran-gpuspacetimelocalmoran) | Lagged and differential local Moran of one period of a space-time cube (STX-02). |
| `gpu-spatial-analysis` | `GPUSpatialBalancedSample` | [Contract](./gpu-spatial-analysis/point-process.md#spatial-probability-sampling) | Finite-point stratified spatially ordered probability sampling. |
| `gpu-spatial-analysis` | `GPUSpatialEmpiricalBayesRates` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuspatialempiricalbayesrates) | Spatial (neighborhood-pooled) rate smoothing, matching PySAL esda 2.10 `smoothing.Spatial_Rate` and `smoothing.Spatial_Empirical_Bayes`. |
| `gpu-spatial-analysis` | `GPUSpatialEntropy` | [Contract](./gpu-spatial-analysis/geographical-detector-redcap-entropy.md#spatial-entropy-gpuspatialentropy-and-gpucategorypaircounts) | Global spatial entropy of a categorical map over a weights graph: the Shannon entropy of the categories, the co-occurrence entropy of the category pairs at the links (Leibovici 2009) and the mutual information between a link's two category labels. |
| `gpu-spatial-analysis` | `GPUSpatialLag` | [Contract](./gpu-spatial-analysis/operators-weights.md#gpuspatiallag) | Spatial lag `lag_i = sum_j w_ij y_j` (PySAL `lag_spatial`) for a . |
| `gpu-spatial-analysis` | `GPUSpatialMarkov` | [Contract](./gpu-spatial-analysis/operators-dynamics.md#gpuspatialmarkov-and-gpulisamarkov) | Spatial Markov (Rey 2001, giddy `Spatial_Markov`): transition counts of a variable's classes conditioned on the class of the spatial lag at the start of each transition. |
| `gpu-spatial-analysis` | `GPUSpatialPearson` | [Contract](./gpu-spatial-analysis/operators-statistics.md#gpuspatialpearson-and-gpugammastatistic) | Weighted Pearson correlation across directed spatial edges `(i,j)`: the weighted covariance of `x_i` and `y_j`, divided by their weighted edge standard deviations. This definition is bounded to `[-1, 1]`, is valid for asymmetric weights, and returns NaN for zero edge weight or variance. |
| `gpu-spatial-analysis` | `GPUSpatialSampleLocalVariance` | [Contract](./gpu-spatial-analysis/point-process.md#gpuspatialsamplelocalvariance) | Local-neighborhood design variance of a Horvitz–Thompson total for one finite stratum. |
| `gpu-spatial-analysis` | `GPUSpatialScanStatistic` | [Contract](./gpu-spatial-analysis/change-points-and-expectation-based-scan.md#prospective-mode-of-gpuspatialscanstatistic) | Kulldorff's spatial and space-time scan statistic (SaTScan; CARTO `DETECT_SPACETIME_ANOMALIES`) over zones, which are cells or points, with the Poisson, Bernoulli (Kulldorff 1997) or space-time permutation (Kulldorff et al. 2005) model. |
| `gpu-spatial-analysis` | `GPUSpatialWeightsAlgebra` | [Contract](./gpu-spatial-analysis/operators-weights.md#gpuspatialweightsalgebra) | Algebra on : set operations, higher orders, self weights, subgraphs and block weights, producing a new CSR on the GPU with a bounded output and an overflow flag. |
| `gpu-spatial-analysis` | `GPUSpatialWeightsSummary` | [Contract](./gpu-spatial-analysis/operators-weights.md#gpuspatialweightssummary) | Per-frame: weights and symmetryTolerance. Compile-time: view shapes and chunk layout. |
| `gpu-spatial-analysis` | `GPUSpatialWeightsTransform` | [Contract](./gpu-spatial-analysis/operators-weights.md#gpuspatialweightstransform) | Transforms spatial weights on the GPU: row standardization, binarization, distance kernels and symmetrization of a (the PySAL `transform` and `Kernel` equivalents). |
| `gpu-spatial-analysis` | `GPUSpatialWeightsTranspose` | [Contract](./gpu-spatial-analysis/operators-weights.md#gpuspatialweightstranspose) | Per-frame: CSR contents and symmetryTolerance. Compile-time: view shapes, columnCount and which optional outputs are present. Numeric tolerances use the same GPUParameterBuffer layout as getGPUSpatialWeightsTransposeParameterValues. |
| `gpu-spatial-analysis` | `GPUSpatialWeightsValidation` | [Contract](./gpu-spatial-analysis/operators-weights.md#gpuspatialweightsvalidation) | Checks the invariants on the GPU, for CSR that was built elsewhere and uploaded (producers in this package already guarantee them). |
| `gpu-spatial-analysis` | `GPUTransitionDiagnostics` | [Contract](./gpu-spatial-analysis/operators-dynamics.md#gputransitionmatrix) | Diagnostics of a transition-count tensor: homogeneity of the conditional matrices, steady states of the pooled and conditional chains, and a minimum-cell-count count. |
| `gpu-spatial-analysis` | `GPUTransitionMatrix` | [Contract](./gpu-spatial-analysis/operators-dynamics.md#gputransitionmatrix) | Exact class transition counts across periods (giddy `Markov`): how many locations moved from class `a` at period `t` to class `b` at period `t + periodLag`, summed over all `t`, with row-normalized probabilities. |

#### Topology

| Entry | Exports | Reference | Input or calculation |
| --- | --- | --- | --- |
| `gpu-spatial-analysis` | `GPUBufferSurface` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpupolygonoverlay-and-gpubuffersurface) | Builds polygon buffer surfaces for lines and polygons. |
| `gpu-spatial-analysis` | `GPUBufferSurfaceWithMembership` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpubuffersurfacewithmembership) | Builds bounded planar buffers with optional per-feature distances and dissolve, and pairs output polygons with original features that share interior area or length. |
| `gpu-spatial-analysis` | `GPUCoverageDissolve` | [Contract](./gpu-spatial-analysis/operators-lines.md#gpucoveragedissolve) | Dissolves a polygon coverage by label: GeoPandas `dissolve(by=..., method='coverage')` and Shapely `coverage_union_all` per label. |
| `gpu-spatial-analysis` | `GPUCoverageSimplification` | [Contract](./gpu-spatial-analysis/operators-lines.md#gpucoveragesimplification) | Gap-free polygon-coverage simplification (the Shapely `simplify_coverage` and PostGIS `ST_CoverageSimplify` idea): every arc shared by two polygons is simplified once, so both neighbours keep identical vertices along it. |
| `gpu-spatial-analysis` | `GPUCoverageValidity` | [Contract](./gpu-spatial-analysis/operators-validity.md#gpucoveragevalidity) | Validates a polygon coverage: Shapely `coverage_is_valid` and `coverage_invalid_edges` (GEOS `CoverageValidator`), reported per ring segment. |
| `gpu-spatial-analysis` | `GPUGeometryPredicates` | [Contract](./gpu-spatial-analysis/operators-validity.md#gpugeometrypredicates) | Returns source-aligned geometry predicates and structural counts. Use aligned geometry pairs for exact-coordinate equality; use a spatial predicate join to discover matching feature pairs. |
| `gpu-spatial-analysis` | `GPUGeometryValidity` | [Contract](./gpu-spatial-analysis/operators-validity.md#gpugeometryvalidity) | Computes a per-feature validity bitmask for polygons, multipolygons, linestrings and points: the GPU analog of the checks behind PostGIS `ST_IsValidDetail`, Shapely `explain_validity` and turf `kinks`. `issueCode` is diagnostic; optional `validity` can be used as the next operation's mask. |
| `gpu-spatial-analysis` | `GPULineNoding` | [Contract](./gpu-spatial-analysis/operators-cells.md#gpulinenoding-gpupolygonize-and-gpumakevalid) | Nodes arbitrary finite planar linework and emits one atomic row for every segment between consecutive distinct noded vertices (a repeated vertex yields no zero-length row). Crossings, touches and both ends of collinear overlaps reuse the exact-or-uncertain predicates of `GPUSegmentIntersection` through `GPULineSplit`. |
| `gpu-spatial-analysis` | `GPUMakeValid` | [Contract](./gpu-spatial-analysis/operators-cells.md#gpulinenoding-gpupolygonize-and-gpumakevalid) | Topology repair that rebuilds valid polygons from arbitrary, possibly invalid polygon boundaries, independently for each source feature. |
| `gpu-spatial-analysis` | `GPUPolygonize` | [Contract](./gpu-spatial-analysis/operators-cells.md#gpulinenoding-gpupolygonize-and-gpumakevalid) | General bounded polygonization of planar linework. |
| `gpu-spatial-analysis` | `GPUPolygonOverlay` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpupolygonoverlay-and-gpubuffersurface) | General polygon Boolean overlay over a snap-rounded planar arrangement. |
| `gpu-spatial-analysis` | `GPUPolygonOverlayWithMembership` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpupolygonoverlaywithmembership) | Computes planar polygon overlay and pairs assembled polygons with original features that share interior area. |
| `gpu-spatial-analysis` | `GPUProbabilisticGeometry` | [Contract](./gpu-spatial-analysis/operators-geometry.md#gpuprobabilisticgeometry) | Evaluates distance, half-plane, segment-buffer and polygon probabilities for aligned planar pairs with isotropic Gaussian point error. |
| `gpu-spatial-analysis` | `GPUSegmentIntersection` | [Contract](./gpu-spatial-analysis/operators-validity.md#gpusegmentintersection) | Finds every intersecting pair of line segments between two geometries, or within one. |
| `gpu-spatial-analysis` | `GPUSegmentRingAssembly` | [Contract](./gpu-spatial-analysis/operators-cells.md#gpusegmentringassembly) | Chains directed boundary segments into closed rings on the GPU. |
| `gpu-spatial-analysis` | `GPUWindingNumber` | [Contract](./gpu-spatial-analysis/winding-number.md#gpuwindingnumber) | Measures signed winding and thresholded containment against planar rings or oriented triangle meshes. |

#### Workflow

| Entry | Exports | Reference | Input or calculation |
| --- | --- | --- | --- |
| `gpu-spatial-analysis` | `addCellFlowTopologyRecipe` | [Contract](./gpu-spatial-analysis/expansion-recipes.md#cell-flow-topology) | R11: preserves the original OD table and separately aggregates actual neighboring-cell flows. |
| `gpu-spatial-analysis` | `addChangeOfSupportRecipe` | [Contract](./gpu-spatial-analysis/recipes.md#addchangeofsupportrecipe) | Change of support recipe: transfer values between two polygon zone systems by area. |
| `gpu-spatial-analysis` | `addClusterAndOutlineRecipe` | [Contract](./gpu-spatial-analysis/recipes.md#addclusterandoutlinerecipe) | Cluster and outline recipe: DBSCAN clusters, per-cluster summaries, convex hulls and their area, perimeter and centroid. |
| `gpu-spatial-analysis` | `addDasymetricRedistributionRecipe` | [Contract](./gpu-spatial-analysis/recipes.md#recipe-settings-and-stage-props) | Fractional source support -> ancillary eligibility -> weighted areal interpolation -> mass ledger. |
| `gpu-spatial-analysis` | `addDrainageNetworkRecipe` | [Contract](./gpu-spatial-analysis/expansion-recipes.md#drainage-network-analysis) | One complete planar D8 domain; graph-owned outputs can feed rendering or explicit readback copies. |
| `gpu-spatial-analysis` | `addExcessRiskRecipe` | [Contract](./gpu-spatial-analysis/rate-mapping.md#rate-mapping-recipes) | Appends observed/expected excess risk E_i / (P_i * sum(E) / sum(P)). |
| `gpu-spatial-analysis` | `addExposureByZoneRecipe` | [Contract](./gpu-spatial-analysis/expansion-recipes.md#exposure-by-administrative-area) | Denominators retain population with missing hazards; observed coverage is returned separately. |
| `gpu-spatial-analysis` | `addFleetDwellRecipe` | [Contract](./gpu-spatial-analysis/recipes.md#addfleetdwellrecipe) | Fleet dwell recipe (stops variant): where do vehicles stop and for how long, per zone. |
| `gpu-spatial-analysis` | `addFleetDwellZoneEventsRecipe` | [Contract](./gpu-spatial-analysis/operators-lines.md#gpuzoneevents) | Fleet dwell recipe (zone events variant): enter and exit events of tracks against zones, dwell per (track, zone) and a per-zone roll-up. |
| `gpu-spatial-analysis` | `addHotSpotAnalysisRecipe` | [Contract](./gpu-spatial-analysis/recipes.md#addhotspotanalysisrecipe) | Hot spot analysis recipe: points on a study area, or a raster, to Getis-Ord Gi* hot and cold spots, optionally confirmed by conditional permutation and colored by class breaks. |
| `gpu-spatial-analysis` | `addInterpolationDiagnosticsRecipe` | [Contract](./gpu-spatial-analysis/expansion-recipes.md#interpolation-diagnostics) | Ordinary kriging and leave-one-out diagnostics, with no hidden fitting or readback. |
| `gpu-spatial-analysis` | `addLocalFrameRecipe` | [Contract](./gpu-spatial-analysis/operators-lines.md#addlocalframerecipe) | Select a bounded mean-sphere AEQD or WGS84 LAEA frame from a wrapped extent and run a row-preserving planar operation with inverse projection. |
| `gpu-spatial-analysis` | `addLocalVariabilityRecipe` | [Contract](./gpu-spatial-analysis/expansion-recipes.md#local-variability-comparison) | Compare local mean association with local dispersion on the same explicit graph and complete input mask. |
| `gpu-spatial-analysis` | `addPeriodComparisonRecipe` | [Contract](./gpu-spatial-analysis/recipes.md#addperiodcomparisonrecipe) | Period comparison recipe: two periods of events to a classified, colored change map. |
| `gpu-spatial-analysis` | `addPointsInPolygonsChoroplethRecipe` | [Contract](./gpu-spatial-analysis/recipes.md#addpointsinpolygonschoroplethrecipe) | Points-in-polygons choropleth recipe: points to a per-polygon statistic to class breaks to colors. |
| `gpu-spatial-analysis` | `addRasterZonalDistributionRecipe` | [Contract](./gpu-spatial-analysis/expansion-recipes.md#zonal-distributions) | Whole-cell, unweighted distributions, with native-band validity and calibration applied first. |
| `gpu-spatial-analysis` | `addRateClusterMapRecipe` | [Contract](./gpu-spatial-analysis/recipes.md#addrateclustermaprecipe) | Rate cluster map recipe: counts and populations to significant local Moran clusters of empirical-Bayes rates, colored by quadrant (esda `Moran_Local_Rate`). |
| `gpu-spatial-analysis` | `addRegionalRasterChangeRecipe` | [Contract](./gpu-spatial-analysis/expansion-recipes.md#regional-raster-change) | Two-period raster differences over common support, with independently reported coverage. |
| `gpu-spatial-analysis` | `addRegressionKrigingRecipe` | [Contract](./gpu-spatial-analysis/interpolation-expansion.md#addregressionkrigingrecipe) | OLS point trend plus local simple kriging of residuals, with conditional residual variance. |
| `gpu-spatial-analysis` | `addShorelineChangeRecipe` | [Contract](./gpu-spatial-analysis/recipes.md#addshorelinechangerecipe) | Casts directed planar transects, selects the most seaward crossing on each acquisition, and estimates signed endpoint and ordinary regression rates for up to 64 dates. |
| `gpu-spatial-analysis` | `addSpaceTimeHotSpotsRecipe` | [Contract](./gpu-spatial-analysis/operators-statistics.md#addspacetimehotspotsrecipe) | Space-time hot spot recipe: timestamped events to an ArcGIS-style emerging hot spot map. |
| `gpu-spatial-analysis` | `addSpatialRateRecipe` | [Contract](./gpu-spatial-analysis/rate-mapping.md#rate-mapping-recipes) | Appends scale * (E_i + sum neighbors E) / (P_i + sum neighbors P), never an average of rates. |
| `gpu-spatial-analysis` | `addSpatialRegressionRecipe` | [Contract](./gpu-spatial-analysis/recipes.md#addspatialregressionrecipe) | Spatial regression recipe: OLS, spatial dependence diagnostics on its residuals, a GPU-written specification decision, a residual local Moran map, and optionally geographically weighted local fits. |
| `gpu-spatial-analysis` | `addStraightLineCatchmentsRecipe` | [Contract](./gpu-spatial-analysis/recipes.md#addstraightlinecatchmentsrecipe) | Straight-line catchments recipe: nearest-facility zones on a raster and what falls in each. |
| `gpu-spatial-analysis` | `addSurfacePreparationRecipe` | [Contract](./gpu-spatial-analysis/expansion-recipes.md#surface-preparation-with-provenance) | Continuous-surface repair with original validity and independent fill/filter provenance. |
| `gpu-spatial-analysis` | `addZonalDistributionRecipe` | [Contract](./gpu-spatial-analysis/expansion-recipes.md#zonal-distributions) | Assigns each point to one feature (the join's deterministic ownership rule), then computes unweighted zone distributions. |

## Browse by data and task

These chooser links mirror the sidebar and point to the task guides. Coverage and recordings stay
with their related task groups.

### Start and choose

- [Analysis model](./model.md)

### Analysis core chooser

- [Shared fitting kernels](./analysis-core/fitting-kernels.md)
- [Dirty-region invalidation](./analysis-core/dirty-region-invalidation.md)
- [Ensemble Kalman filter](./analysis-core/ensemble-kalman-filter.md)
- [Particle-filter localization](./analysis-core/ensemble-kalman-filter.md#gpuparticlefilterlocalization)
- [Neural compute kernels](./analysis-core/neural-kernels.md)
- [GPU active sets](./analysis-core/active-sets.md)
- [Certified float32 decisions](./analysis-core/certified-decision.md)
- [Neural decoder kernels](./analysis-core/neural-decode.md)
- [Byte-pair tokenization](./analysis-core/byte-pair-tokenizer.md)
- [Perception scheduling](./analysis-core/perception-scheduler.md)
- [Camera geometry contracts](./analysis-core/camera-geometry.md)

### Spatial analysis chooser

#### Spatial analysis: Start and choose

- [GPU Spatial Analysis](./gpu-spatial-analysis/README.md)
- ["GPU Spatial Analysis concepts"](./gpu-spatial-analysis/concepts.md)
- [Spatial perception queries](./gpu-spatial-analysis/spatial-perception-query.md)
- [Analysis experience vocabulary](./gpu-spatial-analysis/analysis-experience.md)
- [Selected spatial operator families](./gpu-spatial-analysis/operators.md)

#### Spatial analysis: Join and select

- ["GPU Spatial Analysis: Spatial joins"](./gpu-spatial-analysis/operators-joins.md)
- ["GPU Spatial Analysis: Geometry validity & intersections"](./gpu-spatial-analysis/operators-validity.md)

#### Spatial analysis: Measure and construct geometry

- ["GPU Spatial Analysis: Geometry utilities"](./gpu-spatial-analysis/operators-geometry.md)
- [Winding number](./gpu-spatial-analysis/winding-number.md)
- ["GPU Spatial Analysis: Lines & trajectories"](./gpu-spatial-analysis/operators-lines.md)
- [Geodesic precision (CR01)](./gpu-spatial-analysis/geodesic-precision.md)
- [Global coordinates, spherical geometry and S2 analysis](./gpu-spatial-analysis/global-coordinates.md)
- [GPU geometry refinement](./gpu-geometry-refinement.md)
- [Geometry refinement computation lenses](./gpu-spatial-analysis/geometry-refinement-lenses.md)

#### Spatial analysis: Build neighborhoods and cells

- ["GPU Spatial Analysis: Spatial weights"](./gpu-spatial-analysis/operators-weights.md)
- [GPUAnalysisContiguityStatistics](./gpu-spatial-analysis/gpu-analysis-contiguity-statistics.md)
- [GPUChunkedSpatialWeightsTranspose](./gpu-spatial-analysis/chunked-spatial-weights-transpose.md)
- [Spatial weights helper conventions](./gpu-spatial-analysis/spatial-weights-audit.md)
- ["GPU Spatial Analysis: Cells (DGGS)"](./gpu-spatial-analysis/operators-cells.md)
- [HEALPix cells and DGGS-JSON zone data](./gpu-spatial-analysis/healpix-cells-dggs-json.md)

#### Spatial analysis: Test spatial patterns

- ["GPU Spatial Analysis: Spatial statistics"](./gpu-spatial-analysis/operators-statistics.md)
- [GPUQuantileLISA](./gpu-spatial-analysis/quantile-lisa.md)
- [Geographical detector, constrained single linkage, spatial entropy and the contiguity-order correlogram](./gpu-spatial-analysis/geographical-detector-redcap-entropy.md)
- [Colocation quotient, local category dependence and adaptive-bandwidth density](./gpu-spatial-analysis/colocation-category-dependence-adaptive-density.md)
- [Conditional LOSH residual inference](./gpu-spatial-analysis/losh-residual-permutation.md)
- [GPUDorlingCartogram](./gpu-spatial-analysis/gpu-dorling-cartogram.md)
- [GPUFlowCartogram](./gpu-spatial-analysis/gpu-flow-cartogram.md)
- [GPUCartogramQualityReport](./gpu-spatial-analysis/gpu-cartogram-quality-report.md)
- [Rate mapping recipes](./gpu-spatial-analysis/rate-mapping.md)
- [Point process contributors](./gpu-spatial-analysis/point-process.md)

#### Spatial analysis: Estimate and validate

- ["GPU Spatial Analysis: Density & interpolation"](./gpu-spatial-analysis/operators-density.md)
- ["GPU Spatial Analysis: Regression"](./gpu-spatial-analysis/operators-regression.md)
- [Adaptive generalized geographically weighted regression](./gpu-spatial-analysis/adaptive-generalized-gwr.md)
- [Spatial panel unit fixed effects](./gpu-spatial-analysis/panel-fixed-effects.md)
- [Instrumental-variable robust covariance](./gpu-spatial-analysis/instrumental-variables-covariance.md)
- [Proper scoring rules](./gpu-spatial-analysis/scoring-rules.md)
- [Sinkhorn divergence between spatial distributions (STM-09)](./gpu-spatial-analysis/sinkhorn-divergence.md)
- [Point-cloud Sinkhorn transport](./gpu-spatial-analysis/sinkhorn-divergence.md#gpupointcloudsinkhorn)
- [Bounded GPU interpolation and simulation](./gpu-spatial-analysis/interpolation-expansion.md)
- [Vecchia likelihood (STM-07)](./gpu-spatial-analysis/vecchia-likelihood.md)
- [Gaussian random fields](./gpu-spatial-analysis/gaussian-random-field.md)
- [Bounded statistical estimation and validation](./gpu-spatial-analysis/coverage-statistics.md)
- [Spatial fold designs and nested interpolation validation](./gpu-spatial-analysis/spatial-validation-advanced.md)
- [Executable interpolation lenses](./gpu-spatial-analysis/interpolation-lenses.md)

#### Spatial analysis: Analyze change over time

- [Temporal context](./gpu-spatial-analysis/temporal-context.md)
- [Synthetic control and spillover difference-in-differences](./gpu-spatial-analysis/coverage-statistics.md#gpuspatialsyntheticcontrol)
- [Space-time weights, lagged and differential local Moran, cross-correlation](./gpu-spatial-analysis/space-time-statistics.md)
- [Space-time clustering](./gpu-spatial-analysis/space-time-clustering.md)
- [Space-time kernel density, relative risk, K function and Diggle test](./gpu-spatial-analysis/space-time-density-and-k-function.md)
- [Change points and the expectation-based scan](./gpu-spatial-analysis/change-points-and-expectation-based-scan.md)
- [Space-time Hawkes process (STM-08)](./gpu-spatial-analysis/space-time-hawkes.md)
- ["GPU Spatial Analysis: Distribution dynamics & space-time tests"](./gpu-spatial-analysis/operators-dynamics.md)

#### Spatial analysis: Analyze tracks and accessibility

- [Home ranges and trajectory recursions](./gpu-spatial-analysis/home-ranges-and-recursions.md)

- [Movement semantics](./gpu-spatial-analysis/movement-semantics.md)
- [Finite-size Lyapunov exponent](./gpu-spatial-analysis/finite-size-lyapunov.md)
- [Track similarity: EDR, ERP, SSPD and bounded search](./gpu-spatial-analysis/track-similarity-measures.md)
- [Trajectory estimation, restriction and search](./gpu-spatial-analysis/movement-coverage.md)
- ["GPU Spatial Analysis: Accessibility & change of support"](./gpu-spatial-analysis/operators-accessibility.md)

#### Spatial analysis: Compose urban and landscape workflows

- ["GPU Spatial Analysis: Recipes"](./gpu-spatial-analysis/recipes.md)
- [Geospatial workflow recipes](./gpu-spatial-analysis/expansion-recipes.md)
- [Dasymetric redistribution](./gpu-spatial-analysis/dasymetric-redistribution.md)
- [Urban morphology recipes](./gpu-spatial-analysis/urban-morphology.md)
- [Landscape ecology recipes](./gpu-spatial-analysis/landscape-ecology.md)
- [Urban morphology and landscape ecology computation lenses](./gpu-spatial-analysis/urban-ecology-lenses.md)
- [Geospatial expansion computation lenses](./gpu-spatial-analysis/expansion-lenses.md)

#### Spatial analysis: Coordinate and capability coverage

- [Spatial frames](./gpu-spatial-analysis/spatial-frames.md)
- [Geospatial coverage expansion](./gpu-spatial-analysis/coverage-expansion.md)
- [Local variability, point patterns and spatial regression extensions](./gpu-spatial-analysis/statistical-expansion.md)

### Network chooser

#### Network: Start and choose

- [GPU Network](./gpu-network/README.md)
- ["GPU Network concepts"](./gpu-network/concepts.md)
- ["GPU Network operators"](./gpu-network/operators.md)

#### Network: Route and measure access

- [Network time geography](./gpu-network/network-time-geography.md)

- [Alternative routes](./gpu-network/alternative-routes.md)
- [Overture transportation extracts](./gpu-network/overture-transportation-extract.md)
- [K-shortest simple paths](./gpu-network/k-shortest-paths.md)

#### Network: Analyze topology and spatial patterns

- [GPUNetworkLouvain](./gpu-network/louvain.md)
- [Visibility graph and network centrality](./gpu-network/visibility-graph.md)
- [Network structure, routes and spatial topology extensions](./gpu-network/expansion.md)
- [Network point processes](./gpu-network/point-process.md)

#### Network: Analyze movement and flows

- [Origin-destination flow models](./gpu-network/origin-destination-flow-models.md)
- [Map-matched edge volumes](./gpu-network/map-matched-edge-volumes.md)

- [Bounded network optimization and trajectory analysis](./gpu-network/network-movement-coverage.md)
- [Network and movement measurements](./gpu-network/network-movement-benchmarks.md)

#### Network: Inspect recorded outputs and status

- ["Network status and count checks"](./gpu-network/status-oracles.md)

### Terrain chooser

#### Terrain: Start and choose

- [GPU Terrain](./gpu-terrain/README.md)
- ["GPU Terrain concepts"](./gpu-terrain/concepts.md)
- ["GPU Terrain operators"](./gpu-terrain/operators.md)

#### Terrain: Route water and compare surfaces

- [Height above drainage over D-infinity flow](./gpu-terrain/height-above-drainage.md)
- [Terrain processing](./gpu-terrain/terrain-processing.md)
- [Terrain hydrology recordings](./gpu-terrain/expansion-lenses.md)

#### Terrain: Inspect recorded outputs and status

- [Terrain output oracles](./gpu-terrain/output-oracles.md)
- [Terrain status and count evidence](./gpu-terrain/status-and-count-evidence.md)

### Raster analysis chooser

#### Raster analysis: Start and choose

- [Raster analysis](./gpu-raster/README.md)
- [Raster analysis operations](./gpu-raster/operations.md)
- [GPURaster analysis contributors](./gpu-raster/operations-analysis.md)
- [Spatially blocked raster training samples](./gpu-raster/training-samples.md)

#### Raster analysis: Prepare surfaces and geometry

- [Raster, terrain and geometry expansion](./gpu-raster/expansion.md)
- [Raster contrast equalization](./gpu-raster/contrast-equalization.md)
- [Nodata filling](./gpu-raster/fill-nodata.md)
- [GPURasterTileReprojection](./gpu-raster/tile-reprojection.md)
- [Label surface nets](./gpu-raster/label-surface-nets.md)
- [Raster operation recordings](./gpu-raster/expansion-lenses.md)

#### Raster analysis: Summarize zones and local structure

- [GPURasterFractionalZonalDistribution](./gpu-raster/fractional-zonal-distribution.md)
- [GPURasterFractionalCategoricalStatistics](./gpu-raster/fractional-categorical-statistics.md)
- [Focal cross-band statistics](./gpu-raster/focal-pairs.md)
- [Raster patch metrics and sieving](./gpu-raster/raster-patches.md)
- [GPUIsolines: seam-safe tiles and vector overlays](./gpu-raster/isolines-tiles.md)
- [Spectral raster filtering](./gpu-raster/spectral-filter.md)

#### Raster analysis: Compare spectra and embeddings

- [Monocular depth](./gpu-raster/monocular-depth.md)
- [Multiview depth](./gpu-raster/multiview-depth.md)
- [Calibrated plane-sweep depth](./gpu-raster/plane-sweep-depth.md)
- [Promptable image segmentation](./gpu-raster/segment-anything.md)
- [SAM 2.1 promptable image segmentation](./gpu-raster/segment-anything-2.md)
- [Promptable video segmentation](./gpu-raster/segment-anything.md#gpuvideosegmentanything)
- [Tiled instance segmentation](./gpu-raster/segment-anything.md#addinstancesegmentationrecipe)
- [Sparse image feature matching](./gpu-raster/image-feature-match.md)
- [Monocular metric image geometry](./gpu-raster/image-geometry.md)
- [Depth-assisted frame odometry](./gpu-raster/depth-odometry.md)
- [Dense image features](./gpu-raster/image-dense-features.md)
- [Raster model tensor I/O](./gpu-raster/model-tensor.md)
- [Image skyline detection](./gpu-raster/image-skyline.md)
- [Sky segmentation and guided filtering](./gpu-raster/sky-segmentation.md)
- [Depth-guided image dehazing](./gpu-raster/image-haze-fit.md)

- [Calibrated spectral indices](./gpu-raster/spectral-indices.md)
- [Embedding raster codecs](./gpu-raster/raster-embedding-codecs.md)
- [Embedding rasters](./gpu-raster/raster-embeddings.md)
- [Raster neural fields](./gpu-raster/neural-field.md)
- [Raster reconstruction error](./gpu-raster/representation-error.md)
- [Bounded remote-sensing contributors](./gpu-raster/remote-sensing.md)

#### Raster analysis: Analyze time and transport

- [Raster diffusion](./gpu-raster/raster-diffusion.md)
- [Acoustic wave propagation](./gpu-raster/acoustic-wave-field.md)
- [Wave refraction and breaking](./gpu-raster/wave-refraction.md)
- [Phase-resolving nearshore waves](./gpu-raster/nearshore-waves.md)
- [Spectral raster Poisson solve](./gpu-raster/spectral-poisson.md)

- [Terrain wind projection](./gpu-raster/terrain-wind.md)

- [View-factor radiosity](./gpu-raster/view-factor-radiosity.md)
- [Gray–Scott reaction–diffusion](./gpu-raster/operations-analysis.md#gpureactiondiffusion)
- [Physarum transport network](./gpu-raster/physarum-network.md)
- [Raster optical flow](./gpu-raster/optical-flow.md)
- [BootsTAPIR video point tracking](./gpu-raster/video-point-tracking.md)
- [Flow-map and particle diagnostics](./gpu-raster/flow-map-and-particle-diagnostics.md)

- [Raster time series](./gpu-raster/raster-time-series.md)
- [Raster change monitoring](./gpu-raster/raster-change-monitoring.md)
- [Raster EOF analysis and lagged correlation](./gpu-raster/raster-eof-analysis.md)

#### Prepare frames and ground language

- [Text-guided instance pointing](./gpu-raster/text-pointing.md)
- [SmolVLM](./gpu-raster/smolvlm.md)
- [Florence-2](./gpu-raster/florence2.md)
- [Video frame tensors](./gpu-raster/video-frame-tensor.md)
- [Camera rig frames](./gpu-raster/camera-rig-frames.md)
- [Rig extrinsic calibration](./gpu-raster/rig-extrinsic-calibration.md)

#### Link camera views and build maps

- [Point attribute sampling](./gpu-raster/point-attribute-sample.md)
- [Cross-view point queries](./gpu-raster/cross-view-point-query.md)
- [Epipolar feature search](./gpu-raster/epipolar-feature-search.md)
- [Depth unprojection](./gpu-raster/depth-unprojection.md)
- [Depth TSDF fusion and distance fields](./gpu-raster/depth-tsdf-fusion.md)
- [Bird’s-eye-view fusion](./gpu-raster/birds-eye-view-fusion.md)
- [Place recognition](./gpu-raster/place-recognition.md)
- [Pose graph optimization](./gpu-raster/pose-graph-optimization.md)

#### Propagate and evaluate perception

- [Depth reprojection](./gpu-raster/depth-reprojection.md)
- [Object and mask propagation](./gpu-raster/object-propagation.md)
- [Depth scale consistency](./gpu-raster/depth-scale-consistency.md)
- [Perception evaluation metrics](./gpu-raster/perception-metrics.md)

### Dataframe analysis chooser

- [GPU Dataframe analysis contributors](./gpu-dataframe-analysis.md)
- [Streaming window aggregation](./gpu-dataframe-analysis.md#gpustreamingwindowaggregation)

- [GPUCoregionalizationFit](./dataframe-analysis/coregionalization-fit.md)
- [Random-effects spatial panel error](./gpu-spatial-analysis/operators-regression.md#gpuspatialpanelerrorrandomeffectsmaximumlikelihood)

- [Forest inference](./forest-inference.md)
- [Permutation feature importance](./gpu-dataframe-analysis.md#gpupermutationimportance)

- [GPUVariableStandardization](./variable-standardization.md)

### Geospatial chooser

- [Geospatial analysis](./geospatial.md)
- [Adaptive S2 predicates](./geospatial.md#gpuadaptives2predicatefilter)
- [Budgeted S2 covering minimization](./geospatial.md#cpus2coveringminimizationoperation)
- [GeoParquet ingestion](./geospatial.md#gpugeoparquettable)

### Point cloud analysis chooser

- [Point cloud analysis](./pointcloud-analysis.md)
- [3D object boxes](./pointcloud-analysis/object-boxes-3d.md)
- [3D object relations](./pointcloud-analysis/object-relations.md)
- [3D object tracks](./pointcloud-analysis/object-tracks-3d.md)
- [Multi-camera object association](./pointcloud-analysis/multi-camera-association.md)
- [3D object box transforms](./pointcloud-analysis/object-box-transform.md)
- [Perception box record adapter](./pointcloud-analysis/perception-metrics-adapters.md)

### Gaussian splat analysis chooser

- [Gaussian splat analysis](./splat-analysis.md)
- [Walkable floors and capsule clearance](./splat-analysis.md#gpusplatwalkablesurface)
- [Gaussian splat transport morphing](./splat-analysis.md#gpusplattransportmorph)
- [Gaussian splat transport within compatibility blocks](./splat-analysis.md#gpusplatblockedtransportmorph)
- [Splat surface area, geometric distances and signed distance fields](./splat-analysis.md#gpusplatmeasurement)
- [Calibrate monocular depth against terrain and lift foreground splats](./splat-analysis.md#gpudepthterrainanchor)

### Computation records and views chooser

- [Computation record](./computation-record.md)

- [Computation views authoring guide](./computation-views.md)
- [GPU resident selection masks](./computation-views.md#resident-selection-masks)

### Shared guides

- [Analysis modules](./README.md)
- [Operation forms and CPU twins](./operation-forms-and-cpu-twins.md)
- [Source topology and wide numeric profiling](./reused-analysis-preparation.md)
- [GPU spatial analysis cross-reference](./gpu-spatial-analysis-cross-reference.md)

### Recordings index

Browse [all recorded computations](/explore/) or open task-specific collections below. Each
recording sits beside the corresponding operation contract; absence of a recording is not absence
of an export.

- [Geospatial expansion computation lenses](./gpu-spatial-analysis/expansion-lenses.md)
- [Geometry refinement computation lenses](./gpu-spatial-analysis/geometry-refinement-lenses.md)
- [Executable interpolation lenses](./gpu-spatial-analysis/interpolation-lenses.md)
- [Urban morphology and landscape ecology computation lenses](./gpu-spatial-analysis/urban-ecology-lenses.md)
- ["Network status and count checks"](./gpu-network/status-oracles.md)
- [Terrain hydrology recordings](./gpu-terrain/expansion-lenses.md)
- [Terrain output oracles](./gpu-terrain/output-oracles.md)
- [Raster operation recordings](./gpu-raster/expansion-lenses.md)
