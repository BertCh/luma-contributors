# GIS workspace API

Use `AnalysisWorkspace` for a self-contained map. For controls outside the map,
move state to the nearest common parent with `useMapWorkspace` and pass the returned
controller to `MapWorkspaceView`. Both use the same history, filters and tools.
The view manages its own analysis provider and uses local map context.

```tsx
import {
  MapWorkspaceView, useMapWorkspace, type MapDataset
} from '@luma-contributors/react/workspace';

function Survey({sites}: {sites: MapDataset}) {
  const workspace = useMapWorkspace([sites]);
  const {current, rows, updateFilters, clearFilters} = workspace;
  return (
    <section>
      <button disabled={!current?.keys.includes('status')} onClick={() => updateFilters({
        attributes: {match: 'all', rules: [{field: 'status', operator: 'equals', value: 'open'}]}
      })}>Open sites</button>
      <button onClick={clearFilters}>Reset</button>
      <output>{rows.length} matching features</output>
      <div style={{height: 540}}><MapWorkspaceView workspace={workspace} /></div>
    </section>
  );
}
```

The map fills a **definite parent height**. Its panels collapse based on the container's
width, not the window's. `initialLayers` seeds state once. A new array on each render
does not reload data. For an empty map call `useMapWorkspace()` or mount `<AnalysisWorkspace />`.
Use immutable input features and replace edited data rather than mutating cached geometry.

## Processing

Use **Toolbox** to run a method on map features and **Model builder** to connect
multiple operations. The [processing guide](PROCESSING.md) covers supported inputs,
execution limits and a host-side `runTool` example. The workspace subpath also
exports `processingTools`, `getToolDefaults`, `getToolIssue`, `readWorkflow`
and `runWorkflow`.

A host can pass `labRequest` with a tool ID such as `{toolId: 'local-moran'}`
or a tab such as `{tab: 'Discover'}`. Each new request object opens the panel beside the map.
Keep its identity stable between requests. Use `catalogBridge` to provide
contributor inspection, plan authoring and example availability in Discover.

## Controller

| Read | Change |
| --- | --- |
| `layers` (top first), `active` (ID), `current` (layer or undefined) | `addLayer(dataset)`, `activateLayer(id)`, `moveLayer(id, -1 or 1)`, `toggleLayer(id)`, `renameLayer(id, name)`, `removeLayer(id)` |
| `current.style`, `current.encoding` | `setLayerStyle(id, style)` takes a complete style. Opacity, size and outline edits reuse the encoding. |
| `filters`, `filtered`, `rows`, `included` (set), `selected` (index or null) | `updateFilters(patch)`, `clearFilters()`, `selectRow(index or null)` |
| `processing` (pinned tools, workflow, history) | `setProcessing(update)` |
| `canUndo`, `canRedo` | `undo()`, `redo()`, `drawFeature(feature)`, `restoreLayers(text)` |

`addLayer` returns the new layer. Its optional second argument is the ID of the input to
hide when adding a derived layer. Keep this ID when starting asynchronous work. The reducer
applies the result to the latest stack, not a captured array. Active-layer callbacks for
selection and filtering do not apply to a different layer after switching.

Filtering never renumbers rows. `rows` indexes the original `current.features`; `selected`
clears if it falls outside the new filter. Changing layers resets the active filter. Changing
the style field clears range and legend filters; new class breaks clear only the legend filter.
The last 25 layer edits retain their own filter and selection snapshots.
The controller copies filter ranges, row sets and attribute rules when they
are submitted. Selection and filter changes on their own create no history entries. A new layer edit clears redo.

`saveMapLayers(layers)` writes the version 1 `.lumamap` document. `loadMapLayers(text)`
validates and returns a new stack; `restoreLayers(text)` replaces the controller's stack in
one undoable edit. The format stores data, computed properties, styles, order and visibility,
not transient IDs, filters, history, camera, host topology or contributor plans.

## Attribute queries and field calculations

```ts
import {parseMapFeatures} from '@luma-contributors/react/map';
import {createMapLayer, filterMapRows, calculateField, runMapAnalysis}
  from '@luma-contributors/react/workspace';

const sites = createMapLayer({name: 'Sites', features: parseMapFeatures(
  'lon,lat,zone,cases,population\n-71,42,01,4,200\n-71.1,42,01,3,100\n-72,42,02,0,0'
)}, 'sites');
const rows = filterMapRows(sites, {attributes: {match: 'all', rules: [
  {field: 'zone', operator: 'equals', value: '01'},
  {field: 'population', operator: 'above', value: 0}
]}});
const rates = calculateField(sites, 'per 1,000', {
  operator: 'multiply', left: 1000,
  right: {operator: 'divide', left: {field: 'cases'}, right: {field: 'population'}}
}, rows);
const neighborhood = await runMapAnalysis(createMapLayer(rates, 'rates'), {
  type: 'lag', field: 'per 1,000', meters: 10000
});
```

The two selected sites have rates 20 and 30. Each has just the other as its neighbor,
so the new field holds 30 and 20. These calls work outside React. The synchronous
field calculator runs on the host. The asynchronous operation returns host features.

- `match` is `all` or `any`. An empty rule list imposes no constraint. Text operators
  `equals`, `notEqual`, `contains` and `startsWith` ignore case but preserve leading zeros.
  Numeric operators `below`, `atMost`, `above`, `atLeast` and inclusive `between` accept
  numeric cells and finite numeric strings. Only `missing` matches absent, null, blank or
  nonfinite cells. `present` is its inverse. Unknown fields and reversed bounds are errors.
- Attribute results intersect with free text `query`, an inclusive `range` on the color
  field (first numeric column for a solid color), `category`, `spatial` row IDs, and
  `time` on `timeField`. Date strings without an explicit offset use UTC. A null spatial
  filter includes all rows; an empty set includes none.
- `FieldExpression` accepts finite numbers, `{field}` and nested `{operator, left, right}`
  nodes. Operators are `add`, `subtract`, `multiply`, `divide`, `percentChange`
  (`100 × (left − right) / right`) and `normalizedDifference` (`(left − right) / (left + right)`).
  There is no string evaluator. Missing operands and nonfinite outputs become `null`.
  Choose a new property name. All-undefined calculations report an error instead of
  silently coloring the result by another field.

## Map operations

**Analyze** and **Quick find** use the same operation list for the active
rows. A mixed layer filtered to points can feed a grid or a join with a polygon
layer. Numeric choices require a finite value in the current rows. A neighbor
mean needs two and a z-score needs variation. Separate target layers use all
their rows, including when hidden on the map. Joins list targets whose bounds
intersect the input first. Overlap of bounds alone cannot establish a match.
Disjoint bounds guarantee zero counts and trigger a warning. If a filter invalidates a chosen
field or the user removes a target, the form keeps the selection and explains
how to restore or replace it. With no matches the user can clear the filters
without losing the tool settings.

When embedding `SpatialTools`, pass `initialOperation` to open a specific
form. Key it by layer ID and change the key to start a fresh form. Host tools
supplied through `renderAnalysis` control their own field and device checks.

`runMapAnalysis(layer, operation, rows?, options?)` (also exported as `runMapOperation`)
prefers the registered WebGPU engine for compatible inputs and resolves to a
`MapDataset`. Set `options.engine` to `'CPU'` or `'WebGPU'` to require that engine.
An explicit WebGPU request fails on unsupported inputs. Supply `options.device` to
borrow a device. Automatic mode uses CPU for nested expressions and preserves
first-encounter grid order. For a two-field calculation, Automatic can select
WebGPU, which rounds operands and intermediate results to float32. Use
`runMapAnalysis(layer, operation, rows, {engine: 'CPU'})` to get the host
arithmetic used by `calculateField`. See the [engine table](ENGINES.md) for
precision and input differences. The **Analyze** panel calls the same function.
Omit rows to use all features. A nonempty subset establishes a new output row
space. The source layer stays intact.

| `type` | Other properties | Output |
| --- | --- | --- |
| `extract`, `centers` | — | Filtered features, or their geographic bounding-box midpoints |
| `measure` | — | `lengthMeters` and `areaSquareMeters`; use lines or polygons |
| `grid`, `buffer` | `meters` | Occupied point cells with counts, or per-feature buffers |
| `join` | `target`, optional point `field` | Counts or [point statistics](MAP.md#spatial-operations) per polygon. Filters apply only to the active input; the target is used in full. |
| `calculate` | new `field`, `expression` | New numeric property. CPU uses `calculateField`. Compatible two-field expressions can run with float32 arithmetic on WebGPU. |
| `rank`, `standardize` | numeric `field` | Midranks or population z-scores on the subset |
| `lag` | numeric `field`, `meters` | Mean of other finite observations within the specified radius and the corresponding `spatialWeights` |

`createDistanceBandWeights(features, meters, maximumEdges?)` indexes feature bounding-box
centers on a unit sphere and checks great-circle distances. The radius is inclusive; no
self edges are added. The default cap is one million directed edges. CPU
distance bands and CPU workspace polygon joins also stop after five million
index candidates.
This is not polygon adjacency or a significance test. For custom topology pass a
[host weights matrix](STATISTICS.md) aligned to `MapDataset.features`. **Relationship**
can then compare a column with the mean of its visible neighbors. The stored lag field is a snapshot. The interactive comparison recomputes
when filters change. A count-only polygon join replaces earlier summary fields
on a live join output. If an imported or restored area has ambiguous summary
fields, rename them before joining.

## Import, explore and resume

- `ImportStudio` reviews a list of browser `File` objects. Supply `context` for the
  local inset, `onClose` to dismiss and `onImport(datasets)` for the accepted batch.
  The browser reads and parses files in memory. Skip invalid records explicitly in
  each file. Malformed documents and ambiguous coordinate mappings require correction.
  `workspace.addLayers(datasets)` constructs all layers before dispatching one history
  edit. The first becomes active. `addLayer` still accepts a single dataset.
- `DataProfile` uses the current row indices and full-layer bin boundaries. For
  numeric and date fields, shares use valid values as the denominator. Outlier
  thresholds use the full layer's quartiles. Values view distinguishes JSON types.
  `getProfileFields(layer)` and `getFieldProfile(layer, field, rows, asCategories?)`
  expose these counts and subsets to custom views. Attribute and result tables
  order finite decimals numerically, preserve unsafe integer strings as text
  and keep ties stable. Downloads use spreadsheet-safe CSV. Import
  `exportMapFeatures` from `@luma-contributors/react/map` and call
  `exportMapFeatures(features, 'csv', 'raw')` to preserve raw CSV cell values.
  Choose an explicit numeric time field when a layer uses numeric timestamps.
- `onFilter(indices, label)` supplies a snapshot of matching original row IDs. The
  workspace stores this as `filters.focus = {label, indices: new Set(indices)}`.
  Further drills narrow the snapshot. Clearing it keeps the spatial selection, search,
  attribute rules and time window. A different style field clears range and class
  constraints. Use `renderResults(workspace)` to add a domain-specific result view.
- `MapReport` receives a frozen image from `MapHandle.capture()`, the active layer,
  layer stack, matching row IDs, optional basemap credit and optional comparison
  encoding and split. Capture these together. Reports use the original class breaks,
  count matching rows across the layer and include credits. Increasing the output
  width improves the text resolution while the map retains the captured detail.

`saveMapProject(workspace, view)` returns a version 1 `.lumaproject` JSON string.
The view contains `camera` from `getCamera()`, `basemap`, `showLabels`, `showGrid`,
`comparison` (field or empty string) and `split` (0–1). The project embeds **all**
features, including filtered and hidden data. `loadMapProject(text)` restores fresh
layer IDs, validates the active layer index and view, rebuilds filter sets, recomputes
rows and rejects an excluded selection. `workspace.restoreProject(text)` commits the
data and filters as one undoable layer edit and returns the view for the host to apply.
Map navigation history stays separate from layer undo. Use filtered GeoJSON to share
only the matches. A project also saves pinned tools, the model and up to 40 Toolbox
runs with their settings and row selections. If a saved history input is
missing or differs from the recorded inputs, its replay is unavailable.
Recent result previews are session-only. Both document formats enforce a
64 MiB UTF-8 limit, eight million cells per layer and sixteen million cells
per document. Opening an older file without a sketch marker starts a new sketch.
A derived style whose saved field is missing falls back to solid color.
A project omits spatial weights, GPU resources, navigation history,
named bookmarks, planner drafts, recipe definitions and run notebooks.

## Proximity and scoring

| Map operation | Semantics and output |
| --- | --- |
| `{type: 'nearest', target}` | Adds `nearestIndex` (original zero-based target row), `nearestLabel` and `nearestMeters`. On CPU, the first target row wins exact ties. |
| `{type: 'catchment', target, meters, field?}` | Counts target centers within an inclusive radius in `nearbyCount`. A numeric target field adds `nearbyValid`, `nearbySum`, `nearbyMean`, `nearbyMin` and `nearbyMax`. Empty numeric summaries are null. |
| `{type: 'suitability', first, second, firstWeight, invertFirst?, invertSecond?}` | Adds `suitabilityScore`. The first field gets 0–100 percent of the weight. Each weighted field must vary over the complete pairs. Inversion favors smaller values. Incomplete rows score null. |

Both proximity searches use spherical distances between geographic bounding-box
centers. A separate target contributes all features. The active layer as target uses
the input subset and excludes each row from its own search. The CPU searches
stop after five million index candidates, including repeated probes, and yield
periodically between origins on the main thread. Use
`runMapAnalysis(layer, operation, rows, {engine: 'CPU'})` to select this behavior.
WebGPU uses float32 centers and distances and has its own device and search
capacities. The [engine table](ENGINES.md) explains where proximity results can
differ. Pass `signal` and `onProgress(completed, total)` in the options to cancel
or track either search.

## Reusable map recipes

A recipe chains 1–16 map operations. Supply the input layer and optional
original row IDs at execution time. Compatible steps can run on WebGPU in
Automatic mode. Pass `{engine: 'CPU'}` as part of the fourth argument to
`runMapRecipe` to use CPU throughout. The trace names the engine for each step.

```ts
import {
  loadMapRecipe, runMapRecipe, saveMapRecipe, type MapRecipe, type MapWorkspace
} from '@luma-contributors/react/workspace';

async function previewBusyCells(workspace: MapWorkspace, signal: AbortSignal) {
  if (workspace.current?.kind !== 'point') throw new Error('Choose points.');
  const recipe: MapRecipe = {
    name: 'Busy cells',
    steps: [
      {type: 'grid', meters: 5000},
      {type: 'filter', field: 'count', operator: 'atLeast', value: 3},
      {type: 'rank', field: 'count'}
    ]
  };
  const text = saveMapRecipe(recipe);
  const {dataset, preview, trace} = await runMapRecipe(
    workspace.current, loadMapRecipe(text), workspace.rows, {signal}
  );
  return {dataset, preview, trace};
}
```

The first step consumes the input selection. Subsequent steps use every row of the
preceding output. Supported steps are extract, centers, measure, grid, buffer, rank,
standardize, lag, two-column calculation and an inclusive numeric threshold filter.
The runner snapshots the recipe, validates each step and reports one-based step
numbers, input and output counts, field and elapsed milliseconds. `onStep` also
receives failed steps. Cancellation is cooperative between operations.

The workspace sets `mapOnRun` to add a successful recipe result directly to the map.
By default, a standalone `RecipeStudio` previews the last successful output and clears it on edits or input
changes. Only **Publish layer** calls `onPublish(dataset)`. A host can then call
`workspace.addLayer(dataset, sourceId)`. The contributor planner remains a separate
[design tool](OPERATORS.md) for specifying resource bindings.

**Recipe and layer name** updates as you type. In a calculation step, **New
field** commits when you leave the input or press Enter. **Radius** in a lag
step uses the same commit behavior. The editor predicts each step’s geometry
and numeric fields. For example, a grid
replaces the source columns with `count`, and measuring lines only produces
numeric `lengthMeters`. Imported or reordered steps with a missing field stay
editable. Their first error blocks execution until repaired. Checks that depend
on computed values, such as the number of matches after a threshold, run with
the recipe.

## Keep point analysis on the GPU

For an application that already has a GeoArrow table, use `createResidentPoints`
from `@luma-contributors/react/workspace`. It uploads one float32 XY buffer and
one float32 measurement buffer. An optional uint32 mask excludes invalid rows,
missing measurements and unselected observations. The result retains Arrow row
order and the geometry port's precision metadata. For geographic interpolation
use unshifted longitude and latitude. The caller owns the WebGPU device.

```ts
import {createIDWSession} from '@luma-contributors/react/interpolation';
import {createResidentPoints, runResidentTerrain} from '@luma-contributors/react/workspace';
import type {Device} from '@luma.gl/core/api';
import type {Table} from 'apache-arrow';

async function shadeElevation(device: Device, table: Table) {
  const points = await createResidentPoints(device, table, {valueColumn: 'elevation'});
  try {
    const session = await createIDWSession(device, {
      sampleCount: points.sampleCount,
      masked: points.masked,
      geographic: true,
      bounds: [-123, 37, -122, 38],
      width: 256,
      height: 256
    });
    try {
      return await runResidentTerrain(device, encoder =>
        session.encode(encoder, {...points, settings: {searchRadius: 10000}})
      );
    } finally {
      session.destroy();
    }
  } finally {
    points.destroy();
  }
}
```

Replace the bounds and radius in meters for your observations. Pass the returned
`terrain` and `source.bounds` to `TerrainMap` on the same device. Call the returned
`destroy()` on replacement or unmount. The terrain session pins its input through
the last layer lease. A retained buffer can still be overwritten by another run
of its producer. Keep the producer idle while encoding and submitting.

For live numeric or time ranges, `createMapRangeSession(device, {values})` uploads
a column once. Call `encode(encoder, {minimum, maximum})` on the same encoder as
a masked analysis. The result exposes a mask in input order, compact row IDs
and their count. Pass `{values, mask: points.mask}` to `createMapRangeSession`
to intersect the filter with GeoArrow validity on the GPU. Keep the points alive
through the last submission. Call `readRows()` only for a host consumer, and
`destroy()` on the range session when finished. See the
[combined example and submission check](test/atlas-surface.spec.ts).

A [resident SQL projection](DATAFRAME.md#filtering-resident-data-with-sql) can supply
the selection on its own through `createMapRangeSession(device, {selectionQuery, rowCount})`.
Pass `selectionQuery` with `values` to intersect its mask with range controls.
Use `run({parameters: {minimum: 10}})` to change a named SQL parameter.
The session preserves original IDs, including duplicates, in source order. Call
`readCount()` for a shared four-byte count or `readPage(offset, limit)` for a clipped
page of matching IDs. A new encoding invalidates previous reads. The workspace's
serializable filter state still requests the complete list of selected IDs.

`createResidentInterpolationSession` and `useResidentInterpolation` accept the same
`selectionQuery` in setup and `range.parameters` on each input. Match the SQL source
to the GeoArrow table row for row. Geometry and value validity, optional ranges and SQL
are combined on the GPU before IDW or kriging. Results expose the same paged selection.
The SQL editor keeps the CPU worker for its spatial functions and grouped map outputs.
It builds Arrow columns only for referenced fields on supported named projections.

For simultaneous time and numeric brushes, supply `secondaryValues` alongside
`values` and set `secondary: {minimum, maximum}` in the range settings. Atlas
prefers this GPU path for numeric and time brushes from 65,536 rows, individually
or together. Smaller inputs, text, category and spatial constraints use host
filtering. The controller commits the filter and selected IDs together. A
missing GPU falls back to the CPU. `updateFilters` remains synchronous.

## Resident results

`AnalysisWorkspace` and `MapWorkspaceView` accept `renderer="auto"` (default),
`"deck"` or `"canvas"`. The first two try Deck and report a Canvas fallback
if initialization, rendering or the device fails. The map status identifies
Canvas or WebGPU. The Toolbox result, history and SQL output label the engine
that ran. The workspace PNG and report capture the base map without transient
inspection or sketch overlays. Atlas leases a shared device for the map and
GPU tools. The Toolbox preview borrows that same device and creates a second
canvas context for its Deck layers. The main map keeps its default canvas.
Standalone callers can use `acquireSharedDevice(signal)` and call the returned `release()` in a
`finally` block. A device supplied with `provideSharedDevice(device)` is borrowed.
Withdraw it with `provideSharedDevice(null)` and keep it alive through pending runs.

In a React component under `Analysis`, call `useResidentTool(tool, input, values)`.
Keep the layer objects and row list stable until data or selection changes.
Views using the same tool, input and parameter values share a submission and
a result. Use the returned `result?.overlay` for the map and `result.readRows`
for a table. The hook retires the buffer with the last subscription. Retain it
explicitly if it needs to outlive the view. Set `{enabled: false}` as the fourth
argument to release the subscription.

For imperative rank or standardization, give `runResidentTool` the same inputs as `runTool`.
The result keeps the original feature geometry and a float32 value per selected
row on the GPU. The Toolbox preview already uses resident overlays. Materializing
a tool output adds a feature layer to the main workspace map. In a component
under `<Analysis device={result.device}>`, pass `result.overlay` to
`DeckMapViewport` as a layer. A tool preview needs no value
readback to draw. The following helper takes a prepared `ToolRun` with a numeric
`values.field`. Its caller owns the result.

```ts
import {processingTools, runResidentTool, type ToolRun} from '@luma-contributors/react/workspace';

async function rankForMap(input: ToolRun) {
  const tool = processingTools.find(item => item.id === 'rank')!;
  return runResidentTool(tool, input);
}
```

- For a table, `await result.readRows(0, Math.min(20, result.count))` returns
  original row IDs and values. Missing values become `null`.
- For project history or export, `await result.materialize()` reads all values
  and returns a serializable dataset. It does not run the tool again.
- Call `result.destroy()` when done. A longer-lived consumer calls `retain()`
  first and releases that lease on cleanup. Leases protect storage lifetime.
  Wait until consumers finish before overwriting a producer's buffer.
- Use `bindResidentMapColumn` for your own packed float32 buffer with STORAGE
  and COPY_SRC usage. Supply a two-value domain and two colors in `scale`.
  The producer retains ownership. Bind a particular revision with
  `bindResidentMapColumn(layer, {values: result.values, field, rows, scale, retain: result.retain, isCurrent: result.isCurrent})`.
  With this callback, binding and reads reject stale revisions. Omit `isCurrent`
  to bind the live contents, which a later run can overwrite.

## Update parameters without repacking observations

Inside an `Analysis` provider, interpolate an immutable GeoArrow point table and
compute terrain in one submission. Use the same XY units for bounds and radius.
Replace the table when observations change. Keep it stable for brush changes.

```ts
import type {Table} from 'apache-arrow';
import {useResidentInterpolation} from '@luma-contributors/react/workspace';

function useSurface(table: Table, minimum: number) {
  return useResidentInterpolation(
    {table, valueColumn: 'height', rangeColumn: 'observed', terrain: true,
     width: 256, height: 256, bounds: [0, 0, 5000, 5000]},
    {range: {minimum}, settings: {searchRadius: 250}}
  );
}
```

Read `result?.selection`, `result?.values` and `result?.terrain` from the hook
snapshot for downstream GPU work. IDW is the default. Kriging requires a
variogram. Outside React use `createResidentInterpolationSession`. For an existing
float32 grid, `createResidentRasterSession(device, {grid, steps})` chains gap fills
and focal statistics. Use `run({values})` for immediate submission or
`encode(encoder, {values})` to compose with another pass. Submit before reusing
buffers and destroy standalone sessions on cleanup.

React owns parameters, layer metadata, selection and user feedback. Linked
inspection can reuse a brush mask for GPU profiles and spatial lag. The profile
path reads summary statistics and quartiles for eligible float32 columns of
65,536 to 4,194,304 rows. Exact host statistics remain available for other inputs.
Relationship plots use instanced WebGPU drawing from 1,024 pairs with Canvas
fallback. Smaller plots use SVG. Picking, keyboard interaction and precise
diagnostics stay on the host. These thresholds are tuning choices.
