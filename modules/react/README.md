# React spatial analysis

The React workspace is GPU-first. Its map renders with deck.gl on WebGPU, and each
Toolbox tool has a WebGPU engine that runs on that same device, using
`@luma-contributors/analysis` contributors and luma.gl graph operations. Each tool also has a CPU
reference engine for comparison and fallback, and the map falls back to Canvas 2D
when WebGPU rendering is unavailable.

## Choose an engine

Select **Automatic**, **WebGPU** or **CPU** on the Toolbox form. From a host, set
`ToolRun.engine` to `'WebGPU'` or `'CPU'`. Workflow steps, the in-app assistant
and browser tools use the same optional `engine` setting. In particular,
`run_analysis_tool` accepts it directly and `run_analysis_pipeline` accepts
it on each step. Omit the setting for Automatic.

Automatic prefers WebGPU. It uses CPU when a WebGPU device is unavailable or
the tool rejects the input at a supported preflight limit. An implementation's
optional `supports(input)` checks whether it handles the supplied geometry and
settings. A successful preflight can still be followed by an execution error.
Explicit WebGPU requests report the reason they cannot run and can direct the
caller to CPU. Each successful Toolbox result names the engine that ran.
See [the engine table](ENGINES.md) for the methods and their differences and
[the processing guide](PROCESSING.md) for workflows, imports and SQL.

## Consume the workspace from source

This private workspace targets React 19.2+, deck.gl 10.0.0-alpha.4 and luma.gl
10.0.4. Use a client bundler that compiles TypeScript and JSX, handles CSS imports
and bundles browser module workers. TypeScript consumers need the Vite client
ambient declarations referenced by some components. The package is outside the
repository's package build and release artifacts.

The local verification gate checks the React source, typechecks the GIS example
in its own stage, runs `react` as the eighth Node chunk and includes the
package’s Chromium headless specs. It also checks the generated contributor
chart fields in a dedicated step. The [example guide](../../examples/deck/react-spatial-analysis/README.md#data-and-checks)
lists separate browser smoke checks.

## Choose an entry point

Import React hooks from `@luma-contributors/react` or a focused subpath. For custom
graphs, import contributors and recipes directly from their analysis entry points
and use `defineCommandPipeline` from `@luma-contributors/react/core`. A hook
subscribes to the pipeline. A layer or chart draws the result.

There are three different kinds of composition here:

- **Explore host data.** Start with `AnalysisWorkspace` or use `useMapWorkspace` to own the
  layer stack and filters. [Map operations](WORKSPACE.md) also work without mounting a view.
- **Run analysis.** Use a domain hook for one computation. [Compose typed pipelines](LOGICAL-GRAPHS.md#connect-existing-pipelines)
  to reuse existing sessions, or build one command graph when you need one submission.
- **Author a plan.** Use `ContributorWorkbench` and `PipelinePlanner` for a portable description
  of intent. [Inspect its inputs](OPERATORS.md#inspect-and-consume-a-version-1-document) before
  wiring resources. A plan is not executable code.

The root barrel covers execution, domain adapters, cartography and charts. Import the GIS,
planner, catalog and operator tools from their specific subpaths so a hook-only app does not
need to load the entire editor. See the [suite review](REVIEW.md) for tradeoffs and test boundaries.

| Subpath | Purpose | Start here |
| --- | --- | --- |
| `/workspace` | Integrated GIS, shared state, queries, field calculations and map operations | [Workspace API](WORKSPACE.md) |
| `/map`, `/map/buffer` | Viewport, styles, classification, projections, feature I/O, spatial joins and lazy buffering | [Map toolkit](MAP.md) |
| `/inspection`, `/temporal` | Linked distributions, relationships, quartiles, outliers and time playback | [Linked statistics](STATISTICS.md) |
| `/planner` | Build, validate, inspect, save and reopen contributor plans | [Plan authoring](OPERATORS.md#author-a-plan-in-a-host-application) |
| `/core` | Device, session sharing, frame callbacks and graph execution | [Command graphs](COMMAND-GRAPHS.md) and [named outputs](LOGICAL-GRAPHS.md) |
| `/operators` | Single contributor classes, lazy module imports and runtime catalog lookup | [Operator pipelines](OPERATORS.md) |
| `/workbench` | Search, contributor details, data flow, input forms and live controls | [Contributor workbench](#contributor-workbench) |
| `/geospatial` | Import GeoArrow points, lines and polygons, aggregate by A5 cell | [GeoArrow and A5](GEOSPATIAL.md) |
| `/geometry` | Point-in-polygon assignment, counts and zonal statistics | [Spatial joins](GEOMETRY.md) |
| `/dataframe` | Filter by time or mask, profile columns, aggregate dense groups and inspect rows with `AttributeTable` | [Table analysis](DATAFRAME.md) |
| `/raster` | Band arithmetic, rank filtering, thresholds, cell statistics and overlays | [Raster recipes](RASTER.md) |
| `/pointcloud` | Terrain, surface, canopy, validity and per-point heights | [Point clouds](POINTCLOUD.md) |
| `/splat` | Gaussian projections, coverage and slices | [Splat rasters](SPLAT.md) |
| `/records` | Record pipeline intent and settings without reading results | [Reproducibility](RECORDS.md) |
| `/statistics` | Host ranks, quantiles, regression and lag; GPU Local Moran, Getis-Ord Gi*, global Moran and Geary | [Host statistics](STATISTICS.md) and [GPU tests](#local-and-global-tests) |
| `/cartography` | `ClassLegend`, cluster, hot spot and continuous polygon maps, neighbor links and retention for custom Deck layers | [Linked views](#one-analysis-two-views) |
| `/charts` | Contributor results, distribution brushing, regression, Moran scatterplot and GPU picking | [Result charts](STATISTICS.md#contributor-result-charts) and [brush controls](#brush-controls) |
| `/interpolation` | Point samples to IDW or ordinary kriging, counts and prediction variance | [Interpolation](INTERPOLATION.md) |
| `/terrain` | Raster display, slope, aspect and hillshade | [Terrain and raster layers](TERRAIN.md) |
| `/network` | Single-origin travel cost, picking and threshold styling | [Reachability](NETWORK.md) |

Use a graph when intermediate buffers have no UI consumers. Use a React hook at the
boundary where a control changes computation or a view needs a result. For example,
[encode IDW and terrain together](TERRAIN.md#one-submission-for-interpolation-and-derivatives)
to avoid a React commit between passes. A change to the displayed raster band only
needs a layer prop.

The [catalog test](test/operators.node.spec.ts) resolves every registered public operator
and helper. The package provides domain-specific hooks for common tasks and generic
execution for additional contributors. Physical input layouts, capacities, numerical
limits and completion flags are part of each operator contract. Review them before
connecting a new workflow. The [coverage guide](OPERATORS.md) distinguishes export
resolution from numerical testing.

## GIS workspace

Mount `AnalysisWorkspace` in a container with a definite height. Supply geographic
GeoJSON features in longitude, latitude order. The package includes its component styles.

```tsx
import {AnalysisWorkspace, type MapDataset} from '@luma-contributors/react/workspace';

export function MapView({dataset}: {dataset: MapDataset}) {
  return (
    <div style={{height: '100dvh'}}>
      <AnalysisWorkspace initialLayers={[dataset]} />
    </div>
  );
}
```

`initialLayers` seeds local state on mount. Use `context` for shared land, water,
borders and place labels, and `samples` for lazy dataset loaders. The Web Mercator
viewport defaults to Deck WebGPU and shares its device with Atlas tools. Pass
`renderer="canvas"` for Canvas 2D, also used when Deck is unavailable. The renderer
and compute engine are independent. See [resident results](WORKSPACE.md#resident-results)
for drawing a GPU column and reading a page of values on demand.
Use the [resident point API](WORKSPACE.md#keep-point-analysis-on-the-gpu) to
pass GeoArrow observations into analysis and display a GPU band directly. Box and lasso tools select feature bounding-box
centers by default or test geometry intersections. Distances and areas use spherical
approximations. The [workspace guide](WORKSPACE.md) shows how to embed the same view
in a dashboard and share its filtered rows with the host.

Use `renderAnalysis(layer, rows, add)` to build controls for the active geometry.
`rows` contains original row indices after filtering. Pass a new `MapDataset` to
`add` to keep the input available alongside the result. See the
[spatial statistics adapter](../../examples/deck/react-spatial-analysis/src/spatial-tools.tsx).
Use `renderResults(workspace)` to add an inspector for your output columns.
The example's pattern summary filters original result row IDs without repeating the test.
[Map recipes](WORKSPACE.md#reusable-map-recipes) run supported host operations on the active selection.
Use `actions` and `onExplore` to open a `ContributorWorkbench` or `PipelinePlanner`.
Plans describe stages and bindings. The host must supply resources and execute the plan.

For custom layouts compose `MapViewport`, `LayerManager`, `StyleEditor`,
`TimeBrush` and `LinkedInspector` separately. Terrain hosts can pair
`SunDirectionDial` and `RasterProfile` with their own imagery and request
samples explicitly with `readRasterProfile` from `/terrain`.

## Contributor workbench

```tsx
import {ContributorWorkbench} from '@luma-contributors/react/workbench';

export function Catalog() {
  return <ContributorWorkbench onSelect={identity => console.log(identity.package, identity.exportName)} />;
}
```

The workbench indexes public operators and helpers. Pass `featured` to prioritize a
list of package and export pairs. Supply `getPresentation(operator)` to attach a title,
thumbnail, legend, caption, input editor or live scene. The host owns examples, data
and GPU resources. The [example adapter](../../examples/deck/react-spatial-analysis/src/catalog.tsx)
uses the website registry and loads the selected scene only when the user clicks
**Run example**. A `renderLive(render, enabled)` adapter should call `render` with a
picture, readiness, values and an update handler, releasing GPU work when disabled.

Every inspector includes **Result charts**. Pick an output, a status measure or
a comparison and paste a column, two aligned columns or a row-major matrix.
Import `getContributorChartOptions` from `@luma-contributors/react/charts/catalog`
to build the same menu in another React app. Supply `chartSeries` on the presentation for the preview and on
the frame for the live result. A ready frame can also offer `readChartSeries` for **Capture chart snapshot**.
The live renderer wraps the picture. Recall remounts the scene. An adapter can
consume `initialValues` and call `initialValuesApplied` after applying them.
The [chart guide](STATISTICS.md#contributor-result-charts) covers the data contract,
readback limits and view overrides.

Pass `bookmarks` and `onBookmarksChange` together to keep a controlled
`readonly ContributorBookmark[]` across workbench mounts. A controlled notebook
is read-only without its change handler. Preserve run IDs when rebuilding its list.
Use qualified operator names for ambiguous exports. Include `scene: {id, seed}`
when presentation data or initialization can change. The
notebook stores declared settings, displayed text and user notes. Use
`serializeContributorNotebook(bookmarks)` and `parseContributorNotebook(text, entries)`
for version 1 JSON. Import checks the host's catalog and control schemas. A
notebook can contain up to 8 MiB of UTF-8 JSON, 256 runs and 524,288 UTF-16
code units of run details across the notebook. Recall runs
the example afresh. The example keeps its notebook in memory until the user exports it.

Use `ContributorInspector` for a single operator in an existing layout. The smaller
components also work independently.

- `ContributorFlow` links input and output types to other contributors. Type matches
  are suggestions. Check the port requirements before connecting a pipeline.
- `ParameterControls` renders numeric, boolean and enumerated scene parameters.
  Edits send a patch to the host. Reset sends the declared defaults. Set
  `valueDomain` to `'integer'`, `'continuous'` or `'grid'` to use whole numbers,
  continuous values or declared slider ticks. Legacy descriptors
  infer whole numbers from integer bounds and default with a positive integer step.
  Continuous controls preserve the supplied values.
- `ContributorInputs` takes an operator identity and one or more input contracts.
  Its `onChange` reports scalar values, named resource bindings and missing required
  fields. Use typed choices and explicit bindings for mixed input types.
  Bind resources and validate the draft in your application before execution.

## Linked columns

Use these controlled components with host-side columns and original, zero-based
row indices. The [linked inspector example](STATISTICS.md#link-the-inspector-to-the-map)
shows how to share the row selection with a map.

- `getClassBreaks(values, count, method)` returns internal thresholds for `quantile`, `equal`
  or `natural` (Fisher–Jenks). Equality goes to the higher class. Ties can reduce the number
  of thresholds. Supply one more color than there are thresholds.
- `DistributionChart` accepts `values`, `breaks`, `colors`, `label`, a nullable inclusive `range`
  and `onRangeChange`. Its colors reflect bin midpoints. `summarizeDistribution` ignores
  non-finite values and reports population standard deviation.
- `ClassLegend` takes `{label, color, count}` entries and a nullable **class** index. Use
  `onPreview` for temporary emphasis and `onSelect` to commit or clear a filter.
- `RelationshipPlot` takes `xValues`, `yValues`, labels and a color per original row. Only
  finite pairs contribute to Pearson's r and the optional least-squares line.
- `AttributeTable` takes numeric `columns` and a list of original `rows`. Its search, sort
  and paging are local. Share `selected` and `onSelect` with the scatterplot and map.

## One analysis, two views

Supply a stable `PolygonDataset` and an aligned column. The map and scatterplot borrow
the same GPU buffers. The only shared interaction state here is a selected row number.

```tsx
import * as React from 'react';
import {
  Analysis, AnalysisDeckGL, LocalMoran, ClusterMap, NeighborLinks,
  MoranScatterplot, type PolygonDataset
} from '@luma-contributors/react';

const city = {longitude: -87.7, latitude: 41.834, zoom: 9};

export function Tracts({data}: {data: PolygonDataset}) {
  const [selected, onSelect] = React.useState<number | null>(null);
  const controls = {selected, onSelect, significance: 0.05};
  return (
    <Analysis>
      <LocalMoran data={data} column="poverty150Pct" criterion="queen">
        {({result, error}) => (
          <>
            <div style={{position: 'relative', height: 600}}>
              <AnalysisDeckGL initialViewState={city} controller retainAnalysis={result?.retain}>
                {result && <ClusterMap data={data} result={result} {...controls} />}
                {result && <NeighborLinks data={data} result={result} selected={selected} />}
              </AnalysisDeckGL>
            </div>
            {result && <MoranScatterplot result={result} {...controls} />}
            {error && <p role="alert">{error.message}</p>}
          </>
        )}
      </LocalMoran>
    </Analysis>
  );
}
```

Keep `AnalysisDeckGL` mounted while waiting for results. It creates the WebGPU device and
attaches it to the provider when Deck initializes. Use one such root per provider. For a
caller-owned device pass `<Analysis device={device}>`. Create that WebGPU device with
`createCanvasContext: {canvas}` for the host’s map canvas. If passed to
`AnalysisDeckGL`, the `canvas` must identify the same canvas and the `parent`
must contain it. `Analysis` alone accepts a compute-only device. A separate host
can connect via `useAttachDevice()` and detach with `null`.
`useAnalysisDevice()` returns null until attached. Detach the analysis tree
before destroying a borrowed device wrapper.
Keep HTML controls and the scatterplot alongside the Deck root. Only Deck elements and
components returning Deck elements belong directly inside that renderer.

## Author a pipeline

A pipeline has a structural setup and a changing input. Define it once outside React.
For example, this is the shape of the built-in `localMoranPipeline`.

```ts
import {
  createMoranSession, definePipeline, usePipeline,
  type MoranSetup, type MoranInput, type MoranResult
} from '@luma-contributors/react';

const clusters = definePipeline<MoranSetup, MoranInput, MoranResult>({
  setupKey: ({data, criterion, permutations}) => [data, criterion, permutations ?? 0],
  create: (device, setup) =>
    createMoranSession(device, setup.data, setup.criterion, setup.permutations)
});

export function useClusters(setup: MoranSetup, input: MoranInput) {
  return usePipeline(clusters, setup, input, {mode: 'manual'});
}
```

- Put allocation and graph compilation in `create`. Return a session with `run(input)`
  and `destroy()`. Outside React, call `clusters.create(device, setup)` directly, run as
  often as needed and destroy after all consumers detach.
- `usePipeline` and `useLocalMoran` return `{status, result, error, run}`. The default
  `onChange` mode submits on subscription or input change. Manual observers can see
  shared results and only trigger work when `run()` is called. `enabled: false` releases
  the subscription. Render loading states for `idle` and `pending`. Retry an
  execution error with `run()` while the device is live. Detected device loss
  reports `error.name === 'AnalysisDeviceLostError'` and retires that queue.
  Supply a replacement device, then call `run()` again in manual mode.
  A ready result means commands have been submitted.
- Include all structural dependencies in `setupKey`. A custom `inputKey` can list the
  buffer identities, scalar settings and revision that determine a run. The defaults
  are `[setup]` and `[input]`. Each key element uses `Object.is`. Keep key-bearing
  fields immutable for a queued run. Render with a changed key after scalar or
  structural edits. Replace the dataset on geometry edits. Call `run()` for
  changed contents behind stable handles. Identical subscribers share work.
  Distinct active inputs have independent writable outputs. Work is serialized per session,
  superseded work cannot publish, and an abandoned render cannot start GPU work.
- Keep intermediate data as typed GPU handles. Compose contributors in a
  [command graph](../../docs/api/model.md), or use a logical graph for named ports.
  Submit outside React render. Never allocate in the body of a component or a setup key.
- For animation, place `<AnalysisFrames>` inside `<AnalysisDeckGL animate>` around the
  components that call `useAnalysisFrame`. Synchronously encode on the supplied
  `commandEncoder` in the screen pre-render pass. Deck submits it. The callback also
  receives `device`, the first `viewport`, `timeSeconds`, `deltaSeconds` and `frameIndex`.
  Keep simulation state in refs or GPU storage. Omit `animate` for demand-driven rendering.

## Local Moran data and lifetime

`PolygonDataset` stores `count`, interleaved longitude/latitude `Float32Array` vertices
and `Uint32Array` offsets. The end sentinel of `ringOffsets` counts vertex pairs,
`polygonOffsets` counts rings and `featureOffsets` counts polygons. Each starts at zero.
Use shared, bit-equal boundaries. Supply a `columns` record of aligned float32 arrays.
The [example decoder](../../examples/deck/react-spatial-analysis/src/chicago.ts) preserves
the source row order.

`useLocalMoran({data, column, criterion, permutations})` accepts a column name, a
`Float32Array`, or a same-device luma.gl `Buffer` with STORAGE usage. A GPU column starts
at byte zero and contains at least one packed float32 per feature. The graph binds it
directly. Keep external inputs alive until all views and sessions release them. A CPU array is uploaded once per device while a consumer holds it. For method
switches mount `useResidentColumn(data.columns[column], data.count)` above the switch.
Pass the same array or column name to each statistic. Use the hook's `result.buffer` and
`result.retain` to feed a custom layer. Prefer immutable arrays. After an in-place edit,
call `markColumnDirty(values)` to refresh the shared upload and rerun every
analysis that needs the new values. Packed geometry stays immutable for a
dataset identity. Each result refers to live buffers.
Consume it before the next run. Map layers retain bindings through Deck finalization.
For a custom consumer, call `result.retain()` and invoke the returned release function on
detach. This extends storage lifetime only. The session still reuses its outputs.

| Change | Work |
| --- | --- |
| Brush rectangle, significance, correction, preview of raw values | Shader uniform or binding change |
| Camera movement | Deck redraw |
| Value column | Reuse compiled statistics and weights for the same setup |
| Permutation count | New statistics session, reuse live topology |
| Queen or rook, geometry, device | Prepare matching topology and statistics |
| Selection | GPU highlighting, optional inspection of one row |

`useContiguityWeights(data, criterion)` exposes the shared row-standardized CSR buffers.
The cache is scoped by device, dataset identity and criterion. It shares pending builds
and releases storage after the last lease. Capacity is at most 24 directed slots per
feature on average. Candidate capacity is the greater of four times the slot capacity
and twice the vertex count. A truncated topology fails explicitly.

The analytic default excludes islands and tests rows with at least four valid neighbors.
Positive permutation counts up to 1,048,576 select conditional randomization with seed 1,
two-sided pseudo-p values and at most 64 valid neighbors. This mode tests eligible rows
with fewer than four neighbors too. The minimum attainable two-sided p-value is
`min(1, 2 / (permutations + 1))`. Benjamini–Hochberg adjustment uses the finite tests.
Set `correction="none"` to show raw p-values. The scatterplot displays standardized values
and spatial lags, clamped at ±3 standard deviations. See the
[statistical reference](../../docs/api/gpu-spatial-analysis/operators-statistics.md).

The topology checks two status words once. Local inference reads 4 bytes of status
for analytic runs and 16 bytes for Moran permutations. The result records
`testedRowCount`. An untested row can have a finite Moran score. Saved analyses
reject a zero test family, and incomplete arithmetic in a nonempty population
raises an error. `useMoranRow(result, index)` reads six words for an explicit selection.
`readNeighbors(index)` reads the requested CSR slice, including neighbors with missing
observations. The inspector and links use valid observations. A chart click maps one
four-byte ID. Deck manages its own picking reads. Neither view downloads whole columns.

Use `ClusterMap` with `valueDomain={[0, 80]}` to preview raw values without replacing
geometry. `Choropleth` can draw a separate float32 storage buffer with a fixed domain.
If that buffer belongs to a Moran result, pass `retainAnalysis={result.retain}`.


## Local and global tests

`useHotSpots` accepts the same input controls as `useLocalMoran`. Render its result
with `HotSpotMap` and optionally `NeighborLinks`. The sign of Gi* distinguishes high
and low concentrations. The focal weight is one, matching the sum of the
row-standardized neighbor weights. Permutations require nonnegative observations.
A Gi* permutation run reads 20 bytes of status, including invalid and incomplete inference information.
`useHotSpotRow` maps 16 bytes per selected observation. `HotSpots`, `LocalMoran`
and `GlobalSpatialStatistics` provide the same pipeline states via render props.

Use `useGlobalSpatialStatistics` for both global tests in a single graph. It shares
contiguity and the input column with the local tests. The summary is a GPU buffer.
Only request JavaScript numbers when displaying the table.

```tsx
const global = useGlobalSpatialStatistics({data, column, criterion, enabled: showTable});
const snapshot = useGlobalSpatialSummary(global.result);
const moran = snapshot?.summary?.moran.statistic;
const geary = snapshot?.summary?.geary.statistic;
```

The first `readSummary()` request maps 96 bytes. Readers share the in-flight or
successful read. A later call retries a failed mapping while the result is current.
The session results and global summary report the `WebGPU` engine. The summary
includes sample and island counts, moments, tests and their reference expectations.

## Brush controls

Share a `MoranBrush | null` between `MoranScatterplot` and `ClusterMap`. The chart
previews drags in an overlay and calls `onBrush` on release. Both shaders test
the same four inclusive bounds in standardized chart space. React never needs
an array of matching tract IDs. Use the arrow keys to move focus, Enter to select
a point and **Set brush bounds** to enter a box with the keyboard. Escape or
**Clear brush** resets the view. For projected neighbor links pass
`coordinateSystem="cartesian"`. Polygon fills append `-analysis` to their Deck
layer ID and neighbor links append `-analysis-links`. Give custom layers of
different families distinct IDs so Deck initializes the state for each layer type.

```tsx
function LinkedViews({data}: {data: PolygonDataset}) {
  const [brush, setBrush] = React.useState<MoranBrush | null>(null);
  const {result, error} = useLocalMoran({data, column: 'poverty150Pct'});
  return (
    <>
      <div style={{position: 'relative', height: 500}}>
        <AnalysisDeckGL initialViewState={city} controller retainAnalysis={result?.retain}>
          {result && <ClusterMap data={data} result={result} brush={brush} />}
        </AnalysisDeckGL>
      </div>
      {result && <MoranScatterplot result={result} brush={brush} onBrush={setBrush} />}
      {error && <p role="alert">{error.message}</p>}
    </>
  );
}
```

The [workspace browser test](../../examples/deck/react-spatial-analysis/smoke.mjs)
measures WebGPU calls and checks that reclassifying a result layer does not
dispatch compute work or read buffers again.
