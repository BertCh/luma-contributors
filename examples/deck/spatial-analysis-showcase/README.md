# luma.gl spatial analysis showcase

An interactive WebGPU atlas of luma.gl's experimental spatial-analysis contributors.

- Public site: <https://bertch.github.io/luma.gl/>
- Local development: `yarn workspace luma-contributors-examples-deck-spatial-analysis-showcase start`
- Production build: `yarn workspace luma-contributors-examples-deck-spatial-analysis-showcase build:pages`

The standalone showcase's `build:pages` script sets the Vite base to `/luma.gl/`. Local
development uses `/`.

## Great-circle midpoints with stock deck.gl layers

[createRouteMidpoints](great-circle-pairs/analysis.ts) is a standalone integration example.
Supply Deck's WebGPU device and two single-chunk `GPUVector<'float32x2'>` columns of
longitude and latitude. Each row pairs an origin with a target. The layer draws the
midpoint with four pixels of radius per 100 km, capped at 20 pixels. It hides ambiguous
near-antipodal midpoints while preserving row indices for picking.

```ts
const routes = await createRouteMidpoints(device, {origins, targets});
deck.setProps({layers: [routes.layer]});
// After changing the coordinates, keeping the same number of rows
await routes.update({origins, targets});
deck.redraw('updated routes');
// At teardown, release the layer before its GPU attributes.
deck.finalize();
routes.destroy();
```

The application owns the input vectors. Run the [browser test](../../../modules/analysis/test/gpu-spatial-analysis/geometry-measures/great-circle-deck.spec.ts)
from the repository root with `yarn test-headless great-circle-deck.spec.ts`. It generates
two routes, updates them twice, checks picking and verifies buffer ownership.

## Earth Simulator

Start the showcase and choose **Earth Simulator** in the navigation. The page runs one adaptive
surface-runoff step on an original 48 × 32 synthetic channel and tributary generated for this
showcase. Choose an upstream or tributary tracer release and request 0.01 to 0.5 seconds. The
viewer displays accepted water depth, bed elevation change, suspended thickness, and tracer
concentration beside water, bed-plus-suspension, and tracer ledgers for the same accepted timestep.

For a programmatic run, pass `createEarthSimulatorInputs(release, timeStep)` to `new EarthSimulator(inputs)`
and call `run(device)` with a WebGPU device. The constructor snapshots the packed float32 inputs.
`GPUTerrainSurfaceRunoff` uses the initial bed and hands its face discharge and accepted duration
to `GPUTerrainSedimentTransport`. The example reads back five scalar acceptance words before the
transport submission and packs that duration for `GPURasterTracerTransport` in continuity mode.
It publishes results only after all three stages complete the accepted interval. The example
entry point is [earth-simulator/index.ts](earth-simulator/index.ts).

Each run restarts from the initial fields. The example supports up to 64 cells per axis on a local
one-meter square grid and at most eight tracer substeps. The perimeter is closed, with zero rain
and infiltration and zero tracer diffusion, decay, and settling. The changed bed is available
for display after the flow solve. The depth panel includes the runoff depth remainder. The
material ledger reports the native bed-plus-suspension balance alongside separate initial and
final suspension volumes over valid cells. Catchment calibration and throughput studies remain open.

## Building footprints from imagery

Open **Building footprints from imagery** in the Raster analysis chapter. Switch between
the original generated image, the building mask, and the footprint overlay with survey
outlines. The overlay distinguishes matched and extra predictions. Use **Download GeoParquet**
to save the footprint update when both the pixel and object reports are complete.

For a programmatic run, call `await runMapUpdateJourney(device, options, signal?)` from the
[example entry point](src/scenes/map-update-journey/index.ts). Supply one decoded loaders.gl
raster band or one native-resolution COG pixel window and band, a calibrated brightness
threshold, dataset IDs and attribution for imagery and survey, and a `runId`. Use co-located
inputs in common planar XY axes and units. A COG or an input with declared CRS requires
`projectedCRS` with an authority identifier and inline projected PROJJSON. The grid must be
axis-aligned with columns advancing east. The affine and pixel registration locate cell centres.

Supply a GeoArrow Polygon or MultiPolygon table with unique stable IDs in row order. For WKB
or WKT, also supply the intended native encoding. Each polygon needs a nonempty exterior ring.
A supplied geometry status must certify completeness and zero loss, and any approximation flag
must be zero. For tiled surveys, pass the certified result of `materializeTileFeatureMerge` as
`reference: {kind: 'tile-merge', merge, id, attribution}`. The journey rebases planar relative
origins into the image frame and refuses projection-centre frames. Keep the reference table
stable while a COG window loads. Decoded samples, calibration, affine and masks are copied before
yielding, including Buffer-backed sample and mask views.

The illustrative classifier applies a strict float32 threshold to calibrated valid samples
through `GPURasterThreshold` and `GPUTiledInference`. Ties are background. Missing cells have a
reserved label and are excluded from pixel agreement. The graph polygonizes, simplifies and
squares the foreground, then reconciles it with the survey using the live geometry counts.
Two indexed joins count all and valid raster cell centres separately for every survey footprint,
including overlapping footprints. An unmatched footprint is a confirmed omission when it lies
inside the window, contains a cell centre and has valid imagery at every covered centre. Zero
valid centres means unobserved. Other insufficient coverage is partial.

The result includes row-major labels and validity, per-stage status, the binary confusion matrix
and agreement, and the footprint matches, change flags and observation counts. Inspect
`status.stages` for live counts and loss. A failed image or survey rasterization stage withholds
the pixel report. A failed image, geometry, observation join or reconciliation stage withholds the
object report. An empty comparison reports `null` for accuracy and kappa. A certified single-class
comparison can retain accuracy with `null` kappa. The showcase leaves unavailable accuracy blank.

With both reports certified, the journey returns a GeoArrow table and GeoParquet 1.1 WKB export
in the source frame. The export carries dataset and run identities, attribution, the supplied CRS,
the source cell, matched reference ID, change flags and squaring flag. Extra footprints have a
null `reference_id`. Tile-merged IDs encode the provider, layer and typed feature ID as a JSON
tuple. File metadata records separate unmatched reference ID sets for confirmed omissions,
partial coverage and no observation.

Each run covers at most 65,536 cells, 16,384 polygon slots and 16,384 survey rows. Ring and
vertex capacities are bounded by the cell count and five times the cell count. The limits are
262,144 reconciliation candidate pairs, 262,144 candidates per observation join and 262,144
rasterization crossing slots. Requested tile axes are at most 256 pixels, with an 8 MiB tile
batch working budget. Reconciliation inherits a 64 stored vertex limit per feature. Valid raw
32-bit integer samples are limited to ±16,777,216 for exact conversion to float32. Reference
packing allows at most 1/64 of the smaller pixel dimension in absolute position error and
requires distinct vertices to remain distinct. Operator and device storage, precision and
command limits also apply.

The independent 12 × 8 fixture reference expects `[72, 6, 5, 11]` in reference-row order over
94 eligible pixels, two matched footprints, one extra footprint and one partially observed
unmatched survey. A second fixture covers overlapping confirmed omissions and an unobserved
survey. Public benchmark accuracy and residency measurements remain open.

## Choose service sites on a hillside

Open **Choose service sites on a hillside** in the Networks chapter. Switch the map background
between suitability and off-road approach time, then choose a three- or four-minute outbound
service cutoff. The map highlights two selected facilities and the demand they can reach. The
original synthetic fixture has an aligned 11 × 5 DEM and land-cover grid with 100 × 80 m pixels,
nine road nodes, 13 directed edge slots, five candidate sites and seven weighted demand rows.
The north-up grid and roads share a local metre frame. The roads model walking using Tobler's
hiking function, and the suitability weights are illustrative.

For a programmatic run, call `await runAccessJourney(device, signal?)` from the
[example entry point](src/scenes/access-journey/index.ts) with a WebGPU device and an optional
`AbortSignal`. The example owns and disposes its GPU buffers and compiled graphs. It returns
suitability scores and validity, off-road approach seconds, forward and reverse terrain costs
in edge order, a facility-major outbound cost matrix, and the selected nodes, catchment times,
demand bands and covered weight for both cutoffs.

`GPUWeightedOverlay` combines inverse normalized elevation and land cover in a 1:3 ratio and
excludes water. The example maps the unitless score to friction as `2 - suitability` seconds per
ground metre. Each eight-neighbour raster step costs its affine-derived length times the mean
endpoint friction. Candidate sites need a score of at least 0.55 and an approach time of at most
550 seconds. Off-road time determines eligibility. The outbound matrix and catchment cutoff use
road seconds from the directed DEM profiles. Facilities and demand sit at road nodes.

The road weights stay in one GPU buffer through allocation and catchments. Two bounded host
handoffs screen the candidate rows and materialize selected facility positions. The matrix also
probes North Spur to Central and reports the result separately as `matrix.oneWayProbeSeconds`.
Allocation uses the candidate rows. The expected probe cost is positive infinity because the
spur is one-way. In the permitted direction, its four 40 m legs rise and fall over an 8 m
interior bump between level endpoints and sum to about 138.3 seconds.

The example uses one raster relaxation tile, at most 32 raster iterations and 16 network
iterations, a maximum profile spacing of 50 m with at most four pieces per original edge,
and a two-facility budget with at most four allocation swaps. It requires converged raster
and road results and complete allocation inputs. The allocation solver uses local search.
The headless spec compares the GPU readbacks with a WhiteboxTools-style raster reference,
directed shortest paths, and exhaustive enumeration of the three eligible site pairs. The
expected selections are Central and East at 180 seconds (28 of 41 demand units) and West and
Central at 240 seconds (33 of 41). With `VITE_ACCESS_JOURNEY_ORACLE_CAPTURE=1`, the headless
spec emits a readback that the
[optional NetworkX oracle](../../../modules/lenses/test/spatial-analysis-examples/access-journey-networkx-oracle.py)
can compare against the same fixture. GPU and browser qualification, the external comparison,
performance measurement and policy-specific weights remain open.

## From dated imagery to change objects

Open **From dated imagery to change objects** in the raster gallery. The scene shows change
polygons and whole-cell administrative area totals on an original 6 × 4 UTM grid. Its two
generated COGs supply seven composite periods, including a missing observation and an unchanged
zone. **Download Arrow file** exports the object polygons, their break dates and the zone totals.
The west, east and rotated-window test COGs are synthetic fixtures by the vis.gl contributors.
Their TIFF tags record the MIT license.

For a programmatic run, import `runChangeJourney` from the [example entry point](src/scenes/change-journey/index.ts)
and call `runChangeJourney(device, input, {format: 'arrow', signal})`. Supply a COG URL or Blob,
a half-open full-resolution native pixel window, one zero-based band, a Unix millisecond acquisition
time and a dataset ID per observation. The journey validates the native window and uses nearest
sampling onto one area-registered affine grid in the same CRS. The native and packed-pixel paths
retain the original affine. Composite end times increase strictly. Acquisitions within a period
may share a timestamp and retain their input order. The composite averages valid aligned samples
and leaves all-missing composites missing on the original period axis.

The workflow accepts up to 65,536 analysis cells and 65,536 cells per source window, 3–32 periods,
1–8 acquisitions per period and 64 altogether. It uses fixed intercept-only BFAST with
`strictMonitoring: true`. Reserve at least two periods for history and at least one for monitoring.
A monitored cell needs at least two usable history observations, a usable residual scale and at
least one finite monitoring statistic. The caller supplies the positive boundary multiplier and
may set a bandwidth in `(0, 1]`. Cube-store ingestion and operational alarm calibration remain open.

Edge-connected changed cells form one object across break dates. Objects remain within the single
analysis grid. The caller supplies ordered administrative IDs and one pre-rasterized zone row per
cell, with `0xffffffff` for unassigned cells. Assigned, monitored and changed counts retain zones
with zero coverage. The changed area is the changed cell count multiplied by the absolute affine
determinant, in square CRS units.

Polygons carry object and source-cell IDs, cell counts, area, and the earliest and latest break
dates. The workflow returns the zone totals and computation record even when labeling fails to
converge or polygon capacity is exhausted. In those cases it withholds the file. Polygon capacity
defaults to one slot per cell. `status.monitoring.unresolvedCount` separately counts cells with a
usable composite whose monitoring statistic became nonfinite after a successful fit. The file
includes the zone totals, geometry and monitoring status, and provenance. Arrow IPC retains native
XY. For GeoParquet with a projected CRS authority string, supply `format: 'geoparquet'` and the
equivalent inline PROJJSON as `geoParquetCRS`. Use `readStages: true` to inspect aligned bands,
composites, MOSUM values, break summaries and labels.

The [reference generator](../../../modules/lenses/test/spatial-analysis-examples/change-journey-xarray-rasterio.py)
uses Rasterio for alignment and polygon reconstruction, xarray for valid-sample means, and a
float64 MOSUM calculation. The headless spec compares the GPU stages, exported polygon geometry
and zone totals with the checked-in reference. The retained reference uses the equivalent NumPy
mean.

## Wildlife tracks to a connectivity corridor

In **Trajectories & movement**, choose **From wildlife tracks to a connectivity corridor**.
Switch between bridge utilization, modeled resistance, and circuit current, and open or close
the gap in the barrier. For a programmatic run, call `runWildlifeJourney(device, signal?)`
with a WebGPU device to get both barrier scenarios. The example starts with six original
synthetic fixes across two tracks and uses supplied segment motion variances and per-fix
location errors. It samples the full Brownian-bridge Gaussian tails at cell centers using
16 midpoints per segment, weighted by elapsed time, on a fixed planar 5 × 3 grid of unit
cells. All stages use the same south-first row order. [Example entry point](src/scenes/wildlife-journey/index.ts)

Among traversable cells, the example maps density to resistance with
`R = 1 + 8 × (1 − density / traversablePeak)`. Resistance runs from 1 at peak density to 9
at zero density. The source and sink are the highest-density cells in the west and east
boundary columns, with ties going to the first row. The barrier masks cells as no-data.
The raster circuit uses four cardinal neighbors and conductance `2 / (R(a) + R(b))` for
each unit-length edge. It injects one amp at the source and grounds the sink. The float32
GPU solve uses at most 64 solver iterations and 16 connectivity iterations, with a
`1e-4` current-balance tolerance. The scene uses the public `computeResistanceCellCurrentsOnCPU` binary64 solve over the GPU
edge indices and float32 conductances, with at most 64 iterations and a `1e-10`
current-balance tolerance.

The binary64 result reports effective resistance and each grounded-component cell's
current, the larger of inflow and outflow, including the focal cells. The corridor consists
of individual grid-cell polygons carrying at least 0.55 A, with their original row-major
indices. Closing the gap disconnects the pair and gives `reachable = 0`, a missing effective
resistance, a fully masked current map, and an empty corridor. If a reachable solve falls
short of tolerance, `complete = 0` and the binary64 resistance and current map are withheld.
The resistance mapping, choice of habitat cells, and corridor threshold are illustrative.
Ecological calibration remains open.

The headless spec includes a dense Kirchhoff comparison for the same neighbor,
conductance, and cell-current conventions. The external comparison procedure targets
Circuitscape.jl 6.1.0 and uses the exact captured resistance grids and focal cells with
double-precision CHOLMOD, four neighbors, average resistance, and retained focal currents.
Its checks cover effective resistance and currents in all 13 traversable cells for the open gap, with
absolute tolerances of `8e-6` for resistance and `5e-7` A for current, plus the closed
pair's disconnection. Executable Circuitscape parity remains open.
[Capture and comparison instructions](../../../modules/lenses/test/spatial-analysis-examples/wildlife-journey-compare-circuitscape.py)

## Neighbourhood indicator typology

In **Regression & regionalization**, open **From neighborhood indicators to contiguous classes**.
The original synthetic fixture includes a constant indicator, a polygon with missing indicators,
and an indicator row without a polygon. A case-sensitive ID join keeps every polygon on the map
and fits only rows with four finite indicators. Population z-scores turn the constant column into
zero. Two unwhitened principal components feed first-order single-linkage REDCAP, which chooses
a minimum within-region sum-of-squares cut of its linkage forest. The map shows two contiguous
classes of at least two polygons each when both stages certify the result.

Use [`prepareTypologyJourney`](src/scenes/typology-journey/index.ts) with a GeoArrow table containing
`id` and native XY Polygon `geometry` columns and a separate table of four indicators per ID.
The example accepts 4–16 nonempty polygons, with at least four complete matches and at most 65,536
decoded vertices. IDs are nonempty and unique within each input. Rook adjacency requires both
endpoints of a shared segment to match exactly and is restricted to complete matches. Each column
is shifted by its first matched value in binary64 before upload. Nonzero differences must pack
as finite normal float32 values.

`declareTypologyJourney(graph, props)` uses the analysis package's
`declarePreparedAnalysisStages` to preflight the stages and bindings before adding them to
the caller’s graph. `getIndicatorGroupMeans` computes the raw and standardized class profiles. The caller supplies views, compiles, submits and reads back the graph. Use packed
`uint32` parameters `[2, 2]` for the example’s class count and size floor. Call
`materializeTypologyJourney` with the prepared inputs and readbacks to obtain drawable polygons,
class profiles with counts and raw and standardized means, and the original GeoArrow table with
a nullable `typologyClass` column. Reserve that column name in the input. If PCA or REDCAP cannot
certify the result, all polygons remain drawable and class profiles are withheld.

`runTypologyJourney(device, {input?, maximumIterations?, signal?})` uses the synthetic fixture by
default and handles one submission and readback. The optional PCA sweep budget is 0–32, with a
default of 24. The wrapper preserves the PCA and raw REDCAP diagnostics and waits for all started
reads to settle before releasing resources after a read failure. Interpretation of these classes
on real socioeconomic data remains open.

## Mean radiant temperature courtyard

The standalone courtyard compares a shaded western receiver and a sunlit eastern receiver in a
synthetic 8 × 6 m courtyard at one instant. It displays the Celsius result from
`GPUMeanRadiantTemperature` alongside each receiver's six directional input panels. The inputs
pack twelve `float32x4` rows for the two cells, with projected obstruction totals of at most 1
upward and 0.5 per cardinal panel. Contributing surface temperatures are in [0, 1,000] K. The
display reports receiver validity and the contributor's approximation status.

From this directory, run `yarn start --config src/scenes/radiant-courtyard/vite.config.ts` and open
the server root in a WebGPU browser. To build the standalone page, run
`yarn build --config src/scenes/radiant-courtyard/vite.config.ts`. In the combined showcase, open
`src/scenes/radiant-courtyard/index.html` under the configured base path.
[Example source](src/scenes/radiant-courtyard/index.ts)

## Sentinel-2 surface reflectance

Choose **Sentinel-2 surface reflectance** in the raster chapter. The scene combines
two overlapping windows near the Dixie Fire and displays NDVI, normalized burn
ratio (NBR), or the winning window at 10 m. **Copy computation record** captures
asset URLs, native pixel bounds, grids, reported and effective radiometry, and the
graph and node identities of the stages. Add `?data=synthetic` for the original
12 × 6 tile without Earth Search requests. The live scene fetches windows from four
pinned items already used in the NDVI time series. Contains modified Copernicus
Sentinel data (2021–2023), served by Element 84 Earth Search.
[Copernicus terms](https://dataspace.copernicus.eu/terms-and-conditions) ·
[Sentinel-2 L2A archive](https://registry.opendata.aws/sentinel-2-l2a-cogs/)

For a programmatic run, call `loadSentinelL2AInputs(signal, calibrationReferences, calibrationReferenceVersion)`
and pass the inputs to `runSentinelL2A(device, inputs, {signal, readStages})`.
Set `readStages: true` for a small per-stage audit. The workflow accepts a north-up
EPSG:32610 destination with 6–240 cells per axis, two windows and 2–4 chronological
acquisitions per window. Window cores follow the 60 m lattice and reads carry a
60 m halo. Each acquisition supplies 10 m red and NIR, 20 m SWIR2 and scene
classification (SCL), and 60 m coastal reflectance retained in the audit. Only
SCL classes 4, 5 and 6 pass. The workflow masks on the native grids, applies strict
bilinear interpolation to reflectance, aligns SCL by nearest neighbour and picks
an observed NDVI/NBR pair by temporal medoid. Ties go to the earliest slice.
The first valid window wins in the overlap.

Raw SAFE DN zero is missing. Calibration for raw baseline 04.00 and later
subtracts 1,000 DN before multiplying by 0.0001. For declared provider-shifted
samples, the metadata path uses an effective offset of zero and accepts a
finite positive gain with the reported offset omitted. The record preserves the
omitted offset. Unshifted asset coefficients require both gain and offset.
An independent reference takes precedence when 2–16 valid samples with at least
two distinct DN values match the decoded window and the coefficients reproduce
their SAFE reflectances. Ambiguous radiometry on a pinned baseline 04.00+ asset
stops the live run unless its samples qualify. The gallery loads and records the
version of [its URL-keyed calibration fixture](src/scenes/sentinel-l2a/sentinel-l2a-calibration.json).
The bundled reference map is empty. Provider radiometry and real-scene WebGPU
qualification remain open.

## Authoring and verification

Read the [scene builder guide](src/scenes/BUILDER-GUIDE.md),
[cartography guide](src/scenes/CARTOGRAPHY-GUIDE.md), and [dataset format](src/data/README.md).
Scenes and datasets are discovered by filename; new stories do not require a registry edit.

The Dixie, NDVI, and Cloud Repair showcase scenes use separate, versioned display downloads
prepared from their pinned imagery and terrain providers. Vite verifies or generates the display
inventory before the dev server starts serving and before a static build emits the files.
Run `node scripts/prepare-sentinel-display.mjs [dataset-ids...]` from this directory to warm
the preparation cache. Increase
a dataset's `displayDelivery.revision` when changing previously published inputs.
Least Cost Paths also uses a prepared copy of its original Canyon terrain from the
same AWS tile recipe, so its two landscapes can load together.

The BIXI scenes use the attributed August 2024 `bixi-flows` table. In development, Vite starts
preparing it in the background and waits for preparation when a BIXI column is requested. Static
builds require verified columns and emit them under `data/bixi-flows/` beneath the Vite base.
From the repository root, run `yarn fetch-data --refresh bixi-flows` to rebuild the cache from
the pinned archive. See the [BIXI builder guide](scripts/data/bixi-flows/README.md) for the source,
aggregation limits and offline options.

With `SHOWCASE_SKIP_DISPLAY_PREPARATION=1`, development startup leaves BIXI preparation idle.
The first BIXI column request uses a verified cache or seeds an absent cache from the complete
committed table if all 19 fingerprints match. It returns HTTP 503 if neither source supplies
verified bytes. Warm the cache before running the BIXI scenes in this mode after cutover.

From the repository root:

```sh
yarn workspace luma-contributors-examples-deck-spatial-analysis-showcase typecheck
yarn workspace luma-contributors-examples-deck-spatial-analysis-showcase check
yarn workspace luma-contributors-examples-deck-spatial-analysis-showcase build
node scripts/report-showcase-coverage.mjs --format=markdown
```

The checks validate bundled dataset assets, cartography metadata, color scales, story steps and
WGSL identifiers. A scene that cannot load fails the checks. Keep unfinished scene metadata under
a `.scene.ts.wip` filename until its implementation compiles and passes review.

`node examples/deck/spatial-analysis-showcase/scripts/check-snippet-imports.mjs` checks the
imports shown in Showcase and Explorer snippets. Analysis imports must use an entry listed in
the package's `exports` map.

The coverage report records executable call sites separately from scene metadata and lens imports.
Add `--functionality` to inspect public methods and option variants. This is a static inventory;
GPU execution and numerical correctness require separate browser and reference checks.

The reference and oracle JSON that the `scripts/check-*.mjs` checks read is in
[reference/](./reference/README.md).

## Chromium smoke checks

Run these pairs from the repository root with Chromium installed through Playwright and a WebGPU
adapter available. Start the server in one terminal and run `check:smoke` in a second terminal.

### Showcase on localhost

```sh
SHOWCASE_SKIP_DISPLAY_PREPARATION=1 yarn workspace luma-contributors-examples-deck-spatial-analysis-showcase start --host 127.0.0.1
yarn workspace luma-contributors-examples-deck-spatial-analysis-showcase check:smoke
```

The default smoke check routes Dixie Fire and Grand Canyon raster requests to the checked-in
fixtures. For provider-backed raster coverage, start without `SHOWCASE_SKIP_DISPLAY_PREPARATION`
and pass `--live-rasters` to the checker.

### Showcase at its Pages path

```sh
yarn workspace luma-contributors-examples-deck-spatial-analysis-showcase build:pages
yarn workspace luma-contributors-examples-deck-spatial-analysis-showcase serve --host 127.0.0.1 --port 5312 --strictPort --base /luma.gl/
yarn workspace luma-contributors-examples-deck-spatial-analysis-showcase check:smoke --base /luma.gl/ --output /tmp/spatial-analysis-showcase-pages-check
```

Use a stable production preview for a multi-story sweep when sources are changing. Vite hot reload
can interrupt graph compilation and invalidate a readiness check. Pass `--all` to discover every
story from the served atlas, `--scenes=<ids>` for a focused set, or `--mobile` to also check at 390
pixels wide. The JSON report is updated after each scene.

### Explorer on localhost

```sh
yarn workspace luma-contributors-examples-deck-spatial-analysis-explorer start --host 127.0.0.1 --port 5313 --strictPort --no-open
yarn workspace luma-contributors-examples-deck-spatial-analysis-explorer check:smoke
```

### Explorer at a Pages-style path

The [website deploy script](../../../website/scripts/deploy-pages.mjs) derives `/luma-contributors/`
from the origin repository for the separate website build. The standalone explorer has no deployment
path configured. This preview uses the website's project path to exercise the explorer under a
subpath. Use the same base for the build, preview and check.

```sh
yarn workspace luma-contributors-examples-deck-spatial-analysis-explorer build --base /luma-contributors/
yarn workspace luma-contributors-examples-deck-spatial-analysis-explorer serve --host 127.0.0.1 --port 5313 --strictPort --no-open --base /luma-contributors/
yarn workspace luma-contributors-examples-deck-spatial-analysis-explorer check:smoke --base /luma-contributors/ --output /tmp/spatial-analysis-explorer-pages-check
```

The explorer check waits for the Validity mode's GPU readback and expects 19 valid polygons from
the synthetic fixture. Playwright substitutes an empty style for the external basemap so the result
is independent of that service. Both checkers accept `--url` for another server, `--base` for a site
path, and `--output` for the report location. Run either with `--help` for its full options.

`scripts/check-atlas-navigation.mjs` exercises search persistence, loading races, keyboard navigation
and narrow layouts. `scripts/capture-story-previews.mjs` refreshes featured cards from actual maps,
including their legends and attribution. Both accept `--url=` for the production preview.
