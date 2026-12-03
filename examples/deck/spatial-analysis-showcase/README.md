# luma.gl spatial analysis showcase

An interactive WebGPU atlas of luma.gl's experimental spatial-analysis contributors.

- Public site: <https://bertch.github.io/luma.gl/>
- Local development: `yarn workspace luma-contributors-examples-deck-spatial-analysis-showcase start`
- Production build: `yarn workspace luma-contributors-examples-deck-spatial-analysis-showcase build:pages`

The standalone showcase's `build:pages` script sets the Vite base to `/luma.gl/`. Local
development uses `/`.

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
