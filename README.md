# luma.gl contributors

GPU analysis operations, computation lenses, React hooks and acoustics built on
[luma.gl](https://luma.gl). Integration target: published luma.gl `10.0.4`.

## Run your first computation

Start with the [CPU variogram fit](docs/api/operation-forms-and-cpu-twins.md#variogram-fitting-without-a-graph):
20 generated bins, one public function, and an expected model; no dataset or GPU needed.
Then run [point density from device to readback](docs/api/operation-forms-and-cpu-twins.md#point-density-from-device-to-readback)
for a complete browser GPU computation, including allocation, submission and cleanup.
The [API index](docs/api/README.md) links the domain guides.
The [analysis model](docs/api/model.md) explains which execution form to choose and what the caller owns.

From the workspace root after `nvm use` and `yarn install`, execute the literal CPU
walkthrough and display its fitted model and parameters:

```bash
yarn vitest run --project node modules/analysis/test/analysis-core/first-run-docs.node.spec.ts -t 'CPU variogram walkthrough'
```

Find an operation through the [API task chooser](docs/api/README.md#find-an-operation).

| Package | Contents |
| --- | --- |
| `@luma-contributors/analysis` | Spatial analysis, network, terrain, dataframe, raster, point-cloud and [Gaussian splat analysis](docs/api/splat-analysis.md) |
| `@luma-contributors/lenses` | Computation lenses, computation views and scenario packs that document the operations |
| `@luma-contributors/acoustics` | [Signal processing, wave simulation and physical synthesis](modules/acoustics/README.md) (private alpha) |
| `@luma-contributors/react` | [React hooks, GPU maps and linked statistics](modules/react/README.md) (private source workspace) |

Open [Luma Atlas, the React GIS workspace](examples/deck/react-spatial-analysis) with
`yarn workspace @luma-contributors/react-spatial-analysis start`. Add sample or local
layers and open **Toolbox** to find compatible analyses. Try a bridge closure or
map drainage with the [processing guide](modules/react/PROCESSING.md). Use SQL,
connect tools in **Model builder**, compare results and save the project.
Open **Catalog** or **Pipeline** to explore contributors, draft input bindings
and run available GPU examples.
The [React API](modules/react/README.md#choose-an-entry-point)
also supports custom contributor graphs, raster algebra, dataframes, GeoArrow, A5,
point clouds, splats and reproducible pipeline records.

The [showcase](examples/deck/spatial-analysis-showcase) and [explorer](examples/deck/spatial-analysis-explorer)
use deck.gl `10.0.0-alpha.4`.
Deck owns the rendering lifecycle and shares its luma.gl device with analysis.

For a small integration example, [draw great-circle midpoints](docs/api/gpu-spatial-analysis/operators-lines.md#great-circle-pairs-in-a-deckgl-layer)
with a stock deck.gl `ScatterplotLayer`. The [example code](examples/deck/spatial-analysis-showcase/great-circle-pairs/analysis.ts)
passes luma.gl graph results directly to the layer and reuses the buffers on updates.

## Relationship to luma.gl

The packages build on published `@luma.gl/core`,
`@luma.gl/shaders` and `@luma.gl/graph` through their public entry points and carry no copies
of luma.gl APIs. A few small WGSL helpers are pinned copies, each registered in
`dev-docs/upstream-workarounds.md` and compared with upstream text by a test. See
`dev-docs/upstream-first-plan.md`.

`apache-arrow >=21.2.0` is a required peer of analysis, including for native imports of the
authoring and network entry points. The accepted luma.gl peer range is `~10.0.4`,
which also permits stable 10.0.x versions. The integration target and the accepted range are
separate: see the [alpha package contract](dev-docs/release-package.md) for installation and
packed-consumer verification.

Plans go in `dev-docs/roadmap.md`; see `dev-docs/README.md` for the dev-docs index.

## Repository map

| Path | Contents |
| --- | --- |
| `modules/analysis`, `modules/lenses`, `modules/react`, `modules/acoustics` | Package sources, tests and READMEs |
| `docs/api` | API documentation by domain; `docs/table-of-contents.json` orders it |
| `docs/lens-records` | Generated lens records used by the docs and lens tests |
| `dev-docs` | Roadmap, contributor contract, coverage matrix, upstream workarounds and proposals, research |
| `examples/deck` | Spatial analysis showcase and explorer, and React workbench |
| `examples/splat/analysis-lab` | Thirteen lenses for one synthetic splat scene, with depth, elevation, viewshed and LiDAR among the products. [Gaussian Splat Analysis Lab](examples/splat/analysis-lab/README.md) |
| `examples/perception/ask-the-scene` | Inspect 3D objects and query their spatial relations in a procedural room or a caller-supplied photo. [Ask the scene](examples/perception/ask-the-scene/README.md) |
| `examples/perception/camera-rig` | Follow objects across four simulated cameras and inspect rig calibration, reconstruction and routing. [Camera rig](examples/perception/camera-rig/README.md) |
| `examples/perception/molmo-reference` | Generate offline Molmo 3 grounding fixtures with Python and inspect them in a browser. [Molmo 3 offline reference](examples/perception/molmo-reference/README.md) |
| `examples/perception/shared/weights` | Verify and cache caller-supplied model weights and check GPU allocation limits. [Perception weight cache](examples/perception/shared/weights/README.md) |
| `examples/perception/walkaround` | Replay a procedural RGB-D room or process local video to inspect depth, mapping and routes. [Walkaround](examples/perception/walkaround/README.md) |
| `website` | Static docs site (TanStack Start, prerendered); `yarn website-dev`, `yarn website-build` |
| `scripts` | Build, export verification, upstream-first guard and the original split scripts |
| `CHANGELOG.md` | Release history |

## Development

```bash
nvm use
yarn install
yarn typecheck             # needs NODE_OPTIONS=--max-old-space-size=8192
yarn typecheck-tests       # staged checks; see runner and exclusion policy below
yarn build                 # ESM + CommonJS + declarations
yarn verify-package-exports
yarn lint
yarn test-node
yarn test-headless         # Playwright Chromium with WebGPU
```

`yarn typecheck-tests` runs ordinary tests sequentially by package and family, followed by
React example-backed specs, the perception example workspaces, and website-backed specs.
The [runner](scripts/typecheck-tests.mjs) preserves all caller `NODE_OPTIONS`, including a lower
supplied heap limit, and adds an 8,192 MiB heap only when no heap limit is supplied. Each project
has its own incremental cache. `.typecheck/test-family-stages.json` records the ordinary test and
perception example roots and configurations. Test programs also include imported source dependencies.
`--roots <file|->` and `--source-roots <file|->` typecheck only the listed specs or source files (a
merged program under `.typecheck/scoped/`). Standalone runs skip families whose recorded inputs are
unchanged, which is not a certification; `--no-skip` disables it, and `yarn verify` always passes it.
Every compiling run writes a JSON summary (default under `.typecheck/`, or `--summary-file`); `--generate-only` writes none unless it generates zero stages. The first run after the November 2026 runner
change rechecks every family once.

While iterating, `yarn test-quick` (Node only) and `yarn test-changed` select the specs a change
can affect; see [AGENTS.md](AGENTS.md) and [testing gates](dev-docs/testing-gates.md#test-tiers-and-change-based-selection-ti).
The [exclusion manifest](test/spec-exclusions.json) records `excludedFromTypecheck`;
`excludedFromRuns` separately controls runtime test exclusions. Consult the landed runner and
manifest rather than assuming those sets or memory policies are the same.

## Datasets and licensing

Analysis ships under `MIT AND Apache-2.0 AND BSD-3-Clause`; individual files retain their SPDX
expressions. See its [licence and notice inventory](modules/analysis/THIRD-PARTY-NOTICES.md)
and the MIT [LICENSE](LICENSE) for MIT components. Example and lens datasets have third-party licences recorded
in `THIRD-PARTY-DATA.md`. Some are non-commercial (CC BY-NC) or share-alike (ODbL), so
`@luma-contributors/lenses` stays `private` until that is resolved.
