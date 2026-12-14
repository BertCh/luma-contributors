# Luma Atlas · React GIS workspace

Use Atlas to inspect GIS layers, run Toolbox analyses and draft contributor
pipelines. The map uses deck.gl and shares its WebGPU device with Toolbox.
Canvas 2D and CPU tool engines are available when WebGPU is unavailable.

```sh
nvm use
yarn install
yarn workspace @luma-contributors/react-spatial-analysis start
```

Open the printed URL. The [workspace](src/app.tsx) keeps one map mounted as you
move between layers, analysis tools, contributor details and pipeline drafts.

## GPU examples

Choose **GPU examples** or open `#gpu-examples` to explore Chicago census
tracts and run Deck.gl examples for spatial clusters, point-in-polygon joins,
walking ranges and terrain surfaces. The Deck analyses require WebGPU. Close
the examples to return to the same workspace.

## Chat beside the map

Choose **Chat** in the toolbar or **More tools → Chat** on small screens.
The same conversation is available in **Toolbox → Assistant**. Try “Run
global and local Moran’s I for county income. Map the local result and explain
the findings.” Ask for the p-values or switch back to the source layer. The
assistant can request schemas and settings. **Allow row reads** under **Data
access & settings** grants access to values, summaries and findings and allows
assistant-run attribute filtering. Approve each requested map or Toolbox
change. **New chat** clears the conversation and resets row access.
WebMCP starts off. Use **Enable WebMCP** in the same settings on a compatible
browser. Changing projects clears the conversation and resets both permissions.

For local staging, put `OPENAI_API_KEY` in this example's ignored
`.env.staging.local` file or set it in the shell, then run from the repository root

```sh
yarn workspace @luma-contributors/react-spatial-analysis start --mode staging
```

The loopback development server uses the key automatically. Restart after
changing it. Never prefix the key with `VITE_`. Regular development, builds
and previews use the optional paste field. Review
[what goes to OpenAI](../../../modules/react/PROCESSING.md#in-app-openai-suggestions)
before sending a message.

## Start in Toolbox

Choose **Toolbox** to see what you can run on your data. Search by question or
method, show compatible tools, filter by CPU or WebGPU and pin favorites. The
map starts with county income. Try **Local Moran’s I** with **Automatic**,
**WebGPU** or **CPU** on the form. The result identifies the engine that ran.
Choose **Model builder** and try **Area and perimeter**. The model
measures the counties once, then ranks area and perimeter separately. Both
branches appear directly on the map. Undo once to return to the original map.

For a two-layer example, add **Helene rainfall**, open **Toolbox** and search
**spatial join**. Choose **Group points by polygon** and set **Point value** to
**Sep 27 (mm)**. Switch **Input layer** to **US counties** to see the reverse
operation. The search stays open on phones, too. Try **heatmap**, **nearest
neighbor** or **bridge closure** to find related methods. A tool that needs
another geometry can suggest a loaded layer.

- **Discover** connects workflow guides and the contributor catalog to map tools,
  live examples and developer contracts. Each option explains what it takes as input.
- **Assistant** can run tools and custom pipelines on the map. Paste your own
  OpenAI API key or use a browser assistant with WebMCP. Read about
  [what gets shared](../../../modules/react/PROCESSING.md#ask-for-a-tool-suggestion)
  before using either option.
- **SQL** runs a read-only query on the active layer's matching rows. Save queries
  locally or export them for reuse.
- **History** restores Toolbox inputs and parameters. Show a result on the
  map or compare recent runs. Use **Apply to more layers** to run a batch.
- **Add data** includes four simulated examples. Follow the
  [processing guide](../../../modules/react/PROCESSING.md#try-a-complete-analysis)
  to test a bridge closure, map drainage, track harbor visits or estimate canopy height.

Link directly to a tool with `?tool=local-moran`. Each tool has an ID in the
[registry](../../../modules/react/src/workspace/processing/tools.ts).
Toolbox processing runs in the browser. CPU tool runs use workers when
available. WebGPU tool runs require a WebGPU browser and device. Successful
runs publish directly to the map. History offers previews for up to six recent
runs within a shared budget of 180,000 output features. Run settings can survive
preview eviction and project reopening. Replaying them requires the original inputs.
See the [engine table](../../../modules/react/ENGINES.md) for both implementations.

## Try the inline analysis panel

Open **Analyze** to see the layer, matching feature count, geometry and usable
numeric fields. The operation list follows your filters and the other loaded
layers. Expand **Unavailable operations** to see what would make another tool
usable. For example, search **spatial join** in **Quick find** on US counties,
then add **Helene rainfall** and repeat the search. Enter opens **Summarize
points in polygons** with the counties available as a target. Choose **Sep 27
(mm)** to include rainfall statistics. The filter applies to the active stations
and the result contains all target counties. Undo restores the input.

- **Explore.** Start on US counties. Use **Quick find** (⌘K or Ctrl K with focus
  inside the workspace) to locate a matching feature by name, switch layers, color
  by a field or open a tool. The bookmark icon on the map opens local place search,
  longitude/latitude entry, view history and named bookmarks for the session.
- **Compare.** Box-select a region, then open **Profile**. Choose a field to
  compare its distribution in the region with the whole layer. Inspect missing or
  invalid entries, choose a histogram bin, or switch to **Values** to isolate a
  category. The inspector keeps a removable snapshot of the matching row IDs.
  Clearing the result filter leaves the original box in place.
- **Compute.** In **Recipes**, try **Rank by area**, choose **Run recipe** and check
  the output map and legend. The result appears on the map and hides the input. Undo returns to the filtered input.
  Save the steps as JSON to run them on another compatible layer.
  **Add step** offers choices for the preceding output. Try moving **Rank
  values** before **Measure geometry** to see the missing field, then move it
  back to enable the run.
- **Model.** Under **Analyze**, try **Weighted suitability** on two indicators.
  Set which direction scores higher and change the weight to see the top three.
  The score spans 0–100 based on the observed ranges for complete pairs. Filters
  change those ranges. **Nearest feature** and **Radius catchment** measure
  great-circle distances between bounding-box centers. The same-layer search
  excludes the source row. A separate target layer contributes all of its rows.
- **Interpolate.** Add **Helene rainfall** and choose **Analyze** then
  **Interpolate surface**. WebGPU estimates a value at each grid center using
  inverse distance weighting. Inspect **Sample count** alongside the estimate
  with **Compare**. Exact hits bypass the minimum sample count. Unsupported
  cells are omitted. This regional example accepts up to 25,000 finite sample
  locations. It reads back predictions and counts for a grid up to 96 × 96,
  then makes ordinary exportable polygon features.

## Work with a layer

1. Start with US county income. Use **Style** to choose a numeric column, a
   classification method and a palette. **Compare** reveals a second field across
   a movable divider. **Basemap** controls the background, labels and graticule.
2. Drag across the distribution, choose a legend class or search attributes.
   Use **Attribute filters** to combine named comparisons with **all** or **any**.
   Box and lasso selections use feature bounding-box centers or intersecting geometry.
   The table, analysis, export and map use the intersection of active filters.
3. Choose **Analyze** to extract filtered features, create buffers or centers,
   measure polygons, calculate fields, aggregate into cells or summarize points by polygon.
   Try **Spatial lag** on Population with a 100,000 m radius to map the mean of nearby
   counties. This uses bounding-box centers, not contiguity. Use **Layer settings**
   to rename or duplicate a result, or undo to recover the original filtered view.
4. On polygons with a numeric field, run **Local Moran’s I** or **Getis-Ord Gi***
   with queen or rook adjacency. This step requires WebGPU. Neighborhoods are
   computed on filtered geometry. Inspect the statistic, p-value, Benjamini–Hochberg
   adjusted p-value and neighbor count in the output. The initial scale centers on
   zero. In the inspector, choose a **Patterns · BH 5%** bar to isolate a
   cluster or hot spot. Drilling into a result preserves the original test.
   The form checks for at least five finite values that vary at GPU precision.
   The actual neighbor count depends on shared boundaries and is checked during the run.
5. Try **Add data** → **Japan earthquakes** and open **Timeline** to play through
   dates. **Day** uses a separate UTC calendar date column. The elapsed-days
   field counts from the archive origin. Chicago tracts, Helene rainfall
   stations, US states and world countries are available from the same menu.

## Bring data in and take results out

Drop files on the map or choose **Add data** → **Open local files**. Review
GeoJSON points, lines or polygons (including multipart features), or map columns
from comma, tab, semicolon or pipe-delimited tables. Inspect the map thumbnail,
extent and rejected records before importing. Skipping bad records is opt-in per
file. All files in a batch enter the stack in one undoable action. Input stays
in this browser and is parsed in memory. WKT, newline-delimited records,
GeoArrow, GeoParquet, GeoTIFF and point clouds have their own
[format and coordinate requirements](../../../modules/react/PROCESSING.md#local-files).
Verify the extent after choosing a source EPSG code for projected coordinates.
This Web Mercator map uses local vectors.
Distance and area measurements are approximate.

| Export choice | Contents |
| --- | --- |
| Geometry or attributes | GeoJSON geometry and properties or spreadsheet-safe CSV attributes with bounding-box centers. Choose matching rows or the full active layer. |
| Map image or map report | PNG of the map, or a composed page with title, notes, legends, summaries and sources. Counts include off-screen matches. Faded features can still be visible. |
| Save layers and styles | A version 1 `.lumamap` with every layer, including all original rows, computed fields, published analysis tables, summaries and styles. |
| Save project | A `.lumaproject` adds the active layer, filters, selected row, camera, basemap, labels, grid, comparison divider, pinned tools, model and Toolbox run settings. |

Open a project or layer stack on its own. Both replace the stack and include
hidden data. Session previews, undo history, GPU state, spatial weights, bookmarks,
inline recipes, notebook entries and contributor pipeline drafts are excluded. Save those portable documents
separately. Check source credits and local filenames before sharing exports.

## Contributors and pipelines

**Catalog** opens **Contributors**, which searches the full catalog by analysis question, data flow and
entry point. **Configure inputs** uses the API inventory to draft scalar values
and resource bindings. Where registered, **Run example** loads a live scene
with its own example data. Compare parameter settings with A/B snapshots.
Choose **Save run** to add the example settings and displayed readout to the
**Run notebook**. Name the run, add notes, compare two runs of a scene or recall
settings. Export the notebook to keep it beyond this session. Import validates the
scene identity, seed and parameters. Recall starts a fresh run. Animation time,
gestures and GPU buffers are excluded. **Back to map** returns to the current layers.

**Add to pipeline** appends the chosen contributor and its configured draft.
**Pipeline** suggests downstream operators using port types and lists other
required inputs. Edit, duplicate, reorder or review stages. Inspect a stage in the catalog, then return to the draft.
Save and reopen plans as JSON. These are designs for a host application to bind
and execute. The map's **Analyze** panel runs the tools wired to the active data.

See the [React guide](../../../modules/react/README.md#gis-workspace),
[operator API](../../../modules/react/OPERATORS.md) and [scene adapter](src/live-runs.ts).
Some raster scenes need `yarn workspace @luma-contributors/website prepare-display-rasters`.

## Data and checks

The [sample loaders](src/gis.tsx) reuse Natural Earth, US Census Bureau, CDC/ATSDR
SVI, CDC PLACES, BLS via USDA ERS, Chicago community areas, USGS ComCat via
poopdeck.gl and NOAA GHCN-Daily data. See [dataset terms](../../../THIRD-PARTY-DATA.md).
Keep the example private and check the source terms before redistributing any data.

```sh
yarn workspace @luma-contributors/react-spatial-analysis typecheck
yarn workspace @luma-contributors/react-spatial-analysis test-node
yarn test-node modules/react/test
yarn test-headless modules/react/test
yarn workspace @luma-contributors/react-spatial-analysis smoke
```

The example's Node tests cover packed UTC dates, chart readbacks, and sparse
surface fields without a browser or GPU.

The smoke test runs a production preview in Chromium with WebGPU. It exercises
map tools, GPU statistics, import and export, timeline playback, pipeline and
catalog navigation, mobile layout and representative density, network and splat
scenes. It also opens the GPU examples and waits for their Deck analyses.
The [processing checks](processing-smoke.mjs) run Local Moran’s I on filtered
counties and check direct publication, the exported features and a later history
preview. They exercise a branching workflow, restored history and pins,
a grouped SQL result, a catalog link to a tool, a street closure, gap filling
and a mobile terrain run. The browser suite also checks that reclassification
leaves dispatch and readback counters unchanged. Set `SCREENSHOT` to a PNG
path to capture the main steps.

The repository’s local merge gate includes the dedicated full example typecheck,
the React Node chunk, the headless React specs and the contributor chart field
freshness check.

### Run the WebMCP checks

From `examples/deck/react-spatial-analysis`, run `node webmcp-smoke.mjs`.
The [browser checks](webmcp-smoke.mjs) start a fresh Vite development server
and use Chromium’s experimental WebMCP testing interface with the actual
registered tools. They cover filtered counties, the map chat handoff, a mobile
rainfall join, publication and undo, and sample analyses with the Automatic
engine setting. The rainfall assertions use CPU-precision reference values.
No OpenAI requests or remote data are needed. Set `SCREENSHOT` to a PNG path to
capture the review forms.
