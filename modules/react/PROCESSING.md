# GIS processing guide

Start with a question in **Discover** or a method in **Toolbox**. Choose a layer,
check the row count and units, then choose **Run tool**. The result appears on
the main map and becomes the input for the next operation. A batch or workflow
adds all its kept layers together. Undo once to restore the previous view. The [workspace guide](WORKSPACE.md) covers the map and its filters.

The [tool registry](src/workspace/processing/tools.ts) is the list of operations
that accept map data. The [28 workflow templates](../analysis/src/gpu-spatial-analysis/ontology/analysis-experience/workflow-templates.ts)
describe questions and methods. Each links to one or more related tools. Some
tools answer part of a question or use a different estimator. Check the method
and output in the tool form before interpreting a result. The broader contributor
catalog also includes low-level kernels. A live example uses its own inputs, and
a [contributor plan](OPERATORS.md) needs an application to bind its resources.

## Ask for a tool suggestion

Open **Chat** beside the map. Try “Run global and local Moran’s I on median
income, show the local result and explain what you found.” Follow up with
“What were the p-values?” or “Go back to the source counties.” Chat can run
an analysis, look up the test table and switch between results and inputs.
The layer selector brings the chosen layer to the front. Switching layers
resets filters. **History** can show a mapped result or restore its settings.

### In-app OpenAI suggestions

Ask for advice to see a proposal. **Run on map** executes it directly.
**Review in Toolbox** lets you edit it first. The Toolbox assistant uses the
chosen input. Map chat follows the active layer. **Enter** sends a message and
**Shift+Enter** adds a line. Closing the panel cancels pending work and keeps
the conversation. A change of workspace controller or project clears the
conversation and resets both row access and WebMCP. **New chat** clears the
conversation and resets row access. Each new lab launch request reapplies its settings and cancels
the current run. Close Toolbox to leave a failed panel load.

On localhost or HTTPS, paste your own OpenAI API key into the masked field.
Use the keyboard or device paste menu if **Paste key** cannot read the clipboard.
[Local staging](../../examples/deck/react-spatial-analysis/README.md#chat-beside-the-map)
uses the server key automatically when available.

Both the browser and local staging server use the OpenAI Responses API with
`gpt-6.3-astra`, medium reasoning effort and `store: false`. One question can
trigger several API requests as the assistant uses tools. Each request can incur
charges and has a 4,096-token output limit covering reasoning and the tool call
or reply.

Expand **Data access & settings → What’s shared?** to review the current layer ID. Each **Send** includes
your message, up to four recent exchanges, the layer ID and tool definitions.
Follow-up requests include the results of actions taken for this question, such
as field names, layer options, summaries or test results. Each question starts
without these lookups. A turn can make up to 12 calls. A turn that reaches the
call limit, times out, is canceled or receives an incomplete reply can keep
completed actions in the conversation. Send again or ask a follow-up to continue
from those results. **Allow row reads** is off by default. It grants both assistants
access to row values, field summaries and findings, and allows them to run
attribute filters. A row read returns up to ten records and eight attributes.
An approved run can report its output row count, including a filter’s count.
Preparing a form, running and publishing an analysis, and bringing a layer
forward each require approval when requested by an assistant.
**Insert field summary** computes statistics for the matching rows locally and
adds them to your draft. Review or delete the text before sending it.

Chat keeps the 12 most recent proposal executions in the current project.
When you revisit a published result and send a follow-up, chat looks up the
proposal by the selected output layer and, when supplied, its run ID. It can
include the run ID, tool and actual engine even after the original exchange
has left the four-exchange history.

The conversation and pasted key stay in workspace memory across panels.
**Clear key** discards the pasted key. Reloading discards both the conversation
and pasted key. The app excludes both from project files, browser storage and
WebMCP. Use a personal key only in a trusted workspace. Scripts running on
the page can access a browser-entered key.
For a shared deployment, keep service credentials on your own backend following
[OpenAI's key safety guidance](https://help.openai.com/en/articles/5112595-best-practices-for-api-key-safety).

### Browser assistants with WebMCP

WebMCP starts off. In a compatible browser, select **Enable WebMCP**
under Chat’s **Data access & settings** to register tools. The chat footer
shows registration status. The browser assistant uses its own connection and
requires no app key.

| Tool | Example arguments | Effect |
| --- | --- | --- |
| `list_analysis_tools` | `{"query":"spatial join"}` | Search the same terms as Toolbox. Return compatible matches and reasons for unavailable matches. Use `offset` to page through 12 matches at a time. |
| `describe_analysis_tool` | `{"toolId":"join-areas","values":{"field":"Sep 27 (mm)"}}` | Inspect engines and their difference notes, choices, active defaults, output and validation. Supply partial values to refresh dependent options. A geometry mismatch can return a `suggestedLayerId`. |
| `prepare_analysis_tool` | `{"toolId":"join-areas","values":{"field":"Sep 27 (mm)"}}` | Validate and open the form for review. |
| `list_analysis_layers` | `{}` | Find layers and recent runs by ID, including source and output links. |
| `read_analysis_schema` | `{"layerId":"1"}` | Get available attributes, table fields and current color field. |
| `run_analysis_tool` | `{"toolId":"global-spatial","engine":"CPU"}` | Request approval to run locally and return map and run IDs and the engine that ran. |
| `run_analysis_pipeline` | `{"steps":[{"toolId":"extract"},{"toolId":"rank","values":{"field":"Median income ($)"}}]}` | Execute a workflow and map the kept outputs in one change. |
| `read_analysis_findings` | `{}` | Get the active result summary and aggregate tests. Use `runId` for a specific step. |
| `summarize_analysis_field` | `{"field":"Population"}` | Calculate statistics for the matching rows. |
| `read_analysis_rows` | `{"fields":["name","Population"],"sortBy":"Population","descending":true,"limit":3}` | With row access enabled, read selected attributes. Use `table:true` for the result table. |
| `show_analysis_layer` | `{"layerId":"1"}` | Bring the specified layer to the front. |

A pipeline starts from the selected rows. Each subsequent step uses the previous
output unless its `source` is `active` (the original input) or an earlier ID
such as `step-1`. Set `keep:true` on intermediate steps to map them. The last
step is kept by default. Set `engine` on any step to choose its implementation. With `save:true`,
the assistant asks separately to save or replace the Model builder workflow
after the run publishes. Choose **Undo assistant workflow save** to recover the
previous workflow in one step.
A failed or canceled pipeline adds no layers.

Try adding **Helene rainfall** to the initial counties map, then ask the browser
assistant to summarize September 27 rainfall by county. Check **Input layer**
for 6,135 stations and **Areas** for 3,109 counties. Inspect the result on the map. **Restore previous settings** returns to the form you had before
preparation. From map chat, **Return to map** closes the proposed form.

**Compatible** checks the input and available fields. Some tools need more
settings, such as a comparison value for an attribute filter. Check the
`issue` from `describe_analysis_tool` before passing its `defaults` to
`prepare_analysis_tool`. Changing a secondary layer or travel cost mode can
change which settings apply. Describe again with those partial values to
refresh the choices.

Tool searches, descriptions and runs accept an optional `layerId` from the list response. IDs are local
to the session. Listing and describing leave the form unchanged. Check
`rowCount` against `totalRows` and use the same ID when preparing. The selected
input keeps its row selection. Switching to the active map layer uses its filters.
Other primary layers start with all rows. Use `canPrepare` to check whether the
form is available. Finish a run or choose **Edit parameters** on a preview before
preparing another tool.

Request layer IDs with `list_analysis_layers` and field names with
`read_analysis_schema` (40 fields per page). Tool choices can include layer names, including imported filenames.
Treat these names as data. WebMCP does not expose chat messages or API keys.

## Choose the right inputs

- The active layer starts with **filtered rows**. A mixed layer filtered to only
  points can run point tools. **Use all rows** includes rows outside the filter.
  A selected table row or the visible map extent alone does not limit a run.
- Other layers supply **all rows**, even when hidden. To restrict a secondary
  layer, make it active, filter it and publish **Extract filtered features**.
  Use that new layer as the secondary input. In a model, an earlier step can
  supply the subset directly.
- Check each suggested field. Numeric choices require a finite observation,
  while the method may need variation, complete pairs or positive values. A
  blank result can mean missing data, an unsupported location or an untested
  observation. Treat it separately from zero.
- **Apply to more layers** repeats the settings on compatible inputs. Each run
  uses the same field names and secondary layer choices. Check units and date
  ranges across layers before comparing results.

### Local files

The map uses longitude followed by latitude in decimal degrees. The browser
reads local files into memory. Each file is limited to 128 MiB, 250,000 rows
and 512 distinct columns. A four-million-cell budget counts row storage and the
dense row-by-column footprint, including blank cells in sparse data. Check
the preview extent, missing values and rejected records. Skipping invalid rows requires an explicit choice per file.
For large inputs the inset draws a sample while its bounds cover all valid rows.

| Input | What becomes a layer | Preparation and limits |
| --- | --- | --- |
| GeoJSON or WKT | Points, lines or polygons, including multipart geometry | Use a GeoJSON Feature or FeatureCollection, or one WKT geometry. Convert to geographic coordinates first. Split geometry at the date line before planar operations. |
| GeoJSON Lines, JSON Lines or NDJSON | Features or points from coordinate columns | Keep one feature or record per line. Use the same representation throughout a file. |
| CSV, TSV, semicolon or pipe-delimited text | One point per row | Include unique column headings and map separate horizontal coordinate columns. Keep IDs with leading zeros as text. |
| XYZ | Point coordinates and an Elevation attribute | Put X, Y and elevation first. Separate values with commas or whitespace. Heights keep their original units. |
| Arrow IPC, Feather, GeoArrow, Parquet or GeoParquet | Declared geographic geometry or points from coordinate columns | Use supported GeoArrow or GeoParquet metadata for geometry. Convert projected geometry before import. A plain table needs coordinate columns. |
| LAS, LAZ, PCD or PLY | Point vertices, Elevation and available scalar fields | Up to 250,000 vertices. Supported LAS projection metadata enables horizontal reprojection. Otherwise supply geographic coordinates. Convert elevation to meters for cloud tools. |
| GeoTIFF | First image as rectangular polygon cells, one numeric field per band | Provide a supported EPSG code and georeferencing. The decoder limits the image to 16 million pixels and 128 MiB decoded. The map accepts up to 65,536 cells and four million cell-band values. |

For coordinate tables, including XYZ and plain Arrow or Parquet tables, map
X to longitude or easting and Y to latitude or northing. For projected values,
set **Source CRS · EPSG** to the source code, apply it and verify the new
extent. The browser converts supported coordinate systems to EPSG:4326.
That setting applies to columns. Reproject encoded geometry separately and
supply geographic coordinates in degrees. Arrow and Parquet dates and
timestamps are shown as UTC ISO text at millisecond precision. Some compressed
GeoTIFF encodings require the consuming app to install the loaders.gl
`geotiff` compatibility peer.

The [raster importer](src/workspace/import-raster.ts) applies scale and offset,
maps NoData to missing values and reports the resulting dimensions. For a
projected, rotated or oversized grid it samples the nearest source pixel at each
new cell center. Review and confirm that grid before analysis. Nearest-neighbor
resampling can change sums, extrema and small features. For population totals
or narrow streams, prepare a suitable aligned grid first. The [file reader](src/workspace/import-file.ts)
does not convert vertical units or infer a vertical datum.

### Multi-layer operations

| Active input | Additional inputs | Tool and output |
| --- | --- | --- |
| Points or polygons | The other geometry | **Group points by polygon** or **Summarize points in polygons** returns polygons with counts and optional value summaries. Choose the active side to control which features are filtered. |
| Polygons | Points with a measurement | **Distribution by zone** returns median, two selected percentiles and valid counts per zone. |
| Any supported features | Polygon mask | **Clip to polygons** and **Erase by polygons** cut features at the combined mask. **Intersect layers** produces each overlap with target attributes prefixed by `overlay.`. |
| Any supported features | Another layer | **Select by location** keeps whole intersecting features. **Nearest feature** and **Radius catchment** use bounding-box centers and spherical distances. |
| Any supported features | Lookup or additional layer | **Join by attribute** matches trimmed key text, preserves leading zeros and rejects repeated lookup keys by default. **Merge layers** appends rows and aligns fields by exact name. |
| Source polygons | Non-overlapping target polygons, optionally a density grid | **Areal interpolation** and **Dasymetric redistribution** produce transferred values or an allocation ledger by source. |
| Facility points | Demand points | **Straight-line catchments** returns facility summaries or a grid of allocated cells. It measures proximity on a regional grid. |
| Earlier points | Later points | **Compare point periods** returns per-cell differences and coverage. A single timestamped layer can instead be split at the midpoint of its time range. |
| Active grid | Zone polygons, plus an optional population band on the active grid | **Zonal statistics and exposure** returns summaries, coverage and area or population at or above a threshold. |
| Later grid | Earlier grid or band, optionally zone polygons | **Raster change by cell or zone** subtracts earlier from later over common valid cells. Output is a difference grid or a layer of zone summaries. |
| Street lines | Start and destination points | **Fastest route** returns a line. **Network reachability** only needs start points and returns timed network vertices. |
| Street lines | Facilities and demand points | **Nearest facility by road**, **Drive-time bands** and **Street closure impact** return demand points. **Reachable demand** returns facilities. |
| Timestamped points | Polygon zones | **Dwell by zone** returns visits, distinct tracks and dwell time per zone. |

Polygon ownership depends on the question. Point summaries count shared
boundary positions in every covering zone. Dwell and raster exposure assign a
stop or cell center to the first covering zone. Check overlap and feature order
when comparing those methods.

## Choose a method

Every Toolbox method offers **WebGPU** and **CPU**. **Automatic** prefers
WebGPU and selects CPU if the device is unavailable or preflight identifies
unsupported inputs or a deterministic WebGPU limit. Choose CPU directly when
you need its numerical method. An explicit engine choice reports any
incompatibility with that engine. A failed WebGPU computation reports the
error. Check **Engine** in the result summary or history to see what ran.

A saved workflow step can specify `engine` as `CPU` or `WebGPU`. Omit it to
use Automatic. Changing the setting invalidates the step and its consumers.
Browser CPU runs use a worker when available. GPU runs use the workspace’s
shared device in a secure context. The [engine table](ENGINES.md) lists the
contributors, CPU methods and difference notes.

### Keep intermediate buffers on the GPU

Use **Preview on GPU** for rank or standardization. The preview computes and
draws on the workspace’s shared WebGPU device. It uses a second canvas context
while the main map keeps its default canvas. Opening the table reads up to 20
values per page.
Adding the layer to the map reads the full column once for the feature table,
history and export. It reuses the computation. The [resident API](WORKSPACE.md#resident-results)
also lets a host use its own device and defer publication.

Consecutive rank and standardization steps can share a submission when the
second step uses the new rank field. Compatible fill and focal steps can also
pass a complete grid through multiple operations and into terrain. These paths
preserve the intermediate layers required by history after submission.
An explicit CPU step, a cached result or an incompatible field breaks the
chain. The standard tool API continues to return serializable features.

### Pass a surface directly to terrain

Put **Slope, aspect and hillshade** immediately after a compatible surface
step, choose the output field below and leave the terrain no-data sentinel blank.

| Surface producer | Elevation field |
| --- | --- |
| Inverse distance weighting or ordinary kriging | Estimate |
| Spectral indices and band math | Band result, Normalized difference or Mask |
| Fill surface gaps | Filled |
| Focal statistics | Focal mean, Focal median or another focal statistic except Relative position |
| Raster change by cell | Change |

For a complete grid of at least three rows and three columns, both WebGPU
passes use the same elevation buffer and one submission. The result summary
identifies the shared input. History and the feature inspector still get both
results after submission. A preview of one stage, a cached input, a filtered
grid with omitted cells, a changed no-data rule or a different input field uses
the ordinary map layer path. Use the [resident API](WORKSPACE.md#keep-point-analysis-on-the-gpu)
when the host needs no feature copies.

### Geometry, fields and overlay

**Rank values** preserves the float64 ordering of finite inputs and averages
tied ranks. **Standardize values** uses the population standard deviation.
**Weighted suitability** rescales two fields over complete pairs to 0–100.
WebGPU standardization, spatial lag and suitability record the precision of
their calculated fields. **Spatial lag** uses a CPU radius below 17 m.
WebGPU rank, lag and scoring also check their working budget where applicable,
including the 128 MiB limit on large lag and rank inputs.

**Calculate a field** uses float32 arithmetic on WebGPU. Undefined results
become blanks. Use CPU for inputs outside the supported float32 range.
**Filter by attribute** compares numeric values in double precision on either
engine. An observation that equals the float32 rounding of the threshold
counts as equal to the threshold itself. Other observations compare against
the original decimal threshold. Choose CPU for **Contains** and **Starts with**.
Output tools that generate fields reject ambiguous names when those names
already exist.

**Bounding box centers** uses the extent. **Centroids** weights by area,
length or point count. Both can fall outside a concave polygon. Use **Interior
points** for labels inside polygons. WebGPU aggregates geometry measurements
by part using a local float32 coordinate frame. It can distinguish or collapse
different positions than CPU. Use CPU for spherical polygon measurements with
both holes and slanted edges, and for full topology checks. WebGPU geometry
limits include 200,000 rows, one million vertices and 32 MiB of working data.
Label search and segment validity checks each have a 100-million work limit.
Validity also caps stored intersection pairs at 200,000.

**Buffer** takes meters and rejects generated geometry that would cross the
antimeridian or reach a pole. Split the study area or use a suitable regional
projection. For WebGPU line and polygon buffers, each feature and its buffer
must fit within 1,000 km of the local frame origin. WebGPU accepts up to 256
line or polygon features in a buffer selection. Choose CPU for MultiPoint
buffers, larger surface selections or a wider local frame.

**Convex hull** encloses all vertices in each group. The WebGPU hull uses a
shared float32 lattice. Small or nearly collinear groups can lose vertices at
this precision. **Simplify geometry** takes degrees. WebGPU supports open
single-part lines and single polygons with at most one hole that does not touch
the shell. Select at most 256 polygons. Choose CPU for larger polygon
selections, unsupported geometry or topology-preserving line simplification.

WebGPU buffering and simplification each allow up to 100,000 selected rows and
check a 64 MiB working budget and device binding limits. Some limits, including
the 256-feature caps, are checked after Automatic selects WebGPU. Select CPU
explicitly when the selection exceeds those WebGPU limits.

**Split multipart features** repeats the original attributes for each part.
**Polygon boundaries** returns every ring, including holes. Adjacent polygons
each contribute their own edge.

**Check validity** on WebGPU screens geometry structure. Use CPU to detect nested
holes or polygon parts, disconnected interiors, and holes that leave a shell
through boundary vertices. **Repair polygons** uses a zero-width buffer on CPU
and an even–odd face repair on WebGPU. WebGPU stores float32 coordinates and
matches vertices within one billionth of a degree. Collapsed rows and invalid
assembled parts can fail. Automatic repair uses CPU for XYZ geometry.

WebGPU polygon **Dissolve**, **Clip**, **Erase** and **Intersect** use a shared
snap grid and even–odd fill. Narrow gaps and slivers can disappear. Automatic
uses CPU for inputs outside the WebGPU limits, extra ordinates and supported
point, line or mixed overlays. Both engines include boundary contacts in
**Select by location**. Float32 rounding can change membership near an edge.

**Nearest feature** compares bounding-box centers. Near ties can switch order
on WebGPU. **Radius catchment** uses an inclusive radius and float32 centers
and statistics on WebGPU. Polygon and catchment searches have up to 25 million
possible pairs and up to one million stored pairs, subject to device limits.
WebGPU polygon membership also caps total vertices, rings and parts at one
million. CPU point summaries and indexed distance counting cap candidate
work at five million. **Count points within distance** includes coincident
positions and self matches. For a MultiPoint origin, it counts the union of
target positions inside the inclusive great-circle radius of its parts.
WebGPU accepts up to 100,000 locations per input and 25 million possible
location pairs. For multipart origins it divides the search into batches and
keeps each origin intact to deduplicate its matches. Each batch allows at most
one million pairs, subject to working memory and device buffer limits. The
worst-case pair count for one multipart origin is its number of positions
times the number of target positions. If one origin exceeds the ceiling,
choose CPU or reduce the target layer.

**Areal interpolation** transfers totals or rates by overlap. WebGPU uses
float32 shares and a cell-center estimate of spherical overlap. **Dasymetric
redistribution** weights partial cells by density and assigns cells by center.
Its WebGPU shares use spherical cell areas and planar float32 overlap. Automatic
can use CPU for unsupported geometry or density data and for deterministic
limits checked by WebGPU preflight. CPU transfer passes limit candidate work
to 500,000 per budget. WebGPU has separate limits, including 10,000 rows,
40,000 vertices and 250,000 possible polygon-partition pairs where applicable.
Inspect the allocation ledger for unallocated totals.

### Point patterns and interpolation

**Aggregate to grid** keeps occupied cells. WebGPU returns cells from south to
north and west to east. Float32 locations can cross cell edges. Use CPU when
rejoining points to their exact bins. **Rasterize points** includes empty cells
and uses identical geographic cell boundaries on both engines. WebGPU rounds
numeric reductions to float32.

**Kernel density** smooths counts or nonnegative weights per km² without edge
correction. WebGPU uses a local plane scaled at the grid’s midpoint latitude
and cuts off the Gaussian after five bandwidths. The tool caps the point–cell
search at 30 million pairs.

**DBSCAN clusters** and **Cluster footprints** use WebGPU great-circle
distances in float32 at radii from 17 m to 20,015 km, with up to 4,000 locations.
DBSCAN includes each point in its neighborhood count. A border point joins the
first reachable group. WebGPU footprints use the shared hull lattice and
spherical measurements. Nearly collinear hull vertices can collapse.
Slanted-edge areas are approximate, and ambiguous half-world edges are rejected.

**Point hot spots** computes Gi* on a grid including empty cells. **Compare
point periods** uses the same cell boundaries and output fields across engines.
WebGPU rounds weights and aggregates for both methods and can lose changes
near float32 precision or reject values outside its range. Use CPU for those
inputs.

**Emerging hot spots** uses ever-occupied cells. Interior time boundaries
belong to the later period and the final period includes its end. ISO dates
use the first millisecond at or after each cutoff. CPU inference uses each
period and WebGPU inference uses the whole cube. Consecutive patterns count
only testable periods and require a testable final period. The trend test
needs at least eight valid slices and assumes independent periods.

**Inverse distance weighting** returns estimates and support counts.
**Ordinary kriging** also estimates variance and standard error. Automatic
fitting compares three variogram families on up to 512 evenly indexed sites.
Leave-one-out predictions reuse that model. Both tools accept up to 25,000
usable locations at float32 precision and at most 96 cells on the longest
grid side. Kriging budgets 100 million candidate visits across prediction
and full leave-one-out validation. The support and numerical rejection
counters describe raster predictions.

### Spatial statistics and models

All twelve methods in the table offer both engines. See the [engine table](ENGINES.md)
for their contributor names and precision notes.

| Method | What it computes |
| --- | --- |
| Local Moran’s I | Local association and spatial outliers |
| Getis-Ord Gi* | Local high and low concentrations |
| Global Moran’s I and Geary’s C | Global association for the connected sample |
| Empirical Bayes rates | Event rates shrunk toward the pooled rate |
| Excess risk | Observed events divided by expected events |
| Rate cluster map | Empirical Bayes smoothing followed by local Moran inference. WebGPU computes and scales rates in float32. CPU smooths in float64 before packing observations. |
| Contiguity lag | Neighbor means at a chosen graph order |
| Contiguity correlogram | Global association at each graph order |
| Linear regression | Ordinary least squares with an intercept and up to three predictors |
| Poisson regression | Counts with optional positive exposure |
| Binary probit regression | Binary outcomes with both 0 and 1 present |
| Regression with spatial diagnostics | Ordinary least squares followed by residual Moran inference |

Local Moran and Gi* require at least five finite observations that vary.
Conditional permutations allow one valid neighbor and use seed 1 on both
engines. Analytic inference requires four neighbors. Gi* permutations require
nonnegative observations. Significance cutoffs are inclusive at float32
precision. Permutation Bonferroni starts with the exact permutation probability,
multiplies it by the number of eligible tests, caps the result at one and
rounds to float32 before comparison. Displayed Gi*
counts use classifiable scores. An exact zero Gi* score is neutral. Moran
can report finite scores on rows excluded from inference. CPU scoring
preserves exact zeros and invariant permutation results. WebGPU rounding can
affect signs, tied probabilities and near-zero variances.

For contiguity lag and correlograms, CPU measurements stay float64. WebGPU
matches exact boundaries in local float32 coordinates and rejects positions
that collide when packed. Queen neighbors share vertices and rook neighbors
share edges. Graph orders go up to six. Correlogram inference needs a complete
neighborhood for the observations it uses. WebGPU doubles the smaller
permutation tail and omits normal p-values for three connected observations.

WebGPU rate precision is float32. Use CPU for counts or rates outside that range.
For Poisson regression, the complete sample includes the exposure field when
selected. Generated fields must have unambiguous names. For spatial regression,
WebGPU permutation inference centers on the simulated mean and checks whether
float32 can resolve residual variation. CPU centers on the theoretical
expectation. Direct engine calls can request observed-only spatial regression.

### Grids, terrain and remote sensing

Use regularly spaced points or equal rectangular cells in a north-up grid.
The extent including gaps must fit within 65,536 cells. Rasterize irregular
samples first. Check units and acquisition conditions as well as grid alignment.

- **Fill surface gaps** records each fill pass. Original observations keep
  pass zero and their input precision. WebGPU estimates gaps in float32.
  Filtered-out cells stay excluded.
- **Focal statistics and local relief** clips windows at edges and skips
  missing neighbors. Both engines average the two middle observations for an
  even median. WebGPU rounds measurements and window results to float32.
- **Landscape patches** groups connected cells of the same class. WebGPU uses
  WGS84 measurements for patch area and edge length. CPU uses a sphere.
- **Zonal statistics and exposure** and **Raster change by cell or zone**
  offer both engines, including the zone summaries. Zones own their closed
  boundaries, and the first covering zone wins. Float32 coordinates, bands
  and thresholds can change WebGPU results near edges or cutoffs. The
  WebGPU preflight limit is 500,000 possible cell–zone pairs.
- **Flow accumulation and drainage basins** and **Trace stream reaches**
  offer both engines. WebGPU breaks equal D8 slopes east-first and follows
  an outlet-directed gradient on filled flats. CPU follows a priority-flood
  tree. WebGPU uses WGS84 spacing and areas. Stream thresholds include the
  current cell. Reaches run from sources through junctions to outlets.
- **Contour lines** uses a bilinear saddle rule for WebGPU marching squares.
  Equality counts as high and a missing corner excludes the square. CPU uses
  a fixed northwest-to-southeast triangle split. The tools report geographic
  lengths. WebGPU uses spherical measures.
- **Slope, aspect and hillshade** uses either engine and needs at least three rows
  and columns. Set meters per elevation unit to 0.3048 for feet. Flat aspect is −1.
- **Spectral indices and band math** uses either engine on aligned bands. For
  NDVI use near infrared then red. For NDWI use green then near infrared.
  The optional 3 × 3 median repeats edge cells, ignores missing neighbors,
  keeps a missing center and selects the upper middle sample for an even count.

### Streets and access

Street lines connect at identical vertices. Add a shared vertex at crossings
where travel is possible. Points snap to street segments within the chosen
distance. Travel time excludes travel between each point and its projection.
Use speed in km/h or a field of minutes per entire street feature, distributed
by segment length. Reverse time can differ. The one-way field takes 1 for
forward, −1 for reverse and 0 for both.

**Street junctions** helps check incoming and outgoing links. **Network
reachability** maps travel from one start row with either WebGPU or CPU.
The routing engines share street preparation, snapping and output fields.
Travel limits are inclusive at float32 precision. For route, facility and
access searches, WebGPU rounds after each edge and CPU accumulates in float64
before returning float32 costs. Nearly equal alternatives can change a route
or facility assignment. For single-origin **Network reachability**, the CPU
reference also rounds after each edge and searches to completion. WebGPU uses
a round budget based on the number of nodes and rejects the run if it fails to
converge. Choose CPU for long chains that exhaust that budget. Direct session
callers can set `maximumIterations` from 1 to 1,024. **Nearest facility by road**
and **Street closure impact**
route toward facilities. **Drive-time bands** routes outward and counts each
demand point once, with inclusive upper bounds. Its output is a point map and
band table. **Reachable demand** counts overlaps independently for each
facility. Keep the network within 50,000 segments and the combined stop inputs
within 25,000 points. Large snap searches and repeated facility searches have
additional work limits. WebGPU preflight also checks up to 150,000 input
vertices and, for facility and band runs, up to five million estimated search
visits and 64 MiB of working data, subject to device limits. Use CPU for weights
outside the supported WebGPU range.

### Movement and point clouds

**Track quality**, **Build paths**, **Detect stops**, **Dwell by zone** and
**Resample tracks** offer both engines. Supply individual points and a track
ID. Date columns use epoch milliseconds. Automatic interprets numeric times
as Unix seconds. Filter mixed date and numeric selections before running.
The track and rolling window tools round times and duration settings to the
nearest millisecond.

Duplicate times and long gaps split paths. Quality totals include steps
across both. Stop detection groups consecutive slow steps and averages
their positions. WebGPU treats a moving step at the speed limit as travel.
For **Dwell by zone**, choose CPU for a connected segment that crosses the
antimeridian or spans more than 180° of longitude. A track can cover a wider
area when time gaps split it into supported segments.
Float32 can lose small displacements far from the first fix. Choose CPU if
a segment exceeds the WebGPU clock limit of 16,777,216 ticks. With
whole-second intervals, the tick also depends on the offsets of fixes within
each segment.

**H3 hexagon bins** counts positions. **H3 cell flows** takes exact 15-digit
hexadecimal text IDs. Only adjacent exchanges draw a shared border. WebGPU
float32 assignment and flow arithmetic can change bin membership or totals.
For collapsed boundaries choose a lower resolution or CPU. Automatic can
select CPU for mixed-resolution audits and known limits. WebGPU caps inputs
at 250,000 positions or pairs and 65,536 cells, with a 128 MiB working budget,
device binding limits and a 64-million pair-scan limit for flow.

**Rolling time window** includes both endpoints and tied observations in
trailing summaries. WebGPU accepts up to one million actual window matches.
**Trend by series** fits a daily slope for each series and uses its last
geometry. Both offer WebGPU with float32 measurements and CPU with host
precision. Interpret the slope as a descriptive result.

Both cloud tools offer WebGPU and CPU and accept up to 250,000 individual
returns spanning at most 2° per axis. Supply elevation in meters as a field
or third coordinate. **Terrain, surface and canopy** computes the ground
minimum, all-return maximum and their difference per cell. Without
classification, all returns contribute to the ground minimum. **Height
above ground** subtracts the ground minimum in the same cell.

## Try a complete analysis

1. **Rainfall uncertainty.** Choose Helene rainfall, then **Ordinary kriging**.
   Use `Sep 27 (mm)`, leave automatic fitting enabled and inspect the held-out
   predictions. Compare the standard error and estimate fields. For blank
   estimates, check both **Raster cells lacking support or valid settings** and
   **Numerically unresolved raster cells**. For insufficient support, check the
   search radius and minimum neighbor count. For unresolved systems, check sample
   spacing, the nugget and the variogram range. Compare supported cells and
   held-out root mean square error after changing settings.
2. **Bridge closure.** On the synthetic Bridge district streets, choose **Street
   closure impact**. Set facilities to Clinics, demand to Households and closure
   to `closed`. Choose street attributes, `minutes` and `oneWay`. Use `capacity`
   as facility weight. Compare `delayMinutes`, `accessLost` and `cutOff`. A
   longer trip can lose access within budget while still having a valid route.
   At five minutes two of the 20 demand points lose access to some capacity,
   and all still have a route.
3. **Terrain branches.** On the synthetic Valley terrain grid use the
   **Terrain and flow** model. Choose `Elevation with gaps` in its first step.
   Inspect the filled surface, then run both branches. Compare hillshade with
   drainage and check fill depth on the map.
4. **Fleet visits.** Use the synthetic Harbor fleet with `Track` and `Time`.
   Check **Track quality** for a displaced fix and a time gap. Run **Dwell by
   zone** with Harbor zones. Compare visit counts and total dwell minutes.
5. **Canopy height.** Load the synthetic Canopy returns. Run **Terrain, surface
   and canopy** with `Elevation`, `Classification` and ground class 2. Compare
   the terrain and surface bands. Use **Height above ground** on the original
   returns to inspect the points that contributed to each cell.

## Query and reuse results

In **SQL**, use a single `SELECT` from `active`. Quote field names containing
spaces. With US counties active, this query totals the matching county
populations by state.

```sql
SELECT state, SUM("Population") AS residents
FROM active
GROUP BY state
ORDER BY residents DESC
```

The analysis table has one row per state. Each matching county retains its
geometry and receives the state total. Summing that repeated field would count
a state multiple times. Use **Dissolve polygons** by state if you need new
boundaries. For spatial filters use `IN_ZONE(_row)` with polygon zones or
`WITHIN_RADIUS(_row, -87.63, 41.88, 50000)`. Both use bounding-box centers.
`INTERSECTS_BOX` tests geometry. SQL runs on CPU. The workspace checks the
five-million-cell input budget, including the row ID, before sending selected
rows to its worker. A query can contain up to 16,384 characters.
SQL displays inferred column types. Unsafe integer strings and leading-zero
codes stay as text. Blank and nonfinite readings are `NULL` in numeric columns.
Mixed text columns retain literal text. Wildcard queries preserve original map
properties. Use **Replace saved library** to keep readable entries and discard
unreadable ones. If a saved filter needs new literal syntax, rebuild it with
**Build a filter** and save it with **Update**.

For a numeric comparison with a cutoff that rounds in float32, **Build a
filter** uses `FIELD_THRESHOLD`. When writing SQL directly, use a condition
such as `"rate" >= FIELD_THRESHOLD(_row, 'rate', 0.05)` to match the attribute
filter’s cutoff behavior. The threshold matches the rounded value only for a
row whose value equals that rounding. Every other row compares against the
original cutoff. The query budget includes one projected column per distinct
field and cutoff used by `FIELD_THRESHOLD`.

**Model builder** accepts up to 32 steps. Earlier results can supply several
branches or secondary inputs. Preview prerequisites before choosing downstream
fields. The **Neighbors within 1 km** preset includes origins and points on the
radius. Tool forms require varying finite values where the method needs them.
Edit history is scoped to the project.
Session bindings remember layer IDs while the project is open. When reopening,
reassign missing or ambiguous named inputs. Mark the results to keep and choose
**Run workflow**. A workflow saves settings, engine choices and connections.
A workflow or Toolbox batch has cumulative budgets of one million rows,
eight million cells and 128 MiB of estimated output. Save a project to include
the layers as well.

Published analysis tables and diagnostic summaries travel with their layer
in both map and project files. Choose **View analysis summary** to reopen them.
The summary describes the complete published result, even if later filters hide
some features. Use **Download summary JSON** for a separate copy.
A result can carry `float32Fields` for whole columns, a grid’s `float32Cells`
for individual raster cells, or `float32Rows` for specific output rows in a
mixed-precision field. The row indices are zero-based and refer to the result’s
feature order. For example, an operation that changes geometry can carry raster
cell precision forward as row indices. These markers describe the data’s
precision and stay out of the displayed report.
Result-preview CSV uses spreadsheet-safe formatting. Report fields follow
their first appearance in sparse rows. Assistant row reads ordered by a
field include finite decimal values and omit unsafe integer text from that
numeric ordering. Ties keep input order. Scalar filters match exact values. Bounded findings stay available in the current
session after its preview dataset is evicted and its layer removed. Restored
report rows remain available through consented table reads.

## Run the same tool from a host

Use the workspace exports below when a custom view needs the same parameters,
validation and output as Toolbox. For example, pass street, facility and demand
layers with unique IDs and the original street row indices.

```ts
import {
  processingTools, getToolDefaults, getToolIssue, runTool,
  type MapLayer, type ToolInput
} from '@luma-contributors/react/workspace';

export async function compareAccess(
  streets: MapLayer,
  rows: readonly number[],
  clinics: MapLayer,
  households: MapLayer,
  signal: AbortSignal
) {
  const tool = processingTools.find(item => item.id === 'network-disruption');
  if (!tool) throw new Error('Street closure analysis is unavailable.');
  const input: ToolInput = {
    layer: streets, rows, kind: streets.kind, layers: [streets, clinics, households]
  };
  const values = {
    ...getToolDefaults(tool, input),
    facilities: clinics.id,
    demand: households.id,
    cost: 'field',
    minutes: 'minutes',
    oneWay: 'oneWay',
    closure: 'closed',
    opportunities: 'capacity',
    budget: 5
  };
  const issue = getToolIssue(tool, input, values);
  if (issue) throw new Error(issue);
  return runTool(tool, {...input, values, signal});
}
```

This example assumes a homogeneous line layer. For a mixed layer, set
`ToolInput.kind` to the geometry kind of the filtered rows. The
[registry](src/workspace/processing/registry.ts) validates active settings
again when running the operation. Handle execution errors such as unsnapped
points, disconnected route endpoints or device loss. The returned `MapDataset`
contains features, optional style and source information, and may include a
`summary` and `table`. To keep it, call the workspace controller’s
`addLayer(dataset)` after review. History replay checks the original selected
rows, primary and secondary inputs, and precision metadata before restoring
the run settings.
