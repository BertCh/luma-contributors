# Area PRO: Constructor props and output objects across families

## What was read

I reviewed the working tree on disk. I sampled **48 public GPU producers, four in each of the twelve requested groups**. The sample includes direct operators, a prepared resource, an accumulator, inherited raster producers, packed and chunked inputs, and the new splat family. I selected for this spread without reconstructing Git addition dates. The table identifies each public class and its constructor line. The lead’s `exports.json` supplies the defining file for each name, including classes whose filename differs from their export name.

I read the contributor contract’s shape, lifecycle, status, validation and operation sections, the November 20 decision register, and the relevant convention-register entries. I sampled the authoring walkthrough, both previous review indexes, the c02, c05, c06, c11 and c15 reports, the luma.gl 10 optimal-use review and the roadmap. For the sampled producers I inspected declarations, constructors, public members, selected lowering paths and defaults. For ten I followed one consequential default through the direct contributor, GPU operation and CPU implementation. I read consumer sites for depth products, parameter updates and prepared-join cleanup.

The census parsed source syntax. It did not load a TypeScript program. I did not read complete shader implementations, execute constructors, compile consumer fixtures, run gates, or access the network. Runtime and compiler outcomes inferred from declarations are **UNVERIFIED**. No files were changed.

## Census

The unit is a distinct `(defining file, exported name)` from the lead’s manifest. A producer here is a public `GPU*` class, excluding `*Operation`, with an own or locally inherited `getCommandNodes`. This includes recorder producers and excludes helpers such as `GPUParameterBuffer`. The distinction matters when comparing earlier totals.

| Observation | Package | Sample |
|---|---:|---:|
| Direct GPU producers | 532 | 48 |
| Have top-level `output`, including inherited and generic row contracts | 522 | 46 |
| Have a discoverable top-level `parameters` field | 269 | 26 |
| Have no additional public instance method or getter | 478 | 42 |
| Expose `estimatedCommandNodeCount` | 222 | 27 |
| Expose `destroy()` | 7 | 1 |
| Expose `getExecutionPlan`, including function-valued fields | 14 | 1 |
| Expose `limits` | 6 | 1 |
| Expose a public `props` property, including constructor parameter properties | 497 | 46 |
| Spell the exposed property’s type directly as `Readonly<…>` | 14 | 1 |
| Contain the assignment `this.props = props;` | 399 | 34 |
| Syntactically retain the original constructor argument as `this.props` | 151 | 14 |
| Directly throw `new Error` in a constructor body | 248 | 26 |
| Mention both per-frame and compile-time/topology in class or props JSDoc, under the search below | 305 | 34 |

**How the counts were produced.** I used short Node stdin scripts with `ts.createSourceFile`, resolving local imports, barrel exports, base classes, named type aliases, intersections, unions and ordinary `Pick`/`Omit` forms. The essential counting operations were:

```js
const entries = [...new Map(Object.values(exportsJson).flat()
  .map(e => [`${e.file}:${e.name}`, e])).values()];

const candidates = entries.filter(e =>
  e.kind === 'class' && /^GPU/.test(e.name) && !/Operation$/.test(e.name));

const producers = candidates.filter(e =>
  publicMembersIncludingBases(e).some(m => m.name?.getText() === 'getCommandNodes'));

const publicTypes = entries.filter(e =>
  e.kind === 'type' && /(?:Props|Outputs?)$/.test(e.name));

const packers = entries.filter(e =>
  e.kind === 'function' && /^getGPU.*ParameterValues$/.test(e.name));
```

For member counts I filtered out private and protected members, and excluded static members from the instance-method count. For props I inspected the public constructor signature and the named props declaration. Manual checks recovered `output` on the mapped voxel-merge props and on both row-layout arms of space-time kriging. The `parameters` result is a pattern count, so treat it as a lower bound. The JSDoc search was `/per[- ]frame/i` together with `/compile[- ]time|topology \(needs a new graph\)/i`. A class may explain its lifetime using other words.

For retention I visited constructor assignments in source order. I counted a final `this.props = <argument>` without an intervening reassignment of that argument, or a `props` parameter property without an explicit replacement. This measures a recognizable retention mechanism. It cannot establish that every other constructor captured every nested object. For example, the hot-spot constructor snapshots the argument immediately before assigning it. The November 17 count of 390 and today’s 399 assignment matches should **not** be interpreted as 390 and 399 lifetime violations. Hot-spot constructor (`modules/analysis/src/gpu-spatial-analysis/spatial-autocorrelation/gpu-hot-spot-analysis.ts:259`)

**View-format census.** I visited each `TypeReferenceNode` named exactly `GraphDataView` inside each public named declaration, counting `node.typeArguments?.length` and deduplicating re-exports. Inline nested types and generic constraints/defaults count where written. Referencing a named alias does not recount its body.

| Named declaration | Declarations | With format argument | Without format argument |
|---|---:|---:|---:|
| `*Props` | 759 | 2,091 | 30 |
| `*Output` or `*Outputs` | 443 | 1,815 | 12 |

The 42 bare references are **not 42 untyped numerical ports**. Forest inference, for example, uses bare `GraphDataView` to choose a packed or chunked representation, then applies `'float32'` to predictions and `'uint32'` to validity. A snapshot tap intentionally accepts many formats. A checker should inspect the eventual bound field before flagging a bare reference. The lead’s count of **247 distinct public `getGPU*ParameterValues` functions** is confirmed by the `packers` predicate above. Forest row and output types (`modules/analysis/src/dataframe-analysis/forest-inference/gpu-forest-inference.ts:69`) · Snapshot tap (`modules/analysis/src/computation-record/gpu-snapshot-tap.ts:29`)

### Stratified constructor sample

Each row means `new GPU<Name>(props)`. Unless noted, the declared type is `GPU<Name>Props`, possibly with generics. Inputs, options and context are named top-level fields. Outputs are caller-owned destinations under `output` unless the row says otherwise. All accept optional `id`. All have `getCommandNodes`. Only `SpatialJoinPrepared` has public cleanup in this sample.

`F`, `U` and `I` mean literal `float32`, `uint32` and `sint32` view formats. A suffix gives component count. `V` means the declaration admits packed or chunked rows, directly or through a constrained alias. Domain names such as *band*, *weights*, *geometry* and *frame* denote typed port objects. `?` means optional and `+` means select at least one. The frame column gives the parameter view, where present. In every row, bound input contents can be updated according to the producer’s contract. Absence of a parameter view means there is no general settings setter. `E` denotes the public node-count estimate. Defaults below are representative. The constructor line locates their resolution or delegation.

| Group / class, constructor line | Required inputs and significant options | Output and status | Frame settings · other surface · default |
|---|---|---|---|
| Statistics · HotSpotAnalysis 259 | Weights, values F/U, self-weight number/F?, mask U?, islands?, correction? | z F, optional bins I, probabilities, counts, scalar status map? | F · `getInferenceMetadata`, resolved inference options · islands excluded, correction `none` |
| QuantileLISA 129 | Values F, weights, quantile settings U, required alternative and permutation ceiling, extra variables? | Membership, boundaries, classes, exceedances, pseudo-p; required status with overflow | U plus quantile U · E · additional variables empty; tail explicitly required |
| GlobalSpatialStatistics 357 | Weights, values F/U, statistic list, second values?, mask?, symmetry strategy? | Packed summary F, counts U?, status map? | — · `getInferenceMetadata`, islands, alternative · tiled, two-sided |
| LocalGeary 219 | Weights, values F/U, mask?, islands? | Statistic F, global moments/counts?, status map? | F · resolved islands · exclude |
| Regression · OrdinaryLeastSquares 345 | `GPUOrdinaryLeastSquaresInputProps`; predictors/response F, mask?, stride?, tile size? | Coefficients, errors, t-statistics, summary F, status.code U; residuals/fits/predictions? | F? · E, row/tile dimensions, static `createDesign`, `addJoinedTableFit` · infer exact stride |
| ProbitRegression 367 | Predictors/response F, predictor count, tolerance?, iterations?, optional diagnostic and spatial-lag subobjects with their own outputs | Coefficients, errors, fitted values, marginal effects, summary F; solver status U | — · E · 64 iterations |
| SpatialLagImpacts 131 | Coefficients F, coefficient layout, row/predictor/power counts, nested traces F, upstream status U? | Impacts F, no output status | — · first predictor index and rho bound both 1 |
| SpatialPanelRegression 90 | Weights, periods, predictor count, predictors/response F, effects?, instrument order? | Table/summary F, residuals?, status.code U | — · instrument order 1; type admits `1 \| 2` |
| Points · DBSCAN 274 | Positions F2, grid size, times/context?, source IDs?, sum order? | Labels U, roots/core flags?, optional compact clusters with cardinality | F · instance `getParameterValues`, resolved contexts/radius · sorted centroid sums |
| SpatialKMeans 318 | Positions F2, cluster and iteration counts, seed/tolerance view, initialization?, restarts? | Labels U, centers F2, sizes/distances/inertia?, iteration status map? | U · E, selected output/options · k-means++, one restart, centered |
| HDBSCAN 223 | Positions F2, minimum cluster size, times/context?, minimum samples?, search? | Labels U, core distances F?, status.count? | F? · E, minimum samples/round count · minimum of cluster size and 32 |
| OPTICS 344 | Positions F2, minimum samples, maximum distance, extraction options; times require time context and distance | Ordering, predecessors, labels U, distances F, cluster outputs?, `ports?.status` | — · E, index/capacity/contexts · DBSCAN extraction requires a radius |
| Geometry · GeometryMeasures 313 | Geometry-type union, optional grouping, spatial context and edge model | `output?` per feature and `groupOutput?`; lengths/areas F, centroids F2, bounds F4, status? | — · counts, measures, radii, context · cooperative threshold 512 |
| PolygonTriangulation 347 | Polygon positions/offsets, context?, work/hash/large-polygon options? | Indices U, `valid` U, triangle count/offsets? | — · polygon/ring/index counts · hashing on, monotone route enabled |
| GeometryOrientation 144 | Polygon orientation or line/polygon reversal; mode determines parameter presence | Positions F2, reversed-ring flags U?; no status | F for orientation only · spatial context · mode required |
| SphericalConvexContains 135 | Unit vertices F3, offsets U, query F3 and selector U independently generic V | Contains U and required per-query status U, both generic V | — · E, context · closed boundary, tolerance `1e-6` |
| Joins · PointInPolygonJoin 447 | Points, polygons, candidate capacity, prepared index?, contexts?, sorting? | Assignments/counts?, compact matches?, truncation?, required overflow status | — · E, capacities, sort choices, boundary/context · half-open |
| SpatialPredicateJoin 648 | Left/right geometry, predicate, distance or pattern by mode, prepared index?, capacities? | Pairs, unmatched, relate words, weights and status by mode | Distance/pattern can be views · E, `getCapacityPlan`, selected outputs/engine · inner, auto |
| SpatialJoinPrepared 206 | Geometry, storage?, partitioning?, rebuild trigger?, leaf capacity? | **Prepared handle** with storage and geometry access, no `output` | Rebuild generation · storage getters, `isDeclaredIn`, `getGeometry`, retry/recovery, `invalidate`, `destroy` · edge slabs off |
| NearestFeatureJoin 467 | Queries, features, radius?, count?, ties?, IDs?, prepared index? | Nearest or neighbor rows/IDs/distances, compact matches?, required status | Resident radius supported · E, resolved mode/counts/capacities/context · one neighbor, lowest row |
| Cells · CellAggregation 184 | Family, resolution, exactly one of positions F2 V or cells U2 V, values?, mask?, scale? | Cell table, counts, optional aggregates, scalar cardinality/overflow | — · E, layout/scale/tile strategy · context depends on input representation |
| CellGridPath 171 | Family, origins/destinations U2 V, mask?, word order?, path bound for cell output | Distances U V or cells U2 V, counts U V conditionally; no separate status | — · E, path bound · little-endian |
| S2CellMeasures 75 | Cells U2 V, precision? | Measures F2 V and per-cell status U V | — · E · float32 arithmetic |
| HealpixPointToCell 123 | Order, positions F2 V, mask?, scheme?, context? | Cells U2 V, validity U V? | — · E, context · nested scheme, longitude/latitude |
| Trajectories · TrajectoryMetrics 243 | Positions, timestamps, track offsets, optional low time words and context | `+` track/step fields or compact stops with status; domains differ by field | F? required for stop products · context · ordinary relative F timestamps supported |
| TrajectoryPlayhead 194 | Trajectory columns, elevations?, context? | `+` per-track position/elevation/heading/speed/status or compact active tracks | F or U by time encoding · context · geographic radius defaults from context |
| TrajectoryKalman 148 | Positions F2, alternative time/offset field sets, covariance mode?, context? | Filtered state/covariance F4, status bits U per observation, smoothed outputs? | F · context · time conversion can derive from temporal context |
| TrajectoryStaypoints 233 | Trajectory columns, mask?, search cap?, missing-fix policy? | Compact IDs and required status including candidate loss; spans, centroids, durations? | F · context/search cap · 4,096 rows, missing fixes break dwell |
| Network · NetworkFlow 273 | Node count, edges U2, capacities U, costs?, topology?, solver and budgets? | Flow/cut/summary U, exact cost U2?, paths?, invalid/iteration status? | U · E, solver · auto solver |
| NetworkLouvain 182 | Node count, dense weights F or topology, directed?, seed?, budgets? | Communities/summary U, objective trace F, iteration/invalid/approximation status? | F · E · 8 levels, 16 iterations |
| NetworkCostTable 203 | Topology, cost limit F, lane/round settings? | CSR offsets/targets U and costs F, built limit F?, completion/capacity status? | Cost-limit view · E, lane/batch/node counts and capacity · 64 rounds |
| KShortestPaths 128 | Topology, sources/targets U, route count, capacity/length/round limits? | Vertices, edges, lengths, counts U, costs F; required iteration/candidate status | — · E, resolved dimensions/budgets · length 64, candidates 256, rounds 64 |
| Terrain · TerrainFlow 493 | Grid, elevation band, routing/fill/flat options?, runoff F? | `+` hydrology products, including cell codes U and accumulation F; diagnostic status fields | F · D8, accumulation in cells |
| TerrainDerivatives 198 | Grid, elevation band, units?, row direction?, border mode? | `+` slope/aspect/hillshade F, validity U or texture | F · required halo, row direction · degrees, one-sided border |
| TerrainRGBDecode 151 | Grid, encoding, input union, validity?, range?, alpha policy? | Values F and output validity U | — · transparent alpha is no-data by default |
| TerrainDEMCoregistration 116 | Grid, reference/moving F, stable mask U, difference variance F, correlation length? | Fit, differences, volume F and validity U | — · correlation length 0 |
| Raster · RasterNDWI 38 | Width/height, method-selected bands, epsilon?, clamp? | **`output` is F itself**, with sibling `outputValidity` U | — · inherited declaration method and readonly props · epsilon 0, no clamp |
| RasterStreamingAccumulator 294 | Cells, chunk slices, values F V, slots?, mask?, **state** | In/out counts and sums U V, moments?, extrema?, sticky per-slot status? | F · E, chunk plan/slot count · one slot |
| DistanceField 178 | Grid, point seeds with optional mask or mask-only, mode?, refinement `0 \| 1 \| 2`? | Distances F, allocations/nearest cells U?, within-distance U?, texture? | F · mode, refinement/count · exact; one refinement when applicable |
| RasterCOLDMonitor 215 | Cell/slice/band counts, values F V, date axis, fit/segment budgets? | Segments U, coefficients/statistics F, status embedded in three-word cell summary U | F · E, resolved budgets · 12 observations, 6 consecutive, 8 coefficients |
| Dataframe · ClassBreaks 278 | Values F/U/I V, max classes, mask?, methods?, natural-breaks options? | Breaks F, class count U, per-class counts U? | F · E, static `limits`/`getExecutionPlan`, methods/provenance · approximate GPU natural breaks |
| KeyLookup 226 | Left/right keys U or U2, masks?, retained table?, gather/aggregate descriptors? | Optional rows, match counts/flags, compact rows and completion status; descriptor-local writes | — · E, compaction/scale · compaction off |
| ColumnProfile 175 | Typed column descriptors, histogram bin count, mask?, sketch/top-category sizes? | Statistics F, counts/histograms/registers/category results U? | F? · row count and resolved sketch sizes · constructor uses named size defaults |
| ForestInference 153 | Exact-key generic props; model, nodes/trees U, leaves F, row count, feature values or raster stack | Predictions F V, validity U V, scores F V?, leaf indices U V? | F · E · flat features row-major |
| Point cloud / splat · PointCloudGround 160 | Positions F3 V, classes U V, grid, minimum surface F, coverage U, radii and three thresholds | Ground mask, output classes and per-point status bits, all U V | F? plus grid parameters? · E · absent live thresholds use literals |
| PointCloudICP 291 | Source/target F3, distance, origin?, transform?, model?, normals?, budgets? | Transform F, history F3, inlier mask U, one solver code U | F? · E, `getAbsoluteTransform`, iterations · point-to-point, 20 iterations |
| SplatDepth 261 | Frame; sampling-mode union requires scene for ray maximum; depth kind?, tile limit?, thresholds? | `+` named depth/validity raster pairs; required candidate-overflow status | F? · E, context, readable `port` · camera z, center sample, 4,096 tile splats |
| SplatRaycast 273 | Scene, ray grid, origins F3, mode-dependent directions/targets F3, intervals F2?, limits? | Selected distance/opacity/position/normal/row products; row status U? and scalar status? | F? · E, context · origin-direction rays, expected hit |

The dominant grammar is **one props object with role-named inputs, settings and context beside a named writable output object**. A generic `options` bag is unnecessary. The departures worth preserving are ownership-related: prepared storage and running state have different lifetimes from ordinary destinations. Other departures include the spectral scalar-plus-validity layout, grouped geometry results, nested Probit diagnostic stages, descriptor-local writes in key lookup, and upstream status at the top level of lag impacts. OPTICS puts diagnostics inside `output.ports.status`. COLD embeds diagnostics in a packed result. Treating all of these as interchangeable `status` or `output` objects would lose information.

Population estimates for these departures are lower bounds. The field traversal above found 13 producers whose `output` type text starts with `GraphDataView`, eight with an optional top-level `output`, five with a top-level `state`, and five with top-level `status`. Searching constructor bodies with `/at least one (?:of|output|destination)|output must (?:include|request) at least one/i` found 57 candidates, seven sampled. Helper-based checks escape that search.

## Assessment

Keep the class and caller-owned graph. A direct contributor gives the caller a place to validate shapes, inspect a plan, share prepared resources and declare work without taking over submission. Most users already get the same entry method across families. Replacing it with functions would migrate hundreds of callers while leaving the most difficult decisions untouched.

The important boundary is **what becomes fixed when construction succeeds**. A buffer’s identity can be fixed while its contents change on every submission. A selected result can be fixed while its readable extent changes. A numeric option can act as a literal, a fallback overridden by a resident buffer, or a budget baked into graph topology. TypeScript usually tells the caller the storage format. It less reliably tells them which source controls a setting, which combination of fields is executable, or which result they now possess.

The highest-value pre-alpha work is to make those distinctions visible at the point of construction and to preserve them through the first consumer. The splat depth-to-normals handoff provides a small, real place to start.

## Findings

### PRO-01 A selected depth product becomes optional again at the handoff

- **Dimension / weight / who pays:** Interface design · STRUCTURAL · caller and downstream package.
- **Evidence:** `GPUSplatDepthOutput` permits a status-only object. The constructor demands an actual depth raster. After successful construction it freezes the selected products, but the public mapped type makes *every* product optional. A real normals runner consequently passes `producer.port.expected!`. The TSDF helper similarly asserts `observation.port.firstSurface!`. Output declaration (`modules/analysis/src/splat-analysis/operations/gpu-splat-depth.ts:102`) · Readable port (`modules/analysis/src/splat-analysis/operations/gpu-splat-depth.ts:143`) · Construction check (`modules/analysis/src/splat-analysis/operations/gpu-splat-depth.ts:382`) · Normals consumer (`website/src/gpu/runs/entries/splat-analysis/splat-normals.ts:76`) · TSDF consumer (`website/src/gpu/runs/entries/splat-analysis/_lib/splat-tsdf-fusion-support.ts:41`)
- **Why it matters:** A caller who explicitly allocates `expected` has to override the compiler to connect it. Accidentally changing the requested product leaves that assertion intact. Meanwhile, a caller who forgets every raster discovers the omission only at construction.
- **Proposal:** Require one terminal raster independently of `status`. Infer required readable keys from statically supplied destinations. A dynamically selected output should retain its honest optional type. Keep the existing camera, validity and overflow metadata on each product. **M**, type-breaking for status-only objects and some widened builders. Migrate the depth fixtures, lab pipeline and website runners. Delete the demonstrated assertions and redundant known-present checks.
- **Known:** **KNOWN(TYP-08, DEF-09)**. Earlier examples involved CPU results, operation access and terrain selections. The new evidence is an actual producer-to-producer handoff in the splat family.

### PRO-02 A resident setting can still require an unused literal

- **Dimension / weight / who pays:** API design · STRUCTURAL · caller.
- **Evidence:** `GPUPointCloudGroundProps.parameters` explicitly overrides `initialThreshold`, `slope` and `maximumThreshold`. All three literal fields remain required and undergo construction validation. The generated read chooses resident parameters when present. Splat depth already accepts omitted literals in that situation and calls its literal packer only without a resident view. Ground props (`modules/analysis/src/pointcloud-analysis/operations/gpu-pointcloud-ground.ts:110`) · Ground validation (`modules/analysis/src/pointcloud-analysis/operations/gpu-pointcloud-ground.ts:236`) · Ground kernel selection (`modules/analysis/src/pointcloud-analysis/operations/gpu-pointcloud-ground.ts:419`) · Depth parameter selection (`modules/analysis/src/splat-analysis/operations/gpu-splat-depth.ts:351`)
- **Why it matters:** A graph that computes stage thresholds upstream must invent a second, valid threshold configuration just to instantiate the consumer. A settings inspector can display those scalars even though changing them has no effect on the selected path.
- **Proposal:** Start with two Ground input arms. Require literals when `parameters` is absent. Accept the resident view without literals when supplied. Keep the existing mixed spelling valid initially and state resident precedence. Move literal-only validation and calculation into the literal branch. **S**, additive for callers, with a change to rejection behavior for shadowed invalid literals. Update the Ground constructor fixtures and parameter docs. This deletes placeholder configuration from resident callers.
- **Known:** **KNOWN(DEF-14)**. The earlier case concerned a resident seed. Ground demonstrates the same issue for a whole threshold configuration with a separate grid-parameter input.

### PRO-03 Layout identity disappears between a packer and its parameter port

- **Dimension / weight / who pays:** Interface design · STRUCTURAL · caller and contributor author.
- **Evidence:** Depth packs three float32 words `[minimumAlpha, minimumOpacity, firstSurfaceOpacity]`. Sky-view factor packs `[startOffset, maximumDistance, minimumAlpha]`. Both accept a three-word float32 view. `GPUParameterBuffer.importToGraph` preserves `Format`; the schema’s existing `id` does not travel through that return type. The lab wires packers to several contributors through the same helper. Depth packer (`modules/analysis/src/splat-analysis/operations/gpu-splat-depth.ts:79`) · Sky-view packer (`modules/analysis/src/splat-analysis/operations/gpu-splat-sky-view-factor.ts:67`) · Buffer import (`modules/analysis/src/analysis-core/kernels/gpu-contributor-utils.ts:267`) · Schema identity (`modules/analysis/src/analysis-core/contracts/parameter-schema.ts:27`) · Lab wiring (`examples/splat/analysis-lab/src/lab-pipeline.ts:187`)
- **Why it matters:** Swapping two same-format, same-length settings views passes the available shape checks. Even three values inside `[0,1]` can plausibly represent either layout. Numerical range checks cannot identify which writer supplied them.
- **Proposal:** Pilot an **optional schema-aware binding** for these two layouts. Let the host-side helper associate a named layout with its packer, buffer and write method, then check a supplied layout at the consuming boundary. Keep the ordinary upstream view path for GPU-authored or externally supplied settings. Test an intentional swap before expanding the design. **M**, additive. Migrate the lab pilot and its fixtures. This can delete duplicated word-length bookkeeping there. It requires no change to luma.gl.
- **Known:** **NEW** for the producer parameter handoff. The earlier discussion of branding arbitrary allocated views is a reason to attach identity at the writer, where the layout is known.

### PRO-04 A validated instance can later declare work from different props

- **Dimension / weight / who pays:** Implementation · STRUCTURAL · caller and maintainer.
- **Evidence:** Terrain derivatives retains the caller’s object and computes `requiredHalo` from its border mode. Node declaration later reads `this.props.borderMode` again. Changing it between construction and declaration can make the exposed halo and selected kernel describe different configurations. By contrast, the spectral base snapshots its bands and clamp tuple and exposes readonly props. The retention census identifies 14 sampled candidates and 151 package-wide. Halo capture (`modules/analysis/src/gpu-terrain/terrain-analysis/gpu-terrain-derivatives.ts:198`) · Later border read (`modules/analysis/src/gpu-terrain/terrain-analysis/gpu-terrain-derivatives.ts:278`) · Spectral snapshot (`modules/analysis/src/raster-analysis/spectral-indices/raster-spectral-index.ts:33`)
- **Why it matters:** A map can size tile overlap from the instance while a UI reuses its settings object for the next layer. The first instance then declares a different border rule. The pipeline owner reasonably expects updates to bound elevation contents to remain live and border choices to remain fixed.
- **Proposal:** Apply the existing snapshot convention to TerrainDerivatives first, including grid metadata, band descriptor and selected outputs. Retain view identities. Add a host-only mutation probe covering both the reported halo and the declared border rule. Prioritize the remaining candidates that cache derived dimensions. **S** for this class, **L** across the population. Runtime-breaking for callers relying on post-construction mutation. Examples should construct a new producer when changing topology. Delete repeated resolution of the captured border choice.
- **Known:** **KNOWN(LIF-04, TYP-13)**. The new census separates copied from uncopied arguments. The accepted derivative output-type change landed, but it did not resolve this independent lifetime issue.

### PRO-05 Mode names and optional fields can describe a call no constructor accepts

- **Dimension / weight / who pays:** API design · SIGNIFICANT · caller.
- **Evidence:** Splat raycast declares `rayForm?`, `directions?`, `segments?` and `targets?` independently. Its constructor requires targets for endpoints, requires directions for the default form, and forbids mixed representations. OPTICS similarly defaults to DBSCAN extraction and then requires the optional extraction distance. Cell aggregation makes both input sources optional and rejects anything except exactly one. Geometry orientation demonstrates the desired construction grammar, including `parameters?: undefined` on reversal. Ray props (`modules/analysis/src/splat-analysis/operations/gpu-splat-raycast.ts:165`) · Ray checks (`modules/analysis/src/splat-analysis/operations/gpu-splat-raycast.ts:305`) · OPTICS (`modules/analysis/src/gpu-spatial-analysis/spatial-clustering/gpu-optics.ts:450`) · Cell inputs (`modules/analysis/src/gpu-spatial-analysis/cell-aggregation/gpu-cell-aggregation.ts:231`) · Orientation union (`modules/analysis/src/gpu-spatial-analysis/geometry-edit/gpu-geometry-orientation.ts:108`)
- **Why it matters:** An editor can finish all required fields for a ray batch while omitting the information that specifies any ray direction. Conversely, OLS callers annotating a builder with the conventional `GPUOrdinaryLeastSquaresProps` must supply `predictorCount`, even though its constructor accepts the separately exported `InputProps` and infers it. OLS declarations (`modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-ordinary-least-squares.ts:122`)
- **Proposal:** Encode ray forms first, keeping omission of `rayForm` on the direction arm. Keep runtime checks for JavaScript. For OLS, make `…Props` the construction type and name the captured shape `…ResolvedProps`, as Kalman already does. **S** each, type-breaking. Migrate widened ray builders, negative fixtures, OLS annotations and operation adapters requiring explicit graph dimensions. Delete the ray lowering’s `directions!` once narrowing survives capture.
- **Known:** **KNOWN(DEF-10, TYP-11)**. Distance-field seeds and terrain derivative output selection now implement the decision. The ray family supplies a new instance. Finite numeric choices were represented well in the sample: panel instrument order is `1 | 2`, and COLD coefficient count is `4 | 6 | 8`.

### PRO-06 Structured errors are widely reachable, but their fields can describe the test instead of the bad value

- **Dimension / weight / who pays:** Interface design · SIGNIFICANT · downstream package.
- **Evidence:** An AST visit to every `ThrowStatement` in all 2,184 source files counted 3,086 `new Error`, 30 `new AnalysisValidationError`, eight `new RangeError`, three `new PolygonContiguityCapacityError`, 34 rethrows and three `throw mismatch(…)`. This includes CPU functions, helpers and testing. Delegated structured errors therefore matter more than the direct class count. All 33 splat constructors call `validateRequirement`; none directly throws `new Error`. The six direct splat `new Error` sites are in the sun-direction helper. With no details argument, `validateRequirement` sets `received` to the failed boolean, derives `path` from the first word and uses a string identity for both contributor and instance. Error fields and identity (`modules/analysis/src/analysis-core/kernels/analysis-validation-error.ts:38`) · Default details (`modules/analysis/src/analysis-core/kernels/analysis-validation-error.ts:79`) · Ray-form check (`modules/analysis/src/splat-analysis/operations/gpu-splat-raycast.ts:305`) · Sun-direction refusals (`modules/analysis/src/splat-analysis/operations/splat-sun-directions.ts:71`)
- **Why it matters:** For an invalid ray form, an inspector knows it received a `REQUIREMENT` error and `false`. It still needs to parse the message to show the submitted option and allowed alternatives. A custom instance ID can also obscure which contributor produced it.
- **Proposal:** Use existing `validateOption` with explicit identity for enumerations. Supply explicit `path`, `received` and `expected` for cross-port checks. Start with Raycast’s alternative-input checks; preserve message text where consumers rely on it. **S**, additive diagnostic precision, potentially breaking for tests that assert the old generic code. Migrate those assertions to the specific code and value. Delete downstream message parsing for converted refusals.
- **Known:** **KNOWN(VAL-11, VAL-12)**. The error class and specific validators have shipped. The remaining issue is the quality of populated fields under everyday use.

### PRO-07 Defaults have three distinct sources of truth

- **Dimension / weight / who pays:** Implementation · SIGNIFICANT · maintainer and downstream package.
- **Evidence:** I traced the following settings by reading the `??` branches or resolver calls in each direct file, `gpu-…-operation.ts`, and `cpu-…-operation.ts`, including forwarding into `compute…OnCPU`. Lines below are direct / GPU operation / CPU implementation. These comparisons establish source-level resolution for the named setting only.

| Class and choice | Direct / GPU operation / CPU twin | Source lines |
|---|---|---|
| ProbitRegression iterations | 64 / forwarded / 64; CPU repeats literal, direct prop has no adjacent default | 431 / 189 / 63 |
| SpatialLagImpacts first predictor index | 1 / forwarded / 1; documented on the prop | 137 / 45 / 50 |
| HealpixPointToCell scheme | Same resolver, default `nested`, documented on prop | 142 / 43 / 45 |
| NetworkLouvain levels and iterations | 8 and 16 in all forms; output sizing repeats both, prop fields lack defaults | 226 / 56 / 80 |
| KShortestPaths maximum path length | 64 in all forms; documented, repeated in layout callers | 132 / 42 / 86 |
| TerrainFlow routing | D8 / forwarded / D8 | 586 / 224 / 248 |
| OPTICS extraction | DBSCAN / forwarded / DBSCAN; default requires extraction radius | 450 / 172 / 74 |
| PolygonTriangulation large-polygon method | Monotone / forwarded / monotone | 494 / 115 / 688 |
| NetworkCostTable rounds | 64 / forwarded / searches to completion; CPU difference documented | 59 / 122 / 88 |
| TrajectoryStaypoints search rows | 4,096 / forwarded / effectively unbounded; CPU difference documented | 331 / 172 / 113 |

- **Why it matters:** Changing Louvain’s default iterations changes the required trace length. Updating the solver while missing the graph declaration changes the host allocation contract. Conversely, forcing the CPU cost-table reference to stop at 64 would remove a deliberate capability.
- **Proposal:** Start with one pure Louvain budget resolver used for validation, allocation and execution in all forms. Generate or check the two prop descriptions from that resolver. Record intentional backend differences beside the named operation setting so a workflow can persist an explicit budget when interchangeable behavior matters. **S** for Louvain, **M** to extend. Nonbreaking with current values. Delete repeated fallbacks. Louvain props (`modules/analysis/src/gpu-network/network-optimization/gpu-network-louvain.ts:135`) · Operation allocation (`modules/analysis/src/gpu-network/network-optimization/gpu-network-louvain-operation.ts:56`) · CPU reference exception (`modules/analysis/src/gpu-network/network-cost-table/cpu-network-cost-table-operation.ts:62`)
- **Known:** **KNOWN(c05, c09)**. Eight of these ten selected defaults agree across forms. Two intentional differences survive and are explained in the CPU source. Agreement, documentation and single-point resolution are separate properties.

### Convention-register scorecard

These are counts against stated checks, not full certificates. Full c02 tail behavior and full c06 refusal behavior require execution.

| Convention | Result in the 48-class sample | Check |
|---|---|---|
| c01 naming | 5/5 selected rename cases follow the decision; 43 outside this check | Inspected class names and current prop declarations for DBSCAN, HDBSCAN, SpatialKMeans, NearestFeatureJoin and KeyLookup against NAM-13/14 and UDF-14. |
| c02 outputs | 46/46 ordinary `output` contracts inspected have format-constrained numerical destinations; two use state or prepared storage | Followed output aliases to `GraphDataView` leaves. Spherical containment establishes its formats on four generic constraints. Row extent, tail and writer execution remain **UNVERIFIED**. |
| c05 defaults | 8/10 corresponding defaults equal; both exceptions documented; 38 outside the three-form trace | The ten-row table gives the setting, branch and line for each comparison. This does not imply every minimal selection works. |
| c06 errors | 22/48 constructors have no direct bare `Error`; 26 contain one | AST `ThrowStatement` search restricted to each constructor body. Delegated validators can still give either complete or incomplete diagnostics. |
| c11 types | 46/48 constructor first-type tokens match `GPU<Name>Props`; 14/48 retain the original argument under the lifetime test | OLS accepts `InputProps`; ForestInference accepts a constrained type parameter with an exact-key check. Neither spelling alone proves incompatibility. PRO-01 and PRO-05 show concrete selection failures. |

## Props and outputs grammar

1. **Construction.** `new GPU<Name>(props: GPU<Name>Props)` accepts the public construction type, including a variable annotated with that type. Give a normalized inspection shape a different name. Required inputs express a minimal executable mode. Use discriminated unions for alternative representations, exact finite unions for finite selectors, and runtime validation for numerical bounds and JavaScript.
2. **Roles.** Name input columns and domain objects directly. Keep spatial and temporal context visible. Use `output` for writable result destinations, `state` for read/write state across submissions, and a named prepared handle for retained resources. Put another stage’s writable ports inside an explicitly named stage. A reader must be able to identify every destination from the declaration.
3. **Time and ownership.** Snapshot the chosen mode, counts, capacities, metadata, array-valued options and nested port maps at construction. Retain GPU resource identities. State which *contents* may change between submissions. Plain numeric settings must identify their role as construction choices, uploaded literal defaults, or alternatives to resident parameters.
4. **Views and results.** Declare format, packed/chunked representation, row domain, logical extent, tail policy and missing-value interpretation wherever relevant. A nonempty selection requires a terminal product. A required input conditional on that product belongs in the same type branch. Preserve statically known selected keys on borrowed result descriptors. Keep dynamic selections optional.
5. **Status.** Identify scope and encoding: scalar cause, per-row code, bit set, compact cardinality or packed summary. The lead’s universal scalar hypothesis is refuted. Core scalar status is a `GraphDataView<'uint32'>`, Ground writes status per point, ICP writes one solver code, and COLD packs status beside counts. Distinct scalar views also need not imply distinct allocations or readbacks where aliasing is supported. Scalar type (`modules/analysis/src/analysis-core/kernels/gpu-contributor-types.ts:16`) · Ground status (`modules/analysis/src/pointcloud-analysis/operations/gpu-pointcloud-ground.ts:99`) · Shared-allocation example (`modules/analysis/src/gpu-spatial-analysis/cell-set-outline/gpu-cell-set-outline.ts:639`)
6. **Methods and errors.** `getCommandNodes(graph)` is the common declaration method. Pure layout and decode functions can be called before construction and after disposal. Add instance methods for work requiring captured metadata or owned state. Resource owners expose cleanup and teardown order. Host refusals identify the contributor, instance, field, received value and requirement.

**Mechanically enforceable rules.** Extend the existing checker to compare barrel-exported construction types with public overloads; distinguish bare format constraints from bare bound fields; report uncaptured constructor arguments later read during declaration; compare nonempty/mode checks with optional type branches; compare parameter layout identity at typed host handoffs; and require specific error details for named option refusals. Pair these syntax checks with small consumer fixtures for widened variables, wrong modes, requested and unrequested keys, post-construction mutation, same-length wrong layouts and shared default resolution. A syntax checker alone cannot prove that a kernel writes the advertised extent.

## Keep

- **Keep classes and the published graph interface.** There is no package-wide `setParameters` or instance `getOutputLayout` in the producer-member census. The parameter buffer already exposes `write`; K-shortest paths shares one free layout helper across direct, GPU and CPU forms. Prepared joins genuinely need a handle for invalidation, recovery and destruction. The spectral base also caches declarations by graph. A function returning nodes would discard useful lifetime boundaries for little caller benefit. Layout helper (`modules/analysis/src/gpu-network/k-shortest-paths/k-shortest-paths-output.ts:27`) · Prepared handle contract (`modules/analysis/src/gpu-spatial-analysis/spatial-join/gpu-spatial-join-prepared.ts:145`) · Parameter writes (`modules/analysis/src/analysis-core/kernels/gpu-contributor-utils.ts:275`)
- **Keep semantic result ports.** A depth raster carrying camera kind, sampling method, validity and producer status is a better downstream input than a naked float view. Preserve those fields while improving selected-key inference. Depth raster port (`modules/analysis/src/splat-analysis/operations/gpu-splat-depth.ts:122`)
- **Keep discriminated unions already adopted.** Geometry orientation, distance-field seed alternatives, forest input representations and derivative output selection give future contributors working examples. No compatibility alias or new universal options bag is needed.

## Top five, in order

1. Preserve selected product presence through the splat depth handoff.
2. Close the validated-props lifetime gap, starting with derived halo and border choices.
3. Give resident settings a complete constructor arm without placeholder literals.
4. Encode the raycast direction/endpoint alternatives in public props.
5. Pilot layout-aware parameter wiring with the depth and sky-view packers.

## Questions for the maintainer

- Should `GPU<Name>Props` consistently name the construction input when the class also exposes normalized props? OLS is a small pre-alpha migration that would settle the convention.
- Should interchangeable CPU/GPU workflows persist the resolved search budget, or should choosing the CPU reference intentionally select its completion policy? Cost tables and staypoints already document both behaviors; workflow authors need to know which one to preserve.

## Appendix: defects noticed in passing

No numerical wrong result was established. The terrain halo split in PRO-04 is a source-level disagreement between cached metadata and later graph declaration. Its device-level consequence was not tested.