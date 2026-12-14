# Upstream proposals

Nothing here has been filed upstream. Ready-to-file bodies for the first four filings are in the
[draft index](./upstream-drafts/README.md), ranked 02, 03, 01, 04:
[histogram edges and domains](./upstream-drafts/02-histogram-edges-and-domains.md),
[caller CSR with masks](./upstream-drafts/03-caller-csr-and-masks.md),
[packed CPU/GPU transfers](./upstream-drafts/01-packed-cpu-gpu-transfer.md), then
[typed buffer imports and CPU vector construction](./upstream-drafts/04-typed-buffer-and-cpu-vector.md).

The integration target is luma.gl `10.0.4`, with math.gl `5.0.6` and deck.gl `10.0.0-alpha.4` in the
Deck examples. The [10.0.0 audit](./upstream-workarounds.md#1000-public-api-audit) records the
public replacements and remaining gaps per capability. Public means exported from an installed
package entry point, not merely declared under `dist`. Device measurements apply to the stated
version and adapter (headless Chromium WebGPU on Apple Metal). Evidence labels: `spec` is committed
GPU or Node evidence; `replication` is CPU arithmetic from published source; `reading` is source or
declarations only; `measured, not committed` is a reported GPU run without a committed spec.
Local source paths are under `modules/analysis/src`. [upstream-workarounds.md](./upstream-workarounds.md)
owns the retirement register.

## Resolved by 10.0.0

These requests are satisfied and are not to be filed. The register rows reflect the adaptation.

- **Grid cell-coordinate formula** (proposal 1): `GPU_GRID_COORDINATE_WGSL` from `@luma.gl/graph/gpu-core`; two follow-up investigations remain under proposal 1.
- **Segmented reduction, segmented scan, scatter and Jacobi PCG exports**: `GPUSegmentedReduction`, `GPUSegmentedScan`, `GPUScatter`, `GPUJacobiPCG` (`@luma.gl/graph/gpu-core`). Adopt eligible ungated sums after gather, empty-segment, prefix and accumulation-order parity; `GPUJacobiPCG` declares 34,833 nodes for a two-row system at 1,024 iterations, above the local 32,768-node budget, so the local solver stays.
- **Named-port producer operations**: `GPUCommandOperation` (`@luma.gl/graph/gpu-core`) replaces the generic contributor lowering; typed packed authoring and the contributor facade's domain checks remain local.
- **Fixed buffer capture**: `GPUBufferCapture` records a copy at an explicit graph position to a fixed output; per-encode arena reservations and submission/discard handling keep `GPUSnapshotTap` local.
- **Opt-in kernel metadata**: `compile({kernelMetadata: 'layout' | 'source'})` fills `preflight.nodes[].kernel` for nodes that declare it (scan nodes, including nested in radix sort); typed resource links, constants and formula/provenance remain separate requests.
- **Private bitmap font atlas ownership**: `buildBrowserFontAtlas` from `@luma.gl/engine/text-fonts` (15.4).
- **Dispatch geometry setter** was exported in 10.0.0. See proposal 24 for the change in 10.0.4.
- **Fixed-K iteration batches**: `GPUIterationBatch` (section 3).
- **Caller-CSR degree, weak components and modularity** accept packed views (partly; proposal 2).

Other public APIs (`GPUHistogram` with GPU/auto domains and masks, `GPUGridIndex` caller-owned
views, `GPUExpressionOperation` with integer rounding, `GPUCommandGraphInspector`) are building
blocks only. The portable-AST expression helpers in `@luma.gl/graph/gpu-dataframe` do not expose the
private query shader-plan or predicate-pass helpers.

## 1. Summary for the maintainer

1. **Kernel-node authoring.** In 10.0.4, `@luma.gl/graph/api` supplies `getGPUVectorWGSLLayout` and declarative dispatches with owned constant buffers. The remaining requests cover aligned binding ranges (27), typed WGSL accessors and bounded dispatch planning from logical row counts (36).
2. **Caller CSR with masks and one self-loop rule** (proposal 2, draft 03).
3. **64-bit and multi-key keys** throughout: `GPUSort` takes one key of up to 32 bits (proposals 9, 11).
4. **Exact and deterministic sums**: grid weighted sums and weighted modularity still use float compare-exchange (proposals 13, 14).
5. **GPU-gated fixed-K batches** for contributor adoption (section 3).

Also open: one count convention (12), shader-compiler authoring facts (13), and the ergonomics
list in 14 (attachment convention, GPU-resident parameters, shader-module wiring, typed errors,
adapter-max limits, nullable fields, query lifecycle, Arrow normalization, external crossfilter
masks, a recording null device, packaging).

Contributable from this repository with GPU specs: the kernel-node factory and named-limit
validators; fixed-point accumulator and sorted-segment sums; Philox 4x32-10 with a CPU mirror (the
published `random` is `fract(sin(dot))`); exact orientation predicate in WGSL (resolves `uncertain`
in `GPUPairwisePointInPolygon`); stable multi-key sort and load-balanced CSR traversal; dense
Cholesky/LU and Jacobi eigen WGSL; k-means++ seeding and tolerance; the histogram edge spec and a
33.5M-row correctness spec for scan, sort, compaction and reduction.

## Suggested filing order

1. Draft **02** (proposal 6): histogram arithmetic. Record every bin, version and adapter; a second adapter is outstanding.
2. Draft **03** (proposal 2): caller-CSR/mask semantics, live-mask resubmission, sentinel/completeness rules.
3. Draft **01**: packed transfer performance request (unmeasured).
4. Draft **04**: typed import and CPU construction ergonomics.
5. Count and compiler reports (12, 13; send 13.3 to the browser first), then feature requests 3–5, 7–11 and 14.
6. Proposal 15: helper exports, typed OOM, resource planning and mipmapped atlas controls; send 15.6 and 15.8 to deck.gl with patch-preimage/render evidence.

## 2. Details and reproductions

### 1. One grid cell-coordinate formula, public as WGSL

**Resolved by 10.0.0.** `GPUGridBinning` and `GPUGridAggregation` used `min(u32((value - minimum) / (maximum - minimum) * f32(size)), size - 1u)`, while `GPUGridIndex` and the query rescaled zero-straddling bounds first. For `[-180, 180]`, 360 columns, x = -177, float32 gives column 3 versus column 2; the formulas differ at 45 of 360 integer degrees. All five local readers now interpolate `GPU_GRID_COORDINATE_WGSL`: `gpu-spatial-analysis/trajectory-encounters/encounter-kernels.ts`, `gpu-spatial-analysis/region-statistics/region-statistics-grid.ts`, `gpu-spatial-analysis/spatial-interpolation/gpu-inverse-distance-weighting.ts`, `gpu-spatial-analysis/point-density/point-density-kernels.ts` and `gpu-network/flow-aggregation/flow-aggregation-kernels.ts`. Each has a generated-source pin (`*-grid-coordinate-pin.node.spec.ts`) requiring the public text verbatim and exactly one `getCoordinate`. Same-point agreement between the published builders and the readers is covered by `modules/analysis/test/utils/grid-coordinate-builder-agreement.spec.ts` (six cases, one shared resident `float32x4` bounds view for the overflowing domain, cell 180, weights 7/13); device qualification of that comparison is pending.

#### Separate open correction: large literal bounds formatting (LUMA-112)

Both published builders' `getFloatLiteral` append `.0` to integer-valued numbers even when JavaScript stringifies them in exponent notation, emitting invalid WGSL such as `-3e+38.0`. Correct the formatter to produce valid exponent-aware float literals. Acceptance compiles **both** `GPUGridBinning` and `GPUGridAggregation` with raw literal bounds at `±2e38` and `±3e38`, without a resident bounds view or preformatted strings, rejects malformed tokens, then runs count/sum readbacks against independent literal cells and weights. Keep the resident overflow comparison as a separate arithmetic control. The local [public density literal formatting workaround](./upstream-workarounds.md#qualification-notes) passes a supported bounds view to both builders until a fix is qualified.

#### Separate open investigation: reconstructed bounds-query edge (LUMA-103)

`gpu-grid-index-query.js` reconstructs cell bounds with `minimum * (1 - coordinate / size) + maximum * (coordinate / size)`. A CPU float32 model places `(-76, 0.5)` in column 104 of a 360×1 grid over `[-180, 0, 180, 1]` but reconstructs that column's minimum as `-75.99998474121094`, above the point, so a closed point-sized bounds query could miss the point's cell. The local `region-statistics-grid.ts` reader already expands its search by one cell. The 10.0.0 device behavior is **unverified** (a prediction from CPU float32 evidence).

Public-only reproduction: build a one-point `GPUGridIndex` (`gridSize: [360, 1]`, `bounds: [-180, 0, 180, 1]`, caller-owned `cellOffsets`/`objectIds`/`count`/`overflow` views) and a `GPUGridIndexQuery` of `kind: 'bounds'` with a point-sized query; start every output word at `0xffffffff`. Three fixtures, each expecting index count/overflow `1/0`: the edge `(-76, 0.5)` queried at itself (expect count 1, ids `[0]`, overflow 0), an interior control `(-75.5, 0.5)` (same expectations), and the point at `-76` queried at `100.5` (expect count 0, overflow 0, ids `[0xffffffff]` untouched, which separates conservative selection from returning the sole point for every query). Retain all three complete records with package version, adapter/backend and browser. A confirmed miss warrants conservative candidate selection consistent with the builder before exact filtering, without an unqualified epsilon.

### 2. Graph algorithms on caller CSR with masks; one self-loop rule

**Partly delivered in 10.0.0.** `addGPUGraphAlgorithmsDegree`, `addGPUGraphAlgorithmsConnectedComponents` and `addGPUGraphAlgorithmsModularity` (`@luma.gl/graph/gpu-graph-algorithms`) accept caller-owned packed CSR views. Physical topology classes still rebuild adjacency, and BFS and SSSP still require physical topology and outputs ([draft 03](./upstream-drafts/03-caller-csr-and-masks.md)).

Change: share a topology view across helpers and traversal classes, with forward/reverse CSR, slot and node masks, and an independent completeness word. The degree helper counts a selected sentinel slot when given only an adjacency mask (its vertex-mask route validates neighbors) and counts one contribution per loop, while network statistics requires two for undirected self-loops. Modularity needs one representative per undirected edge; symmetric CSR duplicates ordinary edges relative to loops. Preserve exact unweighted and deterministic weighted accumulation. Downstream deletion depends on draft 03's live-mask, sentinel and completeness cases and on proposal 23. Method-specific network summaries, REDCAP behavior and road noding stay in analysis.

### 3. `GPUHaversineDistance`: units and seam-safe subtraction

Problem: default radius 6371 means kilometres on a rounded radius; the declaration states the unit, but the output prop does not. New York to Paris: 5833.150 by default versus 5,833,158.6 on the IUGG mean radius in metres. Raw `rightDegrees - leftDegrees` for (179.94722, 0) to (-179.99805, 0), 6.1 km apart, loses 1.53e-5 degrees or 1.7 m at the equator.

Change: retain 6371, document kilometres at the output and export `GPU_HAVERSINE_DEFAULT_RADIUS_KILOMETERS = 6371`; compute small seam-side distances before adding, guarded against reassociation. This would retire the sphere path of `GPUGeodesicPairs` (model: `geodesicLongitudeDelta` in `gpu-spatial-analysis/geometry-measures/geodesic-wgsl.ts`). Radius units, longitude wrapping and accurate float32 seam subtraction are three separate contracts; wrapping an already rounded float32 subtraction cannot recover lost bits. For the uploaded float32 endpoints, binary64 subtraction and wrapping gives `0.0547332763671875°`, wrapping the rounded float32 subtraction gives `0.05474853515625°`. Delegation requires same-radius device parity on that pair, its reverse and nearby seam controls against a binary64 reference. The fork's `units`/IUGG default still subtracts raw float32 longitudes, so it is not a seam-safe replacement; raw Float64 subtraction in the published class is a different input route. Evidence: float64 replication within 3e-16 on six pairs; local seam specs `gpu-geodesic.spec.ts` (1.70 m) and `parity-wp2-geodesic-seam.parity.spec.ts`; the published seam case has not run.

### 4. `GPUFiniteDifference2D`: row spacing and no-data

Problem: constant `spacing` pair and no validity ports. One arc-second cells are 30.9 m wide at the equator and 15.4 m at latitude 60. NaN/sentinel samples yield unflagged invalid derivatives; near 8,000 m float32 steps are about 5e-4 m and `f(x+h) - 2 f(x) + f(x-h)` cancels. Change: numeric pair, per-row `GraphDataView<'float32'>` east-west spacing or `GPURasterMetadata`; optional `validity`/`outputValidity` with `'propagate'`; centre-relative stencils `(f(x+h) - f(x)) - (f(x) - f(x-h))`. Retires at most the finite-difference stencils of `GPUTerrainCurvature`. Border parity is not established: on a unit grid with rows `[0,1,8,27]`, local quadratic extrapolation gives second derivative 6 at the left edge, the published four-sample formula gives 0. Selectable estimators (default `'evans-young'`), Hessian and curvature formulas stay local. Evidence: reading.

### 5. `GPURasterMorphology`: radius and valid count

Problem: radius is an integer 0–8 and invalid centres stay invalid under `'ignore'`, so composition fails across holes. In a 17-cell row with cell 0 = 1, cells 1–15 invalid, cell 16 = 9, radius-16 erosion gives 1 at cell 16 but two radius-8 passes give 9. Valid-sample counts are absent. Change: larger radii (van Herk/Gil-Werman for squares) or composition that propagates across invalid centres; optional `output.validCount`. Retires square windows in `GPUPointCloudGround` (radius up to 32) and enables quantiles 0/1 in `GPURasterRankFilter`. Evidence: reading; `pointcloud-diamond-morphology.spec.ts` pins working `GPUPointCloudSMRF` composition at radius at most 8 per pass.

### 6. `GPUHistogram`: domain views and bin edges

Problem: literal, `'auto'` and two-row GPU domains use `u32((value - minimum) / (maximum - minimum) * f32(BIN_COUNT))`. Historical alpha.12 observations (Apple M3 Pro, headless Chromium): 16 bins over `[-1e38, 1e38]` with values 0, 1, -5e37, 5e37 gave bins 8, 8, 4, 12 with literals and all bin 0 with a view; exact float32 edges land one bin low (3 bins over `[0, 123]`, values 0, 41, 82, 123 give 2, 1, 1 instead of 1, 1, 2; 49 bins of width 1 from 0 misplace edges 7, 14, 27, 28, 35, 41, 47 only through a GPU view). Correctly rounded CPU division misses edge 27 of 49 and several of 1000 width-1 bins, so all three evaluations have boundary errors. 10.0.0 retains the quotient and has no new readback; reciprocal multiplication plus subnormal flushing is an inference.

Change: decide bins by boundary comparison, e.g. `k * range <= (value - minimum) * BIN_COUNT < (k + 1) * range` when products are finite and exact, scaling before dangerous subtraction and with an explicit representable-edge rule; add wide-domain, every-edge and adjacent-edge tests for both forms ([draft 02](./upstream-drafts/02-histogram-edges-and-domains.md) supplies a public runner); preserve offsets, masks and explicit edges. NaN-as-finite-extent is separate. After parity this retires `BIN_WGSL` in `dataframe-analysis/column-profile/column-profile-kernels.ts`. Evidence: `modules/analysis/test/gpu-core/gpu-histogram-domain-view.spec.ts` (12 tests, pins observed counts including failures of the desired convention; flip assertions when fixed). Second-adapter confirmation is needed.

### 7. `GPUKMeans`: seeding and tolerance

Problem: only `'evenly-spaced'` valid-row seeds, stop on unchanged labels, empty cluster keeps its centroid. For 80 blob-A rows then 10 B then 10 C and `clusterCount: 3`, seeds 0, 33, 66 are all A. Change: `seed: 'evenly-spaced' | 'k-means++'`, `seedValue`, `tolerance` on largest centroid shift with status; optional restarts, inertia, per-row squared distance and empty-cluster relocation. Retires matching portions of `GPUSpatialKMeans`. Evidence: reading.

### 8. `GPURasterContours`: levels and world coordinates

Problem: one `level` per instance and local pixel-centre output; ten levels on 4,096 × 4,096 cells means ten scans, ten guessed segment capacities and a world-transform pass each. The class scales all four corners and the level by the largest magnitude before the saddle determinant, so rounding can lose an integer-raster tie. Change: `levels: number[] | GraphDataView<'float32'>`, shared segment output with level indices/offsets and `requiredSegmentCount`; `coordinates: 'pixel' | 'world'`; unscaled differences unless products risk overflow (local threshold 1e18); later global edge IDs and two-level bands. Retires `GPUIsolines` segment output; `GPUIsobands` needs bands. Evidence: declaration reading; `gpu-isolines.spec.ts` and `isolines-saddle-rule.spec.ts` (corners 7, 4, 7, 1 at level 5) cover the local rule. `GPUTerrainContours` already delegates one level.

### 9. `GPUHashJoin` and `GPUGroupAggregation`: wide and sparse keys

Problem: packed uint32 join keys and dense uint32 aggregation keys below `output.length`; H3 `0x8928308280fffff`, Quadbin and Arrow Int64 do not fit, and keys 7 and 4,000,000,000 need four billion output rows. Low-level hash join has no row mask. Change: `uint32x2` keys (low word first), compact sparse `(key, statistic)` output with count/overflow, left mask and 1:n aggregates. Retires `GPUKeyLookup`, count/sum/mean/min/max of `GPUGroupStatistics` and the table build of `GPUCellAggregation`. Evidence: declaration reading.

### 10. Exact point-in-ring fallback

Problem: `GPUPairwisePointInPolygon` returns `uncertain` (3) for arithmetic-envelope overflow or degeneracy; a square `(10, 0)-(14, 4)` with an area-free second ring `[(11, 1), (12, 2)]` is uncertain, exact-orientation even/odd skips it. Change: integer exact orientation when the fast filter fails (`EXACT_ORIENTATION_WGSL` in `analysis-core/kernels/exact-orientation-wgsl.ts`: six products exact in 48 bits, aligned exponents, two wide unsigned accumulators); keep uncertain only for malformed offsets; add `boundaryRule: 'closed' | 'open' | 'half-open'`. Retires inline classification in `GPUPointInPolygonJoin` and the fallback in `GPUSpatialPredicateJoin`; indexed candidate pairs are a separate request. Evidence: `gpu-point-in-polygon-classifier-agreement.spec.ts` (four scenes; the degenerate ring is the disagreement).

### 11. Standalone uint64 and H3 tables as data

Problem: WGSL has no int64; `dggs_u64_*` and `fp64_u64_*` use `vec2u(high, low)` but omit multiply/divide and require whole shader modules. H3 centres/azimuths exist only inside `dggs_h3_get_face_center_geo` and `dggs_h3_get_face_axis_azimuths`; downstream parsing validates exactly 20 finite rows and fails at import if shader text changes, which is not a public data contract. Change: standalone `uint64` add/subtract/negate/compare, shifts, `multiply32`, `divide32`, float32 conversion and storage-order converters; export the two H3 tables from `@luma.gl/shaders` as frozen 20-row arrays ([draft 05](./upstream-drafts/05-h3-face-tables.md), DGGS-115). Retires `UINT64_WGSL`, `getFixedPointWGSL`, `CELL_KEY_WGSL`, `TERRAIN_SUMMED_AREA_WGSL_HELPERS` and the local 64-bit helpers of `gpu-ripley.ts`. Evidence: `wgsl-words-search.spec.ts` (BigInt), `h3-index-extended.node.spec.ts` (20 parser rows).

### 12. One meaning of count

| API | Current count | Unclamped value |
| --- | --- | --- |
| `GPUHashJoin` | Required matches before truncation | `count`; `overflow` flags excess |
| `GPUBVHQuery` | Full match count | `count` |
| `GPUPointSpatialQuery` | Clamped to `output.ids.length`, safe for indirect draw | `totalCount` |
| `GPURasterContours` | `segmentCount = min(required, capacity)` | `requiredSegmentCount` |

1,000 matches into capacity 600 means `i < count` reads 400 rows past join output but safely consumes point-query output. Change: clamped `count`, unclamped `requiredCount`, `overflow = requiredCount > capacity`; add `requiredCount` to hash join, BVH query and grid-index query before any count change. Retires nothing: `GPUCompactOutput` already follows this rule through `status.requiredCount`. Evidence: declarations, reading.

### 13. Four shader-compiler facts

Facts 13.1, 13.2 and 13.4 are Metal fast math (the generated Metal gives the IEEE result with fast math off; Chromium 151 exposes no switch). Fact 13.3 is an Apple GPU back-end miscompile of correct Metal, independent of fast math; browser/Apple reports are drafted and unfiled ([the findings](./findings.md)). WGSL permits reassociation and inexact division; the table failure is not permitted. All measurements cover one machine, OS and browser version.

**13.1 Compensation disappears.** Kahan, Neumaier and float two-sum are optimized to zero. A million terms (mean 1234.567, one quarter negative): true sum 1,234,041,587.7; GPU plain and compensated total 1,234,025,472 (16,115 off); IEEE serial CPU 1,234,033,152. Integer-significand rounding errors give a total 0.44 off; fixed point gives nearest float32. Cure: fixed point with known range, per-addition error from integer significands, or guarded fp64arithmetic two-sum; publish the device-appropriate fp64 defines/runtime-zero guard (`LUMA_FP64_CODE_ELIMINATION_WORKAROUND`); a float `x + ONE * 0.0` barrier folds away. No installed published kernel contains Kahan/Neumaier/two-sum, so future compensated sums need this protection. Retires `getAdditionRoundingError` and fixed-point paths when published reductions meet the accuracy. Evidence: `addition-rounding-error-wgsl.spec.ts` (totals, 4,022 signed pairs bit for bit), `gpu-linear-referencing.spec.ts` (86,400 equal segments, prefix near 1.2 million off by 16.43), geometry-measure and shape-descriptor summation specs.

**13.2 Differences regroup.** `(y - mean) - intercept - slope * (x - xmean)` becomes `y - (mean + intercept + ...)`. For response near 10,000 and residuals about 0.002, residuals become multiples of the float32 step (Chow F 12% off, spatial-error `s2` 5% off); values 1e7..1e7+3 give first z-score -1.549 rather than -1.162. Cure: XOR the first difference's bits with runtime-zero buffer data (a literal folds away); publish a rounded-difference helper (retires `getRoundedDifference` and the same guard in `group-statistics-moments.ts`). Evidence: `math-review-restricted-regimes.spec.ts`, `math-review-error-ml-high-fit.spec.ts`, `gpu-group-statistics.spec.ts` (1e7). Lag-ML, GM and 2SLS residual chains are untested; no published kernels were tested for this shape.

**13.3 Integer tables lose stores.** Function-local or `var<private>` `array<u32, N>`/`array<i32, N>` filled only by constant-trip loops then read at unresolved indices returns zeros. Reduced WebGPU: lost at 33 to about 250 entries with 3–96 loop iterations, right through 32; Louvain: lost from 12 through every size tried to 48. No size is generally safe. Tint's Metal and the Metal front-end intermediate are correct; the Apple back end loses stores when unrolling, and `#pragma clang loop unroll(disable)` cures it (fast math on/off does not). Cures: literal initializer/module `const` for known tables; runtime-bound fill such as `N * min(arrayLength(&binding), 1u)`; remove identity tables; `var<private>` alone is not a cure. Float/vector tables, later data-dependent stores and conditional stores passed, for unknown reasons. This belongs with the browser/Apple report; luma.gl needs only the authoring rule. Evidence: `shader-compiler-table-fill.spec.ts`, `shader-compiler-table-shapes.spec.ts`, `table-audit/*.spec.ts`, `function-scope-table-readback.spec.ts`, `gpu-network-louvain-visit-order.spec.ts` (13 sizes, five seeds).

**13.4 Division is inexact.** A region mean computes `6.0 / 3.0 = 1.9999999`; WGSL permits 2.5 ULP. CPU twins cannot demand exact quotients or serial loop sums. Use products and comparisons at bin/cell boundaries (`k * range <= (value - minimum) * count < (k + 1) * range`). Evidence is an observation (`gpu-region-partition-evaluation-nonfinite.spec.ts`, relative 1e-6).

Request for all four: one WGSL authoring page with cures and CPU-twin limits, public runtime-zero helpers, and GPU tests large enough to expose summation, centring and local-table failures.

### 14. Smaller gaps

Source/declaration readings unless labelled. Primitives, missing contracts and performance requests have different acceptance work; none promises wholesale downstream deletion.

**Missing contracts** (local code delegates only after the stated contract and same-input parity)

| Published API | Request | Local code it would retire or simplify |
| --- | --- | --- |
| `GPUGridIndex` | Cell-size mode `origin + k * cellSize`, half-open domain, ascending IDs within cells, Z-ignoring raster mode, named limits | `createPointCloudGridIndex` (`pointcloud-analysis/operations/pointcloud-grid-index.ts`) |
| `GPUGridBinning` | Per-frame active grid size | `GPUFlowAggregation` grid zones |
| `GPUGridBinning`, `GPUGridAggregation` | Per-row cell key or deterministic fixed-point sum instead of float compare-exchange | `GPUPointDensity` (`createPointDensityGridKeysNode`) |
| `GPURasterRegionMeasurements` | Exact deterministic sums and per-row cell area | `GPUTerrainCatchmentSummary` |
| `GPURasterDilation`, `GPURasterErosion` | Mask and GPU-gated fixpoint reconstruction | `GPURasterReconstruction` |
| `GPURasterContrast`, `GPURasterGlobalPercentile` | Statistics window/region mask, per-frame mode, `[0, 1]` output, caller histogram | `GPURasterStretch` |
| `GPUFiniteDifference2D` | Per-row spacing and no-data (proposal 4) | `GPUTerrainFlowField` gradient |
| `GPUGallopingSearch` | Implicit query ramp `0..segmentCount` without caller-owned segment and validation views; 64-bit keys are separate | `createSortedSegmentOffsetsNode` |
| `GPUDGGSCellProjection` | Invalid-cell value option; boundary/vertex-count outputs | `GPUCellGeometry` |
| `GPURasterGradient`, `GPURasterNeighborhood` | One-sided/extrapolating border | `GPUTerrainDerivatives`, `GPUReliefShading` |
| `GPURasterBandMath` | Per-frame operation; unary, power, minimum, maximum | `GPURasterArithmetic` |
| `GPURasterNeighborhood` | Minimum, maximum, range, standard deviation, valid count | `GPUFocalStatistics` |
| `GPUCompaction` | Bounded capacity and required count | `GPUNetworkSubgraphFilter` scan/scatter |
| `GPUReduction` | Two-word 64-bit integers beside `GPUScanUint64` | `GPUNetworkKFunction` edge-draw prefix |
| `GPUPointCloudVoxelDownsample` | Per-voxel centroids/attribute means | `GPUPointCloudVoxelMerge` |
| `compileProjectionPlan` | `destinationOrigin` so error-budget validation uses the actual relative origin | `GPULocalFrameProjection` override |
| `GPUGraphAlgorithmsSingleSourceShortestPath` | Multiple sources/start costs, per-frame views, compact frontier | `GPUNetworkReachability` |
| `GPUGraphAlgorithmsModularityOptimization` | Multilevel coarsening | `GPUNetworkLouvain` (32 vertices) |
| `random` shader module | Counter-based Philox and open-interval unit float | `PHILOX_WGSL`, `getPhiloxOpenUnitFloat` |
| `GPUCommandGraph` | Constants, typed resource/view links and semantic formula/provenance beyond opt-in kernel metadata | Per-graph kernel record table ([recording guide](./upstream-first-recording.md)) |

For `GPUGallopingSearch`, the explicit-input lower-bound contract exists: sorted keys `[0,2]`, queries `[0,1,2,3]`, segment `[0,2,0,4]`, `maximumQueryCount: 4` and a zero validation word with `preserveValidationErrors: true` declare one search node, with expected `[0,1,1,2]` (host declaration checked offline; device output not read). The request is the implicit ramp only.

**Performance and scale investigations** (qualify on 10.0.0 with named sizes and adapters before crediting any retirement)

| Published API | Request or measurement | Local consumer |
| --- | --- | --- |
| `GPUScan` (and sort/reduction recursion) | Size-independent recursion levels driven by runtime parameters (36 to 38 pipeline variants between 1M and 2M rows) | Chunked contributors' constant-pipeline guarantees |
| `GPUBVH` | Two-dimensional or bounded refit dispatch; the one-dimensional refit exceeds `maxComputeWorkgroupsPerDimension` above 16,777,216 leaves | `GPUFuzzyContiguity` dispatch pre-check |
| `GPUReduction` and sort kernels | Runtime chunk, recursion-level and input-size bounds instead of per-size shader specialization | Profile, statistics and tiled aggregation contributors |
| `GPUCommandGraph` | Measure scratch lifetime with existing `dependsOn` before requesting memory-aware scheduling (historical CSR visibility planned 35.7 GB while independent centrality batches stayed live; explicit dependencies bounded them) | Network centrality batches |

## 3. GPU-resident iteration (PLAT-04)

Public compute nodes accept `condition: {source: 'gpu', mode: 'indirect', buffer, byteOffset}`; local `createWGSLActiveCountDispatch` and `createWGSLDispatchGate` use it. **Partly delivered in 10.0.0:** `GPUIterationBatch` (`@luma.gl/graph/gpu-core`) caches a graph for fixed K, compiles a shorter tail and uses one convergence readback per batch. The caller owns persistent state; the host chooses a batch instance or run budget at a boundary, with no callback to change K inside a run. Its gate needs annotated compute nodes with direct dispatch and cannot wrap existing conditions, so centrality's conditioned frontier, phase transitions and actual iteration status stay local. Verify state carry and early convergence before adopting batches. `GPULoopOperation` still unrolls `maximumIterations` copies; `GPUNetworkCentrality` rejects over 32,768 command nodes (NW-CENT), so exact betweenness around 15,000–20,000 nodes needs sampled pivots. A continuation would replace that expansion.

**Prepared-build reproduction and acceptance (GEO-115).** `GPUSpatialJoinPrepared` and `GPUStudyWindowPreparation` retain a geometry snapshot and a requested/applied generation pair. Only the geometry refresh is gated; rings, bounds, nested BVH/sort and slab nodes replay on every encoding. The request is public gating of the complete nested build, preserving dispatch shape and resource/dependency edges; the applied generation commits on the GPU only after every refresh and build node. Fixture: the unit square translated by +10 in x then `invalidate()`; the join must return pair `(0,0)` for `(10.5,0.5)` and none for `(0.5,0.5)`, the study window area one with bounds `[10,0,11,1]`; a clean re-encode builds zero dispatches. Discarded or prefix-only submissions must not mark the generation applied; queued/out-of-order encodings must not apply each other's generation. `prepared-rebuild-discard.spec.ts` is the downstream discard/retry fixture, not evidence of upstream gating.

Published figures that motivate batching (WGLog, arXiv 2607.17571, as external numbers, not measurements here): about 2.5 ms for a 4-byte `mapAsync` readback versus 0.18 ms for an empty fence; indirect dispatch alone 4.7 times and K = 30 batching 15.4 times faster than readback-per-round on recursive joins.

## 4. Adapter limits, subgroups and buffer_view (PLAT-05)

`createDevice({featureLevel: 'max'})` requests adapter limits and every supported feature; the request is adapter limits without all features (a limits-only policy or selected limit names such as `requiredLimits: 'adapter-max'`, reporting grants in `device.limits`); explicit numeric `requiredLimits` already works. Spec defaults are 8 storage buffers per stage, 256 MiB buffers and 128 MiB bindings; the recorded headless Apple device reports binding/buffer limits 4,294,967,292, 10 storage buffers and 1,024 invocations (`getAnalysisDeviceLimits` in `modules/lenses/src/computation-views/hosts/device-profile.ts`). Cited web3dsurvey reports (collection date unspecified) show 98% with at least 10 storage buffers, 80% with at least 16 and 77% with at least 2 GiB `maxBufferSize`. Published `GPUReduction`, unsegmented `GPUScan` and `GPUSort` already select subgroup paths with workgroup-memory fallbacks (segmented scan stays portable). `bufferView<T>()`, `bufferArrayView<T>()` and `bufferLength()` could pack arrays into fewer bindings; there is no portable guarantee. Seek a limits-only policy and evidence before any added strategy; preserve fallbacks.

## 5. Implementations that already exist in the fork

The fork is luma.gl commit `e0ed33791`, public at [`BertCh/luma.gl`, branch `reference/map-contributors-pre-split-code`](https://github.com/BertCh/luma.gl/tree/reference/map-contributors-pre-split-code). [The findings](./findings.md) map each request to its fork path, tests and recorded measurements; the fork code was read, not run, and is not proof that a capability is still absent or faster. Fork changes worth offering beyond the requests above: allocation-free `planResources()`; failed-map replacement and a staging/upload pool for `GPUReadbackRing` and `readAsync`; a bind-group cache in `Kernel`; strongly connected components with O(V) scratch; core fixes (std140 matrix alignment, 16-byte uniform rounding, borrowed-buffer and resize races); query-language additions (`choose`, `coalesce`, nullable `COUNT(column)`, `USING`); candidate-driven `GPUBVHQuery` and `GPUGridIndexQuery`; Arrow converters on bounded two-dimensional dispatch; Onesweep sort, look-back scan and block compaction (the fork's Apple benchmark: compaction 1.4 ms versus 3.6 ms at 8M rows, not a 10.0.0 gap).

## 6. Additional upstream correctness and capture proposals (third wave)

### 16. Origin-preserving integer raster calibration (TWN-08)

`gpu-raster/gpu-raster-neighborhood.ts` converts `rawSample` to `f32` before applying scale and offset. For `sint32` cells `[16777216,16777217]`, scale `1`, offset `-16777216` the heights are `[0,1]` but cast-first arithmetic gives `[0,0]` (reported CPU prominence `parentPeak=[1,NONE]`; the GPU plateau-tie prediction `[NONE,0]` needs readback). The helper is absent in published 10.0.0.

Propose a public `createOriginPreservingIntegerRasterCalibration` helper and an additive `integerCalibration` declaration with integer `origin`, declared raw range, `scale` and calibrated `offset`, defining calibrated samples as `(raw - origin) * scale + offset` with integer subtraction before conversion. Host code validates that the shifted range is exactly representable in float32 (conservatively within ±16,777,216) and that products and sums are exact across the declared range (an exact-integer certificate within ±16,777,216 is one sufficient route, or a separately qualified precision-preserving route); uncertifiable declarations are rejected at construction with an instance-prefixed message naming `integerCalibration`, the range/limit and a safe origin when one exists. Never infer the range from GPU data. Keep legacy `scale`/`offset` for safe declarations (deprecate the integer spelling; if both forms are supplied, legacy offset resolves to `origin * scale + offset` and disagreement is rejected).

Acceptance uploads the original `Int32Array` as a `sint32` band on the native route (a rebased `Float32Array` bypasses the defect), with these `2×1` controls:

- Positive: cells `[16777216,16777217]`, origin `16777216`, scale `1`, offset `0` (legacy `-16777216`): samples `[0,1]`, validity `[1,1]`, `parentPeak=[1,0xffffffff]`.
- Negative: cells `[-33554433,-33554432]`, origin `-33554432`, scale `2`, offset `0` (legacy `67108864`): samples `[-2,0]`, `parentPeak=[1,0xffffffff]`; cast-first collapses them to `[0,0]`.
- Cancellation: shifted integers `[16777210,16777211]`, scale `3`, offset `-50331632` have exact products `[50331630,50331633]` and heights `[-2,1]`; separate float32 product rounding gives `[0,0]`. Reject that direct-route declaration naming origin `16777210` (shifted `[0,1]`, offset `-2`); the safe declaration reads back `[-2,1]` and `parentPeak=[1,NONE]`.
- Nodata: `Int32Array.of(20000001,20000000,20000002)` with origin and raw sentinel `20000000`, scale `1`, offset `0`, no host mask: validity `[1,0,1]`, endpoint samples `1` and `2`, `parentPeak=[NONE,NONE,NONE]`. Comparing shifted samples with the raw sentinel wrongly gives `[1,1,1]`.

Also cover safe legacy, equal dual, conflicting dual, missing-range and unsafe-range declarations. Until published support, subtract the origin in exact host integer arithmetic before upload (`rawPrime = raw - origin`, `offsetPrime = oldOffset + origin * scale`, checked against shifted-format bounds), and rebase the nodata sentinel (`noDataValue - origin`) or upload a validity mask computed from the original raw values. For the three-cell case upload `[1,0,2]` with offset `0` and nodata `0`; stale nodata `20000000` wrongly makes zero valid and predicts `parentPeak=[2,0,NONE]`.

### 17. Own-property Arrow analytics metadata lookup (EGR-08)

The dictionary lookups in `arrow/gpu/arrow-gpu-analytics-readback.ts` (field-type selection, dictionary materialization) and the validity lookups (validation, batch materialization) read inherited properties. A legal non-null Int32 field `constructor=[42]` uploads but ordinary-map readback throws `Cannot read properties of undefined (reading 'length')`; the table-only call and null-prototype copies succeed; nullable `score=[5,null,7]` round-trips either way. The upload side also needs correction: `arrow/gpu/arrow-gpu-analytics-adapters.ts` builds ordinary validity, dictionary, null-count and per-batch GPU-data maps by field name, so for nullable Int32 `__proto__=[18,null,5]` assignment changes the prototype instead of creating an own entry; copying maps after upload cannot recover it (`Arrow analytics nullable column "__proto__" requires GPU validity`).

Change: null-prototype maps or explicit own-property creation for all upload and derived field-name maps; keep own-property guards (`map != null && Object.hasOwn(map, field.name)`) at all four readback sites with absent maps still supported; preserve dictionary metadata and validity. NullDevice acceptance: `Field('constructor', new Int32(), false)` with `[42]` returns `[42]` in table-only, ordinary-map and null-prototype-map cases (only ordinary-map fails on the baseline); retain `score=[5,null,7]`, a supplied-dictionary column and inherited fake entries beside real ones; nullable `__proto__=[18,null,5]` uploaded under its own name reads back `[18,null,5]`, compact selection `[null,5]` for live rows `[1,2]`, count 2, with own validity, null-count, per-batch and dictionary entries. Workaround: the [reversible pre-upload alias](../docs/api/README.md#fields-named-proto) plus copying own validity and dictionary entries into `Object.create(null)` maps before `makeArrowTableFromGPUAnalyticsTable` (which alone is enough for `constructor` but cannot repair entries the uploader already lost).

### 18. Value-based nested CRS comparison (URT-07)

`GPURaster.isCompatibleWith` compares `authority` and `wellKnownText` by value but `projectionJson` with `JSON.stringify`, so nested key order rejects equivalent grids. Propose recursive comparison of JSON own members independent of insertion order, preserving array order and scalars, while keeping affine, dimensions, pixel interpretation, level and level-zero-origin checks. Also expose a public CRS-only comparison for reprojection constructors and the metadata packer, which allow different grids in one CRS (a warp from width 3 to width 2 with a quarter-cell translation must pass the CRS-only comparison and keep a 20-finite-parameter affine packer, while the full-grid comparator keeps rejecting those grids). Acceptance: authority `EPSG:4326`, same well-known text, `projectionJson` `{projection:{name:'longlat',parameters:{datum:'WGS84',units:'degree'}},axes:['x','y']}` versus the same with reordered keys compare equal; another `datum`, or `axes` reversed to `['y','x']`, compare unequal. Local validation has landed (`validateRasterReprojectionCRS` in `raster-analysis/raster-band-utils.ts`, used by `GPURasterReprojection`, `GPURasterTileReprojection` and `getGPURasterReprojectionParameterValues`); retire it only after a public CRS-only comparison passes these cases and the different-grid, same-CRS warp control. Correcting the full-grid comparator alone is insufficient.

### 19. Public resolved graph build identity for captures (SEAM-113)

Propose a concrete `GPU_GRAPH_BUILD_REVISION` export on the public graph entry, generated by that package's build from its version or immutable revision, so captures identify the loaded artifact (package.json is outside the export map; do not import it or substitute core's revision). `createGPUComputationRecord` and `getGPUComputationRunId` default to the fixed target `@luma.gl/graph@10.0.0`, so an independently resolved peer can change without changing the identity. Acceptance: two graph revisions with identical capture inputs and no override produce different run IDs and records naming the actual revision; explicit caller `dependencyRevision` keeps precedence. Workaround: the capturing application resolves its graph artifact at build time and passes `dependencyRevision` to both helpers. Requiring an override on every capture needs a maintainer decision.

## 7. Defects and gaps found on 10.0.0

### 20. Infer the mapped GPUVector format after a cast

`GPUVectorEvaluator.mapGPUData()` (`@luma.gl/graph/gpu-simple-graph`) retains the source format of a fixed-width vector even when every mapped chunk changes format (alpha.16 inferred it). Reproduction with `@luma.gl/graph/gpu-simple-graph-cpu` registered for `'null'` on a `NullDevice`: a `sint32` vector with chunks `[-2,4]` and `[3]`, `fromGPUVector(vector).mapGPUData(chunk => castData(chunk, {inputFormat: 'sint32', outputFormat: 'float32'}))` and `evaluate` without a format override throws `GPUVector data chunks must share the declared format`; a `uint32` source with `[2,4]` and `[3]` behaves the same. Change: infer the result format from the mapped chunks unless supplied; both casts return `float32` with the original chunk boundaries and converted values; keep explicit overrides, reject mixed-format outputs, cover a same-format map.

### 21. Preserve the H3 longitude branch near the antimeridian

For H3 key `0x8ff3ae556185a8e` the published boundary projection can emit `−180°` for vertices 3 and 4 (float32 source probe); h3-js puts all six on the positive branch within about `0.0000527°` and the local path rounds the two to `+180°`, whereas connecting the raw values gives a nearly 360° edge. Change: do not flip a longitude that rounds to the seam. Read back the six vertices through the public boundary path, assert angular agreement with h3-js and the raw branch and edge spans, and check cells on either side and one that genuinely crosses the seam. The probe awaits device confirmation. Local fixture: `gpu-cell-geometry.spec.ts`.

### 22. Define S2 pole-corner longitude

The published S2 boundary shader reaches `atan2(0, 0)` at the north-pole corner of cell `0x4400000000000000`, so the result is implementation-dependent. Give an exact pole longitude `0°` before the ordinary formula. Acceptance: decode that cell with `GPUDGGSCellBoundary`'s S2 path and require finite `[0,90]` (longitude/latitude); check a south-pole corner and nearby non-pole corners. Identified in shader source only.

### 23. Caller-owned weak components workload and scratch

`addGPUGraphAlgorithmsConnectedComponents` on a caller-owned packed CSR graph (two vertices, three offset words, capacity for one neighbor, two output labels, one-round budget, output convergence word) declares four compute commands but preflight reports `[0,0,0,0]` command counts. Its internal scratch resource ID also collides with the caller's: REDCAP operation ID `districts` and output `districts-converged` generate the same ID. Check both a one-word status output and a status subview of a packed caller allocation. Change: attach workload to each dispatch and keep scratch IDs distinct from caller IDs; compile the fixtures and require `[1,1,1,1]` and a convergence write to the supplied view. Add an independent producer-loss port (offsets `[0,1,1]`, neighbors `[1]`, loss `1` must suppress labels and convergence even if adjacency fits) and a schedule-independent capped status (`0 → 1 → 2 → 3` with two rounds can differ between forward and reverse schedules). The downstream weak-component kernel stays until these hold.

### 24. Public reader for compute dispatch workgroup metadata

In 10.0.4 a direct `dispatch` declaration carries its own `workgroups` tuple. The 10.0.0
`gpu-core` entry is gone and `@luma.gl/graph/api` exports neither the setter nor the reader.
Callers composing third-party nodes still need the original geometry. A product such as
`maximumWorkgroupCount` cannot distinguish `[2,3,1]` from `[6,1,1]`. Test an annotated
tuple and an unannotated node. Before retiring the Louvain adapter, verify that sort-owned
passes also expose their exact geometry.

### 25. Public Quadbin cell boundary decoder

`GPUDGGSCellBoundary` (`@luma.gl/graph/gpu-dggs`) supports H3, A5, S2, quadkey and geohash, not Quadbin; local `GPUCellGeometry` does. Add a public route for packed Quadbin keys. Batch `quadbinPointToCell(10, 50, 8)`, `quadbinPointToCell(42, 85, 24)` and invalid keys `0n`, `1n`: require the four open Web Mercator tile corners (NW, NE, SE, SW; longitude/latitude order), counts `[4,4,0,0]`, caller-stride output, clamped counts, zeroed unused slots, and cleared validity and count on a reused output.

### 26. Deck.gl asynchronous picking across layer replacement and rejection

Target: deck.gl core `10.0.0-alpha.3` with the Yarn picking patch. An asynchronous ID or depth read can resolve after a same-ID layer replacement (changed data receives an index from the old draw; shared data resolves on the stale layer), a rejected later read can skip restoring the excluded index, and a hover miss can send its leave callback to an old layer. Change: snapshot leaf and composite ancestor data references at draw time, validate after each read, resolve hits and hover callbacks on live instances, restore excluded indices in `finally`. Test changed and shared data during ID and depth reads, rectangle picking, previous-hover cleanup and a rejected second read followed by a retry, keeping the canvas-leave and cursor regressions.

### 27. Support the existing helpers for external command-graph kernels

**[Draft 06](./upstream-drafts/06-supported-external-kernel-helpers.md) requests support for
`getViewBindingRange`.** Of the seven helpers considered in 10.0.0, only this function remains
exported by the published graph entries in 10.0.4. Its declaration still carries `@internal`.
The [guard baseline](../scripts/upstream-first-internal-baseline.json) lists 95 files, all for
this one symbol from `@luma.gl/graph/api` (2026-12-12). Run `yarn check-upstream-first --all`
for the current list. A supported query should return the aligned offset and binding size
before a physical buffer exists. `getViewElementOffset` gives only the prefix in words and
`getViewBinding` requires a buffer resolver.

The draft's runnable 10.0.4 example uses supported APIs to measure the resolved ranges.
Request supported equivalents separately for
`GPUBoundedDispatchLayout`, `getBoundedDispatchLayout`, `getBoundedInvocationIndexSource`,
`validatePackedView`, `validatePackedUint32View` and `doGraphDataViewsOverlap`. Until then,
`analysis-core/kernels/analysis-dispatch.ts` plans geometry and indexing.
`gpu-contributor-utils.ts` validates layouts, checks index views and compares byte spans.
Preserve the physical alias checks in proposal 37 when evaluating a logical overlap query.

## 8. Domain-neutral API proposals from the 10.0.0 usage review

**10.0.4 review (LM-11, 2026-12-12).** Proposals 27–45 were checked against installed
entry points and the corresponding analysis consumers. Proposals 32 and 36 now
have smaller scopes. The checks below used Node 22.23.4 and public imports. Host probes
used a `NullDevice` with WebGPU limits and, for dispatch compilation, a stub pipeline.
They cover declaration, compilation and ownership only. Line counts are estimates from
the [original review](./findings.md). Retire local code after the named acceptance cases pass.

| Proposals | Remaining scope on 10.0.4 |
| --- | --- |
| 28, 31, 33, 44 | WGSL inspection, identifier validation and standalone arithmetic. The interface scanner returned empty attributes and bindings for both two-word and nine-word workgroup arrays. |
| 29, 40 | Portable graph serializers and borrowed typed decoders. Inspector snapshots and `GPUReadbackTicket.read()` supply inputs to these tools. |
| 30, 39 | Reuse compiled children and split at whole rounds inside a caller-owned command graph. `GPUGraphScope.loop` describes a semantic loop. `GPUIterationBatch.run` controls submission. |
| 34, 35, 38, 41 | Eligible argmax, pointer payloads, fused counters and fixed-order arithmetic inside one invocation. A 513-row float32 `max` declared two reduction levels and one finalizer, with no winning index. |
| 37, 42, 43 | Physical alias queries, a size-aware CPU queue and cross-format vector alignment. The public `getGPUVectorChunks` describes one vector's partition at a time. |
| 45 | Synchronous shader cleanup still fails in both module formats. |

**Command operation contracts.** Use fixed ports on `GPUGraphOperation` for known input
and output shapes, as in the great-circle operations. For configurable ports, `gpuCommand`
accepts a contract at configuration time. The remaining need in `GPUContributorOperation`
is a fresh contract on each read so edits to inspected metadata cannot affect compilation.
Verify that isolation before removing the accessor in
`analysis-core/operations/gpu-contributor-operation.ts`.

### 28. Audit declared WGSL memory and bindings

Host function over one assembled WGSL module and its pipeline constants returning declared private bytes, the largest function's local bytes and name, the sum across functions, local array and aggregate bytes, raw and WebGPU-rounded workgroup bytes (each variable rounded up to 16), and counts of storage/uniform buffers, sampled and storage textures and samplers. Resolve overrides by numeric `@id` (as a string) when present, else by name; follow WGSL layout and lexical scope; report diagnostics and mark totals incomplete for unresolved types. Gap: `scanWGSLInterface` (`@luma.gl/shaders/wgsl`) returns the same empty interface for `override N: u32; var<workgroup> scratch: array<u32, N>` at `N=2` and `N=9`; the auditor must give 8 and 36 raw and 16 and 48 rounded bytes. For `@id(7) override N: u32 = 1u` with `array<u32, N>`, `{"7": 8192}` reports 32,768 rounded bytes and trips the workgroup-memory limit finding; looking up `N` alone reports 16. Fixtures: `shader-memory*.node.spec.ts`, `wgsl-initializers.node.spec.ts` under `modules/analysis/test/utils`. Ceiling about 1,060 lines in `testing/wgsl-memory-usage.ts` and `testing/wgsl-expression-type.ts`.

### 29. Serialize portable graph diagnostics

Host serializers over a portable compiled-graph description (ordered forms, node/resource IDs, namespace paths, labeled dependency edges, optional timing and counter sets): Graphviz DOT with nested namespace clusters (valid empty DOT when no form matches), a Model Explorer collection with incoming edges, and Chrome Trace Event JSON (microseconds, namespace-depth lanes), with stable IDs, deterministic order and escaping, no device or readback. Edge cases: DOT emits edges with missing endpoints; Model Explorer keeps the source ID on incoming edges even when absent (RAW edge `missing → consumer` retains `sourceNodeId: "missing"`); trace keeps metadata for an absent graph and no timed events; separate errors for mismatched run and execution IDs. Gap: `inspectGPUGraphCompilation` (`@luma.gl/graph/api/diagnostics`) summarizes counts, backend and lowering decisions; `GPUTraceScene` uploads packed host records. Specs: `computation-record-exports.node.spec.ts`, `review-record.node.spec.ts`. Ceiling about 300 lines across `computation-record/export-{chrome-trace,graphviz-dot,model-explorer}.ts`.

### 30. Compose fixed repeats in a caller's command graph

Accept ordered compute stages and nonnegative repeat counts and return ordered command nodes for a caller-owned graph, splitting only between complete rounds to meet caller dispatch and invocation limits; preserve pass boundaries, hazards (including write-only and indirect uses) and GPU indirect conditions; honor or reject CPU conditions before mutation; compile each distinct child once and release completed children on failure; no submission or readback at a split. Gap: `GPUIterationBatch` owns submission and reads a four-byte active word per batch. Acceptance: a three-dispatch round repeated 1,000 times under a 2,048-dispatch cap composes batches of 2,046 and 954; a per-round estimate of `2³¹` under a `0xffffffff` cap composes two rounds separately. Spec: `offset-assembly.node.spec.ts`. Ceiling 227 lines in `geometry-refinement/offset-assembly-sequence.ts`.

### 31. Validate generated WGSL identifiers

Pure boolean predicate for one unescaped identifier following WGSL's Unicode identifier rules: reject empty, lone `_`, the `__` prefix, keywords and reserved words. Gap: `scanWGSLInterface`'s private predicate is ASCII-only and ignores reserved words. Accept `Δ`, `_x`, `a0`; reject `_`, `__x`, `1x`, `fn`, `union`. Spec: `wgsl-generated-identifiers.node.spec.ts`. Ceiling 180 to 188 lines in `analysis-core/kernels/wgsl-identifiers.ts`.

### 32. Plan ordered copies into one packed transient vector

**Partly supplied by `copyRows`.** Analysis paths now declare individual
copies. For three packed `uint32` rows between transient views, 10.0.4 preflight reported
one command, 12 bytes read and 12 written. The declaration fixes the workload operation
to `copyRows`. Analysis still needs an ordered list of nodes with a caller-defined operation
label, returned for admission before scheduling.

For a standalone packed storage view, borrow it by identity. For a vector, recognize chunks
across module formats and plan a graph-owned destination with storage and both copy usages.
Check alignment, `COPY_SRC`, chunk totals and binding limits before mutation. Copy each
nonempty chunk once per encode at its cumulative offset. Chunk lengths `[0,1,0]`, `[1,2]` and
`[]` require one, two and zero commands. Empty `uint32` output needs four backing bytes.
With ID `gather` and chunks `[0,1,0]`, emit only `gather-copy-0` with operation
`AnalysisChunkGather` and four bytes read and written. A caller-owned `gather-copy-1`
must remain available. See `analysis-core/kernels/graph-chunk-gather.ts` and its
`graph-chunk-gather.node.spec.ts` and `graph-chunk-gather.spec.ts` tests.

### 33. Provide finite wide dyadic WGSL arithmetic

Binding-free module for finite binary32 inputs with a sign, a four-word significand (normalized to bit 120; zero defined) and an independent signed exponent: exponent shifts, products with an optional two-word scale and exponent, aligned signed addition of up to five terms, comparison of a square against a product of positive normalized factors using full-width products, nearest-even conversion to a binary32 fraction against a reference exponent (positive zero below difference `−126`). NaN, infinities and exponent overflow are out of scope. Gap: `mul_fp64` (`fp64arithmetic`) cannot retain `2⁻¹⁰⁰ × 2⁻¹⁰⁰`. Controls: aligning `2⁻⁶³ × 2⁻⁶⁴` to the exponent of `1 × 1` reads back `0x00000000` for both signs; difference `−127` with gradual underflow would give `0x00200000`; at `−126` the significand `(0x01ffffff, 0, 0, 0)` rounds to `1.0` and gives `0x00800000`; a sum of `1`, `−1` and `2⁻¹²¹` is the cancellation control. Specs: `splat-covariance-wgsl.spec.ts`/`.node.spec.ts`. Ceiling 140 to 153 lines in `splat-analysis/operations/splat-frame-dyadic-wgsl.ts`.

### 34. Reduce to a deterministic eligible argmax

Given a candidate count, bindings and a WGSL hook yielding a float32 value and eligibility per index, write one float32 value and one uint32 index: a candidate must be eligible and strictly exceed the threshold (NaN never wins), the lowest index wins ties, and no winner (including empty input) writes the threshold and index zero; at most two dispatches with 256 candidates per group and two scratch words per group, no materialization pass; reject bad counts, outputs, binding ranges and dispatch limits in preflight. Gap: `GPUReduction` `max` returns the single scalar `5` for equal maxima at indices 255 and 256 (the pair must be `(5,255)`), its finalizer gives zero for an invalid maximum where threshold `−2` and no winner require `(−2,0)`, and 513 values declare three nodes. Spec: `registration-argmax.spec.ts`. Ceiling 127 lines in `remote-sensing/raster-kernel-utils.ts`.

### 35. Jump pointers with carried values

Single-round command and whole-pass builder over caller ping-pong pairs of packed uint32 pointers and zero or more aligned uint32 payloads: a round reads only the previous side, copies state on the `0xffffffff` sentinel, otherwise combines each payload with the value at `p` by wrapping add, unsigned minimum or replacement; a self-pointer stays and still combines. Nodes are returned in round order with final side `rounds % 2`; reject invalid counts, aliased or insufficient views and limit excess before adding nodes. Gap: `GPUAncestorProjection` with pointers `[NONE,0]` and visibility `[1,0]` returns visible IDs `[0,0]` and cannot carry payloads (add payload `[2,3]` must give `[2,5]`). Specs: `gpu-line-merge.node.spec.ts`, `gpu-line-merge.spec.ts`, `gpu-shared-paths.spec.ts`. Ceiling 115 to 125 lines in `line-merge/list-ranking.ts`.

### 36. Build bounded compute nodes with runtime uniforms

**Constant ownership supplied by declarative dispatch.** `dispatch` and `dispatchIndirect`
snapshot typed `data` bindings on addition. Each compilation creates the kernel before
allocating these buffers. In the direct dispatch probe, mutating the source array before
compilation left the compiled uniform at `[65,3,1,0]`. Preflight reported one command, two
workgroups and the caller's 65 logical invocations. Destroying the compiled graph destroyed
the uniform. Proposal 45 covers the separate failure inside the kernel constructor.

The remaining request is to derive a bounded three-dimensional layout, the matching
overflow-safe linear index and binding-relative offsets from storage views, access modes,
logical count and power-of-two workgroup size. Keep the caller's ID and workload label.
Pack the count, dispatch dimensions, eight offsets and two caller words in a 64-byte record,
or allow up to fifteen offsets without dimensions. Counts 1 and 65 at byte offsets 0 and 12
must share WGSL and pipeline identity with count/offset prefixes `[1,0]` and `[65,3]`.
Verify failure cleanup after partial buffer allocation. See `group-statistics-kernel.ts`,
`raster-time-series-chunks.ts`, `gpu-group-statistics-chunks.node.spec.ts`,
`raster-time-series-chunks-{a,b}.node.spec.ts` and their GPU tests.

### 37. Compare physical backing buffers

Provide an alias query for imported bindings and graph views independent of byte range.
Unwrap dynamic buffers across module formats and compare native handles where available,
falling back to core buffer identity. At construction, inspect defaults and report unknown
for distinct unresolved handles. At encode time, resolve overrides before comparison.

The logical overlap helper in proposal 27 is absent from the 10.0.4 public API.
Analysis already compares known default allocations in
`analysis-core/graph-support/buffer-identity.ts` via `getGraphViewPhysicalBufferIdentity`.
A handle alone cannot establish which physical allocations are shared after overrides.
Test two import IDs over one buffer and two core wrappers over one native buffer, with
both overlapping and disjoint ranges. Keep the caller's byte-range and access-mode checks.
See `clustering-review1.node.spec.ts` and `regression-storage-preflight.node.spec.ts`.

### 38. Fuse several workgroup counters into a row kernel

WGSL generator taking ordered uint32 counter operations (wrapping add, unsigned min and max, with identities), target binding/word pairs, a row count and a caller row body: initialize workgroup counters, run the hook for live rows, flush at most one atomic per counter per workgroup to initialized storage across multiple bindings, with both barriers outside the hook so early returns reach them; preserve existing words when the aggregate is the identity; validate declarations and limits on the host. Gap: `GPUGroupAggregation` takes one aggregate and one destination and clears it on encode; no caller row hook. Controls: three counters across two buffers, a skipped row, a partial workgroup, initialized destinations, a no-contribution case. Specs: `gpu-network-coarsening.node.spec.ts`/`.spec.ts`, `gpu-network-statistics.spec.ts`. Ceiling 97 lines in `gpu-network/network-workgroup-counters.ts`.

### 39. Compile and reuse an embedded compute schedule

Parent compute command over an ordered finite schedule of child commands with nonnegative repetition counts: each distinct child compiles once per parent, encodes in order on each parent use, workloads sum with checked arithmetic, conditions/dependencies carry through, the resource description is the union of ranges and access modes without dropping writes; reject unsupported children or over-budget schedules before mutation; destroy each compiled child once including after partial failure. The compiler expands `GPUGraphScope.loop` once per iteration and `GPUIterationBatch` reads a continuation word per submission. Two children repeated 100 times: one parent, two child compiles, 200 child encodes per parent encode, two destroys; a failure compiling the second child destroys the first; a write-only child still appears as a write. Parity: forced-tiled 5 × 5 irregular partition (outlet accumulation exactly 25) in `terrain-review.spec.ts`; keep the `5 × tiles + 512` budget pinned in `terrain-tiled-contract.node.spec.ts` (3,072 nodes for 512 tiles). Ceiling 75 to 90 lines in `terrain-processing/terrain-tiled-sequence.ts`.

### 40. Borrow typed lanes and word pairs from readback bytes

Host reader over an `ArrayBuffer`, `Uint8Array` subview or typed word view, little-endian within the subview even at unaligned offsets, matching typed arrays by element type across realms: scalar float32/uint32 lane reads with a minimum-length check and two-word reads in source order with exact-pair or indexed-row validation (signed words stay signed); reject `DataView`, mismatched views, non-integer or out-of-range indices; no readback-sized copy; later reads reflect mutations of the borrowed storage. Gap: `GPUReadbackTicket.read` returns bytes and does not decode the subview `78 56 34 12` at offset 1 as `0x12345678` or a pair at offset 1 as `[1,2]`; `makeArrowTableFromGPUAnalyticsTable` has no borrowing pair decoder (`Int32Array.of(-1,2)` must give `[-1,2]`; row 0.5 must fail). Specs: `arrow-wide-decoding.node.spec.ts`, `pointcloud-review-round1.node.spec.ts`. Ceilings 65 lines in `wide-numeric-word-readback.ts` and 45 to 50 in `pointcloud-readback.ts`.

### 41. Generate an in-invocation fixed-order pairwise sum

WGSL generator taking a uint32 count expression, a float32 term expression, optional per-term setup and a result identifier (default `sum`; the zero-based `u32` index is `${name}Item` in setup and term): evaluate in ascending order, merge adjacent equal blocks with the earlier on the left, then fold remaining blocks from smallest to largest from positive zero, using at most 32 float32 slots; empty range gives zero; reject invalid identifiers. Gap: `GPUReduction` and `GPUSegmentedReduction` need graph dispatches and offer no in-invocation hook; for `[2²⁴,1,−2²⁴,1]` the portable halving-stride tree gives 2 and adjacent pairs give 1. Controls: that case, empty input, and `[2²⁴,0,0,0,1,0,−2²⁴]` (1 when the smallest block folds first, 0 when the largest does), the tile-merge term `tilePartial[tilePartialOffset + sumItem * TERM_COUNT + index]` and a named-result case. Specs: `hierarchical-row-tile-merge.node.spec.ts`/`.spec.ts`, `math-review-tile-merge-sums.spec.ts`. Ceiling 65 lines in `spatial-regression/pairwise-sum-wgsl.ts`.

### 42. Expose a size-aware CPU priority queue

Generic CPU min-heap with caller comparator, push, peek, pop and constant-time size; peek/pop return undefined when empty; retain JavaScript number precision in keys; specify equal-comparison behavior (left-child preference on equal children, parent stays in place when equal). Gap: `GPUCommandGraph` uses the internal `GPUPlanningHeap`, absent from the published entry in both module formats and without a size query. At capacity one with cost 2 queued, pushing cost 1 then popping would process the unadmitted candidate first, so callers must check size before insertion; near-equal Float64 costs and discovery-order ties must survive. Specs: `cpu-alternative-routes-operation.node.spec.ts`, `cpu-map-matching-operation.node.spec.ts`, `cpu-network-centrality-operation.node.spec.ts`. Ceiling 60 to 70 lines across those three operations' sources.

### 43. Intersect vector chunk boundaries across module formats

Return borrowed views for the positive-length spans at the union of chunk boundaries of
equal-length fixed-width inputs. Preserve format, handles, strides and offsets. Reuse whole
views and preserve identity for repeated operands. Reject invalid totals, unequal lengths
and incompatible graph ownership before scheduling work.

On 10.0.4 a two-chunk `uint32` index vector imported with the ESM `GPUCommandGraph` passed
the ESM `GPUGather` constructor. The CommonJS constructor rejected the same vector with
“indices must be packed, uint32-aligned uint32 GPU data”. Its private discriminator checks
`instanceof GPUGraphVectorView`. `alignGraphVectorViews` remains unexported.
Two one-row chunks must produce two spans in both module formats.

### 44. Publish binding-free WGSL word functions

Three independent WGSL functions without bindings: full-width unsigned multiply (two uint32 words to the exact 64-bit product, high then low), lowbias32 (xor-shift/multiply hash with shifts 16, 15, 16 and factors `0x7feb352d`, `0x846ca68b`) and Morton spread/compact on the low 16 bits (all uint32 inputs defined), with linkable names for co-use in one shader. Gap: extending `fp64arithmetic`'s binary32-significand multiply to `0xffffffff × 0xffffffff` wraps its cross-product sum, giving `(0xfffefffe,0x00000001)` instead of `(0xfffffffe,0x00000001)`; `GPUHashIndex` embeds lowbias32 without a callable hash (`0x80000000` must give `3427483940u`, `0xffffffff` gives `1734902346u`); `dggs` has no masked Morton spread (`spread(0x10000)` must be zero). Acceptance: BigInt product checks over both carries, CPU/GPU lowbias32 vectors, compact-after-spread over all 65,536 low words, and `assembleWGSLShader` (`@luma.gl/shaders/wgsl`) from ESM and CommonJS giving one definition per used function and no added bindings. Spec: `wgsl-words-search.spec.ts`. Combined ceiling 40 to 60 duplicated lines across `uint64-wgsl.ts`, `philox-random.ts`, `cell-keys.ts`, `wide-numeric-gpu-wgsl.ts`, `hash-uint32.ts`, `wgsl-common.ts`, `polygon-triangulation-earcut-wgsl.ts`, `cell-topology-wgsl.ts` and `gpu-cell-geometry.ts`. Keep CPU twins and caller word-order adapters.

### 45. Release the shader when synchronous Kernel construction fails

**Reproduced on 10.0.4 in ESM and CommonJS.** Construct `Kernel` from
`@luma.gl/graph/api` on a WebGPU-typed null device with an instrumented shader factory
and a pipeline factory whose synchronous `createComputePipeline` throws a known error.
Both constructors propagated the original error after one shader acquisition and zero
factory releases. No instance reaches the caller for disposal.

Release the acquired shader through its factory on this failure path. Require one release
and the same error object in each module format. With caching enabled, verify that an
existing owner can still use the shader. Preserve idempotent destruction after successful
construction.

### 46. Query whether a graph resource ID is occupied

Provide a public read-only query for the existing buffer, texture and external texture
namespace in `GPUCommandGraph`. A query should distinguish occupied and free IDs without
reserving a name or changing a handle. Test it against imported and transient buffers and
textures, external textures and a free ID. Analysis contributors currently retry their own
single-resource declarations through the public factories. The query would support early
collision checks when composing published primitives with predictable resource names.

### 47. Keep cosine scores in range before ranking

The published `GPUSimilaritySearch` cosine scorer can exceed 1 on near-collinear inputs
and rank a near match ahead of an identical descriptor. In luma.gl 10.0.0, the float32
scorer trace for a query `[1,4]` against `[1,4+2^-14]` gives `1.0000001192092896`.
The identical `[1,4]` candidate scores 1. The result can vary by backend.

Reproduce through the public cosine search with those candidates in that order and
top-k one. First request both scores to check the scorer, then use top-k one to check
selection. Keep finite cosine scores in `[-1,1]` and give identical nonzero descriptors 1.
Apply the correction before candidate ranking and merging, and verify that the earlier
candidate wins the tie when both scores round to 1. Rerun the downstream chronological
tie case in `gpu-place-recognition.spec.ts`.

### 48. Runtime sources and room responses on `AudioController`

`@luma.gl/engine` 10.0.x `AudioController` fixes audio, sources and emitters at construction,
decodes once in `initialize()`, keeps emitter panners private and builds reverb buses during
loading. This causes three problems:

- A buffer synthesized after initialization cannot be scheduled without a rebuild. Appending to
  the borrowed definition plays silently.
- An `AudioWorkletNode` synthesizer cannot feed a positional emitter.
- A recomputed room impulse response needs a new controller.

The render-ahead workaround holds about 138 MB of decoded float32 audio for eight mono
instruments over 90 s at 48 kHz.

The proposed additive API is `connectEmitterInput(emitterIndex, node, {output, gain}) => disconnect`,
`scheduleBuffer(emitterIndex, buffer, {when, offset, duration, gain, playbackRate, loop}) => stop`
(absolute context time) and `setEnvironmentResponse(environmentIndex, AudioBuffer | AudioParametricReverb, {normalize, mix})`,
plus `AudioReverbBus.setResponse`. The patch, tests (15 headless cases, all passing on a local
worktree) and acceptance criteria are in [draft 07](./upstream-drafts/07-audio-runtime-sources.md).

A separate, smaller request is still to be drafted: `update()` switches positional panners from
HRTF to equal-power whenever an `environment` option is present, unless an authored listener
asks for HRTF. An explicit `panningModel` option, or one default for both cases, would remove
that surprise.

**Candidates after local qualification** (acoustics brief, `dev-docs/computational-orchestra.md`).
No code has been drafted for these. File them only after the local contributor and its
CPU-twin specs land.

- **Longer and real-input 1D FFT.** `@luma.gl/graph/gpu-core` 10.0.0 already publishes
  `GPUFFT1D`, a batched complex `float32x2` transform for power-of-two lengths 2 to 2048, plus
  `GPUFFT2D` and `GPUConvolution`. The planned local `GPUFourierTransform` should delegate to
  `GPUFFT1D` within that range rather than duplicate it. Candidates are the gaps that remain:
  - lengths above 2048 (multi-pass or four-step plans), for long impulse responses and
    high-resolution spectra;
  - real-to-complex and complex-to-real packing;
  - 1D batched partitioned (overlap-add) convolution. `GPUConvolution` is a 2D `float32` field
    operation, so its suitability for audio-length 1D signals needs measuring.
- **FDTD wave-equation stepping.** `GPUWaveEquation1D`/`2D` (leapfrog with stiffness, damping
  and strike/boundary masks) would sit beside the published `gpu-simulation` family (spectral
  ocean, volumetric fire) as a reusable explicit-stencil simulation, if its CPU-twin agreement
  holds.
- **GPU Lanczos for the lowest modes.** This is a candidate only if a GPU path for the CPU
  shift-invert Lanczos is ever needed. It would build on the published `GPUGraphSpMV`,
  `GPUAdaptiveSpMV` and `GPUJacobiPCG`.
- **Stochastic acoustic ray tracing.** Ray–scene intersection for late reverb energy is optional
  in the brief and lowest priority. Consider it only if a local tracer proves useful.
