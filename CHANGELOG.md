# Changelog

## Unreleased (0.1.0-alpha.0)

First standalone version, split on 2026-11-07 from the luma.gl `map-contributors` branch.

- Added `GPUNearshoreWaves`, its CPU twin and the incident spectrum helper to the raster-analysis export inventory. The solver advances resident wave state and records statistics and gauges.
- `GPUNearshoreWaves` and its CPU twin accept `lateralWaveMakerSide` (an adjacent side that also makes waves, in deep water only, for oblique seas), `maximumFroude` (a Froude bound at every depth), `manningAtAllDepths` (bed friction in the whole water column) and `breakingViscosity`, `breakingCessationRatio` and `breakingDiffusionLimit`. Defaults are unchanged.
- `GPUWaveRefraction` and `computeWaveRefractionOnCPU` accept `periodBinCount` (up to eight JONSWAP period
  bins per train) and an optional per-perimeter-cell `boundary` sea; `sampleWaveBoundaryFromParent` nests a
  child grid in a parent solve, and `directionWeighting: 'integrated'` integrates the cos^2s spread over each
  bin. `GPU_WAVE_REFRACTION_PARAMETER_LENGTH` grows; single-period, uniform-boundary results are unchanged.
- Cell aggregation, pyramids, rollups and table comparison require `status.count` and
  `status.overflow` on each cell table.
  Each supplied cell-table status view must hold exactly one packed `uint32` row. Tiled
  key unions likewise require one packed `uint32` row each for `count`, `overflow`
  and any supplied `requiredCount`.
- Import `GPURasterMaskPolygonSimplification`, `GPUMeshSignedDistanceField` and
  `GPUMeshSignedDistanceFieldOperation` from `@luma-contributors/analysis/gpu-spatial-analysis`.
- Exported `addContourBoxplotVectorRecipe` from `@luma-contributors/analysis/raster-analysis`.
  It traces closed polygons around contour boxplot masks and optional regions between bounds.
- Added `GPUSpatialInterferenceSensitivity`, its graph forms and its host evaluator to the
  `/gpu-spatial-analysis` export inventory. Compare direct and spillover effects and their exposure
  support across caller-supplied mappings.
- Refreshed the analysis export inventory for the NX additions, including the
  `@luma-contributors/analysis/testing/inverse-problem` entry. The new spatial panel-error,
  segregation-change and spatial regression operators use `/gpu-spatial-analysis`. Tensor-field
  street tracing and the road-extraction cost matrix use `/gpu-network`.

- Added `@luma-contributors/analysis/splat-analysis` for decoded 3D Gaussian scenes. It produces
  camera and survey rasters, point clouds and meshes, shape and neighbourhood measurements,
  simplified scenes, and ray-based visibility, LiDAR and solar products. See
  [Gaussian splat analysis](docs/api/splat-analysis.md) for the GPU ports and worked compositions.
- Analysis workflows in `@luma-contributors/kepler` (`modules/kepler/src/workflows/`): a serialisable
  step graph over the catalog operations with a planner, a runner whose step status is derived from
  content keys, table glue operations, templates, JSON and TypeScript export and assistant tools. The
  Kepler example gains an analysis workbench (node canvas, palette, inspector, side-panel tab) built
  on it; the example now depends on `@xyflow/react`.
- New packages: `@luma-contributors/analysis` (unreleased alpha), `@luma-contributors/lenses` and
  `@luma-contributors/kepler` (private until dataset licensing is resolved).
- Uses published luma.gl through public entry points only. The integration target, accepted peer
  range and unpublished alpha contract are recorded separately in [release-package.md](dev-docs/release-package.md).
  No luma.gl APIs are copied or forked; a few small pinned WGSL helpers are registered in
  `dev-docs/upstream-workarounds.md`. See `dev-docs/upstream-first-plan.md`.
- Targets published luma.gl `10.0.0` with peers `~10.0.0`, math.gl `5.0.5` and loaders.gl
  `5.0.3`. Consumers sharing math.gl must use its exported subpaths, such as
  `@math.gl/core/matrix`. Published grouped sums and means now use fixed-order two-pass
  reduction. The new addition order can change rounding, including zero/nonzero results after
  cancellation. For one group with three one-row Float32 chunks `[16777216]`, `[1]` and
  `[-16777216]`, the alpha.16 update order gives `0` and the 10.0.0 combine order gives `1`.
  Luma.gl's built-in command-operation lowerer resolves contributor ports. For tracing, instrument
  `createContributor` or inspect the lowering report by operation ID. In the HEALPix fixture,
  the report goes from four entries to three and `hp-keys-0-iteration-1` becomes `hp-keys-0`.
  Both versions schedule three commands.
- Fixed resident SQL kernels that read nonempty, word-aligned slices from the start of the backing
  buffer. Values, validity and other operands now use their own view offsets on that route. Queries
  that reference a non-word-aligned value or validity view fall back to DuckDB where supported.
- Fixed weighted rectangular Kepler grid keys that could place points on interior boundaries one
  cell below their count-route keys. Both routes now use the published grid coordinate formula.
- Fixed resident SQL `SELECT *` failing when nullable `x` and a column named `x-validity` shared
  a resource ID. Private gather IDs now let both columns be returned.
- Fixed Kepler column profiles that read strided padding as values. The GPU profile packs up to
  65,536 logical rows from a supported strided column. Larger strided profiles use the bounded CPU
  route where available.
- Exact resident GPU sorts for Float64, Int64 and Uint64 columns use one GPU SQL query with lower
  scratch requirements. At the published sort budget, the previous route first refused at
  2,080,769 source rows, which the SQL route can admit within device and registry limits.
- Fixed Kepler's attribute memory meter, which reported zero for a retained owned buffer under an
  external binding. The meter now counts the owned allocation once.
- Fixed computation records that inferred dependencies across disjoint texture subresources and
  missed attachment reads. They now track overlapping mip, layer and aspect ranges.
- Fixed lens snapshot staging that could leak after a failed compile or tap attachment. The
  staging buffer now gets released, and failed attachments leave capture names available.
- Fixed lens snapshots that misread packed graph views from the other module format. They now
  preserve the view's byte offset, shape and element type.
- Fixed crossfilter selection retries that hit duplicate nodes after a resource collision. A retry
  now reports the original resource collision.
- Fixed spatial-statistics parameter uploads that treated typed arrays from another realm as graph
  views. Those arrays now declare an upload.
- Fixed group-statistics and raster time-series uniforms that leaked when pipeline construction
  threw. Both builders now destroy the uniform on failure.
- Fixed raster iteration budgets that counted eight nodes per band conversion, which uses one.
  Walking cost now accepts up to 26,207 iterations (previously 26,196). Reconstruction now accepts
  up to 26,209 with two raw views, 26,208 with one band and 26,207 with two bands.
- Fixed computation records that dropped workloads without an operation name. They now retain
  nonzero numeric fields and any supplied variant. A command count alone leaves the invocation
  bound unknown.
- Point-cloud attribute component counts are now derived from the vertex format internally, so
  `vertex-list<float32x3>` gives 3 (it gave 1 for a JavaScript caller). No public API remains:
  `getPointCloudAttributeComponents` is no longer exported from `/pointcloud-analysis` (see the
  release quality pass below). Callers that need a format's component count use
  `getGPUVectorFormatInfo(format).components` from `@luma.gl/graph/gpu-data`.
- Kepler's GPU vector picking now honors deck.gl's disabled indices. IDs at or above `0xffffff`
  produce no hit, including `0x1000000`, which previously wrapped to row zero's RGB.
- `yarn check-upstream-first` now checks named imports of luma.gl declarations tagged `@internal`
  in the three packages' source and test trees and in `examples/deck` and `examples/splat`.
  It rejects new sites and stale baseline allowances. Use `--all` to list sites and
  `--update-internal-baseline` to prune allowances. Refresh fails when it finds new sites.
- Internal: reused published helpers and reduced redundant graph work and assembled shader text.
  Some contributors therefore declare fewer command nodes. An intermediate node that no longer
  exists cannot be named in a caller's `dependsOn` or in `GPUSnapshotTap.afterNode`; a graph that
  does so fails to compile with `depends on missing node`. Known cases: the network
  resilience `tour-minimum-copy-<n>`, `tour-rank-copy-<n>` and `depth-copy-<n>` stages, the
  travel-time percentile `publish-arrivals` stage of each departure, the native-label
  reprojection `sample-labels` copy, the repeated EVI texture gathers, the second class-break
  `keys` and `sort` stages when two methods share an input, and the group-statistics
  `gather-sorted-high` gather. Output views, surviving node IDs, resource IDs and results
  are unchanged.
- Fixed `GPUColorScale` and `GPUBivariateClassification` when `output.colors` is omitted: the colorize
  kernel declared palette, position or parameter bindings its counts-only body never read, so the
  dispatch failed WebGPU validation and `classCounts` stayed zero. Both GPU specs now compare
  output subsets against the full run.
- Analysis requires the `apache-arrow >=17.0.0` peer and ships licence texts plus a source notice
  inventory under `MIT AND Apache-2.0 AND BSD-3-Clause`. An offline packed-consumer checker verifies
  ESM/CommonJS exports, declaration targets, README links, notices and the documented CPU computation.
- Import paths moved from `@luma.gl/graph/*` analysis subpaths to `@luma-contributors/analysis/*`.
  `gpu-raster` analysis became `raster-analysis`, `gpu-dataframe` analysis became
  `dataframe-analysis`, `gpu-pointcloud` analysis became `pointcloud-analysis` and `geospatial` became
  `geospatial-analysis`. Base primitives such as `GPUSort`, `GPUScan`, `GPUGridIndex` and
  `GPUCrossfilter` now come from `@luma.gl/graph`.
- Capabilities dropped or regressed by depending on published luma.gl are listed in
  `dev-docs/upstream-workarounds.md`.
- Restored sparse resistance connectivity (`addSparseResistanceConnectivityRecipe`, EC03) on public
  luma.gl APIs: up to 1,048,576 vertices and 2,097,152 edges, Jacobi-preconditioned,
  Circuitscape-validated; adds node current maps.
- `yarn typecheck-tests` (`scripts/typecheck-tests.mjs`) partitions source/tests, example-backed specs
  and website-backed specs into separate TypeScript runs. In `test/kepler-compute-example-specs.json`,
  `excludedFromRuns` controls runtime exclusions, while `excludedFromTypecheck` controls example-backed
  typecheck exclusions; membership and reasons are explicit per file. These sets need not coincide.
  [release-package.md](dev-docs/release-package.md) gives a command that derives current counts directly
  from the manifest. This release note does not claim that the wide checks have passed.
- CI (`.github/workflows/test.yml`) also runs `yarn check-upstream-first`, `yarn typecheck-tests`, the
  showcase and explorer typechecks, and a `website` job (typecheck, catalog check, build).
- Kernel-audit cases for the 12 point-cloud and datum-grid contributors
  (`kernel-audit/cases-pointcloud-and-datum.ts`); only the four chunked spatial-weights contributors are
  still skipped.
- `GPUNetworkCentrality` exposes `estimatedCommandNodeCount` and its constructor rejects configurations
  above 32,768 command nodes instead of building a very large unrolled graph.
- Internal: the masked weak-components kernel moved from `gpu-network` to
  `analysis-core/kernels/masked-weak-components.ts`, shared by network statistics, network analytics
  columns and sparse resistance connectivity. No public API change.
- Math correctness review (2026-11-10 and 2026-11-11): fixes in the regression family, coverage
  validity, ring assembly, polygon triangulation, the Diggle test, the COLD monitor and others, each
  pinned against a reference library. Every number a caller can see change is listed in
  `dev-docs/findings.md#behaviour-changes`; the limits left are in
  [the numerical limits](dev-docs/roadmap.md#known-limits-recorded-by-finished-passes).
- Breaking, from the [contributor contract alignment](dev-docs/contributor-contract.md): the deprecated
  aliases are removed; `parameters` is required on walking cost and fractional coverage; there is one
  variable-length geometry output layout; the raster family follows the `mask` rule (about 40 classes
  renamed props, results unchanged); point-cloud rasters default to `'south'` rows; the k-means
  contributor is `GPUSpatialKMeans`.
- CPU twins and mixed CPU/GPU graphs: 125 contributors have an operation form
  (`GPU<Name>Operation`) for a published luma.gl `GPUGraph`, a float64 CPU twin
  (`CPU<Name>Operation`) over the same named values, and a `compute<Name>OnCPU` function usable
  without a graph. `GPUContributorOperation` (`analysis-core`) lowers a contributor into a `GPUGraph`.
  Rules are in section 14 of `dev-docs/contributor-contract.md`.
- luma.gl usage review ([2026-11-11 and 2026-11-12 evidence](dev-docs/findings.md#lumagl-10-usage-and-adoption)): 21 hand-written
  gather kernels, a flag total, a prefix sum and a high/low split now call the published
  `GPUUint32Gather`, `GPUGather`, `GPUFlagOffsets`, `GPUScan` and `fp64ify`, with equal results.
  `createWGSLKernelNode` takes `modules` and `defines` and assembles them with the published
  `WGSLShaderAssembler` (fp64 modules get the integer variant). 22 raster and terrain contributors
  declare the published `GPURasterHaloStage` contract.
- Changed values, from that review: `requiredHalo` is 2 for `GPUIsobands` when edges are produced
  (0 for classes only), at least 2 for `GPUTerrainDerivatives`, `GPUReliefShading` and the 3x3
  methods of `GPUTerrainCurvature` in the one-sided border mode, and the scaled support for
  `GPUTextureShading` with decimated levels. The former values did not cover what the kernels read.
  `GPUCubeLayoutTranspose` copies raw words, so NaN payloads survive.
- BL-PASS migrations: `GPUNetworkFacilityOptimization` and `GPUNetworkRationalAccess` move the
  packed `output.status` array to `output.summary`; named diagnostic `output.status` ports are
  separate. `GPUGroupConvexHull` and `GPUMinimumBounds` publish boolean `output.status.overflow`.
  Hull reason flags are `groupOverflow` and `vertexOverflow`; minimum bounds has `groupOverflow`.
- `GPURasterReprojection` requires `destroy()` after compiled-graph teardown, including same-CRS
  use. Raster patch metrics parameter buffers contain eight words. `GPUMarkedPointStatistics`
  uses the grid index by default; `searchStructure: 'brute-force'` keeps the reference route.
- SC/IMP scalability: chunk-capable contributors accept `GraphVectorView` inputs with packed
  defaults. `getAnalysisRequiredLimits` and `getAnalysisMaximumRowCount` expose adapter-aware
  sizing. `GPUNetworkPointRouting` defaults to `mode: 'scalable'`; `GPUNetworkFlow` selects its
  parallel solver above reference bounds or when a topology is supplied. `GPUNetworkStructure`
  defaults to `mode: 'auto'`. Reference modes retain their documented behavior and tie order.
- `createNetworkCentralityContinuation` runs bounded host-controlled batches with persistent
  state, allowing runs beyond `GPUNetworkCentrality`'s direct 1,024-round limit. Streaming embedding
  contributors support up to 1,024 dimensions; reference and covariance routes retain separate
  bounds. Fixed-linkage `GPURasterRegionGraph` supports Boruvka merging; D8 `GPUTerrainTiledFlow`
  uses bounded tile scratch and a boundary forest. S2 compaction, center covering and same-level
  outlines are available.
- `addVisibilityGraphRecipe` from `@luma-contributors/analysis/gpu-network` publishes CSR centrality
  metrics; its `gpu-spatial-analysis` counterpart returns CSR adjacency and degree only.
  `GPUGeographicallyWeightedRegression` reports automatic Gaussian-support truncation through
  `output.status.approximation`.
- Analysis experience (AX, `dev-docs/roadmap.md`):
  `@luma-contributors/analysis/gpu-spatial-analysis` exports a host-neutral vocabulary (twelve
  questions, data kinds, measurement levels, field roles, requirements settled as passed, failed or
  unknown, spacing statistics, data-derived default rules, class schemes, result sentences and
  cautions; `docs/api/gpu-spatial-analysis/analysis-experience.md`).
  `@luma-contributors/kepler` adds a dataset profile, hand-written descriptors for all 217 catalog
  bindings, applicability and suggestions, resolved defaults, result presentation and reports.
  All 28 curated analyses have registered bindings and synthetic samples: 16 have CPU paths and
  12 require WebGPU. Host forms and the workbench consume AX roles, defaults, applicability,
  templates and presentation. Browser journeys and latency gates remain open as recorded in the
  roadmap; registration does not qualify them. Existing binding defects and their status are in
  `dev-docs/findings.md#analysis-experience-model`.
- Website (Gridlight): 532 catalog entries, each with a live picture, and thirteen how-it-works
  pages. It can be built for a sub-path (`SITE_BASE_PATH`) and `yarn website-deploy` publishes it to
  GitHub Pages.
- Documentation moved from `docs/api-reference/experimental` to `docs/api`. Release notes from the
  luma.gl era are in git history (`dev-docs/archive/luma-era-release-notes.md` at `d9d56f0f`).

### Spatial perception sprint (2026-12-05)

- Added shared camera and frame records, 3D box fitting and transforms, point sampling, spatial
  relations, cross-view correspondence and visibility, and object trajectories. Added typed spatial
  queries, Molmo grounding JSON and perception metrics.
- Added native SmolVLM and Florence-2 inference for caller weights, shared decoding kernels and a
  byte-pair tokenizer. Text pointing accepts region scores, exemplar features or selected phrases.
- Added video tensor preparation, multi-rate scheduling, depth and object propagation, and metric
  scale alignment. Mapping additions cover depth unprojection, TSDF and ESDF, place recognition
  and pose-graph optimization. Multi-camera additions cover synchronization, rig calibration,
  object association and bird’s-eye-view fusion.
- Added Ask the Scene, Walkaround and Camera Rig replay examples, a shared weight cache, a
  perception-budget benchmark and an offline Molmo 3 reference runner. Central qualification,
  real-checkpoint comparisons and per-device measurements remain pending. See the
  [roadmap](dev-docs/roadmap.md#spatial-perception-parity-comparison-with-molmo-3-2026-12-05).

### Release quality pass (2026-12-01)

A review of the whole analysis library before the alpha, its fixes, and the lead decisions D1 to D11
(recorded in [findings](dev-docs/findings.md#decisions)). No compatibility aliases were added: every
old name below is removed, and every in-repo caller (kepler, lenses, examples, website) was migrated.
Serialized scenario IDs, lens capture names and catalog IDs are unchanged unless stated.

#### Breaking: renames

- **Iteration names (D6).** Decoded status `iterationLimit` → `iterationLimitReached` (datum-grid
  transform, point process, max-p regions, offset-curve components, standardized index,
  restricted-regime labels, change-of-support label). K-means embedding status
  `executedIterations` → `iterationCount`. Analysis-owned `maxIterations` and `maxRounds` names
  become `maximumIterations`; luma.gl props and WGSL names keep their upstream spelling, and
  `maximumSteps` stays where a step is different work (path length, dequeue steps).
- **Validity names (D7).** Nested `output.outputValidity` → `output.validity` on 20 terrain and raster
  contributors (geomorphons, simple local relief, multi-scale relief, local dominance, relief blend,
  terrain derivatives, curvature, raster sampling and others). Flat `outputValidity` stays only on flat
  signatures (spectral indices, the band-math adapter). `GPUScalarScaleProps.validity` →
  `GPUScalarScaleProps.mask`; `output.validity` is unchanged.
- **Statistic names (D8).** Statistic reduction outputs use singular names per row and counts named
  by population (`cellCount`, `validCount`, `rowCount`, `pointCount`, `count`). Other per-row count
  columns (`classCounts`, `vertexCounts`, `pairCounts`) and packed bundles
  (`GPUColumnProfileOutput.counts`, `GPUGlobalSpatialStatisticsOutput.counts`) keep their names.

  | Family | Old → new |
  | --- | --- |
  | Raster cell statistics, raster temporal | `counts` → `validCount` |
  | Raster zonal | `cellCounts`, `valueCounts` → `cellCount`, `validCount`; `sums`, `means`, `minimums`, `maximums`, `weightSums` → singular; `variances` → `sampleVariance`; `populationVariances` → `populationVariance`; `standardDeviations` → `standardDeviation` |
  | Fractional zonal distribution / statistics | `means`, `populationVariances`, `sampleVariances`, `weightSums`, `squaredWeightSums` → singular |
  | Point zonal | `counts` → `pointCount`; `valueCounts` → `validCount`; `sums`, `weightSums`, `means`, `minima`, `maxima`, `variances`, `standardDeviations` → singular |
  | `GPUCellTable`, cell pyramid | `counts` → `rowCount`; `sums` → `fixedPointSum`; `sumValues` → `sum`; `minimums`, `maximums` → singular |
  | Group statistics column | `counts` → `validCount`; `sums` → `fixedPointSum`; `sumValues` → `sum`; `means`, `minimums`, `maximums`, `variances`, `standardDeviations`, `medians`, `uniqueCounts` → singular; output `counts` → `rowCount` |
  | Temporal reduction, value cube, stop-value cube | `counts` → `validCount`; other plural reductions → singular |
  | `GPUHealpixCellAggregationOutput` | `counts`, `sums`, `minimums`, `maximums` → `rowCount`, `sum`, `minimum`, `maximum` |
  | Drive-time catchment `bands`; fleet dwell zone tables | `counts`, `sumValues`, `means`, `maximums` → `rowCount`, `sum`, `mean`, `maximum` |
- **Raster affine is authoritative (D9).** `GPUIsolinesSettings.extent`, `GPUIsobandsSettings.extent`
  (and the rings parameters) are removed. Isolines, isobands, rings, the CPU and GPU isoline
  operations and network isochrones place samples from the frame `grid.affine` passed to
  `getGPUIsolinesParameterValues` / `getGPUIsobandsParameterValues` (area versus point pixels,
  rotation and reflection). `GPU_ISOLINES_PARAMETER_LENGTH` and `GPU_ISOBANDS_PARAMETER_LENGTH` grew.
  Stop reversing rows before these calls. Isobands accept a singular affine only with
  `geometry: false`. `GPULineIntegralConvolution` settings `outputPlacement` is removed: the output
  grid affine places the output, and `getGPULineIntegralConvolutionParameterValues(settings, grid)`
  writes 16 words.
- `GPURedcapSingleLinkage`, its `Props`, `Output` and `Settings` types,
  `getGPURedcapSingleLinkageParameterValues` and the three `GPU_REDCAP_SINGLE_LINKAGE_*` constants →
  `GPUConstrainedSingleLinkageRegions…`, `getGPUConstrainedSingleLinkageRegionsParameterValues` and
  `GPU_CONSTRAINED_SINGLE_LINKAGE_REGIONS_*`. The catalog ID `redcap-single-linkage` is kept.
- `GPUKrigingOutput.status.uncertainCount` → `status.unresolvedCount`, also on the
  interpolation-diagnostics recipe `kriging` stage.
- Buffer selection operation input `inputs.distance` → `inputs.radius`.
  `computeBufferSelectionOnCPU` returns the exported `CPUBufferSelectionResult` (`distances` is
  `Float32Array`, the other fields `Uint32Array`); polygons are no longer part of `input.features`.
- `GPUTrajectoryKalman` and `GPUTrajectoryRestriction` (GPU, CPU and operation forms): `times` →
  `timestamps`, `offsets` → `trackOffsets`.
- `GPUAnalysisParameterComparison` `{whenParameter, equals}` → `{parameter, equals}`. Kepler workflow
  templates that use `whenParameter` are rejected.
- Raster `noDataPolicy: 'strict'` → `'propagate'` (reprojection, tile reprojection, focal pairs, rank
  filter, cell-statistics packers); `'strict'` throws naming the accepted values.
- Panel-error reader options gain a required `effects` (`'unit' | 'time' | 'twoWay'`) and optional
  `periodCount`; result `absorbedEntityCount` → `absorbedEffectCount`, and the result reports
  `effects`. The parameter count is `absorbedEffectCount + predictorCount + 1`.
- Rectangle clip `output.polygonFeatures.count` / `.requiredCount` →
  `output.polygonFeatures.status.count` / `.status.requiredCount`.
- `GPUEmpiricalBayesRates`, `GPUMultivariateLocalGeary`, `GPUEmergingHotSpots`: `output.count` →
  `output.includedCount`. Catalog status kind `'includedCount'` is new.
- Period comparison recipe `scratch.mask` → `output.comparison.mask`.
- `decodeGPUTrackSimilarityStatus` → `decodeGPUTrackSimilarityPairStatus`.
- Segregation decomposition provenance is `{source: 'generated', generator: 'philox', seed}` or
  `{source: 'supplied', swaps}`.
- `GPUPointBuffer.coordinateModels` is `['planar', 'spherical']`. 31 recipes drop
  `GPUSpatialJoinPrepared` from `recipeStages`; `addRasterZonalDistributionRecipe` lists
  `[GPUGroupStatistics]`.
- Lenses: `LadderCoordinator.pick(...)` returns `SelectionClause | undefined` (`undefined` when writer
  arbitration rejects the pick); `CoordinatorAction['kind']` gains `'resolution'`.

#### Breaking: removed public exports

Explicit export lists replace `export *` of implementation files in `/analysis-core` and every area
barrel (D5); barrels still re-export subdirectory `index` barrels. A pinned inventory
(`public-export-inventory.json`, 6,276 names) now fails on any unreviewed change. These 42 names left
the published entries; none has a replacement export:

- `/analysis-core`: `GPU_FITTING_GRADIENT_TILE_ROWS`, `GPU_FITTING_MINIBATCH_ORDER_SORT_NODE_ALLOWANCE`,
  `GRAPH_CHUNK_PARAMETER_SLOT_WORD_COUNT`, `getWGSLFloatLiteral`, `isRecordingWGSLKernelNodes` (use
  `recordWGSLKernelNodes` / `getWGSLKernelNodeRecord`).
- `/catalog` and `/gpu-spatial-analysis`: `GPU_ANALYSIS_HANDLE_OPERATORS`,
  `GPU_ANALYSIS_OPERATOR_EMPTY_KIND_EXCEPTIONS`, `GPUAnalysisOperatorEmptyKindException`,
  `GPU_ANALYSIS_OPERATOR_KIND_SUPPLEMENTS` (use `GPU_ANALYSIS_OPERATOR_KIND_RECORDS`),
  `GPU_ANALYSIS_SAMPLING_SEED`, `normalizeAnalysisLongitude`.
- `/gpu-spatial-analysis`: `GPU_CELL_FLOW_TOPOLOGY_MAXIMUM_PAIRS_PER_PASS`,
  `validatePolygonTriangulationScratch`, `GPU_POLYGON_TRIANGULATION_MONOTONE_BYTES_PER_VERTEX`,
  `validatePolygonTriangulationMonotoneCapacity` (use
  `getGPUPolygonTriangulationMonotoneMaximumVertexCount`), `getLogGammaOfHalfInteger`,
  `GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_GOLDEN_SECTION_DELTA`,
  `GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_MINIMUM_VARIANCE`, `getSpatialLogDeterminantWGSL`,
  `getSpatialMultiplierTotalWGSL`, `getSpatialMultiplierTraceWGSL`,
  `GPU_GTWR_INDEXED_COMMAND_NODE_ALLOWANCE`, `getGPUSpatialWeightsChunkDispatches`,
  `wrapGPUSpatialWeightsChunkBody`, `GPUSpatialWeightsChunkDispatch` (use
  `getGPUSpatialWeightsChunks`), `GPU_NEIGHBOR_SEARCH_BVH_OCCUPANCY_THRESHOLD`.
- `/computation-record`: `getGPUElementType`. `/gpu-network`: `getGPUEdgeBundlingFixedPointExponent`
  (read the contributor's resolved `fixedPointExponent`).
- `/gpu-terrain`: `TERRAIN_COREGISTRATION_COVARIANCE_TILE_SIZE`, `TERRAIN_TILED_MAXIMUM_INDEX_WORD_COUNT`.
- `/raster-analysis`: `getGPURasterDateAxisBinding`, `getGPURasterDateAxisDeclarations`,
  `resolveGPURasterIrregularDateAxis`, `validateGPURasterDateAxisGraph`,
  `RASTER_EMBEDDING_TRAINING_TILE_SIZE`.
- `/pointcloud-analysis`: `readPointCloudAttribute`, `writePointCloudAttribute`,
  `flattenPointCloudAttribute`, `getPointCloudAttributeComponents` (use luma.gl
  `getGPUVectorFormatInfo(format).components`), `GPU_POINT_CLOUD_NORMAL_SCALE_INDEX_NODE_ALLOWANCE`,
  `GPU_POINT_CLOUD_MAXIMUM_BRUTE_FORCE_WORK` (it said 2^32; the enforced limit is 2^27),
  `validatePointCloudGridParameters`.

Also removed: `GPU_GROUP_CONVEX_HULL_GROUP_OVERFLOW` and `GPU_GROUP_CONVEX_HULL_TOTAL_OVERFLOW` (read
`status.groupOverflow` / `status.vertexOverflow`), `GPU_COMPOSITE_SCORE_POWER_ITERATIONS`,
`MAXIMUM_GLOBAL_PERMUTATION_PAIR_BLOCK_COUNT` (use
`GPU_GLOBAL_PERMUTATION_TEST_MAXIMUM_PAIR_BLOCK_COUNT`), the type `CPUTrajectoryRestrictionGraphInput`
(use `CPUTrajectoryRestrictionInput`), and the public `layout` of `GPUCellAggregation` and
`GPUCellRollup` (family and resolution remain on `props`). New export:
`GPU_LINE_INTEGRAL_CONVOLUTION_MINIMUM_NORMALIZED_DETERMINANT`.

#### Breaking: changed defaults

- Space-time hot spots on an event lattice with no declared analysis mask default
  `occupiedCellsOnly` to `true`, as Esri's create-cube does (D1). Pass `false` to keep never-occupied
  cells; caller-defined locations and an explicit study-area mask keep their domain.
- `addTrackQualityRecipe` and the Kepler curated track-quality analysis default `speedOutlierMode` to
  `'point-centred'` (D2); `'step'` stays available, and an unknown mode throws.
- `GPUCellGeometry` H3 with an omitted `maximumVertexCount` stores 10 vertex pairs per cell (was 6).
  An explicit 6 still clips and reports the stored count.
- CPU spatial lag ML on a rejected stationarity candidate clears the coefficient table and fit
  summary (NaN except the row count), keeps defined diagnostics, and reports status 3 with
  `converged = 0`, as the GPU does (D3).
- Construction snapshots replace live caller references: `GPUPointBuffer.props` (and
  `props.spatialContext`), `GPUSpatialLag`, spherical convex contains and intersection,
  `GPUCubeLayoutTranspose`, `GPUVariableStandardization` and `GPUWideNumericScan` props are frozen
  at construction. GPU views stay borrowed; change radius through the `parameters` view.
- Computation records copy only the five declared adapter fields (`backend`, `variant`, `vendor`,
  `architecture`, `description`) and read identity fields once. Plain-input run IDs are unchanged.
- `GPUTerrainSpikeRepair` scratch is graph-owned; `destroy()` is kept and does nothing.

#### Breaking: new construction rejections

- **Writable status fields that are never written.** A destination is a luma.gl `Buffer`, a graph data
  or vector view, or a view-shaped object over GPU storage. A contributor rejects a destination on a
  status or output field it does not write, whether the field is own, inherited or non-enumerable, with
  a message naming the field path and the supported fields. Anything else on a status object (labels,
  plain objects, numbers, `ArrayBuffer` attachments, unsupported getters) is metadata and is never
  read. A field added while the record is captured is rejected only if it is a destination. This
  covers K-shortest paths, network analytics components, centrality continuation,
  kernel flow smoothing, map-matched edge volumes, network cost weights, terrain contours, spike
  repair, relief blend, tiled flow, `GPUGroupStatistics` (at every level, so pre-D8 names such as
  `sumValues` fail), key lookup, global spatial statistics, HEALPix aggregation, pycnophylactic
  interpolation, random points on line, Sinkhorn, line segmentize, smooth and great-circle arcs,
  empirical Bayes rates, rectangle clip, clock and closest-approach encounters, recursions, minimum
  clearance (only `candidateOverflow`), raster zonal statistics (`complete`), drive-time catchments,
  fleet dwell, drive-time snapping and isochrone statuses (`complete`), `GPUSpatialMarkov`,
  `GPUTransitionMatrix` (so the `GPURankMarkov` transition stage rejects `iterationLimitReached`),
  `GPURankMarkov` and `GPUTransitionDiagnostics` (`complete`, direct and named forms), period
  comparison status, space-time hot spots (`complete`), autocorrelation weights (no
  `iterationLimitReached`, `unresolvedCount` or `converged`) and analytic local statistics (only
  `invalidCount`, `overflow`, `candidateOverflow`). Restricted-regime regression accepts a fixed list
  of kernel-weight status keys; nonzero `inputIncomplete` marks the kernel invalid. `GPUTransitionMatrix`
  enables its diagnostics only when a supported diagnostic output is supplied.
- **Retired D8 names.** HEALPix aggregation (`counts`, `sums`, `minimums`, `maximums`), drive-time
  `bands` (`counts`, `sumValues`, `means`) and fleet dwell `table` (`counts`, `sumValues`, `means`,
  `maximums`) reject the retired names as own or inherited properties, including `undefined` values and
  getters; the message names the replacement. Period comparison scratch tables reject `counts`, `sums`,
  `fixedPointSums`, `sumValues`, `minimums` and `maximums` the same way.
- **Writable views that alias read-only inputs.** Construction rejects an output that shares a
  physical buffer range with an input read later in the same graph: terrain contours (draw record and
  count), grid generator masks, clock encounter bucket times, facility scenario and network catchment
  outputs against the matrix axis maps, period comparison scratch and outputs, fuzzy contiguity, and
  `GPUSpatialMarkov` outputs against any weights view (including status), closest-approach pair status
  writers against the outer `candidateOverflow` it reads in the same dispatch, fleet dwell writable
  destinations against each other and against caller inputs (by the bytes each strided row touches;
  adjacent words and interleaved strides are legal), and overlapping writable outputs in coverage simplification, great-circle arcs, line segmentize, vertex
  snap, clock encounters, the allocation adapter and building adjacency. Two luma.gl wrappers around one
  native `GPUBuffer` are not detected.
- **Scalar status shapes.** Compact output status scalars, HEALPix status, cell-table comparison
  status, `GPUGroupStatistics` table status, named network status views, line geometry status and
  outer chunked weights status must be exactly one `uint32` row. `GPUGroupStatistics` and HEALPix
  aggregation require `output.status.count` and `overflow`; cell-table comparison also requires
  `candidateOverflow`. Fleet dwell table columns must match the zone capacity. Closest approach requires
  `output.pairs.status` (`count`, `overflow`) and `output.status` (`entryOverflow`, `hitOverflow`), and
  every supplied closest-approach status scalar, recursion `candidateOverflow` and minimum-clearance
  `candidateOverflow` must be one `uint32` row.
- **Rectangle clip outputs.** Both modes require `output.status.count` and `output.status.overflow`;
  polygon feature publication requires `sourceRows`, `status` and `status.count`. Output
  `lineOffsets` and polygon input `featureOffsets` and `polygonOffsets` need a terminal row (zero lines
  with one terminal row stay valid; `ringOffsets` needs at least two rows).
- **Line integral convolution.** `grid.affine` whose packed float32 normalized determinant
  `|ae - bd| / (|ae| + |bd|)` is below `GPU_LINE_INTEGRAL_CONVOLUTION_MINIMUM_NORMALIZED_DETERMINANT`
  (2^-12) is rejected by the constructor and the packer. Such affines were accepted and computed
  wrongly on Metal.
- **Raster capture geometry.** `shape` must be two non-negative safe integers, `origin` two finite
  numbers, `cellSize` finite and positive, `rowDirection` `north` or `south`, `coordinateModel`
  `geographic`, `projected` or `unknown`, and `unit` a string; checked at capture, save, load and
  placement. `GPUDatumGridTransform` grid `origin` and `spacing` need exactly two components.
- **Numeric packers.** Values that encode to float32 zero or infinity are rejected before writing:
  relief bounds, FTLE `integrationTime`, walking-cost GRASS coefficients, coverage validity, vertex
  snap tolerance, weights algebra `selfWeight`, solar sun-table steps. Sparse arrays are rejected in
  ICP `initialTransform`, forest-score and coregionalization packers. Vecchia `maximumEvaluations` is
  an integer from 1 (default 200).
- **Other limits.** Network cost weights accept at most 16,777,214 weights rows; terrain solar
  irradiance rejects outputs sharing a texture mip or layer and more than 32,768 command nodes;
  raster zonal statistics reject completeness publication above 32,768 commands;
  `GPUZoneEvents.leafCapacity` must cover the edge count; `GPUMinimumClearance` requires
  `output.status.candidateOverflow` below full capacity; `GPUMapMatchedEdgeVolumes` requires
  `output.transitions.status.candidateOverflow` and rejects a `complete` certificate on its traversal
  input; `GPUSpatialMarkov` and `GPUSpatialLag` reject `requiredCount` without overflow evidence and
  status views from another graph; rollups reject `family: 's2'`.
- Network centrality continuation construction that fails and then fails to clean up throws an
  `AggregateError` carrying `retryCleanup()`.

#### Behaviour changes on ordinary inputs

Everything else changed only at extreme magnitudes; ordinary result words were compared old against
new and are identical. Several extreme-magnitude redesigns (the GWR nonstationarity finish arithmetic, kriging support
centroids, the fractional zonal mean, the symlog colour path, closest approach, recursion and
rectangle clip crossings) were reverted to the previous arithmetic before release; their cases are
roadmap rows under "Post-alpha extreme-magnitude numerics".

- Geographic `GPUPointBuffer` rings above 10 km follow the spherical destination: at most 2.3 m error
  to 5,000 km, where vertices fell up to 22 km short at 1,500 km. Rings up to 10 km are bit-identical.
- Stream network reach lengths are summed as a tree, so their last bits change.
- Solar irradiance results that span several chunks change in their last bits (chunk identity fix).
- Raster zonal geographic sample variance (the pair path) changes in badly conditioned zones only.
- Trajectory split counts only whole retained segments (capacities `(2, 6)` and `(3, 3)` on three
  two-row segments give offsets `[0,2,4]` and `[0,2]`, `requiredCount` 3, `overflow` 1).
- Polygons whose Earcut search failed only because a float32 diagonal midpoint rounded now triangulate
  in the first pass; a batch neighbour may take a different valid route.
- `every-row-has-a-neighbor` returns `unknown` for a point profile with `vertexCount` and no
  `weights`; neighbour requirements use the selected weights and retained rows.
- The facility scenario recipe accepts a structured `matrix` (`GPUNetworkCostMatrix`,
  `'target-to-start'`) and reports `complete` and `unknownDemand`; `uncoveredDemand` now counts
  confirmed uncovered demand only.
- `GPUKeyLookup` consumes `rightTable.status.complete`; an incomplete certificate yields `complete = 0`.
- CPU constrained Delaunay enforces `maximumFlips` per polygon; omitted runs to completion.
- Local RBF and kriging publish status 1 for a malformed CSR row instead of predicting from padding.
- Foreign-realm (iframe, `vm`) and null-prototype props and status objects are accepted where plain
  objects are.
- Website `snapshot-runs.mjs` and `verify-runs.mjs` fail a run with pending work at the 400-frame
  deadline (LUM-34); Kepler `GPUKeplerTableInspector.readRows` admits reads against the readback
  budget before any transfer.

#### Fixed

About 400 findings were fixed; these are the ones a caller is most likely to have met.

- **Core and records:** raster captures that moved on save and load (prototype `origin` getters),
  records hashing a different field set from the one stored, capture serializers dropping prototype
  `values`, stateful regular expressions in pipeline keys, pipeline keys formed before luma.gl
  defaults, `GPUParameterBuffer` leaking its buffer when upload and cleanup both failed.
- **Regression:** MGWR variance at the float32 overflow midpoint published as `FLT_MAX` with status 0
  (now `Infinity`, status 2); MGWR `output.fitted` read after construction; panel-error rank
  certificate and parameter count; GTWR and MGTWR at extreme coordinates; lag impacts overflow and
  small-rho cancellation; GWR nonstationarity failed-refit count.
- **Joins, weights, interpolation:** DE-9IM degeneracy at extreme edge lengths; normalized lag at
  2^±80; nearest-feature weights overflow; local RBF and kriging reading CSR padding; kriging exact
  hits under a known mean; Vecchia budget and conditioning distances; IDW,
  focal and modified Shepard scaling; space-time hot spot status.
- **Network:** capacitated p-median capacity checked exactly; saturated CSR prefixes; matched
  transitions losing traversal loss; smoothing and tiled flow dropping `complete`; closeness and
  smoothing overflow; centrality destructor leak; facility recipe reporting unknown demand as
  uncovered.
- **Terrain and raster:** contour overflow overwriting the draw record; CPU breach output; solar
  outputs on one texel; vertical-shift median, wetness, stream power and relief at extremes; remap
  translation; zonal statistics with two positive weights; reprojection import leak and retry; Welch
  units; geometric median final step; FTLE stretch; fractional zonal variance at extreme magnitudes.
- **Dataframe, point cloud, splat:** wide numeric scan lifecycle; classification fixes (the symlog
  colour path is unchanged); column-profile standard deviation underflow; group statistics validating one read and
  capturing another; ICP candidate selection and distance ties; M3C2 variance overflow and negative
  zero; point-cloud height and ground finiteness; splat statistics over retained eligible rows (D4);
  splat cross-section cancellation.
- **Spatial:** 2SFCA and 3SFCA dropping overflowing ratios; random points on line dropping tiny lines;
  spherical convex validation of doubled traversals; hex grid infinite centres; Rose statistics on
  Metal; minimum clearance; LOF and neighbourhood summary sums; rectangle clip line emission past
  capacity; cross-correlation
  depending on the series offset; AOA tiny predictors; failed NNDM designs now write zero radii.
- **Kepler and lenses:** General G negative-value diagnostic (`general-g-negative-values`); zonal
  distribution overlap reported as `summary.overlapRule = 'lowest-row'`; inspector readback budget,
  histogram validation and queued statistics requests; selection resolution changes emit an event;
  formula-card chips link the writer of the shown value; the kepler-compute group-statistics adapter
  reads the D8 ports.
- **Examples and website:** the showcase habitat-connectivity scene (copy of a storage-only transient);
  track-quality and hot-spot run readouts; text runs that settled before their font atlas loaded.

### Breaking changes before the alpha (maintainer decisions 2026-12-01)

- Local conditional permutation tests (and Quantile LISA, LOSH and recipes built on them):
  `status.complete = 1` now certifies that every row the design makes eligible was tested in a
  nonempty, failure-free analysis. Rows untested by design (kept islands, rows without a surviving
  neighbour, zero observed joins, a genuinely constant population, rows that cannot draw enough
  distinct others) no longer clear it; request the new optional one-row `status.ineligibleCount` to
  count them. Weights loss, invalid settings, `maximumNeighbors` overflow, rejected values and
  arithmetic failures still clear `complete`. The global test refuses `ineligibleCount`. Read
  `output.tested` (Quantile LISA) for individual rows.
- Derived spatial weights reserve `candidateOverflow` for intermediate and inherited capacity loss,
  reversing the decision of 2026-11-20 (CPL-03). Packed and chunked algebra, transforms and transpose
  publish `outputWeights.status.complete` when any input (root or chunk) supplies a certificate; read
  it to detect incomplete weights. The optional caller-owned one-row `output.status.inputIncomplete`
  identifies a zero input certificate on the current submission. Direct CPU algebra provides the same
  distinction. Map colouring and space-time routes without certificate support refuse a supplied
  `complete` certificate. Named CPU and GPU Mantel operations refuse any supplied `complete`
  graph-value name at construction. Direct `computeMantelTestOnCPU` calls suppress inference when
  either capacity flag is nonzero or a supplied certificate has `complete[0] === 0`.
- **Construction props and destination checks (DR-06).** Migrated contributors expose readonly
  `.props` projections of their captured construction fields. Set options such as `sumScale`
  before construction. Assigning `lookup.props.sumScale` on a `GPUKeyLookup` is now a TypeScript
  error. Request only the status destinations the producer writes. Nearest-feature weights and
  spatial predicate join reject `output.status.complete` and `output.status.unresolvedCount`.
  Spatial regression and space-time hot spots reject destinations that alias input `neighborCounts`.
  Spatial regression validates `weights.status.unresolvedCount` as a one-row scalar. Near-repeat
  Knox rejects unsupported `complete` certificates and checks `unresolvedCount` against its scalar
  layout. Neighbor search validates supplied output metadata, including `information.rowCount`,
  against the output layout.
- Gaussian splats: projection-precision culls are no longer reported as capacity loss.
  `GPUSplatFrame` `status.overflow` and Depth/Coverage `status.candidateOverflow` now report capacity
  only; the new `status.precisionCullCount` (an optional caller destination, always present on the
  readable ports and required on hand-built `GPUSplatFramePort` and fusion observation status maps)
  counts projections culled for precision. TSDF fusion rejects an observation with either cause,
  keeps `candidateOverflow` capacity-only and reports the precision count on request; mesh
  extraction forwards it and clears `complete`. Other frame consumers keep a combined loss word.
  Pass the Coverage instance's readable `status` (not its `output.status`) as fusion `weightStatus`.
- **Package entry points.** The catalog moves from `@luma-contributors/analysis/gpu-spatial-analysis/ontology`
  to `@luma-contributors/analysis/catalog`; the old subpath is removed, not aliased. The package root
  no longer re-exports `computation-record` (import the recorder from
  `@luma-contributors/analysis/computation-record`); it now exports the catalog lookup functions
  `searchGPUAnalysisTasks`, `queryGPUAnalysisOperators`, `getGPUAnalysisOperator` and
  `getGPUAnalysisOperatorForms` with their argument and result types.
- **Contributor operations.** Removed `GPU_CONTRIBUTOR_OPERATION_LOWERING` and
  `GPU_CONTRIBUTOR_OPERATION_TYPE`. Add contributor operations to `GPUGraph` and compile it with the
  built-in command-operation lowerer.
- **Documentation routes.** Removed the five compatibility pages for home ranges, network time
  geography, origin-destination flows, map-matched edge volumes and Lagrangian diagnostics, and the
  ten link-only pointer pages under `modules/analysis/docs`; the API catalog links to the canonical
  guides.
- **Removed-prop diagnostics and unchecked input reads.** Constructors, packers and operation forms
  no longer carry "x was removed; use y" checks for retired prop, option and output names (TypeScript
  rejects them; plain JavaScript callers no longer get a migration message). Kepler rejects
  undeclared topology cost and one-way settings as unknown parameters instead of discarding them, and
  catalog parameter `aliasFor` resolution is removed. Contributor operations must read input ports
  with a format (`getView(port, format)` or a readonly tuple); the one-argument `getView(port)` reads
  output ports only.
- **Renamed (DR-13).**
  - Splat frame and ray-grid ports: `pairRows` → `sceneRows` (one value per candidate slot, indexing
    scene rows), with `pairRowsOffset` and byte-length helpers to match.
  - `GPUSplatToMesh` output `sourceCells` → `extractionCellIndices` (one value per triangle, indexing
    extraction cells).
  - Splat depth descriptors: `port.<product>.statistic` is now the hyphenated
    `GPUSplatDepthStatistic` value (`'expected'`, `'median'`, `'first-surface'`, `'maximum-weight'`),
    shared with raycast `hitMode`; `GPUSplatRaycastHitMode` is removed and `GPUSplatToDSMSurface` is
    `GPUSplatDepthStatistic | 'last-surface'`. Product keys (`firstSurface`, ...) are unchanged.
  - `GPUSplatDensitySettings.k`, `GPUSplatOutlierDetectionSettings.k` and
    `GPUSpatialWeightsProvenance.k` → `neighborCount`.
  - `GPU_JACQUEZ_MAXIMUM_K` → `GPU_JACQUEZ_MAXIMUM_NEIGHBOR_COUNT`.
  - Capture geometry kind `'polygons'` → `'single-ring-polygons'` (each row is one closed, filled
    ring; no shell-to-hole relationship). Committed lens records still need recapture with the new kind.

### Breaking changes before the alpha (design review 2026-11-30)

- **Spatial (`gpu-spatial-analysis`)**
  - Rectangle clip `getPolygonOutput().sourceIds` → `getPolygonOutput().sourceFeatureRows`.
  - Line split and line clip by polygon `pieces.sourceIds` → `pieces.sourceFeatureIds` for optional caller identities. Supply `pieces.sourceFeatureRows` for required input feature rows.
  - Segment ring assembly, cell set outline and coverage dissolve `output.polygons.sourceIds` → `output.polygons.shellGroups`.
- **Network (`gpu-network`)**
  - Network noding `pieces.sourceIds` → `pieces.sourceFeatureIds` for optional caller identities. Supply `pieces.sourceFeatureRows` for required input feature rows.
  - `GPUNetworkCostMatrix` and `addNetworkDisruptionRecipe` search `{topology, nodedTopology}` → `{nodedTopology}` for a noding result or `{topology}` for an exact-size CSR.
  - `GPUMapMatching.routeTable.costLimit` → `routeTable.builtCostLimit`. The named graph operation input keeps its `costLimit` spelling.
  - Network isochrone and drive-time catchment ring outputs `polygons.sourceIds` → `polygons.shellGroups`.
- **Raster (`raster-analysis`)**
  - Isoband rings `output.polygons.sourceIds` → `output.polygons.shellGroups`.
- **Splat (`splat-analysis`)**
  - `GPUSplatClusteringOutput.compactLabels` → `denseLabels`. Allocate one uint32 per scene row. Labels are dense ranks in canonical-label order, with `0xffffffff` for noise.
  - `GPUSplatRaycastProps`' mixed ray input shape → `directions` for the default or explicit `origin-direction` form, or `targets` for `segment-endpoints`.
  - `GPUSplatDepthOutput` with all raster products optional → at least one of `expected`, `median`, `firstSurface` or `maximumWeight` alongside `status`. A statically selected product has a required descriptor on `GPUSplatDepth.port`.
  - `validateSplatCamera` → validate through the camera builders or `getGPUSplatCameraParameterValues`.
  - `validateSplatNeighborsPort` → construct a consumer such as `GPUSplatOverlap`.
    `validateSplatRayGridPort` → use `GPUSplatRayGrid.port` or construct a consumer such as `GPUSplatRaycast`.
    `validateSplatVoxelGrid` → check a grid before allocation with `getGPUSplatToVoxelGridParameterValues({}, grid)`, or construct a contributor such as `GPUSplatToVoxelGrid` or `GPUSplatToMesh`.
  - `validateSplatRasterGrid` → validate through `getRasterGridAffineFromSplatGrid`.
  - `validateSplatImageSize` → use `GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS` for image-size preflight.
- **Core (`analysis-core`)**
  - `GPUContributorOperation` now extends the published luma.gl `GPUCommandOperation`. Its read-only `contract` returns a fresh object on each read and the compiler uses inherited lowering. Subclasses that extended the contract getter now need an upstream extension hook.
- **Catalog (`gpu-spatial-analysis/ontology`)**
  - `coverage-movement` → `trajectory-estimation-and-search`.
  - `coverage-geometry-refinement` → `geometry-normalization-and-refinement`.
  - `coverage-global-coordinates` → `spherical-geometry-and-s2-cells`.
  - `coverage-local-prediction` → `local-prediction-and-simulation`.
  - `coverage-statistical-contracts` → `spatial-inference-and-validation`.
  - `coverage-point-processes` → `point-process-inference-and-sampling`.
  - `coverage-urban-morphology` → `building-and-street-analysis`.
  - `coverage-landscape-ecology` → `landscape-ecology-and-connectivity`.
  - `expansion-local-variability` → `local-dispersion-and-association`.
  - `expansion-regression` → `local-panel-and-regime-regression`.
  - `expansion-footprints` → `alpha-shapes-and-constrained-meshes`.
  - `expansion-h3-identities` → `h3-edge-and-vertex-identities`.
  - `expansion-facility-allocation` → `bounded-facility-allocation`.
  - `expansion-workflows` → `geospatial-comparison-and-preparation`.

### Changed (design review 2026-11-30)

- Local permutation inference now uses `overflow` for the test's neighbor capacity. Both
  `GPULocalPermutationTest` and `GPUGlobalPermutationTest` use
  `weightsOverflow` and `candidateOverflow` for inherited weights loss, `invalidInput` for
  invalid resident draws or an invalid local cutoff, `invalidCount` for rejected Getis–Ord values
  and `complete` to certify the tested population. Local `overflow` remains required. The global
  test clears its optional `overflow` destination.
  Both reject unknown status keys and require exactly one packed uint32 word per status view.
  Quantile LISA and LOSH residual inference reject unknown status destinations, and permutation
  recipe stages and Kepler adapters carry the separate causes.
- `GPUSplatTSDFFusion` requires one-word uint32 destinations for `invalidParameters` and
  `complete`. Invalid live settings skip reset and integration, preserving both voxel fields.
  `candidateOverflow` forwards upstream raster loss flags, which can also include projection
  culls from the frame. `complete` certifies the submission and is clear when supplied upstream
  completeness is zero.
- `GPUSplatToMesh` reports triangle capacity in `overflow` and inherited field capacity loss
  in `candidateOverflow`. Supply the corresponding `approximation`, `unresolvedCount` and
  `complete` destinations when passing those field diagnostics.
- `describeGPUSpatialWeights` retains inherited status views by identity when a description
  omits them or supplies `undefined`. It refuses replacement views and independent new loss
  evidence paired with an inherited `complete` certificate. Packed and chunked weights
  algebra and island attachment reject unsupported stopping evidence. Named weights algebra
  operations accept only `overflow` and `candidateOverflow` in operand status. Chunked transpose
  reports inherited incompleteness in aggregate `candidateOverflow` and retains the original
  `complete` view only on packed destinations without child loss evidence.
- Column quantiles, variogram model fit, network time routing, network travel-time percentiles,
  terrain flow distance, terrain stream order and points-in-polygons choropleth graph forms reject
  unknown output keys at construction. Terrain stream order also rejects unknown nested status
  keys. The paired GPU forms for column quantiles, variogram model fit, inequality, time routing,
  percentiles and flow distance check resolved input formats. Packed point join adapters check
  position, hierarchy offset and ID formats and report the exact missing hierarchy field.
- Neighborhood summary graph forms infer `float32` or `uint32` when `valuesFormat` is
  omitted. Both forms enforce an explicit format. Local-frame projection checks
  `positionsFormat` on both forms and captures the frame and graph props at construction.
- Ensemble scores and inequality graph forms capture output selection and capacity settings.
  Flow distance and stream order use their captured grid and port settings. CPU population support
  alignment uses the captured `targetCount`. Network Louvain uses the same level and iteration
  budgets for the objective trace and execution, defaulting to eight levels and sixteen iterations.
  Network coarsening reads the output map once and retains optional partition provenance.
- `GPUTerrainDerivatives` captures its border mode, grid, band and outputs at construction.
  `GPURasterTexture` captures its grid and window and uses the captured level count for its bins.
  Packed `GPURasterHANTS` and `GPURasterCOLDMonitor` retain validated dimensions and views.
  `GPUPointCloudFeatures` captures its viewpoint, `GPUPointCloudNeighborhoods` captures the
  grid and support bounds, and `GPUDatumGridTransform` validates the datum-grid records it captures.
- `getGPURasterConditionalParameterValues` and `getGPURasterArithmeticParameterValues`
  reject inherited operation keys such as `toString`. `getGPUAffineTransformParameterValues`
  and `getGPUClassBreaksParameterValues` reject float32 overflow before writing to the target.
  `getGPUPointCloudGroundParameterValues` requires 1 to 32 strictly increasing integer radii
  of 1 to 32 cells. `GPUPointCloudGroundProps` permits omission of the literal thresholds
  when a resident `parameters` view supplies them.
- `getGPUNetworkSnappingMaximumCandidateEdgeCount` accounts for power-of-two leaf rounding.
  A 192 MiB bounds binding fits 8,388,608 edges. Great-circle snapping has a separate packed
  traversal-table limit.
- `createNetworkCentralityContinuation` releases its command encoder after a failed submission.
  A duplicate node rejected by `GPUComputationRecorder.addNode` leaves the recorded annotations
  and resources intact.
- Contributor operation ports require exactly one chunk. A single strided chunk passes through
  to contributor validation. The standard and uniform-backed chunk kernel builders capture
  descriptors at declaration and publish kernel metadata for graph inspection. An explicit
  `workgroupSize` above a positive reported device limit is refused at declaration.
- Shared network topology validation reports invalid fields through `AnalysisValidationError`
  with `path`, `received` and `expected`. Packed-view layout errors include the actual view
  format, byte offset, byte stride and row byte length.
- The catalog reclassifies 291 unaudited `scale` records as `unknown` and uses `unspecified`
  for operator cardinality or coordinates inferred solely from family metadata.
  `GPUClassBreaks` is bounded by the configured class capacity. Catalog facts now include the
  conditional scene input of `GPUSplatDepthVariance`, fitting-helper attributes, ring shell
  groups, the integer64 GPU oracle and the required `evidence` in `computeMaxPRegionsOnCPU`.
  Kind supplements prefer qualified identities. Ambiguous unqualified annotations, kinds and
  question overrides are rejected.
- Website catalog cards correct alternative-route vertex counts, the unclamped NDWI and NBR
  defaults, point-cloud height sampling modes and the voxel-to-mesh data facets. The qualified
  Markdown catalog takes precedence when selecting a reference page. Inventory output includes
  `outputsExtracted` to distinguish an empty output list from an unresolved one.
- The drive-time catchment Showcase reports an incomplete search when it exhausts its iteration
  budget. Its snippet checker validates imports against the declared package exports.
- The Mantel guide describes float64 exceedance counts and sequential stopping before result
  rounding. The HDBSCAN lens formula binds cluster stability to `wgsl:stability` in the
  production selection-candidates node.

### Added (design review 2026-11-30)

- `GPUNetworkCostTable.outputTable` publishes a `GPUNetworkCostTableResult` when the build
  supplies both the cutoff and completeness destinations. Pass it directly as
  `GPUMapMatching.routeTable` or as `mapMatching.routeTable` in `addTrackQualityRecipe`.
  The matcher falls back to bounded A* when the completeness word is absent or zero.
- `GPUPointCloudNeighborhoods.outputNeighbors` publishes fixed-stride lists with source
  positions, capacity, search radius, status and query order. Splat consumers can take the result
  in implicit source-row order. `getGPUSplatDensityParameterValues` accepts `radius: 'neighbors'`
  to use the producer's radius, including resident parameter updates.
- `makeGPURasterBand` returns typed optional `verticalDatum` metadata and construction snapshots
  preserve it. With `elevationRaster`, `GPUSplatToDSM.outputElevation` and
  `GPUPointCloudSurfaces.outputElevation` pair a borrowed raster band and its grid with datum
  and loss evidence. Point-cloud surfaces require a fixed grid for the raster handoff.
- `getGPUSplatFrameCapacityPlan` reports worst-case pair demand, a recommended starting capacity
  and the logical output and scratch binding sizes before allocation.
- The spatial entry exports `CPUMaximumInscribedCircleOperationProps`,
  `GPUOrdinaryLeastSquaresReadbackInput`, `GPUSpatialTwoStageLeastSquaresReadbackInput` and
  `GPUSpatialErrorGMReadbackInput` by name.
- `getGPUAnalysisOperatorForms` looks up authored form and recipe facts by qualified identity.
  Catalog operators expose `cpuTwin` with qualified `operation` and `compute` names, or
  `'none'`. Website inventory identifies graph forms by class and operator pages list the
  available imports.
- `getGPUAnalysisPortSuccessors` reports matched ports, required companion inputs and unresolved
  conditions for the audited splat reconstruction chain. It returns `not-audited` for qualified
  identities outside that chain. Website Next Steps uses the audit for frame, depth, coverage,
  TSDF fusion and mesh.
- The contributor-contract checker caches per-file findings on repeat runs and provides
  `--no-cache` to recompute them. The [developer source map](dev-docs/source-map.md) links
  public exports to their defining files, specs and API references.

### Breaking changes (library review 2026-11-17)

- **Core contracts and status ports**
  - Compact outputs (`GPUCompactOutput`, `createPublishNode`, pair, region, flow, zone, encounter,
    sampled-point and network-path outputs): `status.overflow` now means final output capacity only.
    Loss before the final stage (BVH leaves, scratch, per-track or candidate limits) is reported in
    the new optional `status.candidateOverflow`; `requiredCount` counts accepted final-stage rows
    and is a lower bound after candidate loss. `PublishNodeProps` and `GPUPairGatherProps` gain
    `candidateOverflowSources`. A destination you request is rewritten on every submission.
  - Where a producer can lose candidates, `output.status.candidateOverflow` is now required (cell
    comparison and rollup, `GPUIsobandRings` `edgeOverflow`, volume outputs of map matching, which
    replaces `output.truncated`, and nested consumers of the two compact-pair producers).
  - Weights ports: `weights.status.candidateOverflow` is now read by local and global Moran,
    hot-spot, local Geary, Ward, SKATER, the minimum spanning forest, REDCAP, panel and diagnostic
    operations. A nonzero value suppresses
    statistics, p-values and labels (`NaN`, `0xffffffff` or zero as documented) exactly as
    `overflow` does. `GPUSpatialAutocorrelationStatusPort` and `GPUGlobalSpatialStatisticsOutput`
    gain `candidateOverflow` and `status`.
  - `GPUNearestFeatureWeights` gains `neighborStatus` and publishes upstream loss on
    `output.status.candidateOverflow`; its own `overflow` is final CSR capacity only.
  - Peak and streamline constants: `GPU_PROFILE_PEAKS_OVERFLOW_UNCONVERGED` and
    `GPU_STREAMLINES_OVERFLOW_UNCONVERGED` removed; use `GPU_PROFILE_PEAKS_CANDIDATE_UNCONVERGED`
    and `GPU_STREAMLINES_CANDIDATE_UNCONVERGED` (value 1).
  - CPU twins now honour explicit iteration, search and capacity budgets instead of ignoring them
    (network reachability, K-shortest paths, flow, cost table, point routing, structure, MGWR, panel
    lag, variogram fit, Ward, AZP, scan location-allocation, raster reconstruction and hole fill,
    offset-curve components, staypoints, track similarity). Exhausting an explicit budget publishes
    the incumbent with `converged = 0` or `iterationLimitReached = 1`. Omitted budgets keep their
    previous behaviour except where a default is documented (for example `maximumPathLength`,
    which now binds with default 1024).
  - `getGPUAnalysisOperator(identity)` takes a string or `GPUAnalysisOperatorIdentity`
    (`{package, exportName}`); an ambiguous bare name now throws. `findGPUAnalysisOperatorPaths`
    and `getGPUAnalysisNextOperators` return qualified identities. Descriptor types are readonly
    and catalog records are frozen. `GPUAnalysisOperator.status` may be `'unknown'`, and
    `GPUAnalysisTier` and `GPUSpatialAnalysisReadback` gain `'unknown'`.
  - Construction snapshots: props and port maps of the core producers, triangulation, coregionalization
    fit, panel operations and many contributors are captured at construction; later mutation of the
    caller's object no longer changes bindings, shapes or schedules. Prepared handles use
    `Parameters = unknown` in place of `any`.
  - Removed public switches, now internal: `extraCounts` (cell aggregation and rollup),
    `forceSequentialRepeatRemoval`, `batchReplicates` (scan statistics), `sampleIndexChunkQueryCount`,
    `fittedScale` and public `getCommandNodes` options of generalized GWR, `rowStart` of spatial
    lag, `separateStatusDispatches` of `GPUNetworkCentrality`; `validateBindings` of centrality and
    cell aggregation is private.
  - `GPUForestInferenceProps`: `features` and `rasterStack` are mutually exclusive source arms;
    `featureLayout` belongs to the `features` arm.
  - `GPUParameterBuffer` initial values and `write` require the array kind that matches the format
    (`GPUParameterValues<Format>`). Spatial parameter schemas reject values that overflow float32.
    `createFillNode` fills every scalar component of a vector view by default.
  - `sliceGraphChunkGroupView` rejects ranges outside the parent view and strided parents.
  - `getGPUSpatialFrameContextUnits` returns `undefined` for kilometre frames (the unit stays in
    `frame.unit`).
  - `GPUComputationResource.ownership` gains `'unknown'` (the default for unannotated resources)
    and `bytesKind`. `getGPUComputationRunId` hashes more inputs, so default run IDs change.
    Records, metrics and captures carry an `executionId` that must match.
  - `makeDecimal128WordVectors` takes `Vector<Decimal>` and returns `{words, validity?, destroy()}`;
    `unusedValidity` is gone. Decimal preparation under exact or zero-budget policies now rejects any
    loss of the original value.
  - `getTimestampCalendarMilliseconds` and the calendar kernels floor negative sub-millisecond
    instants; `getPointCloudLocalOrigin` ignores non-finite points and rejects partial triples.
  - `GPU_MINIMUM_SPANNING_TREE_STATUS.length` 1 → 2: word 1 is `candidateOverflow` (either upstream
    loss cause, 0 or 1); `invalidCount` stays at word 0. MST `output.status` and SKATER `treeStatus`
    need two words.
  - `SkaterRegionsOperationProps.weights.status` and `CPUSkaterRegionsInput.status` accept optional
    `overflow` and `candidateOverflow`; a nonzero flag, or a lost forest word, suppresses labels
    (`0xffffffff`), count (0), cut IDs and gains (`NaN`). REDCAP and the minimum spanning forest accept
    weights that carry status ports.
  - Recipes: every `add...Recipe` function in the spatial and network recipe indexes prepares its
    whole declaration on a separate graph first; a rejected configuration, alias, device-limit or
    contributor-expansion failure leaves the caller graph and its resources unchanged. Consumed
    configuration records returned as metadata are captured copies, not the caller's object. Parameter
    uploads happen after all stages schedule. Validation order can change (glue and device-limit errors
    may precede contributor expansion).
  - Rate-cluster recipe rejects palettes shorter than `GPU_RATE_CLUSTER_MAP_PALETTE_LENGTH` (5), short
    logical colour or quadrant views and aliased independent outputs; the raster zonal recipe rejects
    aliases against its raw inputs.
  - `RateClusterReadback` (kepler curated rate-cluster binding) requires `weightsCandidateOverflow`; a
    failed current readback no longer leaves the previous values.
  - Recipe results list their glue stages in `contributors` as ordered adapter entries next to the
    analysis contributors (drive-time catchment: 5 contributors and 10 adapters; track quality: three raw
    glue stages `reset-flags`, `quality`, `flag-counts`). Node IDs and order are unchanged.

- **Spatial joins and geometry**
  - Identity columns that hold feature rows are renamed `Ids` → `Rows`: `GPUNearestFeatureWeightsProps.neighborIds`
    → `neighborRows`; `GPUBufferSelectionOutput.nearestFeatureIds` → `nearestFeatureRows`;
    `GPUPairGatherNeighbors.ids` → `rows`; compact-pair `leftIds`/`rightIds` → `leftRows`/`rightRows`;
    `GPUTimeWindowFilterOutput.ids` → `rows` (required, defines capacity; `ids` is optional mapped
    identity); `pixelIds` → `pixelRows` and `denseZoneIds` → `denseZoneRows` in raster embedding and
    zone dictionary. The old spellings are rejected at construction. `GPUNearestFeatureJoinOutput`
    keeps `neighborIds` and gains optional `neighborRows`.
  - Point and line `featureOffsets` (multipart features) are accepted by `GPUSpatialPredicateJoin`
    (`intersects`, `within`, `coveredBy`, engine `auto` or `fast`, no `relate` output),
    `GPUNearestFeatureJoin` (neighbors mode), `GPUSpatialJoinCandidates` and prepared joins; other
    predicates, `engine: 'relate'`, nearest weights, nearest selection, point-in-polygon, buffer
    selection and `GPUGeometryPredicates` still throw. Rows are feature rows.
  - Population-support alignment: `validity` (output, operation prop, CPU result, recipe output
    override) → `alignmentCode` (0 matched, 1 missing, 2 ambiguous) plus `matchedMask` (1 only for a
    unique match). Legacy `output.validity` overrides throw a migration error. The recipe returns
    named scalar views in `result.status.stages`. They alias the four words of the caller's packed
    `output.status` when supplied, or of a graph-owned destination otherwise.
  - Polygonize, make-valid and precision reduction: `status.requiredCount` (ring requirement) →
    `status.requiredRingCount`.
  - `GPUGeometryValidityOutput.mask` → `issueCode` (optional `validity` is nonzero when usable);
    `decodeGPUGeometryValidityIssueCode().structurallyValid` → `hasStructuralIssue`. Segment snap
    `output.validity` diagnostic bits → `output.issueCode`; `validity` now means usable.
  - `GPULonLatPolygonPreparationProps.spatialContext` is required.
  - Offset curves: endpoint coincidence requires equal coordinates (the distance floor is gone);
    `CPUOffsetCurveComponentsOptions` gains `segmentCapacity` and `intersectionCapacity`.
  - Isovists: `rayCount` validates the base count; provenance gains `baseRayCount`.
  - `getGPUCommandNodePipelineKeys` always includes layout, entry point and constants.
  - `GPUGeometryPredicates` `geometry` and `other` are typed `GPUGeometryPredicatesGeometry` (one
    point or line, or a polygon hierarchy) and refuse `featureOffsets` multipart points and lines.
  - `GPUAffineTransform` rejects `featureOffsets` without `lineOffsets` when `geometryType` is
    omitted (the default is lines). `validateGPUFeatureGeometryPort` honours point and line
    `featureOffsets`, validates their format and terminal entry and requires `sourceIds` to have one
    row per feature.
  - Segment snap: a call that can suppress a grid query needs at least one per-line completeness
    port.
  - Nearest-feature ranking uses squared-distance ranks before float32 publication; a row that
    publishes the same rounded distance as another can rank differently.

- **Spatial statistics and regression**
  - OLS: new `predictions` output; model-result readers take `predictorCount` and ignore padded
    tables. Derived `correctedAkaikeInformationCriterion` is `null` when `n <= k + 1`.
  - MGWR: CPU `maximumIterations` binds (default 32); coefficients and fitted values are published
    on code 3 (check status, not `NaN`); new `componentSearchIterationLimitReached` status.
  - `getSpatialWeightsEigenvalues` rejects small nonreversible matrices; `getSpatialExactLogDeterminant`
    uses log absolute factors. Conformal global ranks use the packed float32 alpha exactly
    (`GPU_CONFORMAL_RANK_SLACK` removed).
  - `getNonCentralFUpperTail` throws for noncentrality above 10000 at finite positive F and on
    nonconvergence; `getGeographicalDetectorPValue` inherits this.
  - Variogram model fit throws on unequal `distances`, `semivariances` and `pairCounts` lengths.
  - `GPUSpatialErrorGM`, `GPUSpatialTwoStageLeastSquares` and `GPUSpatialWeightsTraces` reject
    layouts with more than 4096 row tiles (resolved count, including explicit `tileRowCount` and the
    sum of per-chunk counts): `tileCount must be at most 4096`. Lag and error likelihood contributors
    widen the trace tiling by default and reject layouts with more than 4096 nonempty chunks at
    construction (`trace tileCount`). CPU twins are unchanged.

- **Point patterns and optimisation**
  - Sinkhorn divergence: `status.converged` now requires the cross plan and both self plans to meet
    `tolerance`; `estimatedCommandNodeCount` is `10 + 7 * maximumIterations`.
  - Location-allocation: every finite nonnegative cost is reachable (only `+Infinity` is not);
    ties select the lowest facility row. Scan statistics select indexed zone search only for lists
    of at most 65 rows (`nearestZoneSearch`, default `'auto'`).
  - `GPU_MAX_P_STATUS.improvementMoveCount` → `improvementIterationCount` (same offset).
  - Space-time inference metadata: `getInferenceMetadata` returns `GPUSpaceTimeInferenceMetadata`
    (`requestedPermutationCount`, `stoppingRule`); decode with `decodeGPUSpaceTimeInferenceMetadata`.
  - SKATER, Ward, AZP and Max-p reject graphs above 32,768 command nodes at construction. The SKATER
    count includes its loss-processing passes.
  - Hawkes: `logLikelihood` stays the entering-iterate value; use the new `fittedLogLikelihood`.
  - Huff and REDCAP outputs become `NaN` or `0xffffffff` when supplied weights report loss.

- **Trajectories**
  - `geodesicSegmentFraction` projects on the wrapped start-to-end arc and picks the nearest of
    projection and both endpoints; CPU twins match.
  - `addTrajectorySortCheck` counts a non-finite row once, including the first row.
  - `computeTrackSimilarityOnCPU` rejects expanded tracks above `2^32 - 1` vertices.
  - Brownian-motion variance estimators can return exactly zero; the `...WithStatus` variants
    report `lowerBoundReached`.
  - Closest-approach time quantities keep the declared timestamp unit.

- **Network**
  - Cost table: new `output.status.complete` / `CPUNetworkCostTableResult.complete`. In map matching
    `GPUMapMatchingRouteTable.status.overflow` and `CPUMapMatchingInput.routeTable.overflow` →
    `complete`; omitting it disables table acceleration. Matching `status.overflow` is final
    capacity only; traversal loss is `candidateOverflow`.
  - `NetworkCentralityScheduleStep.reset` is `0 | 1`; `runBatch({reset: 0})` accumulates. Travel-time
    percentiles use the exact nearest rank.
  - Isochrone outputs with overlapping logical ranges throw; transient cell tables need capacity of
    at least the node count.
  - Network flow, reachability and K-shortest-path twins consume declared topology and budgets
    (`maximumRelaxations`, `maximumIterations`, `localIterations`, `maximumAugmentations`). Only the
    selected mode's budget binds; reference-mode parallel-only options are refused.
  - `NetworkStructureOperationProps` carries `mode`, `strongComponentsMaximumIterations` and
    `strongComponentsStatus`.
  - Map-matched edge volumes: `traversedEdges` needs a completeness word (`status.candidateOverflow`)
    or `completeness: 'known-complete'`; a requested `transitions.status.candidateOverflow` must be a
    separate buffer from the volume flag.
  - CPU flow in reference mode rejects parallel-only options at construction with an ID-prefixed
    message; GPU operations refuse them at construction, not at lowering.
  - `NetworkPathExtractionNodeOperationOutput` and `NetworkPathExtractionEdgeOperationOutput` replace
    the common output type's row roles.

- **Raster and terrain**
  - `GPURasterNDWI`, `GPURasterNBR`, `GPURasterEVI`, `GPURasterSAVI`, `GPURasterEmbeddingKMeans` and
    `GPURasterEmbeddingNearestPixels`: `addToGraph(graph)` removed; use `graph.add(producer)` or
    `getCommandNodes(graph)`.
  - `GPUTerrainHorizon` and `GPUTerrainCastShadow`: `requiredHalo` and `GPURasterHaloStage` removed;
    use `getHaloStage()`, which needs `parameterLayout: 'sweep'`. `sweepOrigin` is a per-frame
    setting (`GPUTerrainHorizonSettings`). `GPUTerrainWeissLandforms.requiredHalo` → `localRadius`;
    `GPUGeomorphons.requiredHalo` → `searchRadius`.
  - Reprojection parameter layout is version 3 (`GPU_RASTER_REPROJECTION_PARAMETER_VERSION`).
  - Zonal packer defaults to seven words with `parameterLayoutVersion: 2`; the contributor default
    stays 1. Fractional scalar statistics take `cellSizeMode` and `cellAreas`.
  - `GPUTerrainDerivatives` rejects sheared grids. Reconstruction and fill-holes advance at most
    `maximumIterations` rounds.
  - Embedding pyramid levels accept an `aggregation` input; tiled reprojection rejects more than
    16,382 tiles.

- **Dataframe**
  - Cell families: `GPUCellFamily` (aggregation) → `GPUCellAggregationFamily`; the indexing family
    type is the public `GPUCellTopologyFamily`.
  - `GPUPeriodComparisonRecipeProps.sumScale` (default 65536) governs both aggregation stages.
  - `GPUClassBreaksOperationProps.rowCount` is optional; `valuesFormat` is inferred on both forms.

- **Point cloud**
  - Eleven producers move their output ports into a required `props.output` with an exported
    `GPUPointCloud<Name>Output` type (Neighborhoods, Features, Ground, Height, Surfaces, SMRF and
    others). `GPUPointCloudStatisticalFilter.validity` → `contributor.props.output.validity`.

- **Geospatial**
  - `GPUGroupConcaveHullProps.layout` (`'fixed'` default, `'packed'`) with a packed output type.
  - Recipe results export concrete `GPU<Name>RecipeOutputs` and `GPU<Name>RecipeIntermediates` types.
    Fleet-dwell stops use `GPUFleetDwellZoneEventsTrajectories` (no `timestampsLow`).

- **Lenses**
  - `RecordedLensFile.record` is `unknown`; `fromRecordedLensFile` returns `DecodedLensFile`.
  - `LadderCoordinator.retainRelations` owns relation mappings; the coordinator emits a `'mapping'`
    event (`CoordinatorEvent` is no longer an exported name).
  - Result views group tables by capture key space; `LensScenarioDescriptor.presentation.primaryOutputCaptureId`
    selects the headline output (a non-final output disables the view).
  - Public entries become named exports. Names: root 36 → 7, `/computation-lenses` 36 → 16,
    `/computation-views` 461 → 8 (`createDefaultViewRegistry`, `LadderCoordinator`,
    `buildDecodedLensTwin`, `buildLensTwin`, `LensController`, `LensControllerOptions`,
    `mountLadderLens`, `defineLadderLensElement`), `/computation-lenses/registry` 6 → 3, each
    `*/computation-pack/index` entry to `createViewPack` (importing it still registers the pack). Every
    name a consumer in the repository used is kept.
  - `LocalPermutationReplayProps.keySpace` removed; replay capture publishes only the first `count`
    valid rows and refuses a missing, invalid or over-capacity count.
  - A scenario whose recorded choices lack a required template now fails before the graph is built or
    submitted; dropped choices no longer produce an incomplete record.
  - Dataframe lens runners declare and describe the graph before submitting it.

- **Packaging and tooling**
  - `apache-arrow >=17.0.0` is a required peer (no longer optional).
  - Package licence expression is `MIT AND Apache-2.0 AND BSD-3-Clause`.
  - Contributor-contract baseline schema is version 2 (per-site `{id, description, reason}`);
    `--update-baseline` needs `--reason` for new sites; `--migrate-baseline` converts once.
  - Oracle fixtures are driven by `scripts/oracle-fixtures.json`; `yarn test-benchmarks` runs all
    benchmark suffixes; test typechecks default to an 8192 MiB heap and stop at the first failure.

### Breaking changes before the alpha (review fixes 2026-11-20)

The second library review's fixes (waves 1 to 6 and the known-issues pass) end with one name per
concept and no compatibility aliases: the package is unpublished, so each rename below removes the
old spelling, and every `@deprecated` alias added during the pass is gone. Committed lens scenario
IDs keep their names. Per-change caller notes, including every behaviour fix, are in the review's change records in
git history; the lasting conclusions are in
[findings](dev-docs/findings.md#result-completeness-and-status).

- **Renamed**
  - `GPUSpatialKMeans.k` → `clusterCount`; `k` on `GPUNeighborSearch`, `GPUJacquezTest`,
    `GPUNearestFeatureJoin` and `GPUNearestFeatureWeights` → `neighborCount`. Neighbour-search
    `radius` → `searchRadius` (radius mode) or `maximumDistance` (kNN); `weightKind:
    'inverseDistance'` → `weightType: 'inverse-distance'`; nearest-join `ties: 'lowest-id'` →
    `'lowest-row'`.
  - `GPUSpatialClustering` → `GPUDBSCAN`, `GPUHierarchicalDensityClustering` → `GPUHDBSCAN`,
    `GPUPycnophylactic` → `GPUPycnophylacticInterpolation` (props, outputs, packers and constants
    follow). DBSCAN `minimumPoints` → `minimumSamples` (the point itself counts).
  - `GPUKeyJoin` → `GPUKeyLookup`; `kind` → `compactMatchedLeftRows`. Each matched left row is
    emitted once; pair-join terminology is reserved for an operation that emits every pair.
  - `GPUPairGather` `output.rowCount` → `output.status.count`.
  - `GPU_LOCATION_ALLOCATION_STATUS`, `GPU_MINIMUM_SPANNING_TREE_STATUS`, `GPU_AZP_STATUS`,
    `GPU_WARD_STATUS`, `GPU_MAX_P_STATUS` → the same names ending in `_STATUS_LAYOUT`.
  - Colour scale resident `domainCount` → `classCount` (a threshold-settings overload needs no
    dummy edge count). Hydrologic indices `slope` → `descentTangent`.
  - Spatial weights transform `symmetrize` → `average-reciprocal` (it averages over the existing
    pattern and does not add reverse edges); algebra `symmetricDifference` → `symmetric-difference`.
  - `GPUPointBuffer.coordinateSystem` → `spatialContext`; `CellPrecision` `extended`/`fp64` →
    `double-single`; dot-density `maskExtent` → `maskPlacement`; `getKahanSumWGSL` →
    `getStridedPairwiseSumWGSL`; `unpackGPUCellPeriodKey` → `unpackGPUCellPeriodKeyChecked`; trace
    and island-attachment crossover constants renamed to say automatic or forced.
  - Ontology imports move to `@luma-contributors/analysis/gpu-spatial-analysis/ontology`; the parent
    spatial entry no longer re-exports them.
- **Removed**: `getCholeskyWGSL`, `getSymmetricEigenvalueRangeWGSL` and
  `getSpatialWeightsTracesProbeWGSL` from the regression entry; `reusePreparation` on the conditional
  Gaussian simulation operation (the producer keeps it); implicit one-period cell keys;
  `GPUComputationRecorder.graph` (use `getRecordedGraphDescription`); flat `sumOverflow` views (read
  `status.sumOverflow`); legacy packed or flat status views wherever a named status port exists
  (regression, CPU weights, OPTICS, DBSCAN, HDBSCAN, location allocation, network kernel density,
  depression hierarchy, population support recipe).
- **Changed signatures and types**: `prepareGPUNetworkRestrictionStates({nodeCount, edges,
  restrictions})` with `[source, target]` edge tuples; `GPUTransferMask` bindings typed `uint32`;
  terrain derivatives require one of their outputs and distance fields encode seed/mask
  configurations in props; `GPUPickRegionMask` has its own output type; population support
  alignment splits contributor and recipe props; readonly spectral props and operation descriptors;
  emerging hot spot critical levels use literal keys plus a checked lookup.
- **Newly required inputs** (construction refuses without them): budgeted trajectory thinning and
  staypoints require `status.candidateOverflow` and locations require `status.iterationLimitReached`;
  an anti-only spatial predicate join requires `output.unmatched.status.candidateOverflow` unless
  its capacity provably covers every pair; probit rejects `tolerance` above 0.01.
- **Changed results**: mobility indicators exclude missing or unsettled location keys and count them
  in `status.excludedLocationCount`; the drainage recipe reports geographic and Web Mercator
  distances and reach lengths in ground metres; regression recipe `invalidCount` counts excluded
  rows (the solver outcome is only in `code`).
- **Catalog and packaging**: every catalog record carries `stability`, `'experimental'` for all
  records until the stable-tier rule is met; Kepler discovery walks the full catalog keyed by
  `{package, exportName}` (the `qualified` option and bare-name passes are gone). Tarballs ship
  `dist` only (ESM, CommonJS, declarations, source maps); `src/`, `dist/testing/` and the build
  record are excluded, and relative `import()` types in declarations are rewritten by the build.

### Breaking changes (review fixes 2026-11-19)

- **Inputs now rejected** (construction or packing time; fix the input named)
  - `GPURasterZonalStatistics` defaults `parameterLayoutVersion` to 2, the layout
    `getGPURasterZonalStatisticsParameterValues` writes. A geographic `parameters` view that is not
    exactly seven words now throws unless `parameterLayoutVersion` is given: pass `1` for a legacy
    four-word view or `2` for a padded one. `getRasterZonalCellArea` follows the same default.
  - `GPUContinuousSpatialSample` rejects an area frame whose `bounds` lattice has more cells than
    `maximumCandidates` (raise `maximumCandidates` to the count in the message), and a configuration
    whose serial work per wave exceeds 2^24 inner iterations (lower `maximumCandidates` or the frame
    size).
  - `GPUClassBreaks` in approximate natural-breaks mode rejects `maximumClassCount` above
    `naturalBreaksBinCount`; it used to return at most that many classes. `GPUColumnQuantilesOperation`
    rejects a `rowCount` that differs from the values length.
  - `GPUPointCloudNeighborhoods` rejects runtime `parameters` without `output.status`, as it already
    did for static `supportBounds`.
  - `GPUNetworkKFunction` rejects more than 92,682 events (`GPU_NETWORK_K_FUNCTION_MAXIMUM_EVENT_COUNT`),
    above which its uint32 pair counts could wrap.
  - Fifteen terrain contributors (curvature, geomorphons, vector ruggedness, Weiss landforms, relief
    shading, horizon, cast shadow, viewshed, line of sight, cumulative viewshed, summits, peak snap,
    flow field, point-horizon profile and visibility) reject a sheared grid at construction.
    Resample onto an orthogonal grid first; rotated orthogonal grids are unchanged.
  - `GPUGridGenerator` rejects `columns` and `rows` beyond the sizes whose lattice indices float32
    holds exactly: 2^24 for square and point grids, 2^23 - 1 columns for triangle grids, 5,592,405 to
    8,388,607 for hexagons (larger grids repeated cell positions).
  - `GPUPointHorizonProfile` and `GPUTerrainCumulativeViewshed` reject dispatch settings that would
    declare more than 32,768 command nodes and publish `estimatedCommandNodeCount`.
  - Parameter packers validate the float32 values they return and throw where they used to write a
    zero, infinity or collapsed range: `getGPUVariogramParameterValues`,
    `getGPUSpatialCorrelogramParameterValues`, `getGPURipleyParameterValues`,
    `getGPURipleyDistanceFunctionsParameterValues`, `getGPUPointPatternIndicesParameterValues`,
    `getGPUSpaceTimeVariogramParameterValues`, `getGPUSpaceTimeKFunctionParameterValues` (bounds or a
    time window that lose their strict order in float32), `getGPUSpatialClusteringParameterValues`,
    `getGPUSpatialKMeansParameterValues` and `getGPUNetworkIsochronesParameterValues` (an extent with
    zero or non-finite float32 width, or buffer and walk-cost values that overflow). Messages now end
    "in float32".
  - `fitVariogramModel` and `fitSpaceTimeVariogramModel` (and the CPU and GPU model-fit operations)
    throw on bin arrays of unequal length, naming both lengths, instead of fitting the shortest prefix.
  - `GPULocalFrame.projectArray` and `unprojectArray` throw, naming both lengths, when a supplied
    `target` is too short; they used to drop rows silently.
  - Spatial parameter schemas read only own properties: a field named `constructor`, `toString` or
    `__proto__` uses its declared default. `prepareArrowTableForGPUAnalytics` reads `timeColumns` and
    `dictionaries` the same way.
  - `GPUHuffTradeAreas` treats an infinite attractiveness or weight as invalid and excludes the slot,
    as it did for NaN and non-positive values.

- **Changed results and status values**
  - Chunked `GPUChunkedSpatialWeightsTranspose` output reports loss on the outer
    `outputWeights.status`: `overflow` is 1 when an output chunk dropped slots, `candidateOverflow` is
    1 when the input was incomplete. Chunk descriptions keep `count` and `requiredCount` but carry no
    loss flags, so local Moran, hot spot and the global statistics accept it.
  - `GPURasterLaggedCorrelation` status 2 now means every paired value of one series is equal
    (zero spread); a translated non-constant series is no longer reported as zero variance, and
    identical series correlate 1 at any finite magnitude.
  - `GPUSpaceTimeVariogram` reports status 3, not 0, for a bin with more than `2^32 - 1` pairs
    (`pairCounts` saturates at `0xffffffff`).
  - `GPUTrajectoryLocations` publishes no partial labels at its round limit: every active `locationIds`
    row is `0xffffffff`, `status.count` is 0 and `iterationLimitReached` is set. Check
    `iterationLimitReached` before reading labels.
  - `GPUTrajectoryStaypoints` writes NaN `durations` and `centroids` for every staypoint of a track
    that hit `maximumSearchRows`, with or without `status.candidateOverflow`.
    `GPUMobilityIndicators` writes NaN `realEntropy`, not 0, for a track above
    `maximumEntropySequenceRows` (`computeMobilityIndicatorsOnCPU` takes the same optional cap).
  - Spatial CSR visibility (`mode: 'csr'`) gives an invalid viewpoint an empty row and publishes the
    other rows; one invalid viewpoint no longer empties the graph. `status.invalidCount` still counts them.
  - `GPUSphericalPolygonContains` accepts either ring orientation: clockwise holes (GeoJSON order) are
    no longer ignored and clockwise shells no longer contain nothing.
  - `GPUMapColoring` leaves every row uncoloured with `converged` 0 when its weights status reports
    `overflow` or `candidateOverflow`. `GPUNeighborhoodSummary` (and its operation forms) writes NaN
    for incomplete weights, as does `GPUSpatialMarkov` (counts, probabilities, lag edges, diagnostics
    and `status.converged`); `GPUSegregation` (per scale), `GPUColocationQuotient`,
    `GPULocalCategoryDependence`, `GPUCategoryPairCounts` (so `GPUSpatialEntropy`) and
    `GPULocalOutlierFactor` write NaN, or 0 for counts. `GPULocalKnox` and `GPUNearRepeatKnox`
    suppress results when the pair list reports loss, as `GPUKnoxTest` does; weights-mode
    `GPUEmergingHotSpots` suppresses z-scores, trends and counts and labels cells `UNDETERMINED`.
  - The Poisson `GPUSpatialScanStatistic` reports a frame with a negative, NaN or infinite baseline cell
    as invalid (`status.invalidCount` 1, NaN statistics) instead of rescaling around it.
    `GPUPointPatternIndices` polygon quadrat statistics are NaN when points fall in a quadrat the area
    lattice missed.
  - `GPURasterSkeleton` publishes the state after at most `maximumIterations` iterations; the
    convergence test no longer thins one iteration further.
  - `GPUTerrainHeightAboveDrainage` reports cells on a receiver cycle in caller-supplied D8 directions as
    `GPU_TERRAIN_DRAINAGE_UNRESOLVED` with `converged` 0, not as "no drainage".
  - Computation records: read `node.entryPoint ?? source.entryPoint` and `node.constants`, since
    nodes that share identical WGSL text keep their own entry point and override constants.
    `describeGPUCommandGraphEncoding` gives each render pass its own pass node.
  - The operator catalog's `status` lists changed: 93 operators and recipes now list their count,
    overflow, invalid, uncertain, convergence or approximation status kinds, and `GPULineSegmentize`,
    `GPUGreatCircleArcs`, `GPULineSmooth`, `GPULineChunk`, `GPURectangleClip` and `GPUOffsetCurve`
    (compact layout) list count, overflow and vertex-count status. An empty list now means no such
    view; queries filtering on `status` return more operators.

- **Tooling**
  - `check-upstream-first` rejects a luma.gl binding re-exported through a local `export {}`,
    `export default` or a value alias; `check-contributor-contract` finds aliased `assert` and internal
    symbols re-exported through an import, invalidates a single-invocation loop allowance when the host
    bound its reason names changes, and no longer accepts a bare inline marker (add the bound).
  - `check-packed-consumer` resolves every relative reference in every packed `.d.ts` under NodeNext and
    type-checks a CommonJS (`.cts`) consumer beside the ES module one; public parameter schemas and
    recipe results no longer reference extensionless declaration paths.
  - Verify and release honour a lower command-line heap over a larger `NODE_OPTIONS` heap. Release
    records identify the checked tarball by SHA-256 and byte length, and promotion verifies it first.

### Fixed

- Population-support alignment inverse-convention `validity` flag misread as usable (ERG-01).
- Compact outputs reported candidate loss as final overflow, hiding lost rows (CORE-06, GEO-03).
- Decimal preparation rounded to binary64 before the Float32 check and refused Int64 (CORE-02).
- `sliceGraphChunkGroupView` accepted ranges outside its parent (CORE-01).
- Prepared geometry refreshed incorrectly after discarded encodings (ERG-02).
- Cell-table delta wrapped signed 64-bit subtraction (DGGS-01).
- Cell sum scale overflowed or looped for tiny inputs (DGGS-03).
- Calendar kernels mis-handled signed origins and divisors (DPC-02).
- Point-cloud local origin included non-finite points (DPC-03).
- Negative sub-millisecond timestamps were truncated, not floored (DPC-10).
- Nearest-feature joins fed application IDs to row lookups (GEO-02).
- Offset-curve noding split or dropped valid components (GEO-01).
- Alpha-hull and Voronoi circumcentres failed at large scale and with either winding (GEO-05, GEO-06).
- Counterfactual and isovist outputs accepted overlapping ranges (LAND-01, URB-01).
- Cost-table map matching trusted incomplete tables (NET-01).
- Centrality `reset: 0` discarded totals (NET-02).
- Travel-time percentiles used a fixed rank epsilon (NET-04).
- CPU flow ignored declared CSR ports (NET-05); CPU structure dropped SCC status (NET-06).
- Turn penalties never reached point routing (NET-09); flow solver choice ignored capacity (NET-10).
- Huff probabilities kept stale edges and overflowed for large attractiveness (PTS-03, PTS-09).
- Cross-correlation `testedCount` required `adjustedPValues` (PTS-04).
- Location-allocation treated costs above a cutoff as unreachable (PTS-02).
- Poisson scan baselines overflowed float32 (PTS-07).
- Sinkhorn reported convergence from the cross plan alone (PTS-01).
- Sequential inference reported requested draws as actual (PTS-08).
- Stops lost `temporalContext` and zero-centroid slots consumed candidates (RCP-02, RCP-03).
- Reprojection sample transforms lost precision away from the origin (RT-04).
- Horizon and cast-shadow sweeps depended on window cropping (RT-03, RT-13).
- Zonal windows lost thin cells and snapped quarter cells (RT-01, RT-02).
- Scalar zonal area used only the determinant (RT-10).
- Reconstruction ran an extra unbudgeted round (RT-08).
- GWR packer mutated its target before validation (SSR-05); MGWR CPU ignored `maximumIterations` (SSR-06).
- OLS held-out predictions lost precision at large coordinates (SSR-03).
- Padded model tables shifted coefficient readers (SSR-08).
- Exact log-determinant and conformal ranks used absolute floors and slack (SSR-01, SSR-02, SSR-12).
- Non-central F upper tail returned `1 - CDF` cancellation (SSR-04).
- Trajectory projection used a different arc than the segment (TRJ-01); Brownian variance never chose zero (TRJ-02).
- Track sort check skipped the first row and accepted infinities (TRJ-03).
- Lens result tables joined columns by position and mis-counted vector rows (LENS-01).
- Lens result views dropped triangles at a global stride (LENS-02); controllers removed shared relations (LENS-04).
- Nearest clear shader used an infinite constant that Metal rejects (WKB and nearest-feature
  joins failed to compile).
- Nearest-feature distances overflowed for float32 squares above the float32 range; the
  unbounded query returned no row at coordinates near 1e20.
- Multipart line coverage rounded endpoints through projection fractions and accepted a gap.
- Multipart candidate pruning copied every prefix entry for disjoint inputs.
- Nearest joins with a distinct offset view of equal feature count were accepted by prepared inputs.
- Kepler WKB selection failed on an empty XY chunk (four-byte placeholder, eight-byte row binding).
- Network flow had no final-flow decomposition; CPU phases ordered paths serially.
- Recipes in the spatial and network recipe indexes left resources registered on the caller graph after a
  failure at a later stage. The 13 urban-morphology and landscape-ecology recipes are outside that
  every-stage preparation; they now validate their options, packed input layouts and caller-owned
  outputs before the first `graph.add`. Device-limit checks inside their overlay planning (tessellation
  and building adjacency) can still reject after nodes were added.
- Merge loops of error GM, 2SLS and weights traces had no bound on the tile count.
- Shader memory estimator counted unknown typed immutable layouts, for-initializer arrays,
  block-commented declarations and half-float aliases as zero bytes; default-read storage
  declarations were not counted as bindings.
- Snap-rounded noding lost crossing-candidate loss when its intersection BVH was bounded.
- Website and example typechecks failed on stale package output and strict override/index access.
- SKATER ignored lost weights on its CPU twin and operation forms; REDCAP staged private empty CSR
  offsets to work around the old MST refusal.
- Lens records could drift from the registered graph unnoticed: every scenario now has a declaration
  and committed-record signature check.
- Zonal variances and standard deviations lost accuracy at projected magnitudes: a feature or raster zone
  of 100,000 values near 1e7 with variance 2 reported about 123 (`GPUZonalStatistics`,
  `GPURasterZonalStatistics`; GEO-105).
- `GPUSpatialClustering` and `GPUNeighborSearch` could miss a neighbor exactly one epsilon or radius away
  at projected origins of about 1e5 and above, and a point on the maximum bound could miss itself (CORE-102).
- Voronoi diagrams, concave hulls and minimum bounding circles dropped the circumcircle of a thin triangle
  whose rounded cross product cancelled to zero (CORE-103); minimum bounding circles had radii 50 to 73
  percent too large above extent 2^32 or below 2^-42 (GEO-106).
- Study-window circle fractions (Ripley, inhomogeneous point patterns, kernel density edge correction) were
  wrong at a right-angle boundary vertex on GPUs that flip `atan2(y, -0.0)` (CORE-105); the shared Poisson
  observed term was NaN for 1e9 cases over a 1e-30 baseline (CORE-104); the shared Jacobi eigen solver
  cleared the coupling unrotated when an entry above 2^126 overflowed (CORE-106).
- Cell aggregation, rollup and pyramid sums wrapped negative; they now saturate at `±(2^63 - 1)`, and
  `sumValues` no longer flushes scales up to 2^127 to zero on Metal (DGGS-102, DGGS-107).
  `GPUCellSetOutline` (H3) dropped boundary edges near the poles and for coarse cells (DGGS-101);
  `GPUCellCover` refused feature counts whose capped candidate total reaches 2^32 (DGGS-103).
- `GPUHealpixPointToCell` gave points just west of a 90 degree meridian at the belt-edge latitude a cell on
  the far side of face 4 or invalid face 12 (DGGS-104); `GPUPointToCell` (S2, H3) and
  `GPUHealpixPointToCell` were off by degrees for longitudes at 1e8 and beyond, and now reduce
  longitudes beyond 2^24 degrees exactly modulo 360 (DGGS-106).
- `packGPUCellPeriodKey` turned a missing cell into a groupable key; it now returns `undefined` for the
  all-ones key and for periods outside `[0, periodCount)`, as `GPUCellPeriodKeys` does (DPC-101).
  `GPUCalendarBuckets` decoded a negative time whose floored day is before day -1,000,000,000.
- `GPUCompositeScore` gave a constant indicator column a spurious deviation and scores near 1 at large
  offsets; `GPUGroupStatistics` means, `GPUKeyJoin` `mean` and `GPUValueCube` `means` were not finite when a
  group's sum exceeded the float32 range; `GPUClassBreaks` equal-interval edges collapsed to the maximum
  when the span exceeded float32; `GPUColumnProfile` returned an all-zero histogram for a finite domain
  such as `[-3e38, 3e38]` (DPC-103, DPC-109, DPC-111).
- `GPUSpaceTimeVariogram` centred both columns on all rows, so a row excluded by a non-finite time or
  second value could erase the retained pairs' differences. The inhomogeneous
  `GPUSpaceTimeKFunction` used a fixed 2^-16 pair unit that overstated K by 6.8 % at relative intensity
  100 and dropped every pair from 363; each frame now scales it so every term keeps a relative error of
  at most 2^-17.
- `getKnoxPoissonPValue` returned 0 for small upper tails; it sums the tail directly down to about 1e-300
  (SEAM-101). Recipe stage status records may carry a `code` (the spatial regression recipe publishes its
  OLS and diagnostics codes there) instead of a solver code under `invalidCount` (SEAM-110).
- `GPUNetworkAccessibility` and `GPUNetworkCostWeights` looked complete when the cost matrix stopped at its
  round budget or the requested cutoff exceeded its horizon (NET-101, NET-124); `GPUNetworkKernelDensity`,
  `GPULocationAllocation` and `GPUCatchmentAccessibility` had no way to see either.
- Travel-time percentile ranks read 99.9 % of 1,000 departures as rank 1,000 in the CPU twin; the percentile
  is now read as the decimal written, so the rank is 999 (NET-102).
- `GPURadiationFlowModel` lost the flow of an origin holding nearly all of the population (a two-zone flow of
  100 now stays 100, NET-111); `GPUKernelFlowSmoothing` returned NaN for a bandwidth too small for float32
  and now returns the input (NET-112). The Louvain operation forms rejected an optional status port given
  as `undefined` (NET-114).
- Network snapping and map matching changed which points they admit, and their distances, when a projected
  network was translated by 5e6 to 1e7 metres (NET-106).
- `getRasterEmbeddingStretchRanges` threw on a rank-deficient PCA; constant components now get a usable
  stretch (RT-121). `GPURasterEmbeddingZoneMean` published a partial mean for a truncated tuple list; it now
  reads the coverage producer's `requiredCount`, `overflow`, `candidateOverflow` and `zoneValidity` and
  publishes NaN, and no longer fails normalization for tiny nonzero means (RT-126, RT-127).
- Streamlines (GPU and CPU) emitted a final point outside the field; they end at the last point with
  velocity support (RT-124). `getGPULagrangianFlowMapParameterValues` rejected signed cell sizes, so a
  north-up field now uploads with a negative cell height (RT-129).
- `getGPURasterSnapshotEOFDecomposition` changed explained-variance fractions or dropped a small mode when
  the data were rescaled; it now converges relative to the matrix norm (RT-132).
  `GPURasterLaggedCorrelation` returned 0 or status 2 for identical series above about 1e10 (RT-133).
- Simple and multi-scale local relief changed with a distant first valid elevation; the summed-area table now
  subtracts its anchor exactly, so whole-raster and windowed runs agree (RT-128).
- Kepler location allocation now skips and counts demand rows with negative weight, as documented; Kepler
  predicate join tests geometry relative to the inputs' minimum corner, so translating a polygon and a point
  together no longer changes whether the point lies in a hole; Kepler zonal value distribution reruns on the
  CPU engine with a `gpu-fallback` warning naming the lost stage when the zone assignment overflowed or left
  unproven containments; Kepler GPU kriging reports cells without data (`kriging-cells-without-data`)
  apart from `singular-kriging-system` (SEAM-104, SEAM-106, SEAM-108, SEAM-115).
- `addSegregationDecompositionRecipe` randomization counted exact ties as extreme about half the time and
  biased the p value low; it now counts a replicate against the observed change summed in the replicates'
  own order (URB-101).
- Lens recordings and static twins headline the primary output (the 4,662-cell kriging result, not a
  one-row diagnostic); a result whose headline geometry draws nothing says "geometry not drawn" in its alt
  text, live-region text and thumbnail caption; the make-valid and polygonize lenses describe the ring count
  as capacity to allocate only when candidate overflow is 0; the kernel-source view shows a node's own entry
  point and override constants (LENS-101, LENS-108).
- `formatDecimal128` formatted negative scales with a decimal point (coefficient 12, scale -3 is now
  `12000`); `submitGPUCommandGraphWithTimings` leaked its timestamp query set when command-encoder creation
  threw (DPC-106, DPC-127). `prepareArrowTableForGPUAnalytics` misread columns named `constructor` or
  `toString` (DPC-104, DPC-115).
- The `CommonJS` build rewrote string values that look like import specifiers; it now rewrites only real
  import and export specifiers. `typecheck-status` ignored an edit to a resolved dependency
  declaration (TOOL-108).

### Added

- `candidateOverflow` status ports across compact producers, weights status ports and CPU twins;
  `candidateOverflowSources` on `createPublishNode` and `GPUPairGather`.
- `alignmentCode`, `matchedMask`, `POPULATION_SUPPORT_ALIGNMENT_CODES`,
  `decodePopulationSupportAlignmentCode`.
- `decodeGPUGeometryValidityIssueCode`, `GPU_SEGMENT_SNAP_ISSUE`, `decodeGPUSegmentSnapIssueCode`.
- `getGPUKShortestPathsOutputLayout`, `decodeGPUKShortestPaths` and their option and result types;
  optional `nodeRows` and `edgeRows` ports on path extraction.
- `getGPURasterGeometricMedianCompositeOutputLayout`; `GPU_TERRAIN_HORIZON_SWEEP_PARAMETER_LENGTH`
  (24), `GPU_TERRAIN_CAST_SHADOW_SWEEP_PARAMETER_LENGTH` (32).
- `getGPUIsovistRayCount`; `getPointCloudLocalOriginSummary`; `computePointCloudVoxelMeans`;
  `getTimestampCalendarMilliseconds`; `prepareGPUNetworkPointRoutingTurns` and optional
  `turnPenalties`.
- `GPUScanNearestZoneSearch`, `GPU_SCAN_MAXIMUM_INDEXED_NEIGHBOR_COUNT`, `estimatedFullScanSeparationCount`.
- `decodeGPUGeographicallyWeightedRegressionStatus`, `decodeGPUMultiscaleGeographicallyWeightedRegressionStatus`,
  `GPU_MULTISCALE_GEOGRAPHICALLY_WEIGHTED_REGRESSION_STATUS`.
- `getConformalPredictionRanks`, `GPU_CONFORMAL_MAXIMUM_CALIBRATION_COUNT`, `readGeographicalDetectorPValue`.
- `estimateBrownianMotionVarianceWithStatus` and the windowed variant.
- `GPUAnalysisOperatorIdentity`, `normalizeGPUAnalysisClassValue`, `GPUParameterValues`,
  `estimatedCommandNodeCount` on regionalization, tile reprojection and scan contributors.
- Lenses: `buildDecodedLensTwin`, `DecodedLensFile`.
- `CreateGPUComputationRecordProps` gains `executionId`, `parameters` and `implementationRevision`.
- Scripts: `yarn verify`, `yarn check-packed-consumer`, `yarn build:release [--promote]`,
  `yarn typecheck-status --watch`, `yarn check-contributor-contract --check-stale`.
- `GPUMultipartPointGeometryPort`, `GPUMultipartLineGeometryPort`, `GPUMultipartGeometryPort`,
  `validateGPUMultipartGeometryPort`, `createGPUMultipartRowOwnersNode`,
  `GPU_MULTIPART_NO_FEATURE_ROW` from `analysis-core`.
- Multipart point and line operands for `GPUSpatialPredicateJoin` (`intersects`, `within`,
  `coveredBy`), `GPUNearestFeatureJoin` (neighbors mode), `GPUSpatialJoinCandidates` and prepared
  join geometry, geometry measures and affine transform; `leftRows` and `rightRows` identify
  features and capacities count features.
- `computeSpatialPredicateJoinOnCPU`, `computeNearestFeatureJoinOnCPU`, `CPUSpatialJoinGeometry`,
  `MultipartJoinPredicate` (`candidateBoundsTestCount` reports host index work).
- `GPUNetworkFlowOutput.paths` (`GPUNetworkFlowPathOutput`), `NetworkFlowOperationProps.pathCapacity`,
  `CPUNetworkFlowOptions.pathCapacity`, `CPUNetworkFlowResult.paths` (`CPUNetworkFlowPaths`).
- `createLocalPermutationReplay` and `LocalPermutationReplayProps`.
- Scripts: `node scripts/typecheck-tests.mjs --generate-only`; `node scripts/measure-typecheck.mjs`
  (cold and warm runs with sampled process-tree RSS; `--mode check|declarations|build|packages`).
- CI builds packages before any typecheck and checks `examples/deck/kepler-compute`.
- `status.sumOverflow` (cell aggregation, rollup and pyramid), `costsComplete` and `costLimit` inputs with `status.complete` outputs on `GPUNetworkAccessibility`,
  `GPUNetworkCostWeights`, `GPUNetworkKernelDensity` (`output.ports.status.complete`) and
  `GPULocationAllocation`, `costsComplete` on `GPUCatchmentAccessibility`, and the optional stage `code`
  of recipe status records.
- `usedThroughOtherEntries` in `scripts/upstream/usage.mjs` output; `scripts/upstream/diff.mjs` takes two
  optional installed `@luma.gl` paths.
