# Geospatial expansion computation lenses

Import from `@luma-contributors/analysis/gpu-spatial-analysis`.

These executable examples use small, explicitly synthetic inputs to inspect each contributor’s actual GPU command graph and captured outputs. They illustrate API contracts and status behavior; they are not performance benchmarks or observed geographic datasets. Statistical definitions and bounded algorithm contracts are documented in [Statistical expansion](./statistical-expansion.md), [Expansion recipes](./expansion-recipes.md), and the raster and network expansion references.

## `GPULocalSpatialHeteroscedasticity`

Scalable rows are bounded by 4,294,963,199 and actual device bindings. Additive uint32 count outputs
preserve exact populations; float32 statistics remain rounded.

LOSH divides a weighted neighborhood residual moment by the study-wide residual moment; the graph exposes normalization and invalid-row status.

{/* lens:GPULocalSpatialHeteroscedasticity */}

::lens{scenario=gpu-spatial-analysis.local-spatial-heteroscedasticity rung=result caption="Inspect GPU output rows for the explicit synthetic example."}

::lens{scenario=gpu-spatial-analysis.local-spatial-heteroscedasticity rung=graph caption="Follow the actual command graph, including intermediate stages and status outputs."}

## `GPUMultivariateLocalGeary`

Scalable rows are bounded by 4,294,963,199 and actual device bindings. Additive uint32 count outputs
preserve exact populations; float32 statistics remain rounded. Descriptive reductions default to
tiled; mode reference retains its previous limit. Permutation inference retains its own ceiling.

Complete-case, variance-standardized multivariate squared differences are averaged over each weighted neighborhood.

{/* lens:GPUMultivariateLocalGeary */}

::lens{scenario=gpu-spatial-analysis.multivariate-local-geary rung=result caption="Inspect GPU output rows for the explicit synthetic example."}

::lens{scenario=gpu-spatial-analysis.multivariate-local-geary rung=graph caption="Follow the actual command graph, including intermediate stages and status outputs."}

## `GPUGeneralizedGeographicallyWeightedRegression`

This synthetic Poisson fit uses adaptive bandwidthMode with six neighbors and a six-entry selection capacity. Family-specific local IRLS exposes convergence status; see [Adaptive generalized GWR](./adaptive-generalized-gwr.md).

{/* lens:GPUGeneralizedGeographicallyWeightedRegression */}

::lens{scenario=gpu-spatial-analysis.generalized-geographically-weighted-regression rung=result caption="Inspect GPU output rows for the explicit synthetic example."}

::lens{scenario=gpu-spatial-analysis.generalized-geographically-weighted-regression rung=graph caption="Follow the actual command graph, including intermediate stages and status outputs."}

## `GPUMultiscaleGeographicallyWeightedRegression`

Additive multiscale backfitting alternates coefficient updates with explicitly selected bandwidths and bounded convergence checks.

This lens uses fixed distance bandwidths. An MGWR fit that selects bandwidths with AICc can also
request [bandwidth confidence intervals](./statistical-expansion.md#bandwidth-confidence-intervals),
one pair of bounds per design column with interval validity alongside the fit and search statuses.

{/* lens:GPUMultiscaleGeographicallyWeightedRegression */}

::lens{scenario=gpu-spatial-analysis.multiscale-geographically-weighted-regression rung=result caption="Inspect GPU output rows for the explicit synthetic example."}

::lens{scenario=gpu-spatial-analysis.multiscale-geographically-weighted-regression rung=graph caption="Follow the actual command graph, including intermediate stages and status outputs."}

## `GPUSpatialPanelRegression`

This balanced synthetic panel uses effects: unit, exposing within transformation before spatial-lag two-stage least squares. See [Unit fixed effects](./panel-fixed-effects.md) for absorbed intercepts and diagnostics.

{/* lens:GPUSpatialPanelRegression */}

::lens{scenario=gpu-spatial-analysis.spatial-panel-regression rung=result caption="Inspect GPU output rows for the explicit synthetic example."}

::lens{scenario=gpu-spatial-analysis.spatial-panel-regression rung=graph caption="Follow the actual command graph, including intermediate stages and status outputs."}

## `GPUSpatialRegimeRegression`

Separate fully varying ordinary least-squares models are solved per caller-defined regime, retaining empty and singular group status.

{/* lens:GPUSpatialRegimeRegression */}

::lens{scenario=gpu-spatial-analysis.spatial-regime-regression rung=result caption="Inspect GPU output rows for the explicit synthetic example."}

::lens{scenario=gpu-spatial-analysis.spatial-regime-regression rung=graph caption="Follow the actual command graph, including intermediate stages and status outputs."}

## `GPUConcaveHull`

Triangle reservation is bounded by 715,827,882 to keep six boundary words per triangle within uint32
addressing; device bindings impose lower limits.

An alpha complex selects Delaunay triangles by maximum circumradius and derives the exposed boundary edges; graph and validity are the appropriate structural explanation.
The circumcircle solve independently scales its two edge equations by powers of two, protecting
products at large, small and unequal coordinate scales. Degenerate triangles and unrepresentable final
radii are excluded. Float32 accuracy still limits nearly collinear circumcircles.

{/* lens:GPUConcaveHull */}

::lens{scenario=gpu-spatial-analysis.concave-hull rung=result caption="Inspect GPU output rows for the explicit synthetic example."}

::lens{scenario=gpu-spatial-analysis.concave-hull rung=graph caption="Follow the actual command graph, including intermediate stages and status outputs."}

## `GPUGroupConcaveHull`

Independent alpha complexes preserve original point IDs and empty group slots; boundary and triangle capacities remain explicit.

The default `layout: 'fixed'` reserves `T = max(0, 2*n-5)` triangle rows per group and `3*T`
boundary-edge rows per group, where `n` is the total input position count. Validity masks select
retained rows. With `layout: 'packed'`, reserve only `T` triangle rows and `3*T` boundary-edge
rows across all groups. Each list is compact and group-major; its validity is one in the used
prefix and zero in padding. `output.groups.triangleOffsets`, `triangleCounts`, `edgeOffsets` and
`edgeCounts` each have `groupCount` rows and describe ranges in the corresponding compact list.
An empty or fully removed group has count zero and the current prefix offset.
When the total input has fewer than three positions, reserve zero geometry rows; packed counts
and every group range are still written as zero. Resubmitting after all triangles are removed
clears the old compact geometry, validity and counts.
Zero-length logical views still need one physical row of backing storage for the published binding
helper: 12 bytes for `uint32x3` triangles, 8 for `uint32x2` edges, and 4 for scalar validity.

Packed `output.status.count` and `requiredCount` count boundary-edge rows, and `overflow` is zero
because this layout requires the full linear reservation. `output.status.converged` still has one
row per group: a nonconverged group contributes no triangles or edges. The packed reservation is
bounded by 715,827,882 total triangle rows for uint32 addressing, with device bindings imposing
lower limits. Both layouts use the same group-aware Delaunay build and retain original position rows.
All output fields, including the four packed range views, must use distinct buffers disjoint from
the inputs. Missing packed fields fail at construction with a contributor-prefixed diagnostic.
The grouped contributor snapshots its layout and nested output maps at construction while retaining
the supplied GPU views; later edits to the caller's props/maps do not change the validated graph.

{/* lens:GPUGroupConcaveHull */}

::lens{scenario=gpu-spatial-analysis.group-concave-hull rung=result caption="Inspect GPU output rows for the explicit synthetic example."}

::lens{scenario=gpu-spatial-analysis.group-concave-hull rung=graph caption="Follow the actual command graph, including intermediate stages and status outputs."}

## `GPUConstrainedDelaunayTriangulation`

flipMethod auto selects parallel candidate discovery and adjacency repair when the polygon and
command budget fit; serial retains reference flip ordering. Serial maximumFlips is 4,294,967,294;
parallel polygon and triangle counts are bounded by 536,870,911 and 1,431,655,765 respectively, with
device bindings imposing lower limits.

Polygon triangulation preserves ring constraints and performs legal Lawson edge flips, retaining validity and convergence diagnostics.

{/* lens:GPUConstrainedDelaunayTriangulation */}

::lens{scenario=gpu-spatial-analysis.constrained-delaunay-triangulation rung=result caption="Inspect GPU output rows for the explicit synthetic example."}

::lens{scenario=gpu-spatial-analysis.constrained-delaunay-triangulation rung=graph caption="Follow the actual command graph, including intermediate stages and status outputs."}

## `GPUH3CellIdentities`

Integer H3 topology derives six canonical directed-edge or vertex keys, including deleted pentagon slots; numerical interpolation is not involved.

{/* lens:GPUH3CellIdentities */}

::lens{scenario=gpu-spatial-analysis.h3-cell-identities rung=result caption="Inspect GPU output rows for the explicit synthetic example."}

::lens{scenario=gpu-spatial-analysis.h3-cell-identities rung=graph caption="Follow the actual command graph, including intermediate stages and status outputs."}

## `GPUBoundedFacilityAllocation`

Bounded facility-subset enumeration separates exact p-center certification from demand-order greedy capacitated allocation.

`GPUBoundedFacilityAllocation` captures its construction choices (`id`, `operation`,
`facilityCount`, `selectCount`) and input view bindings (`costs`, `demand`, `capacities`). It also
copies the nested `output` mapping for `selectedFacilities`, `assignments`, `objective` and
`status`. For example, after constructing a solver with `selectCount: 2`, assigning
`props.selectCount = 3` or replacing `props.output.objective` does not alter that solver's
validated enumeration or destination. Construct a new contributor to change those choices.
Graph-view identities are retained: later writes to the original costs, demand or capacity
buffers are visible when the compiled graph is resubmitted.

{/* lens:GPUBoundedFacilityAllocation */}

::lens{scenario=gpu-spatial-analysis.bounded-facility-allocation rung=result caption="Inspect GPU output rows for the explicit synthetic example."}

::lens{scenario=gpu-spatial-analysis.bounded-facility-allocation rung=graph caption="Follow the actual command graph, including intermediate stages and status outputs."}

## `addZonalDistributionRecipe`

Composes finite-value filtering, dense zone grouping, ordered quantiles and deterministic modes; a graph explains the separate reductions.

{/* lens:addZonalDistributionRecipe */}

::lens{scenario=gpu-spatial-analysis.zonal-distribution-recipe rung=result caption="Inspect GPU output rows for the explicit synthetic example."}

::lens{scenario=gpu-spatial-analysis.zonal-distribution-recipe rung=graph caption="Follow the actual command graph, including intermediate stages and status outputs."}

## `addRasterZonalDistributionRecipe`

Native nodata is filtered before scale/offset calibration, then the zonal distribution stages run on calibrated values.

{/* lens:addRasterZonalDistributionRecipe */}

::lens{scenario=gpu-spatial-analysis.raster-zonal-distribution-recipe rung=result caption="Inspect GPU output rows for the explicit synthetic example."}

::lens{scenario=gpu-spatial-analysis.raster-zonal-distribution-recipe rung=graph caption="Follow the actual command graph, including intermediate stages and status outputs."}

## `addExposureByZoneRecipe`

Exposure separates total population, hazard-observed population and threshold-exposed population, with explicit missing-support diagnostics.

{/* lens:addExposureByZoneRecipe */}

::lens{scenario=gpu-spatial-analysis.exposure-by-zone-recipe rung=result caption="Inspect GPU output rows for the explicit synthetic example."}

::lens{scenario=gpu-spatial-analysis.exposure-by-zone-recipe rung=graph caption="Follow the actual command graph, including intermediate stages and status outputs."}

## `addRegionalRasterChangeRecipe`

Aligned slice change detection feeds zone summaries on common support; cell areas, missing support and threshold validity remain separate outputs.

{/* lens:addRegionalRasterChangeRecipe */}

::lens{scenario=gpu-spatial-analysis.regional-raster-change-recipe rung=result caption="Inspect GPU output rows for the explicit synthetic example."}

::lens{scenario=gpu-spatial-analysis.regional-raster-change-recipe rung=graph caption="Follow the actual command graph, including intermediate stages and status outputs."}

## `addSurfacePreparationRecipe`

Bounded filling and optional rank filtering preserve original support provenance and report filled, filtered and unresolved cells separately.

{/* lens:addSurfacePreparationRecipe */}

::lens{scenario=gpu-spatial-analysis.surface-preparation-recipe rung=result caption="Inspect GPU output rows for the explicit synthetic example."}

::lens{scenario=gpu-spatial-analysis.surface-preparation-recipe rung=graph caption="Follow the actual command graph, including intermediate stages and status outputs."}


## `addInterpolationDiagnosticsRecipe`

Leave-one-out kriging produces residuals and variance-aware validation summaries with explicit invalid and standardized-count diagnostics.

{/* lens:addInterpolationDiagnosticsRecipe */}

::lens{scenario=gpu-spatial-analysis.interpolation-diagnostics-recipe rung=result caption="Inspect GPU output rows for the explicit synthetic example."}

::lens{scenario=gpu-spatial-analysis.interpolation-diagnostics-recipe rung=graph caption="Follow the actual command graph, including intermediate stages and status outputs."}

## `addDrainageNetworkRecipe`

D8 routing, stream extraction, downstream distance and reach assembly form a multi-stage drainage graph with convergence and capacity status.

{/* lens:addDrainageNetworkRecipe */}

::lens{scenario=gpu-spatial-analysis.drainage-network-recipe rung=result caption="Inspect GPU output rows for the explicit synthetic example."}

::lens{scenario=gpu-spatial-analysis.drainage-network-recipe rung=graph caption="Follow the actual command graph, including intermediate stages and status outputs."}

## `addLocalVariabilityRecipe`

Shared weights feed descriptive LOSH and analytic local Moran inference, preserving separate inference families and row validity.

{/* lens:addLocalVariabilityRecipe */}

::lens{scenario=gpu-spatial-analysis.local-variability-recipe rung=result caption="Inspect GPU output rows for the explicit synthetic example."}

::lens{scenario=gpu-spatial-analysis.local-variability-recipe rung=graph caption="Follow the actual command graph, including intermediate stages and status outputs."}

## `addCellFlowTopologyRecipe`

Original OD pairs feed conserved cell totals and a separate immediate-neighbor edge aggregation with exact H3 identities and boundaries.

{/* lens:addCellFlowTopologyRecipe */}

::lens{scenario=gpu-spatial-analysis.cell-flow-topology-recipe rung=result caption="Inspect GPU output rows for the explicit synthetic example."}

::lens{scenario=gpu-spatial-analysis.cell-flow-topology-recipe rung=graph caption="Follow the actual command graph, including intermediate stages and status outputs."}


## `GPULOSHResidualPermutationTest`

Inspect conditional randomization of a fixed LOSH normalized residual field with an explicit greater tail. This does not refit residuals or implement esda LOSH inference.

{/* lens:GPULOSHResidualPermutationTest */}

::lens{scenario=gpu-spatial-analysis.losh-residual-permutation-test rung=result caption="Inspect synthetic outputs and validity."}

::lens{scenario=gpu-spatial-analysis.losh-residual-permutation-test rung=graph caption="Inspect the actual GPU command graph."}
