# Area PRT: Ports, status, and the seams between contributors

## What was read

I reviewed the working tree on disk. The primary scope was the 22 TypeScript files under `modules/analysis/src/analysis-core/contracts` and `analysis-core/kernels/gpu-contributor-types.ts`, totaling 5,042 lines by `wc -l modules/analysis/src/analysis-core/{contracts/*.ts,kernels/gpu-contributor-types.ts}`.

I read the contract barrel, shared contributor types, status vocabulary, cost-matrix result, and contract-name registry in full. I sampled the other contract files at their declarations, validators, constructors, or return sites. I parsed all 2,184 files under `modules/analysis/src` one at a time with `ts.createSourceFile`. The file count is reproducible with `rg --files modules/analysis/src -g '*.ts' | wc -l`. Parsing supplied the census. It did not substitute for reading implementations.

I traced the eight requested handoffs in source, including caller-side examples or specs where available. I also read the relevant parts of the contributor contract, authoring walkthrough, November 17 and 19 reviews, convention register, November 20 decisions, luma.gl 10 optimal-use review, and roadmap. For upstream behavior I inspected the installed public graph package and its source. I did not inspect every kernel or downstream application. No files were changed, no network was used, and no tests or gates were run. Device behavior and timing are **UNVERIFIED** in this review.

Below, source paths are relative to `modules/analysis/src`, test paths starting `test/` are relative to `modules/analysis`, and documentation paths are relative to the repository root.

## Census

### Which shared names actually cross a boundary?

The table covers public contract types defined in the primary scope whose names end in `Port`, `Context`, or `Result`, or contain `Status`. It includes `GPUNetworkCostMatrixResult`, whose defining file is in core but whose public export the lead’s census correctly locates in network. I included `GPUCompactOutput` because it is the canonical compact port despite its suffix.

**I/O/X are distinct source-file counts by usage pattern.** I means a reference in a `*Props` declaration outside an `output` or `outputs` property. O means a reference in a `*Output` or `*Outputs` declaration or beneath such a property. X covers the remaining references, including named intermediate types, getters, function returns, and validators. A file may appear in multiple columns. The census excludes the 23 defining-scope files so a type does not establish its own adoption. A zero means no direct typed reference of that pattern. Structural assignment, inference, and inheritance can still carry the contract.

The counting script used this visitor over `rg --files modules/analysis/src -g '*.ts'`, with a fresh source file per iteration. `record` adds the filename to a set keyed by name and direction. The public-name filter used the lead’s `exports.json` and the defining modules’ `export type` declarations.

```js
function visit(node, direction = 'X') {
  if (ts.isTypeAliasDeclaration(node) || ts.isInterfaceDeclaration(node)) {
    const name = node.name.text;
    direction = /Props$/.test(name) ? 'I' : /Outputs?$/.test(name) ? 'O' : 'X';
  }
  if (ts.isPropertySignature(node) && /^outputs?$/.test(node.name.getText(source))) {
    direction = 'O';
  }
  const name = ts.isTypeReferenceNode(node) ? node.typeName :
    ts.isExpressionWithTypeArguments(node) ? node.expression :
    ts.isImportTypeNode(node) ? node.qualifier : undefined;
  if (name && contractNames.has(name.getText(source))) {
    record(name.getText(source), direction, filename);
  }
  ts.forEachChild(node, child => visit(child, direction));
}
```

All names in the table have the `GPU` prefix. The last column identifies the actual route or explains why the syntactic count needs interpretation.

| Contract | I/O/X | Producer, consumer, or role |
|---|---:|---|
| `CompactOutput` | 1/30/8 | Key lookup, time filters, flow aggregation, selection and other compact writers. Gather accepts unmatched rows in this shape. |
| `CompactPairPort` | 1/2/3 | Spatial join candidates and predicate join publish pairs. Pair gather consumes them. |
| `SpatialWeightsPort` | 0/0/1 | Base of `GPUSpatialWeights`. Builders publish the richer type and statistics consume it. |
| `CellTablePort` | 0/0/1 | Base of `GPUCellTable`, shared by aggregation and rollup. |
| `ClassifiedValuesPort` | 0/0/1 | Class assignment publishes a narrowed version. Transition matrix takes separate inputs. |
| `SampledSurfacePort` | 0/0/1 | Point density exposes `.surface`. No second file names the type. |
| `PointGeometryPort` | 5/0/5 | Selection, point-in-polygon and recipe inputs. |
| `LineGeometryPort` | 0/0/6 | Line split, intersection and nearest-feature types use it through derived shapes. |
| `PolygonGeometryPort` | 12/3/17 | Ring assembly and overlay outputs, geometry validation, make-valid and other polygon consumers. |
| `MultipartPointGeometryPort` | 3/0/2 | Buffer selection, point-in-polygon and choropleth inputs. |
| `MultipartLineGeometryPort` | 0/0/1 | Intersection types name it directly. The shared multipart union also contains it. |
| `MultipartGeometryPort` | 0/0/5 | Nearest-feature and spatial-join dispatch and preparation. |
| `TrajectoryGeometryPort` | 1/0/1 | Zone events and fleet dwell, also used through packed trajectory fields. |
| `FeatureGeometryPort` | 0/0/0 | Central union used inside the excluded defining scope by packed ports and validators. |
| `PackedGeometryPort` | 12/2/19 | Concrete packed topology shared by geometry producers and consumers. |
| `GeneratedGeometryPort` | 0/0/2 | Rectangle clip’s result getter and line split’s piece type. Their provenance meanings differ. |
| `NodedNetworkTopologyPort` | 1/0/2 | Noding’s getter returns it. Cost matrix consumes it. The getter uses an inline `import()` type. |
| `NetworkCostMatrixResult` | 2/0/2 | Matrix getter to accessibility and the spatial location-allocation adapter. |
| `StatusScalar` | 13/17/29 | Physical view used by spatial, raster and splat declarations. |
| `CardinalityPort` | 1/18/5 | Group tables, compact geometry and selections publish readable counts. |
| `OverflowStatusPort` | 3/25/10 | Group statistics, geometry, network, terrain, raster and splat writers. |
| `CandidateStatusPort` | 3/21/13 | K-shortest paths, spatial statistics and splat results distinguish intermediate loss. |
| `CompletenessStatusPort` | 0/1/1 | Bounded facility allocation and building adjacency name it. Many more spell `complete` inline. |
| `InvalidStatusPort` | 0/20/10 | Optimizers, dataframes, network, terrain, raster and splat use selected fields. |
| `IterationStatusPort` | 3/19/7 | Optimizers, network searches, terrain and splat consumers and writers. |
| `ApproximationStatusPort` | 0/8/1 | Louvain, simulation and raster or spatial estimates. |
| `UncertaintyStatusPort` | 1/1/0 | Drive-time catchment and island attachment. |
| `LonLatPolygonStatusPort` | 1/5/5 | Polygon classification, spatial joins, measures and their preparation. |
| `BoundedResultStatusPort` | 0/7/17 | Geometry and splat outputs specialize the vocabulary with `Pick`, `Required`, or intersections. |
| `VertexCountStatusPort` | 0/3/1 | Shared paths, line merge, segmentize and split. |
| `RingCountStatusPort` | 0/1/0 | Polygon overlay names it directly. Generated geometry inherits it. |
| `GeneratedGeometryStatusPort` | 0/0/0 | Component of `GeneratedGeometryPort` in the defining scope. |
| `SolverStatusPort` | 0/7/0 | Regression writers expose a required solver code and optional iteration fields. |
| `RecipeStageStatusPort` | 0/0/5 | Spatial and network recipe builders construct or annotate named stages. |
| `RecipeStatusPort` | 0/1/9 | Common recipe result and family-specific recipes. |
| `InferenceResultPort` | 0/0/0 | Catalog records cite it. Concrete statistics can satisfy the shape structurally. |
| `RegressionModelResult` | 0/0/6 | Model readers return it after host-side interpretation. |
| `RegressionModelStatus` | 0/0/0 | Member of the host model result, built centrally. |
| `SpatialContext` | 210/1/235 | Construction and validation across core, dataframe, geospatial, network, spatial, point-cloud, raster and splat. |
| `TemporalContext` | 23/0/24 | Calendar, spacetime, trajectory and raster-time inputs and conversion helpers. |
| `ResolvedRasterContext` | 0/0/0 | Returned by the shared raster resolver. Consumers can use its inferred return type. |

The same visitor gives `GPUNetworkTopology` **13/0/5**, `GPUSpatialParameterSchema` **0/0/6**, `GPUPartitionDescriptor` **1/0/1**, and `GPUTilePartitionDescriptor` **0/0/0**. The direct row-partition user is spatial-join preparation. `GPUPartitionedGeometryPort` is marked `@internal` and omitted from the contract barrel. The public partition descriptor has an independently useful invariant, contiguous core ownership with bounded halos. Its presence does not establish that ordinary geometry contributors accept partitioned input. [Partition declarations and validator](modules/analysis/src/analysis-core/contracts/partitioning.ts:27)

### Row roles and contexts

For role names I filtered the lead’s export map by public `type` and defining `(file, name)`, parsed the corresponding `*Props` and `*Output` declarations, and counted `PropertySignature.name.getText(source)` with the case-sensitive patterns below. These are declaration occurrences, including nested literal fields and operation forms. An inherited property is not counted again at every use.

| Property pattern | Props | Output |
|---|---:|---:|
| `/Rows$/`, exact `rows` | 39, 2 | 47, 3 |
| `/Ids$/`, exact `ids` | 64, 10 | 29, 4 |
| `/Indices$/`, exact `indices` | 12, 4 | 11, 4 |
| `/Mask$/`, exact `mask` | 37, 166 | 18, 9 |
| `/Validity$/`, exact `validity` | 10, 40 | 29, 40 |

For context adoption I selected public `GPU*` classes declaring `getCommandNodes`, excluded `*Operation`, and inspected the constructor’s `props`, falling back to the matching `<Class>Props`. The syntax walk followed named aliases, intersections, unions, interface parents, and literal-key `Pick`/`Omit`, omitted output properties, and counted each class once per match. It recovered fields for **527 of 528** selected classes. The predicates `key === 'spatialContext'`, `'temporalContext'`, `'grid'`, and `'cellSizeMode'` yielded **204, 23, 106, and 32**. Direct input type text matching `\bGPURasterMetadata\b`, `\bGPURasterBand\b`, `\bPointCloudRasterGrid\b`, and `\bGPULocalFrame\b` yielded **98, 57, 4, and 1**. `/verticalDatum/i` matched a top-level input key on **6**. No top-level input type explicitly named `GPUSpatialFrame` in that selection, and no input key matched `/crs|coordinateReferenceSystem/i`. Frame and CRS normally sit inside another descriptor. These are syntactic counts. Full assignability through generic aliases, nested bands, and inherited producer methods is **UNVERIFIED**.

## Assessment

The strongest public interface in this area is `weights: builder.outputWeights`. A caller can recognize the scientific product, pass it by identity, retain its loss evidence, and stay entirely on the GPU. The axis-labelled network cost matrix and named recipe stages show the same discipline.

The main design problem is the use of the caller’s **writable destinations** as a substitute for the producer’s **readable result**. The two often coincide, which makes the exceptions hard to see. A caller can omit a join diagnostic that the producer subsequently allocates. A cost-table consumer needs the horizon captured during the build. A simplified splat scene can pass straight into a statistic while its upstream loss disappears from the statistic’s input contract.

**Freeze the readable scientific result at each supported handoff.** Specify its row domain, live extent, interpretation, and evidence. Keep the freedom to store that evidence in separate views, a packed record, or per-row flags. The graph already supplies the storage and scheduling mechanisms. The analysis library’s job is to say what those bytes establish.

## Findings

### PRT-01 Named status fields should survive the alpha. Their physical allocation should be producer-specific.

**Dimension** API design · **Weight** STRUCTURAL · **Who pays** caller and contributor author · **Known** KNOWN(STD-04, STA-13, c03, c08). The new evidence is the difference between the alignment recipe’s legal read aliases and splat density’s explicitly disallowed write aliases.

| Real operator and question | What the caller allocates and reads |
|---|---|
| **Predicate join. Did my finite planar point-to-point inner join retain every pair?** | Request the `pairs` output. Its destinations require separate logical `count` and `overflow` words. `outputPairs.status` also contains `candidateOverflow`, supplied by the caller or allocated by the join. Thus the minimal caller supplies two scalar views and receives three. With ordinary separate buffers, read the two flags and require both zero. Read the count as a third scalar only to consume the prefix. An explicitly requested outer aggregate `output.status.overflow` can answer the capacity question with one read. General polygon predicates also have classification and geographic evidence. Zero capacity loss alone cannot certify those decisions. [Public pair output](modules/analysis/src/gpu-spatial-analysis/spatial-join/gpu-spatial-predicate-join.ts:248) · [Graph-owned fallback](modules/analysis/src/gpu-spatial-analysis/spatial-join/gpu-spatial-predicate-join.ts:1075) · [Exact flag expressions](modules/analysis/src/gpu-spatial-analysis/spatial-join/gpu-spatial-predicate-join.ts:2150) |
| **AZP regionalization. Did the greedy solver reach its stopping condition?** | Supply one `uint32` view of at least `GPU_AZP_STATUS_LAYOUT.length` words. Read the four-word record once. Index `converged`, `iterationLimitReached`, `invalidCount`, and `iterationCount` by name. The reported convergence is for this local search from these initial labels. It is no claim of global optimality. The final writer sets convergence only for a valid stopped search. [Layout and result](modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/gpu-azp-regions.ts:147) · [Final writer](modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/gpu-azp-regions.ts:1293) |
| **Population-support alignment recipe. Is the support match one-to-one with no excluded source?** | The caller can supply **zero** status views. The recipe obtains one `uint32x4` row and creates four one-word read aliases. Read `alignment.status.complete` on the named alignment stage once for the answer. For all diagnostics in one read, the caller can supply and retain the packed destination. The GPU spec instead exercises the four returned aliases through copy nodes into one readout. It does not demonstrate a need for four transfers. [Allocation and stages](modules/analysis/src/gpu-spatial-analysis/landscape-ecology/segregation-counterfactual.ts:290) · [Readout fixture](modules/analysis/test/gpu-spatial-analysis/urban-ecology/population-support-alignment-result.spec.ts:29) |

The lead’s six-fields claim holds for six logical scalar bindings when a producer uses the named bag. It does **not** establish six caller allocations, six submissions, or six readbacks. The reverse assumption is also unsafe. Splat density rejects any two writable outputs backed by the same buffer, even at different offsets. The predicate join actually groups scalar writes in batches of six because two other bindings occupy slots. Packing can therefore affect declared command count as well as host convenience. Timing is **UNVERIFIED**. [Splat output validation](modules/analysis/src/splat-analysis/operations/gpu-splat-density.ts:335) · [Join scalar publication](modules/analysis/src/gpu-spatial-analysis/spatial-join/gpu-spatial-predicate-join.ts:2130)

**Proposal, M for the pilot.** Keep named fields for graph consumers. Where an operator naturally writes a summary in one pass, write one packed binding and expose named *read* aliases. Offer a pure, scoped decoder that accepts exact logical bytes or typed words and retains the raw evidence. Keep `status.count` independently usable for indirect work. Migrate AZP and alignment first. Adding layouts and decoders is nonbreaking and deletes caller-side offset arithmetic. Changing existing writable destinations across the library would be breaking, expensive, and unnecessary.

There is a concrete documentation correction now. The contributor contract promises `recipe.packedStatus`; the current return object omits it, and the test explicitly asserts its absence. Update the contract, changelog wording and STD-11 to describe the actual route. Decision 26 removed duplicate legacy status views where a named port exists. Documenting how to retain the supplied packed destination respects that decision. [Contributor contract](dev-docs/contributor-contract.md:42) · [Return object](modules/analysis/src/gpu-spatial-analysis/landscape-ecology/segregation-counterfactual.ts:311) · [Explicit negative assertion](modules/analysis/test/gpu-spatial-analysis/urban-ecology/population-support-alignment-result.node.spec.ts:59)

### PRT-02 Optional destinations and optional evidence have different meanings

**Dimension** interface design · **Weight** STRUCTURAL · **Who pays** caller and downstream package · **Known** KNOWN(c03, CMP-01, d02). Finalized joins now demonstrate how to make optional allocation compatible with guaranteed evidence. The splat scene exposes the remaining distinction particularly clearly.

`GPUCompletenessStatusPort.complete?` says omission provides no certificate. `GPUCardinalityPort.count` and `GPUOverflowStatusPort.overflow` are required. The blanket description “almost every field is optional” overlooks the contracts that already impose stronger requirements. The OLS joined-table adapter demands `matched` and `status.complete`, then suppresses training rows on incomplete input. Map matching deliberately accepts an absent retained-table certificate and falls back to A*. Both are defensible. A third behavior, treating a missing observation as a zero loss flag, requires an explicit interpretation of the input’s origin. [Status vocabulary](modules/analysis/src/analysis-core/contracts/status.ts:34) · [Required cardinality](modules/analysis/src/analysis-core/kernels/gpu-contributor-types.ts:22) · [OLS adapter](modules/analysis/src/gpu-spatial-analysis/spatial-regression/ordinary-least-squares-composition.ts:19) · [Map-matching fallback](modules/analysis/src/gpu-network/map-matching/gpu-map-matching.ts:317)

Splat simplification makes the distinction visible without any repacking. Its output is assignable to `GPUSplatScene`. Its mask describes the retained prefix. The scene snapshot captures positions, scales, rotations, opacities, optional attributes and mask. It does not capture simplification’s `overflow`, `approximation`, or optional `complete`. A downstream statistic can be entirely valid **for the retained scene**. A caller reporting that statistic for the original capture must keep the prior status independently. The public splat guide acknowledges this duty. [Simplify result](modules/analysis/src/splat-analysis/operations/gpu-splat-simplify.ts:108) · [Scene snapshot](modules/analysis/src/splat-analysis/operations/splat-scene.ts:107) · [Consumer rules](docs/api/splat-analysis.md:4420)

**Proposal, M.** Give supported derived-result paths a readable evidence type with required fields wherever a consumer makes a completeness claim. Leave imported data and explicitly retained-subset analysis usable. `GPUMapMatchedEdgeVolumes` already distinguishes producer evidence from an explicit `'known-complete'` assertion for fixed external sequences. Pilot on simplified scenes and looked-up rows. An additive result getter is nonbreaking. Tightening an existing input that promises whole-source results breaks callers that supply only values. Migrate those graph declarations, website result displays, and tests together. This removes hand-carried status maps from the affirmative path. [Existing discriminated input](modules/analysis/src/gpu-network/flow-aggregation/gpu-map-matched-edge-volumes.ts:48)

### PRT-03 Generated geometry gives `sourceIds` incompatible meanings

**Dimension** ontology · **Weight** STRUCTURAL · **Who pays** caller · **Known** KNOWN(GEO-02, c02). The nearest-join fix is present. The new evidence is a contradiction between a shared generated-geometry declaration and a concrete specialization.

`GPUGeneratedGeometryPort.sourceIds` is documented as the **input feature row**. Rectangle clipping implements precisely that with `sourceIds: features.sourceRows`. Line splitting specializes the same base and documents `pieces.sourceIds` as the **caller identity** when available. The final metadata writer really does replace the feature row with `identities[feature]`. The optional `sourceFeatureRows` is the row-valued alternative. A generic inspector given a generated geometry result cannot use the common name to decide whether it may index the source table. A permutation of small application IDs is enough to defeat range checks. [Shared promise](modules/analysis/src/analysis-core/contracts/ports.ts:267) · [Rectangle result](modules/analysis/src/gpu-spatial-analysis/rectangle-clip/gpu-rectangle-clip.ts:376) · [Split result](modules/analysis/src/gpu-spatial-analysis/line-split/gpu-line-split.ts:81) · [Final identity write](modules/analysis/src/analysis-core/contracts/line-feature-provenance.ts:229)

The naming census shows broad adoption of `…Rows` and `…Ids`. The important counterexample occurs precisely where a named shared type ought to settle the question. Elsewhere nearest join exposes `neighborRows` alongside `neighborIds`, and pair gather rejects application-ID spellings for row inputs. Preserve the November 17 decision on branding. A documentation-only phantom parameter cannot reject a swap. A required brand on freshly allocated views would ask the allocator to vouch for data a shader has yet to write. [Nearest result](modules/analysis/src/gpu-spatial-analysis/spatial-join/gpu-nearest-feature-join.ts:141) · [Gather validation](modules/analysis/src/gpu-spatial-analysis/pair-gather/gpu-pair-gather.ts:181)

**Proposal, M, breaking.** Require `sourceFeatureRows` on the readable generated-provenance result and reserve `sourceFeatureIds` for identities. Preserve `sourcePartRows` for multipart geometry. Change rectangle clip, line split, dependent geometry stages, examples, capture bindings and documentation in one pre-alpha migration. Audit serialized field identities separately. This deletes a semantically ambiguous base member and, on the split path, the duplicate identity spelling.

### PRT-04 A handoff should have one authoritative input

**Dimension** API design · **Weight** SIGNIFICANT · **Who pays** caller and contributor author · **Known** KNOWN(CMP-08, c10). Live noded topology now exists. Callers still bind its CSR a second time.

The eight requested handoffs have materially different contracts. These are construction fragments. `rest` denotes unrelated required settings or destinations. The “direct” judgment concerns the handoff itself.

| Handoff | Code a caller writes today | Judgment |
|---|---|---|
| Weights → autocorrelation | `new GPULocalMoran({...rest, weights: builder.outputWeights})` | **Direct.** The consumer receives the CSR, construction metadata and attached evidence. [Lattice producer](modules/analysis/src/gpu-spatial-analysis/spatial-weights/gpu-lattice-weights.ts:125) · [Moran input](modules/analysis/src/gpu-spatial-analysis/spatial-autocorrelation/gpu-local-moran.ts:159) |
| Predicate join → pair gather | `const pairs = join.outputPairs; if (pairs) graph.add(new GPUPairGather({...rest, pairs}));` | **Direct.** Use the published object so the graph-owned candidate flag travels with the rows. Reusing the original destination object can omit that flag. [Publisher](modules/analysis/src/gpu-spatial-analysis/spatial-join/gpu-spatial-predicate-join.ts:1080) · [Consumer](modules/analysis/src/gpu-spatial-analysis/pair-gather/gpu-pair-gather.ts:105) |
| Noding → routing | `const n = noding.outputTopology; new GPUNetworkCostMatrix({...rest, topology: n.topology, nodedTopology: n, output: {costs, status: {converged, sourceComplete}}})` | **Direct result, doubled input.** This is the documented node-cost routing path. The distinct point-routing class requires allowed turns, edge costs, edge queries and fractions. It cannot take the node CSR as its whole input. [Matrix fixture](modules/analysis/test/gpu-network/network-accessibility/gpu-network-cost-matrix.spec.ts:81) · [Point routing](modules/analysis/src/gpu-network/network-optimization/gpu-network-point-routing.ts:49) |
| Cost table → map matching | `routeTable: {offsets, targets, costs, costLimit: builtCostLimit, status: {complete}}` | **Rebuilt.** The snapshot of the build horizon has a different property name, and the writer exposes it optionally. Across graphs, import the same retained allocations into each graph. Reusing graph views from the build graph is insufficient. [Producer](modules/analysis/src/gpu-network/network-cost-table/gpu-network-cost-table.ts:73) · [Retained example](docs/api/gpu-network/operators.md:2098) |
| Classified points → DEM | `new GPUPointCloudSurfaces({positions, classifications: supportedClassifications, grid, output: surfaces})` | **Adapted.** For raw trusted classes, the classes column suffices. For Ground output, the showcase first combines `outputClassifications` and per-point status using its own `createSupportedGroundClassesNode`. The Surfaces constructor has no classification-status property. [Ground output](modules/analysis/src/pointcloud-analysis/operations/gpu-pointcloud-ground.ts:95) · [Actual caller](examples/deck/spatial-analysis-showcase/src/scenes/terrain/lidar-ground.compute.ts:416) |
| DEM → flow → watershed | `graph.add(new GPUPointCloudCoverageValidity({coverage: surfaces.coverage, output: validity})); const grid = getRasterMetadataFromPointCloudGrid(pointGrid); const elevation = makeGPURasterBand(surfaces.terrain, grid, {validity: validity.terrainValidity});` Then pass `{grid, elevation, ...}` to flow and `{grid, flowDirections: flowOutput.flowDirections, ...}` to watershed. | **Adapted DEM, direct D8 column.** The recipe separately retains fill, flat-routing, accumulation and catchment evidence. The watershed’s convergence applies to tracing the supplied directions. [DEM example](docs/api/pointcloud-analysis.md:358) · [Drainage composition](modules/analysis/src/gpu-spatial-analysis/recipes/drainage-network-recipe.ts:96) |
| Key lookup → group statistics | With requested lookup columns, `new GPUGroupStatistics({...rest, keys: lookupOutput.rightRows, mask: lookupOutput.matched})` groups left observations by matched right row. The documented cell-period route first computes `row * periodCount + period` for matched rows. | **Columns, no whole-result input.** `matched` describes retained keys. A lookup over an incomplete right table needs its completeness evidence kept with any claim about the full population. In the opposite direction, `rightTable` already carries grouped keys and loss. [Lookup](modules/analysis/src/dataframe-analysis/key-join/gpu-key-join.ts:135) · [Grouping](modules/analysis/src/dataframe-analysis/group-statistics/gpu-group-statistics.ts:225) · [Documented composition](docs/api/gpu-dataframe-analysis.md:2768) |
| Splat scene → statistic | `new GPUSplatShapeStatistics({...rest, scene: simplifyOutput})` | **Direct for retained rows.** The compact scene mask travels. The original scene’s completeness still has to travel separately. [Documented scene reuse](docs/api/splat-analysis.md:2467) · [Statistic input](modules/analysis/src/splat-analysis/operations/gpu-splat-shape-statistics.ts:166) |

**Proposal, M.** Let the matrix accept either an exact-size CSR or a noding result as its authoritative network input. Derive the CSR from the latter. Give retained cost tables a producer-owned readable descriptor with the captured horizon and certificate, and an explicit route for rebinding retained buffers into another graph. This preserves the distinction between changing the requested cutoff and rebuilding the table. Replacing the double-input matrix form is breaking. Migrate the matrix operation, disruption recipes, docs and network fixtures. The table descriptor is additive. Together they delete duplicate bindings, identity comparisons and repeated route-table object assembly.

### PRT-05 The point-cloud neighborhood encoding has acquired a second owner in splat

**Dimension** implementation · **Weight** SIGNIFICANT · **Who pays** maintainer and contributor author · **Known** KNOWN(SPL-10) for query order. The independent bit definitions are **NEW**.

The point-cloud producer defines status values `1`, `2`, and `4` and uses those constants in its decoder and shader. Splat density separately defines `NEIGHBOR_TRUNCATED = 2` and `NEIGHBOR_COVERAGE_BITS = 1 | 4`. Splat outlier detection also defines its own truncation value. The splat-side port explains scene-order requirements, while the producer output alone carries neither the query map nor the list capacity. Copying the right views with the wrong query order can pass shape validation. [Point-cloud definitions](modules/analysis/src/pointcloud-analysis/operations/gpu-pointcloud-neighborhoods.ts:150) · [Splat port](modules/analysis/src/splat-analysis/operations/splat-neighbors-port.ts:19) · [Density interpretation](modules/analysis/src/splat-analysis/operations/gpu-splat-density.ts:67) · [Outlier interpretation](modules/analysis/src/splat-analysis/operations/splat-outlier-nodes.ts:62)

**Proposal, M.** Put the fixed-stride neighborhood result and its flag values in one analysis-owned module below both families. Have the producer publish capacity and query order alongside indices, counts, distances and status. Represent identity order separately from explicitly mapped queries. Splat consumers can accept the identity-order result directly. A producer getter and shared private constants are nonbreaking. Requiring the order discriminator on externally constructed lists is breaking and should migrate splat callers and fixtures before publication. This deletes duplicate bit literals and comments that currently carry an executable dependency.

### PRT-06 The coordinate models are coherent individually. Elevation products need a typed crossing.

**Dimension** interface design · **Weight** SIGNIFICANT · **Who pays** caller and downstream package · **Known** KNOWN(UNI-01, STD-06, SPL-12). The point-cloud affine and validity conversions now exist. Splat also has an affine helper. The remaining gap is the product carrying the converted band, grid and declared datum together.

`GPUSpatialContext` describes coordinate space, metric, edge model and output units. `GPUSpatialFrame` identifies projected storage, including relative origin. `GPULocalFrame` also provides projection functions. `GPUTemporalContext` describes the unit, epoch, encoding and axis of a time column. The spatial compatibility check distinguishes different relative storage origins. Temporal compatibility deliberately compares instants independently of time zone and axis spacing. These are different questions with good independent answers. [Spatial context](modules/analysis/src/analysis-core/contracts/spatial-context.ts:48) · [Origin comparison](modules/analysis/src/analysis-core/contracts/spatial-context.ts:652) · [Temporal comparison](modules/analysis/src/analysis-core/contracts/temporal-context.ts:139)

The upstream boundary is sensible. math.gl supplies CRS normalization, signatures and projection metadata. Published `@luma.gl/graph/gpu-project-crs` prepares and plans transformations. The analysis contracts use those facts to decide whether a particular measurement is meaningful. The raster grid separately specifies pixel placement and interpretation. A CRS transformation cannot decide whether a coverage bit validates a ground elevation, whether heights share a vertical datum, or whether an equal-area frame is suitable for a distance operation. [Analysis CRS adapter](modules/analysis/src/analysis-core/contracts/spatial-frame-crs.ts:51) · [Installed public projection entry](node_modules/@luma.gl/graph/src/gpu-project/crs.ts:16) · [Installed raster metadata](node_modules/@luma.gl/graph/src/gpu-raster/types.ts:67)

The concrete gap is visible in `makeGPURasterBand`. It accepts `verticalDatum`, writes the property, then returns the upstream `GPURasterBufferBand` type, which does not declare it. The resolver recovers it with a cast. Meanwhile, point-cloud conversion has to preserve the rounded grid origin and distinguish ground coverage from occupancy. Splat grids declare the north edge directly. These facts belong with the resulting elevation product. Runtime grid parameters also matter: a host affine constructed once cannot describe a point-cloud origin that changes on replay. [Band return](modules/analysis/src/raster-analysis/raster-grid/gpu-raster-grid.ts:125) · [Datum recovery](modules/analysis/src/analysis-core/contracts/vertical-datum.ts:37) · [Point-cloud affine](modules/analysis/src/pointcloud-analysis/operations/gpu-pointcloud-surfaces.ts:117) · [Splat affine](modules/analysis/src/splat-analysis/operations/splat-camera.ts:627)

**Proposal, M, additive.** Publish a borrowed elevation result carrying the upstream band and grid, plus declared vertical datum. Start with the fixed-grid DEM path and `GPUSplatToDSM`. Call the existing coverage and affine conversions. Specify separately how a changing affine reaches a downstream operator. Migrate the point-cloud example, splat bridge and drainage recipe first. This deletes repeated assembly and the need for callers to recover hidden metadata. A universal space-time context would add fields unrelated to most operators.

### PRT-07 A shared type earns its place through a usable consumer

**Dimension** information architecture · **Weight** SIGNIFICANT · **Who pays** contributor author · **Known** NEW.

A single direct user can be a meaningful contract. `GPUSpatialWeightsPort` is inherited by the widely exchanged `GPUSpatialWeights`. `GPURegressionModelStatus` is embedded in a public host result. Neither should be removed on the strength of a reference count.

`GPUClassifiedValuesPort` is a different case. Its one publisher exposes a device-resident `classCount` and potentially chunked classes. The advertised transition workflow needs a host `classCount`, a packed period-major classes view, and a location mask across periods. The caller needs to know more than the names of the columns. Likewise `GPUInferenceResultPort` requires only `statistic`, so a local statistic and a global summary can both qualify while their result domains differ. The catalog marks the contract proven for Local Geary, Spatial Pearson and Gamma. That establishes little about substituting one result for another. [Class result](modules/analysis/src/gpu-spatial-analysis/distribution-dynamics/gpu-class-assignment.ts:124) · [Transition requirements](modules/analysis/src/gpu-spatial-analysis/distribution-dynamics/gpu-transition-matrix.ts:69) · [Inference shape](modules/analysis/src/analysis-core/contracts/inference.ts:63) · [Catalog claims](modules/analysis/src/gpu-spatial-analysis/ontology/spatial-analysis-operators.ts:886)

**Proposal, S for classification and catalog wording.** Record the actual consuming property, accepted row domain, and whether the handoff needs an adapter. Keep a one-producer shape with that producer when it has no independent consumer. For classification, document the host cardinality and period assembly before promising transition-matrix composition. Correcting the catalog is nonbreaking. Relocating a public type is breaking and only worthwhile after migrating imports in documentation and consumers. This removes unsupported interoperability claims without disturbing working types.

### PRT-08 Layout knowledge reaches the operation form more reliably than the writer

**Dimension** code quality · **Weight** SIGNIFICANT · **Who pays** maintainer · **Known** KNOWN(STA-13, c08). The five decided `_STATUS_LAYOUT` names are in place. AZP still demonstrates an avoidable second encoding of the same layout.

`rg -n 'export const GPU_(LOCATION_ALLOCATION|MINIMUM_SPANNING_TREE|AZP|WARD|MAX_P)_STATUS_LAYOUT' modules/analysis/src` finds all five renamed maps. AZP uses its map for destination size, the GPU operation’s declared length, CPU result publication, and documented host interpretation. The GPU writer still spells `statusOffset + 1u`, `+ 2u`, and `+ 3u`. Changing the map can therefore change both caller and CPU interpretation while leaving the GPU writer unchanged. K-shortest paths provides a better precedent for dimensions: the direct contributor, operation, CPU form and decoder call the same layout function, and the docs show callers invoking it. [AZP operation](modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/gpu-azp-regions-operation.ts:93) · [CPU publication](modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/cpu-azp-regions-operation.ts:346) · [GPU publication](modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/gpu-azp-regions.ts:1293) · [K-shortest layout and decoder](modules/analysis/src/gpu-network/k-shortest-paths/k-shortest-paths-output.ts:112)

**Proposal, S, nonbreaking.** Interpolate named word offsets into the AZP writer and use the same layout to decode host reads. Preserve the existing word order. Pin an independent raw-word fixture so a mistaken coordinated change cannot pass a writer-to-reader round trip. This deletes numeric offsets without introducing a new schema framework. The parameter-schema code already demonstrates validating and freezing named offsets once. [Parameter schema](modules/analysis/src/analysis-core/contracts/parameter-schema.ts:46)

## Keep

- **Caller-owned destinations, borrowed GPU results, explicit readback.** A chain can use the result without any host transfer. At the host boundary `readPackedBuffer` accepts a byte offset and element count and checks the logical range. [Packed reader](modules/analysis/src/analysis-core/kernels/packed-readback.ts:129)
- **Distinct evidence for distinct questions.** `requiredCount` can be a lower bound after candidate loss. A converged route search can have an incomplete source network. A valid retained row can belong to a truncated result. These distinctions should survive every migration. [Cardinality semantics](modules/analysis/src/analysis-core/kernels/gpu-contributor-types.ts:22) · [Network handoff](modules/analysis/src/analysis-core/contracts/network-topology.ts:49)
- **Domain-specific interpretation.** Keep the regression model result, per-model decoders, temporal context, and the graph-native packed geometry types. They express scientific meaning that neither the storage format nor a universal status code can supply. [Model result](modules/analysis/src/analysis-core/contracts/model-result.ts:133) · [Packed geometry](modules/analysis/src/analysis-core/contracts/ports.ts:164)

## Top five, in order

1. **Make the producer’s readable result authoritative.** Pilot on noded topology and retained cost tables. Remove the second CSR binding and the hand-renamed horizon.
2. **Freeze scoped evidence and producer-owned layouts.** Pilot on AZP and alignment. Keep GPU-readable named fields and make a single host read possible where the physical layout permits it.
3. **Separate generated feature rows from application identities.** Do the breaking provenance migration before callers persist either meaning under `sourceIds`.
4. **Give point-cloud neighborhoods one published interpretation across point cloud and splat.** Carry capacity and query order with the views.
5. **Publish fixed-grid elevation products.** Reuse the existing affine and validity adapters, and carry vertical datum through the typed handoff.

The first three are the migrations with the best return. I would freeze the following **type relationships** for the alpha. These sketches describe analysis-owned products using existing upstream views. They need no new graph, buffer, or readback abstraction.

```ts
type StatusWord = GraphDataView<'uint32'>;

type CompactPairsResult = Readonly<{
  leftRows: GraphDataView<'uint32'>;
  rightRows: GraphDataView<'uint32'>;
  status: Readonly<{
    count: StatusWord;
    overflow: StatusWord;
    candidateOverflow: StatusWord;
    requiredCount?: StatusWord;
  }>;
}>;

type DecodedEvidence = Readonly<{
  scope: 'row' | 'query' | 'stage' | 'result';
  subject: string;
  state: 'complete' | 'incomplete' | 'unknown';
  causes: readonly string[];
  rawWords: Uint32Array;
}>;

type GeneratedFeatureProvenance = Readonly<{
  sourceFeatureRows: GPUUint32Rows;
  sourceFeatureIds?: GPUUint32Rows;
  sourcePartRows?: GPUUint32Rows;
}>;

type RoutingNetworkInput =
  | {topology: GPUNetworkTopology; nodedTopology?: never}
  | {nodedTopology: GPUNodedNetworkTopologyPort; topology?: never};

type ElevationResult = Readonly<{
  grid: GPURasterMetadata;
  band: GPURasterBand<'float32'>;
  verticalDatum?: string;
}>;
```

The critical choice in the sketch is that `candidateOverflow` is guaranteed on the *published predicate-pair result*. The caller may still omit its writable destination. Conversely, a decoder may return `unknown` when its producer never established the requested fact. Neither a missing destination nor an all-zero arbitrary code word should silently become a positive certificate.

## Questions for the maintainer

- For statistics over derived splat scenes, is the promised population the retained scene or the original capture? That answer determines which upstream evidence the statistic must expose.
- Should an externally supplied fixed table be allowed to assert completeness explicitly, as map-matched edge volumes already permits, or must consumers that certify a whole result always receive producer evidence?
- Which generated-geometry fields are already persisted in captures? Those serialized identities determine the migration work for the `sourceFeatureRows` correction.

## Appendix: defects noticed in passing

No new wrong numerical result was established. The verified documentation discrepancy is the `packedStatus` promise in `dev-docs/contributor-contract.md:48`, `dev-docs/roadmap.md:493`, and `CHANGELOG.md:276` against the return object and explicit negative test cited in PRT-01.