# React suite review

The suite serves three callers: an application running analysis, a person exploring data
and an author designing a workflow. They can share results without sharing a renderer or
an execution model. The most important API distinction is what the caller owns.

| Boundary | Finding | Decision and evidence |
| --- | --- | --- |
| Runtime and graph construction | Composing independent hooks introduced React commits between steps. Reusing a mutable output after rebinding or device loss could display stale results. | [Typed stages](LOGICAL-GRAPHS.md#connect-existing-pipelines) share an outer pipeline subscription. Graph results report freshness separately from retention. [Composition tests](test/composition.node.spec.ts) cover mapping, rollback and retirement. |
| Domain adapters | A failed read cached as a rejected promise could permanently disable inspection. Status objects could be mutated by a consumer. | [Dataframe](DATAFRAME.md), [geometry](GEOMETRY.md), [network](NETWORK.md) and [splat](SPLAT.md) expose freshness checks; inspection failures can be retried. Setup keys, allocation and readback stay domain-specific. |
| Statistics and charts | Quantiles, descriptive values and regression were tied to presentation. Different missing-row policies can silently change comparisons. | [Host statistics](STATISTICS.md) are functions on numeric columns. Linked plots use original row IDs, complete pairs, explicit undefined statistics and keyboard controls. These summaries are not inferential tests. |
| Map and workspace | A component owned both mutable UI state and the whole layer history. A late import could replace a newer edit. Selection could remain on a filtered-out row. | [One controller](WORKSPACE.md) owns updates, row membership and history. The view owns camera and panels. [Host integration test](test/workspace.spec.ts) exercises both from the same parent. |
| Spatial semantics | A bounding-box center misses intersecting lines and may fall outside a polygon. Counting points alone discards measured attributes. | [Map selection](MAP.md) has explicit center and intersection modes. Point summaries distinguish all positions from valid numeric observations. Lengths and areas account for parts and holes. |
| Planning and discovery | A catalog type match is not proof of a runnable edge. Imported values could outlive an input signature. | [Plan inspection](OPERATORS.md) separates structural parsing, signature checks, named bindings and loading. The example passes edited drafts to a controlled planner. No code in a plan is evaluated. |

## Boundaries retained

- **Declarative does not mean fused.** `composePipeline` sequences existing sessions. For one
  submission use `defineCommandPipeline`. `withPipelineRecord` records intent, not a GPU capture.
  A version 1 `PipelinePlan` describes an ordered sequence with optional adjacent links, not
  the full set of graphs that TypeScript can express.
- **Views borrow resources.** A Deck layer may need retained storage after a React subscription
  ends. Retention keeps storage alive, not immutable. Raster, terrain, interpolation, point-cloud
  and GeoArrow adapters retain their specific layouts and input requirements. No hidden bulk
  GPU readback bridges them to the host GIS.
- **The local map is not a tile server.** GeoJSON is in memory, geographic and rendered as a
  single Web Mercator world. Split antimeridian-crossing polygons before planar joins. An
  indexed distance band is still limited by edge density. Use a domain pipeline for large
  resident jobs. The map uses Web Mercator for display. Use a dedicated CRS transform for survey work.
- **Compatibility.** Existing entry points and version 1 files remain. Supply a definite map
  height. Date-times without offsets now use UTC, and numeric attributes use finite decimal
  syntax rather than JavaScript-specific literals. A map file includes the underlying features;
  use filtered GeoJSON when only matching features should leave the application.

## Verification scope

Use `yarn test-family modules/react/test` for the scoped typecheck, Node and headless
tests. `yarn workspace @luma-contributors/react-spatial-analysis smoke` exercises the
built example including GPU counters, file round trips and a mobile viewport. Catalog
resolution checks that exports exist, not that every possible input combination is valid.
Neither command substitutes for the repository's `yarn verify` merge gate.
