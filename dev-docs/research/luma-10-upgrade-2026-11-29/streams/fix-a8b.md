I agreed with the **REVERT** verdict. `GPUCellGeometry` again uses one local decode pass per nonempty chunk for all six cell families. The revert restores H3 kernel provenance and removes the published boundary path that can introduce nearly 360° edges in Kepler. GPU readback for the new regressions is pending. [gpu-cell-geometry.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-spatial-analysis/cell-indexing/gpu-cell-geometry.ts:299)

### Changes and restored expectations

- `cell-indexing.node.spec.ts:302` restores the eight-row H3 graph from upload, published boundary, published center, and geometry to upload and geometry. Node types change from `[copy, compute, compute, compute]` to `[copy, compute]`. The invocation pin changes from `[64, 256, 8]` to `8` because the single decode dispatch processes eight logical rows. [Spec](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/test/gpu-spatial-analysis/cell-indexing/cell-indexing.node.spec.ts:302)
- `gpu-cell-geometry-chunks.node.spec.ts:352` restores the `[1, 4, 2]` fixture from nine compute passes and seven distinct shader sources to three compute passes sharing one source. Each nonempty chunk runs the same decode shader with its own parameters. [Spec](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/test/gpu-spatial-analysis/cell-indexing/gpu-cell-geometry-chunks.node.spec.ts:352)
- `gpu-cell-geometry-chunks.spec.ts:327` replaces the large-chunk test’s six-node and WGSL-call assertions with GPU readback. The final row of the 1,677,721-row chunk must match all ten h3-js vertices for `0x830800fffffffff` in order. The preceding invalid row must clear its sentinel values. [Spec](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/test/gpu-spatial-analysis/cell-indexing/gpu-cell-geometry-chunks.spec.ts:327)
- `gpu-cell-geometry.spec.ts:494` checks raw longitude for `0x8ff3ae556185a8e` alongside the h3-js angular comparison. All six CPU longitudes are positive and span about `0.0000527°`. The six-family boundary comparisons and their tolerances were preserved. [Spec](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/test/gpu-spatial-analysis/cell-indexing/gpu-cell-geometry.spec.ts:494)
- `cell-kernel-recording.node.spec.ts:23` adds an H3 center-and-boundary case that verifies decode source, dispatch dimensions, and output bindings in the computation record. Before the revert it failed with six compute passes for two chunks. It passes with the restored two passes. [Spec](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/test/gpu-spatial-analysis/cell-indexing/cell-kernel-recording.node.spec.ts:23)

### Checks

The broader Node run passed **840 tests across 30 files**. The final focused rerun passed **33 tests across three files**.

```sh
yarn vitest run --project node \
  modules/analysis/test/gpu-spatial-analysis/cell-indexing/*.node.spec.ts \
  modules/analysis/test/gpu-spatial-analysis/recipes/hot-spot-analysis-recipe.node.spec.ts \
  modules/analysis/test/computation-record/selected-kernel-provenance-review.node.spec.ts \
  modules/analysis/test/analysis-core/{kernel-audit-cells-and-joins,official-wgsl-copies}.node.spec.ts \
  modules/kepler/test/{catalog-platform4-new-bindings,catalog-dggs-precision,catalog-dggs-sum-publication}.node.spec.ts \
  modules/lenses/test/gpu-spatial-analysis/computation-pack/s3-cells-pack.node.spec.ts \
  modules/lenses/test/computation-lenses/s3-geometry-scenarios.node.spec.ts

yarn vitest run --project node \
  modules/analysis/test/gpu-spatial-analysis/cell-indexing/{cell-indexing,cell-kernel-recording,gpu-cell-geometry-chunks}.node.spec.ts
```

`node node_modules/typescript/bin/tsc -p .typecheck/a8b/tsconfig.json` exited 2 before and after the revert with the same 18 `TS4111` diagnostics. Bracket access is needed in four unowned files. [spherical-observation-support.compute.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/spatial-analysis-showcase/src/scenes/cells/spherical-observation-support.compute.ts:371) · [ocean-drifters-data.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/spatial-analysis-showcase/src/scenes/earth/ocean-drifters-data.ts:97) · [b12-tracks.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/spatial-analysis-showcase/src/scenes/movement/b12-tracks.ts:228) · [website cell-geometry.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/website/src/gpu/runs/entries/cells-index-join/cell-geometry.ts:34)

### Lead headless run

```sh
yarn vitest run --project headless \
  modules/analysis/test/gpu-spatial-analysis/cell-indexing/{gpu-cell-geometry,gpu-cell-geometry-chunks,h3-boundary-wgsl,rectangular-cell-measures}.spec.ts \
  modules/analysis/test/gpu-spatial-analysis/recipes/hot-spot-analysis-recipe.spec.ts \
  modules/kepler/test/catalog-platform4-new-gpu.spec.ts
```

### Upstream reports

- **H3 antimeridian.** For `0x8ff3ae556185a8e`, the reviewer’s float32 probe returned `−180°` at vertices 3 and 4 from the published projection and `+180°` locally. h3-js places every vertex on the positive-longitude branch. Kepler uses the raw coordinates, so the expected output keeps the narrow ring on that branch. Device confirmation is pending. [Published H3 projection](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/shaders/dist/modules/geospatial/dggs/dggs-wgsl.js:1950) · [Kepler ring writer](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/kepler/src/analysis/catalog-platform4-dggs.ts:343)
- **Decode provenance.** An H3 graph requesting centers and boundaries receives two published passes without `kernel` metadata. Both passes should expose shader source, dispatch dimensions, and bindings through graph preflight. [Boundary pass](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-dggs/gpu-dggs-cell-boundary.js:132) · [Projection pass](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-dggs/gpu-dggs-cell-projection.js:74)
- **Boundary layout and coverage.** At 1,677,721 H3 rows, ten open slots consume 134,217,680 bytes and fit a 128 MiB binding. Eleven closed slots need 147,639,448 bytes. The published API needs caller-stride open rings with clamped counts and zero padding. Quadbin support and H3 unit vectors and original-corner offsets are separate gaps. [Published boundary contract](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-dggs/gpu-dggs-cell-boundary.d.ts:15)
- **S2 axes and invalid centers.** S2 cell `0x4400000000000000` reaches `atan2(0, 0)` at the north-pole corner. It needs deterministic `0°` longitude. H3 and A5 key `0n` produces a published center of `[0, 0]`. The local contract requires `[NaN, NaN]` with validity `0`. [S2 projection](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/shaders/dist/modules/geospatial/dggs/dggs-wgsl.js:2350) · [Invalid-center projection](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-dggs/gpu-dggs-cell-projection.js:159)

The reports belong in the upstream proposals and workarounds register. No direct caller edits were needed. [Upstream proposals](/Users/robertchristie/Documents/GitHub/luma-contributors/dev-docs/upstream-proposals.md:460) · [Workarounds register](/Users/robertchristie/Documents/GitHub/luma-contributors/dev-docs/upstream-workarounds.md:377)