Fixed the point-density preflight and restored the flow test’s independent construction-estimate check. All **3,906 kernel-audit tests** passed, including the existing maximum-size cases. The contributor suites passed **451 tests across 63 files**, and the scoped TypeScript check passed.

### Changes by file

| File | Change |
|---|---|
| `gpu-point-density.ts` | Budgeted hexagon grouped sums and included their partition commands and largest partial binding in preflight. On the reviewed 17-partition grid, construction rejects 2,000 weight chunks before registering scratch. It admits 64 chunks with a 2,137-node upper bound for 1,109 declared nodes. The packed 8,192-point fixture now reports 512 bytes of cell scratch. |
| `gpu-flow-aggregation.ts` | Budgeted pair, origin, and destination sums. The construction estimate stays fixed through declaration, so the existing 11,000-chunk test compares the declared count with an independent estimate and checks the absolute 32,768-node budget. |
| `gpu-network-service-areas.ts` | Budgeted the grouped per-facility cost sum. |
| `gpu-zonal-statistics.ts` | Budgeted the grouped value and weight sums and documented their fixed addition order. |
| `gpu-raster-zonal-statistics.ts` | Budgeted direct sums and means. Means receive twice the per-binding budget for their separate sum and count partial arrays. |
| `raster-zonal-reductions.ts` | Budgeted grouped sums used for weighted statistics and variance corrections. |
| `zonal-statistics.node.spec.ts` | For both `z-sum-aggregation` and `z-weight-sum-aggregation`, the pinned suffixes went from `-clear`, `-sum` to `-sum`, `-finalize`. |
| `terrain-zonal-declarations.node.spec.ts` | The `zonal-atomic` hash went from `1152a889ea04b7942361a58a995ddccc7d95c7d6dd0bb3f1d3003a9cc98616c2` to `7e5b3027830c38ce6557ba5814edda15b8df5de0edc406cee740333efd351c23`. |

For a previously valid luma.gl **10.0.0** plan, the supplied per-array budget fits its existing columns. That preserves the partition, row-block size, column count, node IDs, and combine order. The targeted checks also matched the declared node IDs and generated WGSL for budgeted and unbudgeted sums and means. Across versions, addition order can change. The review’s three one-row chunks `[16777216, 1, -16777216]` produce `0` in alpha.16’s ordered chunk updates and `1` in 10.0.0’s combine tree. [Partition and node planning](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-core/gpu-group-aggregation.js:502) · [Column sizing](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-core/gpu-group-aggregation.js:581) · [Combine order](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-core/gpu-group-aggregation.js:804)

### Checks run

```sh
node node_modules/typescript/bin/tsc -p .typecheck/a10b/tsconfig.json

yarn vitest run --project node \
  modules/analysis/test/analysis-core/kernel-audit-memory-layouts.node.spec.ts \
  modules/analysis/test/analysis-core/kernel-audit-network.node.spec.ts \
  modules/analysis/test/analysis-core/kernel-audit-raster.node.spec.ts \
  modules/analysis/test/analysis-core/kernel-audit-points-and-regions.node.spec.ts

yarn vitest run --project node $(rg --files \
  modules/analysis/test/gpu-raster/raster-zonal-statistics \
  modules/analysis/test/gpu-spatial-analysis/point-density \
  modules/analysis/test/gpu-spatial-analysis/zonal-statistics \
  modules/analysis/test/gpu-network/flow-aggregation \
  modules/analysis/test/gpu-network/network-analysis \
  -g '*.node.spec.ts' | sort) \
  modules/analysis/test/gpu-terrain/terrain-illumination/terrain-zonal-declarations.node.spec.ts

yarn vitest run --config /private/tmp/luma-a10b-fix-check/vitest.config.mjs \
  --project node grouped-sum-planning.node.spec.mjs
```

The last command passed all six targeted checks. Those fixtures live in `/private/tmp`.

### Headless checks for the lead

Under `modules/analysis/test`, run:

- The non-Node, non-benchmark specs in `gpu-raster/raster-zonal-statistics/`, `gpu-spatial-analysis/zonal-statistics/`, and `gpu-network/flow-aggregation/`.
- In `gpu-network/network-analysis/`, run `gpu-network-service-areas.spec.ts`, `network-service-areas-operation.spec.ts`, `network-service-areas-stopping-status.spec.ts`, `parity-wp3-service-areas.parity.spec.ts`, `review-rounded-facility-ties.spec.ts`, and `routing-status-oracles.spec.ts`.
- In `gpu-spatial-analysis/point-density/`, run the headless `gpu-point-density*.spec.ts` files plus `chunked-density.spec.ts`, `density-packed-outputs.spec.ts`, `density-wave3.spec.ts`, and `point-density-output-oracles.spec.ts`.
- Run `analysis-core/point-density-first-run.spec.ts` and `gpu-raster/polygon-rasterization/raster-producer-composition.spec.ts` for composition coverage.

Partitioned raster GPU readback remains unverified. The boundary fixture is a one-cell raster with value `7`, zone ID `16,777,215`, capacity `16,777,216`, and `'atomic'` sums and means. Expect `(7, 7)` at that zone and `(0, NaN)` at the preceding empty zone.

Two follow-ups are outside the owned files. Capture the estimate before declaration in the flow spec to guard against future mutation, and update the point-density hotspot comment to distinguish grid float atomics, fixed-order hexagon sums, and fixed-point sums. [Flow assertion](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/test/gpu-network/flow-aggregation/gpu-flow-aggregation.node.spec.ts:625) · [Hotspot comment](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/test/gpu-spatial-analysis/point-density/gpu-point-density.spec.ts:597)