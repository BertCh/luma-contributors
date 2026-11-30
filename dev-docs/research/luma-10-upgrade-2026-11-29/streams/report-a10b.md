All 3,906 tests in the four kernel-audit files passed, including the existing maximum-size cases. Those cases kept their documented capacities. The contributor Node suites passed 451 tests across 63 files, and the scoped TypeScript check passed. GPU execution remains for the lead.

### Changes by file

| File | Change |
|---|---|
| `gpu-flow-aggregation.ts` | Budgeted the pair, origin, and destination sums. Refined the command-node report from the graph’s declared nodes and replaced the old float-atomic cost description. |
| `gpu-network-service-areas.ts` | Budgeted the per-facility cost sum. |
| `gpu-zonal-statistics.ts` | Budgeted the value and weight sums and documented their fixed-order reduction. |
| `gpu-raster-zonal-statistics.ts` | Budgeted direct sums and means. Means receive twice the per-binding budget because luma.gl allocates separate sum and count partial arrays. |
| `raster-zonal-reductions.ts` | Budgeted the grouped sums used for weighted statistics and variance corrections. |
| `gpu-point-density.ts` | Budgeted hexagon sums and refined their command-node report from the declared nodes. Grid binning still uses `GPUGridAggregation`, which retains float compare-exchange. |
| `zonal-statistics.node.spec.ts` | For `z-sum-aggregation` and `z-weight-sum-aggregation`, the ordered suffixes changed from `-clear`, `-sum` to `-sum`, `-finalize`. |
| `terrain-zonal-declarations.node.spec.ts` | Updated the `zonal-atomic` hash from `1152a889ea04b7942361a58a995ddccc7d95c7d6dd0bb3f1d3003a9cc98616c2` to `7e5b3027830c38ce6557ba5814edda15b8df5de0edc406cee740333efd351c23`. The fixture’s grouped sums and deviation sums have the same `-clear` to `-finalize` change. |

For every previously valid unbudgeted 10.0.0 plan, the device-derived per-array budget can hold its existing partial columns. The planner therefore keeps the full key domain, row-block size, and column count. The same partition and chunk IDs are emitted, and the combine shader traverses the same columns in the same order. That preserves the result bits relative to unbudgeted 10.0.0 for the same inputs, chunking, and device. [Partitioning and node IDs](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-core/gpu-group-aggregation.js:502) · [Column planning](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-core/gpu-group-aggregation.js:581) · [Combine order](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-core/gpu-group-aggregation.js:804)

### Checks run

- `node node_modules/typescript/bin/tsc -p .typecheck/a10b/tsconfig.json` passed.
- The requested audit command passed all 3,906 tests. A final scoped rerun of the same command with `-t 'GPUFlowAggregation|GPUNetworkServiceAreas|GPURasterZonalStatistics|GPUZonalStatistics|GPUPointDensity|GPUDBSCAN'` passed all 158 selected cases.

```sh
yarn vitest run --project node \
  modules/analysis/test/analysis-core/kernel-audit-memory-layouts.node.spec.ts \
  modules/analysis/test/analysis-core/kernel-audit-network.node.spec.ts \
  modules/analysis/test/analysis-core/kernel-audit-raster.node.spec.ts \
  modules/analysis/test/analysis-core/kernel-audit-points-and-regions.node.spec.ts
```

- The contributor and declaration-pin command passed all 451 tests.

```sh
yarn vitest run --project node $(rg --files \
  modules/analysis/test/gpu-raster/raster-zonal-statistics \
  modules/analysis/test/gpu-spatial-analysis/point-density \
  modules/analysis/test/gpu-spatial-analysis/zonal-statistics \
  modules/analysis/test/gpu-network/flow-aggregation \
  modules/analysis/test/gpu-network/network-analysis \
  -g '*.node.spec.ts' | sort) \
  modules/analysis/test/gpu-terrain/terrain-illumination/terrain-zonal-declarations.node.spec.ts
```

### Headless qualification for the lead

Under `modules/analysis/test`, run these GPU specs:

- `gpu-raster/raster-zonal-statistics/` and `gpu-spatial-analysis/zonal-statistics/` — all non-Node specs, including parity.
- `gpu-network/flow-aggregation/` — all non-Node, non-benchmark specs.
- `gpu-network/network-analysis/` — `gpu-network-service-areas.spec.ts`, `network-service-areas-operation.spec.ts`, `network-service-areas-stopping-status.spec.ts`, `parity-wp3-service-areas.parity.spec.ts`, `review-rounded-facility-ties.spec.ts`, and `routing-status-oracles.spec.ts`.
- `gpu-spatial-analysis/point-density/` — `gpu-point-density*.spec.ts` excluding Node, plus `chunked-density.spec.ts`, `density-packed-outputs.spec.ts`, `density-wave3.spec.ts`, and `point-density-output-oracles.spec.ts`.
- Composition coverage — `analysis-core/point-density-first-run.spec.ts` and `gpu-raster/polygon-rasterization/raster-producer-composition.spec.ts`.

One outside-scope cleanup remains. The point-density hotspot test’s tolerance comment still describes both accumulation routes as nondeterministic. It should distinguish grid float atomics, fixed-order hexagon sums, and the fixed-point route. The numerical assertion is intact. [Hotspot test comment](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/test/gpu-spatial-analysis/point-density/gpu-point-density.spec.ts:597)