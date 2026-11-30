Replaced the three county valid-share count graphs with one luma.gl 10.0.0 aggregate. The exact counts remain **3,100 for 2016, 3,100 for 2020, and 2,859 for 2024**.

- The compute scene reads the three `uint32` results in the original order. It retains the separate predicates used by other queries, including the valid-NaN diagnostic, and preserves `getCompiledGraphs()` reporting. Aggregate readbacks now use bracket access for the v10 result types. [county-query-semantics.compute.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/spatial-analysis-showcase/src/scenes/dataframe/county-query-semantics.compute.ts:472)
- The browser check now compares all three counts exactly against the frozen reference and repeats the coverage assertion across the source-null and valid-NaN modes. The reference values and tolerances are unchanged. [check-county-query-reference.mjs](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/spatial-analysis-showcase/scripts/check-county-query-reference.mjs:43)

The old query summed the `isValid()` selection mask. The new named count sums the intersection of the current selection and the same validity sidecar. Both sum identical 0/1 terms for this scene’s inputs. A NaN counts when its validity bit is set. [v10 count compiler](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-dataframe/gpu-global-aggregation-compiler.js:41) · [Validity-mask intersection](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@luma.gl/graph/dist/gpu-dataframe/gpu-analytics-compiler-utils.js:81)

**Checks**

- `node node_modules/typescript/bin/tsc -p .typecheck/e2/tsconfig.json` reported zero diagnostics in the scene or its direct caller. It exited 2 on the pre-existing `GPUCommandGraphOwner.device` error in [gpu-zonal-statistics.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/analysis/src/gpu-spatial-analysis/zonal-statistics/gpu-zonal-statistics.ts:821).
- `yarn vitest run --project node modules/analysis/test/gpu-dataframe/parity-wp6-round6-fixtures.parity.node.spec.ts` passed all 7 tests.

**Lead follow-up**

- GPU verification is pending. Run `node examples/deck/spatial-analysis-showcase/scripts/check-county-query-reference.mjs` against the served production showcase. The related headless specs are `parity-wp6-dataframe-aggregation.parity.spec.ts` and `parity-wp6-dataframe-query.parity.spec.ts` under `modules/analysis/test/gpu-dataframe/`.
- Update the story copy to describe named counts for the yearly summaries and an `isNull()` filter for missing 2024 rows. [county-query-semantics.scene.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/spatial-analysis-showcase/src/scenes/dataframe/county-query-semantics.scene.ts:172)
- Suggested register row after the browser check passes. “Retired the three summary-only filtered count graphs in luma.gl 10.0.0. One aggregate counts selected valid values per column, including valid NaNs. Separate predicates remain for queries that consume row selections.”