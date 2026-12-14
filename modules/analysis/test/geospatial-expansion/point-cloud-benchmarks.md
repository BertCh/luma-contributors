# Point cloud benchmark diagnostics

For a small comparison of serial and cooperative neighborhood queries, run

```sh
VITE_BENCHMARK_WORKLOAD=coincident-129-1-64-grid yarn test-benchmarks modules/analysis/test/geospatial-expansion/neighborhood-strategy-benchmark.spec.ts
```

Remove the filter for the full set. Set `VITE_NEIGHBORHOOD_COOPERATIVE_FIRST=true` to
reverse the order in a second session. For neighborhood and SMRF workloads, run
`yarn test-benchmarks modules/analysis/test/geospatial-expansion/irregular-geospatial-profile-benchmark.spec.ts`.

Both benchmarks include luma.gl's adapter identity in metadata. Compare `wallSamples`
for end-to-end encode, submission and queue completion. Separate diagnostic encodings
use timestamp queries, which can change pass scheduling. The command graph inspector
summarizes those same `profileSamples` in `profileSummary`, excluding warmups. Each
node and graph total has CPU encode and GPU duration sample counts, latest values and
nearest-rank p50 and p95 in milliseconds. The GPU total sums available pass durations.
An untimed node has zero GPU samples. Both profile fields are null without timestamp support.

`NEIGHBORHOOD_STRATEGY_CALIBRATION` compares only the `neighborhoods` kernel after
both strategies pass the fixture's output checks. Grid construction and feature extraction
are outside this comparison. Each workload gets a fresh adapter-specific autotuner.
The record includes means and standard deviations, with a null selection for tied means.
Calibration is null if the paired kernel timings are incomplete, nonfinite or nonpositive.
The diagnostic choice never changes the strategy order or application defaults. Check
wall samples, browser timestamp precision and order effects before drawing conclusions.
