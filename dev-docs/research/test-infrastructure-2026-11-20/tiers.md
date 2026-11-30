# Research: a hierarchy of test tiers (lightweight iteration, full gate for merge)

Author: tiers research agent, 2026-11-20. I only read files and timing reports. No suites were run. The design
targets the peer clone `../luma-contributors-r19` copies of `scripts/verify.mjs`,
`scripts/verification-policy.mjs`, `vitest.config.ts`, `AGENTS.md`, `dev-docs/testing-gates.md` and
`dev-docs/script-gates.md`, as context.md instructs.

Data sources:
- `.typecheck/verify/headless-1..212.json`: last full headless run, main checkout, 2026-11-18 16:31 onward.
- `scratchpad/testinfra/node-run.log`: a full `verify --only test-node` log on main.
- File inventories of both checkouts (`specs-r19.txt`).
- Vitest 5.0.2 sources in `node_modules/vitest/dist`.

My analysis script is `scratchpad/testinfra/analyze_headless.py`.

---

## 0. Findings that change the brief

1. **The node suite is not ~4 min.** The main-checkout `test-node` log shows 1,854 files, 28,867 tests,
   **1,543.9 s (25.7 min)** and a **sampled peak RSS of 10.83 GiB**. Verify's ceiling is 12 GiB.
   The cause is `isolate: false` with one worker: module state and caches build up across files.
   The R19 clone has **2,886 node files (+52 %)**. If RSS grows with file count, a full R19 `test-node`
   will probably exceed the 12 GiB ceiling and be killed. That is a gate-breaking risk on its own, separate
   from tiers. It needs a measurement or a fix before R19 lands, for example two node chunks such as
   analysis and lenses+kepler, each reconciled against its own inventory. The "~2 GB for 80 files" figure
   holds for small selections, so T1 is cheap.
2. **R19 grows the corpus.** It has 4,960 module spec files against 3,361 on main: 2,886 node, 2,030
   headless, 44 benchmarks and 223 headless directory chunks (main has 212). The full gate will get slower
   whatever we do. Tiers matter more, not less.
3. **Measured headless wall time is 59.5 min.** It breaks down as follows:
   - 41 min inside test files (2,476 s of span; 2,260 s summed per file).
   - **13.2 min of per-chunk startup**: Vite, browser and the first file, 792 s over 212 chunks, median 3.0 s.
     The worst chunk is `kepler/test/workflows/ui` at 96.9 s for one file.
   - 5 min of gaps between chunks.

   About 30 % of the headless step is overhead that a single-invocation tier run does not pay.
4. **Vitest 5.0.2 has native test tags,** but they cannot drive file selection here (details in §2).
   Their JSON reporter output already carries `"tags": []` per assertion.

---

## 1. Current taxonomy and how it is selected

| Class | How it is marked | main | R19 | Selected by |
|---|---|---|---|---|
| Node specs | suffix `.node.spec.ts` | 1,894 | 2,886 | vitest project `node` include `modules/**/*.node.spec.{ts,js}`; threads, maxWorkers 1, isolate false |
| Headless specs | any other `*.spec.ts` | 1,426 | 2,030 | project `headless`: Playwright Chromium with WebGPU, `fileParallelism:false`, `allowOnly:false` |
| Benchmarks | suffix `-bench.spec` / `-benchmark.spec` | 41 | 44 | `BENCHMARK_PATTERNS`/`isBenchmark` in verification-policy; excluded from headless; `yarn test-benchmarks` enables boolean `VITE_*BENCHMARK`/`VITE_*PROFILE` gates |
| Parity (headless) | infix `.parity.spec` | 172 | 172 | none (ordinary headless); 242 s total, only 3 files > 8 s |
| Parity (node) | `.parity.node.spec` | 58 | 58 | ordinary node |
| Opt-in jobs | central list `OPT_IN_TEST_JOBS` (4 files: 2× `A5_AB=1`, Vecchia study `VITE_VECCHIA_FLOAT32_STUDY`, lens capture `VITE_CAPTURE_LENS_RECORDS=1`) | 4 | 4 | `getOptInTestExclusions` in both vitest exclude and `listTestFiles` |
| Run exclusions | `test/kepler-compute-example-specs.json` `excludedFromRuns` | 1 | 1 | vitest exclude + `listTestFiles`; lifted by `LUMA_CONTRIBUTORS_RUN_EXCLUDED_SPECS=true` |
| Disabled | `.disabled.` infix | 0 | 0 | glob exclude |
| Structure/tree-walk specs | none (name heuristics only) | – | 46 files use `readdirSync`/`globSync`/`import.meta.glob` (44 node), 35 of them walk `src` | ordinary node |
| Source-text/fixture readers | none | – | 306 use `readFileSync`, 136 `new URL('../…', import.meta.url)`, 7 `?raw` imports | ordinary |
| Oracle fixture consumers | none (`scripts/oracle-fixtures.json` describes generators, not consumers) | – | 329 reference `oracles/fixtures` or fixture JSON | ordinary |
| Website/doc checks | name contains `website` (20) or reads `docs/`/`dev-docs/` (81) | – | 20 / 81 | ordinary node; website itself has separate typecheck projects in `scripts/typecheck-tests.mjs` |
| "Scalability" by name | `scalab`, `large-input`, `-scale` | 65 | 75 | ordinary; **36 measured headless, only 3 over 8 s, median 1.4 s** |
| GPU device use | `requireTestDevice` | – | 1,987 files | runtime |
| Conditional | `.skipIf/.runIf` | – | 41 | runtime |

Takeaways:
- File names do not tell you a test's cost. "scalability" files are mostly fast, and the slowest files have
  ordinary names. Choose tiers by **measured time**, not by naming.
- Three existing mechanisms already work the same way: a file-level list kept in one module
  (`verification-policy.mjs`), applied the same way by `vitest.config.ts` and by `listTestFiles`. The
  three are `OPT_IN_TEST_JOBS`, `BENCHMARK_PATTERNS` and the kepler exclusion JSON. A slow-tier mechanism
  should follow that pattern.
- Structure specs (46 tree-walkers plus hundreds of file readers) are why an import-graph selector alone is
  unsound. They need explicit trigger rules (§3).

## 2. Best practice, briefly, and the marking choice

- **Google test sizes** (small/medium/large) are defined by the *resources* a test may use: one process,
  no I/O or sleeps; localhost only; anything. They are not defined by duration. A runner enforces them with
  timeouts per size. Mapped here: node specs ≈ small/medium, headless GPU ≈ large. "Slow" is a separate,
  measured attribute.
- **Test pyramid / testing trophy**: most feedback should come from cheap tests, with few expensive ones. Here
  the GPU layer is large (2,030 files) because GPU kernels can only be checked on a GPU. That is legitimate.
  So tiers select *which* large tests to run, rather than trying to make them small.
- **Bazel**: `size` sets resource expectations and a default timeout. `tags` such as `manual`, `exclusive` and
  `large` drive `--test_tag_filters`. `bazel test` with affected targets is the usual change-specific mode.
  CI still runs everything. Lesson: tags select within a run. Certification stays "all targets".
- **Playwright**: `@tag` in titles plus `--grep`/`--grep-invert`. This is title-level, so the file is still
  loaded.
- **Vitest 5.0.2** (checked in `node_modules/vitest/dist`): `test.tags: [{name, description, timeout,
  retry, priority}]`, `{tags: [...]}` on `test`/`describe`, and a file-level `// @module-tag slow` docblock.
  It also offers `--tags-filter '<expr>'` (and/or/not/`*`), `strictTags` (default true) and
  `--list-tags[=json]`. `--changed [ref]`/`--related` use the per-project module graph and
  `forceRerunTriggers`.
  **The tag filter is applied in the runner, inside the browser page** (`matchesTags` in
  `run.*.js`). A filtered-out headless file is still transformed, imported, given a page and usually a
  device, then reports every test as skipped. Verify's reconcile rule ("headless file needs a passing
  test") would also reject such a file.

**Recommendation: a central, file-level manifest** in `test/test-tiers.json`, read by
`verification-policy.mjs`, like the opt-in list.
- **Not a file suffix** (`.slow.spec.ts`). Timing drifts as code changes, and a rename for each drift
  breaks history, roadmap and doc references, and typecheck-family membership. The `.parity.node.spec`
  double infix already shows how suffixes pile up. Benchmarks are different: being a benchmark is a
  *kind*, not a measurement. Keep their suffix.
- **Not Vitest tags as the selection authority**: they pay full per-file cost and interact badly with
  headless reconciliation (above). Tags remain useful later *inside* a file. For example, one 111.6 s case
  inside `spatial-join-edge-slabs.spec.ts` could be tagged and filtered in T2. That is phase 2, not needed
  now.
- The manifest is visible (one reviewed JSON with the measured seconds and the run it came from) and
  enforceable (guard specs, §6). The same function feeds vitest config, the tier runner and verify.

**Pushback.**
- **Don't drop slow files from the merge gate.** That is how slow tests rot. T5 stays everything, and the
  slow tier is only *deferred* during iteration.
- **Don't trust affected-only selection for structure specs.** Rules are required, and T3 adds them.
- **Prefer shrinking a slow test over classifying it.** `spatial-join-edge-slabs` (one test 111.6 s),
  `hdbscan-scalability` (40.8 s case) and `stm09-sinkhorn` (34.4 s case) are each dominated by a single case.
  A smaller correctness case in the fast tier plus the large case in the slow tier beats moving the whole
  file.
- **A "quick" pass is not a gate.** The memory note says "ready to integrate" means apply, run cheap checks
  and commit without a redundant full verify. Tiers make that explicit: a pre-gated patch integrates on
  T3 or T4 evidence. That state must be labelled partial, and the full gate is still owed before release or
  push.

## 3. Proposed tiers

All tier runs go through one front door, `node scripts/test-tier.mjs` (yarn aliases below). Every run
prints `qualification: partial (tier Tn)`. Times come from the reports. RSS figures marked "est." are
estimates, because the old reports carry no RSS. The first runs should record real numbers in the tier
receipt.

| Tier | Contents | Command | Est. wall | Est. peak RSS | Certifies | Cannot certify |
|---|---|---|---|---|---|---|
| **T0 static** | biome on changed files; `check-upstream-first`; `check-contributor-contract`; scoped tsc (live `typecheck-status <regex>` if the supervisor runs, else the affected family project from `.typecheck/test-family-stages.json`) | `yarn test-quick --tier 0` | 10–90 s (tsc dominates; seconds with a warm watcher) | < 1 GiB; tsc family 3–6 GiB (est.) | style, upstream-first, contract, and type errors in the selected scope | runtime behaviour; types outside the scope (a filtered typecheck says `filtered matching`) |
| **T1 affected node** | T0 plus node specs selected by import graph + rules (see "Selector" below) | `yarn test-changed --tier 1` | ~10 s startup + ~0.8 s/file (full-run mean 1,543 s/1,854) → 20–90 s for 10–80 files | 1–3 GiB (lead measured ~2 GB for 80 files) | CPU logic of changed code and its direct structural guards | GPU behaviour; unaffected files; global inventories when rules miss |
| **T2 affected headless, fast** | T1 plus affected headless files **not** in the slow manifest, in **one** vitest invocation (no per-directory chunking; cap ~60 files or ~180 s predicted, else split) | `yarn test-changed --tier 2` | ~3–13 s startup + median 0.57 s/file → 30–120 s typical | 2–5 GiB (est.: Chromium + Vite + GPU process) | GPU correctness of affected kernels on this machine's adapter | slow affected files (listed as DEFERRED); cross-file isolation (chunking differs from verify) |
| **T3 affected + structural + slow** | T2 plus affected slow files plus all structure/tree-walk rule targets (§1, 46 files) plus website/doc checks when docs/website change | `yarn test-changed --tier 3` | T2 + up to ~2 min per slow file (max 112 s) + ~1–3 min structure specs | as T2 | all evidence reachable from the change, including inventories | unaffected code; build/package/export/packed-consumer steps |
| **T4 package/family full** | everything in one family: node project for the directory, headless in verify-identical directory chunks, plus the family's typecheck project | `yarn test-family <family>` (for example `gpu-raster`, `kepler`) | per §4 table: gpu-spatial-analysis 31 min headless; kepler 6.4; gpu-raster 4.7; gpu-network 3.9; gpu-terrain 2.6; gpu-dataframe 2.3; lenses 1.1; others < 1 min. Node part ≈ 0.8 s/file | node: grows with file count (10.8 GiB at 1,854 files); a family run stays well below | the whole family, chunked as verify chunks it | other families; build/exports/packed consumer; full-run identity |
| **T5 merge gate** | `yarn verify`, unchanged | `yarn verify` | ~2 h on main (node 26 min, headless 60 min, rest typecheck/build); R19 larger | 10.8 GiB measured at node (ceiling 12) | `qualification: full` receipt (unchanged rules) | GPU adapter is observed, not certified (existing caveat) |
| **Nightly / slow** | only the slow manifest (42 files, 844 s in-file) | `yarn test-slow` | ~15–17 min | as T2 | keeps slow files exercised between merges | not a merge certification |
| **Benchmarks** | unchanged `yarn test-benchmarks` | – | varies | – | performance records | correctness |

**Selector (shared with the selection research).** A changed source file selects every spec whose import
closure contains it. That uses the Vite/esbuild graph, or Vitest `--related` per project. Then
**rules** in `test/test-tiers.json` map path globs to always-run specs:
- `modules/*/src/**` → layering, kernel-audit, ontology/catalogue, no-bare-directory-imports,
  official-wgsl-copies.
- `docs/**`, `dev-docs/**` → doc-* specs and root-files-roadmap-handoff.
- `website/**` → website-* specs.
- `scripts/**` → gate-scripts, packed-consumer-checker, build-inputs-and-outputs, typecheck-family-stages.
- Fixture JSON → its readers, found by static grep for the fixture path.
- `vitest.config.ts`, `package.json`, `yarn.lock` and `test/utils/**` → **escalate to T4/T5**. These are
  `forceRerunTriggers`.

Use the 46 tree-walking specs listed in §6 as the seed list of rule targets.

## 4. Slow headless classification

**Threshold: in-file wall time > 8 s** in the most recent full report. Use hysteresis so the list
does not churn:
- A file enters at > 8 s.
- It leaves only when it is < 5 s in two consecutive full runs.
- Files never measured (the ~600 new R19 headless files) default to fast and are reassessed after the next
  full run.

Cumulative time above each threshold:

| > threshold | files | in-file seconds |
|---|---|---|
| 2 s | 237 | 1,579 |
| 4 s | 114 | 1,238 |
| **8 s** | **42** | **844 (37 % of in-file time, 3 % of files)** |
| 15 s | 18 | 601 |
| 30 s | 7 | 363 |

The fast tier is then 1,367 files with 1,416 s of in-file time.

Slow-tier list. "max case" is the longest single test and points to shrink candidates. Paths are under
`modules/analysis/test/` unless they start with `kepler/`.

| s | tests | max case | file |
|---|---|---|---|
| 111.8 | 9 | 111.6 | gpu-spatial-analysis/spatial-join/spatial-join-edge-slabs.spec.ts |
| 70.2 | 7 | 40.8 | gpu-spatial-analysis/spatial-clustering/hdbscan-scalability.spec.ts |
| 41.7 | 17 | 34.4 | gpu-spatial-analysis/optimal-transport/stm09-sinkhorn-divergence.spec.ts |
| 37.5 | 89 | 4.5 | gpu-graph/parity-wp3-modularity-optimization.parity.spec.ts |
| 36.4 | 6 | 22.3 | gpu-spatial-analysis/cell-cover/gpu-cell-cover-scanline.spec.ts |
| 35.5 | 14 | 20.7 | gpu-raster/raster-time-series/rts04-cold-pyxccd.spec.ts |
| 30.0 | 12 | 13.7 | gpu-spatial-analysis/delaunay-tessellation/gpu-delaunay-tessellation.spec.ts |
| 29.4 | 308 | 0.2 | gpu-spatial-analysis/spatial-join/parity-wp2-round8-joins.parity.spec.ts |
| 26.4 | 6 | 19.2 | gpu-spatial-analysis/permutation-inference/gpu-global-permutation-test.spec.ts |
| 25.6 | 3 | 14.4 | gpu-spatial-analysis/polygon-triangulation/gpu-polygon-triangulation-search.spec.ts |
| 25.0 | 16 | 9.8 | gpu-spatial-analysis/dorling-cartogram/gpu-dorling-cartogram-neighbor-grid.spec.ts |
| 22.4 | 7 | 20.9 | gpu-spatial-analysis/permutation-inference/permutation-sequential-stopping.spec.ts |
| 21.5 | 31 | 4.8 | gpu-spatial-analysis/location-allocation/gpu-location-allocation.spec.ts |
| 18.8 | 78 | 3.8 | gpu-network/network-optimization/network-flow-parallel.spec.ts |
| 18.0 | 4 | 17.1 | kepler/test/catalog-platform5-weights-chunked.spec.ts |
| 17.8 | 6 | 16.8 | gpu-spatial-analysis/linear-referencing/gpu-linear-referencing-spherical.spec.ts |
| 16.6 | 24 | 2.4 | gpu-raster/raster-time-series/rts04-change-monitoring.spec.ts |
| 15.9 | 7 | 15.4 | gpu-network/network-analysis/gpu-network-service-areas.spec.ts |
| 14.6 | 56 | 3.8 | gpu-spatial-analysis/geometry-refinement/geometry-advanced.spec.ts |
| 14.4 | 8 | 13.9 | gpu-spatial-analysis/spatial-join/spatial-join-query-order.spec.ts |
| 14.0 | 16 | 5.4 | gpu-spatial-analysis/cell-cover/gpu-cell-cover.spec.ts |
| 12.2 | 13 | 4.0 | gpu-core/gpu-primitive-large-input-plat01.spec.ts |
| 12.1 | 20 | 5.3 | gpu-spatial-analysis/spatial-clustering/optics-grid-index.spec.ts |
| 11.9 | 8 | 5.0 | gpu-spatial-analysis/polygon-triangulation/polygon-triangulation-operation.spec.ts |
| 11.1 | 14 | 1.7 | gpu-spatial-analysis/cell-indexing/cell-measures-precision.spec.ts |
| 10.4 | 1 | 10.4 | gpu-spatial-analysis/global-coordinates/s2-covering-classification.spec.ts |
| 10.2 | 30 | 1.1 | gpu-network/network-optimization/network-louvain-sparse.spec.ts |
| 9.9 | 15 | 4.9 | gpu-dataframe/column-classification/gpu-class-breaks.spec.ts |
| 9.6 | 11 | 3.2 | gpu-raster/remote-sensing/seasonal-extended.spec.ts |
| 9.6 | 9 | 5.8 | gpu-network/network-centrality/network-centrality-schedule.spec.ts |
| 9.5 | 4 | 5.7 | gpu-spatial-analysis/spatial-interpolation/vecchia-fisher-scoring.spec.ts |
| 9.1 | 170 | 0.1 | gpu-spatial-analysis/line-segmentize/parity-wp2-round8-arcs.parity.spec.ts |
| 9.1 | 13 | 4.8 | gpu-spatial-analysis/concave-hull/concave-hull.spec.ts |
| 8.9 | 1 | 8.9 | gpu-spatial-analysis/geometry-refinement/geometry-scaling.spec.ts |
| 8.7 | 11 | 4.5 | gpu-spatial-analysis/analysis-spacing/gpu-analysis-spacing.spec.ts |
| 8.4 | 5 | 3.4 | gpu-spatial-analysis/spatial-join/gpu-spatial-relate-scale.spec.ts |
| 8.4 | 6 | 7.6 | kepler/test/profile/dataset-profile-gpu.spec.ts |
| 8.4 | 22 | 3.8 | gpu-spatial-analysis/urban-ecology/visibility-graph-metrics.spec.ts |
| 8.3 | 4 | 4.6 | gpu-spatial-analysis/urban-ecology/sparse-resistance-solver.spec.ts |
| 8.3 | 9 | 2.7 | gpu-spatial-analysis/neighbor-search/gpu-neighbor-search.spec.ts |
| 8.2 | 2 | 6.7 | gpu-spatial-analysis/global-coordinates/s2-covering-level-synchronous.spec.ts |
| 8.0 | 3 | 7.7 | gpu-spatial-analysis/trajectory-encounters/gpu-trajectory-encounters.spec.ts |

The list falls into two shapes, which need different remedies:
- **One dominant case** (max case ≥ 50 % of file time): edge-slabs, sinkhorn, scanline, permutation pair,
  kepler chunked weights, spherical linear referencing, service areas, query-order. Split the large case
  into a slow sibling and keep the small correctness cases fast. This is about 12 files.
- **Many tiny cases** (parity files with 89 to 308 cases, each ≤ 0.2 s): per-case GPU submit/readback
  overhead. Batch the cases inside one dispatch, or check a sample in T2 and the full set in T3.
  This belongs to test efficiency, not tiers.

**Node slow specs.** No per-file node report exists. The old `test-node` had no JSON reporter. R19 verify
now writes `.typecheck/verify/run-<id>-node.json`, but no such file exists yet. Indirect evidence comes
from the node log:
- Seeded power/recovery studies (`RECOVERY … 20/20`, "AX lattice factor comparison (40 seeds)",
  "count-null BH 220 runs × 5,000 points") run inside ordinary node specs.
- Candidates: `kepler/test/curated/curated-analyses.node.spec.ts`,
  `kepler/test/descriptors/descriptors-statistics.node.spec.ts`,
  `kepler/test/defects-statistics-bindings.node.spec.ts`,
  `spatial-regression/mgwr-convergence.node.spec.ts` and `kepler/test/profile/dataset-profile.node.spec.ts`.

Action: classify node files with the same 8 s rule from the first R19 node receipt. Until then, the
manifest holds headless entries only, and its schema has `project: "node" | "headless"`.

## 5. How agents see the tiers

**AGENTS.md** (add under "Setup commands", about six lines):

> - Iterate with tiers; they are partial and never replace `yarn verify`:
>   `yarn test-quick` (T0 static + T1 affected node), `yarn test-changed` (T2: + affected fast headless),
>   `yarn test-changed --tier 3` (+ slow and structural rule targets), `yarn test-family <family>` (T4).
>   `--plan` prints the selection without running. Slow files are listed in `test/test-tiers.json`
>   (measured > 8 s); `yarn test-slow` runs them. Only `yarn verify` produces a full receipt.
> - Sandboxed agents without Chromium run `yarn test-quick` and hand `yarn test-changed --plan` output to
>   the lead; a tier with unrun headless files reports `headless: NOT RUN`, never PASS.

**Front door behaviour:**
- `--base <ref>` (default: merge-base with master, plus uncommitted and untracked files) or `--files <list>`.
- `--plan` prints each selected file with the reason: import-graph, a named rule, slow-deferred, or
  escalated.
- A changed `forceRerunTrigger` refuses with "escalate to T4/T5" and does not quietly run a narrow set.
- It takes the machine-wide GPU lock before any headless run. Use `mkdir` on a path in `os.tmpdir()`,
  overridable by `LUMA_CONTRIBUTORS_GPU_LOCK`, with `owner.json` (pid, tier, start). It refuses while the
  lock is held and prints the owner.
- It runs the existing disk floor (8 GiB) and the RSS sampler (reuse `readTreeRSS`). For tiers,
  `MAXIMUM_RSS_GIBIBYTES` could be lowered, for example to 8, so iteration cannot starve a concurrent
  session.

**Receipts.** Tier runs write `.typecheck/tiers/run-<id>.json` and `.typecheck/tiers/latest.json`, **never**
`.typecheck/verify/latest.json`. That way a quick run cannot replace the pointer that release
association reads.
- Schema: `schemaVersion`, `tier`, `qualification: "partial"` (constant), `base`, the changed files, the
  selected files with reasons, deferred files, a not-run list, the identity from
  `captureQualificationIdentity`, commands with timings and RSS, and reconciled reports.
- Reuse `reconcileTestReport` for each invocation.
- `isFullQualificationReceipt` already rejects anything that does not match the ten ordered steps. Add an
  explicit `receipt.tier !== undefined → false` check and a guard spec.
- The summary line reads `test-changed summary (partial: T2; 37 selected, 3 deferred slow, 0 not run)`.
  This extends verify's existing `(full|partial)` wording.

**Codex sandbox agents** cannot launch Chromium.
- They use T0 and T1 only.
- The runner detects a missing browser by a launch probe or `LUMA_CONTRIBUTORS_NO_BROWSER=1`. It then
  completes T1 and records every headless selection as `not-run`, with exit code 0 and a loud
  `headless: NOT RUN (n files)` line.
- If an expected tier is to be required, add `--require-headless`, which turns that into exit 2.
- The lead runs `yarn test-changed --files $(cat plan.txt)` under the GPU lock.

## 6. Guard specs so the tiers do not rot

Add `modules/analysis/test/analysis-core/test-tiers.node.spec.ts`. It is file-system only and takes
milliseconds. It checks:
1. Every manifest entry exists, is a spec file, and is in `listTestFiles(root,'headless')` (or `'node'` per its
   `project`). It is never a benchmark, an opt-in job or a run-excluded file.
2. **Totality**: tier classification is a total function over `listTestFiles` for both projects. Every file is
   exactly one of fast or slow. The union over tiers equals the verify inventory (same function), so no file
   is in no tier.
3. **The full gate is unchanged**: `listTestFiles(root,'headless')` ignores the slow manifest. A synthetic
   environment with the manifest loaded must yield the same inventory. Verify's chunk labels for a fixture
   set match those without the manifest.
4. Each entry records `measuredSeconds`, `measuredAt` and `source` (the receipt id or report path), and
   `measuredSeconds > 5` holds (the hysteresis floor).
5. Every rule glob matches at least one existing source path, and every rule target exists and is selected
   for its glob, using a synthetic changed-file fixture.
6. **Structure coverage**: every spec that uses `readdirSync|globSync|import.meta.glob` over
   `src|docs|website|scripts` appears as a rule target. A static grep fails when a new tree-walker is
   added without a rule. This is the main rot risk.
7. `forceRerunTriggers` includes `vitest.config.ts`, `package.json`, `yarn.lock`, `test/utils/**`,
   `scripts/verification-policy.mjs` and `test/test-tiers.json` itself.
8. A tier receipt can never satisfy `isFullQualificationReceipt`. Tier runs never write under
   `.typecheck/verify/`.
9. Optional and non-failing: a report-driven check, run by `yarn test-tiers --refresh <receipt>`, that
   proposes additions and removals from the latest full receipt's timings.

Extend `gate-scripts.node.spec.ts` to cover the front door's argument parsing, the GPU-lock refusal, the
`NOT RUN` labelling and the escalation refusal.

## 7. Implementation tasks: three implementers, disjoint files

All work happens in a fresh clone or worktree from R19's tree, not main and not the R19 clone. No one runs the
full gate. Each implementer runs only the guard and node specs they own. The lead runs one T2 smoke under the
GPU lock.

**Implementer A: policy and manifest** (owns `scripts/verification-policy.mjs`, `test/test-tiers.json`,
`modules/analysis/test/analysis-core/test-tiers.node.spec.ts`)
- A1. `test/test-tiers.json` schema:
  - `slow: [{file, project, measuredSeconds, measuredAt, source, shape: "dominant-case"|"many-cases"}]`
  - `rules: [{name, changed: [globs], run: [spec files or globs]}]`
  - `forceRerunTriggers: [...]`
  Seed it with the 42 files from §4 and the 46 tree-walkers from §1 as rule targets.
- A2. In verification-policy, add `readTestTiers(root)`, `classifyTestFile(file, tiers)` (`fast|slow`) and
  `selectRuleTargets(changedFiles, tiers)`. Leave `listTestFiles` unchanged; that is guard 3.
- A3. Have `isFullQualificationReceipt` reject receipts that carry `tier`.
- A4. Write guard specs 1 to 8.
- A5. Add a `--refresh` helper (`scripts/test-tiers-refresh.mjs`) that reads verify headless and node reports
  and prints a proposed manifest diff with hysteresis. It never auto-writes.

**Implementer B: front door** (owns new `scripts/test-tier.mjs`, `package.json` scripts, the gate-scripts
spec additions)
- B1. `scripts/test-tier.mjs`:
  - Options: `--tier 0..4`, `--base`, `--files`, `--plan`, `--family`, `--require-headless`.
  - Selection: changed files (read-only git: `diff --name-only <merge-base>`, `ls-files --others
    --exclude-standard`), then import-graph selection (use the selection research's module if it lands,
    else Vitest `--related` per project), then A's rules, then the fast/slow split.
  - Execution: one vitest invocation per project with JSON reporters into `.typecheck/tiers/`, reconciled
    with `reconcileTestReport`.
  - Controls: the GPU lock, the disk floor and the RSS sampler.
  - Output: a partial receipt under `.typecheck/tiers/`.
- B2. `package.json`: `test-quick` (T0+T1), `test-changed` (default T2), `test-family`, `test-slow`
  (manifest only).
- B3. Extend `gate-scripts.node.spec.ts` for parsing, lock refusal, NOT RUN, escalation and the receipt
  location, using fake spawn and temp dirs.

**Implementer C: docs, the node-memory risk, and shrink candidates** (owns `AGENTS.md`,
`dev-docs/testing-gates.md`, `dev-docs/script-gates.md`, `dev-docs/roadmap.md` entries, and any slow-spec
splits under `modules/**/test` that it is assigned file by file)
- C1. AGENTS.md wording (§5) and a "Test tiers" section in testing-gates.md: tier table, what each certifies
  and cannot, the receipt location, and the sandbox rule.
- C2. Record the node RSS risk (10.83 GiB of 12 at 1,854 files; R19 has 2,886) in the roadmap. Propose
  node chunking in verify (for example by package) with reconciled inventories, and an `isFullQualification`
  update. **This is a verify change, so it needs the lead and a separate review.** Do not bundle it with
  tiers.
- C3. Shrink or split candidates with a dominant case, at most 4 files per pass, each with an
  old-versus-new assertion review. Start with spatial-join-edge-slabs (111.6 s case),
  hdbscan-scalability, stm09-sinkhorn and gpu-cell-cover-scanline. Each split adds the large sibling to the
  manifest (coordinate with A through the manifest diff, not by editing it).

Ordering: A1–A3 first, because B imports them. B and C1 run in parallel. C2 and C3 are independent and
can follow.
