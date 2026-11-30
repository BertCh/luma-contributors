# Test execution efficiency: research report (2026-11-20)

Area: wall time and memory of the existing suites and `yarn verify`. Script references are to the
newer copies in `../luma-contributors-r19` (read-only) unless marked "main".

## How this was measured

- 212 headless JSON reports from the last full headless run in main (`.typecheck/verify/headless-N.json`,
  2026-11-18 16:31 to 17:31). Chunk wall time = gap between consecutive report mtimes (the first chunk is
  measured from `headless-files.json`). In-file time = sum of `endTime - startTime`, which matches the
  sum of assertion durations to within 2 s over 1,409 files, so the per-file timestamps can be trusted.
  Script: `scratchpad/testinfra/chunks.py`.
- Step timings from main's `.typecheck/library-review-2026-11-17-evidence/verify-landed/verify-landed{,-2..-5}.log`.
- Per-file Node timings from `../luma-contributors-r19/.typecheck/r19/end/final/node.json`. That run had
  up to 4 files in flight at once, so per-file times there are inflated by contention (3,573 s in-file
  over a 933 s span).
- Direct measurements: (a) `captureQualificationIdentity` from r19's verification policy, timed twice:
  1.66 s cold, 1.17 s warm, 388 MB RSS. build:release was running at the same time, so treat these as
  upper bounds. (b) Without meaning to, I timed Vitest startup with no browser: a mis-quoted file list
  matched no files, and `yarn vitest run --project headless` took 3.05 s wall and 286 MB RSS to exit.
  (c) The planned headless chunk did not run. I took and released the GPU lock, but the permission
  system denied the retry, so I did not try again. The two-directory chunk is left for an implementer
  (task A1 acceptance). The peer was busy with build:release and then its Node chunks, so I ran no
  Node directory and no tsc. The peer's `.typecheck/r19/final/progress.txt` only had
  `22:14:30 start gsa` when this was written.

## 1. Where verify's time goes

| step | time | peak RSS | source |
|---|---|---|---|
| lint, upstream-first, contract | 11 s | 0.8 GiB | verify-landed-5 |
| typecheck (source) | 14-16 s | 2.2 GiB | verify-landed, -5 |
| typecheck-tests (242 families) | **286 s warm, 789 s colder** | 4.0 GiB | verify-landed-5, verify-landed |
| build, exports, packed consumer | 22-41 s | 2.7 GiB | verify-landed-2, -5 |
| test-node (1,854 files, 1 worker) | **1,391-1,544 s (23-26 min)**, "tests 97%, transform 2%, import 1%" | **6.85-10.83 GiB** | verify-landed-3/4/5 |
| test-headless (212 chunks, 1,409 files) | **3,569 s (59.5 min)** | n/a | report mtimes |
| r19 identity checkpoints (new, not in the 11-18 run) | about 2 x 1.2-1.7 s x 222 commands = **9-12 min** | 0.4 GiB | measured (above) |

A full verify is therefore about 90 min of commands, plus about 10 min from r19's new input-identity
checkpoints. That matches the "about 2 h" figure. Correction to context.md: the Node suite takes
26 min, not 4, and its single worker peaked at 10.83 GiB, 1.2 GiB below the 12 GiB kill ceiling.

### Headless breakdown (212 chunks)

| component | total | median per chunk |
|---|---|---|
| wall | 3,569 s | 8.5 s |
| in-file (test bodies) | 2,260 s (63%) | 3.4 s |
| previous chunk end to this run's `startTime` (yarn spawn, Node, Vite config, project setup) | 299 s | 1.06 s |
| `startTime` to first file start (Chromium launch, Vite server, orchestrator page, setup files, first transform) | 792 s | 2.99 s |
| gaps between files (new iframe, module transform for the next file) | 215 s | 0.12 s per file |
| teardown | 2 s | 0 |
| **fixed overhead (wall minus in-file)** | **1,308 s (22 min)** | **4.5 s (p90 7.9 s)** |

- Chunk sizes are very small. 38 chunks hold 1 file, 39 hold 2, 28 hold 3, 20 hold 4 and 16 hold 5.
  The 111 chunks with five files or fewer and under 5 s of tests cost 804 s of wall time for 176 s of tests.
- Outlier: chunk 203, `kepler/test/workflows/ui/workbench-review-fixes.spec.ts`, spent **96.9 s booting
  before a file that runs in 0.13 s**. It imports `react`, `react-dom/client` and the kepler-compute
  example source tree. Neither React entry is in `optimizeDeps.include`. My reading (not proven) is
  that Vite discovered those dependencies at runtime and re-optimised, or transformed the example tree
  cold. Other boots above 5 s: `lenses/.../ladder-lens-element` 12.8 s,
  `kepler/test/profile/dataset-network-profile` 12.0 s, and ten more at 5-7 s.
- `kepler/test` (113 files in one chunk) has 54 s of inter-file gaps (0.48 s per file), the largest
  transform cost among the gaps.
- In-file time is concentrated: the top 25 files take 691 s (31%), the top 50 take 902 s (40%). 88 files
  run longer than 5 s; 941 of 1,409 run under 1 s.

## 2. Headless chunking design

Why every directory gets a fresh `vitest run`, from the code, commit `abe0b235` and session memory:
- **Report membership certification.** Each chunk's JSON report must list exactly its files, each
  with at least one passing assertion (`checkReport` / `reconcileTestReport`). Vitest's JSON reporter
  lists files that never ran, for example after "browser connection closed", as passed with empty
  `assertionResults`. Small chunks make that failure local and easy to rerun.
- **Long-lived browser instability.** Memory `scalability-pass-facts`: "Kepler headless specs need
  chunks of about 24 files". Long runs in one page closed the browser connection. The likely causes
  are GPU and JS memory building up across iframes; I did not prove which.
- **Device loss.** luma's `getWebGPUTestDevice` keeps a cache on the global object and refreshes a
  lost device (`_refreshLostCachedTestDevice`). Browser `isolate` defaults to true, so each file gets
  a fresh iframe and its own device. A lost device poisons at most one file, and a fresh browser per
  chunk caps any cross-file leak.
- Nobody wrote down why the chunk boundary is the directory. It is simply `Map.groupBy(files, dirname)`.

Options:

| option | saves | risk |
|---|---|---|
| **A. Bin-pack consecutive directories** into chunks of at most 24 files, splitting known-slow files into their own chunk. Size the chunks with in-file times from the last reports, with a ceiling of about 120 s per chunk. | 212 to about 70 chunks: about 140 x 4.5 s = **about 10-11 min** | Low. Certification is unchanged because each chunk is still an exact file list. The 24-file cap stays within the size known to be stable. A failing chunk reruns more files. Keep `--chunking directory` as a fallback. |
| B. One Vite server and browser across chunks, using Vitest's programmatic API (`createVitest`, then `runTestSpecifications(chunk)` per chunk, recycling every K chunks) | Most of the remaining 4 s per chunk: about 4-5 min after A | Medium to high. This brings back the long-lived browser that chunking exists to avoid. Per-chunk JSON output needs a custom reporter hook. Vitest 5 semantics for repeated runs in one session are unproven here. Defer. |
| C. `vitest --shard` | Nothing on one machine | Shards are for separate machines. Running them at the same time on one GPU defeats `fileParallelism: false`. Reject for certification. |
| D. Two concurrent headless lanes (the peer is about to try this) | Possibly 1.3-1.8x, because many specs are bound by submit and readback latency (Sinkhorn: 49-cell grids, 800 iterations) | Medium. GPU memory contention on unified memory, timing-sensitive specs, and two Chromium plus Vite trees. Use it only for quick tiers, run the large-scale specs in a single lane, and decide after the peer's lanes report flakes and RSS. |
| E. Browser `isolate: false` | At most the 215 s of inter-file gaps | High. Every file shares globals, the luma.gl "already initialized" state, registries and the device cache. Not worth it. |

**Is `isolate` relevant for the browser project?** Only as option E. It is already true, the default,
and that is the right setting. Per-file iframe isolation costs about 0.12 s per file (215 s in total);
the 4.5 s per-process fixed cost is far larger.

## 3. Node project

- The config is `pool: 'threads'`, `maxWorkers: 1`, `isolate: false`, and verify passes `--maxWorkers=1`.
  The 1,542 s run reported "tests 97%, transform 2%, import 1%", so transform caching is worth at most
  about 45 s. The Node suite is bound by test bodies, not overhead.
- **Memory is the real problem.** With `isolate: false`, one worker keeps every module graph and fixture
  for all 1,854 files: peak RSS was 6.85, 10.30, 10.78 and 10.83 GiB across four runs, at a 12 GiB
  ceiling. The context's "about 2 GB for analysis-core" fits that. The growth is cumulative, not one heavy file.
- **Would 2 workers be safe in one invocation?** No. Each worker would build up its own graph, and on top
  of a run that already peaks at 10.8 GiB that is likely to exceed 12 GiB. The r19 "final" run with up
  to 4 files in flight finished in 933 s against 1,542 s serial (1.65x), but per-file time inflated
  2.3x from CPU contention. The 12 cores are 6 performance plus 6 efficiency.
- **Recommended shape:** run test-node as about 5-8 area chunks (as the peer is now doing with 5) so
  RSS resets per process. Run `--maxWorkers=2` only inside chunks whose measured single-worker peak is
  under about 4 GiB. Expected time is about 1,000-1,100 s, and the peak RSS margin improves sharply.
  Risk: specs that only pass because an earlier spec left shared state behind
  (memory `kepler-node-spec-isolation-facts`) can change outcome. Chunking only removes sharing, so it
  can expose such a dependency but not create a new leak. Run the whole project once to compare.
- **Vite caches:** the dependency-optimiser cache (`node_modules/.vite/vitest/<hash>`, 49 MB) is already
  kept and shared between runs. The module transform cache is in memory per process. Vitest 5.0.2 has
  `fsModuleCache` (with `fsModuleCachePath`, default `node_modules/.vitest-cache`): "Cache transformed
  modules on the file system and reuse them between reruns and separate Vitest processes". That is
  small for Node (at most about 3% of the time) but could matter for the 212 headless processes. I did
  not check whether it applies to browser mode. It is worth one probe, but it adds disk use on a volume
  that is 96% full.
- Slowest Node files (r19 final run, contended times):

| file | time | cause |
|---|---|---|
| `polygon-overlay/overlay-face-labelling-executed.node.spec.ts` | 396 s, of which **355 s in one test** | CPU emulation of the overlay shader on a 1,000-vertex A/B scene, only to reproduce `ringRequired 521 > rings 512`. A smaller scene with a cap just below its required ring count tests the same overflow path. |
| `analysis-core/kernel-audit-memory-layouts.node.spec.ts` | 247 s | 3,140 tests. A structure audit; a natural member of the slow or structure tier. |
| `analysis-core/measure-typecheck.node.spec.ts` | 140 s | Starts real compilers. Tooling tier. |
| `analysis-core/contributor-contract-checker.node.spec.ts` | 90 s | 217 tests, each parsing source. Tooling tier. |
| `kepler/test/curated/curated-analyses.node.spec.ts` | 82 s | 20-seed recovery studies (kriging 30 s). Slow tier. |
| `utils/build-inputs-and-outputs.node.spec.ts` | 74 s | Real builds. Tooling tier. |

The top 25 Node files are 52% of in-file time. Script and tooling specs (build, release, typecheck,
packed archive, contract checker) are about 400 s of it and only matter when `scripts/**` changes.

## 4. Long-tail headless specs (top 5)

| file | time | why slow | tier |
|---|---|---|---|
| `spatial-join/spatial-join-edge-slabs.spec.ts` | 111.8 s, of which 111.6 s in the A/B test | A **performance A/B**: 5 polygons of 50k vertices against 1e6 points, 4 runs x (2 warm-up + 5 repeats x 5 timed encodes) = 108 timed encodes. The timings are only `console.log`ged; the only assertions are equality between walk, slabs and prepared. | Move the timing loop to `spatial-join-edge-slabs-bench.spec.ts` (benchmark tier). Keep a correctness test with the same 50k-vertex polygons, which is what exercises slabs, at 1e5 points with a single read per route: about 5-10 s. |
| `spatial-clustering/hdbscan-scalability.spec.ts` | 70.2 s | Scale is what it tests: 4M Gaussian points (26 s) and 1M identical points at minimumSamples 32 (41 s). Each test creates and destroys its own device. | **Slow tier.** Do not shrink; these guard the raised caps and the duplicate pathology. |
| `optimal-transport/stm09-sinkhorn-divergence.spec.ts` | 41.7 s, of which 34.4 s in one test | 3 seeds x up to 800 iterations on grids of at most 7x7. The command graph unrolls `ITERATION_COMMAND_NODE_COUNT x maximumIterations` nodes, so cost is per-dispatch latency, not data. | Slow tier, or a quick-tier variant with one seed. Input size cannot shrink further; iterations and seeds are what cost. |
| `gpu-graph/parity-wp3-modularity-optimization.parity.spec.ts` | 37.5 s | 89 parity cases of about 0.4 s each: many small latency-bound GPU runs, one cached device per file. | Normal tier. Nothing is wrong; it is the sum of many cheap cases. A parity tier could take these. |
| `cell-cover/gpu-cell-cover-scanline.spec.ts` | 36.4 s | The H3 scanline-versus-bounds comparison enumerates bounds up to `BOUNDS_FEASIBLE_LIMIT = 4_000_000` candidates as the baseline (22 s). Quadbin cases sweep 3 resolutions x 3 containments x 2 enumerations x 2 edge-slab settings with 2M capacity. | Slow tier. Optionally cap the bounds baseline at about 5e5 in quick tiers. |

More A/B timing loops inside correctness specs, which belong in the benchmark tier:
`spatial-join-query-order.spec.ts` (13.9 s, "A/B: querySort off vs on, 1e6 points"),
`permutation-sequential-stopping.spec.ts` (20.9 s, "A/B: sequential stopping versus the full run")
and the cell-cover scanline "A/B" case (8.8 s). Together with edge slabs that is about 155 s.
`catalog-platform5-weights-chunked.spec.ts` spends 17 s at `chunkRows 1`, which is deliberate and slow tier.

## 5. typecheck-tests

- `scripts/typecheck-tests.mjs` calls `spawnSync(tsc, ['-p', family, '--noEmit'])` once per family:
  242 processes in sequence, each with its own `incremental` `.tsbuildinfo` in `.typecheck/test-families/`
  (88 MB in total).
- **The incremental caches work.** TypeScript 6.0.3. For example, `analysis-gpu-graph.tsbuildinfo` has
  638 `fileInfos` with sha256 versions and no `semanticDiagnosticsPerFile` or `errors` entry, meaning it
  was fully checked and clean. Warm runs (286 s) take about a third of colder runs (789 s), and memory
  records "415 s for all groups warm".
- **The warm cost is about 1.2 s per family of process start and parsing.** `tsc -p` rebuilds the whole
  Program, parsing lib, luma.gl and Arrow declarations and all imported source, before it compares
  versions. Only semantic checking is skipped. Cheap fix: a **pre-check that skips unchanged families**.
  For each family, read its `.tsbuildinfo`, require no pending diagnostics or errors and the same
  `options` and `root` as the generated config, and compare a memoised sha256 of every `fileNames`
  entry with `fileInfos[i].version`. Skip the spawn when all match. Expected: about 5-15 s when nothing
  changed. After a one-contributor edit, only families whose programs contain that file rerun.
- Risk: a newly added file that changes module resolution without changing any existing file. Mitigate
  by also hashing the family's generated config, every `package.json` and `tsconfig*.json`, and the
  family root list. Keep `--no-skip` and use it in release qualification if wanted.
- Next steps if more speed is needed: run 2 families at a time (peak 4 GiB each, so 8 GiB is under the
  ceiling, but swap is small), or an in-process runner sharing parsed `SourceFile`s for lib and
  `node_modules` across programs. The second is more work.

## 6. Cheap wins, ranked by time saved x safety

| # | change | saves (full verify) | safety | file(s) |
|---|---|---|---|---|
| 1 | Stat-memoised identity hashing: reuse a file's hash when (size, mtimeNs, ctimeNs, ino) are unchanged; keep the full content hash at verify start and finish; per-chunk checkpoints use the stat memo | about 8-11 min | High. Same-size edits with identical nanosecond mtime and ctime are not a realistic threat; start and finish stay byte-exact. | `scripts/verification-policy.mjs` (`captureQualificationIdentity`), `scripts/verify.mjs` (`checkpointInputs`) |
| 2 | Bin-pack headless chunks (at most 24 files and about 120 s; slow files alone; fallback `--chunking directory`) | about 10-11 min | High. Certification unchanged. | `scripts/verify.mjs` (chunk planner), `scripts/verification-policy.mjs` (pure `planHeadlessChunks` helper) |
| 3 | typecheck-tests skips unchanged families | about 4.5 min warm and no change; less after an edit | Medium-high | `scripts/typecheck-tests.mjs` |
| 4 | Node in area chunks, `--maxWorkers=2` where the chunk's measured peak is under about 4 GiB | about 8 min, and peak RSS drops from 10.8 GiB toward about 5 GiB | Medium (ordering) | `scripts/verify.mjs`, `scripts/verification-policy.mjs` |
| 5 | Move A/B timing loops into `-bench.spec.ts` siblings; keep equality assertions at reduced points | about 2.5 min headless | High (the benchmark tier keeps them) | 4 spec files listed in section 4 |
| 6 | Shrink the overlay ring-capacity overflow scene (355 s contended, likely 150-250 s serial) | about 2-4 min Node | Medium. Must still assert `overflow 1` with `ringRequired > rings`. | `polygon-overlay/overlay-face-labelling-executed.node.spec.ts` |
| 7 | Add `react`, `react-dom/client` (and anything else the kepler-compute example pulls in at runtime) to `optimizeDeps.include` | up to about 1.5 min, if the 97 s boot was re-optimisation | High. Confirm with one measured run before and after. | `vitest.config.ts` |
| 8 | Slow-tier manifest (`test/slow-specs.json`: file and reason) consumed by the quick tiers and by the chunk planner, which isolates these files | No saving in the full gate; large for iteration (top 25 headless = 31%, top 25 Node = 52%) | High (the full gate still runs everything) | new `test/slow-specs.json`; consumed in `scripts/verification-policy.mjs` |
| 9 | Probe `fsModuleCache` for headless | unknown, up to part of 792 s boot and 215 s gaps | Unknown, plus disk use | `vitest.config.ts` |
| 10 | Two headless lanes, quick tiers only | possibly 15-25 min | Medium. Wait for the peer's lane results. | `scripts/verify.mjs` or the quick-tier runner |

Do not do: browser `isolate: false`, `--shard` on one machine, or a single 2-worker Node invocation.

Rough full-verify estimate after items 1-7: typecheck-tests about 0.5-5 min, Node about 17 min,
headless about 45 min, plus about 1 min of small steps: about **65-70 min, down from about 100-110 min**.
Change-specific tiers (other research areas) are the bigger lever for iteration.

## Implementation tasks, split by disjoint file ownership

**Implementer A: verify runner** (owns `scripts/verify.mjs`, `scripts/verification-policy.mjs`,
`modules/analysis/test/analysis-core/verify-command.node.spec.ts` and
`modules/analysis/test/utils/release-qualification.node.spec.ts`; reads `test/slow-specs.json`)
- A1. Write a pure `planHeadlessChunks(files, {maximumFiles: 24, maximumSeconds: 120, durations, slowFiles})`
  helper that groups sorted files into consecutive bins and gives slow-manifest files their own chunk.
  Durations come from the most recent receipt's reports; with none, use one second per file. Add
  `--chunking directory|packed` (default packed), record the plan in the receipt, and keep exact-membership
  reconciliation per chunk. Acceptance: under the GPU lock, time one 2-directory packed chunk (for
  example `gpu-dataframe/time-window-filter` plus `value-cube`; the separate chunks took 6.4 s + 6.4 s
  with 4.1 s of tests). Expect about 8-9 s.
- A2. Stat-memoised `captureQualificationIdentity` (exact mode for start and finish, memo mode for
  per-command checkpoints). Test that an edit with a restored mtime is still caught at the finish.
- A3. Node area chunks (about 5-8, from the peer's 5-chunk timings and RSS) with a per-chunk
  `maxWorkers` taken from a small table. Receipt inventory over the union of chunks must equal
  `listTestFiles(node)`.
- A4. Read the slow manifest in `listTestFiles` (a `kind` or tier filter) for quick tiers; the full
  gate is unchanged.

**Implementer B: typecheck-tests** (owns `scripts/typecheck-tests.mjs`,
`modules/analysis/test/analysis-core/typecheck-family-stages.node.spec.ts`, and
`measure-typecheck.node.spec.ts` only if needed)
- B1. Unchanged-family pre-check as specified in section 5, with a shared per-path hash memo, a
  `--no-skip` flag, and a printed "skipped N of 242 (unchanged)" line. Tests: change a source file
  imported by one family and only that family reruns; add a family root and it reruns; a family with
  cached errors always reruns.

**Implementer C: spec and config hygiene** (owns the listed spec files, new `-bench.spec.ts` siblings,
`test/slow-specs.json`, and `vitest.config.ts` `optimizeDeps` only)
- C1. Split the A/B timing loops out of `spatial-join-edge-slabs`, `spatial-join-query-order`,
  `permutation-sequential-stopping` and `gpu-cell-cover-scanline` into `-bench.spec.ts` files, and keep
  equality assertions at reduced point counts. Run each changed headless file once under the GPU lock.
- C2. Shrink the overlay ring-capacity overflow test so it asserts the same overflow contract on a
  smaller scene (pick a ring cap one below the scene's own `ringRequired`).
- C3. Create `test/slow-specs.json` with entries for hdbscan-scalability, sinkhorn, cell-cover-scanline,
  dorling neighbor-grid, rts04-cold-pyxccd, the delaunay 1e5 test file, catalog-platform5-weights-chunked,
  kernel-audit-memory-layouts, curated-analyses and the tooling specs, each with a reason. Coordinate
  the schema with A4.
- C4. Add the kepler-compute runtime dependencies to `optimizeDeps.include`, then measure the
  `workbench-review-fixes` chunk once under the GPU lock (before: 96.9 s boot).

Shared rules: all edits go in a staging clone, never in main or r19. No state-changing git. Hold the
GPU lock for every headless run. One heavy job at a time.
