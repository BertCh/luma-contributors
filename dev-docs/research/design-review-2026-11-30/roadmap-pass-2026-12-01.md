# Roadmap pass of 2026-12-01

Follow-up to the [implementation of the design review](./implementation.md): the rows that pass left
open, the leftovers of the [luma.gl use review](../luma-10-upgrade-2026-11-29/optimal-use-review/implementation.md),
and the maintainer decisions of 2026-12-01.

## Maintainer decisions of 2026-12-01

1. The catalog is published at `@luma-contributors/analysis/catalog`; nothing remains at
   `gpu-spatial-analysis/ontology`. The package root exports the catalog lookups
   (`searchGPUAnalysisTasks`, `queryGPUAnalysisOperators`, `getGPUAnalysisOperator`,
   `getGPUAnalysisOperatorForms`); the recorder stays at `computation-record`. (The maintainer left
   the choice to the lead; this was the review's recommendation.)
2. Compatibility paths survive publication only where committed lens records or scenario IDs read
   them. None did, so the lowering key and callback, the one-argument getter for input ports, the
   removed-prop migration diagnostics and the compatibility URL pages were removed.
3. Default node IDs and node order are not a compatibility surface. The four intermediate nodes
   removed on 2026-11-30 stay removed.
4. Resident SQL views that are not word-aligned follow published luma.gl 10.0.0, which refuses them
   (graph data views, dataframe expressions, tables, gather). Kepler routes such statements to DuckDB.
5. On conditional tests (Quantile LISA, LOSH, the local permutation test) `status.complete` means
   every eligible row was tested; `ineligibleCount` counts rows untested by design.
6. `candidateOverflow` on derived weights means capacity only. This reverses CPL-03 of 2026-11-20.
   An inherited certificate failure clears `outputWeights.status.complete` and sets the optional
   `output.status.inputIncomplete`.
7. Splat frame and depth producers report projection-precision culls in `precisionCullCount`,
   separately from capacity loss, through fusion and meshing.
8. The DR-13 names deferred on 2026-11-30 were renamed without aliases: `sceneRows`,
   `extractionCellIndices`, `'first-surface'` and `'maximum-weight'` (`GPUSplatDepthStatistic`),
   `neighborCount`, `GPU_JACQUEZ_MAXIMUM_NEIGHBOR_COUNT`, capture kind `'single-ring-polygons'`.

## What was done

| Rows | Result |
| --- | --- |
| DR-06 | All 1,278 remaining `snapshotConstructionFields` call lines migrated to `captureConstructionFields`; the legacy export removed; `captureConstructionFieldSubset` for key lists built at run time. 21 latent reads of uncaptured fields were found and fixed, each with a regression (for example Quantile LISA never wrote `ineligibleCount`; three paths dropped `weights.neighborCounts` and so skipped their alias checks). |
| DR-12 | The website function page shows which output feeds which input, with quantities, companions and unresolved conditions. |
| DR-13, DR-15 | Decisions 1, 2 and 8 above; 61 Kepler and example files moved to `/catalog`; 774 getter calls migrated; 134 diagnostics removed. |
| DR-14 | Four more splat leaves export by name; three validators without outside callers withdrawn. |
| DR-16 | `gpu-dbscan.ts`, `gpu-hdbscan.ts`, `gpu-pycnophylactic-interpolation.ts`, `gpu-key-lookup.ts`; baselines and source map regenerated. |
| DR-18 | Runtime-buffer table label renamed on 44 pages; blank field descriptions 110 to 6. |
| DR "left open" | Decisions 5 to 7; `node.kernel` on the point-cloud chunk, cell-row, cell-level and cell-topology factories. |
| L10-11 | All 428 lens records recaptured on 10.0.0; twins, view models and lens page data regenerated. |
| L10-15 | Decision 4; strided column profiles above 65,536 rows take the CPU path. |
| L10-17 | The kepler wide sort is one SQL query, admits every size the old programs admitted, and the old programs are deleted. |
| L10 review | The three fix streams of 2026-11-30 that were never reviewed were reviewed; five column-profile packing defects were fixed. |
| Website | The 14 older catalog errors were fixed; the check reports 0 errors. |

## How it was done

Staging clone on branch `roadmap-2026-12-01`. Five Claude Opus coordinators each ran Codex
`gpt-6.2-sol` implementers with a `gpt-6.2-astra` reviewer and one fix round per stream (about 40
streams). Five astra cross-stream reviewers then read the combined change and found 15 blockers and
about 30 further defects between streams. Most were status maps copied with object spread, which
drops inherited fields and with them a failed weights certificate; others were resident SQL
identifier binding and the capture-kind rename against committed records. Six fix streams fixed
them; a review of three of those found 9 more blockers in the same classes, fixed in a second round.

## Gate (2026-12-01, Node 22.23.4, one Apple Metal adapter)

| Step | Result |
| --- | --- |
| lint, upstream-first, contract check, source typecheck | Pass inside `yarn verify`, and again after the last edits |
| test typecheck | Pass inside a resumed `yarn verify` (all 250 stages), after three `WeakMap` typings were fixed |
| build, package exports, packed consumer | Pass inside the resumed `yarn verify` |
| Node | All seven area chunks run (the first inside verify, the other six outside it so failures could be collected): 41,050 tests, 21 of them failing on the first run, all in five spec files pinned to behaviour changed on purpose (retired diagnostics, the new root lookups in the packed fixture, a docs sentence); each was corrected and rerun. |
| Headless | All 127 packed chunks (2,086 files, 20,691 tests) run outside verify. One real regression: the GPU join staleness check compared against the old registration signature format (7 tests); fixed and rerun. Eight Kepler files that ran no tests after a browser connection drop pass alone. |
| Lens records | All 428 recaptured twice (after the fix rounds); lenses Node specs pass. |
| Website catalog check | 0 errors (14 before). |

One uninterrupted `yarn verify` was not run.

## Left open

- Twenty-seven other direct node-creation sites do not publish `node.kernel`.
- The wider barrel audit (DR-14) and per-operator reference ownership (DR-18).
- Crossfilter: a resource-ID collision can still leave reservations on the caller's graph; published
  luma.gl has no non-mutating probe.
- `GPUSpatialFrame.origin` is frozen but typed mutable; the `instanceof GraphDataView` check in
  `urban-landscape-destinations.ts` fails for a view from the other module format.
- LISA Markov periods share one private z-score scratch buffer (kept under decision 3).
- Splat website run captures show the old status text until recaptured; `verify-runs` was not run.
- The second fix round for the weights, SQL and kepler areas was not reviewed again.
