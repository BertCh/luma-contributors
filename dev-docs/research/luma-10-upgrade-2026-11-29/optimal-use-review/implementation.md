# Implementation of the review (2026-11-30)

What was done with the findings in [README.md](./README.md), in the order it suggested. Nothing
here is committed.

## Result

- **Dead code is gone**: 5,092 lines (the lens chart kit and one orphan helper), plus the smaller
  duplicates listed in section 2.
- **The `@internal` exposure is now guarded, not removed.** No untagged equivalent exists for the
  imported helpers, so no call site moved. `yarn check-upstream-first` now reads the tags from the
  installed declarations and holds the imports to a baseline that can only shrink (347 sites). A
  proposal asks upstream to support the helpers.
- **Fourteen of the sixteen defects are fixed**, several in a narrower form than reported. The
  other two are unchanged: the proposed fix rejected valid encode-time overrides, and the
  published encoder already rejects shared physical bindings.
- **All four unused shader modules are dropped.**
- **Sixteen of the twenty API replacements landed**, some in part; three were skipped. The
  largest (the kepler wide sort) is written but switched off.
- **Fewer than half of the "declared work" reductions landed.** The rest were skipped: a published
  operation that returns the same values still changes a workload annotation, exceeds a scratch or
  submission budget, or reserves a name a caller may own.
- **Seventeen upstream proposals are written** (register entries 28 to 44), with two more that
  came out of the work (27 and 45). None is filed upstream.

Outside the dead code, source did not shrink. Package source gained 1,630 lines and lost 1,378
(76 files); the two examples gained 470 and lost 255 (28 files). Most of the growth is defect
fixes. Tests gained about 10,300 lines in 132 files. The review's own estimate of what published
APIs could remove was 380 to 460 lines.

## How it was done

Twelve `gpt-6.2-sol` streams worked in the shared checkout, split by directory ownership, and a
thirteenth updated the guides and changelog. Each was reviewed once by a `gpt-6.2-astra` reviewer
and then fixed or partly reverted by a fresh session. Five of the first reviews asked for part of
the work to be reverted.

The lead then integrated the streams, ran the gates, and had four more read-only reviewers read
the integrated change, slice by slice. All four found problems the gates had not: wrong results in
two kepler routes, three regressions in error paths, and two Markov changes that broke graphs a
caller could build. Three further fix streams dealt with those. **That last round of fixes was
checked by tests but not reviewed again.**

## Outcome by roadmap row

### L10-13 Dead and duplicated code (done)

| Item | Outcome |
| --- | --- |
| Lens chart kit, `pair-histogram-mask.ts` | Deleted (5,060 and 32 lines). The test-selection fixture names `timing-view.ts` instead. |
| Serial time-router kernel | Construction removed. The standalone router keeps its bare-ID preflight and returned node IDs. |
| `submitTimedLensGraph` | Removed; five callers use `submitGPUCommandGraphWithTimings`. |
| Second physical-buffer pass | Removed in six network contributors, and a repeated check in coarsening. |
| `readAllBuffers` | Removed with its test. |
| Record workload and publication shapes | Alias the published types; `GPUComputationWorkload` stays exported. |

### L10-14 Imports tagged `@internal` (guarded; exposure remains)

- `scripts/check-upstream-first.mjs` resolves each named import through the package's public entry
  to its installed declaration and reports those tagged `@internal`. It covers type imports,
  ambient-module bodies and JSDoc `@import` tags, and applies the path rules to JSDoc imports too.
- `scripts/upstream-first-internal-baseline.json` allows the existing sites. A new site fails the
  check; a stale allowance fails it; `--update-internal-baseline` only prunes.
- The baseline holds 347 sites. Two fell away when three cell-measure families began sharing one
  dispatch helper.
- Proposal 27 and [draft 06](../../../upstream-drafts/06-supported-external-kernel-helpers.md) ask
  upstream to support seven helpers. Until that lands, a patch release inside `~10.0.0` can still
  remove them.

### L10-15 Defects

| # | Defect | Outcome |
| ---: | --- | --- |
| 1 | Resident SQL ignores a view's offset | Fixed for nonempty, word-aligned views: values, validity, lookup tables, outputs and atomics each use their own base. **A view that is not word-aligned still reads from word zero**; a test now records that as a known limitation. |
| 2 | Weighted grid keys on cell boundaries | Fixed; both routes use the published coordinate formula. |
| 3 | `SELECT *` with a `-validity` column | Fixed. Unique outputs keep their old resource IDs; only the duplicate gets a new one. |
| 4 | Strided column-profile packing | Fixed for word-aligned rows, including an attribute at a nonzero offset inside the row. Rows that do not start on a word boundary keep the previous copies. |
| 5 | Owned attribute-buffer meter | Fixed. |
| 6 | Recorder texture dependencies | Fixed: mip, layer and aspect ranges, and attachment reads. A whole-texture summary without a recorded handle uses conservative mip bounds, because the published summary omits the declared mip count. |
| 7 | Snapshot staging leaks | Fixed in the three runners and the raster and S2 harnesses. |
| 8 | Snapshot views across module formats | Fixed. |
| 9 | Crossfilter retry after a collision | Fixed. Transfer node IDs are now checked before anything is reserved, so a corrected backend can be built on the same graph. |
| 10 | Typed arrays from another realm | Fixed. |
| 11 | Segmented-sum alias exclusion | Not changed. A check on native handles at construction rejected valid encode-time overrides; the published encoder already rejects shared physical bindings. |
| 12 | Uniform left alive on pipeline failure | Fixed in both builders. Proposal 45 records the matching shader lifetime in the published `Kernel`. |
| 13 | Raster band conversion priced at eight nodes | Fixed. Walking cost admits 26,207 iterations (was 26,196). |
| 14 | Anonymous workloads dropped | Fixed for workloads with a nonzero numeric field or a variant. A bare command count still leaves invocations unknown. |
| 15 | Physical-output validators and shared native handles | Not changed, for the same reason as 11. |
| 16 | Point-cloud component count | Fixed for `vertex-list<float32x3>`. |

### L10-16 Unused shader modules (done)

Quadbin routes no longer include `dggs`; point-cloud norm refinement uses the integer fp64
predicate profile; H3 and S2 double-single measures use arithmetic-only fp64; standalone
single-precision S2 measures omit the covering library.

### L10-17 Replacements with published APIs

| Local code | Outcome |
| --- | --- |
| Kepler wide sort | **Written, switched off.** The one-query route sits behind an internal switch; the old programs still run. See "Open decisions". |
| H3 integer face walk | Done: six consumers use the published substrate transitions (91 lines out, 14 in). |
| Dictionary rank remap | Skipped: `GPUUint32Gather` changes node IDs and adds workload annotations. |
| Test comment stripper | Done: `stripWGSLComments` delegates to `maskWGSLComments`. The showcase's scanner is unchanged. |
| Kepler grid keys | Done (defect 2). |
| Picking encoders | Done: eight shaders use deck.gl's `picking`. IDs at or above `0xffffff` now produce no hit. |
| `createParameterArray` | Done. |
| Backing-buffer resolvers | Done for the four that match the published resolver exactly. |
| H3 hex-plane and corner helpers | Done. |
| High-word gather after a wide sort | Done. |
| Kriging extent copies | Done. |
| `GPUVectorLayerBatch`, `KeplerGroupByOperation` | Done; both exported names remain as aliases. |
| Run-head count | Skipped: the direct route created a dependency cycle on a shared output buffer. |
| Sampler rank scatter | Skipped as proposed. Instead, a sample without strata or tickets selects straight from the sorted permutation. |
| Second FFT scratch check | Done. |
| BigInt splitter | Done; `splitBigIntToWords` stays exported. |
| Binding-relative offsets | Done (five uses of `getViewElementOffset`). |
| Internal type aliases | Done. |
| Shared cell-row dispatch | Done (319 lines out, 213 in). |
| Shared class-break input sort | Done, but it added lines (117 out, 188 in). |

### L10-18 Reductions in declared work

| Item | Outcome |
| --- | --- |
| Percentiles solve elapsed times only | Done: 122 to 62 nodes at 60 departures. |
| Resilience alternates its tables | Done: 1,182 to 1,148 nodes at 1,024 vertices. |
| Nearest ordering skips single-row chunks | Done. |
| Regrouping with one populated chunk | Done for nearest queries only. |
| Class breaks sort once | Done. |
| Showcase quake tables | Done where both passes fit the old per-node bound; otherwise the old route runs. |
| Native-label reprojection copy, EVI repeated gathers | Done. |
| Sinkhorn partial buffer, LISA z-score workspace, kriging and scan scratch | Done. |
| Geohash and A5 decode once; count-only measures skip geometry | Done. |
| Kernel records with recording off | Done: built on demand. |
| Packed readback | Done: decoded inside `mapAndReadAsync`. |
| Lens harness outputs | Done: allocated by byte length. |
| Kepler all-row sort | Done: no selected-count read or mask copy. |
| Visibility distances shared with centrality | Skipped: exceeds the 12 KiB scratch cap. |
| Registration FFT batch | Skipped: twenty oversized steps at the submission cap. |
| Centrality co-submission | Skipped: seven commands under a cap of five. |
| Zonal feature order, Hilbert outputs, first-match lookup | Skipped: dependency cycles or a helper outside the stream. |
| Splat scans, summit compaction, support flags, pending-state nodes, contour overflow | Skipped: each removes a node or changes a workload a caller can depend on. |
| Histogram matching, periodic screens, radius-zero conversion | Skipped: changed workload annotations. |
| Tile-base specialization, ring high-key gather, flow proxy, coarsening keys, path witness, adjacency scatter | Skipped: changed annotations or budgets. |
| Exact-key grid offsets | Backed out by the lead: 80 lines added to save three nodes on grids of one to four rows. |
| Direct Markov period views | Reverted after the final review (see below). |
| Sparse-key grouping on the GPU in kepler SQL | Reverted after the final review. |
| Automatic sort for make-valid and segment BVH | Not taken: its node ID can collide with a caller's. |
| Removing the 196 lens output copies | Not taken: needs a paired GPU comparison. |

### L10-19 Upstream proposals (written, not filed)

Entries 28 to 44 in [the proposals register](../../../upstream-proposals.md) cover the seventeen
pieces in section 6 of the review. Entry 27 asks for supported kernel-authoring helpers; entry 45
records the shader lifetime on a failed `Kernel` construction.

## What the final review changed

| Finding | What was done |
| --- | --- |
| Sparse-key grouping could publish an incomplete result (`SUM` rounded in `HAVING`), threw on an aliased key, and allocated past its own check | Route reverted; the alias query falls back to DuckDB again, with a router test. |
| Column-profile packing ignored the attribute offset and issued unaligned copies | Fixed, with both layouts tested. |
| The collision fix renamed every SQL output resource | Old IDs restored for unique outputs. |
| A corrected crossfilter backend could not reuse a graph after a collision | Transfer IDs checked first. |
| The recorder kept a stale writer after a whole overwrite of an array texture | Uses the published layer count; two fixtures. |
| A JSDoc import of an `_internal` path passed the checker | Path rules applied to JSDoc imports. |
| Direct Markov writes created a dependency cycle, and direct reads lost the input snapshot | Staging restored in both contributors; pipeline pins back to 18. |
| Packed readback bypassed two memory-backed test buffers | Both now serve `mapAndReadAsync` too. |
| Three fixtures could not detect the fault they were written for | Percentile, kernel-record and paged spatial-join fixtures strengthened. |

Not acted on:

- Removed intermediate node IDs and SQL views that are not word-aligned (open decisions 1 and 3).
- The percentile solves now share one predecessor scratch table. A reviewer showed a later solve
  overwrites it; the table is private to the contributor and its reducer reads only elapsed
  labels, so no caller can observe it.
- The timestamp NaN-payload test discriminates only in a cold process. It guards a change that
  was reverted, so it was left as it is.

## Open decisions

1. **Removed intermediate nodes.** A reviewer showed that a caller naming a removed node in
   `dependsOn` or `GPUSnapshotTap.afterNode` now fails to compile (resilience copies, percentile
   arrival publications, the native-label copy, EVI gathers). No code in this repository does so.
   The removals are what the review asked for, so they stay, and the changelog lists them. If
   intermediate node IDs are meant to be stable, these four items should be reverted too.
2. **Kepler wide sort.** The one-query route is written and off. Its row-ID parity spec passes on
   Metal for float64, signed and unsigned keys at 272,727 selected rows. What is not shown is that
   it admits every size and memory reservation the old programs admit. Recommendation: leave it
   off until that is checked, then delete the old programs (about 130 to 160 lines).
3. **Non-word-aligned SQL views** still read from word zero. Packing the operand first would fix
   it at the cost of a copy.

## Checks

Run on 2026-11-30 on one Apple Metal adapter, step by step. The full gate on the committed tree that
followed passed every step; see the [release package contract](../../../release-package.md#full-gate-on-the-committed-tree-2026-11-30).

| Check | Result |
| --- | --- |
| `yarn lint`, `yarn check-upstream-first`, `yarn typecheck` | Pass on the final tree. |
| `yarn check-contributor-contract` | One whole run found one new finding: the balanced-sample selection kernel, whose shader changed. Its baseline entry was replaced by hand and the entry for the removed serial router deleted. A rerun limited to the changed directories reports no new findings. The whole check was not repeated. |
| `yarn typecheck-tests` | One whole run passed. The 17 spec files changed afterwards were rechecked on their own and pass. |
| `yarn build`, `yarn verify-package-exports`, `yarn check-packed-consumer` | Pass on the final source. |
| Node project | One whole run of 2,981 spec files and 40,937 tests: 40,421 passed, 398 skipped, 118 failed in five files. 107 were `test-changed-cli` refusing to run below 8 GiB free disk; it passes now that the disk has room. Seven were the lens signature gate, awaiting recapture. Four were real: a selection rule missing for one new spec, and two memory-backed test buffers that faked `readAsync` only. All were fixed. After the last fix streams, 645 spec files in the touched areas were rerun (10,147 passed, 4 skipped, none failed), then the lenses Node specs after recapture. The whole project was not rerun after the last fixes. |
| Headless project, all three packages | 2,083 of the 2,087 spec files on disk pass: 20,680 passing tests, 387 skipped, none failing. The other four are the opt-in jobs. Run in chunks of 20 with a fresh browser each. The last fix streams landed during the run, so the 23 spec files they touched, and three whose browser connection dropped, were rerun afterwards and pass. |
| Lens records | Seven statistics scenarios whose graph changed were recaptured, with their twins and website models. Their result twins differ from the previous ones only in run date and ID. The declaration gate, twin and website parity specs pass (947 tests). |
| Review | Four read-only reviewers read the integrated change. Their findings were fixed or reverted, except three left by decision (removed intermediate node IDs, SQL views that are not word-aligned, one weak test) and one judged not to affect callers. The fixes are covered by tests but were not reviewed again. |

## Still owed

- The kepler browser driver scripts.
- A review of the last three fix streams.
- Re-recording the other 421 lens records on 10.0.0 (L10-11) and the website data that derives
  from them (L10-12). The seven records this work changed are recaptured.
- Filing the upstream proposals.
