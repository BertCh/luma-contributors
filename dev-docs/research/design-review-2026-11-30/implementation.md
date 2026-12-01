# Implementation of the design review (2026-11-30 to 2026-12-01)

What was implemented from [README.md](./README.md), how it was checked, and what is left. The work items are the DR rows of [../../roadmap.md](../../roadmap.md); caller-visible changes are in `CHANGELOG.md`.

## How it was done

- **Where.** A staging clone on branch `design-review-2026-11-30`, because another session was running the full gate in the main checkout. The branch was rebased onto master `dbbe2a046` and landed by fast-forward (seven commits, 4b390c233 at the tip, not pushed).
- **Who.** The lead (Claude Fable 5.2) wrote one specification per stream and did integration, gates and landing. Six coordinators (five Claude Opus, one Claude Sonnet for the documentation streams) each ran four to seven streams. Each stream was one Codex `gpt-6.2-sol` implementer, one Codex `gpt-6.2-astra` reviewer that had not written the code, and at most one fix round (one stream needed two). Thirty-three implementation streams and four integration streams.
- **Testing.** By the maintainer's instruction nothing was tested while streams ran; implementers ran only a scoped typecheck of their own files and byte-identity probes of generated shader text. All testing was done once at the end.
- **Cross-stream review.** After the streams finished, five `gpt-6.2-astra` reviewers read the combined change by area. They found 32 findings, about 27 distinct, 19 of them graded blocker, that no per-stream reviewer could see: a consumer owned by one stream reading a meaning another stream had changed. Fourteen streams got a second fix round for them.

## What was implemented

| Rows | Streams | Result |
| --- | --- | --- |
| DR-01 | lead, O4, O5, F1 | The lowering registration is no longer taught (98 source comments, 17 API pages, the walkthrough, the contract, the shared test helper); "exactly one chunk"; the `packedStatus` claim corrected |
| DR-02 | D1 to D5, F3, F4, F5, H2, H4, I3 | The thirty defects of the review's table, each with a spec. The showcase catchments scene and the Kepler example reader were corrected as consumers |
| DR-03 | O1, O3 | Nine catalog records corrected; 291 records that were tier `scale` by inheritance are `unknown`, 259 cardinalities `unspecified`; coordinate models unchanged. Website cards, the reference destination and the "not extracted" output state |
| DR-04 | D5 | Mantel and HDBSCAN lens formula checks read the code that runs; the unused Mantel publisher and the HDBSCAN factories without callers are deleted |
| DR-05 | K1 | Chunked and tiled routes are built from explicit parameters; no text replacement remains. 4,086 generated WGSL modules across 45 cases are byte-identical to the parent |
| DR-06 | K2 | `captureConstructionFields` returns exactly the captured fields; piloted in four families. `snapshotConstructionFields` is unchanged and has about 1,275 callers left |
| DR-07 | K3, I3 | Both kernel builders and the collective classification builder capture their descriptors once and publish `node.kernel`; explicit workgroup sizes are checked against device limits |
| DR-08 | F1 | `GPUContributorOperation` extends the published `GPUCommandOperation`; the `@internal` `lower` call is gone. The lowering callback and key are kept |
| DR-09, DR-17 | K4 | The core import cycle is removed; one buffer-identity helper; no value import from computation into advice; the ten network-topology refusals are structured errors with unchanged messages |
| DR-10 | F2, F3 | One captured port plan per operation for seven pairs; CPU twins no longer construct GPU operations; unknown output keys are refused; inputs use the checked getter |
| DR-11 | H1, H2, H3, D3 | One network input for routing; a readable cost-table result; an elevation product with datum and loss evidence; generated geometry split into `sourceFeatureRows` and `sourceFeatureIds`; a producer-owned neighbourhood result with one definition of its flags |
| DR-12 | O2 | A port-level successor query for frame, depth, fusion and mesh, used by the website's next steps |
| DR-13 | H4, H5 | `denseLabels`; separate fusion and meshing causes; ray-form union; depth outputs and readable port typed by what was supplied |
| DR-14 | O6, D4, O5 | Named exports for the splat camera leaf; four missing types exported; the Arrow path out of `gpu-network` removed; the experimental status stated in the README |
| DR-16 | O7 | `scripts/generate-source-map.mjs` and `dev-docs/source-map.md` (979 rows). The four file renames are not done |
| DR-18 | O4, O5, I1 | `docs/api/model.md` with a glossary; the contract's checker paragraphs moved to `script-gates.md`; research index rows; every stream's documentation notes applied |
| R19-28 | W1 | Inherited weights certificates survive description, transforms, algebra and transpose |
| STD-04 (part) | W2 | Local and global permutation tests share one status vocabulary; Kepler adapters, cards and the catalog follow it |
| SPL-12 (part) | W3, H2 | `getGPUSplatFrameCapacityPlan`; the typed DSM elevation band |
| TI-07 | T1 | The contract checker's slow traversal fixed (about 380 s to about 10 s on the whole tree) and a per-file result cache that `yarn verify` bypasses |
| CPU-05 / INT-03, TI-10 | O8 | `cpuTwin` on catalog descriptors; the website extractor identifies operation forms by class or factory return type and is compiled by the website project |
| STD-13 | O9 | Fourteen capability IDs named after delivery passes are renamed |

DR-15 (package root, catalog subpath, compatibility residue) was not touched: those are the maintainer's decisions.

## Gate (2026-12-01, Node 22.23.4, one Apple Metal adapter)

| Step | Result |
| --- | --- |
| lint, upstream-first, contract check, source typecheck, test typecheck (249 stages), build, package exports (56 entry points), packed consumer | pass inside `yarn verify` |
| Node suite | first run 68 failing tests in 20 of 3,004 files, all fixed; then all seven area chunks pass in a resumed verify |
| Headless | all 2,086 inventory files pass: 1,896 inside verify (packed chunks 1 to 79); 190 outside it in 24-file chunks after verify stopped at the Kepler chunk on four host specs pinned to the old permutation status shape; six files that ran no tests in a packed chunk pass alone |
| Website catalog check | 14 errors, all present before the pass (master had 21) |

One uninterrupted `yarn verify` was not run. Two verify attempts failed for a reason outside the code: they were launched through a login shell that resolved Node 21.7.1, which cannot `require()` an ES module. After landing, the main checkout was rebuilt and lint, both checkers, the source typecheck and the export check were rerun there.

Regenerated: five lens records recaptured on the device (four permutation scenarios and HDBSCAN), their twins, the website lens view models, the website inventory, the generated Parameters blocks and the source map.

## What the pass taught

- The first full Node run failed 68 tests after every per-stream review and the cross-stream review. None was a wrong result in library code; they were specs, committed records and generated files pinned to behaviour another stream had changed on purpose, and three cases where a fix had gone too far (below).
- **A cross-review fix reversed a recorded decision.** A reviewer called it a false diagnosis that a transform reports an inherited failed certificate on `candidateOverflow`; the fix made the flag capacity-only. Twenty-eight existing tests pinned the decision of 2026-11-20 (CPL-03) that it does. The behaviour was restored and the new derived `complete` word kept beside it.
- **An instruction was read more widely than written.** "Publish `unknown` where an operator claim has no evidence" also blanked coordinate models that had evidence. Restored; the final comparison against the parent shows coordinate models changed for no operator.
- **A stricter gate hid a test-device fallback.** The kernel preflight gained a branch that turned a zero device limit into the default on a null test device. Removed; the test devices report real limits.
- The checker scare (588 new "unregistered contributor" findings mid-pass) was a catalog edit using a lookup the static collector cannot read, not the checker rewrite. Compare old and new on the same tree before blaming either.

## Left open

- Decisions: DR-15; whether `status.complete` on a conditional test (Quantile LISA) should be 0 when rows are untested by design; whether `candidateOverflow` on derived weights narrows to capacity once every consumer reads `complete`; whether to split the splat frame and depth flag that merges a projection-precision cull with capacity loss; the names of the 14 renamed capability IDs.
- Work: migrate the remaining `snapshotConstructionFields` callers (DR-06); the four file renames (DR-16); `node.kernel` on the point-cloud chunk, cell aggregation and cell topology factories; the other splat barrel leaves that export validators through `export *`; the website function page does not yet show matched ports; extreme neighbourhood radii are refused, not handled; the 14 older website catalog errors; `verify-runs` for the website was not rerun.
- Evidence kept outside git: coordinator status files, every stream's specification, reports and reviews, the five cross-stream reviews and the gate logs are under the ignored `.typecheck/design-review-2026-11-30-evidence/` of the main checkout.
