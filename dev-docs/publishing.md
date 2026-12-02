# Contributing and publishing analysis

## Contributing a change

### Propose a change during the breadth freeze

Use the existing roadmap ID in your issue or pull request. For a new finding, describe the
smallest failing case, the named consumer affected (an operation, recipe, example, lens or Kepler
workflow), and the expected result. Name the reference that establishes it, such as a published
method, an independent implementation or a hand calculation. LR-D1 freezes new operator families
and large new capabilities until after the alpha. Focus on correctness, interface cleanup and
hardening existing operators for named consumers. Keep proposals for new families on the
[roadmap](./roadmap.md#open-backlog-by-domain).

Keep geospatial and analysis behavior here. Send generic graph, device and shader changes to
luma.gl. Use published luma.gl public entry points and adapt to the published interface before
considering a local analysis helper. Follow the rules for construction-time validation, output
layout and status in the [upstream-first plan](./upstream-first-plan.md) and
[contributor contract](./contributor-contract.md).

Third-party operator authoring is outside the first-release compatibility promise. Lead decision
D5 (2026-12-01) calls for explicit export lists in `/analysis-core` and the area barrels. Keep
implementation helpers internal and use the [authoring walkthrough](./authoring-walkthrough.md)
for in-repository contributor work. [Recorded decisions](./findings.md#decisions).

### Choose the smallest test tier

| Change or environment | Iteration check |
| --- | --- |
| Static checks only | `--tier static` on `yarn test-changed` |
| Focused change on a runner without Chromium | `yarn test-quick` for scoped checks and selected Node specs |
| Focused change with a GPU runner | `yarn test-changed` for scoped checks and selected Node and headless specs |
| Broader importer impact, slow specs or whole-tree structure checks | `yarn test-changed --tier affected` |
| Change that needs the whole Node project as well | `--tier broad` on `yarn test-changed` |

Review deferred specs, uncovered inputs and any owed checks printed by selection. Static selection
can miss runtime registry and GPU interactions. A tier run provides partial evidence. The full
gate is required before merging. See [test tiers](./testing-gates.md#test-tiers-and-change-based-selection-ti)
and [local verification limits](../AGENTS.md#local-verification-and-resource-limits).

If someone else must run the GPU checks, give them the exact headless spec paths, fixture or case,
expected readback and tolerance, and any required opt-in or device features. Ask the runner to
record the adapter, backend, result and skips. Mark these checks as pending in the pull request.

### Rename a public concept before the alpha

Use one name per concept. Remove the old name and migrate its callers in the same change, with
no compatibility alias. Trace the name through explicit exports and manifest subpaths, including
the packed ESM, CommonJS and declaration imports. Update catalog entries, API headings, generated
Parameters, examples and Kepler adapters or workflow metadata that use the old name. Check
committed computation and lens records for affected fields or references. Recapture changed
graphs or layouts on a GPU runner and review the record data with the caller. See
[recorded decisions](./findings.md#decisions), [packed-consumer checks](./release-package.md#verify-the-packed-bytes)
and the [lens capture walkthrough](./authoring-walkthrough.md#10-make-lens-coverage-demonstrate-the-same-result).

### Give the reviewer a reproducible result

- Link the roadmap item or issue, name the affected consumer and explain the contract it relies on.
- Show a minimal case that fails before the fix and passes afterward. Include the reference,
  expected and observed outputs or status, and the basis for any tolerance. Add an ordinary-input
  control when a fix changes a numerical boundary or backing-buffer layout.
- List exact checks run and their results. Include skipped, deferred and outstanding checks with
  the evidence a second runner needs. Point to any affected exports, docs, Kepler callers or records.

For a small bug-fix pull request, take the JavaScript caller that passes a `float32` view as
`output.counts` to `GPUPointCloudVoxelMerge`, which requires `uint32` counts. Exercise the public
`/pointcloud-analysis` import in a Node regression. Check the constructor error for the invalid
format and successful construction with `uint32` counts, for both packed and chunked views.
Use `yarn test-quick` and report the host assertion separately from any device checks. See the
[point-cloud regression](../modules/analysis/test/gpu-pointcloud/pointcloud-attribute-wgsl.node.spec.ts)
and the [full operator walkthrough](./authoring-walkthrough.md) for a change that also affects
kernels, operation forms, catalog entries and lenses.

## Publishing @luma-contributors/analysis

**OPEN — package identity (DEC-PACKAGE). Do not publish until the maintainer settles it.** The
maintainer has deferred the owner, canonical repository URL, public package name, version and
dist-tag. The current provisional manifest is `@luma-contributors/analysis` at `0.1.0-alpha.0`.
The maintainer confirms the scope owner and target registry and authorizes the exact version and
tag. The scope owner or its authorized publisher must have publish and tag permissions on that
registry. See the [maintainer decision](./roadmap.md#decisions-for-the-maintainer) and
[analysis manifest](../modules/analysis/package.json).

The first release is **experimental**. Second-GPU-vendor evidence is outstanding, so the stable
tier and portability claims wait. See [stability decisions](./findings.md#decisions).

### 1. Finalize the release inputs

1. After identity approval, use `npm view <name> versions` with the approved public name on the
   approved registry to check whether the chosen version already exists. Confirm scope access and
   publication history before treating a missing package or version as available. Keep this lookup
   off the provisional identity while the decision is open.
2. Set the approved name, version and release metadata in the
   [analysis manifest](../modules/analysis/package.json). Align the exact analysis dependency pins
   in the [lenses manifest](../modules/lenses/package.json) and
   [Kepler manifest](../modules/kepler/package.json). If their workspace versions also change,
   update both manifests and the Kepler pin to lenses accordingly. If the public name changes,
   update workspace references, package imports, documentation and any build or verification
   tooling that assumes the provisional name. Regenerate [the lockfile](../yarn.lock) with
   `yarn install` and review the resulting workspace resolutions.
3. Prepare [CHANGELOG.md](../CHANGELOG.md) for the chosen version with the release notes,
   experimental status and known limits. Align the package README and canonical repository links
   with the approved identity. Commit all release inputs before verification, then record the
   exact full commit ID from `git rev-parse HEAD` on a clean, quiescent checkout. Keep the same
   checkout, lockfile and resolved tool and dependency versions through staging and handoff.

### 2. Qualify the commit and retain the checked archive

1. Run `yarn verify` on the final commit. Require one uninterrupted run with a `full` receipt
   covering all ten steps. Confirm the revision, selected tests, skips and device/backend evidence
   in `.typecheck/verify/latest.json` and retain the run-specific receipt and its command logs.
   See [durable qualification evidence](./testing-gates.md#durable-qualification-evidence).
2. Run `yarn build:release` on the same inputs. The clean snapshot builds and verifies the three
   packages and tests the packed analysis consumer. Release package contents are built `dist`
   files (ESM, CommonJS, declarations and maps) with package metadata, README and licences.
   See the [package payload and packed checks](./release-package.md#verify-the-packed-bytes).
3. Read `.typecheck/release-build-latest.json` and the stage's `build.json` under
   `.typecheck/release-builds/`. Both identify `analysis.tgz` by path, `tarballSha256` and
   `tarballByteLength`. Require `archiveHandoff.kind` of `extracted-archive-digest` and
   `qualification.kind` of `full`. The stage's `qualification.json` retains the matching receipt,
   and the release record binds that receipt and its digest to the checked archive. A
   `build-package` stage needs matching full qualification before publication. See the
   [release script](../scripts/build-release.mjs) and [receipt binding](./release-package.md#associate-qualification-with-the-retained-archive).

If local output installation is needed, `yarn build:release --promote` stages and checks its own
archive before installing all three output trees. It requires unchanged original and staged
inputs and rechecks installed exports and output, archive and receipt digests before committing
the records. Use that stage's checked archive and receipt if publishing from the promoted stage.
Ordinary failure restores the previous outputs and compiler caches. After an interruption,
inspect `promotion.json` and `previous/` before moving files. See the
[promotion rules](../AGENTS.md#local-verification-and-resource-limits).

### 3. Publish the retained archive

From the original checkout, run the read-only prepublish check in the
[release package contract](./release-package.md#associate-qualification-with-the-retained-archive)
immediately before publishing. It checks the current inputs, the full receipt and the exact
archive bytes. Confirm the archive metadata, authorized publisher, effective registry and
approved tag. Use the printed absolute archive path in the documented command. Here `alpha` is
the example tag. Use it only if the maintainer approved it.

```sh
npm publish /absolute/stage/path/analysis.tgz --tag alpha
```

Publish exactly the checked archive. Never rebuild or repack for this handoff. If the checkout,
receipt or archive changes, stop and re-establish matching evidence before publishing.

### 4. Confirm the publication and keep the evidence

1. Inspect the approved registry's metadata for the exact published `name@version`. Hash the
   retained archive with the algorithm named by `dist.integrity` and compare the base64 digest.
   Compare `dist.shasum` with the hexadecimal SHA-1 of the same bytes. Keep the stage's SHA-256
   and byte length as the local archive identity. Inspect the dist-tags and confirm the approved
   tag points to the exact version and that `latest` has the expected value or remains absent.
2. In a clean project outside the checkout, install that exact version from the registry with
   `@luma.gl/core`, `@luma.gl/graph` and `@luma.gl/shaders` at `~10.0.0`, and `apache-arrow` at
   `>=17.0.0`. Record the resolved versions. Load the root and relevant public subpaths with native
   ESM `import` and CommonJS `require`, and typecheck `.mts` and `.cts` consumers with NodeNext.
   Use the installed package without workspace links or path aliases. See the
   [packed consumer coverage](./release-package.md#verify-the-packed-bytes) for the local counterpart.
3. Record the final commit, full receipt ID and logs, release stage and archive digest and length,
   registry, published `name@version`, registry integrity and shasum, dist-tag, and external
   consumer results together. Keep copies of the archive and stage records with that evidence.

### 5. Recover from a failed publication or wrong tag

- **Failed or interrupted publish.** Preserve the checked archive, receipt and logs. Check whether
  the exact version reached the approved registry before retrying. If it is absent and the
  failure is resolved, repeat the prepublish check and retry with the same checked bytes. If it is
  present and the bytes match, finish the post-publication checks.
- **Correct version, wrong tag.** Have the authorized publisher move the intended tag to the
  verified version and restore or remove the unintended tag as approved. Inspect the mapping again
  and record the correction with the original publication evidence.
- **Wrong or defective published bytes.** Preserve the checked archive and registry evidence.
  Prepare a corrected version with a new commit, full receipt and checked archive. Consider
  deprecating the defective version. Unpublishing is irreversible and subject to npm's current
  unpublish policy. Even after removal, the public registry forbids reusing the same name and version.

### What stays private

`@luma-contributors/lenses`, `@luma-contributors/kepler`, the examples and the website stay private.
Lenses contains extracts with unresolved dataset licensing. Packages bundling CC BY-NC or ODbL
datasets must not be published. See the [third-party data notice](../THIRD-PARTY-DATA.md#must-resolve-before-merge).
