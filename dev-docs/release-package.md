# Analysis alpha package contract

`@luma-contributors/analysis` is prepared as version `0.1.0-alpha.0`. Local metadata does not
establish that a version has been published; no step here makes a registry request. Confirm
publication history before choosing a release version. Lenses remains private while its dataset
licensing is unresolved in [THIRD-PARTY-DATA.md](../THIRD-PARTY-DATA.md).

## Tested dependencies and accepted peers

The integration target is published luma.gl `10.0.4`. All four workspaces declare
`~10.0.4` for `@luma.gl/core`, `@luma.gl/shaders` and `@luma.gl/graph`. Analysis, lenses and React also require `>=21.2.0`
for `apache-arrow`. Analysis and lenses declare `^5.0.5` for their math.gl dependencies.
The workspace targets loaders.gl `5.0.7` and Apache Arrow `21.2.0`. Exact root dev
dependencies and resolutions align the installed luma.gl packages with the integration target.

Use exact `10.0.4` versions with Deck `10.0.0-alpha.4`. The peer range also admits `10.0.5`,
which removed graph entry points used by both analysis and Deck. See the
[compatibility check](./upstream-workarounds.md#deck-and-lumagl-version-compatibility).

"Tested with" identifies checks actually run against an exact version. Pins and accepted ranges
state the intended compatibility contract. The public entry changes and the earlier 10.0.0 audit are in
[the workaround register](./upstream-workarounds.md#1004-integration).

For a luma.gl bump, coordinate exact pins in the root manifest, the root `@deck.gl/core`
10.0.0-alpha.4 patch resolution (the react-spatial-analysis, spatial-analysis-explorer and
spatial-analysis-showcase examples all use the same deck.gl 10 form; `.yarnrc.yml` carries no package
extension), and the manifests for the website, the react-spatial-analysis, spatial-analysis-explorer
and spatial-analysis-showcase examples, and the splat analysis lab. Review the four package
peer ranges and regenerate the lockfile with the coordinated manifest changes.

`apache-arrow` is a **required peer**, with range `>=21.2.0`. Partitioned Parquet scans need
Arrow batch metadata and a shared Arrow instance across the loader and uploader. Native imports
of `analysis-core`, `gpu-spatial-analysis`, `gpu-network` and `dataframe-analysis` reach Arrow
eagerly, so install the peer even when requesting only a validation helper or network contributor.
Wave 2 raises the floor from `>=17.0.0`. The workspace resolves DuckDB-Wasm's Arrow `^17` dependency
to 21.2.0 for local integration. External installs resolve DuckDB's own declared range. Verify
Arrow data exchange with DuckDB in an isolated consumer before claiming that combination works.

Analysis declares `@loaders.gl/core`, `@loaders.gl/scene` and `@loaders.gl/tables` as runtime
dependencies at `~5.0.3`. Analysis exposes
the public LAS and COPC declaration types through optional `@loaders.gl/pointclouds` and
`@loaders.gl/tiles-3d` peers at `~5.0.3`. Install them when using those adapters' types.
GTFS text preparation and Arrow IPC, GeoParquet and OBJ export load the relevant parser or
writer when called. The synchronous Overture adapter receives decoded Arrow tables and uses
the shared GeoArrow conversion helpers.

Published consumers get ordinary upstream loaders.gl. The root Yarn resolution stages a local
5.0.7 tables patch for Parquet columns with comma path-key collisions and LIST wrappers with
named elements such as `xy`. Qualify the Parquet fixtures against the unpatched release before
claiming support for those inputs. Wave 2's GeoParquet exporter still requires Arrow IPC for
attributes that the published Parquet writer can alter, including list, map, decimal and affected
temporal values. [Parquet workaround register](./upstream-workarounds.md#loadersgl-parquet-in-the-development-workspace)

Analysis declares no direct `probe.gl` dependency: its runtime uses the public `@luma.gl/core`
logging API. A manifest change and its regenerated lockfile entry land in the same change, because
both CI jobs run `yarn install --immutable`.

### Origin-preserving integer raster calibration (TWN-08)

The published `@luma.gl/graph/gpu-raster` entry does not export
`createOriginPreservingIntegerRasterCalibration`, and its neighborhood shader converts raw
integers to float32 before calibration. For `sint32` samples `[16777216,16777217]`, scale `1` and
offset `-16777216`, the host reproduction yields `[0,0]` instead of `[0,1]`
([audit](./findings.md)).

Adoption requires a published release exporting the helper through a public entry and passing
[proposal 16's acceptance controls](./upstream-proposals.md#16-origin-preserving-integer-raster-calibration-twn-08):
upload the original `Int32Array` samples as a `sint32` band, apply the public helper on the native
GPU route with integer origin `16777216`, scale `1` and calibrated offset `0`, and read back
calibrated samples `[0,1]` and `parentPeak=[1,0xffffffff]` (`NONE`), with the nodata and
multiply/add cancellation controls passing. Uploading a rebased `Float32Array` bypasses the
defect and cannot qualify the fix. Record the exact release, export, adapter/backend and checks run
before updating pins, resolutions and the accepted peer range. A proposal or an unpublished
implementation does not satisfy this gate. Until then, subtract the integer origin exactly on the
host before upload, adjust the offset, and rebase the raw nodata sentinel or preserve original
validity as described in proposal 16.

### Upgrade to 10.0.0 (2026-11-29)

[The upgrade evidence](./findings.md) holds the API audit and adoption decisions. Checks ran step
by step on one Apple Metal adapter, not as one `yarn verify` receipt: lint, `check-upstream-first`,
`check-contributor-contract`, source and test typechecks, build, export verification and
packed-consumer checks pass. The Node and headless projects pass after fixes to the failures the
upgrade exposed. `docs/lens-records` captured before the upgrade are re-recorded only where a graph
changed.

### Full gate on the committed tree (2026-11-30)

Run on master `e6ffb886b`, one Apple Metal adapter. Every step passes, not as one uninterrupted
receipt.

| Check | Result |
| --- | --- |
| `lint`, `check-upstream-first`, `check-contributor-contract` | Pass; the contract check reports no new findings. |
| `typecheck`, `typecheck-tests`, `build`, `verify-package-exports`, `check-packed-consumer` | Pass in `yarn verify --from typecheck`; `typecheck-tests` checked all 249 stages with `--no-skip`. |
| Node project | All seven area chunks pass: 2,981 spec files, 40,551 passed, 398 skipped, none failed. |
| Headless project | All 2,083 default spec files pass (20,680 passing tests). Verify ran packed chunks 1 to 79; chunk 80 failed on empty suites in three retired host specs, a cross-file flake, so the remaining 187 files ran outside verify, 24 files per fresh browser, and pass. |

Not covered: most lens records captured before the
upgrade.

## Verify the packed bytes

After a clean build, run:

```sh
node scripts/check-packed-consumer.mjs --keep-artifact
```

The checker runs `npm pack --offline --ignore-scripts`, extracts the tarball into a new consumer
under `os.tmpdir()` outside the checkout, and links only the package's declared dependencies and
peers to their installed workspace copies. It never installs, publishes or calls a registry.
Before packing it resolves the real temporary root and rejects one inside the workspace, including
symlink aliases, so native module resolution cannot walk up into the checkout. Before linking a
dependency or peer, it checks the installed version against every declared semver requirement.
Linked upstream packages use their installed transitive dependencies; this checks the analysis
tarball's native resolution and declared first-party dependencies, rather than simulating a new
dependency solver or testing every accepted peer version.

From that consumer it imports every explicit export in ESM and CommonJS, compares the exported
names, checks that each declaration target is a file inside the tarball, verifies README links,
and runs the synthetic CPU variogram fit from
[the first computation walkthrough](../docs/api/operation-forms-and-cpu-twins.md).
It also runs Overture ingress with a CommonJS Arrow table and exercises the lazy Arrow IPC and
GeoParquet writers through both package formats.
The exponential row must have status 0 and parameters within 1e-4 of `[0.2, 1.5, 2.2, 0]`;
nonfinite values fail. A native `.mts` consumer is also compiled with NodeNext and no workspace
path aliases. It reads the line-density schema's numeric `wordLength` and uses `@ts-expect-error`
on an invented property; an unresolved reference that erases the schema to `any` therefore fails
with TS2578. The schema uses an explicit imported type with a resolvable `.js` declaration reference.
The checker also resolves every relative module specifier, `reference path` directive and
`reference types` directive in every packed declaration under NodeNext, in the resolution mode
TypeScript uses for that reference. Each counts as an edge; failures name the declaration line and
reference. Every relative edge must resolve to a type-bearing TypeScript file inside the packed
package, with containment checked on its real path. Path references use the compiler's supported
extensions, including extensionless `.ts`/`.tsx`/`.d.ts` lookup. A JavaScript file alone cannot
substitute for its missing declaration sidecar. Type-directive resolution and the native consumer
program both use the isolated consumer as their current directory, so a local `./node` directive
cannot select the checkout's `@types/node`. An explicit directive `resolution-mode` is respected.
Legal in-package filenames beginning with two dots remain valid. An extensionless
`import("../../analysis-core")` type degrades a public type to `any` without a diagnostic under
`skipLibCheck`. A CommonJS `.cts` consumer is compiled beside the `.mts` one.
This is a native CPU/type consumer check, not GPU execution or an exhaustive check of every
declaration body. Empty exports, unsupported export patterns, missing files, unsatisfied peers and
unequal ESM/CommonJS names fail explicitly. For each expanded JavaScript entry, export verification
resolves and validates the physical ESM target and every applicable CommonJS target before either
loader executes initialization. A CommonJS target mismatch therefore cannot initialize that entry's
ESM module during preflight.

The isolated native worker also exercises objects across the ESM/CommonJS boundary in both
directions: a real two-chunk vector retains ordered IDs `two-chunk-0`, `two-chunk-1`
and passes owning-graph validation; the opposite-format public `GPUZonalStatistics` receives
those two float32 chunks, two feature rows, one feature and a sums destination, selects
`sumOrder: 'atomic'`, and declares accumulation nodes that read each value chunk and update the
supplied sums buffer on the owning graph. Preparation nodes alone do not qualify. An empty
vector remains a separate zero-chunk control. A recorder retrieves the opposite-format kernel's
actual node ID, WGSL and dispatch. In each direction, the worker creates a contributor operation
from one module condition and compiles and runs it with `GPUGraph` from the other. It checks that
the factory runs once and resolves the selected float32 input and uint32 output with their
nonzero byte offsets. The encoded copy checks both backing buffers. The worker reads the entire
destination and verifies that the selected word contains the input bytes and the surrounding
words are intact. These checks use a null device.
Native `.mts` and `.cts` consumers check the public family props/output types and reject unsupported
deep source and testing imports. Archive fixtures cover these checks, including
reverse-only zonal and selected-port defects. Retain the passing output with the final dependency
set before claiming cross-format package qualification.

README links are extracted from parsed Markdown tokens, including nested reference links and HTML
assets. Fenced and indented code examples do not contribute destinations. The checker uses the root
development tools TypeScript, MarkdownIt and semver; these tools are not linked into the consumer
unless the packed package itself declares them.

The package README describes the required Arrow peer and accepted luma.gl range. Both README
licence summaries link the shipped notice inventory. The release-package node spec checks those
installer instructions and the current dependency statements in AGENTS, the roadmap and the
recording guide. The changelog
check distinguishes the unreleased analysis alpha from published upstream dependencies and keeps
runtime/typecheck exclusion membership separate.

Package payloads come from `dist` and include ESM, CommonJS, declarations and JavaScript source
maps. ESM maps embed their original source text. CommonJS maps compose the transformation with
the compiler map so they point to the same original source. The packed consumer checks that both
root entry-point maps are present and embed the original source text. Package metadata, READMEs
and applicable licence files accompany the compiled output. Both archive gates reject paths under
`src/` and the internal `dist/.build-record.json`. Within `dist/testing/`, the
archive gates allow the compiled `inverse-problem` public subpath.

The packed checker verifies the shipped licence texts and checks the shipped notice inventory
against the package's build sources. TypeScript files must carry an SPDX header. The inventory
must list each non-MIT source path, its exact SPDX expression and its copyright holders. The
analysis package licence is `MIT AND Apache-2.0 AND BSD-3-Clause`. See the
[shipped inventory](../modules/analysis/THIRD-PARTY-NOTICES.md).

`--keep-artifact` prints the checked tarball and consumer paths; promote those checked bytes after
all release gates pass. `build.json` and `release-build-latest.json` identify the checked `analysis.tgz`
by SHA-256 and byte length, and promotion refuses an archive whose bytes differ. Replacing or
changing the input archive after extraction makes the checker exit 1, with or without
`--keep-artifact`. It supplies the captured archive bytes on tar's standard input, checks the
retained pathname immediately after extraction before the first package check, and checks it
again after native runtime/type consumers complete. An early replacement must fail before package
checks; a replacement during native loading must fail at the final archive check. Regression
fixtures distinguish those failure phases. Without
`--keep-artifact`, temporary files are removed on success or failure. The optional
`--package-directory` and `--dependency-directory` switches support isolated regression fixtures.
The checker does not build: run it after a clean build so a stale `dist` cannot be mistaken for
the current source. It does not replace the lead's source/test typechecks, GPU tests or package
export checks across lenses and acoustics.

## Release metadata still owned by the maintainer

Confirm the canonical public repository URL before publication. Analysis metadata currently names
`https://github.com/visgl/luma-contributors`; keep it unless the maintainer changes it. Package README
links must be absolute canonical URLs or resolve to files actually shipped in the tarball.

Root README, AGENTS, changelog and roadmap statements about the integration target and publication
status must agree with this contract. Do not copy an exclusion count into release prose: inspect `test/spec-exclusions.json`
and distinguish runtime exclusions (`excludedFromRuns`) from test-typecheck exclusions
(`excludedFromTypecheck`). Counts can be obtained without running the tests:

```sh
node --input-type=module -e "import {readFileSync} from 'node:fs'; const manifest = JSON.parse(readFileSync('test/spec-exclusions.json', 'utf8')); for (const key of ['excludedFromRuns', 'excludedFromTypecheck']) console.log(key, Object.keys(manifest[key]).length);"
```

## Typecheck measurement

`node scripts/measure-typecheck.mjs --project <tsconfig>` runs one project cold and then warm,
sequentially, with fresh private compiler caches under `.typecheck/measurements/run-*`. It never
deletes an existing cache or developer output, fingerprints inputs before and after (a changed
input refuses publication), enforces the 8 GiB disk floor and the 12 GiB sampled compiler-tree RSS
ceiling, and prints project, compiler file count, cold/warm wall seconds and peak sampled RSS.
`--mode declarations` measures a reference graph, `--mode build` the TypeScript phase and
`--mode packages` the package build engine in a private source snapshot. `--timing-only` records
RSS as unavailable. None of the modes performs export, packed-consumer, release or GPU
qualification.

The one retained sample (one private source snapshot, `ps` denied by the sandbox, so no RSS):

| Project / mode | Cold compiler files | Cold s | Warm s | Peak RSS |
| --- | ---: | ---: | ---: | --- |
| Snapshot source baseline / check | 4343 | 12.516 | 13.995 | unavailable: `ps` denied |
| Snapshot package-reference prototype / declarations | 8953 (sum) | 19.495 | 0.124 | unavailable: `ps` denied |
| Snapshot package pipeline / packages | 8953 (sum) | 33.558 | 5.329 | unavailable: `ps` denied |

The adoption threshold for package references is at least 20% lower sampled peak RSS with no more
than 10% cold or warm regression, on an idle machine at the same heap. The sample's cold reference
time is 55.8% above the source baseline and RSS is unavailable, so the decision stays open and the
current source configs stay. To repeat it with at least 8 GiB free disk and process inspection,
run one command at a time:

```sh
node scripts/measure-typecheck.mjs --project tsconfig.check-src.json
node scripts/measure-typecheck.mjs --project tsconfig.build.json --mode packages --compiler node_modules/ts-patch/bin/tspc.js
```

## Associate qualification with the retained archive

Run the complete `yarn verify` after the final input edit, then `yarn build:release` (or
`--promote`) on matching inputs. Verification publishes a durable receipt as described in [testing
gates](./testing-gates.md#durable-qualification-evidence). Staging records the same
`qualificationIdentity`: revision, working-tree content digest, lockfile digest, actual resolved
luma.gl/Arrow/tool versions and Node/Yarn/npm versions, including the dev-tools configuration
package and adapter-resolved Playwright driver. These describe the versions used, independently of
accepted peer ranges. Package-local peer versions are retained as well as root resolutions. Staging
independently resolves peers from its snapshot packages and records
`stagedResolvedWorkspaceDependencies`; a split root/package-local installation cannot attach full
qualification when the snapshot uses different versions.

A matching full receipt can attach only when the packed checker also supplies the SHA-256 and byte
length of the archive it extracted. The handoff protocol is a `checked tarball identity: <JSON>`
line with `sha256` and `byteLength` alongside the existing `checked tarball: <path>` line. Staging
verifies those supplied bytes before retaining the archive, independently of its own later digest.
`archiveHandoff.kind` is `extracted-archive-digest` for that protocol; an older path-only checker
leaves the stage as `build-package`, even with a full matching test receipt. The checker must
hash the buffer supplied to extraction, revalidate the retained file immediately after extraction,
and check it again immediately before success. The current checker emits this evidence; the
retained copy's later digest alone does not establish which bytes were extracted.

A matching full receipt is copied into the stage as `qualification.json`; the release record binds
its digest and byte length to `qualification.tarballSha256`/`tarballByteLength`. The ordinary
`tarballSha256`/`tarballByteLength` still identify the packed-consumer-checked archive. Input and
receipt/archive identities are rechecked inside the existing publication/rollback window. An
unmatched, partial, failed, running or unavailable receipt leaves `qualification.kind` equal to
`build-package`. Such a stage remains useful build/export/packed-consumer evidence, and is not a
full Node/GPU qualification. A previous full receipt cannot qualify an edited source/test/lockfile
or different resolved dependency version. Promotion does not itself publish to a registry.

After installing all three output trees, promotion reruns the export/build-record verifier against
the live checkout, including native entry-point loading. This runs before either release record is
published, with rollback still available. A failure restores previous outputs and developer caches
and preserves the prior latest record. Input, archive and output digests are checked after loading.

The live export check compares the physical ESM and CommonJS targets selected by native
resolution with the expected installed package targets before loading them. Both paths are
canonicalized with `realpath`, so a workspace link pointing to a second checkout fails with a
target-mismatch error even if that checkout exports the same names. These checks run inside
the promotion rollback window described above.

Immediately before an explicitly tagged publication, the maintainer should inspect the retained
receipt (including skips and device/backend evidence), confirm the intended version and registry,
and check the exact retained bytes. From the original checkout, this read-only check refuses
mismatched inputs, receipt bytes or archive bytes:

```sh
node --input-type=module <<'NODE'
import {readFileSync} from 'node:fs';
import {captureQualificationIdentity, isFullQualificationReceipt} from './scripts/verification-policy.mjs';
import {verifyReleaseTarball} from './scripts/build-release.mjs';
const record = JSON.parse(readFileSync('.typecheck/release-build-latest.json', 'utf8'));
if (record.archiveHandoff?.kind !== 'extracted-archive-digest' || record.qualification?.kind !== 'full') throw new Error('stage has only build/package evidence');
verifyReleaseTarball(record.qualification.receipt);
const receipt = JSON.parse(readFileSync(record.qualification.receipt.path, 'utf8'));
const identity = captureQualificationIdentity(process.cwd());
if (!isFullQualificationReceipt(receipt, identity) ||
    record.qualificationIdentity.identitySha256 !== identity.identitySha256 ||
    record.qualification.identitySha256 !== identity.identitySha256 ||
    record.qualification.receiptId !== receipt.id ||
    record.archiveHandoff.sha256 !== record.tarballSha256 ||
    record.archiveHandoff.byteLength !== record.tarballByteLength ||
    record.qualification.tarballSha256 !== record.tarballSha256 ||
    record.qualification.tarballByteLength !== record.tarballByteLength) {
  throw new Error('stage and full qualification do not match');
}
verifyReleaseTarball({path: record.tarball, sha256: record.tarballSha256, byteLength: record.tarballByteLength});
console.log('Checked retained archive:', record.tarball);
NODE
```

The maintainer then explicitly publishes that printed archive, for example `npm publish
/absolute/stage/path/analysis.tgz --tag alpha`, after choosing the intended tag. Do not repack the
workspace for this handoff: publish the checked archive and repeat the check if its bytes, receipt
or checkout change before publication. No publication is performed by verification or release
staging. Keep the stage, full receipt and referenced command logs together.

## Build-record freshness and configured outputs

Incremental build/export records hash the resolved dependency declaration closure, not just package
versions and timestamps. Linked declarations remain freshness inputs even if an edit preserves their
version, byte length and timestamp. Dependency resolution also follows JS/JSDoc and transitive
declaration references. Compiler, patcher and transformer contents are fingerprinted: changing
TypeScript, the selected compiler executable, ts-patch, esbuild or build/transformer scripts
invalidates stale records and CommonJS reuse even without a declared version change.

Freshness inputs and emit roots have different roles. Dependency declarations can invalidate the
build without becoming independent compiler roots or acquiring planned first-party output files. The
parsed TypeScript project determines the emit roots; the shared output planner asks TypeScript for
the configured outputs, including native `.mts`/`.cts`, preserved JSX, JSON and enabled source and
declaration maps. Build repair and export verification use that same output inventory, so missing
configured maps cannot be certified by checking only `.js` and `.d.ts` siblings.

Version-1 records keep their shape and gain dependency/tool fingerprint entries. Records created
before these additions are stale and require a rebuild; retaining their old source timestamps does
not establish freshness. These build/package checks and their compiler-content hashes do not
substitute for a matching full qualification receipt or claim that the GPU gate passed.
