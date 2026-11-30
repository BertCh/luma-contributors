# Test infrastructure, 2026-11-20 (TI)

Why: a full `yarn verify` takes about 1.5 to 2 hours on one Mac (Node suite 23 to 26 min with a
10.8 GiB peak against a 12 GiB ceiling, headless 59.5 min of which about 22 min is per-chunk
overhead, typecheck-tests 5 to 13 min), and small changes were being checked with whole-corpus runs.
Three read-only research reports, measured on main and the R19 staging tree:

- [selection.md](./selection.md): choosing specs, typecheck roots and lint scope for a diff.
- [efficiency.md](./efficiency.md): where verify's time and memory go, ranked cheap wins.
- [tiers.md](./tiers.md): a hierarchy of tiers, the slow manifest, guard specs.

## Decisions

1. **Selection never certifies a merge.** Tier runs print and record `qualification: partial`.
   `yarn verify` stays the only full gate, and its rules are unchanged; verify refuses tier receipts.
2. **Engine: a static symbol-level import graph** built with the installed TypeScript parser
   (`ts.createSourceFile`, no checker), with barrels made transparent by tracing each imported name
   to its defining module. Not `vitest related`: it took 18.5 s and 2.8 GB per call and selects
   hundreds of specs through barrels. Cold graph build 5 s and 450 MB, cached by size and mtime.
3. **Undeclared inputs are declared**: a rule table (`scripts/test-selection-rules.json`, under about
   30 entries) maps path globs to always-run specs and checks, and lists escalation triggers
   (`package.json`, `yarn.lock`, `vitest.config.ts`, `tsconfig*`, `scripts/verify*.mjs`,
   `scripts/verification-policy.mjs`, `test/utils/**`). Path literals in specs are harvested
   automatically. A self-check spec fails when a glob matches nothing or a listed spec is gone.
4. **One front door**, `scripts/test-changed.mjs`, with tiers `static` (lint changed files, scoped
   typecheck, rule checks), `focused` (default: changed specs, importers to depth 2 with adaptive
   deepening, rule specs; fast headless only), `affected` (whole closure, slow files included,
   structure specs), `broad` (whole node project plus affected headless). Aliases: `yarn test-quick`
   (focused, Node only: safe in sandboxes without Chromium), `yarn test-changed`, `yarn test-slow`,
   `yarn test-family <dir>`. Nothing is dropped silently: budgets, deferred slow files and uncovered
   source files are listed in the output and the receipt.
5. **Slow manifest, not file renames**: `test/test-tiers.json` lists files over 8 s in-file (42
   headless files, 37% of headless time in 3% of files) with measured seconds and a reason. Quick
   tiers defer them; the full gate and `yarn test-slow` run them. Leaving needs two runs under 5 s.
6. **Verify gets cheaper without weaker rules**: packed headless chunks (at most 24 files and about
   120 s, slow files alone, exact membership still reconciled per chunk); Node in area chunks so memory
   resets; stat-memoised input hashing between commands with byte-exact hashing at start and finish;
   typecheck-tests can skip families whose recorded inputs are unchanged, but only in standalone and
   tier runs: verify always passes `--no-skip`, because review reproduced false-green skips (module
   resolution that moved elsewhere, TypeScript's own version hash ignoring a trailing
   source-map-like line) and a warm full typecheck is only about 5 of verify's 90 minutes; one machine-wide
   headless GPU lock shared by verify and tier runs. Rejected: persistent browser, `--shard` on one
   machine, browser `isolate: false`, one two-worker Node invocation.
7. **Spec hygiene**: timing comparisons inside correctness specs move to `-bench.spec.ts` siblings;
   one-dominant-case files are split or shrunk only where the assertion's contract is kept.

## Frozen interfaces (all workstreams code against these)

`scripts/test-selection/graph.mjs`
```js
export async function loadDependencyGraph({root, cacheFile, files}) // -> DependencyGraph
// DependencyGraph: {files: Map<path, FileRecord>, importersOf(path, {symbols}) -> Set<path>,
//   watchersOf(path) -> Set<specPath>, unresolved: Array<{file, specifier}>}
```
`scripts/test-selection/select.mjs` (pure; no git, no process spawning)
```js
export function selectTests({changed, tier, rules, graph, testFiles, slowFiles, budget})
// changed: Array<{path, status: 'M'|'A'|'D'|'R', previousPath?}>
// tier: 'static'|'focused'|'affected'|'broad'
// testFiles: {node: string[], headless: string[]}   (from listTestFiles)
// slowFiles: Set<string>
// -> {tier, escalation: null|{tier: 'broad'|'full', reasons: string[]}, reasons: string[],
//     node: string[], headless: string[], deferredSlow: string[], dropped: string[],
//     typecheckRoots: string[], lintFiles: string[], checks: string[], steps: string[],
//     uncovered: string[], explanations: Record<string, string[]>}
```
`scripts/test-selection/tiers.mjs`
```js
export function readTestTiers(root) // -> {schemaVersion: 1, slowThresholdSeconds, slow: Entry[]}
export function getSlowFiles(root, project) // -> Set<string>  project: 'node'|'headless'
```
`test/test-tiers.json`
```json
{"schemaVersion": 1, "slowThresholdSeconds": 8, "leaveThresholdSeconds": 5,
 "slow": [{"file": "modules/...spec.ts", "project": "headless", "seconds": 70.2, "reason": "..."}]}
```
`scripts/test-selection/headless-lock.mjs`
```js
export const HEADLESS_LOCK_ENV = 'LUMA_CONTRIBUTORS_HEADLESS_LOCK';
export function getHeadlessLockPath() // env override, else join(os.tmpdir(), 'luma-contributors-headless-gpu.lock')
export async function acquireHeadlessLock({lockPath, waitMilliseconds, onWait}) // -> release(): void
// mkdir-based; owner.json with pid, command, start time; a lock whose pid is gone ("no such
// process", not EPERM) is stale and is taken over with a printed message.
```
`scripts/verification-policy.mjs` (owned by workstream W3)
```js
export const PARTIAL_TIER_RECEIPT_KIND = 'partial-tier';
// isFullQualificationReceipt (or its equivalent) must reject any receipt with this kind or a `tier` field.
```
`scripts/typecheck-tests.mjs` (owned by workstream W4)
```
--roots <file|->        keep only these spec roots in each family; skip empty families; separate scoped cache
--source-roots <file|-> scoped source typecheck extending tsconfig.check-src.json
```
Tier receipts go to `.typecheck/tiers/<timestamp>.json`: `{kind: 'partial-tier', tier, base, changed,
selected: {node, headless}, deferredSlow, dropped, uncovered, escalation, results, qualification: 'partial'}`.

## Workstreams

| ID | Owns | Depends on |
| --- | --- | --- |
| W1 selection library | `scripts/test-selection/graph.mjs`, `select.mjs`, `scripts/test-selection-rules.json`, `test-selection*.node.spec.ts` | none |
| W2 front door and tiers | `scripts/test-changed.mjs`, `scripts/test-selection/tiers.mjs`, `scripts/test-selection/headless-lock.mjs`, `test/test-tiers.json`, `test-tiers.node.spec.ts`, `test-changed-cli.node.spec.ts`, `package.json` scripts | W1 interface (stub until ready), W4 flags |
| W3 verify efficiency | `scripts/verify.mjs`, `scripts/verification-policy.mjs`, `verify-command.node.spec.ts`, `release-qualification.node.spec.ts` | `headless-lock.mjs`, `tiers.mjs` (W2 writes these first) |
| W4 typecheck-tests | `scripts/typecheck-tests.mjs`, `typecheck-family-stages.node.spec.ts`, `measure-typecheck.node.spec.ts` | none |
| W5 spec hygiene | the listed slow spec files, new `-bench.spec.ts` siblings, `vitest.config.ts` (`optimizeDeps` only) | none |
| W6 docs | `AGENTS.md`, `dev-docs/testing-gates.md`, `dev-docs/script-gates.md`, roadmap TI rows | all |

## Known limits (accepted)

- **TypeScript incremental hash (TI-09).** TypeScript 6.0.3's incremental file-version hash drops a last
  line that looks like a source-map comment. Reproduction: `a.ts` containing
  `/*\n//# sourceMappingURL=x */ export const n: number = 1;`, then change `1` to `"bad"`: incremental
  `tsc` exits 0, while a fresh build-info file reports TS2322. This is why verify never skips typecheck
  families. It still affects any incremental `tsc` run.
- **Typecheck skip blind spots** (also in `skipBasis.blindSpots` of the summary):
  - a `node_modules` fallback while a `paths` target exists;
  - nearer package `types`/`exports` outside the program directories;
  - a symlink retargeted beyond the first link;
  - a new file differing only in case;
  - `rootDirs`;
  - an import suppressed by `@ts-expect-error` that becomes resolvable.
- **Selection** is static: dynamic imports with computed specifiers, path strings built at run time and
  inputs read through helpers are covered only by the rule table. Uncovered source files are printed,
  never dropped silently.
- **Scoped contributor-contract check** (`--paths` at the static and focused tiers) cannot see findings
  that span files. The affected and broad tiers and verify run it unscoped (about 380 s, TI-07).
- **Headless lock.**
  - There is no automatic takeover of a stale lock: clear it manually with `--clear-stale-lock`.
  - A SIGKILL between `mkdir` and writing `owner.json` leaves a lock with no owner file.
  - Process cleanup tracks every process that the once-per-second sampler sees in the command's tree or group,
    and their descendants. A worker that leaves both before its first sample is not tracked, however long it
    then lives. When cleanup cannot prove that every tracked process has exited, the lock is retained.
    Before `--clear-stale-lock`, check that no test browser (Chromium) is still running.
- **Node area chunks** run with `isolate: false` per area. Cross-area order dependence would no longer
  be exercised, so one whole-project Node comparison is recommended after landing.
- **First verify after landing is cold** for each typecheck stage (about 13 minutes), because no
  existing cache has a record from the new runner.
