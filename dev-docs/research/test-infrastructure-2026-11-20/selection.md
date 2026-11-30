# Change-specific test selection: research and design

Area: choosing node specs, headless specs, a typecheck scope and a lint scope for a diff, so that a
small change is checked in minutes. Measured 2026-11-20 on the main checkout (read-only) while a peer
verify was running, so timings are under load. The prototypes are in
`/private/tmp/claude-501/-Users-robertchristie-Documents-GitHub-luma-contributors/350109e9-c6b1-4a98-8de4-b0230d2caa57/scratchpad/testinfra/sel/`
(`graph.mjs` builds a file-level graph, `symgraph.mjs` a barrel-transparent graph with tier, ETA and
histogram modes, and `harvest.mjs` collects path literals from specs). Nothing in either checkout was
edited.

## 1. Recommendation

Build a **custom static selector** (`scripts/test-changed.mjs` plus a small library). It uses a
**symbol-aware, barrel-transparent import graph** parsed with the installed TypeScript parser,
**path-literal harvesting** for specs that read the file system, a **rule table** (one JSON file) for
the rest, and **escalation triggers** for config and infrastructure changes. Do not build on
`vitest related` / `--changed`. It is file-level, so barrels make every leaf reach about 900 node
specs. It is slower and uses more memory, it ignores fs-scanning specs, and it cannot produce a
typecheck or lint scope.

Selection is **never** the merge gate. `yarn verify` (full) stays the only certification. Every
selected run prints `PARTIAL (selected N of M)` and writes a receipt that `isFullQualificationReceipt`
must reject.

## 2. Measurements

| What | Result |
|---|---|
| Files in the graph (modules, test, examples/deck, website/src, scripts) | 10,746 |
| File-level graph, regex parse + resolve | 2.6 s wall, 114 MB RSS, 48.5k edges |
| File-level graph, es-module-lexer 2.3.2 (installed via vite) | 1.65 s, 204 MB; **191 files fail to lex** (TS syntax), so it needs a regex fallback |
| File-level graph, `ts.preProcessFile` | 2.2 s, 209 MB, no failures |
| Symbol-aware graph, `ts.createSourceFile` + re-export tracing | **5.0 s wall, 450 MB**, no failures (parse 3.8 s, trace 0.3 s) |
| Path-literal harvest over 4,210 test files | 0.17 s; 225 test files use fs, 184 have resolvable path literals (422 file edges, 130 directory edges) |
| `yarn vitest related --run --project node <lenses scales/index.ts>` | **18.5 s wall, 2.85 GB max RSS**, for 3 selected files (the tests themselves took 0.16 s). The same 3 files as the static graph. `vitest list` rejects `--related`. |
| git changed-file listing (diff HEAD + untracked) | 0.16 s (644 paths in main today) |
| Scoped tsc: 1 changed source file + its spec | **1.1 s, 338 MB** (749 files, mostly lib .d.ts) |
| Scoped tsc: 1 changed source file + 100 selected specs | **17 s, 2.3 GB**, 4,632 files, 816k lines |
| `biome check` on 2 files | 0.38 s |

How Vitest 5 `related` works (from `node_modules/vitest/dist/chunks/index.C-uw7tH9.js`,
`filterTestsBySource` / `getAffectedModules`): it Vite-SSR-transforms **every module reachable from
every spec in the project**, at `availableParallelism()` concurrency, then walks importers backwards.
`--changed` lists the git-changed files first. Any `forceRerunTriggers` match (by default
package.json and vitest/vite configs) selects everything. It is file-level, and it is per project,
so the headless project transforms its graph again in the browser runner. It drops type-only imports
(after transform), handles `import.meta.glob` (Vite expands it) and does not see fs reads.

### Selection sizes: barrels dominate

Spec count reached per source file, over all 3,110 `modules/*/src` files:

| Graph | p50 | p75 | p90 | p99 | max | files that select 0 specs |
|---|---|---|---|---|---|---|
| File-level (what `vitest related` would do) | 541 | 1574 | 1588 | | 3033 | 20 |
| Symbol-aware, full closure ("affected") | **107** | 521 | 641 | 1338 | 2958 | 35 |
| Symbol-aware, importer depth ≤ 1 | 2 | 17 | 44 | 196 | | 1179 |
| Symbol-aware, depth ≤ 2 ("focused") | **23** | 46 | 249 | 349 | | 577 |
| Symbol-aware, depth ≤ 3 | 77 | 161 | 394 | 724 | | 291 |
| Mirror directory only (src/A/B → test/A/B) | 0 | 15 | 41 | | | 1639 |

Example `concave-hull/packed-group-hull.ts`: 1,595 specs at file level, 530 with the symbol graph.
The remaining fan-out goes through the kepler catalog bindings (`modules/kepler/src/analysis/catalog-*.ts`,
413 kepler specs). The file-level number is the one `vitest related` would select (estimated from the
graph; I did not run 874 node specs to confirm it).

A real commit, `73e8f638` (two column-classification source files):

| Tier | Specs | Node | Headless | Headless in-file time (from the 2026-11-18 verify reports) |
|---|---|---|---|---|
| depth 1 | 14 | 9 | 5 | 7 s |
| depth 2 (focused) | 122 | 81 | 41 | 26 s |
| depth 3 | 374 | 276 | 98 | 64 s |
| full closure (affected) | 569 | 421 | 148 | 155 s |

Each headless chunk costs about 3 s of startup inside the report (p50; p90 4 s; 792 s summed over
212 chunks), plus browser launch and Vite optimise before the report starts. A selected run should
therefore use a few large invocations, not one per directory. Even the full-closure tier for a small
change is about 3 min of headless body time plus about 1 min of node time.

## 3. Non-import dependencies a selector must handle

- **WGSL / shaders**: there are 0 `.wgsl` files. All shader source is TS template strings, so the
  import graph covers it. `official-wgsl-copies.node.spec.ts` and `statistics-wgsl-audit.node.spec.ts`
  scan the source tree and are covered by directory rules (below).
- **`?raw` imports**: 41 files, mostly test fixtures (109 `.json?raw`, 12 `.ts?raw`, 10 `.md?raw`,
  6 `.example?raw`, 2 `.b64?raw`). The resolver strips `?query` and resolves the file, which works
  in the prototype.
- **`import.meta.glob`** (18 sites). The selector expands each literal pattern with `fs.globSync`
  (Node 22.23) relative to the file and adds an edge to every match, plus a directory-watch edge so
  that a new file added to the pattern also selects the importer:
  - `modules/lenses/test/computation-lenses/record-structure.spec.ts` → `docs/lens-records/*.json`
  - `modules/lenses/test/computation-lenses/embedded-dataset-loaders.spec.ts` → `modules/lenses/src/computation-lenses/data/*.json`
  - `modules/analysis/test/oracles/parity-wp6-dataframe-harness.ts` → `./fixtures/parity-wp6-dataframe-osm-batch-*.json`
  - `modules/analysis/test/gpu-spatial-analysis/ontology/analysis-experience/website-analysis-metadata.node.spec.ts` → `website/src/catalog/entries/*.ts`
  - `website/src/docs.ts` → `docs/**/*.md`; `website/src/gpu/runs/registry.ts` → `./entries/*/*.ts`, `*.parameters.ts`; `website/src/catalog/index.ts` → `./entries/*.ts`; `website/src/lens/index.ts` → `./generated/*.json`
  - `examples/deck/spatial-analysis-showcase/src/{scenes/registry.ts, data/catalog.ts, docs/live-lens-adapter.ts, docs/lens-twins.ts, docs/reference-index.ts, docs/guides.ts}` → scenes, datasets, `docs/lens-records/*.json`, `docs/lens-records/twins/*.json`, `docs/api/gpu-spatial-analysis/*.md`, guides
  - `modules/analysis/test/analysis-core/typecheck-family-stages.node.spec.ts` has a glob inside a generated string, not a real call. The parser must only match real calls; the regex prototype counts it.
- **fs-reading specs**: 225 test files import fs. Literal harvesting (strings that start with
  `modules/ docs/ dev-docs/ website/ scripts/ examples/ test/` or a top-level file name, plus
  relative strings inside `new URL(..., import.meta.url)` / `resolve(...)`) gives edges for 184 of
  them. A literal that names a directory becomes a "prefix watch". Specs that scan **whole trees**
  (found by harvesting; they must run for any change under the prefix):
  - `modules/analysis/src`: `analysis-core/{analysis-layering, analysis-runtime-boundaries, analysis-vocabulary, contributor-contract-checker, kernel-audit, no-bare-directory-imports, official-wgsl-copies, release-declarations, upstream-first-guard}.node.spec.ts`, `gpu-spatial-analysis/ontology/{catalog-status-source, analysis-experience/data-kind-vocabulary, analysis-experience/website-inventory}.node.spec.ts`, `gpu-spatial-analysis/recipes/recipe-registry-rollback.node.spec.ts`, `utils/philox-random.node.spec.ts`, `kepler/test/curated/curated-analyses.node.spec.ts`, `lenses/test/computation-lenses/gpu-spatial-analysis/s2-lens-contract.node.spec.ts`
  - `modules/analysis/src/gpu-spatial-analysis`: `spatial-weights/statistics-wgsl-audit`, `lenses/test/gpu-spatial-analysis/computation-pack/s3-{cells,geometry,lines}-pack`
  - `modules/lenses/src`: `lenses/test/computation-docs/{graph-source-paths, lens-native-registry, lens-package}.node.spec.ts`, `public-surface-census.mjs` (helper, also `modules/kepler`), `upstream-first-guard`
  - `modules/analysis/test`: `gate-review-oracles`, `gate-scripts`, `oracle-provenance`, `gpu-raster/parity-wp4-round{4..8}-fixtures.parity`, `utils/kernel-resource-configurations` (also `modules/lenses/test`)
  - `modules/analysis/docs`, `docs/api`: `doc-publication`, helper `analysis-core/doc-program.ts` (reaches its specs through the graph), `doc-parameters.node.spec.ts`
  - Non-code references counted by plain grep over test files: `docs/lens-records` 32, `docs/api` 25, `dev-docs/` 29, `website/src/catalog` 19, `scripts/` 46, `package.json` 58, `tsconfig` 17, `README.md` 14, `AGENTS.md` 4, `dev-docs/roadmap` 4, `THIRD-PARTY-DATA` 3, `vitest.config` 3.
- **Computed paths** (template literals, `join(ROOT, variable)`) are invisible to harvesting. Those
  specs need rule-table entries, and a self-check spec keeps the table honest (task A4).
- **Side-effect registration**: 270 lens scenario files register at top level (`defineLensScenario(`,
  `registerLensScenarios(`) and are pulled in with `import './x.lens'`. The symbol graph treats
  side-effect imports, namespace imports, default imports and dynamic `import()` as whole-module
  edges. A barrel that has its own statements (not only re-exports and types) is opaque: it stays an
  origin, so its side-effect imports are kept. For `local-moran.lens.ts` this gives 22 specs, against
  23 from the file-level graph.
- **Inventory parity**: selection must go through `listTestFiles(root, kind)` in
  `scripts/verification-policy.mjs`, so it applies the kepler-compute exclusion JSON, the opt-in
  (A5_AB, Vecchia, lens capture) exclusions and the benchmark exclusions exactly as verify does.

## 4. Rule table draft (`scripts/test-selection-rules.json`)

```json
{
  "$comment": "Read by scripts/test-changed.mjs. Globs are repository-relative. 'specs' are added in addition to graph selection; 'escalate' raises the tier. Checked by modules/analysis/test/analysis-core/test-selection-rules.node.spec.ts.",
  "escalate": [
    {"glob": ["package.json", "modules/*/package.json", "yarn.lock", ".yarnrc.yml", ".nvmrc"], "tier": "full", "reason": "dependency or toolchain change"},
    {"glob": ["vitest.config.ts", "scripts/verification-policy.mjs", "test/utils/**", "test/kepler-compute-example-specs.json"], "tier": "full", "reason": "test runner configuration"},
    {"glob": ["tsconfig*.json", "modules/*/tsconfig*.json", ".typecheck/untyped-modules.d.ts"], "tier": "typecheck-full", "reason": "compiler configuration: full typecheck plus affected tests"},
    {"glob": ["scripts/build*.mjs", "scripts/typescript-project-inputs.mjs", "scripts/verify-package-exports.mjs", "scripts/check-packed-consumer.mjs", "scripts/packed-consumer.*"], "tier": "broad", "reason": "build or package gate script", "steps": ["build", "verify-package-exports", "check-packed-consumer"]},
    {"glob": ["biome.json", "biome.jsonc"], "tier": "lint-full", "reason": "lint configuration"},
    {"glob": ["modules/analysis/src/testing/**"], "tier": "affected", "reason": "shared test harness: never depth-limited"}
  ],
  "rules": [
    {"glob": ["modules/analysis/src/**"], "specs": [
      "modules/analysis/test/analysis-core/analysis-layering.node.spec.ts",
      "modules/analysis/test/analysis-core/analysis-runtime-boundaries.node.spec.ts",
      "modules/analysis/test/analysis-core/analysis-vocabulary.node.spec.ts",
      "modules/analysis/test/analysis-core/kernel-audit.node.spec.ts",
      "modules/analysis/test/analysis-core/no-bare-directory-imports.node.spec.ts",
      "modules/analysis/test/analysis-core/official-wgsl-copies.node.spec.ts",
      "modules/analysis/test/analysis-core/release-declarations.node.spec.ts",
      "modules/analysis/test/analysis-core/upstream-first-guard.node.spec.ts",
      "modules/analysis/test/gpu-spatial-analysis/ontology/catalog-status-source.node.spec.ts"
    ], "checks": ["check-upstream-first", "check-contributor-contract"], "reason": "source-tree structure specs"},
    {"glob": ["modules/analysis/src/*/index.ts", "modules/*/src/index.ts"], "tier": "affected", "reason": "public barrel: full closure, not depth-limited"},
    {"glob": ["modules/lenses/src/**", "modules/kepler/src/**"], "checks": ["check-upstream-first"], "reason": "upstream-first covers all packages"},
    {"glob": ["modules/*/src/**/ontology/**", "modules/analysis/src/gpu-spatial-analysis/**/*-descriptor*.ts"], "specs": [
      "modules/analysis/test/gpu-spatial-analysis/ontology/analysis-experience/website-inventory.node.spec.ts",
      "modules/analysis/test/gpu-spatial-analysis/ontology/analysis-experience/data-kind-vocabulary.node.spec.ts"
    ], "reason": "ontology and website inventory"},
    {"glob": ["docs/lens-records/**"], "specsMatching": ["modules/lenses/test/computation-lenses/**", "modules/lenses/test/computation-docs/**"], "reason": "lens records are read through globs and fs"},
    {"glob": ["docs/**/*.md", "modules/*/docs/**", "dev-docs/**", "README.md", "AGENTS.md", "CHANGELOG.md"], "specs": [
      "modules/analysis/test/analysis-core/doc-parameters.node.spec.ts",
      "modules/analysis/test/analysis-core/doc-publication.node.spec.ts",
      "modules/analysis/test/analysis-core/doc-package-specifiers.node.spec.ts",
      "modules/analysis/test/analysis-core/root-files-roadmap-handoff.node.spec.ts"
    ], "headless": false, "reason": "documentation specs; docs changes never need GPU"},
    {"glob": ["website/src/catalog/**", "website/src/lens/generated/**"], "specsMatching": ["modules/*/test/**/website-*.node.spec.ts"], "reason": "website-generated metadata parity"},
    {"glob": ["scripts/**/*.mjs"], "specsMatching": ["modules/analysis/test/analysis-core/gate-scripts.node.spec.ts", "modules/analysis/test/analysis-core/*script*.node.spec.ts"], "reason": "scripts are exercised by gate specs"},
    {"glob": ["modules/analysis/test/oracles/**"], "specs": ["modules/analysis/test/analysis-core/oracle-provenance.node.spec.ts"], "reason": "oracle provenance"}
  ],
  "hubs": [
    {"module": "modules/kepler/src/analysis/catalog-bindings.ts", "focusedReplacement": ["modules/kepler/test/analysis/catalog-*.node.spec.ts"], "reason": "kepler catalog aggregator: about 413 specs reach it; the focused tier runs only the catalog specs"}
  ],
  "ignore": ["dev-docs/research/**", "**/*.png", "website/public/**/*.jpg"]
}
```

`escalate` and `rules` entries stay hand-written and short. Most
fs-reading specs are found automatically by harvesting, and the self-check spec flags any spec that
uses fs with a computed path but has no rule.

## 5. Tiers and escalation

| Tier | Contents | Typical cost |
|---|---|---|
| `static` | lint on changed files, scoped typecheck, rule `checks` | 1–30 s |
| `focused` (default) | changed specs + importer depth ≤ 2 (symbol graph) + rule specs + harvested watches. **If that gives fewer than 3 specs for a changed source file, it walks further, up to the full closure.** Hubs are replaced by their `focusedReplacement`. | median ~1–2 min |
| `affected` | full symbol closure, hubs included | ~3–6 min for a typical change |
| `broad` | whole node project + affected headless + listed `steps` | ~10 min |
| `full` | prints "run `yarn verify`" and exits non-zero, or runs it with `--run-full` | certification (~2 h) |

Escalation (the reason is always printed, never silent):
- any `escalate` glob matches;
- a changed file fails to parse, or a changed relative import fails to resolve;
- a file was deleted or renamed: importers of the old path are found from the HEAD file list (grep
  for unresolved specifiers that end in the old basename) and added, and the tier becomes `affected`;
- more than 40 changed files, or more than 400 selected headless specs, or a predicted headless body
  time over 15 min → suggest `broad` (`--max-headless` / `--budget` let the caller cap it, and the
  receipt lists what was dropped);
- a changed file under `modules/` that selects no spec at all: reported as `UNCOVERED`, not passed
  silently (35 source files today, mostly `modules/lenses/src/computation-views/charts`).

## 6. CLI shape

```
yarn test-changed [--base <ref>] [--files a.ts b.ts ...] [--staged]
                  [--tier static|focused|affected|broad] [--node-only] [--headless-only]
                  [--no-typecheck] [--no-lint] [--dry-run] [--explain [file]] [--json]
                  [--max-headless N] [--budget 10m]
```
- The default changed set is `git diff --name-only HEAD` plus untracked files (`git ls-files --others
  --exclude-standard`). `--base` uses `git diff --name-only <base>...` (merge base) plus the working
  tree. `--files` bypasses git, for agents working in staging clones.
- `--dry-run` prints the plan: changed files, tier and reason, typecheck roots, node and headless spec
  lists with ETA from the latest `.typecheck/verify/headless-*.json` reports. It runs nothing (≈5 s).
- `--explain <spec>` prints why each spec was selected (the import chain or rule), for example
  `gpu-color-scale.ts ← column-classification/index.ts(barrel, transparent) ← chunked-column-classification.spec.ts`.
- Execution order, stopping at the first failure: lint (biome on changed files) → scoped typecheck →
  node specs (one `vitest run --project node --maxWorkers=1 <files>`) → headless specs (take
  `mkdir /private/tmp/claude-501/testinfra-gpu.lock`, wait and retry, release in `finally`; run in
  chunks of about 60 files ordered by directory, fresh browser per chunk, JSON reports reconciled
  with `reconcileTestReport` so empty or skipped files cannot pass). It reuses verify's disk floor
  and RSS sampler from `verification-policy.mjs`.
- The receipt goes to `.typecheck/selection/<id>.json` with `{kind: "partial-selection", tier, base,
  head, changed, selected, dropped, reasons}`. Its summary line is `PARTIAL: selected 122 of 3,361
  specs; not a merge gate`.

## 7. Algorithm

1. **Changed set**: git or `--files`, normalised to repository-relative paths, with `ignore` globs
   removed and deletions and renames recorded.
2. **Escalation scan** over `escalate` globs, which sets the minimum tier.
3. **Graph** (cached in `.typecheck/selection/graph-v1.json`, keyed per file by size and mtime with
   a content hash on mismatch; a cold build is ≈5 s and a warm one should be under 1 s):
   - files under `modules test examples/deck website/src scripts`, skipping `node_modules`, `dist`;
   - parse each with `ts.createSourceFile` (no type checker) and record imports with their names (or
     whole-module), named and star re-exports, local exports, `ownCode`, `import()` literals,
     `import.meta.glob` patterns, `?raw` specifiers, and, for test files, harvested path literals;
   - resolve with `tsconfig.test.json` paths (the r19 version, which matches the Vitest aliases
     through `tsconfigProjects`), relative paths, the `.js`→`.ts` swap, index files and `.json`;
   - origin tracing: `origins(file, name)` follows named re-exports and `export *` to the defining
     module. A barrel with `ownCode` is also kept as an origin. Edges go from the importer to the
     origins, which makes barrels transparent.
4. **Seeds**: changed files. A changed spec is selected itself. A changed non-code file seeds its
   glob and literal watchers (exact file, or prefix).
5. **Walk**: BFS over reverse edges with the tier's depth limit and adaptive deepening. Hub
   replacement applies in `focused`.
6. **Rules**: union in rule `specs`/`specsMatching`, `checks` and `steps`.
7. **Filter** through `listTestFiles(root, 'node' | 'headless')`, then split by `.node.spec.`.
8. **Typecheck roots**:
   - `focused`: changed TS files + selected specs + depth-1 importers of changed source files. With
     the symbol graph these are the modules that name a changed export, through barrels, which is
     where signature breaks surface.
   - `affected`: the whole closure.
   - Each root is grouped by its typecheck family (from `.typecheck/test-family-stages.json`;
     website-backed and example-backed specs **must** use their own configs, because under the root
     config they fail with TS5097/TS2686, as the measurement showed). Source-only roots use a scoped
     config extending `tsconfig.check-src.json`.
9. **Lint**: `biome check --no-errors-on-unmatched --files-ignore-unknown=true <changed files>`
   (biome.json `files.includes` still applies).

## 8. Prior art and where I push back

- **Jest `--findRelatedTests`** / **Vitest `related`/`--changed`**: file-level import graphs, with
  config-change "rerun everything" triggers. They work well for small apps and are too coarse here
  because of barrels. Vitest's also costs 18 s / 2.8 GB before any test runs.
- **Nx `affected`, Turborepo `--affected`**: project-level graphs plus declared `implicitDependencies`
  / `globalDependencies` / named inputs. That is the same idea as the rule table and escalation list.
  Package granularity alone is useless here, since nearly everything is in `analysis`.
- **Bazel `rdeps`**: exact because dependencies are declared and builds are hermetic. The lesson
  that carries over: undeclared inputs (fs reads, globs) are the usual source of misses, so make
  them declared (rules) and checked (the self-check spec).
- **Test impact analysis** (Microsoft TIA, coverage-based maps; Meta and Google predictive selection):
  they map tests from coverage or learned failure history, and **always** back selection with full
  post-submit or merge runs. Coverage maps for the node project are a possible phase 3, but they go
  stale and GPU code paths do not show in V8 coverage.

Push back:
1. **Selection is never the gate.** It is an iteration tool. Merge still needs the full `yarn verify`.
   Receipts are labelled partial, and verify must refuse them.
2. **No silent caps.** Budgets may drop specs, but the drop list goes to the output and the receipt.
3. **Static selection misses things by design** (computed paths, runtime registries, GPU-state
   interactions between specs that verify's chunking isolates). The memory notes record about 48
   defects that passing gates did not catch, so selection also does not replace review.
4. **Do not use `vitest related` as the engine.** Use plain `vitest run <files>` with the selector's
   list. That also avoids a second graph build per project.
5. **Do not hand-maintain a big mapping.** Keep the rule table under about 30 entries. Harvesting and
   the graph do the rest, and the self-check spec fails when a glob matches nothing or a listed spec
   no longer exists.
6. With 644 changed paths in main today (including `vitest.config.ts`), `yarn test-changed` there
   would correctly escalate to `full`. Selection pays off in small staging clones and per-stream
   changes, so `--files` and `--base` matter more than working-tree mode.

## 9. Files to create or modify

Create:
- `scripts/test-selection/graph.mjs`: parse, resolve, origin tracing, glob and literal watches, cache.
- `scripts/test-selection/select.mjs`: tiers, rules, escalation, hubs, typecheck roots, explanations (pure functions).
- `scripts/test-selection-rules.json`: rule table.
- `scripts/test-changed.mjs`: CLI, git, lint/typecheck/vitest execution, GPU lock, receipts.
- `modules/analysis/test/analysis-core/test-selection.node.spec.ts`: graph and selection on a temporary fixture tree.
- `modules/analysis/test/analysis-core/test-selection-rules.node.spec.ts`: every glob matches ≥ 1 file, every listed spec exists, every fs-using spec with computed paths is listed or harvested.
- `modules/analysis/test/analysis-core/test-changed-cli.node.spec.ts`: `--dry-run --json` on `--files`.

Modify (against the r19 versions):
- `scripts/typecheck-tests.mjs`: `--roots <file|->` keeps only the listed roots in each family, skips empty families, and uses a separate scoped cache (`.typecheck/scoped/`); plus `--source-roots` for a scoped `tsconfig.check-src.json`.
- `scripts/verification-policy.mjs`: export the GPU-lock helper and a `PARTIAL_SELECTION` receipt kind. `isFullQualificationReceipt` must reject it (likely already true; add a test).
- `package.json`: `"test-changed": "node scripts/test-changed.mjs"`.
- `dev-docs/testing-gates.md`, `dev-docs/script-gates.md`, `AGENTS.md`: tier table, "partial, not a gate", CLI.
- `biome.json` already includes `scripts/**/*.mjs`. No change.

## 10. Implementation split (disjoint file ownership)

**Implementer A: graph and selection library** (no execution side effects)
- A1 `scripts/test-selection/graph.mjs`: port `symgraph.mjs`; add glob expansion, literal harvesting,
  `ownCode` opacity, and a deleted or unresolved specifier index. Keep the cache optional.
- A2 `scripts/test-selection/select.mjs`: `selectTests({changed, tier, rules, graph}) → {tier, reasons,
  node, headless, typecheckRoots, checks, steps, explanations, uncovered}`.
- A3 `scripts/test-selection-rules.json` (section 4 draft, verified against r19).
- A4 `test-selection.node.spec.ts` and `test-selection-rules.node.spec.ts`.
- Interface frozen up front: the `selectTests` signature above. `listTestFiles` is passed in, so A
  does not import the CLI.

**Implementer B: CLI and execution**
- B1 `scripts/test-changed.mjs`: changed-set discovery, `--dry-run`/`--explain`/`--json`, ETA from
  the verify reports, biome, calling typecheck-tests with `--roots`, node and headless vitest runs
  with chunking, GPU lock, disk and RSS checks, report reconciliation, receipt.
- B2 lock helper and receipt kind in `scripts/verification-policy.mjs`, plus `package.json`.
- B3 `test-changed-cli.node.spec.ts` (stubs `selectTests`).
- B4 docs: `dev-docs/testing-gates.md`, `dev-docs/script-gates.md`, `AGENTS.md`.

**Implementer C: scoped typecheck**
- C1 `scripts/typecheck-tests.mjs` `--roots` and `--source-roots` options (family mapping, empty
  family skip, scoped cache dir, the same heap-option handling).
- C2 extend the existing `typecheck-family-stages.node.spec.ts` (C owns only the new cases) for
  root filtering and website/example family assignment.
- Targets to measure: about 1 s for one file, ≤ 20 s and ≤ 3 GB for 100 roots.

Order: A and C in parallel; B starts against A's frozen interface with a stub, then integrates. One
heavy validation at the end: run `yarn test-changed --base HEAD~1 --tier affected` on a staging clone
at commit `73e8f638`, expecting about 421 node and 148 headless specs, under the GPU lock.
