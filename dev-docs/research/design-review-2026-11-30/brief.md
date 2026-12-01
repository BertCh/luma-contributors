You are one of thirteen independent reviewers in a DESIGN review of `@luma-contributors/analysis` (`modules/analysis`), the core library of the repository at .. The maintainer asked for "an api design, implementation, code quality review, info architecture and ontology and interface design review of the core luma contributors lib". A lead reviewer will verify and synthesise the thirteen reports. Your area is described under "Your area" below. `modules/lenses`, `modules/kepler`, `examples/` and `website/` are out of scope except as consumers of the library.

## State of the tree

Commit 36ad152f5 plus a large uncommitted working tree (the luma.gl 10.0.0 upgrade, the Gaussian splat family, a test-infrastructure pass). Review the files as they are on disk. `modules/analysis/src` holds 2,184 TypeScript files and 711,118 lines. Per directory (files, lines): analysis-core 123 / 30,259; computation-record 23 / 4,627; dataframe-analysis 162 / 46,815; geospatial-analysis 8 / 1,246; gpu-network 170 / 56,759; gpu-spatial-analysis 1,228 / 425,342 (of which `ontology` is 37,490 lines); gpu-terrain 123 / 41,115; pointcloud-analysis 31 / 7,843; raster-analysis 221 / 60,077; splat-analysis 87 / 35,421; testing 7 / 1,609.

## Hard rules

- Read only. You are in a read-only sandbox; do not try to write files. Your final message is the report.
- Do not run yarn, vitest, tsc, the build or any gate. Another session is running tests in this checkout, the disk has under 5 GB free and swap is nearly full. Allowed: rg, grep, find, wc, sed, awk, and short node scripts piped on stdin that parse source text (`require('node_modules/typescript')`, `ts.createSourceFile` only: no `createProgram`, no type checker), or that run one pure CPU function transpiled in memory. Keep each script under about 1 GB of memory and 60 seconds. In zsh quote globs: `--include='*.ts'`.
- No network. No `npm view` or other registry query.
- This is not a defect hunt. Two reviews (2026-11-17 and 2026-11-19) and their fix waves covered numerical correctness. If you notice a wrong result in passing, list it in the appendix with path:line and move on.

## Already reviewed and decided: read before proposing

Do not re-propose something that was decided; do check whether a decision was carried out and whether a convention is followed in today's tree, including in code written after it (the splat family, the luma.gl 10 adoption).

- `AGENTS.md`: repository rules (upstream-first: never re-implement or re-export luma.gl; never abbreviate; verbNoun function names; validate props once at construction).
- `dev-docs/contributor-contract.md` and `dev-docs/authoring-walkthrough.md`: the rules for one contributor.
- `dev-docs/research/library-review-2026-11-17/README.md`: naming standard table, exception list, the Keep list. Its area reports are beside it.
- `dev-docs/research/library-review-2026-11-19/README.md`, `decisions-2026-11-20.md` (21 breaking renames carried out under "one name per concept, no compatibility aliases before the alpha"), `coherence/conventions-proposed.md` (the convention register: c01 naming to c16 scale variants, d01 to d08, f01 to f08), `coherence/README.md`, and the coherence report nearest your area (`coherence/cNN-*.md`).
- `dev-docs/research/luma-10-upgrade-2026-11-29/optimal-use-review/README.md`: what could move to published luma.gl.
- `dev-docs/roadmap.md`: open rows.

Tag each finding `KNOWN(<roadmap row or earlier finding id>)` when an earlier document covers it, and say what has changed since, if anything; otherwise `NEW`. A finding that only repeats a known item without new evidence gets one line. The value of this review is in what those reviews did not look at: they were organised around wrong results and around consistency item by item. This one asks whether the design as a whole is the right design.

The package is `0.1.0-alpha.0` and has never been published, so breaking changes are still cheap. Say for each proposal whether it breaks callers and what in the repository would have to migrate.

## Lead's census (syntactic; rely on it or recount)

`dev-docs/research/design-review-2026-11-30/scripts/exports.json` maps each `package.json` export key to `[{name, kind, file}]`, following barrels without a type checker (`dev-docs/research/design-review-2026-11-30/scripts/census.cjs` is the script). Names by entry point and class of name:

```
entry	total	class *Operation	class CPU*	class GPU*	class other	const *WGSL*	const CAPITAL	const other	fn add*Recipe	fn compute*OnCPU	fn create*	fn decode/read/unpack	fn describe*	fn get*	fn get*ParameterValues	fn is*	fn other	fn prepare*	fn resolve*	fn validate*	type *Options	type *Output	type *Port	type *Props	type *Result	type *Status	type other	unresolved
.	97	0	0	4	0	0	3	0	0	0	5	0	2	5	0	0	11	0	1	2	1	0	0	5	0	0	58	0
./computation-record	97	0	0	4	0	0	3	0	0	0	5	0	2	5	0	0	11	0	1	2	1	0	0	5	0	0	58	0
./gpu-spatial-analysis	3056	81	81	273	0	3	776	1	40	90	9	68	1	149	88	3	24	3	2	8	87	239	4	418	117	17	471	3
./gpu-spatial-analysis/ontology	210	0	0	0	1	0	42	0	0	0	0	0	2	24	0	1	34	0	2	1	3	0	0	0	3	2	95	0
./gpu-network	443	17	17	41	0	0	70	0	5	17	1	10	0	21	12	0	6	3	0	0	16	37	0	70	23	3	74	0
./gpu-terrain	424	11	11	46	0	0	93	0	0	11	0	2	0	20	27	0	1	0	0	0	12	38	0	58	11	8	75	0
./dataframe-analysis	448	7	7	34	0	2	103	0	0	7	0	6	0	27	23	3	51	1	1	0	7	26	0	44	7	1	91	0
./raster-analysis	680	13	13	86	1	0	172	0	0	13	3	4	0	24	49	0	3	1	2	1	16	52	0	101	14	11	101	0
./pointcloud-analysis	147	0	0	12	0	0	61	0	0	0	1	6	0	9	11	0	5	0	0	1	0	12	0	12	0	0	17	0
./splat-analysis	425	0	0	33	0	0	164	0	0	0	0	0	0	21	34	1	2	0	0	9	4	33	7	38	0	23	56	0
./geospatial-analysis	15	0	0	2	0	0	3	0	0	0	0	2	0	2	1	0	0	0	0	0	0	0	0	2	0	0	3	0
./analysis-core	336	1	0	5	1	0	57	0	0	0	13	1	0	29	2	5	13	4	6	31	5	6	18	11	1	16	111	0
```

Things the lead noticed and has not checked; confirm or refute the ones in your area, with evidence:

1. The package root `.` exports exactly the 97 names of `./computation-record` (`src/index.ts` is one line), so `import ... from '@luma-contributors/analysis'` gives recorder tooling and no analysis.
2. `./gpu-spatial-analysis` is one flat namespace of 3,056 names fed by about 105 subdirectories. Across the package 1,544 exported `CAPITAL_CASE` constants and 247 exported `getGPU*ParameterValues` packers; `splat-analysis` exports 164 constants for 33 classes.
3. Family names differ between source, tests and docs: source `raster-analysis`, `pointcloud-analysis`, `splat-analysis`, `dataframe-analysis` beside `gpu-network`, `gpu-terrain`, `gpu-spatial-analysis`; tests `gpu-raster`, `gpu-pointcloud`, `gpu-splat`, `gpu-dataframe`, `dataframe`, `geospatial`, plus `gpu-core`, `gpu-data`, `gpu-graph`, `gpu-physics`, `gpu-project`, `gpu-simple-graph`, `gpu-vector`, `experimental`; docs `docs/api/gpu-raster`, `pointcloud-analysis.md`, `gpu-dataframe-analysis.md` beside `docs/api/dataframe-analysis/`.
4. The operator catalog for every entry point lives in `gpu-spatial-analysis/ontology` (37,490 lines). Files are named after the pass that added them (`coverage-expansion-catalog.ts`, `spatiotemporal-review-catalog.ts`, `kepler-analysis-catalog.ts`, `reused-analysis-catalog.ts`); `all-entry-points/operation-form-contracts.ts` is 8,205 lines and `operator-annotations.ts` 4,180; `analysis-experience/` (questions, interpretation, default rules, data roles: about 9,000 lines of advisory metadata for user interfaces) sits inside the core library.
5. Every status field is its own one-row `uint32` `GraphDataView` (`analysis-core/contracts/status.ts`), so a status with six fields is six caller-allocated views and six readbacks unless the caller packs them.
6. `analysis-core` is at once the public authoring contract, a kernel library, and the home of whole implementations (`polygon-triangulation`, `ring-assembly`, `operations/cpu-network-routing.ts`, fitting kernels).
7. `dev-docs/contributor-contract.md` says "Status date: 2026-11-09" and interleaves rules with paragraphs describing how the checker script resolves things; `AGENTS.md` carries about 200 lines of build and gate mechanics.
8. Source: 105 files over 1,000 lines and 9 over 2,000; 2,838 occurrences of `@internal`; 407 of the word "legacy"; 43 `as unknown as`; 244 non-null `!.`; no `as any`, no `@ts-ignore`, no TODO. First-line headers: 1,748 files `// luma.gl`, 364 start at the SPDX line, 51 `// luma.gl contributors`, 4 `// vis.gl analysis`.
9. Five stray directories at the repository root (`categorical-association`, `outlier-detection`, `segregation`, `spatial-entropy`, `spatial-weights`) hold empty directories named like source files (`gpu-segregation.ts/`).

## Report format

Markdown, 3,000 to 5,000 words, plain direct English, no padding. At most 20 findings; ten strong ones are better than twenty thin ones. Every count comes with the command or script that produced it. Mark UNVERIFIED anything inferred and not read.

```
# Area <ID>: <title>
## What was read
(in full / sampled / not opened, with counts)
## Census
## Assessment
(at most 250 words: what is well designed, what is not, and the one thing that matters most)
## Findings
### <ID>-NN <title>
- Dimension: API design | interface design | implementation | code quality | information architecture | ontology
- Weight: STRUCTURAL (shapes what is built on it; expensive after publication) | SIGNIFICANT (real friction or inconsistency at many sites) | LOCAL (a few sites)
- Who pays: caller | contributor author | maintainer | downstream package
- Evidence: path:line at two sites or more, or a count with its command; quote the few lines that matter
- Why it matters: one concrete scenario
- Proposal: the change, smallest useful version first; cost S (under a day) / M (days) / L (weeks); breaking or not; what it lets you delete
- Known: KNOWN(<id>) with what changed, or NEW
## Keep
(designs that work and should not be disturbed, with evidence)
## Top five, in order
## Questions for the maintainer
## Appendix: defects noticed in passing
```



---

## Your area: SUR, the public surface as a designed object

Finding prefix `SUR`. Scope: `modules/analysis/package.json`, the twelve entry barrels and every barrel they reach, the package `README.md`, and the declarations a consumer would see.

Questions to answer:
1. What is the public surface, and how much of it was meant to be public? Classify the roughly 6,000 exported names (use `exports.json`) into: things a caller constructs or calls; types a caller must name; things only an author of a new contributor needs; things only a sibling package (lenses, kepler) needs; and things exported because a barrel uses `export *`. Give counts and twenty examples of the last class. Which exported names have no importer anywhere in the repository outside their own directory (tests, lenses, kepler, examples, website, docs)? Sample at least 150 names for this.
2. The 1,544 exported `CAPITAL_CASE` constants and 247 packers: what are they (limits, layout word indexes, status codes, defaults, WGSL text)? Should a limit be a top-level export, a static member of its class (`GPUDBSCAN.limits`), or a field of a descriptor? What do the existing conventions (c16 in the register) say, and is today's code following them?
3. Entry points: is the split by family the right unit? Is one 3,056-name `gpu-spatial-analysis` namespace beside a 15-name `geospatial-analysis` a coherent set? What should the package root export? Is `analysis-core` (336 names) one audience or three? Is `testing` (excluded from the package) used by published code?
4. Names of the entry points and the `GPU` prefix: the package builds on luma.gl, whose own classes are `GPU*`. Do the 540 `GPU*` classes here collide with, or read as, luma.gl classes? Check actual published luma.gl names under `node_modules/@luma.gl/graph/dist` and `@luma.gl/core/dist` for collisions or near-collisions (for example `GPUSpatialJoin`, `GPUGridIndex`, `GPUHistogram`), and say what a reader of mixed code sees.
5. Stability and versioning as surface design: is there any marking of stable against experimental on the exported names themselves (TSDoc tags, entry points)? The 2026-11-20 decision 3 added `stability` to catalog records: check it and whether declarations carry anything.
6. The 2,838 `@internal` tags: where are they, and does any `@internal` symbol reach a barrel? (The contract checker claims to check this; verify by sampling 40.)
7. Packaging facts that are API: `sideEffects: false` against modules that register things at import; peer and dependency ranges; `types`/`main`/`module` against `exports`; whether `apache-arrow` is imported at load by entry points that do not need it.

Deliver a proposed target surface: which entry points exist, what each exports, and the rule that decides whether a new name is public.


---

## Your area: PRO, constructor props and output objects across families

Finding prefix `PRO`. Scope: the public classes of all entry points, seen as a caller sees them: props types, output types, method surface, defaults, errors.

Method: draw a stratified sample of at least 48 public `GPU*` producer classes: four from each of twelve groups (spatial statistics; regression; points and clustering; geometry; joins; cells; trajectories; network; terrain; raster; dataframe; point cloud plus splat), and in each group take the oldest and the newest by `git log --diff-filter=A --format=%ad -- <file> | tail -1` where it is cheap, otherwise any spread. For each class record in a table: constructor signature; props shape (flat or nested; how inputs, outputs, options and context are separated); required against optional; how each view's format is typed; output shape; status shape; public methods and getters beyond `getCommandNodes`; how per-frame parameters are changed after construction; what `destroy` or cleanup exists; defaults and where they are stated.

Questions to answer:
1. Is there one props grammar? Describe the dominant shape precisely, then list every departure in the sample and estimate its population with a pattern count.
2. Do the types do their job? Where does a props type accept what the constructor rejects, or reject what is valid (optional fields that are required in a mode, modes not expressed as discriminated unions, `GraphDataView` without a format parameter, numbers where a literal union exists)? Count `GraphDataView` uses with and without a format argument in exported props and output types.
3. Mutability and lifetime: `Readonly`, snapshotting (contract section 5), whether the class holds `this.props` by reference (the 2026-11-17 review counted 390), and what a caller can change between submissions. Is "per-frame" against "compile-time" visible in the types or only in prose?
4. The method surface: is a contributor just `new X(props).getCommandNodes(graph)`? Which classes add methods (`setParameters`, `getOutputLayout`, `estimatedCommandNodeCount`, `limits`, decoders, statics), and is there one pattern for each need? Should the class be a class at all, given that most have one method: compare with a function returning nodes, and say what the class buys.
5. Defaults and scientific choices: is a default always documented in the type, resolved in one place, and equal between the GPU class, its operation form and its CPU twin? Sample ten classes that have all three.
6. Errors: `AnalysisValidationError` adoption against bare `Error`; count throw sites by kind; is the structured form (c06) used by the newest families?
7. Adherence to the convention register (c01, c02, c05, c06, c11) in the sample: a table of convention against the number of sampled classes that follow it.

Deliver a one-page "props and outputs grammar" that every class could be checked against mechanically, and the list of rules a script could enforce.


---

## Your area: PRT, ports, status and the seams between contributors

Finding prefix `PRT`. Scope: `analysis-core/contracts/*` (ports, status, spatial context, temporal context, raster grid, network topology, model result, inference, partitioning, parameter schema), `analysis-core/kernels/gpu-contributor-types.ts`, and how producers and consumers in every family use them.

Questions to answer:
1. Inventory the port types: for each exported `*Port`, `*Status*`, `*Context`, `*Result` contract type, who produces it and who consumes it (counts by pattern). Which contracts have one user (not a contract, a local type) and which shapes recur without a shared type?
2. Status as designed: each field is a one-row `uint32` view. Trace what a caller must do to learn whether a result is complete for three real operators (a join, an iterative solver, a recipe): how many views allocated, how many readbacks, what code decodes them. Compare with the alternatives the code already contains (packed status words with `_STATUS_LAYOUT` constants; `decode*` functions). State which design the library should have, with the reason, and what migrating costs. Check the decision of 2026-11-20 on status layouts and c03, c08 in the register.
3. Optionality: almost every status field is optional. What does a consumer do with an absent field, and does the type system help? Find cases where a consumer type demands evidence (`complete` required) and where it cannot.
4. Semantic roles of `uint32` views (row index, application ID, mask, validity, code, key, count): the 2026-11-17 review said brands would not help and named ports would. Is that being done? Count `...Rows` against `...Ids` against `indices`, and `mask` against `validity`, in exported props and outputs. Would a phantom role parameter on a local alias (`GraphDataView<'uint32'>` narrowed by a documentation-only type) be worth it?
5. Composition: pick eight documented handoffs (weights to autocorrelation; join to gather; noding to routing; cost table to map matching; classified points to DEM; DEM to flow to watershed; key lookup to group statistics; splat scene to a splat statistic). For each, can the producer's output object be passed as the consumer's input property without the caller rebuilding an object? Show the code a caller writes.
6. Contexts: `spatialContext`, `temporalContext`, raster grid and band, vertical datum, local frame, spatial frame and CRS (spatial-context.ts is 774 lines). Is this one coherent model of "where and when", or several partial ones? How many producers take each? How does it relate to published luma.gl `gpu-project-crs` and what math.gl offers?
7. Layout knowledge: where does the knowledge "this output has N words per row in this order" live (constants, functions, docs)? Is there one source used by the constructor, the operation form, the decoder and the docs?

Deliver the port and status model you would freeze for the alpha, as type sketches, and the three migrations with the best return.


---

## Your area: FRM, the forms of an operation and the seam with luma.gl

Finding prefix `FRM`. Scope: `analysis-core/operations/*`, the `*-operation.ts` and `cpu-*-operation.ts` files (129 pairs), the recipes (`add*Recipe`, `RecipeBuilder`), prepared handles and continuations, `docs/api/operation-forms-and-cpu-twins.md`, and the published luma.gl declarations under `node_modules/@luma.gl/graph/dist`, `@luma.gl/core/dist`, `@luma.gl/shaders/dist` (read the `.d.ts` files; they are the contract with upstream).

Questions to answer:
1. An operation exists here in up to five forms: contributor class (`getCommandNodes(graph)`), `GPU*Operation` (a `GPUContributorOperation`, since the luma.gl 10 adoption built on published `GPUCommandOperation`), `CPU*Operation`, `compute*OnCPU`, and `add*Recipe`. Draw the model. For each form: what it is for, who calls it, how many exist, what it costs to maintain (lines per operator for each form; measure on ten operators). Is each form earning its keep? Which form should be primary, and could any be generated from another (the operation form from a port descriptor, for instance)?
2. Two graph vocabularies: luma.gl's `GPUCommandGraph` with nodes, and `GPUGraph` with operations. A contributor targets the first; the operation form adapts to the second. Read both upstream APIs as published at 10.0.0. Is the adapter the right seam, or should contributors be operations natively? What does `GPU_CONTRIBUTOR_OPERATION_LOWERING` do and what are its limits (the one-chunk restriction)?
3. Write, from the docs alone, the complete shortest program for two operators (one point statistic, one raster or network operator) from typed arrays to a read result on luma.gl 10.0.0, using only public imports. Count lines and distinct concepts the reader must know. Compare with the 2026-11-17 measurement (42 to 44 lines, 35 of scaffold) and say what luma.gl 10 changed (`GPURenderInputs`, `GPUBufferCapture`, vector and Arrow helpers). Is there now a front door? The 2026-11-20 decision 4 confirmed five journeys with a facade, to be built after the alpha: assess whether that order is right.
4. The upstream seam: the optimal-use review counted about 310 imports of luma.gl declarations tagged `@internal`. List the nine declarations, what each is used for here, and for each whether the library's design depends on it (a structural dependency on an unstable upstream API) or merely uses it for convenience. `check-upstream-first` now has a guard with a baseline: read `scripts/check-upstream-first.mjs` enough to say what it enforces.
5. Recipes: `RecipeBuilder`, `GPURecipeResult`, per-stage status. How many recipes, how uniform, and is a recipe a different kind of thing from a contributor that composes contributors? Where is the line, and is it a useful one for callers?
6. Lifecycle and ownership: who owns buffers, when can a graph be resubmitted, what "prepared" handles exist (`*Prepared`, `*Preparation`, continuations), and is there one lifecycle or several? Check c15 in the register.
7. What does this library add over published `@luma.gl/graph` as a matter of interface (not operators)? Name each added abstraction (kernel node builder, parameter buffer, chunk dispatch and gather, dispatch gates, validation, snapshot taps) and say for each whether it is domain logic, a missing upstream feature (should be proposed upstream), or a parallel abstraction that should be dropped.

Deliver a one-page model of the forms with a recommendation on which to keep, merge, generate or drop.


---

## Your area: SRC, information architecture of the source and test trees

Finding prefix `SRC`. Scope: the directory and file structure of `modules/analysis` (`src`, `test`, package files), barrels, file naming, where shared code lives, and the repository root as far as it bears on the library.

Questions to answer:
1. Describe the tree as it is: depth, breadth, the number of directories per level, files per directory (distribution; the largest twenty), and the organising principle at each level. `gpu-spatial-analysis` has about 105 sibling directories: what are the implicit groups (statistics, geometry, lines, polygons, joins, cells, trajectories, regression, weights, ...), and are they visible anywhere in the tree, the barrel, the catalog or the docs? Propose a grouping and say whether it should become directories, entry points, or only documentation.
2. Could a newcomer find things? Take fifteen tasks ("where is DBSCAN", "where is the code that validates a capacity", "where do I add a new raster operator", "where is kriging", "where is the H3 code", "where is the status contract", "where are CPU twins tested", ...) and report the path a search takes, including wrong turns caused by names.
3. Names against contents: directories whose name no longer matches what they hold after the 2026-11-20 renames (the decision kept old file and directory stems by rule: count the class-to-file mismatches against the contract's "file is named after the class"), files that hold several classes, `index.ts` barrels that are not plain forwards, duplicate or out-of-order barrel lines, and directories whose `index.ts` exports from a sibling family.
4. Family naming across the three trees (source, tests, docs): produce the mapping table and say which single naming should win. Explain the test directories that have no source counterpart (`gpu-core`, `gpu-data`, `gpu-graph`, `gpu-physics`, `gpu-project`, `gpu-simple-graph`, `gpu-vector`, `experimental`, `execution`, `operations`, `oracles`, `reference`, `arrow`, `geospatial-expansion`): what do they test, and should they exist here?
5. Shared code placement: what lives in `analysis-core` against family-local `*-utils`/`shared`/`common` files? Count family-local shared files and find helpers duplicated across families (same function name defined in three or more files; give the top twenty with counts). Is the rule "shared across families goes to analysis-core" followed, and is `analysis-core`'s own internal structure (`contracts`, `kernels`, `operations`, `graph-support`, plus two whole algorithms) the right one? `kernels` holds 70 files of very different kinds: classify them.
6. Dependency direction between families: build the import graph between the eleven top-level directories and between the subdirectories of `gpu-spatial-analysis` (syntactic imports). Report cycles, the families everything depends on, and imports that go "up" (core importing a family; a family importing the ontology).
7. Where WGSL lives: files named `*-wgsl.ts` against WGSL strings inline in class files. Count both and describe the convention, if there is one.
8. Repository hygiene that affects the library: stray directories, `modules/analysis/docs`, `tsconfig.tsbuildinfo` at the module root, what `modules/analysis/README.md` links to.

Deliver a target tree (two levels) with the moves ranked by value over cost, and the rules a checker could enforce.


---

## Your area: DOC, information architecture of the documentation and governing documents

Finding prefix `DOC`. Scope: `README.md`, `modules/analysis/README.md`, `modules/analysis/docs`, `docs/api/**` and `docs/table-of-contents.json`, `CHANGELOG.md`, `AGENTS.md`, `dev-docs/*.md` (not the research folders, except their index), and the TSDoc in source as documentation.

Questions to answer:
1. Map what exists: page count by folder, page kinds (family overview, operator reference, concept guide, compatibility table, cross-reference, generated block), words per page (distribution, the ten longest), and how the sidebar organises them. Is the organising principle the reader's task, the data type, the source directory, or history?
2. Reader journeys. Take five readers: (a) a GIS analyst who knows PySAL and wants a hot-spot map; (b) a deck.gl developer who wants a density surface from points; (c) someone evaluating whether to depend on the library (what it is, how big, how stable, what it needs); (d) an author adding a contributor; (e) an agent or tool that wants a machine-readable description of an operator. For each, the pages they would open in order, where they get stuck, and what is missing.
3. Reference coverage and form: how is one operator documented (template, or each page its own)? What share of public producer classes has a heading, a props table, an output table, a runnable example, stated limits and units? Sample 40 classes across families. Are props tables generated from source (the "Parameters" blocks) and are the generated parts trustworthy?
4. Three descriptions of the same operator exist: TSDoc on the class, the API page, the catalog record (and a fourth in the website catalog). Sample 20 operators and compare the three for agreement on name, purpose, limits and outputs. Which should be the source and which should be generated?
5. Concept documentation: is there one place that explains the model (graph, view, contributor, port, status, context, forms) before any operator? Is there a glossary? Read `docs/api/README.md` (503 lines) and `docs/api/analysis-catalog.md` (1,571 lines) as a newcomer and report.
6. The governing documents. `AGENTS.md`, `dev-docs/contributor-contract.md`, `dev-docs/roadmap.md` (624 lines), `dev-docs/README.md`, `script-gates.md`, `testing-gates.md`, `release-package.md`, `coverage-matrix.md`, `upstream-*.md`: for each, its job, its length, whether it mixes rule with history and mechanism, and whether two documents state the same fact. Is the contract still a contract a person can hold in mind (count rules; count sentences that are about tooling or one named class)? What would a 60-line contract look like, and where would the rest go?
7. The research folders (twenty dated directories) as an information store: findable, or an archive nobody can use? Does the roadmap carry the conclusions, so that the reports need not be read?
8. `CHANGELOG.md` for an unpublished package: what is it for, and does it serve that?

Deliver a target structure for `docs/` and `dev-docs/` (a tree with one line per document), and the generation relationships (what is written once and what is derived).


---

## Your area: CAT, the operator catalog as an ontology

Finding prefix `CAT`. Scope: `modules/analysis/src/gpu-spatial-analysis/ontology/**` (37,490 lines), `dev-docs/coverage-matrix.md`, `docs/api/analysis-catalog.md`, and the consumers of the catalog in `modules/kepler`, `modules/lenses`, `website` and `scripts` (read them as consumers only).

Questions to answer:
1. The schema. Write down every record type the folder defines (operator record, capability family, data concept, route, form relationship, output declaration, status audit, annotation, operation-form contract, question, requirement, default rule, interpretation, data role ...), with its fields, how many instances exist and which file holds them. Draw how they relate (keys, joins). How many distinct "catalogs" are there, and how is one operator's full description assembled (`resolve-operator-descriptor.ts`)?
2. The classification. The facets are data kind (21 values), stage (9), domain (17), coordinate model (8), output bound, tier, stability, capability status. For each facet: is it mutually exclusive and exhaustive, is it applied consistently (distribution of values; share of records with a default or `unknown`), and does it carve the operators where a user or a tool would? Note the visibly accreted values: domains "added for the operators of the entry points other than gpu-spatial-analysis"; data kinds `splat-scene`, `splat-frame`, `splat-ray-grid`, `ray-batch`, `voxel-grid`, `triangle-mesh` beside `points`, `lines`, `polygons`. Is "family" a facet, a tree, or a label? Sample 40 records and check each facet value against the source of the operator.
3. Is it an ontology? An ontology states kinds of things and the relations among them so that inferences follow (this output can feed that input; this operator is the CPU form of that one; this is a variant of that method). Which such relations are stated, which are computable from the records today, and which a consumer has to hard-code? Look at how kepler and the website decide "which operators can I offer for this dataset" and "what can follow this operator".
4. Identity and naming of records: `{package, exportName}`, IDs, titles, summaries. Are identities stable under the renames of 2026-11-20? Are there orphan records (no export) or exports without records? (The contract says every exported contributor has a record: count both directions with a script over `exports.json` and the catalog source.)
5. Truth maintenance: which fields are hand-written and can drift from the code (status fields, limits, forms, outputs), which are checked by a spec, and which could be derived from the class or from a descriptor placed beside the class? The earlier reviews proposed sibling descriptor files and deferred them; given that the catalog has since grown to 37,490 lines with 8,205 lines of operation-form contracts, re-evaluate: what is the cost of the present design per new operator (lines touched in how many files; measure it on the splat family, which added 33 operators last week)?
6. Placement and layering: the catalog for all entry points sits under one family; `analysis-experience` (user-interface advice: questions, interpretation, defaults, data roles) and `kepler-analysis-catalog.ts` sit in the core library. What belongs in the library, what in a separate entry point or package, what in the consumer? File names carry pass names (`coverage-expansion-catalog`, `spatiotemporal-review-catalog`): propose the names by content.
7. Competing vocabularies: the catalog, `dev-docs/coverage-matrix.md`, the docs sidebar families, the lens vocabulary (`modules/lenses`), and the website catalog each classify operators. Produce the table of classifications side by side for ten operators. One ontology or five?

Deliver the minimal schema you would keep (types sketched), where each fact would be authored, and a migration order.


---

## Your area: VOC, the domain vocabulary and concept model in the code

Finding prefix `VOC`. Scope: every exported name in `exports.json`, the props and output field names of the public classes, and the terms the docs use. The 2026-11-19 coherence report `c01-naming.md` and the rename decisions cover individual spellings; your question is the concept model: the nouns and verbs of the library taken together.

Questions to answer:
1. The class-name grammar. Parse the 540 `GPU*` class names into tokens and classify each name: method-named (`GPUDBSCAN`, `GPUGeographicallyWeightedRegression`), task-named (`GPUSpatialClustering`), data-and-verb (`GPULineSimplification`), result-named (`GPUGeographicDistribution`). Give the distribution, the head nouns and their frequencies, the modifiers (`Spatial`, `Local`, `Global`, `Network`, `Raster`, `Terrain`, `Chunked`, `Prepared`, `Resident`, `Exact`, ...) with counts and what each means (does `Spatial` mean anything in a spatial library? does `Chunked` mark a variant of a class or a separate class, and should a scale variant be a class at all: see c16). Do the same for the functions (`add*Recipe`, `compute*OnCPU`, `prepare*`, `create*`, `get*`, `resolve*`, `describe*`, `decode*`): one verb per meaning?
2. The nouns of data. Build the glossary the code implies: row, feature, element, item, point, position, coordinate, vertex, node, edge, link, segment, line, path, track, trajectory, ring, polygon, part, cell, tile, pixel, band, raster, surface, grid, zone, region, area, group, class, category, cluster, label, key, id, index, offset, count, capacity, weights, neighbors, pairs, candidates, mask, validity. For each: its meaning here, the number of exported names and prop fields using it, and the conflicts (two words for one thing; one word for two things). Rank the twenty conflicts that would most mislead a caller. Cite the fields.
3. Compare with the reference vocabularies a user arrives with: OGC Simple Features and GeoArrow (geometry), PySAL (statistics), GDAL and rasterio (raster), NetworkX and pgRouting (network), H3 and S2 (cells), movement ecology and scikit-mobility (trajectories), 3D Gaussian splatting papers (splats). Where does the library use the field's word, where its own, and where a third?
4. Units and quantities in names: fields that carry a unit suffix against those that do not (`radius`, `distance`, `bandwidth`, `tolerance`, `duration`, `angle`); the distribution of suffixes (`Meters`, `Degrees`, `Seconds`, `Ms`, ...). Is there a rule (c04) and is it followed in the newest families?
5. Option values: string literal unions across the surface. How many distinct literal strings, spelling conventions (hyphenated lowercase was decided), and the same concept spelled differently (`'two-sided'`, `'both'`; `'queen'`, `'rook'`; `'haversine'`, `'great-circle'`, `'geodesic'`, `'spherical'`).
6. The meta-vocabulary: contributor, operator, operation, kernel, node, recipe, form, twin, lens, family, capability, primitive. Are these used consistently between `AGENTS.md`, the contract, the catalog types, class names and docs? "Contributor" names the package, the repository and a class role: is it the right word for a caller to meet? Count uses of each in docs and in exported names.
7. Does the vocabulary of the newest family (`splat-analysis`) and of `computation-record` follow the rest?

Deliver a glossary of at most 60 terms with one meaning each (the term, its definition, the names to change), and a statement of the class-naming rule.


---

## Your area: COR, implementation and code quality of analysis-core, computation-record and testing

Finding prefix `COR`. Scope: `modules/analysis/src/analysis-core/**` (123 files, 30,259 lines), `computation-record/**`, `testing/**`, and how the families use them. Read the central files in full: `kernels/wgsl-kernel-nodes.ts` (1,246 lines), `kernels/gpu-contributor-utils.ts` (990), `operations/gpu-contributor-operation.ts` (415), `kernels/graph-chunk-dispatch.ts`, `graph-chunk-gather.ts`, `graph-chunk-groups.ts`, `contracts/parameter-schema.ts`, `contracts/capacity-planning.ts`, `contracts/spatial-context.ts`, `kernels/analysis-validation-error.ts`, `kernels/fixed-point-accumulator.ts`, `kernels/philox-random.ts`.

Questions to answer:
1. What is the architecture of the core? Describe the layers and the dependency direction among `contracts`, `kernels`, `operations`, `graph-support` and the two algorithm folders, from the imports. Are there cycles or inversions (contracts importing kernels: `status.ts` imports its base types from `kernels/gpu-contributor-types.ts` and says so in a comment)? Is `gpu-contributor-utils.ts` a module or a drawer?
2. `createWGSLKernelNode` is the one kernel builder (thousands of call sites). Review its interface as an internal API: parameters, what it validates, how bindings are declared, how WGSL text is assembled and namespaced, what it caches, how errors surface, how recording hooks in. Is it the right abstraction over published luma.gl compute nodes, and how much of it duplicates what luma.gl 10 now provides (see the optimal-use review)? What would a contributor author get wrong with it?
3. Parameters: `GPUParameterBuffer`, the declarative `parameter-schema.ts`, and the 247 hand-written `getGPU*ParameterValues` packers. Two mechanisms for one job: which is better, what does the hand-written population cost (sample ten packers: lines, repeated validation, float32 border handling), and what is the migration unit?
4. Validation: the `validate*` helpers and `AnalysisValidationError`. Coverage of the structured form, consistency of the `(id, value, name, ...)` signatures, and whether the helper set is minimal or has near-duplicates.
5. The kernel library (`kernels/*-wgsl.ts`, the solvers, random numbers, accumulators): how WGSL is shared (string constants concatenated, functions that return text, namespacing through `kernel-namespace.ts` and `wgsl-identifiers.ts`). Is there a module system, or conventions held by hand? What breaks when two snippets define the same helper? How does this relate to luma.gl's shader module system in `@luma.gl/shaders`?
6. Code quality in the files read in full: function length, parameter counts, cohesion, comments that explain why against comments that narrate history, naming, dead code, exported symbols with no user, duplicated logic between core files, error handling, type assertions (list every `as unknown as` and non-null assertion in core and say whether each is justified).
7. `computation-record`: its purpose, whether it belongs in this package and at the package root, its coupling to the kernel builder, and its quality.
8. `testing` (7 files, 1,609 lines, excluded from the package): who imports it; is test support in `src` the right place.
9. Whole implementations in core (`polygon-triangulation`, `ring-assembly`, `cpu-network-routing.ts`, the fitting kernels): why they are there, and where they should live.

Deliver a description of the core as it should be (modules, each with one responsibility and its public names) and the refactors ranked by value over risk, noting which are mechanical.


---

## Your area: QST, implementation and code quality of spatial statistics, regression, weights, point patterns, clustering and interpolation

Finding prefix `QST`. Scope: in `modules/analysis/src/gpu-spatial-analysis`: `spatial-regression`, `spatial-weights`, `spatial-autocorrelation`, `global-spatial-statistics`, `permutation-inference`, `multiple-testing`, `emerging-hot-spots`, `scan-statistics`, `space-time-statistics`, `space-time-tests`, `space-time-hawkes`, `point-process`, `point-density`, `spatial-clustering`, `spatial-regionalization`, `redcap-regions`, `spatial-interpolation`, `geographical-detector`, `rate-smoothing`, `segregation`, `spatial-entropy`, `categorical-association`, `outlier-detection`, `spatial-validation`, `scoring-rules`, `optimal-transport`, `spatial-interaction`, `location-allocation`, `catchment-accessibility`, `geographic-distribution`, `distribution-dynamics`, `change-points`, `similar-locations`, `neighborhood-summary`, `region-statistics`, `analysis-spacing`, `study-window`.

This is a reading of the code as code: structure, clarity, duplication, the division of labour between host TypeScript and WGSL, type safety, comments, and whether a second maintainer could change it safely. It is not a search for wrong results.

Method. First a scripted census of your scope: files and lines per directory; the size distribution of files and of functions (parse with `ts.createSourceFile`; report the twenty longest functions and methods and every function over 150 lines); WGSL lines against TypeScript lines (count lines inside template literals that contain `fn ` or `@compute`); number of kernels per class (`createWGSLKernelNode(` calls per file); type assertions, non-null assertions, `@internal` tags, the word "legacy", exported names with no importer outside their file. Then read at least fourteen files in full, chosen as: the four largest class files, four of median size, three added most recently (`git log --diff-filter=A --format='%ad %H' --date=short -- <file>`, or untracked files for the newest work), and three operation-form and CPU-twin pairs. Name the files you read.

Questions to answer:
1. The anatomy of a contributor here. Describe the typical file from top to bottom (imports, constants, types, packer, class, constructor validation, `getCommandNodes`, WGSL). How uniform is that across the scope? Show the two most different files and say why they differ.
2. Size and decomposition: what makes the 1,500 to 2,500-line files that long (WGSL text, unrolled stages, validation, several algorithms in one class)? For each of the four largest, propose a decomposition or say why it should stay whole. Are stages named and separable, or one long method?
3. WGSL as source code: how it is written (template literals with interpolation, shared snippets, generated text), whether a kernel can be read and tested alone, how constants and layouts are shared between host and shader (a packer writes word 7; the shader reads word 7: is that one definition or two?), naming inside shaders, magic numbers, and how many kernels are near-copies of a sibling's (find repeated function bodies across files by normalised text hash and report the top clusters with sizes).
4. Duplication across siblings and variants: variant classes (exact against approximate, chunked against packed, planar against geographic, weighted against unweighted, CPU twin against GPU) that share most of their logic by copy. Give the five worst clusters with line counts and what a shared core would look like. Conversely, name abstractions that are over-shared (a helper with flags for every caller).
5. Host-side logic: constructor validation length and repetition (lines of validation per class: distribution), whether validation uses the shared helpers, snapshotting of props (contract section 5), and CPU work done at construction that depends on data size.
6. CPU twins and operation forms: how much of a twin restates the GPU algorithm, how much of an operation form is boilerplate that a descriptor could generate (measure on your three pairs).
7. Comments and names: do comments explain why (a bound, a compiler workaround, a numerical choice) or narrate history ("previously", "legacy", review IDs, pass names)? Quote five of the best and five of the worst. Abbreviations against the repository rule. Names that no longer match behaviour after the 2026-11-20 renames.
8. Type safety at the edges: where the types stop helping (casts around luma.gl types, `Record<string, ...>` maps of views, stringly-typed formats) and whether that is a local habit or forced by upstream declarations.
9. Tests as a reader's aid: for five classes you read, open their specs (`modules/analysis/test/...`). Do the specs use the public entry point? Do they show how the class is meant to be called? Is the rig shared or rebuilt per file?
10. The newest code against the oldest in your scope: is quality converging on a house style or drifting?

Deliver: a "house style as practised" description for this scope (what a file looks like when it is done well, with one exemplar file to copy), the refactors ranked by value over risk with an estimate of lines removed, and the mechanical rules a linter or checker could enforce.


---

## Your area: QGE, implementation and code quality of geometry, lines, polygons, joins, search, cells, trajectories and recipes

Finding prefix `QGE`. Scope: in `modules/analysis/src/gpu-spatial-analysis`: every directory whose name starts with `geometry-`, `line-`, `polygon-`, `cell-`, `trajectory-` or `track-`, plus `spatial-join`, `pair-gather`, `neighbor-search`, `bounds-filter`, `segment-intersection`, `vertex-snap`, `offset-expansion`, `outline-geometry`, `rectangle-clip`, `minimum-bounds`, `minimum-clearance`, `concave-hull`, `delaunay-tessellation`, `label-point`, `shape-descriptors`, `group-geometry`, `linear-referencing`, `lon-lat-polygons`, `global-coordinates`, `grid-generators`, `healpix-cells`, `hilbert-keys`, `areal-interpolation`, `zonal-statistics`, `dot-density`, `dorling-cartogram`, `map-coloring`, `urban-morphology`, `landscape-ecology`, `recipes`, and `analysis-core/polygon-triangulation` and `analysis-core/ring-assembly`.

This is a reading of the code as code: structure, clarity, duplication, the division of labour between host TypeScript and WGSL, type safety, comments, and whether a second maintainer could change it safely. It is not a search for wrong results.

Method. First a scripted census of your scope: files and lines per directory; the size distribution of files and of functions (parse with `ts.createSourceFile`; report the twenty longest functions and methods and every function over 150 lines); WGSL lines against TypeScript lines (count lines inside template literals that contain `fn ` or `@compute`); number of kernels per class (`createWGSLKernelNode(` calls per file); type assertions, non-null assertions, `@internal` tags, the word "legacy", exported names with no importer outside their file. Then read at least fourteen files in full, chosen as: the four largest class files, four of median size, three added most recently (`git log --diff-filter=A --format='%ad %H' --date=short -- <file>`, or untracked files for the newest work), and three operation-form and CPU-twin pairs. Name the files you read.

Questions to answer:
1. The anatomy of a contributor here. Describe the typical file from top to bottom (imports, constants, types, packer, class, constructor validation, `getCommandNodes`, WGSL). How uniform is that across the scope? Show the two most different files and say why they differ.
2. Size and decomposition: what makes the 1,500 to 2,500-line files that long (WGSL text, unrolled stages, validation, several algorithms in one class)? For each of the four largest, propose a decomposition or say why it should stay whole. Are stages named and separable, or one long method?
3. WGSL as source code: how it is written (template literals with interpolation, shared snippets, generated text), whether a kernel can be read and tested alone, how constants and layouts are shared between host and shader (a packer writes word 7; the shader reads word 7: is that one definition or two?), naming inside shaders, magic numbers, and how many kernels are near-copies of a sibling's (find repeated function bodies across files by normalised text hash and report the top clusters with sizes).
4. Duplication across siblings and variants: variant classes (exact against approximate, chunked against packed, planar against geographic, weighted against unweighted, CPU twin against GPU) that share most of their logic by copy. Give the five worst clusters with line counts and what a shared core would look like. Conversely, name abstractions that are over-shared (a helper with flags for every caller).
5. Host-side logic: constructor validation length and repetition (lines of validation per class: distribution), whether validation uses the shared helpers, snapshotting of props (contract section 5), and CPU work done at construction that depends on data size.
6. CPU twins and operation forms: how much of a twin restates the GPU algorithm, how much of an operation form is boilerplate that a descriptor could generate (measure on your three pairs).
7. Comments and names: do comments explain why (a bound, a compiler workaround, a numerical choice) or narrate history ("previously", "legacy", review IDs, pass names)? Quote five of the best and five of the worst. Abbreviations against the repository rule. Names that no longer match behaviour after the 2026-11-20 renames.
8. Type safety at the edges: where the types stop helping (casts around luma.gl types, `Record<string, ...>` maps of views, stringly-typed formats) and whether that is a local habit or forced by upstream declarations.
9. Tests as a reader's aid: for five classes you read, open their specs (`modules/analysis/test/...`). Do the specs use the public entry point? Do they show how the class is meant to be called? Is the rig shared or rebuilt per file?
10. The newest code against the oldest in your scope: is quality converging on a house style or drifting?

Deliver: a "house style as practised" description for this scope (what a file looks like when it is done well, with one exemplar file to copy), the refactors ranked by value over risk with an estimate of lines removed, and the mechanical rules a linter or checker could enforce.


---

## Your area: QNR, implementation and code quality of network, terrain and raster

Finding prefix `QNR`. Scope: `modules/analysis/src/gpu-network` (170 files), `gpu-terrain` (123 files) and `raster-analysis` (221 files). Also say how the three families differ from one another in structure, since they were written at different times.

This is a reading of the code as code: structure, clarity, duplication, the division of labour between host TypeScript and WGSL, type safety, comments, and whether a second maintainer could change it safely. It is not a search for wrong results.

Method. First a scripted census of your scope: files and lines per directory; the size distribution of files and of functions (parse with `ts.createSourceFile`; report the twenty longest functions and methods and every function over 150 lines); WGSL lines against TypeScript lines (count lines inside template literals that contain `fn ` or `@compute`); number of kernels per class (`createWGSLKernelNode(` calls per file); type assertions, non-null assertions, `@internal` tags, the word "legacy", exported names with no importer outside their file. Then read at least fourteen files in full, chosen as: the four largest class files, four of median size, three added most recently (`git log --diff-filter=A --format='%ad %H' --date=short -- <file>`, or untracked files for the newest work), and three operation-form and CPU-twin pairs. Name the files you read.

Questions to answer:
1. The anatomy of a contributor here. Describe the typical file from top to bottom (imports, constants, types, packer, class, constructor validation, `getCommandNodes`, WGSL). How uniform is that across the scope? Show the two most different files and say why they differ.
2. Size and decomposition: what makes the 1,500 to 2,500-line files that long (WGSL text, unrolled stages, validation, several algorithms in one class)? For each of the four largest, propose a decomposition or say why it should stay whole. Are stages named and separable, or one long method?
3. WGSL as source code: how it is written (template literals with interpolation, shared snippets, generated text), whether a kernel can be read and tested alone, how constants and layouts are shared between host and shader (a packer writes word 7; the shader reads word 7: is that one definition or two?), naming inside shaders, magic numbers, and how many kernels are near-copies of a sibling's (find repeated function bodies across files by normalised text hash and report the top clusters with sizes).
4. Duplication across siblings and variants: variant classes (exact against approximate, chunked against packed, planar against geographic, weighted against unweighted, CPU twin against GPU) that share most of their logic by copy. Give the five worst clusters with line counts and what a shared core would look like. Conversely, name abstractions that are over-shared (a helper with flags for every caller).
5. Host-side logic: constructor validation length and repetition (lines of validation per class: distribution), whether validation uses the shared helpers, snapshotting of props (contract section 5), and CPU work done at construction that depends on data size.
6. CPU twins and operation forms: how much of a twin restates the GPU algorithm, how much of an operation form is boilerplate that a descriptor could generate (measure on your three pairs).
7. Comments and names: do comments explain why (a bound, a compiler workaround, a numerical choice) or narrate history ("previously", "legacy", review IDs, pass names)? Quote five of the best and five of the worst. Abbreviations against the repository rule. Names that no longer match behaviour after the 2026-11-20 renames.
8. Type safety at the edges: where the types stop helping (casts around luma.gl types, `Record<string, ...>` maps of views, stringly-typed formats) and whether that is a local habit or forced by upstream declarations.
9. Tests as a reader's aid: for five classes you read, open their specs (`modules/analysis/test/...`). Do the specs use the public entry point? Do they show how the class is meant to be called? Is the rig shared or rebuilt per file?
10. The newest code against the oldest in your scope: is quality converging on a house style or drifting?

Deliver: a "house style as practised" description for this scope (what a file looks like when it is done well, with one exemplar file to copy), the refactors ranked by value over risk with an estimate of lines removed, and the mechanical rules a linter or checker could enforce.


---

## Your area: QDS, implementation and code quality of dataframe, point cloud, Gaussian splats and geospatial

Finding prefix `QDS`. Scope: `modules/analysis/src/dataframe-analysis` (162 files), `pointcloud-analysis` (31), `splat-analysis` (87; added 2026-11-27 and 28, the newest family, so it shows what the house style produces today) and `geospatial-analysis` (8). Compare the splat family in particular against the contract (`dev-docs/contributor-contract.md`), against the convention register, and against the older families: 164 exported constants for 33 classes; whether it reuses `analysis-core` or brings its own helpers; what is splat-specific against general 3D point analysis that `pointcloud-analysis` already has.

This is a reading of the code as code: structure, clarity, duplication, the division of labour between host TypeScript and WGSL, type safety, comments, and whether a second maintainer could change it safely. It is not a search for wrong results.

Method. First a scripted census of your scope: files and lines per directory; the size distribution of files and of functions (parse with `ts.createSourceFile`; report the twenty longest functions and methods and every function over 150 lines); WGSL lines against TypeScript lines (count lines inside template literals that contain `fn ` or `@compute`); number of kernels per class (`createWGSLKernelNode(` calls per file); type assertions, non-null assertions, `@internal` tags, the word "legacy", exported names with no importer outside their file. Then read at least fourteen files in full, chosen as: the four largest class files, four of median size, three added most recently (`git log --diff-filter=A --format='%ad %H' --date=short -- <file>`, or untracked files for the newest work), and three operation-form and CPU-twin pairs. Name the files you read.

Questions to answer:
1. The anatomy of a contributor here. Describe the typical file from top to bottom (imports, constants, types, packer, class, constructor validation, `getCommandNodes`, WGSL). How uniform is that across the scope? Show the two most different files and say why they differ.
2. Size and decomposition: what makes the 1,500 to 2,500-line files that long (WGSL text, unrolled stages, validation, several algorithms in one class)? For each of the four largest, propose a decomposition or say why it should stay whole. Are stages named and separable, or one long method?
3. WGSL as source code: how it is written (template literals with interpolation, shared snippets, generated text), whether a kernel can be read and tested alone, how constants and layouts are shared between host and shader (a packer writes word 7; the shader reads word 7: is that one definition or two?), naming inside shaders, magic numbers, and how many kernels are near-copies of a sibling's (find repeated function bodies across files by normalised text hash and report the top clusters with sizes).
4. Duplication across siblings and variants: variant classes (exact against approximate, chunked against packed, planar against geographic, weighted against unweighted, CPU twin against GPU) that share most of their logic by copy. Give the five worst clusters with line counts and what a shared core would look like. Conversely, name abstractions that are over-shared (a helper with flags for every caller).
5. Host-side logic: constructor validation length and repetition (lines of validation per class: distribution), whether validation uses the shared helpers, snapshotting of props (contract section 5), and CPU work done at construction that depends on data size.
6. CPU twins and operation forms: how much of a twin restates the GPU algorithm, how much of an operation form is boilerplate that a descriptor could generate (measure on your three pairs).
7. Comments and names: do comments explain why (a bound, a compiler workaround, a numerical choice) or narrate history ("previously", "legacy", review IDs, pass names)? Quote five of the best and five of the worst. Abbreviations against the repository rule. Names that no longer match behaviour after the 2026-11-20 renames.
8. Type safety at the edges: where the types stop helping (casts around luma.gl types, `Record<string, ...>` maps of views, stringly-typed formats) and whether that is a local habit or forced by upstream declarations.
9. Tests as a reader's aid: for five classes you read, open their specs (`modules/analysis/test/...`). Do the specs use the public entry point? Do they show how the class is meant to be called? Is the rig shared or rebuilt per file?
10. The newest code against the oldest in your scope: is quality converging on a house style or drifting?

Deliver: a "house style as practised" description for this scope (what a file looks like when it is done well, with one exemplar file to copy), the refactors ranked by value over risk with an estimate of lines removed, and the mechanical rules a linter or checker could enforce.
