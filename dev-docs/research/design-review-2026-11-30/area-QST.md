# Area QST: Spatial statistics, regression, weights, point patterns, clustering and interpolation

## What was read

I reviewed the working tree on disk. Source paths below are relative to `modules/analysis/src/gpu-spatial-analysis/`. Test paths beginning with `T/` are relative to `modules/analysis/test/gpu-spatial-analysis/`. I ran source-text and syntax-tree analyses only. No build, test, typecheck, GPU command or network request was run.

The census covered **592 TypeScript files and 195,020 lines** in all 37 requested directories. The close-reading sample was:

| Selection | Files |
|---|---|
| Four largest files containing a class | `scan-statistics/gpu-spatial-scan-statistic.ts`, `spatial-regression/gpu-geographically-weighted-regression.ts`, `global-spatial-statistics/gpu-global-spatial-statistics.ts`, `geographic-distribution/gpu-geographic-distribution.ts` |
| Four files around the median | `spatial-regression/gpu-spatial-panel-lag-maximum-likelihood-operation.ts`, `spatial-regression/gpu-multiscale-geographically-weighted-regression-operation.ts`, `spatial-regionalization/ward-mutual-selection.ts`, `spatial-regression/regression-binding-plans.ts` |
| Three files tied for the most recent tracked addition | `categorical-association/categorical-association-contract.ts`, `change-points/change-point-construction.ts`, `change-points/change-point-shape.ts` |
| Three complete GPU-operation and CPU-twin pairs | `change-points/{gpu,cpu}-pettitt-test-operation.ts`, `multiple-testing/{gpu,cpu}-multiple-testing-adjustment-operation.ts`, `scoring-rules/{gpu,cpu}-ensemble-scores-operation.ts` |
| Additional complete implementations | `change-points/gpu-pettitt-test.ts`, `spatial-regression/chunked-weights-kernels.ts` |

I read the 15 shorter files in full. For the four largest I retrieved the complete files, traced their constructors, graph assembly, routes and publication stages, and closely inspected selected shader bodies. This was a whole-file structural review, not a line-by-line numerical reading of every shader. The other 573 scoped files received the scripted census, with targeted follow-up on the sites cited below.

I opened five class specs, both Mantel publication modules, HDBSCAN’s production imports and comparison harness, the operation view getter, the construction snapshot helper and the parameter schema. I consulted the contributor contract and walkthrough, the November 17 naming and Keep decisions, the November 19 statistics, coherence, forms and types reports, the November 20 decisions, the roadmap and the luma.gl 10 optimal-use review. I did not audit the ontology, general package entry design or downstream implementation except where a consumer supplied evidence about this code.

For chronology I used `git log --diff-filter=A --format='%ad %H' --date=short -- <file>`. All four largest files have an addition date of November 7 at `58dd86d85`. The three recent files above were added November 21 at `ad6721bf9`. These are path-addition dates. They do not date every line in the current files.

## Census

The directory table reports `files / physical lines / direct kernel-factory calls`. I recursively listed `.ts` files in the specified directories, counted physical lines excluding the empty segment after a terminal newline, and counted TypeScript `CallExpression` nodes whose callee text was exactly `createWGSLKernelNode`. This includes calls with explicit type arguments. A factory site inside a loop counts once.

| Directory | Files / lines / calls | Directory | Files / lines / calls |
|---|---:|---|---:|
| spatial-regression | 151 / 56,061 / 214 | spatial-weights | 57 / 15,070 / 75 |
| spatial-autocorrelation | 21 / 7,776 / 40 | global-spatial-statistics | 7 / 3,450 / 22 |
| permutation-inference | 14 / 5,456 / 37 | multiple-testing | 9 / 1,786 / 11 |
| emerging-hot-spots | 4 / 2,418 / 12 | scan-statistics | 12 / 5,043 / 46 |
| space-time-statistics | 3 / 694 / 4 | space-time-tests | 15 / 5,498 / 34 |
| space-time-hawkes | 10 / 2,146 / 11 | point-process | 23 / 4,339 / 24 |
| point-density | 28 / 9,153 / 26 | spatial-clustering | 18 / 9,077 / 71 |
| spatial-regionalization | 28 / 12,536 / 154 | redcap-regions | 2 / 624 / 7 |
| spatial-interpolation | 46 / 15,145 / 31 | geographical-detector | 4 / 769 / 5 |
| rate-smoothing | 3 / 859 / 7 | segregation | 4 / 1,167 / 11 |
| spatial-entropy | 4 / 576 / 4 | categorical-association | 4 / 891 / 6 |
| outlier-detection | 3 / 587 / 8 | spatial-validation | 20 / 5,403 / 25 |
| scoring-rules | 8 / 1,899 / 4 | optimal-transport | 7 / 1,509 / 6 |
| spatial-interaction | 11 / 2,642 / 9 | location-allocation | 11 / 3,955 / 30 |
| catchment-accessibility | 4 / 1,290 / 0 | geographic-distribution | 11 / 3,222 / 5 |
| distribution-dynamics | 18 / 4,909 / 25 | change-points | 10 / 1,879 / 3 |
| similar-locations | 3 / 873 / 2 | neighborhood-summary | 5 / 1,533 / 3 |
| region-statistics | 8 / 2,676 / 14 | analysis-spacing | 3 / 1,008 / 1 |
| study-window | 3 / 1,101 / 14 | **Total** | **592 / 195,020 / 1,001** |

**File size.** Counts in ranges `<100`, `100–249`, `250–499`, `500–999`, `1,000–1,499`, `1,500–1,999`, `2,000+` were **179, 167, 121, 95, 14, 14, 2**. The middle two files were 183 and 184 lines.

**Function size.** I parsed one file at a time with `ts.createSourceFile`. For each `ts.isFunctionLike(node) && node.body`, I counted from `node.getStart(sourceFile)` through `node.end - 1`, inclusive. This includes constructors, nested functions and callbacks, excludes overload signatures and leading JSDoc, and counts embedded WGSL inside its host function. Of 4,332 functions, counts in ranges `<20`, `20–49`, `50–99`, `100–150`, `151–299`, `300–599`, `600+` were **2,926, 623, 366, 149, 168, 76, 24**. The complete over-150 inventory follows the findings.

The twenty longest are below. The function is `getCommandNodes` unless named separately.

| File stem and start line | Lines | File stem and start line | Lines |
|---|---:|---|---:|
| `gpu-geographic-distribution:506` | 1,175 | `gpu-max-p-regions:539` | 1,124 |
| `gpu-spatial-kmeans:452` | 1,111 | `gpu-geographically-weighted-regression:863` | 1,089 |
| `gpu-global-spatial-statistics:533` | 1,086 | `gpu-spatial-lag-maximum-likelihood:664` | 1,059 |
| `gpu-emerging-hot-spots:635` | 1,042 | `gpu-region-partition-evaluation:408` | 944 |
| `gpu-azp-regions:385` | 922 | `gpu-skater-regions:395` | 869 |
| `gpu-location-allocation:593` | 770 | `gpu-spatial-weights-traces:431` | 737 |
| `gpu-spatial-error-maximum-likelihood:539` | 730 | `ordinary-sur-nodes:79`, `getOrdinarySURNodes` | 730 |
| `gpu-local-permutation-test:905` | 709 | `gpu-spatial-error-gm:446` | 708 |
| `global-spatial-statistics-tiled:63`, `getTiledGlobalSpatialStatisticsNodes` | 705 | `gpu-spatial-two-stage-least-squares:473` | 705 |
| `gpu-global-permutation-test:574` | 697 | `gpu-segregation:410` | 674 |

**WGSL against TypeScript.** The requested rule gives **10,654 WGSL-marked lines and 184,366 remaining lines**. I took the union of line ranges of template expressions and no-substitution templates matching `/\bfn\s+|@compute/`. Adding literal `body`, `declarations` and `workgroupDeclarations` properties raises the marked count to **27,487**. Both rules miss positional shader arguments. The remaining lines include shader arithmetic. In particular, a conclusion that 95% of this implementation is host code would be misleading.

**Kernel sites.** Files with exactly zero through ten direct factory sites numbered **369, 54, 39, 33, 31, 7, 14, 7, 9, 5, 2** respectively. A further 14 had 11–15, four had 16–20 and four had over 20. The leaders were spatial scan 31, Max-p 25, AZP 22 and SKATER 21. Of 227 class-containing files, 225 contain one class. Nevertheless, allocating sites to classes by filename gives a poor execution model. Geographic distribution has zero direct calls in its class file and a 1,175-line graph builder. Its family adapter builds the nodes at `geographic-distribution/spatial-analysis-packed-kernel.ts:54`.

**Assertions, tags and imports.** An AST walk counted 1,696 `AsExpression` nodes, including 1,358 `as const`, zero angle-bracket assertions and 432 `NonNullExpression` nodes. This last count includes expressions such as `result[score]!` that a search for `!.` misses. Raw source matches for `/@internal\b/g` and `/\blegacy\b/gi` numbered 684 and 70. In point sampling, “legacy sites” means pre-existing sampling locations. A blanket history-word cleanup would damage that documentation.

For unused exports I scanned `rg --files modules examples website scripts test` restricted to TS, TSX, JS, MJS and CJS. A syntax pass followed named imports, static namespace member access, relative modules, analysis package entry paths and named/star barrel forwarding. **541 of 2,628 distinct explicitly exported scoped declarations had no external importer found** across 13,506 input files. This is a candidate list. Inferred use of return types, dynamic access, CommonJS, source-path strings and consumers outside the checkout can escape it. QST-02 gives a case independently checked by name, path and active call site.

## Assessment

The best contributors let a reader work from the statistical definition to the output words in one sitting. Pettitt documents the tie rule, excluded observations, sentinel and p-value before its implementation. The CPU twin uses a different algorithm and explains the tolerance. The graph spec uses one props object for both. That is a good house style.

The main design liability is **how one execution route inherits another route’s shader**. In several places the interface between routes is the exact spelling of an arithmetic statement. A maintainer can preserve the reference algorithm and its TypeScript types, yet change the tiled algorithm by reformatting a string. This matters more than file length, the number of `@internal` tags or the presence of ordinary mathematical abbreviations.

Newer code improves the separation of construction state, shape validation and execution. It also introduces generic field-list helpers whose return types promise more than the implementation can prove. I would first make route-specific arithmetic explicit, remove inactive implementations that still attract edits, and let the same checked port selection drive both operation forms. All three can proceed behind the existing public classes.

## Findings

### QST-01 Chunked and tiled routes use WGSL spelling as an interface

- **Dimension** — Implementation. **Weight** — STRUCTURAL. **Who pays** — Contributor author and maintainer.
- **Evidence** — `spatial-regression/chunked-weights-kernels.ts:60` matches `offsets[offsetsOffset + <word>` with a regular expression. At `:103` the tile adapter replaces a particular `min(...)` expression. At `:107` it recognizes a probe kernel by the literal `let probe = index / TILE_COUNT;` and rewrites its first row, tile and partial index. Weights traces use this adapter at `spatial-regression/gpu-spatial-weights-traces.ts:578` and `:934`. Independently, `global-spatial-statistics/gpu-global-spatial-statistics.ts:551` substitutes a complete mean expression, then changes two black-count expressions emitted by the finalizer at `:1768`. The substitutions have no match-count requirement.
- **Why it matters** — Extracting `offsetsOffset + row` into a local or renaming `probe` is an ordinary shader edit. It can leave the whole-CSR route unchanged while silently disabling the chunk-base adjustment. A shader parser can still accept the generated result. The same issue applies to improving the reference mean expression without updating its tiled replacement.
- **Proposal** — Start with the global finalizer. Pass explicit expressions for corrected mean, black proportion and predecessor count. Then give weights kernels named accessors for row offset, tile bounds and partial destination, selected when the dispatch is constructed. Keep one mathematical body. Test nonzero row and tile bases and an uneven final chunk. **S** for the finalizer, **M** for weights. Nonbreaking. Migrate the internal trace, likelihood and GM kernel builders. Estimated net removal **0–40 lines**. The return is eliminating a second, implicit shader language.
- **Known** — **NEW**. The November 19 statistics report explicitly lists `chunked-weights-kernels.ts` among the files it did not open.

### QST-02 Inactive shader implementations still serve as evidence about production

- **Dimension** — Code quality. **Weight** — SIGNIFICANT. **Who pays** — Maintainer and downstream package.
- **Evidence** — `space-time-tests/gpu-mantel-test.ts:6` imports the residual publisher and calls it at `:932`. A repository search for `mantel-inference-publication|createMantelInferencePublicationNodes` found the other factory’s declaration and a lens test reading its file by path. That test checks identifiers by searching the supplied source strings. The two publishers even take different statistics inputs. See `space-time-tests/mantel-inference-publication.ts:10`, `mantel-residual-publication.ts:19`, `modules/lenses/test/computation-lenses/formula-seams.w5.node.spec.ts:16` and `modules/lenses/test/gpu-spatial-analysis/computation-pack/formula-bindings.ts:28`.
- **Why it matters** — An identifier surviving in the inactive publisher can satisfy a formula check after it disappears from the emitted kernel. An author searching for the publisher can also make a perfectly reasonable change to a function the contributor never calls.
- **Proposal** — Point the formula check at the residual publisher and reconcile each binding with that implementation. Delete the inactive file, **144 lines** by `wc -l`. Where the promise is explicitly about generated WGSL, use the source of the named node from the declared graph. **S**, nonbreaking. The lens formula test is the consumer to migrate.
- **Known** — **NEW**. I verified the stale evidence path. Whether any currently displayed Mantel formula is wrong is **UNVERIFIED**.

### QST-03 The largest sibling duplication has several different remedies

- **Dimension** — Implementation. **Weight** — SIGNIFICANT. **Who pays** — Maintainer.
- **Evidence** — Within each directory I compared six-line windows after trimming and collapsing whitespace and dropping short lines under 12 characters, comments, import openings and `} from` lines. I counted the smaller number of distinct covered lines in each file, merging overlapping windows. Multiline import members can still match. These are repeated substantive-line counts, not predicted deletions.

| Highest-ranking sibling pair | Matched lines | Strongest actionable overlap |
|---|---:|---|
| `spatial-clustering/{hdbscan-kernels,hierarchical-density-clustering-kernels}` | 307 | A 91-line normalized run starts at `:377` and `:699`. The active contributor selects the compact factories at `gpu-hierarchical-density-clustering.ts:70`. |
| GPU spatial lag ML / spatial error ML | 275 | The two `gpu-spatial-*-maximum-likelihood.ts` files repeat 38 retained lines of predictor, response and output validation at lag `:508`, error `:403`. |
| Knox / Jacquez | 171 | The reduction-node assembly starts at `space-time-tests/gpu-knox-test.ts:397` and `gpu-jacquez-test.ts:407`. The observed statistics have different definitions. |
| CPU spatial lag ML / spatial error ML | 141 | The `cpu-spatial-*-maximum-likelihood-operation.ts` files repeat shape, determinant and trace planning at lag `:231`, error `:158`, and graph-row adaptation at `:640` and `:486`. |
| Local Moran / hot spot | 126 | The optional unadjusted-p-value publication and adjustment tail starts at `spatial-autocorrelation/gpu-local-moran.ts:737` and `gpu-hot-spot-analysis.ts:618`. |

- **Why it matters** — A fix to a shared permutation reduction or an ML output shape has independent landing sites. Conversely, merging the HDBSCAN implementations wholesale would couple the production compact layout to the old five-word layout used by comparison tests. `T/spatial-clustering/hdbscan-tree.spec.ts:12` explicitly imports both.
- **Proposal** — For HDBSCAN, remove old factories without callers and move old-layout comparison factories beside `T/spatial-clustering/hierarchical-density-tree-legacy.ts`. Keep the shared live factories in source. For GPU ML, share shape validation. For CPU ML, share input/trace preparation. For Knox/Jacquez and Moran/hot spot, share only reduction and publication respectively. Keep separate estimator formulas and public classes. **M** per family, nonbreaking. Estimated net removals are **240–300**, **60–110**, **40–75**, **40–70** and **20–40** lines respectively. Moving a test reference does not count as deletion.
- **Known** — **NEW** for these measured clusters. The November 17 Keep decision to preserve different statistical models still applies.

I also hashed brace-balanced WGSL `fn` bodies after removing line comments and whitespace, preserving identifiers, literals and interpolation. There were **30 cross-file hash groups, 70 occurrences**. The largest by frequency was the one-line finite-bit check, five occurrences in five files. The largest useful matches by repeated length were `unite` at 17 lines and `findRoot` at 14 in `hierarchical-density-clustering-kernels.ts:561,77` and `spatial-clustering-kernels.ts:591,574`, `reduceSum` at 12 in `gpu-classification-fit.ts:325` and `gpu-empirical-bayes-rates.ts:278`, and `getPairDistance` at 11 in the two density-clustering kernel files at `:146` and `:339`. Comparing literal `body:` values separately found **12 cross-file pairs among 1,064 bodies**, including a 29-line pair at `hdbscan-kernels.ts:474` and `hierarchical-density-clustering-kernels.ts:796`. These lexical counts exclude renamed and generated equivalents. Identical slot readers sometimes mean different settings, so a matching hash alone does not justify sharing.

### QST-04 The four largest classes need different decomposition

- **Dimension** — Information architecture. **Weight** — SIGNIFICANT. **Who pays** — Contributor author.
- **Evidence and proposal** — Counts below use the file and function census. The multiline-template count is the union of all multiline template spans, irrespective of content.

| Class file | What accounts for the length | Smallest useful change |
|---|---|---|
| Spatial scan, 2,556 lines, 682 multiline-template lines | Three null models, observed search, replicate batches, cluster extraction and publication. `getCommandNodes` at `:705` already reads as an ordered procedure. The common context at `:1080` exposes preparation, search and cluster state together. | Keep the orchestration. Move the model draw factory at `:1508` as a unit and give it only draw inputs, gate and scratch. Keep replicate identity and batch-base ownership explicit. |
| GWR, 2,072 / 576 | Constructor `:493` resolves search and fit constraints. Lowering at `:863` handles candidate passes, focus batching, fitting, inference and publication. Search and batching influence which buffers survive the final fit. | Extract the candidate-evaluation and scoring stages around `:1285–1519`; return the selected-bandwidth state. Keep the final fit and inference together initially. Preserve node IDs and the GPU cursor that enables pipeline reuse. |
| Global spatial statistics, 1,917 / 630 | The default tiled path exits early at `:538`. Most of the long method is the reference route, including chunk transpose, reverse-slot lookup and in-link sums. Final arithmetic is already separately identifiable at `:1768`. | Resolve QST-01 first. Move the reference implementation beside `global-spatial-statistics-tiled.ts`, and give both routes the same explicitly parameterized finalizer. |
| Geographic distribution, 1,904 / 433 | Lowering at `:506` combines sorted and chunked group reduction, ellipse projection, iterative geometric medians, direction and polygon publication. The planner at `:1683` separately describes the scratch these stages need. | Extract the median stage with its anchor, gate and termination state. Let that stage provide its scratch requirements to the planner. Keep the Vardi–Zhang update and its precision workaround beside each other. |

- **Why it matters** — An author adding a median diagnostic should be able to see its storage requirements and termination condition together. Cutting a file at an arbitrary length can make that relationship harder to find.
- **Cost and migration** — **M** each, nonbreaking, internal imports and any source-path tests only. Estimate **roughly zero net lines** for most moves. The benefit is making a change reviewable in one stage.
- **Known** — **KNOWN(November 19 area-spatial-stats, Maintainability)** for the global file’s mixed concerns. The current default/reference split and the contrast with scan’s already-factored orchestration narrow the work.

### QST-05 CPU graph adapters borrow a GPU operation to obtain a contract

- **Dimension** — Interface design. **Weight** — STRUCTURAL. **Who pays** — Contributor author and downstream package.
- **Evidence** — `rg -n 'new GPU[A-Za-z]+Operation\(props\)'` over scoped `cpu-*-operation.ts` files found **37 sites**. Some reuse `operation.inputs` and `operation.outputs`, as in `spatial-regression/cpu-spatial-lag-maximum-likelihood-operation.ts:623`. Ensemble scores constructs and discards the instance at `scoring-rules/cpu-ensemble-scores-operation.ts:307`, then builds its own inputs and output vectors. This constructs an operation descriptor, not a GPU device or an executing kernel.

| Pair | GPU / CPU file lines | CPU calculation body | GPU / CPU `super({...})` spans |
|---|---:|---:|---:|
| Pettitt | 51 / 134 | 61 lines, sorting tied ranks and taking a prefix; GPU compares pairs | 20 / 20 |
| Multiple-testing adjustment | 99 / 134 | 26 lines, delegates the adjustment, counts finite tests and rounds results | 28 / 30 |
| Ensemble scores | 156 / 344 | 154 lines, including sorted-gap CRPS, pairwise energy and scaled variograms | 29 / 35 |

File counts are from `wc -l`; body and call spans are inclusive AST ranges. The `super` spans measure where wiring lives. They include necessary lowering and execution callbacks, so claiming every line is generatable would overstate the opportunity.

- **Why it matters** — Pettitt’s CPU and GPU routes intentionally have different slice ceilings. Common destination names and vector shapes should be reusable without acquiring the other route’s execution limits. Ensemble scores already has a reusable output selection, yet each wrapper independently knows that CRPS has `dimension` rows and the other scores have one.
- **Proposal** — Pilot a family-local pure function returning selected logical inputs, destinations, formats and lengths. Let each adapter apply its own algorithm limits, and preserve the CPU numerical implementation. Start with multiple testing or ensemble scores. Pettitt’s independent CPU rank algorithm is valuable. **M**, nonbreaking. Migrate the paired adapters and their shape tests. Estimated net removal **25–55 lines** for the first pair.
- **Known** — **KNOWN(c09 forms parity / c11 types)**. The new evidence is the constructor dependency, its frequency and the measured division between calculation and wiring.

### QST-06 The checked format getter exists, but most operation authors still encounter the unchecked spelling

- **Dimension** — Interface design. **Weight** — SIGNIFICANT. **Who pays** — Contributor author.
- **Evidence** — A call-expression walk found **501** one-argument `getView` calls with explicit type arguments, and **five** two-argument calls. All five checked calls are in `scoring-rules/gpu-ensemble-scores-operation.ts:142–151`. The panel lag operation uses `getView<'float32'>('predictors')` and `getView<'uint32'>('offsets')` at `spatial-regression/gpu-spatial-panel-lag-maximum-likelihood-operation.ts:146–153`. The local getter checks declared output formats automatically, and checks input formats when passed a format argument. See `modules/analysis/src/analysis-core/operations/gpu-contributor-operation.ts:313–347`.
- **Why it matters** — A generic argument looks like established evidence to the next reader. On input it is a claim until the direct contributor checks the resolved view. Outputs already get the runtime declaration check, so the 501 calls are not 501 unvalidated inputs. Dynamic `Record<string, GraphDataView>` is reasonable for the per-chunk binding-budget inventory at `spatial-regression/regression-binding-plans.ts:26`; the keys there are diagnostic labels.
- **Proposal** — Convert input calls first to `getView('predictors', 'float32')`, or a supported tuple for multi-format inputs. Flag new explicit-generic one-argument input calls in contributor lowering. Keep the overload while internal callers migrate. **S–M**, nonbreaking; no downstream rewrite and little line-count change.
- **Known** — **KNOWN(TYP-07)**. The checked API is implemented. Adoption is the outstanding work; the limitation is local to the analysis bridge.

### QST-07 Construction snapshots can promise fields they never copied

- **Dimension** — Code quality. **Weight** — SIGNIFICANT. **Who pays** — Contributor author.
- **Evidence** — `modules/analysis/src/analysis-core/kernels/construction-snapshot.ts:9` copies only listed fields but returns `Props`. `categorical-association/categorical-association-contract.ts:31` passes `outputFields as never[]`; `change-points/change-point-construction.ts:20` accepts either of two contributor shapes and returns the original generic type. I found **15** `as never[]` assertions by AST type text. `spatial-regression/regression-construction-snapshot.ts:14,39,112` is the over-shared example: a field list, optional robust branch, status keys and scalar-versus-map status policy cover several different shapes.
- **Why it matters** — Add a compile-time option to a props interface and its constructor may still typecheck while the snapshot drops the new field. This is especially hard to see when graph-value names and direct views use the same generic snapshot. The implementation does valuable work preserving inherited getters, explicit `undefined` and view identity.
- **Proposal** — Start with a private helper returning `Readonly<Pick<Props, Keys[number]>>` and a concrete family snapshot result. Let the constructor consume that result. Give categorical outputs `readonly (keyof Output)[]`. Preserve nested snapshots and getter semantics. **M**, nonbreaking as a private pilot. Migrate the categorical and change-point helpers first. Estimated line change **−10 to +20**; removing unauditable assertions is the payoff.
- **Known** — **KNOWN(c11 types / FRM-04)** for snapshot consistency. The unsound return shape and the concentration of assertions in newly added helpers are additional evidence.

**Constructor workload.** I measured the union of physical lines occupied by calls starting `validate` or `assert` inside constructor bodies. Across 230 constructors, min / quartiles / p90 / p99 / max were **0 / 6 / 30 / 63 / 90 / 155 / 196**. For 140 `GPU*` constructors excluding `*Operation`, they were **0 / 33 / 51 / 81 / 112 / 163 / 196**. This includes multiline arguments and omits handwritten throws and delegated helper bodies. Local kriging led with 196 validation-call lines in a 374-line constructor. The contract’s named helpers are widely used. Of the 140 direct constructors, 120 bodies mention `snapshot` or `capture`; spelling alone does not prove correct capture.

The size-dependent host work I found concerns **metadata**. Global statistics checks each weights chunk at `global-spatial-statistics/gpu-global-spatial-statistics.ts:393`; point density walks position and weight chunks at `point-density/gpu-point-density.ts:820,824`. GWR’s loop at `:775` checks an output-length table. I found no constructor in the close-reading sample scanning observation values. Transitive host cost across every helper is **UNVERIFIED**.

### QST-08 Runtime parameter words have a writer and a separately maintained reader

- **Dimension** — Implementation. **Weight** — SIGNIFICANT. **Who pays** — Contributor author.
- **Evidence** — `scan-statistics/scan-statistic-parameters.ts:230–241` writes seed limbs, permutation count, fraction, limits, shape and direction into words 0–7. `scan-statistics/gpu-spatial-scan-statistic.ts:905–929` spells those offsets again. For direction the correspondence is literally `values[7] = ...` and `return parameters[parametersOffset + 7u];`. In contrast, GWR emits shader constants from its TypeScript `TAIL` map at `spatial-regression/gpu-geographically-weighted-regression.ts:119,1047`. The existing parameter schema also supports named `wordOffset`.
- **Why it matters** — Both sides can compile and produce plausible numbers after two same-format settings exchange positions. A packer-only fixture cannot establish what the shader reads.
- **Proposal** — Use one private scan word map for packer destinations and shader constants. Keep explicit conversions for the fraction’s float bits and the split seed. Pin the published word order with distinguishable values. **S**, nonbreaking; migrate the packer, reader and any source assertions that name literal offsets. Approximately line-neutral.
- **Known** — **KNOWN(STD-05 / d03 host packers)**. Scan supplies a concrete migration that preserves the existing binary layout.

### QST-09 Operation comments still teach the pre-upgrade registration step

- **Dimension** — Information architecture. **Weight** — SIGNIFICANT. **Who pays** — Caller and contributor author.
- **Evidence** — `rg -il 'compile with .?GPU_CONTRIBUTOR_OPERATION_LOWERING'` found **35 scoped files**. Examples include `change-points/gpu-pettitt-test-operation.ts:22` and the panel lag operation at `:90`. The contract repeats the instruction in section 14. The current bridge documents built-in `command-operation` dispatch at `modules/analysis/src/analysis-core/operations/gpu-contributor-operation.ts:35`. Its own spec constructs the compiler with and without legacy registration at `modules/analysis/test/analysis-core/mixed-execution/gpu-contributor-operation.node.spec.ts:396`. The shared family test helper still supplies the registration at `modules/analysis/test/utils/mixed-execution-test-utils.ts:93`.
- **Why it matters** — A developer copying a green family test learns an unnecessary dependency and may try instrumenting a registration that the compiler bypasses.
- **Proposal** — Update section 14 and the family comments together. Exercise ordinary family examples through built-in lowering and retain explicit registration in the compatibility spec. **S**, nonbreaking. Deletes repeated setup guidance and the ordinary test helper’s registration argument.
- **Known** — **KNOWN(luma-10 audit report 1, contributor operations)**. Implementation has moved; the teaching material has lagged.

## Keep

**House style as practised.** Copy `change-points/gpu-pettitt-test.ts` for a bounded direct contributor. Imports establish graph and analysis dependencies. Named limits and sentinels precede output and props types. The class comment states the statistic, row domain, tie rule, complexity, compile-time settings and per-frame contents. The constructor captures props and validates shapes. `getCommandNodes` handles graph ownership and device limits, then keeps the binding declaration and short kernel together. A runtime packer belongs beside the operator when numeric settings can vary. Pettitt needs none. At the opposite extreme, scan genuinely needs multiple model-specific stages and GPU-owned iteration state. Its ordered composition at `scan-statistics/gpu-spatial-scan-statistic.ts:705` is the part to copy for a large contributor.

**Comments worth preserving**, with short excerpts:

- “Replaces quadratic pair comparisons by sorting and rank prefixes.” Explains why the CPU twin is independent. `change-points/cpu-pettitt-test-operation.ts:37`.
- “`n * sum(t^2)` with positions below 256 stays below `2^32`.” Explains the slope limit. `change-points/change-point-shape.ts:21`.
- “a buffer is never both an indirect argument and storage-written in one dispatch.” Explains why the gate writer remains ungated. `scan-statistics/gpu-spatial-scan-statistic.ts:812`.
- “Metal otherwise reassociates `(p - anchor) - offset`”. Identifies the compiler transformation behind an apparently redundant operation. `geographic-distribution/gpu-geographic-distribution.ts:783`.
- “A power-of-two frame preserves exact small differences between large gaps.” Explains the scaling choice at the calculation. `scoring-rules/cpu-ensemble-scores-operation.ts:247` [near the order-one branch].

**Comments to replace.** Five verbatim examples in `scan-statistics/gpu-spatial-scan-statistic.ts` are “append Scan Preparation Nodes” (`:1146`), “create Scan Draw Node Factory” (`:1507`), “append Scan Observed Search Nodes” (`:1825`), “append Scan Replicate Nodes” (`:2133`) and “append Scan Cluster Nodes” (`:2194`). Each repeats its function name. Use that space for what a stage consumes, what it initializes and which subsequent stage owns the buffer. In shader formulas, `p` and `q` can be recognizable mathematical notation. Host-side `const P = coefficientCount` at GWR `:951` loses information. **KNOWN(NAM-13)** — Jacquez correctly accepts `neighborCount`, but its public ceiling is still `GPU_JACQUEZ_MAXIMUM_K` at `space-time-tests/gpu-jacquez-test.ts:68,202`. Completing that spelling would be **S and breaking** for constant importers, including the space-time specs and kernel-audit case. Mathematical prose can retain *k*.

**Specs as reading aids.** None of the five selected specs imports its contributor from the package entry point, verified from their import declarations. Their value differs:

| Spec under `T/` | What a reader can learn |
|---|---|
| `change-points/pettitt-test-operation.spec.ts:32` | Best short usage example. One props object, shared `runOperationGraph`, exact integer comparison and a stated p-value tolerance. |
| `geographic-distribution/gpu-geographic-distribution.spec.ts:112` | Local fixture assembles a graph using shared buffer utilities. Re-running it with changed parameters explains replay. |
| `spatial-regression/geographically-weighted-regression.spec.ts:106` | Local graph and parameter-buffer fixture plus an independent oracle. Shows the direct API, with considerable setup before the statistical question. |
| `global-spatial-statistics/gpu-global-spatial-statistics.spec.ts:82` | Local harness, shared GPU utilities and separate reference data. Good for understanding interpretation of output fields. |
| `scan-statistics/gpu-spatial-scan-statistic-kernels.node.spec.ts:29` | Uses the private testing factory and a null device. Excellent for dispatch order, gate ownership and budgets; unsuitable as a public construction example. |

Keep the private kernel probes and independent CPU algorithms. For a copyable public example, change the Pettitt spec’s contributor imports to the spatial entry point. That is **S**, nonbreaking and line-neutral. The November 17 Keep decision on separate statistical models remains sound.

## Top five, in order

| Rank | Refactor | Estimated net removal | Mechanical check |
|---:|---|---:|---|
| 1 | Correct the Mantel evidence path and retire its unused publisher | 144 lines | Flag an implementation referenced only by source-reading tests for human review. |
| 2 | Pass route-specific expressions into global finalization, then replace CSR body rewriting | 0–40 | Flag new `.replace`/`.replaceAll` on shader arithmetic, addressing or storage declarations. Permit identifier formatting separately. |
| 3 | Separate live HDBSCAN factories from old-layout comparison code | 240–300 | Check imports of same-named factories by **defining module** before removal. |
| 4 | Adopt the checked operation input getter and update lowering guidance | Roughly line-neutral, plus deleted comments | Detect explicit-generic one-argument input lookups and the obsolete compile instruction. |
| 5 | Pilot shared CPU/GPU port planning and accurately typed snapshots | 25–55 for the first adapter pair | Reject new `as never[]` field lists and flag discarded `new GPU…Operation(props)` in CPU adapters. |

These are source-edit estimates, not measured patches. File length, `@internal` count and clone scores should remain review signals. None is a sound standalone rejection rule.

## Questions for the maintainer

1. Is the old HDBSCAN layout an independent comparison implementation you intend to keep indefinitely? That determines which factories belong with test fixtures after the unused ones are removed.
2. Do any consumers compare generated WGSL byte-for-byte outside the repository? That affects how to stage QST-01 while preserving node IDs, routes and numerical behavior.
3. Which family should establish the first shared CPU/GPU port plan? Multiple testing has the smaller surface. Ensemble scores exercises optional outputs, literal destination types and different result lengths.

## Appendix: complete inventory of functions over 150 lines

Each item is `file-number@start-line[,start-line...]`. File numbers are one-based positions in the lexicographically sorted relative `.ts` paths across the 37 scoped directories, including barrels. For example, **182** is spatial scan and **393** is GWR. This compact representation identifies nested callbacks as well as named methods without giving anonymous functions invented names. To resolve the numbers, use `rg --files <the 37 directory paths> -g '*.ts' | LC_ALL=C sort | awk '{print NR, $0}'`. The function-span counting rule is in Census.

```text
1@31 5@296 6@296 9@206 15@83 18@525
23@82 25@192 26@250 28@342 29@308 31@251 32@309 38@26 42@354,635
48@345,506,1683 49@198 50@109 57@214 59@51 63@63 64@357,533
66@101 69@37 70@195 72@314,593 76@39 79@320 80@270 88@330
91@136 93@364 98@235 101@574,1280,1460 103@685,905 109@299
126@347 127@585,841,1158 128@462,699,998 129@248,407 132@74 133@183
144@137 148@135 149@203 151@221 154@257 165@24 166@231 169@329
172@204 173@148,412 176@63 181@620 182@397,720,1147,1508,1826,2195
188@83 189@161 191@125 196@255 197@206 199@410,750 203@304 206@88
208@389 216@220 219@116 220@299 221@294 222@219 224@423 225@200,386
235@540 236@381 237@411 238@223 240@179,594 241@74 242@273 243@328 251@338
256@350 258@26 259@21 260@344,542 261@274,580 262@452,693,881 267@185 269@36
277@137 279@168,346,678 285@76 287@36 289@52 290@125 298@386 300@165,368
301@213,394,678 302@252,441,714 303@361,761,964 304@170 305@277 306@200,387
308@208 322@545 325@18 338@84 340@84 341@61 342@33 345@385 347@539
348@237,408 350@395 351@175,363 353@215,373,987 360@143 361@16
365@160 366@144 367@212,486 370@130 371@162,493 372@302 374@153 377@226
378@185 379@327,496 380@73 381@194 382@135 383@31 386@58 390@247,519
391@594 392@298,568 393@493,863 394@228 395@174 396@297 398@202,419
400@486,1014 401@79 402@367,528 403@54 404@166,330 406@125 408@446
410@342,539,1299 414@451,664 415@81 416@131,363 418@300,484,715
419@192 422@347,904 424@295,473,1354 426@431,1173 428@127,281
429@78,274 431@58 433@41,293 434@64 439@49 448@159 449@21 450@25
455@79,443 457@82 459@51 461@24,340 464@44 465@38 466@67 468@201
469@79 484@66 503@66 506@93 516@265 517@231 518@219 519@172
524@167 528@41 530@251 536@243 541@116 542@103,268 543@156 547@391
550@215 551@198,427 552@258 553@211 555@405 556@204,638 557@416
562@65 568@39 584@182 590@404
```

## Appendix: defects noticed in passing

No new wrong numerical result was established. The Mantel consumer test’s reference to the inactive source file is verified at the paths in QST-02. The consequences of future edits to the text-rewritten shaders in QST-01 are design risks, not observed failures.