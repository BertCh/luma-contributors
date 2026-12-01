# Area CAT: The operator catalog as an ontology

The catalog answers **“which public analysis export implements this?”** reliably. I reconciled **593 qualified operator records** against the public barrels and found **zero orphan records and zero missing GPU contributor-class or `add*Recipe` identities** under the counting rule below. The website inventory agrees with the source catalog on every operator’s input and output kinds.

The weaker answer is **“can this result feed that operation?”** The catalog knows that both opacity and camera depth are `surface`. It cannot express that TSDF fusion requires camera-z depth, that a depth-producing operator can instead return range, or that the producer and consumer must agree on the camera and grid. The implementation already knows these distinctions. My first pre-alpha change would be to publish them for the splat depth chain, using small descriptors beside the operations. That pilot would test the design against a real consumer before migrating the rest of the catalog.

## What was read

- **In full structurally:** all 41 TypeScript files under `modules/analysis/src/gpu-spatial-analysis/ontology`, including declarations, record keys, fields, spreads and collection inputs. **In full as implementation:** the descriptor resolver, final catalog assembly, freeze helper and public query logic. I sampled the long record literals, interpretation routines and spacing implementation. The directory is **37,490 lines**. `analysis-experience` accounts for **15 files and 10,184 lines**, including executable profiling and interpretation code. Counts come from `wc -l "$O"/*.ts "$O"/*/*.ts` and `rg --files "$O"`, where `$O` is the ontology directory.
- **Operator-source sample:** all 33 `GPUSplat*` classes plus HDBSCAN, network line graph, raster texture, raster fill-nodata, dataframe class breaks, fitting coordinate encoder and terrain DEM coregistration. I compared effective records with class documentation, props and outputs, following relevant constructor checks. This is a deliberately concentrated 40-record sample. It tests the recently added vocabulary and includes controls from the older registration paths.
- **Consumers and decisions sampled:** the coverage matrix, catalog guide, docs table of contents, website extraction, facets and next-step ranking, lens operator packs, Kepler qualified discovery, applicability and workflow compatibility. I reviewed the supplied repository rules, contributor registration contract, authoring walkthrough, November 17 catalog report, November 19 catalog and coherence reviews, November 20 decisions, luma.gl 10 review and applicable roadmap rows. There are 34 ontology specs by `rg --files modules/analysis/test/gpu-spatial-analysis/ontology -g '*.spec.ts' | wc -l`. I read relevant assertions and fixtures.
- **Not opened in full:** individual shader bodies, every docs page, every form’s signature and every host binding. Device behavior, performance, and whether the current checkout passes its tests are **UNVERIFIED**. I ran no compiler, build, tests or gate and made no filesystem changes.

## Census

### Counting method

I used short Node scripts on stdin with `ts.createSourceFile`. The principal script read literals, followed local constant references and spreads, and expanded the catalog’s `map` and `flatMap` constructions in source order. I independently compared its identity set with `collectCatalogIdentities` from `scripts/contributor-contract-catalog.mjs`, passing the parsed ontology trees and `spatial-validation-descriptors.ts`. Both produced the same 593 keys. A third comparison joined `website/src/catalog/generated/inventory.json` by `(importPath, symbol)` and compared both kind arrays in order. There were no differences.

These are the counting operations used below. `rows` denotes the assembled, annotation-adjusted operator rows, `families` the assembled capability rows, and `exports` the lead’s `exports.json` with `./x` expanded to the full package subpath.

```js
const key = x => `${x.package}:${x.exportName}`;
const group = values => values.reduce((n, v) => {
  n[v] = (n[v] ?? 0) + 1;
  return n;
}, {});

group(rows.flatMap(x => x.inputs));
group(rows.flatMap(x => x.outputs));
group(rows.flatMap(x => x.coordinateModels));
group(rows.map(x => x.cardinality));
group(rows.map(x => x.tier));
group(families.map(x => x.stage));
group(families.map(x => x.domain));

const registered = new Set(rows.map(key));
const publicKeys = new Set(exports.map(key));
rows.filter(x => !publicKeys.has(key(x)));
exports.filter(x => !registered.has(key(x)));
```

For table sizes I counted `Object.keys(table).length` after resolving spreads. For nested form and route rows I flattened each owner’s **effective** arrays after the precedence rules at `all-entry-points/analysis-operator-catalog.ts:138`. Source-line measurements count distinct inclusive AST start/end lines, with shared lines counted once per file.

### Identity, membership and assembly

There are **two public catalog scopes**, each with an operator collection and a capability collection. The historical scope has **261 operators and 49 families**. It is a historical membership list, even containing `GPUTerrainPeakProminence` and `GPUParameterBuffer` from other entry points. The all-entry scope has **593 operators and 99 families**. It is the appropriate starting point for discovery. The data-concept vocabulary, form contracts, question registry and coverage matrix have different keys and purposes. Counting each file named `*-catalog.ts` as another operator catalog gives a misleading answer.

The all-entry operators comprise **319 spatial, 86 raster, 46 network, 46 terrain, 40 dataframe, 33 splat, 12 point-cloud, five core, four computation-record and two geospatial**. Grouping `rows` by `package` produces these counts. The assembly adds 261 historical descriptors, nine reused operations, 260 entry-family members, 56 later spatial records, four fitting helpers, two building-tessellation records and one separately qualified network visibility recipe.

The lead’s export census has **6,378 entry-qualified names**. **5,785** have no primary operator row. This is expected for types, packers, constants, operation forms and forwarding exports. More usefully, filtering concrete entry points for `kind === 'class'`, `/^GPU/` and `!name.endsWith('Operation')` yields **536** identities. Filtering public functions by `/^add.*Recipe$/` yields **45**. All are present. The other **12** registered identities are functions such as `preparePolygonContiguityTopology` and `addTrajectorySortCheck`. This class filter is deliberately broader than the checker’s `getCommandNodes` member test. The root forwarding aliases are excluded. All **405** keys in the form-contract table also resolve to public exports.

One operator’s description is assembled as follows:

```text
qualified public export
  └─ operator descriptor ──primaryCapability──► capability.id
       ├─ entry detail + operator kinds, or historical defaults + overrides
       ├─ qualified empty-status audit
       ├─ qualified annotation, falling back to exportName
       ├─ form relationships ──target identity──► invocation contract
       ├─ route rows ──optional planner identity──► source-owned planner
       └─ output modes ──identity + mode + sizes──► output description

resolved operator + family + name rules ──► questions
operator kinds ──► kind transitions and website display facets
qualified identity ──► Kepler bindings, inventory entries and lens scenario links
```

`resolve-operator-descriptor.ts:30` handles status evidence, annotation precedence, stability and memoization. The joins to forms, routes and output declarations happen **after** that function returns. `analysis-operator-catalog.ts:182` derives final family membership from the completed rows. Operators have a summary and an export name. The family owns the catalog title. The website has independently authored operator titles.

### Record dictionary

Paths in this section are relative to `$O`. Counts are static catalog instances unless identified as per-query, per-dataset or per-run values.

| Record | Fields, instances and authority |
|---|---|
| Identity and data concept | Identity is `{package, exportName}`, declared in `analysis-core/contracts/analysis-execution-planning.ts:19`. `spatial-analysis-ontology.ts:140` has **21** `{id,title,description}` concepts. `analysis-experience/data-kind-vocabulary.ts:162` has **21** corresponding `{id,label,description,loadable}` records, plus mappings to **13** website types, three input geometries and four output geometries. |
| Capability and evidence | **99** `{id,title,summary,stability,status,domain,stage,inputs,outputs,coordinateModels,outputBound,operators,relatedCapabilities?,limitation?,evidence?}`. The all-entry projection adds `operatorIdentities`. Evidence contains representative source/output rows, transient memory, dispatch, correctness oracle. **48** families have evidence. **37** declare **69** related-family references. See `spatial-analysis-ontology.ts:114,268` and `all-entry-points/entry-point-capabilities.ts:18`. |
| Operator and evidence | **593** records with identity, primary capability, tags, inputs, outputs, dimensionality, coordinate models, topology, cardinality, semantics, determinism, status, readback, stability, summary, optional role, tier, limits, limitation and evidence. Enrichment adds forms, routes and output modes. Evidence names status, tests, additional tests, docs, contract and optional family execution evidence. All 593 have summaries. Evidence is `partial` on **570**, `proven` on **23**. The contract string is `unaudited` on **404**. See `spatial-analysis-ontology.ts:429,514`. |
| Assembly inputs | **260** entry details keyed by name carry package, summary, tests, additional tests, documentation, dimensionality, status and readback. **411** kind records carry inputs/outputs. **Two** empty-side exceptions carry role and reason. **261** historical summary strings, **221** effective historical overrides, **eight** coverage-family wrappers `{capability,tests,documentation}` and **three** Kepler-origin capability definitions feed the projections. Files are `entry-point-operator-details.ts`, `analysis-operator-kind-records.ts`, `spatial-analysis-operator-summaries.ts`, `spatial-analysis-operators.ts`, `coverage-expansion-catalog.ts`, `kepler-analysis-catalog.ts`. Descriptor/override types make subsets of the operator fields optional during assembly. |
| Annotation, limit and status audit | **266** public annotations `{tier?,limits?,limitation?,role?}`, plus one separately held internal annotation. **214** final operators carry **526** limit occurrences `{name,maximum,reason,source?}`. **135** qualified keys have an affirmative empty-status reason. Final status is nonempty on **234**, audited empty on **135**, unknown on **224**. These counts use `OPERATOR_ANNOTATIONS`, flattened final limits, and the precedence at `resolve-operator-descriptor.ts:35`. |
| Forms and contracts | **136** base form-owner keys, **eight** relationship owners, **six** prepared/tiled owners, **46** recipe owners. Overlap and the inner join leave **183** final operators with forms. Effective data contains **129 CPU**, **129 GPU**, **138 array**, **13 variant** and **135 recipe-stage references**. CPU/GPU references carry identity and optional contract. Array forms add signature, supported inputs and differences. Variants add relationship and differences. Stages add `appliesWhen`; recipes have implementation and notes. The **405** invocation contracts have signature, supported inputs, defaults, limits, option handling and source. See `spatial-analysis-ontology.ts:389,514` and the four `*forms`/`*relationships` tables under `all-entry-points`. |
| Routes and outputs | **41** route records across **17** owners, calculated by concatenating `OPERATOR_ROUTES` and `OPERATOR_ROUTE_DETAILS` per qualified key. Fields are name, kind, quantity, unit, condition, applicability, min/max, byte expression, scope, alternative, accuracy implications, optional planner and source. **Two** owners advertise **three** output modes. `describeOutputs` computes `{declaration,outputs,constraints?}` per invocation. Output fields are path, format, capacity, minimum capacity, active length/rule, status, optionality, tail and meaning. Constraints carry expression and checked state. See `operator-output-declarations.ts:12,18`. |
| Questions and discovery | **12** question records `{id,label,summary,examples}` in `analysis-questions.ts`. `analysis-operator-questions.ts:32,117,244` has **57** name overrides, **27** ordered name rules `{pattern,questions,stageExempt?}` and **three** capability-pattern rules. Per-query records are task result `{owner,identity,questions,score}`, question coverage `{question,primaryCount,totalCount}`, resolved kinds `{inputs,outputs,source,inputsSource,outputsSource}`, and path result `{paths,truncated,totalFound}`. |
| Requirements, roles and defaults | `analysis-experience-types.ts:205` defines comparisons `{parameter or whenParameter,equals}`, recursive `anyOf`, and field role `{role,label,accepts,measurement,required,multiple}`. There are **21 requirement IDs**, with specs `{id,severity,limit,role,minimum,maximum,integer,parameter,expects,remedy}` and results `{id,role,severity,state,evidence,message,remedy}`. `analysis-default-rules.ts:59` has **19** `{id,label,needs,unit,source}` records. A resolution carries rule, value, factor, unit, explanation and sampling. Hosts supply the operation-specific requirements and roles. There is no fixed count of those instances in the core catalog. |
| Profiles and role matching | `analysis-experience-types.ts:83,127,176` defines column statistics `{name,type,rowCount,nullCount,minimum,maximum,mean,standardDeviation,distinctCount,estimate flag/bounds,integral,sampleSize}`. Column profiles add measurement, source, confidence and reason. Data profiles carry kind, row/vertex counts, network counts, coordinates, extent, columns, row semantics, spacing and contiguity. Spacing carries population, invalid/sample counts, sampled flag, coordinate model, unit, extent and dimensions, center, standard/median distances, nearest-neighbor and k-distance statistics, duplicates. `analysis-data-roles.ts:23` returns measurement, coordinate and row-semantics guesses with reasons/confidence, rate pairs with numerator/denominator/reason/score, field matches with name/fit/warning/provenance and assignments with unfilled/unconfirmed roles and warnings. These describe individual datasets. |
| Presentation and interpretation | `analysis-experience-types.ts:335,392` defines **six** schemes, **three** encodings, **eight** summary templates and **13** caution IDs. Presentation carries column, scale, class scheme/encoding and center. Result class carries value, label and tone. Interpretation carries summary and cautions. `analysis-interpretation.ts:552–680` has per-run fact shapes for hot/cold counts and inference settings, local cluster quadrants and tested population, cluster/noise counts, statistic/p-value/null/sidedness, regression fit and observations, value range/count/label/precision, counts per area and row count. Nouns carry singular/plural. Tallies carry counts/unrecognized. Significance attainability carries attainable, smallest p, threshold, required permutations, tests needed and reason. Caution text carries title/text; its inputs carry inference, exclusion, support and fit facts. |
| Queries, audit and working records | Capability query filters status/domain/stage/kinds/coordinates/text and returns connections `{capability,related}`. Operator queries add family, tag, semantics, evidence, package, tier, status, readback, dimensionality and helper inclusion. Historical audit is one derived summary of family, opportunity, operator, evidence, helper and reference counts. Runtime-only records include requirement summaries `{status,blocking,unknown,warnings}`, column checks/outcomes, bound-column maps, default options, spacing options/detailed result, question query options and kind-index records. Private working shapes hold column-level numeric facts, row evidence, valid-point arrays, centers, sphere coordinates, grid-hash arrays, indexed operators, transitions and visited kinds. Website helper kinds have input/output arrays for **eight** named exceptions in core. None of these working shapes has a persistent instance per operator. |

### Facet distributions and the source sample

**Kinds.** Input/output counts below use `group(rows.flatMap(x => x.inputs))` and the equivalent expression for outputs. They are memberships, so totals exceed the operator count.

| Kind | In/out | Kind | In/out | Kind | In/out |
|---|---:|---|---:|---|---:|
| parameters | 355/1 | attributes | 292/331 | points | 168/41 |
| lines | 61/44 | polygons | 87/48 | trajectories | 22/2 |
| time-series | 59/6 | cells | 17/18 | spatial-weights | 80/30 |
| pairs | 8/15 | regions | 22/10 | surface | 157/134 |
| network | 38/12 | summary | 4/230 | render-geometry | 1/12 |
| splat-scene | 23/3 | splat-frame | 11/1 | splat-ray-grid | 4/1 |
| ray-batch | 2/0 | voxel-grid | 6/2 | triangle-mesh | 0/1 |

Kinds are intentionally multiple. They cover every side apart from the two reasoned exceptions. They mix data a person loads, an intermediate index, a physical support, configuration and the role of a result. `triangle-mesh` having no registered consumer is meaningful. `attributes` covering masks, labels and arbitrary scalar columns makes membership much less informative.

**Stages and domains.** Both are single-valued, exhaustive assignments to **families**. Operators acquire them through the owner. Family stage counts are analyze 29, transform 23, infer 15, relate 11, aggregate seven, construct six, orchestrate four, index three and bridge one. Domain counts are raster-analysis 13, geometry ten, network-analysis eight, terrain-analysis eight, spatial-models eight, spatial-statistics seven, splat-analysis seven, dataframe-analysis six, regional-analysis six, workflow five, topology five, discrete-global-grids five, point-cloud-analysis four, density-and-interpolation two, movement two, proximity two and execution one. Neither field admits unknown. A family is a single owning label with optional cross-links. There is no parent/child hierarchy. Only **two** operators have secondary capability tags, from `rows.filter(x => x.tags.length)`.

**Coordinates and bounds.** Operator coordinate memberships are planar 157, grid 153, unspecified 148, topological 104, none 49, local-cartesian 33, spherical 32, mixed 15 and ellipsoidal four. The unspecified share is **25.0%**. Multiple coordinate models can be meaningful, but a list cannot distinguish interchangeable modes from simultaneous requirements. Output bound assigns one value per record: source-sized 199, fixed-sized 59, capacity-bounded 85, mixed 48, unspecified 202, none zero. **34.1%** are unspecified. Different output ports of one contributor can legitimately have different bounds.

**Tier, stability and availability.** Tier is scale 359, reference 32, unknown 202. The unknown share is **34.1%**. All 593 operators and 99 families are experimental under the November 20 decision. Family availability is 98 available and one opportunity, `advanced-spatial-models`, which has no operator. Availability, evidence status, stability and choice of execution route answer different questions. Their present separation is valuable.

**Forty-record check.** I selected `exportName.startsWith('GPUSplat')` plus the seven named controls and read the defining files from `exports.json`. I compared kinds, owning domain/stage, coordinate assumptions, bound and tier against the public source shape. Stability and opportunity status are editorial decisions, so their check was against the admission rule and family membership.

| Sample | What checking the source added |
|---|---|
| Frame, six image products | The shared local Cartesian scene is well supported. Frame builds an index. Coverage publishes opacity per pixel, contribution publishes values per splat, and depth variance has a conditional scene input. All six image products inherit `mixed`. See `gpu-splat-coverage.ts:57`, `gpu-splat-contribution.ts:177`, `gpu-splat-depth-variance.ts:207`. |
| Six geometry extraction, five geospatial products | The source distinguishes field sampling, fusion and mesh extraction, and distinguishes camera depth from survey elevation. The two-raster change detector is correctly tagged 2D. Depth unprojection has dense/compact alternatives. Mesh needs an isovalue and output capacity. These details determine the meaningful edges. See `gpu-splat-depth-to-point-cloud.ts:263`, `gpu-splat-to-mesh.ts:194`, `gpu-splat-change-detection.ts:531`. |
| Four scene preparation, six Gaussian analyses | Transform keeps scene alignment; voxel merge and simplify can change row identity. Source-sized is useful for the six Gaussian analyses. Their common `attributes` input does not identify a scene-aligned neighbor list or which distances are needed. See `gpu-splat-transform.ts:155`, `gpu-splat-voxel-merge.ts:247`, `gpu-splat-outlier-detection.ts:218`. |
| Five ray operations | All share local-space assumptions. `GPUSplatRayGrid` builds CSR cell lists, while the other four query them. LiDAR can generate a scan or take directions. The family assigns `analyze` to all five. See `gpu-splat-ray-grid.ts:156` and `gpu-splat-simulate-lidar.ts:213,242`. |
| Seven controls | HDBSCAN admits a temporal option alongside planar positions. Line graph consumes road CSR. Raster texture and fill-nodata support their coarse `surface → surface` labels while computing different quantities. Class breaks publishes edges and counts sized by classes. The fitting encoder publishes coordinate-aligned features and validity. DEM coregistration requires **two** aligned surfaces despite a single `surface` input tag. See `gpu-hierarchical-density-clustering.ts:208`, `gpu-network-line-graph.ts:175`, `gpu-raster-texture.ts:86`, `gpu-raster-fill-nodata.ts:76`, `gpu-class-breaks.ts:90`, `gpu-fitting-coordinate-encoder.ts:69`, `gpu-terrain-dem-coregistration.ts:57`. |

All 33 splat records say `scale`, have named limits and carry `contract: 'unaudited'`. Their cardinalities are six source-sized, one capacity-bounded and 26 mixed. The sample supports the intended family and experimental designation. Actual scalable performance for each operation is **UNVERIFIED**.

## Assessment

The catalog has a sound identity model, evidence of real consumer use and unusually good distinctions between an unknown status, an audited empty status and an available execution route. The work following the previous reviews materially improved it. Collapsing the coverage matrix, lens vocabulary and website topics into one taxonomy would lose information.

The central design problem is that several facts live at the wrong level. Family defaults become assertions about individual operations. Operation-wide kind sets stand in for named ports. Form facts are attached only if their owner happens to be a primary operator. Meanwhile, signatures and implementation limits are copied in detail without supplying the relation a caller needs to connect two results.

The highest-value change is small enough to verify: describe one producer/consumer chain down to port, quantity, mode, frame and companions. Use that description in both discovery and a consumer, then measure which handwritten facts can be removed. The current catalog should continue to serve broad discovery while that capability grows.

## Findings

### CAT-01 Kind overlap produces too many possible successors to guide composition

- **Dimension and weight.** Ontology · STRUCTURAL. **Who pays:** caller and downstream package.
- **Evidence.** `analysis-operator-kind-supplements.ts:157` creates the cross-product of each operator’s inputs and outputs. `:211` selects successors by `inputs.includes(outputKind)`. Across non-helper rows, `sum(a => count(b !== a && a.outputs.some(k => b.inputs.includes(k))))` yields **125,828 of 342,810** directed pairs. Coverage opacity and TSDF fusion are a concrete match under this rule. Fusion explicitly requires `depthKind === 'z'`. See `gpu-splat-coverage.ts:57` and `gpu-splat-tsdf-fusion.ts:263,288`.
- **Why it matters.** A person building a surface reconstruction can choose a visually plausible raster whose values are dimensionless opacity. Even a genuine range-depth raster needs conversion. The library documents paths as hints, but the website projects kinds into still broader display types and ranks by shared domain and types. It even adds `splats` to inputs for discovery across the entire family. Kepler correctly performs another admission step from bindings, dataset facts and engine availability. See `website/src/catalog/analysis-metadata.ts:92`, `website/src/catalog/index.ts:192,210`, `modules/kepler/src/descriptors/applicability.ts:3361`, `workflows/workflow-operations.ts:415`.
- **Proposal.** Add named ports and qualified compatibility for frame → depth → fusion. Return the matched ports, required companions and unresolved conditions. Keep the existing kind query for browsing. **M**, additive. The website can remove its display-type matching for this audited chain. Kepler retains transport and engine admission.
- **Known.** **KNOWN(R19-24, c10)**. The new evidence is the measured size of the candidate graph and a specific same-family, same-storage, wrong-quantity edge.

### CAT-02 Family defaults assert operator-specific contracts without operator-specific evidence

- **Dimension and weight.** Interface design · STRUCTURAL. **Who pays:** caller and contributor author.
- **Evidence.** `analysis-operator-catalog.ts:61` explicitly rejects copying family kinds, then copies `coordinateModels` and `outputBound` from the family. `spatial-analysis-operators.ts:1031` assigns historical operators `tier: 'scale'`. **243 of 261** historical rows have no overriding tier annotation. By contrast, **202** records from the other-entry construction path resolve to unknown tier. The two policies reflect insertion history. `entry-point-capabilities.ts:640` groups class breaks under source-sized classification. Its public `breaks`, `classCount` and optional `classCounts` are sized by maximum classes and one scalar. See `gpu-class-breaks.ts:90`.
- **Why it matters.** A caller inspecting class breaks for a million source rows gets the wrong allocation model from the nominal bound. A caller filtering on `scale` cannot distinguish inherited membership from an operator-specific assessment.
- **Proposal.** Keep family bounds as browsing summaries. Use an explicit unknown for operator claims until an operator or one of its ports supplies the fact. Track the evidence for a tier and put multi-route constraints on the routes. **M**. Correcting existing query results is behavior-breaking. Update the catalog specs, website inventory expectations and any filters that assume historic `scale`. Delete the unconditional historical tier and per-operator allocation inference.
- **Known.** **KNOWN(2026-11-17 CAT-04, c16)**. Unknown is implemented for many newer rows. The older default survives, and the class-breaks output provides a directly checkable counterexample to inherited cardinality.

### CAT-03 The splat family now justifies a sibling-descriptor pilot

- **Dimension and weight.** Implementation · SIGNIFICANT. **Who pays:** contributor author and maintainer.
- **Evidence.** Counting AST spans for `GPUSplat*` properties and `splat-*` capability objects gives **366** detail lines, **546** annotation lines, **75** kind-record lines and **137** capability lines. That is **1,124 lines across four files**, about **34 per operator**, before shared limit definitions, vocabulary additions and five question overrides in a fifth file. This measures today’s identifiable record spans, not a reconstructed commit diff. Compare `entry-point-operator-details.ts:1864`, `operator-annotations.ts:15`, `analysis-operator-kind-records.ts:745`, `entry-point-capabilities.ts:812`, and the implementation constant at `splat-limits.ts:45`.
- **Why it matters.** Adding a conditional scene input to depth variance can leave the catalog behind even when every class is registered. There is good verification worth preserving: `analysis-operator-catalog.node.spec.ts:357` inspects every splat output-status declaration and every listed named limit. It can verify the copied limit value. It does not establish that every relevant port condition or limit was listed.
- **Proposal.** Pilot one metadata-only sibling for the frame/depth/fusion chain. Reference shared literal limit declarations, derive signatures and status field names, and author scientific quantity, row identity, mode conditions and evidence beside the operation. Project the existing rows from those siblings. **M**, nonbreaking while public projections remain identical. Delete the corresponding central detail, kind and annotation entries as each migrates.
- **Known.** **KNOWN(2026-11-17 catalog report, Future §2; SPL-06)**. The earlier recommendation was deferred pending maintenance evidence. The new family supplies both a measured cost and an independent source check that can verify a pilot.

### CAT-04 Form relationships need an index that includes their targets as owners

- **Dimension and weight.** Ontology · STRUCTURAL. **Who pays:** caller and maintainer.
- **Evidence.** `recipe-operation-forms.ts:1122` declares the stages of `addRasterRegionGraphTiles`. It is a public function at `raster-region-tiles.ts:49` and a tiled variant at `operator-form-relationships.ts:173`. Its signature is reachable through that variant. Its **own stage declaration never joins**, because `analysis-operator-catalog.ts:138` enriches primary operators only. Subtracting primary identities from all four relationship tables’ owner keys finds exactly this owner.
- **Why it matters.** From `GPURasterRegionGraph`, a tool can discover the tiled form but cannot continue from that identity to the authored stage information. Meanwhile, the base form tables repeat **134 of 138** array signatures after removing a leading `export ` and **131 of 138** supported-input arrays verbatim. The comparison was `array.signature === contract.signature.replace(/^export /,'')` plus JSON equality of `supportedInputs`. Of 405 contracts, 194 report unknown option handling. Some known entries contain only “What differs from the GPU contributor:”. See `operation-form-contracts.ts:6`.
- **Proposal.** Index every qualified form target independently. Store typed edges for CPU/GPU forms, arrays, prepared inputs, tiled alternatives and recipe stages. Resolve the existing nested representation from that index. Generate signature text once. **M**, additive initially. Removing duplicate public signature fields later breaks consumers of `forms.arrays` and requires migrating reference-page and website extraction.
- **Known.** **KNOWN(FRM-14, CPU-05 / INT-03)** for form discoverability. The unreachable authored stage row and duplicate-text counts are new evidence.

### CAT-05 Stage, subject and user question need separate ownership

- **Dimension and weight.** Information architecture · SIGNIFICANT. **Who pays:** caller and downstream package.
- **Evidence.** `spatial-analysis-ontology.ts:62` defines subject domains alongside domains named for entry points. `analysis-operator-questions.ts:280,378` falls back from ordered regexes and family stages to subject defaults. Grouping the checked-in inventory by primary question puts **19 of 33** splat operators under `shape-of-the-surface`. The ray-grid builder inherits `analyze`, receives a `prepare-data` override, and is tagged `index` by the website author. Its class explicitly builds CSR cell lists. See `entry-point-capabilities.ts:921`, `analysis-operator-questions.ts:33`, `gpu-splat-ray-grid.ts:156`, `website/src/catalog/entries/splat-analysis.ts:3306`.
- **Why it matters.** A user browsing for indexes and one browsing for surface measurements are navigating different tasks. Neither should need to know that a subject domain was added to cover a new package. A future export rename can change a regex-derived question without changing the science.
- **Proposal.** Keep qualified package ownership, one primary capability and independent task/topic assignments. Author primary questions for the splat pilot and permit an operator to specialize its family stage. Derive secondary discovery suggestions separately. **S** for the pilot, **M** across the catalog. Ranking changes affect website filters and snapshots. The pilot removes special-case name overrides as explicit editorial assignments take their place.
- **Known.** **KNOWN(STD-13, DST-11)**. Qualified task search has improved. The splat builder shows a remaining conflict between implementation role, family stage and editorial task.

### CAT-06 Public identity is qualified; several authoring tables still depend on bare names

- **Dimension and weight.** API design · SIGNIFICANT. **Who pays:** maintainer and downstream package.
- **Evidence.** The sole repeated export name is `addVisibilityGraphRecipe`. Qualified lookup and Kepler discovery distinguish both records correctly. But **264 of 266** public annotations still use bare names, as do the 411 kind records and the question overrides. The resolver explicitly falls back to `OPERATOR_ANNOTATIONS[descriptor.exportName]`. See `resolve-operator-descriptor.ts:33`, `analysis-operator-kind-records.ts:65`, `analysis-operator-questions.ts:378` and `modules/kepler/src/analysis/catalog-qualified-entries.ts:37`.
- **Why it matters.** A second package can add an existing name with different inputs and inadvertently inherit the first package’s annotation. Current import identities also change on rename. The November 20 DBSCAN, HDBSCAN and pycnophylactic export names are present; the HDBSCAN lens scenario retains `gpu-spatial-analysis.hierarchical-density-clustering`, as decided. An import identity and a saved scenario ID already serve distinct lifetimes.
- **Proposal.** Scope authoring files by entry point so local names are unambiguous. Require qualified keys at aggregation and reject ambiguous supplements. **S–M**, nonbreaking for public callers. Migrate the metadata tables and their tests. Keep scenario IDs stable and introduce a durable method ID only where a persisted external reference needs one. Remove the bare annotation fallback after migration.
- **Known.** **KNOWN(2026-11-17 CAT-02, UCO-10, NAM-14)**. Public discovery followed the decision. The remaining exposure is inside authoring.

### CAT-07 Separate shared scientific advice from website-specific mappings

- **Dimension and weight.** Information architecture · SIGNIFICANT. **Who pays:** maintainer and downstream package.
- **Evidence.** The public all-entry catalog lives at `modules/analysis/package.json:34` under one family. Core `data-kind-vocabulary.ts:66` maps catalog kinds to website facets. Core `analysis-website-helper-kinds.ts:12` owns website helper exceptions, and `website/src/catalog/analysis-metadata.ts:42` adds another exception table. By contrast, the requirement evaluator and significance interpretation have genuine shared semantics. The roadmap records a provisional decision to keep vocabulary and rules in analysis, adapters in Kepler and UI in the host (`dev-docs/roadmap.md:388`).
- **Why it matters.** Changing how a website visitor finds a mesh should be a website change. Changing the interpretation of sampled or declared evidence should reach both the website and Kepler consistently.
- **Proposal.** Move website facet mappings and website-only helper exceptions into the website. Keep shared requirements, scientific defaults, result interpretation and provenance in an independently importable analysis-experience module. Organize the metadata behind a neutral catalog boundary within an allowed source directory. **M**. Physical moves are nonbreaking; retiring the present public import is breaking and requires migrating Kepler, website extraction, tests, scripts and docs together. Keep the already-executed ENT-10 parent-barrel decision.
- **Known.** **KNOWN(ENT-10, November 17 catalog Future §1)**. Splat discovery now requires consumer-specific projection even with a shared vocabulary. That identifies a concrete boundary without moving all analysis advice into a host.

## Ten operators across the five classifications

The table joins ontology capability/stage, literal coverage-matrix symbol references, the inventory docs slug followed through `docs/table-of-contents.json`, the lens pack’s `family` and scope/reduction, and website entry `useCases`. For the six splat entries, `lensScenarios` is empty. `SPL-15` independently records that the scenarios are pending. The source selections are `dev-docs/coverage-matrix.md:75,81,128,187,254`, `website/src/catalog/entries/splat-analysis.ts:11`, and the lens pack records at `statistics-clustering.ts:211`, `expansion.ts:8`, `coverage-expansion.ts:45` and `classification.ts:87`.

| Operator | Catalog family / stage | Coverage | Docs sidebar destination | Lens family / view | Website use |
|---|---|---|---|---|---|
| `GPUSplatFrame` | splat-frame / index | SPL.frame | Gaussian splat analysis | No scenario | index, transform |
| `GPUSplatCoverage` | splat-image-products / analyze | SPL.frame | Gaussian splat analysis | No scenario | measure |
| `GPUSplatChangeDetection` | splat-geospatial-products / analyze | SPL.survey | Gaussian splat analysis | No scenario | detect-change, measure |
| `GPUSplatToMesh` | splat-geometry-extraction / transform | SPL.geometry | Gaussian splat analysis | No scenario | transform |
| `GPUSplatRayGrid` | splat-ray-queries / analyze | SPL.rays | Gaussian splat analysis | No scenario | index |
| `GPUSplatSolarExposure` | splat-ray-queries / analyze | SPL.rays | Gaussian splat analysis | No scenario | measure |
| `GPURasterFillNoData` | raster-focal / transform | B-RS03 | Prepare surfaces and geometry | expansion / focal weighted mean | interpolate, transform |
| `GPURasterTexture` | raster-focal / transform | RS04 | Compare spectra and embeddings | texture / focal histogram | find-patterns, classify |
| `GPUClassBreaks` | dataframe-classification / transform | KG03 | Dataframe analysis | classification / global select | classify |
| `GPUHDBSCAN` | group-and-regional-analysis / analyze | B-PP01 | Analyze change over time | statistics / pairwise select | find-patterns |

These are **five views with different units of classification**. A coverage row compares a bounded method or mode to a reference. A lens describes an explanatory view. A sidebar orders a reading journey. A website use case reflects intent. The shared ontology should supply qualified identities, capabilities and computational relations. Each view can retain its own labels. For example, `SPL.frame` quite reasonably covers both the index builder and its image products, while a caller needs to distinguish the produced index from a measured image.

## Minimal schema and migration order

```ts
type ExportRef = Readonly<{package: GPUAnalysisPackage; exportName: string}>;

type Port = Readonly<{
  path: string;
  kind: DataKind;
  quantity?: string;
  rowDomain?: string;
  frameFrom?: string;
  requiredWhen?: Condition;
  companions?: readonly string[];
}>;

type Operator = Readonly<{
  identity: ExportRef;
  capability: CapabilityId;
  summary: string;
  stability: Stability;
  modes: readonly {
    id: string;
    inputs: readonly Port[];
    outputs: readonly Port[];
    limits?: readonly LimitRef[];
    planner?: ExportRef;
  }[];
  status: AuditedStatus | 'unknown';
  evidence: EvidenceRef;
}>;

type Relation = Readonly<{
  from: ExportRef;
  to: ExportRef;
  kind: 'cpu-form' | 'gpu-form' | 'array-form' | 'uses-preparation'
      | 'chunked-form' | 'tiled-form' | 'recipe-stage';
  when?: Condition;
  differences?: readonly string[];
}>;
```

`Condition` should initially cover the finite parameter choices needed by the pilot. Complex admission stays in source-owned planners. A capability record keeps its ID, title, primary stage, topics, availability and related IDs. Membership is derived. A question assignment, reference comparison, lens scenario and website entry each refer to the qualified export from their owning layer.

1. **Establish the baseline.** Preserve qualified export coverage, both historical collections and their order, unknown/empty distinctions and the frozen all-entry projection. Add an owner/target reconciliation for relationship tables. This requires no public API change.
2. **Migrate the depth chain.** Author the scientific port and mode facts beside frame, depth and fusion. Derive signatures, actual status fields and named source limits. Verify that coverage opacity is excluded, z-depth is admissible with matching companions, and a range-depth result explains the unmet condition.
3. **Give forms their own index.** Expose the tiled region-graph recipe’s stages. Generate existing nested form views from qualified edges and a single signature source. Do this before moving the public entry point.
4. **Move metadata by content.** Split `kepler-analysis-catalog.ts` into local association, cartogram and rate-mapping descriptors. File `spatiotemporal-review-catalog.ts` records with their methods, including movement, prediction and categorical statistics. Split `coverage-expansion-catalog.ts` by its capability IDs. File `reused-analysis-catalog.ts` facts with wide-numeric preparation and polygon-contiguity preparation. These are internal moves; public IDs can be migrated separately under STD-13.
5. **Move consumers one projection at a time.** Start with website successor recommendations. Preserve Kepler’s dataset, role and engine checks. Move website labels to the website. Decide the neutral public path before publication, then migrate imports and documentation together.

## Keep

- **Qualified identities and derived membership.** They distinguish the two visibility recipes and reconcile independently with public barrels. `analysis-operator-catalog.ts:182,194`.
- **Affirmative empty-status evidence and experimental admission.** Both prevent a missing audit from becoming a positive promise. `resolve-operator-descriptor.ts:35`, `freeze-catalog.ts:13`, `dev-docs/roadmap.md:118`.
- **Source-owned route metadata and independent checks.** The imports at `operator-routes.ts:5` show that a method can publish planning facts without constructing a contributor. The splat source-declaration check provides a practical acceptance test for migrating further facts.
- **The coverage matrix as an editorial comparison.** One implementation can support several reference functions or selected modes. Keep the qualifications and oracle evidence authored against those comparisons. `dev-docs/coverage-matrix.md:7`.

## Top five, in order

1. Publish named, mode-aware ports for the splat depth chain and use them in one successor query.
2. Stop inheriting operator allocation bounds and unaudited scale claims from registration history.
3. Move splat contract facts beside their implementations and derive the existing projection.
4. Index forms and recipe stages independently of primary operator membership.
5. Qualify internal joins and separate website discovery labels from scientific data kinds.

## Questions for the maintainer

1. Should a future “what can follow?” API promise a directly connectable port, or return candidates with explicit unmet conditions? The latter can handle partial coverage immediately.
2. Which references must survive a public export rename beyond the already-stable scenario IDs? That determines whether a durable method identifier earns its maintenance cost.
3. Is the publication boundary the right time to adopt `/catalog` and `/analysis-experience`? The descriptor and compatibility work can proceed independently of that decision.

## Appendix: defects noticed in passing

- `analysis-operator-kind-records.ts:755` omits `splat-scene` from `GPUSplatDepthVariance`. The constructor requires it exactly in `ray-maximum` mode, at `gpu-splat-depth-variance.ts:329`. The adjacent depth record already lists the scene kind.
- `entry-point-capabilities.ts:640` and `analysis-operator-catalog.ts:67` give `GPUClassBreaks` a source-sized output bound. Its declared destinations are class-sized edges, one class count and optional class-sized frequencies at `gpu-class-breaks.ts:90`.
- `fitting-kernel-catalog.ts:109` assigns a `summary` output to every fitting helper. `GPUFittingCoordinateEncoderOutput` exposes features and validity at `gpu-fitting-coordinate-encoder.ts:69`. No separate summary destination appears in that public output.