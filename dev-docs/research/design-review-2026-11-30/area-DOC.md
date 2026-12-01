# Area DOC: Documentation and governing documents

## What was read

I reviewed the working tree on disk. The two landing READMEs, the API landing page, sidebar, developer index and research index were read in full. I inventoried every API Markdown page and every package-local guide. I followed five reader journeys, scored 40 public producer classes across nine entries, and compared 20 of those classes against their source comments, catalog records and generated website inventory.

I read the catalog guide by following its argument from the introduction through lookup, stability, route constraints, output planning, reference targets and task selection. Its repeated table rows were parsed in full and read selectively. I sampled all 13 top-level developer documents, the changelog, the current agent instructions and the documentation generators and tests. For earlier decisions I used the November 17 and 19 indexes, the naming and Keep lists, the November 20 decisions, the coherence register, the first-run and documentation-structure reports, the developer-documents findings, and the luma.gl 10 optimal-use summary. The other dated research reports were outside the reading sample.

No file was changed. No network, compiler, build, test or gate was run. Runtime correctness, published-site rendering, external URL availability and current package or browser bundle size are **UNVERIFIED**. A “runnable example” below is a judgment about whether the printed program supplies its dependencies and exposes an observable result.

## Census

### Pages and navigation

`rg --files docs/api modules/analysis/docs -g '*.md'`, grouped by immediate parent, gives the following inventory. Sidebar counts come from recursively flattening `items` in `docs/table-of-contents.json` and comparing each string with the Markdown path after removing `docs/` and `.md`.

| Markdown location | Pages | Sidebar placement |
|---|---:|---|
| `docs/api/` directly | 14 | Five shared links, plus pages assigned to subject categories |
| `analysis-core/` | 1 | Analysis core has one destination, fitting kernels |
| `dataframe-analysis/` | 1 | Dataframe has four destinations including three top-level files |
| `gpu-network/` | 18 | Network has 18 |
| `gpu-raster/` | 23 | Raster has 23 |
| `gpu-spatial-analysis/` | 61 | Spatial has 62 including the top-level geometry refinement page |
| `gpu-terrain/` | 8 | Terrain has eight |
| **API total** | **126** | **126 distinct destinations, each present once** |
| `modules/analysis/docs/` | 10 | Short pointers to canonical guides, each 11–16 whitespace-delimited words |

The other sidebar categories are geospatial, point cloud and Gaussian splat analysis, each with one page, and computation records and views with two. The organizing principle is **data family first, task second**. “Route and measure access” and “Test spatial patterns” are good second-level labels. Five compatibility routes remain separately labeled. Older batch names survive in paths such as `expansion.md`. A newer data family can follow a different architecture altogether. Splat has the largest reference in the tree and occupies a single sidebar leaf. See `docs/table-of-contents.json:18`, `:67`, `:302` and `:334`.

Page kinds overlap. A family guide may be an operator reference, tutorial and recording collection on the same URL. Reproducible markers give a better account than treating each page as one kind:

- Five paths end in `/README.md`. Eight match `/(concepts|context|spatial-frames|movement-semantics|analysis-experience|operation-forms-and-cpu-twins)\.md$/`. One is explicitly named `cross-reference`. The package README also has a compatibility and import table, and the release guide owns the dependency contract.
- The project’s own heading register has 126 page keys, 62 with empty required-heading lists. Commands: `rg -c "^  '[^']+\.md':" modules/analysis/test/analysis-core/documented-page-headings.ts` and the same expression with ` \[\]` appended. This is a test classification. The dedicated coregionalization reference is in the empty group despite documenting a producer in detail. See `documented-page-headings.ts:4` and `:13`.
- Across the 126 pages, `^\{/\* parameters: ` matches 253 generated blocks on 45 pages. `^::lens\{` matches 1,537 recording directives on 55 pages. Fences matching `` ^```(ts|typescript)\s*$ `` occur 401 times on 84 pages. Counts use `readFileSync` per discovered Markdown file, counting both matches and files with a match. A recording, a checked fragment and a complete program are different deliverables.

### Page lengths

I counted `readFileSync(path,'utf8').trim().split(/\s+/).length` per API page, sorted ascending. This includes code, table delimiters, front matter and directives. Nearest-rank minimum, P10, P25, median, P75, P90 and maximum are **41, 573, 1,199, 1,922, 4,858, 13,643 and 38,170**. These figures measure the size of the source a maintainer owns, rather than reading time.

| Ten longest, relative to `docs/api/` | Words |
|---|---:|
| `splat-analysis.md` | 38,170 |
| `gpu-spatial-analysis/operators-statistics.md` | 38,132 |
| `gpu-dataframe-analysis.md` | 30,146 |
| `gpu-network/operators.md` | 23,532 |
| `gpu-terrain/operators.md` | 23,010 |
| `gpu-spatial-analysis/operators-regression.md` | 21,482 |
| `analysis-catalog.md` | 19,035 |
| `gpu-raster/operations-analysis.md` | 19,011 |
| `gpu-spatial-analysis/operators-lines.md` | 17,948 |
| `gpu-spatial-analysis/operators-geometry.md` | 17,873 |

### Reference coverage

Using the supplied `exports.json`, I deduplicated `kind === 'class'` by defining file and name, read the declaration text and selected class headers explicitly containing `implements … GPUCommandNodeProducer`. That gives **531 direct producer declarations**. I scanned Markdown headings outside fences, excluding Parameters headings and requiring a whole class-name token. **509/531** have such a heading somewhere. This syntactic census excludes inherited implementations lacking that explicit declaration. A heading in a recording section qualifies for this count.

For closer inspection I selected the following named public producers. Selection covers contrasting documentation styles and common workflows. It is purposive, so percentages describe this sample only. All names below have the `GPU` prefix.

| Entry | Sample |
|---|---|
| Spatial | HotSpotAnalysis, LocalMoran, PointDensity, PointInPolygonJoin, SpatialKMeans |
| Network | NetworkSnapping, NetworkReachability, NetworkServiceAreas, NetworkIsochrones, AlternativeRoutes |
| Terrain | TerrainDerivatives, TerrainViewshed, TerrainLineOfSight, TerrainHeightAboveDrainage, TerrainRGBDecode |
| Raster | RasterNDWI, RasterNBR, RasterFillNoData, RasterEmbeddingChange, RasterFillHoles |
| Dataframe | TimeWindowFilter, GroupStatistics, KeyLookup, ColumnProfile, CoregionalizationFit |
| Point cloud | PointCloudNeighborhoods, PointCloudGround, PointCloudStatisticalFilter, PointCloudHeight, PointCloudICP |
| Splat | SplatFrame, SplatCoverage, SplatDepth, SplatDepthToPointCloud, SplatSolarExposure |
| Geospatial | DatumGridTransform, PointBuffer |
| Core | AdamStep, FittingGradientSums, FittingCoordinateEncoder |

I extracted each class or grouped heading through the next heading of equal or lesser depth. I used the substantive destinations for alternative routes, nodata filling, binary hole filling, the spectral formulas and network snapping. I counted physical tables separately from prose or bullets. A runnable example had to exercise the named GPU producer using supplied inputs and expose a result. A CPU twin alone did not qualify.

| What the reader gets | Sample result |
|---|---:|
| Class named in a non-Parameters heading somewhere | 39/40 |
| Class named in the heading of the substantive destination inspected | 35/40 |
| Explicit constructor-props table at that destination | 5/40 |
| Explicit output table at that destination | 5/40 |
| Generated block for the class at that destination | 21/40 |
| TypeScript fence containing `new <Class>` there | 18/40 |
| Self-contained GPU example there | 0/40 |
| A concrete supported domain, limit or refusal condition | 39/40 |
| An explicit unit, measurement scale or spatial sampling unit for at least one quantity | 33/40 |

The first six rows use whole-token heading matches, `| Prop |` and `| Output |` table headers outside generated blocks, the class-specific Parameters marker, and `new <Class>\b` inside TypeScript fences. The last three are manual scores on those sections. For limits I credited such conditions as a permitted band configuration, connectivity, coordinate domain, finite range or capacity bound. The RGB decoder’s example tile alone earned no limit credit. For units I accepted a statement such as degrees, input XY units, cells of radius, dimensionless reflectance, standardized scores or a quantization step. I did not infer units for service areas, alternative routes, binary hole filling, column profile, ICP, Adam or gradient sums. This is a low bar for limits and units. It does not establish complete coverage for every port.

All five pairs of tables came from splat. Point-cloud pages often convey equivalent facts in labeled lists. The six-word heading “Reading retained routes” leads to a complete CPU example even though `GPUAlternativeRoutes` lacks a class-name heading. Conversely, the exact `GPURasterNBR` heading is a recording destination. The formula table is the better reference. See `docs/api/gpu-network/alternative-routes.md:76`, `docs/api/gpu-raster/spectral-indices.md:83` and `:231`.

## Assessment

The documentation is strongest at answering precise scientific questions. The distinction between a count per grid cell and an intensity per unit area, the treatment of islands in hot-spot inference, and the readable prefix of a truncated route result are all explained where a practitioner can use them. The package README names the real imports, the sidebar covers the tree, and the first computations provide expected values.

The main design problem is **which description the reader should trust for which fact**. A source comment, generated packer table, catalog summary, website inventory and worked reference each describe a different part of a producer. They have independent rules for naming outputs and choosing the destination. A reader can reach a valid page and still miss the applicable mode or allocation contract.

The highest-value change is to give each qualified producer one durable **human contract destination**, distinct from its file of evidence. Make the chooser, website and authoring instructions use it. Keep scientific interpretation in authored prose, publish mechanically extractable signatures from source, and indicate which runtime conditions have been audited. That would improve an existing body of documentation without waiting for broader API changes or full machine-readable planning coverage.

## Findings

### DOC-01 The website uses an evidence file as the reader’s reference destination

- **Dimension** Information architecture. **Weight** STRUCTURAL. **Who pays** Caller, downstream package.
- **Evidence** `docs/api/analysis-catalog.md:583` explicitly distinguishes prose targets from repository-relative `evidence.documentation`. Yet `website/scripts/extract-inventory.ts:561` prefers that evidence path when making `docsSlug`. The alternative-routes reference is `gpu-network/alternative-routes.md#alternative-routes` at `docs/api/analysis-catalog.md:698`. Its generated website destination is `api/gpu-network/expansion` at `website/src/catalog/generated/inventory.json:12425`. The splat catalog likewise defines one page-wide `SPLAT_DOCUMENTATION` at `entry-point-operator-details.ts:26`, although the solar-exposure contract is at `docs/api/splat-analysis.md:3542`.
- **Why it matters** A developer looking for the stopping budgets and `complete` guarantee of an alternative route gets a different destination depending on whether they start at the API catalog or the site inventory. Both destinations pass a file-existence check.
- **Proposal** Add a qualified `reference` field carrying the canonical page and fragment to the existing documentation metadata. Resolve it once for the catalog tables, Parameters owner and website destination. Keep evidence paths for provenance. Start with the alternative-routes case and the existing splat headings. **M, additive**. Migrate the website extractor, reference-target tests and navigation consumers. Delete the preference for an evidence file as a reader destination.
- **Known** KNOWN(c14, DST-09, DST-14). The Markdown catalog now has qualified prose targets. The current website extractor still selects a different field.

### DOC-02 The newer splat reference supplies the missing operator template, but examples need an explicit prerequisite

- **Dimension** Interface design. **Weight** SIGNIFICANT. **Who pays** Caller, contributor author.
- **Evidence** `docs/api/splat-analysis.md:184` starts with a question, explains coordinate and clipping semantics, then gives props, outputs, status, bounds, code and downstream uses. Its example declares the device, graph, scene, camera and output. `docs/api/pointcloud-analysis.md:403` provides props, outputs and limits in lists. `docs/api/gpu-terrain/operators.md:749` mostly describes one recorded decode. The 40-class results above distinguish these cases from the runnable point-density program at `docs/api/operation-forms-and-cpu-twins.md:327`.
- **Why it matters** Someone who copies a splat constructor into a new project can typecheck the example and still have no scene or writable destinations. Someone extending an existing graph can use that same fragment immediately. “Example” alone does not distinguish the readers.
- **Proposal** Apply the adopted c14 template first to the major destinations touched by current work. Label fragments “Add to an existing graph” with the required input and output owners. Link one executable family fixture for readers starting from arrays. Preserve compact lists where they communicate a short contract well. **M, nonbreaking**. Update family links and snippet fixtures. Delete repeated device setup where an executable shared fixture already supplies it.
- **Known** KNOWN(c13, c14, DST-10). The splat family now demonstrates the template’s value. Class-heading coverage improved, while constructor examples and runnable GPU programs remain distinct.

### DOC-03 Generated Parameters blocks are reliable evidence of a packer signature, with uneven evidence of meaning

- **Dimension** API design. **Weight** SIGNIFICANT. **Who pays** Caller, contributor author.
- **Evidence** `modules/analysis/test/analysis-core/doc-parameters.ts:21` defines the generated unit as a public packer. The generator uses qualified exports, explicit shared-port ownership and overloads. It also encodes special length rules in generator code at `:362`. `doc-parameters.node.spec.ts:82` checks the split between splat selection criteria and runtime settings. Across the 253 generated blocks, 109 of 999 field rows have a literal `-` description, spread across 27 blocks. I extracted marker pairs, selected rows beginning ``| ` `` and counted `/\| - \|$/`. For example, origin, cell size, radius and support bounds have blank descriptions at `docs/api/pointcloud-analysis.md:209`.
- **Why it matters** A caller can learn the type `{minimum, maximum}` and still have to search elsewhere for the coordinate frame. A reader looking for all constructor props can mistake a complete settings table for a complete producer reference.
- **Proposal** Render the title as “Runtime parameter buffer,” name its input port and link to the construction contract. Fill source field comments first for shared layouts whose blanks recur across producers. Keep manually pinned conditional lengths until the source exposes equivalent information. **S** for titles and shared fields, **M** to resolve the rest. **Nonbreaking for TypeScript**. Preserve existing fragments and update rendering assertions. Delete repeated explanations only once the generated field carries them.
- **Known** KNOWN(c14, November 17 documentation inventory). The old inference from internal packer imports has been addressed. Blank descriptions and the distinction between construction and runtime settings remain visible in today’s output. Generator freshness was not tested.

### DOC-04 Comparing 20 operators reveals where deriving a summary helps and where it propagates an omission

- **Dimension** Ontology. **Weight** STRUCTURAL. **Who pays** Caller, downstream package, maintainer.
- **Evidence** The comparison below uses the public class declaration and preceding TSDoc, the API section, and `gpu-spatial-analysis/ontology/all-entry-points/entry-point-operator-details.ts`, abbreviated **details**. I checked named limit annotations in `operator-annotations.ts` and joined `website/src/catalog/generated/inventory.json` by symbol and entry. Line numbers in the table are **class declaration / API page / details record**, in the family files named by the class and the Census above.

| Producer | Lines | Agreement or difference affecting interpretation |
|---|---|---|
| SplatFrame | 169 / 184 / 1933 | Projection and ordered tiles agree. The page gives record stride and terminal offset. |
| SplatCoverage | 122 / 292 / 1864 | Opacity, transmittance, alpha sum and count agree. The page gives the walk cutoff and optional validity. |
| SplatDepth | 235 / 380 / 1893 | Four depth products agree. The catalog retains the camera-z/range distinction. |
| SplatDepthToPointCloud | 263 / 896 / 1903 | Camera-z, fixed/compact rows and inherited loss agree. The page explains how to size and read the result. |
| SplatSolarExposure | 190 / 3542 / 2078 | Weighted transmission agrees. The page ties the output unit to the supplied schedule weights. |
| PointCloudGround | 156 / 443 / 1739 | Square-window PMF agrees. The page gives the mask, classifications, status and bounds on both radii and number of stages. |
| PointCloudHeight | 148 / 403 / 1770 | The catalog says “using the containing terrain cell.” The public API offers bilinear and IDW interpolation, including radius and power limits. |
| PointCloudICP | 285 / 528 / 1778 | The TSDoc opening and catalog describe point-to-point ICP. The public `metric` also accepts point-to-plane. The page distinguishes the two and gives transform/history outputs. |
| TerrainRGBDecode | 144 / 749 / 553 | Source and catalog cover Terrarium and Mapbox, heights and validity. The class heading illustrates the Terrarium case. |
| TerrainViewshed | 345 / 348 / 666 | Single-observer visibility agrees. The source explains classification precedence and the API gives the observer and radius units. |
| TerrainHeightAboveDrainage | 196 / 7 / 507 | D8 and fractional HAND agree. The guide specifies unresolved cells, convergence and binding costs. |
| NetworkSnapping | 207 / 1072 / 72 | Nearest edge agrees. The guide adds tie choice, fraction, endpoint costs and constraints on candidate search. |
| NetworkReachability | 303 / 23 / 107 | Source and catalog both identify bands, predecessors and convergence. The guide supplies the frontier allocation bound. |
| AlternativeRoutes | 98 / 1 / 135 | All describe bounded simple edge paths. The limit annotation still says it searches “all simple paths with private state.” Source and guide describe a storage-buffer heap and stopping at the requested destinations. |
| CoregionalizationFit | 75 / 1 / 1620 | PSD-constrained fitting agrees. The source identifies the 256-lag GPU route, and the guide distinguishes the CPU route and result matrices. |
| TimeWindowFilter | 204 / 189 / 1563 | Temporal selection agrees. The source and guide make the compact source rows, optional caller IDs and readable count explicit. |
| RasterNDWI | 34 / 83 / 856 | Both formulas agree. The guide supplies named bands, method and dimensionless output. |
| RasterNBR | 20 / 83 / 863 | Ratio and SWIR2 agree. The family guide also specifies a caller-owned validity destination. |
| DatumGridTransform | 146 / 26 / 2175 | Ordered grids and bounded inversion agree. The API identifies status, optional low words and tolerance in degrees. |
| PointBuffer | 125 / 145 / 2183 | Circle construction agrees. The page says the returned vertices are offsets and spells out planar and geographic units. |

All 20 names resolve across the compared descriptions. Purpose agreement is stronger than agreement on supported modes, reasons for limits or output representation. The website inventory has `outputs: []` for PointBuffer, RasterNBR and RasterNDWI, although their public guides identify writable results. The extractor defines this property as resolved fields of `output`/`outputs` or a function return. It is a narrower concept than “does the operator produce data?” See `website/scripts/extract-inventory.ts:62` and `website/src/catalog/generated/inventory.json:42620`, `:52079` and `:52183`. The dedicated output planner currently lists only OLS and LineChunk. Its fallback explicitly returns `declaration: 'absent'`. See `operator-output-declarations.ts:12` and `:25`.

- **Why it matters** A tool selecting ICP by summary can miss a supported metric. A tool using the website’s empty array as an output contract can omit the result of a spectral index. Repeating the TSDoc opening across surfaces makes an incomplete opening more consequential.
- **Proposal** Correct the height and ICP summaries and the alternative-routes limit rationale first. Source declarations should own signature and named ports. The qualified catalog should own discovery, modes, evidence and audited planning coverage. Authored prose should own interpretation, examples and comparisons. Distinguish unextracted output fields from a verified empty result in the website data. **S** for the corrections, **M** for the data distinction. **No library-call break**. Migrate the website extractor and consumers of its JSON together. Delete hand-copied summaries where the reviewed source opening covers the modes.
- **Known** KNOWN(R19-24, c14). The new evidence is the current cross-surface comparison, particularly the stale search-state rationale at `operator-annotations.ts:1106` and the three empty website inventories. Full planner coverage remains the existing roadmap decision.

### DOC-05 The landing page and catalog serve five readers in different orders

- **Dimension** Information architecture. **Weight** SIGNIFICANT. **Who pays** Caller, contributor author, downstream package.
- **Evidence and journeys**

| Reader | Pages in order | Where the journey stops |
|---|---|---|
| GIS analyst familiar with PySAL | Root README → API chooser → spatial cross-reference → `esda.G_Local` → spatial statistics or hot-spot recipe | The lookup distinguishes analytic scores and permutation probabilities. The end-to-end map row at `gpu-spatial-analysis-cross-reference.md:131` names the recipe without a direct link there. `recipes.md:439` explains study geometry, zero-count cells and the legend. The remaining jump is from the analyst’s feature table to allocated views and back to map features. The end-to-end facade is already scheduled after alpha under R19-20. |
| deck.gl developer seeking a density surface | Root README → point-density first run → density reference → Deck-owned device | The first run produces `[2,0,1,1]`. `operators-density.md:39` distinguishes count per cell from intensity per unit area and directs the latter to kernel density. The device-borrowing example lives at `docs/api/README.md:139`. A direct “binned count or KDE?” link at the first result would help the developer choose before wiring the grid into a layer. |
| Dependency evaluator | Package README → installation contract → release qualification → catalog stability | `modules/analysis/README.md:23` gives the required peers, including Arrow. `dev-docs/release-package.md:66` gives dated, partial qualification. `docs/api/analysis-catalog.md:176` says all records are experimental. The package’s breadth, actual stability, qualification and footprint cannot be read together. The tarball byte length belongs to a specific staged artifact. Browser import cost is a separate, unmeasured question here. |
| Contributor author | `AGENTS.md` → contributor contract → coregionalization walkthrough → source, catalog, docs and audits | The previously missing walkthrough links now exist. The walkthrough gives concrete stops, including catalog assembly at `dev-docs/authoring-walkthrough.md:176` and parameter generation at `:252`. The author must still disentangle mandatory invariants, one contributor’s example, and checker internals to learn which edits another family needs. |
| Tool seeking an operator description | API chooser → analysis catalog → ontology import → qualified lookup → forms, routes and `describeOutputs` | The catalog handles same-name identities and distinguishes unknown facts. `docs/api/analysis-catalog.md:410` shows a usable import. A tool must get through Kepler transport rules beginning at line 16 before the catalog itself at line 116. It must also distinguish discovery, constructor fields and executable output planning to act safely on the result. |

The closest package-wide model is distributed across `operation-forms-and-cpu-twins.md:6`, `gpu-spatial-analysis/concepts.md:58`, `:68`, and the landing page’s concluding conventions. The glossary linked at `docs/api/README.md:496` is upstream. It does not provide one local reading order for graph, view, contributor, port, status, context, recipe and operation form. The catalog page combines host admission, catalog schema, source-audit evidence, class targets, a spatial export index and family choosers. `rg -n '^##' docs/api/analysis-catalog.md` shows those transitions at lines 116, 581, 958 and 1313.

- **Why it matters** The novice needing “who allocates, who submits, what can I read?” meets an allocation helper before a short explanation of the model. The tool author meets host-specific numeric-input grammar before the catalog import.
- **Proposal** Put a short model and vocabulary beside the two first computations. Lead the catalog guide with one qualified lookup, field meanings and coverage states. Move binding-specific admission to its consumer documentation with a link back. Keep the worked lifecycle and Arrow edge cases as directly linked guides. **M, nonbreaking**. Migrate sidebar, README, heading-based fixture and consumer links, preserving existing anchors. Delete the duplicate descriptions of entry ownership.
- **Known** KNOWN(c13, c14, R19-20). The first computations, early family chooser and task-grouped sidebar have landed. The outstanding information-design problem is which audience owns the next page.

### DOC-06 A contributor contract can fit in 60 lines if checker mechanics have a different owner

- **Dimension** Information architecture. **Weight** SIGNIFICANT. **Who pays** Contributor author, maintainer.
- **Evidence** `dev-docs/contributor-contract.md:3` still gives November 9 as its status date. Lines 22–40 explain directory resolution, wildcard targets and source suffixes. Lines 58–79 explain checker traversal and numeric citations. Current splat directory placement is already in the same document at line 30. In `AGENTS.md`, setup and gate mechanisms start at line 3 and the upstream architecture begins at line 174. The same heap and disk constraints also appear in the release and testing material.
- **Rule count** `rg -c '^## [0-9]+\.' dev-docs/contributor-contract.md` gives **14 sections** and `rg -c '^- '` gives **68 top-level rule bullets**. Some bullets contain multiple obligations. For a reproducible sentence proxy, I split on paragraphs and bullet starts, omitted headings and table paragraphs, replaced internal newlines with spaces, and used `Intl.Segmenter('en',{granularity:'sentence'})`. Of **202** segments, **18** match `checker|baseline|allowances?|audit|inventory|fingerprint|scripts?/|exit 2|--check-stale|--update-baseline` at word boundaries, **nine** mention exactly one distinct class name from the lead’s public-class inventory, and **26** satisfy either condition. These are text indicators, not a claim that every matching sentence should be removed.
- **Why it matters** An author choosing how to validate a bounded kernel needs the enforceable design rule immediately. The distinction between a supported wildcard export suffix and checker exit code 2 can be consulted when changing the checker.
- **Proposal** Budget the 60-line contract approximately as follows: six lines for scope, imports and worked example; ten for producer/recipe shape and ownership; ten for compile-time shape, runtime values, context and validation; ten for candidate selection, parallelism and budgets; ten for output identity, live ranges, validity and inherited loss; eight for forms, numerics and independent evidence; six for public export, catalog entry, reference and links. Keep the detailed domain rules as linked normative sections. Move checker resolution and allowances to `script-gates.md`, one-class examples to the walkthrough, and dated investigations to research. **M, no caller break**. Update tests that intentionally inspect prose, plus author and agent links. Delete duplicated gate instructions only after their operating guide owns them.
- **Known** KNOWN(ROAD-115, DOC-09). The worked example is now linked. The newer tier, release and splat material makes the difference between design policy and operational mechanics more pronounced.

### DOC-07 The research index works as an archive, but new decisions can bypass it

- **Dimension** Information architecture. **Weight** LOCAL. **Who pays** Maintainer.
- **Evidence** Enumerating immediate directories under `dev-docs/research` gives **22 dated directories plus `evidence`**. Comparing their names with literal `./<directory>/` links in `dev-docs/research/README.md` finds two missing: `splat-analysis-2026-11-27` and `test-infrastructure-2026-11-20`. Both are linked from `dev-docs/roadmap.md:125` and `:142`. The roadmap records the iteration-versus-merge decision and the splat products and remaining limitations. Detailed frozen interfaces, experiments and design definitions still require the dated source.
- **Why it matters** Starting from “what studies exist?” misses two of the most relevant bodies of work. Starting at the roadmap answers “what was adopted?” reasonably well. Those are distinct reader needs.
- **Proposal** Add the two directory rows with the maintained documents they feed. Compare the index against immediate dated directories in the existing documentation inventory. Keep the retention distinctions at `dev-docs/README.md:29`, especially for executable fixtures. **S, nonbreaking**. No files need moving or deleting.
- **Known** KNOWN(DOC-10, ROAD-108). The retention policy is now explicit. The two omissions postdate the November 19 review. The roadmap split remains deferred under R19-25.

### DOC-08 The unreleased changelog has a real migration audience, but review dates make it hard to use

- **Dimension** Information architecture. **Weight** SIGNIFICANT. **Who pays** Downstream package, maintainer.
- **Evidence** `wc -l CHANGELOG.md` gives **773**. `rg -c '^- ' CHANGELOG.md` gives **166** top-level bullets. `rg -n '^#' CHANGELOG.md` places breaking changes under November 17, November 20 and November 19 at lines 178, 418 and 478. The opening already mixes caller-visible changes, checker behavior and internal implementation work. The intermediate node-ID change is legitimately caller-visible because a caller may name a node in `dependsOn`.
- **Why it matters** The existing consumers are workspace packages, examples and developers following a checkout. Someone updating a network caller knows the import or result field they used. They need the old spelling, replacement and changed behavior without first identifying the review wave.
- **Proposal** Keep one unreleased section grouped by public entry and caller action. Use old → new mappings for breaking changes, followed by behavioral changes and additions. Preserve internal changes that affect observable node identities, layout or semantics. Link qualification and tooling history to their existing owners. **M, nonbreaking**. Migrate prose checks and historical links together. Delete repeated descriptions of ordinary internal refactors from the release narrative.
- **Known** KNOWN(ROAD-114). The November 20 migrations and luma.gl 10 adoption now share the same unreleased section. The unpublished state makes a concise workspace migration guide valuable today.

## Governing-document map

Lengths are physical lines from `wc -l AGENTS.md README.md modules/analysis/README.md CHANGELOG.md dev-docs/*.md`. The root README is 100 lines and the package README is 74.

| Document | Lines | Job and boundary |
|---|---:|---|
| `AGENTS.md` | 236 | Entry instructions and repo policy. Gate mechanics dominate the first part and overlap the operating guides. |
| `dev-docs/README.md` | 42 | Good maintained-document index and retention policy. Its rule to keep current facts is a useful editorial standard. |
| `contributor-contract.md` | 214 | Normative API and implementation obligations, mixed with checker algorithms and named examples. |
| `authoring-walkthrough.md` | 339 | Worked contributor from layout through verification. Concrete class detail belongs here. |
| `roadmap.md` | 625 | Open work, decisions, constraints and pass log. The high-priority index helps. Dates and implemented rows coexist with assignable work. |
| `script-gates.md` | 282 | Mechanism and failure behavior of script gates. Natural home for baseline and export-resolution detail. |
| `testing-gates.md` | 291 | Test evidence, numerical qualification and tier selection. Historical failure evidence begins at line 206. |
| `release-package.md` | 457 | Peer and qualification contract, artifact promotion, plus a compiler measurement experiment beginning at line 210. Consumers need the first subject; maintainers need the other two. |
| `coverage-matrix.md` | 281 | Capability lookup, import ownership, exclusions and follow-up. Overlaps public discovery where an entry and function are repeated. |
| `regression-loop-inventory.md` | 121 | Worked classifications and limits of the serial-loop heuristic. Correct home for that evidence. |
| `upstream-first-plan.md` | 62 | Dependency policy followed by completed split phases and shared-helper outcomes. |
| `upstream-first-recording.md` | 247 | Recording provenance, available upstream facts and gaps. Overlaps the public computation-record guide where it explains observable fields. |
| `upstream-workarounds.md` | 650 | Current capability register, upgrade procedure and historical measurements. Its table structure is consumed by the website. |
| `upstream-proposals.md` | 1,524 | Request disposition, reproductions and evidence. The summary is the decision surface; dated investigations support it. |

## Target structure and generation relationships

This is a target for document responsibilities. Preserve existing URL and fragment contracts through aliases or compatibility pages. Keep one roadmap under the accepted R19-25 decision.

```text
docs/
  api/README.md                         Choose a task, evaluate the package, or run the first computation
  api/package.md                        Version, peers, breadth, experimental status, dated qualification and available footprint
  api/model.md                          Graph, view, contributor, port, status, context, recipe and execution form
  api/operation-forms-and-cpu-twins.md   Choose a form and run the existing CPU example
  api/first-gpu-computation.md           Point density from inputs to readback, including the borrowed-device route
  api/arrow-interchange.md               Arrow validity, dictionaries, chunking and unusual field names
  api/analysis-catalog.md                Qualified lookup, task search, evidence states and planning coverage
  api/gpu-spatial-analysis-cross-reference.md  Familiar tool and method to qualified operation and mode
  api/<family>/README.md                 Family chooser and public import
  api/<family>/<task>.md                 Scientific choice, conventions and end-to-end composition
  api/<family>/<reference>.md            Canonical producer or closely related group, with stable anchors
  api/computation-record.md              Public recording, ownership and interpretation contract
  api/computation-views.md               Consuming and displaying records
  table-of-contents.json                 Ordered navigation derived from canonical pages and curated task groups
dev-docs/
  README.md                              Maintained-document index and retention policy
  contributor-contract.md                Short normative authoring contract and links to detailed obligations
  authoring-walkthrough.md                One real contributor, from public design through evidence
  script-gates.md                        Checker mechanics, baseline exceptions and recovery
  testing-gates.md                       Test selection, numeric evidence and qualification criteria
  release-package.md                     Release, verification, promotion and rollback procedure
  coverage-matrix.md                     Maintained capability dispositions and intentional gaps
  regression-loop-inventory.md           Representative loop classifications and evidence
  upstream-first-plan.md                 Public dependency and ownership policy
  upstream-first-recording.md            Recording provenance and upstream integration details
  upstream-workarounds.md                Current workaround register and upgrade procedure
  upstream-proposals.md                  Upstream requests, status and linked reproductions
  roadmap.md                             Single maintained work and decision register
  research/README.md                     Inventory of studies and the maintained decisions each feeds
  research/<date-and-topic>/README.md     Revision, method, findings, evidence and disposition
```

Write **signature, field descriptions and packer layout** at the declarations. Derive reference tables and website signature data from those declarations. Write **qualified identity, execution-form relationships, audit state and canonical reference** once in catalog or documentation metadata. Derive navigation targets, task lookup and website links from those records. Keep **method selection, formula interpretation, meaningful fixtures and scientific comparisons** in authored pages. Show tested example source wherever the same example is printed. Derive **version, peers and archive size** from the manifest and identified release artifact. Keep qualification tied to its dated evidence. Neither a source file count nor archive size establishes browser bundle cost.

## Keep

- **The first computations with independently understandable results.** The point-density fixture states its grid, out-of-bounds point, expected counts and overflow flag before the code. `docs/api/operation-forms-and-cpu-twins.md:327`.
- **Qualified identity and explicit unknowns.** Same-name visibility recipes remain distinguishable, and an absent layout declaration has its own meaning. `docs/api/analysis-catalog.md:141` and `:448`.
- **The tool cross-reference and scientific caveats.** The distinctions between Gi and Gi*, analytic and permutation inference, and binned count and kernel density are exactly what a practitioner needs. `gpu-spatial-analysis-cross-reference.md:120`, `operators-statistics.md:298` and `operators-density.md:39`.
- **The short package-local pointers, complete sidebar inventory and existing URLs.** The package README gives the true family subpaths and explicitly identifies the root as the recorder alias. Documentation can improve discovery while preserving that prior Keep decision. `modules/analysis/README.md:35`.

## Top five, in order

1. **DOC-01** Make every reader-facing surface resolve the same qualified contract destination.
2. **DOC-04** Correct the demonstrated semantic drift and distinguish missing output extraction from a verified empty result.
3. **DOC-05** Give newcomers a short model and tool authors a direct catalog entry.
4. **DOC-03** Identify runtime packer tables clearly and fill the shared field descriptions that recur.
5. **DOC-06** Separate the contributor’s enforceable obligations from checker operation.

## Questions for the maintainer

1. Which field must downstream tools treat as authoritative for human documentation: a stable page and fragment, or a qualified reference identifier resolved to that destination?
2. For the first alpha, which footprint belongs on the evaluation page: checked tarball bytes alone, or also a reproducible consumer bundle for a named entry and bundler configuration?
3. Which detailed authoring rules should remain individually normative when the short contract links out, particularly the domain-specific statistical status rules?

## Appendix: defects noticed in passing

No numerical-result defect was investigated. The conflicting alternative-routes search rationale, incomplete point-cloud mode summaries and empty website output inventories are documentation or metadata findings reported in DOC-04.