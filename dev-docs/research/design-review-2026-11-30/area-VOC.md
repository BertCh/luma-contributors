# Area VOC: Domain vocabulary and concept model

## What was read

I reviewed the working tree, including the unpublished splat family. I read the supplied export inventory in full and indexed the declarations in all **2,184 TypeScript source files** with `ts.createSourceFile`. The census below distinguishes an exported spelling, a class constructor field, and a field inside an output object. Those give substantially different pictures of the library.

I read the November 20 rename decisions and sampled the contributor contract, authoring walkthrough, roadmap, November 17 naming standard and Keep list, November 19 synthesis and convention register, and November 29 upstream review. I concentrated on c01, c02, c04, c10, c16, and the points and trajectories reports. I traced selected declarations into implementations and consumers, particularly splat clustering, depth products, voxel meshing, point-cloud neighborhoods, geometry preparation, staypoints, and record capture. The complete bodies of the other operators were **not read**. The documentation word census covers all **126 Markdown files under `docs/api`**, including code blocks and generated markers.

No files were written, no network was used, and no compiler, tests, or gates were run. Comparisons with outside libraries below describe the mappings documented in this checkout. Independent verification against current external specifications is **UNVERIFIED**.

Source paths below are relative to `modules/analysis/src`. `Splat/` means `splat-analysis/operations/`, `Spatial/` means `gpu-spatial-analysis/`, and `Experience/` means `gpu-spatial-analysis/ontology/analysis-experience/`.

## Census

### Classes and functions

The lead's **540** is an entry-point count of `GPU*` classes after removing `*Operation`. There are **536 distinct defining classes** in that population. The root repeats the four recorder classes. A further **130 distinct `GPU*Operation` classes** belong to the execution-form vocabulary. Treating all `GPU*` names as analytical methods would count the same calculation again and would classify a snapshot arena as an analysis. The root and `./computation-record` each have the same **97** exports. `index.ts:5` forwards the recorder barrel.

| What principally identifies the class | Distinct classes | Entry occurrences | Examples |
|---|---:|---:|---|
| Named method, model, or statistic | 122 | 122 | `GPUDBSCAN`, `GPULocalMoran`, `GPUGeographicallyWeightedRegression` |
| Data and action, including conversions | 124 | 124 | `GPULineSimplification`, `GPURasterReprojection`, `GPUSplatToPointCloud` |
| Analytical task | 45 | 45 | `GPUSplatClustering`, `GPUNetworkFacilityOptimization` |
| Result or mathematical object | 235 | 236 | `GPUGeographicDistribution`, `GPUTransitionMatrix`, `GPUSplatDepth` |
| Tool or execution role | 10 | 13 | `GPUComputationRecorder`, `GPUSnapshotArena`, `GPUParameterBuffer` |

This is a classification of the **name**. A class can produce a result using a named method without naming that method. I counted `GPUGeographicDistribution` as a result because it offers mean centers, median centers, standard distances, and ellipses. Calling the whole class “Weiszfeld” would describe just its median calculation. `GPUSpatialClustering`, suggested in the brief as a task-name example, is no longer exported. Its defining file exports `GPUDBSCAN`. See `Spatial/geographic-distribution/gpu-geographic-distribution.ts:143` and `Spatial/spatial-clustering/gpu-spatial-clustering.ts:262`.

The last lexical token gives **336 different heads**. The most frequent are `Statistics` 13, `Regression` 11, `Test` 10, `Density` 8, `Filter` and `Likelihood` 6 each, and `Mask` and `Transform` 5 each. `Flow`, `Geometry`, `Hull`, `Join`, `Overlay`, `Profile`, `Regions`, `Validation`, and `Weights` occur 4 times each. There are 26 heads used three times, 65 used twice, and 228 used once. A token is a retrieval aid, not necessarily the mathematical head of a compound such as *ordinary least squares*.

| Modifier | Anywhere / leading | Meaning in the reviewed names |
|---|---:|---|
| `Spatial` | 39 / 32 | Sometimes essential, as in a spatial lag model. Sometimes identifies the feature space, as in spatial k-means versus raster-embedding k-means. Weak as a general family label. |
| `Local`, `Global` | 16 / 12, 2 / 2 | Statistical scope in local Moran and global permutation tests. `LocalFrameProjection` instead uses *local* for a coordinate frame. |
| `Network`, `Raster`, `Terrain` | 32 / 31, 73 / 72, 33 / 33 | Usually constrain the support, topology, or input representation. `TerrainStreamNetwork` names an output. |
| `Splat` | 33 / 33 | Consistently identifies the owning product family. It does not consistently identify an input. |
| `Chunked`, `Prepared` | 4 / 4, 1 / 0 | Partitioned storage in the spatial-weights classes. Reusable index state in `GPUSpatialJoinPrepared`. |
| `Resident`, `Exact` | 0 / 0, 0 / 0 | Neither is a token in this class population. They describe ports, routes, or guarantees elsewhere. |

**KNOWN(c16, SCL-16).** `GPUChunkedSpatialWeightsValidation` now explicitly subclasses the whole/chunked implementation and documents equivalence. Chunked algebra still has a different supported operation set. The four names do not justify a blanket merge. See `Spatial/spatial-weights/gpu-chunked-spatial-weights-validation.ts:25` and `dev-docs/roadmap.md:66`.

Across **1,136** distinct function declarations, the following verbs have identifiable contracts.

| Family | Count | What a caller can infer |
|---|---:|---|
| `add*Recipe` | 45 | Declares composed work on a graph. The entire `add*` population is 51. |
| `compute*OnCPU` | 138 | Host calculation callable without a graph. There are 142 `compute*` functions overall. |
| `prepare*` | 12 | Adapts input to an analytical layout. The result type establishes ownership, identity, and diagnostics. |
| `create*` | 32 | Constructs something. The result may be metadata, a kernel annotation, or a resource. |
| `get*` | 577 | Includes queries, derived calculations, factories, and the **247** `getGPU*ParameterValues` packers. The packer suffix carries more information than the verb. |
| `resolve*`, `describe*` | 14, 5 | Resolve generally chooses or validates an interpretation. Describe produces inspectable metadata. |
| `decode*`, `unpack*`, `read*` | 91, 2, 6 | Decode and unpack generally interpret an existing representation. Read spans host decoding, device readback, and WGSL generation. |

For example, a staypoint packer writes and returns an optional caller destination, a splat camera getter constructs a camera, and a recorder descriptor inspects a graph. These are distinguishable using the whole names. Renaming hundreds of packers around their first verb would buy little. See `Spatial/trajectory-staypoints/gpu-trajectory-staypoints.ts:115`, `Splat/splat-camera.ts:399`, and `computation-record/describe-command-graph.ts:114`.

**KNOWN(ERG-09).** `readPointCloudAttribute` and `writePointCloudAttribute` still generate shader text. Their comments and tests now demonstrate that contract. An author-facing “WGSL expressions” heading is an S, nonbreaking clarification. See `pointcloud-analysis/operations/pointcloud-attribute.ts:55` and `modules/analysis/test/gpu-pointcloud/pointcloud-attribute-wgsl.node.spec.ts:123`.

The lead's **1,544** capital constants is reproducible after deduplicating defining exports and excluding names containing `WGSL`. Including those names gives **1,549**. The spatial entry has **3,056** names. The splat entry has **164** capital constants under the lead's convention. A constant naming a status bit is part of the result vocabulary. Its capitalization alone says little about whether it belongs in the API.

### Data glossary and ranked conflicts

`E/P/O` counts exported declarations, direct class–prop pairs, and class–output-field pairs containing the singular or plural token. A name counts once per column occurrence. `O` expands the members of a constructor's `output` or `outputs` object one level. A zero does not rule out the term inside a nested port, a function argument, or documentation. In particular, multipart types exist even though `Multipart` is not the token `Part`.

The scan found **6,378 entry occurrences**, **6,263 defining file/name pairs**, and **6,262 distinct spellings**. It recovered **8,485 class–prop pairs**, **1,449 distinct prop spellings**, and **3,509 class–output-field pairs** across 798 exported classes. The two classes without recovered prop fields are `AnalysisGeographicExtentAccumulator` and `FlowFieldViewportTracker`.

The numbered entries rank the **twenty distinctions most likely to mislead a caller**, starting with those that affect how much memory can be read or which entity a value identifies. The last column gives the proposed spelling or the existing field that teaches the distinction. A dash means retain the term.

| Term | E/P/O | One meaning to teach | Name or distinction |
|---|---:|---|---|
| Row | 109/206/82 | Ordinal in a stated table | **2.** `pairRows` → `sceneRows` where values index a splat scene. |
| Feature | 35/78/24 | One logical geometry-bearing observation | `featureOffsets` can group several polygons or lines. |
| Element | 4/0/0 | One value in a declared storage representation | State scalar versus vector in layouts. |
| Item | 0/0/0 | Unspecified collection member | Prefer the counted entity in new fields. |
| Point | 334/28/29 | A zero-dimensional geometric observation | A point feature can require more than a coordinate view. |
| Position | 29/239/98 | Coordinate tuple locating an observation | **16.** `positions` holds Gaussian centers, fixes, or vertices according to the port. Preserve that role in adapters. |
| Coordinate | 17/6/1 | One component in a coordinate frame | Keep frame and axis order with the tuple. |
| Vertex | 26/69/21 | Position incident to a geometric primitive | `positions` in mesh output has three vertex rows per triangle. |
| Node | 37/70/20 | Vertex of a specified graph | **17.** Qualify network node versus command node in diagrams and errors. |
| Edge | 48/75/81 | Connection between two vertices | State the graph and direction. |
| Link | 0/5/6 | Connection admitted by a relationship rule | `linkDistance` is a clustering threshold. |
| Segment | 68/32/44 | Bounded portion of a line or track | State whether endpoints are positions or observation rows. |
| Line | 135/58/48 | Connected ordered sequence of vertices | `lineOffsets` delimit sequences. |
| Path | 76/11/20 | Ordered traversal | State whether entries are network nodes, edges, or geometric vertices. |
| Track | 27/62/17 | One object's ordered sequence of fixes | **14.** `endRows` is an exclusive boundary; `finishRows` selects the finish timestamp. |
| Trajectory | 162/0/0 | Geometry of movement indexed by time | Keep `GPUTrajectoryGeometryPort` with `trackOffsets` and `timestamps`. |
| Ring | 21/68/35 | One closed polygon boundary | Preserve shell/hole membership at conversion. |
| Polygon | 142/81/14 | Areal geometry with an exterior and possible holes | **6.** Qualify the recorder's single-ring drawing layout. |
| Part | 0/1/0 | Constituent geometry of a multipart feature | Use the actual constituent noun in offset fields. |
| Cell | 205/151/45 | One addressable unit of a specified tessellation | **3.** Mesh `sourceCells` → `extractionCellIndices`; these index cubes between voxel samples. |
| Tile | 25/58/1 | Rectangular block used for partitioning | `tileOffsets` index a candidate list, not image samples. |
| Pixel | 14/14/3 | Sample address in an image | **20.** `tileSize` in a splat frame is a length in pixels; label the unit at input. |
| Band | 16/21/16 | One sampled value plane of a raster | Preserve calibration and validity with the values. |
| Raster | 516/7/0 | Samples placed on an image grid | **13.** GDAL geotransform and library `affine` order differ. Keep the explicit conversion. |
| Surface | 16/10/4 | Sampled field over a spatial domain | **8.** Catalog `surface` covers imagery, depth, and elevation. A consuming port needs the quantity. |
| Grid | 78/222/0 | Addressing and placement of samples | **10.** `grid` supplies dimensions and placement; mesh `field` supplies samples. |
| Zone | 46/41/17 | Support over which observations are aggregated | A zone can be represented by geometry or membership values. |
| Region | 113/22/8 | Spatially defined group | **7.** Catalog `regions` also means selection mask or arbitrary assignment. Name the payload `groupLabels` where appropriate. |
| Area | 37/10/27 | Measure of two-dimensional extent | **18.** Geometry `areas` contains measurements; the catalog label “Areas (polygons)” describes shapes. |
| Group | 43/35/15 | Observations sharing an aggregation key | `groupIds` identifies the equivalence relation used by simplification. |
| Class | 54/31/20 | Assigned category from a stated classification | **19.** `semanticIds` are supplied classes; clustering `labels` are inferred assignments. |
| Category | 18/15/8 | A discrete attribute value | Keep its dictionary distinct from an inferred partition. |
| Cluster | 22/10/15 | Group inferred under a clustering rule | Give label encoding alongside `clusterCount`. |
| Label | 19/43/44 | Value indicating group membership | **4.** `compactLabels` → `denseLabels`; output still has one element per scene row. |
| Key | 30/6/7 | Value used for lookup or grouping in a key space | A key can encode a tuple. |
| ID | 5/843/48 | Identifier in a stated identity space | **5.** Staypoint `ids` identifies the track; `staypointIds` indexes a generated table. Name both target domains. |
| Index | 65/46/38 | Ordinal into a specified collection | `neighborRows` is clearer for indices into a feature table. |
| Offset | 32/235/92 | Boundary or displacement in a specified target | State the target, unit, and terminal-entry rule. |
| Count | 343/894/272 | Cardinality of the named population | **1.** Distinguish found neighbors from retained neighbors before using a count as a readable extent. |
| Capacity | 43/215/2 | Maximum slots available in an allocation | `capacity` in a neighborhood is per query. |
| Weight | 160/158/54 | Scalar contribution under a stated model | **11.** Network `weights` can be costs; spatial `weights` are statistical influence. |
| Neighbor | 54/64/28 | Target satisfying a stated relation to a query | Specify radius, adjacency, or rank rule. |
| Pair | 58/63/22 | Association of two entities | Each splat candidate slot represents a pair but stores only one endpoint. |
| Candidate | 21/48/15 | Entity admitted before final refinement | **9.** Mesh `candidateOverflow` also reports inherited uncertainty. |
| Mask | 27/214/40 | Selection predicate for an input population | **12.** Selection and result usability have different meanings even when both use nonzero `uint32`. |
| Validity | 18/36/98 | Whether a result is usable in its own row domain | Keep the row domain on handoff. |
| Variance | — | Second central moment, in squared units | **15.** `lowPassVariance` is in squared pixels; scene length does not determine it. |

Evidence for the distinctions outside the findings below includes `analysis-core/contracts/ports.ts:117` and `:138`, `analysis-core/contracts/network-topology.ts:38`, `Spatial/spatial-weights/spatial-weights.ts:22`, `Spatial/geometry-measures/gpu-geometry-measures.ts:119`, `Experience/data-kind-vocabulary.ts:202`, `Splat/splat-frame-port.ts:258`, `docs/api/gpu-terrain/README.md:33`, and `dev-docs/contributor-contract.md:106`.

### Options, units, and meta-vocabulary

The syntax walk recovered **576 distinct direct constructor literal values**: 383 lowercase alphanumeric, 160 lowercase hyphenated, 15 uppercase/code spellings, and 18 others. The wider declaration walk recovered **1,622**: 819 lowercase alphanumeric, 309 lowercase hyphenated, 18 uppercase/code spellings, and 476 others. The wider set includes formats, property selectors, record tags, and metadata. Neither figure is a count of all values TypeScript accepts. Computed unions such as `Exclude<keyof GPUSplatDepthOutput, 'status'>` can introduce values absent from a literal-token scan.

`localMoran`, `coveredBy`, `twoWay`, `spaceTime`, `higherOrder`, and `selfWeight` survive in direct constructor choices. Conversely, apparent synonyms frequently encode different questions. `'two-sided'` specifies an inferential alternative; raster HANTS uses `'both'` for rejection on both sides. `'queen'` and `'rook'` select different adjacency criteria. `'great-circle'` is a metric, `'geodesic'` can select an ellipsoidal edge, and `'spherical'` can identify a variogram model. Haversine occurs in implementations; `rg -n "['\"]haversine['\"]" modules/analysis/src -g '*.ts'` returned no literal. See `raster-analysis/raster-time-series/gpu-raster-hants.ts:92`, `analysis-core/contracts/spatial-context.ts:30`, `Spatial/geometry-measures/gpu-geometry-measures.ts:171`, and `dataframe-analysis/pair-statistics/gpu-variogram-model-fit.ts:108`.

For units I separately counted **16,451 property-signature visits** in public type and function declarations, including nested declarations. Suffix frequencies were `Degrees` 39, `Cells` 28, `Fraction` 13, `Bytes` 9, `Words` 5, `Pixels` 4, `Radians` 4, `Milliseconds` 4, `Samples` 4, `Meters` 3, `Minutes` 3, `Ms` 2, `Nanoseconds` 2, and `Hours`, `Days`, `Percent` 1 each. `Seconds`, `Microseconds`, `Kilometers`, and `Feet` had zero. These are spelling counts: for example, `useRadians` is a switch.

| Quantity token | All matched fields | Exact bare name | End in one of the surveyed unit suffixes |
|---|---:|---:|---:|
| Radius | 90 | 25 | 5 |
| Distance | 110 | 13 | 0 |
| Bandwidth | 46 | 13 | 1 |
| Tolerance | 97 | 44 | 4 |
| Duration | 7 | 0 | 0 |
| Angle | 10 | 1 | 4 |

The c04 rule is sound: suffix fixed units and state the governing context for native quantities. For example `linkDistance` is in scene units, `linkSigma` is relative to splat scales, and `maximumNormalAngleDegrees` has a fixed unit. The splat family supplied 10 of the `Degrees` fields. Its clearest exception is image-space `lowPassVariance`. The recorder uses both `Milliseconds` and `Ms`. It explicitly translates `cpuEncodeTimeMilliseconds` to `cpuEncodeMs`; that is a serialization boundary worth retaining. See `Splat/gpu-splat-clustering.ts:81`, `docs/api/splat-analysis.md:205`, and `computation-record/computation-metrics.ts:84`.

| Term | `docs/api` mentions | `AGENTS.md` | Contract | Export names | Meaning to use |
|---|---:|---:|---:|---:|---|
| Contributor | 2,108 | 12 | 49 | 7 | Class declaring command nodes against caller-owned views |
| Operator | 910 | 0 | 1 | 32 | Package-qualified discoverable analysis entry |
| Operation | 827 | 1 | 17 | 428 | Named-value graph execution form when used as a class suffix |
| Kernel | 972 | 0 | 12 | 81 | Device computation used in an implementation |
| Node | 864 | 20 | 13 | 37 | Member of the identified graph |
| Recipe | 545 | 0 | 5 | 126 | Composition of stages with named outputs and stage evidence |
| Form | 470 | 0 | 5 | 5 | Way to invoke the same analytical contract |
| Twin | 193 | 0 | 13 | 0 | In core docs, CPU counterpart; in lens documentation, qualify *lens twin* |
| Lens | 2,174 | 8 | 0 | 0 | Downstream presentation/inspection of a computation |
| Family | 174 | 6 | 6 | 7 | Group of related analyses; state whether package, catalog, or algorithm family |
| Capability | 24 | 0 | 0 | 12 | Catalog grouping, including explicitly recorded opportunities |
| Primitive | 30 | 0 | 2 | 0 | Building block used to implement an analysis |

Counts include generated lens markers, package names, and Node.js mentions. They measure what a text search encounters. **Contributor is a good authoring term and a poor first instruction to a caller.** “Find an analysis, then choose its execution form” describes the caller's decision. Introduce *GPU contributor* when the page first shows `getCommandNodes`. This is an S, nonbreaking copy change to family guides. Keep package identity with the maintainer under R19-05. The underlying roles already have definitions in `dev-docs/contributor-contract.md:18` and `:194`, and `Spatial/ontology/spatial-analysis-ontology.ts:267` and `:518`.

<details>
<summary>Reproduction of the counts and per-class classification</summary>

Run the following JavaScript on stdin from the checkout with `node --max-old-space-size=650 - "$EXPORTS"`, where `EXPORTS` is the supplied path to `dr/exports.json`. It reads one source file at a time with a bounded syntax cache. `fields`, `outputs`, `declared`, `L`, and `S` are the populations used above. This is syntactic expansion of local declarations, not a substitute for a checker.

```js
const fs = require('fs'), path = require('path'), ts = require('./node_modules/typescript');
const root = 'modules/analysis/src';
const entries = JSON.parse(fs.readFileSync(process.argv[2]));
const all = Object.values(entries).flat();
const E = [...new Map(all.map(e => [e.file + '#' + e.name, e])).values()];
const C = E.filter(e => e.kind === 'class' && /^GPU/.test(e.name) && !/Operation$/.test(e.name));
const tokens = s => s.replace(/^(GPU|CPU)(?=[A-Z0-9])/, '')
  .replace(/([A-Z])([A-Z][a-z])/g, '$1 $2').replace(/([a-z0-9])([A-Z])/g, '$1 $2')
  .split(/[^a-zA-Z0-9]+/).filter(Boolean).map(x => x.toLowerCase());
const files = fs.readdirSync(root,{recursive:true}).filter(f => f.endsWith('.ts'));
const offsets = new Map(), links = new Map(), stars = new Map(), cache = new Map();
function source(f) {
  if (!cache.has(f)) {
    if (cache.size === 32) cache.delete(cache.keys().next().value);
    cache.set(f,ts.createSourceFile(f,fs.readFileSync(path.join(root,f),'utf8'),99,true));
  }
  return cache.get(f);
}
for (const f of files) for (const d of source(f).statements) {
  if (d.name) offsets.set(f+'#'+d.name.text,d.pos);
  const spec = d.moduleSpecifier?.text;
  if (!spec?.startsWith('.')) continue;
  const base = path.normalize(path.join(path.dirname(f),spec));
  const dest = fs.existsSync(path.join(root,base+'.ts')) ? base+'.ts' : base+'/index.ts';
  const list = d.importClause?.namedBindings || d.exportClause;
  for (const a of list?.elements || [])
    links.set(f+'#'+a.name.text,[dest,(a.propertyName || a.name).text]);
  if (ts.isExportDeclaration(d) && !list) stars.set(f,[...stars.get(f)||[],dest]);
}
function lookup(f,n,seen=new Set()) {
  const k=f+'#'+n;
  if (offsets.has(k)) return source(f).statements.find(d=>d.pos===offsets.get(k));
  if (seen.has(k)) return;
  seen.add(k);
  if (links.has(k)) return lookup(...links.get(k),seen);
  for (const b of stars.get(f)||[]) {const d=lookup(b,n,seen); if(d)return d;}
}
function walk(t,mode,seen=new Set(),env=new Map()) {
  if (!t) return [];
  const next=u=>walk(u,mode,seen,env);
  if (t.types) return t.types.flatMap(next);
  if (ts.isConditionalTypeNode(t)) return [t.trueType,t.falseType].flatMap(next);
  if (t.members) {
    const members=t.members.filter(ts.isPropertySignature);
    const own=mode==='field'?members.map(m=>[m,env]):mode==='all'?members.flatMap(m=>next(m.type)):[];
    return own.concat((t.heritageClauses||[]).flatMap(h=>h.types.flatMap(next)));
  }
  if (ts.isLiteralTypeNode(t)) return mode!=='field'&&ts.isStringLiteral(t.literal)?[t.literal.text]:[];
  if (ts.isIndexedAccessTypeNode(t)&&mode==='field') {
    const keys=walk(t.indexType,'literal',seen,env);
    return walk(t.objectType,'field',seen,env).filter(([m])=>keys.includes(m.name.getText()))
      .flatMap(([m,v])=>walk(m.type,mode,seen,v));
  }
  const ref=t.typeName || (ts.isExpressionWithTypeArguments(t)?t.expression:null);
  if (ref) {
    const name=ref.getText(), args=t.typeArguments||[];
    if (env.has(name)) {const [type,v]=env.get(name);return walk(type,mode,seen,v);}
    if (['Readonly','Required','Partial','NonNullable'].includes(name)) return next(args[0]);
    if (mode==='field'&&['Pick','Omit'].includes(name)) {
      const keys=walk(args[1],'literal',seen,env);
      return next(args[0]).filter(([m])=>keys.includes(m.name.getText())===(name==='Pick'));
    }
    const d=lookup(t.getSourceFile().fileName,name), result=mode==='all'?args.flatMap(next):[];
    if (!d||!(ts.isInterfaceDeclaration(d)||ts.isTypeAliasDeclaration(d))) return result;
    const k=d.getSourceFile().fileName+'#'+name;
    if (seen.has(k)) return result;
    const v=new Map((d.typeParameters||[]).map((p,i)=>
      [p.name.text,[args[i]||p.default||p.constraint,args[i]?env:new Map()]]));
    return result.concat(walk(d.type||d,mode,new Set([...seen,k]),v));
  }
  if (t.type) return next(t.type);
  return mode==='all'?[...(t.elements||[]),t.elementType,t.objectType,t.indexType].flatMap(next):[];
}
const fields=[], outputs=[], declared=[], L=new Set(), S=new Set(), covered=new Set();
function collect(t,set,mode,env) {for(const v of walk(t,mode,new Set(),env))set.add(v);}
for (const e of E) {
  let d=lookup(e.file,e.name); if(!d)continue;
  if(e.kind==='class') {
    while(d&&!d.members.some(ts.isConstructorDeclaration)) {
      const b=d.heritageClauses?.find(h=>h.token===ts.SyntaxKind.ExtendsKeyword)?.types[0];
      d=b&&lookup(d.getSourceFile().fileName,b.expression.getText());
    }
    if(!d)continue;
    const ps=d.members.find(ts.isConstructorDeclaration).parameters;
    const p=(ps.find(a=>/^(props|options|settings)$/.test(a.name.getText()))||ps.at(-1))?.type;
    const v=new Map((d.typeParameters||[]).map(q=>[q.name.text,[q.default||q.constraint,new Map()]]));
    const m=walk(p,'field',new Set(),v);
    const out=m.filter(([x])=>['output','outputs'].includes(x.name.getText()))
      .flatMap(([x,v])=>walk(x.type,'field',new Set(),v));
    for(const [items,rows] of [[m,fields],[out,outputs]])
      rows.push(...new Set(items.map(([x])=>x.name.getText())));
    if(m.length)covered.add(e.name);
    for(const [x,v] of m)collect(x.type,L,'literal',v);
    collect(p,S,'all',v);
  } else if(e.kind==='type'||e.kind==='function') {
    const roots=[d.type,...(d.parameters||[]).map(p=>p.type),...(ts.isInterfaceDeclaration(d)?[d]:[])];
    function visit(t){if(ts.isPropertySignature(t))declared.push([t.name.getText(),e.file]);ts.forEachChild(t,visit);}
    for(const t of roots.filter(Boolean)){visit(t);collect(t,S,'all');}
  }
}
const irregular={vertices:'vertex',indices:'index',categories:'category',trajectories:'trajectory',
  capacities:'capacity',classes:'class',identities:'identity',geometries:'geometry'};
const normalized=s=>tokens(s).map(t=>irregular[t]||(/s$/.test(t)&&!/(ss|is|us|ms)$/.test(t)?t.slice(0,-1):t));
const census=n=>[E.map(e=>e.name),fields,outputs].map(a=>a.filter(s=>normalized(s).includes(n)).length);
const histogram=a=>a.reduce((m,x)=>(m[x]=(m[x]||0)+1,m),{});
console.log(files.length,all.length,E.length,C.length,fields.length,outputs.length,covered.size);
console.log(histogram(C.map(e=>tokens(e.name.replace('LiDAR','Lidar')).at(-1))));
console.log(histogram(E.filter(e=>e.kind==='function').map(e=>tokens(e.name)[0])));
for(const set of [L,S]) console.log(histogram([...set].map(t=>/^[a-z0-9]+$/.test(t)?'lower':
  /^[a-z0-9]+(-[a-z0-9]+)+$/.test(t)?'hyphen':/^[A-Z0-9_]+$/.test(t)?'upper':'other')));
```

For each glossary term use `census(term)`. Modifier counts use `tokens(e.name).includes(term)` and `tokens(e.name)[0] === term` over `C`. Constants use `e.kind === 'const' && /^[A-Z0-9_]+$/.test(e.name)` with or without `!e.name.includes('WGSL')`. Function subsets use `/^add.*Recipe$/`, `/^compute.*OnCPU$/`, and `/^getGPU.*ParameterValues$/` on function names. For the unit table filter `declared` by `name.endsWith(suffix)`. For the quantity table filter it by `tokens(name).includes(quantity)`, then exact equality or membership in the reported suffix set. For the meta table count `/\b(?:singular|plural)\b/gi` over the concatenated `docs/api/**/*.md`, separately over `AGENTS.md` and `dev-docs/contributor-contract.md`, and count `E` names containing either exact token.

For reproducibility, these are my individual class judgments in ascending JavaScript string order of `C.map(e=>e.name)`. Concatenate the rows, then zip against the sorted names. M = method, A = data and action, T = task, R = result, H = tool/role. This preserves contestable choices without presenting them as a machine inference.

```text
MMMRRARTRRTMATAMARRRRTRAARRRARRRARARTAAATARTRRRRRHRMMMRRRMRRAARR
AMAMRMRARMRMMHRRATTMMRRMMRRRMMMMTRRRRMMTRHRRATRMAAMTMRRMMARRRMMM
AAMMMMRRRAARMRAAAAAAAAATRRRAMMMMMMMMTRAMMTRATMRRRRRRAMMMMMMARTRT
TRRTARRRTRMRMMRMRAATRRTRATRRATRAAMRRAMAAHTRMAARRRRRMRRMARARRRARR
AAAAAMAMRMMMRRMTMRMTRHRAAMMRRAMMRRARARRRRAARTRRTRMMARRRMMRRRAAAR
AARMARARRAARAHATARARAMTRAMRTTHARMMMMMRRRRRRMRAATRHRRRMMHHRRRRMMM
MMMRRRRMTMRMMRRAMRRMMMMMMAMMMMARRRAATAARAARTTRRRRRARRRRRTRRRAATA
ARRMAAAAARARAAARTRRRRRRARRRRRRRRRRRAARARRRRRRRRMRARRTRRMMRRRRRAA
RARARRRRRRARMMMMRAMMAATR
```

</details>

## Assessment

The library's strongest names tell a practitioner what calculation to look up and a programmer what can be connected. `GPUDBSCAN`, `neighborRows`, `featureOffsets`, and `depthKind` each earn their specificity. The recorder's key spaces and relations are particularly good examples of how to make identity explicit.

The greatest remaining risk is a familiar noun attached to the wrong level of a calculation. A scene row occupies a pair slot. A dense cluster label occupies an uncompacted row. A voxel sample sits beside an extraction cell. A camera-depth raster and an elevation raster are both surfaces. These distinctions survive strict typing because the physical representations genuinely agree.

**Class-naming rule:** Use `GPU` plus the established method name when the method determines the scientific contract. Otherwise name the transformation by its actual input and action, or the product a caller requests. Add a domain modifier when it constrains the calculation or disambiguates a sibling. Reserve execution-route modifiers for a different public preparation or storage contract. Keep GPU and CPU operation forms on the same stem.

Before publication, I would spend the rename budget on the **target domain of values and the readable extent of outputs**. These names stay in downstream schemas long after callers have learned where to find the operator.

## Findings

### VOC-01 A row's storage position and the entity it identifies need separate names

- **Dimension:** interface design. **Weight:** STRUCTURAL. **Who pays:** caller, downstream package.
- **Evidence:** `Splat/splat-frame-port.ts:234` and `Splat/splat-ray-grid-port.ts:99` call a column `pairRows`. Each slot represents a pair, but the stored integer indexes the **scene**. `Splat/gpu-splat-to-mesh.ts:91` calls the extraction-cell ordinal `sourceCells`. `Spatial/trajectory-staypoints/gpu-trajectory-staypoints.ts:145` and `:171` give `ids` the track domain and `staypointIds` the generated staypoint-index domain. The recorder already models this distinction with `from`, `to`, and `cardinality` in `computation-record/computation-record-types.ts:390`.
- **Why it matters:** A caller coloring a triangle by its source voxel can use a valid extraction-cell integer against the sample buffer and fetch the wrong value. Likewise, a pair-list slot and its scene-row value can both be valid indices into different arrays.
- **Proposal:** Start with `pairRows` → `sceneRows` on the two splat ports and `sourceCells` → `extractionCellIndices` on mesh output. Describe each as “one value per X, indexing Y.” For staypoints, first expose that sentence in the generated table for each column, then migrate to `trackRows` where the implementation emits a track ordinal and `staypointRows` for observation-to-table membership. Cost **M**, breaking for renamed bindings. Migrate producers, consumers, splat lab, website runs, named-port tests, and generated docs together. This removes target-domain translations from examples.
- **Known:** **KNOWN(c02 output domains, c10 composition).** The earlier proposal covered compact joins and geometry. The new splat ports provide concrete cases where even a `Rows` suffix names the wrong side of a relation.

### VOC-02 “Compact” describes two different allocation contracts

- **Dimension:** API design. **Weight:** SIGNIFICANT. **Who pays:** caller.
- **Evidence:** Splat clustering declares `compactLabels` as “dense labels in ascending canonical-label order,” then checks its length against `rowCount` alongside `labels` and `rowStatus`. Splat simplification describes genuinely compact output whose readable prefix is `status.count`. Point-cloud neighborhood `counts` can exceed retained capacity; nearest-feature `neighborCounts` counts filled slots. See `Splat/gpu-splat-clustering.ts:150` and `:337`, `Splat/gpu-splat-simplify.ts:130`, `pointcloud-analysis/operations/gpu-pointcloud-neighborhoods.ts:98`, and `Spatial/spatial-join/gpu-nearest-feature-join.ts:152`.
- **Why it matters:** With many scene rows and few clusters, allocating `compactLabels` by cluster count fails construction. Reading only a cluster-count prefix from a correctly allocated buffer quietly omits assignments. A loop over neighborhood slots has the opposite risk if it treats all found neighbors as retained.
- **Proposal:** Rename `compactLabels` to `denseLabels`. Reserve *compact output* for a reduced row domain. Call an unclamped neighborhood count `foundCounts` and document the readable extent as `min(foundCounts[q], capacity)`. Apply the latter jointly to the point-cloud writer and splat neighbor port. Cost **S** for labels, **M** for the port migration, both breaking. Update the clustering website run, point-cloud and splat consumers, and their fixtures. Delete the repeated explanation that “compact” still needs every row.
- **Known:** **KNOWN(UPT-07, c02).** Sparse regional labels were reviewed earlier. The new family exposes canonical and dense encodings side by side and gives the dense version a storage-layout name.

### VOC-03 Catalog kinds answer discovery questions but lose quantities at handoff

- **Dimension:** ontology. **Weight:** STRUCTURAL. **Who pays:** downstream package.
- **Evidence:** `Experience/data-kind-vocabulary.ts:95` explicitly documents the lossy point-cloud mapping. Its `regions` includes labels and masks at `:241`; `surface` includes imagery, elevation, and density at `:247`. `Experience/analysis-operator-kind-records.ts:728` describes attribute imagery and depth as the same output kind. Actual change detection distinguishes `surfaceKind: 'elevation' | 'depth'` with different epoch contracts in `Splat/gpu-splat-change-detection.ts:236`. The lookup already preserves the finer distinctions `splat-scene`, `splat-frame`, and `splat-ray-grid`.
- **Why it matters:** A catalog browser can correctly offer both a color raster and camera depth when searching for surfaces. A workflow editor cannot infer from that search result which one TSDF fusion can consume. A group-assignment column and a nonzero keep mask pose the same problem for simplification.
- **Proposal:** Keep the existing discovery kinds. Pilot optional **port-specific quantity and row-domain metadata** on depth → fusion and clustering → simplification, using the values the public ports already expose. Missing metadata means an unknown handoff. Cost **M**, additive. Migrate the relevant catalog records and their consuming chooser; this can remove consumer-side guesses based on class names. A second catalog hierarchy is unnecessary.
- **Known:** **KNOWN(c10, c14).** The new evidence is that the splat family already has enough vocabulary in its descriptors to distinguish these handoffs while its aggregate `inputs` and `outputs` lose it.

### VOC-04 `GPUSplatToMesh` names an upstream dataset as its input

- **Dimension:** API design. **Weight:** SIGNIFICANT. **Who pays:** caller, contributor author.
- **Evidence:** The constructor takes `field`, optional `weights`, and `grid`. Its implementation is classic marching cubes over adjacent voxel centers. It takes no scene or Gaussian attributes. Even its catalog correctly lists `voxel-grid` → `triangle-mesh`. See `Splat/gpu-splat-to-mesh.ts:98` and `:150`, and `Experience/analysis-operator-kind-records.ts:816`.
- **Why it matters:** A user with splats must first produce a voxel field. A user who already has that field can invoke the operator directly. The export name suggests the opposite entry experience for both users.
- **Proposal:** Rename the producer and associated public type/packer stem to `GPUVoxelIsosurface`, leaving its subpath in place. Put “marching cubes” in the first heading and search terms. Cost **M**, breaking. Migrate the family barrel, catalog, mesh and bridge specs, docs, and the website mesh runner, which directly instantiates it. Keep serialized identifiers under the November 20 rule. This removes a misleading conversion name without moving or duplicating the implementation.
- **Known:** **NEW.** SPL-03 records implementation. The November 29 upstream review explicitly kept the field-gradient normal calculation local; this proposal preserves that decision.

### VOC-05 A depth statistic changes spelling when it crosses from a result to a setting

- **Dimension:** interface design. **Weight:** SIGNIFICANT. **Who pays:** caller.
- **Evidence:** `Splat/gpu-splat-depth.ts:119` defines the statistic from `keyof GPUSplatDepthOutput`; `:412` publishes `statistic: name`. This produces `firstSurface` and `maximumWeight`. `Splat/gpu-splat-raycast.ts:86` accepts `'first-surface'` and `'maximum-weight'`. The DSM selector uses those same hyphenated values at `Splat/gpu-splat-to-dsm.ts:81`. The family guide exposes the discrepancy at `docs/api/splat-analysis.md:113`.
- **Why it matters:** An inspector can display a depth statistic accurately but cannot offer it as a raycast choice without translating a value that represents the same selection rule. The two computations still have their own sampling and ordering semantics.
- **Proposal:** Keep camelCase object members. Define a shared semantic statistic type with hyphenated values and map member names to it when constructing the depth descriptor. Cost **S**, breaking for readers of `port.statistic`. Migrate the depth type tests, descriptor consumers, and documentation. Delete the need for each consumer to maintain its own mapping.
- **Known:** **KNOWN(c01).** This new case is created by `keyof`, so checking only literal unions in source misses it.

### VOC-06 `candidateOverflow` has lost its diagnostic specificity in the splat pipeline

- **Dimension:** interface design. **Weight:** SIGNIFICANT. **Who pays:** caller.
- **Evidence:** `analysis-core/contracts/status.ts:20` defines an intermediate capacity failure. `Splat/gpu-splat-to-mesh.ts:185` forwards approximation or unresolved field work into that flag. `Splat/gpu-splat-tsdf-fusion.ts:105` also assigns it to an invalid runtime cell size.
- **Why it matters:** A host seeing this flag might increase a candidate budget and rerun. Neither extra storage nor another traversal repairs a bad cell size. The signal can support refusal, but its name encourages a specific and sometimes fruitless recovery.
- **Proposal:** First distinguish *input incomplete* and *invalid parameters* in the fusion output contract. Use the existing `complete` vocabulary for the aggregate certificate and preserve actual candidate-capacity loss as a cause where known. Cost **M**. Adding specific evidence is nonbreaking; narrowing the old field's meaning is breaking and requires migration of dependent status readers, tests, and generated tables. It removes the need to document unrelated failures as “candidate” conditions.
- **Known:** **KNOWN(c03, d02).** The newer family demonstrates the difference between faithfully forwarding evidence and accurately naming its cause.

### VOC-07 A recorded polygon and an analysis polygon promise different geometry

- **Dimension:** ontology. **Weight:** SIGNIFICANT. **Who pays:** downstream package.
- **Evidence:** Analysis `kind: 'polygons'` supports feature→polygon→ring→vertex nesting in `analysis-core/contracts/ports.ts:117`. Capture `kind: 'polygons'` has one offsets capture and explicitly draws each polygon as a single closed ring in `computation-record/computation-record-types.ts:679`. The host GeoArrow adapter retains the full hierarchy in `Spatial/spatial-join/prepare-geometry-input.ts:284`.
- **Why it matters:** A recorder author capturing a parcel with a courtyard cannot copy the analysis kind and vertex offsets and preserve what the analyst saw. The record has no place in that variant to express which ring is the hole. This is a schema limitation, independent of any particular renderer.
- **Proposal:** Label the existing capture layout *single-ring polygons* in author-facing docs. If faithful multipart capture is needed, introduce an explicitly versioned layout carrying the hierarchy before emitting it to readers. Cost **S** for the documentation, **M** for the schema and downstream reader migration. The documentation is nonbreaking. A new encoding needs reader negotiation so older readers continue to interpret committed records correctly. This eliminates reconstructing geometry ownership from draw order.
- **Known:** **NEW** for the difference in what the same `kind` promises. Earlier capture-selection findings concern identity of a selected feature.

### VOC-08 The decided public renames did not reach their defining filenames

- **Dimension:** information architecture. **Weight:** LOCAL. **Who pays:** maintainer.
- **Evidence:** `Spatial/spatial-clustering/index.ts:8` exports `GPUDBSCAN` from `./gpu-spatial-clustering`; `:35` points HDBSCAN at `gpu-hierarchical-density-clustering`. `Spatial/areal-interpolation/gpu-pycnophylactic.ts:218` defines `GPUPycnophylacticInterpolation`. `dataframe-analysis/key-join/index.ts:5` exports `GPUKeyLookup` from `./gpu-key-join`. The authoring rule at `dev-docs/contributor-contract.md:18` says the file is named after its class.
- **Why it matters:** An author following the current public API can search for `gpu-dbscan.ts` or `gpu-key-lookup.ts` and conclude the implementation is missing. The old phrase *key join* also preserves the exact lookup-versus-pair-join ambiguity the rename resolved.
- **Proposal:** Move these defining files and update relative imports, current source links, and path-sensitive baselines in the same edit. Cost **S**, nonbreaking through published package entries. Historical reports and saved scenario IDs can retain their historical names. This removes obsolete implementation vocabulary without creating aliases.
- **Known:** **KNOWN(NAM-14, UDF-14).** The public renames landed. The remaining work is the source navigation and path metadata.

## Keep

- **Geometry hierarchy and identity.** OGC/GeoArrow users can start from Point, MultiPoint, LineString, MultiLineString, Polygon, or MultiPolygon. `prepareGeometryInput` translates those names at the boundary and retains `sourceRows`, `sourceIds`, `validity`, and `empty`. Null and empty remain distinguishable. See `Spatial/spatial-join/prepare-geometry-input.ts:22` and `:47`.
- **Statistical terms with precise reference meanings.** PySAL users can recognize Queen/Rook contiguity and local statistics. The cross-reference also explains where transformation semantics differ. Keep the decided `average-reciprocal` name and the distinction from support union. See `docs/api/gpu-spatial-analysis-cross-reference.md:99` and `dev-docs/research/library-review-2026-11-19/decisions-2026-11-20.md`, UST-15.
- **Reference translations beside their representations.** GDAL/rasterio users get the explicit affine coefficient permutation. NetworkX and pgRouting users get a mapping from shortest path to reachability plus path extraction. H3/S2 users get a cell key and a documented low/high-word encoding, distinct from a raster cell ordinal. See `docs/api/gpu-terrain/README.md:33`, `docs/api/gpu-spatial-analysis-cross-reference.md:405`, and `Spatial/cell-indexing/gpu-point-to-cell.ts:67`.
- **Movement terminology tied to a rule.** The guide distinguishes trackintel's anchor-distance staypoint from a diameter-based stop and names scikit-mobility and MovingPandas where their conventions apply. That helps a movement ecologist choose a calculation more than standardizing every occurrence of *track* to *trajectory* would. See `docs/api/gpu-spatial-analysis/movement-semantics.md:12` and `docs/api/gpu-spatial-analysis-cross-reference.md:388`.
- **Decoded Gaussian vocabulary.** Positions, one-sigma scales, local-to-scene quaternions, linear opacities, covariance, and transmittance form a coherent model. The guide identifies the decoded quantities an application must supply and gives the covariance equation. Preserve that boundary with upstream rendering. See `docs/api/splat-analysis.md:11` and `dev-docs/research/splat-analysis-2026-11-27/README.md:24`.
- **Recorder identity and analysis choice.** Axis, key space, directed relation, implementation decision, and analyst choice have distinct types. This is stronger vocabulary than a general-purpose metadata map, and is a useful precedent for documenting domain-changing outputs. See `computation-record/computation-record-types.ts:342`, `:390`, `:504`, and `:522`.

## Top five, in order

1. **VOC-01** — Name stored ordinals for the domain they index.
2. **VOC-02** — Separate dense label values, compact rows, and found versus retained counts.
3. **VOC-03** — Carry port quantities through the two named catalog handoffs.
4. **VOC-06** — Preserve a cause a caller can act on when forwarding incompleteness.
5. **VOC-05** — Give a depth statistic one semantic value across image and ray products.

## Questions for the maintainer

1. Is catalog compatibility intended to support wiring operators together, or only finding plausible analyses? That determines whether VOC-03 belongs in public port metadata or solely in generated documentation.
2. Which record consumers need faithful multipart polygon geometry? Their requirements determine whether VOC-07 stops at a clearer layout name or warrants a new encoding.
3. Should a reusable voxel-field operator be discoverable by its actual input before another family adopts it? `GPUVoxelIsosurface` is the smallest concrete test of that naming policy.

## Appendix: defects noticed in passing

No numerical defect was established in this review. The examples above concern interpretation, allocation, discovery, or recoverability. The exact checker-resolved surface and runtime behavior remain **UNVERIFIED**.