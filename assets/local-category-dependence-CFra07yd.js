import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{s as n,t as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as i,_ as a,j as o,w as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as c}from"./wgsl-common-BKrfDSni.js";import{c as l,r as u}from"./spatial-weights-PUAK1p6Y.js";import{t as d}from"./spatial-statistics-bindings-Du05cp3H.js";import{i as f}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as p,r as m,t as h}from"./categorical-association-contract-BSVbIuOS.js";import{n as g}from"./define-run-CmSjKmXo.js";import{h as _,u as v}from"./inputs-whB07slW.js";import{c as y,r as b,s as x}from"./probes-COAb6WT6.js";import{o as S}from"./tract-map-k_1VjxNf.js";import{t as C}from"./readback-cfnHpL6G.js";import{d_ as w}from"./entry-preview-BpX85BBF.js";var T=`GPULocalCategoryDependence`,E={likeCount:0,neighborCount:1,proportion:2,expectedProportion:3,upperTailProbability:4,standardizedScore:5,length:6},D=class{id;props;rowCount;constructor(t){let n=p(t,[`statistics`,`categoryRowCounts`]),r=n.id??`local-category-dependence`;this.id=r,this.props=n,this.rowCount=l(r,n.weights),m(r,n.weights),a(r,`categoryCount`,n.categoryCount,1,32),o(n.categories,[`uint32`],`${r} categories`),e(r,n.categories.length===this.rowCount,`categories length must equal the weights row count`),o(n.output.statistics,[`float32`],`${r} output.statistics`),e(r,n.output.statistics.length>=this.rowCount*E.length,`output.statistics must hold rows * GPU_LOCAL_CATEGORY_DEPENDENCE_COLUMNS.length entries`),n.output.categoryRowCounts&&(o(n.output.categoryRowCounts,[`uint32`],`${r} output.categoryRowCounts`),e(r,n.output.categoryRowCounts.length>=n.categoryCount,`output.categoryRowCounts must hold categoryCount entries`)),f(r,n.output),s(r,[n.output.statistics,n.output.categoryRowCounts],[n.categories,n.weights.offsets,n.weights.neighbors,n.weights.weights,...Object.values(n.weights.status??{})])}getCommandNodes(e){let{id:a,props:o,rowCount:s}=this;d(e,a,o,{"category counters":o.categoryCount*4});let{weights:l,output:f,categoryCount:p}=o,m=E;i(a,e,[o.categories,l.offsets,l.neighbors,l.weights,f.statistics,f.categoryRowCounts]);let g=f.categoryRowCounts??t(e,`${a}-category-row-counts`,`uint32`,p);return[r(e,{id:`${a}-clear-rows`,operation:T,view:g,type:`u32`,value:`0u`,componentCount:p}),n(e,{id:`${a}-count-rows`,operation:T,variant:`count-rows`,bindings:[{name:`categories`,view:o.categories,type:`u32`,access:`read`},{name:`rowCounts`,view:g,type:`atomic<u32>`,access:`read_write`}],invocationCount:s,declarations:`const CATEGORIES: u32 = ${p}u;`,body:`let own = categories[categoriesOffset + index];
  if (own < CATEGORIES) {
    atomicAdd(&rowCounts[rowCountsOffset + own], 1u);
  }`}),n(e,{id:`${a}-statistics`,operation:T,variant:`statistics`,bindings:[{name:`offsets`,view:l.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:l.neighbors,type:`u32`,access:`read`},{name:`weights`,view:l.weights,type:`f32`,access:`read`},{name:`categories`,view:o.categories,type:`u32`,access:`read`},{name:`rowCounts`,view:g,type:`u32`,access:`read`},{name:`statistics`,view:f.statistics,type:`f32`,access:`read_write`}],invocationCount:s,declarations:`const ROWS: u32 = ${s}u;
const CAPACITY: u32 = ${l.neighbors.length}u;
const CATEGORIES: u32 = ${p}u;
const COLUMNS: u32 = ${m.length}u;
${c}
// P(X >= like), X ~ Binomial(count, p). Normalize relative probabilities from the
// mode, avoiding cancellation of O(count) log terms in a large neighborhood.
fn getUpperTail(like: u32, count: u32, p: f32) -> f32 {
  if (like == 0u || p >= 1.0) {
    return 1.0;
  }
  if (p <= 0.0 || like > count) { return 0.0; }
  let mode = min(count, u32(floor((f32(count) + 1.0) * p)));
  let odds = p / (1.0 - p);
  let inverseOdds = (1.0 - p) / p;
  var normalizer = 1.0;
  var tail = select(0.0, 1.0, mode >= like);
  var probability = 1.0;
  for (var k = mode; k < count; k++) {
    probability *= (f32(count - k) / f32(k + 1u)) * odds;
    normalizer += probability;
    if (k + 1u >= like) { tail += probability; }
  }
  probability = 1.0;
  for (var k = mode; k > 0u; k--) {
    probability *= (f32(k) / f32(count - k + 1u)) * inverseOdds;
    normalizer += probability;
    if (k - 1u >= like) { tail += probability; }
  }
  return clamp(tail / normalizer, 0.0, 1.0);
}`,body:`let own = categories[categoriesOffset + index];
  let base = statisticsOffset + index * COLUMNS;
  let nan = getNaN();
  var likeCount = 0u;
  var neighborCount = 0u;
  if (own < CATEGORIES) {
    ${u(`categories[categoriesOffset + neighbor] < CATEGORIES`,`neighborCount++;
      likeCount += select(0u, 1u, categories[categoriesOffset + neighbor] == own);`)}
  }
  statistics[base + ${m.likeCount}u] = f32(likeCount);
  statistics[base + ${m.neighborCount}u] = f32(neighborCount);
  var total = 0u;
  for (var b = 0u; b < CATEGORIES; b++) {
    total += rowCounts[rowCountsOffset + b];
  }
  if (own >= CATEGORIES || neighborCount == 0u || total == 0u) {
    statistics[base + ${m.proportion}u] = nan;
    statistics[base + ${m.expectedProportion}u] = nan;
    statistics[base + ${m.upperTailProbability}u] = nan;
    statistics[base + ${m.standardizedScore}u] = nan;
    return;
  }
  let p = f32(rowCounts[rowCountsOffset + own]) / f32(total);
  let n = f32(neighborCount);
  let variance = n * p * (1.0 - p);
  statistics[base + ${m.proportion}u] = f32(likeCount) / n;
  statistics[base + ${m.expectedProportion}u] = p;
  statistics[base + ${m.upperTailProbability}u] = getUpperTail(likeCount, neighborCount, p);
  statistics[base + ${m.standardizedScore}u] = select(nan, (f32(likeCount) - n * p) / sqrt(variance), variance > 0.0);`}),...h(e,a,T,l,f.statistics,s*m.length)]}},O=E,k=g({parameters:w,caption:`Chicago tract classes (quantiles of poverty, unemployment or the 65+ share) and how unusual each neighbourhood is.`,createInputs:({random:e,world:t})=>({...v(e,t),focus:{tract:-1}}),build(e,t,n){let r=_(e,t.contiguity),i=e.allocate(`categories`,`uint32`,t.count),a=e.allocate(`statistics`,`float32`,t.count*O.length);return e.graph.add(new D({weights:r,categories:i.view,categoryCount:n.categoryCount,output:{statistics:a.view}})),{outputs:{categories:i,statistics:a,vertices:e.upload(`vertices`,`float32x2`,t.vertices),indices:e.upload(`indices`,`uint32`,t.triangleIndices),owners:e.upload(`owners`,`uint32`,t.triangleOwners),centers:e.upload(`centers`,`float32x2`,t.centers),outline:e.upload(`outline`,`float32x4`,t.outline)},update:e=>{let n=[t.povertyShare,t.unemploymentShare,Float32Array.from(t.age65,(e,n)=>e/t.population[n])][e.variable];i.write(S(n,e.categoryCount))}}},rebuildOn:[`categoryCount`],buildCache:3,async afterRun({outputs:e,upload:t}){let n=await C(e.statistics);return{score:t(`score`,`float32`,Float32Array.from({length:n.length/O.length},(e,t)=>{let r=n[t*O.length+O.upperTailProbability];return Number.isFinite(r)?-Math.log10(Math.max(r,1e-4)):0}))}},interaction:{kind:`probe`,hint:`hover a tract`,rest:[.3,.5],resolve(e,{inputs:t,outputs:n,peek:r}){let i=b(t,e.x,e.y);i>=0&&(t.focus.tract=i);let a=t.focus.tract;if(a<0)return{};let o=r(n.statistics),s=r(n.categories),c=[y(t,a)];if(s)for(let e of x(t,a))c.push(y(t,e,0,s[e]!==s[a]));if(!o)return{glyphs:c,spotlight:null};let l=a*O.length,u=o[l+O.likeCount],d=o[l+O.neighborCount],f=o[l+O.expectedProportion],p=o[l+O.upperTailProbability];return{glyphs:c,spotlight:null,readout:`like ${u}/${d} · expected share ${f.toFixed(2)} · p ${Number.isFinite(p)?p.toPrecision(2):`–`}`}}},draw:({inputs:e,outputs:t,extra:n})=>[{layer:`polygons`,positions:t.vertices,indices:t.indices,owners:t.owners,values:n.score,triangleCount:e.triangleCount,ramp:`sequential`,range:[0,3]},{layer:`lines`,context:!0,segments:t.outline,count:e.outlineCount},{layer:`dots`,positions:t.centers,values:t.categories,radius:4.5}]});export{k as default};