import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as r,_ as i,j as a,w as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as s}from"./spatial-statistics-counts-wgsl-Dz-SZIk5.js";import{t as c}from"./pairwise-sum-wgsl-iErcC5Or.js";import{r as l}from"./wgsl-common-BKrfDSni.js";import{n as u,t as d}from"./gpu-category-pair-counts-ANmGzRyt.js";import{t as f}from"./spatial-statistics-bindings-Du05cp3H.js";import{i as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{c as m}from"./spatial-weights-PUAK1p6Y.js";import{n as h}from"./define-run-CmSjKmXo.js";import{h as g}from"./inputs-whB07slW.js";import{a as _}from"./pointer-overlay-BrluZLp7.js";import{a as v,i as y,o as b,r as x,s as S,t as C}from"./tract-map-k_1VjxNf.js";import{t as w}from"./readback-cfnHpL6G.js";import{t_ as T}from"./entry-preview-BpX85BBF.js";var E=`GPUSpatialEntropy`,D={shannon:0,originEntropy:1,destinationEntropy:2,cooccurrence:3,mutualInformation:4,relativeMutualInformation:5,linkCount:6,rowCount:7,length:8},O=class{id;props;constructor(t){t=u(t,[`summary`,`counts`,`pairCounts`]);let n=t.id??`spatial-entropy`;this.id=n,this.props=t,a(t.output.summary,[`float32`],`${n} output.summary`),e(n,t.output.summary.length>=D.length,`output.summary must hold ${D.length} words`),e(n,t.categoryCount<=32,`categoryCount must be at most 32`),i(n,`categoryCount`,t.categoryCount,1,32);let r=m(n,t.weights);e(n,!t.weights.status?.overflow&&!t.weights.status?.candidateOverflow&&!t.weights.status?.requiredCount&&!t.weights.status?.complete&&!t.weights.status?.converged&&!t.weights.status?.iterationLimitReached&&!t.weights.status?.unresolvedCount,`weights.status overflow, candidateOverflow, requiredCount, complete, converged, iterationLimitReached and unresolvedCount ports cannot be checked or propagated by the entropy outputs; provide a complete CSR after verifying all supplied completeness descriptors, then omit those ports`),a(t.categories,[`uint32`],`${n} categories`),e(n,t.categories.length===r,`categories length must equal the weights row count`),t.output.pairCounts&&(a(t.output.pairCounts,[`uint32`],`${n} output.pairCounts`),e(n,t.output.pairCounts.length>=t.categoryCount**2,`output.pairCounts must hold categoryCount squared entries`)),t.output.counts&&(a(t.output.counts,[`uint32`],`${n} output.counts`),i(n,`output.counts length`,t.output.counts.length,2,2)),p(n,t.output),o(n,Object.values(t.output),[t.categories,t.weights.offsets,t.weights.neighbors,t.weights.weights])}getCommandNodes(e){let{id:i,props:a}=this;f(e,i,a,{"pair count scratch":a.categoryCount**2*4,"category scratch":a.categoryCount*4,"entropy totals":8,"entropy terms":16});let{categoryCount:o,output:u}=a;r(i,e,[u.summary,u.pairCounts]);let p=u.pairCounts??t(e,`${i}-pair-counts`,`uint32`,o**2),m=t(e,`${i}-category-row-counts`,`uint32`,o),h=t(e,`${i}-summary-totals`,`uint32`,2),g=t(e,`${i}-summary-entropies`,`float32`,4);return[...new d({id:`${i}-pairs`,weights:a.weights,categories:a.categories,categoryCount:o,output:{pairCounts:p,categoryRowCounts:m}}).getCommandNodes(e),n(e,{id:`${i}-summary-totals`,operation:E,variant:`summary-totals`,invocationCount:2,bindings:[{name:`pairCounts`,view:p,type:`u32`,access:`read`},{name:`categoryRowCounts`,view:m,type:`u32`,access:`read`},{name:`totals`,view:h,type:`u32`,access:`read_write`}],body:`var total = 0u;
  if (index == 0u) { for (var category = 0u; category < ${o}u; category++) { total += categoryRowCounts[categoryRowCountsOffset + category]; } }
  else { for (var pair = 0u; pair < ${o**2}u; pair++) { total += pairCounts[pairCountsOffset + pair]; } }
  totals[totalsOffset + index] = total;`}),n(e,{id:`${i}-summary-entropies`,operation:E,variant:`summary`,bindings:[{name:`pairCounts`,view:p,type:`u32`,access:`read`},{name:`categoryRowCounts`,view:m,type:`u32`,access:`read`},{name:`totals`,view:h,type:`u32`,access:`read`},{name:`entropies`,view:g,type:`f32`,access:`read_write`}],invocationCount:4,declarations:`const CATEGORIES: u32 = ${o}u;
${l}
${s}
fn getTerm(count: u32, total: u32) -> f32 {
  if (count == 0u) {
    return 0.0;
  }
  let share = divideSpatialCounts(count, total);
  return -share * log(share);
}`,body:`let rowTotal = totals[totalsOffset]; let linkTotal = totals[totalsOffset + 1u];
  if (index == 0u) {
  ${c({count:`CATEGORIES`,name:`shannon`,term:`getTerm(categoryRowCounts[categoryRowCountsOffset + shannonItem], rowTotal)`})}
    entropies[entropiesOffset] = shannon; return;
  }
  if (index == 3u) {
  ${c({count:`CATEGORIES * CATEGORIES`,name:`joint`,term:`getTerm(pairCounts[pairCountsOffset + jointItem], linkTotal)`})}
    entropies[entropiesOffset + 3u] = joint; return;
  }
  if (index == 1u) {
  ${c({count:`CATEGORIES`,name:`origin`,setup:`
    var originCount = 0u;
    for (var b = 0u; b < CATEGORIES; b++) {
      originCount += pairCounts[pairCountsOffset + originItem * CATEGORIES + b];
    }`,term:`getTerm(originCount, linkTotal)`})}
    entropies[entropiesOffset + 1u] = origin; return;
  }
  ${c({count:`CATEGORIES`,name:`destination`,setup:`
    var destinationCount = 0u;
    for (var b = 0u; b < CATEGORIES; b++) {
      destinationCount += pairCounts[pairCountsOffset + b * CATEGORIES + destinationItem];
    }`,term:`getTerm(destinationCount, linkTotal)`})}
  entropies[entropiesOffset + 2u] = destination;`}),n(e,{id:`${i}-summary`,operation:E,variant:`publish-summary`,invocationCount:D.length,bindings:[{name:`entropies`,view:g,type:`f32`,access:`read`},{name:`totals`,view:h,type:`u32`,access:`read`},{name:`summary`,view:u.summary,type:`f32`,access:`read_write`},...u.counts?[{name:`counts`,view:u.counts,type:`u32`,access:`read_write`}]:[]],declarations:l,body:`let shannon = entropies[entropiesOffset]; let origin = entropies[entropiesOffset + 1u]; let destination = entropies[entropiesOffset + 2u]; let joint = entropies[entropiesOffset + 3u];
  let rowTotal = totals[totalsOffset]; let linkTotal = totals[totalsOffset + 1u];
  ${u.counts?`if (index < 2u) { counts[countsOffset + index] = totals[totalsOffset + index]; }`:``}
  let nan = getNaN();
  let hasLinks = linkTotal > 0u;
  let mutual = select(nan, max(origin + destination - joint, 0.0), hasLinks);
  let result = array<f32, 8>(select(nan, shannon, rowTotal > 0u), select(nan, origin, hasLinks),
    select(nan, destination, hasLinks), select(nan, joint, hasLinks), mutual,
    select(nan, mutual / destination, hasLinks && destination > 0.0), f32(linkTotal), f32(rowTotal));
  summary[summaryOffset + index] = result[index];`})]}},k=D,A=[k.shannon,k.originEntropy,k.destinationEntropy,k.cooccurrence,k.mutualInformation],j=h({parameters:T,caption:`Poverty classes of Chicago tracts. Bars (nats): Shannon, origin, destination, co-occurrence, mutual information.`,createInputs:({random:e,world:t})=>{let n=x(e,t),r=Array.from({length:n.count},(e,t)=>t);for(let t=r.length-1;t>0;t--){let n=Math.floor(e()*(t+1));[r[t],r[n]]=[r[n],r[t]]}return{...n,order:r}},build(e,t,n){let r=e.allocate(`categories`,`uint32`,t.count),i=e.allocate(`summary`,`float32`,k.length);return e.graph.add(new O({weights:g(e,t.contiguity),categories:r.view,categoryCount:n.categoryCount,output:{summary:i.view}})),{outputs:{categories:r,summary:i,map:S(e,t)},update:e=>{let n=b(t.povertyShare,e.categoryCount),i=Math.round(e.scrambled*t.count),a=t.order.slice(0,i),o=a.map(e=>n[e]);a.forEach((e,t)=>{n[e]=o[(t+1)%o.length]}),r.write(n)}}},rebuildOn:[`categoryCount`],buildCache:4,async afterRun({outputs:e,upload:t}){let n=await w(e.summary);return{bars:t(`bars`,`float32`,Float32Array.from(A,e=>Number.isFinite(n[e])?n[e]:0)),summary:n}},interaction:_(T,{kind:`time`,hint:`scramble the map`,x:`scrambled`,decorate:(e,t,n)=>{let r=n.peek(n.outputs.summary);return{readout:`scrambled ${Math.round(e.scrambled*100)}% · mutual information ${r?r[k.mutualInformation].toFixed(3):`…`} nats`}}}),draw:({inputs:e,outputs:t,extra:n})=>[v(t.map,e,t.categories),y(t.map,e),{layer:`chart`,kind:`bars`,values:n.bars,ramp:`sequential`,range:[0,Math.log(5)],rectangle:C}]});export{j as default};