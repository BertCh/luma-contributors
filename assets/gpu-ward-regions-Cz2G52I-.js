import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{r as t}from"./regional-moment-wgsl-BUdJYT1Y.js";import{c as n,o as r,s as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as a}from"./hash-uint32-wL4xFYeV.js";import{t as o}from"./common-BvC4CAOY.js";import{c as s,d as c,n as l}from"./construction-snapshot-DoJVhTks.js";import{C as u,D as d,O as f,_ as p,f as m,j as h,v as g,w as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as v}from"./spatial-weights-PUAK1p6Y.js";import{d as y,r as b}from"./wgsl-common-BKrfDSni.js";import{t as x}from"./rounded-difference-wgsl-DgXXQtNj.js";import{a as S,i as C,o as w,r as T,t as E}from"./regionalization-inputs-C-2B3rKt.js";import{t as D}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{i as O}from"./regionalization-command-budget-BFn_8OgY.js";function k(e,t){let{id:n,rowCount:a,gate:o,rowWorkgroupSize:s}=t,c=r(e,{id:`${n}-selection-dispatch`,operation:`GPUWardRegions`,shapes:[[a,s],[1,2]]}),l={name:`summary`,view:t.summary,type:`u32`,access:`read`},u=[{name:`regionCost`,view:t.regionCost,type:`u32`,access:`read`},{name:`regionKey`,view:t.regionKey,type:`u32`,access:`read`},{name:`regionOther`,view:t.regionOther,type:`u32`,access:`read`}],d=`const ROW_COUNT: u32 = ${a}u;
fn isMutual(region: u32) -> bool {
  let other = regionOther[regionOtherOffset + region];
  return other > region && other < ROW_COUNT && regionOther[regionOtherOffset + other] == region;
}
fn getWord(region: u32, word: u32) -> u32 {
  if (word == 0u) { return regionCost[regionCostOffset + region]; }
  if (word == 1u) { return regionKey[regionKeyOffset + region]; }
  return region;
}`,f=[i(e,{id:`${n}-selection-reset`,operation:`GPUWardRegions`,variant:`mutual-selection-reset`,invocationCount:256,workgroupSize:256,...o.getGate(1),bindings:[{name:`summary`,view:t.summary,type:`u32`,access:`read_write`},{name:`histogram`,view:t.histogram,type:`u32`,access:`read_write`}],body:`histogram[histogramOffset + index] = 0u; if (index < 7u) { summary[summaryOffset + index] = 0u; }`}),i(e,{id:`${n}-selection-count`,operation:`GPUWardRegions`,variant:`mutual-selection-count`,invocationCount:a,workgroupSize:s,...o.getGate(0),bindings:[...u,{name:`summary`,view:t.summary,type:`atomic<u32>`,access:`read_write`}],declarations:d,body:`if (isMutual(index)) { atomicAdd(&summary[summaryOffset], 1u); }`}),i(e,{id:`${n}-selection-prepare`,operation:`GPUWardRegions`,variant:`mutual-selection-prepare`,invocationCount:1,bindings:[{name:`mergeDispatch`,view:o.view,type:`u32`,access:`read`},{name:`summary`,view:t.summary,type:`u32`,access:`read_write`},{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`status`,view:t.status,type:`u32`,access:`read`},c.binding],body:`var budget = 0u;
  if (mergeDispatch[mergeDispatchOffset] != 0u && status[statusOffset + 3u] == 0u && state[stateOffset] > ${t.targetRegionCount}u) { budget = state[stateOffset] - ${t.targetRegionCount}u; }
  summary[summaryOffset + 1u] = budget; summary[summaryOffset + 2u] = budget;
  ${c.disarmWGSL}
  if (budget > 0u && summary[summaryOffset] > budget) { ${c.armWGSL} }`})];for(let r=0;r<12;r++)f.push(i(e,{id:`${n}-selection-count-${r}`,operation:`GPUWardRegions`,variant:`mutual-selection-digit-count`,invocationCount:a,workgroupSize:s,...c.getGate(0),bindings:[...u,l,{name:`histogram`,view:t.histogram,type:`atomic<u32>`,access:`read_write`}],declarations:d,body:`if (!isMutual(index)) { return; }
  let cursor = summary[summaryOffset + 6u]; let word = cursor / 4u; let shift = 24u - (cursor % 4u) * 8u;
  for (var previous = 0u; previous < word; previous++) { if (getWord(index, previous) != summary[summaryOffset + 3u + previous]) { return; } }
  let value = getWord(index, word);
  if (shift < 24u && (value >> (shift + 8u)) != (summary[summaryOffset + 3u + word] >> (shift + 8u))) { return; }
  atomicAdd(&histogram[histogramOffset + ((value >> shift) & 255u)], 1u);`}),i(e,{id:`${n}-selection-choose-${r}`,operation:`GPUWardRegions`,variant:`mutual-selection-digit-choose`,invocationCount:1,workgroupSize:2,...c.getGate(1),bindings:[{name:`summary`,view:t.summary,type:`u32`,access:`read_write`},{name:`histogram`,view:t.histogram,type:`u32`,access:`read_write`}],body:`let cursor = summary[summaryOffset + 6u]; let word = cursor / 4u; let shift = 24u - (cursor % 4u) * 8u;
  var remaining = summary[summaryOffset + 2u]; var selected = false;
  for (var digit = 0u; digit < 256u; digit++) {
    let count = histogram[histogramOffset + digit]; histogram[histogramOffset + digit] = 0u;
    if (!selected) {
      if (remaining > count) { remaining -= count; }
      else { summary[summaryOffset + 3u + word] |= digit << shift; selected = true; }
    }
  }
  summary[summaryOffset + 2u] = remaining; summary[summaryOffset + 6u] = cursor + 1u;`}));return f.push(i(e,{id:`${n}-select-pairs`,operation:`GPUWardRegions`,variant:`mutual-select-distributed-pairs`,invocationCount:a,workgroupSize:s,...o.getGate(0),bindings:[...u,l,{name:`mergeFlag`,view:t.mergeFlag,type:`u32`,access:`read_write`}],declarations:d,body:`let budget = summary[summaryOffset + 1u];
  var accepted = budget > 0u && isMutual(index);
  if (accepted && summary[summaryOffset] > budget) {
    let cost = getWord(index, 0u); let key = getWord(index, 1u);
    let thresholdCost = summary[summaryOffset + 3u]; let thresholdKey = summary[summaryOffset + 4u];
    accepted = cost < thresholdCost || (cost == thresholdCost && (key < thresholdKey || (key == thresholdKey && index <= summary[summaryOffset + 5u])));
  }
  mergeFlag[mergeFlagOffset + index] = u32(accepted);`})),f}var A=class{graph;id;rowCount;weights;parents;heads;links;changed;costs;previousEdges;capacity;endpoints;positions;hash;counts;dispatch;hashCapacity;dispatchWGSL;constructor(e,t,n,i){this.graph=e,this.id=t,this.rowCount=n,this.weights=i,this.capacity=Math.max(1,i.neighbors.length),this.hashCapacity=this.capacity*2,u(e.device,t,`contracted edge hash`,this.hashCapacity*4,`reduce the adjacency slot capacity`),u(e.device,t,`contracted edges`,this.capacity*8,`reduce the adjacency slot capacity`);let a=(n,r)=>c(e,`${t}-${n}`,`uint32`,r);this.parents=a(`parents`,n),this.heads=a(`heads`,n),this.endpoints=[0,1].map(n=>c(e,`${t}-edges-${n}`,`uint32x2`,this.capacity)),this.positions=[0,1].map(e=>a(`hash-positions-${e}`,this.capacity)),this.links=c(e,`${t}-edge-links`,`uint32x2`,this.capacity),this.costs=[0,1].map(n=>c(e,`${t}-edge-costs-${n}`,`float32`,this.capacity)),this.changed=a(`changed-regions`,n),this.previousEdges=a(`previous-edges`,this.capacity),this.hash=a(`edge-hash`,this.hashCapacity),this.counts=a(`edge-counts`,2),this.dispatch=r(e,{id:`${t}-edge-dispatch`,operation:`GPUWardRegions`,shapes:[[this.capacity,256]]});let o=D(`GPUWardRegions`,this.capacity,256,e.device.limits.maxComputeWorkgroupsPerDimension);this.dispatchWGSL=`let workgroups = (activeCount + 255u) / 256u;
  dispatch[dispatchOffset] = min(workgroups, ${o.x}u);
  dispatch[dispatchOffset + 1u] = select(1u, min((workgroups + ${o.x-1}u) / ${o.x}u, ${o.y}u), workgroups > ${o.x}u);
  dispatch[dispatchOffset + 2u] = max(1u, (workgroups + ${o.x*o.y-1}u) / ${o.x*o.y}u);`}getInitializeNodes(){let{graph:e,id:t,weights:n,capacity:r,hashCapacity:a}=this;return[i(e,{id:`${t}-initialize-edge-storage`,operation:`GPUWardRegions`,variant:`initialize-edge-storage`,invocationCount:Math.max(r,a),bindings:[{name:`hash`,view:this.hash,type:`u32`,access:`read_write`},{name:`positions`,view:this.positions[0],type:`u32`,access:`read_write`},{name:`edges`,view:this.endpoints[0],type:`u32`,access:`read_write`},{name:`initialCosts`,view:this.costs[0],type:`f32`,access:`read_write`},{name:`counts`,view:this.counts,type:`u32`,access:`read_write`}],declarations:b,body:`if (index < ${a}u) { hash[hashOffset + index] = 0xffffffffu; }
  if (index < ${r}u) { initialCosts[initialCostsOffset + index] = getNaN(); positions[positionsOffset + index] = 0xffffffffu; edges[edgesOffset + 2u * index] = 0xffffffffu; edges[edgesOffset + 2u * index + 1u] = 0xffffffffu; }
  if (index == 0u) { counts[countsOffset] = ${n.neighbors.length}u; counts[countsOffset + 1u] = 0u; }`}),i(e,{id:`${t}-initialize-edges`,operation:`GPUWardRegions`,variant:`initialize-edges`,invocationCount:this.rowCount,bindings:[{name:`offsets`,view:n.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:n.neighbors,type:`u32`,access:`read`},{name:`edges`,view:this.endpoints[0],type:`u32`,access:`read_write`},{name:`changed`,view:this.changed,type:`u32`,access:`read_write`},{name:`parents`,view:this.parents,type:`u32`,access:`read_write`}],body:`parents[parentsOffset + index] = index; changed[changedOffset + index] = 0u;
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    let other = neighbors[neighborsOffset + slot];
    if (other < ${this.rowCount}u) { edges[edgesOffset + 2u * slot] = min(index, other); edges[edgesOffset + 2u * slot + 1u] = max(index, other); }
  }`})]}getRoundNodes(e,t,n,r,a=!1){let{graph:o,capacity:s,rowCount:c,heads:l,links:u}=this,d=`${this.id}-contract-${e}`,f=e%2,p=1-f,m=this.endpoints[p],h=this.costs[p],g=a?2*r+2:r+1,_={operation:`GPUWardRegions`,invocationCount:s,workgroupSize:256,...this.dispatch.getGate(0)},v={name:`counts`,view:this.counts,type:`u32`,access:`read`};return{nodes:[i(o,{id:`${d}-begin`,operation:`GPUWardRegions`,variant:`contract-begin`,invocationCount:1,bindings:[{name:`mergeDispatch`,view:t.view,type:`u32`,access:`read`},{name:`counts`,view:this.counts,type:`u32`,access:`read_write`},this.dispatch.binding],body:`counts[countsOffset + 1u] = 0u;
  let activeCount = select(0u, counts[countsOffset], mergeDispatch[mergeDispatchOffset] != 0u);
  ${this.dispatchWGSL}`}),i(o,{id:`${d}-clear-hash`,variant:`contract-clear-hash`,..._,bindings:[v,{name:`positions`,view:this.positions[f],type:`u32`,access:`read`},{name:`hash`,view:this.hash,type:`u32`,access:`read_write`}],body:`if (index >= counts[countsOffset]) { return; }
  let slot = positions[positionsOffset + index];
  if (slot != 0xffffffffu) { hash[hashOffset + slot] = 0xffffffffu; }`}),i(o,{id:`${d}-map`,variant:`contract-map`,..._,bindings:[v,{name:`edges`,view:this.endpoints[f],type:`u32`,access:`read_write`},{name:`changed`,view:this.changed,type:`u32`,access:`read`},{name:`costs`,view:this.costs[f],type:`f32`,access:`read_write`},{name:`parents`,view:this.parents,type:`u32`,access:`read`}],declarations:b,body:`if (index >= counts[countsOffset]) { return; }
  let first = edges[edgesOffset + 2u * index]; let second = edges[edgesOffset + 2u * index + 1u];
  if (first == 0xffffffffu) { return; }
  if (changed[changedOffset + first] != 0u || changed[changedOffset + second] != 0u) { costs[costsOffset + index] = getNaN(); }
  // Each edge held active roots before the preceding merge, so only one parent hop is needed.
  let firstRoot = parents[parentsOffset + first]; let secondRoot = parents[parentsOffset + second];
  edges[edgesOffset + 2u * index] = min(firstRoot, secondRoot);
  edges[edgesOffset + 2u * index + 1u] = max(firstRoot, secondRoot);`}),i(o,{id:`${d}-clear-heads`,operation:`GPUWardRegions`,variant:`contract-clear-heads`,invocationCount:c,...t.getGate(0),bindings:[{name:`changed`,view:this.changed,type:`u32`,access:`read_write`},{name:`heads`,view:l,type:`u32`,access:`read_write`}],body:`heads[headsOffset + index] = 0xffffffffu; changed[changedOffset + index] = 0u;`}),i(o,{id:`${d}-unique`,variant:`contract-unique`,..._,bindings:[v,{name:`edges`,view:this.endpoints[f],type:`u32`,access:`read`},{name:`positions`,view:this.positions[f],type:`u32`,access:`read_write`},{name:`hash`,view:this.hash,type:`atomic<u32>`,access:`read_write`}],body:`if (index >= counts[countsOffset]) { return; }
  positions[positionsOffset + index] = 0xffffffffu;
  let first = edges[edgesOffset + 2u * index]; let second = edges[edgesOffset + 2u * index + 1u];
  if (first == 0xffffffffu || first == second) { return; }
  var slot = ((first * 0x9e3779b9u) ^ (second * 0x85ebca6bu)) % ${this.hashCapacity}u;
  loop {
    let result = atomicCompareExchangeWeak(&hash[hashOffset + slot], 0xffffffffu, index);
    if (result.exchanged) { positions[positionsOffset + index] = slot; break; }
    // Weak CAS may fail spuriously without a competing insertion.
    if (result.old_value == 0xffffffffu) { continue; }
    let previous = result.old_value;
    if (edges[edgesOffset + 2u * previous] == first && edges[edgesOffset + 2u * previous + 1u] == second) { break; }
    slot = (slot + 1u) % ${this.hashCapacity}u;
  }`}),i(o,{id:`${d}-compact`,variant:`contract-compact`,..._,bindings:[{name:`counts`,view:this.counts,type:`atomic<u32>`,access:`read_write`},{name:`source`,view:this.endpoints[f],type:`u32`,access:`read`},{name:`positions`,view:this.positions[f],type:`u32`,access:`read`},{name:`edges`,view:m,type:`u32`,access:`read_write`},{name:`nextPositions`,view:this.positions[p],type:`u32`,access:`read_write`},{name:`previousEdges`,view:this.previousEdges,type:`u32`,access:`read_write`},{name:`heads`,view:l,type:`atomic<u32>`,access:`read_write`},{name:`links`,view:u,type:`u32`,access:`read_write`}],body:`if (index >= atomicLoad(&counts[countsOffset])) { return; }
  let hashSlot = positions[positionsOffset + index];
  if (hashSlot == 0xffffffffu) { return; }
  let destination = atomicAdd(&counts[countsOffset + 1u], 1u);
  previousEdges[previousEdgesOffset + destination] = index;
  let first = source[sourceOffset + 2u * index]; let second = source[sourceOffset + 2u * index + 1u];
  edges[edgesOffset + 2u * destination] = first; edges[edgesOffset + 2u * destination + 1u] = second;
  nextPositions[nextPositionsOffset + destination] = hashSlot;
  links[linksOffset + 2u * destination] = atomicExchange(&heads[headsOffset + first], destination);
  links[linksOffset + 2u * destination + 1u] = atomicExchange(&heads[headsOffset + second], destination);`}),i(o,{id:`${d}-commit`,operation:`GPUWardRegions`,variant:`contract-commit`,invocationCount:1,bindings:[{name:`mergeDispatch`,view:t.view,type:`u32`,access:`read`},{name:`counts`,view:this.counts,type:`u32`,access:`read_write`},this.dispatch.binding],body:`if (mergeDispatch[mergeDispatchOffset] != 0u) { counts[countsOffset] = counts[countsOffset + 1u]; }
  let activeCount = select(0u, counts[countsOffset], mergeDispatch[mergeDispatchOffset] != 0u);
  ${this.dispatchWGSL}`}),i(o,{id:`${d}-costs`,variant:`contract-costs`,..._,declarations:a?x:``,bindings:[v,{name:`edges`,view:m,type:`u32`,access:`read`},{name:`regions`,view:n,type:`f32`,access:`read`},{name:`previousEdges`,view:this.previousEdges,type:`u32`,access:`read`},{name:`previousCosts`,view:this.costs[f],type:`f32`,access:`read`},{name:`costs`,view:h,type:`f32`,access:`read_write`}],body:`if (index >= counts[countsOffset]) { return; }
  let previous = previousCosts[previousCostsOffset + previousEdges[previousEdgesOffset + index]];
  if ((bitcast<u32>(previous) & 0x7fffffffu) <= 0x7f800000u) { costs[costsOffset + index] = previous; return; }
  let first = edges[edgesOffset + 2u * index] * ${g}u;
  let second = edges[edgesOffset + 2u * index + 1u] * ${g}u;
  let firstCount = regions[regionsOffset + first]; let secondCount = regions[regionsOffset + second];
  ${a?`let runtimeZero = bitcast<u32>(regions[regionsOffset + first + ${g-1}u]);`:``}
  var increase = 0.0;
  for (var column = 1u; column <= ${r}u; column++) {
    ${a?`let originDifference = getRoundedDifference(regions[regionsOffset + first + ${r}u + column], regions[regionsOffset + second + ${r}u + column], runtimeZero);
    let difference = originDifference + getRoundedDifference(regions[regionsOffset + first + column] / firstCount, regions[regionsOffset + second + column] / secondCount, runtimeZero);`:`let difference = regions[regionsOffset + first + column] / firstCount - regions[regionsOffset + second + column] / secondCount;`}
    increase += firstCount * secondCount / (firstCount + secondCount) * difference * difference;
  }
  costs[costsOffset + index] = increase;`})],adjacency:{heads:l,edges:m,links:u,costs:h}}}getPublishNodes(e){let t=[],n=this.parents,r=e;for(let e=0;e<Math.max(1,Math.ceil(Math.log2(this.rowCount)));e++)t.push(i(this.graph,{id:`${this.id}-publish-${e}`,operation:`GPUWardRegions`,variant:`publish-labels`,invocationCount:this.rowCount,bindings:[{name:`source`,view:n,type:`u32`,access:`read`},{name:`destination`,view:r,type:`u32`,access:`read_write`}],body:`let parent = source[sourceOffset + index]; destination[destinationOffset + index] = source[sourceOffset + parent];`})),[n,r]=[r,n];return n!==e&&t.push(i(this.graph,{id:`${this.id}-publish-copy`,operation:`GPUWardRegions`,variant:`publish-copy`,invocationCount:this.rowCount,bindings:[{name:`source`,view:n,type:`u32`,access:`read`},{name:`destination`,view:e,type:`u32`,access:`read_write`}],body:`destination[destinationOffset + index] = source[sourceOffset + index];`})),t}};function j(e){return m(e,4)}var M=256,N=1;function P(e={}){return C(`GPUWardRegions`,e.seed)}var F={iterationCount:0,converged:1,iterationLimitReached:2,invalidCount:3,length:4},I=F.length,L=class{estimatedCommandNodeCount;id;props;rowCount;columnCount;constructor(n){let r=l(n,[`id`,`weights`,`values`,`columnCount`,`standardize`,`targetRegionCount`,`maximumIterations`,`mergeSchedule`,`parameters`,`output`]),i=l(r.weights,[`offsets`,`neighbors`,`weights`,`distances`,`status`,`information`,`spatialContext`]),a=i.information?l(i.information,[`rowCount`,`transform`,`symmetric`,`hasSelfWeights`,`provenance`]):void 0;n=Object.freeze({...r,weights:Object.freeze({...i,status:i.status?l(i.status,[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`complete`,`uncertainCount`,`unresolvedCount`,`invalidCount`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`]):void 0,information:a?Object.freeze({...a,provenance:a.provenance?l(a.provenance,[`source`,`criterion`,`neighborCount`,`radius`,`order`]):void 0}):void 0,spatialContext:i.spatialContext?s(i.spatialContext):void 0}),output:l(r.output,[`labels`,`objective`,`status`])}),this.id=n.id??`ward-regions`,this.props=n,this.rowCount=v(this.id,n.weights),t(this.id,n.weights),this.columnCount=n.columnCount??1;let{id:o,rowCount:c,columnCount:u}=this,{output:d}=n;p(o,`columnCount`,u,1,8),p(o,`targetRegionCount`,n.targetRegionCount,1,c),p(o,`maximumIterations`,n.maximumIterations,0,c-n.targetRegionCount),this.estimatedCommandNodeCount=O(c,n.maximumIterations,n.mergeSchedule===`mutual-nearest`),g(o,this.estimatedCommandNodeCount),n.mergeSchedule!==void 0&&n.mergeSchedule!==`sequential`&&n.mergeSchedule!==`mutual-nearest`&&e(o,!1,`mergeSchedule must be 'sequential' or 'mutual-nearest'; received mergeSchedule=${n.mergeSchedule}`,{code:`INVALID_OPTION`,path:`mergeSchedule`,received:n.mergeSchedule,expected:[`sequential`,`mutual-nearest`]}),S(o,n.parameters,N),h(n.values,[`float32`],`${o} values`),n.values.length!==c*u&&e(o,!1,`values length must equal rows * columnCount; received props.values.length=${n.values.length}`),h(d.labels,[`uint32`],`${o} output.labels`),d.labels.length!==c&&e(o,!1,`output.labels length must equal the weights row count; received output.labels.length=${d.labels.length}`),h(d.objective,[`float32`],`${o} output.objective`),h(d.status,[`uint32`],`${o} output.status`),d.objective.length<1&&e(o,!1,`output.objective must hold one value; received output.objective.length=${d.objective.length}`),d.status.length<F.length&&e(o,!1,`output.status must hold ${F.length} words; received output.status.length=${d.status.length}, GPU_WARD_STATUS_LAYOUT.length=${F.length}`),_(o,[d.labels,d.objective,d.status],[n.weights.offsets,n.weights.neighbors,n.weights.weights,n.weights.status?.overflow,n.weights.status?.candidateOverflow,n.values,n.parameters])}getCommandNodes(e){let{id:t,props:s,rowCount:l,columnCount:u}=this,{output:p,parameters:m}=s;d(t,e,[s.weights.offsets,s.weights.neighbors,s.weights.weights,s.weights.status?.overflow,s.weights.status?.candidateOverflow,s.values,m,p.labels,p.objective,p.status]),w(t,s.weights,T(e.device));let h=s.standardize===!1?2*u+2:u+1;f(t,`rows x region statistic stride`,l*h,j(e.device));let g=c(e,`${t}-regions`,`float32`,l*h),_=s.mergeSchedule===`mutual-nearest`,v=p.status.length>I,b=c(e,`${t}-state`,`uint32`,_?5:1),S=s.standardize!==!1,C=S?c(e,`${t}-table`,`float32`,l*u):s.values,D=new A(e,t,l,s.weights),O=_?{rowCost:c(e,`${t}-row-cost`,`uint32`,l),rowOther:c(e,`${t}-row-other`,`uint32`,l),regionCost:c(e,`${t}-region-cost`,`uint32`,l),regionKey:c(e,`${t}-region-key`,`uint32`,l),regionOther:c(e,`${t}-region-other`,`uint32`,l),mergeFlag:c(e,`${t}-merge-flag`,`uint32`,l),selectionSummary:c(e,`${t}-selection-summary`,`uint32`,7),selectionHistogram:c(e,`${t}-selection-histogram`,`uint32`,256)}:null,k=c(e,`${t}-candidate-cost-a`,`float32`,l),N=c(e,`${t}-candidate-cost-b`,`float32`,l),P=c(e,`${t}-candidate-first-a`,`uint32`,l),F=c(e,`${t}-candidate-first-b`,`uint32`,l),L=c(e,`${t}-candidate-second-a`,`uint32`,l),R=c(e,`${t}-candidate-second-b`,`uint32`,l),z=c(e,`${t}-candidate-key-a`,`uint32`,l),B=c(e,`${t}-candidate-key-b`,`uint32`,l),V=[];for(let e=_?1:l;e>1;){let t=o(2**Math.ceil(Math.log2(e)),2,M),n=Math.ceil(e/t);V.push({activeCount:e,workgroupSize:t,nextCount:n}),e=n}let H=n(l),U=s.maximumIterations>0?r(e,{id:`${t}-merge-dispatch`,operation:`GPUWardRegions`,shapes:[[l,H],..._?[[M,M]]:[],...V.map(e=>[e.activeCount,e.workgroupSize])]}):null,W=`const ROW_COUNT: u32 = ${l}u;
const COLUMN_COUNT: u32 = ${u}u;
const REGION_STRIDE: u32 = ${h}u;
const TARGET_REGION_COUNT: u32 = ${s.targetRegionCount}u;
const NONE: u32 = 0xffffffffu;
const LARGE_INCREASE: f32 = 3.402823466e+38;
${y}
fn regionCount(region: u32) -> f32 { return regions[regionsOffset + region * REGION_STRIDE]; }
fn regionSum(region: u32, column: u32) -> f32 { return regions[regionsOffset + region * REGION_STRIDE + 1u + column]; }`,G=`${a}
fn pairKey(first: u32, second: u32) -> u32 {
  return hashUint32((first * 0x9e3779b9u) ^ second ^ parameters[parametersOffset]);
}`,K={name:`parameters`,view:m,type:`u32`,access:`read`},q=[...D.getInitializeNodes(),...S?[E(e,{id:`${t}-standardize`,operation:`GPUWardRegions`,values:s.values,scaled:C,rowCount:l,columnCount:u})]:[],i(e,{id:`${t}-initialize-status`,operation:`GPUWardRegions`,variant:`initialize-status`,invocationCount:1,bindings:[{name:`state`,view:b,type:`u32`,access:`read_write`},{name:`objective`,view:p.objective,type:`f32`,access:`read_write`},{name:`status`,view:p.status,type:`u32`,access:`read_write`},...U&&s.weights.status?.overflow?[{name:`inputOverflow`,view:s.weights.status.overflow,type:`u32`,access:`read`}]:[],...U&&s.weights.status?.candidateOverflow?[{name:`inputCandidateOverflow`,view:s.weights.status.candidateOverflow,type:`u32`,access:`read`}]:[],...U?[U.binding]:[]],body:`state[stateOffset] = ${l}u;
  ${_?`state[stateOffset + 1u] = 0u;
  state[stateOffset + 2u] = 0u;
  state[stateOffset + 3u] = 0u;
  state[stateOffset + 4u] = 0u;`:``}
  objective[objectiveOffset] = 0.0;
  status[statusOffset] = 0u;
  status[statusOffset + 1u] = 0u;
  status[statusOffset + 2u] = 0u;
  status[statusOffset + 3u] = 0u;
  ${_&&v?`status[statusOffset + ${I}u] = 0u;`:``}
  ${U?`if (${s.weights.status?.overflow?`inputOverflow[inputOverflowOffset] != 0u`:`false`} ||
      ${s.weights.status?.candidateOverflow?`inputCandidateOverflow[inputCandidateOverflowOffset] != 0u`:`false`}) {
    ${U.disarmWGSL}
  } else {
    ${U.armWGSL}
  }`:``}`}),i(e,{id:`${t}-initialize-regions`,operation:`GPUWardRegions`,variant:`initialize-regions`,invocationCount:l,bindings:[{name:`offsets`,view:s.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:s.weights.neighbors,type:`u32`,access:`read`},{name:`values`,view:s.values,type:`f32`,access:`read`},{name:`table`,view:C,type:`f32`,access:`read`},{name:`labels`,view:p.labels,type:`u32`,access:`read_write`},{name:`regions`,view:g,type:`f32`,access:`read_write`},{name:`status`,view:p.status,type:`atomic<u32>`,access:`read_write`}],declarations:W,body:`labels[labelsOffset + index] = index;
  let regionBase = regionsOffset + index * REGION_STRIDE;
  regions[regionBase] = 1.0;
  var invalidCount = 0u;
  for (var column = 0u; column < COLUMN_COUNT; column++) {
    invalidCount += select(0u, 1u, !isFiniteFloat(values[valuesOffset + index * COLUMN_COUNT + column]));
    regions[regionBase + 1u + column] = ${S?`table[tableOffset + index * COLUMN_COUNT + column]`:`0.0`};
    ${S?``:`regions[regionBase + 1u + COLUMN_COUNT + column] = table[tableOffset + index * COLUMN_COUNT + column];`}
  }
  ${S?``:`regions[regionBase + REGION_STRIDE - 1u] = 0.0;`}
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    invalidCount += select(0u, 1u, neighbors[neighborsOffset + slot] >= ROW_COUNT);
  }
  if (invalidCount > 0u) { atomicAdd(&status[statusOffset + 3u], invalidCount); }`})];for(let n=0;n<s.maximumIterations;n++){let r=D.getRoundNodes(n,U,g,u,!S);q.push(...r.nodes);let a=r.adjacency;if(O){q.push(...this.createMutualNearestRoundNodes(e,{iteration:n,buffers:O,adjacency:a,parents:D.parents,changed:D.changed,regions:g,state:b,gate:U,rowWorkgroupSize:H,declarations:W,pairKeyWGSL:G,parametersBinding:K}));continue}q.push(i(e,{id:`${t}-iteration-${n}-candidates`,operation:`GPUWardRegions`,variant:`adjacent-candidates`,invocationCount:l,workgroupSize:H,...U.getGate(0),bindings:[{name:`heads`,view:a.heads,type:`u32`,access:`read`},{name:`edges`,view:a.edges,type:`u32`,access:`read`},{name:`links`,view:a.links,type:`u32`,access:`read`},{name:`costs`,view:a.costs,type:`f32`,access:`read`},{name:`costOut`,view:k,type:`f32`,access:`read_write`},{name:`firstOut`,view:P,type:`u32`,access:`read_write`},{name:`secondOut`,view:L,type:`u32`,access:`read_write`},K],declarations:`const NONE: u32 = 0xffffffffu;
const LARGE_INCREASE: f32 = 3.402823466e+38;
${G}`,body:`var bestFirst = NONE;
  var bestSecond = NONE;
  var bestIncrease = LARGE_INCREASE;
  var bestKey = NONE;
  {
    var edge = heads[headsOffset + index];
    loop {
      if (edge == NONE) { break; }
      let first = edges[edgesOffset + 2u * edge];
      let second = edges[edgesOffset + 2u * edge + 1u];
      let increase = costs[costsOffset + edge];
      edge = links[linksOffset + 2u * edge + select(1u, 0u, first == index)];
      if (first != index) { continue; }
      let key = pairKey(first, second);
      if (increase < bestIncrease || (increase == bestIncrease &&
          (key < bestKey || (key == bestKey && (first < bestFirst || (first == bestFirst && second < bestSecond)))))) {
        bestFirst = first; bestSecond = second; bestIncrease = increase; bestKey = key;
      }
    }
  }
  costOut[costOutOffset + index] = bestIncrease;
  firstOut[firstOutOffset + index] = bestFirst;
  secondOut[secondOutOffset + index] = bestSecond;`}));let o=k,c=P,d=L,f=null,m=N,_=F,v=R,y=B,C=z;for(let[r,{activeCount:a,workgroupSize:s,nextCount:l}]of V.entries()){let u=f?`keyIn[keyInOffset + index]`:`select(pairKey(first, second), NONE, first == NONE)`,p=f?[{name:`keyIn`,view:f,type:`u32`,access:`read`}]:[K];q.push(i(e,{id:`${t}-iteration-${n}-reduce-${r}`,operation:`GPUWardRegions`,variant:`workgroup-reduction`,invocationCount:a,workgroupSize:s,guardIndex:!1,...U.getGate(1+r),bindings:[{name:`costIn`,view:o,type:`f32`,access:`read`},{name:`firstIn`,view:c,type:`u32`,access:`read`},{name:`secondIn`,view:d,type:`u32`,access:`read`},...p,{name:`costOut`,view:m,type:`f32`,access:`read_write`},{name:`firstOut`,view:_,type:`u32`,access:`read_write`},{name:`secondOut`,view:v,type:`u32`,access:`read_write`},{name:`keyOut`,view:y,type:`u32`,access:`read_write`}],declarations:`const INPUT_COUNT: u32 = ${a}u;
const OUTPUT_COUNT: u32 = ${l}u;
const WORKGROUP_SIZE: u32 = ${s}u;
const NONE: u32 = 0xffffffffu;
const LARGE_INCREASE: f32 = 3.402823466e+38;
var<workgroup> sharedCost: array<f32, ${s}>;
var<workgroup> sharedKey: array<u32, ${s}>;
var<workgroup> sharedFirst: array<u32, ${s}>;
var<workgroup> sharedSecond: array<u32, ${s}>;
${f?``:G}
fn isBetter(slot: u32, other: u32) -> bool {
  let cost = sharedCost[slot];
  let otherCost = sharedCost[other];
  if (cost != otherCost) { return cost < otherCost; }
  let key = sharedKey[slot];
  let otherKey = sharedKey[other];
  if (key != otherKey) { return key < otherKey; }
  let first = sharedFirst[slot];
  let otherFirst = sharedFirst[other];
  if (first != otherFirst) { return first < otherFirst; }
  return sharedSecond[slot] < sharedSecond[other];
}`,body:`var cost = LARGE_INCREASE;
  var first = NONE;
  var second = NONE;
  var key = NONE;
  if (index < INPUT_COUNT) {
    cost = costIn[costInOffset + index];
    first = firstIn[firstInOffset + index];
    second = secondIn[secondInOffset + index];
    key = ${u};
  }
  sharedCost[localInvocationIndex] = cost;
  sharedKey[localInvocationIndex] = key;
  sharedFirst[localInvocationIndex] = first;
  sharedSecond[localInvocationIndex] = second;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
    if (localInvocationIndex < stride && isBetter(localInvocationIndex + stride, localInvocationIndex)) {
      let winner = localInvocationIndex + stride;
      sharedCost[localInvocationIndex] = sharedCost[winner];
      sharedKey[localInvocationIndex] = sharedKey[winner];
      sharedFirst[localInvocationIndex] = sharedFirst[winner];
      sharedSecond[localInvocationIndex] = sharedSecond[winner];
    }
    workgroupBarrier();
  }
  let group = index / WORKGROUP_SIZE;
  if (localInvocationIndex == 0u && group < OUTPUT_COUNT) {
    costOut[costOutOffset + group] = sharedCost[0];
    firstOut[firstOutOffset + group] = sharedFirst[0];
    secondOut[secondOutOffset + group] = sharedSecond[0];
    keyOut[keyOutOffset + group] = sharedKey[0];
  }`}));let h=y;[o,m]=[m,o],[c,_]=[_,c],[d,v]=[v,d],f=h,y=C,C=h}q.push(i(e,{id:`${t}-iteration-${n}-relabel`,operation:`GPUWardRegions`,variant:`merge-parent`,invocationCount:1,bindings:[{name:`first`,view:c,type:`u32`,access:`read`},{name:`second`,view:d,type:`u32`,access:`read`},{name:`parents`,view:D.parents,type:`u32`,access:`read_write`},{name:`changed`,view:D.changed,type:`u32`,access:`read_write`},{name:`status`,view:p.status,type:`u32`,access:`read`},{name:`dispatch`,view:U.view,type:`u32`,access:`read`}],declarations:`const NONE: u32 = 0xffffffffu;`,body:`let firstRegion = first[firstOffset];
  let secondRegion = second[secondOffset];
  if (dispatch[dispatchOffset] != 0u && status[statusOffset + 3u] == 0u && firstRegion != NONE) {
    parents[parentsOffset + secondRegion] = firstRegion;
    changed[changedOffset + firstRegion] = 1u; changed[changedOffset + secondRegion] = 1u;
  }`}),i(e,{id:`${t}-iteration-${n}-apply`,operation:`GPUWardRegions`,variant:`apply-merge`,invocationCount:1,bindings:[{name:`cost`,view:o,type:`f32`,access:`read`},{name:`first`,view:c,type:`u32`,access:`read`},{name:`second`,view:d,type:`u32`,access:`read`},{name:`regions`,view:g,type:`f32`,access:`read_write`},{name:`state`,view:b,type:`u32`,access:`read_write`},{name:`objective`,view:p.objective,type:`f32`,access:`read_write`},{name:`status`,view:p.status,type:`u32`,access:`read_write`},U.binding],declarations:`const COLUMN_COUNT: u32 = ${u}u;
const REGION_STRIDE: u32 = ${h}u;
const TARGET_REGION_COUNT: u32 = ${s.targetRegionCount}u;
const NONE: u32 = 0xffffffffu;
${S?``:x}`,body:`if (dispatch[dispatchOffset] == 0u) { return; }
  let firstRegion = first[firstOffset];
  let secondRegion = second[secondOffset];
  if (firstRegion != NONE && state[stateOffset] > TARGET_REGION_COUNT && status[statusOffset + 3u] == 0u) {
    let firstBase = regionsOffset + firstRegion * REGION_STRIDE;
    let secondBase = regionsOffset + secondRegion * REGION_STRIDE;
    ${S?``:`let secondCount = regions[secondBase];
    let runtimeZero = bitcast<u32>(regions[firstBase + REGION_STRIDE - 1u]);`}
    regions[firstBase] += regions[secondBase];
    regions[secondBase] = 0.0;
    for (var column = 0u; column < COLUMN_COUNT; column++) {
      ${S?`regions[firstBase + 1u + column] += regions[secondBase + 1u + column];`:`let originDifference = getRoundedDifference(regions[secondBase + 1u + COLUMN_COUNT + column], regions[firstBase + 1u + COLUMN_COUNT + column], runtimeZero);
      regions[firstBase + 1u + column] += regions[secondBase + 1u + column] + secondCount * originDifference;`}
      regions[secondBase + 1u + column] = 0.0;
    }
    objective[objectiveOffset] += cost[costOffset];
    state[stateOffset] -= 1u;
    status[statusOffset] += 1u;
  }
  // No adjacent pair, the target reached, or invalid input: no later merge can happen.
  if (firstRegion == NONE || state[stateOffset] <= TARGET_REGION_COUNT || status[statusOffset + 3u] != 0u) {
    ${U.disarmWGSL}
  }`}))}return q.push(...D.getPublishNodes(p.labels)),O?(q.push(this.createMutualNearestFinalizeNode(e,b)),q.push(...this.getIncompleteAdjacencySuppressionNodes(e)),q):(q.push(i(e,{id:`${t}-finalize`,operation:`GPUWardRegions`,variant:`finalize`,invocationCount:1,bindings:[{name:`state`,view:b,type:`u32`,access:`read`},{name:`status`,view:p.status,type:`u32`,access:`read_write`}],declarations:`const TARGET_REGION_COUNT: u32 = ${s.targetRegionCount}u;
const MAXIMUM_ITERATIONS: u32 = ${s.maximumIterations}u;`,body:`let remaining = state[stateOffset];
  let completed = status[statusOffset];
  status[statusOffset + 1u] = select(0u, 1u, remaining == TARGET_REGION_COUNT && status[statusOffset + 3u] == 0u);
  status[statusOffset + 2u] = select(0u, 1u, remaining > TARGET_REGION_COUNT && completed == MAXIMUM_ITERATIONS && status[statusOffset + 3u] == 0u);`})),q.push(...this.getIncompleteAdjacencySuppressionNodes(e)),q)}getIncompleteAdjacencySuppressionNodes(e){let{id:t,props:n,rowCount:r}=this,a=n.weights.status?.overflow,o=n.weights.status?.candidateOverflow;return!a&&!o?[]:[i(e,{id:`${t}-suppress-incomplete-adjacency`,operation:`GPUWardRegions`,variant:`suppress-incomplete-adjacency`,invocationCount:r,bindings:[...a?[{name:`inputOverflow`,view:a,type:`u32`,access:`read`}]:[],...o?[{name:`inputCandidateOverflow`,view:o,type:`u32`,access:`read`}]:[],{name:`labels`,view:n.output.labels,type:`u32`,access:`read_write`},{name:`objective`,view:n.output.objective,type:`f32`,access:`read_write`},{name:`status`,view:n.output.status,type:`u32`,access:`read_write`}],body:`let incomplete = ${a?`inputOverflow[inputOverflowOffset] != 0u`:`false`} ||
    ${o?`inputCandidateOverflow[inputCandidateOverflowOffset] != 0u`:`false`};
  if (incomplete) {
    labels[labelsOffset + index] = 0xffffffffu;
    if (index == 0u) {
      var nanBits = 0x7fc00000u;
      objective[objectiveOffset] = bitcast<f32>(nanBits);
      status[statusOffset + ${F.converged}u] = 0u;
      status[statusOffset + ${F.iterationLimitReached}u] = 0u;
    }
  }`})]}createMutualNearestRoundNodes(e,t){let{id:n,props:r,rowCount:a,columnCount:o}=this,s=r.standardize===!1,c=s?2*o+2:o+1,{output:l}=r,{iteration:u,buffers:d,adjacency:f,parents:p,changed:m,regions:h,state:g,gate:_,rowWorkgroupSize:v}=t,{pairKeyWGSL:y,parametersBinding:b}=t,S=`${n}-round-${u}`,C={operation:`GPUWardRegions`,invocationCount:a,workgroupSize:v,..._.getGate(0)},w={operation:`GPUWardRegions`,invocationCount:M,workgroupSize:M,guardIndex:!1,..._.getGate(1)},T=`const NONE: u32 = 0xffffffffu;`,E=`${T}
const ROW_COUNT: u32 = ${a}u;`,D={name:`rowCost`,view:d.rowCost,type:`u32`,access:`read`},O={name:`rowOther`,view:d.rowOther,type:`u32`,access:`read`},A={name:`regionCost`,view:d.regionCost,type:`u32`,access:`read`},j={name:`regionKey`,view:d.regionKey,type:`u32`,access:`read`},N=e=>({name:`mergeFlag`,view:d.mergeFlag,type:`u32`,access:e}),P=e=>({name:`regionOther`,view:d.regionOther,type:`u32`,access:e}),F=l.status.length>I;return[i(e,{...C,id:`${S}-reset-nearest`,variant:`mutual-reset-nearest`,bindings:[{name:`regionCost`,view:d.regionCost,type:`u32`,access:`read_write`},{name:`regionKey`,view:d.regionKey,type:`u32`,access:`read_write`},P(`read_write`)],declarations:T,body:`regionCost[regionCostOffset + index] = NONE;
  regionKey[regionKeyOffset + index] = NONE;
  regionOther[regionOtherOffset + index] = NONE;`}),i(e,{...C,id:`${S}-nearest-candidates`,variant:`mutual-nearest-candidates`,bindings:[{name:`heads`,view:f.heads,type:`u32`,access:`read`},{name:`edges`,view:f.edges,type:`u32`,access:`read`},{name:`links`,view:f.links,type:`u32`,access:`read`},{name:`costs`,view:f.costs,type:`f32`,access:`read`},{name:`rowCost`,view:d.rowCost,type:`u32`,access:`read_write`},{name:`rowOther`,view:d.rowOther,type:`u32`,access:`read_write`},b],declarations:`${T}
${y}`,body:`let region = index;
  var bestCost = NONE;
  var bestKey = NONE;
  var bestOther = NONE;
  var edge = heads[headsOffset + index];
  loop {
    if (edge == NONE) { break; }
    let first = edges[edgesOffset + 2u * edge];
    let second = edges[edgesOffset + 2u * edge + 1u];
    let other = select(first, second, first == region);
    let cost = bitcast<u32>(max(costs[costsOffset + edge], 0.0));
    edge = links[linksOffset + 2u * edge + select(1u, 0u, first == region)];
    let key = pairKey(first, second);
    if (cost < bestCost || (cost == bestCost &&
        (key < bestKey || (key == bestKey && other < bestOther)))) {
      bestCost = cost; bestKey = key; bestOther = other;
    }
  }
  rowCost[rowCostOffset + index] = bestCost;
  rowOther[rowOtherOffset + index] = bestOther;`}),i(e,{...C,id:`${S}-nearest-cost`,variant:`mutual-nearest-cost`,bindings:[D,{name:`regionCost`,view:d.regionCost,type:`atomic<u32>`,access:`read_write`}],declarations:T,body:`let cost = rowCost[rowCostOffset + index];
  if (cost != NONE) { atomicMin(&regionCost[regionCostOffset + index], cost); }`}),i(e,{...C,id:`${S}-nearest-key`,variant:`mutual-nearest-key`,bindings:[D,O,A,{name:`regionKey`,view:d.regionKey,type:`atomic<u32>`,access:`read_write`},b],declarations:`${T}
${y}`,body:`let cost = rowCost[rowCostOffset + index];
  let region = index;
  if (cost != NONE && cost == regionCost[regionCostOffset + region]) {
    let other = rowOther[rowOtherOffset + index];
    atomicMin(&regionKey[regionKeyOffset + region], pairKey(min(region, other), max(region, other)));
  }`}),i(e,{...C,id:`${S}-nearest-region`,variant:`mutual-nearest-region`,bindings:[D,O,A,j,{name:`regionOther`,view:d.regionOther,type:`atomic<u32>`,access:`read_write`},b],declarations:`${T}
${y}`,body:`let cost = rowCost[rowCostOffset + index];
  let region = index;
  let other = rowOther[rowOtherOffset + index];
  if (cost != NONE && cost == regionCost[regionCostOffset + region] &&
      pairKey(min(region, other), max(region, other)) == regionKey[regionKeyOffset + region]) {
    atomicMin(&regionOther[regionOtherOffset + region], other);
  }`}),...a>4096?k(e,{id:S,rowCount:a,targetRegionCount:r.targetRegionCount,rowWorkgroupSize:v,gate:_,regionCost:d.regionCost,regionKey:d.regionKey,regionOther:d.regionOther,mergeFlag:d.mergeFlag,summary:d.selectionSummary,histogram:d.selectionHistogram,state:g,status:l.status}):[i(e,{...w,id:`${S}-select-pairs`,variant:`mutual-select-pairs`,bindings:[A,j,P(`read`),N(`read_write`),{name:`state`,view:g,type:`u32`,access:`read`},{name:`status`,view:l.status,type:`u32`,access:`read`}],declarations:`${E}
const TARGET_REGION_COUNT: u32 = ${r.targetRegionCount}u;
const WORKGROUP_SIZE: u32 = ${M}u;
var<workgroup> sharedCount: atomic<u32>;
var<workgroup> uniformValue: u32;
// First region of a reciprocal pair: it and its choice name each other.
fn isMutual(region: u32) -> bool {
  let other = regionOther[regionOtherOffset + region];
  return other != NONE && other > region && other < ROW_COUNT &&
    regionOther[regionOtherOffset + other] == region;
}
fn getWord(region: u32, word: u32) -> u32 {
  if (word == 0u) { return regionCost[regionCostOffset + region]; }
  if (word == 1u) { return regionKey[regionKeyOffset + region]; }
  return region;
}
// Sums the lanes' counts through the shared atomic and returns the total to every lane.
fn reduceCount(lane: u32, laneCount: u32) -> u32 {
  if (lane == 0u) { atomicStore(&sharedCount, 0u); }
  workgroupBarrier();
  atomicAdd(&sharedCount, laneCount);
  workgroupBarrier();
  if (lane == 0u) { uniformValue = atomicLoad(&sharedCount); }
  return workgroupUniformLoad(&uniformValue);
}`,body:`let lane = localInvocationIndex;
  var laneMutual = 0u;
  for (var region = lane; region < ROW_COUNT; region += WORKGROUP_SIZE) {
    if (isMutual(region)) { laneMutual += 1u; }
  }
  let mutualCount = reduceCount(lane, laneMutual);
  // A merge is allowed only down to the target, and never on invalid input.
  let regionsLeft = state[stateOffset];
  var budget = 0u;
  if (regionsLeft > TARGET_REGION_COUNT && status[statusOffset + 3u] == 0u) {
    budget = regionsLeft - TARGET_REGION_COUNT;
  }
  if (lane == 0u) { uniformValue = budget; }
  let uniformBudget = workgroupUniformLoad(&uniformValue);
  var remaining = uniformBudget;
  var threshold0 = 0u;
  var threshold1 = 0u;
  var threshold2 = 0u;
  if (uniformBudget > 0u && mutualCount > uniformBudget) {
    for (var wordIndex = 0u; wordIndex < 3u; wordIndex++) {
      var prefix = 0u;
      for (var bit = 32u; bit > 0u; bit--) {
        let shift = bit - 1u;
        var laneZero = 0u;
        for (var region = lane; region < ROW_COUNT; region += WORKGROUP_SIZE) {
          if (!isMutual(region)) { continue; }
          if (wordIndex > 0u && getWord(region, 0u) != threshold0) { continue; }
          if (wordIndex > 1u && getWord(region, 1u) != threshold1) { continue; }
          let word = getWord(region, wordIndex);
          if ((((word ^ prefix) >> shift) >> 1u) != 0u) { continue; }
          if (((word >> shift) & 1u) == 0u) { laneZero += 1u; }
        }
        let zeroCount = reduceCount(lane, laneZero);
        if (zeroCount < remaining) {
          remaining -= zeroCount;
          prefix |= 1u << shift;
        }
      }
      if (wordIndex == 0u) { threshold0 = prefix; }
      else if (wordIndex == 1u) { threshold1 = prefix; }
      else { threshold2 = prefix; }
    }
  }
  for (var region = lane; region < ROW_COUNT; region += WORKGROUP_SIZE) {
    var accepted = isMutual(region) && uniformBudget > 0u;
    if (accepted && mutualCount > uniformBudget) {
      let word0 = getWord(region, 0u);
      let word1 = getWord(region, 1u);
      accepted = word0 < threshold0 || (word0 == threshold0 &&
        (word1 < threshold1 || (word1 == threshold1 && region <= threshold2)));
    }
    mergeFlag[mergeFlagOffset + region] = select(0u, 1u, accepted);
  }`})],i(e,{...C,id:`${S}-merge-regions`,variant:`mutual-merge-regions`,bindings:[{name:`changed`,view:m,type:`u32`,access:`read_write`},{name:`regions`,view:h,type:`f32`,access:`read_write`},P(`read`),N(`read`)],declarations:`const REGION_STRIDE: u32 = ${c}u;
${s?x:``}`,body:`if (mergeFlag[mergeFlagOffset + index] == 0u) { return; }
  let firstBase = regionsOffset + index * REGION_STRIDE;
  let secondRegion = regionOther[regionOtherOffset + index];
  let secondBase = regionsOffset + secondRegion * REGION_STRIDE;
  changed[changedOffset + index] = 1u; changed[changedOffset + secondRegion] = 1u;
  ${s?`let secondCount = regions[secondBase];
  let runtimeZero = bitcast<u32>(regions[firstBase + REGION_STRIDE - 1u]);
  for (var column = 0u; column < ${o}u; column++) {
    let originDifference = getRoundedDifference(regions[secondBase + ${o+1}u + column], regions[firstBase + ${o+1}u + column], runtimeZero);
    regions[firstBase + 1u + column] += regions[secondBase + 1u + column] + secondCount * originDifference;
  }
  regions[firstBase] += secondCount;`:`
  for (var word = 0u; word < REGION_STRIDE; word++) {
    regions[firstBase + word] += regions[secondBase + word];
  }`}`}),i(e,{...C,id:`${S}-relabel`,variant:`mutual-relabel`,bindings:[{name:`parents`,view:p,type:`u32`,access:`read_write`},{name:`regions`,view:h,type:`f32`,access:`read_write`},P(`read`),N(`read`)],declarations:`${T}
const REGION_STRIDE: u32 = ${c}u;
// First region of the pair whose second region is \`region\`, or NONE.
fn getMergedInto(region: u32) -> u32 {
  let partner = regionOther[regionOtherOffset + region];
  if (partner != NONE && partner < region && mergeFlag[mergeFlagOffset + partner] != 0u &&
      regionOther[regionOtherOffset + partner] == region) {
    return partner;
  }
  return NONE;
}`,body:`let rowTarget = getMergedInto(index);
  if (rowTarget != NONE) { parents[parentsOffset + index] = rowTarget; }
  if (getMergedInto(index) != NONE) {
    for (var word = 0u; word < REGION_STRIDE; word++) {
      regions[regionsOffset + index * REGION_STRIDE + word] = 0.0;
    }
  }`}),i(e,{...w,id:`${S}-sum-merges`,variant:`mutual-sum-merges`,bindings:[A,N(`read`),{name:`state`,view:g,type:`u32`,access:`read_write`}],declarations:`const ROW_COUNT: u32 = ${a}u;
const WORKGROUP_SIZE: u32 = ${M}u;
var<workgroup> sharedCost: array<f32, ${M}>;
var<workgroup> sharedCount: array<u32, ${M}>;`,body:`let lane = localInvocationIndex;
  var cost = 0.0;
  var count = 0u;
  for (var region = lane; region < ROW_COUNT; region += WORKGROUP_SIZE) {
    if (mergeFlag[mergeFlagOffset + region] != 0u) {
      cost += bitcast<f32>(regionCost[regionCostOffset + region]);
      count += 1u;
    }
  }
  sharedCost[lane] = cost;
  sharedCount[lane] = count;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
    if (lane < stride) {
      sharedCost[lane] += sharedCost[lane + stride];
      sharedCount[lane] += sharedCount[lane + stride];
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    state[stateOffset + 3u] = sharedCount[0];
    state[stateOffset + 4u] = bitcast<u32>(sharedCost[0]);
  }`}),i(e,{operation:`GPUWardRegions`,id:`${S}-finish`,variant:`mutual-finish`,invocationCount:1,bindings:[{name:`state`,view:g,type:`u32`,access:`read_write`},{name:`objective`,view:l.objective,type:`f32`,access:`read_write`},{name:`status`,view:l.status,type:`u32`,access:`read_write`},_.binding],declarations:`const TARGET_REGION_COUNT: u32 = ${r.targetRegionCount}u;`,body:`if (dispatch[dispatchOffset] == 0u) { return; }
  let merged = state[stateOffset + 3u];
  objective[objectiveOffset] += bitcast<f32>(state[stateOffset + 4u]);
  state[stateOffset] -= merged;
  state[stateOffset + 1u] += 1u;
  status[statusOffset] += merged;
  ${F?`status[statusOffset + ${I}u] = state[stateOffset + 1u];`:``}
  // No reciprocal pair means no adjacent regions remain (the cheapest pair is always reciprocal).
  if (merged == 0u) { state[stateOffset + 2u] = 1u; }
  if (merged == 0u || state[stateOffset] <= TARGET_REGION_COUNT || status[statusOffset + 3u] != 0u) {
    ${_.disarmWGSL}
  }`})]}createMutualNearestFinalizeNode(e,t){let{id:n,props:r}=this;return i(e,{id:`${n}-finalize`,operation:`GPUWardRegions`,variant:`mutual-finalize`,invocationCount:1,bindings:[{name:`state`,view:t,type:`u32`,access:`read`},{name:`status`,view:r.output.status,type:`u32`,access:`read_write`}],declarations:`const TARGET_REGION_COUNT: u32 = ${r.targetRegionCount}u;
override MAXIMUM_ROUNDS: u32;`,constants:{MAXIMUM_ROUNDS:r.maximumIterations},body:`let remaining = state[stateOffset];
  let valid = status[statusOffset + 3u] == 0u;
  status[statusOffset + 1u] = select(0u, 1u, remaining == TARGET_REGION_COUNT && valid);
  status[statusOffset + 2u] = select(0u, 1u, remaining > TARGET_REGION_COUNT && valid &&
    state[stateOffset + 1u] == MAXIMUM_ROUNDS && state[stateOffset + 2u] == 0u);`})}};export{F as n,P as r,L as t};