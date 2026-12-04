import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./gpu-scan-DYqXBYCv.js";import{o as i,s as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as o,D as s,_ as c,f as l,j as u,v as d,w as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as m,r as h}from"./load-balanced-for-each-CnGbwNEl.js";import{t as g}from"./spatial-output-validation-j0DABPkV.js";import{c as _}from"./spatial-weights-PUAK1p6Y.js";import{d as v}from"./wgsl-common-BKrfDSni.js";import{n as y,t as b}from"./philox-random-CF1QEW4n.js";import{i as ee,t as te}from"./gpu-azp-regions-Jib3J6k0.js";import{n as ne,t as re}from"./gpu-region-partition-evaluation-Bsy4Tdg3.js";import{a as ie,i as ae,n as oe,o as se,s as ce,t as le}from"./regionalization-inputs-C-2B3rKt.js";import{r as x}from"./regionalization-command-budget-BFn_8OgY.js";import{n as ue,r as S}from"./regional-moment-wgsl-BUdJYT1Y.js";import{i as C}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{o as w}from"./weights-construction-snapshot-BSTQgOz3.js";import{t as T}from"./gpu-sort-DJW-ayr2.js";import{t as E}from"./sorted-segment-offsets-CEdZBaHs.js";import{a as D}from"./sorted-segment-sums-CXGMYNg_.js";import{n as O}from"./define-run-CmSjKmXo.js";import{a as de,j as k}from"./pointer-overlay-BrluZLp7.js";import{h as A}from"./inputs-whB07slW.js";import{om as j}from"./entry-preview-BpX85BBF.js";import{c as M}from"./geometry-BfcyBcN8.js";import{c as fe,s as N}from"./regions-CgWE-U7C.js";function pe(e,t,n){o(e.device,t,`final mass label offsets`,(n+1)*4,`reduce rowCount`)}function me(e,n,r,i,o){let s=r.length,c=t(e,`${n}-mass-row-ids`,`uint32`,s),l=t(e,`${n}-mass-labels`,`uint32`,s),u=t(e,`${n}-mass-rows`,`uint32`,s),d=t(e,`${n}-mass-offsets`,`uint32`,s+1),f=t(e,`${n}-mass-sums`,`float32`,s),p=t(e,`${n}-final-infeasible`,`uint32`,1);return{nodes:[a(e,{id:`${n}-mass-initialize`,operation:`GPUMaxPRegions`,invocationCount:s,bindings:[{name:`rowIds`,view:c,type:`u32`,access:`read_write`},{name:`count`,view:p,type:`u32`,access:`read_write`}],body:`rowIds[rowIdsOffset + index] = index; if (index == 0u) { count[countOffset] = 0u; }`}),...new T({id:`${n}-mass-sort`,keys:r,values:c,outputKeys:l,outputValues:u,keyBits:D(s)}).getCommandNodes(e),E(e,{id:`${n}-mass-offsets`,operation:`GPUMaxPRegions`,segmentCount:s,sortedKeys:l,segmentOffsets:d}),...m(e,{id:`${n}-mass-sums`,operation:`GPUMaxPRegions`,offsets:d,itemCapacity:s,accumulatorType:`f32`,output:f,bindings:[{name:`extensive`,view:i,type:`f32`,access:`read`},{name:`sortedRows`,view:u,type:`u32`,access:`read`}],declarations:`fn getLoadBalancedContribution(region: u32, item: u32, lane: u32) -> f32 {
  return extensive[extensiveOffset + sortedRows[sortedRowsOffset + item]];
}`}),a(e,{id:`${n}-mass-count`,operation:`GPUMaxPRegions`,invocationCount:s,bindings:[{name:`offsets`,view:d,type:`u32`,access:`read`},{name:`masses`,view:f,type:`f32`,access:`read`},{name:`threshold`,view:o,type:`f32`,access:`read`},{name:`count`,view:p,type:`atomic<u32>`,access:`read_write`}],body:`if (offsets[offsetsOffset + index] < offsets[offsetsOffset + index + 1u] &&
      masses[massesOffset + index] < threshold[thresholdOffset]) { atomicAdd(&count[countOffset], 1u); }`})],count:p}}function P(e){let t=Math.ceil(Math.log2(Math.max(2,e)));return{rounds:2*t+8,jumps:t+1}}function he(e){let{rounds:t,jumps:n}=P(e);return 4+t*(n+3)}function ge(e,n){let{id:r,rowCount:o,startCount:s,weights:c,rowState:l,regionPhase:u,claims:d}=n,f=o*s,p=t(e,`${r}-remainder-parents`,`uint32`,f),m=t(e,`${r}-remainder-hooks`,`uint32`,f),h=t(e,`${r}-remainder-changed`,`uint32`,1),g=i(e,{id:`${r}-remainder-dispatch`,operation:`GPUMaxPRegions`,shapes:[[f]]}),_=`const ROWS: u32 = ${o}u;
const NONE: u32 = 0xffffffffu;
const COMPLETE: u32 = 2u;
const FAILED: u32 = 3u;`,v=`let start = index / ROWS; let row = index % ROWS; let base = start * ROWS;`,y=[a(e,{id:`${r}-remainder-initialize`,operation:`GPUMaxPRegions`,invocationCount:f,declarations:_,bindings:[{name:`rowState`,view:l,type:`u32`,access:`read_write`},{name:`parents`,view:p,type:`u32`,access:`read_write`},{name:`hooks`,view:m,type:`u32`,access:`read_write`},{name:`claims`,view:d,type:`u32`,access:`read_write`}],body:`parents[parentsOffset + index] = index % ROWS;
  hooks[hooksOffset + index] = index % ROWS;
  // Freeze final enclave labels before any publication changes a row's label.
  rowState[rowStateOffset + 2u * index + 1u] = rowState[rowStateOffset + 2u * index];
  claims[claimsOffset + 4u * index + 1u] = NONE;`}),a(e,{id:`${r}-remainder-arm`,operation:`GPUMaxPRegions`,invocationCount:1,bindings:[{name:`changed`,view:h,type:`u32`,access:`read_write`},g.binding],body:`changed[changedOffset] = 0u; ${g.armWGSL}`})],{rounds:b,jumps:ee}=P(o);for(let t=0;t<b;t++){y.push(a(e,{id:`${r}-remainder-${t}-hook`,operation:`GPUMaxPRegions`,invocationCount:f,...g.getGate(0),declarations:_,bindings:[{name:`rowState`,view:l,type:`u32`,access:`read`},{name:`phase`,view:u,type:`u32`,access:`read`},{name:`offsets`,view:c.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:c.neighbors,type:`u32`,access:`read`},{name:`parents`,view:p,type:`u32`,access:`read`},{name:`hooks`,view:m,type:`atomic<u32>`,access:`read_write`}],body:`${v}
  let label = rowState[rowStateOffset + 2u * index + 1u];
  if (label == NONE || phase[phaseOffset + base + label] == COMPLETE) { return; }
  let own = parents[parentsOffset + index];
  for (var slot = offsets[offsetsOffset + row]; slot < offsets[offsetsOffset + row + 1u]; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    if (neighbor < ROWS && rowState[rowStateOffset + 2u * (base + neighbor) + 1u] == label) {
      let other = parents[parentsOffset + base + neighbor];
      if (own != other) { atomicMin(&hooks[hooksOffset + base + max(own, other)], min(own, other)); }
    }
  }`}),a(e,{id:`${r}-remainder-${t}-apply`,operation:`GPUMaxPRegions`,invocationCount:f,...g.getGate(0),declarations:_,bindings:[{name:`parents`,view:p,type:`u32`,access:`read_write`},{name:`hooks`,view:m,type:`u32`,access:`read_write`},{name:`changed`,view:h,type:`atomic<u32>`,access:`read_write`}],body:`let row = index % ROWS; let root = hooks[hooksOffset + index];
  if (root < row) { parents[parentsOffset + index] = root;
    hooks[hooksOffset + index] = row; atomicOr(&changed[changedOffset], 1u); }`}),a(e,{id:`${r}-remainder-${t}-finish`,operation:`GPUMaxPRegions`,invocationCount:1,bindings:[{name:`changed`,view:h,type:`u32`,access:`read_write`},g.binding],body:`if (changed[changedOffset] == 0u) { ${g.disarmWGSL} } changed[changedOffset] = 0u;`}));for(let n=0;n<ee;n++)y.push(a(e,{id:`${r}-remainder-${t}-jump-${n}`,operation:`GPUMaxPRegions`,invocationCount:f,...g.getGate(0),declarations:_,bindings:[{name:`parents`,view:p,type:`atomic<u32>`,access:`read_write`}],body:`let base = (index / ROWS) * ROWS;
  let parent = atomicLoad(&parents[parentsOffset + index]);
  atomicStore(&parents[parentsOffset + index], atomicLoad(&parents[parentsOffset + base + parent]));`}))}return y.push(a(e,{id:`${r}-remainder-first-component`,operation:`GPUMaxPRegions`,invocationCount:f,declarations:_,bindings:[{name:`rowState`,view:l,type:`u32`,access:`read`},{name:`phase`,view:u,type:`u32`,access:`read`},{name:`parents`,view:p,type:`u32`,access:`read`},{name:`claims`,view:d,type:`atomic<u32>`,access:`read_write`}],body:`${v}
  let label = rowState[rowStateOffset + 2u * index + 1u];
  if (label != NONE && phase[phaseOffset + base + label] != COMPLETE) {
    atomicMin(&claims[claimsOffset + 4u * (base + label) + 1u], parents[parentsOffset + index]);
  }`}),a(e,{id:`${r}-remainder-publish-components`,operation:`GPUMaxPRegions`,invocationCount:f,declarations:_,bindings:[{name:`rowState`,view:l,type:`u32`,access:`read_write`},{name:`phase`,view:u,type:`atomic<u32>`,access:`read_write`},{name:`parents`,view:p,type:`u32`,access:`read`},{name:`claims`,view:d,type:`u32`,access:`read`}],body:`${v}
  let original = rowState[rowStateOffset + 2u * index + 1u];
  if (original == NONE || atomicLoad(&phase[phaseOffset + base + original]) == COMPLETE) { return; }
  let root = parents[parentsOffset + index];
  var preferred = claims[claimsOffset + 4u * (base + original) + 1u];
  if (rowState[rowStateOffset + 2u * (base + original) + 1u] == original) {
    preferred = parents[parentsOffset + base + original];
  }
  let label = select(root, original, root == preferred);
  rowState[rowStateOffset + 2u * index] = label;
  if (root == row) {
    atomicStore(&phase[phaseOffset + base + label], FAILED);
  }`})),y}var F=4096;function _e(e){return l(e,16)}var I=256,ve=4,ye=4,be=3,xe=2654435761,Se=`0.4`,Ce=`1.3`,we=1048576,L={invalid:0,selectedStart:1,round:2,expectedSize:3,moved:4,enclaveRound:5,startRecords:16},R=8,z={growing:0,unassigned:1,nextWave:2,waveFraction:3,cutKey:4,waveFlag:5,salt:6},B={growing:1,complete:2,failed:3,marked:4};function Te(){let e=1n<<32n,t=1n;for(let n=0;n<6;n++)t=t*(2n-BigInt(xe)*t%e+e)%e;return Number(t)}function Ee(e,t){return{growthRounds:Math.min(t,2*e+2),enclaveRounds:Math.min(t,e+1)}}var V=1;function H(e={}){return ae(`GPUMaxPRegions`,e.seed)}var U={regionCount:0,feasible:1,infeasibleRegionCount:2,invalidCount:3,selectedStart:4,improvementIterationCount:5,length:6},W={constructionLimitReached:0,constructionSettled:1,improvementEnabled:2,improvementConverged:3,iterationLimitReached:4,length:5},G=class{id;props;rowCount;columnCount;startCount;maximumGrowthSteps;maximumIterations;estimatedCommandNodeCount;constructor(t){let r=n(t,[`id`,`weights`,`values`,`columnCount`,`standardize`,`extensiveValues`,`threshold`,`startCount`,`maximumGrowthSteps`,`maximumIterations`,`parameters`,`output`]);t=Object.freeze({...r,weights:w(r.weights),output:n(r.output,[`labels`,`objective`,`status`,`evidence`])}),this.id=t.id??`max-p-regions`,this.props=t,this.rowCount=_(this.id,t.weights),S(this.id,t.weights),this.columnCount=t.columnCount??1,this.startCount=t.startCount??16,this.maximumGrowthSteps=t.maximumGrowthSteps??256,this.maximumIterations=t.maximumIterations??0;let{id:i,rowCount:a,columnCount:o,startCount:s,maximumIterations:l}=this,{output:p}=t;c(i,`columnCount`,o,1,8),c(i,`startCount`,s,1,64),c(i,`maximumGrowthSteps`,this.maximumGrowthSteps,1,F),c(i,`maximumIterations`,l,0,256);let{growthRounds:m,enclaveRounds:h}=Ee(a,this.maximumGrowthSteps);this.estimatedCommandNodeCount=x(a,m,h,l)+1+(t.output.evidence?2+Math.ceil(Math.log(a)/Math.log(256)):0)+he(a)+(l>0?128:0)+3*C(t.weights).length*(1+Number(l>0))+Number(!!t.output.evidence)*C(t.weights).length,d(i,this.estimatedCommandNodeCount),l>0&&a<2&&e(i,!1,`maximumIterations needs at least 2 rows; received rowCount=${a}, maximumIterations=${l}`),ie(i,t.parameters,V),u(t.values,[`float32`],`${i} values`),u(t.extensiveValues,[`float32`],`${i} extensiveValues`),u(t.threshold,[`float32`],`${i} threshold`),t.values.length!==a*o&&e(i,!1,`values length must equal rows * columnCount; received props.values.length=${t.values.length}`),t.extensiveValues.length!==a&&e(i,!1,`extensiveValues length must equal the weights row count; received props.extensiveValues.length=${t.extensiveValues.length}`),t.threshold.length<1&&e(i,!1,`threshold must hold one value; received props.threshold.length=${t.threshold.length}`),u(p.labels,[`uint32`],`${i} output.labels`),p.evidence&&(u(p.evidence,[`uint32`],`${i} output.evidence`),c(i,`output.evidence.length`,p.evidence.length,W.length)),u(p.status,[`uint32`],`${i} output.status`),u(p.objective,[`float32`],`${i} output.objective`),p.labels.length!==a&&e(i,!1,`output.labels length must equal the weights row count; received output.labels.length=${p.labels.length}`),p.objective.length<1&&e(i,!1,`output.objective must hold one value; received output.objective.length=${p.objective.length}`),p.status.length<U.length&&e(i,!1,`output.status must hold ${U.length} words; received output.status.length=${p.status.length}, GPU_MAX_P_STATUS_LAYOUT.length=${U.length}`),f(i,[p.labels,p.objective,p.status,p.evidence],[t.weights.offsets,t.weights.neighbors,t.weights.weights,t.values,t.extensiveValues,t.threshold,t.parameters,...C(t.weights)]),g(i,p,[[p.objective,p.status]])}getCommandNodes(e){let{id:n,props:c,rowCount:l,columnCount:u,startCount:d,maximumIterations:f}=this,{output:m}=c;s(n,e,[c.parameters,c.weights.offsets,c.weights.neighbors,c.weights.weights,c.values,c.extensiveValues,c.threshold,m.labels,m.objective,m.status,m.evidence,...C(c.weights)]);let g=u+be;p(e,n,{parameters:c.parameters,offsets:c.weights.offsets,neighbors:c.weights.neighbors,weights:c.weights.weights,values:c.values,extensiveValues:c.extensiveValues,threshold:c.threshold,...Object.fromEntries(C(c.weights).map((e,t)=>[`weights loss ${t}`,e])),...m}),se(n,c.weights,_e(e.device)),ce(e,n,c.weights,l);for(let[t,r]of[[`standardized table`,c.standardize===!1?0:l*u*4],[`packed extensive values`,(l+1)*4],[`row state`,d*l*8],[`region phase`,d*l*4],[`region records`,d*l*g*4],[`region sums`,d*l*u*4],[`claims`,d*l*ye*4],[`start state`,d*ve*4],[`control state`,(L.startRecords+d*R)*4],[`remainder component parents`,d*l*4],[`remainder component hooks`,d*l*4],[`remainder component control`,12],[`region scan planes`,l*4],[`round dispatch`,36],[`evaluation summary`,f>0?0:ne.length*4],[`evaluation label offsets`,f>0?0:(l+1)*4],[`evaluation row tile counts`,f>0?0:Math.ceil(l/I)*20],[`evaluation row tile sums`,f>0?0:Math.ceil(l/I)*u*4],[`evaluation label tile counts`,f>0?0:Math.ceil(l/I)*12],[`evaluation reduction carries`,f>0?0:h(l,l)*u*8]])o(e.device,n,t,r,`reduce startCount, rowCount or columnCount`);f>0&&(pe(e,n,l),ee(e,n,l,u,l,!0));let{growthRounds:_,enclaveRounds:ie}=Ee(l,this.maximumGrowthSteps),ae=c.standardize!==!1,x=ae?t(e,`${n}-table`,`float32`,l*u):c.values,S=oe(e,{id:n,operation:`GPUMaxPRegions`,weights:c.weights,rowCount:l}),w=t(e,`${n}-extensive`,`float32`,l+1),T=d*l,E=t(e,`${n}-row-state`,`uint32`,2*T),D=t(e,`${n}-region-phase`,`uint32`,T),O=t(e,`${n}-region-data`,`float32`,T*g),de=t(e,`${n}-region-sums`,`float32`,T*u),k=t(e,`${n}-claims`,`uint32`,T*ye),A=t(e,`${n}-start-state`,`uint32`,d*ve),j=t(e,`${n}-state`,`uint32`,L.startRecords+d*R),M=t(e,`${n}-region-flags`,`uint32`,l),fe=t(e,`${n}-region-ranks`,`uint32`,l),N=f>0,P=N?t(e,`${n}-best-labels`,`uint32`,l):m.labels,he=N?t(e,`${n}-improvement-objective`,`float32`,1):null,F=N?t(e,`${n}-improvement-status`,`uint32`,4):null,V=N?null:t(e,`${n}-evaluation-summary`,`float32`,ne.length),H=i(e,{id:`${n}-round-dispatch`,operation:`GPUMaxPRegions`,shapes:[[T],[T],[T]]}),G=`const ROW_COUNT: u32 = ${l}u;
const ROWS: u32 = ${l}u;
const COLUMN_COUNT: u32 = ${u}u;
const COLUMNS: u32 = ${u}u;
const REGION_STRIDE: u32 = ${g}u;
const REGION_HEADER: u32 = ${be}u;
const START_COUNT: u32 = ${d}u;
const STARTS: u32 = ${d}u;
const NONE: u32 = 0xffffffffu;
const START_STATE_STRIDE: u32 = ${ve}u;
const CLAIM_STRIDE: u32 = ${ye}u;
const PHASE_GROWING: u32 = ${B.growing}u;
const PHASE_COMPLETE: u32 = ${B.complete}u;
const PHASE_FAILED: u32 = ${B.failed}u;
const PHASE_MARKED: u32 = ${B.marked}u;
const TIE_MULTIPLIER: u32 = ${xe}u;
const TIE_INVERSE: u32 = ${Te()}u;
const STATE_INVALID: u32 = ${L.invalid}u;
const STATE_SELECTED: u32 = ${L.selectedStart}u;
const STATE_ROUND: u32 = ${L.round}u;
const STATE_EXPECTED_SIZE: u32 = ${L.expectedSize}u;
const STATE_MOVED: u32 = ${L.moved}u;
const STATE_ENCLAVE_ROUND: u32 = ${L.enclaveRound}u;
const STATE_STARTS: u32 = ${L.startRecords}u;
const START_RECORD: u32 = ${R}u;
const WORD_GROWING: u32 = ${z.growing}u;
const WORD_UNASSIGNED: u32 = ${z.unassigned}u;
const WORD_NEXT_WAVE: u32 = ${z.nextWave}u;
const WORD_WAVE_FRACTION: u32 = ${z.waveFraction}u;
const WORD_CUT_KEY: u32 = ${z.cutKey}u;
const WORD_WAVE_FLAG: u32 = ${z.waveFlag}u;
const WORD_SALT: u32 = ${z.salt}u;
${v}
// Bijective tie order of rows and regions: unique per value, reshuffled by the start's salt.
fn getTie(value: u32, salt: u32) -> u32 { return (value * TIE_MULTIPLIER) ^ salt; }
fn getTieValue(tie: u32, salt: u32) -> u32 { return (tie ^ salt) * TIE_INVERSE; }`,K=`
fn getDistance(start: u32, row: u32, region: u32) -> f32 {
  let regionBase = regionDataOffset + (start * ROWS + region) * REGION_STRIDE;
  var distance = 0.0;
  for (var column = 0u; column < COLUMNS; column++) {
    let mean = regionData[regionBase + REGION_HEADER + column];
    let difference = values[valuesOffset + row * COLUMNS + column] - mean;
    distance += difference * difference;
  }
  return distance;
}`,q=`let start = index / ROWS;
  let row = index - start * ROWS;`,J=e=>H.getGate(e),De=(e,t,n)=>`${H.armWGSL}
  if (!(${e})) { dispatch[dispatchOffset] = 0u; }
  if (!(${t})) { dispatch[dispatchOffset + 3u] = 0u; }
  if (!(${n})) { dispatch[dispatchOffset + 6u] = 0u; }`,Y=(...e)=>e,X=()=>({name:`offsets`,view:S.weights.offsets,type:`u32`,access:`read`}),Z=()=>({name:`neighbors`,view:S.weights.neighbors,type:`u32`,access:`read`}),Q=[...S.nodes,...ae?[le(e,{id:`${n}-standardize`,operation:`GPUMaxPRegions`,values:c.values,scaled:x,rowCount:l,columnCount:u})]:[],a(e,{id:`${n}-initialize`,operation:`GPUMaxPRegions`,variant:`initialize`,invocationCount:6,bindings:[{name:`state`,view:j,type:`u32`,access:`read_write`},{name:`objective`,view:m.objective,type:`f32`,access:`read_write`},{name:`status`,view:m.status,type:`u32`,access:`read_write`}],body:`if (index == 0u) {
    state[stateOffset] = 0u;
    state[stateOffset + 1u] = 0u;
    objective[objectiveOffset] = 0.0;
  }
  status[statusOffset + index] = 0u;`}),a(e,{id:`${n}-pack-extensive`,operation:`GPUMaxPRegions`,variant:`pack-extensive`,invocationCount:l+1,bindings:[{name:`extensive`,view:c.extensiveValues,type:`f32`,access:`read`},{name:`threshold`,view:c.threshold,type:`f32`,access:`read`},{name:`packedValues`,view:w,type:`f32`,access:`read_write`},{name:`status`,view:m.status,type:`atomic<u32>`,access:`read_write`}],declarations:G,body:`var value = threshold[thresholdOffset];
  if (index < ROW_COUNT) { value = extensive[extensiveOffset + index]; }
  if (!isFiniteFloat(value) || value < 0.0) { atomicAdd(&status[statusOffset + 3u], 1u); }
  packedValues[packedValuesOffset + index] = value;`}),a(e,{id:`${n}-validate-rows`,operation:`GPUMaxPRegions`,variant:`parallel-validation`,invocationCount:l,bindings:[{name:`offsets`,view:c.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:c.weights.neighbors,type:`u32`,access:`read`},{name:`values`,view:c.values,type:`f32`,access:`read`},{name:`status`,view:m.status,type:`atomic<u32>`,access:`read_write`}],declarations:G,body:`var invalid = 0u;
  for (var column = 0u; column < COLUMN_COUNT; column++) {
    invalid += select(0u, 1u, !isFiniteFloat(values[valuesOffset + index * COLUMN_COUNT + column]));
  }
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    invalid += select(0u, 1u, neighbors[neighborsOffset + slot] >= ROW_COUNT);
  }
  if (invalid > 0u) { atomicAdd(&status[statusOffset + 3u], invalid); }`}),a(e,{id:`${n}-capture-invalid`,operation:`GPUMaxPRegions`,variant:`capture-invalid`,invocationCount:1,bindings:[{name:`status`,view:m.status,type:`u32`,access:`read`},{name:`state`,view:j,type:`u32`,access:`read_write`}],body:`state[stateOffset] = status[statusOffset + 3u];`}),a(e,{id:`${n}-initialize-control`,operation:`GPUMaxPRegions`,variant:`initialize-control`,invocationCount:I,workgroupSize:I,guardIndex:!1,bindings:[{name:`extensive`,view:w,type:`f32`,access:`read`},{name:`parameters`,view:c.parameters,type:`u32`,access:`read`},{name:`state`,view:j,type:`u32`,access:`read_write`}],declarations:`${G}
${y}
const PURPOSE: u32 = ${b.maxPRegionsSeedOrder.id}u;
var<workgroup> partials: array<f32, ${I}>;`,body:`let lane = localInvocationIndex;
  var sum = 0.0;
  for (var row = lane; row < ROWS; row += ${I}u) {
    sum += extensive[extensiveOffset + row];
  }
  partials[lane] = sum;
  workgroupBarrier();
  for (var stride = ${I/2}u; stride > 0u; stride = stride >> 1u) {
    if (lane < stride) { partials[lane] = partials[lane] + partials[lane + stride]; }
    workgroupBarrier();
  }
  // Every lane holds the total, so every lane derives the same expected region size.
  let mean = partials[0] / f32(ROWS);
  let threshold = extensive[extensiveOffset + ROWS];
  var expectedSize = 1u;
  if (mean > 0.0) {
    expectedSize = u32(clamp(ceil(threshold / mean), 1.0, ${we}.0));
  }
  if (lane < STARTS) {
    let record = stateOffset + STATE_STARTS + lane * START_RECORD;
    state[record + WORD_GROWING] = 0u;
    state[record + WORD_UNASSIGNED] = ROWS;
    state[record + WORD_NEXT_WAVE] = 0u;
    state[record + WORD_WAVE_FRACTION] = bitcast<u32>(${Se} / f32(expectedSize));
    state[record + WORD_CUT_KEY] = 0u;
    state[record + WORD_WAVE_FLAG] = 0u;
    state[record + WORD_SALT] =
      philox4x32(vec4<u32>(NONE, lane, 0u, 0u), vec2<u32>(parameters[parametersOffset], PURPOSE)).y;
  }
  if (lane == 0u) {
    state[stateOffset + STATE_ROUND] = 0u;
    state[stateOffset + STATE_EXPECTED_SIZE] = expectedSize;
    state[stateOffset + STATE_MOVED] = 0u;
    state[stateOffset + STATE_ENCLAVE_ROUND] = 0u;
  }`}),a(e,{id:`${n}-initialize-starts`,operation:`GPUMaxPRegions`,variant:`initialize-starts`,invocationCount:T,bindings:[{name:`rowState`,view:E,type:`u32`,access:`read_write`},{name:`regionPhase`,view:D,type:`u32`,access:`read_write`},{name:`parameters`,view:c.parameters,type:`u32`,access:`read`}],declarations:`${G}
${y}
const PURPOSE: u32 = ${b.maxPRegionsSeedOrder.id}u;`,body:`${q}
  rowState[rowStateOffset + index * 2u] = NONE;
  rowState[rowStateOffset + index * 2u + 1u] =
    philox4x32(vec4<u32>(row, start, 0u, 0u), vec2<u32>(parameters[parametersOffset], PURPOSE)).x;
  regionPhase[regionPhaseOffset + index] = 0u;`})];for(let t=0;t<_;t++){let r=`${n}-round-${t}`;Q.push(a(e,{id:`${r}-control`,operation:`GPUMaxPRegions`,variant:`round-control`,invocationCount:1,bindings:[{name:`state`,view:j,type:`u32`,access:`read_write`},H.binding],declarations:G,body:`let round = state[stateOffset + STATE_ROUND];
  let period = (state[stateOffset + STATE_EXPECTED_SIZE] + 1u) / 2u;
  var anyActive = false;
  var anyWave = false;
  // Every start decides from its own counters, so its construction does not depend on the
  // other starts (a start that has settled never becomes active again).
  for (var start = 0u; start < STARTS; start++) {
    let record = stateOffset + STATE_STARTS + start * START_RECORD;
    let growing = state[record + WORD_GROWING];
    let unassigned = state[record + WORD_UNASSIGNED];
    let isActive = state[stateOffset + STATE_INVALID] == 0u && (growing > 0u || unassigned > 0u);
    let isWave = isActive && unassigned > 0u && (growing == 0u || round >= state[record + WORD_NEXT_WAVE]);
    if (isWave) {
      let fraction = bitcast<f32>(state[record + WORD_WAVE_FRACTION]);
      state[record + WORD_CUT_KEY] = select(u32(fraction * 4294967040.0), NONE, fraction >= 1.0);
      state[record + WORD_NEXT_WAVE] = round + period;
      state[record + WORD_WAVE_FRACTION] = bitcast<u32>(min(1.0, fraction * ${Ce}));
    }
    state[record + WORD_WAVE_FLAG] = select(0u, 1u, isWave);
    anyActive = anyActive || isActive;
    anyWave = anyWave || isWave;
  }
  ${De(`anyActive`,`anyWave`,`false`)}
  if (anyActive) { state[stateOffset + STATE_ROUND] = round + 1u; }`}),a(e,{id:`${r}-reset`,operation:`GPUMaxPRegions`,variant:`round-reset`,invocationCount:T,bindings:[{name:`claims`,view:k,type:`u32`,access:`read_write`}],declarations:G,body:`for (var word = 0u; word < CLAIM_STRIDE; word++) { claims[claimsOffset + index * CLAIM_STRIDE + word] = NONE; }`,...J(0)}),a(e,{id:`${r}-seed-mark`,operation:`GPUMaxPRegions`,variant:`seed-mark`,invocationCount:T,bindings:Y(X(),Z(),{name:`rowState`,view:E,type:`u32`,access:`read`},{name:`regionPhase`,view:D,type:`u32`,access:`read_write`},{name:`state`,view:j,type:`u32`,access:`read`}),declarations:G,body:`${q}
  let stateBase = rowStateOffset + start * ROWS * 2u;
  let phaseBase = regionPhaseOffset + start * ROWS;
  let record = stateOffset + STATE_STARTS + start * START_RECORD;
  if (state[record + WORD_WAVE_FLAG] == 0u) { return; }
  let cutKey = state[record + WORD_CUT_KEY];
  let key = rowState[stateBase + row * 2u + 1u];
  if (rowState[stateBase + row * 2u] != NONE || key > cutKey) { return; }
  var blocked = false;
  for (var slot = offsets[offsetsOffset + row]; slot < offsets[offsetsOffset + row + 1u] && !blocked; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    if (neighbor == row) { continue; }
    let neighborLabel = rowState[stateBase + neighbor * 2u];
    if (neighborLabel != NONE) {
      blocked = regionPhase[phaseBase + neighborLabel] == PHASE_GROWING;
    } else {
      let neighborKey = rowState[stateBase + neighbor * 2u + 1u];
      blocked = neighborKey <= cutKey && (neighborKey < key || (neighborKey == key && neighbor < row));
    }
  }
  if (!blocked) { regionPhase[phaseBase + row] = PHASE_MARKED; }`,...J(1)}),a(e,{id:`${r}-seed-commit`,operation:`GPUMaxPRegions`,variant:`seed-commit`,invocationCount:T,bindings:Y({name:`rowState`,view:E,type:`u32`,access:`read_write`},{name:`regionPhase`,view:D,type:`u32`,access:`read_write`},{name:`regionData`,view:O,type:`f32`,access:`read_write`},{name:`values`,view:x,type:`f32`,access:`read`},{name:`regionSums`,view:de,type:`f32`,access:`read_write`},{name:`extensive`,view:w,type:`f32`,access:`read`},{name:`state`,view:j,type:`atomic<u32>`,access:`read_write`}),declarations:G,body:`${q}
  if (regionPhase[regionPhaseOffset + index] != PHASE_MARKED) { return; }
  rowState[rowStateOffset + index * 2u] = row;
  let regionBase = regionDataOffset + index * REGION_STRIDE;
  let rowExtensive = extensive[extensiveOffset + row];
  regionData[regionBase] = 1.0;
  regionData[regionBase + 1u] = rowExtensive;
  regionData[regionBase + 2u] = 0.0;
  for (var column = 0u; column < COLUMNS; column++) {
    let value = values[valuesOffset + row * COLUMNS + column];
    regionData[regionBase + REGION_HEADER + column] = value;
    regionSums[regionSumsOffset + index * COLUMNS + column] = value;
  }
  let record = stateOffset + STATE_STARTS + start * START_RECORD;
  atomicSub(&state[record + WORD_UNASSIGNED], 1u);
  if (rowExtensive >= extensive[extensiveOffset + ROWS]) {
    regionPhase[regionPhaseOffset + index] = PHASE_COMPLETE;
  } else {
    regionPhase[regionPhaseOffset + index] = PHASE_GROWING;
    atomicAdd(&state[record + WORD_GROWING], 1u);
  }`,...J(1)}));for(let t of[1,2])Q.push(a(e,{id:`${r}-propose-${t}`,operation:`GPUMaxPRegions`,variant:`propose-${t}`,invocationCount:T,bindings:Y(X(),Z(),{name:`rowState`,view:E,type:`u32`,access:`read`},{name:`regionPhase`,view:D,type:`u32`,access:`read`},{name:`regionData`,view:O,type:`f32`,access:`read`},{name:`values`,view:x,type:`f32`,access:`read`},{name:`claims`,view:k,type:`atomic<u32>`,access:`read_write`},{name:`state`,view:j,type:`u32`,access:`read`}),declarations:`${G}${K}`,body:`${q}
  let stateBase = rowStateOffset + start * ROWS * 2u;
  let phaseBase = regionPhaseOffset + start * ROWS;
  if (rowState[stateBase + row * 2u] != NONE) { return; }
  var priority = 0u;
  for (var slot = offsets[offsetsOffset + row]; slot < offsets[offsetsOffset + row + 1u]; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    priority += select(0u, 1u, neighbor != row && rowState[stateBase + neighbor * 2u] == NONE);
  }
  priority = min(priority, 63u);
  let salt = state[stateOffset + STATE_STARTS + start * START_RECORD + WORD_SALT];
  for (var slot = offsets[offsetsOffset + row]; slot < offsets[offsetsOffset + row + 1u]; slot++) {
    let region = rowState[stateBase + neighbors[neighborsOffset + slot] * 2u];
    if (region == NONE || regionPhase[phaseBase + region] != PHASE_GROWING) { continue; }
    // Fewest unassigned neighbors first, then nearest to the region mean (positive float bits
    // order like the values; the low six bits are dropped to make room for the priority).
    let key = (priority << 26u) | (bitcast<u32>(getDistance(start, row, region)) >> 6u);
    let claimBase = claimsOffset + (start * ROWS + region) * CLAIM_STRIDE;
    ${t===1?`atomicMin(&claims[claimBase], key);`:`if (key == atomicLoad(&claims[claimBase])) { atomicMin(&claims[claimBase + 1u], getTie(row, salt)); }`}
  }`,...J(0)}));for(let t of[1,2])Q.push(a(e,{id:`${r}-claim-${t}`,operation:`GPUMaxPRegions`,variant:`claim-${t}`,invocationCount:T,bindings:Y({name:`regionPhase`,view:D,type:`u32`,access:`read`},{name:`claims`,view:k,type:`atomic<u32>`,access:`read_write`},{name:`state`,view:j,type:`u32`,access:`read`}),declarations:G,body:`${q}
  if (regionPhase[regionPhaseOffset + index] != PHASE_GROWING) { return; }
  let ownBase = claimsOffset + index * CLAIM_STRIDE;
  let bestKey = atomicLoad(&claims[ownBase]);
  if (bestKey == NONE) { return; }
  let salt = state[stateOffset + STATE_STARTS + start * START_RECORD + WORD_SALT];
  let claimedRow = getTieValue(atomicLoad(&claims[ownBase + 1u]), salt);
  let targetBase = claimsOffset + (start * ROWS + claimedRow) * CLAIM_STRIDE;
  ${t===1?`atomicMin(&claims[targetBase + 2u], bestKey);`:`if (bestKey == atomicLoad(&claims[targetBase + 2u])) { atomicMin(&claims[targetBase + 3u], getTie(row, salt)); }`}`,...J(0)}));Q.push(a(e,{id:`${r}-commit`,operation:`GPUMaxPRegions`,variant:`commit`,invocationCount:T,bindings:Y({name:`rowState`,view:E,type:`u32`,access:`read_write`},{name:`regionPhase`,view:D,type:`u32`,access:`read_write`},{name:`regionData`,view:O,type:`f32`,access:`read_write`},{name:`values`,view:x,type:`f32`,access:`read`},{name:`regionSums`,view:de,type:`f32`,access:`read_write`},{name:`extensive`,view:w,type:`f32`,access:`read`},{name:`claims`,view:k,type:`u32`,access:`read`},{name:`state`,view:j,type:`atomic<u32>`,access:`read_write`}),declarations:`${G}${K}`,body:`${q}
  if (regionPhase[regionPhaseOffset + index] != PHASE_GROWING) { return; }
  let ownBase = claimsOffset + index * CLAIM_STRIDE;
  if (claims[ownBase] == NONE) {
    // No frontier row is left and the threshold is not reached.
    regionPhase[regionPhaseOffset + index] = PHASE_FAILED;
    atomicSub(&state[stateOffset + STATE_STARTS + start * START_RECORD + WORD_GROWING], 1u);
    return;
  }
  let record = stateOffset + STATE_STARTS + start * START_RECORD;
  let salt = atomicLoad(&state[record + WORD_SALT]);
  let claimedRow = getTieValue(claims[ownBase + 1u], salt);
  if (claims[claimsOffset + (start * ROWS + claimedRow) * CLAIM_STRIDE + 3u] != getTie(row, salt)) { return; }
  let regionBase = regionDataOffset + index * REGION_STRIDE;
  let count = regionData[regionBase];
  // Incremental squared deviation about the mean: n / (n + 1) times the squared distance.
  regionData[regionBase + 2u] = regionData[regionBase + 2u] + (count / (count + 1.0)) * getDistance(start, claimedRow, row);
  regionData[regionBase] = count + 1.0;
  regionData[regionBase + 1u] = regionData[regionBase + 1u] + extensive[extensiveOffset + claimedRow];
  for (var column = 0u; column < COLUMNS; column++) {
    let sumIndex = regionSumsOffset + index * COLUMNS + column;
    let sum = regionSums[sumIndex] + values[valuesOffset + claimedRow * COLUMNS + column];
    regionSums[sumIndex] = sum;
    regionData[regionBase + REGION_HEADER + column] = sum / (count + 1.0);
  }
  rowState[rowStateOffset + (start * ROWS + claimedRow) * 2u] = row;
  atomicSub(&state[record + WORD_UNASSIGNED], 1u);
  if (regionData[regionBase + 1u] >= extensive[extensiveOffset + ROWS]) {
    regionPhase[regionPhaseOffset + index] = PHASE_COMPLETE;
    atomicSub(&state[record + WORD_GROWING], 1u);
  }`,...J(0)}))}Q.push(a(e,{id:`${n}-freeze-growth-scores`,operation:`GPUMaxPRegions`,variant:`freeze-growth-scores`,invocationCount:d*I,workgroupSize:I,guardIndex:!1,bindings:[{name:`regionPhase`,view:D,type:`u32`,access:`read`},{name:`regionData`,view:O,type:`f32`,access:`read`},{name:`startState`,view:A,type:`u32`,access:`read_write`}],declarations:`${G}
var<workgroup> growthPartials: array<f32, ${I}>;`,body:`let lane = localInvocationIndex;
  let start = index / ${I}u;
  var sum = 0.0;
  for (var row = lane; row < ROWS; row += ${I}u) {
    if (regionPhase[regionPhaseOffset + start * ROWS + row] != 0u) {
      sum += regionData[regionDataOffset + (start * ROWS + row) * REGION_STRIDE + 2u];
    }
  }
  growthPartials[lane] = sum;
  workgroupBarrier();
  for (var stride = ${I/2}u; stride > 0u; stride = stride >> 1u) {
    if (lane < stride) { growthPartials[lane] += growthPartials[lane + stride]; }
    workgroupBarrier();
  }
  if (lane == 0u) { startState[startStateOffset + start * START_STATE_STRIDE + 2u] = bitcast<u32>(growthPartials[0]); }`}));for(let t=0;t<ie;t++){let r=`${n}-enclave-${t}`;Q.push(a(e,{id:`${r}-control`,operation:`GPUMaxPRegions`,variant:`enclave-control`,invocationCount:1,bindings:[{name:`state`,view:j,type:`u32`,access:`read_write`},H.binding],declarations:G,body:`let enclaveRound = state[stateOffset + STATE_ENCLAVE_ROUND];
  let isActive = state[stateOffset + STATE_INVALID] == 0u && (enclaveRound == 0u || state[stateOffset + STATE_MOVED] > 0u);
  ${De(`false`,`false`,`isActive`)}
  state[stateOffset + STATE_MOVED] = 0u;
  state[stateOffset + STATE_ENCLAVE_ROUND] = enclaveRound + 1u;`}),a(e,{id:`${r}-propose`,operation:`GPUMaxPRegions`,variant:`enclave-propose`,invocationCount:T,bindings:Y(X(),Z(),{name:`rowState`,view:E,type:`u32`,access:`read`},{name:`regionPhase`,view:D,type:`u32`,access:`read`},{name:`regionData`,view:O,type:`f32`,access:`read`},{name:`values`,view:x,type:`f32`,access:`read`},{name:`claims`,view:k,type:`u32`,access:`read_write`},{name:`state`,view:j,type:`u32`,access:`read`}),declarations:`${G}${K}`,body:`${q}
  let stateBase = rowStateOffset + start * ROWS * 2u;
  let phaseBase = regionPhaseOffset + start * ROWS;
  let label = rowState[stateBase + row * 2u];
  var bestRegion = NONE;
  if (label == NONE || regionPhase[phaseBase + label] != PHASE_COMPLETE) {
    let salt = state[stateOffset + STATE_STARTS + start * START_RECORD + WORD_SALT];
    var bestKey = NONE;
    var bestTie = NONE;
    for (var slot = offsets[offsetsOffset + row]; slot < offsets[offsetsOffset + row + 1u]; slot++) {
      let region = rowState[stateBase + neighbors[neighborsOffset + slot] * 2u];
      if (region == NONE || regionPhase[phaseBase + region] != PHASE_COMPLETE) { continue; }
      let key = bitcast<u32>(getDistance(start, row, region));
      let tie = getTie(region, salt);
      if (key < bestKey || (key == bestKey && tie < bestTie)) {
        bestKey = key;
        bestTie = tie;
        bestRegion = region;
      }
    }
  }
  claims[claimsOffset + index * CLAIM_STRIDE + 3u] = bestRegion;`,...J(2)}),a(e,{id:`${r}-commit`,operation:`GPUMaxPRegions`,variant:`enclave-commit`,invocationCount:T,bindings:Y({name:`rowState`,view:E,type:`u32`,access:`read_write`},{name:`claims`,view:k,type:`u32`,access:`read`},{name:`state`,view:j,type:`atomic<u32>`,access:`read_write`}),declarations:G,body:`let proposal = claims[claimsOffset + index * CLAIM_STRIDE + 3u];
  if (proposal == NONE) { return; }
  rowState[rowStateOffset + index * 2u] = proposal;
  atomicAdd(&state[stateOffset + STATE_MOVED], 1u);`,...J(2)}))}let $;if(m.evidence){$=t(e,`${n}-enclave-pending`,`uint32`,T),Q.push(a(e,{id:`${n}-enclave-pending`,operation:`GPUMaxPRegions`,invocationCount:T,bindings:[X(),Z(),{name:`rowState`,view:E,type:`u32`,access:`read`},{name:`regionPhase`,view:D,type:`u32`,access:`read`},{name:`pendingRows`,view:$,type:`u32`,access:`read_write`}],declarations:G,body:`${q}
  let stateBase = rowStateOffset + start * ROWS * 2u;
  let phaseBase = regionPhaseOffset + start * ROWS;
  let label = rowState[stateBase + row * 2u];
  var pending = 0u;
  if (label == NONE || regionPhase[phaseBase + label] != PHASE_COMPLETE) {
    for (var slot = offsets[offsetsOffset + row]; slot < offsets[offsetsOffset + row + 1u]; slot++) {
      let neighborLabel = rowState[stateBase + neighbors[neighborsOffset + slot] * 2u];
      if (neighborLabel != NONE && regionPhase[phaseBase + neighborLabel] == PHASE_COMPLETE) { pending = 1u; }
    }
  }
  pendingRows[pendingRowsOffset + index] = pending;`}));let r=l,i=0;for(;r>1;){let o=Math.ceil(r/256),s=t(e,`${n}-enclave-pending-${i}`,`uint32`,d*o);Q.push(a(e,{id:`${n}-enclave-pending-stage-${i++}`,operation:`GPUMaxPRegions`,invocationCount:d*o,bindings:[{name:`input`,view:$,type:`u32`,access:`read`},{name:`output`,view:s,type:`u32`,access:`read_write`}],body:`let start = index / ${o}u;
  let tile = index % ${o}u;
  var pending = 0u;
  for (var item = tile * 256u; item < min((tile + 1u) * 256u, ${r}u); item++) {
    pending |= input[inputOffset + start * ${r}u + item];
  }
  output[outputOffset + index] = pending;`})),$=s,r=o}}Q.push(...ge(e,{id:n,rowCount:l,startCount:d,weights:S.weights,rowState:E,regionPhase:D,claims:k})),Q.push(a(e,{id:`${n}-finalize-starts`,operation:`GPUMaxPRegions`,variant:`finalize-starts`,invocationCount:d*I,workgroupSize:I,guardIndex:!1,bindings:[{name:`rowState`,view:E,type:`u32`,access:`read_write`},{name:`regionPhase`,view:D,type:`u32`,access:`read_write`},{name:`claims`,view:k,type:`atomic<u32>`,access:`read_write`},{name:`startState`,view:A,type:`u32`,access:`read_write`},{name:`extensive`,view:w,type:`f32`,access:`read`},{name:`state`,view:j,type:`u32`,access:`read`}],declarations:`${G}
var<workgroup> countScratch: array<u32, ${I}>;

// Sum of one value per lane over the workgroup in a fixed order, available to every lane.
fn reduceCount(lane: u32, value: u32) -> u32 {
  countScratch[lane] = value;
  workgroupBarrier();
  for (var stride = ${I/2}u; stride > 0u; stride = stride >> 1u) {
    if (lane < stride) { countScratch[lane] = countScratch[lane] + countScratch[lane + stride]; }
    workgroupBarrier();
  }
  let total = countScratch[0];
  workgroupBarrier();
  return total;
}`,body:`let lane = localInvocationIndex;
  // One workgroup per start, so \`start\` is uniform across the workgroup.
  let start = index / ${I}u;
  let stateBase = rowStateOffset + start * ROWS * 2u;
  let phaseBase = regionPhaseOffset + start * ROWS;
  let claimBase = claimsOffset + start * ROWS * CLAIM_STRIDE;
  for (var row = lane; row < ROWS; row += ${I}u) {
    atomicStore(&claims[claimBase + row * CLAIM_STRIDE], 0u);
  }
  storageBarrier();
  workgroupBarrier();
  for (var row = lane; row < ROWS; row += ${I}u) {
    var label = rowState[stateBase + row * 2u];
    if (label == NONE) {
      // Nobody reached this row: classify its singleton by the actual extensive floor.
      label = row;
      rowState[stateBase + row * 2u] = row;
      regionPhase[phaseBase + row] = select(PHASE_FAILED, PHASE_COMPLETE,
        state[stateOffset + STATE_INVALID] == 0u &&
        extensive[extensiveOffset + row] >= extensive[extensiveOffset + ROWS]);
    }
    atomicStore(&claims[claimBase + label * CLAIM_STRIDE], 1u);
  }
  storageBarrier();
  workgroupBarrier();
  var regions = 0u;
  var infeasible = 0u;
  for (var row = lane; row < ROWS; row += ${I}u) {
    if (atomicLoad(&claims[claimBase + row * CLAIM_STRIDE]) == 1u) {
      regions += 1u;
      infeasible += select(1u, 0u, regionPhase[phaseBase + row] == PHASE_COMPLETE);
    }
  }
  let regionTotal = reduceCount(lane, regions);
  let infeasibleTotal = reduceCount(lane, infeasible);
  if (lane == 0u) {
    let base = startStateOffset + start * START_STATE_STRIDE;
    startState[base] = regionTotal;
    startState[base + 1u] = infeasibleTotal;
    startState[base + 3u] = 0u;
  }`}),a(e,{id:`${n}-select-start`,operation:`GPUMaxPRegions`,variant:`select-start`,invocationCount:1,bindings:[{name:`startState`,view:A,type:`u32`,access:`read`},{name:`state`,view:j,type:`u32`,access:`read_write`}],declarations:G,body:`var best = 0u;
  for (var start = 1u; start < START_COUNT; start++) {
    let base = startStateOffset + start * START_STATE_STRIDE;
    let bestBase = startStateOffset + best * START_STATE_STRIDE;
    let infeasible = startState[base + 1u];
    let bestInfeasible = startState[bestBase + 1u];
    let regionCount = startState[base];
    let bestRegionCount = startState[bestBase];
    let within = bitcast<f32>(startState[base + 2u]);
    let bestWithin = bitcast<f32>(startState[bestBase + 2u]);
    if (infeasible < bestInfeasible ||
        (infeasible == bestInfeasible && (regionCount > bestRegionCount ||
        (regionCount == bestRegionCount && within < bestWithin)))) {
      best = start;
    }
  }
  state[stateOffset + STATE_SELECTED] = best;`}),a(e,{id:`${n}-region-flags`,operation:`GPUMaxPRegions`,variant:`region-flags`,invocationCount:l,bindings:[{name:`claims`,view:k,type:`u32`,access:`read`},{name:`state`,view:j,type:`u32`,access:`read`},{name:`flags`,view:M,type:`u32`,access:`read_write`}],declarations:G,body:`flags[flagsOffset + index] = claims[claimsOffset + (state[stateOffset + STATE_SELECTED] * ROWS + index) * CLAIM_STRIDE];`}),...new r({id:`${n}-region-ranks`,input:M,output:fe}).getCommandNodes(e),a(e,{id:`${n}-copy-best`,operation:`GPUMaxPRegions`,variant:`copy-best`,invocationCount:l,bindings:[{name:`rowState`,view:E,type:`u32`,access:`read`},{name:`ranks`,view:fe,type:`u32`,access:`read`},{name:`state`,view:j,type:`u32`,access:`read`},{name:`labelsOut`,view:P,type:`u32`,access:`read_write`}],declarations:G,body:`labelsOut[labelsOutOffset + index] = ranks[ranksOffset + rowState[rowStateOffset + (state[stateOffset + STATE_SELECTED] * ROWS + index) * 2u]];`}));let Oe;if(N){Q.push(...new te({id:`${n}-improvement`,weights:S.weights,values:x,columnCount:u,standardize:!1,extensiveValues:c.extensiveValues,extensiveThreshold:c.threshold,initialLabels:P,regionCapacity:l,maximumIterations:f,parameters:c.parameters,output:{labels:m.labels,objective:he,status:F}}).getCommandNodes(e));let t=me(e,n,m.labels,c.extensiveValues,c.threshold);Q.push(...t.nodes),Oe=t.count}else Q.push(...new re({id:`${n}-evaluation`,values:x,columnCount:u,labels:P,labelCapacity:l,output:{summary:V}}).getCommandNodes(e));return Q.push(a(e,{id:`${n}-publish`,operation:`GPUMaxPRegions`,variant:`publish`,invocationCount:1,bindings:[{name:`startState`,view:A,type:`u32`,access:`read`},{name:`state`,view:j,type:`u32`,access:`read`},{name:`objective`,view:m.objective,type:`f32`,access:`read_write`},{name:`status`,view:m.status,type:`u32`,access:`read_write`},N?{name:`improvementObjective`,view:he,type:`f32`,access:`read`}:{name:`evaluationSummary`,view:V,type:`f32`,access:`read`},...N?[{name:`improvementStatus`,view:F,type:`u32`,access:`read`},{name:`finalInfeasible`,view:Oe,type:`u32`,access:`read`}]:[]],declarations:G,body:`let best = state[stateOffset + STATE_SELECTED];
  let base = startStateOffset + best * START_STATE_STRIDE;
  var invalid = state[stateOffset + STATE_INVALID];
  ${N?`// Only an improvement-phase rejection (not already a max-p invalid input) adds to the count.
  invalid = max(invalid, improvementStatus[improvementStatusOffset + 3u]);
  let improvementIterationCount = improvementStatus[improvementStatusOffset];
  let withinSquares = improvementObjective[improvementObjectiveOffset];`:`let improvementIterationCount = 0u;
  let withinSquares = evaluationSummary[evaluationSummaryOffset + ${ne.withinSumOfSquares}u];`}
  let infeasible = ${N?`select(finalInfeasible[finalInfeasibleOffset], startState[base + 1u], invalid > 0u)`:`startState[base + 1u]`};
  objective[objectiveOffset] = select(withinSquares, 0.0, invalid > 0u);
  status[statusOffset] = select(startState[base], 0u, invalid > 0u);
  status[statusOffset + 1u] = select(0u, 1u, infeasible == 0u && invalid == 0u);
  status[statusOffset + 2u] = infeasible;
  status[statusOffset + 3u] = invalid;
  status[statusOffset + 4u] = best;
  status[statusOffset + ${U.improvementIterationCount}u] = improvementIterationCount;`})),m.evidence&&Q.push(a(e,{id:`${n}-evidence`,operation:`GPUMaxPRegions`,invocationCount:W.length,bindings:[{name:`state`,view:j,type:`u32`,access:`read`},{name:`status`,view:m.status,type:`u32`,access:`read`},{name:`enclavePending`,view:$,type:`u32`,access:`read`},...N?[{name:`improvement`,view:F,type:`u32`,access:`read`}]:[],{name:`evidence`,view:m.evidence,type:`u32`,access:`read_write`}],declarations:G,body:`var value = 0u;
  if (status[statusOffset + 3u] == 0u) {
    let record = stateOffset + STATE_STARTS + state[stateOffset + STATE_SELECTED] * START_RECORD;
    let constructionPending = state[record + WORD_GROWING] > 0u || state[record + WORD_UNASSIGNED] > 0u || enclavePending[enclavePendingOffset + state[stateOffset + STATE_SELECTED]] != 0u;
    if (index == 0u) { value = select(0u, 1u, constructionPending); }
    if (index == 1u) { value = select(1u, 0u, constructionPending); }
    ${N?`if (index == 2u) { value = 1u; } if (index == 3u) { value = improvement[improvementOffset + 1u]; } if (index == 4u) { value = improvement[improvementOffset + 2u]; }`:``}
  }
  evidence[evidenceOffset + index] = value;`})),Q.push(...ue(e,n,`GPUMaxPRegions`,c.weights,[{view:m.labels,length:l,value:`missing`},{view:m.objective,length:1,value:`nan`},{view:m.status,length:U.length,value:`zero`},...m.evidence?[{view:m.evidence,length:W.length,value:`zero`}]:[]])),Q}},K=[.04,.03,.96,.2],q=4e4,J=O({parameters:j,caption:`The most regions that each reach the population threshold; the bars are the regions' populations.`,createInputs:({world:e})=>N(k(7),e,8,2),build(e,t,n){let{tracts:r,attributes:i,columnCount:a,population:o}=t,s=e.allocate(`threshold`,`float32`,1),c=e.upload(`parameters`,`uint32`,H({seed:n.seed})),l=e.allocate(`labels`,`uint32`,r.count);return e.graph.add(new G({weights:A(e,r.contiguity),values:e.upload(`attributes`,`float32`,i).view,columnCount:a,standardize:!0,extensiveValues:e.upload(`population`,`float32`,o).view,threshold:s.view,startCount:n.startCount,parameters:c.view,output:{labels:l.view,objective:e.allocate(`objective`,`float32`,1).view,status:e.allocate(`status`,`uint32`,U.length).view}})),{outputs:{labels:l,...M(e,r)},update:e=>s.write(Float32Array.of(e.threshold))}},rebuildOn:[`startCount`,`seed`],async afterRun({outputs:e,inputs:t,upload:n}){let r=await e.labels.buffer.readAsync(),i=new Uint32Array(r.buffer,r.byteOffset,t.tracts.count),a=new Map;i.forEach((e,n)=>{e<t.tracts.count&&a.set(e,(a.get(e)??0)+t.population[n])});let o=new Float32Array(t.tracts.count);return[...a.values()].sort((e,t)=>t-e).forEach((e,t)=>o[t]=e),{bars:n(`region-population`,`float32`,o),regionCount:a.size}},interaction:de(j,{kind:`level`,hint:`set the threshold`,x:`threshold`,decorate:(e,t,{world:n})=>{let r=K[1]+e.threshold/q*(K[3]-K[1]);return{glyphs:[{shape:`line`,from:[K[0]*n.width,r],to:[K[2]*n.width,r]}],readout:`threshold ${e.threshold.toLocaleString(`en-US`)} residents per region`}}}),draw:({inputs:e,outputs:t,extra:n})=>[...fe(e,t,t.labels),{layer:`chart`,kind:`bars`,values:n.bars,range:[0,q],rectangle:K,ramp:`sequential`}]});export{J as default};