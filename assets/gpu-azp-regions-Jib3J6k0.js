import{i as e,t}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{o as n,r}from"./analysis-validation-error-CvcPbFHS.js";import{d as i,m as a,n as o}from"./construction-snapshot-DoJVhTks.js";import{t as s}from"./hash-uint32-wL4xFYeV.js";import{t as c}from"./gpu-sort-DJW-ayr2.js";import{o as l,s as u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as ee}from"./sorted-segment-offsets-CEdZBaHs.js";import{a as te}from"./sorted-segment-sums-CXGMYNg_.js";import{C as d,D as f,O as p,_ as m,f as h,j as g,v as _,w as v}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as ne}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as y}from"./spatial-output-validation-j0DABPkV.js";import{c as b}from"./spatial-weights-PUAK1p6Y.js";import{d as x}from"./wgsl-common-BKrfDSni.js";import{a as S,i as C,n as re,o as ie,r as ae,s as oe,t as se}from"./regionalization-inputs-C-2B3rKt.js";import{n as w}from"./regionalization-command-budget-BFn_8OgY.js";import{n as ce,r as T}from"./regional-moment-wgsl-BUdJYT1Y.js";import{i as E}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{o as D}from"./weights-construction-snapshot-BSTQgOz3.js";var O=256;function le(r,i){let o=Math.ceil(i.inputCount/2),s=r.createDataView(i.input.buffer,{format:`float32`,length:i.inputCount}),c=r.createDataView(i.output.buffer,{format:`float32`,length:o}),l=t(`GPUAZPRegions`,o,O,r.device.limits.maxComputeWorkgroupsPerDimension);return n({id:i.id,resources:[{buffer:s,usage:`storage-read`},{buffer:c,usage:`storage-read-write`}],workload:{operation:`GPUAZPRegions`,variant:`deterministic-objective-reduction`,commandCount:1,maximumInvocationCount:o,maximumWorkgroupCount:l.x*l.y*l.z},compile:({device:t})=>{let n=new e(t,{id:`azp-objective-reduction`,source:k,shaderLayout:{bindings:[{name:`valuesIn`,type:`read-only-storage`,group:0,location:0},{name:`valuesOut`,type:`storage`,group:0,location:1}]}});return{encode:({computePass:e,getBuffer:t})=>n.dispatch(e,{bindings:{valuesIn:a(s,t),valuesOut:a(c,t)},x:l.x,y:l.y,z:l.z}),destroy:()=>n.destroy()}}})}var k=`
@group(0) @binding(0) var<storage, read> valuesIn: array<f32>;
@group(0) @binding(1) var<storage, read_write> valuesOut: array<f32>;

@compute @workgroup_size(${O})
fn main(
  @builtin(workgroup_id) workgroupIndex: vec3<u32>,
  @builtin(num_workgroups) workgroupCount: vec3<u32>,
  @builtin(local_invocation_index) lane: u32
) {
  let index = (workgroupIndex.x + workgroupCount.x * (workgroupIndex.y + workgroupCount.y * workgroupIndex.z)) * ${O}u + lane;
  if (index >= arrayLength(&valuesOut)) { return; }
  let left = 2u * index;
  var total = valuesIn[left];
  if (left + 1u < arrayLength(&valuesIn)) { total += valuesIn[left + 1u]; }
  valuesOut[index] = total;
}`,A=256,j=16;function M(e,t,n,r,i,a){for(let[o,s]of[[`AZP attribute table`,n*r*4],[`AZP region records`,i*(r+1+Number(a))*4],[`AZP state`,(a?n+3:2)*4],[`AZP move records`,n*8],[`AZP claims`,i*16],[`AZP region offsets`,(i+1)*4],[`AZP sort histogram`,n>A?Math.ceil(n/A)*j*4:0],[`AZP iteration dispatch`,24]])d(e.device,t,o,s,`reduce rows, columns or regionCapacity`)}function ue(e){return h(e,4)}var de=4e-6,N=256,P=1;function F(e={}){return C(`GPUAZPRegions`,e.seed)}var I={iterationCount:0,converged:1,iterationLimitReached:2,invalidCount:3,length:4};function L(e){return e===0?`statusOffset`:`statusOffset + ${e}u`}var R=class{estimatedCommandNodeCount;id;props;rowCount;columnCount;constructor(e){let t=o(e,[`id`,`weights`,`values`,`columnCount`,`standardize`,`extensiveValues`,`extensiveThreshold`,`initialLabels`,`regionCapacity`,`minimumRegionSize`,`maximumIterations`,`parameters`,`output`]);e=Object.freeze({...t,weights:D(t.weights),output:o(t.output,[`labels`,`objective`,`status`])}),this.id=e.id??`azp-regions`,this.props=e,this.rowCount=b(this.id,e.weights),T(this.id,e.weights),this.columnCount=e.columnCount??1;let{id:n,rowCount:i,columnCount:a}=this,{output:s}=e;m(n,`columnCount`,a,1,8),m(n,`regionCapacity`,e.regionCapacity,2,i),m(n,`maximumIterations`,e.maximumIterations,1,256),this.estimatedCommandNodeCount=w(i,e.maximumIterations)+3*E(e.weights).length,_(n,this.estimatedCommandNodeCount),m(n,`minimumRegionSize`,e.minimumRegionSize??1),S(n,e.parameters,P),g(e.values,[`float32`],`${n} values`),e.values.length!==i*a&&r(n,!1,`values length must equal rows * columnCount; received props.values.length=${e.values.length}`),!!e.extensiveValues!=!!e.extensiveThreshold&&r(n,!1,`extensiveValues and extensiveThreshold are required together`),e.extensiveValues&&e.extensiveThreshold&&(g(e.extensiveValues,[`float32`],`${n} extensiveValues`),g(e.extensiveThreshold,[`float32`],`${n} extensiveThreshold`),e.extensiveValues.length!==i&&r(n,!1,`extensiveValues length must equal the weights row count; received props.extensiveValues.length=${e.extensiveValues.length}`),e.extensiveThreshold.length<1&&r(n,!1,`extensiveThreshold must hold one value; received props.extensiveThreshold.length=${e.extensiveThreshold.length}`));for(let[t,r]of[[`initialLabels`,e.initialLabels],[`output.labels`,s.labels],[`output.status`,s.status]])g(r,[`uint32`],`${n} ${t}`);(e.initialLabels.length!==i||s.labels.length!==i)&&r(n,!1,`label views must equal the weights row count; received props.initialLabels.length=${e.initialLabels.length}, output.labels.length=${s.labels.length}`),g(s.objective,[`float32`],`${n} output.objective`),s.objective.length<1&&r(n,!1,`output.objective must hold one value; received output.objective.length=${s.objective.length}`),s.status.length<I.length&&r(n,!1,`output.status must hold ${I.length} words; received output.status.length=${s.status.length}, GPU_AZP_STATUS_LAYOUT.length=${I.length}`),v(n,[s.labels,s.objective,s.status],[e.parameters,e.weights.offsets,e.weights.neighbors,e.weights.weights,e.values,e.initialLabels,e.extensiveValues,e.extensiveThreshold,...E(e.weights)]),y(n,s,[[s.labels,s.status],[s.objective,s.status],{read:[s.labels],write:[s.status]},{read:[s.status],write:[s.objective]}])}getCommandNodes(e){let{id:t,props:n,rowCount:r,columnCount:a}=this,{output:o}=n;f(t,e,[n.parameters,n.weights.offsets,n.weights.neighbors,n.weights.weights,n.values,n.initialLabels,n.extensiveValues,n.extensiveThreshold,o.labels,o.objective,o.status,...E(n.weights)]),ne(e,t,{parameters:n.parameters,offsets:n.weights.offsets,neighbors:n.weights.neighbors,weights:n.weights.weights,values:n.values,initialLabels:n.initialLabels,extensiveValues:n.extensiveValues,extensiveThreshold:n.extensiveThreshold,...Object.fromEntries(E(n.weights).map((e,t)=>[`weights loss ${t}`,e])),...o}),ie(t,n.weights,ae(e.device)),oe(e,t,n.weights,r),M(e,t,r,a,n.regionCapacity,!!n.extensiveValues);let d=ue(e.device);p(t,`values rows x columnCount`,r*a,d),p(t,`regionCapacity x region record words`,n.regionCapacity*(a+1+ +!!n.extensiveValues),d);let m=!!n.extensiveValues,h=a+1+ +!!m,g=n.standardize!==!1,_=g?i(e,`${t}-table`,`float32`,r*a):n.values,v=re(e,{id:t,operation:`GPUAZPRegions`,weights:n.weights,rowCount:r}),y=i(e,`${t}-component-a`,`uint32`,r),b=i(e,`${t}-regions`,`float32`,n.regionCapacity*h),S=n.minimumRegionSize??1,C=i(e,`${t}-state`,`uint32`,m?r+3:2),w=i(e,`${t}-candidate-delta-a`,`float32`,r),T=i(e,`${t}-candidate-delta-b`,`float32`,r),D=i(e,`${t}-moves`,`uint32`,2*r),O=i(e,`${t}-claims`,`uint32`,4*n.regionCapacity),k=l(e,{id:`${t}-iteration-dispatch`,operation:`GPUAZPRegions`,shapes:[[r],[n.regionCapacity]]}),A=i(e,`${t}-label-sort-keys`,`uint32`,r),j=i(e,`${t}-label-sort-indices`,`uint32`,r),P=i(e,`${t}-label-sorted-keys`,`uint32`,r),F=i(e,`${t}-label-sorted-rows`,`uint32`,r),R=i(e,`${t}-region-offsets`,`uint32`,n.regionCapacity+1),z=`const ROWS: u32 = ${r}u;
const COLUMNS: u32 = ${a}u;
const REGION_CAPACITY: u32 = ${n.regionCapacity}u;
const REGION_STRIDE: u32 = ${h}u;
const MINIMUM_SIZE: u32 = ${S}u;
const NONE: u32 = 0xffffffffu;
const LARGE_DELTA: f32 = 3.402823466e+38;
${x}
fn regionCount(region: u32) -> u32 { return u32(regions[regionsOffset + region * REGION_STRIDE]); }
fn regionSum(region: u32, column: u32) -> f32 { return regions[regionsOffset + region * REGION_STRIDE + 1u + column]; }`,fe=2*Math.ceil(Math.log2(Math.max(r,2)))+8,pe=Math.ceil(Math.log2(Math.max(r,2)))+1,B=i(e,`${t}-contiguity-hooks`,`uint32`,r),V=i(e,`${t}-contiguity-changed`,`uint32`,1),H=l(e,{id:`${t}-contiguity-dispatch`,operation:`GPUAZPRegions`,shapes:[[r]]}),U=`const ROWS: u32 = ${r}u;
const REGION_CAPACITY: u32 = ${n.regionCapacity}u;`,W=[u(e,{id:`${t}-contiguity-initialize`,operation:`GPUAZPRegions`,variant:`contiguity-initialize`,invocationCount:r,bindings:[{name:`parent`,view:y,type:`u32`,access:`read_write`},{name:`hooks`,view:B,type:`u32`,access:`read_write`}],body:`parent[parentOffset + index] = index;
  hooks[hooksOffset + index] = index;`}),u(e,{id:`${t}-contiguity-arm`,operation:`GPUAZPRegions`,variant:`contiguity-arm`,invocationCount:1,bindings:[{name:`changed`,view:V,type:`u32`,access:`read_write`},H.binding],body:`changed[changedOffset] = 0u;
  ${H.armWGSL}`})];for(let n=0;n<fe;n++){W.push(u(e,{id:`${t}-contiguity-${n}-hook`,operation:`GPUAZPRegions`,variant:`contiguity-hook`,invocationCount:r,...H.getGate(0),bindings:[{name:`offsets`,view:v.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:v.weights.neighbors,type:`u32`,access:`read`},{name:`labels`,view:o.labels,type:`u32`,access:`read`},{name:`parent`,view:y,type:`u32`,access:`read`},{name:`hooks`,view:B,type:`atomic<u32>`,access:`read_write`}],declarations:U,body:`let label = labels[labelsOffset + index];
  if (label >= REGION_CAPACITY) { return; }
  let own = parent[parentOffset + index];
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    if (neighbor >= ROWS || labels[labelsOffset + neighbor] != label) { continue; }
    let other = parent[parentOffset + neighbor];
    if (other != own) {
      atomicMin(&hooks[hooksOffset + max(own, other)], min(own, other));
    }
  }`}),u(e,{id:`${t}-contiguity-${n}-apply`,operation:`GPUAZPRegions`,variant:`contiguity-apply`,invocationCount:r,...H.getGate(0),bindings:[{name:`parent`,view:y,type:`u32`,access:`read_write`},{name:`hooks`,view:B,type:`u32`,access:`read_write`},{name:`changed`,view:V,type:`atomic<u32>`,access:`read_write`}],body:`let hookedRoot = hooks[hooksOffset + index];
  if (hookedRoot < index) {
    parent[parentOffset + index] = hookedRoot;
    hooks[hooksOffset + index] = index;
    atomicOr(&changed[changedOffset], 1u);
  }`}),u(e,{id:`${t}-contiguity-${n}-finish`,operation:`GPUAZPRegions`,variant:`contiguity-finish-round`,invocationCount:1,bindings:[{name:`changed`,view:V,type:`u32`,access:`read_write`},H.binding],body:`if (changed[changedOffset] == 0u) {
    ${H.disarmWGSL}
  }
  changed[changedOffset] = 0u;`}));for(let i=0;i<pe;i++)W.push(u(e,{id:`${t}-contiguity-${n}-jump-${i}`,operation:`GPUAZPRegions`,variant:`contiguity-jump`,invocationCount:r,...H.getGate(0),bindings:[{name:`parent`,view:y,type:`atomic<u32>`,access:`read_write`}],body:`let own = atomicLoad(&parent[parentOffset + index]);
  atomicStore(&parent[parentOffset + index], atomicLoad(&parent[parentOffset + own]));`}))}W.push(u(e,{id:`${t}-initial-contiguity`,operation:`GPUAZPRegions`,variant:`initial-label-contiguity`,invocationCount:r,bindings:[{name:`offsets`,view:v.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:v.weights.neighbors,type:`u32`,access:`read`},{name:`labels`,view:o.labels,type:`u32`,access:`read`},{name:`parent`,view:y,type:`u32`,access:`read`},{name:`sortedRows`,view:F,type:`u32`,access:`read`},{name:`regionOffsets`,view:R,type:`u32`,access:`read`},{name:`status`,view:o.status,type:`atomic<u32>`,access:`read_write`}],declarations:U,body:`let label = labels[labelsOffset + index];
  if (label >= REGION_CAPACITY) { return; }
  let root = parent[parentOffset + index];
  // A row is bad when the trees are not stars or a same-label edge joins different roots: the
  // round bound ran out before convergence, which is reported as invalid input.
  var invalid = select(0u, 1u, parent[parentOffset + root] != root);
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    if (neighbor < ROWS && labels[labelsOffset + neighbor] == label &&
        parent[parentOffset + neighbor] != root) {
      invalid = 1u;
    }
  }
  // Each region's smallest row is its component root; any other root is an extra component.
  if (root == index) {
    let first = sortedRows[sortedRowsOffset + regionOffsets[regionOffsetsOffset + label]];
    invalid += select(0u, 1u, first != index);
  }
  if (invalid > 0u) { atomicAdd(&status[${L(I.invalidCount)}], invalid); }`}));let G=[...v.nodes,...g?[se(e,{id:`${t}-standardize`,operation:`GPUAZPRegions`,values:n.values,scaled:_,rowCount:r,columnCount:a})]:[],u(e,{id:`${t}-initialize-status`,operation:`GPUAZPRegions`,variant:`initialize-status`,invocationCount:1,bindings:[{name:`state`,view:C,type:`u32`,access:`read_write`},{name:`objective`,view:o.objective,type:`f32`,access:`read_write`},{name:`status`,view:o.status,type:`u32`,access:`read_write`}],body:`state[stateOffset] = 0u;
  objective[objectiveOffset] = 0.0;
  status[${L(I.iterationCount)}] = 0u;
  status[${L(I.converged)}] = 0u;
  status[${L(I.iterationLimitReached)}] = 0u;
  status[${L(I.invalidCount)}] = 0u;`}),...m?[u(e,{id:`${t}-pack-extensive`,operation:`GPUAZPRegions`,variant:`pack-extensive`,invocationCount:r+1,bindings:[{name:`extensive`,view:n.extensiveValues,type:`f32`,access:`read`},{name:`threshold`,view:n.extensiveThreshold,type:`f32`,access:`read`},{name:`state`,view:C,type:`u32`,access:`read_write`},{name:`status`,view:o.status,type:`atomic<u32>`,access:`read_write`}],declarations:`const ROWS: u32 = ${r}u;
${x}`,body:`// Words 2..ROWS + 1 hold row extensive values and word ROWS + 2 the threshold, as float bits.
  var value = threshold[thresholdOffset];
  if (index < ROWS) { value = extensive[extensiveOffset + index]; }
  if (!isFiniteFloat(value) || value < 0.0) { atomicAdd(&status[${L(I.invalidCount)}], 1u); }
  state[stateOffset + 2u + index] = bitcast<u32>(value);`})]:[],u(e,{id:`${t}-validate-and-copy`,operation:`GPUAZPRegions`,variant:`parallel-validation`,invocationCount:r,bindings:[{name:`offsets`,view:n.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:n.weights.neighbors,type:`u32`,access:`read`},{name:`values`,view:n.values,type:`f32`,access:`read`},{name:`initialLabels`,view:n.initialLabels,type:`u32`,access:`read`},{name:`labels`,view:o.labels,type:`u32`,access:`read_write`},{name:`status`,view:o.status,type:`atomic<u32>`,access:`read_write`},{name:`sortKeys`,view:A,type:`u32`,access:`read_write`},{name:`sortIndices`,view:j,type:`u32`,access:`read_write`}],declarations:`const ROWS: u32 = ${r}u;
const COLUMNS: u32 = ${a}u;
const REGION_CAPACITY: u32 = ${n.regionCapacity}u;
${x}`,body:`let region = initialLabels[initialLabelsOffset + index];
  labels[labelsOffset + index] = region;
  sortKeys[sortKeysOffset + index] = min(region, REGION_CAPACITY);
  sortIndices[sortIndicesOffset + index] = index;
  var invalidCount = select(0u, 1u, region >= REGION_CAPACITY);
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    invalidCount += select(0u, 1u, neighbors[neighborsOffset + slot] >= ROWS);
  }
  for (var column = 0u; column < COLUMNS; column++) {
    invalidCount += select(0u, 1u, !isFiniteFloat(values[valuesOffset + index * COLUMNS + column]));
  }
  if (invalidCount > 0u) { atomicAdd(&status[${L(I.invalidCount)}], invalidCount); }`}),...new c({id:`${t}-label-sort`,keys:A,values:j,outputKeys:P,outputValues:F,keyBits:te(n.regionCapacity)}).getCommandNodes(e),...ee(e,{id:`${t}-regions`,operation:`GPUAZPRegions`,groupCount:n.regionCapacity,sortedGroupKeys:P,segmentOffsets:R}),...W,u(e,{id:`${t}-region-statistics`,operation:`GPUAZPRegions`,variant:`segmented-region-statistics`,invocationCount:n.regionCapacity,bindings:[{name:`sortedRows`,view:F,type:`u32`,access:`read`},{name:`regionOffsets`,view:R,type:`u32`,access:`read`},{name:`values`,view:_,type:`f32`,access:`read`},{name:`regions`,view:b,type:`f32`,access:`read_write`},...m?[{name:`state`,view:C,type:`u32`,access:`read`}]:[]],declarations:z,body:`let region = index;
  let base = regionsOffset + region * REGION_STRIDE;
  let begin = regionOffsets[regionOffsetsOffset + region];
  let end = regionOffsets[regionOffsetsOffset + region + 1u];
  for (var column = 0u; column < COLUMNS; column++) { regions[base + 1u + column] = 0.0; }
  ${m?`regions[base + 1u + COLUMNS] = 0.0;`:``}
  for (var position = begin; position < end; position++) {
    let row = sortedRows[sortedRowsOffset + position];
    ${m?`regions[base + 1u + COLUMNS] += bitcast<f32>(state[stateOffset + 2u + row]);`:``}
    for (var column = 0u; column < COLUMNS; column++) {
      regions[base + 1u + column] += values[valuesOffset + row * COLUMNS + column];
    }
  }
  regions[base] = f32(end - begin);`})];G.push(u(e,{id:`${t}-initialize-state`,operation:`GPUAZPRegions`,variant:`initialize-state`,invocationCount:1,bindings:[{name:`state`,view:C,type:`u32`,access:`read_write`},{name:`status`,view:o.status,type:`u32`,access:`read`},k.binding],body:`let invalid = status[${L(I.invalidCount)}] > 0u;
  state[stateOffset] = select(0u, 1u, invalid);
  if (invalid) {
    ${k.disarmWGSL}
  } else {
    ${k.armWGSL}
  }`}));let K=`const ROWS: u32 = ${r}u;
const REGION_CAPACITY: u32 = ${n.regionCapacity}u;
const NONE: u32 = 0xffffffffu;`,q=`${s}
fn tieKey(row: u32) -> u32 {
  return hashUint32(row ^ parameters[parametersOffset]);
}`,J=e=>`let gain = moves[movesOffset + 2u * index];
  if (gain == 0u) { return; }
  let source = labels[labelsOffset + index];
  let destination = moves[movesOffset + 2u * index + 1u];
  ${e===`gain`?`atomicMax(&claims[claimsOffset + source], gain);
  atomicMax(&claims[claimsOffset + destination], gain);`:`if (atomicLoad(&claims[claimsOffset + source]) != gain ||
      atomicLoad(&claims[claimsOffset + destination]) != gain) { return; }
  let key = tieKey(index);
  ${e===`key`?`atomicMax(&claims[claimsOffset + REGION_CAPACITY + source], key);
  atomicMax(&claims[claimsOffset + REGION_CAPACITY + destination], key);`:`if (atomicLoad(&claims[claimsOffset + REGION_CAPACITY + source]) != key ||
      atomicLoad(&claims[claimsOffset + REGION_CAPACITY + destination]) != key) { return; }
  // The move holds the largest (gain, key) of both its regions, and the keys of distinct rows
  // differ, so no other move selected this round touches either region.
  atomicStore(&claims[claimsOffset + 2u * REGION_CAPACITY + source], index);
  atomicStore(&claims[claimsOffset + 3u * REGION_CAPACITY + destination], index);
  atomicOr(&state[stateOffset + 1u], 1u);`}`}`,Y=[{name:`moves`,view:D,type:`u32`,access:`read`},{name:`labels`,view:o.labels,type:`u32`,access:`read`},{name:`claims`,view:O,type:`atomic<u32>`,access:`read_write`}];G.push(u(e,{id:`${t}-initialize-claims`,operation:`GPUAZPRegions`,variant:`initialize-claims`,invocationCount:n.regionCapacity,bindings:[{name:`claims`,view:O,type:`u32`,access:`read_write`}],declarations:K,body:`claims[claimsOffset + index] = 0u;
  claims[claimsOffset + REGION_CAPACITY + index] = 0u;
  claims[claimsOffset + 2u * REGION_CAPACITY + index] = NONE;
  claims[claimsOffset + 3u * REGION_CAPACITY + index] = NONE;`}));for(let i=0;i<n.maximumIterations;i++)G.push(u(e,{id:`${t}-iteration-${i}-candidates`,operation:`GPUAZPRegions`,variant:`local-articulation-candidates`,invocationCount:r,...k.getGate(0),bindings:[{name:`offsets`,view:v.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:v.weights.neighbors,type:`u32`,access:`read`},{name:`values`,view:_,type:`f32`,access:`read`},{name:`labels`,view:o.labels,type:`u32`,access:`read`},{name:`regions`,view:b,type:`f32`,access:`read`},{name:`state`,view:C,type:`u32`,access:`read`},{name:`moves`,view:D,type:`u32`,access:`read_write`}],declarations:`${z}
const NOISE_THRESHOLD: f32 = ${de};
const LOCAL_CAPACITY: u32 = 128u;
const LOCAL_HASH_SIZE: u32 = ${N}u;
const MAXIMUM_SCAN_DEGREE: u32 = 64u;
// Local neighborhood of the candidate row: 2064 bytes of private memory,
// independent of the row count. localRows lists the rows, localSlots is an open-addressing hash
// from row to its position in localRows, localStack and localVisited drive the search.
var<private> localRows: array<u32, 128>;
var<private> localSlots: array<u32, ${N}>;
var<private> localStack: array<u32, 128>;
var<private> localVisited: array<u32, 4>;
var<private> localCount: u32;
fn getLocalBucket(vertex: u32) -> u32 { return (vertex * 2654435761u) >> 24u; }
// Position of \`vertex\` in localRows, or NONE.
fn findLocal(vertex: u32) -> u32 {
  var bucket = getLocalBucket(vertex);
  for (var probe = 0u; probe < LOCAL_HASH_SIZE; probe++) {
    let entry = localSlots[bucket];
    if (entry == NONE) { return NONE; }
    if (localRows[entry] == vertex) { return entry; }
    bucket = (bucket + 1u) & (LOCAL_HASH_SIZE - 1u);
  }
  return NONE;
}
// Adds \`vertex\` once. Returns false when the list is full.
fn addLocal(vertex: u32) -> bool {
  var bucket = getLocalBucket(vertex);
  for (var probe = 0u; probe < LOCAL_HASH_SIZE; probe++) {
    let entry = localSlots[bucket];
    if (entry == NONE) {
      if (localCount >= LOCAL_CAPACITY) { return false; }
      localRows[localCount] = vertex;
      localSlots[bucket] = localCount;
      localCount++;
      return true;
    }
    if (localRows[entry] == vertex) { return true; }
    bucket = (bucket + 1u) & (LOCAL_HASH_SIZE - 1u);
  }
  return false;
}
// Local articulation test. Returns true only when region \`source\` minus \`row\` is certainly
// connected; false means "not proven", never "disconnected".
//
// Proof. The source region A is connected (the initial labels are checked, and every applied move
// keeps it so). Let N be the rows of A adjacent to \`row\`. Take any v in A minus row: a path in A
// leads from v to row; its last step before the first visit to row lies in N, so v is connected
// inside A minus row to some member of N. Hence A minus row is connected when all members of N
// lie in one component of A minus row. The search below builds S, N plus the rows of A adjacent
// to a member of N (all different from \`row\`), then explores the subgraph induced by S, which is a
// subgraph of A minus row, from one member of N. Reaching every member of N through it proves that
// they share a component of A minus row. A search that runs out of capacity or meets a neighbor
// list longer than MAXIMUM_SCAN_DEGREE answers false.
fn isRemovalSafe(row: u32, source: u32) -> bool {
  localCount = 0u;
  for (var bucket = 0u; bucket < LOCAL_HASH_SIZE; bucket++) { localSlots[bucket] = NONE; }
  for (var slot = offsets[offsetsOffset + row]; slot < offsets[offsetsOffset + row + 1u]; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    if (neighbor < ROWS && neighbor != row && labels[labelsOffset + neighbor] == source) {
      if (!addLocal(neighbor)) { return false; }
    }
  }
  let ringCount = localCount;
  // A row with no same-region neighbor cannot leave a connected region of two or more rows
  // connected (and cannot exist in one); a single neighbor makes the row a leaf.
  if (ringCount < 2u) { return ringCount == 1u; }
  for (var position = 0u; position < ringCount; position++) {
    let member = localRows[position];
    let begin = offsets[offsetsOffset + member];
    let end = offsets[offsetsOffset + member + 1u];
    if (end - begin > MAXIMUM_SCAN_DEGREE) { return false; }
    for (var slot = begin; slot < end; slot++) {
      let neighbor = neighbors[neighborsOffset + slot];
      if (neighbor < ROWS && neighbor != row && labels[labelsOffset + neighbor] == source) {
        if (!addLocal(neighbor)) { return false; }
      }
    }
  }
  for (var word = 0u; word < 4u; word++) { localVisited[word] = 0u; }
  localVisited[0] = 1u;
  localStack[0] = 0u;
  var stackSize = 1u;
  var reachedRing = 1u;
  while (stackSize > 0u) {
    stackSize--;
    let current = localRows[localStack[stackSize]];
    let begin = offsets[offsetsOffset + current];
    let end = offsets[offsetsOffset + current + 1u];
    if (end - begin > MAXIMUM_SCAN_DEGREE) { return false; }
    for (var slot = begin; slot < end; slot++) {
      let found = findLocal(neighbors[neighborsOffset + slot]);
      if (found != NONE && (localVisited[found >> 5u] & (1u << (found & 31u))) == 0u) {
        localVisited[found >> 5u] |= 1u << (found & 31u);
        localStack[stackSize] = found;
        stackSize++;
        if (found < ringCount) { reachedRing++; }
      }
    }
    if (reachedRing == ringCount) { return true; }
  }
  return false;
}`,body:`let row = index;
  let source = labels[labelsOffset + row];
  let sourceCount = regionCount(source);
  var movable = sourceCount > MINIMUM_SIZE && state[stateOffset] == 0u;
  ${m?`if (movable) {
    // The rest of the source region must still reach the extensive threshold.
    let rowExtensive = bitcast<f32>(state[stateOffset + 2u + row]);
    movable = regions[regionsOffset + source * REGION_STRIDE + 1u + COLUMNS] - rowExtensive >=
      bitcast<f32>(state[stateOffset + 2u + ROWS]);
  }`:``}
  var bestDelta = LARGE_DELTA;
  var bestDestination = NONE;
  // Cheap exact delta first: only an improving move pays for the removal test below.
  if (movable) {
    for (var slot = offsets[offsetsOffset + row]; slot < offsets[offsetsOffset + row + 1u]; slot++) {
      let neighbor = neighbors[neighborsOffset + slot];
      if (neighbor >= ROWS) { continue; }
      let destination = labels[labelsOffset + neighbor];
      if (destination == source) { continue; }
      let destinationCount = regionCount(destination);
      var delta = 0.0;
      var scale = 0.0;
      for (var column = 0u; column < COLUMNS; column++) {
        let value = values[valuesOffset + row * COLUMNS + column];
        let sourceSum = regionSum(source, column);
        let destinationSum = regionSum(destination, column);
        let sourceBefore = sourceSum * sourceSum / f32(sourceCount);
        let destinationBefore = destinationSum * destinationSum / f32(destinationCount);
        let sourceAfter = (sourceSum - value) * (sourceSum - value) / f32(sourceCount - 1u);
        let destinationAfter = (destinationSum + value) * (destinationSum + value) / f32(destinationCount + 1u);
        delta += sourceBefore + destinationBefore - sourceAfter - destinationAfter;
        scale += sourceBefore + destinationBefore + sourceAfter + destinationAfter;
      }
      if (delta < -NOISE_THRESHOLD * scale &&
          (delta < bestDelta || (delta == bestDelta && destination < bestDestination))) {
        bestDelta = delta; bestDestination = destination;
      }
    }
  }
  var gainBits = 0u;
  // delta is the gain's negative: the sum of squares after minus before.
  if (bestDestination != NONE && isRemovalSafe(row, source)) {
    gainBits = bitcast<u32>(-bestDelta);
  } else {
    bestDestination = NONE;
  }
  // Positive float32 bit patterns order like the values, so the claim stages compare bits.
  moves[movesOffset + 2u * row] = gainBits;
  moves[movesOffset + 2u * row + 1u] = bestDestination;`}),u(e,{id:`${t}-iteration-${i}-claim-gain`,operation:`GPUAZPRegions`,variant:`claim-gain`,invocationCount:r,...k.getGate(0),bindings:Y,declarations:K,body:J(`gain`)}),u(e,{id:`${t}-iteration-${i}-claim-key`,operation:`GPUAZPRegions`,variant:`claim-key`,invocationCount:r,...k.getGate(0),bindings:[...Y,{name:`parameters`,view:n.parameters,type:`u32`,access:`read`}],declarations:`${K}\n${q}`,body:J(`key`)}),u(e,{id:`${t}-iteration-${i}-select`,operation:`GPUAZPRegions`,variant:`select-moves`,invocationCount:r,...k.getGate(0),bindings:[...Y,{name:`parameters`,view:n.parameters,type:`u32`,access:`read`},{name:`state`,view:C,type:`atomic<u32>`,access:`read_write`}],declarations:`${K}\n${q}`,body:J(`winner`)}),u(e,{id:`${t}-iteration-${i}-apply`,operation:`GPUAZPRegions`,variant:`apply-selected-moves`,invocationCount:n.regionCapacity,...k.getGate(1),bindings:[{name:`moves`,view:D,type:`u32`,access:`read`},{name:`claims`,view:O,type:`atomic<u32>`,access:`read_write`},{name:`values`,view:_,type:`f32`,access:`read`},{name:`labels`,view:o.labels,type:`u32`,access:`read_write`},{name:`regions`,view:b,type:`f32`,access:`read_write`},...m?[{name:`state`,view:C,type:`u32`,access:`read`}]:[]],declarations:z,body:`let region = index;
  let leavingRow = atomicLoad(&claims[claimsOffset + 2u * REGION_CAPACITY + region]);
  let joiningRow = atomicLoad(&claims[claimsOffset + 3u * REGION_CAPACITY + region]);
  let base = regionsOffset + region * REGION_STRIDE;
  if (leavingRow != NONE) {
    regions[base] -= 1.0;
    ${m?`regions[base + 1u + COLUMNS] -= bitcast<f32>(state[stateOffset + 2u + leavingRow]);`:``}
    for (var column = 0u; column < COLUMNS; column++) {
      regions[base + 1u + column] -= values[valuesOffset + leavingRow * COLUMNS + column];
    }
    labels[labelsOffset + leavingRow] = moves[movesOffset + 2u * leavingRow + 1u];
  }
  if (joiningRow != NONE) {
    regions[base] += 1.0;
    ${m?`regions[base + 1u + COLUMNS] += bitcast<f32>(state[stateOffset + 2u + joiningRow]);`:``}
    for (var column = 0u; column < COLUMNS; column++) {
      regions[base + 1u + column] += values[valuesOffset + joiningRow * COLUMNS + column];
    }
  }
  atomicStore(&claims[claimsOffset + region], 0u);
  atomicStore(&claims[claimsOffset + REGION_CAPACITY + region], 0u);
  atomicStore(&claims[claimsOffset + 2u * REGION_CAPACITY + region], NONE);
  atomicStore(&claims[claimsOffset + 3u * REGION_CAPACITY + region], NONE);`}),u(e,{id:`${t}-iteration-${i}-finish`,operation:`GPUAZPRegions`,variant:`finish-round`,invocationCount:1,bindings:[{name:`state`,view:C,type:`u32`,access:`read_write`},{name:`status`,view:o.status,type:`u32`,access:`read_write`},k.binding],body:`if (state[stateOffset] != 0u) { return; }
  if (state[stateOffset + 1u] == 0u) {
    state[stateOffset] = 1u;
    ${k.disarmWGSL}
    return;
  }
  state[stateOffset + 1u] = 0u;
  status[${L(I.iterationCount)}] += 1u;`}));G.push(u(e,{id:`${t}-objective-rows`,operation:`GPUAZPRegions`,variant:`parallel-objective`,invocationCount:r,bindings:[{name:`labels`,view:o.labels,type:`u32`,access:`read`},{name:`values`,view:_,type:`f32`,access:`read`},{name:`regions`,view:b,type:`f32`,access:`read`},{name:`deltaOut`,view:w,type:`f32`,access:`read_write`},{name:`status`,view:o.status,type:`u32`,access:`read`}],declarations:z,body:`if (status[${L(I.invalidCount)}] > 0u) { deltaOut[deltaOutOffset + index] = 0.0; return; }
    let region = labels[labelsOffset + index];
    let count = f32(regionCount(region));
    var contribution = 0.0;
    for (var column = 0u; column < COLUMNS; column++) {
      let difference = values[valuesOffset + index * COLUMNS + column] - regionSum(region, column) / count;
      contribution += difference * difference;
    }
  deltaOut[deltaOutOffset + index] = contribution;`}));let X=r,Z=w,Q=T,$=0;for(;X>1;){let n=Math.ceil(X/2);G.push(le(e,{id:`${t}-objective-reduce-${$}`,input:Z,output:Q,inputCount:X})),X=n,[Z,Q]=[Q,Z],$++}return G.push(u(e,{id:`${t}-objective-publish`,operation:`GPUAZPRegions`,variant:`objective-publish`,invocationCount:1,bindings:[{name:`objectiveIn`,view:Z,type:`f32`,access:`read`},{name:`objectiveOut`,view:o.objective,type:`f32`,access:`read_write`},{name:`status`,view:o.status,type:`u32`,access:`read`}],body:`objectiveOut[objectiveOutOffset] = select(objectiveIn[objectiveInOffset], 0.0, status[${L(I.invalidCount)}] > 0u);`}),u(e,{id:`${t}-finalize`,operation:`GPUAZPRegions`,variant:`finalize`,invocationCount:1,bindings:[{name:`state`,view:C,type:`u32`,access:`read`},{name:`status`,view:o.status,type:`u32`,access:`read_write`}],declarations:`const MAXIMUM_ITERATIONS: u32 = ${n.maximumIterations}u;`,body:`let invalid = status[${L(I.invalidCount)}] > 0u;
  status[${L(I.converged)}] = select(0u, 1u, !invalid && state[stateOffset] != 0u);
  status[${L(I.iterationLimitReached)}] = select(0u, 1u, !invalid && state[stateOffset] == 0u && status[${L(I.iterationCount)}] == MAXIMUM_ITERATIONS);`})),G.push(...ce(e,t,`GPUAZPRegions`,n.weights,[{view:o.labels,length:r,value:`missing`},{view:o.objective,length:1,value:`nan`},{view:o.status,length:I.length,value:`zero`}])),G}};export{M as i,I as n,F as r,R as t};