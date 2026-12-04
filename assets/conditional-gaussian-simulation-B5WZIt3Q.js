import{i as e,n as t,r as n,t as r}from"./interpolation-view-validation-C5WhSIZb.js";import{r as i}from"./analysis-validation-error-CvcPbFHS.js";import{t as a}from"./interpolation-construction-snapshot-DqTGU9hp.js";import{a as o,s}from"./graph-chunk-dispatch-DLy3DHz3.js";import{rt as c}from"./dist-DkmyNt-b.js";import{d as l}from"./construction-snapshot-DoJVhTks.js";import{b as u,s as d}from"./spatial-context-DmS4L1rK.js";import{o as f,s as p,u as m}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as h,r as g}from"./wgsl-common-BKrfDSni.js";import{n as _,t as v}from"./philox-random-CF1QEW4n.js";import{C as y,O as b,_ as x,m as S,x as C}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as w}from"./gpu-prediction-utils-C-tbUrS-.js";import{c as T,l as E}from"./prediction-covariance-DcPzDAd4.js";import{t as D}from"./conditional-simulation-block-kernel-B7UJpddP.js";import{i as O,t as k}from"./graph-chunk-groups-Dy8Uitqd.js";import{t as A}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{n as j}from"./define-run-CmSjKmXo.js";import{a as M}from"./pointer-overlay-BrluZLp7.js";import{wm as N}from"./entry-preview-BpX85BBF.js";import{n as P,t as F}from"./channel-BRqBNcsA.js";import{a as I,n as L}from"./interpolation-B80_wH1o.js";var R=16,z=256;function B(e,t){let{id:n,props:r,capacity:i,scratch:a,moments:o,control:c}=t,u=r.queries.length,d=l(e,`${n}-blocked-failure`,`uint32`,1),h=[...t.conditionBindings,{name:`failure`,view:d,type:`atomic<u32>`,access:`read_write`}],_=`scratch[scratchOffset] == 0.0`+(c?` && preparationState[preparationStateOffset + 2u] != 0u`:``),v=`scratch[scratchOffset] == 0.0`+(c?` && preparationState[preparationStateOffset + 3u] != 0u`:``),y=m((r.covariance.sill+(r.covariance.nugget??0))*1e-6),b=`${t.declarations}
const BLOCK_SIZE: u32 = ${R}u;
const TOLERANCE: f32 = ${y};
fn observedCount() -> u32 { return u32(scratch[scratchOffset + 1u]); }
fn jointSize() -> u32 { return observedCount() + ${u}u; }
// Query rows do not hold observed values. Their slots retain exact-coordinate aliases instead.
fn queryAlias(row: u32) -> u32 { return u32(scratch[scratchOffset + ${t.observationStart}u + row]); }
fn getWhitened(row: u32) -> f32 { return scratch[scratchOffset + ${t.whitenedStart}u + row]; }
fn writeWhitened(row: u32, value: f32) { scratch[scratchOffset + ${t.whitenedStart}u + row] = value; }`,x=(e,t,r=``)=>({id:`${n}-${e}${r}`,operation:`GPUConditionalGaussianSimulation`,variant:e,bindings:h,...t,declarations:b+(t.declarations??``)}),S=[x(`blocked-covariance`,{invocationCount:i*i,body:`if (!(${_})) { return; }
let row = index / ${i}u;
let column = index % ${i}u;
if (row >= jointSize() || column > row) { return; }
var value = covariance(point(row), point(column));
if (row == column) { value += scratch[scratchOffset + ${t.errorStart}u + row]; }
writeFactor(row, column, value);`}),x(`blocked-query-aliases`,{invocationCount:u,body:`if (!(${_})) { return; }
let row = observedCount() + index;
var canonicalRow = row;
for (var candidate = 0u; candidate < row; candidate++) {
  // Covariance includes the process nugget at identical coordinates. Only observation
  // measurement error distinguishes an observed variable from the latent query variable.
  if (all(point(candidate) == point(row)) && (candidate >= observedCount() || scratch[scratchOffset + ${t.errorStart}u + candidate] == 0.0)) {
    canonicalRow = candidate; break;
  }
}
scratch[scratchOffset + ${t.observationStart}u + row] = f32(canonicalRow);`})];for(let e=0;e<i;e+=R){let t={BLOCK_START:e};S.push(x(`blocked-diagonal`,{invocationCount:1,declarations:`
override BLOCK_START: u32;`,constants:t,body:`if (!(${_}) || atomicLoad(&failure[failureOffset]) != 0u) { return; }
let blockEnd = min(BLOCK_START + BLOCK_SIZE, jointSize());
for (var column = BLOCK_START; column < blockEnd; column++) {
  var diagonal = factor(column, column);
  for (var component = BLOCK_START; component < column; component++) {
    let loading = factor(column, component); diagonal -= loading * loading;
  }
  if (!isFiniteValue(diagonal) || diagonal < -TOLERANCE || (column < observedCount() && diagonal <= TOLERANCE)) {
    atomicStore(&failure[failureOffset], 1u); return;
  }
  if (column >= observedCount() && queryAlias(column) < column) {
    // An exact duplicate has no new random degree of freedom. Do not turn cancellation
    // residue into independent noise, or clamp small positive pivots of distinct sites.
    if (abs(diagonal) > TOLERANCE) { atomicStore(&failure[failureOffset], 1u); return; }
    diagonal = 0.0;
  }
  diagonal = sqrt(max(diagonal, 0.0));
  writeFactor(column, column, diagonal);
  for (var row = column + 1u; row < blockEnd; row++) {
    var value = factor(row, column);
    for (var component = BLOCK_START; component < column; component++) { value -= factor(row, component) * factor(column, component); }
    if (diagonal == 0.0) {
      if (abs(value) > TOLERANCE || !isFiniteValue(value)) { atomicStore(&failure[failureOffset], 1u); return; }
      writeFactor(row, column, 0.0);
    } else {
      let loading = value / diagonal;
      if (!isFiniteValue(loading)) { atomicStore(&failure[failureOffset], 1u); return; }
      writeFactor(row, column, loading);
    }
  }
}`},`-${e}`));let n=i-e-R;if(n<=0)continue;S.push(x(`blocked-panel`,{invocationCount:n,declarations:`
override BLOCK_START: u32;`,constants:t,body:`if (!(${_}) || atomicLoad(&failure[failureOffset]) != 0u) { return; }
let row = BLOCK_START + BLOCK_SIZE + index;
if (row >= jointSize()) { return; }
for (var column = BLOCK_START; column < BLOCK_START + BLOCK_SIZE; column++) {
  var value = factor(row, column);
  for (var component = BLOCK_START; component < column; component++) { value -= factor(row, component) * factor(column, component); }
  let diagonal = factor(column, column);
  if (diagonal == 0.0) {
    if (abs(value) > TOLERANCE || !isFiniteValue(value)) { atomicStore(&failure[failureOffset], 1u); return; }
    writeFactor(row, column, 0.0);
  } else {
    let loading = value / diagonal;
    if (!isFiniteValue(loading)) { atomicStore(&failure[failureOffset], 1u); return; }
    writeFactor(row, column, loading);
  }
}`},`-${e}`));let r=Math.ceil(n/R);S.push(x(`blocked-update`,{invocationCount:r*r*z,workgroupSize:z,guardIndex:!1,declarations:`
override BLOCK_START: u32;
override TILES_PER_AXIS: u32;
var<workgroup> workgroupActive: u32;
var<workgroup> rowTile: array<f32, ${z}>;
var<workgroup> columnTile: array<f32, ${z}>;`,constants:{...t,TILES_PER_AXIS:r},body:`let tileRow = workgroupIndex / TILES_PER_AXIS;
let tileColumn = workgroupIndex % TILES_PER_AXIS;
// Tile coordinates and the workgroup-uniform gate are uniform across every barrier.
if (tileColumn > tileRow) { return; }
if (localInvocationIndex == 0u) { workgroupActive = u32(${_} && atomicLoad(&failure[failureOffset]) == 0u); }
if (workgroupUniformLoad(&workgroupActive) == 0u) { return; }
let localRow = localInvocationIndex / BLOCK_SIZE;
let localColumn = localInvocationIndex % BLOCK_SIZE;
let row = BLOCK_START + BLOCK_SIZE + tileRow * BLOCK_SIZE + localRow;
let column = BLOCK_START + BLOCK_SIZE + tileColumn * BLOCK_SIZE + localColumn;
rowTile[localInvocationIndex] = 0.0;
columnTile[localInvocationIndex] = 0.0;
if (row < jointSize()) { rowTile[localInvocationIndex] = factor(row, BLOCK_START + localColumn); }
if (column < jointSize()) { columnTile[localInvocationIndex] = factor(column, BLOCK_START + localRow); }
workgroupBarrier();
if (row < jointSize() && column <= row) {
  var value = factor(row, column);
  for (var component = 0u; component < BLOCK_SIZE; component++) {
    value -= rowTile[localRow * BLOCK_SIZE + component] * columnTile[component * BLOCK_SIZE + localColumn];
  }
  writeFactor(row, column, value);
}`},`-${e}`))}S.push(x(`blocked-factor-status`,{invocationCount:1,body:`if (!(${_})) { return; }
if (atomicLoad(&failure[failureOffset]) != 0u) { scratch[scratchOffset] = 2.0; return; }
${c?`preparationState[preparationStateOffset + 6u] = 1u; preparationState[preparationStateOffset] = preparationControl[preparationControlOffset];`:``}`}),x(`blocked-whiten-initialize`,{invocationCount:Math.max(r.positions.length,1),body:`if (!(${v})) { return; }
${c?`if (index == 0u) { preparationState[preparationStateOffset + 5u]++; }`:``}
if (index < observedCount()) { writeWhitened(index, scratch[scratchOffset + ${t.observationStart}u + index]); }`}));for(let e=0;e<r.positions.length;e+=R){S.push(x(`blocked-whiten-diagonal`,{invocationCount:1,declarations:`
override BLOCK_START: u32;`,constants:{BLOCK_START:e},body:`if (!(${v}) || atomicLoad(&failure[failureOffset]) != 0u) { return; }
let blockEnd = min(BLOCK_START + BLOCK_SIZE, observedCount());
for (var row = BLOCK_START; row < blockEnd; row++) {
  var value = getWhitened(row);
  for (var column = BLOCK_START; column < row; column++) { value -= factor(row, column) * getWhitened(column); }
  value /= factor(row, row);
  if (!isFiniteValue(value)) { atomicStore(&failure[failureOffset], 1u); return; }
  writeWhitened(row, value);
}`},`-${e}`));let t=r.positions.length-e-R;t<=0||S.push(x(`blocked-whiten-update`,{invocationCount:t,declarations:`
override BLOCK_START: u32;`,constants:{BLOCK_START:e},body:`if (!(${v}) || atomicLoad(&failure[failureOffset]) != 0u) { return; }
let row = BLOCK_START + BLOCK_SIZE + index;
if (row >= observedCount()) { return; }
var value = getWhitened(row);
for (var column = BLOCK_START; column < BLOCK_START + BLOCK_SIZE; column++) { value -= factor(row, column) * getWhitened(column); }
writeWhitened(row, value);`},`-${e}`))}S.push(x(`blocked-moments`,{invocationCount:u,body:`if (!(${v}) || atomicLoad(&failure[failureOffset]) != 0u) { return; }
let row = observedCount() + index;
var expectation = ${t.meanExpression};
var variance = 0.0;
for (var column = 0u; column < observedCount(); column++) { expectation += factor(row, column) * getWhitened(column); }
for (var component = 0u; component <= index; component++) { let loading = factor(row, observedCount() + component); variance += loading * loading; }
if (!isFiniteValue(expectation) || !isFiniteValue(variance)) { atomicStore(&failure[failureOffset], 1u); return; }
if (queryAlias(row) < observedCount()) {
  expectation = ${t.meanExpression} + scratch[scratchOffset + ${t.observationStart}u + queryAlias(row)];
  variance = 0.0;
}
moments[momentsOffset + index * 2u] = expectation;
moments[momentsOffset + index * 2u + 1u] = variance;`}),x(`blocked-moments-status`,{invocationCount:1,body:`if (!(${v})) { return; }
if (atomicLoad(&failure[failureOffset]) != 0u) { scratch[scratchOffset] = 2.0; return; }
${c?`preparationState[preparationStateOffset + 1u] = preparationControl[preparationControlOffset + 1u];`:``}`}));let C=f(e,{id:`${n}-blocked-preparation-dispatch`,operation:`GPUConditionalGaussianSimulation`,shapes:S.map(e=>[e.invocationCount,e.workgroupSize??64])}),w=S.findIndex(e=>e.variant===`blocked-whiten-initialize`),T=s(e,`${n}-blocked-dispatch-shapes`,Uint32Array.from(S.flatMap((t,n)=>{let r=A(`GPUConditionalGaussianSimulation`,t.invocationCount,t.workgroupSize??64,e.device.limits.maxComputeWorkgroupsPerDimension);return[r.x,r.y,r.z,Number(n>=w)]})));return[...T.nodes,p(e,{id:`${n}-blocked-preparation-gates`,operation:`GPUConditionalGaussianSimulation`,variant:`blocked-preparation-gates`,invocationCount:S.length,bindings:[{name:`scratch`,view:a,type:`f32`,access:`read`},{name:`failure`,view:d,type:`atomic<u32>`,access:`read_write`},C.binding,{name:`dispatchShapes`,view:T.parameters,type:`u32`,access:`read`},...c&&t.preparationState?[{name:`preparationControl`,view:c,type:`u32`,access:`read`},{name:`preparationState`,view:t.preparationState,type:`u32`,access:`read_write`}]:[]],body:`let shape = dispatchShapesOffset + index * 4u;
let enabled = select(${_}, ${v}, dispatchShapes[shape + 3u] != 0u);
dispatch[dispatchOffset + index * 3u] = select(0u, dispatchShapes[shape], enabled);
dispatch[dispatchOffset + index * 3u + 1u] = dispatchShapes[shape + 1u];
dispatch[dispatchOffset + index * 3u + 2u] = dispatchShapes[shape + 2u];
if (index == 0u) {
  atomicStore(&failure[failureOffset], 0u);
  ${c?`if (${_}) { preparationState[preparationStateOffset + 4u]++; }`:``}
}`}),...S.map((t,r)=>{let a=t.constants?.BLOCK_START??0,o=e=>e.replace(/override (?:BLOCK_START|TILES_PER_AXIS): u32;/g,``).replace(/\bTILES_PER_AXIS\b/g,`((${i}u - getChunkParameter(0u) - 1u) / BLOCK_SIZE)`).replace(/\bBLOCK_START\b/g,`getChunkParameter(0u)`);return t.guardIndex===!1?D(e,{id:t.id,operation:t.operation,variant:t.variant,bindings:t.bindings,invocationCount:t.invocationCount,blockStart:a,declarations:o(t.declarations??``),body:o(t.body),...C.getGate(r)}):k(e,{id:t.id,pipelineId:`${n}-${t.variant}`,operation:t.operation,variant:t.variant,bindings:t.bindings,invocationCount:t.invocationCount,workgroupSize:t.workgroupSize??64,rowBase:a,totalLength:i,declarations:o(t.declarations??``),body:`${t.bindings.map(e=>`_ = &${e.name};`).join(`
`)}
${o(t.body)}`,...C.getGate(r)})}),p(e,{id:`${n}-blocked-publish-moments`,operation:`GPUConditionalGaussianSimulation`,variant:`blocked-publish-moments`,invocationCount:u,bindings:[{name:`scratch`,view:a,type:`f32`,access:`read`},{name:`moments`,view:o,type:`f32`,access:`read_write`},...c?[{name:`outputMoments`,view:r.output.moments,type:`f32`,access:`read_write`}]:[]],declarations:g,body:`if (scratch[scratchOffset] != 0.0) { moments[momentsOffset + index * 2u] = getNaN(); moments[momentsOffset + index * 2u + 1u] = getNaN(); }
else {
  let observedCount = u32(scratch[scratchOffset + 1u]);
  let canonicalRow = u32(scratch[scratchOffset + ${t.observationStart}u + observedCount + index]);
  // Aliases always refer to the first matching variable, so canonical query moments
  // are read-only throughout this pass and there are no read/write alias chains.
  if (canonicalRow >= observedCount && canonicalRow < observedCount + index) {
    moments[momentsOffset + index * 2u] = moments[momentsOffset + (canonicalRow - observedCount) * 2u];
    moments[momentsOffset + index * 2u + 1u] = moments[momentsOffset + (canonicalRow - observedCount) * 2u + 1u];
  }
}
${c?`outputMoments[outputMomentsOffset + index * 2u] = moments[momentsOffset + index * 2u]; outputMoments[outputMomentsOffset + index * 2u + 1u] = moments[momentsOffset + index * 2u + 1u];`:``}`}),...V(e,t)]}function V(e,t){let{id:n,props:r,capacity:i,scratch:a,moments:o,control:s}=t,c=r.queries.length,u=c*r.replicateCount,d=l(e,`${n}-normal-draws`,`float32`,u),f=s?[{name:`preparationControl`,view:s,type:`u32`,access:`read`}]:[],m=s?`preparationControl[preparationControlOffset + 5u]`:`${r.replicateCount}u`,y=s?`preparationControl[preparationControlOffset + 4u]`:`${r.replicateOffset??0}u`,b=s?`preparationControl[preparationControlOffset + 3u]`:`${r.seed}u`,x=Math.ceil(c/R),S=Math.ceil(r.replicateCount/R);return[p(e,{id:`${n}-blocked-normals`,operation:`GPUConditionalGaussianSimulation`,variant:`blocked-normals`,invocationCount:u,bindings:[{name:`scratch`,view:a,type:`f32`,access:`read`},{name:`normals`,view:d,type:`f32`,access:`read_write`},{name:`statuses`,view:r.output.status,type:`u32`,access:`read_write`},...f],declarations:_,body:`let replicate = index / ${c}u;
let component = index % ${c}u;
let status = select(u32(scratch[scratchOffset]), 1u, replicate >= ${m});
if (component == 0u) { statuses[statusesOffset + replicate] = status; }
normals[normalsOffset + index] = 0.0;
if (status != 0u) { return; }
let random = philox4x32(vec4<u32>(replicate + ${y}, component, 0u, 0u), vec2<u32>(${b}, ${v.conditionalGaussianSimulation.id}u));
// Box-Muller with an open radius uniform, as in the cooperative path (same words, same draws).
normals[normalsOffset + index] = sqrt(-2.0 * log(philoxOpenUnitFloat(random.x))) * cos(6.28318530718 * (f32(random.y >> 8u) + 0.5) / 16777216.0);`}),p(e,{id:`${n}-blocked-realizations`,operation:`GPUConditionalGaussianSimulation`,variant:`blocked-realizations`,invocationCount:x*S*z,workgroupSize:z,guardIndex:!1,bindings:[{name:`scratch`,view:a,type:`f32`,access:`read`},{name:`moments`,view:o,type:`f32`,access:`read`},{name:`normals`,view:d,type:`f32`,access:`read`},{name:`values`,view:r.output.values,type:`f32`,access:`read_write`},{name:`statuses`,view:r.output.status,type:`atomic<u32>`,access:`read_write`},...f],declarations:`${h}
var<workgroup> workgroupActive: u32;
var<workgroup> factorTile: array<f32, ${z}>;
var<workgroup> normalTile: array<f32, ${z}>;`,body:`let localQuery = localInvocationIndex / ${R}u;
let localReplicate = localInvocationIndex % ${R}u;
let query = (workgroupIndex / ${S}u) * ${R}u + localQuery;
let replicate = (workgroupIndex % ${S}u) * ${R}u + localReplicate;
if (localInvocationIndex == 0u) { workgroupActive = u32(scratch[scratchOffset] == 0.0); }
if (workgroupUniformLoad(&workgroupActive) == 0u) { return; }
let observedCount = u32(scratch[scratchOffset + 1u]);
var value = 0.0;
if (query < ${c}u) { value = moments[momentsOffset + query * 2u]; }
for (var componentStart = 0u; componentStart < ${c}u; componentStart += ${R}u) {
  factorTile[localInvocationIndex] = 0.0;
  normalTile[localInvocationIndex] = 0.0;
  let factorColumn = componentStart + localReplicate;
  if (query < ${c}u && factorColumn <= query) { factorTile[localInvocationIndex] = scratch[scratchOffset + 2u + (observedCount + query) * ${i}u + observedCount + factorColumn]; }
  let normalComponent = componentStart + localQuery;
  if (replicate < ${m} && normalComponent < ${c}u) { normalTile[localInvocationIndex] = normals[normalsOffset + replicate * ${c}u + normalComponent]; }
  workgroupBarrier();
  for (var component = 0u; component < ${R}u; component++) {
    if (componentStart + component <= query) { value += factorTile[localQuery * ${R}u + component] * normalTile[component * ${R}u + localReplicate]; }
  }
  workgroupBarrier();
}
if (query < ${c}u && replicate < ${m}) {
  values[valuesOffset + replicate * ${c}u + query] = value;
  if (!isFiniteValue(value)) { atomicMax(&statuses[statusesOffset + replicate], 2u); }
}`}),p(e,{id:`${n}-blocked-aliased-realizations`,operation:`GPUConditionalGaussianSimulation`,variant:`blocked-aliased-realizations`,invocationCount:u,bindings:[{name:`scratch`,view:a,type:`f32`,access:`read`},{name:`moments`,view:o,type:`f32`,access:`read`},{name:`statuses`,view:r.output.status,type:`u32`,access:`read`},{name:`values`,view:r.output.values,type:`f32`,access:`read_write`}],body:`let replicate = index / ${c}u;
if (statuses[statusesOffset + replicate] != 0u) { return; }
let query = index % ${c}u;
let observedCount = u32(scratch[scratchOffset + 1u]);
let canonicalRow = u32(scratch[scratchOffset + ${t.observationStart}u + observedCount + query]);
if (canonicalRow < observedCount) { values[valuesOffset + index] = moments[momentsOffset + query * 2u]; }
else if (canonicalRow < observedCount + query) {
  // The earliest matching query never writes in this pass; aliases cannot form chains.
  values[valuesOffset + index] = values[valuesOffset + replicate * ${c}u + canonicalRow - observedCount];
}`}),p(e,{id:`${n}-blocked-realization-status`,operation:`GPUConditionalGaussianSimulation`,variant:`blocked-realization-status`,invocationCount:u,bindings:[{name:`statuses`,view:r.output.status,type:`u32`,access:`read`},{name:`values`,view:r.output.values,type:`f32`,access:`read_write`}],declarations:g,body:`if (statuses[statusesOffset + index / ${c}u] != 0u) { values[valuesOffset + index] = getNaN(); }`})]}var H=4096,U=Object.freeze({...d,measure:`distance`}),W=class{id;spatialContext;props;preparationControl;preparationControlBuffer;preparationStatisticsView;ownedBuffers=[];destroyed=!1;constructor(o){this.props=o=a(o,[`covariance`,`id`,`mean`,`observations`,`output`,`positions`,`queries`,`replicateCount`,`replicateOffset`,`reusePreparation`,`seed`,`spatialContext`],[`values`,`moments`,`status`]),this.id=o.id??`conditional-gaussian-simulation`,n({id:this.id,contributor:`GPUConditionalGaussianSimulation`},o,{positions:{required:!0,viewType:`data`,formats:[`float32x2`]},observations:{required:!0,viewType:`data`,formats:[`float32x4`]},queries:{required:!0,viewType:`data`,formats:[`float32x2`]},"output.values":{required:!0,viewType:`data`,formats:[`float32`]},"output.moments":{required:!0,viewType:`data`,formats:[`float32x2`]},"output.status":{required:!0,viewType:`data`,formats:[`uint32`]}}),this.spatialContext=u(this.id,o.spatialContext,U),E(o.covariance,this.id),C(this.id,`covariance.range`,o.covariance.range,Number.MIN_VALUE),C(this.id,`covariance.sill`,o.covariance.sill,0),C(this.id,`covariance.nugget`,o.covariance.nugget??0,0),C(this.id,`covariance total sill`,o.covariance.sill+(o.covariance.nugget??0),Number.MIN_VALUE),i(this.id,o.covariance.model!==`matern`,`covariance.model must not be matern (Matern); use a supported closed-form family`),x(this.id,`replicateCount`,o.replicateCount,1),x(this.id,`replicateOffset`,o.replicateOffset??0,0),b(this.id,`observations plus queries`,o.positions.length+o.queries.length,H),i(this.id,!(o.queries.length<1||o.positions.length!==o.observations.length||o.output.values.length<o.queries.length*o.replicateCount||o.output.moments.length<o.queries.length||o.output.status.length<o.replicateCount||!Number.isInteger(o.seed)||o.seed<0||o.seed>4294967295||(o.replicateOffset??0)+o.replicateCount>4294967296||!Number.isFinite(o.mean??0)),`queries.length must be at least 1; observations.length must equal positions.length; output.values/moments/status must cover queryCount * replicateCount/queryCount/replicateCount; seed must be uint32, replicateOffset + replicateCount at most 4294967296 and mean finite`),C(this.id,`mean`,o.mean??0),r(this.id,o.output,[{read:{moments:o.reusePreparation?void 0:o.output.moments},write:{values:o.output.values,status:o.output.status,moments:o.reusePreparation&&o.positions.length<=128&&o.queries.length<=128?o.output.moments:void 0}},{write:{moments:o.output.moments}},...o.positions.length>128||o.queries.length>128?[{read:{status:o.output.status},write:{values:o.output.values}}]:[]]),t(this.id,Object.values(o.output),[o.positions,o.observations,o.queries]),e(this.id,[o.positions,o.observations,o.queries],Object.values(o.output)),o.reusePreparation&&(b(this.id,`replicateCount with reusePreparation`,o.replicateCount,4294967295),this.preparationControl=Uint32Array.of(1,1,0,o.seed,o.replicateOffset??0,o.replicateCount),new Float32Array(this.preparationControl.buffer)[2]=o.mean??0)}get preparationStatistics(){return this.preparationStatisticsView}invalidatePreparation(){let e=this.getPreparationControl();i(this.id,e[0]<4294967295&&e[1]<4294967295,`invalidatePreparation generations must stay below 2^32 - 1; create a new producer`),e[0]++,e[1]++,this.writePreparationControl()}invalidateObservations(){let e=this.getPreparationControl();i(this.id,e[1]<4294967295,`invalidateObservations generations must stay below 2^32 - 1; create a new producer`),e[1]++,this.writePreparationControl()}setMean(e){let t=this.getPreparationControl();C(this.id,`mean`,e),i(this.id,t[1]<4294967295,`setMean generations must stay below 2^32 - 1; create a new producer`),new Float32Array(t.buffer)[2]=e,t[1]++,this.writePreparationControl()}setDrawParameters(e){let t=this.getPreparationControl(),n=e.seed??t[3],r=e.replicateOffset??t[4],i=e.replicateCount??t[5];x(this.id,`seed`,n,0,4294967295),x(this.id,`replicateOffset`,r,0,2**53-1),x(this.id,`replicateCount`,i,1,this.props.replicateCount),b(this.id,`replicateOffset + replicateCount`,r+i,4294967296),t[3]=n,t[4]=r,t[5]=i,this.writePreparationControl()}destroy(){for(let e of this.ownedBuffers)e.destroy();this.ownedBuffers=[],this.preparationControlBuffer=void 0,this.preparationStatisticsView=void 0,this.destroyed=!0}getPreparationControl(){return i(this.id,!!this.preparationControl&&!this.destroyed,`preparation controls need reusePreparation and a producer that was not destroyed`),this.preparationControl}writePreparationControl(){this.preparationControlBuffer&&this.preparationControlBuffer.write(this.getPreparationControl())}getCommandNodes(e){let t=[],n={};try{let r=this.createCommandNodes(e,t,n);return this.ownedBuffers.push(...t),t.length&&(this.preparationControlBuffer=n.controlBuffer,this.preparationStatisticsView=n.statisticsView),r}catch(e){for(let e of t)e.destroy();throw e}}createCommandNodes(e,t,n){let{id:r,props:a}=this,s=Math.max(1,a.positions.length+a.queries.length),u=a.queries.length;o(e,r,{positions:a.positions,observations:a.observations,queries:a.queries,...a.output}),(a.positions.length>128||u>128)&&O(e,r,a.reusePreparation?8:6,256);let d=s*s,f=2+d+s*5;y(e.device,r,`joint covariance factor`,f*4,`reduce observations plus queries`),y(e.device,r,`realization batch`,u*a.replicateCount*4,`reduce replicateCount and use replicateOffset for explicit batches`),y(e.device,r,`blocked preparation dispatch`,(Math.ceil(s/16)*5+10)*16,`reduce observations plus queries`);let b=(n,i,a,o)=>{let s=e.device.createBuffer({id:`${r}-${n}`,byteLength:a*(i===`float32x2`?8:4),usage:c.STORAGE|c.COPY_SRC|c.COPY_DST,...o?{data:o}:{}});return t.push(s),{buffer:s,view:S(e,`${r}-${n}`,s,i,a)}},x=!!this.preparationControl;x&&i(this.id,!this.destroyed&&this.ownedBuffers.length===0,`with reusePreparation is added to one graph, once, before destroy`);let C=x?b(`factor`,`float32`,f).view:l(e,`${r}-factor`,`float32`,f),E=x?b(`preparation-moments`,`float32x2`,u).view:a.output.moments,D=x?b(`preparation-control`,`uint32`,6,this.preparationControl):void 0,k=x?b(`preparation-state`,`uint32`,7,new Uint32Array(7)).view:void 0;D&&k&&(n.controlBuffer=D.buffer,n.statisticsView=e.createDataView(k.buffer,{format:`uint32x2`,length:1,byteOffset:16}));let A=x?`bitcast<f32>(preparationControl[preparationControlOffset + 2u])`:m(a.mean??0),j=2+d,M=j+s*2,N=M+s,P=N+s,F=[{name:`positions`,view:a.positions,type:`f32`,access:`read`},{name:`observations`,view:a.observations,type:`f32`,access:`read`},{name:`queries`,view:a.queries,type:`f32`,access:`read`},{name:`scratch`,view:C,type:`f32`,access:`read_write`},{name:`moments`,view:E,type:`f32`,access:`read_write`},...D&&k?[{name:`preparationControl`,view:D.view,type:`u32`,access:`read`},{name:`preparationState`,view:k,type:`u32`,access:`read_write`}]:[]],I=`${w({positions:2,observations:4,queries:2})}\n${g}\n${h}\n${T(a.covariance)}
fn point(row: u32) -> vec2<f32> { return vec2<f32>(scratch[scratchOffset + ${j}u + row * 2u], scratch[scratchOffset + ${j+1}u + row * 2u]); }
fn factor(row: u32, column: u32) -> f32 { return scratch[scratchOffset + 2u + row * ${s}u + column]; }
fn writeFactor(row: u32, column: u32, value: f32) { scratch[scratchOffset + 2u + row * ${s}u + column] = value; }`,L=(t,n,i=!1)=>p(e,{id:`${r}-${t}`,operation:`GPUConditionalGaussianSimulation`,variant:t,invocationCount:i?64:1,workgroupSize:i?64:2,guardIndex:!i,bindings:F,declarations:I+(i?`
var<workgroup> failed: atomic<u32>;`+(x?`
var<workgroup> shouldFactor: u32;`:``):``),body:n}),R=L(`prepare-conditioning`,`${x?`
// State: applied geometry/value generations, factor/moment gates, execution counts, valid factor.
preparationState[preparationStateOffset + 2u] = 0u;
preparationState[preparationStateOffset + 3u] = 0u;
var rebuildFactor = preparationState[preparationStateOffset + 6u] != 1u || preparationState[preparationStateOffset] != preparationControl[preparationControlOffset];
if (!rebuildFactor && preparationState[preparationStateOffset + 1u] == preparationControl[preparationControlOffset + 1u] && scratch[scratchOffset] == 0.0) { return; }
let previousObservedCount = u32(scratch[scratchOffset + 1u]);
// Any failed validation invalidates reuse until a complete preparation succeeds.
preparationState[preparationStateOffset + 6u] = 0u;
preparationState[preparationStateOffset + 3u] = 1u;
`:``}
scratch[scratchOffset] = 1.0; scratch[scratchOffset + 1u] = 0.0;
for (var query = 0u; query < ${u}u; query++) { moments[momentsOffset + query * 2u] = getNaN(); moments[momentsOffset + query * 2u + 1u] = getNaN(); }
var observedCount = 0u;
for (var sample = 0u; sample < ${a.positions.length}u; sample++) {
  let observation = read_observations(sample); if (!(observation.w > 0.0)) { continue; }
  let position = read_positions(sample);
  if (!isFiniteValue(observation.x) || !isFiniteValue(observation.y) || observation.y < 0.0 || !isFiniteValue(position.x) || !isFiniteValue(position.y)) { return; }
  ${x?`if (!rebuildFactor && (any(point(observedCount) != position) || scratch[scratchOffset + ${N}u + observedCount] != observation.y)) { rebuildFactor = true; }`:``}
  scratch[scratchOffset + ${j}u + observedCount * 2u] = position.x;
  scratch[scratchOffset + ${j+1}u + observedCount * 2u] = position.y;
  let centered = observation.x - ${A};
  if (!isFiniteValue(centered)) { scratch[scratchOffset] = 2.0; return; }
  scratch[scratchOffset + ${M}u + observedCount] = centered;
  scratch[scratchOffset + ${N}u + observedCount] = observation.y;
  observedCount++;
}
scratch[scratchOffset + 1u] = f32(observedCount);
${x?`if (observedCount != previousObservedCount) { rebuildFactor = true; }`:``}
for (var query = 0u; query < ${u}u; query++) {
  let position = read_queries(query); if (!isFiniteValue(position.x) || !isFiniteValue(position.y)) { return; }
  let row = observedCount + query;
  ${x?`if (!rebuildFactor && any(point(row) != position)) { rebuildFactor = true; }`:``}
  scratch[scratchOffset + ${j}u + row * 2u] = position.x;
  scratch[scratchOffset + ${j+1}u + row * 2u] = position.y;
  scratch[scratchOffset + ${N}u + row] = 0.0;
}
scratch[scratchOffset] = 0.0;
${x?`preparationState[preparationStateOffset + 2u] = u32(rebuildFactor);
preparationState[preparationStateOffset + 6u] = u32(!rebuildFactor);`:``}`);return a.positions.length>128||u>128?[R,...B(e,{id:r,props:a,capacity:s,scratch:C,moments:E,control:D?.view,preparationState:k,declarations:I,conditionBindings:F,observationStart:M,errorStart:N,whitenedStart:P,meanExpression:A})]:[R,L(`cooperative-factor`,`
${x?`
if (localInvocationIndex == 0u) { shouldFactor = u32(preparationState[preparationStateOffset + 2u] != 0u && scratch[scratchOffset] == 0.0); }
if (workgroupUniformLoad(&shouldFactor) == 0u) { return; }
if (localInvocationIndex == 0u) { preparationState[preparationStateOffset + 4u]++; }
`:``}
if (localInvocationIndex == 0u) { atomicStore(&failed, select(1u, 0u, scratch[scratchOffset] == 0.0)); }
workgroupBarrier();
let observedCount = u32(scratch[scratchOffset + 1u]);
let size = observedCount + ${u}u;
let tolerance = ${m((a.covariance.sill+(a.covariance.nugget??0))*1e-6)};
// Every lane reaches every barrier, including inactive rows and failed factorizations.
for (var column = 0u; column < ${s}u; column++) {
  if (localInvocationIndex == 0u && column < size && atomicLoad(&failed) == 0u) {
    var value = covariance(point(column), point(column)) + scratch[scratchOffset + ${N}u + column];
    for (var component = 0u; component < column; component++) { let loading = factor(column, component); value -= loading * loading; }
    if (!isFiniteValue(value) || value < -tolerance || (column < observedCount && value <= tolerance)) { atomicStore(&failed, 1u); }
    else { writeFactor(column, column, sqrt(max(value, 0.0))); }
  }
  storageBarrier();
  workgroupBarrier();
  if (atomicLoad(&failed) == 0u) {
    for (var row = column + 1u + localInvocationIndex; row < size; row += 64u) {
      var value = covariance(point(row), point(column));
      for (var component = 0u; component < column; component++) { value -= factor(row, component) * factor(column, component); }
      let diagonal = factor(column, column);
      if (diagonal == 0.0) {
        if (abs(value) > tolerance) { atomicStore(&failed, 1u); }
        else { writeFactor(row, column, 0.0); }
      } else {
        let loading = value / diagonal;
        if (!isFiniteValue(loading)) { atomicStore(&failed, 1u); }
        else { writeFactor(row, column, loading); }
      }
    }
  }
  // Storage factors and the workgroup failure flag have separate memory classes.
  storageBarrier();
  workgroupBarrier();
}
if (localInvocationIndex == 0u && atomicLoad(&failed) != 0u && scratch[scratchOffset] == 0.0) {
  scratch[scratchOffset] = 2.0;
}
${x?`if (localInvocationIndex == 0u && scratch[scratchOffset] == 0.0) {
preparationState[preparationStateOffset + 6u] = 1u;
preparationState[preparationStateOffset] = preparationControl[preparationControlOffset];
}`:``}
`,!0),L(`conditional-moments`,`${x?`if (preparationState[preparationStateOffset + 3u] == 0u) { return; }`:``}
if (scratch[scratchOffset] != 0.0) { return; }
${x?`preparationState[preparationStateOffset + 5u]++;`:``}
scratch[scratchOffset] = 2.0;
let observedCount = u32(scratch[scratchOffset + 1u]);
for (var row = 0u; row < observedCount; row++) {
  var value = scratch[scratchOffset + ${M}u + row];
  for (var column = 0u; column < row; column++) { value -= factor(row, column) * scratch[scratchOffset + ${P}u + column]; }
  let whitened = value / factor(row, row);
  if (!isFiniteValue(whitened)) { return; }
  scratch[scratchOffset + ${P}u + row] = whitened;
}
var expectations: array<f32, ${u}>;
var variances: array<f32, ${u}>;
for (var query = 0u; query < ${u}u; query++) {
  let row = observedCount + query; var expectation = ${A}; var variance = 0.0;
  for (var column = 0u; column < observedCount; column++) { expectation += factor(row, column) * scratch[scratchOffset + ${P}u + column]; }
  for (var component = 0u; component <= query; component++) { let loading = factor(row, observedCount + component); variance += loading * loading; }
  if (!isFiniteValue(expectation) || !isFiniteValue(variance)) { return; }
  expectations[query] = expectation; variances[query] = variance;
}
for (var query = 0u; query < ${u}u; query++) {
  moments[momentsOffset + query * 2u] = expectations[query]; moments[momentsOffset + query * 2u + 1u] = variances[query];
}
scratch[scratchOffset] = 0.0;
${x?`preparationState[preparationStateOffset + 1u] = preparationControl[preparationControlOffset + 1u];`:``}`),p(e,{id:r,operation:`GPUConditionalGaussianSimulation`,variant:`joint-realizations`,invocationCount:a.replicateCount,workgroupSize:32,bindings:[{name:`scratch`,view:C,type:`f32`,access:`read`},{name:`moments`,view:E,type:`f32`,access:`read`},{name:`values`,view:a.output.values,type:`f32`,access:`read_write`},{name:`statuses`,view:a.output.status,type:`u32`,access:`read_write`},...D?[{name:`preparationControl`,view:D.view,type:`u32`,access:`read`},{name:`outputMoments`,view:a.output.moments,type:`f32`,access:`read_write`}]:[]],declarations:`${g}\n${h}\n${_}`,body:`
${x?`
if (index == 0u) {
  for (var query = 0u; query < ${u}u; query++) {
    outputMoments[outputMomentsOffset + query * 2u] = moments[momentsOffset + query * 2u];
    outputMoments[outputMomentsOffset + query * 2u + 1u] = moments[momentsOffset + query * 2u + 1u];
  }
}
if (index >= preparationControl[preparationControlOffset + 5u]) {
  statuses[statusesOffset + index] = 1u;
  for (var query = 0u; query < ${u}u; query++) { values[valuesOffset + index * ${u}u + query] = getNaN(); }
  return;
}
`:``}
statuses[statusesOffset + index] = u32(scratch[scratchOffset]);
if (scratch[scratchOffset] != 0.0) {
  for (var query = 0u; query < ${u}u; query++) { values[valuesOffset + index * ${u}u + query] = getNaN(); }
  return;
}
let observedCount = u32(scratch[scratchOffset + 1u]);
var normal: array<f32, ${u}>;
for (var query = 0u; query < ${u}u; query++) {
  let random = philox4x32(vec4<u32>(index + ${x?`preparationControl[preparationControlOffset + 4u]`:`${a.replicateOffset??0}u`}, query, 0u, 0u), vec2<u32>(${x?`preparationControl[preparationControlOffset + 3u]`:`${a.seed}u`}, ${v.conditionalGaussianSimulation.id}u));
  // Box-Muller. The radius uniform is open, (0, 1): the 24-bit form rounds to exactly 1.0 for the
  // largest word, which made that draw exactly zero. The blocked path draws the same way.
  normal[query] = sqrt(-2.0 * log(philoxOpenUnitFloat(random.x))) * cos(6.28318530718 * (f32(random.y >> 8u) + 0.5) / 16777216.0);
}
for (var query = 0u; query < ${u}u; query++) {
  var realization = moments[momentsOffset + query * 2u];
  for (var component = 0u; component <= query; component++) { realization += scratch[scratchOffset + 2u + (observedCount + query) * ${s}u + observedCount + component] * normal[component]; }
  values[valuesOffset + index * ${u}u + query] = realization;
  if (!isFiniteValue(realization)) { statuses[statusesOffset + index] = 2u; }
}
if (statuses[statusesOffset + index] != 0u) {
  for (var query = 0u; query < ${u}u; query++) { values[valuesOffset + index * ${u}u + query] = getNaN(); }
}`})]}},G=16,K=j({parameters:N,caption:`One simulated field that honors the samples; switch to the mean or spread of 16 draws.`,createInputs:({random:e,world:t})=>L(e,t,28,40),build(e,{grid:t,samples:n,observations:r},i){let a=t.columns*t.rows,o=e.allocate(`realizations`,`float32`,a*G),s=e.allocate(`moments`,`float32x2`,a);e.graph.add(new W({positions:e.upload(`positions`,`float32x2`,n.positions).view,observations:e.upload(`observations`,`float32x4`,r).view,queries:e.upload(`queries`,`float32x2`,t.centers).view,covariance:{model:`exponential`,range:i.range,sill:.06,nugget:0},mean:.5,seed:i.seed,replicateCount:G,output:{values:o.view,moments:s.view,status:e.allocate(`status`,`uint32`,G).view}}));let{selected:c,index:l}=P(e,o,a,`realization`);return{update:e=>l.write(Uint32Array.of(e.replicate)),outputs:{realization:c,mean:F(e,s,0,`mean`,2),spread:F(e,s,1,`spread`,2),positions:e.upload(`sample-positions`,`float32x2`,n.positions),sampleValues:e.upload(`sample-values`,`float32`,n.values)}}},rebuildOn:[`seed`,`range`],interaction:M(N,{kind:`time`,hint:`play the replicates`,x:`replicate`,decorate:e=>({readout:`replicate ${e.replicate+1} of ${G} · seed ${e.seed}`})}),draw:({inputs:e,outputs:t,values:n})=>[{layer:`raster`,values:[t.realization,t.mean,t.spread][n.output],columns:e.grid.columns,rows:e.grid.rows,range:n.output===2?`auto`:[0,1],smoothing:!0},...I(t.positions,t.sampleValues)]});export{K as default};