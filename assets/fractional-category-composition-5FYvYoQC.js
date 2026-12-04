import{rt as e}from"./dist-DkmyNt-b.js";import{d as t,g as n,h as r,m as i,n as a,r as o,v as s,y as c}from"./construction-snapshot-DoJVhTks.js";import{r as l}from"./raster-storage-preflight-7PdhsIKy.js";import{N as u,_ as d,i as f,j as p,l as m,r as h,v as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as _,r as v,t as ee}from"./raster-fractional-tile-kernel-D4_JaGbn.js";import{f as y,o as b,r as x}from"./analysis-validation-error-CvcPbFHS.js";import{i as S,n as C,t as w}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{n as T}from"./graph-vector-view-utils-yrbf6rx_.js";import{i as E,r as D,t as O}from"./gpu-chunk-utils-DgInFgjk.js";import{t as k}from"./gpu-elementwise-BHm61dT2.js";import{t as A}from"./gpu-gather-B0Pk5qPs.js";import{t as j}from"./gpu-scatter-CGIcbWn7.js";import{s as M,t as N,u as te}from"./wgsl-kernel-nodes-fscJqtt3.js";import{o as ne}from"./sorted-segment-sums-CXGMYNg_.js";import{S as re,b as P,c as F,d as ie,p as I,r as L,v as R}from"./raster-band-utils-CSuUYOxG.js";import{n as z}from"./raster-grid-metadata-DO6MhI3g.js";import{r as B,u as V}from"./raster-grid-004g_EJ0.js";import{n as ae,t as oe}from"./raster-cell-area-scale-BihpbiON.js";import{a as se,o as ce,r as H,s as le}from"./raster-expansion-utils-Cvwnu3CN.js";import{t as ue}from"./raster-band-CkYV6eRc.js";import{n as de}from"./define-run-CmSjKmXo.js";import{Yl as fe}from"./entry-preview-BpX85BBF.js";import{t as pe}from"./bands-B1XJ904f.js";import{a as me,i as he,l as ge,o as _e,s as ve,t as ye,u as be}from"./zones-DLD_UYGy.js";import{o as xe}from"./labels-DCti69jO.js";function Se(e,r){let i=[],a=T(r.values);r.valueOrder&&(a=T(r.valueOrder).map((n,a)=>{let o=t(e,`${r.id}-ordered-${a}`,r.values.format,n.length);return i.push(...new A({id:`${r.id}-gather-order-${a}`,source:r.values,indices:n,output:o}).getCommandNodes(e)),o}));let o=r.values.format===`float32`?`f32`:`u32`,s=r.stats.queriesPerTile;for(let c=0;c<r.stats.segmentCount;c++){let l=D(e,r.segments,c*4,4),u=l.data[0];l.data.length>1&&(u=t(e,`${r.id}-descriptor-${c}`,`uint32`,4),i.push(...new k({id:`${r.id}-descriptor-copy-${c}`,input:l,output:u,operation:`copy`}).getCommandNodes(e)));let d=n(u);for(let l=0;l<r.stats.maximumQueryCount;l+=s){let f=Math.min(s,r.stats.maximumQueryCount-l),p=`${r.id}-${c}-${l}`,m=t(e,`${p}-indices`,`uint32`,f),h=t(e,`${p}-queries`,r.queries.format,f),g=t(e,`${p}-positions`,`uint32`,f);i.push(O(e,{id:`${p}-prepare`,inputs:{descriptor:u},outputs:{indices:m,errors:r.validationErrors},dispatch:{x:1,y:1,z:1},workgroupSize:1,source:`
@group(0) @binding(0) var<storage, read> descriptor: array<u32>;
@group(0) @binding(1) var<storage, read_write> indices: array<u32>;
@group(0) @binding(2) var<storage, read_write> errors: array<atomic<u32>>;
@compute @workgroup_size(1)
fn main() {
  let valueStart = descriptor[${d}u];
  let valueCount = descriptor[${d+1}u];
  let queryStart = descriptor[${d+2}u];
  let queryCount = descriptor[${d+3}u];
  var valid = true;
  if (valueStart > ${r.stats.orderedValueCount}u || valueCount > ${r.stats.orderedValueCount}u - valueStart) {
    atomicOr(&errors[${n(r.validationErrors)}u], 1u);
    valid = false;
  } else if (queryStart > ${r.queries.length}u || queryCount > ${r.queries.length}u - queryStart || queryCount > ${r.stats.maximumQueryCount}u) {
    atomicOr(&errors[${n(r.validationErrors)}u], 2u);
    valid = false;
  }
  for (var index = 0u; index < ${f}u; index++) {
    indices[index] = 0xffffffffu;
    if (valid && ${l}u + index < queryCount) { indices[index] = queryStart + ${l}u + index; }
  }
}`})),i.push(...new A({id:`${p}-gather-queries`,source:r.queries,indices:m,output:h}).getCommandNodes(e)),i.push(O(e,{id:`${p}-validate`,inputs:{queries:h,descriptor:u},outputs:{indices:m,positions:g,errors:r.validationErrors},dispatch:{x:1,y:1,z:1},workgroupSize:1,source:`
@group(0) @binding(0) var<storage, read> queries: array<${o}>;
@group(0) @binding(1) var<storage, read> descriptor: array<u32>;
@group(0) @binding(2) var<storage, read_write> indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> positions: array<u32>;
@group(0) @binding(4) var<storage, read_write> errors: array<atomic<u32>>;
@compute @workgroup_size(1)
fn main() {
  var stopped = false;
  for (var index = 0u; index < ${f}u; index++) {
    positions[index] = descriptor[${d}u];
    if (indices[index] == 0xffffffffu) { continue; }
    if (stopped) { indices[index] = 0xffffffffu; continue; }
    let value = queries[index];
    ${o===`f32`?`if ((bitcast<u32>(value) & 0x7f800000u) == 0x7f800000u) {
      atomicOr(&errors[${n(r.validationErrors)}u], 8u);
      indices[index] = 0xffffffffu;
      stopped = true;
      continue;
    }`:``}
    if (index > 0u && value < queries[index - 1u]) { atomicOr(&errors[${n(r.validationErrors)}u], 4u); }
  }
}`}));let _=0;for(let[t,r]of a.entries())r.length&&i.push(O(e,{id:`${p}-search-${t}`,inputs:{values:r,queries:h,descriptor:u,indices:m},outputs:{positions:g},dispatch:{x:1,y:1,z:1},workgroupSize:256,source:`
@group(0) @binding(0) var<storage, read> values: array<${o}>;
@group(0) @binding(1) var<storage, read> queries: array<${o}>;
@group(0) @binding(2) var<storage, read> descriptor: array<u32>;
@group(0) @binding(3) var<storage, read> indices: array<u32>;
@group(0) @binding(4) var<storage, read_write> positions: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) index: u32) {
  if (index >= ${f}u) { return; }
  if (indices[index] == 0xffffffffu) { return; }
  let first = max(descriptor[${d}u], ${_}u);
  let last = min(descriptor[${d}u] + descriptor[${d+1}u], ${_+r.length}u);
  if (first >= last) { return; }
  var low = first - ${_}u;
  var high = last - ${_}u;
  loop {
    if (low >= high) { break; }
    let middle = low + (high - low) / 2u;
    if (values[${n(r)}u + middle * ${r.byteStride/4}u] < queries[index]) { low = middle + 1u; }
    else { high = middle; }
  }
  positions[index] += low - (first - ${_}u);
}`})),_+=r.length;i.push(...new j({id:`${p}-publish`,source:g,indices:m,output:r.output}).getCommandNodes(e))}}return i}var U=64,Ce=32,W=256,G=4,we=class{id;values;valueOrder;queries;segments;output;validationErrors;preserveValidationErrors;stats;constructor(e){this.id=e.id??`gpu-galloping-search`,this.values=e.values,this.valueOrder=e.valueOrder,this.queries=e.queries,this.segments=e.segments,this.output=e.output,this.validationErrors=e.validationErrors,this.preserveValidationErrors=e.preserveValidationErrors??!1;for(let e of T(this.values))Oe(e,`${this.id} values`);if(this.valueOrder)for(let e of T(this.valueOrder))s(e,`${this.id} valueOrder`);for(let e of T(this.queries))c(e,[`float32`,`uint32`],`${this.id} queries`);for(let e of T(this.segments))s(e,`${this.id} segments`);for(let e of T(this.output))s(e,`${this.id} output`);if(s(this.validationErrors,`${this.id} validationErrors`),this.values.format!==this.queries.format)throw Error(`${this.id} values and queries must have matching scalar formats`);if(this.segments.length%G!==0)throw Error(`${this.id} segments must contain complete four-word records`);if(this.output.length!==this.queries.length)throw Error(`${this.id} output and queries must have matching lengths`);if(this.validationErrors.length!==1)throw Error(`${this.id} validationErrors must contain one uint32`);if(!Number.isSafeInteger(e.maximumQueryCount)||e.maximumQueryCount<0||e.maximumQueryCount>4294967295)throw Error(`${this.id} maximumQueryCount must be a non-negative safe integer`);let t=e.queriesPerTile??Ce;if(!Number.isSafeInteger(t)||t<1||t>W)throw Error(`${this.id} queriesPerTile must be an integer from 1 through ${W}`);let n=[this.values,...this.valueOrder?[this.valueOrder]:[],this.queries,this.segments];if(n.flatMap(T).some(e=>T(this.output).some(t=>e.buffer===t.buffer))||n.flatMap(T).some(e=>e.buffer===this.validationErrors.buffer)||T(this.output).some(e=>e.buffer===this.validationErrors.buffer))throw Error(`${this.id} sources, output, and validationErrors must use separate buffers`);let r=this.segments.length/G,i=Math.ceil(e.maximumQueryCount/t);this.stats=Object.freeze({orderedValueCount:this.valueOrder?.length??this.values.length,indirect:!!this.valueOrder,segmentCount:r,maximumQueryCount:e.maximumQueryCount,queriesPerTile:t,maximumSearchCount:r*i})}getCommandNodes(e){let t=[];return E(e,[this.values,this.queries,this.segments,...this.valueOrder?[this.valueOrder]:[]],[this.output,this.validationErrors]),this.preserveValidationErrors||t.push(...Te(e,this.id,this.validationErrors)),this.stats.maximumSearchCount>0&&([this.values,this.valueOrder,this.queries,this.segments,this.output].some(e=>e instanceof y)?t.push(...Se(e,this)):t.push(...Ee(e,this))),t}};function Te(e,t,r){let a=[],o=`
const ERROR_OFFSET: u32 = ${n(r)}u;
@group(0) @binding(0) var<storage, read_write> errors: array<u32>;
@compute @workgroup_size(1) fn main() { errors[ERROR_OFFSET] = 0u; }`;return a.push(b({id:`${t}-clear-validation`,resources:[{buffer:r,usage:`storage-write`}],workload:{operation:`GPUGallopingSearch`,commandCount:1,maximumWorkgroupCount:1,maximumInvocationCount:1},compile:({device:e})=>{let n=new S(e,{id:`${t}-clear-validation`,source:o,shaderLayout:{bindings:[{name:`errors`,type:`storage`,group:0,location:0}]}});return{encode:({computePass:e,getBuffer:t})=>{n.dispatch(e,{bindings:{errors:i(r,t)},x:1})},destroy:()=>n.destroy()}}})),a}function Ee(e,t){let r=[],i=Math.ceil(t.stats.maximumQueryCount/t.stats.queriesPerTile),a=w(t.id,t.stats.maximumSearchCount,U,e.device.limits.maxComputeWorkgroupsPerDimension),o=t.values.format===`float32`?`f32`:`u32`,s=t.values.byteStride/Uint32Array.BYTES_PER_ELEMENT,c=t.valueOrder?`@group(0) @binding(1) var<storage, read> valueOrder: array<u32>;`:``,l=t.valueOrder?2:1,u=l+1,d=l+2,f=l+3,p=t.valueOrder?`let row = valueOrder[ORDER_OFFSET + position];
  return values[VALUE_OFFSET + row * VALUE_STRIDE];`:`return values[VALUE_OFFSET + position * VALUE_STRIDE];`,m=t.values.format===`float32`?`(bitcast<u32>(searchValue) & 0x7f800000u) != 0x7f800000u`:`true`,h=`
const VALUE_COUNT: u32 = ${t.stats.orderedValueCount}u;
const QUERY_COUNT: u32 = ${t.queries.length}u;
const SEGMENT_COUNT: u32 = ${t.stats.segmentCount}u;
const MAXIMUM_QUERY_COUNT: u32 = ${t.stats.maximumQueryCount}u;
const QUERIES_PER_TILE: u32 = ${t.stats.queriesPerTile}u;
const TILES_PER_SEGMENT: u32 = ${i}u;
const JOB_COUNT: u32 = ${t.stats.maximumSearchCount}u;
const VALUE_OFFSET: u32 = ${n(t.values)}u;
const VALUE_STRIDE: u32 = ${s}u;
const ORDER_OFFSET: u32 = ${t.valueOrder?n(t.valueOrder):0}u;
const QUERY_OFFSET: u32 = ${n(t.queries)}u;
const SEGMENT_OFFSET: u32 = ${n(t.segments)}u;
const OUTPUT_OFFSET: u32 = ${n(t.output)}u;
const ERROR_OFFSET: u32 = ${n(t.validationErrors)}u;

@group(0) @binding(0) var<storage, read> values: array<${o}>;
${c}
@group(0) @binding(${l}) var<storage, read> queries: array<${o}>;
@group(0) @binding(${u}) var<storage, read> segments: array<u32>;
@group(0) @binding(${d}) var<storage, read_write> outputPositions: array<u32>;
@group(0) @binding(${f}) var<storage, read_write> validationErrors: array<atomic<u32>>;

fn readValue(position: u32) -> ${o} {
  ${p}
}

fn lowerBound(first: u32, last: u32, searchValue: ${o}) -> u32 {
  var low = first;
  var high = last;
  while (high - low > 16u) {
    let middle = low + (high - low) / 2u;
    if (readValue(middle) < searchValue) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  while (low < high && readValue(low) < searchValue) { low++; }
  return low;
}

fn gallopForward(segmentEnd: u32, position: u32, searchValue: ${o}) -> u32 {
  if (position >= segmentEnd || readValue(position) >= searchValue) { return position; }
  var step = 16u;
  var previous = position;
  loop {
    let remaining = segmentEnd - position;
    if (step >= remaining) { break; }
    let probe = position + step;
    if (readValue(probe) >= searchValue) { break; }
    previous = probe;
    step = min(step * 2u, remaining);
  }
  let upper = min(segmentEnd - 1u, position + step);
  return lowerBound(previous + 1u, upper + 1u, searchValue);
}

@compute @workgroup_size(${U}) fn main(
  @builtin(local_invocation_index) localInvocationIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  ${C(a,U)}
  if (index >= JOB_COUNT) { return; }
  let segmentIndex = index / TILES_PER_SEGMENT;
  let tileIndex = index % TILES_PER_SEGMENT;
  if (segmentIndex >= SEGMENT_COUNT) { return; }

  let descriptor = SEGMENT_OFFSET + segmentIndex * ${G}u;
  let valueStart = segments[descriptor];
  let valueCount = segments[descriptor + 1u];
  let queryStart = segments[descriptor + 2u];
  let queryCount = segments[descriptor + 3u];
  if (valueStart > VALUE_COUNT || valueCount > VALUE_COUNT - valueStart) {
    atomicOr(&validationErrors[ERROR_OFFSET], 1u);
    return;
  }
  if (queryStart > QUERY_COUNT || queryCount > QUERY_COUNT - queryStart ||
      queryCount > MAXIMUM_QUERY_COUNT) {
    atomicOr(&validationErrors[ERROR_OFFSET], 2u);
    return;
  }

  let firstQueryIndex = tileIndex * QUERIES_PER_TILE;
  if (firstQueryIndex >= queryCount) { return; }
  var searchValue = queries[QUERY_OFFSET + queryStart + firstQueryIndex];
  if (!(${m})) {
    atomicOr(&validationErrors[ERROR_OFFSET], 8u);
    return;
  }
  let valueEnd = valueStart + valueCount;
  var position = lowerBound(valueStart, valueEnd, searchValue);
  outputPositions[OUTPUT_OFFSET + queryStart + firstQueryIndex] = position;

  for (var tileOffset = 1u; tileOffset < QUERIES_PER_TILE; tileOffset++) {
    let localQueryIndex = firstQueryIndex + tileOffset;
    if (localQueryIndex >= queryCount) { break; }
    let nextSearchValue = queries[QUERY_OFFSET + queryStart + localQueryIndex];
    if (!(${m.replaceAll(`searchValue`,`nextSearchValue`)})) {
      atomicOr(&validationErrors[ERROR_OFFSET], 8u);
      break;
    }
    if (nextSearchValue < searchValue) {
      atomicOr(&validationErrors[ERROR_OFFSET], 4u);
      position = lowerBound(valueStart, valueEnd, nextSearchValue);
    } else {
      position = gallopForward(valueEnd, position, nextSearchValue);
    }
    outputPositions[OUTPUT_OFFSET + queryStart + localQueryIndex] = position;
    searchValue = nextSearchValue;
  }
}`;return r.push(...De(e,t,h,a)),r}function De(e,t,n,r){let a=[],o={values:t.values,...t.valueOrder?{valueOrder:t.valueOrder}:{},queries:t.queries,segments:t.segments,outputPositions:t.output,validationErrors:t.validationErrors},s=[{buffer:t.values,usage:`storage-read`},...t.valueOrder?[{buffer:t.valueOrder,usage:`storage-read`}]:[],{buffer:t.queries,usage:`storage-read`},{buffer:t.segments,usage:`storage-read`},{buffer:t.output,usage:`storage-write`},{buffer:t.validationErrors,usage:`storage-read-write`}];return a.push(b({id:`${t.id}-query`,resources:s,workload:{operation:`GPUGallopingSearch`,commandCount:1,maximumWorkgroupCount:r.x*r.y*r.z,maximumInvocationCount:r.x*r.y*r.z*U},compile:({device:e})=>{let a=new S(e,{id:`${t.id}-query`,source:n,shaderLayout:{bindings:Object.keys(o).map((e,t)=>({name:e,type:`storage`,group:0,location:t}))}});return{encode:({computePass:e,getBuffer:t})=>{let n={};for(let[e,r]of Object.entries(o))n[e]=i(r,t);a.dispatch(e,{bindings:n,x:r.x,y:r.y,z:r.z})},destroy:()=>a.destroy()}}})),a}function Oe(e,t){if(e.format!==`float32`&&e.format!==`uint32`||e.rowByteLength!==Uint32Array.BYTES_PER_ELEMENT||e.byteStride<Uint32Array.BYTES_PER_ELEMENT||e.byteStride%Uint32Array.BYTES_PER_ELEMENT!==0||e.byteOffset%Uint32Array.BYTES_PER_ELEMENT!==0)throw Error(`${t} must be uint32-aligned scalar GPU data`)}var K=`GPURasterFractionalCategoricalStatistics`;function ke(e,n){let{id:r,zoneDictionary:i,sourceZoneIds:a,denseZoneRows:o,invalidCount:s,zoneIds:c,failure:l}=n,u=i.length,d=t(e,`${r}-dictionary-invalid`,`uint32`,1),f=t(e,`${r}-zone-search-errors`,`uint32`,1),p=t(e,`${r}-zone-search-segment`,`uint32`,4),m=t(e,`${r}-zone-search-queries`,`uint32`,n.tupleTileSize),h=t(e,`${r}-zone-search-rows`,`uint32`,n.tupleTileSize);return{nodes:[N(e,{id:`${r}-dictionary-reset`,operation:K,view:d,type:`u32`,value:`0u`}),M(e,{id:`${r}-dictionary-validate`,operation:K,invocationCount:u,bindings:[{name:`dictionary`,view:i,type:`u32`,access:`read`},{name:`errors`,view:d,type:`atomic<u32>`,access:`read_write`}],body:`let sourceZone = dictionary[dictionaryOffset + index];
if (sourceZone == 0xffffffffu ||
    (index > 0u && sourceZone <= dictionary[dictionaryOffset + index - 1u])) {
  atomicAdd(&errors[errorsOffset], 1u);
}`}),M(e,{id:`${r}-dictionary-publish`,operation:K,invocationCount:u,bindings:[{name:`dictionary`,view:i,type:`u32`,access:`read`},{name:`errors`,view:d,type:`u32`,access:`read`},{name:`sourceZoneIds`,view:a,type:`u32`,access:`read_write`},{name:`denseZoneRows`,view:o,type:`u32`,access:`read_write`},{name:`invalidCount`,view:s,type:`u32`,access:`read_write`},{name:`failure`,view:l,type:`u32`,access:`read_write`}],body:`let invalidEntries = errors[errorsOffset];
sourceZoneIds[sourceZoneIdsOffset + index] = dictionary[dictionaryOffset + index];
denseZoneRows[denseZoneRowsOffset + index] = select(index, 0xffffffffu, invalidEntries != 0u);
if (index == 0u) {
  invalidCount[invalidCountOffset] = invalidEntries;
  if (invalidEntries != 0u) {
    failure[failureOffset] = 1u;
    failure[failureOffset + 2u] = 0u;
  }
}`})],getTile(t,n){let r=e.createDataView(m.buffer,{format:`uint32`,length:n}),a=e.createDataView(h.buffer,{format:`uint32`,length:n}),o=new we({id:`${t}-zone-search`,values:i,queries:r,segments:p,maximumQueryCount:n,queriesPerTile:1,output:a,validationErrors:f});return{rows:a,nodes:[M(e,{id:`${t}-zone-search-segment`,operation:K,invocationCount:n,bindings:[{name:`failure`,view:l,type:`u32`,access:`read`},{name:`zoneIds`,view:c,type:`u32`,access:`read`},{name:`queries`,view:r,type:`u32`,access:`read_write`},{name:`segments`,view:p,type:`u32`,access:`read_write`}],body:`let activeCount = failure[failureOffset + 2u];
let tupleBase = failure[failureOffset + 1u];
let liveTileCount = min(${n}u, activeCount - min(activeCount, tupleBase));
if (index == 0u) {
  segments[segmentsOffset] = 0u;
  segments[segmentsOffset + 1u] = ${u}u;
  segments[segmentsOffset + 2u] = 0u;
  segments[segmentsOffset + 3u] = liveTileCount;
}
if (index < liveTileCount) {
  queries[queriesOffset + index] = zoneIds[zoneIdsOffset + tupleBase + index];
}`}),...o.getCommandNodes(e),M(e,{id:`${t}-dictionary-map`,operation:K,invocationCount:n,bindings:[{name:`dictionary`,view:i,type:`u32`,access:`read`},{name:`sourceZones`,view:r,type:`u32`,access:`read`},{name:`segments`,view:p,type:`u32`,access:`read`},{name:`searchErrors`,view:f,type:`u32`,access:`read`},{name:`zoneRows`,view:a,type:`u32`,access:`read_write`},{name:`invalidCount`,view:s,type:`atomic<u32>`,access:`read_write`}],body:`if (index >= segments[segmentsOffset + 3u]) { return; }
let rowAddress = zoneRowsOffset + index;
if (searchErrors[searchErrorsOffset] == 0u) {
  let candidate = zoneRows[rowAddress];
  if (candidate < ${u}u &&
      dictionary[dictionaryOffset + candidate] == sourceZones[sourceZonesOffset + index]) {
    return;
  }
}
zoneRows[rowAddress] = 0xffffffffu;
atomicAdd(&invalidCount[invalidCountOffset], 1u);`})]}}}}var Ae=6,je=65534,q=4294967294,Me=4294967294,Ne=1048576,Pe=65535,J=1048576,Fe=1048576,Ie=256,Le=8,Re=class n{id;props;tupleTileSize;estimatedCommandNodeCount;constructor(t){t=ze(t),this.id=t.id??`fractional-categorical-statistics`,this.props=t,ce(this.id,t,{"input.storage.values":[`uint32`],"input.validity":[`uint32`],parameters:[`float32`],zoneDictionary:[`uint32`],"coverage.zoneIds":[`uint32`],"coverage.cellIds":[`uint32`],"coverage.fractions":[`float32`],"coverage.zoneValidity":[`uint32`],"coverage.status.count":[`uint32`],"coverage.status.requiredCount":[`uint32`],"coverage.status.overflow":[`uint32`],"coverage.status.candidateOverflow":[`uint32`],"coverage.status.complete":[`uint32`],"output.coverageSums":[`float32`],"output.classAreas":[`float32`],"output.proportions":[`float32`],"output.coveredArea":[`float32`],"output.validArea":[`float32`],"output.missingArea":[`float32`],"output.majority":[`uint32`],"output.minority":[`uint32`],"output.validity":[`uint32`],"output.sourceZoneIds":[`uint32`],"output.denseZoneRows":[`uint32`],"output.status.invalidCount":[`uint32`]},[`input.validity`,`parameters`,`zoneDictionary`,`coverage.status.candidateOverflow`,`coverage.status.complete`,...t.zoneDictionary?[]:[`output.sourceZoneIds`,`output.denseZoneRows`,`output.status.invalidCount`],...t.input.storage.kind===`texture`?[`input.storage.values`]:[]]);let{grid:n,input:r,coverage:i,output:a,categoryCapacity:o,zoneCount:s,zoneDictionary:c}=t;c?(u(this.id,`zoneDictionary`,c,s),x(this.id,(c.buffer.usage&e.STORAGE)!==0,`zoneDictionary buffer usage must include Buffer.STORAGE`),H(a.sourceZoneIds,s,this.id,`output.sourceZoneIds`),H(a.denseZoneRows,s,this.id,`output.denseZoneRows`),u(this.id,`output.status.invalidCount`,a.status.invalidCount,1)):x(this.id,!a.sourceZoneIds&&!a.denseZoneRows&&!a.status,`zoneDictionary is required with output.sourceZoneIds, output.denseZoneRows or output.status`),P(this.id,t.input,t.grid);let l=Y(t);for(let e of l.constraints)x(this.id,e.satisfied,`${e.quantity} in ${l.route} mode received ${e.received}; must be in [${e.minimum??0}, ${e.maximum}]; ${e.alternative??`reduce the workload`}`);this.tupleTileSize=l.tupleTileSize,this.estimatedCommandNodeCount=l.estimatedCommandNodeCount,g(this.id,this.estimatedCommandNodeCount);let d=le(this.id,n,[...L(r),...m(i),t.parameters,c],m(a));if(v(this.id,t.output,[...L(t.input),...m(t.coverage),t.parameters,c]),t.parameters&&R(this.id,t.parameters,7),V(this.id,t.cellSizeMode),I(this.id,n,t.cellSizeMode),(t.cellSizeMode??`uniform`)!==`uniform`&&!t.parameters){let{northEdge:e,southEdge:t}=B(n);x(this.id,Number.isFinite(Math.fround(e))&&Number.isFinite(Math.fround(t)),`grid.affine row edges must fit in finite float32 for cellSizeMode`)}let f=Math.fround(Math.abs(n.affine[0]*n.affine[4]-n.affine[1]*n.affine[3]));x(this.id,r.format===`uint32`&&(r.scale??1)===1&&(r.offset??0)===0,`input must be a 'uint32' band without scale or offset`),x(this.id,Number.isFinite(f)&&f>0,`grid.affine must have a finite nonzero determinant in float32`),x(this.id,r.noDataValue===void 0||Number.isInteger(r.noDataValue)&&r.noDataValue>=0&&r.noDataValue<=4294967295,`input.noDataValue must be an unsigned 32-bit integer`);for(let e of[...r.storage.kind===`buffer`?[r.storage.values]:[],r.validity,i.zoneIds,i.cellIds,i.zoneValidity,...Object.values(i.status),a.majority,a.minority,a.validity])e&&p(e,[`uint32`],this.id);for(let e of[i.fractions,a.coverageSums,a.classAreas,a.proportions,a.coveredArea,a.validArea,a.missingArea])p(e,[`float32`],this.id);r.storage.kind===`buffer`&&H(r.storage.values,d,this.id,`input values`),H(r.validity,d,this.id,`input.validity`),H(i.cellIds,i.zoneIds.length,this.id,`coverage.cellIds`),H(i.fractions,i.zoneIds.length,this.id,`coverage.fractions`),H(i.zoneValidity,s,this.id,`coverage.zoneValidity`);for(let[e,t]of Object.entries(i.status))t&&u(this.id,`coverage.status.${e}`,t,1);for(let e of[`coverageSums`,`classAreas`,`proportions`])H(a[e],s*o,this.id,`output.${e}`);for(let e of[`coveredArea`,`validArea`,`missingArea`,`majority`,`minority`,`validity`])H(a[e],s,this.id,`output.${e}`)}static getExecutionPlan(e,t){e=ze(e),V(e.id??`fractional-categorical-statistics`,e.cellSizeMode);let i=Y(e);if(!i.feasible)return i;let a=[...i.constraints];try{new n(e)}catch(e){return a.push(X(e instanceof Error?e.message:String(e),0,1,1,`output`,i.route)),{...i,feasible:!1,constraints:a}}for(let[n,r]of Be(e))a.push(X(`${n} storage binding count`,r,0,t.maxStorageBuffersPerShaderStage??8,`dispatch`,i.route));e.input.storage.kind===`texture`&&a.push(X(`input sampled texture binding count`,1,0,t.maxSampledTexturesPerShaderStage??16,`dispatch`,i.route));for(let[e,n,r]of[[`workgroup size X`,256,t.maxComputeWorkgroupSizeX??256],[`workgroup invocations`,256,t.maxComputeInvocationsPerWorkgroup??256],[`segment workgroup storage bytes`,1024,t.maxComputeWorkgroupStorageSize??16384]])a.push(X(e,n,0,r,`dispatch`,i.route));let o=[...L(e.input),...m(e.coverage),e.parameters,e.zoneDictionary,...m(e.output)].filter(e=>!!e).map(e=>[e.buffer.id,r(e).size,e.buffer.byteLength]);for(let[t,n]of Z(e,i.tupleTileSize))o.push([t,n,n]);for(let[e,n,r]of o)a.push(X(`${e} binding bytes`,n,0,t.maxStorageBufferBindingSize,`binding`,i.route)),a.push(X(`${e} buffer bytes`,Math.max(r,4),0,t.maxBufferSize,`binding`,i.route));return{...i,feasible:a.every(e=>e.satisfied),constraints:a}}getCommandNodes(e){let{id:i,props:a}=this,{grid:o,coverage:s,output:c,zoneCount:u,categoryCapacity:d}=a,p=a.input;ie(i,e,p,[]),l(e,i,[...L(p),...m(s),a.parameters,a.zoneDictionary,...m(c)],{"canonical band planes":a.grid.width*a.grid.height*4});for(let t of[...L(p),...m(s),a.parameters,a.zoneDictionary,...m(c)])t&&_(e.device,i,t.buffer.id,r(t).size,`split the raster or coverage into disjoint cores`,t.buffer.byteLength);for(let[t,n]of Z(a,this.tupleTileSize))_(e.device,i,t,n,`reduce zoneCount, categoryCapacity or tupleTileSize`);se(i,e,[...L(p),...m(s),a.parameters,a.zoneDictionary,...m(c)]);let h=n.getExecutionPlan(a,e.device.limits);for(let e of h.constraints)x(i,e.satisfied,`${e.quantity} received ${e.received}; maximum ${e.maximum}; reduce zoneCount, categoryCapacity or tupleTileSize`);let g=[],v;if(p.storage.kind===`texture`){let n={...p,storage:p.storage},r=t(e,`${i}-native-values`,`uint32`,o.width*o.height),a=t(e,`${i}-native-validity`,`uint32`,o.width*o.height);g.push(...f(e,()=>new re({id:`${i}-native`,input:n,output:r,outputValidity:a,applyCalibration:!1}).addToGraph(e))),v={...p,storage:{kind:`buffer`,values:r},validity:a}}else v={...p,storage:p.storage};let y=o.width*o.height,b=s.zoneIds.length,S=u*(d+1),C=a.parameters?`abs(georeference[georeferenceOffset + ${Ae}u])`:te(Math.abs(o.affine[0]*o.affine[4]-o.affine[1]*o.affine[3])),w=a.parameters?[{name:`georeference`,view:a.parameters,type:`f32`,access:`read`}]:[],T=a.cellSizeMode??`uniform`,E=T===`uniform`?void 0:ae(o,T,a.parameters?`georeference`:void 0),D=T===`uniform`?`fraction`:`fraction * getRowAreaScale(cell / ${o.width}u)`,O=t(e,`${i}-categories`,`uint32`,y),k=t(e,`${i}-keys`,`uint32`,this.tupleTileSize),A=t(e,`${i}-contributions`,`float32`,this.tupleTileSize),j=t(e,`${i}-failure`,`uint32`,3),P=t(e,`${i}-tile-sums`,`float32`,S),F=t(e,`${i}-sums`,`float32`,S),I=t(e,`${i}-summary`,`float32x4`,u),R=`GPURasterFractionalCategoricalStatistics`,z=[...g,N(e,{id:`${i}-clear-sums`,operation:R,view:F,type:`f32`,value:`0.0`,componentCount:S}),M(e,{id:`${i}-classify`,operation:R,invocationCount:y,bindings:[{name:`values`,view:v.storage.values,type:`u32`,access:`read`},...v.validity?[{name:`mask`,view:v.validity,type:`u32`,access:`read`}]:[],{name:`categories`,view:O,type:`u32`,access:`read_write`}],body:`let category = values[valuesOffset + index];
let missing = ${v.validity?`mask[maskOffset + index] == 0u`:`false`}${p.noDataValue===void 0?``:` || category == ${p.noDataValue}u`};
categories[categoriesOffset + index] = select(min(category, ${d+1}u), ${d}u, missing);
// Unmasked categoryCapacity is invalid, distinct from the missing bucket.
if (!missing && category >= ${d}u) { categories[categoriesOffset + index] = ${d+1}u; }`}),M(e,{id:`${i}-reset-status`,operation:R,invocationCount:1,bindings:[...T===`uniform`?[]:w,{name:`count`,view:s.status.count,type:`u32`,access:`read`},{name:`required`,view:s.status.requiredCount,type:`u32`,access:`read`},{name:`overflow`,view:s.status.overflow,type:`u32`,access:`read`},...s.status.candidateOverflow?[{name:`candidateOverflow`,view:s.status.candidateOverflow,type:`u32`,access:`read`}]:[],...s.status.complete?[{name:`complete`,view:s.status.complete,type:`u32`,access:`read`}]:[],{name:`failure`,view:j,type:`u32`,access:`read_write`}],body:`failure[failureOffset] = u32(!(${oe(o,T,a.parameters?`georeference`:void 0)}) || overflow[overflowOffset] != 0u ${s.status.candidateOverflow?`|| candidateOverflow[candidateOverflowOffset] != 0u`:``}${s.status.complete?` || complete[completeOffset] != 1u`:``} || count[countOffset] > ${b}u || required[requiredOffset] != count[countOffset]);
failure[failureOffset+1u]=0u;failure[failureOffset+2u]=min(count[countOffset],${b}u);`})],B=a.zoneDictionary?ke(e,{id:i,zoneDictionary:a.zoneDictionary,sourceZoneIds:c.sourceZoneIds,denseZoneRows:c.denseZoneRows,invalidCount:c.status.invalidCount,zoneIds:s.zoneIds,failure:j,tupleTileSize:this.tupleTileSize}):void 0;B&&z.push(...B.nodes);for(let t=0;t<Math.ceil(b/this.tupleTileSize);t++){let n=`${i}-tile-${t}`,r=t*this.tupleTileSize,a=Math.min(this.tupleTileSize,b-r),o=B?.getTile(n,a),c=e.createDataView(k.buffer,{format:`uint32`,length:a}),l=e.createDataView(A.buffer,{format:`float32`,length:a});z.push(...o?.nodes??[],N(e,{id:`${n}-clear-keys`,operation:R,view:k,type:`u32`,value:`${S}u`,componentCount:this.tupleTileSize}),N(e,{id:`${n}-clear-contributions`,operation:R,view:A,type:`f32`,value:`0.0`,componentCount:this.tupleTileSize}),ee(e,{id:`${n}-prepare-tuples`,operation:R,invocationCount:a,rowCount:`arrayLength(&keys)`,declarations:E,bindings:[...w,{name:`categories`,view:O,type:`u32`,access:`read`},{name:`zones`,view:o?.rows??s.zoneIds,type:`u32`,access:`read`},{name:`cells`,view:s.cellIds,type:`u32`,access:`read`},{name:`fractions`,view:s.fractions,type:`f32`,access:`read`},{name:`keys`,view:c,type:`u32`,access:`read_write`},{name:`contributions`,view:l,type:`f32`,access:`read_write`},{name:`failure`,view:j,type:`atomic<u32>`,access:`read_write`}],body:`keys[keysOffset + index] = ${S}u;
contributions[contributionsOffset + index] = 0.0;
let tuple=atomicLoad(&failure[failureOffset+1u])+index;
if (tuple >= atomicLoad(&failure[failureOffset+2u])) { return; }
let zone = zones[zonesOffset + ${o?`index`:`tuple`}];
let cell = cells[cellsOffset + tuple];
let fraction = fractions[fractionsOffset + tuple];
if (zone >= ${u}u || cell >= ${y}u || !(fraction >= 0.0 && fraction <= 1.0)) {
  atomicOr(&failure[failureOffset], 1u); return;
}
if (fraction == 0.0) { return; }
let category = categories[categoriesOffset + cell];
if (category > ${d}u) { atomicOr(&failure[failureOffset], 1u); return; }
keys[keysOffset + index] = zone * ${d+1}u + category;
contributions[contributionsOffset + index] = ${D};`}),...ne(e,{id:`${n}-group`,operation:R,segmentCount:S,segmentKeys:k,sumContributions:A,sums:P}),M(e,{id:`${n}-merge`,operation:R,invocationCount:S,bindings:[{name:`partialSums`,view:P,type:`f32`,access:`read`},{name:`sums`,view:F,type:`f32`,access:`read_write`}],body:`sums[sumsOffset+index]+=partialSums[partialSumsOffset+index];`}),M(e,{id:`${n}-advance`,operation:R,invocationCount:1,bindings:[{name:`state`,view:j,type:`u32`,access:`read_write`}],body:`state[stateOffset+1u]+=min(${this.tupleTileSize}u,0xffffffffu-state[stateOffset+1u]);`}))}return z.push(M(e,{id:`${i}-summarize`,operation:R,invocationCount:u,bindings:[{name:`sums`,view:F,type:`f32`,access:`read`},{name:`failure`,view:j,type:`u32`,access:`read`},{name:`zoneValidity`,view:s.zoneValidity,type:`u32`,access:`read`},{name:`summary`,view:I,type:`f32`,access:`read_write`},{name:`majority`,view:c.majority,type:`u32`,access:`read_write`},{name:`minority`,view:c.minority,type:`u32`,access:`read_write`},{name:`validity`,view:c.validity,type:`u32`,access:`read_write`},...w],body:`let base = sumsOffset + index * ${d+1}u;
var observed = 0.0;
var greatest = 0.0;
var least = 3.4028234663852886e38;
var majorityCategory = 0xffffffffu;
var minorityCategory = 0xffffffffu;
for (var category = 0u; category < ${d}u; category++) {
  let support = sums[base + category];
  observed += support;
  if (support > 0.0 && support >= greatest) { greatest = support; majorityCategory = category; }
  if (support > 0.0 && support < least) { least = support; minorityCategory = category; }
}
let missing = sums[base + ${d}u];
let coveredArea = (observed + missing) * ${C};
let finiteArea = coveredArea <= 3.4028234663852886e38;
let complete = failure[failureOffset] == 0u && zoneValidity[zoneValidityOffset + index] != 0u && finiteArea;
let valid = complete && observed > 0.0;
let invalid = bitcast<f32>(0x7fc00000u | (index & 0u));
summary[summaryOffset + index * 4u] = select(invalid, observed + missing, complete);
summary[summaryOffset + index * 4u + 1u] = select(invalid, observed, complete);
summary[summaryOffset + index * 4u + 2u] = select(invalid, missing, complete);
summary[summaryOffset + index * 4u + 3u] = f32(complete);
majority[majorityOffset + index] = select(0xffffffffu, majorityCategory, valid);
minority[minorityOffset + index] = select(0xffffffffu, minorityCategory, valid);
validity[validityOffset + index] = u32(valid);`}),M(e,{id:`${i}-publish-classes`,operation:R,invocationCount:u*d,bindings:[{name:`sums`,view:F,type:`f32`,access:`read`},{name:`summary`,view:I,type:`f32`,access:`read`},{name:`coverage`,view:c.coverageSums,type:`f32`,access:`read_write`},{name:`areas`,view:c.classAreas,type:`f32`,access:`read_write`},{name:`proportions`,view:c.proportions,type:`f32`,access:`read_write`},...w],body:`let zone = index / ${d}u;
let category = index % ${d}u;
let observed = summary[summaryOffset + zone * 4u + 1u];
let complete = summary[summaryOffset + zone * 4u + 3u] != 0.0;
let invalid = bitcast<f32>(0x7fc00000u | (index & 0u));
let support = sums[sumsOffset + zone * ${d+1}u + category];
coverage[coverageOffset + index] = select(invalid, support, complete);
areas[areasOffset + index] = select(invalid, support * ${C}, complete);
proportions[proportionsOffset + index] = select(invalid, support / select(1.0, observed, observed > 0.0), complete && observed > 0.0);`}),M(e,{id:`${i}-publish-areas`,operation:R,invocationCount:u,bindings:[{name:`summary`,view:I,type:`f32`,access:`read`},{name:`covered`,view:c.coveredArea,type:`f32`,access:`read_write`},{name:`observed`,view:c.validArea,type:`f32`,access:`read_write`},{name:`missing`,view:c.missingArea,type:`f32`,access:`read_write`},...w],body:`covered[coveredOffset + index] = summary[summaryOffset + index * 4u] * ${C};
observed[observedOffset + index] = summary[summaryOffset + index * 4u + 1u] * ${C};
missing[missingOffset + index] = summary[summaryOffset + index * 4u + 2u] * ${C};`})),z}};function Y(e){let t=e.id??`fractional-categorical-statistics`;x(t,e.mode===void 0||e.mode===`tiled`||e.mode===`exact`,`mode must be 'tiled' or 'exact'`),e.tupleTileSize!==void 0&&d(t,`tupleTileSize`,e.tupleTileSize,1,J);let n=e.mode??`tiled`,r=e.coverage.zoneIds.length,i=n===`exact`?r:e.tupleTileSize??Math.min(Fe,r),a=Math.ceil(r/Math.max(i,1)),o=e.zoneDictionary?3+a*4:0,s=Le+a*Ie+o,c=[X(`categoryCapacity`,e.categoryCapacity,1,je,`domain`,n),X(`zoneCount`,e.zoneCount,1,q,`domain`,n),X(`zoneCount times (categoryCapacity + 1)`,e.zoneCount*(e.categoryCapacity+1),1,n===`exact`?Pe:q,`domain`,n),X(`coverage.zoneIds length`,r,1,n===`exact`?Ne:Me,`domain`,n),X(`tupleTileSize`,i,1,J,`dispatch`,n),X(e.zoneDictionary?`command node count (11 + 260 * tiles)`:`command node count (8 + 256 * tiles)`,s,0,h,`dispatch`,n)];return n===`exact`&&e.tupleTileSize!==void 0&&c.push(X(`exact tupleTileSize must cover tuple capacity`,r,1,e.tupleTileSize,`dispatch`,n)),{route:n,tupleTileSize:i,tiles:a,estimatedCommandNodeCount:s,constraints:c,feasible:c.every(e=>e.satisfied),accuracyImplications:[`Exact planar coverage; changing sort tile size can change float32 sum rounding.`]}}function X(e,t,n,r,i,a){return{name:e,kind:i===`binding`?`allocation`:`hard-limit`,quantity:e,unit:i===`binding`?`bytes`:e.startsWith(`command`)?`commands`:`elements`,appliesWhen:`mode is ${a}`,minimum:n,maximum:r,scope:i,alternative:a===`exact`?`use tiled mode for larger logical capacities`:`reduce the workload or split disjoint cores`,accuracyImplications:`Sort tile changes may change float32 reduction rounding.`,planner:{package:`@luma-contributors/analysis/raster-analysis`,exportName:`GPURasterFractionalCategoricalStatistics`},source:`modules/analysis/src/raster-analysis/gpu-raster-fractional-categorical-statistics.ts`,satisfied:Number.isSafeInteger(t)&&t>=n&&t<=r,received:t}}function Z(e,t){let n=e.zoneCount*(e.categoryCapacity+1);return[[`canonical band planes`,e.grid.width*e.grid.height*4],[`categories`,e.grid.width*e.grid.height*4],[`sort tiles`,(t<=256?2**Math.ceil(Math.log2(t)):t)*4],[`segment offsets`,(n+1)*4],[`group sums`,n*4],[`zone summary`,e.zoneCount*16],...e.zoneDictionary?[[`zone search rows`,t*4],[`zone search queries`,t*4],[`zone search segment`,16]]:[]]}function ze(e){let t=a(e,[`id`,`grid`,`input`,`zoneCount`,`zoneDictionary`,`categoryCapacity`,`tupleTileSize`,`mode`,`coverage`,`parameters`,`cellSizeMode`,`output`]),n=a(t.coverage,[`zoneIds`,`cellIds`,`fractions`,`zoneValidity`,`status`]),r=a(t.output,[`coverageSums`,`classAreas`,`proportions`,`coveredArea`,`validArea`,`missingArea`,`majority`,`minority`,`validity`,`sourceZoneIds`,`denseZoneRows`,`status`]);return{...t,grid:z(t.grid),input:F(t.input),coverage:{...n,status:a(n.status,[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`complete`])},output:r.status?Object.freeze({...r,status:o(t.id??`fractional-categorical-statistics`,r.status,[`invalidCount`])}):r}}function Be(e){let t=+!!e.parameters;return[[`classify`,2+Number(!!e.input.validity||e.input.storage.kind===`texture`)],[`reset-status`,4+Number(!!e.coverage.status.candidateOverflow)+Number(!!e.coverage.status.complete)+((e.cellSizeMode??`uniform`)===`uniform`?0:t)],[`prepare-tuples`,7+t],[`summarize`,7+t],[`publish-classes`,5+t],[`publish-areas`,4+t],...e.zoneDictionary?[[`dictionary-validate`,2],[`dictionary-publish`,6],[`zone-search-segment`,4],[`zone-search`,5],[`dictionary-map`,6]]:[]]}var Q=4,Ve=[[.3,.6,1],[.3,.78,.7],[1,.75,.3],[1,.35,.3]],$=[.03,.09,.3,.3],He=de({parameters:fe,rebuildOn:[`gridWidth`],caption:`Gridded poverty classes and Chicago tracts in; class shares and majority per tract out.`,createInputs:({random:e,world:t})=>he(e,t),build(e,t,n){let{features:r}=t,i=ye(e,t,n.gridWidth),a=ge(t,i.columns,i.rows),o=e.allocate(`categories`,`uint32`,i.cellCount),s=r.featureCount,c={coverageSums:e.allocate(`coverage-sums`,`float32`,s*Q),classAreas:e.allocate(`class-areas`,`float32`,s*Q),proportions:e.allocate(`proportions`,`float32`,s*Q),coveredArea:e.allocate(`covered-area`,`float32`,s),validArea:e.allocate(`valid-area`,`float32`,s),missingArea:e.allocate(`missing-area`,`float32`,s),majority:e.allocate(`majority`,`uint32`,s),minority:e.allocate(`minority`,`uint32`,s),validity:e.allocate(`validity`,`uint32`,s)};return e.graph.add(new Re({grid:i.grid,input:ue(o.view,i.grid,{id:`categories`}),zoneCount:s,categoryCapacity:Q,coverage:i.output,output:Object.fromEntries(Object.entries(c).map(([e,t])=>[e,t.view]))})),{outputs:{categories:o,majority:c.majority,proportions:c.proportions,shares:e.allocate(`shares`,`float32`,Q),legend:e.upload(`legend`,`float32x2`,Float32Array.from({length:8},(e,n)=>n%2==0?t.world.width*($[0]+((n>>1)+.5)/Q*($[2]-$[0])):t.world.height*($[1]-.035))),legendClasses:e.upload(`legend-classes`,`uint32`,Uint32Array.from([0,1,2,3])),columns:i.columns,rows:i.rows,mesh:be(e,r)},update:e=>{o.write(Uint32Array.from(a,t=>t<e.threshold/2?0:t<e.threshold?1:t<(1+e.threshold)/2?2:3))}}},async afterRun({inputs:e,outputs:t}){if(e.focus.tract<0)return;let n=await xe(t.proportions),r=e.focus.tract;t.shares.write(n.slice(r*Q,(r+1)*Q))},interaction:{kind:`probe`,hint:`probe a tract`,rest:[.5,.5],resolve:(e,{inputs:t,outputs:n,peek:r})=>{let i=_e(t.features,e.x,e.y);t.focus.tract=i;let a=r(n.proportions);if(i<0||!a)return{readout:`outside the tracts`};let o=a.slice(i*Q,(i+1)*Q);n.shares.write(Float32Array.from(o));let s=0;for(let e=1;e<Q;e++)o[e]>o[s]&&(s=e);return{glyphs:[{shape:`polyline`,closed:!0,points:ve(t.features,i)}],readout:`tract ${t.features.geoids[i].slice(-6)} | ${Math.round(100*o[s])}% class ${s+1} | ${[...o].map(e=>Math.round(100*e)).join(`/`)}`}}},draw:({inputs:e,outputs:t,theme:n})=>[pe(t,t.categories,{context:!0}),me(e.features,t.mesh,t.majority,{ramp:`categorical`,categories:Ve,alpha:.9}),{layer:`lines`,context:!0,segments:t.mesh.outline,color:[...n.ink,.8]},{layer:`chart`,kind:`bars`,values:t.shares,range:[0,1],color:[1,1,1,.9],rectangle:$},{layer:`dots`,positions:t.legend,values:t.legendClasses,ramp:`categorical`,categories:Ve,radius:5}]});export{He as default};