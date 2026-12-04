import{t as e}from"./spatial-statistics-counts-wgsl-Dz-SZIk5.js";import{t}from"./spatial-statistics-collective-node-CzcacNSu.js";import{i as n}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as r}from"./spatial-statistics-bindings-Du05cp3H.js";import{c as i,d as a,g as o,n as s,v as c,y as l}from"./construction-snapshot-DoJVhTks.js";import{t as u}from"./gpu-histogram-DnBGJTMB.js";import{n as d,t as f}from"./graph-vector-view-utils-yrbf6rx_.js";import{n as p,t as m}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{n as h,t as g}from"./gpu-spatial-utils-WZt3BwXw.js";import{t as _}from"./gpu-reduction-3lRYdrui.js";import{t as v}from"./gpu-visibility-workflow-5ECo4x4A.js";import{f as y}from"./analysis-validation-error-CvcPbFHS.js";import{r as b,s as x,t as S,u as C}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as w,T,_ as E,g as D,j as O,u as k,w as A,y as j}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as M,t as N}from"./gpu-pick-region-mask-DTNRmU8n.js";import{a as P,c as F,i as I,l as L,n as R,o as z,r as ee,s as B,t as V,u as H}from"./gpu-region-mask-uXGnfaG8.js";import{t as U}from"./gpu-grid-coordinate-DwQPYH7E.js";import{t as W}from"./gpu-scan-DYqXBYCv.js";import{t as te}from"./bounds-reduction-Clyie4Wg.js";import{p as G}from"./wgsl-common-BKrfDSni.js";import{n as K}from"./status-MPS6789t.js";var q=256,J=class{id;positions;kind;query;outputMask;overflow;candidates;dimension;constructor(e){this.id=e.id??`gpu-point-spatial-filter`,this.positions=e.positions,this.kind=e.kind,this.query=e.query,this.outputMask=e.outputMask,this.overflow=e.overflow,this.candidates=e.candidates,this.dimension=this.positions.format===`float32x2`?2:3;for(let e of d(this.positions))l(e,[`float32x2`,`float32x3`],`${this.id} positions`);l(this.query,[`float32`],`${this.id} query`);for(let e of d(this.outputMask))c(e,`${this.id} outputMask`);if(c(this.overflow,`${this.id} overflow`),this.outputMask.length!==this.positions.length)throw Error(`${this.id} outputMask.length must equal positions.length`);if(this.overflow.length<1)throw Error(`${this.id} overflow must contain one uint32 row`);let t=this.kind===`bounds`?this.dimension*2:this.dimension+1;if(this.query.length!==t)throw Error(`${this.id} ${this.kind} query must contain ${t} floats`);if(this.candidates){for(let e of d(this.candidates.ids))c(e,`${this.id} candidate IDs`);if(c(this.candidates.count,`${this.id} candidate count`),this.candidates.count.length<1)throw Error(`${this.id} candidate count must contain one uint32 row`);if(this.candidates.overflow&&(c(this.candidates.overflow,`${this.id} candidate overflow`),this.candidates.overflow.length<1))throw Error(`${this.id} candidate overflow must contain one uint32 row`)}if(this.positions.length>4294967295||(this.candidates?.ids.length??0)>4294967295)throw Error(`${this.id} logical row counts must fit in uint32`);h(this.id,[...d(this.positions),this.query,...this.candidates?[...d(this.candidates.ids),this.candidates.count,...this.candidates.overflow?[this.candidates.overflow]:[]]:[]],[...d(this.outputMask),this.overflow])}getCommandNodes(e){let t=[];if([this.positions,this.query,this.outputMask,this.overflow,...this.candidates?[this.candidates.ids,this.candidates.count,...this.candidates.overflow?[this.candidates.overflow]:[]]:[]].flatMap(e=>d(e)).some(t=>t.buffer.graph!==e))throw Error(`${this.id} views must belong to the target graph`);t.push(...ne(e,this));let n=0;for(let[r,[i,a]]of f(e,[this.positions,this.outputMask]).entries()){if(this.candidates){let o=0;for(let[s,c]of d(this.candidates.ids).entries())c.length&&t.push(...Y(e,{...this,id:`${this.id}-positions-${r}-candidates-${s}`,positions:i,outputMask:a,positionStart:n,candidateStart:o,candidateCapacity:this.candidates.ids.length,candidates:{...this.candidates,ids:c}})),o+=c.length}else t.push(...Y(e,{...this,id:`${this.id}-positions-${r}`,positions:i,outputMask:a,positionStart:n,candidateStart:0,candidateCapacity:0,candidates:void 0}));n+=i.length}return t}};function ne(e,t){let n=[];for(let[r,i]of d(t.outputMask).entries()){if(!i.length)continue;let a=m(t.id,i.length,q,e.device.limits.maxComputeWorkgroupsPerDimension);n.push(...g(e,{id:`${t.id}-clear-mask-${r}`,source:`
@group(0) @binding(0) var<storage, read_write> outputMask: array<u32>;
@compute @workgroup_size(${q}) fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${p(a,q)}
  if (index < ${i.length}u) {
    outputMask[${o(i)}u + index] = 0u;
  }
}`,resources:[{buffer:i,usage:`storage-write`}],bindings:{outputMask:i},dispatch:a}))}let r=t.candidates,i=`
@group(0) @binding(0) var<storage, read_write> outputOverflow: array<u32>;
${r?`@group(0) @binding(1) var<storage, read> candidateCount: array<u32>;`:``}
${r?.overflow?`@group(0) @binding(2) var<storage, read> sourceOverflow: array<u32>;`:``}
@compute @workgroup_size(1) fn main() {
  outputOverflow[${o(t.overflow)}u] = ${r?`select(0u, 1u, candidateCount[${o(r.count)}u] > ${r.ids.length}u${r.overflow?` || sourceOverflow[${o(r.overflow)}u] != 0u`:``})`:`0u`};
}`;return n.push(...g(e,{id:`${t.id}-initialize-overflow`,source:i,resources:[{buffer:t.overflow,usage:`storage-write`},...r?[{buffer:r.count,usage:`storage-read`}]:[],...r?.overflow?[{buffer:r.overflow,usage:`storage-read`}]:[]],bindings:{outputOverflow:t.overflow,...r?{candidateCount:r.count}:{},...r?.overflow?{sourceOverflow:r.overflow}:{}},dispatch:{x:1,y:1,z:1}})),n}function Y(e,t){let n=[],r=t.candidates?.ids.length??t.positions.length,i=m(t.id,r,q,e.device.limits.maxComputeWorkgroupsPerDimension),a=t.candidates?`@group(0) @binding(3) var<storage, read> candidateIds: array<u32>;
@group(0) @binding(4) var<storage, read> candidateCount: array<u32>;`:``,s=t.candidates?`const CANDIDATE_IDS_OFFSET: u32 = ${o(t.candidates.ids)}u;
const CANDIDATE_COUNT_OFFSET: u32 = ${o(t.candidates.count)}u;
const CANDIDATE_CAPACITY: u32 = ${t.candidateCapacity}u;
const CANDIDATE_START: u32 = ${t.candidateStart}u;
const CANDIDATE_CHUNK_LENGTH: u32 = ${t.candidates.ids.length}u;`:``,c=t.candidates?`let storedCandidateCount = min(candidateCount[CANDIDATE_COUNT_OFFSET], CANDIDATE_CAPACITY);
  if (index >= CANDIDATE_CHUNK_LENGTH || CANDIDATE_START + index >= storedCandidateCount) { return; }
  let globalRow = candidateIds[CANDIDATE_IDS_OFFSET + index];
  if (globalRow < ${t.positionStart}u || globalRow - ${t.positionStart}u >= POSITION_COUNT) { return; }
  let sourceRow = globalRow - ${t.positionStart}u;`:`if (index >= POSITION_COUNT) { return; }
  let sourceRow = index;`,l=re(t),u=`
const POSITION_COUNT: u32 = ${t.positions.length}u;
const POSITIONS_OFFSET: u32 = ${o(t.positions)}u;
const QUERY_OFFSET: u32 = ${o(t.query)}u;
const MASK_OFFSET: u32 = ${o(t.outputMask)}u;
${s}
@group(0) @binding(0) var<storage, read> positions: array<f32>;
@group(0) @binding(1) var<storage, read> queryValues: array<f32>;
@group(0) @binding(2) var<storage, read_write> outputMask: array<atomic<u32>>;
${a}

fn finite(value: f32) -> bool {
  return value == value && abs(value) <= 3.402823466e+38;
}

@compute @workgroup_size(${q}) fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${p(i,q)}
  ${c}
  if (sourceRow >= POSITION_COUNT) { return; }
  ${l}
  if (selected) { atomicStore(&outputMask[MASK_OFFSET + sourceRow], 1u); }
}`,d=[{buffer:t.positions,usage:`storage-read`},{buffer:t.query,usage:`storage-read`},{buffer:t.outputMask,usage:`storage-read-write`},...t.candidates?[{buffer:t.candidates.ids,usage:`storage-read`},{buffer:t.candidates.count,usage:`storage-read`}]:[]];return n.push(...g(e,{id:t.id,source:u,resources:d,bindings:{positions:t.positions,queryValues:t.query,outputMask:t.outputMask,...t.candidates?{candidateIds:t.candidates.ids,candidateCount:t.candidates.count}:{}},dispatch:i})),n}function re(e){let t=[`X`,`Y`,...e.dimension===3?[`Z`]:[]],n=t.map((t,n)=>`let position${t} = positions[POSITIONS_OFFSET + sourceRow * ${e.dimension}u + ${n}u];`).join(`
  `),r=t.map(e=>`finite(position${e})`).join(` && `);if(e.kind===`bounds`)return`${n}
  ${t.map((t,n)=>`let queryMin${t} = queryValues[QUERY_OFFSET + ${n}u];
  let queryMax${t} = queryValues[QUERY_OFFSET + ${n+e.dimension}u];`).join(`
  `)}
  let selected = ${r} && ${t.map(e=>`finite(queryMin${e}) && finite(queryMax${e}) && queryMin${e} <= queryMax${e}`).join(` && `)} && ${t.map(e=>`position${e} >= queryMin${e} && position${e} <= queryMax${e}`).join(` && `)};`;let i=t.map((e,t)=>`let query${e} = queryValues[QUERY_OFFSET + ${t}u];`).join(`
  `),a=t.map(e=>`finite(query${e})`).join(` && `),o=ie([`radius`,...t.flatMap(e=>[`abs(position${e})`,`abs(query${e})`])]),s=t.map(e=>`(position${e} / scale - query${e} / scale) * (position${e} / scale - query${e} / scale)`).join(` + `);return`${n}
  ${i}
  let radius = queryValues[QUERY_OFFSET + ${e.dimension}u];
  let scale = ${o};
  let selected = ${r} && ${a} && finite(radius) && radius >= 0.0 && (scale == 0.0 || ${s} <= (radius / scale) * (radius / scale));`}function ie(e){return e.slice(1).reduce((e,t)=>`max(${e}, ${t})`,e[0])}var X=`GPURegionStatistics`;function ae(e,t){let{id:n,region:r,spatialIndex:i,rowCount:o,regionOverflow:s}=t,c=t.positions,l=Math.min(i.candidateCapacity,o),u=[],d,f;if(r.kind===`rectangle`)d=r.bounds,f=`bounds`;else if(r.kind===`radius`)d=r.circle,f=`radius`;else{d=a(e,`${n}-polygon-bounds`,`float32`,4),f=`bounds`;let t=r.vertices.length,i=a(e,`${n}-reduced-bounds`,`float32`,4);u.push(...te(e,{id:`${n}-polygon-vertex`,operation:X,variant:`polygon-vertex-bounds`,bindings:[{name:`vertices`,view:r.vertices,type:`f32`,access:`read`},{name:`vertexCount`,view:r.vertexCount,type:`u32`,access:`read`}],itemCount:t*2,output:i,declarations:`${G}
fn readItem(item: u32) -> vec4f {
  let activeCount = min(vertexCount[vertexCountOffset], ${t}u);
  let vertexIndex = item / 2u;
  if (vertexIndex >= activeCount) { return vec4f(0.0); }
  let vertex = vec2f(vertices[verticesOffset + vertexIndex * 2u], vertices[verticesOffset + vertexIndex * 2u + 1u]);
  if (isFiniteValue(vertex.x) && isFiniteValue(vertex.y)) { return vec4f(vertex, 1.0, 0.0); }
  let extreme = select(-FLOAT32_MAXIMUM, FLOAT32_MAXIMUM, (item & 1u) != 0u);
  return vec4f(extreme, extreme, 1.0, 0.0);
}`}),x(e,{id:`${n}-polygon-bounds-kernel`,operation:X,variant:`polygon-bounds`,bindings:[{name:`reducedBounds`,view:i,type:`f32`,access:`read`},{name:`vertexCount`,view:r.vertexCount,type:`u32`,access:`read`},{name:`bounds`,view:d,type:`f32`,access:`read_write`}],invocationCount:4,body:`let activeCount = min(vertexCount[vertexCountOffset], ${t}u);
  let quietNaN = bitcast<f32>(0x7fc00000u | (index & 0u));
  bounds[boundsOffset + index] = select(quietNaN, reducedBounds[reducedBoundsOffset + index], activeCount >= 3u);`}))}let{index:p}=i,[m,h]=p.gridSize,[g,_,v,y]=p.bounds,b=a(e,`${n}-candidate-rows`,`uint32`,l),S=a(e,`${n}-candidate-count`,`uint32`,1),w=a(e,`${n}-internal-candidate-overflow`,`uint32`,1),T=a(e,`${n}-range-start`,`uint32`,h),E=a(e,`${n}-range-length`,`uint32`,h+1),D=a(e,`${n}-range-prefix`,`uint32`,h+1),O=f===`radius`;u.push(x(e,{id:`${n}-cell-ranges`,operation:X,variant:`grid-cell-ranges`,bindings:[{name:`cellOffsets`,view:p.cellOffsets,type:`u32`,access:`read`},{name:`query`,view:d,type:`f32`,access:`read`},{name:`rangeStart`,view:T,type:`u32`,access:`read_write`},{name:`rangeLength`,view:E,type:`u32`,access:`read_write`}],invocationCount:h+1,declarations:`const WIDTH: u32 = ${m}u;
const HEIGHT: u32 = ${h}u;
const DOMAIN_MIN: vec2f = vec2f(${C(g)}, ${C(_)});
const DOMAIN_MAX: vec2f = vec2f(${C(v)}, ${C(y)});
${G}
// Same cell mapping as GPUGridIndex.
${U}`,body:`${O?`let center = vec2f(query[queryOffset], query[queryOffset + 1u]);
  let radius = query[queryOffset + 2u];
  let valid = isFiniteValue(center.x) && isFiniteValue(center.y) && isFiniteValue(radius) && radius >= 0.0;
  let queryMin = center - vec2f(radius);
  let queryMax = center + vec2f(radius);`:`let queryMin = vec2f(query[queryOffset], query[queryOffset + 1u]);
  let queryMax = vec2f(query[queryOffset + 2u], query[queryOffset + 3u]);
  let valid = isFiniteValue(queryMin.x) && isFiniteValue(queryMin.y) &&
    isFiniteValue(queryMax.x) && isFiniteValue(queryMax.y) && all(queryMin <= queryMax);`}
  let overlaps = valid && all(queryMax >= DOMAIN_MIN) && all(queryMin <= DOMAIN_MAX);
  let clampedMin = max(queryMin, DOMAIN_MIN);
  let clampedMax = min(queryMax, DOMAIN_MAX);
  var columnLow = 0u;
  var columnHigh = 0u;
  var rowLow = 0u;
  var rowHigh = 0u;
  if (overlaps) {
    columnLow = getCoordinate(clampedMin.x, DOMAIN_MIN.x, DOMAIN_MAX.x, WIDTH);
    columnHigh = getCoordinate(clampedMax.x, DOMAIN_MIN.x, DOMAIN_MAX.x, WIDTH);
    rowLow = getCoordinate(clampedMin.y, DOMAIN_MIN.y, DOMAIN_MAX.y, HEIGHT);
    rowHigh = getCoordinate(clampedMax.y, DOMAIN_MIN.y, DOMAIN_MAX.y, HEIGHT);
    columnLow = columnLow - min(columnLow, 1u);
    rowLow = rowLow - min(rowLow, 1u);
    columnHigh = min(columnHigh + 1u, WIDTH - 1u);
    rowHigh = min(rowHigh + 1u, HEIGHT - 1u);
  }
  var start = 0u;
  var length = 0u;
  if (index < HEIGHT && overlaps && index >= rowLow && index <= rowHigh) {
    start = cellOffsets[cellOffsetsOffset + index * WIDTH + columnLow];
    let end = cellOffsets[cellOffsetsOffset + index * WIDTH + columnHigh + 1u];
    length = select(0u, end - start, end > start);
  }
  if (index < HEIGHT) { rangeStart[rangeStartOffset + index] = start; }
  rangeLength[rangeLengthOffset + index] = length;`}),...new W({id:`${n}-range-scan`,input:E,output:D,mode:`exclusive`}).getCommandNodes(e),x(e,{id:`${n}-candidate-total`,operation:X,variant:`grid-candidate-total`,invocationCount:1,bindings:[{name:`rangePrefix`,view:D,type:`u32`,access:`read`},{name:`indexOverflow`,view:p.overflow,type:`u32`,access:`read`},{name:`candidateCount`,view:S,type:`u32`,access:`read_write`},{name:`candidateOverflow`,view:w,type:`u32`,access:`read_write`}],body:`let total = rangePrefix[rangePrefixOffset + ${h}u];
  candidateCount[candidateCountOffset] = total;
  candidateOverflow[candidateOverflowOffset] = select(0u, 1u, total > ${l}u || indexOverflow[indexOverflowOffset] != 0u);`})),u.push(x(e,{id:`${n}-cell-gather`,operation:X,variant:`grid-cell-gather`,bindings:[{name:`objectIds`,view:p.objectIds,type:`u32`,access:`read`},{name:`rangeStart`,view:T,type:`u32`,access:`read`},{name:`rangePrefix`,view:D,type:`u32`,access:`read`},{name:`candidateCount`,view:S,type:`u32`,access:`read`},{name:`candidateRows`,view:b,type:`u32`,access:`read_write`}],invocationCount:l,declarations:`const HEIGHT: u32 = ${h}u;
const CAPACITY: u32 = ${l}u;
const OBJECT_COUNT: u32 = ${p.objectIds.length}u;`,body:`let storedCount = min(candidateCount[candidateCountOffset], CAPACITY);
  var row = 0xffffffffu;
  if (index < storedCount) {
    var low = 0u;
    var high = HEIGHT + 1u;
    loop {
      if (low >= high) { break; }
      let middle = low + (high - low) / 2u;
      if (rangePrefix[rangePrefixOffset + middle] <= index) { low = middle + 1u; } else { high = middle; }
    }
    let gridRow = low - 1u;
    let objectIndex = rangeStart[rangeStartOffset + gridRow] + index - rangePrefix[rangePrefixOffset + gridRow];
    if (objectIndex < OBJECT_COUNT) { row = objectIds[objectIdsOffset + objectIndex]; }
  }
  candidateRows[candidateRowsOffset + index] = row;`}));let k=a(e,`${n}-candidate-positions`,`float32x2`,l),A=t.values?a(e,`${n}-candidate-values`,`float32`,l):void 0,j=[{name:`positions`,view:c,type:`f32`,access:`read`},...t.values?[{name:`values`,view:t.values,type:`f32`,access:`read`}]:[],{name:`candidateRows`,view:b,type:`u32`,access:`read`},{name:`candidateCount`,view:S,type:`u32`,access:`read`},{name:`candidatePositions`,view:k,type:`f32`,access:`read_write`},...A?[{name:`candidateValues`,view:A,type:`f32`,access:`read_write`}]:[]];u.push(x(e,{id:`${n}-gather`,operation:X,variant:`grid-gather`,bindings:j,invocationCount:l,declarations:`const ROW_COUNT: u32 = ${o}u;
const CAPACITY: u32 = ${l}u;`,body:`let storedCount = min(candidateCount[candidateCountOffset], CAPACITY);
  // A runtime expression keeps the quiet-NaN bit pattern out of const evaluation.
  let quietNaN = bitcast<f32>(0x7fc00000u | (index & 0u));
  var position = vec2f(quietNaN);
  var value = quietNaN;
  if (index < storedCount) {
    let row = candidateRows[candidateRowsOffset + index];
    if (row < ROW_COUNT) {
      position = vec2f(positions[positionsOffset + row * 2u], positions[positionsOffset + row * 2u + 1u]);
      ${t.values?`value = values[valuesOffset + row];`:``}
    }
  }
  candidatePositions[candidatePositionsOffset + index * 2u] = position.x;
  candidatePositions[candidatePositionsOffset + index * 2u + 1u] = position.y;
  ${A?`candidateValues[candidateValuesOffset + index] = value;`:``}`}));let M=a(e,`${n}-candidate-mask`,`uint32`,l);r.kind===`polygon`?u.push(...new V({id:`${n}-region`,positions:k,region:r,output:{mask:M,status:{overflow:s}}}).getCommandNodes(e)):u.push(...new J({id:`${n}-filter`,positions:k,kind:f,query:d,outputMask:M,overflow:s}).getCommandNodes(e));let N=a(e,`${n}-candidate-flag`,`uint32`,1);return{nodes:u,capacity:l,rows:b,count:S,positions:k,values:A,mask:M,candidateFlag:N,getStatusNode:t=>x(e,{id:`${n}-candidate-status`,operation:X,variant:`grid-status`,bindings:[{name:`candidateCount`,view:S,type:`u32`,access:`read`},{name:`candidateOverflow`,view:w,type:`u32`,access:`read`},{name:`indexCount`,view:i.index.count,type:`u32`,access:`read`},{name:`counts`,view:t,type:`u32`,access:`read_write`},{name:`candidateFlag`,view:N,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`const ROW_COUNT: u32 = ${o}u;
const CAPACITY: u32 = ${l}u;`,body:`let truncated = candidateOverflow[candidateOverflowOffset] != 0u ||
    candidateCount[candidateCountOffset] > CAPACITY ||
    indexCount[indexCountOffset] < ROW_COUNT;
  counts[countsOffset + 2u] = select(0u, 1u, truncated);
  candidateFlag[candidateFlagOffset] = select(0u, 1u, truncated);`})}}function oe(e,t){let{candidates:n}=t;return x(e,{id:t.id,operation:X,variant:`grid-scatter`,bindings:[{name:`candidateRows`,view:n.rows,type:`u32`,access:`read`},{name:`candidateCount`,view:n.count,type:`u32`,access:`read`},{name:`candidateMask`,view:n.mask,type:`u32`,access:`read`},{name:`mask`,view:t.mask,type:`u32`,access:`read_write`}],invocationCount:n.capacity,declarations:`const ROW_COUNT: u32 = ${t.rowCount}u;
const CAPACITY: u32 = ${n.capacity}u;`,body:`let storedCount = min(candidateCount[candidateCountOffset], CAPACITY);
  if (index < storedCount && candidateMask[candidateMaskOffset + index] != 0u) {
    let row = candidateRows[candidateRowsOffset + index];
    if (row < ROW_COUNT) { mask[maskOffset + row] = 1u; }
  }`})}function se(e,t){let{region:n,spatialIndex:r}=t;if(n.kind!==`rectangle`&&n.kind!==`radius`&&n.kind!==`polygon`)throw Error(`${e} spatialIndex supports rectangle, radius and polygon regions`);if(n.screenTransform)throw Error(`${e} spatialIndex rejects screenTransform`);for(let[n,r]of[[`positions`,t.positions],[`values`,t.values],[`sourceIds`,t.sourceIds]])if(D(r))throw Error(`${e} spatialIndex requires packed (non-vector) ${n}`);if(r.kind!==`grid`)throw Error(`${e} spatialIndex.kind must be 'grid'`);let{index:i,candidateCapacity:a}=r;if(D(i.cellOffsets)||D(i.objectIds))throw Error(`${e} spatialIndex.index requires packed storage`);if(i.gridSize.length!==2||i.bounds.length!==4)throw Error(`${e} spatialIndex.index must be two-dimensional`);E(e,`spatialIndex.candidateCapacity`,a)}var ce=256,Z=`GPURegionStatistics`,le=65536,ue=[`id`,`spatialContext`,`regionSpatialContext`,`region`,`positions`,`values`,`sourceIds`,`histogram`,`output`,`spatialIndex`],de=class{id;props;rowCount;spatialContext;constructor(e){let t=s(e,ue);T(t.id??`region-statistics`,t,{positions:{required:!1,viewType:`either`,formats:[`float32x2`]},values:{required:!1,viewType:`either`,formats:[`float32`]},sourceIds:{required:!1,viewType:`either`,formats:[`uint32`]}});let r={...t,positions:D(t.positions)?new y({...t.positions}):t.positions,values:D(t.values)?new y({...t.values}):t.values,sourceIds:D(t.sourceIds)?new y({...t.sourceIds}):t.sourceIds},a=r.histogram&&s(r.histogram,[`binCount`,`domain`]),o=r.spatialIndex&&s(r.spatialIndex,[`kind`,`index`,`candidateCapacity`]),l=o&&s(o.index,[`cellOffsets`,`objectIds`,`count`,`overflow`,`gridSize`,`bounds`]),u=Object.freeze({...r,...r.spatialContext?{spatialContext:i(r.spatialContext)}:{},...r.regionSpatialContext?{regionSpatialContext:i(r.regionSpatialContext)}:{},region:P(r.region),output:z(r.output),...a?{histogram:Object.freeze({...a,...Array.isArray(a.domain)?{domain:Object.freeze([...a.domain])}:{}})}:{},...o&&l?{spatialIndex:Object.freeze({...o,index:Object.freeze({...l,gridSize:Object.freeze([...l.gridSize]),bounds:Object.freeze([...l.bounds])})})}:{}});this.id=u.id??`region-statistics`,this.props=u;let{id:d}=this;this.spatialContext=L(d,u.spatialContext,u.region.kind),H(this.id,u.regionSpatialContext,this.spatialContext,u.region);let{region:f,positions:p,values:m,sourceIds:h,histogram:g}=u,{mask:_,selectedRows:v,summary:b,drawInstanceCount:x}=u.output,S=f.kind===`mask`?f.mask.length:p?.length??m?.length??h?.length??_?.length;if(S===void 0)throw Error(`${d} cannot infer the source row count`);if(S===0)throw Error(`${d} requires at least one source row`);if(this.rowCount=S,(f.kind===`rectangle`||f.kind===`polygon`||f.kind===`radius`)&&!p)throw Error(`${d} positions are required for ${f.kind} regions`);for(let[e,t]of[[`positions`,p],[`values`,m],[`sourceIds`,h],[`output.mask`,_],[`region.mask`,f.kind===`mask`?f.mask:void 0]])if(t&&t.length!==S)throw Error(`${d} ${e} length must equal the source row count`);if(p&&(f.kind===`rectangle`||f.kind===`polygon`||f.kind===`radius`))for(let e of k(p))O(e,[`float32x2`],`${d} positions`);for(let e of m?k(m):[])O(e,[`float32`],`${d} values`);if(g){if(!m)throw Error(`${d} histogram requires values`);E(d,`histogram.binCount`,g.binCount,1,le);let{domain:e}=g;if(Array.isArray(e)){let[t,n]=e;if(!Number.isFinite(Math.fround(t))||!Number.isFinite(Math.fround(n))||t>n)throw Error(`${d} histogram.domain must have finite float32 endpoints with min <= max`)}else if(e&&e!==`selection`&&(O(e,[`float32`],`${d} histogram.domain`),e.length!==2))throw Error(`${d} histogram.domain view must hold two float32 values`)}if((f.kind===`rectangle`||f.kind===`polygon`)&&I(d,f),f.kind===`pick-region`&&M(d,f.picks,f.batchIndex),f.kind===`radius`&&(O(f.circle,[`float32`],`${d} region.circle`),f.circle.length!==3))throw Error(`${d} region.circle must contain three float32 values`);if(f.kind===`mask`&&(c(f.mask,`${d} region.mask`),f.summary&&(c(f.summary,`${d} region.summary`),E(d,`region.summary.length`,f.summary.length,8,2**53-1))),f.kind===`mask`&&_)throw Error(`${d} output.mask cannot be combined with a mask region`);f.kind===`mask`&&f.status&&K(`${d} region.status`,f.status),_&&c(_,`${d} output.mask`),c(b,`${d} output.summary`);let C=g?.binCount??0;if(b.length!==8+C)throw Error(`${d} output.summary must hold 8 + binCount uint32 words`);if(v&&(j(d,v),v.ids.length<1))throw Error(`${d} output.selectedRows.ids must hold at least one row`);if(x){if(c(x,`${d} output.drawInstanceCount`),x.length<1)throw Error(`${d} output.drawInstanceCount must contain one uint32 row`);if(!v)throw Error(`${d} output.drawInstanceCount requires output.selectedRows`)}u.output.status&&K(`${d} output.status`,u.output.status),u.spatialIndex&&se(d,{...u,spatialIndex:u.spatialIndex}),n(d,{summary:b,mask:_,ids:v?.ids,selectedCount:v?.status.count,selectedOverflow:v?.status.overflow,selectedCandidateOverflow:v?.status.candidateOverflow,selectedRequiredCount:v?.status.requiredCount,drawInstanceCount:x,...u.output.status}),A(d,[b,_,v?.ids,v?.status.count,v?.status.overflow,v?.status.candidateOverflow,v?.status.requiredCount,x,u.output.status?.antimeridianUncertainCount,u.output.status?.poleUncertainCount,u.output.status?.overflow,u.output.status?.candidateOverflow],$(u))}getCommandNodes(e){r(e,this.id,this.props,{"row scratch":this.rowCount*4,"candidate positions":this.props.spatialIndex?Math.min(this.props.spatialIndex.candidateCapacity,this.rowCount)*8:0});let{id:t,props:n,rowCount:i}=this,{region:o,positions:s,values:c,sourceIds:l,histogram:d}=n,{mask:f,selectedRows:p,summary:m,drawInstanceCount:h}=n.output;w(t,e,[m,f,p?.ids,p?.status.count,p?.status.overflow,p?.status.candidateOverflow,p?.status.requiredCount,h,n.output.status?.antimeridianUncertainCount,n.output.status?.poleUncertainCount,n.output.status?.overflow,n.output.status?.candidateOverflow,...$(n)]);let g=ee(e,t,Z,this.spatialContext,o,n.output.status),C=a(e,`${t}-region-overflow`,`uint32`,1),{spatialIndex:T}=n,E=!T||!!(f||p),O=o.kind===`mask`?o.mask:f??(E?a(e,`${t}-mask`,`uint32`,i):void 0),k;if(T)k=ae(e,{id:t,region:o,positions:s,values:c,spatialIndex:T,rowCount:i,regionOverflow:C}),g.push(...k.nodes),O&&g.push(S(e,{id:`${t}-mask-clear`,operation:Z,view:O,type:`u32`,value:`0u`}),oe(e,{id:`${t}-mask-scatter`,candidates:k,mask:O,rowCount:i}));else switch(o.kind){case`rectangle`:case`radius`:if(o.kind===`radius`||!o.screenTransform){g.push(...new J({id:`${t}-filter`,positions:D(s)?new y({...s}):s,kind:o.kind===`radius`?`radius`:`bounds`,query:o.kind===`radius`?o.circle:o.bounds,outputMask:O,overflow:C}).getCommandNodes(e));break}g.push(...new V({id:`${t}-region`,spatialContext:this.spatialContext,regionSpatialContext:n.regionSpatialContext,positions:s,region:o,output:{mask:O,status:{overflow:C}}}).getCommandNodes(e));break;case`polygon`:g.push(...new V({id:`${t}-region`,spatialContext:this.spatialContext,regionSpatialContext:n.regionSpatialContext,positions:s,region:o,output:{mask:O,status:{overflow:C}}}).getCommandNodes(e));break;case`pick-region`:g.push(...new N({id:`${t}-pick`,picks:o.picks,batchIndex:o.batchIndex,output:{mask:O,status:{overflow:C}}}).getCommandNodes(e));break;case`mask`:if(o.summary){g.push(x(e,{id:`${t}-region-overflow`,operation:Z,variant:`mask-membership-flags`,bindings:[{name:`upstreamSummary`,view:o.summary,type:`u32`,access:`read`},{name:`regionOverflow`,view:C,type:`u32`,access:`read_write`}],invocationCount:1,body:`regionOverflow[regionOverflowOffset] = upstreamSummary[upstreamSummaryOffset + 7u] & 6u;`}));break}if(o.status?.overflow){g.push(x(e,{id:`${t}-region-overflow`,operation:Z,variant:`mask-overflow`,bindings:[{name:`upstreamOverflow`,view:o.status.overflow,type:`u32`,access:`read`},{name:`regionOverflow`,view:C,type:`u32`,access:`read_write`}],invocationCount:1,body:`regionOverflow[regionOverflowOffset] = select(0u, 1u, upstreamOverflow[upstreamOverflowOffset] != 0u);`}));break}g.push(S(e,{id:`${t}-region-overflow-clear`,operation:Z,view:C,type:`u32`,value:`0u`}))}let A=k?k.capacity:i,j=k?k.mask:O,M=k?k.values:c,P=a(e,`${t}-counts`,`uint32`,k?3:2),F=M?a(e,`${t}-value-mask`,`uint32`,A):void 0;g.push(S(e,{id:`${t}-counts-clear`,operation:Z,view:P,type:`u32`,value:`0u`})),k&&g.push(k.getStatusNode(P)),g.push(...fe(e,t,j,P,A,M,F));let I,L;M&&F&&(L=a(e,`${t}-sum-value`,`float32`,1),I=a(e,`${t}-extent-value`,`float32`,2),g.push(...new _({id:`${t}-sum`,input:M,mask:F,output:L,operation:`sum`}).getCommandNodes(e)),g.push(...new _({id:`${t}-extent`,input:M,mask:F,output:I,operation:`extent`}).getCommandNodes(e)));let R,z;if(d&&M&&F&&I){R=a(e,`${t}-bins`,`uint32`,d.binCount),z=a(e,`${t}-bins-total-value`,`uint32`,1);let n=d.domain===void 0||d.domain===`selection`?I:d.domain;g.push(...new u({id:`${t}-histogram`,input:M,mask:F,output:R,domain:n}).getCommandNodes(e)),g.push(...new _({id:`${t}-bins-total`,input:R,output:z,operation:`sum`}).getCommandNodes(e))}let B;if(p){let n=a(e,`${t}-selection-ids`,`uint32`,i);B=a(e,`${t}-selection-total`,`uint32`,1),g.push(...new v({id:`${t}-visibility`,predicates:[{kind:`selection`,mask:O}],output:n,count:B,sourceIds:l}).getCommandNodes(e)),g.push(b(e,{id:`${t}-selection-finalize`,operation:Z,requiredCount:B,compactIds:n,output:{ids:p.ids,status:{count:p.status.count,overflow:p.status.overflow,requiredCount:p.status.requiredCount}},extraCounts:h?[h]:[]}))}g.push(pe(e,{id:`${t}-summary`,counts:P,hasCandidateFlag:!!k,regionOverflowIsFlags:o.kind===`mask`&&!!o.summary,regionOverflow:C,sumValue:L,extentValue:I,bins:R,binsTotal:z,selectionTotal:B,selectionCapacity:p?.ids.length??0,summary:m}));let{overflow:H,candidateOverflow:U}=n.output.status??{};return(H||U)&&g.push(Q(e,{id:`${t}-status`,summary:m,overflow:H,candidateOverflow:U})),p?.status.candidateOverflow&&g.push(Q(e,{id:`${t}-selection-candidate-status`,summary:m,includeRegionLoss:!0,candidateOverflow:p.status.candidateOverflow})),g}};function Q(e,t){let{overflow:n,candidateOverflow:r}=t,i=[{name:`summary`,view:t.summary,type:`u32`,access:`read`}];n&&i.push({name:`overflow`,view:n,type:`u32`,access:`read_write`}),r&&i.push({name:`candidateOverflow`,view:r,type:`u32`,access:`read_write`});let{flags:a}=F,{selectionTruncated:o,regionTruncated:s,candidatesTruncated:c}=B;return x(e,{id:t.id,operation:Z,variant:`status-${n?`overflow`:`none`}-${r?`candidate`:`none`}`,bindings:i,invocationCount:1,body:`let flags = summary[summaryOffset + ${a}u];
  ${n?`overflow[overflowOffset] = select(0u, 1u, (flags & ${o|s}u) != 0u);`:``}
  ${r?`candidateOverflow[candidateOverflowOffset] = select(0u, 1u, (flags & ${c|(t.includeRegionLoss?s:0)}u) != 0u);`:``}`})}function $(e){let{region:t,histogram:n}=e,r=[];switch(t.kind){case`rectangle`:r.push(t.bounds,t.screenTransform);break;case`polygon`:r.push(t.vertices,t.vertexCount,t.screenTransform);break;case`radius`:r.push(t.circle);break;case`pick-region`:r.push(t.picks);break;case`mask`:r.push(t.mask,t.status?.overflow,t.summary)}let i=n?.domain&&typeof n.domain==`object`&&!Array.isArray(n.domain)?n.domain:void 0,{index:a}=e.spatialIndex??{};return[e.positions,e.values,e.sourceIds,i,...r,...a?[a.cellOffsets,a.objectIds,a.count,a.overflow]:[]]}function fe(e,n,r,i,a,o,s){let c=o?k(o):[void 0],l=D(o),u=[],d=0;for(let[o,f]of c.entries()){let c=f?f.length:a;if(c>0){let a=[{name:`mask`,view:r,type:`u32`,access:`read`}];f&&s&&(a.push({name:`values`,view:f,type:`f32`,access:`read`}),a.push({name:`valueMask`,view:s,type:`u32`,access:`read_write`})),a.push({name:`counts`,view:i,type:`atomic<u32>`,access:`read_write`}),u.push(t(e,{id:l?`${n}-count-chunk-${o}`:`${n}-count`,operation:Z,variant:`count`,bindings:a,invocationCount:c,workgroupSize:ce,parameterValues:[d],declarations:`
var<workgroup> localSelectedCount: atomic<u32>;
var<workgroup> localValueCount: atomic<u32>;
${R}`,body:`if (localInvocationIndex == 0u) {
    atomicStore(&localSelectedCount, 0u);
    atomicStore(&localValueCount, 0u);
  }
  workgroupBarrier();
  if (index < INVOCATION_COUNT) {
    let row = getChunkParameter(36u) + index;
    let selected = mask[maskOffset + row] != 0u;
    ${f?`let value = values[valuesOffset + index];
    let valued = selected && isFiniteValue(value);
    valueMask[valueMaskOffset + row] = select(0u, 1u, valued);
    if (valued) { atomicAdd(&localValueCount, 1u); }`:``}
    if (selected) { atomicAdd(&localSelectedCount, 1u); }
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u) {
    let selectedTotal = atomicLoad(&localSelectedCount);
    let valueTotal = atomicLoad(&localValueCount);
    if (selectedTotal > 0u) { atomicAdd(&counts[countsOffset], selectedTotal); }
    if (valueTotal > 0u) { atomicAdd(&counts[countsOffset + 1u], valueTotal); }
  }`}))}d+=c}return u}function pe(t,n){let{sumValue:r,extentValue:i,bins:a,binsTotal:o,selectionTotal:s}=n,c=[{name:`counts`,view:n.counts,type:`u32`,access:`read`},{name:`regionOverflow`,view:n.regionOverflow,type:`u32`,access:`read`}];r&&c.push({name:`sumValue`,view:r,type:`f32`,access:`read`}),i&&c.push({name:`extentValue`,view:i,type:`f32`,access:`read`}),a&&c.push({name:`bins`,view:a,type:`u32`,access:`read`}),o&&c.push({name:`binsTotal`,view:o,type:`u32`,access:`read`}),s&&c.push({name:`selectionTotal`,view:s,type:`u32`,access:`read`}),c.push({name:`summary`,view:n.summary,type:`u32`,access:`read_write`});let l=a?.length??0;return x(t,{id:n.id,operation:Z,variant:`summary`,bindings:c,invocationCount:Math.max(l,1),declarations:`${e}
const BIN_COUNT: u32 = ${l}u;
const SELECTION_CAPACITY: u32 = ${n.selectionCapacity}u;`,body:`${a?`if (index < BIN_COUNT) { summary[summaryOffset + 8u + index] = bins[binsOffset + index]; }`:``}
  if (index == 0u) {
    let selectedCount = counts[countsOffset];
    let valueCount = counts[countsOffset + 1u];
    let hasValues = valueCount > 0u;
    ${r&&i?`let sum = select(0.0, sumValue[sumValueOffset], hasValues);
    let mean = select(0.0, divideBySpatialCount(sum, max(valueCount, 1u)), hasValues);
    let minimum = select(0.0, extentValue[extentValueOffset], hasValues);
    let maximum = select(0.0, extentValue[extentValueOffset + 1u], hasValues);`:`let sum = 0.0;
    let mean = 0.0;
    let minimum = 0.0;
    let maximum = 0.0;`}
    ${o?`let binnedCount = binsTotal[binsTotalOffset];
    let outsideCount = select(0u, valueCount - binnedCount, valueCount > binnedCount);`:`let outsideCount = 0u;`}
    let selectionTruncated = ${s?`selectionTotal[selectionTotalOffset] > SELECTION_CAPACITY`:`false`};
    let regionTruncated = ${n.regionOverflowIsFlags?`(regionOverflow[regionOverflowOffset] & 2u) != 0u`:`regionOverflow[regionOverflowOffset] != 0u`};
    let candidatesTruncated = ${n.hasCandidateFlag?`counts[countsOffset + 2u] != 0u`:`false`}${n.regionOverflowIsFlags?` || (regionOverflow[regionOverflowOffset] & 4u) != 0u`:``};
    summary[summaryOffset + 0u] = selectedCount;
    summary[summaryOffset + 1u] = valueCount;
    summary[summaryOffset + 2u] = bitcast<u32>(sum);
    summary[summaryOffset + 3u] = bitcast<u32>(mean);
    summary[summaryOffset + 4u] = bitcast<u32>(minimum);
    summary[summaryOffset + 5u] = bitcast<u32>(maximum);
    summary[summaryOffset + 6u] = outsideCount;
    summary[summaryOffset + 7u] = select(0u, 1u, selectionTruncated) | select(0u, 2u, regionTruncated) | select(0u, 4u, candidatesTruncated);
  }`})}export{de as t};