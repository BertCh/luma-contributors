import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{o as t,s as n}from"./network-view-utils-Byx8CXxa.js";import{d as r,n as i,o as a}from"./construction-snapshot-DoJVhTks.js";import{i as o,r as s}from"./scan-total-B7xJNn_n.js";import{t as c}from"./gpu-scan-DYqXBYCv.js";import{n as l}from"./status-MPS6789t.js";import{t as u}from"./spatial-weights-PUAK1p6Y.js";import{O as d,_ as f,j as p,w as m,x as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{u as g}from"./wgsl-common-BKrfDSni.js";import{s as _}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as v}from"./scaled-quotient-wgsl-UDyhQag6.js";var y=`GPUNetworkCostWeights`,b=256,x=Math.floor(4294967295/b)-1,S={none:0,exponential:1,power:2,gaussian:3};function C(t){let n=t.decay??`none`,r=t.beta,i=r===void 0&&(n===`none`||n===`gaussian`)?0:r,a=t.minimumCost??1,{costLimit:o}=t;return e(y,o>=0,`costLimit must be a non-negative number; received ${o}`),e(y,Object.hasOwn(S,n),`decay must be 'none', 'exponential', 'power' or 'gaussian'; received ${String(n)}`),n===`gaussian`&&h(y,`costLimit`,o,2**-149),e(y,i!==void 0&&Number.isFinite(i)&&Number.isFinite(Math.fround(i))&&i>=0,`beta must be a non-negative finite number after float32 conversion for decay '${n}'; received ${String(r)}; write beta: 0 for constant weights`),h(y,`minimumCost`,a,2**-149),Float32Array.from([o,S[n],i,a])}var w=[`overflow`,`requiredCount`,`complete`],T=class{id;props;orientation;rowCount;columnCount;locationCount;weightsRowCount;capacity;outputWeights;constructor(t){let r=O(t),i=r.id??`network-cost-weights`;if(this.id=i,this.props=r,n(this.id,r.output,[{outputs:{neighbors:r.output.neighbors,weights:r.output.weights,distances:r.output.distances},inputs:{offsets:r.output.offsets}},{outputs:{offsets:r.output.offsets,status:r.output.status}}]),this.orientation=r.orientation??`rows`,this.orientation!==`rows`&&this.orientation!==`columns`)throw Error(`${i} orientation must be 'rows' or 'columns'`);let{output:a}=r;if(p(r.costs,[`float32`],`${i} costs`),p(r.parameters,[`float32`],`${i} parameters`),r.parameters.length!==4)throw Error(`${i} parameters must contain 4 rows`);if(this.rowCount=r.rowCount??1,f(i,`rowCount`,this.rowCount,1,r.costs.length),r.costs.length%this.rowCount!==0)throw Error(`${i} costs length must be a multiple of rowCount`);if(this.columnCount=r.costs.length/this.rowCount,r.columns&&p(r.columns,[`uint32`],`${i} columns`),this.locationCount=r.columns?.length??this.columnCount,f(i,`columns length`,this.locationCount),this.weightsRowCount=this.orientation===`rows`?this.rowCount:this.locationCount,d(i,this.orientation===`rows`?`rowCount`:r.columns?`columns.length`:`costs.length / rowCount`,this.weightsRowCount,x),p(a.offsets,[`uint32`],`${i} output.offsets`),a.offsets.length!==this.weightsRowCount+1)throw Error(`${i} output.offsets must contain one row per weights row plus one`);p(a.neighbors,[`uint32`],`${i} output.neighbors`),this.capacity=a.neighbors.length,f(i,`output.neighbors length`,this.capacity);for(let[e,t]of[[`output.weights`,a.weights],[`output.distances`,a.distances]])if(t&&(p(t,[`float32`],`${i} ${e}`),t.length!==this.capacity))throw Error(`${i} ${e} length must equal output.neighbors length`);l(i,{overflow:a.status?.overflow,requiredCount:a.status?.requiredCount});for(let[e,t,n]of[[`costsComplete`,r.costsComplete,`uint32`],[`costLimit`,r.costLimit,`float32`],[`output.status.complete`,a.status?.complete,`uint32`]])if(t&&(p(t,[n],`${i} ${e}`),t.length!==1))throw Error(`${i} ${e} must contain exactly one row`);if(a.status?.complete&&!r.costsComplete)throw Error(`${i} output.status.complete requires costsComplete, the matrix completeness word`);e(i,!(r.costsComplete||r.costLimit)||!!a.status?.complete,`costsComplete or costLimit requires output.status.complete so outputWeights retains the computed certificate`),m(i,D(r),E(r)),this.outputWeights=u({offsets:a.offsets,neighbors:a.neighbors,weights:a.weights,distances:a.distances},{information:{rowCount:this.weightsRowCount,transform:`kernel`,symmetric:`unknown`,provenance:{source:y,criterion:`network-cost`}},status:{overflow:a.status?.overflow,requiredCount:a.status?.requiredCount,complete:a.status?.complete}})}getCommandNodes(e){let{id:n,props:i}=this,{output:a}=i;t(n,e,[...E(i),...D(i)]),t(n,e,[],{rowCounts:(this.weightsRowCount+1)*4});let l=r(e,`${n}-row-counts`,`uint32`,this.weightsRowCount+1),u=r(e,`${n}-scan-total`,`uint32`,1),d=this.getDeclarations(),f=[{name:`costs`,view:i.costs,type:`f32`,access:`read`},{name:`parameters`,view:i.parameters,type:`f32`,access:`read`}];i.columns&&f.push({name:`columns`,view:i.columns,type:`u32`,access:`read`});let p=b,m=_(e,{id:`${n}-count`,operation:y,variant:`count`,bindings:[...f,{name:`counts`,view:l,type:`u32`,access:`read_write`}],workgroupSize:p,invocationCount:(this.weightsRowCount+1)*p,guardIndex:!1,declarations:`${d}
var<workgroup> partials: array<u32, ${p}>;`,body:`let row = index / ${p}u;
  let costLimit = parameters[parametersOffset];
  var count = 0u;
  if (row < WEIGHTS_ROWS) {
    for (var neighbor = localInvocationIndex; neighbor < NEIGHBOR_SPACE; neighbor += ${p}u) {
      if (isWithinCostLimit(getEntryCost(row, neighbor), costLimit)) {
        count += 1u;
      }
    }
  }
  partials[localInvocationIndex] = count;
  workgroupBarrier();
  for (var stride = ${p/2}u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      partials[localInvocationIndex] += partials[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u && row <= WEIGHTS_ROWS) {
    counts[countsOffset + row] = partials[0];
  }`}),h={id:n,operation:y,counts:l,offsets:a.offsets,rowCount:this.weightsRowCount,total:u},g=this.rowCount*this.locationCount>4294967295?s(e,{...h,id:`${n}-offsets`}):[...new c({id:`${n}-offsets`,input:l,output:a.offsets,mode:`exclusive`}).getCommandNodes(e),...o(e,h)],x=[...f,{name:`offsets`,view:a.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:a.neighbors,type:`u32`,access:`read_write`},{name:`weights`,view:a.weights,type:`f32`,access:`read_write`}];a.distances&&x.push({name:`distances`,view:a.distances,type:`f32`,access:`read_write`});let S=_(e,{id:`${n}-fill`,operation:y,variant:`fill`,bindings:x,workgroupSize:p,invocationCount:this.weightsRowCount*p,guardIndex:!1,declarations:`${d}
${v}
var<workgroup> prefix: array<u32, ${p}>;
fn getDecayWeight(cost: f32, costLimit: f32, decay: u32, beta: f32, minimumCost: f32) -> f32 {
  if (decay == 1u) {
    return exp(-beta * cost);
  }
  if (decay == 2u) {
    return pow(max(cost, minimumCost), -beta);
  }
  if (decay == 3u) {
    let ratio = getScaledQuotient(cost, costLimit, 1.0, 0);
    let edge = exp(-0.5);
    return max((exp(-0.5 * ratio * ratio) - edge) / (1.0 - edge), 0.0);
  }
  return 1.0;
}`,body:`let row = index / ${p}u;
  let isActiveRow = row < WEIGHTS_ROWS;
  let costLimit = parameters[parametersOffset];
  let decay = u32(max(parameters[parametersOffset + 1u], 0.0));
  let beta = parameters[parametersOffset + 2u];
  let minimumCost = parameters[parametersOffset + 3u];
  var base = CAPACITY;
  if (isActiveRow) {
    base = min(offsets[offsetsOffset + row], CAPACITY);
  }
  for (var chunk = 0u; chunk < NEIGHBOR_SPACE; chunk += ${p}u) {
    let neighbor = chunk + localInvocationIndex;
    var cost = -1.0;
    if (isActiveRow && neighbor < NEIGHBOR_SPACE) {
      cost = getEntryCost(row, neighbor);
    }
    let isIncluded = isWithinCostLimit(cost, costLimit);
    prefix[localInvocationIndex] = select(0u, 1u, isIncluded);
    workgroupBarrier();
    for (var stride = 1u; stride < ${p}u; stride = stride * 2u) {
      var addend = 0u;
      if (localInvocationIndex >= stride) {
        addend = prefix[localInvocationIndex - stride];
      }
      workgroupBarrier();
      prefix[localInvocationIndex] += addend;
      workgroupBarrier();
    }
    let remaining = CAPACITY - base;
    let rank = prefix[localInvocationIndex];
    if (isIncluded && rank <= remaining) {
      let slot = base + (rank - 1u);
      neighbors[neighborsOffset + slot] = neighbor;
      weights[weightsOffset + slot] = getDecayWeight(cost, costLimit, decay, beta, minimumCost);
      ${a.distances?`distances[distancesOffset + slot] = cost;`:``}
    }
    base += min(prefix[255u], remaining);
    workgroupBarrier();
  }`}),C=[{name:`scanTotal`,view:u,type:`u32`,access:`read`},{name:`offsets`,view:a.offsets,type:`u32`,access:`read_write`}];a.status?.overflow&&C.push({name:`overflow`,view:a.status.overflow,type:`u32`,access:`read_write`}),a.status?.requiredCount&&C.push({name:`requiredCount`,view:a.status.requiredCount,type:`u32`,access:`read_write`});let w=a.status?.complete;w&&i.costsComplete&&(C.push({name:`costsComplete`,view:i.costsComplete,type:`u32`,access:`read`},{name:`complete`,view:w,type:`u32`,access:`read_write`}),i.costLimit&&C.push({name:`parameters`,view:i.parameters,type:`f32`,access:`read`},{name:`costLimit`,view:i.costLimit,type:`f32`,access:`read`}));let T=i.costLimit?` && parameters[parametersOffset] <= costLimit[costLimitOffset]`:``,O=_(e,{id:`${n}-finalize`,operation:y,variant:w&&i.costLimit?`finalize-limit`:`finalize`,bindings:C,invocationCount:this.weightsRowCount+1,declarations:`const WEIGHTS_ROWS: u32 = ${this.weightsRowCount}u;
const CAPACITY: u32 = ${this.capacity}u;`,body:`if (index == WEIGHTS_ROWS) {
    let total = scanTotal[scanTotalOffset];
    offsets[offsetsOffset + index] = min(total, CAPACITY);
    ${a.status?.overflow?`overflow[overflowOffset] = select(0u, 1u, total > CAPACITY);`:``}
    ${a.status?.requiredCount?`requiredCount[requiredCountOffset] = total;`:``}
    ${w?`complete[completeOffset] = select(0u, 1u, costsComplete[costsCompleteOffset] != 0u && total <= CAPACITY${T});`:``}
  } else {
    offsets[offsetsOffset + index] = min(offsets[offsetsOffset + index], CAPACITY);
  }`});return[m,...g,S,O]}getDeclarations(){let e=this.orientation===`rows`,t=e?this.locationCount:this.rowCount,n=e?`neighbor`:`row`,r=e?`row`:`neighbor`,i=this.props.columns?`columns[columnsOffset + ${n}]`:n;return`const WEIGHTS_ROWS: u32 = ${this.weightsRowCount}u;
const NEIGHBOR_SPACE: u32 = ${t}u;
const MATRIX_COLUMNS: u32 = ${this.columnCount}u;
const CAPACITY: u32 = ${this.capacity}u;
${g}
fn getEntryCost(row: u32, neighbor: u32) -> f32 {
  let column = ${i};
  if (column >= MATRIX_COLUMNS) {
    return -1.0;
  }
  return costs[costsOffset + ${r} * MATRIX_COLUMNS + column];
}
fn isWithinCostLimit(cost: f32, costLimit: f32) -> bool {
  // Unreached entries are +Infinity; an infinite limit must still reject them.
  return isFiniteBits(cost) && cost >= 0.0 && cost <= costLimit;
}`}};function E(e){return[e.costs,e.parameters,e.columns,e.costsComplete,e.costLimit]}function D(e){let{output:t}=e;return[t.offsets,t.neighbors,t.weights,t.distances,t.status?.overflow,t.status?.requiredCount,t.status?.complete]}function O(t){let n=i(t,[`id`,`costs`,`costsComplete`,`costLimit`,`rowCount`,`columns`,`orientation`,`parameters`,`output`]),r=i(n.output,[`offsets`,`neighbors`,`weights`,`distances`,`status`]),{status:o}=r;for(let t=o??null;t;t=Object.getPrototypeOf(t))for(let r of Reflect.ownKeys(t))(t===o||!a(t)&&r!==`constructor`||Object.prototype.propertyIsEnumerable.call(t,r))&&e(n.id??`network-cost-weights`,w.some(e=>e===r),`output.status.${String(r)} must be a supported field (${w.join(`, `)})`);return Object.freeze({...n,output:Object.freeze({...r,status:o&&i(o,w)})})}export{C as n,T as t};