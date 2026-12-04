import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./rounded-difference-wgsl-DgXXQtNj.js";import{t as n}from"./spatial-autocorrelation-construction-DBVeTCDY.js";import{t as r}from"./common-BvC4CAOY.js";import{t as i}from"./scaled-quotient-wgsl-UDyhQag6.js";import{d as a,v as o}from"./construction-snapshot-DoJVhTks.js";import{t as s}from"./statistics-kernel-node-DbH0yRV-.js";import{D as c,_ as l,j as u,w as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as f,t as p}from"./float32-values-tgmhwQkW.js";import{a as m,c as h,t as g}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{o as _,s as v}from"./spatial-weights-PUAK1p6Y.js";import{i as y}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as b}from"./spatial-statistics-bindings-Du05cp3H.js";import{t as x}from"./spatial-statistics-collective-node-CzcacNSu.js";import{t as S}from"./spatial-statistics-row-dispatch-Dz7Fnm-0.js";import{d as C}from"./spatial-weights-loss-CW3ZOBX8.js";import{i as w,n as T,o as E,s as D,t as O}from"./spatial-autocorrelation-kernels-Ugacgch5.js";import{n as k,t as A}from"./spatial-autocorrelation-status-DkvvXSem.js";var j=256,M=256,N=6,P=class{id;props;islands;constructor(e){let t=`local-geary`;e=n(e,{kind:`analytic`,defaultId:t}),this.id=e.id??t,this.props=e,this.islands=v(this.id,e.islands);let r=D({...e,id:this.id,globalCounts:e.output.globalCounts,globalStatistics:e.output.globalStatistics});if(u(e.output.statistic,[`float32`],`${this.id} output.statistic`),e.output.statistic.length!==r)throw Error(`${this.id} output.statistic length must equal the row count`);k(this.id,e.output.status,[e.output.statistic,e.output.globalStatistics]),d(this.id,[e.output.statistic,e.output.globalStatistics,e.output.globalCounts,...Object.values(e.output.status??{})],[...m(e.weights),e.weights.status?.overflow,e.weights.status?.candidateOverflow,e.values,e.parameters,e.mask]),y(this.id,{statistic:e.output.statistic,globalStatistics:e.output.globalStatistics,globalCounts:e.output.globalCounts,status:void 0,...e.output.status})}getCommandNodes(e){let{id:t,props:n}=this,r=g(n.weights);c(t,e,[...m(n.weights),n.weights.status?.overflow,n.weights.status?.candidateOverflow,n.values,n.parameters,n.mask,n.output.statistic,n.output.globalStatistics,n.output.globalCounts,...Object.values(n.output.status??{})]),E(e,{...n,id:t},[n.output.statistic,n.output.globalStatistics,n.output.globalCounts,...Object.values(n.output.status??{})]);let i=A(e,t,`GPULocalGeary`,n),a=n.values.length,o=T(e,{...n,globalCounts:n.output.globalCounts,globalStatistics:n.output.globalStatistics,id:t,islands:this.islands,operation:`GPULocalGeary`});return o.nodes.push(...r.map(r=>S(e,{rowBase:r.rowStart,id:`${t}-statistic${r.idSuffix}`,operation:`GPULocalGeary`,variant:`local-geary`,invocationCount:r.rowCount,bindings:[{name:`offsets`,view:r.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:r.weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:r.weights.weights,type:`f32`,access:`read`},{name:`statistics`,view:o.statistics,type:`f32`,access:`read`},{name:`result`,view:n.output.statistic,type:`f32`,access:`read_write`}],declarations:`${O}
const ROWS: u32 = ${a}u;
const MOMENTS: u32 = ${a}u;
const STANDARDIZE: bool = ${_(n.weights)};`,body:`let focus = statistics[statisticsOffset + index];
  if (!isFiniteFloat(focus)) {
    result[resultOffset + index] = getQuietNaN(index);
    return;
  }
  let variance = statistics[statisticsOffset + MOMENTS + 2u];
  var sum = 0.0;
  var weightSum = 0.0;
  ${w(`let other = statistics[statisticsOffset + neighbor];
    let difference = focus - other;
    sum += weight * difference * difference;
    weightSum += weight;`,`WEIGHTS_ROW_START`)}
  if (STANDARDIZE && weightSum > 0.0) {
    // Row-standardized weights are divided by what remains of their row sum.
    sum = sum / weightSum;
  }
  // A constant variable has no standardized values: the statistic is undefined, not zero.
  result[resultOffset + index] = select(getQuietNaN(index), sum / variance, variance > 0.0 && isFiniteFloat(variance));`}))),[...i,...o.nodes]}},F=class{id;props;constructor(t){t=n(t),this.id=t.id??`spatial-pearson`,this.props=t,e(this.id,!!t.secondValues,`secondValues is required`),L(this.id,t)}getCommandNodes(e){return R(e,this.id,this.props,`pearson`)}},I=class{id;props;operation;constructor(t){t=n(t),this.id=t.id??`gamma-statistic`,this.props=t,this.operation=t.operation??`cross-product`,e(this.id,[`cross-product`,`squared-difference`,`absolute-difference`].includes(this.operation),`operation must be cross-product, squared-difference or absolute-difference; received ${this.operation}`),L(this.id,t)}getCommandNodes(e){return R(e,this.id,this.props,this.operation)}};function L(t,n){let r=h(t,n.weights);if(C(t,n.weights),`chunks`in n.weights)for(let[r,i]of n.weights.chunks.entries())e(t,!i.weights.status?.overflow&&!i.weights.status?.candidateOverflow,`weights.chunks[${r}].weights.status loss flags must be aggregated on the outer weights.status port`);if(f(n.values,`${t} values`)!==r)throw Error(`${t} values length must equal weights rows`);if(n.secondValues&&f(n.secondValues,`${t} secondValues`)!==r)throw Error(`${t} secondValues length must equal weights rows`);if(n.mask&&(o(n.mask,`${t} mask`),n.mask.length!==r))throw Error(`${t} mask length must equal weights rows`);u(n.output.statistic,[`float32`],`${t} output.statistic`),l(t,`output.statistic length`,n.output.statistic.length),d(t,[n.output.statistic],[...m(n.weights),n.weights.status?.overflow,n.weights.status?.candidateOverflow,n.values,n.secondValues,n.mask])}function R(e,n,o,l){let u=l===`pearson`?10:N,d=g(o.weights),f=d.map(e=>r(Math.ceil(e.rowCount/j),1,M)),h=f.reduce((e,t)=>e+t,0);b(e,n,o,{"converted values":o.values.length*4,"edge moment partials":h*u*4,"edge anchors":(h*4+1)*4}),c(n,e,[...m(o.weights),o.weights.status?.overflow,o.weights.status?.candidateOverflow,o.values,o.secondValues,o.mask,o.output.statistic]);let _=o.values.length,v=p(e,`${n}-values`,o.values),y=o.secondValues?p(e,`${n}-second-values`,o.secondValues):v,S=a(e,`${n}-partials`,`float32`,h*u),C=e=>[{name:`offsets`,view:e.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:e.weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:e.weights.weights,type:`f32`,access:`read`},{name:`values`,view:v.view,type:`f32`,access:`read`},{name:`secondValues`,view:y.view,type:`f32`,access:`read`},...o.mask?[{name:`mask`,view:o.mask,type:`u32`,access:`read`}]:[]],w=l===`cross-product`||l===`pearson`?`centeredX * centeredY`:l===`squared-difference`?`(x - y) * (x - y)`:l===`absolute-difference`?`abs(x - y)`:`0.0`,T=l===`pearson`?`GPUSpatialPearson`:`GPUGammaStatistic`,E=(e=!1)=>`${O}
const ROWS: u32 = ${_}u;
var<private> CHUNK_ROWS: u32;
var<private> ROW_START: u32;
const LANES: u32 = ${j}u;
var<private> GROUPS: u32;
var<private> GROUP_BASE: u32;
const TOTAL_GROUPS: u32 = ${h}u;
const PARTIAL_WORDS: u32 = ${u}u;
var<workgroup> sharedA: array<f32, ${j}>;
var<workgroup> sharedB: array<f32, ${j}>;
var<workgroup> sharedC: array<f32, ${j}>;
${l===`pearson`&&e?`var<workgroup> minimumX: array<f32, ${j}>;
var<workgroup> maximumX: array<f32, ${j}>;
var<workgroup> minimumY: array<f32, ${j}>;
var<workgroup> maximumY: array<f32, ${j}>;`:``}
`,D=e=>e.replaceAll(`%ROW_OK%`,`${o.mask?`mask[maskOffset + row] == 0u || `:``}!isFiniteFloat(values[valuesOffset + row])`).replaceAll(`%NEIGHBOR_OK%`,`neighbor >= ROWS || neighbor == row || !(weights[weightsOffset + slot] > 0.0) || ${o.mask?`mask[maskOffset + neighbor] == 0u || `:``}!isFiniteFloat(secondValues[secondValuesOffset + neighbor])`),k=`workgroupBarrier();
  for (var stride = LANES / 2u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      sharedA[lane] += sharedA[lane + stride];
      sharedB[lane] += sharedB[lane + stride];
      sharedC[lane] += sharedC[lane + stride];
    }
    workgroupBarrier();
  }`,A=e=>`{
  var accumulatedA = 0.0;
  var accumulatedB = 0.0;
  var accumulatedC = 0.0;
  for (var partialGroup = lane; partialGroup < TOTAL_GROUPS; partialGroup += LANES) {
    accumulatedA += partials[partialsOffset + partialGroup * PARTIAL_WORDS + ${e}u];
    accumulatedB += partials[partialsOffset + partialGroup * PARTIAL_WORDS + ${e+1}u];
    accumulatedC += partials[partialsOffset + partialGroup * PARTIAL_WORDS + ${e+2}u];
  }
  sharedA[lane] = accumulatedA;
  sharedB[lane] = accumulatedB;
  sharedC[lane] = accumulatedC;
  ${k}
  }`,P=e=>({name:`partials`,view:S,type:`f32`,access:e}),F=`workgroupBarrier();
for (var stride = LANES / 2u; stride > 0u; stride /= 2u) {
 if (lane < stride) {
  minimumX[lane] = min(minimumX[lane], minimumX[lane + stride]); maximumX[lane] = max(maximumX[lane], maximumX[lane + stride]);
  minimumY[lane] = min(minimumY[lane], minimumY[lane + stride]); maximumY[lane] = max(maximumY[lane], maximumY[lane + stride]);
 }
 workgroupBarrier();
}`,I=0,L=d.map((e,t)=>{let n={dispatch:e,groups:f[t],groupBase:I};return I+=n.groups,n}),R=a(e,`${n}-anchors`,`float32`,h*4+1),z=e=>({name:`anchors`,view:R,type:`f32`,access:e}),B=`
fn getEdgeCenteringAnchor(minimum: f32, maximum: f32) -> f32 {
  return select(0.0, minimum, (minimum >= 0.0 && minimum >= maximum * 0.5) || (maximum <= 0.0 && maximum <= minimum * 0.5));
}`,V=`workgroupBarrier();
  for (var stride = LANES / 2u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      sharedB[lane] = min(sharedB[lane], sharedB[lane + stride]);
      sharedC[lane] = max(sharedC[lane], sharedC[lane + stride]);
    }
    workgroupBarrier();
  }`,H=e=>`{
  var low = 3.402823466e38;
  var high = -3.402823466e38;
  for (var partialGroup = lane; partialGroup < TOTAL_GROUPS; partialGroup += LANES) {
    low = min(low, anchors[anchorsOffset + partialGroup * 4u + ${e}u]);
    high = max(high, anchors[anchorsOffset + partialGroup * 4u + ${e+1}u]);
  }
  sharedB[lane] = low;
  sharedC[lane] = high;
  ${V}
  }`,U=`${H(0)}
  let anchorX = getEdgeCenteringAnchor(sharedB[0], sharedC[0]);
  workgroupBarrier();
  ${H(2)}
  let anchorY = getEdgeCenteringAnchor(sharedB[0], sharedC[0]);
  let runtimeZero = bitcast<u32>(anchors[anchorsOffset + TOTAL_GROUPS * 4u]);
  workgroupBarrier();`,W=L.map(({dispatch:r,groups:i,groupBase:a})=>x(e,{id:`${n}-anchors${r.idSuffix}`,operation:T,variant:`${l}-anchors`,workgroupSize:j,invocationCount:i*j,parameterValues:[r.rowCount,r.rowStart,i,a],bindings:[...C(r),z(`read_write`)],declarations:`${E()}\n${t}\n${B}`,body:D(`CHUNK_ROWS = getChunkParameter(36u);
  ROW_START = getChunkParameter(37u);
  GROUPS = getChunkParameter(38u);
  GROUP_BASE = getChunkParameter(39u);
  let lane = localInvocationIndex;
  let group = GROUP_BASE + index / LANES;
  var lowAnchorX = 3.402823466e38;
  var lowAnchorY = 3.402823466e38;
  var highAnchorX = -3.402823466e38;
  var highAnchorY = -3.402823466e38;
  for (var localRow = index; localRow < CHUNK_ROWS; localRow += GROUPS * LANES) {
    let row = ROW_START + localRow;
    if (%ROW_OK%) { continue; }
    for (var slot = offsets[offsetsOffset + localRow]; slot < offsets[offsetsOffset + localRow + 1u]; slot++) {
      let neighbor = neighbors[neighborsOffset + slot];
      if (%NEIGHBOR_OK%) { continue; }
      lowAnchorX = min(lowAnchorX, values[valuesOffset + row]);
      highAnchorX = max(highAnchorX, values[valuesOffset + row]);
      lowAnchorY = min(lowAnchorY, secondValues[secondValuesOffset + neighbor]);
      highAnchorY = max(highAnchorY, secondValues[secondValuesOffset + neighbor]);
    }
  }
  sharedB[lane] = lowAnchorX;
  sharedC[lane] = highAnchorX;
  ${V}
  if (lane == 0u) {
    anchors[anchorsOffset + group * 4u] = sharedB[0];
    anchors[anchorsOffset + group * 4u + 1u] = sharedC[0];
  }
  workgroupBarrier();
  sharedB[lane] = lowAnchorY;
  sharedC[lane] = highAnchorY;
  ${V}
  if (lane == 0u) {
    anchors[anchorsOffset + group * 4u + 2u] = sharedB[0];
    anchors[anchorsOffset + group * 4u + 3u] = sharedC[0];
    if (group == 0u) { anchors[anchorsOffset + TOTAL_GROUPS * 4u] = 0.0; }
  }`)})),G=L.map(({dispatch:r,groups:i,groupBase:a})=>x(e,{id:`${n}-moments${r.idSuffix}`,operation:T,variant:`${l}-moments`,workgroupSize:j,invocationCount:i*j,parameterValues:[r.rowCount,r.rowStart,i,a],bindings:[...C(r),P(`read_write`),z(`read`)],declarations:`${E()}\n${t}\n${B}`,body:D(`CHUNK_ROWS = getChunkParameter(36u);
  ROW_START = getChunkParameter(37u);
  GROUPS = getChunkParameter(38u);
  GROUP_BASE = getChunkParameter(39u);
  let lane = localInvocationIndex;
  let group = GROUP_BASE + index / LANES;
  ${U}
  var laneWeight = 0.0;
  var laneX = 0.0;
  var laneY = 0.0;
  for (var localRow = index; localRow < CHUNK_ROWS; localRow += GROUPS * LANES) {
    let row = ROW_START + localRow;
    if (%ROW_OK%) { continue; }
    for (var slot = offsets[offsetsOffset + localRow]; slot < offsets[offsetsOffset + localRow + 1u]; slot++) {
      let neighbor = neighbors[neighborsOffset + slot];
      if (%NEIGHBOR_OK%) { continue; }
      let weight = weights[weightsOffset + slot];
      laneWeight += weight;
      laneX += weight * getRoundedDifference(values[valuesOffset + row], anchorX, runtimeZero);
      laneY += weight * getRoundedDifference(secondValues[secondValuesOffset + neighbor], anchorY, runtimeZero);
    }
  }
  sharedA[lane] = laneWeight;
  sharedB[lane] = laneX;
  sharedC[lane] = laneY;
  ${k}
  if (lane == 0u) {
    partials[partialsOffset + group * PARTIAL_WORDS] = sharedA[0];
    partials[partialsOffset + group * PARTIAL_WORDS + 1u] = sharedB[0];
    partials[partialsOffset + group * PARTIAL_WORDS + 2u] = sharedC[0];
  }`)})),K=L.map(({dispatch:r,groups:i,groupBase:a})=>x(e,{id:`${n}-centered${r.idSuffix}`,operation:T,variant:`${l}-centered`,workgroupSize:j,invocationCount:i*j,parameterValues:[r.rowCount,r.rowStart,i,a],bindings:[...C(r),P(`read_write`),z(`read`)],declarations:`${E(!0)}\n${t}\n${B}`,body:D(`CHUNK_ROWS = getChunkParameter(36u);
  ROW_START = getChunkParameter(37u);
  GROUPS = getChunkParameter(38u);
  GROUP_BASE = getChunkParameter(39u);
  let lane = localInvocationIndex;
  let group = GROUP_BASE + index / LANES;
  ${U}
  ${A(0)}
  let weightTotal = sharedA[0];
  let meanX = sharedB[0] / weightTotal;
  let meanY = sharedC[0] / weightTotal;
  workgroupBarrier();
  var laneNumerator = 0.0;
  var laneSquareX = 0.0;
  var laneSquareY = 0.0;
  ${l===`pearson`?`var lowX = 3.402823466e38; var highX = -3.402823466e38; var lowY = 3.402823466e38; var highY = -3.402823466e38;`:``}
  for (var localRow = index; localRow < CHUNK_ROWS; localRow += GROUPS * LANES) {
    let row = ROW_START + localRow;
    if (%ROW_OK%) { continue; }
    for (var slot = offsets[offsetsOffset + localRow]; slot < offsets[offsetsOffset + localRow + 1u]; slot++) {
      let neighbor = neighbors[neighborsOffset + slot];
      if (%NEIGHBOR_OK%) { continue; }
      let weight = weights[weightsOffset + slot];
      let x = values[valuesOffset + row];
      let y = secondValues[secondValuesOffset + neighbor];
      ${l===`pearson`?`lowX = min(lowX, x); highX = max(highX, x); lowY = min(lowY, y); highY = max(highY, y);`:``}
      let centeredX = getRoundedDifference(x, anchorX, runtimeZero) - meanX;
      let centeredY = getRoundedDifference(y, anchorY, runtimeZero) - meanY;
      laneNumerator += weight * ${w};
      laneSquareX += weight * centeredX * centeredX;
      laneSquareY += weight * centeredY * centeredY;
    }
  }
  sharedA[lane] = laneNumerator;
  sharedB[lane] = laneSquareX;
  sharedC[lane] = laneSquareY;
  ${k}
  if (lane == 0u) {
    partials[partialsOffset + group * PARTIAL_WORDS + 3u] = sharedA[0];
    partials[partialsOffset + group * PARTIAL_WORDS + 4u] = sharedB[0];
    partials[partialsOffset + group * PARTIAL_WORDS + 5u] = sharedC[0];
  }
  ${l===`pearson`?`minimumX[lane] = lowX; maximumX[lane] = highX; minimumY[lane] = lowY; maximumY[lane] = highY;
  ${F}
  if (lane == 0u) { partials[partialsOffset + group * PARTIAL_WORDS + 6u] = minimumX[0]; partials[partialsOffset + group * PARTIAL_WORDS + 7u] = maximumX[0]; partials[partialsOffset + group * PARTIAL_WORDS + 8u] = minimumY[0]; partials[partialsOffset + group * PARTIAL_WORDS + 9u] = maximumY[0]; }`:``}`)})),q=s(e,{id:`${n}-statistic`,operation:T,variant:l,workgroupSize:j,invocationCount:j,guardIndex:!1,bindings:[P(`read`),{name:`result`,view:o.output.statistic,type:`f32`,access:`read_write`},...o.weights.status?.overflow?[{name:`inputOverflow`,view:o.weights.status.overflow,type:`u32`,access:`read`}]:[],...o.weights.status?.candidateOverflow?[{name:`inputCandidateOverflow`,view:o.weights.status.candidateOverflow,type:`u32`,access:`read`}]:[]],declarations:`${E(!0)}\n${l===`pearson`?i:``}`,body:`let lane = localInvocationIndex;
  ${A(0)}
  let weightTotal = sharedA[0];
  workgroupBarrier();
  ${A(3)}
  ${l===`pearson`?`minimumX[lane] = 3.402823466e38; maximumX[lane] = -3.402823466e38; minimumY[lane] = 3.402823466e38; maximumY[lane] = -3.402823466e38;
  for (var partialGroup = lane; partialGroup < TOTAL_GROUPS; partialGroup += LANES) {
   let base = partialsOffset + partialGroup * PARTIAL_WORDS;
   minimumX[lane] = min(minimumX[lane], partials[base + 6u]); maximumX[lane] = max(maximumX[lane], partials[base + 7u]);
   minimumY[lane] = min(minimumY[lane], partials[base + 8u]); maximumY[lane] = max(maximumY[lane], partials[base + 9u]);
  }
  ${F}`:``}
  if (lane == 0u) {
    let numerator = sharedA[0];
    let squareX = sharedB[0];
    let squareY = sharedC[0];
    var answer = getQuietNaN(0u);
    ${l===`pearson`?`if (weightTotal > 0.0 && squareX > 0.0 && squareY > 0.0 && maximumX[0] > minimumX[0] && maximumY[0] > minimumY[0]) {
      let squareProduct = squareX * squareY;
      // Preserve the ordinary arithmetic. The product can overflow or underflow even when
      // each sum of squares and the correlation are representable in f32.
      if (squareProduct >= 1.17549435e-38 && isFiniteFloat(squareProduct)) {
        answer = clamp(numerator / sqrt(squareProduct), -1.0, 1.0);
      } else {
        // Integer exponents prevent Metal from regrouping these divisions into the overflowing
        // or underflowing product. Only bounded significands enter the denominator product.
        answer = clamp(getScaledQuotient(numerator, sqrt(squareX), sqrt(squareY), 0), -1.0, 1.0);
      }
    }`:`if (weightTotal > 0.0) { answer = numerator / weightTotal; }`}
    ${o.weights.status?.overflow||o.weights.status?.candidateOverflow?`if (${[o.weights.status?.overflow?`inputOverflow[inputOverflowOffset] != 0u`:void 0,o.weights.status?.candidateOverflow?`inputCandidateOverflow[inputCandidateOverflowOffset] != 0u`:void 0].filter(Boolean).join(` || `)}) { answer = getQuietNaN(0u); }`:``}
    result[resultOffset] = answer;
  }`});return[...y===v?v.nodes:[...v.nodes,...y.nodes],...W,...G,...K,q]}export{P as n,F as r,I as t};