import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{i as t,o as n}from"./spatial-likelihood-allocations-tqj8KK4u.js";import{a as r,i,n as a,r as o,t as s}from"./statistics-execution-plan-BM1u8G6R.js";import{t as c}from"./regression-output-dispatches-BS2cuspK.js";import{t as l}from"./regression-construction-snapshot-DjcPjanX.js";import{i as u,o as d}from"./regression-weights-completeness-IaNDD53t.js";import{a as f,n as p,r as m}from"./regression-binding-plans-CCiOaW1L.js";import{a as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as g}from"./construction-snapshot-DoJVhTks.js";import{r as _}from"./wgsl-common-BKrfDSni.js";import{s as v}from"./wgsl-kernel-nodes-fscJqtt3.js";import{c as y,i as b,l as x,m as S,n as C,s as w}from"./spatial-maximum-likelihood-nodes-D7UdqALP.js";import{D as T,O as E,_ as D,j as O,v as k,w as ee}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as te}from"./gpu-spatial-weights-transpose-BTBTqXLs.js";import{c as ne,n as A,o as j}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{n as re,o as ie,t as M}from"./chunked-weights-kernels-ClytEkIa.js";import{t as ae}from"./pairwise-sum-wgsl-iErcC5Or.js";import{a as oe,n as N,o as P,r as F}from"./regression-row-tiles-DVPh92kO.js";var se=`
fn getGramParts(value: f32) -> vec2<f32> {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  if (magnitude == 0u || magnitude >= 0x7f800000u) { return vec2<f32>(value, 0.0); }
  var exponent = i32(magnitude >> 23u) - 127;
  var fraction = magnitude & 0x007fffffu;
  if (exponent == -127) {
    let shift = countLeadingZeros(fraction) - 8u;
    fraction = (fraction << shift) & 0x007fffffu;
    exponent = -126 - i32(shift);
  }
  return vec2<f32>(bitcast<f32>((bits & 0x80000000u) | 0x3f800000u | fraction), f32(exponent));
}

fn multiplyGram(first: vec2<f32>, second: vec2<f32>) -> vec2<f32> {
  let product = getGramParts(first.x * second.x);
  return vec2<f32>(product.x, product.y + first.y + second.y);
}

fn addGram(first: vec2<f32>, second: vec2<f32>) -> vec2<f32> {
  if (first.x == 0.0) { return second; }
  if (second.x == 0.0) { return first; }
  let firstMagnitude = bitcast<u32>(first.x) & 0x7fffffffu;
  let secondMagnitude = bitcast<u32>(second.x) & 0x7fffffffu;
  if (firstMagnitude >= 0x7f800000u || secondMagnitude >= 0x7f800000u) {
    return vec2<f32>(first.x + second.x, 0.0);
  }
  let firstLarger = first.y >= second.y;
  let larger = select(second, first, firstLarger);
  let smaller = select(first, second, firstLarger);
  let gap = i32(larger.y - smaller.y);
  if (gap > 26) { return larger; }
  let relativeScale = bitcast<f32>(u32(127 - gap) << 23u);
  let sum = getGramParts(larger.x + smaller.x * relativeScale);
  return vec2<f32>(sum.x, sum.y + larger.y);
}

fn publishGram(value: vec2<f32>, divisor: f32) -> f32 {
  let quotient = getGramParts(value.x / divisor);
  let bits = bitcast<u32>(quotient.x);
  let magnitude = bits & 0x7fffffffu;
  if (magnitude == 0u || magnitude >= 0x7f800000u) { return quotient.x; }
  let exponent = i32(value.y + quotient.y);
  let sign = bits & 0x80000000u;
  let fraction = bits & 0x007fffffu;
  if (exponent > 127) { return bitcast<f32>(sign | 0x7f800000u); }
  if (exponent >= -126) { return bitcast<f32>(sign | (u32(exponent + 127) << 23u) | fraction); }
  // Round the final subnormal once, using integer bits so Metal cannot flush it.
  if (exponent < -150) { return bitcast<f32>(sign); }
  let shift = u32(-126 - exponent);
  let significand = fraction | 0x00800000u;
  let retained = significand >> shift;
  let remainder = significand & ((1u << shift) - 1u);
  let halfway = 1u << (shift - 1u);
  let roundUp = remainder > halfway || (remainder == halfway && (retained & 1u) != 0u);
  return bitcast<f32>(sign | (retained + select(0u, 1u, roundUp)));
}
`;function ce(e,t){return`
  var blocks: array<vec2<f32>, 32>;
  var depth = 0u;
  for (var gramItem = 0u; gramItem < ${e}; gramItem++) {
    var subtotal = ${t};
    var carry = gramItem;
    for (var level = 0u; level < 32u; level++) {
      if ((carry & 1u) == 0u) { break; }
      depth--;
      subtotal = addGram(blocks[depth], subtotal);
      carry >>= 1u;
    }
    blocks[depth] = subtotal;
    depth++;
  }
  var gramSum = vec2<f32>(0.0);
  for (var level = 0u; level < 32u; level++) {
    if (depth == 0u) { break; }
    depth--;
    gramSum = addGram(blocks[depth], gramSum);
  }`}function I(e,t){return`vec2<f32>(${e}[${e}Offset + (${t}) * 2u], ${e}[${e}Offset + (${t}) * 2u + 1u])`}function L(e,t,n,r){let i=Math.ceil(t/F);return{"trace norm partials":3*t,"Gram norm merge groups":P(t,3),"Gram protection":1,"Gram probe vectors":2*r*e,"Gram probe partials":4*r*t,"Gram probe groups":i>1?4*r*i:0,"Gram probe dots":4*Math.ceil(n/r)*w(r)}}function R(e,t,n){return Math.ceil(t/n)*(4+Number(e>F))}var le=`
fn needsProtectedGram(
  normBits: u32, inverseMinimum: f32, maximum: f32,
  edgeBound: i32, rowBound: i32, probeBound: i32
) -> bool {
  if (inverseMinimum == 0.0) { return false; }
  let normBiased = normBits >> 23u;
  if (normBiased == 0u || normBiased >= 255u || inverseMinimum == 256.0 || maximum == 255.0) {
    return true;
  }
  let minimumExponent = 129 - i32(inverseMinimum);
  let normExponent = i32(normBiased) - 127;
  let normUpper = normExponent + 1;
  let normalizedLower = minimumExponent - normUpper;
  let weightSumUpper = i32(maximum) - 126 + edgeBound;
  // x=(W/s)z has magnitude at most one per row apart from rounding. The scalar
  // cubic has three normalized factors; the quartic pre-merge has two normalized
  // and two raw factors. Include the norm powers and the tile and probe sums.
  let lower = min(3 * normExponent, min(3 * normalizedLower, 2 * (minimumExponent + normalizedLower)));
  let upper = max(3 * normUpper + rowBound, 2 * (weightSumUpper + normUpper) + probeBound);
  // Leave headroom at both endpoints for roundoff and small cancellation residuals.
  return lower < -114 || upper > 123;
}
`;function ue(e,t){let{id:n,weights:r,transposed:i,rowCount:a,tileCount:o,constants:s,probeTotal:c,batches:l}=t,{batchProbeCount:u,blockStride:d}=l,f=F,p=Math.ceil(o/f),m=L(a,o,c,u),h=t=>g(e,`${n}-${t.toLowerCase().replaceAll(` `,`-`)}`,`float32`,m[t]),_=h(`Gram probe vectors`),y=h(`Gram probe partials`),x=p>1?h(`Gram probe groups`):void 0,S=h(`Gram probe dots`),C=e=>[{name:`offsets`,view:e.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:e.neighbors,type:`u32`,access:`read`},{name:`weights`,view:e.weights,type:`f32`,access:`read`}],w=(e,t,n)=>({name:e,view:t,type:`f32`,access:n}),T=(r,i,a,o,c,l=``)=>v(e,{id:`${n}-${r}-${i}`,operation:`GPUSpatialWeightsTraces`,variant:r,invocationCount:a,workgroupSize:64,bindings:[...o,{name:`gramProtection`,view:t.gramProtection,type:`u32`,access:`read`}],declarations:`${s}\n${se}\n${l}`,body:`if (gramProtection[gramProtectionOffset] == 0u) { return; }\n${c}`});return{dots:S,getBatchNodes(n){let a={name:`batchInformation`,view:l.getBatchInformation(n),type:`u32`,access:`read`},s=b(e,S,4*n*d,4*u),c=(e,t,r)=>{let i=e||!x?o:p,s=e?p:1;return T(e?`gram-probe-groups`:`gram-probe-merge`,n,2*u*s,[w(`items`,t,`read`),w(`totals`,r,`read_write`),a],`let probe = index / ${2*s}u;
  if (probe >= batchInformation[batchInformationOffset + 1u]) { return; }
  let moment = index % 2u;
  let firstItem = ${e?`((index / 2u) % ${p}u) * ${f}u`:`0u`};
  let lastItem = min(firstItem + ${f}u, ${i}u);
  ${ce(`lastItem - firstItem`,I(`items`,`(probe * ${i}u + firstItem + gramItem) * 2u + moment`))}
  totals[totalsOffset + index * 2u] = gramSum.x;
  totals[totalsOffset + index * 2u + 1u] = gramSum.y;`)},m=e=>T(e?`gram-probe-cubic`:`gram-probe-moments`,n,u*o,[...C(e?r:i),w(`gramVector`,_,`read`),w(`gramTiles`,y,`read_write`),a],`let probe = index / TILE_COUNT;
  if (probe >= batchInformation[batchInformationOffset + 1u]) { return; }
  let firstRow = (index % TILE_COUNT) * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROWS);
  let base = probe * ROWS;
  var moment = vec2<f32>(0.0);
  for (var row = firstRow; row < lastRow; row++) {
    var sum = vec2<f32>(0.0);
    for (var slot = offsets[offsetsOffset + row]; slot < offsets[offsetsOffset + row + 1u]; slot++) {
      let neighbor = neighbors[neighborsOffset + slot];
      if (neighbor >= ROWS) { continue; }
      let weight = getGramParts(weights[weightsOffset + slot]);
      sum = addGram(sum, multiplyGram(weight, ${I(`gramVector`,`base + neighbor`)}));
    }
    moment = addGram(moment, multiplyGram(sum, ${e?I(`gramVector`,`base + row`):`sum`}));
  }
  let destination = gramTilesOffset + index * 4u + ${e?`0u`:`2u`};
  gramTiles[destination] = moment.x;
  gramTiles[destination + 1u] = moment.y;`);return[T(`gram-probe-vector`,n,u*o,[...C(r),w(`gramVector`,_,`read_write`),a],`let probe = index / TILE_COUNT;
  if (probe >= batchInformation[batchInformationOffset + 1u]) { return; }
  let globalProbe = batchInformation[batchInformationOffset] + probe;
  let probeSeed = batchInformation[batchInformationOffset + 2u];
  let firstRow = (index % TILE_COUNT) * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROWS);
  for (var row = firstRow; row < lastRow; row++) {
    var sum = vec2<f32>(0.0);
    for (var slot = offsets[offsetsOffset + row]; slot < offsets[offsetsOffset + row + 1u]; slot++) {
      let neighbor = neighbors[neighborsOffset + slot];
      if (neighbor >= ROWS) { continue; }
      let weight = getGramParts(weights[weightsOffset + slot]);
      let sign = getProbeValue(probeSeed, globalProbe, neighbor);
      sum = addGram(sum, vec2<f32>(weight.x * sign, weight.y));
    }
    let base = gramVectorOffset + (probe * ROWS + row) * 2u;
    gramVector[base] = sum.x;
    gramVector[base + 1u] = sum.y;
  }`,t.probeDeclarations),m(!0),m(!1),...x?[c(!0,y,x),c(!1,x,s)]:[c(!1,y,s)]]}}}var z=128;function B(e){let t=A(e.weights).length,n=Number(e.tileCount>F),r=1+n,i=e.includeGram?Math.max(e.maximumPower,2):e.maximumPower,a=Math.ceil(e.probeTotal/e.batchProbeCount),o=u(e.weights);return t*(2+e.maximumPower)+2*r+1+a*(i*t+(e.stochastic?i*r:0)+(e.includeGram?1+2*r:0))+1+(e.includeGram?513+n:0)+Number(!!e.approximation)+(o?o+8:0)}function V(e){let t=A(e.weights).length,n=Math.min(e.probeTotal,Math.max(1,Math.floor(x/e.rowCount))),r=Math.ceil(e.probeTotal/n),i=u(e.weights);return B({...e,tileCount:e.traceTileCount,batchProbeCount:n})+z+t*(e.kind===`lag`?e.maximumPower+1:7)+r*(e.maximumPower*t+1+Number(e.tileCount>F))+(i?i+16:0)}function H(e){let t=A(e.weights).length,n=u(e.weights),r=z+6*t+(n?n+16:0);if(e.homoskedastic){let t=(e.traceMode??(e.rowCount<=4096?`exact`:`stochastic`))===`stochastic`,n=t?e.traceProbeCount??64:e.rowCount;r+=B({weights:e.weights,tileCount:M(e.weights,Math.max(32,Math.ceil(e.rowCount/1024))).tileCount,maximumPower:2,probeTotal:n,batchProbeCount:Math.min(n,Math.max(1,Math.floor(x/e.rowCount))),stochastic:t,includeGram:!0,approximation:!0})}return r}var de=`GPUSpatialWeightsTraces`,U=64,W=32,G=1024;function K(e,t,n){if(n&&(O(n,[`uint32`],`${e} ${t}`),n.length<1))throw Error(`${e} ${t} must hold 1 uint32`)}var fe=class{static get routes(){return n}static getExecutionPlan(e,t){return pe(e,t)}id;props;rowCount;mode;probeTotal;batchProbeCount;tileRowCount;tileCount;includeGramTraces;estimatedCommandNodeCount;constructor(e){e=l(e,[`id`,`weights`,`maximumPower`,`mode`,`probeCount`,`parameters`,`includeGramTraces`,`tileRowCount`,`probeBatchSize`,`output`],[`powerTraces`,`powerSums`,`powerTraceStandardErrors`,`gramTraces`,`infinityNorm`,`status`],`spatial-weights-traces`,[`approximation`]);let t=e.id??`spatial-weights-traces`;this.id=t,this.props=e;let{output:n,maximumPower:i}=e,a=ne(t,e.weights);if(D(t,`maximumPower`,i,1,256),e.mode!==void 0&&e.mode!==`exact`&&e.mode!==`stochastic`)throw Error(`${t} mode must be 'exact' or 'stochastic'`);let o=pe(e),s=o.route;if(s===`exact`&&a>16384)throw Error(`${t} exact mode supports at most ${y} rows; use mode 'stochastic'`);let u=e.probeCount??64;if(K(t,`parameters`,e.parameters),e.tileRowCount!==void 0&&D(t,`tileRowCount`,e.tileRowCount),O(n.powerTraces,[`float32`],`${t} output.powerTraces`),n.powerTraces.length<i)throw Error(`${t} output.powerTraces must hold maximumPower float32 values`);if(n.powerTraceStandardErrors&&(O(n.powerTraceStandardErrors,[`float32`],`${t} output.powerTraceStandardErrors`),n.powerTraceStandardErrors.length<i))throw Error(`${t} output.powerTraceStandardErrors must hold maximumPower float32 values`);if(O(n.powerSums,[`float32`],`${t} output.powerSums`),n.powerSums.length<i)throw Error(`${t} output.powerSums must hold maximumPower float32 values`);let d=e.includeGramTraces??n.gramTraces!==void 0;if(d!==(n.gramTraces!==void 0))throw Error(`${t} output.gramTraces is required exactly when includeGramTraces is true`);if(n.gramTraces&&(O(n.gramTraces,[`float32`],`${t} output.gramTraces`),n.gramTraces.length<4))throw Error(`${t} output.gramTraces must hold 4 float32 values`);if(n.infinityNorm&&(O(n.infinityNorm,[`float32`],`${t} output.infinityNorm`),n.infinityNorm.length<1))throw Error(`${t} output.infinityNorm must hold one float32 value`);if(n.status?.approximation&&(O(n.status.approximation,[`uint32`],`${t} output.status.approximation`),n.status.approximation.length<1))throw Error(`${t} output.status.approximation must hold one uint32 row`);if(this.rowCount=a,this.mode=s,this.includeGramTraces=d,this.probeTotal=s===`exact`?a:u,e.probeBatchSize!==void 0&&D(t,`probeBatchSize`,e.probeBatchSize),this.batchProbeCount=Math.min(this.probeTotal,e.probeBatchSize??1/0,Math.max(1,Math.floor(x/a))),this.tileRowCount=e.tileRowCount??Math.max(W,Math.ceil(a/G)),this.tileCount=M(e.weights,this.tileRowCount).tileCount,E(t,`tileCount`,this.tileCount,N),this.estimatedCommandNodeCount=o.estimatedCommandNodeCount,k(t,this.estimatedCommandNodeCount),r(t,o),d&&j(e.weights))throw Error(`${t} Gram traces need whole weights`);c(this.id,{...n,status:void 0,approximation:n.status?.approximation},[{read:[`infinityNorm`],write:[`powerTraces`,`powerTraceStandardErrors`,`gramTraces`]}]),ee(t,[n.powerTraces,n.powerTraceStandardErrors,n.powerSums,n.gramTraces,n.status?.approximation,n.infinityNorm],[...Object.values(f(e.weights)),e.parameters])}getCommandNodes(e){r(this.id,pe(this.props,e.device.limits));let{id:n,props:i,rowCount:a,probeTotal:o,batchProbeCount:s,tileRowCount:c,tileCount:l}=this,{weights:u,output:y,maximumPower:x}=i,E=this.mode===`stochastic`,D=this.includeGramTraces;h(e,n,{...f(u),...y,approximation:y.status?.approximation,status:void 0,parameters:i.parameters}),t(e.device,n,m({rowCount:a,edgeCount:p(u),maximumPower:x,tileCount:l,mode:this.mode,probeCount:i.probeCount,probeBatchSize:i.probeBatchSize,includeGram:D})),T(n,e,[...Object.values(f(u)),y.powerTraces,y.powerTraceStandardErrors,y.powerSums,y.gramTraces,y.status?.approximation,y.infinityNorm,i.parameters]);let O=D?Math.max(x,2):x,k=O,ee=k,ne=k+1,A=k+(D?2:0),j=C(e,n,de,o,s,i.parameters),N=w(l),P=(t,r)=>g(e,`${n}-${t}`,`float32`,r),F=`const ROWS: u32 = ${a}u;
const TILE_ROWS: u32 = ${c}u;
const TILE_COUNT: u32 = ${l}u;
const PROBE_TOTAL: u32 = ${o}u;`,L=(e,t,n)=>({name:e,view:t,type:`f32`,access:n}),R=(e,t,n)=>({name:e,view:t,type:`u32`,access:n}),z=(t,r,i,a,o,s,c)=>v(e,{id:`${n}-${t}`,operation:de,variant:t.replace(/-\d+(-\d+)?$/,``),bindings:r,invocationCount:i,declarations:a,body:o,...s?{constants:s}:{},...c?{workgroupSize:c}:{}}),B=(e,t)=>[R(e?`${e}Offsets`:`offsets`,t.offsets,`read`),R(e?`${e}Neighbors`:`neighbors`,t.neighbors,`read`),L(e?`${e}Weights`:`weights`,t.weights,`read`)],V=(e,t,n,r)=>ae({count:r,term:`${e}[${e}Offset + ${t} + sumItem * ${n}]`}),H=(t,r,i,a,o,s,c,u)=>oe(e,{id:`${n}-${t}`,operation:de,variant:t.replace(/-\d+(-\d+)?$/,``),bindings:r,invocationCount:i,declarations:a,body:o,...u?{workgroupSize:u}:{}},{tileCount:l,partials:s,strideConstants:c}),W=[],{dispatches:G}=M(u,c),K=u,fe=D?B(``,K):[],me=y.infinityNorm??P(`infinity-norm`,1),q=D?3:1,he=P(`norm-partial`,l*q),J=D?g(e,`${n}-gram-protection`,`uint32`,1):void 0,ge=G.map(e=>P(`scaled-weights${e.idSuffix}`,e.weights.weights.length));W.push(...G.map(e=>z(`norm-tiles${e.idSuffix}`,[...B(``,e.weights),L(`normPartial`,he,`read_write`)],e.chunkTileCount,`${F}${e.tileConstantsWGSL?`\n${e.tileConstantsWGSL}`:``}`,ie(n,e,({getRowOffset:e,firstRow:t,lastRow:n,partialTile:r})=>`let firstRow = ${t};
  let lastRow = ${n};
  var largest = 0.0;${D?`
  var inverseMinimum = 0.0;
  var maximum = 0.0;`:``}
  for (var row = firstRow; row < lastRow; row++) {
    var sum = 0.0;
    for (var slot = ${e(`row`)}; slot < ${e(`row`,1)}; slot++) {
      if (neighbors[neighborsOffset + slot] >= ROWS) {
        continue;
      }
      sum += abs(weights[weightsOffset + slot]);${D?`
      let magnitude = bitcast<u32>(weights[weightsOffset + slot]) & 0x7fffffffu;
      if (magnitude != 0u) {
        let exponent = magnitude >> 23u;
        inverseMinimum = max(inverseMinimum, f32(256u - exponent));
        maximum = max(maximum, f32(exponent));
      }`:``}
    }
    largest = max(largest, sum);
  }
  normPartial[normPartialOffset + ${r} * ${q}u] = largest;${D?`
  normPartial[normPartialOffset + ${r} * 3u + 1u] = inverseMinimum;
  normPartial[normPartialOffset + ${r} * 3u + 2u] = maximum;`:``}`),void 0,U)),...H(`norm-merge`,[L(`normPartial`,he,`read`),L(`infinityNorm`,me,`read_write`),...J?[R(`gramProtection`,J,`read_write`)]:[]],1,`${F}${J?le:``}`,`var largest = 0.0;${J?`
  var inverseMinimum = 0.0;
  var maximum = 0.0;`:``}
  for (var tile = 0u; tile < TILE_COUNT; tile++) {
    largest = max(largest, normPartial[normPartialOffset + tile * ${q}u]);${J?`
    inverseMinimum = max(inverseMinimum, normPartial[normPartialOffset + tile * 3u + 1u]);
    maximum = max(maximum, normPartial[normPartialOffset + tile * 3u + 2u]);`:``}
  }
  // An empty or non-finite W scales by 1 (non-finite weights then propagate through the chains).
  let largestBits = bitcast<u32>(largest);
  infinityNorm[infinityNormOffset] = select(1.0, largest, largestBits > 0u && largestBits < 0x7f800000u);${J?`
  gramProtection[gramProtectionOffset] = select(0u, 1u, needsProtectedGram(
    largestBits, inverseMinimum, maximum, ${Math.ceil(Math.log2(Math.max(1,K.weights.length)))},
    ${Math.ceil(Math.log2(a))}, ${Math.ceil(Math.log2(o))}
  ));`:``}`,[{name:`normPartial`,termCount:q,maxima:D?{0:0,1:0,2:0}:{0:0}}]),...G.map((e,t)=>z(`scale-weights${e.idSuffix}`,[L(`weights`,e.weights.weights,`read`),L(`infinityNorm`,me,`read`),L(`scaledWeights`,ge[t],`read_write`)],e.weights.weights.length,``,`let weight = weights[weightsOffset + index];
  let norm = infinityNorm[infinityNormOffset];
  let normBits = bitcast<u32>(norm);
  var scaledWeight = weight;
  if (normBits < 0x7e800000u) {
    scaledWeight = weight / norm;
  } else {
    // At norm >= 2^126 Metal can flush its reciprocal. Decrement both exponents
    // by three so the reciprocal of the rebased norm stays normal.
    let weightBits = bitcast<u32>(weight);
    let magnitude = weightBits & 0x7fffffffu;
    if (magnitude < 0x02000000u) {
      // This quotient is below the smallest subnormal even before rounding.
      scaledWeight = bitcast<f32>(weightBits & 0x80000000u);
    } else if (magnitude < 0x7f800000u) {
      let exponentDecrement = 3u << 23u;
      scaledWeight = bitcast<f32>(weightBits - exponentDecrement) /
        bitcast<f32>(normBits - exponentDecrement);
    }
  }
  scaledWeights[scaledWeightsOffset + index] = scaledWeight;`)));let _e=e=>B(``,{offsets:G[e].weights.offsets,neighbors:G[e].weights.neighbors,weights:ge[e]}),ve=P(`sums-partial`,x*N),ye=[P(`ones-a`,a),P(`ones-b`,a)];for(let t=1;t<=x;t++){let r=ye[(t-2+2)%2],i=ye[(t-1)%2],a=t===1;W.push(...G.map((o,s)=>z(`${a?`sums-step-first`:`sums-step-${t}`}${o.idSuffix}`,[..._e(s),...a?[]:[L(`vectorIn`,r,`read`)],L(`vectorOut`,i,`read_write`),L(`sumsPartial`,b(e,ve,(t-1)*N,l),`read_write`)],o.chunkTileCount,`${F}${o.tileConstantsWGSL?`\n${o.tileConstantsWGSL}`:``}`,ie(n,o,({getRowOffset:e,firstRow:t,lastRow:n,partialTile:r})=>`let firstRow = ${t};
  let lastRow = ${n};
  var tileSum = 0.0;
  for (var row = firstRow; row < lastRow; row++) {
    var sum = 0.0;
    for (var slot = ${e(`row`)}; slot < ${e(`row`,1)}; slot++) {
      let neighbor = neighbors[neighborsOffset + slot];
      if (neighbor >= ROWS) {
        continue;
      }
      sum += weights[weightsOffset + slot] * ${a?`1.0`:`vectorIn[vectorInOffset + neighbor]`};
    }
    vectorOut[vectorOutOffset + row] = sum;
    tileSum += sum;
  }
  sumsPartial[sumsPartialOffset + ${r}] = tileSum;`),void 0,U)))}W.push(...H(`sums-merge`,[L(`sumsPartial`,ve,`read`),L(`powerSums`,y.powerSums,`read_write`)],x,`${F}
const SUMS_STRIDE: u32 = ${N}u;`,`${V(`sumsPartial`,`index * SUMS_STRIDE`,`1u`,`TILE_COUNT`)}
  powerSums[powerSumsOffset + index] = sum;`,[{name:`sumsPartial`,termCount:x,blockWidth:1,blockStride:N}],[`SUMS_STRIDE`]));let Y,X=D?P(`gram-partial`,l*2):void 0;D&&X&&(Y={offsets:g(e,`${n}-transpose-offsets`,`uint32`,a+1),neighbors:g(e,`${n}-transpose-neighbors`,`uint32`,K.neighbors.length),weights:P(`transpose-weights`,K.neighbors.length)},W.push(...new te({id:`${n}-transpose`,weights:{offsets:K.offsets,neighbors:K.neighbors,weights:K.weights},output:Y}).getCommandNodes(e)),W.push(z(`gram-moments-tiles`,[...fe,...B(`transposed`,Y),L(`gramPartial`,X,`read_write`)],l,F,`let firstRow = index * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROWS);
  var squareSum = 0.0;
  var columnSquareSum = 0.0;
  for (var row = firstRow; row < lastRow; row++) {
    for (var slot = offsets[offsetsOffset + row]; slot < offsets[offsetsOffset + row + 1u]; slot++) {
      if (neighbors[neighborsOffset + slot] >= ROWS) {
        continue;
      }
      let weight = weights[weightsOffset + slot];
      squareSum += weight * weight;
    }
    var columnSquares = 0.0;
    for (var slot = transposedOffsets[transposedOffsetsOffset + row]; slot < transposedOffsets[transposedOffsetsOffset + row + 1u]; slot++) {
      if (transposedNeighbors[transposedNeighborsOffset + slot] >= ROWS) {
        continue;
      }
      let weight = transposedWeights[transposedWeightsOffset + slot];
      columnSquares += weight * weight;
    }
    columnSquareSum += columnSquares * columnSquares;
  }
  gramPartial[gramPartialOffset + index * 2u] = squareSum;
  gramPartial[gramPartialOffset + index * 2u + 1u] = columnSquareSum;`,void 0,U)));let Z=j.batchCount*j.blockStride,be=P(`dots`,A*Z),xe=(t,n)=>j.getBlock(b(e,be,t*Z,Z),n),Se=E?P(`partial-power`,s*l):void 0,Q=D?P(`partial-gram`,s*l):void 0,Ce=[P(`scratch-a`,s*a),P(`scratch-b`,s*a)];W.push(j.node);let we=S(E),$=Y&&J?ue(e,{id:n,weights:K,transposed:Y,rowCount:a,tileCount:l,constants:F,probeTotal:o,batches:j,probeDeclarations:we,gramProtection:J}):void 0,Te=(e,t,n,r)=>H(e,[L(`partial`,n,`read`),L(`dots`,xe(r,t),`read_write`),R(`batchInformation`,j.getBatchInformation(t),`read`)],s,F,`if (index >= batchInformation[batchInformationOffset + 1u]) {
    return;
  }
  ${V(`partial`,`index * TILE_COUNT`,`1u`,`TILE_COUNT`)}
  dots[dotsOffset + index] = sum;`,[{name:`partial`,termCount:s,blockWidth:1}],void 0,U);for(let e=0;e<j.batchCount;e++){let t=R(`batchInformation`,j.getBatchInformation(e),`read`);for(let r=1;r<=O;r++){let i=r===1,a=D&&r===2,o=E&&r<=x,c=o||a,u=Ce[(r-1)%2],d=Ce[(r-2+2)%2],f=!E&&r<=x,p=`${i?`first`:`next`}${a?`-gram`:``}${c?`-dot`:``}${f?`-diagonal`:``}`,m=n=>[..._e(n),...i?[]:[L(`vectorIn`,d,`read`)],L(`vectorOut`,u,`read_write`),...o?[L(`partialPower`,Se,`read_write`)]:[],...a?[L(`partialGram`,Q,`read_write`)]:[],...f?[L(`dots`,xe(r-1,e),`read_write`)]:[],t],h=i?`getProbeValue(probeSeed, globalProbe, neighbor)`:`vectorIn[vectorInOffset + base + neighbor]`;W.push(...G.map((t,i)=>z(`step-${p}-${e}-${r}${t.idSuffix}`,m(i),s*t.chunkTileCount,`${F}${t.tileConstantsWGSL?`\n${t.tileConstantsWGSL}`:``}
${we}`,re(n,t,({getRowOffset:e,probe:t,tile:n,firstRow:r,lastRow:i,partialTile:s})=>`let probe = ${t};
  if (probe >= batchInformation[batchInformationOffset + 1u]) {
    return;
  }
  let tile = ${n};
  let globalProbe = batchInformation[batchInformationOffset] + probe;
  let probeSeed = batchInformation[batchInformationOffset + 2u];
  let base = probe * ROWS;
  let firstRow = ${r};
  let lastRow = ${i};
  var powerDot = 0.0;
  var gramDot = 0.0;
  for (var row = firstRow; row < lastRow; row++) {
    var sum = 0.0;
    for (var slot = ${e(`row`)}; slot < ${e(`row`,1)}; slot++) {
      let neighbor = neighbors[neighborsOffset + slot];
      if (neighbor >= ROWS) {
        continue;
      }
      sum += weights[weightsOffset + slot] * ${h};
    }
    vectorOut[vectorOutOffset + base + row] = sum;
${f?`    if (row == globalProbe) {
      dots[dotsOffset + probe] = sum;
    }
`:``}${o?`    powerDot += getProbeValue(probeSeed, globalProbe, row) * sum;
`:``}${a?`    gramDot += vectorIn[vectorInOffset + base + row] * sum;
`:``}  }
${o?`  partialPower[partialPowerOffset + probe * TILE_COUNT + ${s}] = powerDot;\n`:``}${a?`  partialGram[partialGramOffset + probe * TILE_COUNT + ${s}] = gramDot;\n`:``}  _ = powerDot;
  _ = gramDot;`),void 0,U))),o&&W.push(...Te(`probe-merge-${e}-${r}`,e,Se,r-1)),a&&W.push(...Te(`probe-merge-pair-${e}`,e,Q,ee)),a&&Y&&J&&(W.push(z(`gram-square-${e}`,[...B(`transposed`,Y),L(`vectorIn`,d,`read`),L(`partialGram`,Q,`read_write`),R(`gramProtection`,J,`read`),t],s*l,F,`let probe = index / TILE_COUNT;
  if (probe >= batchInformation[batchInformationOffset + 1u]) {
    return;
  }
  let tile = index % TILE_COUNT;
  if (gramProtection[gramProtectionOffset] != 0u) {
    partialGram[partialGramOffset + probe * TILE_COUNT + tile] = 0.0;
    return;
  }
  let base = probe * ROWS;
  let firstRow = tile * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROWS);
  var squareSum = 0.0;
  for (var row = firstRow; row < lastRow; row++) {
    var sum = 0.0;
    for (var slot = transposedOffsets[transposedOffsetsOffset + row]; slot < transposedOffsets[transposedOffsetsOffset + row + 1u]; slot++) {
      let neighbor = transposedNeighbors[transposedNeighborsOffset + slot];
      if (neighbor >= ROWS) {
        continue;
      }
      sum += transposedWeights[transposedWeightsOffset + slot] * vectorIn[vectorInOffset + base + neighbor];
    }
    squareSum += sum * sum;
  }
  partialGram[partialGramOffset + probe * TILE_COUNT + tile] = squareSum;`,void 0,U)),W.push(...Te(`probe-merge-square-${e}`,e,Q,ne)))}$&&W.push(...$.getBatchNodes(e))}let Ee=[L(`dots`,be,`read`),...D?[L(`infinityNorm`,me,`read`)]:[],...$&&J?[R(`gramProtection`,J,`read`),L(`gramDots`,$.dots,`read`)]:[],...X?[L(`gramPartial`,X,`read`)]:[],L(`powerTraces`,y.powerTraces,`read_write`),...y.powerTraceStandardErrors?[L(`powerTraceStandardErrors`,y.powerTraceStandardErrors,`read_write`)]:[],...y.gramTraces?[L(`gramTraces`,y.gramTraces,`read_write`)]:[]],De=E?`1.0 / f32(PROBE_TOTAL)`:`1.0`;return W.push(...H(`final-merge`,Ee,A+(D?2:0),`${F}${y.powerTraceStandardErrors?`\n${_}`:``}
const POWER_COUNT: u32 = ${x}u;
const DOT_ROWS: u32 = ${A}u;
const POWER_ROWS: u32 = ${k}u;
${$?se:``}`,`${$?`if (index >= POWER_ROWS && index < DOT_ROWS && gramProtection[gramProtectionOffset] != 0u) {
    let moment = index - POWER_ROWS;
    ${ce(`PROBE_TOTAL`,I(`gramDots`,`2u * ((gramItem / ${s}u) * ${j.blockStride}u + gramItem % ${s}u) + moment`))}
    gramTraces[gramTracesOffset + 1u + moment] = publishGram(gramSum, ${E?`f32(PROBE_TOTAL)`:`1.0`});
    return;
  }
  `:``}if (index < DOT_ROWS) {
    ${j.getSumWGSL(`dots`,`sum`,`index * ${Z}u`)}
    let value = sum * ${De};
    if (index < POWER_COUNT) {
      powerTraces[powerTracesOffset + index] = value;${y.powerTraceStandardErrors?E?`
      // Two-pass sample variance of the per-probe dots; a single probe has no estimate (NaN).
      ${j.getCenteredSquareSumWGSL(`dots`,`sum / f32(PROBE_TOTAL)`,`squareSum`,`index * ${Z}u`)}
      let variance = squareSum / max(f32(PROBE_TOTAL) - 1.0, 1.0);
      powerTraceStandardErrors[powerTraceStandardErrorsOffset + index] = select(
        sqrt(variance / f32(PROBE_TOTAL)),
        getNaN(),
        PROBE_TOTAL < 2u
      );`:`
      powerTraceStandardErrors[powerTraceStandardErrorsOffset + index] = 0.0;`:``}
    }${D?`
    if (index >= POWER_ROWS) {
      // The chains hold W / s: tr(W'W W) = s^3 E[v1' v2] and tr((W'W)^2) = s^2 E[|W' v1|^2].
      let norm = infinityNorm[infinityNormOffset];
      gramTraces[gramTracesOffset + 1u + index - POWER_ROWS] =
        value * select(norm * norm * norm, norm * norm, index > POWER_ROWS);
    }`:``}
  }${D?`
  if (index >= DOT_ROWS) {
    let slot = index - DOT_ROWS;
    ${V(`gramPartial`,`slot`,`2u`,`TILE_COUNT`)}
    gramTraces[gramTracesOffset + select(0u, 3u, slot == 1u)] = sum;
  }`:``}`,D?[{name:`gramPartial`,termCount:2}]:[])),y.status?.approximation&&W.push(z(`approximation`,[R(`approximation`,y.status.approximation,`read_write`)],1,``,`approximation[approximationOffset] = ${E?`1u`:`0u`};`)),[...W,...d(e,n,i.weights,i.output,void 0,{powerTraces:x,powerTraceStandardErrors:x,powerSums:x,gramTraces:4,infinityNorm:1})]}};function pe(t,r){let c=t.id??`spatial-weights-traces`;D(c,`probeCount`,t.probeCount??64);let l=ne(c,t.weights);e(c,t.mode===void 0||[`exact`,`stochastic`].includes(t.mode),`mode must be exact or stochastic; received ${t.mode}`);let u=t.mode??(l<=4096?`exact`:`stochastic`),d=u===`exact`?l:t.probeCount??64,h=Math.min(d,t.probeBatchSize??1/0,Math.max(1,Math.floor(x/l))),g=t.tileRowCount??Math.max(W,Math.ceil(l/G));D(c,`tileRowCount`,g),D(c,`probeTotal`,d),D(c,`batchProbeCount`,h);let _=M(t.weights,g).tileCount,v=t.includeGramTraces??t.output.gramTraces!==void 0,b=n[0],S=[s(b,l),s({...b,name:`maximumPower`,kind:`hard-limit`,quantity:`maximumPower`,unit:`elements`,maximum:256,minimum:1,appliesWhen:`all routes`},t.maximumPower),s({...b,name:`tile-count`,kind:`hard-limit`,quantity:`total chunk-local tiles`,unit:`elements`,maximum:N,appliesWhen:`tiles never span chunks`},_),s({...b,name:`Gram-whole-weights`,kind:`hard-limit`,quantity:`chunked Gram request`,unit:`elements`,maximum:0,appliesWhen:`includeGramTraces`},Number(v&&j(t.weights)))];S.push(o(b,`output.gramTraces is required exactly when includeGramTraces is true`,v===!!t.output.gramTraces));for(let[e,n,r]of[[`parameters`,t.parameters,1],[`output.powerTraces`,t.output.powerTraces,t.maximumPower],[`output.powerSums`,t.output.powerSums,t.maximumPower],[`output.powerTraceStandardErrors`,t.output.powerTraceStandardErrors,t.maximumPower],[`output.gramTraces`,t.output.gramTraces,4],[`output.infinityNorm`,t.output.infinityNorm,1],[`output.status.approximation`,t.output.status?.approximation,1]])n&&S.push(s({...b,name:e,quantity:e,kind:`hard-limit`,unit:`rows`,scope:`output`,minimum:r,maximum:void 0,appliesWhen:`view supplied`},n.length));u===`exact`&&S.push(s({...b,name:`forced-exact-maximum`,kind:`hard-limit`,quantity:`rows for exact mode`,maximum:y,appliesWhen:`mode exact`},l));let C=B({weights:t.weights,tileCount:_,maximumPower:t.maximumPower,probeTotal:d,batchProbeCount:h,stochastic:u===`stochastic`,includeGram:v,approximation:!!t.output.status?.approximation})+(v?R(_,d,h):0),w=m({rowCount:l,edgeCount:p(t.weights),maximumPower:t.maximumPower,tileCount:_,mode:u,probeCount:t.probeCount,probeBatchSize:t.probeBatchSize,includeGram:v}),T=v?L(l,_,d,h):{},E=Object.fromEntries(Object.entries({...w,...T}).map(([e,t])=>[e,t*4]));for(let[e,n]of Object.entries({...f(t.weights),parameters:t.parameters,...t.output,status:void 0,approximation:t.output.status?.approximation}))n&&(E[e]=i(n));return{...a(u,S,C,E,r,b),tileRowCount:g,tileCount:_,probeTotal:d,batchProbeCount:h}}export{V as i,K as n,H as r,fe as t};