import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,i as n,n as r,r as i,t as a}from"./statistics-execution-plan-BM1u8G6R.js";import{t as o}from"./spatial-output-validation-j0DABPkV.js";import{d as s,n as c,r as l}from"./construction-snapshot-DoJVhTks.js";import{C as u,D as d,I as f,_ as p,j as m,l as h,v as g,w as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as v,t as y}from"./gpu-transition-matrix-KOQibJ4b.js";import{t as ee}from"./gpu-reduction-3lRYdrui.js";import{o as b,s as x}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as S,u as C}from"./wgsl-common-BKrfDSni.js";import{a as w}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as T}from"./gpu-sort-DJW-ayr2.js";import{n as E,r as D}from"./load-balanced-for-each-CnGbwNEl.js";import{t as O}from"./binary-search-wgsl-KqEjkes6.js";import{t as k}from"./gpu-scan-DYqXBYCv.js";function A(e,t){return t===`average`?2*e-1:e}function j(t,n){let{mode:r,tieOrder:i,missingPanel:a}=n;e(t,r===void 0||r===`full-rank`||r===`geographic-rank`,`mode must be full-rank or geographic-rank; received ${String(r)}`),e(t,i===void 0||i===`giddy`||i===`row-id`||i===`average`,`tieOrder must be giddy, row-id or average; received ${String(i)}`),e(t,i!==`average`||r!==`geographic-rank`,`tieOrder: 'average' requires mode: 'full-rank' because geographic-rank needs one occupant per rank`),e(t,a===void 0||a===`complete-case`||a===`interpolate`,`missingPanel must be complete-case or interpolate; received ${String(a)}`)}var M=[{name:`auto-pairwise-crossover`,kind:`auto-crossover`,quantity:`rowCount`,unit:`rows`,appliesWhen:`rankingMethod auto`,maximum:64,scope:`domain`,alternative:`rankingMethod: 'sorted' subject to dense bindings and the command-node budget`,accuracyImplications:`Both routes use the same rank encoding and exact integer transition counts for the selected policies.`,source:`modules/analysis/src/gpu-spatial-analysis/distribution-dynamics/gpu-rank-markov.ts`,planner:{package:`@luma-contributors/analysis/gpu-spatial-analysis`,exportName:`GPURankMarkov`}}],N=`GPURankMarkov`,P=256,F=16,I=5;function te(e,t){if(!t.steadyStates&&!t.stateSparsity)return{estimatedCommandNodeCount:0,bindings:{}};let n=e*4,r=n*Math.ceil(e/P);return{estimatedCommandNodeCount:F+(t.steadyStates?I*(e-1):0),bindings:{"diagnostic outgoing tiles":r,...t.stateSparsity?{"diagnostic sparsity flags":n}:{},...t.steadyStates?{"diagnostic chainWork: states * states * 4":e*n,"diagnostic incoming tiles":r,"diagnostic outgoing totals":n,"diagnostic escape probabilities":n,"diagnostic log weights":n}:{}}}}var L=`const LOG_ZERO: f32 = -1e30;

fn isLogZero(value: f32) -> bool {
  return value == LOG_ZERO;
}

fn addLogWeights(first: f32, second: f32) -> f32 {
  if (isLogZero(first)) { return second; }
  if (isLogZero(second)) { return first; }
  return max(first, second) + log(1.0 + exp(min(first, second) - max(first, second)));
}`;function R(e){return`var<workgroup> partials: array<f32, ${P}>;

fn reducePivot(value: f32, lane: u32) -> f32 {
  partials[lane] = value;
  workgroupBarrier();
  for (var stride = ${P/2}u; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      let first = partials[lane];
      let second = partials[lane + stride];
      partials[lane] = ${e};
    }
    workgroupBarrier();
  }
  return partials[0];
}`}function z(e,t,n,r){let{counts:i,stateSparsity:a,steadyStates:o,status:c}=r;if(!o&&!a)return[];let l=[],u=Math.ceil(n/P),d=`const STATE_COUNT: u32 = ${n}u;
const STATE_TILE_SIZE: u32 = ${P}u;
const STATE_TILE_COUNT: u32 = ${u}u;`,f=(n,r,i)=>s(e,`${t}-${n}`,r,i),p=(e,t,n=`read`,r=t.format===`float32`?`f32`:`u32`)=>({name:e,view:t,access:n,type:r}),m=(n,r,i,a,o={})=>l.push(x(e,{...o,id:o.id??`${t}-${n}`,operation:N,variant:n,invocationCount:r,bindings:i,declarations:`${d}\n${o.declarations??``}`,body:a})),h=f(`outgoing-tiles`,`uint32`,n*u),g=o?f(`incoming-tiles`,`uint32`,n*u):void 0,_=o?f(`outgoing-totals`,`uint32`,n):void 0,v=a?f(`sparsity-flags`,`uint32`,n):void 0,y=o?f(`control`,`uint32`,3):void 0;if(y&&m(`tiled-diagnostic-reset`,1,[p(`control`,y,`read_write`)],`control[controlOffset] = STATE_COUNT;
  control[controlOffset + 1u] = 0u;
  control[controlOffset + 2u] = STATE_COUNT;`),m(`tiled-diagnostic-totals`,n*u,[p(`counts`,i),p(`outgoingTiles`,h,`read_write`),...g?[p(`incomingTiles`,g,`read_write`)]:[]],`let state = index / STATE_TILE_COUNT;
  let tile = index % STATE_TILE_COUNT;
  var outgoing = 0u;
  ${g?`var incoming = 0u;`:``}
  for (var lane = 0u; lane < STATE_TILE_SIZE; lane++) {
    let other = tile * STATE_TILE_SIZE + lane;
    if (other < STATE_COUNT) {
      outgoing += counts[countsOffset + state * STATE_COUNT + other];
      ${g?`incoming |= counts[countsOffset + other * STATE_COUNT + state];`:``}
    }
  }
  outgoingTiles[outgoingTilesOffset + index] = outgoing;
  ${g?`incomingTiles[incomingTilesOffset + index] = incoming;`:``}`),m(`tiled-diagnostic-classify`,n,[p(`outgoingTiles`,h),..._?[p(`outgoingTotals`,_,`read_write`)]:[],...g?[p(`incomingTiles`,g)]:[],...y?[p(`control`,y,`read_write`,`atomic<u32>`)]:[],...v?[p(`sparsityFlags`,v,`read_write`)]:[]],`var outgoing = 0u;
  ${g?`var incoming = 0u;`:``}
  for (var tile = 0u; tile < STATE_TILE_COUNT; tile++) {
    let address = index * STATE_TILE_COUNT + tile;
    outgoing += outgoingTiles[outgoingTilesOffset + address];
    ${g?`incoming |= incomingTiles[incomingTilesOffset + address];`:``}
  }
  ${_?`outgoingTotals[outgoingTotalsOffset + index] = outgoing;`:``}
  ${y?`if (outgoing != 0u) {
    atomicMin(&control[controlOffset], index);
  } else if (incoming != 0u) {
    atomicOr(&control[controlOffset + 1u], 1u);
  }`:``}
  ${v?`// Each count is at most 65,535, so summing the two 16-bit fields cannot carry.
  sparsityFlags[sparsityFlagsOffset + index] =
    select(0u, 1u, outgoing > 0u && outgoing < 5u) |
    select(0u, 65536u, outgoing == 0u);`:``}`),a&&v){let n=f(`sparsity-total`,`uint32`,1);l.push(...new ee({id:`${t}-sparsity-sum`,input:v,output:n,operation:`sum`}).getCommandNodes(e)),m(`tiled-diagnostic-sparsity`,1,[p(`sparsityTotal`,n),p(`stateSparsity`,a,`read_write`)],`let counts = sparsityTotal[sparsityTotalOffset];
  stateSparsity[stateSparsityOffset] = counts & 0xffffu;
  stateSparsity[stateSparsityOffset + 1u] = counts >> 16u;`)}if(!o||!y||!_)return l;let w=f(`chain-work`,`float32`,n**2),T=f(`escapes`,`float32`,n),E=f(`log-weights`,`float32`,n),D=f(`log-total`,`float32`,1);m(`tiled-diagnostic-initialize-matrix`,n**2,[p(`counts`,i),p(`outgoingTotals`,_),p(`chainWork`,w,`read_write`)],`let outgoing = outgoingTotals[outgoingTotalsOffset + index / STATE_COUNT];
  chainWork[chainWorkOffset + index] = f32(counts[countsOffset + index]) / f32(max(outgoing, 1u));`);let O={workgroupSize:P,guardIndex:!1},k=b(e,{id:`${t}-reduction-gate`,operation:N,shapes:[[P,P]]}),A=(e,n,r)=>m(`tiled-diagnostic-prepare-${e}`,1,[p(`control`,y,`read_write`),p(`outgoingTotals`,_),k.binding,...r?[{...r.binding,name:`updateDispatch`}]:[]],`let pivot = control[controlOffset + 2u] ${e===`escape`?`- 1u`:`+ 1u`};
  control[controlOffset + 2u] = pivot;
  ${k.armWGSL}
  if (control[controlOffset + 1u] != 0u || pivot <= control[controlOffset] ||
      outgoingTotals[outgoingTotalsOffset + pivot] == 0u) {
    ${k.disarmWGSL}
  }
  ${r?`// The escape dispatch arms this separate gate only if the pivot has positive escape.
  updateDispatch[updateDispatchOffset] = 0u;
  updateDispatch[updateDispatchOffset + 1u] = 1u;
  updateDispatch[updateDispatchOffset + 2u] = 1u;`:``}`,{id:`${t}-prepare-${e}-${n}`}),j=new Map;for(let r=n-1;r>0;r--){let n=2**Math.ceil(Math.log2(r*r)),i=j.get(n);i||(i=b(e,{id:`${t}-update-gate-${n}`,operation:N,shapes:[[n,P]]}),j.set(n,i)),A(`escape`,r,i),m(`tiled-diagnostic-escape`,P,[p(`control`,y,`read_write`),p(`chainWork`,w),p(`escapes`,T,`read_write`),i.binding],`let pivot = control[controlOffset + 2u];
  var subtotal = 0.0;
  for (var tile = 0u; tile < STATE_TILE_COUNT; tile++) {
    let destination = tile * STATE_TILE_SIZE + localInvocationIndex;
    if (destination < pivot) {
      subtotal += chainWork[chainWorkOffset + pivot * STATE_COUNT + destination];
    }
  }
  let escape = reducePivot(subtotal, localInvocationIndex);
  if (localInvocationIndex == 0u) {
    // A subnormal escape can flush to zero in the subsequent f32 division.
    if (escape >= 0x1p-126f && isFiniteBits(escape)) {
      escapes[escapesOffset + pivot] = escape;
      ${i.armWGSL}
    } else {
      control[controlOffset + 1u] = 1u;
    }
  }`,{...O,...k.getGate(0),id:`${t}-escape-${r}`,declarations:`${C}
${R(`first + second`)}`}),m(`tiled-diagnostic-eliminate`,n,[p(`control`,y),p(`escapes`,T),p(`chainWork`,w,`read_write`)],`let pivot = control[controlOffset + 2u];
  if (index >= pivot * pivot) { return; }
  let origin = index / pivot;
  let destination = index % pivot;
  let address = chainWorkOffset + origin * STATE_COUNT + destination;
  let entry = chainWork[chainWorkOffset + origin * STATE_COUNT + pivot];
  // Normalize the pivot's exit row first. Its ratio is bounded, even for a tiny escape.
  let exitProbability = chainWork[chainWorkOffset + pivot * STATE_COUNT + destination] /
    escapes[escapesOffset + pivot];
  chainWork[address] += entry * exitProbability;`,{...i.getGate(0),id:`${t}-eliminate-${r}`,workgroupSize:P})}m(`tiled-diagnostic-initialize-weights`,n,[p(`control`,y,`read_write`),p(`logWeights`,E,`read_write`)],`let root = control[controlOffset];
  logWeights[logWeightsOffset + index] = select(LOG_ZERO, 0.0, index == root);
  if (index == 0u) {
    control[controlOffset + 2u] = 0u;
  }`,{declarations:L});for(let e=1;e<n;e++)A(`back-substitute`,e),m(`tiled-diagnostic-back-substitute`,P,[p(`control`,y,`read_write`),p(`chainWork`,w),p(`escapes`,T),p(`logWeights`,E,`read_write`)],`let pivot = control[controlOffset + 2u];
  var subtotal = LOG_ZERO;
  for (var tile = 0u; tile < STATE_TILE_COUNT; tile++) {
    let origin = tile * STATE_TILE_SIZE + localInvocationIndex;
    if (origin < pivot) {
      let entry = chainWork[chainWorkOffset + origin * STATE_COUNT + pivot];
      let weight = logWeights[logWeightsOffset + origin];
      if (entry > 0.0 && !isLogZero(weight)) {
        subtotal = addLogWeights(subtotal, weight + log(entry));
      }
    }
  }
  let weightedIncoming = reducePivot(subtotal, localInvocationIndex);
  if (localInvocationIndex == 0u) {
    // A zero incoming weight means the root cannot reach this state. Checking only the
    // descending escape sums would accept a chain that merely drains into the root.
    if (isLogZero(weightedIncoming)) {
      control[controlOffset + 1u] = 1u;
      return;
    }
    let logWeight = weightedIncoming - log(escapes[escapesOffset + pivot]);
    if (!isFiniteBits(logWeight)) {
      control[controlOffset + 1u] = 1u;
    } else {
      logWeights[logWeightsOffset + pivot] = logWeight;
    }
  }`,{...O,...k.getGate(0),id:`${t}-back-substitute-${e}`,declarations:`${C}
${L}
${R(`addLogWeights(first, second)`)}`});m(`tiled-diagnostic-prepare-normalize`,1,[p(`control`,y),p(`logTotal`,D,`read_write`),k.binding],`logTotal[logTotalOffset] = LOG_ZERO;
  ${k.armWGSL}
  if (control[controlOffset] == STATE_COUNT || control[controlOffset + 1u] != 0u) {
    ${k.disarmWGSL}
  }`,{declarations:L}),m(`tiled-diagnostic-normalize`,P,[p(`logWeights`,E),p(`logTotal`,D,`read_write`)],`var subtotal = LOG_ZERO;
  for (var tile = 0u; tile < STATE_TILE_COUNT; tile++) {
    let state = tile * STATE_TILE_SIZE + localInvocationIndex;
    if (state < STATE_COUNT) {
      subtotal = addLogWeights(subtotal, logWeights[logWeightsOffset + state]);
    }
  }
  let total = reducePivot(subtotal, localInvocationIndex);
  if (localInvocationIndex == 0u) { logTotal[logTotalOffset] = total; }`,{...O,...k.getGate(0),declarations:`${L}\n${R(`addLogWeights(first, second)`)}`});let M=c?.converged;return m(`tiled-diagnostic-publish`,n,[p(`control`,y),p(`logWeights`,E),p(`logTotal`,D),p(`steadyStates`,o,`read_write`),...M?[p(`converged`,M,`read_write`)]:[]],`let empty = control[controlOffset] == STATE_COUNT && control[controlOffset + 1u] == 0u;
  let total = logTotal[logTotalOffset];
  let solved = control[controlOffset + 1u] == 0u && !isLogZero(total) && isFiniteBits(total);
  var probability = getNaN();
  if (solved) {
    let weight = logWeights[logWeightsOffset + index];
    probability = 0.0;
    if (!isLogZero(weight)) { probability = exp(weight - total); }
  }
  steadyStates[steadyStatesOffset + index] = probability;
  ${M?`if (index == 0u) { converged[convergedOffset] = u32(empty || solved); }`:``}`,{declarations:`${S}\n${C}\n${L}`}),l}function B(e,t,n,r,i){let a=r.length,o=a/n.periodCount,c=n.tieOrder===`average`,l=s(e,`${t}-value-keys`,`uint32`,a),u=s(e,`${t}-indices`,`uint32`,a),d=s(e,`${t}-sorted-keys`,`uint32`,a),f=s(e,`${t}-by-value`,`uint32`,a),p=s(e,`${t}-period-keys`,`uint32`,a),m=s(e,`${t}-by-period`,`uint32`,a);return[x(e,{id:`${t}-rank-keys`,operation:`GPURankMarkov`,variant:`rank-keys`,invocationCount:a,bindings:[{name:`values`,view:r,type:`f32`,access:`read`},{name:`valid`,view:i,type:`u32`,access:`read`},{name:`keys`,view:l,type:`u32`,access:`read_write`},{name:`indices`,view:u,type:`u32`,access:`read_write`}],body:`let base = index / ${o}u * ${o}u;
let row = ${c||n.tieOrder===`row-id`?`index % ${o}u`:`${o-1}u - index % ${o}u`};
let value = values[valuesOffset + base + row];
// Pairwise comparisons treat -0 and +0 as equal: use one key for both.
let bits = select(bitcast<u32>(value), 0u, value == 0.0);
let ascending = select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
keys[keysOffset + index] = select(0xffffffffu, ~ascending, valid[validOffset + row] != 0u);
indices[indicesOffset + index] = base + row;`}),...new T({id:`${t}-value-sort`,keys:l,values:u,outputKeys:d,outputValues:f,algorithm:`radix`}).getCommandNodes(e),x(e,{id:`${t}-period-keys`,operation:`GPURankMarkov`,variant:`period-keys`,invocationCount:a,bindings:[{name:`indices`,view:f,type:`u32`,access:`read`},{name:`keys`,view:p,type:`u32`,access:`read_write`}],body:`keys[keysOffset + index] = indices[indicesOffset + index] / ${o}u;`}),...new T({id:`${t}-period-sort`,keys:p,values:f,outputKeys:d,outputValues:m,algorithm:`radix`,keyBits:Math.max(1,Math.ceil(Math.log2(n.periodCount)))}).getCommandNodes(e),...c?[x(e,{id:`${t}-rank-gather-keys`,operation:`GPURankMarkov`,variant:`rank-gather-keys`,invocationCount:a,bindings:[{name:`indices`,view:m,type:`u32`,access:`read`},{name:`keys`,view:l,type:`u32`,access:`read`},{name:`valueKeys`,view:p,type:`u32`,access:`read_write`}],body:`valueKeys[valueKeysOffset + index] = keys[keysOffset + indices[indicesOffset + index]];`})]:[],x(e,{id:`${t}-rank-scatter`,operation:`GPURankMarkov`,variant:`rank-scatter`,invocationCount:a,bindings:[{name:`indices`,view:m,type:`u32`,access:`read`},c?{name:`valueKeys`,view:p,type:`u32`,access:`read`}:{name:`valid`,view:i,type:`u32`,access:`read`},{name:`ranks`,view:n.output.ranks,type:`u32`,access:`read_write`}],...c?{declarations:O(`valueKeys`)}:{},body:c?`let original = indices[indicesOffset + index];
let key = valueKeys[valueKeysOffset + index];
var rank = 0xffffffffu;
if (key != 0xffffffffu) {
  let base = index - index % ${o}u;
  let first = lowerBoundValueKeys(base, index + 1u, key) - base;
  let last = upperBoundValueKeys(index, base + ${o}u, key) - base - 1u;
  rank = first + last;
}
ranks[ranksOffset + original] = rank;`:`let original = indices[indicesOffset + index];
ranks[ranksOffset + original] = select(0xffffffffu, index % ${o}u, valid[validOffset + original % ${o}u] != 0u);`})]}function V(e,t,n){if(!n.output.mobility)return[];let r=n.values.length/n.periodCount,i=A(r,n.tieOrder),a=n.periodCount-1,o=s(e,`${t}-mobility-offsets`,`uint32`,a+1),c=s(e,`${t}-mobility-totals`,`uint32`,a*2);return[x(e,{id:`${t}-mobility-offsets`,operation:`GPURankMarkov`,variant:`mobility-offsets`,invocationCount:a+1,bindings:[{name:`offsets`,view:o,type:`u32`,access:`read_write`}],body:`offsets[offsetsOffset + index] = index * ${r}u;`}),...E(e,{id:`${t}-mobility-reduce`,operation:`GPURankMarkov`,offsets:o,itemCapacity:r*a,accumulatorType:`vec2<u32>`,output:c,bindings:[{name:`ranks`,view:n.output.ranks,type:`u32`,access:`read`}],declarations:`fn getLoadBalancedContribution(period: u32, item: u32, lane: u32) -> vec2<u32> {
  let first = ranks[ranksOffset + item];
  let second = ranks[ranksOffset + item + ${r}u];
  let included = first < ${i}u && second < ${i}u;
  return select(vec2<u32>(0u), vec2<u32>(max(first, second) - min(first, second), 1u), included);
}`}),x(e,{id:`${t}-mobility`,operation:`GPURankMarkov`,variant:`mobility`,invocationCount:a,bindings:[{name:`totals`,view:c,type:`u32`,access:`read`},{name:`mobility`,view:n.output.mobility,type:`f32`,access:`read_write`}],declarations:`${S}\n${ne}`,body:`let population = totals[totalsOffset + index * 2u + 1u];
let displacement = totals[totalsOffset + index * 2u];
mobility[mobilityOffset + index] = ${n.tieOrder===`average`?`select(getNaN(), getRankMobilityMean(displacement, 2u * population), population >= 2u)`:`getRankMobilityMean(displacement, population)`};`})]}var ne=`
fn getRankMobilityMean(displacement: u32, population: u32) -> f32 {
  if (population < 2u) { return getNaN(); }
  if (displacement == 0u) { return 0.0; }
  var significand = displacement / population;
  var remainder = displacement % population;
  var exponent = 150u;
  while (significand < 0x800000u) {
    remainder *= 2u;
    significand = significand * 2u + remainder / population;
    remainder %= population;
    exponent -= 1u;
  }
  let doubledRemainder = remainder * 2u;
  if (doubledRemainder > population ||
      (doubledRemainder == population && (significand & 1u) != 0u)) {
    significand += 1u;
  }
  if (significand == 0x1000000u) { significand >>= 1u; exponent += 1u; }
  return bitcast<f32>((exponent << 23u) | (significand & 0x7fffffu));
}`;function re(e,t,n,r,i,a,o){let c=n.length/r,l=s(e,`${t}-observed`,`uint32`,n.length),u=s(e,`${t}-observation-prefixes`,`uint32`,n.length);return[x(e,{id:`${t}-interpolation-observed`,operation:`GPURankMarkov`,variant:`interpolation-observed`,invocationCount:n.length,bindings:[{name:`values`,view:n,type:`f32`,access:`read`},...i?[{name:`mask`,view:i,type:`u32`,access:`read`}]:[],{name:`observed`,view:l,type:`u32`,access:`read_write`},{name:`valid`,view:a,type:`u32`,access:`read_write`}],declarations:C,body:`let row = index / ${r}u;
let period = index % ${r}u;
let finite = isFiniteBits(values[valuesOffset + period * ${c}u + row]);
observed[observedOffset + index] = u32(finite);
if (period == 0u) {
  let lastFinite = isFiniteBits(values[valuesOffset + ${n.length-c}u + row]);
  valid[validOffset + row] = u32(finite && lastFinite${i?` && mask[maskOffset + row] != 0u`:``});
}`}),...new k({id:`${t}-interpolation-scan`,input:l,output:u,mode:`inclusive`}).getCommandNodes(e),x(e,{id:`${t}-interpolate-panel`,operation:`GPURankMarkov`,variant:`interpolate-panel`,invocationCount:n.length,bindings:[{name:`values`,view:n,type:`f32`,access:`read`},{name:`valid`,view:a,type:`u32`,access:`read`},{name:`prefixes`,view:u,type:`u32`,access:`read`},{name:`interpolatedValues`,view:o,type:`f32`,access:`read_write`}],declarations:`${C}
${O(`prefixes`)}
fn interpolateRankValue(first: f32, second: f32, distanceFromLeft: u32, distanceFromRight: u32) -> f32 {
  // Scale large endpoints down by 2^16. The distances sum to at most 65,535, so even
  // same-sign weighted sums stay below the finite f32 maximum with rounding headroom.
  let scaleDown = max(abs(first), abs(second)) > bitcast<f32>(0x777fffffu);
  let scaleExponent = select(0i, -16i, scaleDown);
  let scaledFirst = ldexp(first, scaleExponent);
  let scaledSecond = ldexp(second, scaleExponent);
  // Test both rounded products before summing, since fusing only one multiplication
  // into the sum could leave a residual when the two exact products cancel.
  let firstTerm = scaledFirst * f32(distanceFromRight);
  let secondTerm = scaledSecond * f32(distanceFromLeft);
  if (firstTerm == -secondTerm) { return 0.0; }
  let numerator = firstTerm + secondTerm;
  let mean = numerator / f32(distanceFromLeft + distanceFromRight);
  let boundedMean = clamp(mean, min(scaledFirst, scaledSecond), max(scaledFirst, scaledSecond));
  return ldexp(boundedMean, -scaleExponent);
}`,body:`let row = index % ${c}u;
let period = index / ${c}u;
var value = values[valuesOffset + index];
if (valid[validOffset + row] != 0u && !isFiniteBits(value)) {
  // The first index of this prefix plateau is the finite left endpoint. The first
  // larger prefix is the right endpoint. Both searches stay inside this row.
  let base = row * ${r}u;
  let observedCount = prefixes[prefixesOffset + base + period];
  let left = lowerBoundPrefixes(base, base + period, observedCount) - base;
  let right = upperBoundPrefixes(base + period + 1u, base + ${r}u, observedCount) - base;
  let first = values[valuesOffset + left * ${c}u + row];
  let second = values[valuesOffset + right * ${c}u + row];
  value = interpolateRankValue(first, second, period - left, right - period);
}
interpolatedValues[interpolatedValuesOffset + index] = value;`})]}function H(e,t,n,r){let i=n.values.length/n.periodCount,a=n.output.ranks,o=s(e,`${t}-complete-cases`,`uint32`,i),c=n.missingPanel===`interpolate`?s(e,`${t}-interpolated-values`,`float32`,n.values.length):n.values,l=n.mode===`geographic-rank`?s(e,`${t}-occupants`,`uint32`,a.length):a,u=[];return n.missingPanel===`interpolate`?u.push(...re(e,t,n.values,n.periodCount,n.mask,o,c)):u.push(x(e,{id:`${t}-complete`,operation:`GPURankMarkov`,variant:`complete-cases`,invocationCount:i,bindings:[{name:`values`,view:n.values,type:`f32`,access:`read`},...n.mask?[{name:`mask`,view:n.mask,type:`u32`,access:`read`}]:[],{name:`valid`,view:o,type:`u32`,access:`read_write`}],body:`valid[validOffset + index] = ${n.mask?`select(0u, 1u, mask[maskOffset + index] != 0u)`:`1u`};`}),x(e,{id:`${t}-exclude-incomplete`,operation:`GPURankMarkov`,variant:`exclude-incomplete`,invocationCount:a.length,bindings:[{name:`values`,view:n.values,type:`f32`,access:`read`},{name:`valid`,view:o,type:`atomic<u32>`,access:`read_write`}],declarations:C,body:`if (!isFiniteBits(values[valuesOffset + index])) { atomicStore(&valid[validOffset + index % ${i}u], 0u); }`})),r===`sorted`?u.push(...B(e,t,n,c,o)):u.push(x(e,{id:`${t}-rank`,operation:`GPURankMarkov`,variant:`rank`,invocationCount:a.length,bindings:[{name:`values`,view:c,type:`f32`,access:`read`},{name:`valid`,view:o,type:`u32`,access:`read`},{name:`ranks`,view:a,type:`u32`,access:`read_write`}],body:`let row = index % ${i}u; let base = index - row; var rank = 0xffffffffu;
if (valid[validOffset + row] != 0u) { rank = 0u; let value = values[valuesOffset + index];
  for (var other = 0u; other < ${i}u; other++) { let candidate = values[valuesOffset + base + other];
    ${n.tieOrder===`average`?`if (valid[validOffset + other] != 0u) {
      // Twice the average of ranks [greater, greater + equal - 1].
      rank += select(0u, 2u, candidate > value) + u32(candidate == value && other != row);
    }`:`if (valid[validOffset + other] != 0u && (candidate > value || (candidate == value && other ${n.tieOrder===`row-id`?`<`:`>`} row))) { rank++; }`}
  }
}
ranks[ranksOffset + index] = rank;`})),n.mode===`geographic-rank`&&u.push(x(e,{id:`${t}-clear-occupants`,operation:`GPURankMarkov`,variant:`clear-occupants`,invocationCount:a.length,bindings:[{name:`classes`,view:l,type:`u32`,access:`read_write`}],body:`classes[classesOffset + index] = 0xffffffffu;`}),x(e,{id:`${t}-occupants`,operation:`GPURankMarkov`,variant:`occupants`,invocationCount:a.length,bindings:[{name:`ranks`,view:a,type:`u32`,access:`read`},{name:`classes`,view:l,type:`u32`,access:`read_write`}],body:`let row = index % ${i}u; let rank = ranks[ranksOffset + index];
if (rank < ${i}u) { classes[classesOffset + index - row + rank] = row; }`})),{nodes:u,classes:l}}var U=65536,W=2147483648,G=Math.floor((v+1)/2),K=512,q=256,J=16;function Y(e){let{output:t,...n}=c(e,[`id`,`values`,`periodCount`,`mask`,`mode`,`rankingMethod`,`tieOrder`,`missingPanel`,`output`]),{status:r,...i}=c(t,[`ranks`,`counts`,`probabilities`,`rowTotals`,`ignored`,`mobility`,`homogeneity`,`steadyStates`,`stateSparsity`,`status`]),a=n.id??`rank-markov`;return{...n,output:{...i,status:r?l(`${a}-transitions`,r,[`converged`]):void 0}}}var X=class{static get routes(){return M}static getExecutionPlan(e,t){return ie(e,t)}id;rowCount;rankingMethod;estimatedCommandNodeCount;props;constructor(n){let r=Y(n);this.id=r.id??`rank-markov`,this.props=r,p(this.id,`periodCount`,r.periodCount,2,U),this.rowCount=r.values.length/r.periodCount,e(this.id,[`auto`,`pairwise`,`sorted`].includes(r.rankingMethod??`auto`),`rankingMethod must be auto, pairwise or sorted`);let i=$(r);this.rankingMethod=i.route,this.estimatedCommandNodeCount=i.estimatedCommandNodeCount;let a=!!(r.output.homogeneity||r.output.steadyStates||r.output.stateSparsity||r.output.status?.converged);if(this.rankingMethod===`pairwise`&&this.rowCount>64){let t=$({...r,rankingMethod:`sorted`}),n=t.constraints.find(e=>e.kind!==`auto-crossover`&&!e.satisfied);e(this.id,!1,`rowCount received ${this.rowCount}; pairwise ranking supports at most 64 rows${t.feasible?`; use rankingMethod: 'sorted' subject to dense output bindings`:`; ${a?`requested diagnostics: `:``}sorted alternative fails ${n?.quantity??`numeric admission checks`}`}`)}p(this.id,`rowCount`,this.rowCount,1,this.rankingMethod===`pairwise`?64:Q(r.tieOrder)),p(this.id,`values.length`,r.values.length,1,W),g(this.id,this.estimatedCommandNodeCount),t(this.id,i);let s=h({...r.output,status:{converged:r.output.status?.converged}});o(this.id,Object.fromEntries(s.map((e,t)=>[`output[${t}]`,e])),[{read:[r.output.ranks],write:[r.output.counts,r.output.ignored]}]);for(let[e,t,n]of[[r.values,`float32`,r.values.length],[r.mask,`uint32`,this.rowCount],[r.output.ranks,`uint32`,r.values.length],[r.output.mobility,`float32`,r.periodCount-1]])if(e&&(m(e,[t],this.id),e.length!==n))throw Error(`${this.id}: shape mismatch`);_(this.id,s,[r.values,r.mask]);let c=A(this.rowCount,r.tieOrder),l=Z(r.output,c);if(l!==r.output){let t=`${this.id}-transitions`,{steadyStates:n,stateSparsity:i,status:a}=r.output;for(let[e,r,o]of[[`steadyStates`,n,`float32`],[`stateSparsity`,i,`uint32`],[`status.converged`,a?.converged,`uint32`]])r&&m(r,[o],`${t} output.${e}`,t);let o=h({...l,steadyStates:n,stateSparsity:i,status:{converged:a?.converged}});e(t,new Set(o.map(f)).size===o.length,`output transition and diagnostic views must use separate buffers`)}new y({id:`${this.id}-transitions`,classes:r.output.ranks,periodCount:r.periodCount,classCount:c,output:l})}getCommandNodes(e){t(this.id,$(this.props,e.device.limits));let{id:n,props:r,rowCount:i}=this,a=r.output.ranks,o=h({...r.output,status:{converged:r.output.status?.converged}});d(n,e,[r.values,r.mask,...o]),w(e,n,{values:r.values,mask:r.mask,...Object.fromEntries(o.map((e,t)=>[`output[${t}]`,e]))});for(let[t,o]of[[`panel scratch`,a.length*4],[`complete cases`,i*4],[`sort histogram`,this.rankingMethod===`sorted`?Math.ceil(a.length/q)*J*4:0],[`mobility offsets`,r.periodCount*4],[`mobility totals`,r.output.mobility?(r.periodCount-1)*8:0],[`mobility tile carries`,r.output.mobility?D(r.periodCount-1,i*(r.periodCount-1))*12:0]])u(e.device,n,t,o,`reduce rowCount or periodCount`);let{nodes:s,classes:c}=H(e,n,r,this.rankingMethod),l=A(i,r.tieOrder),f=Z(r.output,l);return s.push(...new y({id:`${n}-transitions`,classes:c,periodCount:r.periodCount,classCount:l,output:f}).getCommandNodes(e)),f!==r.output&&s.push(...z(e,`${n}-transitions-diagnostics`,l,r.output)),s.push(...V(e,n,r)),s}};function Z(e,t){if(t<=64||!(e.steadyStates||e.stateSparsity))return e;let{counts:n,probabilities:r,rowTotals:i,ignored:a}=e;return{counts:n,probabilities:r,rowTotals:i,ignored:a}}function Q(e){return e===`average`?G:v}function ie(e,t){return $(Y(e),t)}function $(t,o){let s=t.id??`rank-markov`;j(s,t);let c=t.rankingMethod??`auto`;e(s,[`auto`,`pairwise`,`sorted`].includes(c),`rankingMethod must be auto, pairwise or sorted; received ${c}`);let l=t.values.length/t.periodCount,u=A(l,t.tieOrder),d=c===`pairwise`||c===`auto`&&l<=64?`pairwise`:`sorted`,f=u>64?te(u,t.output):void 0,p=M[0],m=[a(p,l),a({...p,name:`route-state-maximum`,kind:`hard-limit`,appliesWhen:`rankingMethod ${d}`,minimum:1,maximum:d===`pairwise`?64:Q(t.tieOrder)},l),a({...p,name:`periodCount`,kind:`hard-limit`,quantity:`periodCount`,unit:`elements`,minimum:2,maximum:U,appliesWhen:`all routes`},t.periodCount),a({...p,name:`panel-product`,kind:`hard-limit`,quantity:`rows * periodCount`,unit:`elements`,maximum:W,appliesWhen:`all routes`},t.values.length),a({...p,name:`transition-opportunities`,kind:`hard-limit`,quantity:`rows * (periodCount - 1)`,unit:`elements`,maximum:4294967295,appliesWhen:`all routes`},l*(t.periodCount-1))],h={values:n(t.values),...t.mask?{mask:n(t.mask)}:{},"panel scratch: rows * periodCount * 4":t.values.length*4,"complete cases: rows * 4":l*4,[t.tieOrder===`average`?`dense counts: states * states * 4`:`dense counts: rows * rows * 4`]:u**2*4,...f?.bindings,"mobility offsets: periodCount * 4":t.periodCount*4,...t.missingPanel===`interpolate`?{"interpolated values":t.values.length*4,"observation flags":t.values.length*4,"observation prefixes":t.values.length*4}:{},...d===`sorted`?{"radix histogram: ceil(panelValues / 256) * 16 * 4":Math.ceil(t.values.length/q)*J*4}:{},...t.output.mobility?{"mobility totals":(t.periodCount-1)*8,"mobility tile carries":D(t.periodCount-1,l*(t.periodCount-1))*12}:{}},g={...t.output,status:void 0,"status.converged":t.output.status?.converged};for(let[e,t]of Object.entries(g))t&&(h[`output.${e}`]=n(t));for(let[e,n,r,a]of[[`ranks`,t.output.ranks,t.values.length,!0],[`counts`,t.output.counts,u**2,!1],[`probabilities`,t.output.probabilities,u**2,!1],[`rowTotals`,t.output.rowTotals,u,!1],[`ignored`,t.output.ignored,1,!1],[`mobility`,t.output.mobility,t.periodCount-1,!0],[`steadyStates`,t.output.steadyStates,u,!1],[`stateSparsity`,t.output.stateSparsity,2,!1],[`status.converged`,t.output.status?.converged,1,!0]])n&&m.push(i(p,`output.${e} ${a?`length must equal`:`must hold at least`} ${r}`,a?n.length===r:n.length>=r));return m.push(i(p,`output.homogeneity needs at least 2 conditions; Rank Markov has 1`,!t.output.homogeneity)),m.push(i(p,`output.status.converged needs output.steadyStates`,!t.output.status?.converged||!!t.output.steadyStates)),m.push(i(p,`mask length must equal rowCount`,!t.mask||t.mask.length===l)),r(d,m,K+(f?.estimatedCommandNodeCount??0)+Number(d===`sorted`&&t.tieOrder===`average`)+(t.missingPanel===`interpolate`?16:0),h,o,p)}export{H as a,j as c,Q as i,W as n,V as o,U as r,A as s,X as t};