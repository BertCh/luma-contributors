import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{s as t}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{D as i,N as a,_ as o,j as s,w as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as l}from"./uint64-wgsl-j3I60ZlC.js";import{a as u}from"./graph-chunk-dispatch-DLy3DHz3.js";import{r as d,u as f}from"./wgsl-common-BKrfDSni.js";import{t as p}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{i as m}from"./spatial-likelihood-allocations-tqj8KK4u.js";import{t as h}from"./regression-output-dispatches-BS2cuspK.js";import{r as g}from"./rain-BPTWkQeX.js";function _(e,t=new Float32Array(4)){let n=Math.fround(e.miscoverage),r=Math.fround(e.selfWeight??1);if(!(n>0&&n<1))throw Error(`getGPUConformalPredictionParameterValues miscoverage must be in (0, 1)`);if(!(Number.isFinite(r)&&r>=0))throw Error(`getGPUConformalPredictionParameterValues selfWeight must be a non-negative finite number`);if(t.length<4)throw Error(`getGPUConformalPredictionParameterValues target needs 4 elements`);return t.set([n,r,0,0]),t}var v=[`id`,`foldCount`,`calibration`,`query`,`neighbors`,`parameters`,`output`];function y(e){let t=r(e,v),n=t.neighbors&&r(t.neighbors,[`offsets`,`indices`,`weights`,`status`]);return Object.freeze({...t,calibration:r(t.calibration,[`observations`,`predictions`,`folds`,`scales`,`mask`]),query:r(t.query,[`predictions`,`scales`]),output:r(t.output,[`intervals`,`status`,`calibrationCount`]),...n?{neighbors:Object.freeze({...n,...n.status?{status:r(n.status,[`overflow`,`candidateOverflow`,`complete`,`requiredCount`,`converged`,`iterationLimitReached`,`unresolvedCount`])}:{}})}:{}})}function b(e,t,n,r,i){o(e,`foldCount`,r,1,64);let c=t.observations.length;if(o(e,`calibration rows`,c,1),s(t.observations,[`float32`],`${e} calibration.observations`),s(t.predictions,[`float32`],`${e} calibration.predictions`),a(e,`calibration.predictions`,t.predictions,r*c),r>1&&!t.folds)throw Error(`${e} calibration.folds is required when foldCount is more than one`);for(let[n,r,i]of[[`folds`,t.folds,`uint32`],[`scales`,t.scales,`float32`],[`mask`,t.mask,`uint32`]])r&&(s(r,[i],`${e} calibration.${n}`),a(e,`calibration.${n}`,r,c));return s(n.predictions,[`float32`],`${e} query.predictions`),a(e,`query.predictions`,n.predictions,r*i),n.scales&&(s(n.scales,[`float32`],`${e} query.scales`),a(e,`query.scales`,n.scales,i)),c}function x(e,t){return[e.observations,e.predictions,e.folds,e.scales,e.mask,t.predictions,t.scales].filter(e=>e!==void 0)}function S(e,r,i,a){let o=i.observations.length,s=n(e,`${r}-fold-keys`,`uint32`,o),c=n(e,`${r}-score-keys`,`uint32`,o),l=n(e,`${r}-indices`,`uint32`,o);return{nodes:[t(e,{id:`${r}-scores`,operation:`GPUConformalPredictionIntervals`,variant:`scores`,invocationCount:o,bindings:[{name:`observations`,view:i.observations,type:`f32`,access:`read`},{name:`predictions`,view:i.predictions,type:`f32`,access:`read`},...i.folds?[{name:`folds`,view:i.folds,type:`u32`,access:`read`}]:[],...i.scales?[{name:`scales`,view:i.scales,type:`f32`,access:`read`}]:[],...i.mask?[{name:`mask`,view:i.mask,type:`u32`,access:`read`}]:[],{name:`foldKeys`,view:s,type:`u32`,access:`read_write`},{name:`scoreKeys`,view:c,type:`u32`,access:`read_write`},{name:`indices`,view:l,type:`u32`,access:`read_write`}],declarations:f,body:`let fold = ${i.folds?`folds[foldsOffset + index]`:`0u`};
  var valid = fold < ${a}u${i.mask?` && mask[maskOffset + index] != 0u`:``};
  let observation = observations[observationsOffset + index];
  let prediction = predictions[predictionsOffset + min(fold, ${a-1}u) * ${o}u + index];
  valid = valid && isFiniteBits(observation) && isFiniteBits(prediction);
  var score = abs(observation - prediction);
  ${i.scales?`let scale = scales[scalesOffset + index];
  valid = valid && isFiniteBits(scale) && scale > 0.0;
  score = score / scale;`:``}
  valid = valid && isFiniteBits(score);
  // A non-negative finite float32 sorts as its bit pattern; the score is recovered with bitcast<f32>.
  scoreKeys[scoreKeysOffset + index] = select(0u, bitcast<u32>(score), valid);
  foldKeys[foldKeysOffset + index] = select(${a}u, fold, valid);
  indices[indicesOffset + index] = index;`})],views:{foldKeys:s},scoreKeys:c,indices:l}}var C=4294967294;function w(t,n){let r=`getConformalPredictionRanks`;o(r,`calibrationCount`,t,0,C);let i=Math.fround(n);e(r,i>0&&i<1,`miscoverage must be in (0, 1) after rounding to float32`);let a=new Uint32Array(new Float32Array([i]).buffer)[0],s=a>>>23,c=a&8388607|(s===0?0:8388608),l=s===0?149:150-s,u=t+1,d=Number(BigInt(c)*BigInt(u)>>BigInt(l));return{lowerRank:d,upperRank:u-d}}var T=`${l}
fn getConformalPredictionRanks(calibrationCount: u32, miscoverage: f32) -> vec2<u32> {
  let bits = bitcast<u32>(miscoverage);
  let exponent = bits >> 23u;
  let significand = (bits & 0x7fffffu) | select(0x800000u, 0u, exponent == 0u);
  let shift = select(150u - exponent, 149u, exponent == 0u);
  let size = calibrationCount + 1u;
  let product = multiplyUint32Wide(significand, size);
  let lowerRank = shiftRightUint64(product, shift).y;
  return vec2<u32>(lowerRank, size - lowerRank);
}
`,E=`GPUConformalPredictionIntervals`,D=`
fn getInfinity() -> f32 { var bits = 0x7f800000u; return bitcast<f32>(bits); }
`,O=`
fn getOrderedKey(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  // Numerical ties include both signed zeros. Do not use a float comparison here:
  // Metal may also compare a subnormal value as zero.
  if ((bits & 0x7fffffffu) == 0u) { return 0x80000000u; }
  return select(bits | 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}
fn getKeyedValue(key: u32) -> f32 {
  return bitcast<f32>(select(~key, key & 0x7fffffffu, (key & 0x80000000u) != 0u));
}
`,k=class{id;foldCount;queryRows;props;constructor(e){e=y(e),this.props=e,this.id=e.id??`conformal-prediction-intervals`;let{id:t}=this;this.foldCount=e.foldCount??1,o(t,`foldCount`,this.foldCount,1,64),s(e.query.predictions,[`float32`],`${t} query.predictions`),o(t,`query rows`,e.query.predictions.length/this.foldCount,1),this.queryRows=e.query.predictions.length/this.foldCount,b(t,e.calibration,e.query,this.foldCount,this.queryRows),o(t,`calibration rows`,e.calibration.observations.length,1,C),A(t,e.parameters,e.output,this.queryRows),s(e.output.calibrationCount,[`uint32`],`${t} output.calibrationCount`),a(t,`output.calibrationCount`,e.output.calibrationCount,1),h(this.id,e.output,[[`intervals`,`status`]]),c(t,Object.values(e.output),[...x(e.calibration,e.query),e.parameters])}getCommandNodes(e){let{id:r,props:a,foldCount:o,queryRows:s}=this,c=a.calibration.observations.length;u(e,r,{...Object.fromEntries(x(a.calibration,a.query).map((e,t)=>[`input ${t}`,e])),parameters:a.parameters,...a.output}),m(e.device,r,{"conformal scores, keys, sorted rows and published sort/scan scratch":c,"conformal fold offsets":o+1}),i(r,e,[...x(a.calibration,a.query),a.parameters,...Object.values(a.output)]);let l=S(e,r,a.calibration,o),h=p(e,{id:`${r}-sort`,operation:E,indices:l.indices,indicesAreIdentity:!0,keys:[{view:l.views.foldKeys,keyBits:Math.max(1,Math.ceil(Math.log2(o+1)))},{view:l.scoreKeys,keyBits:32}]}),g=n(e,`${r}-sorted-scores`,`float32`,c),_=n(e,`${r}-fold-offsets`,`uint32`,o+1);return[...l.nodes,...h.nodes,t(e,{id:`${r}-gather`,operation:E,variant:`sorted-scores`,invocationCount:c,bindings:[{name:`scoreKeys`,view:l.scoreKeys,type:`u32`,access:`read`},{name:`sortedIndices`,view:h.sortedIndices,type:`u32`,access:`read`},{name:`sortedScores`,view:g,type:`f32`,access:`read_write`}],body:`sortedScores[sortedScoresOffset + index] = bitcast<f32>(scoreKeys[scoreKeysOffset + sortedIndices[sortedIndicesOffset + index]]);`}),t(e,{id:`${r}-offsets`,operation:E,variant:`fold-offsets`,invocationCount:o+1,bindings:[{name:`sortedFolds`,view:h.sortedPrimaryKeys,type:`u32`,access:`read`},{name:`foldOffsets`,view:_,type:`u32`,access:`read_write`},{name:`calibrationCount`,view:a.output.calibrationCount,type:`u32`,access:`read_write`}],body:`var low = 0u;
  var high = ${c}u;
  for (var step = 0u; step < 32u; step++) {
    if (low >= high) { break; }
    let middle = low + (high - low) / 2u;
    if (sortedFolds[sortedFoldsOffset + middle] < index) { low = middle + 1u; } else { high = middle; }
  }
  foldOffsets[foldOffsetsOffset + index] = low;
  if (index == ${o}u) { calibrationCount[calibrationCountOffset] = low; }`}),t(e,{id:`${r}-intervals`,operation:E,variant:`order-statistics`,invocationCount:s,bindings:[{name:`parameters`,view:a.parameters,type:`f32`,access:`read`},{name:`sortedScores`,view:g,type:`f32`,access:`read`},{name:`foldOffsets`,view:_,type:`u32`,access:`read`},{name:`queryPredictions`,view:a.query.predictions,type:`f32`,access:`read`},...a.query.scales?[{name:`queryScales`,view:a.query.scales,type:`f32`,access:`read`}]:[],{name:`intervals`,view:a.output.intervals,type:`f32`,access:`read_write`},{name:`status`,view:a.output.status,type:`u32`,access:`read_write`}],declarations:`${f}
${d}
${D}
${O}
${T}
fn getShifted(prediction: f32, scale: f32, score: f32, sign: f32) -> f32 {
  return prediction + sign * (scale * score);
}
// Values of one fold at or below the threshold. Upper values rise with the sorted score and
// lower values fall, so each count is one binary search over the fold's sorted segment.
fn countAtOrBelow(fold: u32, threshold: u32, prediction: f32, scale: f32, sign: f32) -> u32 {
  let first = foldOffsets[foldOffsetsOffset + fold];
  let last = foldOffsets[foldOffsetsOffset + fold + 1u];
  var low = first;
  var high = last;
  for (var step = 0u; step < 32u; step++) {
    if (low >= high) { break; }
    let middle = low + (high - low) / 2u;
    let value = getOrderedKey(getShifted(prediction, scale, sortedScores[sortedScoresOffset + middle], sign));
    // Advance past the values that are at or below the threshold (rising values) or above it (falling values).
    let goRight = select(value > threshold, value <= threshold, sign > 0.0);
    if (goRight) { low = middle + 1u; } else { high = middle; }
  }
  return select(last - low, low - first, sign > 0.0);
}
fn getTotalCount(threshold: u32, query: u32, scale: f32, sign: f32) -> u32 {
  var total = 0u;
  for (var fold = 0u; fold < ${o}u; fold++) {
    total += countAtOrBelow(fold, threshold, queryPredictions[queryPredictionsOffset + fold * ${s}u + query], scale, sign);
  }
  return total;
}
// Smallest candidate value whose count reaches the rank, by bisection over ordered float32 keys.
// Compare keys throughout: decoding a subnormal threshold for a float comparison can
// flush it to zero on Metal and return a value that is not a candidate.
fn getOrderStatistic(rank: u32, query: u32, scale: f32, sign: f32) -> f32 {
  // Keys of minus and plus infinity: NaN keys outside the range would break the monotone count.
  var low = 0x007fffffu;
  var high = 0xff800000u;
  for (var step = 0u; step < 32u; step++) {
    if (low >= high) { break; }
    let middle = low + (high - low) / 2u;
    if (getTotalCount(middle, query, scale, sign) >= rank) { high = middle; } else { low = middle + 1u; }
  }
  return getKeyedValue(low);
}`,body:`let miscoverage = parameters[parametersOffset];
  let count = foldOffsets[foldOffsetsOffset + ${o}u];
  let scale = ${a.query.scales?`queryScales[queryScalesOffset + index]`:`1.0`};
  var valid = isFiniteBits(scale) && scale > 0.0;
  for (var fold = 0u; fold < ${o}u; fold++) {
    valid = valid && isFiniteBits(queryPredictions[queryPredictionsOffset + fold * ${s}u + index]);
  }
  let lowerBase = intervalsOffset + index * 2u;
  var code = 0u;
  var lower = getNaN();
  var upper = getNaN();
  if (!valid) {
    code = 4u;
  } else if (count == 0u) {
    code = 8u;
  } else {
    let ranks = getConformalPredictionRanks(count, miscoverage);
    let lowerRank = ranks.x;
    let upperRank = ranks.y;
    if (upperRank > count) {
      upper = getInfinity();
      code |= 2u;
    } else {
      upper = getOrderStatistic(upperRank, index, scale, 1.0);
    }
    if (lowerRank < 1u) {
      lower = -getInfinity();
      code |= 1u;
    } else {
      lower = getOrderStatistic(lowerRank, index, scale, -1.0);
    }
  }
  intervals[lowerBase] = lower;
  intervals[lowerBase + 1u] = upper;
  status[statusOffset + index] = code;`})]}};function A(e,t,n,r){if(s(t,[`float32`],`${e} parameters`),t.length<4)throw Error(`${e} parameters must have at least 4 values`);s(n.intervals,[`float32`],`${e} output.intervals`),a(e,`output.intervals`,n.intervals,r*2),s(n.status,[`uint32`],`${e} output.status`),a(e,`output.status`,n.status,r)}var j=8,M=.2;function N(e,t,n=540){let r=g(e,t,n),i=Array.from({length:r.count},(e,t)=>t),a=i.map((e,t)=>t%3),o=i.filter((e,t)=>a[t]===0),s=e=>Math.log1p(r.rain[e]),c=e=>{let t=r.positions[e*2],n=r.positions[e*2+1],i=o.filter(t=>t!==e).map(e=>({other:e,distance:Math.hypot(r.positions[e*2]-t,r.positions[e*2+1]-n)})).sort((e,t)=>e.distance-t.distance).slice(0,j),a=i.reduce((e,t)=>e+s(t.other),0)/i.length;return{mean:a,spread:Math.sqrt(i.reduce((e,t)=>e+(s(t.other)-a)**2,0)/i.length)}},l=e=>{let t=i.filter((t,n)=>a[n]===e),n=new Float32Array(t.length*2);return t.forEach((e,t)=>n.set([r.positions[e*2],r.positions[e*2+1]],t*2)),{count:t.length,positions:n,observations:Float32Array.from(t,s),predictions:Float32Array.from(t,e=>c(e).mean),scales:Float32Array.from(t,e=>Math.max(c(e).spread,M))}};return{calibration:l(1),test:l(2),mapWidth:r.mapWidth,panel:r.panel}}function P(e,t){let n=0,r=0,i=0,a=0;for(let o=0;o<t.length;o++){let s=e[o*2],c=e[o*2+1];Number.isNaN(s)||Number.isNaN(c)||(a++,t[o]>=s&&t[o]<=c&&n++,Number.isFinite(s)&&Number.isFinite(c)&&(r+=c-s,i++))}return{coverage:a>0?n/a:NaN,meanWidth:i>0?r/i:NaN,boundedShare:a>0?i/a:0}}function F(e,t){return Float32Array.from({length:t},(t,n)=>{let r=e[n*2+1]-e[n*2];return Number.isFinite(r)?r:NaN})}export{D as a,w as c,_ as d,y as f,k as i,S as l,F as n,A as o,b as p,P as r,T as s,N as t,x as u};