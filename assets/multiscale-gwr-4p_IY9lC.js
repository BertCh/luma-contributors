import{t as e}from"./regression-output-dispatches-BS2cuspK.js";import{i as t}from"./spatial-likelihood-allocations-tqj8KK4u.js";import{a as n}from"./graph-chunk-dispatch-DLy3DHz3.js";import{o as r,s as i,t as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as o,r as s,u as c}from"./wgsl-common-BKrfDSni.js";import{r as l}from"./analysis-validation-error-CvcPbFHS.js";import{d as u,n as d,r as f}from"./construction-snapshot-DoJVhTks.js";import{C as p,D as m,O as h,_ as g,j as _,v,w as y}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as b}from"./gwr-scalability-utils-BLP4NZ7k.js";import{a as x,i as S,n as ee,o as te,r as C}from"./gpu-generalized-geographically-weighted-regression-Bvg5gL3m.js";import{a as w,b as T,v as E}from"./spatial-context-DmS4L1rK.js";import{S as D,s as O,t as ne,x as k}from"./local-weighted-least-squares-wgsl-D6BGfOce.js";import{n as re}from"./gwr-golden-section-nodes-D_HQOLgq.js";import{c as A,i as j}from"./regression-row-tiles-DVPh92kO.js";import{n as M}from"./spatial-regression-solve-BI7Ti-Za.js";import{n as N}from"./define-run-CmSjKmXo.js";import{a as ie}from"./pointer-overlay-BrluZLp7.js";import{c as ae,r as oe}from"./text-fVlFSh6m.js";import{Xi as se}from"./entry-preview-BpX85BBF.js";import{_ as P,l as ce,m as F,s as le,u as I}from"./regression-Dh9q1Z7f.js";import{a as L}from"./weights-D9RRnpbk.js";var R=Math.fround(.95);function z(e,t,n){l(e,t&&n===`AICc`,`bandwidthConfidenceInterval requires bandwidthCandidates and bandwidthSelection.criterion AICc`)}var B=`GPUMultiscaleGeographicallyWeightedRegression`,V=2,ue=3,H=0;function de(e,t){return e*t*V}function fe(e,t){let{id:n,column:r,table:a,tableRowCount:o,tableStride:s,gate:c,evaluations:l}=t;return i(e,{id:n,operation:B,variant:`capture-bandwidth-evaluations`,invocationCount:o,...c.getGate(0),bindings:[{name:`table`,view:a,type:`f32`,access:`read`},{name:`evaluations`,view:l,type:`f32`,access:`read_write`}],body:`let source = tableOffset + index * ${s}u;
let destination = evaluationsOffset + ${de(r,o)}u + index * ${V}u;
evaluations[destination] = table[source];
evaluations[destination + 1u] = table[source + 1u];`})}function pe(e,t){let{id:n,columnCount:r,tableRowCount:a,state:o,workingParameters:l,evaluations:u,interval:d}=t;return i(e,{id:`${n}-bandwidth-confidence-interval`,operation:B,variant:`bandwidth-confidence-interval`,invocationCount:r,bindings:[{name:`state`,view:o,type:`u32`,access:`read`},{name:`workingParameters`,view:l,type:`f32`,access:`read`},{name:`evaluations`,view:u,type:`f32`,access:`read`},...d.parameters?[{name:`level`,view:d.parameters,type:`f32`,access:`read`}]:[],{name:`bounds`,view:d.output.bounds,type:`f32`,access:`read_write`},{name:`validity`,view:d.output.validity,type:`u32`,access:`read_write`}],declarations:`${s}
${c}
// Halving each score before subtracting keeps even opposite finite float32 extremes in range.
fn akaikeWeight(score: f32, minimumScore: f32) -> f32 {
  return exp(0.5 * minimumScore - 0.5 * score);
}`,body:`let result = boundsOffset + 2u * index;
bounds[result] = getNaN();
bounds[result + 1u] = getNaN();
validity[validityOffset + index] = 0u;
let code = state[stateOffset];
let confidenceLevel: f32 = ${d.parameters?`level[levelOffset]`:R};
let levelBits = bitcast<u32>(confidenceLevel);
// Positive float32 bit patterns through 1.0 also admit positive subnormal levels.
if ((code != ${H}u && code != ${ue}u) ||
    state[stateOffset + 1u] == 0u || levelBits == 0u || levelBits > 0x3f800000u) {
  return;
}
let columnStart = evaluationsOffset + index * ${de(1,a)}u;
// The working parameter view holds the backfit tolerance before the selected bandwidths.
let selectedBandwidth = workingParameters[workingParametersOffset + 1u + index];
var ranked: array<vec2<f32>, ${a}>;
var count = 0u;
for (var row = 0u; row < ${a}u; row++) {
  let entry = columnStart + row * ${V}u;
  let bandwidth = evaluations[entry];
  let score = evaluations[entry + 1u];
  if (!isFiniteBits(bandwidth) || !(bandwidth > 0.0) || !isFiniteBits(score)) { continue; }
  // Identical represented bandwidths are the same model. Keep the first finite score.
  var duplicate = false;
  for (var rank = 0u; rank < count; rank++) {
    if (ranked[rank].x == bandwidth) { duplicate = true; break; }
  }
  if (duplicate) { continue; }
  var rank = count;
  while (rank > 0u) {
    let preceding = ranked[rank - 1u];
    let precedesOnTie = preceding.x == selectedBandwidth ||
      (bandwidth != selectedBandwidth && preceding.x < bandwidth);
    if (preceding.y < score || (preceding.y == score && precedesOnTie)) { break; }
    ranked[rank] = preceding;
    rank -= 1u;
  }
  ranked[rank] = vec2<f32>(bandwidth, score);
  count += 1u;
}
if (count == 0u) { return; }

let minimumScore = ranked[0].y;
var weights: array<f32, ${a}>;
var totalWeight = 0.0;
var rank = count;
// Sum the weakest candidates first so individually small weights survive as a group.
while (rank > 0u) {
  rank -= 1u;
  let weight = akaikeWeight(ranked[rank].y, minimumScore);
  weights[rank] = weight;
  totalWeight += weight;
}
var prefixCount = count;
// The prefix reaches the requested level iff the discarded suffix fits in this tail.
// Sum the suffix directly to avoid subtracting a nearly full prefix from totalWeight.
// At full coverage keep every finite candidate, including weights that underflow.
if (confidenceLevel < 1.0) {
  let allowedTailWeight = (1.0 - confidenceLevel) * totalWeight;
  var tailWeight = 0.0;
  while (prefixCount > 1u) {
    let nextTailWeight = tailWeight + weights[prefixCount - 1u];
    if (nextTailWeight > allowedTailWeight) { break; }
    tailWeight = nextTailWeight;
    prefixCount -= 1u;
  }
}
var lower = ranked[0].x;
var upper = lower;
for (var member = 1u; member < prefixCount; member++) {
  lower = min(lower, ranked[member].x);
  upper = max(upper, ranked[member].x);
}
bounds[result] = lower;
bounds[result + 1u] = upper;
validity[validityOffset + index] = 1u;`})}var me=268435456,U=Math.fround(.95);function W(e,t,n){l(e,Array.isArray(t),`coefficientConfidenceInterval.responses must be an array`),g(e,`coefficientConfidenceInterval.responses.length`,t.length,2,32),l(e,n,`coefficientConfidenceInterval requires bandwidthCandidates for reselection`)}function G(e,t,n,r){if(!t)return;let{responses:i}=d(t,[`responses`]);l(e,Array.isArray(i),`coefficientConfidenceInterval.responses must be an array`);let a=Object.freeze(Array.from({length:Math.min(i.length,33)},(e,t)=>i[t]));W(e,a,n);let{parameters:o,output:s}=d(t,[`parameters`,`output`]);l(e,!!s,`coefficientConfidenceInterval.output requires bounds, validity, validCount and status`);let c=d(s,[`bounds`,`validity`,`validCount`,`status`]);l(e,!!c.status&&typeof c.status==`object`,`coefficientConfidenceInterval.output.status requires iterationLimitReached`);let u=f(e,c.status,[`iterationLimitReached`],`coefficientConfidenceInterval.output.status`,r);return Object.freeze({responses:a,parameters:o,output:Object.freeze({...c,status:u})})}var K=`GPUMultiscaleGeographicallyWeightedRegression`;function q(e,t){let{id:n,originalRowStatus:r,response:o,matchedResponse:l,missingResponse:u,excludedCode:d}=t;return[a(e,{id:`${n}-reset-missing-response`,operation:K,view:u,type:`u32`,value:`0u`}),i(e,{id:`${n}-match-original-sample`,operation:K,variant:`match-original-sample`,invocationCount:o.length,bindings:[{name:`originalRowStatus`,view:r,type:`u32`,access:`read`},{name:`response`,view:o,type:`f32`,access:`read`},{name:`matchedResponse`,view:l,type:`f32`,access:`read_write`},{name:`missingResponse`,view:u,type:`atomic<u32>`,access:`read_write`}],declarations:`${s}\n${c}`,body:`let included = originalRowStatus[originalRowStatusOffset + index] != ${d}u;
let value = response[responseOffset + index];
matchedResponse[matchedResponseOffset + index] = select(getNaN(), value, included);
if (included && !isFiniteBits(value)) {
  atomicOr(&missingResponse[missingResponseOffset], 1u);
}`})]}function he(e,t){let{id:n,resampleIndex:r,coefficientCount:a,columnCount:o,workspace:c}=t;return i(e,{id:`${n}-capture`,operation:K,variant:`capture-coefficient-resample`,invocationCount:a,bindings:[{name:`initialSurface`,view:t.initialSurface,type:`f32`,access:`read`},{name:`alternateSurface`,view:t.alternateSurface,type:`f32`,access:`read`},{name:`rowStatus`,view:t.rowStatus,type:`u32`,access:`read`},{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`searchLimits`,view:t.searchLimits,type:`u32`,access:`read`},{name:`drawCoefficients`,view:c.coefficients,type:`f32`,access:`read_write`},{name:`iterationLimits`,view:c.iterationLimits,type:`u32`,access:`read_write`}],declarations:`${s}
override RESAMPLE_INDEX: u32;`,constants:{RESAMPLE_INDEX:r},body:`var searchLimit = 0u;
for (var column = 0u; column < ${o}u; column++) {
  searchLimit |= searchLimits[searchLimitsOffset + column];
}
let rowCode = rowStatus[rowStatusOffset + index / ${o}u];
let usable = rowCode == ${t.convergedCode}u && searchLimit == 0u;
let destination = drawCoefficientsOffset + RESAMPLE_INDEX * ${a}u + index;
var coefficient = getNaN();
if (usable) {
  // Only completed sweeps swapped the actual surfaces, once per component.
  let componentUpdates = state[stateOffset + 1u] * ${o}u;
  coefficient = select(initialSurface[initialSurfaceOffset + index],
    alternateSurface[alternateSurfaceOffset + index], (componentUpdates & 1u) != 0u);
}
drawCoefficients[destination] = coefficient;
if (index == 0u) {
  iterationLimits[iterationLimitsOffset + RESAMPLE_INDEX] =
    select(0u, 1u, searchLimit != 0u || state[stateOffset] == ${t.iterationLimitCode}u);
}`})}function J(e,t,n,r,a){let{parameters:o,output:l}=r,u=r.responses.length;return i(e,{id:`${t}-coefficient-confidence-interval`,operation:K,variant:`coefficient-confidence-interval`,invocationCount:n,bindings:[{name:`drawCoefficients`,view:a.coefficients,type:`f32`,access:`read`},{name:`iterationLimits`,view:a.iterationLimits,type:`u32`,access:`read`},...o?[{name:`level`,view:o,type:`f32`,access:`read`}]:[],{name:`bounds`,view:l.bounds,type:`f32`,access:`read_write`},{name:`validity`,view:l.validity,type:`u32`,access:`read_write`},{name:`validCount`,view:l.validCount,type:`u32`,access:`read_write`},{name:`iterationLimitReached`,view:l.status.iterationLimitReached,type:`u32`,access:`read_write`}],declarations:`${s}
${c}
fn interpolateOrderStatistics(endpoint: f32, inward: f32, fraction: f32) -> f32 {
  if ((endpoint < 0.0 && inward > 0.0) || (endpoint > 0.0 && inward < 0.0)) {
    return (1.0 - fraction) * endpoint + fraction * inward;
  }
  return clamp(endpoint + (inward - endpoint) * fraction, min(endpoint, inward), max(endpoint, inward));
}`,body:`if (index == 0u) {
  var hitLimit = 0u;
  for (var draw = 0u; draw < ${u}u; draw++) {
    hitLimit |= iterationLimits[iterationLimitsOffset + draw];
  }
  iterationLimitReached[iterationLimitReachedOffset] = hitLimit;
}
var sorted: array<f32, ${u}>;
var count = 0u;
for (var draw = 0u; draw < ${u}u; draw++) {
  let coefficient = drawCoefficients[drawCoefficientsOffset + draw * ${n}u + index];
  if (!isFiniteBits(coefficient)) { continue; }
  var rank = count;
  while (rank > 0u) {
    let preceding = sorted[rank - 1u];
    if (preceding <= coefficient) { break; }
    sorted[rank] = preceding;
    rank -= 1u;
  }
  sorted[rank] = coefficient;
  count += 1u;
}
let result = boundsOffset + 2u * index;
validCount[validCountOffset + index] = count;
bounds[result] = getNaN();
bounds[result + 1u] = getNaN();
validity[validityOffset + index] = 0u;
let confidenceLevel: f32 = ${o?`level[levelOffset]`:U};
let levelBits = bitcast<u32>(confidenceLevel);
if (count != ${u}u || levelBits == 0u || levelBits > 0x3f800000u) { return; }
let lastRank = count - 1u;
// Measure both ranks inward from their respective ends. Subtracting the tail
// from lastRank in float32 can erase a small but nonzero interpolation weight.
let tailPosition = (0.5 - 0.5 * confidenceLevel) * f32(lastRank);
let tailRank = u32(tailPosition);
let nextRank = tailRank + 1u;
let fraction = tailPosition - f32(tailRank);
bounds[result] = interpolateOrderStatistics(sorted[tailRank], sorted[nextRank], fraction);
bounds[result + 1u] = interpolateOrderStatistics(sorted[lastRank - tailRank], sorted[lastRank - nextRank], fraction);
validity[validityOffset + index] = 1u;`})}var ge=268435456,_e=`
// At most 128 squares of terms below 2^60 sum to less than 2^127.
const INFERENCE_MAXIMUM_NATIVE_TERM_BITS: u32 = 0x5d800000u;
// Use scaling for small sums. At 2^-94, even 128 subnormal terms are below half an ULP.
const INFERENCE_MINIMUM_NATIVE_SUM_BITS: u32 = 0x10800000u;

struct InferenceMagnitude {
  significand: f32,
  exponent: i32,
}

// Decode positive, finite, nonzero float32 words without arithmetic on subnormals.
fn normalizeInferenceMagnitude(magnitude: u32) -> InferenceMagnitude {
  let biasedExponent = magnitude >> 23u;
  if (biasedExponent != 0u) {
    return InferenceMagnitude(bitcast<f32>(0x3f800000u | (magnitude & 0x007fffffu)),
      i32(biasedExponent) - 127);
  }
  let leading = firstLeadingBit(magnitude);
  let fraction = (magnitude << (23u - leading)) & 0x007fffffu;
  return InferenceMagnitude(bitcast<f32>(0x3f800000u | fraction), i32(leading) - 149);
}

// Shift the exponent in bits so the compiler cannot move the scaling past a square.
fn scaleInferenceOperand(value: f32, scaleExponent: i32) -> f32 {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  if (magnitude == 0u || magnitude >= 0x7f800000u) { return value; }
  let normalized = normalizeInferenceMagnitude(magnitude);
  let exponent = normalized.exponent - scaleExponent + 127;
  if (exponent <= 0) { return 0.0; }
  return bitcast<f32>((bits & 0x80000000u) | (u32(exponent) << 23u) |
    (bitcast<u32>(normalized.significand) & 0x007fffffu));
}

fn inferenceInfinity() -> f32 {
  var bits = 0x7f800000u;
  return bitcast<f32>(bits);
}

// Restore a power of two, rounding directly to subnormal words when necessary.
fn restoreInferenceMagnitude(value: f32, scaleExponent: i32) -> f32 {
  let bits = bitcast<u32>(value);
  let restoredExponent = i32(bits >> 23u) + scaleExponent;
  if (restoredExponent >= 255) { return inferenceInfinity(); }
  if (restoredExponent > 0) {
    return bitcast<f32>((u32(restoredExponent) << 23u) | (bits & 0x007fffffu));
  }
  if (restoredExponent < -23) { return 0.0; }
  let shift = u32(1 - restoredExponent);
  let significand = 0x00800000u | (bits & 0x007fffffu);
  let units = significand >> shift;
  let remainder = significand & ((1u << shift) - 1u);
  let midpoint = 1u << (shift - 1u);
  let roundUp = remainder > midpoint || (remainder == midpoint && (units & 1u) != 0u);
  let roundedUnits = u32(units + select(0u, 1u, roundUp));
  return bitcast<f32>(roundedUnits);
}`,ve=`
// Use units of 2^-299: every squared residual and every float32 variance midpoint
// multiplied by a positive float32 degree count is an integer in these units.
// 18 words cover 128 residual squares even with a difference of opposite extrema.
const INFERENCE_SQUARE_WORDS: u32 = 18u;

fn inferenceSignificand(magnitude: u32) -> u32 {
  return (magnitude & 0x007fffffu) | select(0u, 0x00800000u, magnitude >= 0x00800000u);
}

// A finite magnitude equals its integer significand times 2^(shift - 149).
fn inferenceShift(magnitude: u32) -> u32 {
  return max(1u, magnitude >> 23u) - 1u;
}

fn multiplyInferenceSignificands(left: u32, right: u32) -> vec2u {
  let leftLow = left & 0xffffu;
  let rightLow = right & 0xffffu;
  let leftHigh = left >> 16u;
  let rightHigh = right >> 16u;
  let low = leftLow * rightLow;
  let cross = leftHigh * rightLow + leftLow * rightHigh;
  let middle = (low >> 16u) + (cross & 0xffffu);
  return vec2u((low & 0xffffu) | (middle << 16u),
    leftHigh * rightHigh + (cross >> 16u) + (middle >> 16u));
}

fn shiftInferenceProduct(product: vec2u, shift: u32) -> vec3u {
  if (shift == 0u) { return vec3u(product.x, product.y, 0u); }
  return vec3u(product.x << shift, (product.y << shift) | (product.x >> (32u - shift)),
    product.y >> (32u - shift));
}

fn accumulateInferenceProduct(
  squares: ptr<function, array<u32, 18>>,
  product: vec2u, shift: u32, subtract: bool
) {
  if (product.x == 0u && product.y == 0u) { return; }
  let parts = shiftInferenceProduct(product, shift % 32u);
  let firstWord = shift / 32u;
  var carry = 0u;
  for (var word = firstWord; word < INFERENCE_SQUARE_WORDS; word++) {
    if (word >= firstWord + 3u && carry == 0u) { break; }
    var part = 0u;
    if (word < firstWord + 3u) { part = parts[word - firstWord]; }
    let previous = (*squares)[word] | 0u;
    if (subtract) {
      let difference = previous - part;
      (*squares)[word] = difference - carry;
      carry = select(0u, 1u, previous < part || difference < carry);
    } else {
      let sum = previous + part;
      (*squares)[word] = sum + carry;
      carry = select(0u, 1u, sum < previous || sum + carry < sum);
    }
  }
}

fn accumulateInferenceResidual(squares: ptr<function, array<u32, 18>>, observed: u32, fitted: u32) {
  let observedMagnitude = observed & 0x7fffffffu;
  let fittedMagnitude = fitted & 0x7fffffffu;
  let left = inferenceSignificand(observedMagnitude);
  let right = inferenceSignificand(fittedMagnitude);
  let leftShift = inferenceShift(observedMagnitude);
  let rightShift = inferenceShift(fittedMagnitude);
  // Expand (observed - fitted)^2 exactly, including differences with a wide exponent gap.
  accumulateInferenceProduct(squares, multiplyInferenceSignificands(left, left), 2u * leftShift + 1u, false);
  accumulateInferenceProduct(squares, multiplyInferenceSignificands(right, right), 2u * rightShift + 1u, false);
  let sameSign = ((observed ^ fitted) & 0x80000000u) == 0u;
  accumulateInferenceProduct(squares, multiplyInferenceSignificands(left, right), leftShift + rightShift + 2u, sameSign);
}

fn inferenceRoundsAbove(
  squares: ptr<function, array<u32, 18>>, lower: u32, degrees: u32
) -> bool {
  // Compare with the exact midpoint between lower and its successor (including infinity).
  let midpoint = 2u * inferenceSignificand(lower) + 1u;
  let shift = inferenceShift(lower) + inferenceShift(degrees);
  let parts = shiftInferenceProduct(
    multiplyInferenceSignificands(midpoint, inferenceSignificand(degrees)), shift % 32u);
  let firstWord = shift / 32u;
  for (var position = INFERENCE_SQUARE_WORDS; position > 0u; position--) {
    let word = position - 1u;
    var threshold = 0u;
    if (word >= firstWord && word < firstWord + 3u) { threshold = parts[word - firstWord]; }
    if ((*squares)[word] != threshold) { return (*squares)[word] > threshold; }
  }
  return (lower & 1u) != 0u;
}

fn roundInferenceVariance(squares: ptr<function, array<u32, 18>>, degrees: u32) -> f32 {
  var lower = 0u;
  var upper = 0x7f800000u;
  while (lower < upper) {
    let candidate = lower + (upper - lower) / 2u;
    if (inferenceRoundsAbove(squares, candidate, degrees)) { lower = candidate + 1u; }
    else { upper = candidate; }
  }
  return bitcast<f32>(lower);
}`;function ye(e,t,n,r){let{id:a,props:c}=t,l=c.inference,d=c.response.length,f=c.predictorCount+1,p=d*d*f,h=u(e,`${a}-response-smoother-first`,`float32`,p),g=u(e,`${a}-response-smoother-second`,`float32`,p),_=S({...c,parameters:n}),v=x(c,{sphereRadius:t.sphereRadius});return m(a,e,Object.values(l.output)),{initialize:()=>i(e,{id:`${a}-initialize-response-smoother`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,variant:`initialize-full-inference`,invocationCount:p,bindings:[{name:`smoother`,view:h,type:`f32`,access:`read_write`}],body:`smoother[smootherOffset + index] = 0.0;`}),advance:(t,n)=>{let o=i(e,{id:`${a}-response-smoother-${t}-${n}`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,variant:`full-backfit-smoother`,invocationCount:d*d,bindings:[..._,{name:`source`,view:h,type:`f32`,access:`read`},{name:`destination`,view:g,type:`f32`,access:`read_write`},{name:`state`,view:r,type:`u32`,access:`read`}],declarations:v,body:`let focus = index / ${d}u; let responseRow = index % ${d}u; let base = index * ${f}u; for (var component = 0u; component < ${f}u; component++) { destination[destinationOffset + base + component] = source[sourceOffset + base + component]; } if (state[stateOffset] != 3u || !included(focus) || !included(responseRow)) { return; }
let bandwidth = parameters[parametersOffset + ${n+1}u]; var denominator = 0.0; var numerator = 0.0;
for (var row = 0u; row < ${d}u; row++) { if (!included(row)) { continue; } let value = predictor(row, ${n}u); let weight = spatialWeight(focus,row,bandwidth); denominator += weight * value * value; var partial = select(0.0,1.0,row == responseRow); for (var other = 0u; other < ${f}u; other++) { if (other != ${n}u) { partial -= predictor(row,other) * source[sourceOffset + (row * ${d}u + responseRow) * ${f}u + other]; } } numerator += weight * value * partial; }
destination[destinationOffset + base + ${n}u] = select(getNaN(),numerator / denominator,denominator > 0.0);`});return[h,g]=[g,h],o},finish:()=>[i(e,{id:`${a}-full-inference-summary`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,variant:`full-inference-summary`,invocationCount:1,bindings:[{name:`smoother`,view:h,type:`f32`,access:`read`},{name:`predictors`,view:c.predictors,type:`f32`,access:`read`},{name:`response`,view:c.response,type:`f32`,access:`read`},{name:`fitted`,view:c.output.fitted,type:`f32`,access:`read`},{name:`codes`,view:c.output.status.codes,type:`u32`,access:`read`},{name:`summary`,view:l.output.summary,type:`f32`,access:`read_write`},{name:`status`,view:l.output.status,type:`u32`,access:`read_write`}],declarations:`${s}\n${o}\n${_e}\n${ve}`,body:`status[statusOffset] = 1u; for (var slot = 0u; slot < 4u; slot++) { summary[summaryOffset + slot] = getNaN(); } var trace = 0.0; var traceSquared = 0.0; var residualSquares = 0.0; var count = 0u;
var largeResiduals = false;
var maximumResidualBits = 0u;
var maximumTinyOperandBits = 0u;
for (var focus = 0u; focus < ${d}u; focus++) {
  let code = codes[codesOffset + focus];
  if (code == 1u) { continue; }
  if (code != 0u) { return; }
  count++;
  if (!largeResiduals) {
    let observed = response[responseOffset + focus];
    let predicted = fitted[fittedOffset + focus];
    let observedBits = bitcast<u32>(observed);
    let predictedBits = bitcast<u32>(predicted);
    let oppositeSigns = ((observedBits ^ predictedBits) & 0x80000000u) != 0u;
    let operandMagnitude = max(observedBits & 0x7fffffffu, predictedBits & 0x7fffffffu);
    if (oppositeSigns && operandMagnitude >= 0x7f000000u) {
      // A subtraction of opposite signs can exceed float32 at this magnitude (2^127).
      largeResiduals = true;
    } else {
      let residual = observed - predicted;
      let residualBits = bitcast<u32>(residual) & 0x7fffffffu;
      if (residualBits >= INFERENCE_MAXIMUM_NATIVE_TERM_BITS) {
        largeResiduals = true;
      } else {
        residualSquares += residual * residual;
        maximumResidualBits = max(maximumResidualBits, residualBits);
        // Even if subtraction flushes a subnormal, differing stored operands
        // at this magnitude can be rebased and subtracted in the normal range.
        if (observedBits != predictedBits && operandMagnitude < 0x0d800000u) {
          maximumTinyOperandBits = max(maximumTinyOperandBits, operandMagnitude);
        }
      }
    }
  }
for (var responseRow = 0u; responseRow < ${d}u; responseRow++) { var influence = 0.0; for (var column = 0u; column < ${f}u; column++) { var value = 1.0; if (column > 0u) { value = predictors[predictorsOffset + focus * ${f-1}u + column - 1u]; } influence += value * smoother[smootherOffset + (focus * ${d}u + responseRow) * ${f}u + column]; } traceSquared += influence * influence; if (focus == responseRow) { trace += influence; } } }
let degrees = f32(count) - ${l.varianceConvention===`smoother-df`?`(2.0 * trace - traceSquared)`:`trace`};
var variance = getNaN();
let degreesBits = bitcast<u32>(degrees);
let residualSquareBits = bitcast<u32>(residualSquares);
let varianceExponent = i32(residualSquareBits >> 23u) - i32(degreesBits >> 23u);
let residualMagnitude = max(maximumResidualBits, maximumTinyOperandBits);
let positiveDegrees = degreesBits > 0u && degreesBits < 0x7f800000u;
if (!largeResiduals && (!positiveDegrees || residualMagnitude == 0u ||
    (residualSquareBits >= INFERENCE_MINIMUM_NATIVE_SUM_BITS &&
      degreesBits >= 0x00800000u && degreesBits < 0x7e800000u &&
      varianceExponent >= -125 && varianceExponent <= 126))) {
  variance = residualSquares / degrees;
} else if (positiveDegrees) {
  // Use exact integer products only outside the ordinary float32 range.
  var residualWords: array<u32, 18>;
  var finiteResiduals = true;
  for (var focus = 0u; focus < ${d}u; focus++) {
    if (codes[codesOffset + focus] != 0u) { continue; }
    let observed = bitcast<u32>(response[responseOffset + focus]);
    let fittedValue = bitcast<u32>(fitted[fittedOffset + focus]);
    if (observed == fittedValue) { continue; }
    let magnitude = max(observed & 0x7fffffffu, fittedValue & 0x7fffffffu);
    if (magnitude >= 0x7f800000u) {
      finiteResiduals = false;
      variance = select(inferenceInfinity(), getNaN(), magnitude > 0x7f800000u);
      break;
    }
    accumulateInferenceResidual(&residualWords, observed, fittedValue);
  }
  if (finiteResiduals) { variance = roundInferenceVariance(&residualWords, degreesBits); }
} else if (degreesBits == 0u) {
  variance = inferenceInfinity();
}
summary[summaryOffset] = trace; summary[summaryOffset + 1u] = traceSquared; summary[summaryOffset + 2u] = variance; summary[summaryOffset + 3u] = degrees; status[statusOffset] = select(2u,0u,count > 0u && positiveDegrees && variance >= 0.0 && isFiniteValue(variance) && isFiniteValue(traceSquared));`}),i(e,{id:`${a}-full-inference-publish`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,variant:`full-inference-publish`,invocationCount:d*f,bindings:[{name:`smoother`,view:h,type:`f32`,access:`read`},{name:`predictors`,view:c.predictors,type:`f32`,access:`read`},{name:`codes`,view:c.output.status.codes,type:`u32`,access:`read`},{name:`summary`,view:l.output.summary,type:`f32`,access:`read`},{name:`status`,view:l.output.status,type:`u32`,access:`read`},{name:`standardErrors`,view:l.output.standardErrors,type:`f32`,access:`read_write`},{name:`effective`,view:l.output.effectiveParameters,type:`f32`,access:`read_write`}],declarations:`${s}\n${_e}`,body:`let focus = index / ${f}u; let column = index % ${f}u; standardErrors[standardErrorsOffset + index] = getNaN(); if (focus == 0u) { effective[effectiveOffset + column] = getNaN(); } if (status[statusOffset] != 0u) { return; }
if (codes[codesOffset + focus] == 0u) {
  var sum = 0.0;
  var maximumDerivativeBits = 0u;
  for (var responseRow = 0u; responseRow < ${d}u; responseRow++) {
    let derivative = smoother[smootherOffset + (focus * ${d}u + responseRow) * ${f}u + column];
    let magnitude = bitcast<u32>(derivative) & 0x7fffffffu;
    maximumDerivativeBits = max(maximumDerivativeBits, magnitude);
    if (magnitude < INFERENCE_MAXIMUM_NATIVE_TERM_BITS) { sum += derivative * derivative; }
  }
  let variance = summary[summaryOffset + 2u];
  let varianceBits = bitcast<u32>(variance);
  let sumBits = bitcast<u32>(sum);
  let exponentTotal = i32(sumBits >> 23u) + i32(varianceBits >> 23u) - 254;
  if (maximumDerivativeBits >= 0x7f800000u) {
    standardErrors[standardErrorsOffset + index] = sqrt(bitcast<f32>(maximumDerivativeBits));
  } else if (maximumDerivativeBits == 0u || varianceBits == 0u) {
    standardErrors[standardErrorsOffset + index] = 0.0;
  } else if (maximumDerivativeBits < INFERENCE_MAXIMUM_NATIVE_TERM_BITS &&
      sumBits >= INFERENCE_MINIMUM_NATIVE_SUM_BITS &&
      varianceBits >= 0x00800000u && exponentTotal >= -126 && exponentTotal <= 126) {
    standardErrors[standardErrorsOffset + index] = sqrt(max(0.0, sum * variance));
  } else {
    let scaleExponent = normalizeInferenceMagnitude(maximumDerivativeBits).exponent;
    var scaledSquares = 0.0;
    for (var responseRow = 0u; responseRow < ${d}u; responseRow++) {
      let derivative = smoother[smootherOffset + (focus * ${d}u + responseRow) * ${f}u + column];
      let scaled = scaleInferenceOperand(derivative, scaleExponent);
      scaledSquares += scaled * scaled;
    }
    // Apply the variance to the normalized sum and take the root before restoring the
    // combined exponent. The coefficient variance itself need not fit in float32.
    let normalizedSum = normalizeInferenceMagnitude(bitcast<u32>(scaledSquares));
    let normalizedVariance = normalizeInferenceMagnitude(varianceBits);
    let exponent = normalizedSum.exponent + normalizedVariance.exponent;
    let oddExponent = exponent & 1;
    let oddFactor = select(1.0, 2.0, oddExponent != 0);
    let root = sqrt(normalizedSum.significand * normalizedVariance.significand * oddFactor);
    standardErrors[standardErrorsOffset + index] = restoreInferenceMagnitude(root,
      scaleExponent + (exponent - oddExponent) / 2);
  }
}
if (focus == 0u) { var count = 0.0; for (var row = 0u; row < ${d}u; row++) { if (codes[codesOffset + row] != 0u) { continue; } var value = 1.0; if (column > 0u) { value = predictors[predictorsOffset + row * ${f-1}u + column - 1u]; } count += value * smoother[smootherOffset + (row * ${d}u + row) * ${f}u + column]; } effective[effectiveOffset + column] = count; }`})]}}var Y=`GPUMultiscaleGeographicallyWeightedRegression`,X=4,Z=7,be=3;function xe(e,t){return t?.searchMethod===`golden-section`?(t.maximumSearchIterations??30)+2:e}function Se(e,t,n,r){l(e,!t||n,`bandwidthSelection requires bandwidthCandidates`),l(e,t?.criterion===void 0||[`leave-one-out`,`AICc`].includes(t.criterion),`bandwidthSelection.criterion must be leave-one-out or AICc`),l(e,t?.searchMethod===void 0||[`finite-grid`,`golden-section`].includes(t.searchMethod),`bandwidthSelection.searchMethod must be finite-grid or golden-section`);let i=t?.searchMethod===`golden-section`;l(e,!i||r===2,`golden-section bandwidthCandidateCount must be 2 (lower and upper bounds)`),t?.maximumSearchIterations!==void 0&&(l(e,i,`maximumSearchIterations requires golden-section searchMethod`),g(e,`maximumSearchIterations`,t.maximumSearchIterations),h(e,`maximumSearchIterations`,t.maximumSearchIterations,64))}function Ce(e,t,n){let r=n?.searchMethod===`golden-section`?3:t,i=n?.maximumSearchIterations??30,a=xe(t,n);return{"bandwidth scores":e*r*X,"bandwidth partials":j(e).tileCount*r*X,"bandwidth totals":r*X,"bandwidth table":a*be,"bandwidth bounds":Z,"bandwidth ladders":1+i*Z,"bandwidth state":12,"bandwidth golden-section state":8,"bandwidth dispatch gate":12}}function we(e,t,n,r,i){let a=i?.searchMethod===`golden-section`,o=a?3:r,s=i?.maximumSearchIterations??30,c=xe(r,i),l=j(n);p(e.device,t,`bandwidth scores`,n*o*X*4,`reduce rows or bandwidthCandidateCount`);let d=(n,r)=>u(e,`${t}-selection-${n}`,`float32`,r);return{golden:a,width:o,maximumIterations:s,tableRows:c,tableStride:be,layout:l,scores:d(`scores`,n*o*X),partials:d(`partials`,l.tileCount*o*X),totals:d(`totals`,o*X),table:d(`table`,c*be),bounds:d(`bounds`,Z),ladders:d(`ladders`,1+s*Z),searchState:d(`state`,12)}}function Te(e,t){let{id:n,workspace:a,rows:o,column:l}=t,{golden:u,width:d,maximumIterations:f,tableRows:p,layout:m,scores:h,partials:g,totals:_,table:v,bounds:y,ladders:b,searchState:x}=a,S=t.selection?.criterion===`AICc`,ee=2**-Math.ceil(Math.log2(o)/2),te=1/(ee*ee),C=(e,t,n=`f32`)=>({name:e,view:t,type:n,access:`read`}),w=(e,t)=>({name:e,view:t,type:`f32`,access:`read_write`}),T=[],E=`${s}\n${c}`;u&&T.push(i(e,{id:`${n}-bounds`,operation:Y,variant:`selection-bounds`,invocationCount:Z,bindings:[C(`candidates`,t.candidates),w(`bounds`,y),w(`ladders`,b)],declarations:E,body:`let lower = candidates[candidatesOffset + ${l*2}u];
let upper = candidates[candidatesOffset + ${l*2+1}u];
let valid = lower > 0.0 && upper >= lower && isFiniteBits(lower) && isFiniteBits(upper);
let field = index;
var value = 0.0;
  if (field == 2u) { value = 2.0; }
  if (field == 4u) { value = select(getNaN(), lower, valid); }
  if (field == 5u) { value = select(getNaN(), upper, valid); }
  bounds[boundsOffset + field] = value;
  ladders[laddersOffset + 1u + field] = value;
if (index == 0u) { ladders[laddersOffset] = 0.0; }`}));let O=u?re(e,{id:n,operation:Y,rowCount:o,tileRows:m.tileRowCount,tileCount:m.tileCount,candidateWidth:d,maximumIterations:f,tableRowCount:p,callerBoundsOnly:!0,probeUpperBound:!0,runningState:t.state,dispatchShapes:[[o],[m.tileCount,64],[d],[d*X]],common:`${E}
const ROW_COUNT: u32 = ${o}u;
const TILE_ROWS: u32 = ${m.tileRowCount}u;
const TILE_COUNT: u32 = ${m.tileCount}u;
const TABLE_ROWS: u32 = ${p}u;
const TABLE_STRIDE: u32 = ${be}u;
const HEADER: u32 = 4u;
const PARAMETER_LENGTH: u32 = ${Z}u;
const MAXIMUM_NEIGHBORS: u32 = 1u;
const P: u32 = 1u;
const SENTINEL: f32 = 3.402823e38;`,candidateDeclarations:``,focalRowWGSL:``,hasGrid:!1,candidateBindings:[],rowValid:t.state,ladders:b,parameters:y,candidateScratch:h,tileCandidates:g,candidateTable:v,searchState:x}):void 0,j=O?void 0:r(e,{id:`${n}-backfit-dispatch`,operation:Y,shapes:[[o],[m.tileCount,64],[d],[d*X]]});O&&T.push(...O.setupNodes),j&&T.push(i(e,{id:`${n}-backfit-gate`,operation:Y,variant:`selection-backfit-gate`,invocationCount:1,bindings:[C(`state`,t.state,`u32`),j.binding],body:`if (state[stateOffset] == 3u) { ${j.armWGSL} } else { ${j.disarmWGSL} }`}));for(let r=0;r<(u?f:1);r++){let a=`${n}-pass-${r}`,s=O?.gate??j;T.push(i(e,{id:`${a}-evaluate`,operation:Y,variant:`selection-evaluate`,invocationCount:o,...s?.getGate(0),bindings:[C(`positions`,t.positions),C(`pairs`,t.pairs),C(`candidates`,u?b:t.candidates),w(`scores`,h),C(`state`,t.state,`u32`),...t.gridBindings],declarations:t.common,body:`for (var candidate = 0u; candidate < ${d}u; candidate++) {
  let slot = scoresOffset + (index * ${d}u + candidate) * 4u;
  for (var field = 0u; field < 4u; field++) { scores[slot + field] = 0.0; }
  ${u?`let candidateBlock = candidatesOffset + 1u + u32(candidates[candidatesOffset]) * ${Z}u;
  if (candidate >= u32(candidates[candidateBlock + 2u])) { continue; }
  let bandwidth = candidates[candidateBlock + 4u + candidate];`:`let bandwidth = candidates[candidatesOffset + ${l*t.candidateCount}u + candidate];`}
  if (state[stateOffset] != 3u || !isActive(index)) { continue; }
  scores[slot + 2u] = 1.0;
  scores[slot + 3u] = 1.0;
  if (!(bandwidth > 0.0) || !isFiniteBits(bandwidth)) { continue; }
  var numerator = 0.0; var denominator = 0.0;
  let focus = index;
  let origin = getPosition(focus);
  ${ne(`${S?``:`if (row == focus) { continue; }`}
    let weight = spatialWeight(focus, row, bandwidth);
    if (!(weight > 0.0)) { continue; }
    let value = pairs[pairsOffset + 2u * row + 1u];
    numerator += weight * value * pairs[pairsOffset + 2u * row];
    denominator += weight * value * value;`,t.hasGrid,`isActive(row)`)}
  if (!(denominator > 0.0) || !isFiniteBits(denominator)) { continue; }
  let value = pairs[pairsOffset + 2u * focus + 1u];
  // Form the coefficient first: value * numerator can overflow while both the coefficient
  // and the fitted contribution remain finite.
  let coefficient = numerator / denominator;
  let residual = pairs[pairsOffset + 2u * focus] - value * coefficient;
  if (!isFiniteBits(residual)) { continue; }
  ${S?`let scaledResidual = residual * f32(${ee});
  scores[slot] = scaledResidual * scaledResidual;`:`scores[slot] = residual * residual;`}
  scores[slot + 1u] = ${S?`value * value / denominator`:`0.0`};
  scores[slot + 3u] = 0.0;
}`})),T.push(...A(e,{id:a,operation:Y,variant:`selection-sum`,rowCount:o,layout:m,sumCount:d*X,bindings:[C(`scores`,h)],partial:g,output:_,tileGate:s?.getGate(1),mergeGate:s?.getGate(3),declarations:`fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  for (var term = 0u; term < TERM_COUNT; term++) { (*terms)[term] += scores[scoresOffset + row * TERM_COUNT + term]; }
}`})),T.push(i(e,{id:`${a}-score`,operation:Y,variant:`selection-score`,invocationCount:d,...s?.getGate(2),bindings:[C(`totals`,_),C(`candidates`,u?b:t.candidates),w(`table`,v)],declarations:E,body:`${u?`let cursor = u32(candidates[candidatesOffset]);
let candidateBlock = candidatesOffset + 1u + cursor * ${Z}u;
if (index >= u32(candidates[candidateBlock + 2u])) { return; }
let bandwidth = candidates[candidateBlock + 4u + index];
let tableRow = select(cursor + 2u, index, cursor == 0u);`:`let bandwidth = candidates[candidatesOffset + ${l*t.candidateCount}u + index];
let tableRow = index;`}
let base = totalsOffset + index * 4u;
let residualSquares = totals[base]; let trace = totals[base + 1u]; let count = totals[base + 2u];
var score = getNaN();
if (count > 0.0 && totals[base + 3u] == 0.0 && isFiniteBits(residualSquares)) {
  ${S?`let degrees = count - trace - 2.0;
  let variance = residualSquares * (f32(${te}) / count);
  if (degrees > 0.0 && isFiniteBits(trace) && isFiniteBits(variance)) {
    score = count * log(max(variance, ${k})) + count * log(6.283185307179586) + count * (count + trace) / degrees;
  }`:`score = residualSquares;`}
}
let slot = tableOffset + tableRow * 3u;
table[slot] = bandwidth; table[slot + 1u] = score; table[slot + 2u] = 0.0;`})),O&&T.push(O.createIterationNode(r+1))}return T.push(i(e,{id:`${n}-publish`,operation:Y,variant:`selection-publish`,invocationCount:1,bindings:[C(`table`,v),...u?[C(`searchState`,x)]:[],w(`parameters`,t.parameters),C(`state`,t.state,`u32`),...u&&t.componentSearchIterationLimitReached?[{name:`componentSearchIterationLimitReached`,view:t.componentSearchIterationLimitReached,type:`u32`,access:`read_write`}]:[]],declarations:E,body:`if (state[stateOffset] != 3u) { return; }
var best = getNaN();
${u?`let row = i32(searchState[searchStateOffset + ${D.OPTIMUM_ROW}u]);
if (row >= 0 && row < ${p}) {
  let slot = tableOffset + u32(row) * 3u;
  if (isFiniteBits(table[slot + 1u])) { best = table[slot]; }
}`:`var bestScore = 3.402823e38;
for (var candidate = 0u; candidate < ${t.candidateCount}u; candidate++) {
  let slot = tableOffset + candidate * 3u;
  let score = table[slot + 1u];
  if (isFiniteBits(score) && score < bestScore) { bestScore = score; best = table[slot]; }
}`}
parameters[parametersOffset + ${l+1}u] = best;
${u&&t.componentSearchIterationLimitReached?`if (isFiniteBits(best) && searchState[searchStateOffset + ${D.CONVERGED}u] == 0.0) {
  componentSearchIterationLimitReached[componentSearchIterationLimitReachedOffset + ${l}u] = 1u;
}`:``}`})),T}function Ee(e,t){let{id:n,predictorCount:r}=t,a=r+1,s=r*r+r,c=j(t.rowCount);p(e.device,n,`globalFitPartial`,De(t.rowCount,r)*4,`reduce rowCount or predictorCount`);let l=u(e,`${n}-global-partial`,`float32`,De(t.rowCount,r)),d=u(e,`${n}-global-sample`,`float32`,3),f=u(e,`${n}-global-deviations`,`float32`,a),m=u(e,`${n}-global-moments`,`float32`,s),h={name:`sample`,view:d,type:`f32`,access:`read`},g={name:`deviations`,view:f,type:`f32`,access:`read`},_=t.declarations.replace(/^const ROW_COUNT:.*$/m,``),v=`
// Bound response magnitudes below 4 before subtracting, including opposite finite extremes.
// Keep both powers normal and ldexp's exponent in [-126, 126], including a zero sample.
fn getGlobalResponseScale() -> f32 {
  let exponent = bitcast<u32>(sample[sampleOffset + 2u]) & 0x7f800000u;
  return bitcast<f32>(clamp(exponent, 0x00800000u, 0x7e800000u));
}
fn getGlobalValue(row: u32, column: u32) -> f32 {
  if (column == 0u) {
    let exponent = i32(bitcast<u32>(getGlobalResponseScale()) >> 23u) - 127;
    return ldexp(response[responseOffset + row], -exponent);
  }
  return predictor(row, column);
}
fn getGlobalReference(column: u32) -> f32 {
  return getGlobalValue(u32(max(sample[sampleOffset + 1u], 1.0)) - 1u, column);
}`,y=`${v}
fn getGlobalDeviation(column: u32) -> f32 {
  return deviations[deviationsOffset + column];
}
fn getGlobalMean(column: u32) -> f32 {
  return getGlobalReference(column) + getGlobalDeviation(column);
}`,b={operation:`GPUMultiscaleGeographicallyWeightedRegression`,rowCount:t.rowCount,layout:c,partial:l};return[...A(e,{...b,id:`${n}-global-sample`,variant:`global-sample`,sumCount:1,maximumCount:2,bindings:t.bindings,output:d,declarations:`${_}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  if (!included(row)) { return; }
  (*terms)[0] += 1.0;
  (*terms)[1] = max((*terms)[1], f32(row + 1u));
  (*terms)[2] = max((*terms)[2], abs(response[responseOffset + row]));
}`}),...A(e,{...b,id:`${n}-global-deviations`,variant:`global-deviations`,sumCount:a,bindings:[...t.bindings,h],output:f,declarations:`${_}
${v}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  if (!included(row)) { return; }
  for (var column = 0u; column < ${a}u; column++) {
    // Normalize before either the tile sum or its pairwise merge: a finite mean can have
    // unnormalized deviation partials larger than float32 (for example 64 * -1e37).
    (*terms)[column] += (getGlobalValue(row, column) - getGlobalReference(column)) / sample[sampleOffset];
  }
}`}),...A(e,{...b,id:`${n}-global-moments`,variant:`global-moments`,sumCount:s,bindings:[...t.bindings,h,g],output:m,declarations:`${_}
${y}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  if (!included(row)) { return; }
  let centeredResponse = (getGlobalValue(row, 0u) - getGlobalReference(0u)) - getGlobalDeviation(0u);
  for (var column = 0u; column < ${r}u; column++) {
    let first = (predictor(row, column + 1u) - getGlobalReference(column + 1u)) - getGlobalDeviation(column + 1u);
    (*terms)[column] += first * centeredResponse;
    for (var other = 0u; other <= column; other++) {
      (*terms)[${r}u + column * ${r}u + other] += first * ((predictor(row, other + 1u) - getGlobalReference(other + 1u)) - getGlobalDeviation(other + 1u));
    }
  }
}`}),i(e,{id:`${n}-global-fit`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,variant:`global-fit`,invocationCount:1,bindings:[...t.bindings,h,g,{name:`moments`,view:m,type:`f32`,access:`read`},{name:`globalFit`,view:t.output,type:`f32`,access:`read_write`}],declarations:`${t.declarations}
${o}
${y}
${M(r,25)}`,body:`for (var column = 0u; column < ${a}u; column++) { globalFit[globalFitOffset + column] = 0.0; }
if (sample[sampleOffset] < ${a}.0) { return; }
var gram: array<f32, ${r*r}>;
var cross: array<f32, ${r}>;
for (var column = 0u; column < ${r}u; column++) {
  cross[column] = moments[momentsOffset + column];
  for (var other = 0u; other <= column; other++) {
    gram[column * ${r}u + other] = moments[momentsOffset + ${r}u + column * ${r}u + other];
  }
}
var equilibration: array<f32, ${r}>;
for (var column = 0u; column < ${r}u; column++) {
  let diagonal = gram[column * ${r+1}u];
  if (!(diagonal > 0.0) || !isFiniteBits(diagonal)) { return; }
  equilibration[column] = inverseSqrt(diagonal);
}
for (var column = 0u; column < ${r}u; column++) {
  cross[column] *= equilibration[column];
  for (var other = 0u; other <= column; other++) { gram[column * ${r}u + other] *= equilibration[column] * equilibration[other]; }
}
if (!choleskyFactor_${r}(&gram)) { return; }
choleskySolve_${r}(&gram, &cross);
var intercept = getGlobalMean(0u);
for (var column = 0u; column < ${r}u; column++) {
  let scaledSlope = cross[column] * equilibration[column];
  let slope = scaledSlope * getGlobalResponseScale();
  if (!isFiniteBits(slope)) { return; }
  globalFit[globalFitOffset + column + 1u] = slope;
  intercept -= scaledSlope * getGlobalMean(column + 1u);
}
intercept *= getGlobalResponseScale();
if (isFiniteBits(intercept)) { globalFit[globalFitOffset] = intercept; }`})]}function De(e,t){return j(e).tileCount*Math.max(3,t*t+t)}var Oe=256,Q=256,ke=256,Ae=1024,$={CONVERGED:0,EXCLUDED:1,SINGULAR:2,ITERATION_LIMIT:3,NUMERICAL_FAILURE:4};function je(e){switch(e){case $.CONVERGED:return`converged`;case $.EXCLUDED:return`excluded`;case $.SINGULAR:return`singular`;case $.ITERATION_LIMIT:return`iteration-limit`;case $.NUMERICAL_FAILURE:return`numerical-failure`;default:return`unknown`}}var Me=class{id;estimatedCommandNodeCount;spatialContext;sphereRadius;props;constructor(t){let n=d(t,[`id`,`spatialContext`,`positions`,`predictors`,`predictorCount`,`response`,`mask`,`parameters`,`kernel`,`maximumIterations`,`indexGridSize`,`gaussianCutoff`,`bandwidthSelection`,`bandwidthConfidenceInterval`,`coefficientConfidenceInterval`,`bandwidthCandidates`,`bandwidthCandidateCount`,`noiseVariance`,`inference`,`output`]),r=d(n.output,[`coefficients`,`fitted`,`status`,`selectedBandwidths`,`partialResponses`,`conditionalStandardErrors`]),i=n.inference&&d(n.inference,[`varianceConvention`,`output`]),a=n.indexGridSize,o=a&&Object.freeze([a[0],a[1]]);this.id=n.id??`multiscale-geographically-weighted-regression`;let s=n.bandwidthConfidenceInterval&&d(n.bandwidthConfidenceInterval,[`parameters`,`output`]);s&&l(this.id,!!s.output,`bandwidthConfidenceInterval.output requires bounds and validity views`),this.spatialContext=T(this.id,n.spatialContext,{...w,measure:`distance`}),this.sphereRadius=this.spatialContext.metric===`great-circle`?E(this.spatialContext):null;let c=this.sphereRadius===null&&(n.kernel===`bisquare`||n.gaussianCutoff!==void 0),u=o===!1||!c?void 0:o??O(n.response.length);this.props=Object.freeze({...n,spatialContext:n.spatialContext&&this.spatialContext,indexGridSize:u&&Object.freeze(u),bandwidthSelection:n.bandwidthSelection&&d(n.bandwidthSelection,[`criterion`,`searchMethod`,`maximumSearchIterations`]),bandwidthConfidenceInterval:s&&Object.freeze({...s,output:d(s.output,[`bounds`,`validity`])}),coefficientConfidenceInterval:G(this.id,n.coefficientConfidenceInterval,!!n.bandwidthCandidates,`views`),output:Object.freeze({...r,status:d(r.status,[`codes`,`iterationCount`,`componentSearchIterationLimitReached`])}),inference:i&&Object.freeze({...i,output:d(i.output,[`standardErrors`,`effectiveParameters`,`summary`,`status`])})});let f=this.props;g(this.id,`parameters.length (tolerance plus predictorCount + 1 bandwidths)`,f.parameters.length,f.predictorCount+2),te(this.id,{...f,indexGridSize:o||f.indexGridSize},this.sphereRadius!==null,u?void 0:ee),Se(this.id,f.bandwidthSelection,!!f.bandwidthCandidates,f.bandwidthCandidateCount);let p={id:this.id,contributor:`GPUMultiscaleGeographicallyWeightedRegression`},m=f.bandwidthConfidenceInterval;if(m){z(this.id,!!f.bandwidthCandidates,f.bandwidthSelection?.criterion);let e=f.predictorCount+1;for(let[t,n,r,i]of[[`output.bounds`,m.output.bounds,`float32x2`,e],[`output.validity`,m.output.validity,`uint32`,e],[`parameters`,m.parameters,`float32`,1]]){if(t===`parameters`&&n===void 0)continue;let e=`bandwidthConfidenceInterval.${t}`;_(n,[r],p,e),g(this.id,`${e}.length`,n.length,i,i)}}let b=f.bandwidthCandidates?f.bandwidthSelection?.searchMethod===`golden-section`?3+5*(f.bandwidthSelection.maximumSearchIterations??30):6:0,x=f.coefficientConfidenceInterval,C=f.response.length,D=f.predictorCount+1,ne=f.maximumIterations??32;if(x){for(let[e,t]of x.responses.entries()){let n=`coefficientConfidenceInterval.responses[${e}]`;_(t,[`float32`],p,n),g(this.id,`${n}.length`,t.length,C,C)}let e=C*D,{parameters:t}=x;for(let[n,r,i,a]of[[`output.bounds`,x.output.bounds,`float32x2`,e],[`output.validity`,x.output.validity,`uint32`,e],[`output.validCount`,x.output.validCount,`uint32`,e],[`output.status.iterationLimitReached`,x.output.status.iterationLimitReached,`uint32`,1],...t===void 0?[]:[[`parameters`,t,`float32`,1]]]){let e=`coefficientConfidenceInterval.${n}`;_(r,[i],p,e),g(this.id,`${e}.length`,r.length,a,a)}}if(this.estimatedCommandNodeCount=Oe+ +!!m+ne*(3+D*(3+b+ +!!m+ +!!r.partialResponses))+ +!!r.partialResponses+(x?1+x.responses.length*(258+ne*(3+D*(3+b))):0),v(this.id,this.estimatedCommandNodeCount),f.bandwidthCandidates){let e=f.bandwidthCandidateCount??0;g(this.id,`bandwidthCandidateCount (when bandwidthCandidates is supplied)`,e,1,32),_(f.bandwidthCandidates,[`float32`],this.id);let t=(f.predictorCount+1)*e;g(this.id,`bandwidthCandidates.length ((predictorCount + 1) * bandwidthCandidateCount when candidates are supplied)`,f.bandwidthCandidates.length,t,t)}else l(this.id,f.bandwidthCandidateCount===void 0,`bandwidthCandidateCount requires bandwidthCandidates`);if(x){let e=xe(f.bandwidthCandidateCount,f.bandwidthSelection);h(this.id,`coefficientConfidenceInterval work (responses.length * response.length^2 * design columns * maximumIterations * (1 + bandwidth evaluations))`,x.responses.length*C**2*D*ne*(1+e),me)}l(this.id,!f.output.conditionalStandardErrors||!!f.noiseVariance,`output.conditionalStandardErrors requires noiseVariance`),f.noiseVariance&&(_(f.noiseVariance,[`float32`],this.id),g(this.id,`noiseVariance.length (when noiseVariance is supplied)`,f.noiseVariance.length,1,1));for(let[e,t]of Object.entries(Ne(f.output))){if(!t)continue;let n=e===`coefficients`||e===`conditionalStandardErrors`||e===`partialResponses`,r=n||e===`fitted`||e===`selectedBandwidths`?`float32`:`uint32`,i=e===`iterations`?1:e===`selectedBandwidths`||e===`componentSearchIterationLimitReached`?f.predictorCount+1:f.response.length*(n?f.predictorCount+1:1),a=e===`status`?`status.codes`:e===`iterations`?`status.iterationCount`:e===`componentSearchIterationLimitReached`?`status.${e}`:e;_(t,[r],p,`output.${a}`);let o=e===`iterations`?`one completed-sweep scalar`:e===`selectedBandwidths`||e===`componentSearchIterationLimitReached`?`predictorCount + 1 design columns`:n?`response.length * (predictorCount + 1)`:`response.length rows`;g(this.id,`output.${a}.length (${o})`,t.length,i,i)}if(f.inference){h(this.id,`response.length (when inference is requested)`,f.response.length,128),h(this.id,`inference work: response.length^3 * (predictorCount + 1) * maximumIterations (when inference is requested)`,f.response.length**3*(f.predictorCount+1)*(f.maximumIterations??32),ge),l(this.id,[`residual-df`,`smoother-df`].includes(f.inference.varianceConvention??`residual-df`),`inference.varianceConvention must be residual-df or smoother-df when inference is requested`);for(let[e,t]of Object.entries(f.inference.output)){_(t,[e===`status`?`uint32`:`float32`],this.id);let n=e===`standardErrors`?f.response.length*(f.predictorCount+1):e===`effectiveParameters`?f.predictorCount+1:e===`summary`?4:1,r=e===`standardErrors`?`response.length * (predictorCount + 1)`:e===`effectiveParameters`?`predictorCount + 1 design columns`:e===`summary`?`four inference statistics`:`one inference status scalar`;g(this.id,`inference.output.${e}.length (${r}; when inference is requested)`,t.length,n,n)}}let k=Fe(x),re={...Ne(f.output),"bandwidthConfidenceInterval.output.bounds":m?.output.bounds,"bandwidthConfidenceInterval.output.validity":m?.output.validity,...k,...Object.fromEntries(Object.entries(f.inference?.output??{}).map(([e,t])=>[`inference.output.${e}`,t]))};e(this.id,re,[[`coefficients`,`fitted`,`status`,`iterations`],[`inference.output.summary`,`inference.output.status`],[`bandwidthConfidenceInterval.output.bounds`,`bandwidthConfidenceInterval.output.validity`],...x?[Object.keys(k)]:[],{read:[`fitted`,`status`],write:[`inference.output.summary`,`inference.output.status`]},{read:[`inference.output.summary`,`inference.output.status`,`status`],write:[`inference.output.standardErrors`,`inference.output.effectiveParameters`]}]),y(this.id,re,{...Object.fromEntries(S(f).map(e=>[e.name,e.view])),bandwidthCandidates:f.bandwidthCandidates,noiseVariance:f.output.conditionalStandardErrors?f.noiseVariance:void 0,"bandwidthConfidenceInterval.parameters":m?.parameters,...Pe(x)})}getCommandNodes(e){let{id:r,props:i}=this,a=S(i),o=i.bandwidthConfidenceInterval,s=i.coefficientConfidenceInterval;if(n(e,r,{...Object.fromEntries(a.map(e=>[e.name,e.view])),bandwidthCandidates:i.bandwidthCandidates,noiseVariance:i.output.conditionalStandardErrors?i.noiseVariance:void 0,"bandwidthConfidenceInterval.parameters":o?.parameters,"bandwidthConfidenceInterval.output.bounds":o?.output.bounds,"bandwidthConfidenceInterval.output.validity":o?.output.validity,...Pe(s),...Fe(s),...Ne(i.output),...Object.fromEntries(Object.entries(i.inference?.output??{}).map(([e,t])=>[`inference.output.${e}`,t]))}),!s)return this.getFitCommandNodes(e,r,i).nodes;let c=i.response.length*(i.predictorCount+1),l=s.responses.length*c;t(e.device,r,{"coefficientConfidenceInterval resample coefficients":l,"coefficientConfidenceInterval resample iteration limits":s.responses.length,"coefficientConfidenceInterval matched response":i.response.length,"coefficientConfidenceInterval missing-response flag":1});let{nodes:d,rowStatus:f}=this.getFitCommandNodes(e,r,i),p=u(e,`${r}-resample-matched-response`,`float32`,i.response.length),m=u(e,`${r}-resample-missing-response`,`uint32`,1),h={coefficients:u(e,`${r}-resample-coefficients`,`float32`,l),iterationLimits:u(e,`${r}-resample-iteration-limits`,`uint32`,s.responses.length)};for(let[t,n]of s.responses.entries()){let a=`${r}-coefficient-resample-${t}`;d.push(...q(e,{id:a,originalRowStatus:f,response:n,matchedResponse:p,missingResponse:m,excludedCode:$.EXCLUDED}),...this.getFitCommandNodes(e,a,{...i,response:p,mask:void 0},{workspace:h,resampleIndex:t,missingResponse:m}).nodes)}return d.push(J(e,r,c,s,h)),d}getFitCommandNodes(e,n,a,o){let l=o?void 0:a.bandwidthConfidenceInterval,d=!a.inference,f=!o&&a.inference,p=a.response.length,m=a.predictorCount+1,h=o?void 0:a.output.partialResponses,g=Math.min(ke,Math.max(1,Math.ceil(p*m/Ae))),_=l?xe(a.bandwidthCandidateCount,a.bandwidthSelection):0,v=de(m,_),y=[];l&&y.push([_]);let ee=y.length;h&&y.push([p]);let te=o?[[p*m],[p],[g*Q,Q]]:[];t(e.device,n,{"coefficient surfaces":p*m,"working parameters":m+1,"iteration state":2,"component search flags":m,"convergence partials":3*g,"row pairs":2*p,...Object.fromEntries(b(p,a.indexGridSize??null).map(([e,t])=>[e,t/4])),...f?{"response smoother":p*p*m}:{},...d?{"global fit":m,"global fit partials":De(p,a.predictorCount)}:{},...a.bandwidthCandidates?Ce(p,a.bandwidthCandidateCount,a.bandwidthSelection):{},...l?{"bandwidth confidence interval evaluations":v}:{},...y.length?{"capture dispatch gate":3*y.length}:{},...te.length?{"resample dispatch gate":3*te.length}:{}});let w=a.bandwidthCandidates?we(e,n,a.response.length,a.bandwidthCandidateCount,a.bandwidthSelection):void 0,T=l?u(e,`${n}-bandwidth-interval-evaluations`,`float32`,v):void 0,E=y.length?r(e,{id:`${n}-${l?`bandwidth-interval`:`partial-response`}-capture-dispatch`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,shapes:y}):void 0,D=o?r(e,{id:`${n}-sweep-dispatch`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,shapes:te}):void 0,O=D??E,k=O?.disarmWGSL??``,re=D?.getGate(0),A=D?.getGate(1),j=D?.getGate(2),M=a.response.length,N=a.predictorCount+1,ie=a.maximumIterations??32,ae=u(e,`${n}-first`,`float32`,M*N),oe=u(e,`${n}-second`,`float32`,M*N),se=u(e,`${n}-previous`,`float32`,M*N),P=u(e,`${n}-state`,`uint32`,2),ce=(o?void 0:a.output.status.componentSearchIterationLimitReached)??u(e,`${n}-component-search-limit`,`uint32`,N),F=u(e,`${n}-working-parameters`,`float32`,N+1),le=u(e,`${n}-convergence-partials`,`uint32`,3*g),I=C(e,n,{...a,indexGridSize:a.indexGridSize||void 0},this.sphereRadius),L=I.props,R=I.grid!==void 0,z=S({...L,parameters:F}),B=x(L,{sphereRadius:this.sphereRadius}),V=I.grid?[{name:`cellOffsets`,view:I.grid.cellOffsets,type:`u32`,access:`read`},{name:`sortedIds`,view:I.grid.sortedIds,type:`u32`,access:`read`}]:[],ue=`${x(L,{sphereRadius:this.sphereRadius,grid:L.indexGridSize,neighborhoodOnly:!0})}
fn isActive(row: u32) -> bool { return isFiniteBits(pairs[pairsOffset + 2u * row]); }`,H=R||a.bandwidthCandidates?u(e,`${n}-pairs`,`float32`,2*M):void 0,me=e=>`{\n${ne(e,!0,`isActive(row)`)}\n}`,U=d?u(e,`${n}-global-fit`,`float32`,N):void 0,W=[...I.nodes];U&&W.push(...Ee(e,{id:n,rowCount:M,predictorCount:a.predictorCount,bindings:z.filter(e=>e.name!==`parameters`),declarations:B,output:U})),W.push(i(e,{id:`${n}-initialize`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,variant:`initialize`,invocationCount:M*N,bindings:[{name:`coefficients`,view:ae,type:`f32`,access:`read_write`},{name:`state`,view:P,type:`u32`,access:`read_write`},{name:`componentSearchIterationLimitReached`,view:ce,type:`u32`,access:`read_write`},...O?[O.binding]:[],...o?[{name:`missingResponse`,view:o.missingResponse,type:`u32`,access:`read`}]:[],...U?[{name:`globalFit`,view:U,type:`f32`,access:`read`}]:[]],body:`coefficients[coefficientsOffset + index] = ${U?`globalFit[globalFitOffset + index % ${N}u]`:`0.0`};
if (index < ${N}u) { componentSearchIterationLimitReached[componentSearchIterationLimitReachedOffset + index] = 0u; }
if (index == 0u) { state[stateOffset] = 3u; state[stateOffset + 1u] = 0u; ${O?.armWGSL??``}${o?`
  if (missingResponse[missingResponseOffset] != 0u) {
    state[stateOffset] = ${$.EXCLUDED}u; ${k}
  }`:``} }`})),W.push(i(e,{id:`${n}-parameters`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,variant:`parameters`,invocationCount:N+1,bindings:[{name:`source`,view:a.parameters,type:`f32`,access:`read`},{name:`parameters`,view:F,type:`f32`,access:`read_write`}],body:`parameters[parametersOffset + index] = source[sourceOffset + index];`}));let G=f?ye(e,this,F,P):void 0;G&&W.push(G.initialize());let K=ae,q=oe;for(let t=0;t<ie;t++){W.push(i(e,{id:`${n}-snapshot-${t}`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,variant:`snapshot`,invocationCount:M*N,...re,bindings:[{name:`source`,view:K,type:`f32`,access:`read`},{name:`destination`,view:se,type:`f32`,access:`read_write`}],body:`destination[destinationOffset + index] = source[sourceOffset + index];`}));for(let r=0;r<N;r++){let o=(e,t)=>`${t}partial = response[responseOffset + ${e}];
  for (var other = 0u; other < ${N}u; other++) {
    if (other != ${r}u) { partial -= predictor(${e}, other) * source[sourceOffset + ${e} * ${N}u + other]; }
  }`;if(H&&W.push(i(e,{id:`${n}-prepare-${t}-${r}`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,variant:`prepare-${r}`,invocationCount:M,...A,bindings:[...z.filter(e=>e.name!==`parameters`),{name:`source`,view:K,type:`f32`,access:`read`},{name:`destination`,view:q,type:`f32`,access:`read_write`},{name:`pairs`,view:H,type:`f32`,access:`read_write`}],declarations:B,body:`var partial = response[responseOffset + index];
for (var other = 0u; other < ${N}u; other++) {
  destination[destinationOffset + index * ${N}u + other] = source[sourceOffset + index * ${N}u + other];
  if (other != ${r}u) { partial -= predictor(index, other) * source[sourceOffset + index * ${N}u + other]; }
}
pairs[pairsOffset + 2u * index] = select(getNaN(), partial, included(index));
pairs[pairsOffset + 2u * index + 1u] = predictor(index, ${r}u);`})),h&&E){let a=R?H:void 0;W.push(i(e,{id:`${n}-partial-response-${t}-${r}`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,variant:`partial-response-${r}`,invocationCount:M,...E.getGate(ee),bindings:[...a?[{name:`pairs`,view:a,type:`f32`,access:`read`}]:[...z.filter(e=>e.name!==`parameters`),{name:`source`,view:K,type:`f32`,access:`read`}],{name:`partials`,view:h,type:`f32`,access:`read_write`}],declarations:a?``:B,body:`${a?`let partial = pairs[pairsOffset + 2u * index];`:`var partial = getNaN();
if (included(index)) {
  ${o(`index`,``)}
}`}
partials[partialsOffset + index * ${N}u + ${r}u] = partial;`}))}a.bandwidthCandidates&&H&&w&&(W.push(...Te(e,{id:`${n}-selection-${t}-${r}`,positions:L.positions,pairs:H,gridBindings:V,common:ue,hasGrid:R,rows:M,column:r,candidates:a.bandwidthCandidates,candidateCount:a.bandwidthCandidateCount,selection:a.bandwidthSelection,parameters:F,state:P,componentSearchIterationLimitReached:ce,workspace:w})),T&&E&&W.push(fe(e,{id:`${n}-selection-${t}-${r}-capture-interval`,column:r,table:w.table,tableRowCount:w.tableRows,tableStride:w.tableStride,gate:E,evaluations:T}))),W.push(R&&H?i(e,{id:`${n}-sweep-${t}-column-${r}`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,variant:`column-${r}`,invocationCount:M,...A,bindings:[{name:`positions`,view:L.positions,type:`f32`,access:`read`},{name:`pairs`,view:H,type:`f32`,access:`read`},{name:`parameters`,view:F,type:`f32`,access:`read`},{name:`destination`,view:q,type:`f32`,access:`read_write`},{name:`state`,view:P,type:`u32`,access:`read`},...V],declarations:ue,body:`if (state[stateOffset] != 3u) { return; }
var coefficient = getNaN(); let bandwidth = parameters[parametersOffset + ${r+1}u];
if (isActive(index) && bandwidth > 0.0 && isFiniteBits(bandwidth)) {
  var numerator = 0.0; var denominator = 0.0;
  let origin = getPosition(index);
  ${me(`let weight = spatialWeight(index, row, bandwidth); if (!(weight > 0.0)) { continue; }
    let value = pairs[pairsOffset + 2u * row + 1u]; let partial = pairs[pairsOffset + 2u * row];
    numerator += weight * value * partial; denominator += weight * value * value;`)}
  if (denominator > 0.0 && isFiniteBits(denominator)) { coefficient = numerator / denominator; }
}
destination[destinationOffset + index * ${N}u + ${r}u] = coefficient;`}):i(e,{id:`${n}-sweep-${t}-column-${r}`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,variant:`column-${r}`,invocationCount:M,...A,bindings:[...z,{name:`source`,view:K,type:`f32`,access:`read`},{name:`destination`,view:q,type:`f32`,access:`read_write`},{name:`state`,view:P,type:`u32`,access:`read`}],declarations:B,body:`for (var column = 0u; column < ${N}u; column++) { destination[destinationOffset + index * ${N}u + column] = source[sourceOffset + index * ${N}u + column]; }
if (state[stateOffset] != 3u) { return; }
var coefficient = getNaN(); let bandwidth = parameters[parametersOffset + ${r+1}u];
if (included(index) && bandwidth > 0.0 && isFiniteBits(bandwidth)) {
  var numerator = 0.0; var denominator = 0.0;
  for (var row = 0u; row < ${M}u; row++) {
    if (!included(row)) { continue; }
    let weight = spatialWeight(index, row, bandwidth); if (!(weight > 0.0)) { continue; }
    ${o(`row`,`var `)}
    let value = predictor(row, ${r}u); numerator += weight * value * partial; denominator += weight * value * value;
  }
  if (denominator > 0.0 && isFiniteBits(denominator)) { coefficient = numerator / denominator; }
}
destination[destinationOffset + index * ${N}u + ${r}u] = coefficient;`})),G&&W.push(G.advance(t,r)),[K,q]=[q,K]}W.push(i(e,{id:`${n}-convergence-${t}`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,variant:`convergence`,invocationCount:g*Q,workgroupSize:Q,guardIndex:!1,...j,bindings:[...z.filter(e=>e.name!==`parameters`),{name:`source`,view:K,type:`f32`,access:`read`},{name:`previous`,view:se,type:`f32`,access:`read`},{name:`partials`,view:le,type:`u32`,access:`read_write`},{name:`state`,view:P,type:`u32`,access:`read`}],declarations:`${B}
var<workgroup> sharedChange: array<f32, ${Q}>;
var<workgroup> sharedKey: array<u32, ${Q}>;
var<workgroup> sharedCount: array<u32, ${Q}>;`,body:`let isRunning = state[stateOffset] == 3u;
var localChange = 0.0; var localKey = 0xffffffffu; var localCount = 0u;
let elementCount = select(0u, ${M*N}u, isRunning);
for (var element = index; element < elementCount; element += INVOCATION_COUNT) {
  let row = element / ${N}u; let column = element % ${N}u;
  if (!included(row)) { continue; }
  if (column == 0u) { localCount++; }
  let coefficient = source[sourceOffset + element];
  // Key bit 0 distinguishes a non-finite contribution (state 4) from a coefficient (state 2).
  if (!isFiniteBits(coefficient)) {
    let isInfinity = (bitcast<u32>(coefficient) & 0x7fffffffu) == 0x7f800000u;
    localKey = element * 2u + select(0u, 1u, isInfinity); break;
  }
  if (column == 0u) {
    var prediction = 0.0;
    var predictionInputsFinite = true;
    for (var predictionColumn = 0u; predictionColumn < ${N}u; predictionColumn++) {
      let predictionCoefficient = source[sourceOffset + row * ${N}u + predictionColumn];
      predictionInputsFinite = predictionInputsFinite && isFiniteBits(predictionCoefficient);
      prediction += predictor(row, predictionColumn) * predictionCoefficient;
    }
    if (predictionInputsFinite && !isFiniteBits(prediction)) { localKey = element * 2u + 1u; break; }
  }
  let contribution = predictor(row, column) * coefficient;
  let previousContribution = predictor(row, column) * previous[previousOffset + element];
  if (!isFiniteBits(contribution) || !isFiniteBits(previousContribution)) { localKey = element * 2u + 1u; break; }
  localChange = max(localChange, abs(contribution - previousContribution) / max(1.0, abs(previousContribution)));
}
sharedChange[localInvocationIndex] = localChange; sharedKey[localInvocationIndex] = localKey; sharedCount[localInvocationIndex] = localCount;
workgroupBarrier();
for (var stride = ${Q/2}u; stride > 0u; stride = stride >> 1u) {
  if (localInvocationIndex < stride) {
    sharedChange[localInvocationIndex] = max(sharedChange[localInvocationIndex], sharedChange[localInvocationIndex + stride]);
    sharedKey[localInvocationIndex] = min(sharedKey[localInvocationIndex], sharedKey[localInvocationIndex + stride]);
    sharedCount[localInvocationIndex] += sharedCount[localInvocationIndex + stride];
  }
  workgroupBarrier();
}
if (localInvocationIndex == 0u) {
  let group = index / ${Q}u;
  partials[partialsOffset + 3u * group] = bitcast<u32>(sharedChange[0]);
  partials[partialsOffset + 3u * group + 1u] = sharedKey[0];
  partials[partialsOffset + 3u * group + 2u] = sharedCount[0];
}`}),i(e,{id:`${n}-convergence-decide-${t}`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,variant:`convergence-decide`,invocationCount:1,bindings:[{name:`parameters`,view:F,type:`f32`,access:`read`},{name:`partials`,view:le,type:`u32`,access:`read`},{name:`state`,view:P,type:`u32`,access:`read_write`},...O?[O.binding]:[]],declarations:c,body:`if (state[stateOffset] != 3u) { return; }
state[stateOffset + 1u] += 1u;
let tolerance = parameters[parametersOffset]; if (!(tolerance > 0.0) || !isFiniteBits(tolerance)) { state[stateOffset] = 4u; ${k} return; }
var maximumChange = 0.0; var firstKey = 0xffffffffu; var count = 0u;
for (var group = 0u; group < ${g}u; group++) {
  maximumChange = max(maximumChange, bitcast<f32>(partials[partialsOffset + 3u * group]));
  firstKey = min(firstKey, partials[partialsOffset + 3u * group + 1u]);
  count += partials[partialsOffset + 3u * group + 2u];
}
if (firstKey != 0xffffffffu) { state[stateOffset] = select(2u, 4u, (firstKey & 1u) == 1u); ${k} return; }
if (count == 0u) { state[stateOffset] = 1u; ${k} }
else if (maximumChange <= tolerance) { state[stateOffset] = 0u; ${k} }`}))}let J=u(e,`${n}-output-state`,`uint32`,M);if(W.push(i(e,{id:`${n}-row-status`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,variant:`row-status`,invocationCount:M,bindings:[...z,{name:`state`,view:P,type:`u32`,access:`read`},{name:`rowStatus`,view:J,type:`u32`,access:`read_write`}],declarations:B,body:`rowStatus[rowStatusOffset + index] = select(1u, state[stateOffset], included(index));`})),o){let t=$;return W.push(he(e,{id:n,resampleIndex:o.resampleIndex,workspace:o.workspace,coefficientCount:M*N,columnCount:N,initialSurface:ae,alternateSurface:oe,rowStatus:J,state:P,searchLimits:ce,convergedCode:t.CONVERGED,iterationLimitCode:t.ITERATION_LIMIT})),{nodes:W,rowStatus:J}}if(W.push(i(e,{id:`${n}-publish`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,variant:`publish`,invocationCount:M,bindings:[{name:`source`,view:K,type:`f32`,access:`read`},{name:`rowStatus`,view:J,type:`u32`,access:`read`},{name:`predictors`,view:a.predictors,type:`f32`,access:`read`},{name:`state`,view:P,type:`u32`,access:`read`},{name:`coefficients`,view:a.output.coefficients,type:`f32`,access:`read_write`},{name:`fitted`,view:a.output.fitted,type:`f32`,access:`read_write`},{name:`status`,view:a.output.status.codes,type:`u32`,access:`read_write`},{name:`iterations`,view:a.output.status.iterationCount,type:`u32`,access:`read_write`}],declarations:s,body:`let code = rowStatus[rowStatusOffset + index]; var prediction = 0.0;
for (var column = 0u; column < ${N}u; column++) {
  let coefficient = select(getNaN(), source[sourceOffset + index * ${N}u + column], code == 0u || code == 3u);
  coefficients[coefficientsOffset + index * ${N}u + column] = coefficient;
  var value = 1.0; if (column > 0u) { value = predictors[predictorsOffset + index * ${a.predictorCount}u + column - 1u]; }
  prediction += value * coefficient;
}
fitted[fittedOffset + index] = prediction; status[statusOffset + index] = code;
if (index == 0u) { iterations[iterationsOffset] = state[stateOffset + 1u]; }`})),h&&W.push(i(e,{id:`${n}-invalidate-partial-responses`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,variant:`invalidate-partial-responses`,invocationCount:M*N,bindings:[{name:`rowStatus`,view:J,type:`u32`,access:`read`},{name:`partials`,view:h,type:`f32`,access:`read_write`}],declarations:s,body:`let code = rowStatus[rowStatusOffset + index / ${N}u];
if (code != 0u && code != 3u) { partials[partialsOffset + index] = getNaN(); }`})),a.output.selectedBandwidths&&W.push(i(e,{id:`${n}-publish-bandwidths`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,variant:`publish-bandwidths`,invocationCount:N,bindings:[{name:`parameters`,view:F,type:`f32`,access:`read`},{name:`bandwidths`,view:a.output.selectedBandwidths,type:`f32`,access:`read_write`}],body:`bandwidths[bandwidthsOffset + index] = parameters[parametersOffset + index + 1u];`})),R&&H&&a.output.conditionalStandardErrors&&a.noiseVariance)for(let t=0;t<N;t++)W.push(i(e,{id:`${n}-conditional-prepare-${t}`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,variant:`conditional-prepare-${t}`,invocationCount:M,bindings:[...z.filter(e=>e.name!==`parameters`),{name:`pairs`,view:H,type:`f32`,access:`read_write`}],declarations:B,body:`pairs[pairsOffset + 2u * index] = select(getNaN(), 0.0, included(index));
pairs[pairsOffset + 2u * index + 1u] = predictor(index, ${t}u);`}),i(e,{id:`${n}-conditional-inference-${t}`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,variant:`conditional-inference-${t}`,invocationCount:M,bindings:[{name:`positions`,view:L.positions,type:`f32`,access:`read`},{name:`pairs`,view:H,type:`f32`,access:`read`},{name:`parameters`,view:F,type:`f32`,access:`read`},{name:`noiseVariance`,view:a.noiseVariance,type:`f32`,access:`read`},{name:`state`,view:P,type:`u32`,access:`read`},{name:`standardErrors`,view:a.output.conditionalStandardErrors,type:`f32`,access:`read_write`},...V],declarations:ue,body:`var standardError = getNaN(); let noise = noiseVariance[noiseVarianceOffset];
if (state[stateOffset] == 0u && isActive(index) && noise >= 0.0 && isFiniteBits(noise)) {
  let bandwidth = parameters[parametersOffset + ${t+1}u]; var numerator = 0.0; var denominator = 0.0;
  let origin = getPosition(index);
  ${me(`let weight = spatialWeight(index, row, bandwidth); if (!(weight > 0.0)) { continue; }
    let value = pairs[pairsOffset + 2u * row + 1u];
    denominator += weight * value * value; numerator += weight * weight * value * value;`)}
  if (denominator > 0.0) { let estimate = sqrt(noise * numerator) / denominator; if (isFiniteBits(estimate)) { standardError = estimate; } }
}
standardErrors[standardErrorsOffset + index * ${N}u + ${t}u] = standardError;`}));else a.output.conditionalStandardErrors&&a.noiseVariance&&W.push(i(e,{id:`${n}-conditional-inference`,operation:`GPUMultiscaleGeographicallyWeightedRegression`,variant:`conditional-inference`,invocationCount:M*N,bindings:[...z,{name:`noiseVariance`,view:a.noiseVariance,type:`f32`,access:`read`},{name:`state`,view:P,type:`u32`,access:`read`},{name:`standardErrors`,view:a.output.conditionalStandardErrors,type:`f32`,access:`read_write`}],declarations:B,body:`let focus = index / ${N}u; let column = index % ${N}u;
var standardError = getNaN(); let noise = noiseVariance[noiseVarianceOffset];
if (state[stateOffset] == 0u && included(focus) && noise >= 0.0 && isFiniteBits(noise)) {
  let bandwidth = parameters[parametersOffset + column + 1u]; var numerator = 0.0; var denominator = 0.0;
  for (var row = 0u; row < ${M}u; row++) {
    if (!included(row)) { continue; }
    let weight = spatialWeight(focus, row, bandwidth); let value = predictor(row, column);
    denominator += weight * value * value; numerator += weight * weight * value * value;
  }
  if (denominator > 0.0) { let estimate = sqrt(noise * numerator) / denominator; if (isFiniteBits(estimate)) { standardError = estimate; } }
}
standardErrors[standardErrorsOffset + index] = standardError;`}));return G&&W.push(...G.finish()),l&&T&&w&&W.push(pe(e,{id:n,columnCount:m,tableRowCount:w.tableRows,state:P,workingParameters:F,evaluations:T,interval:l})),{nodes:W,rowStatus:J}}};function Ne(e){let{status:t,...n}=e;return{...n,status:t.codes,iterations:t.iterationCount,componentSearchIterationLimitReached:t.componentSearchIterationLimitReached}}function Pe(e){return e?{"coefficientConfidenceInterval.parameters":e.parameters,...Object.fromEntries(e.responses.map((e,t)=>[`coefficientConfidenceInterval.responses[${t}]`,e]))}:{}}function Fe(e){return e?{"coefficientConfidenceInterval.output.bounds":e.output.bounds,"coefficientConfidenceInterval.output.validity":e.output.validity,"coefficientConfidenceInterval.output.validCount":e.output.validCount,"coefficientConfidenceInterval.output.status.iterationLimitReached":e.output.status.iterationLimitReached}:{}}var Ie=2.5,Le=.32,Re=1.04,ze=2,Be=[`intercept`,`x1`,`x2`];function Ve(e){let{centers:t,count:n}=e.tracts,r=1/0,i=-1/0;for(let e=0;e<n;e++)r=Math.min(r,t[e*2+1]),i=Math.max(i,t[e*2+1]);return n=>[.5+ze*((t[n*2+1]-r)/(i-r||1)),.5+Ie*(t[n*2]/e.mapWidth),le[2]]}var He=N({parameters:se,caption:`Three coefficient surfaces fitted at their own scales: an intercept rising south to north, a slope drifting west to east and a constant slope.`,createInputs:({random:e,world:t})=>ce(e,t,8,Le),build(e,t){let n=t.tracts.count,r=e.upload(`positions`,`float32x2`,t.tracts.centers),i=e.upload(`predictors`,`float32`,t.predictors),a=e.allocate(`response`,`float32`,n),o=e.allocate(`parameters`,`float32`,4),s=e.allocate(`coefficients`,`float32`,n*3),c=e.allocate(`codes`,`uint32`,n);return e.graph.add(new Me({positions:r.view,predictors:i.view,predictorCount:2,response:a.view,kernel:`bisquare`,maximumIterations:50,parameters:o.view,output:{coefficients:s.view,fitted:e.allocate(`fitted`,`float32`,n).view,status:{codes:c.view,iterationCount:e.allocate(`iteration-count`,`uint32`,1).view}}})),{outputs:{codes:c,meshes:[P(e,t),P(e,t,t.mapWidth*Re),P(e,t,t.mapWidth*Re*2)],intercept:L(e,`intercept`,s,3,0,n),first:L(e,`first-slope`,s,3,1,n),second:L(e,`second-slope`,s,3,2,n)},update:e=>{a.write(I(t,{noise:.3,coefficients:Ve(t)})),o.write(Float32Array.of(.01,e.interceptBandwidth,e.firstBandwidth,e.secondBandwidth))}}},interaction:ie(se,{kind:`pad`,hint:`intercept and x1 bandwidth`,x:`firstBandwidth`,y:`interceptBandwidth`,decorate:(e,t,{outputs:n,peek:r})=>{let i=r(n.codes),a=0,o=0,s=0,c=0;for(let e=0;i&&e<i.length;e++)switch(je(i[e])){case`converged`:a++;break;case`excluded`:o++;break;case`iteration-limit`:s++;break;default:c++}return{glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`x1 bandwidth ${e.firstBandwidth} · intercept ${e.interceptBandwidth} · ${a} converged · ${o} excluded · ${s} iteration-limit estimate${s===1?``:`s`} displayed · ${c} failed`}}}),draw:({inputs:e,outputs:t,theme:n})=>{let r=-1/0;for(let t=0;t<e.tracts.count;t++)r=Math.max(r,e.tracts.centers[t*2+1]);let i=oe({title:`coefficient`,corner:`bottom-left`,entries:[{label:`−3`,swatch:[...n.diverging[0]]},{label:`0`,swatch:[...n.diverging[2]]},{label:`+3`,swatch:[...n.diverging[5]]}]}),a=ae(i,{labels:Be.map((t,n)=>({text:t,at:[e.mapWidth*(Re*n+.5),r],offset:[0,22],role:`label`,priority:3}))});return[...F(e,t.meshes[0],t.intercept,{ramp:`diverging`,range:[-3,3]}),...F(e,t.meshes[1],t.first,{ramp:`diverging`,range:[-3,3]}),...F(e,t.meshes[2],t.second,{ramp:`diverging`,range:[-3,3]}),{layer:`text`,...a}]}});export{He as default};