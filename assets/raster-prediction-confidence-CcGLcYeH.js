import{a as e,c as t,i as n,n as r,o as i,r as a,s as o,t as s}from"./prediction-confidence-wgsl-Bb9PZfl2.js";import{r as c}from"./analysis-validation-error-CvcPbFHS.js";import{R as l}from"./dist-DkmyNt-b.js";import{d as u,n as d,r as f}from"./construction-snapshot-DoJVhTks.js";import{D as p,I as m,N as h,O as g,_,h as v,j as y,v as b,w as x}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as S,o as C,s as w}from"./wgsl-kernel-nodes-fscJqtt3.js";import{o as T,r as ee,s as te,t as E}from"./raster-algebra-input-BHpCKD9G.js";import{n as D,r as ne}from"./raster-algebra-stack-input-BPx2k8cY.js";import{c as O}from"./raster-band-utils-CSuUYOxG.js";import{r as re}from"./raster-storage-preflight-7PdhsIKy.js";import{t as k}from"./raster-kernel-utils-DFXVd3el.js";import{a as A,n as j}from"./raster-grid-metadata-DO6MhI3g.js";import{t as M}from"./gpu-sort-DJW-ayr2.js";import{t as ie}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as ae}from"./sorted-segment-offsets-CEdZBaHs.js";import{a as oe}from"./sorted-segment-sums-CXGMYNg_.js";import{t as N}from"./raster-band-CkYV6eRc.js";import{t as se}from"./gpu-raster-grid-Czdi1kaA.js";import{n as ce}from"./define-run-CmSjKmXo.js";import{a as le,c as P}from"./pointer-overlay-BrluZLp7.js";import{n as ue,o as de}from"./text-fVlFSh6m.js";import{qc as F}from"./entry-preview-BpX85BBF.js";function fe(e,t){let{id:n,cellCount:r,classCount:i,binCount:a,labels:s,meanProbability:c,surface:l,output:d}=t,f=o,p=u(e,`${n}-bin-keys`,`uint32`,r),m=u(e,`${n}-calibration-rows`,`uint32`,r),h=u(e,`${n}-calibration-sorted-keys`,`uint32`,r),g=u(e,`${n}-calibration-sorted-rows`,`uint32`,r),_=u(e,`${n}-calibration-offsets`,`uint32`,a+1),v=u(e,`${n}-calibration-contributions`,`float32`,r*3),y=u(e,`${n}-calibration-sums`,`float32`,a*5);return[w(e,{id:`${n}-calibration-contribute`,operation:f,invocationCount:r,bindings:[S(`labels`,s),S(`meanProbability`,c),S(`validity`,l.validity),S(`argmaxClass`,l.argmaxClass),S(`maximumProbability`,l.maximumProbability),S(`binKeys`,p,`read_write`),S(`rows`,m,`read_write`),S(`contributions`,v,`read_write`)],declarations:`${k}
const BIN_COUNT = ${a}u;
const CLASS_COUNT = ${i}u;
const CELL_COUNT = ${r}u;
fn confidenceBin(confidence: f32) -> u32 {
  // Compute floor(BIN_COUNT * confidence) exactly for the stored f32 confidence.
  // At most 64 bins times a 24-bit significand fit in u32. A floating multiply
  // could round up to a bin boundary for a confidence immediately below it.
  let bits = bitcast<u32>(confidence);
  let exponent = (bits >> 23u) & 255u;
  if (exponent <= 119u) { return 0u; }
  let significand = (bits & 0x7fffffu) | 0x800000u;
  return min((significand * BIN_COUNT) >> (150u - exponent), BIN_COUNT - 1u);
}`,body:`
rows[rowsOffset + index] = index;
let label = labels[labelsOffset + index];
if (validity[validityOffset + index] == 0u || !finite(label) || label < 0.0 || label >= f32(CLASS_COUNT)) {
  binKeys[binKeysOffset + index] = BIN_COUNT;
  return;
}
let confidence = maximumProbability[maximumProbabilityOffset + index];
binKeys[binKeysOffset + index] = confidenceBin(confidence);
let labelIndex = u32(label);
let correct = f32(argmaxClass[argmaxClassOffset + index] == labelIndex);
var squaredOtherProbabilities = 0.0;
var otherProbabilityMass = 0.0;
for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
  if (classIndex != labelIndex) {
    let probability = meanProbability[meanProbabilityOffset + classIndex * CELL_COUNT + index];
    otherProbabilityMass += probability;
    squaredOtherProbabilities += probability * probability;
  }
}
// The other classes carry the true-class deficit even when the true-class probability rounds to 1.
let row = contributionsOffset + index * 3u;
contributions[row] = confidence;
contributions[row + 1u] = correct;
contributions[row + 2u] = squaredOtherProbabilities + otherProbabilityMass * otherProbabilityMass;`}),...new M({id:`${n}-calibration-sort`,keys:p,values:m,outputKeys:h,outputValues:g,keyBits:oe(a)}).getCommandNodes(e),ae(e,{id:`${n}-calibration-segment-offsets`,operation:f,segmentCount:a,sortedKeys:h,segmentOffsets:_}),w(e,{id:`${n}-calibration-reduce`,operation:f,workgroupSize:256,invocationCount:a*256,guardIndex:!1,bindings:[S(`segmentOffsets`,_),S(`sortedRows`,g),S(`contributions`,v),S(`sums`,y,`read_write`)],declarations:`${ie}
const BIN_COUNT = ${a}u;
const LANE_COUNT = 256u;
var<workgroup> partials: array<vec4f, LANE_COUNT>;
var<workgroup> residualCorrections: array<f32, LANE_COUNT>;`,body:`
if (workgroupIndex >= BIN_COUNT) { return; }
let bin = workgroupIndex;
let begin = segmentOffsets[segmentOffsetsOffset + bin];
let end = segmentOffsets[segmentOffsetsOffset + bin + 1u];
let upperEdge = f32(bin + 1u) / f32(BIN_COUNT);
var partial = vec4f(0.0);
var correction = 0.0;
for (var row = begin + localInvocationIndex; row < end; row += LANE_COUNT) {
  let source = contributionsOffset + sortedRows[sortedRowsOffset + row] * 3u;
  let confidence = contributions[source];
  let correct = contributions[source + 1u];
  let residual = correct - confidence;
  let rounded = partial.w + residual;
  correction += getAdditionRoundingError(correct, -confidence, residual)
    + getAdditionRoundingError(partial.w, residual, rounded);
  partial += vec4f(upperEdge - confidence, correct, contributions[source + 2u], 0.0);
  partial.w = rounded;
}
partials[localInvocationIndex] = partial;
residualCorrections[localInvocationIndex] = correction;
workgroupBarrier();
for (var stride = LANE_COUNT / 2u; stride > 0u; stride >>= 1u) {
  if (localInvocationIndex < stride) {
    let other = localInvocationIndex + stride;
    let first = partials[localInvocationIndex];
    let second = partials[other];
    let rounded = first + second;
    residualCorrections[localInvocationIndex] += residualCorrections[other]
      + getAdditionRoundingError(first.w, second.w, rounded.w);
    partials[localInvocationIndex] = rounded;
  }
  workgroupBarrier();
}
if (localInvocationIndex == 0u) {
  let sum = partials[0];
  sums[sumsOffset + bin] = f32(end - begin);
  sums[sumsOffset + BIN_COUNT + bin] = sum.x;
  sums[sumsOffset + 2u * BIN_COUNT + bin] = sum.y;
  sums[sumsOffset + 3u * BIN_COUNT + bin] = sum.w + residualCorrections[0];
  sums[sumsOffset + 4u * BIN_COUNT + bin] = sum.z;
}`}),w(e,{id:`${n}-calibration-publish`,operation:f,invocationCount:a,bindings:[S(`sums`,y),S(`binCounts`,d.binCounts,`read_write`),S(`meanConfidence`,d.meanConfidence,`read_write`),S(`accuracy`,d.accuracy,`read_write`),S(`validCount`,d.validCount,`read_write`),S(`expectedCalibrationError`,d.expectedCalibrationError,`read_write`),S(`maximumCalibrationError`,d.maximumCalibrationError,`read_write`),S(`brierScore`,d.brierScore,`read_write`)],declarations:`${k}
const BIN_COUNT = ${a}u;`,body:`
let count = sums[sumsOffset + index];
let nan = missing();
binCounts[binCountsOffset + index] = u32(count);
let upperEdge = f32(index + 1u) / f32(BIN_COUNT);
let confidence = upperEdge - sums[sumsOffset + BIN_COUNT + index] / max(count, 1.0);
meanConfidence[meanConfidenceOffset + index] = select(nan, confidence, count > 0.0);
accuracy[accuracyOffset + index] = select(nan, sums[sumsOffset + 2u * BIN_COUNT + index] / max(count, 1.0), count > 0.0);
if (index != 0u) { return; }
var support = 0.0;
var gapSum = 0.0;
var maximumGap = 0.0;
var brierSum = 0.0;
for (var bin = 0u; bin < BIN_COUNT; bin++) {
  let binSupport = sums[sumsOffset + bin];
  if (binSupport > 0.0) {
    let gap = abs(sums[sumsOffset + 3u * BIN_COUNT + bin]);
    support += binSupport;
    gapSum += gap;
    maximumGap = max(maximumGap, gap / binSupport);
    brierSum += sums[sumsOffset + 4u * BIN_COUNT + bin];
  }
}
validCount[validCountOffset] = u32(support);
expectedCalibrationError[expectedCalibrationErrorOffset] = select(nan, gapSum / max(support, 1.0), support > 0.0);
maximumCalibrationError[maximumCalibrationErrorOffset] = select(nan, maximumGap, support > 0.0);
brierScore[brierScoreOffset] = select(nan, brierSum / max(support, 1.0), support > 0.0);`})]}var I=4,pe=8,me=(Math.sqrt(5)-1)/2;function L(e){let t=[e];for(;t[t.length-1]>256;)t.push(Math.ceil(t[t.length-1]/256));return t}function he(e){let t=L(e);return{"temperature objective partials":Math.ceil(e/256)*I*4,"temperature search state":32,"temperature indirect dispatches":t.length*3*4}}var R=`
const LOWER = 0u;
const UPPER = 1u;
const TOLERANCE = 2u;
const ITERATION_COUNT = 3u;
const SEARCH_ACTIVE = 4u;
const PARAMETERS_VALID = 5u;
const BEST_TEMPERATURE = 6u;
const BEST_LOSS = 7u;`,z=`
var<workgroup> losses: array<vec4f, 256>;`,B=`
fn goldenProbes(lower: f32, upper: f32) -> vec2f {
  let offset = ${me} * (upper - lower);
  return vec2f(upper - offset, lower + offset);
}`,ge=`
alias MemberLosses = array<f32, MEMBER_COUNT>;
fn mixtureLoss(memberLosses: MemberLosses) -> f32 {
  if (MEMBER_COUNT == 1u) { return memberLosses[0]; }
  var smallest = memberLosses[0];
  for (var member = 1u; member < MEMBER_COUNT; member++) {
    smallest = min(smallest, memberLosses[member]);
  }
  var mass = 0.0;
  var deficit = 0.0;
  for (var member = 0u; member < MEMBER_COUNT; member++) {
    let shifted = smallest - memberLosses[member];
    let weight = exponentiateLogWeight(shifted);
    mass += weight;
    deficit += exponentialDeficit(shifted, weight);
  }
  // Use the deficit when the mean shifted weight is close to one, and the
  // direct mass when it is small. Results are in units of 1/64 nat.
  if (deficit < 0.25 * f32(MEMBER_COUNT)) {
    return smallest - logOnePlus(-deficit / f32(MEMBER_COUNT)) * (1.0 / 64.0);
  }
  return smallest + log(f32(MEMBER_COUNT) / mass) * (1.0 / 64.0);
}
fn evaluateLoss(cell: u32, label: u32, temperature: f32) -> vec3f {
  var memberLosses: MemberLosses;
  var positiveLoss = false;
  for (var member = 0u; member < MEMBER_COUNT; member++) {
    let prediction = loadMember(cell, member, temperature);
    if (!prediction.valid) { return vec3f(0.0); }
    let logNormalizer = logOnePlus(prediction.exponentialTail);
    let labelLogWeight = prediction.values[label];
    positiveLoss = positiveLoss || logNormalizer > 0.0 || labelLogWeight < 0.0;
    memberLosses[member] = logNormalizer * (1.0 / 64.0) - labelLogWeight;
  }
  // Normalize before summing so an objective near half the largest float32 stays finite.
  return vec3f(mixtureLoss(memberLosses) / f32(CELL_COUNT), 1.0, f32(positiveLoss));
}`,V=`
fn considerTemperature(temperature: f32, lossValue: f32) {
  if (lossValue < state[stateOffset + BEST_LOSS]) {
    state[stateOffset + BEST_TEMPERATURE] = temperature;
    state[stateOffset + BEST_LOSS] = lossValue;
  }
}`;function H(e){return`
losses[localInvocationIndex] = rowLoss;
workgroupBarrier();
for (var stride = 128u; stride > 0u; stride >>= 1u) {
  if (localInvocationIndex < stride) {
    losses[localInvocationIndex] += losses[localInvocationIndex + stride];
  }
  workgroupBarrier();
}
if (localInvocationIndex == 0u && workgroupIndex < ${e}u) {
  let destination = partialsOffset + workgroupIndex * ${I}u;
  partials[destination] = losses[0].x;
  partials[destination + 1u] = losses[0].y;
  partials[destination + 2u] = losses[0].z;
  partials[destination + 3u] = losses[0].w;
}`}function _e(t,n){let{id:r,predictions:a,labels:c,parameters:l,output:d,cellCount:f,classCount:p,memberCount:m}=n,h=o,g=L(f),_=g.map((e,n)=>u(t,`${r}-temperature-partials-${n}`,`float32`,Math.ceil(e/256)*I)),v=_[_.length-1],y=u(t,`${r}-temperature-state`,`float32`,pe),b=C(t,{id:`${r}-temperature-gate`,operation:h,shapes:g.map(e=>[e,256])}),x=[w(t,{id:`${r}-temperature-initialize`,operation:h,invocationCount:1,bindings:[S(`parameters`,l),S(`state`,y,`read_write`),b.binding],declarations:k+R,body:`
let lower = parameters[parametersOffset];
let upper = parameters[parametersOffset + 1u];
let tolerance = parameters[parametersOffset + 2u];
let valid = finite(lower) && finite(upper) && finite(tolerance)
  && lower >= ${e} && lower <= upper && upper <= 16.0
  && tolerance >= ${i} && tolerance <= 1.0;
let running = valid && upper - lower > tolerance && ${n.maximumIterations}u > 0u;
state[stateOffset + LOWER] = lower;
state[stateOffset + UPPER] = upper;
state[stateOffset + TOLERANCE] = tolerance;
state[stateOffset + ITERATION_COUNT] = 0.0;
state[stateOffset + SEARCH_ACTIVE] = f32(running);
state[stateOffset + PARAMETERS_VALID] = f32(valid);
state[stateOffset + BEST_TEMPERATURE] = 1.0;
state[stateOffset + BEST_LOSS] = 0.0;
${b.armWGSL}
if (!running) { ${b.disarmWGSL} }`})];function T(e){let n=typeof e==`number`,i=n?`let probes = goldenProbes(lower, upper);
    let first = probes.x;
    let second = probes.y;
    let third = first;`:e===`seed`?`let first = clamp(1.0, lower, upper);
    let second = lower;
    let third = upper;`:`let first = lower + 0.5 * (upper - lower);`,o=e===`final`?`// Reuse the two spare lanes to report a detected positive loss that reduced to zero.
      let best = state[stateOffset + BEST_TEMPERATURE];
      var bestPositiveLoss = firstResult.z;
      if (state[stateOffset + BEST_LOSS] == 0.0 && best != first) {
        bestPositiveLoss = evaluateLoss(index, u32(label), best).z;
      }
      rowLoss = vec4f(firstResult.x, firstResult.z, bestPositiveLoss, firstResult.y);`:`var secondLoss = firstResult.x;
      var thirdLoss = firstResult.x;
      if (second != first) { secondLoss = evaluateLoss(index, u32(label), second).x; }
      if (third == second) { thirdLoss = secondLoss; }
      else if (third != first) { thirdLoss = evaluateLoss(index, u32(label), third).x; }
      rowLoss = vec4f(firstResult.x, secondLoss, thirdLoss, firstResult.y);`;x.push(w(t,{id:`${r}-temperature-objective-${e}`,operation:h,invocationCount:f,workgroupSize:256,guardIndex:!1,...n?b.getGate(0):{},bindings:[S(`predictions`,a),S(`labels`,c),S(`state`,y),S(`partials`,_[0],`read_write`)],declarations:`${s(f,p,m,!0)}
${R}
${z}
${n?B:``}
${ge}`,body:`
var rowLoss = vec4f(0.0);
if (index < INVOCATION_COUNT && state[stateOffset + PARAMETERS_VALID] != 0.0) {
  let label = labels[labelsOffset + index];
  if (finite(label) && label >= 0.0 && label < f32(CLASS_COUNT)) {
    let lower = state[stateOffset + LOWER];
    let upper = state[stateOffset + UPPER];
    ${i}
    let firstResult = evaluateLoss(index, u32(label), first);
    if (firstResult.y != 0.0) {
      // The reference and all raw logits are shared across candidates, so their support agrees.
      ${o}
    }
  }
}
${H(Math.ceil(f/256))}`}));for(let i=1;i<g.length;i++)x.push(w(t,{id:`${r}-temperature-reduce-${e}-${i}`,operation:h,invocationCount:g[i],workgroupSize:256,guardIndex:!1,...n?b.getGate(i):{},bindings:[S(`previous`,_[i-1]),S(`partials`,_[i],`read_write`)],declarations:z,body:`
var rowLoss = vec4f(0.0);
if (index < INVOCATION_COUNT) {
  let source = previousOffset + index * ${I}u;
  rowLoss = vec4f(previous[source], previous[source + 1u], previous[source + 2u], previous[source + 3u]);
}
${H(Math.ceil(g[i]/256))}`}))}T(`seed`),x.push(w(t,{id:`${r}-temperature-seed`,operation:h,invocationCount:1,bindings:[S(`state`,y,`read_write`),S(`total`,v),b.binding],declarations:R+V,body:`
if (total[totalOffset + 3u] == 0.0) {
  state[stateOffset + SEARCH_ACTIVE] = 0.0;
  ${b.disarmWGSL}
  return;
}
let lower = state[stateOffset + LOWER];
let upper = state[stateOffset + UPPER];
// Start from an evaluated, in-range temperature regardless of what its loss rounds to.
state[stateOffset + BEST_TEMPERATURE] = clamp(1.0, lower, upper);
state[stateOffset + BEST_LOSS] = total[totalOffset];
considerTemperature(lower, total[totalOffset + 1u]);
considerTemperature(upper, total[totalOffset + 2u]);`}));for(let e=0;e<n.maximumIterations;e++)T(e),x.push(w(t,{id:`${r}-temperature-narrow-${e}`,operation:h,invocationCount:1,bindings:[S(`state`,y,`read_write`),S(`total`,v),b.binding],declarations:R+B+V,body:`
if (state[stateOffset + SEARCH_ACTIVE] == 0.0) { return; }
var lower = state[stateOffset + LOWER];
var upper = state[stateOffset + UPPER];
let probes = goldenProbes(lower, upper);
let leftLoss = total[totalOffset];
let rightLoss = total[totalOffset + 1u];
considerTemperature(probes.x, leftLoss);
considerTemperature(probes.y, rightLoss);
if (leftLoss <= rightLoss) {
  upper = probes.y;
} else {
  lower = probes.x;
}
state[stateOffset + LOWER] = lower;
state[stateOffset + UPPER] = upper;
state[stateOffset + ITERATION_COUNT] += 1.0;
if (upper - lower <= state[stateOffset + TOLERANCE]) {
  state[stateOffset + SEARCH_ACTIVE] = 0.0;
  ${b.disarmWGSL}
}`}));return T(`final`),x.push(w(t,{id:`${r}-temperature-publish`,operation:h,invocationCount:1,bindings:[S(`state`,y),S(`total`,v),S(`temperatureValues`,d.temperature,`read_write`),S(`loss`,d.negativeLogLikelihood,`read_write`),S(`validity`,d.status.validity,`read_write`),S(`iterationCount`,d.status.iterationCount,`read_write`),S(`converged`,d.status.converged,`read_write`),S(`iterationLimitReached`,d.status.iterationLimitReached,`read_write`)],declarations:k+R,body:`
let support = total[totalOffset + 3u];
let valid = support > 0.0;
var temperature = missing();
var lossValue = missing();
var didConverge = false;
if (valid) {
  let lower = state[stateOffset + LOWER];
  let width = state[stateOffset + UPPER] - lower;
  let midpointWins = total[totalOffset] < state[stateOffset + BEST_LOSS];
  temperature = select(state[stateOffset + BEST_TEMPERATURE], lower + 0.5 * width, midpointWins);
  let bestLoss = select(state[stateOffset + BEST_LOSS], total[totalOffset], midpointWins);
  let positiveLoss = select(total[totalOffset + 2u], total[totalOffset + 1u], midpointWins) > 0.0;
  let scaledLoss = bestLoss * (f32(${f}u) / support);
  // A valid temperature can still have an NLL too large for its float32 destination.
  var lossBits = 0x7f800000u;
  if (scaledLoss <= 3.402823466e38 * (1.0 / 64.0)) { lossBits = bitcast<u32>(64.0 * scaledLoss); }
  if (bestLoss != 0.0 || !positiveLoss) { lossValue = bitcast<f32>(lossBits); }
  didConverge = width <= state[stateOffset + TOLERANCE];
}
temperatureValues[temperatureValuesOffset] = temperature;
loss[lossOffset] = lossValue;
validity[validityOffset] = u32(valid);
iterationCount[iterationCountOffset] = u32(state[stateOffset + ITERATION_COUNT]);
converged[convergedOffset] = u32(didConverge);
iterationLimitReached[iterationLimitReachedOffset] = u32(valid && !didConverge);`})),x}var ve=[`argmaxClass`,`maximumProbability`,`margin`,`normalizedEntropy`,`validity`,`ensemble`,`calibration`],U=[`meanProbability`,`predictiveEntropy`,`expectedEntropy`,`mutualInformation`,`variationRatio`],ye=[`binCounts`,`meanConfidence`,`accuracy`,`validCount`,`expectedCalibrationError`,`maximumCalibrationError`,`brierScore`,`temperatureScaling`],W=[`validity`,`iterationCount`,`converged`,`iterationLimitReached`],be=3,xe=6,Se=2,G=8;function K(e,t,n){let{storage:r}=n;if(r.kind===`buffer`){c(e,v(r.values),`${t}.storage.values must be one packed buffer view`);return}c(e,r.kind===`texture`,`${t}.storage.kind must be buffer or texture`);let i=r.view;c(e,!!i?.texture?.graph&&typeof i.texture.usage==`number`,`${t}.storage.view must be a graph texture view`),c(e,(i.texture.usage&l.SAMPLE)!==0,`${t}.storage.view.texture.usage must include Texture.SAMPLE`)}function Ce(e,t){let n=d(t,ve),r=n.ensemble&&d(n.ensemble,U),i=n.calibration&&d(n.calibration,ye),a=i?.temperatureScaling&&d(i.temperatureScaling,[`temperature`,`negativeLogLikelihood`,`status`]);return a&&c(e,!!a.status,`output.calibration.temperatureScaling.status must supply four uint32 scalar destinations`),Object.freeze({...n,ensemble:r,calibration:i&&Object.freeze({...i,temperatureScaling:a&&Object.freeze({...a,status:f(e,a.status,W,`output.calibration.temperatureScaling.status`)})})})}function we(e,t,n,r,i){let a={},o=new Map;function s(t,n,r,i){y(n,[r],`${e} ${t}`,e),t.includes(`.status.`)?h(e,t,n,i):c(e,n.length>=i,`${t} must have at least ${i} rows`);let s=m(n),l=o.get(s);c(e,l===void 0,`${t} must use a distinct output buffer (shares with ${l})`),o.set(s,t),a[t]=n}s(`output.argmaxClass`,t.argmaxClass,`uint32`,n),s(`output.validity`,t.validity,`uint32`,n);for(let e of[`maximumProbability`,`margin`,`normalizedEntropy`])s(`output.${e}`,t[e],`float32`,n);if(t.ensemble)for(let e of U)s(`output.ensemble.${e}`,t.ensemble[e],`float32`,e===`meanProbability`?r*n:n);if(t.calibration){let e=t.calibration;s(`output.calibration.binCounts`,e.binCounts,`uint32`,i),s(`output.calibration.validCount`,e.validCount,`uint32`,1);for(let t of[`meanConfidence`,`accuracy`])s(`output.calibration.${t}`,e[t],`float32`,i);for(let t of[`expectedCalibrationError`,`maximumCalibrationError`,`brierScore`])s(`output.calibration.${t}`,e[t],`float32`,1);if(e.temperatureScaling){let t=e.temperatureScaling;s(`output.calibration.temperatureScaling.temperature`,t.temperature,`float32`,1),s(`output.calibration.temperatureScaling.negativeLogLikelihood`,t.negativeLogLikelihood,`float32`,1);for(let e of W)s(`output.calibration.temperatureScaling.status.${e}`,t.status[e],`uint32`,1)}}return a}var Te=class{id;estimatedCommandNodeCount;grid;bands;cellCount;classCount;memberCount;logits;reference;binCount;parameters;maximumIterations;output;outputViews;constructor(e){let t=d(e,[`id`,`grid`,`input`,`inputKind`,`calibration`,`output`]),r=t.id??`raster-prediction-confidence`;this.id=r,c(r,!!t.grid&&Array.isArray(t.grid.affine),`grid must supply dimensions and a six-value affine`),this.grid=j(t.grid),this.cellCount=A(r,this.grid);let[i,o,,s,l]=this.grid.affine,u=i*l-o*s;c(r,Number.isFinite(u)&&u!==0,`grid affine must be invertible`),g(r,`grid cellCount`,this.cellCount,a),c(r,Array.isArray(t.input),`input must be a member-major array of class bands`),this.memberCount=t.input.length,_(r,`memberCount`,this.memberCount,1,16);let f=Array.from({length:this.memberCount},(e,n)=>t.input[n]),p=f[0];this.classCount=Array.isArray(p)?p.length:0,_(r,`classCount`,this.classCount,2,32),g(r,`input value count`,this.cellCount*this.classCount*this.memberCount,n);let m=t.inputKind??`probability`;c(r,m===`probability`||m===`logit`,`inputKind must be probability or logit`),this.logits=m===`logit`;let v=[];for(let[e,t]of f.entries()){c(r,Array.isArray(t)&&t.length===this.classCount,`input[${e}] must contain exactly ${this.classCount} class bands`);let n=Array.from({length:this.classCount},(e,n)=>t[n]);for(let[t,i]of n.entries()){let n=`input[${e}][${t}]`;c(r,!!i?.storage,`${n} must be a float32 raster band`);let a=O(i);c(r,a.format===`float32`,`${n}.format must be float32`),K(r,n,a),T(r,n,a,this.grid,this.cellCount),v.push(a)}}this.bands=v,c(r,!!t.output,`output must supply the confidence destinations`),this.output=Ce(r,t.output),c(r,this.memberCount===1||!!this.output.ensemble,`output.ensemble is required for memberCount greater than one`);let S=t.calibration&&d(t.calibration,[`reference`,`binCount`,`temperatureScaling`]);c(r,!!S==!!this.output.calibration,`calibration and output.calibration must be supplied together`),this.binCount=S?.binCount??0,S&&(_(r,`calibration.binCount`,this.binCount,1,64),c(r,!!S.reference?.storage,`calibration.reference must be a uint32 raster band`),this.reference=O(S.reference),c(r,this.reference.format===`uint32`,`calibration.reference.format must be uint32`),c(r,(this.reference.scale??1)===1&&(this.reference.offset??0)===0,`calibration.reference scale and offset must be 1 and 0`),K(r,`calibration.reference`,this.reference),T(r,`calibration.reference`,this.reference,this.grid,this.cellCount));let C=S?.temperatureScaling&&d(S.temperatureScaling,[`parameters`,`maximumIterations`]);if(c(r,!!C==!!this.output.calibration?.temperatureScaling,`calibration.temperatureScaling and output.calibration.temperatureScaling must be supplied together`),this.maximumIterations=C?.maximumIterations??24,C){c(r,this.logits,`calibration.temperatureScaling requires inputKind logit`),_(r,`calibration.temperatureScaling.maximumIterations`,this.maximumIterations,0,32);let e=`calibration.temperatureScaling.parameters`;this.parameters=C.parameters,y(this.parameters,[`float32`],`${r} ${e}`,r),h(r,e,this.parameters,3)}this.outputViews=we(r,this.output,this.cellCount,this.classCount,this.binCount);let w=Object.assign({parameters:this.parameters},E(this.reference,`calibration.reference`),...v.map((e,t)=>E(e,`input[${Math.floor(t/this.classCount)}][${t%this.classCount}]`)));x(r,this.outputViews,w),this.estimatedCommandNodeCount=D(v)+2+Number(!!this.output.ensemble)+(S?Se+140+2:0)+(C?(this.maximumIterations+2)*L(this.cellCount).length+this.maximumIterations+3:0),b(r,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,grid:n,cellCount:i,classCount:a,memberCount:c,bands:l,logits:d,output:f,reference:m,parameters:h,binCount:_}=this,v=f.ensemble,y=f.calibration,b=y?.temperatureScaling,x=o,C=v?xe:be,T=[...Object.values(this.outputViews),h],{limits:E}=e.device;for(let[e,r,i]of[[`width`,n.width,E.maxComputeWorkgroupSizeX],[`height`,n.height,E.maxComputeWorkgroupSizeY]])g(t,`grid.${e} raster conversion workgroup size`,G,i),g(t,`grid.${e} raster conversion workgroups`,Math.ceil(r/G),E.maxComputeWorkgroupsPerDimension);g(t,`raster conversion invocations per workgroup`,G**2,E.maxComputeInvocationsPerWorkgroup),p(t,e,T),te(e,t,[...l,m],n),re(e,t,T,{"prediction stack":l.length*i*4,"confidence metrics":C*i*4,"mean probability":y&&!v?a*i*4:0,"calibration bin keys and sort planes":y?i*4:0,"calibration contributions":y?3*i*4:0,"calibration bin sums":_*5*4,"calibration segment offsets":y?(_+1)*4:0,...b?he(i):{}}),g(t,`storage bindings per kernel`,y?8:v?5:4,e.device.limits.maxStorageBuffersPerShaderStage);let D=ne(e,t,l,n,i),O=m&&ee(e,`${t}-reference`,m,n),A=[...D.nodes,...O?.nodes??[]];b&&h&&O&&A.push(..._e(e,{id:t,predictions:D.values,labels:O.values,parameters:h,output:b,cellCount:i,classCount:a,memberCount:c,maximumIterations:this.maximumIterations}));let j=v?.meanProbability??(y&&u(e,`${t}-calibration-mean`,`float32`,a*i)),M=u(e,`${t}-confidence-metrics`,`float32`,C*i);if(A.push(w(e,{id:`${t}-surfaces`,operation:x,invocationCount:i,bindings:[S(`predictions`,D.values),S(`argmaxClass`,f.argmaxClass,`read_write`),S(`validity`,f.validity,`read_write`),S(`metrics`,M,`read_write`),...j?[S(`meanProbability`,j,`read_write`)]:[],...b?[S(`temperatureValues`,b.temperature)]:[]],declarations:s(i,a,c,d),body:r(!!j,!!v,!!b,d,c)}),w(e,{id:`${t}-publish-confidence`,operation:x,invocationCount:i,bindings:[S(`metrics`,M),S(`maximumProbability`,f.maximumProbability,`read_write`),S(`margin`,f.margin,`read_write`),S(`normalizedEntropy`,f.normalizedEntropy,`read_write`)],declarations:k,body:`
maximumProbability[maximumProbabilityOffset + index] = metrics[metricsOffset + index];
margin[marginOffset + index] = metrics[metricsOffset + ${i}u + index];
let entropy = metrics[metricsOffset + ${2*i}u + index];
var normalized = missing();
if (finite(entropy)) { normalized = clamp(entropy / log(f32(${a}u)), 0.0, 1.0); }
normalizedEntropy[normalizedEntropyOffset + index] = normalized;`})),v){let n=[`predictiveEntropy`,`expectedEntropy`,`mutualInformation`,`variationRatio`];A.push(w(e,{id:`${t}-publish-ensemble`,operation:x,invocationCount:i,bindings:[S(`metrics`,M),...n.map(e=>S(e,v[e],`read_write`))],body:n.map((e,t)=>`${e}[${e}Offset + index] = metrics[metricsOffset + ${(t+2)*i}u + index];`).join(`
`)}))}return y&&O&&j&&A.push(...fe(e,{id:t,cellCount:i,classCount:a,binCount:_,labels:O.values,meanProbability:j,surface:f,output:y})),A}},q=56,J=40,Y=2240,X=.58,Z=[.62,.27,.95,.85],Q=[.5,1],$=[0,1],Ee=ce({parameters:F,rebuildOn:[`binCount`],caption:`Two synthetic models. The map shows normalized entropy. Dots compare confidence with accuracy.`,createInputs({random:e}){let t=[new Float32Array(Y),new Float32Array(Y)],n=new Uint32Array(Y),r=new Float32Array(Y);for(let i=0;i<Y;i++){let a=(i%q+.5)/(q*X),o=(Math.floor(i/q)+.5)/J,s=9*(o-.5)+2.2*Math.sin(7*a+3*o),c=.7+.6*Math.cos(9*a-5*o);r[i]=1e4,t[0][i]=1e4+s-c,t[1][i]=1e4+s+c,n[i]=Number(e()<1/(1+Math.exp(-s/3.2)))}return{scores:t,baseline:r,labels:n}},build(e,n,{binCount:r}){let i=se({width:q,height:J}),a=N(e.upload(`baseline`,`float32`,n.baseline).view,i,{id:`baseline`}),o=n.scores.map((t,n)=>[a,N(e.upload(`member-${n}`,`float32`,t).view,i,{id:`member-${n}`})]),s=e.upload(`reference`,`uint32`,n.labels),c=e.allocate(`temperature-parameters`,`float32`,3),l=e.allocate(`normalized-entropy`,`float32`,Y),u=e.allocate(`mean-confidence`,`float32`,r),d=e.allocate(`accuracy`,`float32`,r),f=e.allocate(`temperature`,`float32`,1),p=e.allocate(`expected-calibration-error`,`float32`,1),m=(t,n=Y)=>e.allocate(t,`float32`,n).view,h=(t,n=Y)=>e.allocate(t,`uint32`,n).view;return e.graph.add(new Te({grid:i,input:o,inputKind:`logit`,calibration:{reference:N(s.view,i,{id:`reference`}),binCount:r,temperatureScaling:{parameters:c.view,maximumIterations:8}},output:{argmaxClass:h(`argmax-class`),maximumProbability:m(`maximum-probability`),margin:m(`margin`),normalizedEntropy:l.view,validity:h(`validity`),ensemble:{meanProbability:m(`mean-probability`,2*Y),predictiveEntropy:m(`predictive-entropy`),expectedEntropy:m(`expected-entropy`),mutualInformation:m(`mutual-information`),variationRatio:m(`variation-ratio`)},calibration:{binCounts:h(`bin-counts`,r),meanConfidence:u.view,accuracy:d.view,validCount:h(`valid-count`,1),expectedCalibrationError:p.view,maximumCalibrationError:m(`maximum-calibration-error`,1),brierScore:m(`brier-score`,1),temperatureScaling:{temperature:f.view,negativeLogLikelihood:m(`negative-log-likelihood`,1),status:{validity:h(`fit-validity`,1),iterationCount:h(`iteration-count`,1),converged:h(`converged`,1),iterationLimitReached:h(`iteration-limit-reached`,1)}}}}})),{outputs:{labels:s,normalizedEntropy:l,meanConfidence:u,accuracy:d,temperature:f,expectedCalibrationError:p},update:({maximumTemperature:e})=>c.write(t({minimumTemperature:.25,maximumTemperature:e,tolerance:.05}))}},interaction:le(F,{kind:`pad`,hint:`cap fit temperature`,x:`maximumTemperature`,decorate:(e,t,{outputs:n,peek:r})=>{let i=r(n.temperature)?.[0],a=r(n.expectedCalibrationError)?.[0];return{glyphs:[{shape:`crosshair`,at:[t.x,.5]}],readout:i!==void 0&&a!==void 0?`Fit ${P(i)} · ECE ${P(a)}`:void 0}}}),draw:({outputs:e,world:t,theme:n})=>{let r=de(t,Z),[i,a,o,s]=r,c=ue({rectangle:r,x:{range:Q,ticks:[.5,1],title:`Confidence`},y:{range:$,ticks:[0,.5,1],title:`Accuracy`}}),l={side:`left`,x:t.width*X};return[{layer:`raster`,values:e.labels,columns:q,rows:J,clip:l,context:!0},{layer:`raster`,values:e.normalizedEntropy,columns:q,rows:J,clip:l,range:$,smoothing:!0},{layer:`text`,...c.grid,rules:[...c.grid.rules??[],{from:[i,(a+s)/2],to:[o,s],tone:`muted`}]},{layer:`chart`,kind:`scatter`,values:e.accuracy,xValues:e.meanConfidence,xRange:Q,range:$,rectangle:Z,color:[...n.categories[0],1],radius:12},{layer:`text`,...c}]}});export{Ee as default};