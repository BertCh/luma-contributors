import{a as e,i as t,s as n}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{C as a,D as o,O as s,_ as c,j as l,v as u,w as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as f,u as p}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as m,r as h}from"./wgsl-common-BKrfDSni.js";import{n as g}from"./gpu-prediction-utils-C-tbUrS-.js";import{r as _}from"./variogram-model-DN5u-RtI.js";import{r as v}from"./analysis-validation-error-CvcPbFHS.js";var y=`
struct FitSums {
  moments: vec4f,
  weightedCross: f32,
}
var<workgroup> fitSums: array<FitSums, 64>;
var<workgroup> sharedBest: vec4f;
var<workgroup> sharedBestStep: u32;
var<workgroup> sharedValid: u32;
var<workgroup> sharedLimits: vec2f;

fn reduceFitSums(lane: u32) -> FitSums {
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      fitSums[lane].moments += fitSums[lane + stride].moments;
      fitSums[lane].weightedCross += fitSums[lane + stride].weightedCross;
    }
    workgroupBarrier();
  }
  let total = workgroupUniformLoad(&fitSums[0]);
  workgroupBarrier();
  return total;
}

fn fitLinearCooperative(range: f32, lane: u32) -> vec4f {
  // Pass 0: total weight. Cressie weights are 1/max(fitted^2, 1e-20) and can reach 1e20, so the
  // normal-equation products weightSum * squareSum would overflow f32. Every weight is divided by
  // the total, which bounds the normalised weightSum by 1 and the determinant by 1.
  var totalWeight = 0.0;
  for (var bin = lane; bin < BIN_COUNT; bin += 64u) {
    if (usable(bin)) {
      totalWeight += weight(bin);
    }
  }
  fitSums[lane] = FitSums(vec4f(totalWeight, 0.0, 0.0, 0.0), 0.0);
  let weightTotal = reduceFitSums(lane).moments.x;
  let weightScale = select(1.0, 1.0 / weightTotal, weightTotal > 0.0 && weightTotal < 3.0e38);
  var moments = vec4f(0.0);
  var weightedCross = 0.0;
  for (var bin = lane; bin < BIN_COUNT; bin += 64u) {
    if (usable(bin)) {
      let binWeight = weight(bin) * weightScale;
      let binShape = shape(distances[distancesOffset + bin] / range);
      let value = semivariances[semivariancesOffset + bin];
      moments += vec4f(binWeight, binWeight * binShape, binWeight * binShape * binShape, binWeight * value);
      weightedCross += binWeight * binShape * value;
    }
  }
  fitSums[lane] = FitSums(moments, weightedCross);
  let sums = reduceFitSums(lane);
  let weightSum = sums.moments.x;
  let shapeSum = sums.moments.y;
  let squareSum = sums.moments.z;
  let valueSum = sums.moments.w;
  let crossSum = sums.weightedCross;
  let nuggetOnly = max(valueSum / weightSum, 0.0);
  let sillOnly = max(crossSum / max(squareSum, 1e-30), 0.0);
  let determinant = weightSum * squareSum - shapeSum * shapeSum;
  var nugget = 0.0;
  var sill = 0.0;
  var jointValid = false;
  if (determinant > 1e-6 * weightSum * squareSum) {
    nugget = (squareSum * valueSum - shapeSum * crossSum) / determinant;
    sill = (weightSum * crossSum - shapeSum * valueSum) / determinant;
    jointValid = nugget >= 0.0 && sill >= 0.0;
  }
  var errors = vec3f(0.0);
  for (var bin = lane; bin < BIN_COUNT; bin += 64u) {
    if (usable(bin)) {
      let binWeight = weight(bin) * weightScale;
      let binShape = shape(distances[distancesOffset + bin] / range);
      let value = semivariances[semivariancesOffset + bin];
      let differences = vec3f(value - nuggetOnly, value - sillOnly * binShape, value - nugget - sill * binShape);
      errors += binWeight * differences * differences;
    }
  }
  fitSums[lane] = FitSums(vec4f(errors, 0.0), 0.0);
  let residuals = reduceFitSums(lane).moments;
  var best = vec4f(nuggetOnly, 0.0, range, residuals.x);
  if (residuals.y < best.w) { best = vec4f(0.0, sillOnly, range, residuals.y); }
  if (jointValid && residuals.z < best.w) { best = vec4f(nugget, sill, range, residuals.z); }
  // Report the residual in the caller's unnormalised weights.
  best.w = best.w / weightScale;
  return best;
}
`,b=64,x=2,S={spherical:0,exponential:1,gaussian:2,"matern-3/2":3,"matern-5/2":4},C=2**-23,w=`1.8446743e19`,T=1024,E=64,D=1024,O=5,k=`
struct BinSummary {
  minimumLag: f32,
  maximumLag: f32,
  largestValue: f32,
  baseWeight: f32,
  count: u32,
}
var<workgroup> binSummaries: array<BinSummary, ${E}>;
fn emptyBinSummary() -> BinSummary {
  return BinSummary(bitcast<f32>(0x7f7fffffu), 0.0, 0.0, 0.0, 0u);
}
fn mergeBinSummaries(left: BinSummary, right: BinSummary) -> BinSummary {
  return BinSummary(
    min(left.minimumLag, right.minimumLag),
    max(left.maximumLag, right.maximumLag),
    max(left.largestValue, right.largestValue),
    left.baseWeight + right.baseWeight,
    left.count + right.count
  );
}
fn reduceBinSummaries(lane: u32, partial: BinSummary) -> BinSummary {
  binSummaries[lane] = partial;
  workgroupBarrier();
  for (var stride = ${E/2}u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      binSummaries[lane] = mergeBinSummaries(binSummaries[lane], binSummaries[lane + stride]);
    }
    workgroupBarrier();
  }
  return workgroupUniformLoad(&binSummaries[0]);
}
`;function A(t,i){let{id:o,props:c,models:l,rangeSteps:u,maximumIterations:d}=i;e(t,o,{distances:c.distances,semivariances:c.semivariances,pairCounts:c.pairCounts,...c.output}),s(o,`storage bindings`,8,t.device.limits.maxStorageBuffersPerShaderStage);let v=c.weighting===void 0||c.weighting===`cressie`?4:1,A=v*b,j=c.distances.length>T,M=Math.ceil(c.distances.length/D),N=M*O,P=4+l.length*(u+1)*4;a(t.device,o,`search scratch`,P*4,`reduce rangeSteps or models length`),s(o,`search scratch byteLength`,P*4,t.device.limits.maxBufferSize),a(t.device,o,j?`round parameter buffer`:`round parameter slot`,(j?A:x)*4,j?`use a device with a larger storage binding`:`use a device with an eight-byte storage binding`),s(o,`round parameter buffer byteLength`,A*4,t.device.limits.maxBufferSize),j&&(a(t.device,o,`bin summary scratch`,N*4,`reduce the empirical bin count`),s(o,`bin summary scratch byteLength`,N*4,t.device.limits.maxBufferSize));let F=[],I;if(j)I=r(t,`${o}-round-parameters`,`uint32`,A);else{let e=new Uint32Array(A);for(let t=0;t<v;t++)e.set([Number(t>0),Number(t===v-1)],t*b);let r=n(t,`${o}-round-parameters`,e);I=r.parameters,F.push(...r.nodes)}let L=l.map(e=>S[e]),R=4+l.length*4,z=r(t,`${o}-search`,`float32`,R+l.length*u*4),B=[{name:`distances`,view:c.distances,type:`f32`,access:`read`},{name:`semivariances`,view:c.semivariances,type:`f32`,access:`read`},{name:`pairCounts`,view:c.pairCounts,type:`u32`,access:`read`}],V=[{name:`scratch`,view:z,type:`f32`,access:`read_write`},{name:`parameters`,view:c.output.parameters,type:`f32`,access:`read_write`},{name:`diagnostics`,view:c.output.diagnostics,type:`f32`,access:`read_write`},{name:`statuses`,view:c.output.status,type:`u32`,access:`read_write`}],H=`fn usable(bin: u32) -> bool { return pairCounts[pairCountsOffset + bin] > 0u && isFiniteValue(distances[distancesOffset + bin]) && distances[distancesOffset + bin] > 0.0 && isFiniteValue(semivariances[semivariancesOffset + bin]); }`,U=`fn writeFit(offset: u32, value: vec4f) {
  scratch[scratchOffset + offset] = value.x;
  scratch[scratchOffset + offset + 1u] = value.y;
  scratch[scratchOffset + offset + 2u] = value.z;
  scratch[scratchOffset + offset + 3u] = value.w;
}`,W=`${g({},[`parameters`,`diagnostics`])}
${h}
${m}
const BIN_COUNT: u32 = ${c.distances.length}u;
const MODEL_CODES: array<u32, ${l.length}> = array<u32, ${l.length}>(${L.map(e=>`${e}u`).join(`,`)});
fn readFit(offset: u32) -> vec4f {
  return vec4f(scratch[scratchOffset + offset], scratch[scratchOffset + offset + 1u], scratch[scratchOffset + offset + 2u], scratch[scratchOffset + offset + 3u]);
}
${U}
var<private> model: u32;
var<private> previous: vec4<f32>;
var<private> reweight: bool;
${_}
// The shared float32 shapes: they keep their digits for bins at a small fraction of a candidate
// range, where the direct 1 - exp(-x) forms cancel (interpolation-density-08).
fn shape(scaled: f32) -> f32 { return getVariogramModelShape(model, scaled); }
${H}
fn weight(bin: u32) -> f32 {
  var value = ${c.weighting===`none`?`1.0`:`f32(pairCounts[pairCountsOffset + bin])`};
  if (reweight) { let fitted = previous.x + previous.y * shape(distances[distancesOffset + bin] / previous.z); value /= max(fitted * fitted, 1e-20); }
  return value;
}
fn residual(nugget: f32, sill: f32, range: f32) -> f32 {
  var value = 0.0;
  for (var bin = 0u; bin < BIN_COUNT; bin++) { if (usable(bin)) { let difference = semivariances[semivariancesOffset + bin] - nugget - sill * shape(distances[distancesOffset + bin] / range); value += weight(bin) * difference * difference; } }
  return value;
}
fn fitLinear(range: f32) -> vec4<f32> {
  // Cressie weights are N / max(fitted^2, 1e-20) and reach 1e20 for semivariances near 1e-8, so
  // the normal-equation products weightSum * squareSum would leave f32 and the joint nugget and
  // sill fit would be skipped. Every weight is divided by the total first, as the cooperative
  // refinement does; the residual below keeps the caller's unnormalised weights.
  var totalWeight = 0.0;
  for (var bin = 0u; bin < BIN_COUNT; bin++) { if (usable(bin)) { totalWeight += weight(bin); } }
  let weightScale = select(1.0, 1.0 / totalWeight, totalWeight > 0.0 && totalWeight < 3.0e38);
  var weightSum = 0.0; var shapeSum = 0.0; var squareSum = 0.0; var valueSum = 0.0; var crossSum = 0.0;
  for (var bin = 0u; bin < BIN_COUNT; bin++) {
    if (!usable(bin)) { continue; }
    let binWeight = weight(bin) * weightScale; let binShape = shape(distances[distancesOffset + bin] / range); let value = semivariances[semivariancesOffset + bin];
    weightSum += binWeight; shapeSum += binWeight * binShape; squareSum += binWeight * binShape * binShape; valueSum += binWeight * value; crossSum += binWeight * binShape * value;
  }
  let nuggetOnly = max(valueSum / weightSum, 0.0);
  let sillOnly = max(crossSum / max(squareSum, 1e-30), 0.0);
  var best = vec4<f32>(nuggetOnly, 0.0, range, residual(nuggetOnly, 0.0, range));
  let sillResidual = residual(0.0, sillOnly, range);
  if (sillResidual < best.w) { best = vec4<f32>(0.0, sillOnly, range, sillResidual); }
  let determinant = weightSum * squareSum - shapeSum * shapeSum;
  if (determinant > 1e-6 * weightSum * squareSum) {
    let nugget = (squareSum * valueSum - shapeSum * crossSum) / determinant;
    let sill = (weightSum * crossSum - shapeSum * valueSum) / determinant;
    if (nugget >= 0.0 && sill >= 0.0) { let error = residual(nugget, sill, range); if (error < best.w) { best = vec4<f32>(nugget, sill, range, error); } }
  }
  return best;
}
`,G=`let valid = binCount >= 2u && maximumLag > minimumLag;
// The objective is a weighted sum of squared residuals in the caller's weights. A residual
// cannot be smaller than the float32 resolution of the largest semivariance (2^-23 of it), so
// when that resolution, squared and summed with the weights, is not finite, the objective of
// even an exact fit is a matter of rounding (0 or infinity) and candidates cannot be ranked.
// Such a frame is a numerical failure for every model. The test is written without the
// product so that it does not rely on overflow: resolution >= sqrt(FLT_MAX / weight).
let resolution = largestValue * ${p(C)};
let isRepresentable = !(resolution >= ${w} / sqrt(max(baseWeight, 1.0)));
writeFit(0u, vec4f(0.0, 0.0, f32(binCount), 0.0));
if (valid) {
  let lowest = log(minimumLag / 10.0);
  let highest = log(3.0 * maximumLag);
  scratch[scratchOffset] = lowest;
  scratch[scratchOffset + 1u] = (highest - lowest) / ${u-1}.0;
}
for (var modelIndex = 0u; modelIndex < ${l.length}u; modelIndex++) {
  write_parameters(modelIndex, vec4f(getNaN()));
  write_diagnostics(modelIndex, vec4f(getNaN()));
  statuses[statusesOffset + modelIndex] = select(1u, select(2u, 0u, isRepresentable), valid);
  writeFit(4u + modelIndex * 4u, vec4f(0.0, 0.0, 1.0, 3.402823e38));
}`;if(j){let e={name:`partials`,view:r(t,`${o}-bin-summaries`,`uint32`,N),type:`u32`},n=`const TILE_COUNT: u32 = ${M}u;`,i=`${m}
const BIN_COUNT: u32 = ${c.distances.length}u;
${H}
fn getBaseWeight(bin: u32) -> f32 {
  return ${c.weighting===`none`?`1.0`:`f32(pairCounts[pairCountsOffset + bin])`};
}`;F.push(f(t,{id:`${o}-prepare-tiles`,operation:`GPUVariogramModelFit`,variant:`prepare-bin-tiles`,invocationCount:M*E,workgroupSize:E,guardIndex:!1,bindings:[...B,{...e,access:`read_write`}],declarations:`${i}
${k}
${n}`,body:`
if (workgroupIndex >= TILE_COUNT) { return; }
let firstBin = workgroupIndex * ${D}u;
let tileBinCount = min(BIN_COUNT - firstBin, ${D}u);
var partial = emptyBinSummary();
for (var tileBin = localInvocationIndex; tileBin < tileBinCount; tileBin += ${E}u) {
  let bin = firstBin + tileBin;
  if (usable(bin)) {
    let lag = distances[distancesOffset + bin];
    partial.minimumLag = min(partial.minimumLag, lag);
    partial.maximumLag = max(partial.maximumLag, lag);
    partial.largestValue = max(partial.largestValue, abs(semivariances[semivariancesOffset + bin]));
    partial.baseWeight += getBaseWeight(bin);
    partial.count++;
  }
}
let summary = reduceBinSummaries(localInvocationIndex, partial);
if (localInvocationIndex == 0u) {
  let slot = partialsOffset + workgroupIndex * ${O}u;
  partials[slot] = bitcast<u32>(summary.minimumLag);
  partials[slot + 1u] = bitcast<u32>(summary.maximumLag);
  partials[slot + 2u] = bitcast<u32>(summary.largestValue);
  partials[slot + 3u] = bitcast<u32>(summary.baseWeight);
  partials[slot + 4u] = summary.count;
}`}),f(t,{id:`${o}-prepare`,operation:`GPUVariogramModelFit`,variant:`prepare-search`,invocationCount:E,workgroupSize:E,guardIndex:!1,bindings:[...V,{...e,access:`read`},{name:`roundParameters`,view:I,type:`u32`,access:`read_write`}],declarations:`${g({},[`parameters`,`diagnostics`])}
${h}
${U}
${k}
${n}`,body:`
// Initialize one aligned parameter slot per round on each encoding, including replays.
let roundCount = (arrayLength(&roundParameters) - roundParametersOffset) / ${b}u;
if (localInvocationIndex < roundCount) {
  let slot = roundParametersOffset + localInvocationIndex * ${b}u;
  roundParameters[slot] = u32(localInvocationIndex > 0u);
  roundParameters[slot + 1u] = u32(localInvocationIndex + 1u == roundCount);
}
var partial = emptyBinSummary();
for (var tile = localInvocationIndex; tile < TILE_COUNT; tile += ${E}u) {
  let slot = partialsOffset + tile * ${O}u;
  partial = mergeBinSummaries(partial, BinSummary(
    bitcast<f32>(partials[slot]),
    bitcast<f32>(partials[slot + 1u]),
    bitcast<f32>(partials[slot + 2u]),
    bitcast<f32>(partials[slot + 3u]),
    partials[slot + 4u]
  ));
}
let summary = reduceBinSummaries(localInvocationIndex, partial);
if (localInvocationIndex != 0u) { return; }
let minimumLag = summary.minimumLag;
let maximumLag = summary.maximumLag;
let largestValue = summary.largestValue;
let baseWeight = summary.baseWeight;
let binCount = summary.count;
${G}`}))}else F.push(f(t,{id:`${o}-prepare`,operation:`GPUVariogramModelFit`,variant:`prepare-search`,invocationCount:1,workgroupSize:2,bindings:[...B,...V],declarations:W,body:`
var minimumLag = 3.402823e38;
var maximumLag = 0.0;
var binCount = 0u;
var largestValue = 0.0;
var baseWeight = 0.0;
reweight = false;
for (var bin = 0u; bin < BIN_COUNT; bin++) {
  if (usable(bin)) {
    minimumLag = min(minimumLag, distances[distancesOffset + bin]);
    maximumLag = max(maximumLag, distances[distancesOffset + bin]);
    largestValue = max(largestValue, abs(semivariances[semivariancesOffset + bin]));
    baseWeight += weight(bin);
    binCount++;
  }
}
${G}`}));for(let e=0;e<v;e++){let n=t.createDataView(I.buffer,{format:`uint32`,length:x,byteOffset:e*b*4}),r=[...B,...V,{name:`roundParameters`,view:n,type:`u32`,access:`read`}];F.push(f(t,{id:`${o}-candidates-${e}`,operation:`GPUVariogramModelFit`,variant:`range-candidates`,invocationCount:l.length*u,workgroupSize:64,bindings:r,declarations:W,body:`
let modelIndex = index / ${u}u;
if (statuses[statusesOffset + modelIndex] != 0u) { return; }
model = MODEL_CODES[modelIndex];
previous = readFit(4u + modelIndex * 4u);
reweight = roundParameters[roundParametersOffset] != 0u;
let step = index % ${u}u;
let range = exp(scratch[scratchOffset] + scratch[scratchOffset + 1u] * f32(step));
writeFit(${R}u + index * 4u, fitLinear(range));`})),F.push(f(t,{id:`${o}-refine-${e}`,operation:`GPUVariogramModelFit`,variant:`refine-range`,invocationCount:l.length*64,workgroupSize:64,guardIndex:!1,bindings:r,declarations:W+y+`
var<workgroup> sharedPublishRound: u32;`,body:`
let modelIndex = workgroupIndex;
model = MODEL_CODES[modelIndex];
previous = readFit(4u + modelIndex * 4u);
reweight = roundParameters[roundParametersOffset] != 0u;
if (localInvocationIndex == 0u) {
  sharedPublishRound = roundParameters[roundParametersOffset + 1u];
  sharedValid = 0u;
  if (statuses[statusesOffset + modelIndex] == 0u) {
    var selected = previous;
    selected.w = 3.402823e38;
    var selectedStep = 0u;
    for (var step = 0u; step < ${u}u; step++) {
      let candidate = readFit(${R}u + (modelIndex * ${u}u + step) * 4u);
      if (candidate.w < selected.w) { selected = candidate; selectedStep = step; }
    }
    if (selected.w < 3.402823e38) {
      sharedBest = selected;
      sharedBestStep = selectedStep;
      sharedLimits = vec2f(scratch[scratchOffset], scratch[scratchOffset + 1u]);
      sharedValid = 1u;
    } else { statuses[statusesOffset + modelIndex] = 2u; }
  }
}
if (workgroupUniformLoad(&sharedValid) == 0u) { return; }
var best = workgroupUniformLoad(&sharedBest);
let bestStep = workgroupUniformLoad(&sharedBestStep);
let limits = workgroupUniformLoad(&sharedLimits);
let boundary = bestStep == 0u || bestStep == ${u-1}u;
let lowest = limits.x;
let stepSize = limits.y;
var left = lowest + stepSize * f32(select(bestStep - 1u, 0u, bestStep == 0u));
var rightBound = lowest + stepSize * f32(min(bestStep + 1u, ${u-1}u));
var inner = rightBound - 0.61803398875 * (rightBound - left);
var outer = left + 0.61803398875 * (rightBound - left);
var innerFit = fitLinearCooperative(exp(inner), localInvocationIndex);
var outerFit = fitLinearCooperative(exp(outer), localInvocationIndex);
for (var iteration = 0u; iteration < ${d}u; iteration++) {
  if (rightBound - left <= 1e-5) { break; }
  if (innerFit.w <= outerFit.w) {
    rightBound = outer; outer = inner; outerFit = innerFit;
    inner = rightBound - 0.61803398875 * (rightBound - left); innerFit = fitLinearCooperative(exp(inner), localInvocationIndex);
  } else {
    left = inner; inner = outer; innerFit = outerFit;
    outer = left + 0.61803398875 * (rightBound - left); outerFit = fitLinearCooperative(exp(outer), localInvocationIndex);
  }
}
if (innerFit.w < best.w) { best = innerFit; }
if (outerFit.w < best.w) { best = outerFit; }
if (localInvocationIndex == 0u) { writeFit(4u + modelIndex * 4u, best); }
if (workgroupUniformLoad(&sharedPublishRound) != 0u) {
let bracket = rightBound - left;
if (!isFiniteValue(best.w) || !isFiniteValue(best.x) || !isFiniteValue(best.y) || !isFiniteValue(best.z)) { if (localInvocationIndex == 0u) { statuses[statusesOffset + modelIndex] = 2u; } return; }
var partialUnweighted = 0.0;
for (var bin = localInvocationIndex; bin < BIN_COUNT; bin += 64u) {
  if (usable(bin)) {
    let difference = semivariances[semivariancesOffset + bin] - best.x - best.y * shape(distances[distancesOffset + bin] / best.z);
    partialUnweighted += difference * difference;
  }
}
fitSums[localInvocationIndex] = FitSums(vec4f(partialUnweighted, 0.0, 0.0, 0.0), 0.0);
let unweighted = reduceFitSums(localInvocationIndex).moments.x;
if (!isFiniteValue(unweighted) || !isFiniteValue(bracket)) { if (localInvocationIndex == 0u) { statuses[statusesOffset + modelIndex] = 2u; } return; }
if (localInvocationIndex == 0u) {
let binCount = scratch[scratchOffset + 2u];
write_parameters(modelIndex, best);
write_diagnostics(modelIndex, vec4f(binCount, unweighted, binCount * log(max(unweighted / binCount, 1e-30)) + 6.0, bracket));
statuses[statusesOffset + modelIndex] = select(0u, 3u, boundary || bracket > 1e-5);
}
}`}))}return F}function j(e,t,n){let r=[`spherical`,`exponential`,`gaussian`,`matern-3/2`,`matern-5/2`];for(let n of t)v(e,r.includes(n),`invalid model or bin topology: models member ${n} must be one of ${r.join(`, `)}`);let i=[`pairs`,`none`,`cressie`];v(e,i.includes(n),`invalid model or bin topology: weighting ${n} must be one of ${i.join(`, `)}`)}var M=1024,N=64,P=5,F=4294967232;function I(e){let t=i(e,[`id`,`distances`,`semivariances`,`pairCounts`,`models`,`weighting`,`rangeSteps`,`maximumIterations`,`output`]);return Object.freeze({...t,models:Object.freeze([...t.models??[`spherical`,`exponential`,`gaussian`]]),output:i(t.output,[`parameters`,`diagnostics`,`status`])})}var L=class{id;props;models;rangeSteps;maximumIterations;estimatedCommandNodeCount;constructor(e){let n=I(e);this.props=n,this.id=n.id??`variogram-model-fit`,this.models=n.models??[`spherical`,`exponential`,`gaussian`],this.rangeSteps=n.rangeSteps??200,this.maximumIterations=n.maximumIterations??32,c(this.id,`distances length`,n.distances.length,0,F),c(this.id,`rangeSteps`,this.rangeSteps,3,M),c(this.id,`maximumIterations`,this.maximumIterations,0,N),c(this.id,`models length`,this.models.length,1,P),j(this.id,this.models,n.weighting??`cressie`);for(let[e,t]of[[`semivariances`,n.semivariances],[`pairCounts`,n.pairCounts]])v(this.id,t.length===n.distances.length,`invalid model or bin topology: ${e} bin count ${t.length} must equal distances bin count ${n.distances.length}`);for(let[e,t,r]of[[`distances`,n.distances,`float32`],[`semivariances`,n.semivariances,`float32`],[`pairCounts`,n.pairCounts,`uint32`],[`output.parameters`,n.output.parameters,`float32x4`],[`output.diagnostics`,n.output.diagnostics,`float32x4`],[`output.status`,n.output.status,`uint32`]])l(t,[r],`${this.id} ${e}`);for(let[e,t]of Object.entries(n.output))v(this.id,t.length>=this.models.length,`output.${e} length must be at least models length (${this.models.length})`);this.estimatedCommandNodeCount=2+2*((n.weighting??`cressie`)===`cressie`?4:1),u(this.id,this.estimatedCommandNodeCount),t(this.id,n.output),d(this.id,Object.values(n.output),[n.distances,n.semivariances,n.pairCounts])}getCommandNodes(e){let{id:t,props:n}=this;return o(t,e,[n.distances,n.semivariances,n.pairCounts,...Object.values(n.output)]),A(e,this)}};export{L as t};