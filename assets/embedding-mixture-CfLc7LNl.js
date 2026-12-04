import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,N as n,O as r,_ as i,j as a,v as o,w as s,x as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as l,t as u}from"./sorted-segment-sums-CXGMYNg_.js";import{d,n as f,r as p}from"./construction-snapshot-DoJVhTks.js";import{a as m,i as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as g,o as _,s as v,u as y,x as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as x}from"./embedding-centering-CKs_eMLA.js";import{t as S}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as C}from"./compensated-sum-wgsl-BN0GHFR_.js";import{p as w,r as T}from"./wgsl-common-BKrfDSni.js";import{n as E}from"./define-run-CmSjKmXo.js";import{M as D,N as O}from"./pointer-overlay-BrluZLp7.js";import{Gh as k}from"./entry-preview-BpX85BBF.js";var A=256**2,j=2**24,M=2**30,N=2**-32,P=2**63,F=2**60,I=2**-120,L=2**-24;function R({regularization:e=1e-6,tolerance:t=1e-4}={}){let n=`getGPUEmbeddingMixtureParameterValues`;return c(n,`regularization`,e,N,F),c(n,`tolerance`,t,0),Float32Array.of(e,t)}var ee=`
${S}
var<workgroup> meanPartials: array<vec2<f32>, TILE_SIZE>;
`,te=`
meanPartials[localInvocationIndex] = vec2<f32>(partialSum, partialCorrection);
workgroupBarrier();
for (var stride = TILE_SIZE / 2u; stride > 0u; stride = stride / 2u) {
  if (localInvocationIndex < stride) {
    let first = meanPartials[localInvocationIndex];
    let second = meanPartials[localInvocationIndex + stride];
    let sum = first.x + second.x;
    let correction = (first.y + second.y) + getAdditionRoundingError(first.x, second.x, sum);
    meanPartials[localInvocationIndex] = vec2<f32>(sum, correction);
  }
  workgroupBarrier();
}
`;function ne(e,t,n,r){return`
const ROW_COUNT = ${e}u;
const DIMENSIONS = ${t}u;
const COMPONENT_COUNT = ${n}u;
const COEFFICIENT_COUNT = COMPONENT_COUNT * DIMENSIONS;
const MAXIMUM_ITERATIONS = ${r}u;
const MEAN_START = COMPONENT_COUNT;
const VARIANCE_START = MEAN_START + COEFFICIENT_COUNT;
const MODEL_LENGTH = VARIANCE_START + COEFFICIENT_COUNT;
const VALIDITY = 0u;
const ITERATION_COUNT = 1u;
const CONVERGED = 2u;
const ITERATION_LIMIT_REACHED = 3u;
const INVALID_COUNT = 4u;
const EMPTY_COMPONENT_COUNT = 5u;
const LOG_LIKELIHOOD = 6u;
const RUNNING = 7u;
const MASKED_ROW = 0u;
const USABLE_ROW = 1u;
const INVALID_ROW = 2u;
const LOG_LIKELIHOOD_STATISTIC = 0u;
const USABLE_COUNT_STATISTIC = 1u;
const INVALID_COUNT_STATISTIC = 2u;
const LIKELIHOOD_CHANGE_STATISTIC = 3u;
const MASS_START = 4u;
const WEIGHTED_VALUE_START = MASS_START + COMPONENT_COUNT;
const MINIMUM_MASS: f32 = ${y(L)};
const MAXIMUM_ABSOLUTE_VALUE: f32 = ${y(M)};
const MINIMUM_VARIANCE: f32 = ${y(N)};
const MAXIMUM_INITIAL_VARIANCE: f32 = ${y(P)};
const MAXIMUM_REGULARIZATION: f32 = ${y(F)};
const MINIMUM_POSITIVE_WEIGHT: f32 = ${y(I)};
${w}
${T}

fn isEmbeddingValue(value: f32) -> bool {
  return isFiniteValue(value) && abs(value) <= MAXIMUM_ABSOLUTE_VALUE;
}
`}var re=`
let regularization = parameters[parametersOffset];
let tolerance = parameters[parametersOffset + 1u];
var valid = isFiniteValue(regularization) && regularization >= MINIMUM_VARIANCE &&
  regularization <= MAXIMUM_REGULARIZATION && isFiniteValue(tolerance) && tolerance >= 0.0;
var totalWeight = 0.0;
for (var component = 0u; component < COMPONENT_COUNT; component++) {
  let weight = initialWeights[initialWeightsOffset + component];
  let zeroWeight = (bitcast<u32>(weight) & 0x7fffffffu) == 0u;
  if (zeroWeight || (isFiniteValue(weight) && weight >= MINIMUM_POSITIVE_WEIGHT && weight <= 1.0)) {
    totalWeight += weight;
  } else {
    valid = false;
  }
}
valid = valid && totalWeight > 0.0;
for (var coefficient = 0u; coefficient < COEFFICIENT_COUNT; coefficient++) {
  let mean = initialMeans[initialMeansOffset + coefficient];
  let variance = initialVariance[initialVarianceOffset + coefficient];
  valid = valid && isEmbeddingValue(mean) &&
    isFiniteValue(variance) && variance >= MINIMUM_VARIANCE && variance <= MAXIMUM_INITIAL_VARIANCE;
  model[modelOffset + MEAN_START + coefficient] = mean;
  model[modelOffset + VARIANCE_START + coefficient] = variance;
}
for (var component = 0u; component < COMPONENT_COUNT; component++) {
  var weight = 0.0;
  if (valid) { weight = initialWeights[initialWeightsOffset + component] / totalWeight; }
  model[modelOffset + component] = weight;
}
control[controlOffset + VALIDITY] = select(0u, 1u, valid);
control[controlOffset + ITERATION_COUNT] = 0u;
control[controlOffset + CONVERGED] = 0u;
control[controlOffset + ITERATION_LIMIT_REACHED] = 0u;
control[controlOffset + INVALID_COUNT] = 0u;
control[controlOffset + EMPTY_COMPONENT_COUNT] = 0u;
control[controlOffset + LOG_LIKELIHOOD] = bitcast<u32>(getNaN());
control[controlOffset + RUNNING] = 1u;
`;function ie(e){return`
${e?`if (mask[maskOffset + index] == 0u) {
  rowClasses[rowClassesOffset + index] = MASKED_ROW;
  return;
}`:``}
for (var dimension = 0u; dimension < DIMENSIONS; dimension++) {
  if (!isEmbeddingValue(vectors[vectorsOffset + index * DIMENSIONS + dimension])) {
    rowClasses[rowClassesOffset + index] = INVALID_ROW;
    return;
  }
}
rowClasses[rowClassesOffset + index] = USABLE_ROW;
`}var ae=`
${C}

struct MixturePeak {
  component: u32,
  score: f32,
}

// The coarse density chooses a nearby reference and restores the published total.
// Its rounded score never determines the posterior or the convergence decision directly.
fn getCoarseLogDensity(row: u32, component: u32) -> f32 {
  var total = 0.0;
  for (var dimension = 0u; dimension < DIMENSIONS; dimension++) {
    let coefficient = component * DIMENSIONS + dimension;
    let variance = model[modelOffset + VARIANCE_START + coefficient];
    let value = vectors[vectorsOffset + row * DIMENSIONS + dimension];
    let residual = (value - model[modelOffset + MEAN_START + coefficient]) / sqrt(variance);
    total -= 0.5 * (residual * residual + log(variance));
  }
  return total;
}

fn getRelativeMixtureScore(row: u32, modelStart: u32, component: u32, reference: u32) -> f32 {
  var total = vec2<f32>(0.0);
  for (var dimension = 0u; dimension < DIMENSIONS; dimension++) {
    let coefficient = component * DIMENSIONS + dimension;
    let referenceCoefficient = reference * DIMENSIONS + dimension;
    let mean = model[modelStart + MEAN_START + coefficient];
    let referenceMean = model[modelOffset + MEAN_START + referenceCoefficient];
    let variance = model[modelStart + VARIANCE_START + coefficient];
    let referenceVariance = model[modelOffset + VARIANCE_START + referenceCoefficient];
    if (mean == referenceMean && variance == referenceVariance) { continue; }
    let value = vectors[vectorsOffset + row * DIMENSIONS + dimension];
    let residual = value - mean;
    let referenceResidual = value - referenceMean;
    var relativeSquare = 0.0;
    if (variance == referenceVariance) {
      // Difference of squares, with the observation already cancelled from the first factor.
      relativeSquare = (referenceMean - mean) * (residual + referenceResidual) / variance;
    } else {
      let scaled = residual / sqrt(variance);
      let referenceScaled = referenceResidual / sqrt(referenceVariance);
      relativeSquare = scaled * scaled - referenceScaled * referenceScaled;
    }
    addCompensated(&total, -0.5 * relativeSquare);
    addCompensated(&total, -0.5 * log(variance / referenceVariance));
  }
  addCompensated(&total, log(model[modelStart + component]));
  return getCompensated(total);
}

fn getRelativeMixtureScores(
  row: u32,
  modelStart: u32,
  reference: u32,
  scores: ptr<function, array<f32, COMPONENT_COUNT>>
) -> MixturePeak {
  var peak = MixturePeak(0xffffffffu, -1e38);
  for (var component = 0u; component < COMPONENT_COUNT; component++) {
    if (model[modelStart + component] > 0.0) {
      let score = getRelativeMixtureScore(row, modelStart, component, reference);
      (*scores)[component] = score;
      if (score > peak.score) { peak = MixturePeak(component, score); }
    }
  }
  return peak;
}

fn scaleMixtureScores(
  modelStart: u32,
  peak: MixturePeak,
  scores: ptr<function, array<f32, COMPONENT_COUNT>>
) -> f32 {
  var tail = 0.0;
  for (var component = 0u; component < COMPONENT_COUNT; component++) {
    var scaled = 0.0;
    if (component == peak.component) {
      scaled = 1.0;
    } else if (model[modelStart + component] > 0.0) {
      scaled = exp((*scores)[component] - peak.score);
      tail += scaled;
    }
    (*scores)[component] = scaled;
  }
  return tail;
}

fn getMixtureLogNormalizer(tail: f32) -> f32 {
  // Two log(1 + tail) terms suffice below 2^-12 and preserve a tail below the spacing at 1.
  if (tail < 0.000244140625) { return tail - 0.5 * tail * tail; }
  return log(1.0 + tail);
}
`,oe=`
let responsibilityStart = responsibilitiesOffset + index * COMPONENT_COUNT;
let rowDensity = rowLogDensitiesOffset + index;
let rowChange = rowDensity + ROW_COUNT;
if (control[controlOffset + VALIDITY] == 0u || rowClasses[rowClassesOffset + index] != USABLE_ROW) {
  labels[labelsOffset + index] = 0xffffffffu;
  rowLogDensities[rowDensity] = 0.0;
  rowLogDensities[rowChange] = 0.0;
  for (var component = 0u; component < COMPONENT_COUNT; component++) {
    responsibilities[responsibilityStart + component] = 0.0;
  }
  return;
}

var reference = 0u;
var coarseMaximum = -1e38;
for (var component = 0u; component < COMPONENT_COUNT; component++) {
  let weight = model[modelOffset + component];
  if (weight > 0.0) {
    let score = getCoarseLogDensity(index, component) + log(weight);
    if (score > coarseMaximum) {
      reference = component;
      coarseMaximum = score;
    }
  }
}

var scores: array<f32, COMPONENT_COUNT>;
var peak = getRelativeMixtureScores(index, modelOffset, reference, &scores);
if (peak.component != reference) {
  reference = peak.component;
  peak = getRelativeMixtureScores(index, modelOffset, reference, &scores);
}
let tail = scaleMixtureScores(modelOffset, peak, &scores);
let normalizer = 1.0 + tail;
let logNormalizer = getMixtureLogNormalizer(tail);
for (var component = 0u; component < COMPONENT_COUNT; component++) {
  responsibilities[responsibilityStart + component] = scores[component] / normalizer;
}
labels[labelsOffset + index] = peak.component;
rowLogDensities[rowDensity] = getCoarseLogDensity(index, reference) +
  (peak.score + logNormalizer - 0.9189385332046727 * f32(DIMENSIONS));

var change = 0.0;
if (control[controlOffset + ITERATION_COUNT] > 0u && parameters[parametersOffset + 1u] > 0.0) {
  // Evaluate the old model against the same reference. The reference and Gaussian
  // constant cancel analytically, before either absolute log density is rounded.
  let previousStart = modelOffset + MODEL_LENGTH;
  let previousPeak = getRelativeMixtureScores(index, previousStart, reference, &scores);
  let previousTail = scaleMixtureScores(previousStart, previousPeak, &scores);
  change = (peak.score - previousPeak.score) +
    (logNormalizer - getMixtureLogNormalizer(previousTail));
}
rowLogDensities[rowChange] = change;
`,se=`
let rowClass = rowClasses[rowClassesOffset + row];
if (statistic == LOG_LIKELIHOOD_STATISTIC) {
  partialSum = rowLogDensities[rowLogDensitiesOffset + row];
} else if (statistic == USABLE_COUNT_STATISTIC) {
  partialSum = select(0.0, 1.0, rowClass == USABLE_ROW);
} else if (statistic == INVALID_COUNT_STATISTIC) {
  partialSum = select(0.0, 1.0, rowClass == INVALID_ROW);
} else if (statistic == LIKELIHOOD_CHANGE_STATISTIC) {
  partialSum = rowLogDensities[rowLogDensitiesOffset + ROW_COUNT + row];
} else if (rowClass == USABLE_ROW) {
  if (statistic < WEIGHTED_VALUE_START) {
    partialSum = responsibilities[responsibilitiesOffset + row * COMPONENT_COUNT + statistic - MASS_START];
  } else {
    let coefficient = statistic - WEIGHTED_VALUE_START;
    let component = coefficient / DIMENSIONS;
    let dimension = coefficient % DIMENSIONS;
    let probability = responsibilities[responsibilitiesOffset + row * COMPONENT_COUNT + component];
    partialSum = probability * vectors[vectorsOffset + row * DIMENSIONS + dimension];
  }
}
`;function ce(e,t){return`
if (control[controlOffset + RUNNING] == 0u) { return; }
let count = statistics[statisticsOffset + USABLE_COUNT_STATISTIC];
control[controlOffset + INVALID_COUNT] = u32(statistics[statisticsOffset + INVALID_COUNT_STATISTIC]);
if (control[controlOffset + VALIDITY] == 0u || count == 0.0) {
  control[controlOffset + VALIDITY] = 0u;
  control[controlOffset + RUNNING] = 0u;
  ${t}
  return;
}
var emptyCount = 0u;
for (var component = 0u; component < COMPONENT_COUNT; component++) {
  emptyCount += select(0u, 1u, statistics[statisticsOffset + MASS_START + component] <= MINIMUM_MASS);
}
control[controlOffset + EMPTY_COMPONENT_COUNT] = emptyCount;
let iterations = control[controlOffset + ITERATION_COUNT];
let current = statistics[statisticsOffset + LOG_LIKELIHOOD_STATISTIC];
let likelihoodChange = statistics[statisticsOffset + LIKELIHOOD_CHANGE_STATISTIC];
control[controlOffset + LOG_LIKELIHOOD] = bitcast<u32>(current);
let tolerance = parameters[parametersOffset + 1u];
if (iterations > 0u && abs(likelihoodChange) / count < tolerance) {
  control[controlOffset + CONVERGED] = 1u;
  control[controlOffset + RUNNING] = 0u;
  ${t}
} else if (iterations == MAXIMUM_ITERATIONS) {
  control[controlOffset + ITERATION_LIMIT_REACHED] = 1u;
  control[controlOffset + RUNNING] = 0u;
  ${t}
} else {
  ${e}
}
`}var le=`
let component = index / DIMENSIONS;
let mass = statistics[statisticsOffset + MASS_START + component];
var mean = model[modelOffset + MEAN_START + index];
if (mass > MINIMUM_MASS) {
  let weightedTotal = statistics[statisticsOffset + WEIGHTED_VALUE_START + index];
  // The exact weighted mean is in range; clamp float32 division overshoot at the endpoints.
  mean = clamp(weightedTotal / mass, -MAXIMUM_ABSOLUTE_VALUE, MAXIMUM_ABSOLUTE_VALUE);
}
nextMeans[nextMeansOffset + index] = mean;
`,z=`
let component = statistic / DIMENSIONS;
let dimension = statistic % DIMENSIONS;
let probability = responsibilities[responsibilitiesOffset + row * COMPONENT_COUNT + component];
if (probability > 0.0) {
  let value = vectors[vectorsOffset + row * DIMENSIONS + dimension];
  let anchor = nextMeans[nextMeansOffset + statistic];
  let difference = getEmbeddingAnchorDifference(value, anchor);
  CENTERED_TERM
}
`,ue=z.replace(`CENTERED_TERM`,`partialSum = probability * difference;
  // A rounded subtraction can lose the anchor before large opposite residuals cancel.
  partialCorrection = probability * getAdditionRoundingError(value, -anchor, difference);`),de=z.replace(`CENTERED_TERM`,`let mass = statistics[statisticsOffset + MASS_START + component];
  if (mass > MINIMUM_MASS) {
    let meanOffset = meanOffsetTotals[meanOffsetTotalsOffset + statistic] / mass;
    let deviation = difference - meanOffset;
    partialSum = probability * (deviation * deviation);
  }`),fe=`
let component = index / DIMENSIONS;
let mass = statistics[statisticsOffset + MASS_START + component];
let previousStart = modelOffset + MODEL_LENGTH;
model[previousStart + MEAN_START + index] = model[modelOffset + MEAN_START + index];
model[previousStart + VARIANCE_START + index] = model[modelOffset + VARIANCE_START + index];
if (mass > MINIMUM_MASS) {
  let meanOffset = meanOffsetTotals[meanOffsetTotalsOffset + index] / mass;
  let roundedMean = nextMeans[nextMeansOffset + index] + meanOffset;
  model[modelOffset + MEAN_START + index] =
    clamp(roundedMean, -MAXIMUM_ABSOLUTE_VALUE, MAXIMUM_ABSOLUTE_VALUE);
  model[modelOffset + VARIANCE_START + index] =
    varianceTotals[varianceTotalsOffset + index] / mass + parameters[parametersOffset];
}
if (index % DIMENSIONS == 0u) {
  model[previousStart + component] = model[modelOffset + component];
  var weight = 0.0;
  if (mass > MINIMUM_MASS) {
    var retainedMass = 0.0;
    for (var other = 0u; other < COMPONENT_COUNT; other++) {
      let otherMass = statistics[statisticsOffset + MASS_START + other];
      if (otherMass > MINIMUM_MASS) { retainedMass += otherMass; }
    }
    weight = mass / retainedMass;
  }
  model[modelOffset + component] = weight;
}
if (index == 0u) { control[controlOffset + ITERATION_COUNT] += 1u; }
`,pe=`
let valid = control[controlOffset + VALIDITY] != 0u;
if (index < COMPONENT_COUNT) {
  weights[weightsOffset + index] = select(getNaN(), model[modelOffset + index], valid);
}
means[meansOffset + index] = select(getNaN(), model[modelOffset + MEAN_START + index], valid);
varianceOut[varianceOutOffset + index] = select(getNaN(), model[modelOffset + VARIANCE_START + index], valid);
`,me=`
validityOut[validityOutOffset] = control[controlOffset + VALIDITY];
invalidCountOut[invalidCountOutOffset] = control[controlOffset + INVALID_COUNT];
emptyComponentCountOut[emptyComponentCountOutOffset] = control[controlOffset + EMPTY_COMPONENT_COUNT];
iterationCountOut[iterationCountOutOffset] = control[controlOffset + ITERATION_COUNT];
convergedOut[convergedOutOffset] = control[controlOffset + CONVERGED];
iterationLimitReachedOut[iterationLimitReachedOutOffset] = control[controlOffset + ITERATION_LIMIT_REACHED];
logLikelihoodOut[logLikelihoodOutOffset] = bitcast<f32>(control[controlOffset + LOG_LIKELIHOOD]);
`,B=`GPUEmbeddingMixture`,V=64,H=2,U={rows:0,coefficients:1,statisticTiles:2,statisticMerge:3,varianceTiles:4,varianceMerge:5};function W(e,n){let{id:i,props:a,maximumIterations:o}=n,{rowCount:s,dimensions:c,componentCount:f,vectors:p,mask:h,parameters:y,output:S}=a,{status:C}=S,w=f*c,T=4+f+w,E=(f+2*w)*(o>0?2:1),D=Math.ceil(s/256),O=D>1,k=`${i}-internal`,A=ne(s,c,f,o);m(e,i,{vectors:p,mask:h,parameters:y,initialWeights:a.initialWeights,initialMeans:a.initialMeans,initialVariance:a.initialVariance,"output.labels":S.labels,"output.responsibilities":S.responsibilities,"output.weights":S.weights,"output.means":S.means,"output.variance":S.variance,"output.logLikelihood":S.logLikelihood,"output.validity":S.validity,...Object.fromEntries(Object.entries(C).map(([e,t])=>[`output.status.${e}`,t]))});let j=e.device.limits;r(i,`storage bindings per dispatch`,8,j.maxStorageBuffersPerShaderStage),r(i,`tree workgroup size X`,256,j.maxComputeWorkgroupSizeX),r(i,`tree invocations per workgroup`,256,j.maxComputeInvocationsPerWorkgroup),r(i,`tree workgroup storage byteLength`,256*H*Float32Array.BYTES_PER_ELEMENT,j.maxComputeWorkgroupStorageSize);for(let[n,a]of Object.entries({"row classes scratch":s,"row log densities scratch":2*s,"statistics scratch":T,"model scratch":E,"control scratch":8,"dispatch gate scratch":3*Object.keys(U).length,...O?{"tile partials scratch":H*D*T}:{},...o>0?{"next means scratch":w,"mean offset totals scratch":w,"variance totals scratch":w}:{}})){let o=a*Uint32Array.BYTES_PER_ELEMENT;t(e.device,i,n,o,`reduce rowCount, dimensions or componentCount`),r(i,`${n} byteLength`,o,j.maxBufferSize)}let M=_(e,{id:`${k}-dispatch`,operation:B,shapes:[[s,V],[w,V],[T*D*256,256],[T*256,256],[w*D*256,256],[w*256,256]]});function N(t,n,r){return b(`${k}-${t}`,t=>d(e,t,n,r))}let P=N(`model`,`float32`,E),F=N(`control`,`uint32`,8),I=N(`row-classes`,`uint32`,s),L=N(`row-log-densities`,`float32`,2*s),R=N(`statistics`,`float32`,T),z=O?N(`tile-partials`,`float32`,H*T*D):void 0,W=g,G=W(`vectors`,p),K=W(`parameters`,y),q=W(`rowClasses`,I),J=W(`model`,P),Y=W(`control`,F),X=W(`control`,F,`read_write`),Z=W(`statistics`,R),Q=W(`responsibilities`,S.responsibilities),$=[];function he(t,n,r,i,a,{gateSlots:o,termDeclarations:s=``,compensated:c=!1}={}){let d=`${A}
const TERM_COUNT = ${n}u;
const TILE_SIZE = 256u;
${c?ee:u}`,f=c?te:l(),p=c?`var partialSum = 0.0;
var partialCorrection = 0.0;`:`var partialSum = 0.0;`,m=`destination[destinationOffset + workgroupIndex] = ${c?`meanPartials[0].x + meanPartials[0].y`:`partialSums[0]`};`,h=c&&z?`let position = destinationOffset + ${H}u * workgroupIndex;
  destination[position] = meanPartials[0].x;
  destination[position + 1u] = meanPartials[0].y;`:m,g=c?`let position = sourceOffset +
    ${H}u * (localInvocationIndex * TERM_COUNT + workgroupIndex);
  partialSum = source[position];
  partialCorrection = source[position + 1u];`:`partialSum = source[sourceOffset + localInvocationIndex * TERM_COUNT + workgroupIndex];`;$.push(v(e,{id:`${t}-tiles`,operation:B,variant:`tree-tiles`,invocationCount:D*n*256,workgroupSize:256,guardIndex:!1,declarations:`${d}\n${s}`,bindings:[...i,W(`destination`,z??a,`read_write`)],...o?M.getGate(o[0]):{},body:`let statistic = workgroupIndex % TERM_COUNT;
let row = (workgroupIndex / TERM_COUNT) * TILE_SIZE + localInvocationIndex;
${p}
if (index < INVOCATION_COUNT && row < ROW_COUNT) {
  ${r}
}
${f}
if (index < INVOCATION_COUNT && localInvocationIndex == 0u) {
  ${h}
}`})),z&&$.push(v(e,{id:`${t}-merge`,operation:B,variant:`tree-merge`,invocationCount:n*256,workgroupSize:256,guardIndex:!1,declarations:`${d}\nconst TILE_COUNT = ${D}u;`,bindings:[W(`source`,z),W(`destination`,a,`read_write`)],...o?M.getGate(o[1]):{},body:`${p}
if (index < INVOCATION_COUNT && localInvocationIndex < TILE_COUNT) {
  ${g}
}
${f}
if (index < INVOCATION_COUNT && localInvocationIndex == 0u) {
  ${m}
}`}))}function ge(t,n){$.push(v(e,{id:`${t}-evaluate`,operation:B,variant:`log-sum-exp`,invocationCount:s,workgroupSize:V,declarations:`${A}\n${ae}`,bindings:[G,q,J,Y,K,W(`labels`,S.labels,`read_write`),W(`responsibilities`,S.responsibilities,`read_write`),W(`rowLogDensities`,L,`read_write`)],...n?M.getGate(U.rows):{},body:oe})),he(`${t}-statistics`,T,se,[q,G,Q,W(`rowLogDensities`,L)],R,{compensated:!0,gateSlots:n?[U.statisticTiles,U.statisticMerge]:void 0}),$.push(v(e,{id:`${t}-check`,operation:B,variant:`stop-or-continue`,invocationCount:1,declarations:A,bindings:[Z,K,X,M.binding],body:ce(M.armWGSL,M.disarmWGSL)}))}if($.push(v(e,{id:`${i}-initialize`,operation:B,variant:`initial-model`,invocationCount:1,declarations:A,bindings:[K,W(`initialWeights`,a.initialWeights),W(`initialMeans`,a.initialMeans),W(`initialVariance`,a.initialVariance),W(`model`,P,`read_write`),X],body:re}),v(e,{id:`${i}-row-classes`,operation:B,variant:`usable-rows`,invocationCount:s,workgroupSize:V,declarations:A,bindings:[G,W(`rowClasses`,I,`read_write`),...h?[W(`mask`,h)]:[]],body:ie(!!h)})),ge(`${i}-initial`,!1),o>0){let t=N(`next-means`,`float32`,w),n=N(`mean-offset-totals`,`float32`,w),r=N(`variance-totals`,`float32`,w),a=W(`nextMeans`,t),s=W(`meanOffsetTotals`,n),c=[U.varianceTiles,U.varianceMerge];for(let l=0;l<o;l++){let o=`${i}-update-${l+1}`;$.push(v(e,{id:`${o}-means`,operation:B,variant:`weighted-means`,invocationCount:w,workgroupSize:V,declarations:A,bindings:[J,Z,W(`nextMeans`,t,`read_write`)],...M.getGate(U.coefficients),body:le})),he(`${o}-mean-offset`,w,ue,[G,Q,a],n,{compensated:!0,gateSlots:c,termDeclarations:x}),he(`${o}-variance`,w,de,[G,Q,a,s,Z],r,{gateSlots:c,termDeclarations:x}),$.push(v(e,{id:`${o}-model`,operation:B,variant:`update-parameters`,invocationCount:w,workgroupSize:V,declarations:A,bindings:[Z,a,s,W(`varianceTotals`,r),K,W(`model`,P,`read_write`),X],...M.getGate(U.coefficients),body:fe})),ge(o,!0)}}return $.push(v(e,{id:`${i}-publish-model`,operation:B,variant:`publish-model`,invocationCount:w,workgroupSize:V,declarations:A,bindings:[J,Y,W(`weights`,S.weights,`read_write`),W(`means`,S.means,`read_write`),W(`varianceOut`,S.variance,`read_write`)],body:pe}),v(e,{id:`${i}-publish-status`,operation:B,variant:`publish-status`,invocationCount:1,declarations:A,bindings:[Y,W(`validityOut`,S.validity,`read_write`),W(`invalidCountOut`,C.invalidCount,`read_write`),W(`emptyComponentCountOut`,C.emptyComponentCount,`read_write`),W(`iterationCountOut`,C.iterationCount,`read_write`),W(`convergedOut`,C.converged,`read_write`),W(`iterationLimitReachedOut`,C.iterationLimitReached,`read_write`),W(`logLikelihoodOut`,S.logLikelihood,`read_write`)],body:me})),$}var G=[`invalidCount`,`emptyComponentCount`,`iterationCount`,`converged`,`iterationLimitReached`],K=class{id;props;maximumIterations;estimatedCommandNodeCount;commandNodes=new WeakMap;constructor(t){let r=f(t,[`id`,`rowCount`,`dimensions`,`componentCount`,`maximumIterations`,`vectors`,`mask`,`initialWeights`,`initialMeans`,`initialVariance`,`parameters`,`output`]),c=r.id??`embedding-mixture`;e(c,r.output!==null&&typeof r.output==`object`,`output must be a map of caller-owned graph views`);let l=f(r.output,[`labels`,`responsibilities`,`weights`,`means`,`variance`,`logLikelihood`,`validity`,`status`]);e(c,l.status!==null&&typeof l.status==`object`,`output.status must contain all five caller-owned uint32 views`);let u=p(c,l.status,G);this.props=Object.freeze({...r,output:Object.freeze({...l,status:u})}),this.id=c,this.maximumIterations=r.maximumIterations??16;let{rowCount:d,dimensions:m,componentCount:g}=r;i(c,`rowCount`,d,1,A),i(c,`dimensions`,m,1,128),i(c,`componentCount`,g,1,16),i(c,`maximumIterations`,this.maximumIterations,0,64),i(c,`rowCount * dimensions * componentCount`,d*m*g,1,j);let _=g*m,v=[[`vectors`,r.vectors,`float32`,d*m],[`initialWeights`,r.initialWeights,`float32`,g],[`initialMeans`,r.initialMeans,`float32`,_],[`initialVariance`,r.initialVariance,`float32`,_],[`parameters`,r.parameters,`float32`,2],[`output.labels`,l.labels,`uint32`,d],[`output.responsibilities`,l.responsibilities,`float32`,d*g],[`output.weights`,l.weights,`float32`,g],[`output.means`,l.means,`float32`,_],[`output.variance`,l.variance,`float32`,_],[`output.logLikelihood`,l.logLikelihood,`float32`,1],[`output.validity`,l.validity,`uint32`,1]],y={id:c,contributor:`GPUEmbeddingMixture`};for(let[e,t,r,i]of v)a(t,[r],y,e),n(c,e,t,i);r.mask!==void 0&&(a(r.mask,[`uint32`],y,`mask`),n(c,`mask`,r.mask,d));for(let e of G){let t=`output.status.${e}`;a(u[e],[`uint32`],y,t),n(c,t,u[e],1)}let b={"output.labels":l.labels,"output.responsibilities":l.responsibilities,"output.weights":l.weights,"output.means":l.means,"output.variance":l.variance,"output.logLikelihood":l.logLikelihood,"output.validity":l.validity,...Object.fromEntries(G.map(e=>[`output.status.${e}`,u[e]]))};h(c,b,{strictAlignedBindings:!0}),s(c,b,{vectors:r.vectors,mask:r.mask,initialWeights:r.initialWeights,initialMeans:r.initialMeans,initialVariance:r.initialVariance,parameters:r.parameters});let x=d<=256?1:2;this.estimatedCommandNodeCount=6+x+this.maximumIterations*(4+3*x),o(c,this.estimatedCommandNodeCount)}getCommandNodes(e){let t=this.commandNodes.get(e);if(t)return t;let n=Object.freeze(W(e,this));return this.commandNodes.set(e,n),n}},q=160,J=2,Y=2,X=E({parameters:k,caption:`Color shows the probability of component 1 for each synthetic embedding.`,rebuildOn:[`maximumIterations`],createInputs({random:e,world:t}){let n=new Float32Array(320),r=new Float32Array(n.length),i=new Uint32Array(q);for(let a=0;a<q;a++){let o=a<72,s=2*Math.PI*e(),c=Math.sqrt(e()),l=(o?-.85:.8)+(o?1.05:1.35)*c*Math.cos(s),u=(o?.25:-.15)+(o?1.05:.63)*c*Math.sin(s);n.set([l,u],a*Y),r.set([t.width*(.5+l/5.2),.53+u/3.3],a*Y),i[a]=Number(a%19!=0)}return{vectors:n,positions:r,mask:i,index:O(r),selected:-1}},build(e,t,n){let r=e.allocate(`fit-settings`,`float32`,2),i=e.allocate(`labels`,`uint32`,q),a=e.allocate(`responsibilities`,`float32`,320),o=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new K({rowCount:q,dimensions:Y,componentCount:J,maximumIterations:n.maximumIterations,vectors:e.upload(`embeddings`,`float32`,t.vectors).view,mask:e.upload(`mask`,`uint32`,t.mask).view,initialWeights:e.upload(`initial-weights`,`float32`,Float32Array.of(.5,.5)).view,initialMeans:e.upload(`initial-means`,`float32`,Float32Array.of(-1,0,1,0)).view,initialVariance:e.upload(`initial-variance`,`float32`,Float32Array.of(1,2,1,2)).view,parameters:r.view,output:{labels:i.view,responsibilities:a.view,weights:e.allocate(`weights`,`float32`,J).view,means:e.allocate(`means`,`float32`,4).view,variance:e.allocate(`variance`,`float32`,4).view,logLikelihood:e.allocate(`log-likelihood`,`float32`,1).view,validity:o(`validity`),status:{invalidCount:o(`invalid-count`),emptyComponentCount:o(`empty-component-count`),iterationCount:o(`iteration-count`),converged:o(`converged`),iterationLimitReached:o(`iteration-limit-reached`)}}})),{outputs:{positions:e.upload(`points`,`float32x2`,t.positions),labels:i,responsibilities:a},update(e){r.write(R({regularization:e.regularization}))}}},async afterRun({outputs:e,read:t,upload:n}){let[r,i]=await Promise.all([t(e.labels),t(e.responsibilities)]),a=new Uint32Array(r.buffer,r.byteOffset,q),o=new Float32Array(i.buffer,i.byteOffset,320),s=Float32Array.from(a,(e,t)=>e===4294967295?NaN:o[t*J+1]);return{labels:a,probabilities:s,colors:n(`component-one`,`float32`,s)}},interaction:{kind:`probe`,hint:`inspect a posterior`,rest:[.5,.47],resolveAfterRun:!0,resolve(e,{inputs:t,extra:n}){let r=D(t.index,e.x,e.y,t.selected);return t.selected=r,{glyphs:[{shape:`ring`,at:[t.positions[2*r],t.positions[2*r+1]],radius:.027}],readout:t.mask[r]?n?`Label ${n.labels[r]} · P(1) ${(100*n.probabilities[r]).toFixed(0)}%`:`Fitting components`:`Masked embedding`}}},draw({outputs:e,extra:t}){let n={layer:`dots`,context:!0,positions:e.positions,radius:3};return t?[n,{layer:`dots`,positions:e.positions,values:t.colors,radius:4,ramp:`diverging`,range:[0,1]}]:[n]}});export{X as default};