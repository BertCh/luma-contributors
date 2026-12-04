import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,I as r,N as i,O as a,_ as o,j as s,v as c,w as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as d}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as f,n as p,r as m}from"./construction-snapshot-DoJVhTks.js";import{t as h}from"./gpu-spatial-lag-Dh_iSMB9.js";import{d as g}from"./spatial-weights-loss-CW3ZOBX8.js";import{i as _}from"./weights-construction-snapshot-BSTQgOz3.js";import{d as v,o as y,s as b,u as x}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as S}from"./uint64-wgsl-j3I60ZlC.js";import{p as C,r as w}from"./wgsl-common-BKrfDSni.js";import{t as T}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as E}from"./multiplication-rounding-error-wgsl-P721A62W.js";var D=Object.freeze({maximumSyntheticUnitCount:24,maximumDifferenceInDifferencesUnitCount:256,maximumPeriodCount:128,maximumIterations:256}),O=Math.fround(1e-7),k=Math.fround(.01);function A(e,t,n,r=!0){o(e,`unitCount`,t.unitCount,n?3:4,r?n?D.maximumSyntheticUnitCount:D.maximumDifferenceInDifferencesUnitCount:4294967295),o(e,`periodCount`,t.periodCount,2,r?128:4294967295),o(e,`preTreatmentPeriodCount`,t.preTreatmentPeriodCount,1,t.periodCount-1),a(e,`unitCount * periodCount`,t.unitCount*t.periodCount,4294967295)}function j(e,t,n=!0){A(e,t,!0,n),o(e,`treatedUnitRow`,t.treatedUnitRow,0,t.unitCount-1);let r=t.maximumIterations??128;return o(e,`maximumIterations`,r,0,n?256:4294967295),r}function M(e=1e-6){return u(`spatial-synthetic-control`,`tolerance`,e,O,k),new Float32Array([e])}function N(e=1e-6){return u(`spatial-difference-in-differences`,`relativeRankTolerance`,e,O,k),new Float32Array([e])}var P=Object.freeze({method:`exhaustive-placebo-in-space`,estimand:`The observed unit’s post-treatment outcome minus its untreated counterfactual by period.`,assumptions:Object.freeze([`No anticipation, no interference with donor units, and no simultaneous unit-specific shocks.`,`An adequate pre-treatment fit and a stable donor combination for the untreated post-treatment path.`,`Randomization interpretation requires exchangeable treatment assignment under the sharp null.`]),uncertainty:`Inclusive rank of the observed post/pre RMSPE among all assignments. No pointwise confidence intervals.`}),F=Object.freeze({method:`cluster-robust-cr1`,estimand:`The common direct effect of switching own treatment at fixed exposure and the common spillover effect per unit of exposure.`,assumptions:Object.freeze([`A common intervention date, no anticipation, and parallel untreated and unexposed trends across treatment and exposure.`,`Interference is captured by the supplied weights and exposure enters linearly, additively and with a common slope.`,`The direct treatment effect is common across units and exposure levels.`,`Treatment and exposure are separately identified. Uncertainty assumes independent clusters and adequate cluster support.`]),uncertainty:`CR1 cluster-robust standard errors with unrestricted dependence within the supplied clusters.`}),I=`
${w}
${C}
fn usableTolerance(value: f32) -> bool {
  return isFiniteValue(value) && value >= ${x(O)}
    && value <= ${x(k)};
}
fn scaledDifference(first: f32, second: f32, scale: f32) -> f32 {
  let difference = first - second;
  if (isFiniteValue(difference)) { return difference / scale; }
  return first / scale - second / scale;
}`,L=`GPUSpatialSyntheticControl`,R=32,z=`
${S}
struct PlaceboErrorParts {
  significand: u32,
  exponent: i32,
}
fn positivePlaceboErrorParts(bits: u32) -> PlaceboErrorParts {
  let exponent = i32(bits >> 23u);
  let fraction = bits & 0x7fffffu;
  if (exponent != 0i) { return PlaceboErrorParts(fraction | 0x800000u, exponent); }
  let shift = countLeadingZeros(fraction) - 8u;
  return PlaceboErrorParts(fraction << shift, 1i - i32(shift));
}
fn atLeastAsExtreme(first: vec2f, second: vec2f) -> bool {
  let firstBits = bitcast<vec2u>(first) & vec2u(0x7fffffffu);
  let secondBits = bitcast<vec2u>(second) & vec2u(0x7fffffffu);
  if (secondBits.y == 0u) { return true; }
  if (firstBits.y == 0u) { return false; }
  if (firstBits.x == 0u) { return true; }
  if (secondBits.x == 0u) { return false; }
  let firstPost = positivePlaceboErrorParts(firstBits.y);
  let firstPre = positivePlaceboErrorParts(firstBits.x);
  let secondPost = positivePlaceboErrorParts(secondBits.y);
  let secondPre = positivePlaceboErrorParts(secondBits.x);
  let difference = firstPost.exponent + secondPre.exponent - secondPost.exponent - firstPre.exponent;
  // Each product is in [2^46, 2^48). Only a one-bit alignment can be necessary.
  if (difference > 1i) { return true; }
  if (difference < -1i) { return false; }
  var left = multiplyUint32Wide(firstPost.significand, secondPre.significand);
  var right = multiplyUint32Wide(secondPost.significand, firstPre.significand);
  if (difference == 1i) { left = shiftLeftUint64(left, 1u); }
  if (difference == -1i) { right = shiftLeftUint64(right, 1u); }
  return compareUint64(left, right) >= 0i;
}`;function B(e,n,r,i){let{unitCount:a,periodCount:o,preTreatmentPeriodCount:s,treatedUnitRow:c,output:l}=r,u=a-1,d=u**2+u+4,p=a*d,m=u*s,h=a*m;t(e.device,n,`assignment state`,p*4,`Reduce unitCount`),t(e.device,n,`assignment design`,h*4,`Reduce unitCount or preTreatmentPeriodCount`);let g=f(e,`${n}-assignment-design`,`float32`,h),_=f(e,`${n}-assignments`,`float32`,p),S=y(e,{id:`${n}-dispatch`,operation:L,shapes:[[a,R]]}),C=v(`outcomes`,r.outcomes),w=v(`parameters`,r.parameters),T=v(`assignments`,_),E=v(`assignments`,_,`read_write`),D=v(`fitErrors`,l.fitErrors),O=`
const UNIT_COUNT = ${a}u;
const DONOR_COUNT = ${u}u;
const PERIOD_COUNT = ${o}u;
const PRE_PERIOD_COUNT = ${s}u;
const TREATED_UNIT_ROW = ${c}u;
const STATE_STRIDE = ${d}u;
const WEIGHTS_START = ${u**2}u;
const LIPSCHITZ = WEIGHTS_START + DONOR_COUNT;
const FIT_CODE = LIPSCHITZ + 1u;
const ITERATION_COUNT = FIT_CODE + 1u;
const INITIAL_GAP = ITERATION_COUNT + 1u;
const INVALID_FIT = 0.0;
const PENDING_FIT = 1.0;
const CONVERGED_FIT = 2.0;
fn donorRow(slot: u32, assignment: u32) -> u32 {
  return slot + select(0u, 1u, slot >= assignment);
}
fn assignmentStart(assignment: u32) -> u32 {
  return assignmentsOffset + assignment * STATE_STRIDE;
}
${I}`,k=`
fn gradientAt(start: u32, row: u32) -> f32 {
  var gradient = 0.0;
  for (var column = 0u; column < DONOR_COUNT; column++) {
    gradient += assignments[start + row * DONOR_COUNT + column] *
      assignments[start + WEIGHTS_START + column];
  }
  return gradient;
}
fn simplexGap(start: u32) -> f32 {
  var gradients: array<f32, ${u}>;
  var minimum = gradientAt(start, 0u);
  for (var row = 0u; row < DONOR_COUNT; row++) {
    gradients[row] = gradientAt(start, row);
    minimum = min(minimum, gradients[row]);
  }
  // max_v <gradient, weights - v> on the simplex puts v on a minimum-gradient donor.
  var gap = 0.0;
  for (var row = 0u; row < DONOR_COUNT; row++) {
    gap += assignments[start + WEIGHTS_START + row] * (gradients[row] - minimum);
  }
  return gap;
}`,A=(t,r,i,o)=>b(e,{id:`${n}-${t}`,operation:L,invocationCount:a,workgroupSize:R,bindings:r,declarations:i,body:o}),j=t=>b(e,{id:`${n}-gate-${t}`,operation:L,invocationCount:1,workgroupSize:R,bindings:[T,S.binding],declarations:O,body:`
for (var unit = 0u; unit < UNIT_COUNT; unit++) {
  if (assignments[assignmentStart(unit) + FIT_CODE] == PENDING_FIT) {
    ${S.armWGSL}
    return;
  }
}
${S.disarmWGSL}`}),M=[A(`initialize`,[C,w,E,v(`design`,g,`read_write`)],O+`
fn outcome(unit: u32, period: u32) -> f32 {
  return outcomes[outcomesOffset + unit * PERIOD_COUNT + period];
}
fn windowScale(begin: u32, end: u32) -> f32 {
  var scale = 0.0;
  for (var unit = 0u; unit < UNIT_COUNT; unit++) {
    for (var period = begin; period < end; period++) {
      scale = max(scale, abs(outcome(unit, period)));
    }
  }
  return select(scale, 1.0, scale == 0.0);
}`+k,`
let start = assignmentStart(index);
assignments[start + FIT_CODE] = INVALID_FIT;
assignments[start + ITERATION_COUNT] = 0.0;
if (!usableTolerance(parameters[parametersOffset])) { return; }
for (var unit = 0u; unit < UNIT_COUNT; unit++) {
  for (var period = 0u; period < PERIOD_COUNT; period++) {
    if (!isFiniteValue(outcome(unit, period))) { return; }
  }
}
let scale = windowScale(0u, PRE_PERIOD_COUNT);
let designStart = designOffset + index * ${m}u;
for (var donor = 0u; donor < DONOR_COUNT; donor++) {
  for (var period = 0u; period < PRE_PERIOD_COUNT; period++) {
    let donorOutcome = outcome(donorRow(donor, index), period);
    let assignedOutcome = outcome(index, period);
    let contrast = scaledDifference(donorOutcome, assignedOutcome, scale);
    // Refuse contrasts whose squares can flush to zero, even when the panel is finite.
    let donorBits = bitcast<u32>(donorOutcome);
    let assignedBits = bitcast<u32>(assignedOutcome);
    let distinct = donorBits != assignedBits && ((donorBits | assignedBits) & 0x7fffffffu) != 0u;
    if (distinct && abs(contrast) < ${x(2**-63)}) { return; }
    design[designStart + donor * PRE_PERIOD_COUNT + period] = contrast;
  }
  assignments[start + WEIGHTS_START + donor] = 1.0 / f32(DONOR_COUNT);
}
// On the simplex, subtracting the assigned unit from each donor preserves the objective.
// The maximum absolute row sum of the symmetric Gram bounds its spectral norm.
var lipschitz = 0.0;
for (var row = 0u; row < DONOR_COUNT; row++) {
  var rowSum = 0.0;
  for (var column = 0u; column < DONOR_COUNT; column++) {
    var product = 0.0;
    for (var period = 0u; period < PRE_PERIOD_COUNT; period++) {
      product += design[designStart + row * PRE_PERIOD_COUNT + period] *
        design[designStart + column * PRE_PERIOD_COUNT + period];
    }
    assignments[start + row * DONOR_COUNT + column] = product;
    rowSum += abs(product);
  }
  lipschitz = max(lipschitz, rowSum);
}
assignments[start + LIPSCHITZ] = lipschitz;
let initialGap = simplexGap(start);
assignments[start + INITIAL_GAP] = initialGap;
assignments[start + FIT_CODE] = select(PENDING_FIT, CONVERGED_FIT, initialGap == 0.0);`),j(`initial`)];for(let t=0;t<i;t++)M.push(b(e,{id:`${n}-project-${t}`,operation:L,invocationCount:a,workgroupSize:R,...S.getGate(0),bindings:[w,E],declarations:O+k,body:`
let start = assignmentStart(index);
if (assignments[start + FIT_CODE] != PENDING_FIT) { return; }
var candidates: array<f32, ${u}>;
var ordered: array<f32, ${u}>;
for (var row = 0u; row < DONOR_COUNT; row++) {
  let candidate = assignments[start + WEIGHTS_START + row] -
    gradientAt(start, row) / assignments[start + LIPSCHITZ];
  candidates[row] = candidate;
  ordered[row] = candidate;
}
// Euclidean simplex projection: solve sum(max(candidate - threshold, 0)) = 1.
for (var row = 1u; row < DONOR_COUNT; row++) {
  let value = ordered[row];
  var position = row;
  while (position > 0u) {
    if (ordered[position - 1u] >= value) { break; }
    ordered[position] = ordered[position - 1u];
    position--;
  }
  ordered[position] = value;
}
var prefix = 0.0;
var threshold = 0.0;
for (var row = 0u; row < DONOR_COUNT; row++) {
  prefix += ordered[row];
  let trial = (prefix - 1.0) / f32(row + 1u);
  if (ordered[row] > trial) { threshold = trial; }
}
var mass = 0.0;
for (var row = 0u; row < DONOR_COUNT; row++) {
  candidates[row] = max(0.0, candidates[row] - threshold);
  mass += candidates[row];
}
assignments[start + ITERATION_COUNT] += 1.0;
if (!isFiniteValue(mass) || mass <= 0.0) {
  assignments[start + FIT_CODE] = INVALID_FIT;
  return;
}
for (var row = 0u; row < DONOR_COUNT; row++) {
  assignments[start + WEIGHTS_START + row] = candidates[row] / mass;
}
if (simplexGap(start) <= parameters[parametersOffset] * assignments[start + INITIAL_GAP]) {
  assignments[start + FIT_CODE] = CONVERGED_FIT;
}`})),M.push(j(String(t)));return M.push(A(`publish-fits`,[C,E,v(`weights`,l.weights,`read_write`),v(`counterfactual`,l.counterfactual,`read_write`),v(`effects`,l.effects,`read_write`),v(`fitErrors`,l.fitErrors,`read_write`),v(`placeboStatistics`,l.placeboStatistics,`read_write`),v(`validity`,l.validity,`read_write`)],O+`
fn outcome(unit: u32, period: u32) -> f32 {
  return outcomes[outcomesOffset + unit * PERIOD_COUNT + period];
}
fn windowScale(begin: u32, end: u32) -> f32 {
  var scale = 0.0;
  for (var unit = 0u; unit < UNIT_COUNT; unit++) {
    for (var period = begin; period < end; period++) {
      scale = max(scale, abs(outcome(unit, period)));
    }
  }
  return select(scale, 1.0, scale == 0.0);
}
fn predictPeriod(assignment: u32, period: u32, scale: f32) -> vec2f {
  let start = assignmentStart(assignment);
  let observed = outcome(assignment, period);
  var prediction = 0.0;
  var difference = 0.0;
  for (var donor = 0u; donor < DONOR_COUNT; donor++) {
    let value = outcome(donorRow(donor, assignment), period);
    let weight = assignments[start + WEIGHTS_START + donor];
    prediction += weight * (value / scale);
    difference += weight * scaledDifference(observed, value, scale);
  }
  return vec2f(clamp(prediction, -1.0, 1.0), difference);
}`,`
let start = assignmentStart(index);
var valid = assignments[start + FIT_CODE] != INVALID_FIT;
var preError = getNaN();
var postError = getNaN();
var gaps: array<f32, ${o}>;
var predictions: array<f32, ${o}>;
if (valid) {
  let preScale = windowScale(0u, PRE_PERIOD_COUNT);
  let postScale = windowScale(PRE_PERIOD_COUNT, PERIOD_COUNT);
  var preMagnitude = 0.0;
  var postMagnitude = 0.0;
  for (var period = 0u; period < PERIOD_COUNT; period++) {
    let before = period < PRE_PERIOD_COUNT;
    let scale = select(postScale, preScale, before);
    let prediction = predictPeriod(index, period, scale);
    gaps[period] = prediction.y;
    predictions[period] = prediction.x * scale;
    if (index == TREATED_UNIT_ROW) { valid = valid && isFiniteValue(prediction.y * scale); }
    if (before) { preMagnitude = max(preMagnitude, abs(prediction.y)); }
    else { postMagnitude = max(postMagnitude, abs(prediction.y)); }
  }
  // Rescale each window's residuals before squaring. The panel's outcome scale alone
  // does not bound the smallest useful gap when two large outcomes nearly agree.
  let preDivisor = select(preMagnitude, 1.0, preMagnitude == 0.0);
  let postDivisor = select(postMagnitude, 1.0, postMagnitude == 0.0);
  var preSquare = 0.0;
  var postSquare = 0.0;
  for (var period = 0u; period < PERIOD_COUNT; period++) {
    let before = period < PRE_PERIOD_COUNT;
    let normalizedGap = gaps[period] / select(postDivisor, preDivisor, before);
    if (before) { preSquare += normalizedGap * normalizedGap; }
    else { postSquare += normalizedGap * normalizedGap; }
    if (index == TREATED_UNIT_ROW) { gaps[period] *= select(postScale, preScale, before); }
  }
  preError = preScale * (preMagnitude * sqrt(preSquare / f32(PRE_PERIOD_COUNT)));
  postError = postScale * (postMagnitude * sqrt(postSquare / f32(PERIOD_COUNT - PRE_PERIOD_COUNT)));
  valid = valid && isFiniteValue(preError) && isFiniteValue(postError);
}
if (!valid) { assignments[start + FIT_CODE] = INVALID_FIT; }
let missing = getNaN();
validity[validityOffset + index] = select(0u, 1u, valid);
fitErrors[fitErrorsOffset + index * 2u] = select(missing, preError, valid);
fitErrors[fitErrorsOffset + index * 2u + 1u] = select(missing, postError, valid);
var score = 0.0;
if (valid && postError > 0.0) {
  let scale = max(preError, postError);
  let normalizedPost = postError / scale;
  score = normalizedPost / (normalizedPost + preError / scale);
}
placeboStatistics[placeboStatisticsOffset + index] = select(missing, score, valid);
if (index == TREATED_UNIT_ROW) {
  for (var donor = 0u; donor < DONOR_COUNT; donor++) {
    weights[weightsOffset + donorRow(donor, index)] =
      select(missing, assignments[start + WEIGHTS_START + donor], valid);
  }
  weights[weightsOffset + index] = select(missing, 0.0, valid);
  for (var period = 0u; period < PERIOD_COUNT; period++) {
    counterfactual[counterfactualOffset + period] = select(missing, predictions[period], valid);
    effects[effectsOffset + period] = select(missing, gaps[period], valid);
  }
}`),b(e,{id:`${n}-rank`,operation:L,invocationCount:1,workgroupSize:R,bindings:[T,D,v(`pValue`,l.pValue,`read_write`),...Object.entries(l.status).map(([e,t])=>v(e,t,`read_write`))],declarations:O+z,body:`
let observedStart = assignmentStart(TREATED_UNIT_ROW);
let observedCode = assignments[observedStart + FIT_CODE];
let observed = vec2f(fitErrors[fitErrorsOffset + TREATED_UNIT_ROW * 2u],
  fitErrors[fitErrorsOffset + TREATED_UNIT_ROW * 2u + 1u]);
var unresolved = 0u;
var exceedances = 0u;
for (var unit = 0u; unit < UNIT_COUNT; unit++) {
  if (assignments[assignmentStart(unit) + FIT_CODE] != CONVERGED_FIT) {
    unresolved++;
  } else if (observedCode == CONVERGED_FIT) {
    let errors = vec2f(fitErrors[fitErrorsOffset + unit * 2u], fitErrors[fitErrorsOffset + unit * 2u + 1u]);
    exceedances += select(0u, 1u, atLeastAsExtreme(errors, observed));
  }
}
complete[completeOffset] = select(0u, 1u, unresolved == 0u);
unresolvedCount[unresolvedCountOffset] = unresolved;
iterationCount[iterationCountOffset] = u32(assignments[observedStart + ITERATION_COUNT]);
converged[convergedOffset] = select(0u, 1u, observedCode == CONVERGED_FIT);
iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, observedCode == PENDING_FIT);
pValue[pValueOffset] = select(getNaN(), f32(exceedances) / f32(UNIT_COUNT), unresolved == 0u);`})),M}var V=`GPUSpatialSyntheticControl`,H=[`overflow`,`candidateOverflow`,`invalidCount`,`inputIncomplete`,`complete`],U=`
const INPUT_INCOMPLETE = 0u;
const INVALID_COUNT = 1u;
const FIT_VALIDITY = 2u;
const CLUSTER_COUNT = 3u;
const MODEL_COMPLETE = 4u;`;function W(e,n,r,i){let{unitCount:a,periodCount:o,preTreatmentPeriodCount:s,output:c,spatialWeights:l}=r;t(e.device,n,`DiD status`,20,`A five-word storage binding is required`);let u=f(e,`${n}-fit-status`,`uint32`,5),d=v(`fitStatus`,u),p=v(`fitStatus`,u,`read_write`),m=H.flatMap(e=>{let t=l.status?.[e];return t?[{name:`source_${e}`,view:t,complete:e===`complete`}]:[]});return[...i.getCommandNodes(e),b(e,{id:`${n}-check-weights`,operation:V,invocationCount:1,workgroupSize:32,bindings:[p,...m.map(({name:e,view:t})=>v(e,t))],declarations:U,body:`
let incomplete = ${m.map(({name:e,complete:t})=>`${e}[${e}Offset] ${t?`==`:`!=`} 0u`).join(` || `)||`false`};
fitStatus[fitStatusOffset + INPUT_INCOMPLETE] = select(0u, 1u, incomplete);`}),...m.length?[b(e,{id:`${n}-suppress-exposure`,operation:V,invocationCount:a,workgroupSize:32,bindings:[d,v(`exposure`,c.exposure,`read_write`)],declarations:U+I,body:`if (fitStatus[fitStatusOffset + INPUT_INCOMPLETE] != 0u) {
  exposure[exposureOffset + index] = getNaN();
}`})]:[],b(e,{id:`${n}-fit`,operation:V,invocationCount:1,workgroupSize:32,bindings:[v(`outcomes`,r.outcomes),v(`parameters`,r.parameters),v(`treatment`,r.treatment),v(`clusterIds`,r.clusterIds),v(`exposure`,c.exposure),v(`coefficients`,c.coefficients,`read_write`),v(`standardErrors`,c.standardErrors,`read_write`),p],declarations:U+I+T+E+`
const UNIT_COUNT = ${a}u;
const PERIOD_COUNT = ${o}u;
const PRE_PERIOD_COUNT = ${s}u;
const POST_PERIOD_COUNT = PERIOD_COUNT - PRE_PERIOD_COUNT;

fn unitChange(unit: u32) -> f32 {
  let begin = outcomesOffset + unit * PERIOD_COUNT;
  var scale = 0.0;
  for (var period = 0u; period < PERIOD_COUNT; period++) {
    let value = outcomes[begin + period];
    if (!isFiniteValue(value)) { return getNaN(); }
    scale = max(scale, abs(value));
  }
  if (scale == 0.0) { return 0.0; }
  // Use power-of-two scaling and preserve the low parts through the signed sum.
  let shift = clamp(-frexp(scale).exp, -126i, 126i);
  var total = 0.0;
  var remainder = 0.0;
  if (PRE_PERIOD_COUNT == POST_PERIOD_COUNT) {
    for (var period = 0u; period < PRE_PERIOD_COUNT; period++) {
      let postValue = ldexp(outcomes[begin + PRE_PERIOD_COUNT + period], shift);
      let negativePre = -ldexp(outcomes[begin + period], shift);
      let term = postValue + negativePre;
      let next = total + term;
      remainder += getAdditionRoundingError(postValue, negativePre, term) +
        getAdditionRoundingError(total, term, next);
      total = next;
    }
    return ldexp((total + remainder) / f32(PRE_PERIOD_COUNT), -shift);
  }
  // Common denominator avoids independently rounding two large window means.
  for (var period = 0u; period < PERIOD_COUNT; period++) {
    let value = ldexp(outcomes[begin + period], shift);
    let weight = select(f32(PRE_PERIOD_COUNT), -f32(POST_PERIOD_COUNT), period < PRE_PERIOD_COUNT);
    let term = value * weight;
    let next = total + term;
    remainder += getMultiplicationRoundingError(value, weight, term) +
      getAdditionRoundingError(total, term, next);
    total = next;
  }
  return ldexp((total + remainder) / f32(PRE_PERIOD_COUNT * POST_PERIOD_COUNT), -shift);
}

fn restoreSlope(value: f32, responseScale: f32, exposureScale: f32) -> f32 {
  if (value == 0.0) { return 0.0; }
  let coefficient = frexp(value);
  let response = frexp(responseScale);
  let predictor = frexp(exposureScale);
  let fraction = frexp(coefficient.fract * response.fract / predictor.fract);
  let exponent = coefficient.exp + response.exp - predictor.exp + fraction.exp;
  if (exponent > 128i) { return getNaN(); }
  if (exponent < -148i) { return 0.0; }
  return ldexp(fraction.fract, exponent);
}
`,body:`
let missing = getNaN();
for (var component = 0u; component < 3u; component++) {
  coefficients[coefficientsOffset + component] = missing;
  standardErrors[standardErrorsOffset + component] = missing;
}
fitStatus[fitStatusOffset + INVALID_COUNT] = 0u;
fitStatus[fitStatusOffset + FIT_VALIDITY] = 0u;
fitStatus[fitStatusOffset + CLUSTER_COUNT] = 0u;
fitStatus[fitStatusOffset + MODEL_COMPLETE] = 0u;
if (fitStatus[fitStatusOffset + INPUT_INCOMPLETE] != 0u) { return; }
let tolerance = parameters[parametersOffset];
if (!usableTolerance(tolerance)) { return; }

var rows: array<vec2f, ${a}>;
var invalid = 0u;
var responseScale = 0.0;
var exposureScale = 0.0;
for (var unit = 0u; unit < UNIT_COUNT; unit++) {
  let change = unitChange(unit);
  let spatialExposure = exposure[exposureOffset + unit];
  if (!isFiniteValue(change) || !isFiniteValue(spatialExposure) || spatialExposure < 0.0
      || treatment[treatmentOffset + unit] > 1u || clusterIds[clusterIdsOffset + unit] >= UNIT_COUNT) {
    invalid++;
  } else {
    rows[unit] = vec2f(change, spatialExposure);
    responseScale = max(responseScale, abs(change));
    exposureScale = max(exposureScale, spatialExposure);
  }
}
fitStatus[fitStatusOffset + INVALID_COUNT] = invalid;
if (invalid != 0u) { return; }
if (responseScale == 0.0) { responseScale = 1.0; }
if (exposureScale == 0.0) { exposureScale = 1.0; }

var sums: array<vec2f, 2>;
var origins: array<vec2f, 2>;
var counts = vec2f(0.0);
var clusterScores: array<vec4f, ${a}>;
var occupied = 0u;
for (var unit = 0u; unit < UNIT_COUNT; unit++) {
  let label = clusterIds[clusterIdsOffset + unit];
  if (clusterScores[label].w == 0.0) {
    clusterScores[label].w = 1.0;
    occupied++;
  }
  let treatmentGroup = treatment[treatmentOffset + unit];
  let value = rows[unit];
  if (counts[treatmentGroup] == 0.0) { origins[treatmentGroup] = value; }
  let origin = origins[treatmentGroup];
  rows[unit] = vec2f(scaledDifference(value.x, origin.x, responseScale),
    scaledDifference(value.y, origin.y, exposureScale));
  sums[treatmentGroup] += rows[unit];
  counts[treatmentGroup] += 1.0;
}
fitStatus[fitStatusOffset + CLUSTER_COUNT] = occupied;
if (counts.x == 0.0 || counts.y == 0.0) { return; }
let controlDeviation = sums[0] / counts.x;
let treatedDeviation = sums[1] / counts.y;

// Partial out the two group indicators before fitting the common exposure slope.
var exposureSquare = 0.0;
var crossProduct = 0.0;
for (var unit = 0u; unit < UNIT_COUNT; unit++) {
  let treated = treatment[treatmentOffset + unit] == 1u;
  rows[unit] -= select(controlDeviation, treatedDeviation, treated);
  exposureSquare += rows[unit].y * rows[unit].y;
  crossProduct += rows[unit].x * rows[unit].y;
}
if (exposureSquare <= f32(UNIT_COUNT) * tolerance * tolerance) { return; }
let slope = crossProduct / exposureSquare;
let meanControl = origins[0] / vec2f(responseScale, exposureScale) + controlDeviation;
let meanDifference = vec2f(scaledDifference(origins[1].x, origins[0].x, responseScale),
  scaledDifference(origins[1].y, origins[0].y, exposureScale)) + (treatedDeviation - controlDeviation);
let coefficientsValue = vec3f(
  (meanControl.x - slope * meanControl.y) * responseScale,
  (meanDifference.x - slope * meanDifference.y) * responseScale,
  restoreSlope(slope, responseScale, exposureScale));
if (!isFiniteValue(coefficientsValue.x) || !isFiniteValue(coefficientsValue.y)
    || !isFiniteValue(coefficientsValue.z)) { return; }

for (var component = 0u; component < 3u; component++) {
  coefficients[coefficientsOffset + component] = coefficientsValue[component];
}
fitStatus[fitStatusOffset + FIT_VALIDITY] = 1u;
if (occupied < 2u) { return; }

// (X'X)^-1 X_g' u_g in the orthogonal basis of the two group indicators and
// the group-centered exposure column, followed by the original coefficient transform.
for (var unit = 0u; unit < UNIT_COUNT; unit++) {
  let label = clusterIds[clusterIdsOffset + unit];
  let treated = treatment[treatmentOffset + unit] == 1u;
  let residual = rows[unit].x - slope * rows[unit].y;
  let score = vec3f(
    select(residual / counts.x, 0.0, treated),
    select(0.0, residual / counts.y, treated),
    residual * rows[unit].y / exposureSquare);
  clusterScores[label] += vec4f(score, 0.0);
}
var square = vec3f(0.0);
for (var label = 0u; label < UNIT_COUNT; label++) {
  let score = clusterScores[label];
  let transformed = vec3f(
    score.x - meanControl.y * score.z,
    score.y - score.x - meanDifference.y * score.z,
    score.z);
  square += transformed * transformed;
}
let correction = f32(occupied) / f32(occupied - 1u) * f32(UNIT_COUNT - 1u) / f32(UNIT_COUNT - 3u);
let error = sqrt(square * correction);
let restored = vec3f(error.xy * responseScale, restoreSlope(error.z, responseScale, exposureScale));
if (!isFiniteValue(restored.x) || !isFiniteValue(restored.y) || !isFiniteValue(restored.z)) { return; }
for (var component = 0u; component < 3u; component++) {
  standardErrors[standardErrorsOffset + component] = restored[component];
}
fitStatus[fitStatusOffset + MODEL_COMPLETE] = 1u;`}),b(e,{id:`${n}-publish-status`,operation:V,invocationCount:1,workgroupSize:32,bindings:[d,v(`validity`,c.validity,`read_write`),v(`clusterCount`,c.clusterCount,`read_write`),...Object.entries(c.status).map(([e,t])=>v(e,t,`read_write`))],declarations:U,body:`
inputIncomplete[inputIncompleteOffset] = fitStatus[fitStatusOffset + INPUT_INCOMPLETE];
invalidCount[invalidCountOffset] = fitStatus[fitStatusOffset + INVALID_COUNT];
validity[validityOffset] = fitStatus[fitStatusOffset + FIT_VALIDITY];
clusterCount[clusterCountOffset] = fitStatus[fitStatusOffset + CLUSTER_COUNT];
complete[completeOffset] = fitStatus[fitStatusOffset + MODEL_COMPLETE];`})]}var G=[`complete`,`iterationCount`,`converged`,`iterationLimitReached`,`unresolvedCount`],K=[`complete`,`invalidCount`,`inputIncomplete`],q=class{static limits=D;id;props;inference;maximumIterations;estimatedCommandNodeCount;lag;inputs;outputs;constructor(t){let n=t.method;this.id=t.id??(n===`difference-in-differences`?`spatial-difference-in-differences`:`spatial-synthetic-control`);let{id:i}=this;if(e(i,n===void 0||n===`synthetic-control`||n===`difference-in-differences`,`method must be 'synthetic-control' or 'difference-in-differences'`),n===`difference-in-differences`){let n=p(t,[`unitCount`,`periodCount`,`preTreatmentPeriodCount`,`outcomes`,`parameters`,`treatment`,`clusterIds`,`spatialWeights`,`output`]);e(i,n.output!=null,`output must be a caller-owned view map`),e(i,n.spatialWeights!=null,`spatialWeights must be a packed square CSR port`);let r=p(n.output,[`exposure`,`coefficients`,`standardErrors`,`validity`,`clusterCount`,`status`]);e(i,r.status!=null,`output.status must be a map of uint32 scalar views`);let a=m(i,r.status,K),s=_(n.spatialWeights);e(i,!(`chunks`in s),`spatialWeights must be a single packed square CSR port`);let c=Object.freeze({...n,id:i,method:`difference-in-differences`,spatialWeights:s,output:Object.freeze({...r,status:a})});this.props=c,this.inference=F,this.maximumIterations=0,this.estimatedCommandNodeCount=7,A(i,c,!1),e(i,s.neighbors!=null,`spatialWeights.neighbors must be a packed uint32 view`),o(i,`spatialWeights.neighbors length`,s.neighbors.length,1,c.unitCount*(c.unitCount-1)),J(i,`spatialWeights.offsets`,s.offsets,`uint32`,c.unitCount+1),J(i,`treatment`,c.treatment,`uint32`,c.unitCount),J(i,`clusterIds`,c.clusterIds,`uint32`,c.unitCount),J(i,`output.exposure`,r.exposure,`float32`,c.unitCount),J(i,`output.coefficients`,r.coefficients,`float32`,3),J(i,`output.standardErrors`,r.standardErrors,`float32`,3),J(i,`output.validity`,r.validity,`uint32`,1),J(i,`output.clusterCount`,r.clusterCount,`uint32`,1);for(let e of K)J(i,`output.status.${e}`,a[e],`uint32`,1);for(let[e,t]of Object.entries(s.status??{}))t&&J(i,`spatialWeights.status.${e}`,t,`uint32`,1);g(i,s),this.lag=new h({id:`${i}-exposure`,values:c.treatment,weights:{...s,status:void 0},output:r.exposure}),this.inputs={outcomes:c.outcomes,parameters:c.parameters,treatment:c.treatment,clusterIds:c.clusterIds,offsets:s.offsets,neighbors:s.neighbors,spatialWeights:s.weights,distances:s.distances,...Object.fromEntries(Object.entries(s.status??{}).map(([e,t])=>[`spatialWeights.status.${e}`,t]))};let{status:l,...u}=c.output;this.outputs={...u,...l}}else{let n=p(t,[`unitCount`,`periodCount`,`preTreatmentPeriodCount`,`treatedUnitRow`,`maximumIterations`,`outcomes`,`parameters`,`output`]);e(i,n.output!=null,`output must be a caller-owned view map`);let r=p(n.output,[`weights`,`counterfactual`,`effects`,`fitErrors`,`placeboStatistics`,`pValue`,`validity`,`status`]);e(i,r.status!=null,`output.status must be a map of uint32 scalar views`);let a=m(i,r.status,G),o=Object.freeze({...n,id:i,method:`synthetic-control`,output:Object.freeze({...r,status:a})});this.props=o,this.inference=P,this.maximumIterations=j(i,o),this.estimatedCommandNodeCount=2*this.maximumIterations+4,J(i,`output.weights`,r.weights,`float32`,o.unitCount),J(i,`output.counterfactual`,r.counterfactual,`float32`,o.periodCount),J(i,`output.effects`,r.effects,`float32`,o.periodCount),J(i,`output.fitErrors`,r.fitErrors,`float32x2`,o.unitCount),J(i,`output.placeboStatistics`,r.placeboStatistics,`float32`,o.unitCount),J(i,`output.pValue`,r.pValue,`float32`,1),J(i,`output.validity`,r.validity,`uint32`,o.unitCount);for(let e of G)J(i,`output.status.${e}`,a[e],`uint32`,1);this.inputs={outcomes:o.outcomes,parameters:o.parameters};let{status:s,...c}=o.output;this.outputs={...c,...s}}let a=this.props;J(i,`outcomes`,a.outcomes,`float32`,a.unitCount*a.periodCount),J(i,`parameters`,a.parameters,`float32`,1);let s=Object.values(this.outputs);e(i,new Set(s.map(r)).size===s.length,`output views must use distinct buffers`),l(i,this.outputs,this.inputs),c(i,this.estimatedCommandNodeCount)}getCommandNodes(e){n(this.id,e,[...Object.values(this.inputs),...Object.values(this.outputs)]),d(e,this.id,{...this.inputs,...this.outputs});let{props:t}=this;return t.method===`difference-in-differences`?W(e,this.id,t,this.lag):B(e,this.id,t,this.maximumIterations)}};function J(e,t,n,r,a){i(e,t,n,a),s(n,[r],`${e} ${t}`,e)}export{M as a,N as i,q as n,F as r,K as t};