import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t,s as n}from"./spatial-context-DmS4L1rK.js";import{C as r,D as i,N as a,_ as o,j as s,v as c,w as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as d,d as f,n as p,r as m}from"./construction-snapshot-DoJVhTks.js";import{a as h,i as g}from"./graph-chunk-dispatch-DLy3DHz3.js";import{o as _,s as v,u as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as b,r as ee}from"./wgsl-common-BKrfDSni.js";import{a as x,l as S,s as C}from"./prediction-covariance-DcPzDAd4.js";import{r as w,t as T}from"./dense-solve-wgsl-TACaV1qx.js";import{t as E}from"./compensated-sum-wgsl-BN0GHFR_.js";import{t as D}from"./rounded-difference-wgsl-DgXXQtNj.js";var O=1e-6,k=2**-126;function A(t,n=0,r=new Float32Array(8)){let i=`getGPUKrigingVarianceReductionParameterValues`;a(i,`destination`,r,8),S(t,i),u(i,`measurementErrorVariance`,n,0),e(i,n===0||Math.fround(n)>0,`measurementErrorVariance must be zero or positive after float32 encoding`);let o=t.nugget??0,s=t.sill+o+n;u(i,`covariance.sill + covariance.nugget + measurementErrorVariance`,s,k),u(i,`covariance.range`,t.range,k);let c=n/s;e(i,n===0||Math.fround(c)>=k,`measurementErrorVariance must be a normal float32 fraction of the total observed variance when positive`);let l=Math.fround(o/s),d=Math.fround(t.sill/s);return e(i,d+l>0,`encoded latent variance (covariance.sill plus covariance.nugget) must be positive`),r.set([s,c,Number(n>0),0,C(t),l,d,t.range]),r}var j=`
fn readObservation(row: u32) -> vec2f {
  let offset = observationsOffset + 2u * row;
  return vec2f(observations[offset], observations[offset + 1u]);
}
`,M=`
fn readCandidate(row: u32) -> vec2f {
  let offset = candidatesOffset + 2u * row;
  return vec2f(candidates[offset], candidates[offset + 1u]);
}
`,N=M+`
fn readDesignPosition(row: u32) -> vec2f {
  if (row < CANDIDATE_COUNT) { return readCandidate(row); }
  let offset = targetsOffset + 2u * (row - CANDIDATE_COUNT);
  return vec2f(targets[offset], targets[offset + 1u]);
}
`,P=`
fn hasMeasurementError() -> bool {
  return params[paramsOffset + 2u] == 1.0;
}
fn measurementErrorFraction() -> f32 {
  return params[paramsOffset + 1u];
}
`,F=`
${x(1,1)}
${P}
${D}
const MINIMUM_NORMAL: f32 = ${y(k)};
// At this scaled lag every supported correlation rounds to zero in float32.
const MAXIMUM_SCALED_LAG: f32 = 128.0;
fn validDesignParameters() -> bool {
  let varianceScale = params[paramsOffset];
  let model = covarianceStructures[0u];
  let errorFlag = params[paramsOffset + 2u];
  let errorFraction = measurementErrorFraction();
  if (!((errorFlag == 0.0 && errorFraction == 0.0) ||
        (errorFlag == 1.0 && errorFraction >= MINIMUM_NORMAL))) { return false; }
  // The validated flag is 0 or 1, so its significand field is zero. Preserve
  // the packed float32 sum order even when the compiler reassociates arithmetic.
  let runtimeZero = bitcast<u32>(errorFlag) & 0x007fffffu;
  let latentVariance = getRoundedDifference(model.y, -model.z, runtimeZero);
  let totalWord = bitcast<u32>(latentVariance + errorFraction);
  // These are the first and last float32 values within 4e-7 of one.
  return isFiniteValue(varianceScale) && varianceScale >= MINIMUM_NORMAL &&
    model.x == floor(model.x) && model.x <= 4.0 &&
    isFiniteValue(model.w) && model.w >= MINIMUM_NORMAL && latentVariance > 0.0 &&
    totalWord >= 0x3f7ffffau && totalWord <= 0x3f800003u;
}
fn processCovariance(first: vec2f, second: vec2f) -> f32 {
  let model = covarianceStructures[0u];
  // Scale before squaring to preserve small or large coordinates. When subtraction
  // overflows, the operands have opposite signs and subtracting after scaling is safe.
  let difference = first - second;
  var scaled = difference / model.w;
  if (!isFiniteValue(difference.x)) { scaled.x = first.x / model.w - second.x / model.w; }
  if (!isFiniteValue(difference.y)) { scaled.y = first.y / model.w - second.y / model.w; }
  let separation = min(length(min(abs(scaled), vec2f(MAXIMUM_SCALED_LAG))), MAXIMUM_SCALED_LAG);
  return model.z * covarianceCorrelation(u32(model.x), separation) +
    select(0.0, model.y, all(first == second));
}
`;function te(e){let t=w(e);return{declarations:`${T}
${t}
fn cacheObservationFactor() -> bool {
  if (OBSERVATION_COUNT == 0u) { return true; }
  var matrix: array<f32, ${e**2}>;
  for (var row = 0u; row < OBSERVATION_COUNT; row++) {
    let first = readObservation(row);
    for (var column = 0u; column < OBSERVATION_COUNT; column++) {
      matrix[row * OBSERVATION_STRIDE + column] = processCovariance(first, readObservation(column)) +
        select(0.0, measurementErrorFraction(), row == column);
    }
  }
  var factor = factorDenseLU_${e}(&matrix, OBSERVATION_COUNT, 0u, PIVOT_TOLERANCE, PIVOT_TOLERANCE);
  if (factor.status != DENSE_SOLVE_OK) { return false; }
  for (var row = 0u; row < OBSERVATION_COUNT; row++) {
    observationFactor[observationFactorOffset + OBSERVATION_STRIDE * OBSERVATION_STRIDE + row] =
      f32(factor.pivots[row]);
    for (var column = 0u; column < OBSERVATION_COUNT; column++) {
      let entry = row * OBSERVATION_STRIDE + column;
      observationFactor[observationFactorOffset + entry] = matrix[entry];
    }
  }
  return true;
}
fn isFinitePosition(position: vec2f) -> bool {
  return isFiniteValue(position.x) && isFiniteValue(position.y);
}`,solveDeclarations:`${t}
fn solveCandidateCovariance(vector: ptr<function, array<f32, ${e}>>) -> bool {
  if (OBSERVATION_COUNT == 0u) { return true; }
  var matrix: array<f32, ${e**2}>;
  var factor: DenseLU_${e};
  factor.size = OBSERVATION_COUNT;
  for (var row = 0u; row < OBSERVATION_COUNT; row++) {
    factor.rowScale[row] = 1.0;
    factor.columnScale[row] = 1.0;
    factor.pivots[row] = u32(observationFactor[observationFactorOffset + OBSERVATION_STRIDE * OBSERVATION_STRIDE + row]);
    for (var column = 0u; column < OBSERVATION_COUNT; column++) {
      let entry = row * OBSERVATION_STRIDE + column;
      matrix[entry] = observationFactor[observationFactorOffset + entry];
    }
  }
  return solveDenseLU_${e}(&matrix, &factor, vector);
}`,body:`
for (var row = 0u; row < CANDIDATE_COUNT; row++) {
  state[stateOffset + SELECTED_FLAGS + row] = 0u;
}
if (!loadCovarianceParameters() || !validDesignParameters()) { return; }
for (var row = 0u; row < OBSERVATION_COUNT; row++) {
  if (!isFinitePosition(readObservation(row))) { return; }
}
for (var row = 0u; row < DESIGN_POSITION_COUNT; row++) {
  if (!isFinitePosition(readDesignPosition(row))) { return; }
}
if (!cacheObservationFactor()) { return; }
state[stateOffset + VALIDITY] = 1u;`}}var ne=`
if (!loadCovarianceParameters()) { return; }
let position = readDesignPosition(index);
var crossValues: array<f32, OBSERVATION_STRIDE>;
var known = false;
for (var observation = 0u; observation < OBSERVATION_COUNT; observation++) {
  let observedPosition = readObservation(observation);
  let value = processCovariance(position, observedPosition);
  known = known || (!hasMeasurementError() && all(position == observedPosition));
  crossValues[observation] = value;
  projections[projectionsOffset + index * OBSERVATION_STRIDE + observation] = value;
}
projections[projectionsOffset + KNOWN_POSITIONS + index] = select(0.0, 1.0, known);
if (index >= CANDIDATE_COUNT || known) { return; }
let solved = solveCandidateCovariance(&crossValues);
for (var row = 0u; row < OBSERVATION_COUNT; row++) {
  projections[projectionsOffset + PROJECTED_CANDIDATES + index * OBSERVATION_STRIDE + row] =
    select(getNaN(), crossValues[row], solved);
}
`,I=`
const SCHUR_ROUNDING_ALLOWANCE: f32 = 4.76837158203125e-7;
`,re=`
if (!loadCovarianceParameters()) { return; }
let row = index / CANDIDATE_COUNT;
let column = index % CANDIDATE_COUNT;
if (projections[projectionsOffset + KNOWN_POSITIONS + row] != 0.0 ||
    projections[projectionsOffset + KNOWN_POSITIONS + column] != 0.0) {
  residual[residualOffset + index] = 0.0;
  residual[residualOffset + RESIDUAL_LENGTH + index] = 0.0;
  return;
}
// Calculate candidate-candidate entries in a consistent order on both sides of the diagonal.
let projectedColumn = min(row, column);
let rawRow = max(row, column);
var adjustment = 0.0;
var adjustmentMagnitude = 0.0;
for (var observation = 0u; observation < OBSERVATION_COUNT; observation++) {
  let term = projections[projectionsOffset + rawRow * OBSERVATION_STRIDE + observation] *
    projections[projectionsOffset + PROJECTED_CANDIDATES + projectedColumn * OBSERVATION_STRIDE + observation];
  adjustment += term;
  adjustmentMagnitude += abs(term);
}
let prior = processCovariance(readDesignPosition(rawRow), readCandidate(projectedColumn));
let noise = select(0.0, measurementErrorFraction(), row == column);
let observedPrior = prior + noise;
residual[residualOffset + index] = observedPrior - adjustment;
residual[residualOffset + RESIDUAL_LENGTH + index] = select(
  SCHUR_ROUNDING_ALLOWANCE * (abs(observedPrior) + f32(OBSERVATION_COUNT) * adjustmentMagnitude),
  0.0, adjustmentMagnitude == 0.0
);
`,L=`
${b}
${E}
${M}
${P}
// Components are the reported gain and the lower and upper estimates under cancellation.
fn getGain(candidate: u32) -> vec3f {
  if (state[stateOffset + VALIDITY] == 0u) { return vec3f(getNaN()); }
  if (state[stateOffset + SELECTED_FLAGS + candidate] != 0u ||
      projections[projectionsOffset + KNOWN_POSITIONS + candidate] != 0.0) { return vec3f(0.0); }
  if (!hasMeasurementError()) {
    let position = readCandidate(candidate);
    let iterations = state[stateOffset + ITERATION_COUNT];
    for (var selected = 0u; selected < iterations; selected++) {
      let picked = state[stateOffset + SELECTIONS + selected];
      if (all(position == readCandidate(picked))) { return vec3f(0.0); }
    }
  }
  let diagonal = residualOffset + candidate * CANDIDATE_COUNT + candidate;
  let pivot = residual[diagonal];
  let pivotError = residual[diagonal + RESIDUAL_LENGTH];
  // Exact coordinate duplicates were handled above. An unresolved positive divisor
  // cannot support a gain calculation for any other candidate.
  if (!isFiniteValue(pivot) || !(pivot > PIVOT_TOLERANCE && pivot > pivotError)) {
    return vec3f(getNaN());
  }
  let deviation = sqrt(pivot);
  let lowerDeviation = sqrt(pivot - pivotError);
  let upperDeviation = sqrt(pivot + pivotError);
  let rootScale = sqrt(params[paramsOffset]);
  var sum = vec2f(0.0);
  var lowerSum = vec2f(0.0);
  var upperSum = vec2f(0.0);
  // Restore units before squaring so a tiny normalized covariance can still produce a
  // representable gain. Retain contributions smaller than the running sum's spacing.
  for (var targetRow = CANDIDATE_COUNT; targetRow < DESIGN_POSITION_COUNT; targetRow++) {
    let entry = residualOffset + targetRow * CANDIDATE_COUNT + candidate;
    let conditionalCross = residual[entry];
    let crossError = residual[entry + RESIDUAL_LENGTH];
    let scaledCross = (conditionalCross / deviation) * rootScale;
    let lowerCross = (max(0.0, abs(conditionalCross) - crossError) / upperDeviation) * rootScale;
    let upperCross = ((abs(conditionalCross) + crossError) / lowerDeviation) * rootScale;
    sum = addCompensatedValue(sum, scaledCross * scaledCross);
    lowerSum = addCompensatedValue(lowerSum, lowerCross * lowerCross);
    upperSum = addCompensatedValue(upperSum, upperCross * upperCross);
  }
  let total = getCompensated(sum);
  if (!isFiniteValue(total)) { return vec3f(getNaN()); }
  return vec3f(total, getCompensated(lowerSum), getCompensated(upperSum));
}
`,R=`
${b}
struct Choice {
  row: u32,
  gain: f32,
  valid: bool
}
fn findChoice(checkRanking: bool) -> Choice {
  var result = Choice(MISSING_ROW, 0.0, true);
  for (var candidate = 0u; candidate < CANDIDATE_COUNT; candidate++) {
    let gain = scores[scoresOffset + candidate];
    if (!isFiniteValue(gain)) { return Choice(MISSING_ROW, 0.0, false); }
    if (gain > result.gain) { result = Choice(candidate, gain, true); }
  }
  // Only an actual pick needs a certified ranking. Reporting budget exhaustion just
  // needs to establish whether a computed gain remains.
  if (checkRanking && result.row != MISSING_ROW) {
    let winner = scoresOffset + result.row;
    let lowerGain = scores[winner + CANDIDATE_COUNT];
    let upperGain = scores[winner + 2u * CANDIDATE_COUNT];
    if (!(lowerGain > 0.0)) { return Choice(MISSING_ROW, 0.0, false); }
    for (var candidate = 0u; candidate < CANDIDATE_COUNT; candidate++) {
      let competitor = scoresOffset + candidate;
      let upper = scores[competitor + 2u * CANDIDATE_COUNT];
      let tied = scores[competitor] == result.gain &&
        scores[competitor + CANDIDATE_COUNT] == lowerGain && upper == upperGain;
      if (!tied && !(lowerGain > upper)) { return Choice(MISSING_ROW, 0.0, false); }
    }
  }
  return result;
}
`,ie=`
let picked = state[stateOffset + PICKED_ROW];
let row = index / CANDIDATE_COUNT;
let column = index % CANDIDATE_COUNT;
if (row == picked || column == picked) { return; }
if (!hasMeasurementError() && row >= CANDIDATE_COUNT &&
    all(readDesignPosition(row) == readCandidate(picked))) {
  // A newly measured latent target is now known exactly.
  residual[residualOffset + index] = 0.0;
  residual[residualOffset + RESIDUAL_LENGTH + index] = 0.0;
  return;
}
// The picked row and column are read-only throughout this dispatch. Every other address is
// read and then written by exactly one invocation. Order candidate-candidate entries alike.
let first = min(row, column);
let second = max(row, column);
let leftEntry = residualOffset + second * CANDIDATE_COUNT + picked;
let rightEntry = residualOffset + picked * CANDIDATE_COUNT + first;
let errorEntry = residualOffset + RESIDUAL_LENGTH + index;
let left = residual[leftEntry];
let right = residual[rightEntry];
let pivot = bitcast<f32>(state[stateOffset + PICKED_PIVOT]);
let prior = residual[residualOffset + index];
let adjustment = left * (right / pivot);
residual[residualOffset + index] = prior - adjustment;

// Propagate the absolute errors through left * right / pivot. In particular,
// divide by the lower pivot bound so a small Schur denominator magnifies uncertainty.
let leftError = residual[leftEntry + RESIDUAL_LENGTH];
let rightError = residual[rightEntry + RESIDUAL_LENGTH];
let pivotError = residual[residualOffset + RESIDUAL_LENGTH + picked * CANDIDATE_COUNT + picked];
let ratioMagnitude = abs(right / pivot);
let ratioError = (rightError + ratioMagnitude * pivotError) / (pivot - pivotError);
let productError = (abs(left) + leftError) * ratioError + ratioMagnitude * leftError;
let roundingError = SCHUR_ROUNDING_ALLOWANCE * (abs(prior) + abs(adjustment));
residual[errorEntry] += productError + roundingError;
`,ae=`GPUKrigingVarianceReduction`,z=64;function B(e,t){let{id:n,props:i}=t,{output:a,maximumIterations:o}=i,s=i.observationPositions.length,c=i.candidatePositions.length,l=c+i.targetPositions.length,u=Math.max(1,s),d=l*u,p=d+c*u,m=p+l,g=u**2+u,x=l*c,S=4+c,C=S+o,w=C+o;for(let[t,i]of[[`observation factor`,g],[`observation projections`,m],[`conditional covariance and error bounds`,2*x],[`candidate scores and bounds`,3*c],[`selection state`,w],[`indirect dispatch`,9]])r(e.device,n,t,i*4,`Reduce the input row counts`);let T=V(e,a.varianceReduction,c),E=o?V(e,a.selectedCandidateRows,o):void 0,D=o?V(e,a.selectedVarianceReduction,o):void 0;h(e,n,{observationPositions:s?i.observationPositions:void 0,candidatePositions:i.candidatePositions,targetPositions:i.targetPositions,parameters:i.parameters,"output.varianceReduction":T,"output.selectedCandidateRows":E,"output.selectedVarianceReduction":D,"output.validity":a.validity,"output.status.iterationCount":a.status.iterationCount,"output.status.converged":a.status.converged,"output.status.iterationLimitReached":a.status.iterationLimitReached});let k=f(e,`${n}-state`,`uint32`,w),A=f(e,`${n}-factor`,`float32`,g),M=f(e,`${n}-projections`,`float32`,m),B=f(e,`${n}-residual`,`float32`,2*x),U=f(e,`${n}-scores`,`float32`,3*c),W=s?i.observationPositions:f(e,`${n}-empty-observations`,`float32x2`,1),G=_(e,{id:`${n}-dispatch`,operation:ae,shapes:[[l,z],[x,z],[c,z]]}),oe=`
const OBSERVATION_COUNT: u32 = ${s}u;
const OBSERVATION_STRIDE: u32 = ${u}u;
const CANDIDATE_COUNT: u32 = ${c}u;
const DESIGN_POSITION_COUNT: u32 = ${l}u;
const RESIDUAL_LENGTH: u32 = ${x}u;
const PROJECTED_CANDIDATES: u32 = ${d}u;
const KNOWN_POSITIONS: u32 = ${p}u;
const VALIDITY: u32 = 0u;
const ITERATION_COUNT: u32 = 1u;
const PICKED_ROW: u32 = 2u;
const PICKED_PIVOT: u32 = 3u;
const SELECTED_FLAGS: u32 = 4u;
const SELECTIONS: u32 = ${S}u;
const SELECTION_GAINS: u32 = ${C}u;
const MISSING_ROW: u32 = 0xffffffffu;
const PIVOT_TOLERANCE: f32 = ${y(O)};
${ee}
`,K={observation:H(`observations`,W,`f32`),candidate:H(`candidates`,i.candidatePositions,`f32`),targets:H(`targets`,i.targetPositions,`f32`),parameters:H(`params`,i.parameters,`f32`),state:H(`state`,k,`u32`),updateState:H(`state`,k,`u32`,`read_write`),factor:H(`observationFactor`,A,`f32`),writeFactor:H(`observationFactor`,A,`f32`,`read_write`),projections:H(`projections`,M,`f32`),writeProjections:H(`projections`,M,`f32`,`read_write`),residual:H(`residual`,B,`f32`),writeResidual:H(`residual`,B,`f32`,`read_write`),scores:H(`scores`,U,`f32`),writeScores:H(`scores`,U,`f32`,`read_write`),initialScores:H(`initialScores`,T,`f32`,`read_write`)},q=(t,r,i,a,o=1,s=2,c)=>v(e,{id:`${n}-${t}`,operation:ae,invocationCount:o,workgroupSize:s,bindings:r,declarations:oe+i,body:a,...c===void 0?{}:G.getGate(c)}),J=[K.observation,K.candidate,K.targets],Y=b+N+F,X=Y+j,Z=te(u),Q=[K.parameters,K.candidate,K.projections,K.residual,K.state,K.writeScores],se=`
let gain = getGain(index);
scores[scoresOffset + index] = gain.x;
scores[scoresOffset + CANDIDATE_COUNT + index] = gain.y;
scores[scoresOffset + 2u * CANDIDATE_COUNT + index] = gain.z;`,$=[q(`initialize`,[...J,K.parameters,K.updateState,K.writeFactor,G.binding],X+Z.declarations,`
state[stateOffset + VALIDITY] = 0u;
state[stateOffset + ITERATION_COUNT] = 0u;
state[stateOffset + PICKED_ROW] = CANDIDATE_COUNT;
${G.disarmWGSL}
${Z.body}
${G.armWGSL}`),q(`project-observations`,[...J,K.parameters,K.factor,K.writeProjections],X+Z.solveDeclarations,ne,l,z,0),q(`condition-design`,[K.candidate,K.targets,K.parameters,K.projections,K.writeResidual],Y+I,re,x,z,1),q(`initial-scores`,[...Q,K.initialScores],L,`${se} initialScores[initialScoresOffset + index] = gain.x;`,c,z)];for(let e=0;e<o;e++)$.push(q(`choose-${e}`,[K.updateState,K.scores,K.residual,G.binding],R,`
if (state[stateOffset + VALIDITY] == 0u || state[stateOffset + PICKED_ROW] == MISSING_ROW) { return; }
let choice = findChoice(true);
state[stateOffset + PICKED_ROW] = choice.row;
if (choice.row == MISSING_ROW) {
  state[stateOffset + VALIDITY] = u32(choice.valid);
  ${G.disarmWGSL}
  return;
}
let iteration = state[stateOffset + ITERATION_COUNT];
state[stateOffset + SELECTIONS + iteration] = choice.row;
state[stateOffset + SELECTION_GAINS + iteration] = bitcast<u32>(choice.gain);
state[stateOffset + SELECTED_FLAGS + choice.row] = 1u;
state[stateOffset + PICKED_PIVOT] = bitcast<u32>(residual[residualOffset + choice.row * CANDIDATE_COUNT + choice.row]);
state[stateOffset + ITERATION_COUNT] = iteration + 1u;`),q(`update-${e}`,[K.state,K.candidate,K.targets,K.parameters,K.writeResidual],N+P+I,ie,x,z,1),q(`score-${e}`,Q,L,se,c,z,2));let ce=E&&D?[H(`pickedRows`,E,`u32`,`read_write`),H(`pickedGains`,D,`f32`,`read_write`)]:[];return $.push(q(`publish`,[K.state,K.scores,...ce,H(`validity`,a.validity,`u32`,`read_write`),H(`iterationCount`,a.status.iterationCount,`u32`,`read_write`),H(`converged`,a.status.converged,`u32`,`read_write`),H(`iterationLimitReached`,a.status.iterationLimitReached,`u32`,`read_write`)],R,`
let iterations = state[stateOffset + ITERATION_COUNT];
${o>0?`var pickedRow = MISSING_ROW;
var pickedGain = getNaN();
if (index < iterations) {
  pickedRow = state[stateOffset + SELECTIONS + index];
  pickedGain = bitcast<f32>(state[stateOffset + SELECTION_GAINS + index]);
}
pickedRows[pickedRowsOffset + index] = pickedRow;
pickedGains[pickedGainsOffset + index] = pickedGain;`:``}
if (index == 0u) {
  let remaining = findChoice(false);
  let valid = state[stateOffset + VALIDITY] != 0u && remaining.valid;
  validity[validityOffset] = u32(valid);
  iterationCount[iterationCountOffset] = iterations;
  converged[convergedOffset] = u32(valid && remaining.row == MISSING_ROW);
  iterationLimitReached[iterationLimitReachedOffset] = u32(valid && remaining.row != MISSING_ROW);
}`,Math.max(1,o),z)),$}function V(e,t,n){return t.length===n?t:e.createDataView(t.buffer,{format:t.format,byteOffset:t.byteOffset,length:n})}function H(e,t,n,r=`read`){return{name:e,view:t,type:n,access:r}}var U=[`iterationCount`,`converged`,`iterationLimitReached`];function W(r,i){let a=i&&d(i);return e(r,!a||a.coordinateSpace===`planar`,`spatialContext.coordinateSpace must be planar`),t(r,a,{...n,measure:`distance`})}var G=class{id;props;spatialContext;estimatedCommandNodeCount;constructor(t){let n=p(t,[`id`,`observationPositions`,`candidatePositions`,`targetPositions`,`parameters`,`maximumIterations`,`spatialContext`,`output`]);this.id=n.id??`kriging-variance-reduction`;let{id:r}=this;e(r,!!n.output,`output must supply the caller-owned views`);let i=p(n.output,[`varianceReduction`,`selectedCandidateRows`,`selectedVarianceReduction`,`validity`,`status`]);e(r,!!i.status,`output.status must supply the three iteration scalars`),this.spatialContext=W(r,n.spatialContext),this.props=Object.freeze({...n,spatialContext:this.spatialContext,output:Object.freeze({...i,status:m(r,i.status,U)})});let u={observationPositions:n.observationPositions,candidatePositions:n.candidatePositions,targetPositions:n.targetPositions},d={"output.varianceReduction":i.varianceReduction,"output.selectedVarianceReduction":i.selectedVarianceReduction},f={id:r,contributor:`GPUKrigingVarianceReduction`};for(let[e,t]of Object.entries(u))s(t,[`float32x2`],f,e);for(let[e,t]of Object.entries({...d,parameters:n.parameters}))s(t,[`float32`],f,e);let h={"output.selectedCandidateRows":i.selectedCandidateRows,"output.validity":i.validity,...Object.fromEntries(U.map(e=>[`output.status.${e}`,this.props.output.status[e]]))};for(let[e,t]of Object.entries(h))s(t,[`uint32`],f,e),e!==`output.selectedCandidateRows`&&a(r,e,t,1);a(r,`parameters`,n.parameters,8),o(r,`observationPositions.length`,u.observationPositions.length,0,32),o(r,`candidatePositions.length`,u.candidatePositions.length,1,128),o(r,`targetPositions.length`,u.targetPositions.length,1,256);let _=u.candidatePositions.length,{maximumIterations:v}=n;o(r,`maximumIterations`,v,0,Math.min(_,32));for(let[t,n,a]of[[`output.varianceReduction`,i.varianceReduction,_],[`output.selectedCandidateRows`,i.selectedCandidateRows,v],[`output.selectedVarianceReduction`,i.selectedVarianceReduction,v]])e(r,n.length>=a,`${t}.length must be at least ${a}`);let y={...d,...h,"output.selectedCandidateRows":v?i.selectedCandidateRows:void 0,"output.selectedVarianceReduction":v?i.selectedVarianceReduction:void 0};g(r,y,{strictAlignedBindings:!0}),l(r,y,{...u,parameters:n.parameters}),this.estimatedCommandNodeCount=5+3*v,c(r,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:n}=this,{output:r}=n;return i(t,e,[n.observationPositions,n.candidatePositions,n.targetPositions,n.parameters,r.varianceReduction,r.selectedCandidateRows,r.selectedVarianceReduction,r.validity,...Object.values(r.status)]),B(e,this)}};export{j as a,A as c,F as i,W as n,k as o,M as r,O as s,G as t};