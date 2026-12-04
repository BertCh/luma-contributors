import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,r as n}from"./construction-snapshot-DoJVhTks.js";import{C as r,D as i,N as a,_ as o,j as s,v as c,w as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as d}from"./graph-chunk-dispatch-DLy3DHz3.js";import{c as f}from"./spatial-weights-PUAK1p6Y.js";import{d as p,l as m,o as h,u as g}from"./spatial-weights-loss-CW3ZOBX8.js";import{i as _}from"./weights-construction-snapshot-BSTQgOz3.js";import{b as v,o as y,s as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as x}from"./dense-solve-wgsl-TACaV1qx.js";import{p as S,r as C}from"./wgsl-common-BKrfDSni.js";import{n as w}from"./define-run-CmSjKmXo.js";import{a as T}from"./pointer-overlay-BrluZLp7.js";import{qr as E}from"./entry-preview-BpX85BBF.js";var D=16777216,O=2**-96,k=Math.fround(1e-6),A=Math.fround(.01),j=2e-6;function M(e,t=`bym2-conditional-mode`){let{mixing:n,precision:r,tolerance:i=j}=e;return u(t,`parameters.mixing`,n,0,1),u(t,`parameters.precision`,r,O),u(t,`parameters.tolerance`,i,k,A),Float32Array.of(n,r,i)}var N=20,P=1e-7;function F(e,t){let n=2*e-1,r={ADJACENCY:e**2,DEGREES:e,OBSERVED:e,EXPOSURE:e,COORDINATES:n,DIRECTION:n,STRUCTURED:e,UNSTRUCTURED:e,MEANS:e,STRUCTURED_SCALE:1,UNSTRUCTURED_SCALE:1,TOLERANCE:1,DIRECTIONAL_DERIVATIVE:1,VALIDITY:1,ITERATION_COUNT:1,CONVERGED:1,INPUT_INCOMPLETE:1},i=0,a=`
const ROWS: u32 = ${e}u;
const GROUNDED_ROWS: u32 = ${e-1}u;
const COORDINATE_COUNT: u32 = ${n}u;
const MAXIMUM_ITERATIONS: u32 = ${t}u;
`;for(let[e,t]of Object.entries(r))a+=`const ${e}: u32 = ${i}u;\n`,i+=t;return{stateLength:i,declarations:`${a}
${S}
${C}
fn getFitValue(index: u32) -> f32 {
  return fitState[fitStateOffset + index];
}
fn getConductance(row: u32, column: u32) -> f32 {
  return getFitValue(ADJACENCY + row * ROWS + column);
}
`}}function I(){return`
fn setFitValue(index: u32, value: f32) {
  fitState[fitStateOffset + index] = value;
}
fn getCenteredCoefficient(row: u32, component: u32) -> f32 {
  return select(0.0, 1.0, row == component) - 1.0 / f32(ROWS);
}
fn getDesignEntry(row: u32, component: u32) -> f32 {
  if (component < GROUNDED_ROWS) {
    return getFitValue(STRUCTURED_SCALE) * getCenteredCoefficient(row, component);
  }
  return select(0.0, getFitValue(UNSTRUCTURED_SCALE), row == component - GROUNDED_ROWS);
}
fn getSpatialCoordinate(row: u32) -> f32 {
  if (row == GROUNDED_ROWS) { return 0.0; }
  return getFitValue(COORDINATES + row);
}
fn getMean(row: u32, logRisk: f32) -> f32 {
  let expected = getFitValue(EXPOSURE + row);
  if (expected == 0.0 || logRisk == 0.0) { return expected; }
  if (abs(logRisk) <= 80.0) { return expected * exp(logRisk); }
  return exp(log(expected) + logRisk);
}
fn getExponentialRemainder(change: f32) -> f32 {
  // Taylor form of exp(change) - 1 - change for abs(change) <= 0.125.
  return change * change * (0.5 + change * (1.0 / 6.0 + change *
    (1.0 / 24.0 + change * (1.0 / 120.0 + change * (1.0 / 720.0 + change / 5040.0)))));
}
fn getLikelihoodResidual(row: u32) -> f32 {
  let observed = getFitValue(OBSERVED + row);
  let logRisk = getFitValue(STRUCTURED + row) + getFitValue(UNSTRUCTURED + row);
  if (abs(logRisk) <= 0.125) {
    // The fitted mean rounds to the offset for tiny risks on the largest-count areas.
    // Evaluate the displacement before adding it to the baseline residual.
    let expected = getFitValue(EXPOSURE + row);
    return (expected - observed) + expected * (logRisk + getExponentialRemainder(logRisk));
  }
  return getFitValue(MEANS + row) - observed;
}
fn updateMoments() -> bool {
  var spatialMean = 0.0;
  for (var row = 0u; row < GROUNDED_ROWS; row++) {
    spatialMean += getSpatialCoordinate(row) / f32(ROWS);
  }
  for (var row = 0u; row < ROWS; row++) {
    let structured = getFitValue(STRUCTURED_SCALE) * (getSpatialCoordinate(row) - spatialMean);
    let unstructured = getFitValue(UNSTRUCTURED_SCALE) *
      getFitValue(COORDINATES + GROUNDED_ROWS + row);
    let logRisk = structured + unstructured;
    let mean = getMean(row, logRisk);
    if (!isFiniteValue(logRisk) || !isFiniteValue(mean)) { return false; }
    setFitValue(STRUCTURED + row, structured);
    setFitValue(UNSTRUCTURED + row, unstructured);
    setFitValue(MEANS + row, mean);
  }
  return true;
}
`}function L(e,t){return`
${x(e)}
fn getPriorEntry(row: u32, column: u32) -> f32 {
  if (row >= GROUNDED_ROWS || getFitValue(STRUCTURED_SCALE) == 0.0) {
    return select(0.0, 1.0, row == column);
  }
  return select(-getConductance(row, column), getFitValue(DEGREES + row), row == column);
}
fn getSpatialDirection(
  direction: ptr<function, array<f32, ${e}>>, row: u32
) -> f32 {
  if (row == GROUNDED_ROWS) { return 0.0; }
  return (*direction)[row];
}
fn getSpatialDirectionMean(direction: ptr<function, array<f32, ${e}>>) -> f32 {
  var spatialMean = 0.0;
  for (var row = 0u; row < GROUNDED_ROWS; row++) {
    spatialMean += (*direction)[row] / f32(ROWS);
  }
  return spatialMean;
}
fn getEffectDirection(
  direction: ptr<function, array<f32, ${e}>>, row: u32, spatialMean: f32
) -> vec2<f32> {
  return vec2<f32>(
    getFitValue(STRUCTURED_SCALE) * (getSpatialDirection(direction, row) - spatialMean),
    getFitValue(UNSTRUCTURED_SCALE) * (*direction)[GROUNDED_ROWS + row]
  );
}
fn prepareNewtonStep() {
  var likelihoodResiduals: array<f32, ${t}>;
  for (var row = 0u; row < ROWS; row++) {
    likelihoodResiduals[row] = getLikelihoodResidual(row);
  }
  var gradient: array<f32, ${e}>;
  var direction: array<f32, ${e}>;
  var stationary = true;
  for (var component = 0u; component < COORDINATE_COUNT; component++) {
    var gradientValue = getFitValue(COORDINATES + component);
    if (component < GROUNDED_ROWS && getFitValue(STRUCTURED_SCALE) != 0.0) {
      gradientValue = 0.0;
      let coordinate = getSpatialCoordinate(component);
      for (var neighbor = 0u; neighbor < ROWS; neighbor++) {
        gradientValue += getConductance(component, neighbor) *
          (coordinate - getSpatialCoordinate(neighbor));
      }
    }
    for (var row = 0u; row < ROWS; row++) {
      gradientValue += getDesignEntry(row, component) * likelihoodResiduals[row];
    }
    if (!isFiniteValue(gradientValue)) { setFitValue(VALIDITY, 0.0); return; }
    stationary = stationary && gradientValue == 0.0;
    gradient[component] = gradientValue;
    direction[component] = -gradientValue;
  }
  if (stationary) { setFitValue(CONVERGED, 1.0); return; }
  if (MAXIMUM_ITERATIONS == 0u) { return; }

  var hessian: array<f32, ${e**2}>;
  for (var row = 0u; row < COORDINATE_COUNT; row++) {
    for (var column = 0u; column <= row; column++) {
      var entry = getPriorEntry(row, column);
      for (var area = 0u; area < ROWS; area++) {
        entry += getFitValue(MEANS + area) * getDesignEntry(area, row) * getDesignEntry(area, column);
      }
      hessian[row * COORDINATE_COUNT + column] = entry;
    }
  }
  var factor = factorDenseCholesky_${e}(
    &hessian, COORDINATE_COUNT, true, ${P});
  if (factor.status != 0u || !solveDenseCholesky_${e}(&hessian, &factor, &direction)) {
    setFitValue(VALIDITY, 0.0);
    return;
  }
  // Check the full, undamped Newton displacement in each additive effect. A large mean in
  // one area cannot lower the threshold for a contrast in the other areas.
  let spatialMean = getSpatialDirectionMean(&direction);
  let tolerance = getFitValue(TOLERANCE);
  var converged = true;
  for (var row = 0u; row < ROWS; row++) {
    let change = getEffectDirection(&direction, row, spatialMean);
    if (!isFiniteValue(change.x) || !isFiniteValue(change.y)) {
      setFitValue(VALIDITY, 0.0);
      return;
    }
    let structuredLimit = tolerance * max(1.0, abs(getFitValue(STRUCTURED + row)));
    let independentLimit = tolerance * max(1.0, abs(getFitValue(UNSTRUCTURED + row)));
    converged = converged && abs(change.x) <= structuredLimit && abs(change.y) <= independentLimit;
  }
  if (converged) { setFitValue(CONVERGED, 1.0); return; }

  var derivative = 0.0;
  for (var component = 0u; component < COORDINATE_COUNT; component++) {
    derivative += gradient[component] * direction[component];
    setFitValue(DIRECTION + component, direction[component]);
  }
  if (!isFiniteValue(derivative) || derivative >= 0.0) {
    setFitValue(VALIDITY, 0.0);
    return;
  }
  setFitValue(DIRECTIONAL_DERIVATIVE, derivative);
}
`}function R(e,t,n){let r=e-1,i=2*e-1;return{declarations:`
${I()}
${x(r)}
${L(i,e)}
`,body:`
for (var entry = 0u; entry < ${n}u; entry++) { setFitValue(entry, 0.0); }
let incomplete = weightsLoss[weightsLossOffset];
setFitValue(INPUT_INCOMPLETE, select(0.0, 1.0, incomplete != 0u));
if (incomplete != 0u) { return; }

let mixing = parameters[parametersOffset];
let priorPrecision = parameters[parametersOffset + 1u];
let tolerance = parameters[parametersOffset + 2u];
if (!isFiniteValue(mixing) || mixing < 0.0 || mixing > 1.0 ||
    !isFiniteValue(priorPrecision) || priorPrecision < ${O} ||
    !isFiniteValue(tolerance) ||
    tolerance < ${k} || tolerance > ${A}) {
  return;
}
setFitValue(TOLERANCE, tolerance);
if (rowOffsets[rowOffsetsOffset] != 0u) { return; }
var maximumWeight = 0.0;
for (var row = 0u; row < ROWS; row++) {
  let observed = counts[countsOffset + row];
  let expected = expectedCounts[expectedCountsOffset + row];
  if (observed > ${D}u || !isFiniteValue(expected) || expected < 0.0 ||
      (expected == 0.0 && observed != 0u)) { return; }
  setFitValue(OBSERVED + row, f32(observed));
  setFitValue(EXPOSURE + row, expected);

  let first = rowOffsets[rowOffsetsOffset + row];
  let end = rowOffsets[rowOffsetsOffset + row + 1u];
  if (first > end || end > ${t}u || end - first >= ROWS) { return; }
  var previous = 0u;
  for (var slot = first; slot < end; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    let weight = weights[weightsOffset + slot];
    if (neighbor >= ROWS || neighbor == row || (slot != first && neighbor <= previous) ||
        !isFiniteValue(weight) || weight < 0.0) { return; }
    previous = neighbor;
    maximumWeight = max(maximumWeight, weight);
    setFitValue(ADJACENCY + row * ROWS + neighbor, weight);
  }
}
if (maximumWeight <= 0.0) { return; }
for (var row = 0u; row < ROWS; row++) {
  for (var column = 0u; column < row; column++) {
    if (getConductance(row, column) != getConductance(column, row)) { return; }
  }
}
var reached = 1u;
for (var sweep = 0u; sweep < ROWS; sweep++) {
  let before = reached;
  for (var row = 0u; row < ROWS; row++) {
    if ((reached & (1u << row)) == 0u) { continue; }
    for (var column = 0u; column < ROWS; column++) {
      if (getConductance(row, column) > 0.0) { reached |= 1u << column; }
    }
  }
  if (before == reached) { break; }
}
if (reached != (1u << ROWS) - 1u) { return; }

let precisionRoot = sqrt(priorPrecision);
let independentScale = sqrt(1.0 - mixing) / precisionRoot;
if (!isFiniteValue(independentScale)) { return; }
setFitValue(UNSTRUCTURED_SCALE, independentScale);

// At the independent endpoint the intact graph still needs validation, but the fit has
// no ICAR component. Leaving its scale zero also gives its unused coordinates identity precision.
if (mixing > 0.0) {
  // A common rescaling of all conductances cancels against the ICAR variance normalization.
  for (var row = 0u; row < ROWS; row++) {
    var degree = 0.0;
    for (var column = 0u; column < ROWS; column++) {
      let original = getConductance(row, column);
      let weight = original / maximumWeight;
      if (original > 0.0 && weight == 0.0) { return; }
      setFitValue(ADJACENCY + row * ROWS + column, weight);
      degree += weight;
    }
    setFitValue(DEGREES + row, degree);
  }

  var groundedPrecision: array<f32, ${r**2}>;
  for (var row = 0u; row < GROUNDED_ROWS; row++) {
    for (var column = 0u; column <= row; column++) {
      groundedPrecision[row * GROUNDED_ROWS + column] =
        select(-getConductance(row, column), getFitValue(DEGREES + row), row == column);
    }
  }
  var factor = factorDenseCholesky_${r}(
    &groundedPrecision, GROUNDED_ROWS, true, ${P});
  if (factor.status != 0u) { return; }
  var logVarianceMean = 0.0;
  for (var row = 0u; row < ROWS; row++) {
    // For c = row of the centering map P, Var((P z)[row]) = c Q_ground^-1 c'.
    var solved: array<f32, ${r}>;
    for (var column = 0u; column < GROUNDED_ROWS; column++) {
      solved[column] = getCenteredCoefficient(row, column);
    }
    if (!solveDenseCholesky_${r}(&groundedPrecision, &factor, &solved)) { return; }
    var variance = 0.0;
    for (var column = 0u; column < GROUNDED_ROWS; column++) {
      variance += getCenteredCoefficient(row, column) * solved[column];
    }
    if (!isFiniteValue(variance) || variance <= 0.0) { return; }
    logVarianceMean += log(variance) / f32(ROWS);
  }
  let spatialScale = sqrt(mixing) / precisionRoot * exp(-0.5 * logVarianceMean);
  if (!isFiniteValue(spatialScale) || spatialScale <= 0.0) { return; }
  setFitValue(STRUCTURED_SCALE, spatialScale);
}
if (!updateMoments()) { return; }
setFitValue(VALIDITY, 1.0);
prepareNewtonStep();
`}}function z(e){let t=2*e-1;return{declarations:`
${I()}
${L(t,e)}
fn getPriorCurvature(direction: ptr<function, array<f32, ${t}>>) -> f32 {
  var curvature = 0.0;
  let isSpatial = getFitValue(STRUCTURED_SCALE) != 0.0;
  for (var row = 0u; row < ROWS; row++) {
    let independent = (*direction)[GROUNDED_ROWS + row];
    curvature += independent * independent;
    if (!isSpatial) {
      let unusedDirection = getSpatialDirection(direction, row);
      curvature += unusedDirection * unusedDirection;
      continue;
    }
    for (var column = 0u; column < row; column++) {
      let difference = getSpatialDirection(direction, row) - getSpatialDirection(direction, column);
      let weightedDifference = sqrt(getConductance(row, column)) * difference;
      curvature += weightedDifference * weightedDifference;
    }
  }
  return curvature;
}
fn getPoissonCurvature(mean: f32, trialMean: f32, change: f32) -> f32 {
  if (abs(change) <= 0.125) {
    return mean * getExponentialRemainder(change);
  }
  return (trialMean - mean) - mean * change;
}
`,body:`
setFitValue(ITERATION_COUNT, getFitValue(ITERATION_COUNT) + 1.0);
var direction: array<f32, ${t}>;
for (var component = 0u; component < COORDINATE_COUNT; component++) {
  direction[component] = getFitValue(DIRECTION + component);
}
let derivative = getFitValue(DIRECTIONAL_DERIVATIVE);
let spatialMean = getSpatialDirectionMean(&direction);
var logRiskDirection: array<f32, ${e}>;
var largestChange = 0.0;
for (var row = 0u; row < ROWS; row++) {
  let effectDirection = getEffectDirection(&direction, row, spatialMean);
  let change = effectDirection.x + effectDirection.y;
  if (!isFiniteValue(change)) { setFitValue(VALIDITY, 0.0); return; }
  logRiskDirection[row] = change;
  largestChange = max(largestChange, abs(change));
}
// Start with at most four log-risk units per area, then use bounded Armijo backtracking.
// Compute the objective change as its linear term plus prior and Poisson curvature.
var step = 4.0 / max(4.0, largestChange);
let priorCurvature = getPriorCurvature(&direction);
var accepted = false;
for (var retry = 0u; retry < ${N}u; retry++) {
  let linearChange = step * derivative;
  var objectiveChange = linearChange + 0.5 * step * step * priorCurvature;
  var finite = true;
  for (var row = 0u; row < ROWS; row++) {
    let change = step * logRiskDirection[row];
    let logRisk = getFitValue(STRUCTURED + row) + getFitValue(UNSTRUCTURED + row) + change;
    let trialMean = getMean(row, logRisk);
    finite = finite && isFiniteValue(logRisk) && isFiniteValue(trialMean);
    objectiveChange += getPoissonCurvature(getFitValue(MEANS + row), trialMean, change);
  }
  if (finite && isFiniteValue(objectiveChange) && objectiveChange <= 1e-4 * linearChange) {
    accepted = true;
    break;
  }
  step *= 0.5;
}
if (!accepted) { setFitValue(VALIDITY, 0.0); return; }
for (var component = 0u; component < COORDINATE_COUNT; component++) {
  setFitValue(COORDINATES + component, getFitValue(COORDINATES + component) + step * direction[component]);
}
if (!updateMoments()) { setFitValue(VALIDITY, 0.0); return; }
prepareNewtonStep();
`}}var B=`GPUBYM2ConditionalMode`,V=32;function H(e,t){let{id:n,props:i,maximumIterations:a}=t,o=i.counts.length,{stateLength:s,declarations:c}=F(o,a);r(e.device,n,`fit state`,s*Float32Array.BYTES_PER_ELEMENT,`use fewer input areas`);let l=v(e,`${n}-internal-fit-state`,`float32`,s),u=v(e,`${n}-internal-weights-loss`,`uint32`,1),d={name:`fitState`,view:l,type:`f32`,access:`read`},f={...d,access:`read_write`},p=m([i.weights],n,!0),g=i.weights.status?.inputIncomplete,_=[...p.overflow,...p.candidateOverflow];g&&_.push(g);let x=h(e,`${n}-weights-loss`,[...new Set(_)],u,!1,p.complete),S=R(o,i.weights.neighbors.length,s);if(x.push(b(e,{id:`${n}-initialize`,operation:B,invocationCount:1,workgroupSize:V,bindings:[f,{name:`weightsLoss`,view:u,type:`u32`,access:`read`},{name:`counts`,view:i.counts,type:`u32`,access:`read`},{name:`expectedCounts`,view:i.expectedCounts,type:`f32`,access:`read`},{name:`parameters`,view:i.parameters,type:`f32`,access:`read`},{name:`rowOffsets`,view:i.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:i.weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:i.weights.weights,type:`f32`,access:`read`}],declarations:c+S.declarations,body:S.body})),a>0){let t=y(e,{id:`${n}-internal-dispatch`,operation:B,shapes:[[1,V]]}),r=z(o);for(let i=0;i<a;i++)x.push(b(e,{id:`${n}-gate-${i}`,operation:B,invocationCount:1,bindings:[d,t.binding],declarations:c,body:`
if (getFitValue(VALIDITY) == 1.0 && getFitValue(CONVERGED) == 0.0) {
  ${t.armWGSL}
} else {
  ${t.disarmWGSL}
}`}),b(e,{id:`${n}-newton-${i}`,operation:B,invocationCount:1,workgroupSize:V,...t.getGate(0),bindings:[f],declarations:c+r.declarations,body:r.body}))}let{output:C}=i,{status:w}=C;return x.push(b(e,{id:`${n}-publish-effects`,operation:B,invocationCount:o,bindings:[d,{name:`structuredOutput`,view:C.structuredEffects,type:`f32`,access:`read_write`},{name:`unstructuredOutput`,view:C.unstructuredEffects,type:`f32`,access:`read_write`},{name:`logRiskOutput`,view:C.logRelativeRisks,type:`f32`,access:`read_write`},{name:`fittedOutput`,view:C.fittedCounts,type:`f32`,access:`read_write`}],declarations:c,body:`
let valid = getFitValue(VALIDITY) == 1.0;
let structured = getFitValue(STRUCTURED + index);
let unstructured = getFitValue(UNSTRUCTURED + index);
structuredOutput[structuredOutputOffset + index] = select(getNaN(), structured, valid);
unstructuredOutput[unstructuredOutputOffset + index] = select(getNaN(), unstructured, valid);
logRiskOutput[logRiskOutputOffset + index] = select(getNaN(), structured + unstructured, valid);
fittedOutput[fittedOutputOffset + index] = select(getNaN(), getFitValue(MEANS + index), valid);
`}),b(e,{id:`${n}-publish-status`,operation:B,invocationCount:1,bindings:[d,{name:`validityOutput`,view:C.validity,type:`u32`,access:`read_write`},{name:`iterationOutput`,view:w.iterationCount,type:`u32`,access:`read_write`},{name:`convergedOutput`,view:w.converged,type:`u32`,access:`read_write`},{name:`limitOutput`,view:w.iterationLimitReached,type:`u32`,access:`read_write`},{name:`incompleteOutput`,view:w.inputIncomplete,type:`u32`,access:`read_write`}],declarations:c,body:`
let valid = getFitValue(VALIDITY) == 1.0;
let converged = valid && getFitValue(CONVERGED) == 1.0;
let iterations = u32(getFitValue(ITERATION_COUNT));
validityOutput[validityOutputOffset] = u32(valid);
iterationOutput[iterationOutputOffset] = iterations;
convergedOutput[convergedOutputOffset] = u32(converged);
limitOutput[limitOutputOffset] = u32(valid && !converged && iterations == MAXIMUM_ITERATIONS);
incompleteOutput[incompleteOutputOffset] = u32(getFitValue(INPUT_INCOMPLETE));
`})),x}var U=[`iterationCount`,`converged`,`iterationLimitReached`,`inputIncomplete`],W=[`structuredEffects`,`unstructuredEffects`,`logRelativeRisks`,`fittedCounts`],G=class{id;props;maximumIterations;estimatedCommandNodeCount;views;constructor(r){let i=t(r,[`id`,`counts`,`expectedCounts`,`weights`,`parameters`,`maximumIterations`,`output`]),u=i.id??`bym2-conditional-mode`,m={id:u,contributor:`GPUBYM2ConditionalMode`};e(u,i.weights!==null&&typeof i.weights==`object`,`weights must be one packed square CSR graph`),e(u,i.output!==null&&typeof i.output==`object`,`output must contain four one-row-per-area views and status`);let h=i.weights,{chunks:v,...y}=t(h,[`offsets`,`neighbors`,`weights`,`distances`,`status`,`information`,`spatialContext`,`chunks`]);e(u,v===void 0,`weights must be one packed square CSR graph`);let b=_(y),x=t(i.output,[...W,`validity`,`status`]);e(u,x.status!==null&&typeof x.status==`object`,`output.status must contain four one-row uint32 views`);let S=n(u,x.status,U);this.id=u,this.props=Object.freeze({...i,weights:b,output:Object.freeze({...x,status:S})}),this.maximumIterations=i.maximumIterations??24,o(u,`maximumIterations`,this.maximumIterations,0,64),s(i.counts,[`uint32`],m,`counts`),s(i.expectedCounts,[`float32`],m,`expectedCounts`),s(i.parameters,[`float32`],m,`parameters`);let C=i.counts.length;o(u,`counts.length`,C,2,16),a(u,`expectedCounts`,i.expectedCounts,C),a(u,`parameters`,i.parameters,3),f(u,b),a(u,`weights.offsets`,b.offsets,C+1),o(u,`weights.neighbors.length`,b.neighbors.length,1,256),p(u,b),g(u,[b],!0);let w=b.status?.inputIncomplete;w!==void 0&&s(w,[`uint32`],m,`weights.status.inputIncomplete`);let T={structuredEffects:x.structuredEffects,unstructuredEffects:x.unstructuredEffects,logRelativeRisks:x.logRelativeRisks,fittedCounts:x.fittedCounts};for(let e of W)s(T[e],[`float32`],m,`output.${e}`),a(u,`output.${e}`,T[e],C);s(x.validity,[`uint32`],m,`output.validity`),a(u,`output.validity`,x.validity,1);for(let e of U)s(S[e],[`uint32`],m,`output.status.${e}`),a(u,`output.status.${e}`,S[e],1);let E={counts:i.counts,expectedCounts:i.expectedCounts,parameters:i.parameters,"weights.offsets":b.offsets,"weights.neighbors":b.neighbors,"weights.weights":b.weights,"weights.distances":b.distances,...Object.fromEntries(Object.entries(b.status??{}).map(([e,t])=>[`weights.status.${e}`,t]))},D={"output.validity":x.validity,...Object.fromEntries(U.map(e=>[`output.status.${e}`,S[e]]))},O={...T,...D};l(u,O,E),d(u,O,{separateDispatches:!0}),d(u,T,{strictAlignedBindings:!0}),d(u,D,{strictAlignedBindings:!0}),this.views=[...Object.values(E).filter(e=>e!==void 0),...Object.values(O)],this.estimatedCommandNodeCount=4+2*this.maximumIterations,c(u,this.estimatedCommandNodeCount)}getCommandNodes(e){return i(this.id,e,this.views),H(e,this)}},K=[{field:`structuredEffects`,label:`Spatial effect`,bottom:.71,top:.88},{field:`unstructuredEffects`,label:`Independent effect`,bottom:.44,top:.61},{field:`logRelativeRisks`,label:`Log relative risk`,bottom:.17,top:.34}],q=w({parameters:E,caption:`Three synthetic areas on a path with conductances 1 and 3. The two log-risk effects add to the total.`,createInputs:()=>({counts:Uint32Array.of(0,8,2),expectedCounts:Float32Array.of(1.5,4,.25),offsets:Uint32Array.of(0,1,3,4),neighbors:Uint32Array.of(1,0,2,1),conductances:Float32Array.of(1,1,3,3)}),build(e,t){let n=t.counts.length,r=e.allocate(`parameters`,`float32`,3),i=e.allocate(`structured-effects`,`float32`,n),a=e.allocate(`unstructured-effects`,`float32`,n),o=e.allocate(`log-relative-risks`,`float32`,n);return e.graph.add(new G({counts:e.upload(`counts`,`uint32`,t.counts).view,expectedCounts:e.upload(`expected-counts`,`float32`,t.expectedCounts).view,weights:{offsets:e.upload(`offsets`,`uint32`,t.offsets).view,neighbors:e.upload(`neighbors`,`uint32`,t.neighbors).view,weights:e.upload(`conductances`,`float32`,t.conductances).view},parameters:r.view,output:{structuredEffects:i.view,unstructuredEffects:a.view,logRelativeRisks:o.view,fittedCounts:e.allocate(`fitted-counts`,`float32`,n).view,validity:e.allocate(`validity`,`uint32`,1).view,status:{iterationCount:e.allocate(`iteration-count`,`uint32`,1).view,converged:e.allocate(`converged`,`uint32`,1).view,iterationLimitReached:e.allocate(`iteration-limit-reached`,`uint32`,1).view,inputIncomplete:e.allocate(`input-incomplete`,`uint32`,1).view}}})),{outputs:{structuredEffects:i,unstructuredEffects:a,logRelativeRisks:o},update:({mixing:e,precision:t})=>r.write(M({mixing:e,precision:t}))}},interaction:T(E,{kind:`pad`,hint:`mixing and precision`,x:`mixing`,y:`precision`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}]})}),draw:({inputs:e,outputs:t,world:n})=>[...K.map(({field:n,bottom:r,top:i})=>({layer:`raster`,values:t[n],columns:e.counts.length,rows:1,panel:[.08,r,.92,i],range:[-2,2],ramp:`diverging`})),{layer:`text`,labels:K.map(({label:e,top:t})=>({text:e,at:[.08*n.width,(t+.045)*n.height],anchor:`left`}))}]});export{q as default};