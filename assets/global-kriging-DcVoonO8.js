import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,N as r,O as i,_ as a,v as o,x as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{o as c,s as l,u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as d,r as f}from"./wgsl-common-BKrfDSni.js";import{a as p}from"./prediction-covariance-DcPzDAd4.js";import{b as m,s as h}from"./spatial-context-DmS4L1rK.js";import{d as g,r as _}from"./construction-snapshot-DoJVhTks.js";import{a as v,s as y}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as b}from"./interpolation-construction-snapshot-DqTGU9hp.js";import{n as x,r as S,t as C}from"./interpolation-view-validation-C5WhSIZb.js";import{t as w}from"./gpu-adaptive-spmv-CxIjffgn.js";import{t as T}from"./gpu-reduction-3lRYdrui.js";import{t as E}from"./bounds-reduction-Clyie4Wg.js";import{n as D}from"./gpu-prediction-utils-C-tbUrS-.js";import{t as O}from"./load-balanced-for-each-CnGbwNEl.js";import{t as k}from"./gpu-neighbor-search-CG2NB6EB.js";import{t as A}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as j}from"./gpu-pcg-DqXP2T_P.js";import{c as M,r as N,s as P}from"./fixed-point-accumulator-UHrsJ1AF.js";import{n as F}from"./define-run-CmSjKmXo.js";import{a as I}from"./pointer-overlay-BrluZLp7.js";import{vm as L}from"./entry-preview-BpX85BBF.js";var R=2**-32,z=2**60,B=2**60,ee=2**-126;function V({covariance:t,mean:n=0},r=`global-kriging`){e(r,t?.model===`spherical`,`covariance.model must be spherical`);let{range:i,sill:a,nugget:o=0}=t;return s(r,`covariance.range`,i,R,z),s(r,`covariance.sill`,a,0),s(r,`covariance.nugget`,o,0),s(r,`covariance.sill plus covariance.nugget`,Math.fround(a)+Math.fround(o),ee),s(r,`mean`,n),new Float32Array([1,n,0,0,0,o,a,i])}function te(e){return`
${d}
fn hasKrigingParameters() -> bool {
  let nugget = params[paramsOffset + 5u];
  let sill = params[paramsOffset + 6u];
  let range = params[paramsOffset + 7u];
  let variance = sill + nugget;
  return params[paramsOffset] == 1.0 && ${e?``:`isFiniteValue(params[paramsOffset + 1u]) &&`}
    params[paramsOffset + 4u] == 0.0 && nugget >= 0.0 && sill >= 0.0 &&
    isFiniteValue(variance) && variance >= ${u(ee)} &&
    isFiniteValue(range) && range >= ${u(R)} &&
    range <= ${u(z)};
}`}var ne=te(!1),re=te(!0),ie=p(1,1),H={success:0,noUsableSamples:1,invalidInput:2,breakdown:3,candidateOverflow:4,residualVerificationFailed:5,centeringPrecisionLoss:6,observationErrorPrecisionLoss:7,unusableMeanDenominator:8,incompleteOrdinarySolve:9,ordinaryPrecisionLoss:10},ae=`
${A}
fn losesObservationPrecision(observed: f32, negativeMean: f32, centered: f32) -> bool {
  // The bit check also covers a fully absorbed subnormal, where the correction may flush.
  let observedMagnitude = bitcast<u32>(observed) & 0x7fffffffu;
  let absorbed = observedMagnitude != 0u && bitcast<u32>(centered) == bitcast<u32>(negativeMean);
  let error = abs(getAdditionRoundingError(observed, negativeMean, centered));
  return absorbed || error > abs(observed) * ${u(2**-20)};
}`;function oe(e,t){let n=t?`let value = observation.x;`:`let negativeMean = -params[paramsOffset + 1u];
  let value = observation.x + negativeMean;`,r=t?``:` else if (losesObservationPrecision(observation.x, negativeMean, value)) {
      state = ${H.centeringPrecisionLoss}u;
    }`;return`
let point = read_positions(index);
let observation = read_observations(index);
let included = ${e?`mask[maskOffset + index] != 0u`:`true`} &&
  isFiniteValue(point.x) && isFiniteValue(point.y) &&
  isFiniteValue(observation.x) && isFiniteValue(observation.y) && observation.y >= 0.0;
var state = 0u;
var centered = 0.0;
var variance = 1.0;
if (included && hasKrigingParameters()) {
  ${n}
  let processVariance = params[paramsOffset + 5u] + params[paramsOffset + 6u];
  let diagonalValue = processVariance + observation.y;
  state = ${H.invalidInput}u;
  if (isFiniteValue(value) && isFiniteValue(diagonalValue) &&
      all(abs(point) <= vec2f(${u(B)}))) {
    let errorBits = bitcast<u32>(observation.y);
    let positiveError = errorBits > 0u && errorBits < 0x80000000u;
    if (positiveError && bitcast<u32>(diagonalValue) == bitcast<u32>(processVariance)) {
      state = ${H.observationErrorPrecisionLoss}u;
    }${r} else {
      state = 1u;
      centered = value;
      variance = diagonalValue;
    }
  }
}
rowState[rowStateOffset + index] = state;
usable[usableOffset + index] = select(0u, 1u, state == 1u);
rightHandSide[rightHandSideOffset + index] = centered;
diagonal[diagonalOffset + index] = variance;`}var se=`
searchParameters[searchParametersOffset] = bounds[boundsOffset];
searchParameters[searchParametersOffset + 1u] = bounds[boundsOffset + 1u];
searchParameters[searchParametersOffset + 2u] = bounds[boundsOffset + 2u];
searchParameters[searchParametersOffset + 3u] = bounds[boundsOffset + 3u];
searchParameters[searchParametersOffset + 4u] = select(1.0, params[paramsOffset + 7u] * 1.0009765625, hasKrigingParameters());
searchParameters[searchParametersOffset + 5u] = 0.0;
searchParameters[searchParametersOffset + 6u] = 1.0;
searchParameters[searchParametersOffset + 7u] = 0.000001;
searchParameters[searchParametersOffset + 8u] = 1.0;
searchParameters[searchParametersOffset + 9u] = 0.0;
searchParameters[searchParametersOffset + 10u] = 0.0;
searchParameters[searchParametersOffset + 11u] = 0.0;`,ce=`
fn visitLoadBalancedItem(row: u32, item: u32, lane: u32) {
  let begin = loadBalancedOffsets[loadBalancedOffsetsOffset + row];
  var column = row;
  var entry = diagonal[diagonalOffset + row];
  if (item != begin) {
    // There are row + 1 inserted diagonals up to and including this off-diagonal slot.
    column = neighbors[neighborsOffset + item - row - 1u];
    entry = 0.0;
    if (loadCovarianceParameters()) {
      entry = crossCovariance(read_positions(min(row, column)), read_positions(max(row, column)), 0u, 0u);
    }
  }
  columns[columnsOffset + item] = column;
  matrix[matrixOffset + item] = entry;
}`,le=`
fn visitLoadBalancedItem(row: u32, item: u32, lane: u32) {
  let column = neighbors[neighborsOffset + item];
  var entry = 0.0;
  if (loadCovarianceParameters()) {
    entry = crossCovariance(read_queries(row), read_positions(column), 0u, 0u);
  }
  crossValues[crossValuesOffset + item] = entry;
}`;function ue(e,t,n){let{id:r,rowOffsets:i,columnIndices:a,matrix:o,rightHandSide:s,solution:c,maximumIterations:u,toleranceSquared:d,maxNonZerosPerRow:f}=n,p=c.length,m={maxNonZerosPerRow:f},h=new j({id:`${r}-pcg`,rowOffsets:i,columnIndices:a,values:o,rhs:s,solution:c,columns:p,iterations:u,toleranceSquared:d,spmvStatistics:m});t.push(...h.getCommandNodes(e));let{residualSquared:_,breakdown:v}=h.getResult(),y=g(e,`${r}-solver-diagnostics`,`uint32`,2),b=g(e,`${r}-verified-product`,`float32`,p),x=g(e,`${r}-squared-errors`,`float32`,p),S=g(e,`${r}-verified-residual`,`float32`,1);return t.push(l(e,{id:`${r}-stage-solver-diagnostics`,operation:`GPUGlobalKriging`,variant:`stage-solver-diagnostics`,invocationCount:1,bindings:[{name:`residualSquared`,view:_.view,type:`f32`,access:`read`},{name:`breakdown`,view:v.view,type:`u32`,access:`read`},{name:`diagnostics`,view:y,type:`u32`,access:`read_write`}],body:`diagnostics[diagnosticsOffset] = bitcast<u32>(residualSquared[residualSquaredOffset]);
diagnostics[diagnosticsOffset + 1u] = breakdown[breakdownOffset];`}),...new w({id:`${r}-verify-product`,rowOffsets:i,columnIndices:a,values:o,vector:c,output:b,columns:p,statistics:m}).getCommandNodes(e),l(e,{id:`${r}-verify-squared-errors`,operation:`GPUGlobalKriging`,variant:`verify-squared-errors`,invocationCount:p,bindings:[{name:`rightHandSide`,view:s,type:`f32`,access:`read`},{name:`product`,view:b,type:`f32`,access:`read`},{name:`squaredErrors`,view:x,type:`f32`,access:`read_write`}],body:`let error = rightHandSide[rightHandSideOffset + index] - product[productOffset + index];
squaredErrors[squaredErrorsOffset + index] = error * error;`}),...new T({id:`${r}-sum-squared-errors`,input:x,operation:`sum`,output:S}).getCommandNodes(e)),{diagnostics:y,verifiedResidual:S}}var de=`GPUGlobalKriging`,U=2**-20,W=`
fn readReference() -> f32 {
  let key = referenceKey[referenceKeyOffset];
  if (key == 0xffffffffu) { return 0.0; }
  return bitcast<f32>((key >> 1u) | ((key & 1u) << 31u));
}`;function fe(e,t,n){let{id:r,observations:i,usable:a,fitCode:o}=n,s=g(e,`${r}-reference-keys`,`uint32`,i.length),c=g(e,`${r}-reference-key`,`uint32`,1),f=g(e,`${r}-centered-observations`,`float32`,i.length),p=g(e,`${r}-centering-codes`,`uint32`,i.length);return t.push(l(e,{id:`${r}-prepare-reference-keys`,operation:de,variant:`prepare-ordinary-reference-keys`,invocationCount:i.length,bindings:[{name:`observations`,view:i,type:`f32`,access:`read`},{name:`usable`,view:a,type:`u32`,access:`read`},{name:`fitCode`,view:o,type:`u32`,access:`read`},{name:`referenceKeys`,view:s,type:`u32`,access:`read_write`}],body:`
let bits = bitcast<u32>(observations[observationsOffset + index]);
let key = ((bits & 0x7fffffffu) << 1u) | (bits >> 31u);
let included = usable[usableOffset + index] != 0u && fitCode[fitCodeOffset] == 0u;
referenceKeys[referenceKeysOffset + index] = select(0xffffffffu, key, included);`}),...new T({id:`${r}-reduce-reference-key`,input:s,operation:`min`,output:c}).getCommandNodes(e),l(e,{id:`${r}-center-observations`,operation:de,variant:`center-ordinary-observations`,invocationCount:i.length,bindings:[{name:`observations`,view:i,type:`f32`,access:`read`},{name:`usable`,view:a,type:`u32`,access:`read`},{name:`referenceKey`,view:c,type:`u32`,access:`read`},{name:`centered`,view:f,type:`f32`,access:`read_write`},{name:`centeringCodes`,view:p,type:`u32`,access:`read_write`}],declarations:`${W}\n${d}\n${A}`,body:`
var value = 0.0;
var code = 0u;
if (usable[usableOffset + index] != 0u && referenceKey[referenceKeyOffset] != 0xffffffffu) {
  let observed = observations[observationsOffset + index];
  let reference = readReference();
  let difference = observed - reference;
  let observedBits = bitcast<u32>(observed);
  let negativeReferenceBits = bitcast<u32>(-reference);
  let differenceBits = bitcast<u32>(difference);
  let absorbed = ((observedBits & 0x7fffffffu) != 0u && differenceBits == negativeReferenceBits) ||
    ((negativeReferenceBits & 0x7fffffffu) != 0u && differenceBits == observedBits);
  let error = abs(getAdditionRoundingError(observed, -reference, difference));
  if (!isFiniteValue(difference) || absorbed ||
      error > ${u(U)} * min(abs(observed), abs(reference))) {
    code = ${H.ordinaryPrecisionLoss}u;
  } else {
    value = difference;
  }
}
centered[centeredOffset + index] = value;
centeringCodes[centeringCodesOffset + index] = code;`})),{centered:f,centeringCodes:p,referenceKey:c}}var G=`GPUGlobalKriging`,K=2**-20,q=3,pe=q+1,me=64,J=`
fn requiresExactZero() -> bool {
  return zeroCertificate[zeroCertificateOffset + ${pe}u] != 0u;
}
fn hasExactZero() -> bool {
  let base = zeroCertificateOffset;
  return (zeroCertificate[base] | zeroCertificate[base + 1u] |
    zeroCertificate[base + 2u] | zeroCertificate[base + ${q}u]) == 0u;
}`;function Y(e,t,n){let{id:r,solution:i,numerator:a,denominator:o,magnitudeSum:s,toleranceSquared:f}=n,p=M(i.length),m=g(e,`${r}-numerator-certificate`,`uint32`,pe+1),h=c(e,{id:`${r}-numerator-check-dispatch`,operation:G,shapes:[[i.length,me]]});return t.push(l(e,{id:`${r}-screen-numerator`,operation:G,variant:`screen-ordinary-numerator`,invocationCount:1,bindings:[{name:`numerator`,view:a,type:`f32`,access:`read`},{name:`denominator`,view:o,type:`f32`,access:`read`},{name:`magnitudeSum`,view:s,type:`f32`,access:`read`},{name:`zeroCertificate`,view:m,type:`u32`,access:`read_write`},h.binding],declarations:d,body:`
let total = numerator[numeratorOffset];
let divisor = denominator[denominatorOffset];
let absoluteSum = magnitudeSum[magnitudeSumOffset];
let cancellationScale = absoluteSum * ${u(K)};
let needsCheck = isFiniteValue(total) && isFiniteValue(absoluteSum) &&
  isFiniteValue(divisor) && divisor > 0.0 && abs(total) <= cancellationScale &&
  cancellationScale / divisor > sqrt(${u(f)});
let base = zeroCertificateOffset;
zeroCertificate[base] = 0u;
zeroCertificate[base + 1u] = 0u;
zeroCertificate[base + 2u] = 0u;
zeroCertificate[base + ${q}u] = 0u;
zeroCertificate[base + ${pe}u] = select(0u, 1u, needsCheck);
if (needsCheck) {
  ${h.armWGSL}
} else {
  ${h.disarmWGSL}
}`}),l(e,{id:`${r}-accumulate-signed-numerator`,operation:G,variant:`accumulate-ordinary-signed-numerator`,invocationCount:i.length,workgroupSize:me,...h.getGate(0),bindings:[{name:`solution`,view:i,type:`f32`,access:`read`},{name:`magnitudeSum`,view:s,type:`f32`,access:`read`},{name:`checkWords`,view:m,type:`atomic<u32>`,access:`read_write`}],declarations:`${N}\n${P(`checkWords`)}`,body:`
let value = solution[solutionOffset + index];
let magnitude = bitcast<u32>(value) & 0x7fffffffu;
if (magnitude == 0u) { return; }
let exponentBits = magnitude >> 23u;
let significand = (magnitude & 0x7fffffu) | select(0u, 0x800000u, exponentBits != 0u);
let lastPlace = select(-149, i32(exponentBits) - 150, exponentBits != 0u);
let unitExponent = getFixedPointUnitExponent(getFixedPointExponentBits(magnitudeSum[magnitudeSumOffset]), ${p}u);
if (exponentBits == 255u || lastPlace + i32(countTrailingZeros(significand)) < unitExponent) {
  atomicOr(&checkWords[checkWordsOffset + ${q}u], 1u);
  return;
}
addFixedPointToCheckWords(0u, quantizeFixedPoint(value, unitExponent));`})),m}var X=`GPUGlobalKriging`,{breakdown:Z,unusableMeanDenominator:he,incompleteOrdinarySolve:Q,ordinaryPrecisionLoss:ge}=H;function _e(e,t,n){let{id:r,observations:i,indicator:a,referenceKey:o,centeringCodes:s,observationSolution:c,indicatorSolution:f,observationAudit:p,indicatorAudit:m,sparseSystem:h}=n,{rowOffsets:_,columnIndices:v,matrix:y,maxNonZerosPerRow:b}=h,x=u(n.toleranceSquared),S=g(e,`${r}-numerator`,`float32`,1),C=g(e,`${r}-denominator`,`float32`,1),E=g(e,`${r}-observation-solution-magnitudes`,`float32`,a.length),D=g(e,`${r}-magnitude-sum`,`float32`,1),O=g(e,`${r}-estimate`,`uint32`,4),k=g(e,`${r}-audit`,`uint32`,3),A=g(e,`${r}-coefficients`,`float32`,a.length),j=g(e,`${r}-coefficient-codes`,`uint32`,a.length),M=g(e,`${r}-coefficient-code`,`uint32`,1),N=g(e,`${r}-constrained-training-values`,`float32`,a.length),P=g(e,`${r}-constrained-errors`,`float32`,a.length),F=g(e,`${r}-coefficient-sum`,`float32`,1),I=g(e,`${r}-training-residual`,`float32`,1),L=g(e,`${r}-constrained-residual`,`float32`,1);t.push(...new T({id:`${r}-sum-observation-solution`,input:c,operation:`sum`,output:S}).getCommandNodes(e),...new T({id:`${r}-sum-indicator-solution`,input:f,operation:`sum`,output:C}).getCommandNodes(e),l(e,{id:`${r}-measure-solution-magnitudes`,operation:X,variant:`measure-ordinary-solution-magnitudes`,invocationCount:a.length,bindings:[{name:`solution`,view:c,type:`f32`,access:`read`},{name:`magnitudes`,view:E,type:`f32`,access:`read_write`}],body:`magnitudes[magnitudesOffset + index] = abs(solution[solutionOffset + index]);`}),...new T({id:`${r}-sum-solution-magnitudes`,input:E,operation:`sum`,output:D}).getCommandNodes(e));let R=Y(e,t,{id:r,solution:c,numerator:S,denominator:C,magnitudeSum:D,toleranceSquared:n.toleranceSquared});return t.push(l(e,{id:`${r}-estimate-mean`,operation:X,variant:`estimate-ordinary-mean`,invocationCount:1,bindings:[{name:`numerator`,view:S,type:`f32`,access:`read`},{name:`denominator`,view:C,type:`f32`,access:`read`},{name:`magnitudeSum`,view:D,type:`f32`,access:`read`},{name:`referenceKey`,view:o,type:`u32`,access:`read`},{name:`zeroCertificate`,view:R,type:`u32`,access:`read`},{name:`estimate`,view:O,type:`u32`,access:`read_write`}],declarations:`${d}\n${W}\n${J}`,body:`
let total = numerator[numeratorOffset];
let divisor = denominator[denominatorOffset];
let absoluteSum = magnitudeSum[magnitudeSumOffset];
let needsCheck = requiresExactZero();
var code = 0u;
var correction = 0.0;
var mean = 0.0;
if (!isFiniteValue(divisor) || divisor <= 0.0) {
  code = ${he}u;
} else if (!isFiniteValue(absoluteSum) || !isFiniteValue(total) ||
    (needsCheck && !hasExactZero())) {
  code = ${ge}u;
} else {
  correction = select(total, 0.0, needsCheck) / divisor;
  mean = readReference() + correction;
  if (!isFiniteValue(correction) || !isFiniteValue(mean)) { code = ${Z}u; }
}
estimate[estimateOffset] = code;
estimate[estimateOffset + 1u] = bitcast<u32>(mean);
estimate[estimateOffset + 2u] = bitcast<u32>(correction);
estimate[estimateOffset + 3u] = bitcast<u32>(divisor);`}),l(e,{id:`${r}-assess`,operation:X,variant:`assess-ordinary-fit`,invocationCount:1,bindings:[{name:`observationDiagnostics`,view:p.diagnostics,type:`u32`,access:`read`},{name:`observationResidual`,view:p.verifiedResidual,type:`f32`,access:`read`},{name:`indicatorDiagnostics`,view:m.diagnostics,type:`u32`,access:`read`},{name:`indicatorResidual`,view:m.verifiedResidual,type:`f32`,access:`read`},{name:`estimate`,view:O,type:`u32`,access:`read`},{name:`audit`,view:k,type:`u32`,access:`read_write`}],declarations:`${d}
fn isResidualUsable(value: f32) -> bool {
  return isFiniteValue(value) && value >= 0.0;
}`,body:`
let observationRecursive = bitcast<f32>(observationDiagnostics[observationDiagnosticsOffset]);
let indicatorRecursive = bitcast<f32>(indicatorDiagnostics[indicatorDiagnosticsOffset]);
let observationVerified = observationResidual[observationResidualOffset];
let indicatorVerified = indicatorResidual[indicatorResidualOffset];
let failed = observationDiagnostics[observationDiagnosticsOffset + 1u] != 0u ||
  indicatorDiagnostics[indicatorDiagnosticsOffset + 1u] != 0u ||
  !isResidualUsable(observationRecursive) || !isResidualUsable(indicatorRecursive) ||
  !isResidualUsable(observationVerified) || !isResidualUsable(indicatorVerified);
let exhausted = !failed && (observationRecursive > ${x} || indicatorRecursive > ${x});
let verified = max(observationVerified, indicatorVerified);
var code = estimate[estimateOffset];
if (failed) {
  code = ${Z}u;
} else if (code == 0u && (exhausted || verified > ${x})) {
  code = ${Q}u;
}
audit[auditOffset] = code;
audit[auditOffset + 1u] = select(0u, 1u, exhausted);
audit[auditOffset + 2u] = bitcast<u32>(verified);`}),l(e,{id:`${r}-adjust-coefficients`,operation:X,variant:`adjust-ordinary-coefficients`,invocationCount:a.length,bindings:[{name:`indicator`,view:a,type:`f32`,access:`read`},{name:`observationSolution`,view:c,type:`f32`,access:`read`},{name:`indicatorSolution`,view:f,type:`f32`,access:`read`},{name:`centeringCodes`,view:s,type:`u32`,access:`read`},{name:`audit`,view:k,type:`u32`,access:`read`},{name:`estimate`,view:O,type:`u32`,access:`read`},{name:`coefficients`,view:A,type:`f32`,access:`read_write`},{name:`coefficientCodes`,view:j,type:`u32`,access:`read_write`}],declarations:d,body:`
let code = audit[auditOffset];
var coefficient = 0.0;
if ((code == 0u || code == ${Q}u) && indicator[indicatorOffset + index] != 0.0) {
  let correction = bitcast<f32>(estimate[estimateOffset + 2u]);
  coefficient = observationSolution[observationSolutionOffset + index] -
    correction * indicatorSolution[indicatorSolutionOffset + index];
}
let finite = isFiniteValue(coefficient);
coefficients[coefficientsOffset + index] = select(0.0, coefficient, finite);
coefficientCodes[coefficientCodesOffset + index] =
  max(centeringCodes[centeringCodesOffset + index], select(${Z}u, 0u, finite));`}),...new T({id:`${r}-reduce-coefficient-codes`,input:j,operation:`max`,output:M}).getCommandNodes(e),...new w({id:`${r}-verify-constrained-product`,rowOffsets:_,columnIndices:v,values:y,vector:A,output:N,columns:a.length,statistics:{maxNonZerosPerRow:b}}).getCommandNodes(e),l(e,{id:`${r}-restore-training-mean`,operation:X,variant:`restore-ordinary-training-mean`,invocationCount:a.length,bindings:[{name:`trainingValues`,view:N,type:`f32`,access:`read_write`},{name:`estimate`,view:O,type:`u32`,access:`read`}],body:`
let mean = bitcast<f32>(estimate[estimateOffset + 1u]);
let row = trainingValuesOffset + index;
trainingValues[row] = mean + trainingValues[row];`}),l(e,{id:`${r}-verify-constrained-errors`,operation:X,variant:`verify-ordinary-constrained-errors`,invocationCount:a.length,bindings:[{name:`indicator`,view:a,type:`f32`,access:`read`},{name:`observations`,view:i,type:`f32`,access:`read`},{name:`trainingValues`,view:N,type:`f32`,access:`read`},{name:`audit`,view:k,type:`u32`,access:`read`},{name:`squaredErrors`,view:P,type:`f32`,access:`read_write`}],body:`
let code = audit[auditOffset];
var squaredError = 0.0;
if ((code == 0u || code == ${Q}u) && indicator[indicatorOffset + index] != 0.0) {
  let error = observations[observationsOffset + index] - trainingValues[trainingValuesOffset + index];
  squaredError = error * error;
}
squaredErrors[squaredErrorsOffset + index] = squaredError;`}),...new T({id:`${r}-sum-constrained-errors`,input:P,operation:`sum`,output:I}).getCommandNodes(e),...new T({id:`${r}-sum-adjusted-coefficients`,input:A,operation:`sum`,output:F}).getCommandNodes(e),l(e,{id:`${r}-combine-constrained-residual`,operation:X,variant:`combine-ordinary-constrained-residual`,invocationCount:1,bindings:[{name:`coefficientSum`,view:F,type:`f32`,access:`read`},{name:`trainingResidual`,view:I,type:`f32`,access:`read`},{name:`estimate`,view:O,type:`u32`,access:`read`},{name:`audit`,view:k,type:`u32`,access:`read`},{name:`constrainedResidual`,view:L,type:`f32`,access:`read_write`}],body:`
let code = audit[auditOffset];
var residual = 0.0;
if (code == 0u || code == ${Q}u) {
  let divisor = bitcast<f32>(estimate[estimateOffset + 3u]);
  let constraintError = coefficientSum[coefficientSumOffset] / divisor;
  residual = trainingResidual[trainingResidualOffset] + constraintError * constraintError;
}
constrainedResidual[constrainedResidualOffset] = residual;`})),{audit:k,estimate:O,coefficients:A,coefficientCode:M,constrainedResidual:L}}function ve(e,t){return`
var code = fitCode[fitCodeOffset];
let overflow = sampleOverflow[sampleOverflowOffset] != 0u${e?` || queryOverflow[queryOverflowOffset] != 0u`:``};
let coefficientStatus = coefficientCode[coefficientCodeOffset];
let individual = bitcast<f32>(ordinaryAudit[ordinaryAuditOffset + 2u]);
let constrained = constrainedResidual[constrainedResidualOffset];
if (code == 0u) {
  if (overflow) { code = ${H.candidateOverflow}u; }
  else if (coefficientStatus != 0u) { code = coefficientStatus; }
  else { code = ordinaryAudit[ordinaryAuditOffset]; }
}
if (code == 0u || code == ${Q}u) {
  if (!isFiniteValue(constrained) || constrained < 0.0) { code = ${Z}u; }
  else if (constrained > ${t}) {
    // A nonzero assembled error when both audited systems were exact is fit precision loss.
    code = select(${Q}u, ${ge}u, code == 0u && individual == 0.0);
  }
}
let publish = code == 0u || code == ${Q}u;
let exhausted = (publish || code == ${he}u) && ordinaryAudit[ordinaryAuditOffset + 1u] != 0u;
let missing = bitcast<u32>(getNaN());
resultState[resultStateOffset] = code;
resultState[resultStateOffset + 1u] = select(0u, 1u, code == 0u);
resultState[resultStateOffset + 2u] = select(0u, 1u, exhausted);
resultState[resultStateOffset + 3u] = select(0u, 1u, overflow);
resultState[resultStateOffset + 4u] = select(missing, bitcast<u32>(max(constrained, individual)), publish);
resultState[resultStateOffset + 5u] = select(missing, estimate[estimateOffset + 1u], publish);`}var $=`GPUGlobalKriging`,ye=D({positions:2}),be=D({queries:2});function xe(e,t){let{id:n,positions:r,queries:i,usable:a,parameters:o,spatialContext:s,capacity:c}=t,l=g(e,`${n}-offsets`,`uint32`,(i??r).length+1),u=g(e,`${n}-neighbors`,`uint32`,c),d=g(e,`${n}-weights`,`float32`,c),f=g(e,`${n}-overflow`,`uint32`,1),p=Math.ceil(Math.sqrt(r.length/2));return{offsets:l,neighbors:u,overflow:f,nodes:new k({id:`${n}-index`,mode:`radius`,searchStructure:`grid`,spatialContext:s,positions:r,queryPositions:i,mask:a,parameters:o,gridSize:[p,p],rowStandardize:!1,weightTransform:`binary`,output:{offsets:l,neighbors:u,weights:d,status:{overflow:f}}}).getCommandNodes(e)}}function Se(e,t){let{id:n,props:r,spatialContext:i,parameterSource:a,sampleCapacity:o,queryCapacity:s,maximumIterations:c,toleranceSquared:p}=t,{positions:m,observations:h,mask:_,queries:v,output:b}=r,x=r.meanMode===`ordinary`,S=x?H.incompleteOrdinarySolve:H.residualVerificationFailed,C=x?re:ne,k=m.length,{nodes:A,parameters:j}=y(e,`${n}-model`,a),M=g(e,`${n}-row-state`,`uint32`,k),N=g(e,`${n}-maximum-row-state`,`uint32`,1),P=g(e,`${n}-usable`,`uint32`,k),F=g(e,`${n}-diagonal`,`float32`,k),I=g(e,`${n}-right-hand-side`,`float32`,k),L=g(e,`${n}-solution`,`float32`,k),R=g(e,`${n}-sample-extent`,`float32`,4),z=g(e,`${n}-search-parameters`,`float32`,12);A.push(l(e,{id:`${n}-prepare-rows`,operation:$,variant:`prepare-rows`,invocationCount:k,bindings:[{name:`positions`,view:m,type:`f32`,access:`read`},{name:`observations`,view:h,type:`f32`,access:`read`},{name:`params`,view:j,type:`f32`,access:`read`},..._?[{name:`mask`,view:_,type:`u32`,access:`read`}]:[],{name:`rowState`,view:M,type:`u32`,access:`read_write`},{name:`usable`,view:P,type:`u32`,access:`read_write`},{name:`rightHandSide`,view:I,type:`f32`,access:`read_write`},{name:`diagonal`,view:F,type:`f32`,access:`read_write`}],declarations:`${D({positions:2,observations:2})}
${C}
${x?``:ae}`,body:oe(!!_,x)}),...new T({id:`${n}-reduce-row-state`,input:M,operation:`max`,output:N}).getCommandNodes(e),...E(e,{id:`${n}-usable-bounds`,operation:$,variant:`usable-bounds`,itemCount:k,output:R,bindings:[{name:`positions`,view:m,type:`f32`,access:`read`},{name:`usable`,view:P,type:`u32`,access:`read`}],declarations:`${ye}
fn readItem(row: u32) -> vec4f {
  return vec4f(read_positions(row), f32(usable[usableOffset + row]), 0.0);
}`}),l(e,{id:`${n}-radius-parameters`,operation:$,variant:`radius-parameters`,invocationCount:1,bindings:[{name:`params`,view:j,type:`f32`,access:`read`},{name:`bounds`,view:R,type:`f32`,access:`read`},{name:`searchParameters`,view:z,type:`f32`,access:`read_write`}],declarations:C,body:se}));let B=xe(e,{id:`${n}-sample-support`,positions:m,usable:P,parameters:z,spatialContext:i,capacity:o});A.push(...B.nodes);let ee=k+o,V=g(e,`${n}-matrix-offsets`,`uint32`,k+1),te=g(e,`${n}-matrix-columns`,`uint32`,ee),de=g(e,`${n}-matrix-values`,`float32`,ee),U=g(e,`${n}-fit-code`,`uint32`,1);A.push(l(e,{id:`${n}-prepare-matrix`,operation:$,variant:`prepare-matrix`,invocationCount:k+1,bindings:[{name:`params`,view:j,type:`f32`,access:`read`},{name:`maximumRowState`,view:N,type:`u32`,access:`read`},{name:`supportOffsets`,view:B.offsets,type:`u32`,access:`read`},{name:`supportOverflow`,view:B.overflow,type:`u32`,access:`read`},{name:`matrixOffsets`,view:V,type:`u32`,access:`read_write`},{name:`rightHandSide`,view:I,type:`f32`,access:`read_write`},{name:`solution`,view:L,type:`f32`,access:`read_write`},{name:`fitCode`,view:U,type:`u32`,access:`read_write`}],declarations:C,body:`let rowState = maximumRowState[maximumRowStateOffset];
var code = 0u;
if (!hasKrigingParameters() || rowState == 2u) { code = 2u; }
else if (rowState == 0u) { code = 1u; }
else if (rowState >= ${H.centeringPrecisionLoss}u) { code = rowState; }
else if (supportOverflow[supportOverflowOffset] != 0u) { code = 4u; }
// Use only a diagonal system with zero RHS on failure, including either precision refusal.
matrixOffsets[matrixOffsetsOffset + index] = index + select(0u, supportOffsets[supportOffsetsOffset + index], code == 0u);
if (index < ${k}u) {
  solution[solutionOffset + index] = 0.0;
  if (code != 0u) { rightHandSide[rightHandSideOffset + index] = 0.0; }
}
if (index == 0u) { fitCode[fitCodeOffset] = code; }`}),O(e,{id:`${n}-assemble`,operation:$,variant:`assemble-covariance`,offsets:V,itemCapacity:ee,bindings:[{name:`positions`,view:m,type:`f32`,access:`read`},{name:`params`,view:j,type:`f32`,access:`read`},{name:`diagonal`,view:F,type:`f32`,access:`read`},{name:`neighbors`,view:B.neighbors,type:`u32`,access:`read`},{name:`columns`,view:te,type:`u32`,access:`read_write`},{name:`matrix`,view:de,type:`f32`,access:`read_write`}],declarations:`${ye}\n${ie}\n${ce}`}));let W={rowOffsets:V,columnIndices:te,matrix:de,maximumIterations:c,toleranceSquared:p,maxNonZerosPerRow:Math.min(k,o+1)},G=`${n}-internal-ordinary`,K=x?fe(e,A,{id:G,observations:I,usable:P,fitCode:U}):void 0,q=ue(e,A,{...W,id:n,rightHandSide:K?.centered??I,solution:L}),{diagnostics:pe,verifiedResidual:me}=q,J;if(K){let t=g(e,`${G}-indicator`,`float32`,k),n=g(e,`${G}-indicator-solution`,`float32`,k);A.push(l(e,{id:`${G}-prepare-indicator`,operation:$,variant:`prepare-ordinary-indicator`,invocationCount:k,bindings:[{name:`usable`,view:P,type:`u32`,access:`read`},{name:`fitCode`,view:U,type:`u32`,access:`read`},{name:`indicator`,view:t,type:`f32`,access:`read_write`},{name:`indicatorSolution`,view:n,type:`f32`,access:`read_write`}],body:`
let included = usable[usableOffset + index] != 0u && fitCode[fitCodeOffset] == 0u;
indicator[indicatorOffset + index] = select(0.0, 1.0, included);
indicatorSolution[indicatorSolutionOffset + index] = 0.0;`}));let r=ue(e,A,{...W,id:G,rightHandSide:t,solution:n});J=_e(e,A,{id:G,observations:I,indicator:t,referenceKey:K.referenceKey,centeringCodes:K.centeringCodes,observationSolution:L,indicatorSolution:n,observationAudit:q,indicatorAudit:r,sparseSystem:W,toleranceSquared:p})}let Y=v.length>0?xe(e,{id:`${n}-query-support`,positions:m,queries:v,usable:P,parameters:z,spatialContext:i,capacity:s}):void 0;Y&&A.push(...Y.nodes);let X=u(p),Z=g(e,`${n}-result-state`,`uint32`,J?6:5);if(A.push(l(e,{id:`${n}-classify`,operation:$,variant:`classify`,invocationCount:1,bindings:[{name:`fitCode`,view:U,type:`u32`,access:`read`},...J?[{name:`ordinaryAudit`,view:J.audit,type:`u32`,access:`read`},{name:`estimate`,view:J.estimate,type:`u32`,access:`read`},{name:`coefficientCode`,view:J.coefficientCode,type:`u32`,access:`read`},{name:`constrainedResidual`,view:J.constrainedResidual,type:`f32`,access:`read`}]:[{name:`diagnostics`,view:pe,type:`u32`,access:`read`},{name:`verifiedResidual`,view:me,type:`f32`,access:`read`}],{name:`sampleOverflow`,view:B.overflow,type:`u32`,access:`read`},...Y?[{name:`queryOverflow`,view:Y.overflow,type:`u32`,access:`read`}]:[],{name:`resultState`,view:Z,type:`u32`,access:`read_write`}],declarations:`${d}\n${f}`,body:J?ve(!!Y,X):`var code = fitCode[fitCodeOffset];
let overflow = sampleOverflow[sampleOverflowOffset] != 0u${Y?` || queryOverflow[queryOverflowOffset] != 0u`:``};
let recursive = bitcast<f32>(diagnostics[diagnosticsOffset]);
let verified = verifiedResidual[verifiedResidualOffset];
if (code == 0u) {
  if (overflow) { code = 4u; }
  else if (diagnostics[diagnosticsOffset + 1u] != 0u || !isFiniteValue(recursive) || recursive < 0.0 || !isFiniteValue(verified) || verified < 0.0) { code = 3u; }
  else if (recursive <= ${X} && verified > ${X}) { code = 5u; }
}
let converged = code == 0u && recursive <= ${X};
resultState[resultStateOffset] = code;
resultState[resultStateOffset + 1u] = select(0u, 1u, converged);
resultState[resultStateOffset + 2u] = select(0u, 1u, code == 0u && !converged);
resultState[resultStateOffset + 3u] = select(0u, 1u, overflow);
resultState[resultStateOffset + 4u] = bitcast<u32>(select(getNaN(), verified, code == 0u || code == 5u));`}),l(e,{id:`${n}-publish-status`,operation:$,variant:`publish-status`,invocationCount:1,bindings:[{name:`resultState`,view:Z,type:`u32`,access:`read`},{name:`code`,view:b.status.code,type:`u32`,access:`read_write`},{name:`complete`,view:b.status.complete,type:`u32`,access:`read_write`},{name:`converged`,view:b.status.converged,type:`u32`,access:`read_write`},{name:`iterationLimitReached`,view:b.status.iterationLimitReached,type:`u32`,access:`read_write`},{name:`candidateOverflow`,view:b.status.candidateOverflow,type:`u32`,access:`read_write`},{name:`residualSquared`,view:b.residualSquared,type:`f32`,access:`read_write`}],body:`code[codeOffset] = resultState[resultStateOffset];
complete[completeOffset] = resultState[resultStateOffset + 1u];
converged[convergedOffset] = resultState[resultStateOffset + 1u];
iterationLimitReached[iterationLimitReachedOffset] = resultState[resultStateOffset + 2u];
candidateOverflow[candidateOverflowOffset] = resultState[resultStateOffset + 3u];
residualSquared[residualSquaredOffset] = bitcast<f32>(resultState[resultStateOffset + 4u]);`})),b.mean&&A.push(l(e,{id:`${G}-publish-mean`,operation:$,variant:`publish-ordinary-mean`,invocationCount:1,bindings:[{name:`resultState`,view:Z,type:`u32`,access:`read`},{name:`mean`,view:b.mean,type:`f32`,access:`read_write`}],body:`mean[meanOffset] = bitcast<f32>(resultState[resultStateOffset + 5u]);`})),Y){let t=g(e,`${n}-cross-values`,`float32`,s),r=g(e,`${n}-prediction-increments`,`float32`,v.length),i=x?`bitcast<f32>(resultState[resultStateOffset + 5u])`:`params[paramsOffset + 1u]`;A.push(O(e,{id:`${n}-cross-covariance`,operation:$,variant:`cross-covariance`,offsets:Y.offsets,itemCapacity:s,bindings:[{name:`positions`,view:m,type:`f32`,access:`read`},{name:`queries`,view:v,type:`f32`,access:`read`},{name:`params`,view:j,type:`f32`,access:`read`},{name:`neighbors`,view:Y.neighbors,type:`u32`,access:`read`},{name:`crossValues`,view:t,type:`f32`,access:`read_write`}],declarations:`${ye}\n${be}\n${ie}\n${le}`}),...new w({id:`${n}-predict-product`,rowOffsets:Y.offsets,columnIndices:Y.neighbors,values:t,vector:J?.coefficients??L,output:r,columns:k,statistics:{maxNonZerosPerRow:Math.min(k,s)}}).getCommandNodes(e),l(e,{id:`${n}-predict`,operation:$,variant:`publish-prediction`,invocationCount:v.length,bindings:[{name:`queries`,view:v,type:`f32`,access:`read`},...J?[]:[{name:`params`,view:j,type:`f32`,access:`read`}],{name:`resultState`,view:Z,type:`u32`,access:`read`},{name:`increments`,view:r,type:`f32`,access:`read`},{name:`predictions`,view:b.values,type:`f32`,access:`read_write`},{name:`validity`,view:b.validity,type:`u32`,access:`read_write`}],declarations:`${be}\n${d}\n${f}`,body:`let code = resultState[resultStateOffset];
let point = read_queries(index);
let prediction = ${i} + increments[incrementsOffset + index];
let valid = (code == 0u || code == ${S}u) && isFiniteValue(point.x) && isFiniteValue(point.y) && isFiniteValue(prediction);
predictions[predictionsOffset + index] = select(getNaN(), prediction, valid);
validity[validityOffset + index] = select(0u, 1u, valid);`}))}return A}var Ce=2048,we=4096,Te=131072,Ee=512,De=192,Oe=64,ke=[`code`,`complete`,`converged`,`iterationLimitReached`,`candidateOverflow`],Ae=2**63,je=class{id;spatialContext;maximumIterations;toleranceSquared;estimatedCommandNodeCount;props;parameterSource;sampleCapacity;queryCapacity;constructor(t){let n=b(t,[`id`,`meanMode`,`spatialContext`,`positions`,`observations`,`mask`,`queries`,`samplePairCapacity`,`queryPairCapacity`,`covariance`,`mean`,`parameters`,`maximumIterations`,`toleranceSquared`,`output`],[`values`,`validity`,`residualSquared`,`mean`,`status`]),c=n.id??`global-kriging`;this.id=c,e(c,n.meanMode===void 0||n.meanMode===`known`||n.meanMode===`ordinary`,`meanMode must be 'known' or 'ordinary'`);let l=n.meanMode===`ordinary`;e(c,!l||n.mean===void 0,`mean must be omitted when meanMode is 'ordinary'`),e(c,!!n.output?.status&&typeof n.output.status==`object`,`output.status must supply scalar solver views`);let u=_(c,n.output.status,ke),d=Object.freeze({...n,output:Object.freeze({...n.output,status:u})});this.props=d,e(c,l||d.output.mean===void 0,`output.mean requires meanMode 'ordinary'`);let f={required:!0,viewType:`data`,formats:[`uint32`]},p={positions:{required:!0,viewType:`data`,formats:[`float32x2`]},observations:{required:!0,viewType:`data`,formats:[`float32x2`]},mask:{required:!1,viewType:`data`,formats:[`uint32`]},queries:{required:!0,viewType:`data`,formats:[`float32x2`]},parameters:{required:!1,viewType:`data`,formats:[`float32`]},"output.values":{required:!0,viewType:`data`,formats:[`float32`]},"output.validity":f,"output.residualSquared":{required:!0,viewType:`data`,formats:[`float32`]},"output.mean":{required:!1,viewType:`data`,formats:[`float32`]},...Object.fromEntries(ke.map(e=>[`output.status.${e}`,f]))};S({id:c,contributor:`GPUGlobalKriging`},d,p),this.spatialContext=m(c,d.spatialContext,{...h,measure:`distance`});let g=`parameters must be supplied alone, or supply a spherical covariance and optional mean`;d.parameters?(e(c,d.covariance===void 0&&d.mean===void 0,g),r(c,`parameters`,d.parameters,8),this.parameterSource=d.parameters):(e(c,d.covariance!=null,g),this.parameterSource=V({covariance:d.covariance,mean:d.mean},c));let{positions:v,observations:y,mask:w,queries:T,output:E}=d;a(c,`positions.length`,v.length,1,Ce),i(c,`queries.length`,T.length,we),r(c,`observations`,y,v.length),w&&r(c,`mask`,w,v.length),a(c,`samplePairCapacity`,d.samplePairCapacity,1,Te),a(c,`queryPairCapacity`,d.queryPairCapacity,1,Te),this.sampleCapacity=Math.min(d.samplePairCapacity,Math.max(1,v.length*(v.length-1))),this.queryCapacity=Math.min(d.queryPairCapacity,Math.max(1,v.length*T.length)),this.maximumIterations=d.maximumIterations??64,a(c,`maximumIterations`,this.maximumIterations,1,128);let D=d.toleranceSquared??1e-12;s(c,`toleranceSquared`,D,0),this.toleranceSquared=Math.fround(D),e(c,this.toleranceSquared<Ae||!/^\d+$/.test(String(this.toleranceSquared)),`toleranceSquared must encode outside [2^63, 1e21) in float32 for the installed PCG shader literal encoder`),e(c,E.values.length>=T.length,`output.values must cover queries.length (${T.length})`),e(c,E.validity.length>=T.length,`output.validity must cover queries.length (${T.length})`),r(c,`output.residualSquared`,E.residualSquared,1),E.mean&&r(c,`output.mean`,E.mean,1);for(let e of ke)r(c,`output.status.${e}`,u[e],1);let O={"output.values":E.values,"output.validity":E.validity},k={"output.residualSquared":E.residualSquared,...Object.fromEntries(ke.map(e=>[`output.status.${e}`,u[e]]))},A=E.mean?{"output.mean":E.mean}:{},j={...O,...k,...A};C(c,j,[{write:k},...E.mean?[{write:A}]:[],...T.length>0?[{write:O}]:[]]),x(c,Object.values(j),[v,y,w,T,d.parameters]),this.estimatedCommandNodeCount=Ee+(l?De:0)+Oe*this.maximumIterations*(l?2:1),o(c,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:r,props:a}=this,{positions:o,observations:s,mask:c,queries:l,output:u}=a,d={positions:o,observations:s,mask:c,parameters:a.parameters,"output.residualSquared":u.residualSquared,"output.mean":u.mean,...u.status},f={queries:l,"output.values":u.values,"output.validity":u.validity},p={...d,...f};return n(r,e,Object.values(p)),v(e,r,l.length>0?p:d),i(r,`storage bindings`,8,e.device.limits.maxStorageBuffersPerShaderStage),t(e.device,r,`samplePairCapacity CSR columns or values`,(o.length+this.sampleCapacity)*Uint32Array.BYTES_PER_ELEMENT,`reduce samplePairCapacity or positions.length`),l.length>0&&t(e.device,r,`queryPairCapacity CSR columns or values`,this.queryCapacity*Uint32Array.BYTES_PER_ELEMENT,`reduce queryPairCapacity or queries.length`),t(e.device,r,`positions.length or queries.length row scratch`,Math.max(o.length,l.length)*4*Uint32Array.BYTES_PER_ELEMENT,`reduce positions.length or queries.length`),Se(e,{id:r,props:a,spatialContext:this.spatialContext,parameterSource:this.parameterSource,sampleCapacity:this.sampleCapacity,queryCapacity:this.queryCapacity,maximumIterations:this.maximumIterations,toleranceSquared:this.toleranceSquared})}},Me=32,Ne=20,Pe=640,Fe=F({parameters:L,caption:`One spherical covariance fit across six synthetic sites. The ring shows the range.`,createInputs({world:e}){let t=new Float32Array(Pe*2);for(let n=0;n<Pe;n++)t[n*2]=(n%Me+.5)*(e.width/Me),t[n*2+1]=e.height-(Math.floor(n/Me)+.5)*(e.height/Ne);return{queries:t,positions:Float32Array.of(.22*e.width,.6,.22*e.width,.4,.38*e.width,.51,.54*e.width,.43,.69*e.width,.57,.82*e.width,.41),observations:Float32Array.of(7,.5,3,0,9,.75,1,.25,8,.5,2,.25)}},build(e,{positions:t,observations:n,queries:r}){let i=e.upload(`samples`,`float32x2`,t),a=e.allocate(`prediction`,`float32`,Pe),o=e.allocate(`parameters`,`float32`,8);return e.graph.add(new je({positions:i.view,observations:e.upload(`observations`,`float32x2`,n).view,queries:e.upload(`queries`,`float32x2`,r).view,parameters:o.view,samplePairCapacity:i.length*(i.length-1),queryPairCapacity:i.length*Pe,maximumIterations:12,toleranceSquared:1e-8,output:{values:a.view,validity:e.allocate(`validity`,`uint32`,Pe).view,residualSquared:e.allocate(`residual-squared`,`float32`,1).view,status:{code:e.allocate(`code`,`uint32`,1).view,complete:e.allocate(`complete`,`uint32`,1).view,converged:e.allocate(`converged`,`uint32`,1).view,iterationLimitReached:e.allocate(`iteration-limit-reached`,`uint32`,1).view,candidateOverflow:e.allocate(`candidate-overflow`,`uint32`,1).view}}})),{outputs:{prediction:a,samples:i},update:({range:e,mean:t})=>o.write(V({covariance:{model:`spherical`,range:e,sill:2,nugget:.5},mean:t}))}},interaction:I(L,{kind:`pad`,hint:`adjust range and mean`,x:`range`,y:`mean`,decorate:({range:e},t)=>({glyphs:[{shape:`ring`,at:[t.x,t.y],radius:e,dashed:!0}]})}),draw:({outputs:e})=>[{layer:`dots`,context:!0,positions:e.samples,radius:5},{layer:`raster`,values:e.prediction,columns:Me,rows:Ne,range:[0,10],alpha:.8,smoothing:!0}]});export{Fe as default};