import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,N as r,_ as i,i as a,j as o,v as s,x as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as l,n as u,r as d}from"./construction-snapshot-DoJVhTks.js";import{t as f}from"./gpu-similarity-search-PfFPTnbJ.js";import{C as p,s as m}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as g,t as _}from"./raster-kernel-utils-DFXVd3el.js";import{a as v,i as y,n as b,r as x,t as S}from"./raster-embedding-chunks-DfCQJA0E.js";import{a as C,c as w,i as T,t as E}from"./raster-embedding-common-D8pfdFa1.js";import{n as D}from"./incomplete-gamma-wgsl-viF5CiZB.js";import{t as O}from"./multiplication-rounding-error-wgsl-P721A62W.js";import{t as k}from"./scaled-planar-distance-wgsl-BTfGg91B.js";import{m as A,p as ee,r as j}from"./wgsl-common-BKrfDSni.js";import{t as M}from"./compensated-sum-wgsl-BN0GHFR_.js";import{t as N}from"./gpu-raster-embedding-covariance-CNWcoBya.js";import{n as P}from"./define-run-CmSjKmXo.js";import{M as F,N as I}from"./pointer-overlay-BrluZLp7.js";import{c as L,i as R,r as z,s as B}from"./embedding-lF-kgM64.js";import{rs as V}from"./entry-preview-BpX85BBF.js";var H=`
${k}
fn getEmbeddingNorm(squaredNorm: PlanarDistanceValue) -> PlanarDistanceValue {
  let parity = squaredNorm.exponent & 1;
  return getPlanarDistanceValue(
    sqrt(ldexp(squaredNorm.significand, parity)), (squaredNorm.exponent - parity) / 2);
}
fn divideEmbeddingValues(numerator: PlanarDistanceValue, denominator: PlanarDistanceValue) -> PlanarDistanceValue {
  return getPlanarDistanceValue(numerator.significand / denominator.significand,
    numerator.exponent - denominator.exponent);
}
`;function U(e){return e*(2*e+1)}function W(e){return`
const DIMENSIONS = ${e}u;
const FACTOR_CORRECTION_OFFSET = DIMENSIONS * DIMENSIONS;
const FACTOR_SCALE_OFFSET = 2u * FACTOR_CORRECTION_OFFSET;

fn getFactorIndex(row: u32, column: u32) -> u32 {
  return factorValuesOffset + row * DIMENSIONS + column;
}
`}function G(e,t){return{declarations:`
${ee}
${O}
${k}
${W(e)}

fn getScaledCovariance(value: f32, exponent: i32) -> f32 {
  if (exponent == 0) { return value; }
  return sign(value) * convertPlanarDistanceValue(getPlanarDistanceValue(abs(value), exponent));
}

// For an unregularized 2x2 principal minor, compare a*c and b*b before dividing.
// Products of the frexp fractions lie in [0.25, 1). Only adjacent exponents can overlap.
fn hasNonpositivePrincipalMinor(rowDiagonal: f32, columnDiagonal: f32, coupling: f32) -> bool {
  let rowParts = frexp(rowDiagonal);
  let columnParts = frexp(columnDiagonal);
  let couplingParts = frexp(coupling);
  let diagonalExponent = rowParts.exp + columnParts.exp;
  let couplingExponent = 2 * couplingParts.exp;
  if (abs(diagonalExponent - couplingExponent) >= 2) {
    return diagonalExponent < couplingExponent;
  }
  let exponent = max(diagonalExponent, couplingExponent);
  let alignedDiagonal = ldexp(rowParts.fract, diagonalExponent - exponent);
  let alignedCoupling = ldexp(couplingParts.fract, couplingExponent - exponent);
  let diagonalProduct = alignedDiagonal * columnParts.fract;
  let couplingProduct = alignedCoupling * couplingParts.fract;
  if (diagonalProduct != couplingProduct) { return diagonalProduct < couplingProduct; }
  return getMultiplicationRoundingError(alignedDiagonal, columnParts.fract, diagonalProduct) <=
    getMultiplicationRoundingError(alignedCoupling, couplingParts.fract, couplingProduct);
}

fn getCholeskyResidual(row: u32, column: u32, ridgeLambda: f32) -> vec2f {
  let rowPower = i32(factorValues[factorValuesOffset + FACTOR_SCALE_OFFSET + row]);
  let columnPower = i32(factorValues[factorValuesOffset + FACTOR_SCALE_OFFSET + column]);
  var value = vec2f(getScaledCovariance(
    covariance[covarianceOffset + row * DIMENSIONS + column], -rowPower - columnPower), 0.0);
  // In unit-lower L D L^T, subtract the products of LD and L as high/low pairs.
  // The integer arithmetic variant prevents shader reassociation from losing a correction
  // before cancellation, including the effect of a sub-ULP ridge on an earlier pivot.
  for (var previous = 0u; previous < column; previous++) {
    let weightedIndex = getFactorIndex(previous, row);
    let lowerIndex = getFactorIndex(column, previous);
    let weighted = vec2f(factorValues[weightedIndex],
      factorValues[weightedIndex + FACTOR_CORRECTION_OFFSET]);
    let lower = vec2f(factorValues[lowerIndex],
      factorValues[lowerIndex + FACTOR_CORRECTION_OFFSET]);
    value = sub_fp64(value, mul_fp64(weighted, lower));
    // mul_fp64 omits low-by-low products. Keep this term in the Schur residual.
    if (weighted.y != 0.0 && lower.y != 0.0) {
      value = sub_fp64(value, vec2f(weighted.y * lower.y, 0.0));
    }
  }
  // Add the current ridge after the Schur subtraction. Earlier ridge terms are already
  // included in the stored factors, and the current term stays independent of the subtraction.
  if (row == column) {
    return sum_fp64(value, vec2f(getScaledCovariance(ridgeLambda, -rowPower - rowPower), 0.0));
  }
  return value;
}
`,body:`
modelValidity[modelValidityOffset] = 0u;
notPositiveDefinite[notPositiveDefiniteOffset] = 0u;
let ridgeLambda = ${t?`parameters[parametersOffset]`:`0.0`};
if (!isFiniteValue(ridgeLambda) || ridgeLambda < 0.0) { return; }
for (var row = 0u; row < DIMENSIONS; row++) {
  if (!isFiniteValue(meanValues[meanValuesOffset + row])) { return; }
  for (var column = 0u; column <= row; column++) {
    let value = covariance[covarianceOffset + row * DIMENSIONS + column];
    let mirror = covariance[covarianceOffset + column * DIMENSIONS + row];
    if (!isFiniteValue(value) || !isFiniteValue(mirror) || value != mirror) { return; }
  }
  let diagonal = covariance[covarianceOffset + row * DIMENSIONS + row];
  let magnitude = max(abs(diagonal), ridgeLambda);
  // Scaling row and column by this reciprocal power of two bounds both diagonal operands
  // before their sum. Congruence scaling preserves the signs of the Schur pivots.
  let power = select(0, (frexp(magnitude).exp - 1) >> 1u, magnitude > 0.0);
  factorValues[factorValuesOffset + FACTOR_SCALE_OFFSET + row] = f32(power);
}

// Reject proven nonpositive principal minors after validating the entire input model.
for (var row = 0u; row < DIMENSIONS; row++) {
  let rowDiagonal = covariance[covarianceOffset + row * DIMENSIONS + row];
  if (ridgeLambda == 0.0 && !(rowDiagonal > 0.0)) {
    notPositiveDefinite[notPositiveDefiniteOffset] = 1u;
    return;
  }
  let rowPower = i32(factorValues[factorValuesOffset + FACTOR_SCALE_OFFSET + row]);
  for (var column = 0u; column < row; column++) {
    let coupling = abs(covariance[covarianceOffset + row * DIMENSIONS + column]);
    if (coupling == 0.0) { continue; }
    let columnDiagonal = covariance[covarianceOffset + column * DIMENSIONS + column];
    let columnPower = i32(factorValues[factorValuesOffset + FACTOR_SCALE_OFFSET + column]);
    let scaledCoupling = getPlanarDistanceValue(coupling, -rowPower - columnPower);
    // Both scaled regularized diagonals are strictly below 8. A coupling of 8 or
    // more already violates positive definiteness and need not enter the factorization.
    if (scaledCoupling.exponent >= 4 ||
        (ridgeLambda == 0.0 && hasNonpositivePrincipalMinor(rowDiagonal, columnDiagonal, coupling))) {
      notPositiveDefinite[notPositiveDefiniteOffset] = 1u;
      return;
    }
  }
}

for (var column = 0u; column < DIMENSIONS; column++) {
  let diagonal = getCholeskyResidual(column, column, ridgeLambda);
  if (!isFiniteValue(diagonal.x)) { return; }
  if (!(diagonal.x > 0.0)) {
    notPositiveDefinite[notPositiveDefiniteOffset] = 1u;
    return;
  }
  let pivotIndex = getFactorIndex(column, column);
  factorValues[pivotIndex] = sqrt(diagonal.x);
  // The low part is at most half an ULP of the high part. The first-order relative
  // correction to sqrt(D) keeps it available for diagonal weighting in the solve.
  factorValues[pivotIndex + FACTOR_CORRECTION_OFFSET] = 0.5 * (diagonal.y / diagonal.x);
  for (var row = column + 1u; row < DIMENSIONS; row++) {
    let weighted = getCholeskyResidual(row, column, ridgeLambda);
    let lower = div_fp64(weighted, diagonal);
    if (!isFiniteValue(weighted.x) || !isFiniteValue(weighted.y) ||
        !isFiniteValue(lower.x) || !isFiniteValue(lower.y)) { return; }
    let weightedIndex = getFactorIndex(column, row);
    let lowerIndex = getFactorIndex(row, column);
    factorValues[weightedIndex] = weighted.x;
    factorValues[lowerIndex] = lower.x;
    factorValues[weightedIndex + FACTOR_CORRECTION_OFFSET] = weighted.y;
    factorValues[lowerIndex + FACTOR_CORRECTION_OFFSET] = lower.y;
  }
}
modelValidity[modelValidityOffset] = 1u;
`}}function K(e,t,n){return{declarations:`
${_}
${H}
${n?`${j}\n${A}\n${D}`:``}
${W(e)}
fn getMahalanobisDistance(pixel: u32) -> f32 {
  var solved: array<PlanarDistanceValue, ${e}>;
  var squaredNorm = PlanarDistanceValue(0.0, 0);
  for (var row = 0u; row < DIMENSIONS; row++) {
    let component = vectors[vectorsOffset + pixel * DIMENSIONS + row];
    if (!finite(component)) { return missing(); }
    let difference = getPlanarDistanceDifference(component, meanValues[meanValuesOffset + row]);
    let rowPower = i32(factorValues[factorValuesOffset + FACTOR_SCALE_OFFSET + row]);
    var residual = PlanarDistanceValue(difference.significand, difference.exponent - rowPower);
    var correction = PlanarDistanceValue(0.0, 0);
    for (var column = 0u; column < row; column++) {
      let lowerIndex = getFactorIndex(row, column);
      let lower = getPlanarDistanceValue(factorValues[lowerIndex], 0);
      let lowerCorrection = getPlanarDistanceValue(
        factorValues[lowerIndex + FACTOR_CORRECTION_OFFSET], 0);
      residual = addPlanarDistanceValues(residual,
        negatePlanarDistanceValue(multiplyPlanarDistanceValues(lower, solved[column])));
      correction = addPlanarDistanceValues(correction,
        negatePlanarDistanceValue(multiplyPlanarDistanceValues(lowerCorrection, solved[column])));
    }
    residual = addPlanarDistanceValues(residual, correction);
    solved[row] = residual;
    let pivotIndex = getFactorIndex(row, row);
    let pivotRoot = getPlanarDistanceValue(factorValues[pivotIndex], 0);
    let scaled = divideEmbeddingValues(residual, pivotRoot);
    let rootCorrection = factorValues[pivotIndex + FACTOR_CORRECTION_OFFSET];
    let normalized = getPlanarDistanceValue(
      scaled.significand - scaled.significand * rootCorrection, scaled.exponent);
    squaredNorm = addPlanarDistanceValues(squaredNorm, multiplyPlanarDistanceValues(normalized, normalized));
  }
  return convertPlanarDistanceValue(getEmbeddingNorm(squaredNorm));
}
`,body:`
var score = missing();
if (modelValidity[modelValidityOffset] != 0u${t?` && mask[maskOffset + index] != 0u`:``}) {
  score = getMahalanobisDistance(index);
}
let valid = finite(score);
distance[distanceOffset + index] = select(missing(), score, valid);
validity[validityOffset + index] = u32(valid);
${n?`
var probability = missing();
if (valid) {
  let squaredDistance = score * score;
  probability = 0.0;
  if (finite(squaredDistance)) {
    probability = getChiSquareSurvivalValue(squaredDistance, f32(DIMENSIONS));
  }
}
pValue[pValueOffset + index] = probability;
`:``}
`}}function q(e,t,n,r){let i=n===`cosine`;return{declarations:`
${_}
${H}
${i?``:M}
const DIMENSIONS = ${e}u;
const LABEL_COUNT = ${t}u;
const NO_LABEL = ${T}u;

struct CandidateDistance {
  squaredNorm: PlanarDistanceValue,
  correction: f32,
  valid: bool
}

fn emptyCandidate() -> CandidateDistance {
  return CandidateDistance(PlanarDistanceValue(0.0, 0), 0.0, false);
}

fn isGreaterDistance(firstCandidate: CandidateDistance, secondCandidate: CandidateDistance) -> bool {
  let first = firstCandidate.squaredNorm;
  let second = secondCandidate.squaredNorm;
  if (first.significand == 0.0) { return false; }
  if (second.significand == 0.0) { return true; }
  if (first.exponent != second.exponent) { return first.exponent > second.exponent; }
  if (first.significand != second.significand) { return first.significand > second.significand; }
  return firstCandidate.correction > secondCandidate.correction;
}

${i?`
struct EmbeddingNorm {
  scale: PlanarDistanceValue,
  value: PlanarDistanceValue,
  valid: bool
}

fn getEmbeddingComponent(row: u32, band: u32, isPixel: bool) -> f32 {
  if (isPixel) { return vectors[vectorsOffset + row * DIMENSIONS + band]; }
  return labelVectors[labelVectorsOffset + row * DIMENSIONS + band];
}

fn getRelativeDirectionComponent(component: f32, scale: PlanarDistanceValue) -> PlanarDistanceValue {
  let value = getPlanarDistanceValue(component, 0);
  if (abs(value.significand) == scale.significand) {
    return getPlanarDistanceValue(sign(value.significand), value.exponent - scale.exponent);
  }
  return divideEmbeddingValues(value, scale);
}

fn getDirectionNorm(row: u32, isPixel: bool) -> EmbeddingNorm {
  let zero = PlanarDistanceValue(0.0, 0);
  var maximum = 0.0;
  for (var band = 0u; band < DIMENSIONS; band++) {
    let component = getEmbeddingComponent(row, band, isPixel);
    if (!finite(component)) { return EmbeddingNorm(zero, zero, false); }
    maximum = max(maximum, abs(component));
  }
  if (maximum == 0.0) { return EmbeddingNorm(zero, zero, true); }
  // Proportional vectors share the same component ratios before the norm rounds.
  let scale = getPlanarDistanceValue(maximum, 0);
  var squaredNorm = zero;
  for (var band = 0u; band < DIMENSIONS; band++) {
    let scaled = getRelativeDirectionComponent(getEmbeddingComponent(row, band, isPixel), scale);
    squaredNorm = addPlanarDistanceValues(squaredNorm, multiplyPlanarDistanceValues(scaled, scaled));
  }
  return EmbeddingNorm(scale, getEmbeddingNorm(squaredNorm), true);
}

fn getDirectionComponent(component: f32, norm: EmbeddingNorm) -> PlanarDistanceValue {
  return divideEmbeddingValues(getRelativeDirectionComponent(component, norm.scale), norm.value);
}

fn getCandidateDistance(
  pixel: u32, label: u32, best: CandidateDistance, pixelNorm: EmbeddingNorm
) -> CandidateDistance {
  let exampleNorm = getDirectionNorm(label, false);
  if (!exampleNorm.valid) { return emptyCandidate(); }
  if (pixelNorm.value.significand == 0.0 || exampleNorm.value.significand == 0.0) {
    let bothZero = pixelNorm.value.significand == exampleNorm.value.significand;
    return CandidateDistance(getPlanarDistanceValue(select(2.0, 0.0, bothZero), 0), 0.0, true);
  }
  var squaredNorm = PlanarDistanceValue(0.0, 0);
  for (var band = 0u; band < DIMENSIONS; band++) {
    let pixelValue = vectors[vectorsOffset + pixel * DIMENSIONS + band];
    let labelValue = labelVectors[labelVectorsOffset + label * DIMENSIONS + band];
    // Squared chord distance retains small angles that round away in 1 - dot(unitX, unitY).
    let delta = addPlanarDistanceValues(getDirectionComponent(pixelValue, pixelNorm),
      negatePlanarDistanceValue(getDirectionComponent(labelValue, exampleNorm)));
    squaredNorm = addPlanarDistanceValues(squaredNorm, multiplyPlanarDistanceValues(delta, delta));
    // Remaining nonnegative terms cannot improve this rounded sum. Keep equality for lower IDs.
    if (best.valid && isGreaterDistance(CandidateDistance(squaredNorm, 0.0, true), best)) {
      return emptyCandidate();
    }
  }
  return CandidateDistance(squaredNorm, 0.0, true);
}
`:`
fn alignSquaredDistance(value: f32, shift: i32) -> f32 {
  if (shift < PLANAR_MINIMUM_ALIGNMENT_EXPONENT) { return 0.0; }
  return ldexp(value, shift);
}

fn getCandidateDistance(pixel: u32, label: u32) -> CandidateDistance {
  var sum = vec2f(0.0);
  var exponent = 0;
  for (var band = 0u; band < DIMENSIONS; band++) {
    let pixelValue = vectors[vectorsOffset + pixel * DIMENSIONS + band];
    let labelValue = labelVectors[labelVectorsOffset + label * DIMENSIONS + band];
    if (!finite(pixelValue) || !finite(labelValue)) { return emptyCandidate(); }
    let delta = getPlanarDistanceDifference(pixelValue, labelValue);
    let term = multiplyPlanarDistanceValues(delta, delta);
    if (term.significand == 0.0) { continue; }
    if (sum.x == 0.0) {
      exponent = term.exponent;
    } else if (term.exponent > exponent) {
      // Keep a common exponent without ever forming a float32 square in the original units.
      let shift = exponent - term.exponent;
      sum = vec2f(alignSquaredDistance(sum.x, shift), alignSquaredDistance(sum.y, shift));
      exponent = term.exponent;
    }
    // Rank after accumulating all terms so rounding in a partial sum cannot prune the winner.
    addCompensated(&sum, alignSquaredDistance(term.significand, term.exponent - exponent));
  }
  let total = getCompensated(sum);
  let squaredNorm = getPlanarDistanceValue(total, exponent);
  let correction = getAdditionRoundingError(sum.x, sum.y, total);
  return CandidateDistance(squaredNorm, alignSquaredDistance(correction, exponent - squaredNorm.exponent), true);
}
`}

fn publishNearestLabel(pixel: u32, label: u32, score: f32) {
  let valid = label != NO_LABEL && finite(score);
  distance[distanceOffset + pixel] = select(missing(), score, valid);
  nearestLabelIndex[nearestLabelIndexOffset + pixel] = select(NO_LABEL, label, valid);
  validity[validityOffset + pixel] = u32(valid);
}
`,body:`
${r?`
if (mask[maskOffset + index] == 0u) {
  publishNearestLabel(index, NO_LABEL, 0.0);
  return;
}
`:``}
${i?`
let pixelNorm = getDirectionNorm(index, true);
if (!pixelNorm.valid) {
  publishNearestLabel(index, NO_LABEL, 0.0);
  return;
}
`:``}
let seed = nearestLabelIndex[nearestLabelIndexOffset + index];
var bestLabel = NO_LABEL;
var best = emptyCandidate();
if (seed < LABEL_COUNT) {
  best = getCandidateDistance(index, seed${i?`, best, pixelNorm`:``});
  if (best.valid) { bestLabel = seed; }
}
for (var label = 0u; label < LABEL_COUNT; label++) {
  if (label == seed) { continue; }
  let candidate = getCandidateDistance(index, label${i?`, best, pixelNorm`:``});
  if (!candidate.valid) { continue; }
  if (!best.valid || isGreaterDistance(best, candidate) ||
      (!isGreaterDistance(candidate, best) && label < bestLabel)) {
    best = candidate;
    bestLabel = label;
  }
}
${i?`let score = min(2.0, convertPlanarDistanceValue(PlanarDistanceValue(best.squaredNorm.significand, best.squaredNorm.exponent - 1)));`:`let score = convertPlanarDistanceValue(getEmbeddingNorm(best.squaredNorm));`}
publishNearestLabel(index, bestLabel, score);
`}}function J(t={},n=new Float32Array(1)){let r=`raster-embedding-anomaly`,i=t.ridgeLambda??0;return e(r,n.length>=1,`parameter values must hold at least 1 float32 word`),c(r,`ridgeLambda`,i,0),e(r,i>=0,`ridgeLambda must be nonnegative before rounding`),n[0]=i,n}var Y=9,X=512,Z=class{id;estimatedCommandNodeCount;props;chunks;inputs;outputs;commandNodes=new WeakMap;constructor(t){let n=u(t,[`id`,`pixelCount`,`dimensions`,`vectors`,`mask`,`model`,`output`]),a=n.id??`raster-embedding-anomaly`;this.id=a;let c=n.model,l=c?.method;e(a,l===`mahalanobis`||l===`nearest-label`,`model.method must be mahalanobis or nearest-label`);let f=l===`mahalanobis`?{method:l,...u(c,[`mean`,`covariance`,`parameters`])}:{method:l,...u(c,[`labelVectors`,`labelCount`,`metric`])};e(a,n.output!=null,`output must supply distance and validity views`);let p=u(n.output,[`distance`,`validity`,`nearestLabelIndex`,`pValue`,`status`]),m=p.status&&d(a,p.status,[`validity`,`notPositiveDefinite`]),h={...p,status:m};this.props={...n,model:f,output:h};let{pixelCount:g,dimensions:_,vectors:y,mask:b}=n;w(a,g,_,f.method===`mahalanobis`?128:E,!1),r(a,`output.distance`,h.distance,g),r(a,`output.validity`,h.validity,g),this.chunks=x(a,g,{vectors:{view:y,format:`float32`,components:_},mask:{view:b,format:`uint32`,components:1},"output.distance":{view:h.distance,format:`float32`,components:1},"output.validity":{view:h.validity,format:`uint32`,components:1},"output.nearestLabelIndex":{view:h.nearestLabelIndex,format:`uint32`,components:1},"output.pValue":{view:h.pValue,format:`float32`,components:1}},`vectors`,1);let S=b?[y,b]:[y],C=[h.distance,h.validity];if(f.method===`mahalanobis`){e(a,h.nearestLabelIndex===void 0,`output.nearestLabelIndex requires nearest-label`),e(a,m!==void 0,`output.status is required for mahalanobis`),h.pValue&&C.push(h.pValue),o(f.mean,[`float32`],`${a} model.mean`,a),o(f.covariance,[`float32`],`${a} model.covariance`,a),r(a,`model.mean`,f.mean,_),r(a,`model.covariance`,f.covariance,_*_);let t=[f.mean,f.covariance];f.parameters&&(o(f.parameters,[`float32`],`${a} model.parameters`,a),r(a,`model.parameters`,f.parameters,1),t.push(f.parameters));for(let[e,t]of[[`validity`,m.validity],[`notPositiveDefinite`,m.notPositiveDefinite]])o(t,[`uint32`],`${a} output.status.${e}`,a),r(a,`output.status.${e}`,t,1);let n=[m.validity,m.notPositiveDefinite];this.inputs=[...S,...t],this.outputs=[...C,...n],v(a,this.inputs,this.outputs,[{inputs:t,outputs:n},{inputs:[...S,f.mean,m.validity],outputs:C}])}else e(a,h.pValue===void 0&&m===void 0,`output.pValue and output.status require mahalanobis`),e(a,h.nearestLabelIndex!==void 0,`output.nearestLabelIndex is required for nearest-label`),r(a,`output.nearestLabelIndex`,h.nearestLabelIndex,g),e(a,f.metric===void 0||f.metric===`euclidean`||f.metric===`cosine`,`model.metric must be euclidean or cosine`),i(a,`model.labelCount`,f.labelCount,1,256),o(f.labelVectors,[`float32`],`${a} model.labelVectors`,a),r(a,`model.labelVectors`,f.labelVectors,f.labelCount*_),this.inputs=[...S,f.labelVectors],this.outputs=[...C,h.nearestLabelIndex],v(a,this.inputs,this.outputs,[{inputs:this.inputs,outputs:this.outputs}]);let T=this.chunks.filter(e=>e.pixelCount>0).length;this.estimatedCommandNodeCount=f.method===`mahalanobis`?2+T:1+Y*T,s(a,this.estimatedCommandNodeCount)}getCommandNodes(e){let t=this.commandNodes.get(e);if(t)return t;let{id:r,props:a,chunks:o}=this,{model:s,output:c}=a,l=o.filter(e=>e.pixelCount>0),{status:u}=c;n(r,e,[...this.inputs,...this.outputs]),h(e,r,s.method===`mahalanobis`?{"model.mean":s.mean,"model.covariance":s.covariance,"model.parameters":s.parameters,"output.status.validity":u?.validity,"output.status.notPositiveDefinite":u?.notPositiveDefinite}:{"model.labelVectors":s.labelVectors});for(let[t,n]of o.entries())n.pixelCount>0&&h(e,r,Object.fromEntries(Object.entries(n.views).map(([e,n])=>[`${e} pixel chunk ${t}`,n])));y(e,r,[],[],l.length,{output:{}},s.method===`mahalanobis`?Math.max(5+Number(!!s.parameters),6+Number(!!a.mask)+Number(!!c.pValue)):7,o);let d=Math.min(e.device.limits.maxComputeInvocationsPerWorkgroup,e.device.limits.maxComputeWorkgroupSizeX);i(r,`kernel workgroup size`,64,1,d);let f=s.method===`mahalanobis`?this.getMahalanobisNodes(e,s,u,l):this.getNearestLabelNodes(e,s,l);return this.commandNodes.set(e,f),f}getMahalanobisNodes(e,n,r,a){let{id:o,props:s}=this,{dimensions:c}=s,u=U(c),d=u*Float32Array.BYTES_PER_ELEMENT;t(e.device,o,`Cholesky factor scratch`,d,`reduce dimensions`),i(o,`Cholesky factor scratch byteLength`,d,1,e.device.limits.maxBufferSize);let f=l(e,`${o}-factor-values`,`float32`,u);return[m(e,{id:`${o}-factor`,operation:`GPURasterEmbeddingAnomaly`,variant:`factor`,invocationCount:1,workgroupSize:2,modules:[p],bindings:[g(`meanValues`,n.mean),g(`covariance`,n.covariance),...n.parameters?[g(`parameters`,n.parameters)]:[],g(`factorValues`,f,!0),g(`modelValidity`,r.validity,!0),g(`notPositiveDefinite`,r.notPositiveDefinite,!0)],...G(c,!!n.parameters)}),...S(e,o,a.map((e,t)=>{let{vectors:i,mask:a,output:l,pixelCount:u}=b(s,e);return{id:`${o}-score-${t}`,operation:`GPURasterEmbeddingAnomaly`,variant:`mahalanobis`,invocationCount:u,pixelCount:u,bindings:[g(`vectors`,i),...a?[g(`mask`,a)]:[],g(`meanValues`,n.mean),g(`factorValues`,f),g(`modelValidity`,r.validity),g(`distance`,l.distance,!0),g(`validity`,l.validity,!0),...l.pValue?[g(`pValue`,l.pValue,!0)]:[]],...K(c,!!a,!!l.pValue)}}))]}getNearestLabelNodes(e,t,n){let{id:r,props:o}=this;i(r,`device maxStorageBufferBindingSize`,e.device.limits.maxStorageBufferBindingSize,X,2**53-1);let s=t.metric??`euclidean`,c=C(t.labelVectors,t.labelCount,o.dimensions),l=n.map(e=>b(o,e)),u=l.map(({vectors:e,mask:t,pixelCount:n,dimensions:i,output:a},o)=>new f({id:`${r}-search-${o}`,dataset:c,queries:C(e,n,i,t),k:1,metric:s===`cosine`?`cosine`:`squared-euclidean`,outputIds:a.nearestLabelIndex,outputScores:a.distance,resultCounts:a.validity})),d=a(e,()=>{for(let t of u)t.addToGraph(e)}),p=S(e,r,l.map(({vectors:e,mask:n,dimensions:i,output:a,pixelCount:o},c)=>({id:`${r}-score-${c}`,operation:`GPURasterEmbeddingAnomaly`,variant:s,invocationCount:o,pixelCount:o,bindings:[g(`vectors`,e),g(`labelVectors`,t.labelVectors),...n?[g(`mask`,n)]:[],g(`distance`,a.distance,!0),g(`validity`,a.validity,!0),g(`nearestLabelIndex`,a.nearestLabelIndex,!0)],...q(i,t.labelCount,s,!!n)})));return[...d,...p]}},Q=[.32,.55],$=5,te=P({parameters:V,rebuildOn:[`method`],buildCache:2,caption:`Six Sentinel-2 bands stand in for embeddings. The box marks the covariance sample. Nearest label uses examples selected by spectral rules.`,async createInputs({aspect:e,random:t,world:n}){let r=await z(e),i=Math.floor(Q[0]*r.columns),a=Math.floor(Q[1]*r.rows),o=a*r.columns+i,s=Uint32Array.from({length:r.pixelCount},(e,t)=>Number(Math.abs(t%r.columns-i)<=$&&Math.abs(Math.floor(t/r.columns)-a)<=$)),c=new Float32Array(r.pixelCount*2);for(let e=0;e<r.pixelCount;e++)c.set(L(r,n,e),2*e);return{...r,referencePixel:o,referenceMask:s,probePixel:o,cellIndex:I(c),training:R(r,t,3)}},build(e,{pixelCount:t,vectors:n,referenceMask:r,training:i,nearInfrared:a},o){let s=e.upload(`vectors`,`float32`,n),c=e.allocate(`distance`,`float32`,t),l=e.allocate(`validity`,`uint32`,t),u=o.method===1,d=u?e.allocate(`nearest-label-index`,`uint32`,t):void 0,f=u?void 0:e.allocate(`parameters`,`float32`,1),p;if(f){let n=e.allocate(`mean`,`float32`,6).view,i=e.allocate(`covariance`,`float32`,36).view;e.graph.add(new N({pixelCount:t,dimensions:6,vectors:s.view,mask:e.upload(`reference-mask`,`uint32`,r).view,output:{mean:n,covariance:i}})),p={method:`mahalanobis`,mean:n,covariance:i,parameters:f.view}}else p={method:`nearest-label`,labelCount:i.count,labelVectors:e.upload(`label-vectors`,`float32`,i.vectors).view};return e.graph.add(new Z({pixelCount:t,dimensions:6,vectors:s.view,model:p,output:{distance:c.view,validity:l.view,nearestLabelIndex:d?.view,status:f&&{validity:e.allocate(`model-validity`,`uint32`,1).view,notPositiveDefinite:e.allocate(`not-positive-definite`,`uint32`,1).view}}})),{outputs:{distance:c,nearestLabelIndex:d,nearInfrared:e.upload(`near-infrared`,`float32`,a)},update:e=>f?.write(J({ridgeLambda:e.ridgeLambda}))}},interaction:{kind:`probe`,hint:`probe anomaly distance`,rest:Q,resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=F(t.cellIndex,e.x,e.y,t.probePixel);t.probePixel=a;let o=i(n.distance)?.[a],s=[B(t,r,a)],c;if(n.nearestLabelIndex){c=i(n.nearestLabelIndex)?.[a];let e=c===void 0?void 0:t.training.pixels[c];e!==void 0&&s.push(B(t,r,e,1))}else s.push(B(t,r,t.referencePixel,$));return{glyphs:s,spotlight:{at:L(t,r,a),radius:.13},readout:o===void 0||!Number.isFinite(o)?`distance unavailable`:`distance ${o.toFixed(2)}${c===void 0||c===4294967295?``:` · label ${c}`}`}}},draw:({inputs:{columns:e,rows:t},outputs:n,values:r})=>[{layer:`raster`,context:!0,values:n.nearInfrared,columns:e,rows:t,ramp:`grey`,smoothing:!0},{layer:`raster`,values:n.distance,columns:e,rows:t,range:[0,r.method===1?1.2:7],ramp:`sequential`,smoothing:!0,alpha:.86}]});export{te as default};