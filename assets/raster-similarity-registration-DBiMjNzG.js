import{n as e,r as t}from"./analysis-validation-error-CvcPbFHS.js";import{a as n,t as r}from"./gpu-fft2d-CUYMhBAd.js";import{d as i,n as a,r as o}from"./construction-snapshot-DoJVhTks.js";import{a as s,s as c}from"./graph-chunk-dispatch-DLy3DHz3.js";import{A as l,N as u,_ as d,j as f,v as p,w as m,x as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as g,n as _}from"./raster-grid-metadata-DO6MhI3g.js";import{t as v}from"./raster-view-validation-CV1Y_wvR.js";import{n as y,t as b}from"./raster-binding-validation-DX5ukTOn.js";import{t as x}from"./gpu-reduction-3lRYdrui.js";import{n as S}from"./exact-orientation-wgsl-Dp1z44NC.js";import{p as C,u as w}from"./wgsl-common-BKrfDSni.js";import{i as T}from"./raster-band-utils-CSuUYOxG.js";import{d as E,o as D,s as O,u as k}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as A,t as j}from"./raster-kernel-utils-DFXVd3el.js";import{t as M}from"./gpu-raster-registration-C4DdIaUP.js";import{n as N,r as P,t as ee}from"./registration-pyramid-nodes-Cm2FQ-kI.js";import{i as te,n as ne,r as re,t as ie}from"./sorted-segment-sums-CXGMYNg_.js";import{n as ae}from"./dense-solve-wgsl-TACaV1qx.js";import{t as oe}from"./raster-band-CkYV6eRc.js";import{t as se}from"./gpu-raster-grid-Czdi1kaA.js";import{n as ce}from"./define-run-CmSjKmXo.js";import{Bc as le}from"./entry-preview-BpX85BBF.js";var F=`GPURasterSimilarityRegistration`,ue=.5;function de({minimumGlobalConfidence:e=.12,minimumTileConfidence:t=.2,minimumOverlapFraction:n=.5}={}){let r=F;return h(r,`minimumGlobalConfidence`,e,0,1),h(r,`minimumTileConfidence`,t,0,1),h(r,`minimumOverlapFraction`,n,2**-149,1),new Float32Array([e,t,n])}function fe(e,t){return Math.log((Math.min(e,t)/2-1)/2)/128}var I=`
fn midpointNormalized(value: f32, minimum: f32, maximum: f32) -> f32 {
  if (!finite(value)) { return missing(); }
  let amplitude = max(abs(minimum), abs(maximum));
  if (amplitude == 0.0) { return 0.0; }
  return value / amplitude - (minimum / amplitude * 0.5 + maximum / amplitude * 0.5);
}
fn zeroIfMissing(value: f32) -> f32 {
  return select(0.0, value, finite(value));
}
`;function L(e,t){return`
const GRID_WIDTH = ${e}u;
const GRID_HEIGHT = ${t}u;
const GRID_SIZE = vec2<f32>(${e}.0, ${t}.0);
const GRID_CENTER = (GRID_SIZE - 1.0) * 0.5;
fn cellPosition(index: u32) -> vec2<f32> {
  return vec2<f32>(f32(index % GRID_WIDTH), f32(index / GRID_WIDTH));
}
fn rotatePosition(position: vec2<f32>, cosine: f32, sine: f32) -> vec2<f32> {
  return vec2<f32>(cosine * position.x - sine * position.y, sine * position.x + cosine * position.y);
}
fn rotationBasis(rotation: f32) -> vec2<f32> {
  // Cardinal angular bins land exactly on pixel centers, including raster borders.
  let halfPi = 1.5707963267948966f;
  let pi = 3.141592653589793f;
  if (abs(rotation) == halfPi) { return vec2<f32>(0.0, sign(rotation)); }
  if (abs(rotation) == pi) { return vec2<f32>(-1.0, 0.0); }
  if (abs(rotation) > halfPi) {
    let reduced = rotation + select(pi, -pi, rotation >= 0.0);
    return -vec2<f32>(cos(reduced), sin(reduced));
  }
  return vec2<f32>(cos(rotation), sin(rotation));
}
fn getOrientationRotation(rotation: f32, halfTurn: bool) -> f32 {
  let pi = 3.141592653589793f;
  return rotation + select(0.0, select(pi, -pi, rotation >= 0.0), halfTurn);
}
fn inverseSimilarity(position: vec2<f32>, scale: f32, rotation: f32) -> vec2<f32> {
  let basis = rotationBasis(rotation);
  return GRID_CENTER + rotatePosition(position - GRID_CENTER, basis.x, -basis.y) / scale;
}
`}var R=me(!1),pe=me(!0);function me(e){let t=e?`max`:`mix`;return`
fn readMoving(pixel: vec2<u32>, divisor: f32) -> f32 {
  let value = moving[movingOffset + pixel.y * GRID_WIDTH + pixel.x] / divisor;
  return ${e?`abs(value)`:`value`};
}
fn sampleMoving(position: vec2<f32>, divisor: f32) -> f32 {
  if (any(position < vec2<f32>(0.0)) || any(position > GRID_SIZE - 1.0)) {
    return missing();
  }
  let lower = vec2<u32>(floor(position));
  let upper = min(lower + vec2<u32>(1u), vec2<u32>(GRID_WIDTH - 1u, GRID_HEIGHT - 1u));
  let fraction = fract(position);
  let upperLeft = readMoving(lower, divisor);
  if (!finite(upperLeft)) { return missing(); }
  // At exact pixel centers, neighbors with zero weight supply no evidence and need not be valid.
  var top = upperLeft;
  if (fraction.x > 0.0) {
    let upperRight = readMoving(vec2<u32>(upper.x, lower.y), divisor);
    if (!finite(upperRight)) { return missing(); }
    top = ${t}(upperLeft, upperRight${e?``:`, fraction.x`});
  }
  if (fraction.y == 0.0) { return top; }
  let lowerLeft = readMoving(vec2<u32>(lower.x, upper.y), divisor);
  if (!finite(lowerLeft)) { return missing(); }
  var bottom = lowerLeft;
  if (fraction.x > 0.0) {
    let lowerRight = readMoving(upper, divisor);
    if (!finite(lowerRight)) { return missing(); }
    bottom = ${t}(lowerLeft, lowerRight${e?``:`, fraction.x`});
  }
  return ${t}(top, bottom${e?``:`, fraction.y`});
}
`}function he(e){return`
let value = midpointNormalized(cleaned[cleanedOffset + index], extentValues[extentValuesOffset], extentValues[extentValuesOffset + 1u]);
normalized[normalizedOffset + index] = value;
let numeric = zeroIfMissing(value);
${e?`linearReference[linearReferenceOffset + index] = numeric;`:``}
let radius = length((cellPosition(index) - GRID_CENTER) / GRID_SIZE);
let taper = clamp((radius - 0.26) / 0.24, 0.0, 1.0);
let windowed = numeric * (0.05 + 0.95 * (0.5 + 0.5 * cos(3.141592653589793 * taper)));
complexField[complexFieldOffset + index * 2u] = windowed;
complexField[complexFieldOffset + index * 2u + 1u] = 0.0;
`}function ge(e,t){let n=k(fe(e,t));return{declarations:`
fn spectrumMagnitude(position: vec2<i32>) -> f32 {
  // Unshifted FFT storage wraps negative frequencies around the array edges.
  let column = u32(position.x + ${e}) % ${e}u;
  let row = u32(position.y + ${t}) % ${t}u;
  let offset = spectrumOffset + (row * ${e}u + column) * 2u;
  return length(vec2<f32>(spectrum[offset], spectrum[offset + 1u]));
}
`,body:`
let radialIndex = index % 128u;
let angularIndex = index / 128u;
let radius = 2.0 * exp(f32(radialIndex) * ${n});
let angle = f32(angularIndex) * ${k(Math.PI/256)};
// Convert isotropic cycles per pixel into the two FFT bin spacings on a rectangular raster.
let position = radius * vec2<f32>(cos(angle), sin(angle)) * vec2<f32>(
  ${k(e/Math.min(e,t))},
  ${k(t/Math.min(e,t))});
let lower = vec2<i32>(floor(position));
let fraction = fract(position);
let upperMagnitude = mix(spectrumMagnitude(lower), spectrumMagnitude(lower + vec2<i32>(1, 0)), fraction.x);
let lowerMagnitude = mix(spectrumMagnitude(lower + vec2<i32>(0, 1)), spectrumMagnitude(lower + vec2<i32>(1)), fraction.x);
let magnitude = mix(upperMagnitude, lowerMagnitude, fraction.y);
// Suppress the low-frequency roll-off and taper the two nonperiodic radial ends before phase
// correlation. The square root compresses spectral dynamic range without changing gain invariance.
let emphasis = radius * radius / (radius * radius + 16.0);
let radialEdge = min(radialIndex, 127u - radialIndex);
let taper = clamp(f32(radialEdge) / ${k(19.2)}, 0.0, 1.0);
logPolar[logPolarOffset + index] = sqrt(max(0.0, magnitude * emphasis)) * (0.5 - 0.5 * cos(3.141592653589793 * taper));
`}}function _e(e,t){let n=fe(e,t),r=Math.log(2)+n/16;return`
let columnShift = polarShift[polarShiftOffset];
let rowShift = polarShift[polarShiftOffset + 1u];
let logScale = -columnShift * ${k(n)};
let rotation = rowShift * ${k(Math.PI/256)};
let valid = finite(logScale) && finite(rotation) && abs(logScale) <= ${k(r)};
polar[polarOffset] = select(missing(), clamp(exp(logScale), ${ue}, 2.0), valid);
polar[polarOffset + 1u] = select(missing(), rotation, valid);
`}function ve(e,t){return`
let scale = polar[polarOffset];
var value = 0.0;
if (finite(scale)) {
  let rotation = getOrientationRotation(polar[polarOffset + 1u], ${e});
  let position = cellPosition(index)${t?` - ${t}.0 * vec2<f32>(polar[polarOffset + 2u], polar[polarOffset + 3u])`:``};
  let source = inverseSimilarity(position, scale, rotation);
${t===1?`  // Final Gaussian pass: outside the raster is the lower contrast endpoint (0), rejected
  // pixels the contrast midpoint (1), matching the packed reference.
  let sampled = sampleMoving(source, 1.0);
  let inside = all(source >= vec2<f32>(0.0)) && all(source <= GRID_SIZE - 1.0);
  value = select(0.0, select(1.0, sampled + 1.0, finite(sampled)), inside);`:`  value = zeroIfMissing(sampleMoving(source, 1.0));`}
}
warped[warpedOffset + index] = value;
`}var ye=`
let first = firstCandidate[firstCandidateOffset + 2u];
let second = secondCandidate[secondCandidateOffset + 2u];
let firstValid = finite(first) && first > 0.0;
let secondValid = finite(second) && second > 0.0;
let chooseSecond = secondValid && (!firstValid || second > first);
let tied = firstValid && secondValid && abs(first - second) <= 0.001 * max(first, second);
let valid = finite(polar[polarOffset]) && (firstValid || secondValid) && !tied;
let baseRotation = polar[polarOffset + 1u];
let oppositeRotation = getOrientationRotation(baseRotation, true);
selected[selectedOffset] = select(missing(), polar[polarOffset], valid);
selected[selectedOffset + 1u] = select(missing(), select(baseRotation, oppositeRotation, chooseSecond), valid);
selected[selectedOffset + 2u] = select(missing(), select(firstCandidate[firstCandidateOffset], secondCandidate[secondCandidateOffset], chooseSecond), valid);
selected[selectedOffset + 3u] = select(missing(), select(firstCandidate[firstCandidateOffset + 1u], secondCandidate[secondCandidateOffset + 1u], chooseSecond), valid);
selected[selectedOffset + 4u] = select(missing(), clamp(select(first, second, chooseSecond), 0.0, 1.0), valid);
selected[selectedOffset + 5u] = select(firstCandidate[firstCandidateOffset + 3u], secondCandidate[secondCandidateOffset + 3u], chooseSecond);
`,be=`
let scale = selected[selectedOffset];
var value = missing();
if (finite(scale)) {
  let shift = vec2<f32>(selected[selectedOffset + 2u], selected[selectedOffset + 3u]);
  value = sampleMoving(inverseSimilarity(cellPosition(index) - shift, scale, selected[selectedOffset + 1u]), 1.0);
}
alignedMoving[alignedMovingOffset + index] = value;
`,xe=`
fn validParameters() -> bool {
  let globalConfidence = parameters[parametersOffset];
  let tileConfidence = parameters[parametersOffset + 1u];
  let overlapFraction = parameters[parametersOffset + 2u];
  return finite(globalConfidence) && globalConfidence >= 0.0 && globalConfidence <= 1.0
    && finite(tileConfidence) && tileConfidence >= 0.0 && tileConfidence <= 1.0
    && finite(overlapFraction) && overlapFraction > 0.0 && overlapFraction <= 1.0;
}
`;function Se(e){return`
let scale = selected[selectedOffset];
let rotation = selected[selectedOffset + 1u];
let shift = vec2<f32>(selected[selectedOffset + 2u], selected[selectedOffset + 3u]);
let peak = selected[selectedOffset + 4u];
let columnVector = vec2<f32>(referenceAffine[referenceAffineOffset], referenceAffine[referenceAffineOffset + 3u]);
let rowVector = vec2<f32>(referenceAffine[referenceAffineOffset + 1u], referenceAffine[referenceAffineOffset + 4u]);
let referenceOrigin = vec2<f32>(referenceAffine[referenceAffineOffset + 2u], referenceAffine[referenceAffineOffset + 5u]);
let matrix = mat2x2<f32>(columnVector, rowVector);
let basis = scale * rotationBasis(rotation);
let scaledCosine = basis.x;
let scaledSine = basis.y;
let outputColumn = matrix * vec2<f32>(scaledCosine, scaledSine);
let outputRow = matrix * vec2<f32>(-scaledSine, scaledCosine);
let center = GRID_CENTER + ${k(e)};
let pixelOrigin = shift + center - rotatePosition(center, scaledCosine, scaledSine);
let origin = referenceOrigin + matrix * pixelOrigin;
let confidenceFloor = parameters[parametersOffset];
let overlapFraction = selected[selectedOffset + 5u] / (GRID_SIZE.x * GRID_SIZE.y);
// Exact sign of the two products of the published f32 coefficients. A sign code of 2
// here means finite, nonzero products whose exponents differ by over 200 bits. Those
// two at-most-48-bit significands cannot cancel, so that result also certifies rank.
let linearDeterminant = orientExact(outputColumn, outputRow, vec2<f32>(0.0));
let valid = validParameters() && finite(peak) && peak >= confidenceFloor
  && overlapFraction >= parameters[parametersOffset + 2u]
  && finite(outputColumn.x) && finite(outputColumn.y) && finite(outputRow.x) && finite(outputRow.y)
  && finite(origin.x) && finite(origin.y) && linearDeterminant != 0;
transform[transformOffset] = select(missing(), scale, valid);
transform[transformOffset + 1u] = select(missing(), rotation, valid);
transform[transformOffset + 2u] = select(missing(), shift.x, valid);
transform[transformOffset + 3u] = select(missing(), shift.y, valid);
affine[affineOffset] = select(missing(), outputColumn.x, valid);
affine[affineOffset + 1u] = select(missing(), outputRow.x, valid);
affine[affineOffset + 2u] = select(missing(), origin.x, valid);
affine[affineOffset + 3u] = select(missing(), outputColumn.y, valid);
affine[affineOffset + 4u] = select(missing(), outputRow.y, valid);
affine[affineOffset + 5u] = select(missing(), origin.y, valid);
confidence[confidenceOffset] = select(missing(), peak, valid);
validity[validityOffset] = u32(valid);
`}function z(e,t,n,r,a,o){let s=i(e,`${n}-shift`,`float32x2`,1),c=i(e,`${n}-peak`,`float32`,1),l=i(e,`${n}-status`,`uint32`,1);return t.push(...new M({id:n,grid:r,reference:a,moving:o,upsampleFactor:8,output:{shift:s,peak:c,status:l}}).getCommandNodes(e)),{shift:s,peak:c}}var Ce=1e-4,B=128,V=6,we=1;function Te(e,t){let n=2*Math.hypot(e-1,t-1),r=e=>1+Math.floor((e-1+n+2)/e);return[r(e),r(t)]}function Ee(e,t,{id:n,width:r,height:a,reference:o,moving:s,phase:c,parameters:l,polar:u,halfTurn:d,seedMultiplier:f=0}){let p=r*a,m=F,[h,g]=f===1?Te(r,a):[2,2],_=h*g,v=i(e,`${n}-candidates`,`float32`,_*4),y=i(e,`${n}-resolved`,`float32`,4),b=[`referenceEnergy`,`movingEnergy`,`crossEnergy`,`support`].map(t=>({name:t,values:i(e,`${n}-${t}`,`float32`,p),sum:i(e,`${n}-${t}-sum`,`float32`,1)})),S=`
fn pairedValues(position: vec2<f32>, displacement: vec2<f32>) -> vec2<f32> {
  if (any(position >= GRID_SIZE)) { return vec2<f32>(missing()); }
  let pixel = vec2<u32>(position);
  let referenceValue = reference[referenceOffset + pixel.y * GRID_WIDTH + pixel.x];
  let shifted = position - displacement;
  ${u?`let rotation = getOrientationRotation(polar[polarOffset + 1u], ${!!d});
  let source = inverseSimilarity(shifted, polar[polarOffset], rotation);`:`let source = shifted;`}
  return vec2<f32>(referenceValue, sampleMoving(source, 1.0));
}`,C=Math.ceil(p/B),w=i(e,`${n}-centered-partials`,`float32`,C*V),T=i(e,`${n}-correlation`,`float32`,1),[D,k,A,M]=b;for(let i=0;i<_;i++){let d=f===1?ke(i%h,Math.floor(i/h)):Ae(i,f),g=[E(`reference`,o),E(`moving`,s),E(`phaseShift`,c.shift),...u?[E(`polar`,u)]:[]],_=j+L(r,a)+R+d+S;t.push(O(e,{id:`${n}-${i}-measure`,operation:m,invocationCount:p,bindings:[...g,...b.map(({name:e,values:t})=>E(e,t,`read_write`))],declarations:_+`
fn pairedDifference(centerValue: vec2<f32>, neighbor: vec2<f32>) -> vec2<f32> {
  if (!finite(neighbor.x) || !finite(neighbor.y)) { return vec2<f32>(0.0); }
  return neighbor - centerValue;
}
`,body:`
var totals = vec3<f32>(0.0);
var paired = 0.0;
let displacement = equivalentShift();
if (finite(displacement.x) && finite(displacement.y)${u?` && finite(polar[polarOffset])`:``}) {
  let position = cellPosition(index);
  let observed = pairedValues(position, displacement);
  if (finite(observed.x) && finite(observed.y)) {
    paired = 1.0;
    let horizontal = pairedDifference(observed, pairedValues(position + vec2<f32>(1.0, 0.0), displacement));
    let vertical = pairedDifference(observed, pairedValues(position + vec2<f32>(0.0, 1.0), displacement));
    totals = vec3<f32>(
      dot(vec2<f32>(horizontal.x, vertical.x), vec2<f32>(horizontal.x, vertical.x)),
      dot(vec2<f32>(horizontal.y, vertical.y), vec2<f32>(horizontal.y, vertical.y)),
      horizontal.x * horizontal.y + vertical.x * vertical.y);
  }
}
referenceEnergy[referenceEnergyOffset + index] = totals.x;
movingEnergy[movingEnergyOffset + index] = totals.y;
crossEnergy[crossEnergyOffset + index] = totals.z;
support[supportOffset + index] = paired;
`}),...b.flatMap(({name:t,values:r,sum:a})=>new x({id:`${n}-${i}-sum-${t}`,input:r,output:a,operation:`sum`}).getCommandNodes(e)),O(e,{id:`${n}-${i}-centered-groups`,operation:m,invocationCount:p,workgroupSize:B,guardIndex:!1,bindings:[...g,E(`referenceEnergy`,D.sum),E(`movingEnergy`,k.sum),E(`support`,M.sum),E(`centeredPartials`,w,`read_write`)],declarations:_+je,body:`
var moments: CenteredMoments;
let paired = support[supportOffset];
let hasGradients = referenceEnergy[referenceEnergyOffset] > 0.0 && movingEnergy[movingEnergyOffset] > 0.0;
if (index < ${p}u && paired > 1.0 && !hasGradients) {
  let observed = pairedValues(cellPosition(index), equivalentShift());
  if (finite(observed.x) && finite(observed.y)) {
    moments = CenteredMoments(1.0, observed, vec2<f32>(0.0), 0.0);
  }
}
${Me}
if (localInvocationIndex == 0u && workgroupIndex < ${C}u) {
  let total = sharedMoments[0];
  let base = centeredPartialsOffset + workgroupIndex * ${V}u;
  centeredPartials[base] = total.count;
  centeredPartials[base + 1u] = total.mean.x;
  centeredPartials[base + 2u] = total.mean.y;
  centeredPartials[base + 3u] = total.energy.x;
  centeredPartials[base + 4u] = total.energy.y;
  centeredPartials[base + 5u] = total.crossEnergy;
}
`}),O(e,{id:`${n}-${i}-correlation`,operation:m,invocationCount:B,workgroupSize:B,guardIndex:!1,bindings:[E(`centeredPartials`,w),...[D,k,A].map(({name:e,sum:t})=>E(e,t)),E(`correlation`,T,`read_write`)],declarations:j+je,body:`
var moments: CenteredMoments;
for (var group = localInvocationIndex; group < ${C}u; group += ${B}u) {
  let base = centeredPartialsOffset + group * ${V}u;
  let partial = CenteredMoments(centeredPartials[base],
    vec2<f32>(centeredPartials[base + 1u], centeredPartials[base + 2u]),
    vec2<f32>(centeredPartials[base + 3u], centeredPartials[base + 4u]), centeredPartials[base + 5u]);
  moments = mergeCenteredMoments(moments, partial);
}
${Me}
if (localInvocationIndex == 0u) {
  let total = sharedMoments[0];
  var score = missing();
  let referenceTotal = referenceEnergy[referenceEnergyOffset];
  let movingTotal = movingEnergy[movingEnergyOffset];
  if (referenceTotal > 0.0 && movingTotal > 0.0) {
    score = clamp(crossEnergy[crossEnergyOffset] / sqrt(referenceTotal) / sqrt(movingTotal), -1.0, 1.0);
  } else if (all(total.energy > vec2<f32>(0.0))) {
    score = clamp(total.crossEnergy / sqrt(total.energy.x) / sqrt(total.energy.y), -1.0, 1.0);
  }
  correlation[correlationOffset] = score;
}
`}),O(e,{id:`${n}-${i}-score`,operation:m,invocationCount:1,bindings:[E(`phaseShift`,c.shift),E(`parameters`,l),...f&&u?[E(`polar`,u)]:[],E(`correlation`,T),E(`support`,M.sum),E(`candidates`,v,`read_write`)],declarations:j+L(r,a)+d,body:`
let paired = support[supportOffset];
let score = select(missing(), correlation[correlationOffset], paired / ${p}.0 >= parameters[parametersOffset + 2u]);
let displacement = equivalentShift();
let base = candidatesOffset + ${i*4}u;
candidates[base] = displacement.x;
candidates[base + 1u] = displacement.y;
candidates[base + 2u] = score;
candidates[base + 3u] = paired;
`}))}return t.push(O(e,{id:`${n}-select-shift`,operation:m,invocationCount:1,bindings:[E(`candidates`,v),E(`peak`,c.peak),E(`resolved`,y,`read_write`)],declarations:j+`
fn positiveScore(candidate: u32) -> f32 {
  let score = candidates[candidatesOffset + candidate * 4u + 2u];
  return select(0.0, score, finite(score) && score > 0.0);
}
`,body:`
${f===1?Oe(_):De}
let selected = candidatesOffset + winner * 4u;
let phasePeak = peak[peakOffset];
let valid = finite(phasePeak) && bestScore > 0.0
  && bestScore - secondScore > ${Ce};
resolved[resolvedOffset] = select(missing(), candidates[selected], valid);
resolved[resolvedOffset + 1u] = select(missing(), candidates[selected + 1u], valid);
resolved[resolvedOffset + 2u] = select(missing(), phasePeak, valid);
resolved[resolvedOffset + 3u] = select(0.0, candidates[selected + 3u], valid);
`})),y}var De=`// The runner-up is the better of the losing pair's winner and the winning pair's loser.
let firstPair = vec2<f32>(positiveScore(0u), positiveScore(1u));
let secondPair = vec2<f32>(positiveScore(2u), positiveScore(3u));
let firstWinner = max(firstPair.x, firstPair.y);
let secondWinner = max(secondPair.x, secondPair.y);
let firstPairWins = firstWinner >= secondWinner;
let bestScore = max(firstWinner, secondWinner);
let winningPairLoser = select(min(secondPair.x, secondPair.y), min(firstPair.x, firstPair.y), firstPairWins);
let secondScore = max(min(firstWinner, secondWinner), winningPairLoser);
let winner = select(
  select(2u, 3u, secondPair.y > secondPair.x),
  select(0u, 1u, firstPair.y > firstPair.x),
  firstPairWins);
`;function Oe(e){return`
var winner = 0u;
var bestScore = 0.0;
var secondScore = 0.0;
for (var candidate = 0u; candidate < ${e}u; candidate++) {
  let score = positiveScore(candidate);
  if (score > bestScore) {
    secondScore = bestScore;
    bestScore = score;
    winner = candidate;
  } else {
    secondScore = max(secondScore, score);
  }
}
`}function ke(e,t){return`
fn equivalentShift() -> vec2<f32> {
  let residual = vec2<f32>(phaseShift[phaseShiftOffset], phaseShift[phaseShiftOffset + 1u]);
  let seed = vec2<f32>(polar[polarOffset + 2u], polar[polarOffset + 3u]);
  let total = seed + residual;
  let basis = abs(rotationBasis(polar[polarOffset + 1u]));
  let reach = GRID_CENTER + polar[polarOffset] *
    (basis.x * GRID_CENTER + basis.y * GRID_CENTER.yx) + ${we}.0;
  // The transformed moving rectangle can intersect the reference only within ±reach.
  // Start at the first period representative at or above the lower projected bound.
  let first = total - GRID_SIZE * floor((total + reach) / GRID_SIZE);
  return first + GRID_SIZE * vec2<f32>(${e}.0, ${t}.0);
}
`}function Ae(e,t){return`
fn equivalentShift() -> vec2<f32> {
  let shift = vec2<f32>(phaseShift[phaseShiftOffset], phaseShift[phaseShiftOffset + 1u]);
  let wrapped = shift + select(GRID_SIZE, -GRID_SIZE, shift > vec2<f32>(0.0));
  return vec2<f32>(${e&1?`wrapped.x`:`shift.x`}, ${e&2?`wrapped.y`:`shift.y`})${t?` + ${t}.0 * vec2<f32>(polar[polarOffset + 2u], polar[polarOffset + 3u])`:``};
}
`}var je=`
struct CenteredMoments {
  count: f32,
  mean: vec2<f32>,
  energy: vec2<f32>,
  crossEnergy: f32,
}
var<workgroup> sharedMoments: array<CenteredMoments, ${B}>;
fn mergeCenteredMoments(first: CenteredMoments, second: CenteredMoments) -> CenteredMoments {
  if (first.count == 0.0) { return second; }
  if (second.count == 0.0) { return first; }
  let count = first.count + second.count;
  let fraction = second.count / count;
  let weight = first.count * fraction;
  let delta = second.mean - first.mean;
  return CenteredMoments(count, first.mean + delta * fraction,
    first.energy + second.energy + delta * delta * weight,
    first.crossEnergy + second.crossEnergy + delta.x * delta.y * weight);
}
`,Me=`
sharedMoments[localInvocationIndex] = moments;
workgroupBarrier();
for (var stride = ${B/2}u; stride > 0u; stride >>= 1u) {
  if (localInvocationIndex < stride) {
    sharedMoments[localInvocationIndex] = mergeCenteredMoments(
      sharedMoments[localInvocationIndex], sharedMoments[localInvocationIndex + stride]);
  }
  workgroupBarrier();
}
`,H=F;function Ne(e,t){let{id:n,grid:r,tile:a,row:o,output:s}=t,c=a.width*a.height,l=L(r.width,r.height)+Pe(a),u=i(e,`${n}-reference-crop`,`float32`,c),d=i(e,`${n}-moving-crop`,`float32`,c),f=i(e,`${n}-reference-extent`,`float32`,2),p=i(e,`${n}-moving-extent`,`float32`,2),m=i(e,`${n}-reference-phase`,`float32`,c),h=i(e,`${n}-moving-phase`,`float32`,c),g=i(e,`${n}-reference-normalized`,`float32`,c),_=i(e,`${n}-moving-normalized`,`float32`,c),v=[O(e,{id:`${n}-crop`,operation:H,invocationCount:c,bindings:[E(`reference`,t.referenceCalibrated),E(`alignedMoving`,t.alignedMoving),E(`globalValidity`,t.globalValidity),E(`referenceTile`,u,`read_write`),E(`movingTile`,d,`read_write`)],declarations:j+l,body:`
let sourceIndex = gridIndex(index);
let valid = globalValidity[globalValidityOffset] != 0u;
referenceTile[referenceTileOffset + index] = select(missing(), reference[referenceOffset + sourceIndex], valid);
movingTile[movingTileOffset + index] = select(missing(), alignedMoving[alignedMovingOffset + sourceIndex], valid);
`}),...new x({id:`${n}-reference-reduce`,input:u,output:f,operation:`extent`}).getCommandNodes(e),...new x({id:`${n}-moving-reduce`,input:d,output:p,operation:`extent`}).getCommandNodes(e),O(e,{id:`${n}-prepare-phase`,operation:H,invocationCount:c,bindings:[E(`referenceTile`,u),E(`movingTile`,d),E(`referenceExtent`,f),E(`movingExtent`,p),E(`referencePhase`,m,`read_write`),E(`movingPhase`,h,`read_write`),E(`referenceNormalized`,g,`read_write`),E(`movingNormalized`,_,`read_write`)],declarations:j+I,body:`
let referenceValue = midpointNormalized(referenceTile[referenceTileOffset + index], referenceExtent[referenceExtentOffset], referenceExtent[referenceExtentOffset + 1u]);
let movingValue = midpointNormalized(movingTile[movingTileOffset + index], movingExtent[movingExtentOffset], movingExtent[movingExtentOffset + 1u]);
referenceNormalized[referenceNormalizedOffset + index] = referenceValue;
movingNormalized[movingNormalizedOffset + index] = movingValue;
referencePhase[referencePhaseOffset + index] = zeroIfMissing(referenceValue);
movingPhase[movingPhaseOffset + index] = zeroIfMissing(movingValue);
`})],y=z(e,v,`${n}-phase`,{...r,width:a.width,height:a.height},m,h),b=Ee(e,v,{id:`${n}-resolve`,width:a.width,height:a.height,reference:g,moving:_,phase:y,parameters:t.parameters}),S=i(e,`${n}-residual-amplitude`,`float32`,c),C=i(e,`${n}-maximum-residual-amplitude`,`float32`,1),w=i(e,`${n}-pair-mask`,`uint32`,c),T=i(e,`${n}-difference`,`float32`,c),D=i(e,`${n}-energy`,`float32`,c),k=i(e,`${n}-paired-cell-count`,`uint32`,1),A=i(e,`${n}-difference-sum`,`float32`,1),M=i(e,`${n}-energy-sum`,`float32`,1),N=[E(`selected`,t.selected),E(`resolved`,b),E(`reference`,t.referenceCalibrated),E(`moving`,t.movingCalibrated)],P=`
let scale = selected[selectedOffset];
let rotation = selected[selectedOffset + 1u];
let globalShift = vec2<f32>(selected[selectedOffset + 2u], selected[selectedOffset + 3u]);
let localShift = vec2<f32>(resolved[resolvedOffset], resolved[resolvedOffset + 1u]);
let localSource = cellPosition(gridIndex(index)) - localShift;
`;return v.push(O(e,{id:`${n}-measure-residual-amplitude`,operation:H,invocationCount:c,bindings:[...N,E(`amplitude`,S,`read_write`)],declarations:j+l+pe,body:P+`
var pairedAmplitude = 0.0;
if (finite(scale) && finite(localShift.x) && finite(localShift.y) && inTile(localSource)) {
  let referenceValue = reference[referenceOffset + gridIndex(index)];
  let movingAmplitude = sampleMoving(inverseSimilarity(localSource - globalShift, scale, rotation), 1.0);
  if (finite(referenceValue) && finite(movingAmplitude)) {
    pairedAmplitude = max(abs(referenceValue), movingAmplitude);
  }
}
amplitude[amplitudeOffset + index] = pairedAmplitude;
`}),...new x({id:`${n}-reduce-residual-amplitude`,input:S,output:C,operation:`max`}).getCommandNodes(e),O(e,{id:`${n}-measure-residual`,operation:H,invocationCount:c,bindings:[...N,E(`maximumAmplitude`,C),E(`pairMask`,w,`read_write`),E(`difference`,T,`read_write`),E(`energy`,D,`read_write`)],declarations:j+l+R,body:P+`
let amplitude = maximumAmplitude[maximumAmplitudeOffset];
var count = 0u;
var differenceValue = 0.0;
var energyValue = 0.0;
// Compare only nonwrapped support within the named tile. Compose the transforms before
// resampling, so the diagnostic sees calibrated values interpolated once.
if (finite(scale) && finite(localShift.x) && finite(localShift.y) && inTile(localSource)) {
  let divisor = select(1.0, amplitude, amplitude > 0.0);
  let sourceValue = reference[referenceOffset + gridIndex(index)] / divisor;
  let movedValue = sampleMoving(inverseSimilarity(localSource - globalShift, scale, rotation), divisor);
  if (finite(sourceValue) && finite(movedValue)) {
    count = 1u;
    differenceValue = abs(sourceValue - movedValue);
    energyValue = abs(sourceValue) + abs(movedValue);
  }
}
pairMask[pairMaskOffset + index] = count;
difference[differenceOffset + index] = differenceValue;
energy[energyOffset + index] = energyValue;
`}),...new x({id:`${n}-sum-overlap`,input:w,output:k,operation:`sum`}).getCommandNodes(e),...new x({id:`${n}-sum-difference`,input:T,output:A,operation:`sum`}).getCommandNodes(e),...new x({id:`${n}-sum-energy`,input:D,output:M,operation:`sum`}).getCommandNodes(e),O(e,{id:`${n}-publish-tile-fit`,operation:H,invocationCount:1,bindings:[E(`resolved`,b),E(`overlap`,k),E(`energySum`,M),E(`parameters`,t.parameters),E(`displacement`,s.displacement,`read_write`),E(`confidence`,s.confidence,`read_write`),E(`validity`,s.validity,`read_write`),E(`pairedCellCount`,s.overlap,`read_write`)],declarations:j,body:`
let phasePeak = resolved[resolvedOffset + 2u];
let support = overlap[overlapOffset];
let valid = finite(phasePeak) && phasePeak >= parameters[parametersOffset + 1u] && energySum[energySumOffset] > 0.0
  && f32(support) / ${c}.0 >= parameters[parametersOffset + 2u];
displacement[displacementOffset + ${o*2}u] = select(missing(), resolved[resolvedOffset], valid);
displacement[displacementOffset + ${o*2+1}u] = select(missing(), resolved[resolvedOffset + 1u], valid);
confidence[confidenceOffset + ${o}u] = select(missing(), clamp(phasePeak, 0.0, 1.0), valid);
validity[validityOffset + ${o}u] = u32(valid);
pairedCellCount[pairedCellCountOffset + ${o}u] = support;
`}),O(e,{id:`${n}-publish-residual-error`,operation:H,invocationCount:1,bindings:[E(`differenceSum`,A),E(`energySum`,M),E(`validity`,s.validity),E(`residualError`,s.residualError,`read_write`)],declarations:j,body:`
let valid = validity[validityOffset + ${o}u] != 0u;
let total = energySum[energySumOffset];
var error = missing();
if (valid) {
  error = clamp(differenceSum[differenceSumOffset] / total, 0.0, 1.0);
}
residualError[residualErrorOffset + ${o}u] = error;
`})),v}function Pe(e){return`
fn gridIndex(index: u32) -> u32 {
  let column = ${e.column}u + index % ${e.width}u;
  let row = ${e.row}u + index / ${e.width}u;
  return row * GRID_WIDTH + column;
}
fn inTile(position: vec2<f32>) -> bool {
  return all(position >= vec2<f32>(${e.column}.0, ${e.row}.0)) &&
    all(position <= vec2<f32>(${e.column+e.width-1}.0, ${e.row+e.height-1}.0));
}
`}var U=6,Fe=Array.from({length:U},(e,t)=>Array.from({length:t+1},(e,n)=>({row:t,column:n}))).flat(),W=Fe.length,G=W+U+1,K={unseeded:0,active:1,converged:2,unsolvable:3,exhausted:4},Ie=`
fn contrastNormalized(value: f32, minimum: f32, maximum: f32) -> f32 {
  if (!finite(value)) { return missing(); }
  // Halving these large operands prevents overflow for a range spanning both signs.
  // At smaller magnitudes subtract first, retaining narrow contrast on a large offset.
  let weight = select(1.0, 0.5, max(abs(minimum), abs(maximum)) >= 1.7014117e38);
  let span = maximum * weight - minimum * weight;
  if (span <= 0.0) { return 0.0; }
  let fraction = (value * weight - minimum * weight) / span;
  return 2.0 * fraction - 1.0;
}
`,Le=`
let scale = state[stateOffset];
let rotation = state[stateOffset + 1u];
let shift = vec2<f32>(state[stateOffset + 2u], state[stateOffset + 3u]) / PIXEL_SPACING;
let source = inverseSimilarity(cellPosition(index) - shift, scale, rotation);
warped[warpedOffset + index] = sampleMoving(source, 1.0);
`,Re=`
override PIXEL_SPACING: f32;

fn readGradientCell(position: vec2<i32>) -> f32 {
  return warped[warpedOffset + u32(position.y) * GRID_WIDTH + u32(position.x)];
}
`,ze=`
let position = cellPosition(index);
let referenceValue = reference[referenceOffset + index];
let warpedValue = warped[warpedOffset + index];
let stencil = getRegistrationGradientStencil(vec2<i32>(position), vec2<i32>(GRID_SIZE));
let start = linearizationOffset + index * 7u;
if (!isFiniteValue(referenceValue) || !isFiniteValue(warpedValue) ||
    !isRegistrationGradientValid(stencil)) {
  for (var word = 0u; word < 7u; word++) {
    linearization[start + word] = 0.0;
  }
  return;
}
let shift = vec2<f32>(state[stateOffset + 2u], state[stateOffset + 3u]) / PIXEL_SPACING;
let gain = state[stateOffset + 4u];
let bias = state[stateOffset + 5u];
let relative = position - GRID_CENTER - shift;
let gradient = -gain * getRegistrationGradient(stencil, 1.0);

// Forward increments act around the translated center. Inverse sampling moves by
// minus the increment, with angular derivative (-row, column) and log-scale
// derivative (column, row). The fitted gain and bias absorb band-wide photometry.
linearization[start] = gradient.x;
linearization[start + 1u] = gradient.y;
linearization[start + 2u] = dot(gradient, vec2<f32>(-relative.y, relative.x));
linearization[start + 3u] = dot(gradient, relative);
linearization[start + 4u] = warpedValue;
linearization[start + 5u] = 1.0;
linearization[start + 6u] = referenceValue - (gain * warpedValue + bias);
`,Be=(e,t)=>`const ${e} = array<u32, ${W}>(${Fe.map(e=>`${e[t]}u`).join(`, `)});`,Ve=Be(`MOMENT_ROW`,`row`)+`
`+Be(`MOMENT_COLUMN`,`column`),He=`
override CELL_COUNT: u32;
override PARTIAL_COUNT: u32;
${Ve}
${ie}
`,Ue=`
let moment = workgroupIndex / PARTIAL_COUNT;
let partialIndex = workgroupIndex % PARTIAL_COUNT;
let cell = partialIndex * 256u + localInvocationIndex;
var partialSum = 0.0;
if (workgroupIndex < PARTIAL_COUNT * ${G}u && cell < CELL_COUNT) {
  let start = linearizationOffset + cell * 7u;
  if (moment < ${W}u) {
    partialSum = linearization[start + MOMENT_ROW[moment]] * linearization[start + MOMENT_COLUMN[moment]];
  } else if (moment < ${G-1}u) {
    partialSum = linearization[start + moment - ${W}u] * linearization[start + 6u];
  } else {
    partialSum = linearization[start + 5u];
  }
}
${te()}
if (workgroupIndex < PARTIAL_COUNT * ${G}u && localInvocationIndex == 0u) {
  partials[partialsOffset + workgroupIndex] = partialSums[0];
}
`,We=`
override PIXEL_SPACING: f32;
override CELL_COUNT: u32;
override RASTER_RADIUS: f32;
override LAST_ROUND: u32;
${C}
${Ve}
${ae(U)}
`;function Ge(e){return`
if (state[stateOffset + 6u] != ${K.active}.0) { return; }
var normalMatrix: array<f32, ${U**2}>;
var update: array<f32, ${U}>;
for (var word = 0u; word < ${W}u; word++) {
  let row = MOMENT_ROW[word];
  let column = MOMENT_COLUMN[word];
  normalMatrix[row * ${U}u + column] = totals[totalsOffset + word];
}
for (var parameter = 0u; parameter < ${U}u; parameter++) {
  update[parameter] = totals[totalsOffset + ${W}u + parameter];
}
let support = totals[totalsOffset + ${G-1}u];
// The final shift validator applies the caller's overlap requirement to the actual
// resampling footprint. Here each gradient needs an additional one-pixel stencil.
let minimumSupport = max(12.0, f32(CELL_COUNT) * parameters[parametersOffset + 2u] * 0.75);
var factorization = factorDenseCholesky_${U}(&normalMatrix, ${U}u, true, 1e-6);
if (support < minimumSupport || factorization.status != 0u ||
    !solveDenseCholesky_${U}(&normalMatrix, &factorization, &update)) {
  state[stateOffset + 6u] = ${K.unsolvable}.0;
  ${e}
  return;
}
let translationStep = vec2<f32>(update[0], update[1]);
let geometricStep = max(length(translationStep), max(abs(update[2]), abs(update[3])) * RASTER_RADIUS);
let damping = min(1.0, 1.5 / max(1.5, geometricStep));
let oldScale = state[stateOffset];
let scale = clamp(oldScale * exp(damping * update[3]),
  ${ue}, 2.0);
state[stateOffset] = scale;
let angleStep = damping * update[2];
let rotation = state[stateOffset + 1u] + angleStep;
let halfTurn = 3.141592653589793f;
let fullTurn = 2.0 * halfTurn;
state[stateOffset + 1u] = rotation - fullTurn * floor((rotation + halfTurn) / fullTurn);
let appliedTranslation = damping * translationStep;
state[stateOffset + 2u] += PIXEL_SPACING * appliedTranslation.x;
state[stateOffset + 3u] += PIXEL_SPACING * appliedTranslation.y;
let oldGain = state[stateOffset + 4u];
let oldBias = state[stateOffset + 5u];
let gain = clamp(oldGain + damping * update[4], 0.125, 8.0);
let bias = clamp(oldBias + damping * update[5], -4.0, 4.0);
state[stateOffset + 4u] = gain;
state[stateOffset + 5u] = bias;
let appliedGeometricStep = max(length(appliedTranslation),
  max(abs(angleStep), abs(log(scale / oldScale))) * RASTER_RADIUS);
if (appliedGeometricStep < 0.01 && max(abs(gain - oldGain), abs(bias - oldBias)) < 0.0001) {
  state[stateOffset + 6u] = ${K.converged}.0;
  ${e}
} else if (LAST_ROUND != 0u) {
  state[stateOffset + 6u] = ${K.exhausted}.0;
  state[stateOffset + 7u] = 1.0;
  ${e}
}

`}var Ke=32;function qe(e,t,n,r,a,o,s,c){let l=F,{width:u,height:d,cellCount:f}=r,p=L(u,d),m=Math.ceil(f/256),h=m*G*256,g=D(e,{id:`${n}-dispatch`,operation:l,shapes:[[f],[h,256],re(G)]}),_=i(e,`${n}-state`,`float32`,8),v=i(e,`${n}-warped`,`float32`,f),y=i(e,`${n}-linearization`,`float32`,f*7),b=i(e,`${n}-partials`,`float32`,m*G),x=i(e,`${n}-totals`,`float32`,G),S=i(e,`${n}-offsets`,`uint32`,G+1);t.push(O(e,{id:`${n}-initialize`,operation:l,invocationCount:1,bindings:[E(`seed`,o),...c?[E(`priorFit`,c)]:[],E(`parameters`,s),E(`state`,_,`read_write`),g.binding],declarations:j+xe+`
override SEED_MULTIPLIER: f32;`,constants:{SEED_MULTIPLIER:a},body:`
var scale = seed[seedOffset];
var rotation = seed[seedOffset + 1u];
var columnShift = seed[seedOffset + 2u] * SEED_MULTIPLIER;
var rowShift = seed[seedOffset + 3u] * SEED_MULTIPLIER;
var previousLimit = 0.0;
${c?`
if (finite(priorFit[priorFitOffset])) {
  scale = priorFit[priorFitOffset];
  rotation = priorFit[priorFitOffset + 1u];
  columnShift = priorFit[priorFitOffset + 2u];
  rowShift = priorFit[priorFitOffset + 3u];
  previousLimit = priorFit[priorFitOffset + 7u];
}
`:``}
let valid = validParameters() && finite(scale) && finite(rotation) &&
  finite(columnShift) && finite(rowShift);
state[stateOffset] = select(missing(), scale, valid);
state[stateOffset + 1u] = rotation;
state[stateOffset + 2u] = columnShift;
state[stateOffset + 3u] = rowShift;
state[stateOffset + 4u] = 1.0;
state[stateOffset + 5u] = 0.0;
state[stateOffset + 6u] = select(${K.unseeded}.0, ${K.active}.0, valid);
state[stateOffset + 7u] = previousLimit;
if (valid) { ${g.armWGSL} }
else { ${g.disarmWGSL} }
`}),O(e,{id:`${n}-partial-offsets`,operation:l,invocationCount:S.length,bindings:[E(`offsets`,S,`read_write`)],declarations:`override PARTIAL_COUNT: u32;`,constants:{PARTIAL_COUNT:m},body:`offsets[offsetsOffset + index] = index * PARTIAL_COUNT;`}));for(let i=0;i<6;i++){let o=`${n}-round-${i}`;t.push(O(e,{id:`${o}-warp`,operation:l,invocationCount:f,...g.getGate(0),bindings:[E(`moving`,r.moving.storage.values),E(`state`,_),E(`warped`,v,`read_write`)],declarations:j+p+R+`
override PIXEL_SPACING: f32;`,constants:{PIXEL_SPACING:a},body:Le}),O(e,{id:`${o}-linearize`,operation:l,invocationCount:f,...g.getGate(0),bindings:[E(`reference`,r.reference.storage.values),E(`warped`,v),E(`state`,_),E(`linearization`,y,`read_write`)],declarations:N+p+Re+P,constants:{PIXEL_SPACING:a},body:ze}),O(e,{id:`${o}-partial-moments`,operation:l,invocationCount:h,workgroupSize:256,guardIndex:!1,...g.getGate(1),bindings:[E(`linearization`,y),E(`partials`,b,`read_write`)],declarations:He,constants:{CELL_COUNT:f,PARTIAL_COUNT:m},body:Ue}),ne(e,{id:`${o}-sum-moments`,operation:l,segmentCount:G,input:b,segmentOffsets:S,output:x,...g.getGate(2)}),O(e,{id:`${o}-update`,operation:l,invocationCount:1,bindings:[E(`state`,_,`read_write`),E(`totals`,x),E(`parameters`,s),g.binding],declarations:We,constants:{PIXEL_SPACING:a,CELL_COUNT:f,RASTER_RADIUS:Math.hypot(u-1,d-1)/2,LAST_ROUND:Number(i===5)},body:Ge(g.disarmWGSL)}))}return _}function Je(e,t,n){return O(e,{id:t,operation:F,invocationCount:1,bindings:[E(`fit`,n.fit),E(`validity`,n.validity),E(`converged`,n.converged,`read_write`),E(`iterationLimitReached`,n.iterationLimitReached,`read_write`)],body:`
let valid = validity[validityOffset] != 0u;
let exhausted = fit[fitOffset + 7u] != 0.0;
let finestConverged = fit[fitOffset + 6u] == ${K.converged}.0;
converged[convergedOffset] = u32(valid && !exhausted && finestConverged);
iterationLimitReached[iterationLimitReachedOffset] = u32(valid && exhausted);
`})}var q=F;function Ye(e,t,n){let{grid:r,output:a}=n,{width:o,height:s}=r,l=o*s,u=L(o,s),d=[],{parameters:f,nodes:p}=c(e,`${t}-parameters`,n.parameters??de()),{parameters:m,nodes:h}=c(e,`${t}-reference-affine`,new Float32Array(r.affine));d.push(...p,...h);let g=T(e,`${t}-reference`,n.reference,r,!0),_=T(e,`${t}-moving`,n.moving,r,!0);d.push(...g.nodes,..._.nodes);let v=g.band.storage.values,y=_.band.storage.values,b={reference:v,moving:y,referenceValidity:g.band.validity,movingValidity:_.band.validity},x=n.maximumPyramidLevels??1,C=x>1?Qe(e,d,t,r,f,b,x):void 0,D=C?.selected??Ze(e,d,t,r,f,b),k=i(e,`${t}-aligned-moving`,`float32`,l);d.push(O(e,{id:`${t}-align-global`,operation:q,invocationCount:l,bindings:[E(`selected`,D),E(`moving`,y),E(`alignedMoving`,k,`read_write`)],declarations:j+u+R,body:be}),O(e,{id:`${t}-publish-global`,operation:q,invocationCount:1,bindings:[E(`selected`,D),E(`referenceAffine`,m),E(`parameters`,f),E(`transform`,a.transform,`read_write`),E(`affine`,a.affine,`read_write`),E(`confidence`,a.confidence,`read_write`),E(`validity`,a.validity,`read_write`)],declarations:j+u+xe+S.replace(w,``),body:Se(r.pixelInterpretation===`area`?.5:0)}),O(e,{id:`${t}-publish-approximation`,operation:q,invocationCount:1,bindings:[E(`validity`,a.validity),E(`approximation`,a.status.approximation,`read_write`)],body:`approximation[approximationOffset] = validity[validityOffset];`}));let{converged:M,iterationLimitReached:N}=a.status;C&&M&&N&&d.push(Je(e,`${t}-publish-refinement-status`,{fit:C.fit,validity:a.validity,converged:M,iterationLimitReached:N}));for(let[i,o]of n.tiles.entries())d.push(...Ne(e,{id:`${t}-tile-${i}`,grid:r,tile:o,row:i,alignedMoving:k,referenceCalibrated:v,movingCalibrated:y,selected:D,parameters:f,globalValidity:a.validity,output:a.tiles}));return d.push(...A(e,{id:`${t}-unresolved`,operation:q,values:a.tiles.validity,count:n.tiles.length,condition:`value == 0u`,output:a.status.unresolvedCount})),d}function J(e,t,n,r,a,o){let{width:s,height:c}=r,l=s*c,u=L(s,c),d=i(e,`${n}-linear-reference`,`float32`,l),f=et(e,t,`${n}-reference`,r,o.reference,o.referenceValidity,d),p=et(e,t,`${n}-moving`,r,o.moving,o.movingValidity),m=z(e,t,`${n}-polar-phase`,tt(128,256),f.logPolar,p.logPolar),h=i(e,`${n}-polar-transform`,`float32`,2);t.push(O(e,{id:`${n}-decode-polar`,operation:q,invocationCount:1,bindings:[E(`polarShift`,m.shift),E(`polar`,h,`read_write`)],declarations:j,body:_e(s,c)}));let[g,_]=[!1,!0].map(i=>Xe(e,t,`${n}-candidate-${Number(i)}`,r,a,f.normalized,d,p.normalized,h,i)),v=i(e,`${n}-selected`,`float32`,6);return t.push(O(e,{id:`${n}-select-orientation`,operation:q,invocationCount:1,bindings:[E(`polar`,h),E(`firstCandidate`,g),E(`secondCandidate`,_),E(`selected`,v,`read_write`)],declarations:j+u,body:ye})),{selected:v,reference:f.normalized,moving:p.normalized}}function Xe(e,t,n,r,a,o,s,c,l,u,d=0){let{width:f,height:p}=r,m=f*p,h=L(f,p),g=i(e,`${n}-warped`,`float32`,m);t.push(O(e,{id:`${n}-warp`,operation:q,invocationCount:m,bindings:[E(`moving`,c),E(`polar`,l),E(`warped`,g,`read_write`)],declarations:j+h+I+R,body:ve(u,d)}));let _=z(e,t,`${n}-phase`,r,s,g);return Ee(e,t,{id:`${n}-resolve`,width:f,height:p,reference:o,moving:c,phase:_,parameters:a,polar:l,halfTurn:u,seedMultiplier:d})}function Ze(e,t,n,r,i,a){let o=J(e,t,n,r,i,a);return $e(e,t,n,r,i,a.reference,a.moving,o.selected)}function Qe(e,t,n,r,a,o,s){let{width:c,height:l}=r,u=c*l,d=i(e,`${n}-pyramid-linear-reference`,`float32`,u),f={width:c,height:l,cellCount:u,reference:v(`reference`,o.reference,o.referenceValidity),moving:v(`moving`,o.moving,o.movingValidity)},p=[f];for(let r=1;r<s;r++){let i=2**r,a=c/i,o=l/i,s=ee(e,`${n}-pyramid-${r}`,q,p[r-1],{width:a,height:o,cellCount:a*o});p.push(s.level),t.push(...s.nodes)}let m=(r,i)=>{let o=p[r],s=J(e,t,`${n}-pyramid-seed-${r}`,tt(o.width,o.height),a,{reference:o.reference.storage.values,moving:o.moving.storage.values});return qe(e,t,`${n}-pyramid-fit-${r}`,o,2**r,s.selected,a,i)},h=m(s-1);for(let e=s-2;e>=0;e--)h=m(e,h);let g=Xe(e,t,`${n}-pyramid-final`,r,a,f.reference.storage.values,d,f.moving.storage.values,h,!1,1),_=i(e,`${n}-pyramid-selected`,`float32`,6);return t.push(O(e,{id:`${n}-pyramid-publish-fit`,operation:q,invocationCount:_.length,bindings:[E(`fit`,h),E(`refined`,g),E(`selected`,_,`read_write`)],body:`
if (index < 2u) {
  selected[selectedOffset + index] = fit[fitOffset + index];
} else {
  selected[selectedOffset + index] = refined[refinedOffset + index - 2u];
}
`})),{selected:_,fit:h};function v(r,a,o){let s=`${n}-pyramid-${r}`,c=i(e,`${s}-extent`,`float32`,2),l=i(e,`${s}-normalized`,`float32`,u);return t.push(...new x({id:`${s}-reduce-extent`,input:a,mask:o,output:c,operation:`extent`}).getCommandNodes(e),O(e,{id:`${s}-normalize`,operation:q,invocationCount:u,bindings:[E(`inputValues`,a),E(`extent`,c),E(`values`,l,`read_write`),...r===`reference`?[E(`linearReference`,d,`read_write`)]:[]],declarations:j+I+Ie,body:`
let value = contrastNormalized(inputValues[inputValuesOffset + index], extent[extentOffset], extent[extentOffset + 1u]);
values[valuesOffset + index] = value;
${r===`reference`?`linearReference[linearReferenceOffset + index] = select(1.0, value + 1.0, finite(value));`:``}
`})),{id:s,format:`float32`,storage:{kind:`buffer`,values:l}}}}function $e(e,t,n,r,a,o,s,c){let{width:l,height:u}=r,d=l*u,f=tt(l/2,u/2),p=d/4,m=i(e,`${n}-coarse-reference-cells`,`float32`,p),h=i(e,`${n}-coarse-moving-cells`,`float32`,p);t.push(O(e,{id:`${n}-downsample`,operation:q,invocationCount:p,bindings:[E(`reference`,o),E(`moving`,s),E(`coarseReference`,m,`read_write`),E(`coarseMoving`,h,`read_write`)],declarations:j+`
fn boxMean(values: vec4<f32>) -> f32 {
  if (!finite(values.x) || !finite(values.y) || !finite(values.z) || !finite(values.w)) { return missing(); }
  return dot(values, vec4<f32>(0.25));
}
`,body:`
let cell = 2u * ((index / ${f.width}u) * ${l}u + index % ${f.width}u);
let first = referenceOffset + cell;
let second = movingOffset + cell;
coarseReference[coarseReferenceOffset + index] = boxMean(vec4<f32>(reference[first], reference[first + 1u],
  reference[first + ${l}u], reference[first + ${l+1}u]));
coarseMoving[coarseMovingOffset + index] = boxMean(vec4<f32>(moving[second], moving[second + 1u],
  moving[second + ${l}u], moving[second + ${l+1}u]));
`}));let g=J(e,t,`${n}-coarse`,f,a,{reference:m,moving:h}),_=i(e,`${n}-refine-linear-reference`,`float32`,d),[v,y]=[g.reference,g.moving].map((r,a)=>{let o=i(e,`${n}-refine-filtered-${a}`,`float32`,d);return t.push(O(e,{id:`${n}-refine-reconstruct-${a}`,operation:q,invocationCount:d,bindings:[E(`moving`,r),E(`filtered`,o,`read_write`),...a===0?[E(`linearReference`,_,`read_write`)]:[]],declarations:j+L(f.width,f.height)+R+I,body:`
let position = vec2<f32>(f32(index % ${l}u), f32(index / ${l}u));
let source = clamp((position - 0.5) * 0.5, vec2<f32>(0.0), GRID_SIZE - 1.0);
let value = sampleMoving(source, 1.0);
filtered[filteredOffset + index] = value;
${a===0?`linearReference[linearReferenceOffset + index] = zeroIfMissing(value);`:``}
`})),o}),b=Xe(e,t,`${n}-refine`,r,a,v,_,y,g.selected,!1,2),x=i(e,`${n}-final-selection`,`float32`,6);return t.push(O(e,{id:`${n}-select-resolution`,operation:q,invocationCount:x.length,bindings:[E(`direct`,c),E(`coarse`,g.selected),E(`refined`,b),E(`parameters`,a),E(`selected`,x,`read_write`)],declarations:j,body:`
let peak = direct[directOffset + 4u];
var value = direct[directOffset + index];
let coarsePeak = coarse[coarseOffset + 4u];
let refinedPeak = refined[refinedOffset + 2u];
let confidenceFloor = parameters[parametersOffset];
if ((!finite(peak) || peak < confidenceFloor)
  && finite(coarsePeak) && coarsePeak >= confidenceFloor
  && finite(refinedPeak) && refinedPeak >= confidenceFloor) {
  if (index < 2u) { value = coarse[coarseOffset + index]; }
  else { value = refined[refinedOffset + index - 2u]; }
}
selected[selectedOffset + index] = value;
`})),x}function et(e,t,n,a,o,s,c){let{width:l,height:u}=a,d=l*u,f=i(e,`${n}-extent`,`float32`,2),p=i(e,`${n}-normalized`,`float32`,d),m=i(e,`${n}-complex`,`float32x2`,d),h=i(e,`${n}-spectrum`,`float32x2`,d),g=i(e,`${n}-log-polar`,`float32`,32768);return t.push(...new x({id:`${n}-reduce-extent`,input:o,mask:s,output:f,operation:`extent`}).getCommandNodes(e),O(e,{id:`${n}-pack-windowed`,operation:q,invocationCount:d,bindings:[E(`cleaned`,o),E(`extentValues`,f),E(`normalized`,p,`read_write`),E(`complexField`,m,`read_write`),...c?[E(`linearReference`,c,`read_write`)]:[]],declarations:j+L(l,u)+I,body:he(!!c)}),...new r({id:`${n}-fft`,input:m,output:h,width:l,height:u}).getCommandNodes(e),O(e,{id:`${n}-resample-log-polar`,operation:q,invocationCount:g.length,bindings:[E(`spectrum`,h),E(`logPolar`,g,`read_write`)],...ge(l,u)})),{normalized:p,logPolar:g}}function tt(e,t){return{width:e,height:t,affine:[1,0,0,0,1,0],pixelInterpretation:`point`}}var nt=[`approximation`,`unresolvedCount`],rt=[`converged`,`iterationLimitReached`],it=[...nt,...rt],at=34028234663852886e22,ot=24,st=20,ct=1+4*st,lt=class{id;estimatedCommandNodeCount;props;constructor(n){let r=a(n,[`id`,`grid`,`reference`,`moving`,`tiles`,`maximumPyramidLevels`,`parameters`,`output`]),i=r.id??`GPURasterSimilarityRegistration`;t(i,Array.isArray(r.grid?.affine),`grid.affine must have six finite values`);let s=_(r.grid),c=g(i,s);for(let e of[`width`,`height`])l(i,`grid.${e}`,s[e],32,512);let u=r.maximumPyramidLevels===void 0?1:r.maximumPyramidLevels,f=Math.min(5,1+Math.log2(Math.min(s.width,s.height)/32));d(i,`maximumPyramidLevels`,u,1,f),e(i,`grid.pixelInterpretation`,s.pixelInterpretation,[`area`,`point`]);let[h,y,,b,x]=s.affine.map(Math.fround);t(i,s.affine.every(e=>Number.isFinite(Math.fround(e)))&&h*x-y*b!==0,`grid.affine must be finite in float32 with a nonsingular linear part`);let S=dt(i,`reference`,r.reference,c),C=dt(i,`moving`,r.moving,c);t(i,Array.isArray(r.tiles),`tiles must be an array of named bounds`),d(i,`tiles.length`,r.tiles.length,1,16);let w=new Set,T=Array.from(r.tiles,(e,n)=>{let r=`tiles[${n}]`;t(i,typeof e==`object`&&!!e,`${r} must be a named tile`);let o=a(e,[`id`,`column`,`row`,`width`,`height`]);return t(i,typeof o.id==`string`&&o.id.trim().length>0&&!w.has(o.id),`${r}.id must be nonempty and unique`),w.add(o.id),l(i,`${r}.width`,o.width,16,s.width),l(i,`${r}.height`,o.height,16,s.height),d(i,`${r}.column`,o.column,0,s.width-o.width),d(i,`${r}.row`,o.row,0,s.height-o.height),o});t(i,!!r.output,`output must contain the global, tile and status views`);let E=a(r.output,[`transform`,`affine`,`confidence`,`validity`,`tiles`,`status`]);t(i,!!E.tiles,`output.tiles must contain the tile result views`),t(i,!!E.status,`output.status must contain approximation and unresolvedCount`);let D={...E,tiles:a(E.tiles,[`displacement`,`confidence`,`residualError`,`overlap`,`validity`]),status:u>1?o(i,E.status,it):o(i,E.status,nt)};for(let[e,t,n,r]of[[`output.transform`,D.transform,`float32x4`,1],[`output.affine`,D.affine,`float32`,6],[`output.confidence`,D.confidence,`float32`,1],[`output.validity`,D.validity,`uint32`,1],[`output.tiles.displacement`,D.tiles.displacement,`float32x2`,T.length],[`output.tiles.confidence`,D.tiles.confidence,`float32`,T.length],[`output.tiles.residualError`,D.tiles.residualError,`float32`,T.length],[`output.tiles.overlap`,D.tiles.overlap,`uint32`,T.length],[`output.tiles.validity`,D.tiles.validity,`uint32`,T.length],[`output.status.approximation`,D.status.approximation,`uint32`,1],[`output.status.unresolvedCount`,D.status.unresolvedCount,`uint32`,1]])X(i,e,t,n,r);let O=[];if(u>1)for(let e of rt){let n=`output.status.${e}`,r=D.status[e];t(i,r!==void 0,`${n} must be a one-row uint32 view for the Gaussian pyramid`),X(i,n,r,`uint32`,1),O.push(r)}r.parameters!==void 0&&X(i,`parameters`,r.parameters,`float32`,3),this.id=i,this.props={...r,grid:s,reference:S,moving:C,tiles:T,output:D};let{inputs:k,outputs:A}=ft(this.props);m(i,A,k),v(i,Object.values(k).filter(e=>e!==void 0),Object.values(A).filter(e=>e!==void 0),[{inputs:[],outputs:[D.transform,D.affine,D.confidence,D.validity]},{inputs:[D.validity],outputs:[D.status.approximation]},{inputs:[D.validity],outputs:O},{inputs:[],outputs:[D.tiles.displacement,D.tiles.confidence,D.tiles.validity,D.tiles.overlap]},{inputs:[D.tiles.validity],outputs:[D.tiles.residualError]},{inputs:[D.tiles.validity],outputs:[D.status.unresolvedCount]}]);let[j,M]=Te(s.width,s.height),N=Array.from({length:u},(e,t)=>{let n=2**t;return ut(s.width/n,s.height/n)}).reduce((e,t)=>e+t,0),P=10+(u-1)*5+N+u*Ke+4+Y(s.width,s.height)+j*M*st,ee=ut(s.width,s.height)+ut(s.width/2,s.height/2)+1+Y(s.width,s.height)+ct;this.estimatedCommandNodeCount=28+(u>1?P:ee)+T.reduce((e,t)=>e+6+24+Y(t.width,t.height)+ct,0),p(i,this.estimatedCommandNodeCount)}getCommandNodes(e){let{props:n,id:r}=this,{inputs:i,outputs:a}=ft(n);s(e,r,{...i,...a});let o=Math.max(n.grid.width*n.grid.height,32768),c=n.maximumPyramidLevels??1;y(e,r,[],{"grid and log-polar complex scratch":o*8,...c>1?{"grid similarity linearization scratch":n.grid.width*n.grid.height*7*Float32Array.BYTES_PER_ELEMENT}:{}}),b(e,r,n.grid.width,n.grid.height);for(let t=1;t<Math.max(2,c);t++){let i=2**t;b(e,r,n.grid.width/i,n.grid.height/i)}b(e,r,128,256);for(let t of n.tiles)b(e,`${r} tile ${t.id}`,t.width,t.height);let l=e.device.limits;return t(r,l.maxStorageBuffersPerShaderStage>=8&&l.maxComputeWorkgroupSizeX>=256&&l.maxComputeInvocationsPerWorkgroup>=256&&l.maxComputeWorkgroupStorageSize>=4096,`grid registration requires 8 storage bindings, 256 threads and 4096 workgroup bytes`),c>1&&t(r,l.maxComputeWorkgroupSizeY>=8&&l.maxComputeWorkgroupStorageSize>=896&&Math.ceil(Math.max(n.grid.width,n.grid.height)/8)<=l.maxComputeWorkgroupsPerDimension,`grid Gaussian pyramid requires 8 threads along Y and a supported raster stencil dispatch`),Ye(e,r,n)}};function ut(e,t){return 16+2*n(e,t).dispatchCountPerEncode+Y(128,256)+2*(Y(e,t)+ct)}function Y(e,t){return ot+3*n(e,t).dispatchCountPerEncode}function X(e,t,n,r,i){f(n,[r],{id:e,contributor:F},t),u(e,t,n,i)}function dt(n,r,i,o){t(n,!!i,`${r} must be a packed float32 raster buffer band`);let s=a(i,[`id`,`format`,`storage`,`validity`,`scale`,`offset`,`noDataValue`]);t(n,typeof s.id==`string`&&s.id.trim().length>0,`${r}.id must be a nonempty band identifier`),e(n,`${r}.format`,s.format,[`float32`]),t(n,s.storage?.kind===`buffer`,`${r}.storage.kind must be buffer`);let c=a(s.storage,[`kind`,`values`]);X(n,`${r}.storage.values`,c.values,`float32`,o),s.validity!==void 0&&X(n,`${r}.validity`,s.validity,`uint32`,o);for(let[e,t]of[[`scale`,s.scale??1],[`offset`,s.offset??0],[`noDataValue`,Number.isNaN(s.noDataValue)?0:s.noDataValue??0]])h(n,`${r}.${e}`,t,-34028234663852886e22,at);return{...s,storage:c}}function ft({reference:e,moving:t,parameters:n,output:r}){return{inputs:{"reference.storage.values":e.storage.values,"reference.validity":e.validity,"moving.storage.values":t.storage.values,"moving.validity":t.validity,parameters:n},outputs:{"output.transform":r.transform,"output.affine":r.affine,"output.confidence":r.confidence,"output.validity":r.validity,"output.tiles.displacement":r.tiles.displacement,"output.tiles.confidence":r.tiles.confidence,"output.tiles.residualError":r.tiles.residualError,"output.tiles.overlap":r.tiles.overlap,"output.tiles.validity":r.tiles.validity,"output.status.approximation":r.status.approximation,"output.status.unresolvedCount":r.status.unresolvedCount,"output.status.converged":r.status.converged,"output.status.iterationLimitReached":r.status.iterationLimitReached}}}var Z=128,pt=Z**2,Q=127/2,$=[{id:`Stable`,column:72,row:24,width:32,height:32},{id:`Shifted`,column:40,row:48,width:32,height:32},{id:`Changed intensity`,column:72,row:80,width:32,height:32}],mt=[[26.234,34.195,3.186,3.295,2.99],[18.743,31.158,1.471,3.053,.417],[-14.161,-3.186,1.749,3.543,1.591],[-15.21,11.564,1.155,1.147,2.194],[27.097,-11.48,1.597,1.842,-2.888],[22.439,31.845,2.805,.98,-.289],[36.199,-33.144,2.779,2.339,1.76],[13.573,-11.467,1.844,1.525,-2.278],[24.24,.356,3.384,2.619,-2.938],[9.933,-13.662,1.9,1.028,2.297],[9.587,-6.856,3.48,2.927,-.75],[-13.224,-16.756,1.784,3.528,-2.26],[-36.557,-34.891,3.102,3.45,-2.681],[-6.706,-29.709,2.116,3.581,-1.637],[19.053,17.989,1.989,1.721,.298],[32.597,-33.337,1.682,2.502,2.96],[-24.23,31.323,.955,1.283,-2.957],[17.914,.269,2.249,3.461,2.462],[12.488,34.846,2.857,3.176,-1.281],[-23.76,-32.541,2.437,2.877,.805],[20.008,3.156,3.021,2.233,-.299],[-8.17,-5.801,3.478,2.583,-2.529],[35.446,25.641,3.443,1.428,.829],[-21.896,26.646,.919,3.565,.75],[5.218,6.475,3.556,3.502,-1.954],[-16.123,11.694,2.907,3.11,-.483],[31.375,30.561,3.624,3.082,-2.614],[22.574,-12.886,1.578,1.926,-.922],[-1.135,4.257,3.209,3.492,-.923],[3.905,20.264,2.731,2.022,-2.579],[34.242,-2.546,1.494,2.869,.381],[27.786,14.543,1.278,2.157,.848]];function ht(e,t,n){let r=Math.floor(t),i=Math.floor(n),a=t-r,o=n-i,s=(t,n)=>t>=0&&t<Z&&n>=0&&n<Z?e[n*Z+t]:0;return(1-o)*((1-a)*s(r,i)+a*s(r+1,i))+o*((1-a)*s(r,i+1)+a*s(r+1,i+1))}function gt(e,t,n,r,i){let a=Math.cos(n)/t,o=Math.sin(n)/t;return Float32Array.from(e,(t,n)=>{let s=n%Z-Q-r,c=Math.floor(n/Z)-Q-i;return ht(e,Q+a*s+o*c,Q-o*s+a*c)})}function _t(e,t){let n=new Float32Array(2*pt);for(let r=0;r<Z;r++)n.set(e.subarray(r*Z,(r+1)*Z),2*r*Z),n.set(t.subarray(r*Z,(r+1)*Z),(2*r+1)*Z);return n}function vt(e,t){let n=(e,n)=>[t/2*(1+e/Z),1-n/Z];return{minimum:n(e.column,e.row+e.height),maximum:n(e.column+e.width,e.row),center:n(e.column+e.width/2,e.row+e.height/2)}}var yt=ce({parameters:le,caption:`Synthetic landmarks rotate 17° and grow 1.25×. Tile colors show residual error after alignment.`,createInputs({world:e}){let t=Float32Array.from({length:pt},(e,t)=>{let n=t%Z-Q,r=Math.floor(t/Z)-Q;return mt.reduce((e,[t,i,a,o,s])=>{let c=r-i,l=n-t+.25*c;return e+s*Math.exp(-((l/a)**2)-(c/o)**2)},0)}),n=t.slice();for(let e of[$[1],$[2]])for(let r=e.row;r<e.row+e.height;r++)for(let i=e.column;i<e.column+e.width;i++){let a=r*Z+i;n[a]=e===$[1]?t[(r-2)*Z+i+2]:t[a]+.42}return{reference:t,moving:gt(n,1.25,17*Math.PI/180,-3,2),bounds:$.map(t=>vt(t,e.width))}},build(e,{reference:t,moving:n,bounds:r}){let i=se({width:Z,height:Z}),a=e.upload(`reference`,`float32`,t),o=e.upload(`moving`,`float32`,n),s=e.allocate(`parameters`,`float32`,3),c=e.allocate(`transform`,`float32x4`,1),l=e.allocate(`confidence`,`float32`,1),u=e.allocate(`tile-displacement`,`float32x2`,$.length),d=e.allocate(`tile-residual-error`,`float32`,$.length),f=e.allocate(`tile-confidence`,`float32`,$.length),p=e.allocate(`tile-overlap`,`uint32`,$.length),m=e.upload(`tile-centers`,`float32x2`,Float32Array.from(r.flatMap(e=>e.center))),h=e.upload(`moving-and-reference`,`float32`,_t(n,t));return e.graph.add(new lt({grid:i,reference:oe(a.view,i,{id:`reference`}),moving:oe(o.view,i,{id:`moving`}),tiles:$,parameters:s.view,output:{transform:c.view,affine:e.allocate(`affine`,`float32`,6).view,confidence:l.view,validity:e.allocate(`validity`,`uint32`,1).view,tiles:{displacement:u.view,confidence:f.view,overlap:p.view,residualError:d.view,validity:e.allocate(`tile-validity`,`uint32`,$.length).view},status:{approximation:e.allocate(`approximation`,`uint32`,1).view,unresolvedCount:e.allocate(`unresolved-count`,`uint32`,1).view}}})),{outputs:{images:h,centers:m,transform:c,confidence:l,displacement:u,tileConfidence:f,overlap:p,residualError:d},update:e=>s.write(de(e))}},async afterRun({inputs:e,outputs:t,upload:n}){let r=await t.transform.buffer.readAsync(),[i,a,o,s]=new Float32Array(r.buffer,r.byteOffset,4);if(!(i>0))return null;let c=gt(e.moving,i,a,o,s);return n(`aligned-display`,`float32`,_t(e.moving,c))},interaction:{kind:`probe`,hint:`probe a tile`,rest:[.5,.05],resolve(e,{inputs:t,outputs:n,peek:r,world:i}){let a=r(n.transform),o=r(n.confidence)?.[0],s=r(n.displacement),c=r(n.residualError),l=r(n.tileConfidence),u=r(n.overlap),d=a?o===void 0||!Number.isFinite(o)?`Global fit unresolved`:`Scale ${a[0].toFixed(2)}× · ${(a[1]*180/Math.PI).toFixed(1)}° · shift (${a[2].toFixed(1)}, ${a[3].toFixed(1)}) px · peak ${o.toFixed(2)}`:`Estimating alignment`;if(e.unitY<.11)return{readout:d,spotlight:null};let f=e.x<i.width/2?e.x+i.width/2:e.x,p=-1,m=1/0;for(let[n,{center:r}]of t.bounds.entries()){let t=Math.hypot((f-r[0])/(i.width/2),e.y-r[1]);t<m&&(p=n,m=t)}let{minimum:h,maximum:g,center:_}=t.bounds[p],v=[{shape:`box`,minimum:h,maximum:g}],y=$[p].id;if(!c||!s||!l||!u)return{glyphs:v,readout:`${y} · ${d}`};if(!Number.isFinite(c[p]))return{glyphs:v,readout:`${y} · unresolved · ${u[p]} paired cells`};let b=s[2*p],x=s[2*p+1],S=Math.hypot(b,x)>=.5;return S&&v.push({shape:`arrow`,from:_,to:[_[0]+b*i.width*2/Z,_[1]-x*4/Z]}),{glyphs:v,readout:`${y} · shift (${b.toFixed(1)}, ${x.toFixed(1)}) px${S?` (arrow ×4)`:``} · peak ${l[p].toFixed(2)} · residual ${c[p].toFixed(2)}`}}},draw:({world:e,outputs:t,extra:n})=>{let r={layer:`raster`,columns:256,rows:Z,ramp:`grey`,range:[-1.4,1.4],smoothing:!0};return[{...r,values:t.images,context:!0},...n?[{...r,values:n,clip:{side:`right`,x:e.width/2}}]:[],{layer:`dots`,positions:t.centers,values:t.residualError,range:[0,.6],radius:13},{layer:`text`,labels:[{text:`Moving`,at:[e.width/4,.96],anchor:`top`,role:`title`},{text:n?`Globally aligned`:`Reference`,at:[3*e.width/4,.96],anchor:`top`,role:`title`}]}]}});export{yt as default};