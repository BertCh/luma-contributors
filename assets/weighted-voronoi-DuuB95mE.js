import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{l as t,s as n}from"./raster-band-utils-CSuUYOxG.js";import{t as r}from"./gpu-histogram-DnBGJTMB.js";import{D as i,I as a,N as o,O as s,_ as c,j as l,v as u,w as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as f}from"./spatial-context-DmS4L1rK.js";import{d as p,n as m,r as h}from"./construction-snapshot-DoJVhTks.js";import{d as g,s as _,t as v,u as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{s as b}from"./distance-field-kernels-Kf4gq57g.js";import{r as x}from"./raster-storage-preflight-7PdhsIKy.js";import{a as S,p as C,t as w}from"./wgsl-common-BKrfDSni.js";import{t as T}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as E}from"./multiplication-rounding-error-wgsl-P721A62W.js";import{t as D}from"./scaled-planar-distance-wgsl-BTfGg91B.js";import{n as O}from"./define-run-CmSjKmXo.js";import{B as k,V as A}from"./pointer-overlay-BrluZLp7.js";import{Vs as j}from"./entry-preview-BpX85BBF.js";import{r as ee,t as te}from"./bands-B1XJ904f.js";var M=4294967295,ne=1024,N=2**28,P=2**24,F=2**14,I=2**40,L=2**80,R=2**70;function z(r,i,a=new Float32Array(10)){let o=`getGPUWeightedVoronoiFieldParameterValues`;t(o,a,10);let s=n(o,r.localOrigin),c=r.mode??`exact`;return e(o,c===`exact`||c===`jump-flood`,`mode must be exact or jump-flood`),a.set(V(o,i,s,c)),a}function B(e,t,n){V(e,t,[t.affine[2],t.affine[5]],n)}function V(t,n,[r,i],a){let[o,s,c,l,u,d]=n.affine,f=Math.fround(o),p=Math.fround(s),m=Math.fround(c-r),h=Math.fround(l),g=Math.fround(u),_=Math.fround(d-i),v=I;e(t,Math.abs(m)+Math.abs(f)*n.width+Math.abs(p)*n.height<=v&&Math.abs(_)+Math.abs(h)*n.width+Math.abs(g)*n.height<=v,`grid.affine must keep absolute local coordinate contributions within ${v}`);let y=o*u-s*l,b=f*g-p*h;e(t,y!==0&&b!==0,`grid.affine axes must be invertible before and after float32 conversion`),e(t,Math.sign(y)===Math.sign(b),`grid.affine determinant must keep its sign after float32 conversion`);let x=[f,p,m,h,g,_];if(a===`exact`)return[...x,0,0,0,0];let S=[g/b,-p/b,-h/b,f/b];return e(t,S.every(e=>Math.abs(e)<=R),`grid.affine inverse axes must be within ±${R}`),[...x,...S]}var H=`
${D}

// Decode subnormals using integer bits; frexp only guarantees its accuracy on zero or normal input.
fn getVoronoiFloatParts(bits: u32) -> PlanarDistanceValue {
  let fractionBits = bits & 0x7fffffu;
  let negative = (bits & 0x80000000u) != 0u;
  let exponent = (bits >> 23u) & 0xffu;
  if (exponent == 0u) {
    let significand = f32(fractionBits);
    return getPlanarDistanceValue(select(significand, -significand, negative), -149i);
  }
  let significand = bitcast<f32>((bits & 0x807fffffu) | 0x3f000000u);
  return PlanarDistanceValue(significand, i32(exponent) - 126i);
}

fn getVoronoiDifference(first: u32, second: u32) -> PlanarDistanceValue {
  return addPlanarDistanceValues(getVoronoiFloatParts(first), getVoronoiFloatParts(second ^ 0x80000000u));
}

fn getVoronoiDistance(cell: vec2<f32>, seedBits: vec2<u32>) -> PlanarDistanceValue {
  let cellBits = bitcast<vec2<u32>>(cell);
  return getPlanarDistanceVectorLength(PlanarDistanceVector(
    getVoronoiDifference(cellBits.x, seedBits.x), getVoronoiDifference(cellBits.y, seedBits.y)
  ));
}

fn getVoronoiBoundDistance(delta: vec2<f32>) -> PlanarDistanceValue {
  let bits = bitcast<vec2<u32>>(delta);
  return getPlanarDistanceVectorLength(PlanarDistanceVector(
    getVoronoiFloatParts(bits.x), getVoronoiFloatParts(bits.y)
  ));
}
`,U=`
${H}

const SCORE_EXPONENT_BIAS = 280i;

// Nonzero quotients have exponents in [-276, 192] for the admitted coordinate and weight ranges.
// Their full 23 fraction bits fit next to a biased nine-bit exponent. Zero sorts before every
// positive score, and NONE sorts after them all. Only the mantissas participate in division.
fn getVoronoiRatioKey(distance: PlanarDistanceValue, weight: PlanarDistanceValue) -> u32 {
  if (distance.significand <= 0.0) { return 0u; }
  let quotient = getPlanarDistanceValue(distance.significand / weight.significand,
    distance.exponent - weight.exponent);
  return (u32(quotient.exponent + SCORE_EXPONENT_BIAS) << 23u) |
    (bitcast<u32>(quotient.significand) & 0x7fffffu);
}

fn getScoreKey(cell: vec2<f32>, seed: Seed) -> u32 {
  return getVoronoiRatioKey(getVoronoiDistance(cell, seed.positionBits),
    getVoronoiFloatParts(seed.weightBits));
}

fn getScoreBoundKeys(nearDelta: vec2<f32>, farDelta: vec2<f32>, weightBits: u32) -> vec2<u32> {
  let nearDistance = getVoronoiBoundDistance(nearDelta);
  let farDistance = getVoronoiBoundDistance(farDelta);
  let relativeMargin = getPlanarDistanceValue(farDistance.significand, farDistance.exponent - 16i);
  // Apply the absolute margin before division so it covers even a flushed subnormal coordinate
  // difference whose quotient would be normal. 0.5 * 2^-123 = 2^-124.
  let margin = addPlanarDistanceValues(relativeMargin, PlanarDistanceValue(0.5, -123i));
  let weight = getVoronoiFloatParts(weightBits);
  return vec2<u32>(
    getVoronoiRatioKey(addPlanarDistanceValues(nearDistance, negatePlanarDistanceValue(margin)), weight),
    getVoronoiRatioKey(addPlanarDistanceValues(farDistance, margin), weight)
  );
}

fn getScoreOutputBits(key: u32) -> u32 {
  if (key == 0u) { return 0u; }
  let exponent = i32(key >> 23u) - SCORE_EXPONENT_BIAS;
  let fractionBits = key & 0x7fffffu;
  var valueBits = 0u;
  if (exponent > 128i) {
    valueBits = 0x7f800000u;
  } else if (exponent >= -125i) {
    valueBits = (u32(exponent + 126i) << 23u) | fractionBits;
  } else if (exponent >= -149i) {
    // Round the full significand to the subnormal bit lattice, ties to even.
    let shift = u32(-125i - exponent);
    let significandBits = 0x800000u | fractionBits;
    let roundedDown = significandBits >> shift;
    let remainder = significandBits & ((1u << shift) - 1u);
    let halfway = 1u << (shift - 1u);
    valueBits = roundedDown + select(0u, 1u, remainder > halfway ||
      (remainder == halfway && (roundedDown & 1u) != 0u));
  }
  return valueBits;
}
`,W=`
${T}
${E}

const VORONOI_CANCELLATION_TOLERANCE = 0.000244140625; // 2^-12.

fn getVoronoiDeltaError(cell: vec2<f32>, position: vec2<f32>, delta: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(
    getAdditionRoundingError(cell.x, -position.x, delta.x),
    getAdditionRoundingError(cell.y, -position.y, delta.y)
  );
}

fn getVoronoiSquareError(delta: f32, deltaError: f32, squared: f32) -> f32 {
  // Expand (delta + deltaError)^2 and recover the rounding of delta^2 separately.
  return getMultiplicationRoundingError(delta, delta, squared) +
    ((2.0 * delta) * deltaError + deltaError * deltaError);
}
`,re=`
${W}

fn getVoronoiBaseDistance(delta: vec2<f32>) -> f32 {
  return dot(delta, delta);
}

fn getVoronoiScore(cell: vec2<f32>, seed: Seed, weight: f32) -> f32 {
  let position = bitcast<vec2<f32>>(seed.positionBits);
  let delta = cell - position;
  let columnSquared = delta.x * delta.x;
  let rowSquared = delta.y * delta.y;
  let squaredDistance = columnSquared + rowSquared;
  let score = squaredDistance - weight;
  if (weight <= 0.0 || abs(score) > squaredDistance * VORONOI_CANCELLATION_TOLERANCE) {
    return score;
  }
  // Here the score subtraction is exact by Sterbenz's lemma. Recover the terms lost in
  // the coordinate differences, squares and sum.
  let deltaError = getVoronoiDeltaError(cell, position, delta);
  let sumError = getAdditionRoundingError(columnSquared, rowSquared, squaredDistance);
  let productError = getVoronoiSquareError(delta.x, deltaError.x, columnSquared) +
    getVoronoiSquareError(delta.y, deltaError.y, rowSquared);
  if (bitcast<u32>(squaredDistance) == bitcast<u32>(weight)) { return sumError + productError; }
  return (score + sumError) + productError;
}
`,ie=`
${H}
${W}

fn getVoronoiBaseDistance(delta: vec2<f32>) -> f32 {
  return convertPlanarDistanceValue(getVoronoiBoundDistance(delta));
}

fn getVoronoiScore(cell: vec2<f32>, seed: Seed, weight: f32) -> f32 {
  let scaledDistance = getVoronoiDistance(cell, seed.positionBits);
  let distance = convertPlanarDistanceValue(scaledDistance);
  let score = distance - weight;
  if (weight <= 0.0 || distance == 0.0 || abs(score) > distance * VORONOI_CANCELLATION_TOLERANCE) {
    return score;
  }
  // Near cancellation use (d^2 - w^2) / (d + w). Scale the inputs by a common power of two
  // before squaring so the dominant squares and their rounding residuals stay in range.
  let position = bitcast<vec2<f32>>(seed.positionBits);
  let delta = cell - position;
  let deltaError = getVoronoiDeltaError(cell, position, delta);
  let scalingExponent = -scaledDistance.exponent;
  let scaledDelta = ldexp(delta, vec2<i32>(scalingExponent));
  let scaledError = ldexp(deltaError, vec2<i32>(scalingExponent));
  let scaledWeight = ldexp(weight, scalingExponent);
  // Subtract the weight square from the larger square first. If they cancel, this
  // preserves the smaller square even when it could never change the rounded norm.
  let columnDominates = abs(scaledDelta.x) >= abs(scaledDelta.y);
  let major = select(scaledDelta.y, scaledDelta.x, columnDominates);
  let minor = select(scaledDelta.x, scaledDelta.y, columnDominates);
  let majorError = select(scaledError.y, scaledError.x, columnDominates);
  let minorError = select(scaledError.x, scaledError.y, columnDominates);
  let majorSquared = major * major;
  let minorSquared = minor * minor;
  let weightSquared = scaledWeight * scaledWeight;
  let difference = majorSquared - weightSquared;
  let numerator = difference + minorSquared;
  let sumError = getAdditionRoundingError(majorSquared, -weightSquared, difference) +
    getAdditionRoundingError(difference, minorSquared, numerator);
  let productError = (getVoronoiSquareError(major, majorError, majorSquared) -
    getMultiplicationRoundingError(scaledWeight, scaledWeight, weightSquared)) +
    getVoronoiSquareError(minor, minorError, minorSquared);
  let quotient = (numerator + (sumError + productError)) / (scaledDistance.significand + scaledWeight);
  return convertPlanarDistanceValue(getPlanarDistanceValue(quotient, scaledDistance.exponent));
}
`;function ae(e){return e===`multiplicative`?U:`
${e===`power`?re:ie}
${S}
${w}

fn getScoreKey(cell: vec2<f32>, seed: Seed) -> u32 {
  let score = getVoronoiScore(cell, seed, bitcast<f32>(seed.weightBits));
  return getOrderedKey(select(score, 0.0, score == 0.0));
}

fn getScoreBoundKeys(nearDelta: vec2<f32>, farDelta: vec2<f32>, weightBits: u32) -> vec2<u32> {
  let weight = bitcast<f32>(weightBits);
  let upperBase = getVoronoiBaseDistance(farDelta);
  let lower = getVoronoiBaseDistance(nearDelta) - weight;
  let upper = upperBase - weight;
  let margin = max((upperBase + abs(weight)) * 0.0000152587890625, 0.000000059604644775390625);
  return vec2<u32>(getOrderedKey(lower - margin), getOrderedKey(upper + margin));
}

fn getScoreOutputBits(key: u32) -> u32 {
  return bitcast<u32>(decodeOrderedKey(key));
}
`}var G=`GPUWeightedVoronoiField`,K=8,q=64;function J(e){return[g(`parameters`,e.parameters),{...g(`seedPositions`,e.seedPositions),type:`u32`},{...g(`seedWeights`,e.seedWeights),type:`u32`}]}function Y({mask:e,output:t}){return[...e?[g(`cellMask`,e)]:[],g(`allocation`,t.allocation,`read_write`),{...g(`distances`,t.distances,`read_write`),type:`u32`},g(`validity`,t.validity,`read_write`)]}function X({grid:e,metric:t}){return`
const WIDTH = ${e.width}u;
const HEIGHT = ${e.height}u;
const NONE = ${M}u;
const CELL_CENTER_SHIFT = ${e.pixelInterpretation===`area`?`0.5`:`0.0`};
const MAXIMUM_COORDINATE = ${y(I)};
const MAXIMUM_WEIGHT = ${y(L)};
${C}
struct Seed { positionBits: vec2<u32>, weightBits: u32 }

fn getCellPosition(cell: vec2<u32>) -> vec2<f32> {
  let position = vec2<f32>(cell) + CELL_CENTER_SHIFT;
  let columnAxis = vec2<f32>(parameters[parametersOffset], parameters[parametersOffset + 3u]);
  let rowAxis = vec2<f32>(parameters[parametersOffset + 1u], parameters[parametersOffset + 4u]);
  let origin = vec2<f32>(parameters[parametersOffset + 2u], parameters[parametersOffset + 5u]);
  return origin + columnAxis * position.x + rowAxis * position.y;
}

fn getSeed(seedIndex: u32) -> Seed {
  let word = seedPositionsOffset + seedIndex * 2u;
  return Seed(vec2<u32>(seedPositions[word], seedPositions[word + 1u]), seedWeights[seedWeightsOffset + seedIndex]);
}

fn isUsableSeed(seed: Seed) -> bool {
  let position = bitcast<vec2<f32>>(seed.positionBits);
  return isFiniteValue(position.x) && isFiniteValue(position.y) &&
    all(abs(position) <= vec2<f32>(MAXIMUM_COORDINATE)) &&
    ${t===`multiplicative`?`seed.weightBits != 0u && seed.weightBits < 0x7f800000u`:`(seed.weightBits & 0x7fffffffu) <= bitcast<u32>(MAXIMUM_WEIGHT)`};
}

${ae(t)}

fn isBetter(score: u32, seedIndex: u32, bestScore: u32, bestIndex: u32) -> bool {
  return score < bestScore || (score == bestScore && seedIndex < bestIndex);
}
`}function Z({mask:e}){return`
fn isIncluded(cellIndex: u32) -> bool {
  return ${e?`cellMask[cellMaskOffset + cellIndex] != 0u`:`true`};
}

fn writeCell(cellIndex: u32, seedIndex: u32, score: u32) {
  allocation[allocationOffset + cellIndex] = seedIndex;
  if (seedIndex == NONE) {
    distances[distancesOffset + cellIndex] = 0x7fc00000u; // Quiet float32 NaN.
    validity[validityOffset + cellIndex] = 0u;
  } else {
    // Store raw bits so publishing a subnormal score requires no f32 arithmetic.
    distances[distancesOffset + cellIndex] = getScoreOutputBits(score);
    validity[validityOffset + cellIndex] = 1u;
  }
}
`}function oe(e,t){let{id:n,grid:r}=t,i=Math.ceil(r.width/K),a=i*Math.ceil(r.height/K),o=t.seedPositions.length,s=Math.ceil(o/q);return _(e,{id:`${n}-exact-tiles`,operation:G,variant:`exact-tiles`,bindings:[...J(t),...Y(t)],invocationCount:a*q,workgroupSize:q,guardIndex:!1,declarations:`
${X(t)}
${Z(t)}
const TILE_SIDE = ${K}u;
const TILE_CELL_COUNT = ${q}u;
const TILE_COLUMNS = ${i}u;
const TILE_COUNT = ${a}u;
const SEED_COUNT = ${o}u;
const SEED_ROUNDS = ${s}u;
var<workgroup> tileBoxes: array<vec4<f32>, TILE_CELL_COUNT>;
var<workgroup> laneUpperBounds: array<u32, TILE_CELL_COUNT>;
var<workgroup> seedLowerBounds: array<u32, SEED_COUNT>;
var<workgroup> candidateIndices: array<u32, SEED_COUNT>;
var<workgroup> tileCandidateCount: atomic<u32>;

fn getScoreBounds(seed: Seed, boxMinimum: vec2<f32>, boxMaximum: vec2<f32>) -> vec2<u32> {
  let position = bitcast<vec2<f32>>(seed.positionBits);
  let nearDelta = max(max(boxMinimum - position, position - boxMaximum), vec2<f32>(0.0));
  let farDelta = max(abs(boxMinimum - position), abs(boxMaximum - position));
  return getScoreBoundKeys(nearDelta, farDelta, seed.weightBits);
}
`,body:`
if (workgroupIndex >= TILE_COUNT) { return; }
let tileOrigin = vec2<u32>(workgroupIndex % TILE_COLUMNS, workgroupIndex / TILE_COLUMNS) * TILE_SIDE;
let cell = tileOrigin + vec2<u32>(localInvocationIndex % TILE_SIDE, localInvocationIndex / TILE_SIDE);
let position = getCellPosition(min(cell, vec2<u32>(WIDTH - 1u, HEIGHT - 1u)));
tileBoxes[localInvocationIndex] = vec4<f32>(position, -position);
if (localInvocationIndex == 0u) { atomicStore(&tileCandidateCount, 0u); }
workgroupBarrier();
for (var stride = TILE_CELL_COUNT / 2u; stride > 0u; stride >>= 1u) {
  if (localInvocationIndex < stride) {
    tileBoxes[localInvocationIndex] = min(tileBoxes[localInvocationIndex], tileBoxes[localInvocationIndex + stride]);
  }
  workgroupBarrier();
}
let box = tileBoxes[0];
var upperBound = NONE;
for (var seedRound = 0u; seedRound < SEED_ROUNDS; seedRound++) {
  let seedIndex = seedRound * TILE_CELL_COUNT + localInvocationIndex;
  if (seedIndex < SEED_COUNT) {
    let seed = getSeed(seedIndex);
    var bounds = vec2<u32>(NONE);
    if (isUsableSeed(seed)) { bounds = getScoreBounds(seed, box.xy, -box.zw); }
    seedLowerBounds[seedIndex] = bounds.x;
    upperBound = min(upperBound, bounds.y);
  }
}
laneUpperBounds[localInvocationIndex] = upperBound;
workgroupBarrier();
for (var stride = TILE_CELL_COUNT / 2u; stride > 0u; stride >>= 1u) {
  if (localInvocationIndex < stride) {
    laneUpperBounds[localInvocationIndex] = min(laneUpperBounds[localInvocationIndex], laneUpperBounds[localInvocationIndex + stride]);
  }
  workgroupBarrier();
}
let bestUpperBound = laneUpperBounds[0];
for (var seedRound = 0u; seedRound < SEED_ROUNDS; seedRound++) {
  let seedIndex = seedRound * TILE_CELL_COUNT + localInvocationIndex;
  if (seedIndex < SEED_COUNT) {
    let lowerBound = seedLowerBounds[seedIndex];
    if (lowerBound < NONE && lowerBound <= bestUpperBound) {
      let slot = atomicAdd(&tileCandidateCount, 1u);
      candidateIndices[slot] = seedIndex;
    }
  }
}
workgroupBarrier();
if (cell.x >= WIDTH || cell.y >= HEIGHT) { return; }
let cellIndex = cell.y * WIDTH + cell.x;
var bestIndex = NONE;
var bestScore = NONE;
if (isIncluded(cellIndex)) {
  let candidateCount = atomicLoad(&tileCandidateCount);
  for (var candidate = 0u; candidate < candidateCount; candidate++) {
    let seedIndex = candidateIndices[candidate];
    let score = getScoreKey(position, getSeed(seedIndex));
    if (isBetter(score, seedIndex, bestScore, bestIndex)) {
      bestIndex = seedIndex;
      bestScore = score;
    }
  }
}
writeCell(cellIndex, bestIndex, bestScore);
`})}function se(e,t,n){let{id:r,grid:i}=t,a=i.width*i.height,o=t.seedPositions.length,s=G,c=p(e,`${r}-anchor-scores`,`uint32`,a),l=p(e,`${r}-anchor-nominations`,`uint32x2`,o),u=p(e,`${r}-first-field`,`uint32`,a),d=p(e,`${r}-second-field`,`uint32`,a),f=X(t),m=J(t),h=[...[c,u].map(t=>v(e,{id:`${t.buffer.id}-clear`,operation:s,view:t,type:`u32`,value:`${M}u`})),_(e,{id:`${r}-nominate-anchors`,operation:s,variant:`nominate-anchors`,bindings:[...m,g(`anchorScores`,c,`atomic`),g(`anchorNominations`,l,`read_write`)],invocationCount:o,declarations:f,body:`
let nomination = anchorNominationsOffset + index * 2u;
let seed = getSeed(index);
if (!isUsableSeed(seed)) {
  anchorNominations[nomination] = NONE;
  return;
}
let delta = bitcast<vec2<f32>>(seed.positionBits) - vec2<f32>(parameters[parametersOffset + 2u], parameters[parametersOffset + 5u]);
let inverseColumn = vec2<f32>(parameters[parametersOffset + 6u], parameters[parametersOffset + 7u]);
let inverseRow = vec2<f32>(parameters[parametersOffset + 8u], parameters[parametersOffset + 9u]);
let gridPosition = vec2<f32>(dot(inverseColumn, delta), dot(inverseRow, delta)) - CELL_CENTER_SHIFT;
let clamped = clamp(gridPosition, vec2<f32>(0.0), vec2<f32>(f32(WIDTH - 1u), f32(HEIGHT - 1u)));
let cell = vec2<u32>(floor(clamped + 0.5));
let cellIndex = cell.y * WIDTH + cell.x;
let scoreKey = getScoreKey(getCellPosition(cell), seed);
anchorNominations[nomination] = cellIndex;
anchorNominations[nomination + 1u] = scoreKey;
atomicMin(&anchorScores[anchorScoresOffset + cellIndex], scoreKey);
`}),_(e,{id:`${r}-select-anchors`,operation:s,variant:`select-anchors`,bindings:[g(`anchorScores`,c),g(`anchorNominations`,l),g(`seedField`,u,`atomic`)],invocationCount:o,body:`
let nomination = anchorNominationsOffset + index * 2u;
let anchor = anchorNominations[nomination];
if (anchor == ${M}u) { return; }
if (anchorScores[anchorScoresOffset + anchor] == anchorNominations[nomination + 1u]) {
  atomicMin(&seedField[seedFieldOffset + anchor], index);
}
`})],y=u;for(let[t,i]of n.entries()){let n=y===u?d:u;h.push(_(e,{id:`${r}-jump-flood-${t}`,operation:s,variant:`jump-flood-step`,bindings:[...m,g(`sourceField`,y),g(`destinationField`,n,`read_write`)],invocationCount:a,declarations:f+`override JUMP_STEP: u32;`,constants:{JUMP_STEP:i},body:`
let cell = vec2<u32>(index % WIDTH, index / WIDTH);
let position = getCellPosition(cell);
var bestIndex = NONE;
var bestScore = NONE;
for (var rowOffset = -1; rowOffset <= 1; rowOffset++) {
  for (var columnOffset = -1; columnOffset <= 1; columnOffset++) {
    let neighbor = vec2<i32>(cell) + vec2<i32>(columnOffset, rowOffset) * i32(JUMP_STEP);
    if (any(neighbor < vec2<i32>(0)) || neighbor.x >= i32(WIDTH) || neighbor.y >= i32(HEIGHT)) { continue; }
    let neighborIndex = u32(neighbor.y) * WIDTH + u32(neighbor.x);
    let seedIndex = sourceField[sourceFieldOffset + neighborIndex];
    if (seedIndex == NONE) { continue; }
    let score = getScoreKey(position, getSeed(seedIndex));
    if (isBetter(score, seedIndex, bestScore, bestIndex)) {
      bestIndex = seedIndex;
      bestScore = score;
    }
  }
}
destinationField[destinationFieldOffset + index] = bestIndex;
`})),y=n}return h.push(_(e,{id:`${r}-finalize-jump-flood`,operation:s,variant:`finalize-jump-flood`,bindings:[...m,g(`sourceField`,y),...Y(t)],invocationCount:a,declarations:f+Z(t),body:`
let seedIndex = sourceField[sourceFieldOffset + index];
if (seedIndex == NONE || !isIncluded(index)) {
  writeCell(index, NONE, NONE);
  return;
}
let cell = vec2<u32>(index % WIDTH, index / WIDTH);
writeCell(index, seedIndex, getScoreKey(getCellPosition(cell), getSeed(seedIndex)));
`})),h}var ce=2,le=5,ue=class{id;metric;mode;cellCount;seedCount;estimatedCommandNodeCount;props;jumpSteps;views;histogram;constructor(t){let n=m(t,[`id`,`grid`,`metric`,`mode`,`parameters`,`seedPositions`,`seedWeights`,`mask`,`output`,`spatialContext`,`cellSizeMode`]),i=n.id??`weighted-voronoi`;this.id=i,e(i,typeof n.grid==`object`&&n.grid!==null,`grid must be a raster metadata object`),e(i,typeof n.output==`object`&&n.output!==null,`output must be a raster result object`);let p=m(n.grid,[`width`,`height`,`affine`,`pixelInterpretation`]),g=p.affine;e(i,Array.isArray(g)&&g.length===6,`grid.affine must be an array of six finite values`);let _=Object.freeze([...g]);e(i,_.every(Number.isFinite),`grid.affine must be an array of six finite values`);let v=Object.freeze({...p,affine:_}),y=m(n.output,[`allocation`,`distances`,`validity`,`cellCount`,`status`]);e(i,typeof y.status==`object`&&y.status!==null,`output.status must provide one uint32 approximation row`);let x=h(i,y.status,[`approximation`]),S=Object.freeze({...y,status:x}),{parameters:C,seedPositions:w,seedWeights:T,mask:E}=n;this.metric=n.metric??`additive`,this.mode=n.mode??`exact`;let D=f(i,n.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`});e(i,(n.cellSizeMode??`uniform`)===`uniform`,`cellSizeMode must be uniform`),e(i,[`additive`,`multiplicative`,`power`].includes(this.metric),`metric must be additive, multiplicative or power`),e(i,this.mode===`exact`||this.mode===`jump-flood`,`mode must be exact or jump-flood`),c(i,`grid.width`,v.width,1,F),c(i,`grid.height`,v.height,1,F),e(i,v.pixelInterpretation===`area`||v.pixelInterpretation===`point`,`grid.pixelInterpretation must be area or point`),this.cellCount=v.width*v.height,s(i,`grid cell count`,this.cellCount,P),B(i,v,this.mode),l(C,[`float32`],`${i} parameters`),e(i,C.length>=10,`parameters must contain at least 10 values`),l(w,[`float32x2`],`${i} seedPositions`),this.seedCount=w.length,c(i,`seedPositions.length`,this.seedCount,1,ne),this.mode===`exact`&&s(i,`grid cell count times seedPositions.length`,this.cellCount*this.seedCount,N);for(let[e,t,n,r]of[[`seedWeights`,T,`float32`,this.seedCount],[`output.allocation`,S.allocation,`uint32`,this.cellCount],[`output.distances`,S.distances,`float32`,this.cellCount],[`output.validity`,S.validity,`uint32`,this.cellCount],[`output.cellCount`,S.cellCount,`uint32`,this.seedCount],[`output.status.approximation`,x.approximation,`uint32`,1],...E?[[`mask`,E,`uint32`,this.cellCount]]:[]])o(i,e,t,r),l(t,[n],`${i} ${e}`);let O={parameters:C,seedPositions:w,seedWeights:T,mask:E},k={"output.allocation":S.allocation,"output.distances":S.distances,"output.validity":S.validity,"output.cellCount":S.cellCount,"output.status.approximation":x.approximation};d(i,k,O);let A=Object.values(k).map(a);e(i,new Set(A).size===A.length,`output views must use separate buffers`),this.views=[...Object.values(O),...Object.values(k)],this.props=Object.freeze({...n,id:i,grid:v,spatialContext:D,output:S,metric:this.metric,mode:this.mode}),this.jumpSteps=this.mode===`jump-flood`?b(v,0):[];let j=this.mode===`exact`?1:le+this.jumpSteps.length;this.estimatedCommandNodeCount=j+1+ce,u(i,this.estimatedCommandNodeCount),this.histogram=new r({id:`${i}-cell-count`,input:S.allocation,output:S.cellCount,domain:[0,this.seedCount]})}getCommandNodes(e){let{id:t,props:n,mode:r}=this;return i(t,e,this.views),x(e,t,this.views,r===`jump-flood`?{"jump-flood cell plane":this.cellCount*4,"seed anchor nominations":this.seedCount*8}:{}),[...r===`exact`?[oe(e,n)]:se(e,n,this.jumpSteps),...this.histogram.getCommandNodes(e),v(e,{id:`${t}-approximation`,operation:G,view:n.output.status.approximation,type:`u32`,value:r===`exact`?`0u`:`1u`})]}},Q=[`additive`,`multiplicative`,`power`],$=[.78,.48],de=.24,fe=O({parameters:j,rebuildOn:[`metric`],buildCache:Q.length,caption:`Color shows the winning seed. The cutout excludes cells from allocation.`,createInputs({world:e}){let t=ee(e,Math.min(72,Math.max(8,Math.round(56*e.width)))),{columns:n,rows:r,cellCount:i}=t,a=[0,0,e.width,e.height],o=k(n,r,a,$[0]*e.width,1-$[1]),s=Float32Array.of(...A(n,r,a,o.column,o.row),.24*e.width,.52),c=Uint32Array.from({length:i},(e,t)=>{let i=(t%n+.5)/n,a=(Math.floor(t/n)+.5)/r;return Number(((i-.48)/.1)**2+((a-.69)/.16)**2>1)});return{...t,bounds:a,positions:s,mask:c,seedCell:o.index}},build(e,t,n){let{cellCount:r,grid:i}=t,a=t.positions.length/2,o=e.upload(`positions`,`float32x2`,t.positions),s=e.allocate(`weights`,`float32`,a),c=e.allocate(`allocation`,`uint32`,r),l=e.allocate(`cell-count`,`uint32`,a);return e.graph.add(new ue({grid:i,metric:Q[n.metric],seedPositions:o.view,seedWeights:s.view,parameters:e.upload(`parameters`,`float32`,z({},i)).view,mask:e.upload(`mask`,`uint32`,t.mask).view,output:{allocation:c.view,distances:e.allocate(`distances`,`float32`,r).view,validity:e.allocate(`validity`,`uint32`,r).view,cellCount:l.view,status:{approximation:e.allocate(`approximation`,`uint32`,1).view}}})),{outputs:{positions:o,allocation:c,counts:l},update({seedWeights:e}){o.write(t.positions),s.write(Float32Array.of(e,de))}}},interaction:{kind:`drag`,hint:`move weighted seed`,rest:$,resolve(e,{inputs:t,outputs:n,peek:r}){let{columns:i,rows:a,bounds:o}=t,s=k(i,a,o,e.x,e.y),c=A(i,a,o,s.column,s.row),l=s.index!==t.seedCell;l&&(t.seedCell=s.index,t.positions.set(c));let u=r(n.counts)?.[0];return{rerun:l,glyphs:[{shape:`crosshair`,at:c}],readout:u===void 0?`Allocating cells`:`Seed 0 · ${u} cells`}}},draw:({inputs:e,outputs:t,theme:n})=>[te(e,t.allocation,{ramp:`categorical`}),{layer:`dots`,context:!0,positions:t.positions,radius:5,color:[...n.ink,1]}]});export{fe as default};