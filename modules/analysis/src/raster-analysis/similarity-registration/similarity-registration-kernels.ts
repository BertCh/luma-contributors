// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  SIMILARITY_ANGULAR_BINS,
  SIMILARITY_MAXIMUM_SCALE,
  SIMILARITY_MINIMUM_FREQUENCY_RADIUS,
  SIMILARITY_MINIMUM_SCALE,
  SIMILARITY_PHASE_UPSAMPLE_FACTOR,
  SIMILARITY_RADIAL_BINS,
  getSimilarityLogRadiusStep
} from './similarity-registration-parameters';

export const NORMALIZE_WGSL = `
fn midpointNormalized(value: f32, minimum: f32, maximum: f32) -> f32 {
  if (!finite(value)) { return missing(); }
  let amplitude = max(abs(minimum), abs(maximum));
  if (amplitude == 0.0) { return 0.0; }
  return value / amplitude - (minimum / amplitude * 0.5 + maximum / amplitude * 0.5);
}
fn zeroIfMissing(value: f32) -> f32 {
  return select(0.0, value, finite(value));
}
`;

export function getRasterGeometryWGSL(width: number, height: number): string {
  return `
const GRID_WIDTH = ${width}u;
const GRID_HEIGHT = ${height}u;
const GRID_SIZE = vec2<f32>(${width}.0, ${height}.0);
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
`;
}

export const SAMPLE_MOVING_WGSL = getMovingSamplerWGSL(false);
export const SAMPLE_MOVING_AMPLITUDE_WGSL = getMovingSamplerWGSL(true);

function getMovingSamplerWGSL(measureAmplitude: boolean): string {
  const interpolate = measureAmplitude ? 'max' : 'mix';
  return `
fn readMoving(pixel: vec2<u32>, divisor: f32) -> f32 {
  let value = moving[movingOffset + pixel.y * GRID_WIDTH + pixel.x] / divisor;
  return ${measureAmplitude ? 'abs(value)' : 'value'};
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
    top = ${interpolate}(upperLeft, upperRight${measureAmplitude ? '' : ', fraction.x'});
  }
  if (fraction.y == 0.0) { return top; }
  let lowerLeft = readMoving(vec2<u32>(lower.x, upper.y), divisor);
  if (!finite(lowerLeft)) { return missing(); }
  var bottom = lowerLeft;
  if (fraction.x > 0.0) {
    let lowerRight = readMoving(upper, divisor);
    if (!finite(lowerRight)) { return missing(); }
    bottom = ${interpolate}(lowerLeft, lowerRight${measureAmplitude ? '' : ', fraction.x'});
  }
  return ${interpolate}(top, bottom${measureAmplitude ? '' : ', fraction.y'});
}
`;
}

export function getWindowedPackBody(writeLinearReference: boolean): string {
  return `
let value = midpointNormalized(cleaned[cleanedOffset + index], extentValues[extentValuesOffset], extentValues[extentValuesOffset + 1u]);
normalized[normalizedOffset + index] = value;
let numeric = zeroIfMissing(value);
${writeLinearReference ? 'linearReference[linearReferenceOffset + index] = numeric;' : ''}
let radius = length((cellPosition(index) - GRID_CENTER) / GRID_SIZE);
let taper = clamp((radius - 0.26) / 0.24, 0.0, 1.0);
let windowed = numeric * (0.05 + 0.95 * (0.5 + 0.5 * cos(3.141592653589793 * taper)));
complexField[complexFieldOffset + index * 2u] = windowed;
complexField[complexFieldOffset + index * 2u + 1u] = 0.0;
`;
}

export function getLogPolarWGSL(
  width: number,
  height: number
): {declarations: string; body: string} {
  const logStep = getWGSLFloatLiteral(getSimilarityLogRadiusStep(width, height));
  return {
    declarations: `
fn spectrumMagnitude(position: vec2<i32>) -> f32 {
  // Unshifted FFT storage wraps negative frequencies around the array edges.
  let column = u32(position.x + ${width}) % ${width}u;
  let row = u32(position.y + ${height}) % ${height}u;
  let offset = spectrumOffset + (row * ${width}u + column) * 2u;
  return length(vec2<f32>(spectrum[offset], spectrum[offset + 1u]));
}
`,
    body: `
let radialIndex = index % ${SIMILARITY_RADIAL_BINS}u;
let angularIndex = index / ${SIMILARITY_RADIAL_BINS}u;
let radius = ${SIMILARITY_MINIMUM_FREQUENCY_RADIUS}.0 * exp(f32(radialIndex) * ${logStep});
let angle = f32(angularIndex) * ${getWGSLFloatLiteral(Math.PI / SIMILARITY_ANGULAR_BINS)};
// Convert isotropic cycles per pixel into the two FFT bin spacings on a rectangular raster.
let position = radius * vec2<f32>(cos(angle), sin(angle)) * vec2<f32>(
  ${getWGSLFloatLiteral(width / Math.min(width, height))},
  ${getWGSLFloatLiteral(height / Math.min(width, height))});
let lower = vec2<i32>(floor(position));
let fraction = fract(position);
let upperMagnitude = mix(spectrumMagnitude(lower), spectrumMagnitude(lower + vec2<i32>(1, 0)), fraction.x);
let lowerMagnitude = mix(spectrumMagnitude(lower + vec2<i32>(0, 1)), spectrumMagnitude(lower + vec2<i32>(1)), fraction.x);
let magnitude = mix(upperMagnitude, lowerMagnitude, fraction.y);
// Suppress the low-frequency roll-off and taper the two nonperiodic radial ends before phase
// correlation. The square root compresses spectral dynamic range without changing gain invariance.
let emphasis = radius * radius / (radius * radius + 16.0);
let radialEdge = min(radialIndex, ${SIMILARITY_RADIAL_BINS - 1}u - radialIndex);
let taper = clamp(f32(radialEdge) / ${getWGSLFloatLiteral(SIMILARITY_RADIAL_BINS * 0.15)}, 0.0, 1.0);
logPolar[logPolarOffset + index] = sqrt(max(0.0, magnitude * emphasis)) * (0.5 - 0.5 * cos(3.141592653589793 * taper));
`
  };
}

export function getDecodePolarBody(width: number, height: number): string {
  const logStep = getSimilarityLogRadiusStep(width, height);
  const maximumLogScale =
    Math.log(SIMILARITY_MAXIMUM_SCALE) + logStep / (2 * SIMILARITY_PHASE_UPSAMPLE_FACTOR);
  return `
let columnShift = polarShift[polarShiftOffset];
let rowShift = polarShift[polarShiftOffset + 1u];
let logScale = -columnShift * ${getWGSLFloatLiteral(logStep)};
let rotation = rowShift * ${getWGSLFloatLiteral(Math.PI / SIMILARITY_ANGULAR_BINS)};
let valid = finite(logScale) && finite(rotation) && abs(logScale) <= ${getWGSLFloatLiteral(maximumLogScale)};
polar[polarOffset] = select(missing(), clamp(exp(logScale), ${SIMILARITY_MINIMUM_SCALE}, ${SIMILARITY_MAXIMUM_SCALE}.0), valid);
polar[polarOffset + 1u] = select(missing(), rotation, valid);
`;
}

export function getCandidateWarpBody(halfTurn: boolean, seedMultiplier: 0 | 1 | 2): string {
  return `
let scale = polar[polarOffset];
var value = 0.0;
if (finite(scale)) {
  let rotation = getOrientationRotation(polar[polarOffset + 1u], ${halfTurn});
  let position = cellPosition(index)${seedMultiplier ? ` - ${seedMultiplier}.0 * vec2<f32>(polar[polarOffset + 2u], polar[polarOffset + 3u])` : ''};
  let source = inverseSimilarity(position, scale, rotation);
${
  seedMultiplier === 1
    ? `  // Final Gaussian pass: outside the raster is the lower contrast endpoint (0), rejected
  // pixels the contrast midpoint (1), matching the packed reference.
  let sampled = sampleMoving(source, 1.0);
  let inside = all(source >= vec2<f32>(0.0)) && all(source <= GRID_SIZE - 1.0);
  value = select(0.0, select(1.0, sampled + 1.0, finite(sampled)), inside);`
    : '  value = zeroIfMissing(sampleMoving(source, 1.0));'
}
}
warped[warpedOffset + index] = value;
`;
}

export const SELECT_SIMILARITY_BODY = `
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
`;

export const ALIGN_GLOBAL_BODY = `
let scale = selected[selectedOffset];
var value = missing();
if (finite(scale)) {
  let shift = vec2<f32>(selected[selectedOffset + 2u], selected[selectedOffset + 3u]);
  value = sampleMoving(inverseSimilarity(cellPosition(index) - shift, scale, selected[selectedOffset + 1u]), 1.0);
}
alignedMoving[alignedMovingOffset + index] = value;
`;

export const VALIDATE_PARAMETERS_WGSL = `
fn validParameters() -> bool {
  let globalConfidence = parameters[parametersOffset];
  let tileConfidence = parameters[parametersOffset + 1u];
  let overlapFraction = parameters[parametersOffset + 2u];
  return finite(globalConfidence) && globalConfidence >= 0.0 && globalConfidence <= 1.0
    && finite(tileConfidence) && tileConfidence >= 0.0 && tileConfidence <= 1.0
    && finite(overlapFraction) && overlapFraction > 0.0 && overlapFraction <= 1.0;
}
`;

export function getPublishGlobalBody(areaOffset: number): string {
  return `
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
let center = GRID_CENTER + ${getWGSLFloatLiteral(areaOffset)};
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
`;
}
