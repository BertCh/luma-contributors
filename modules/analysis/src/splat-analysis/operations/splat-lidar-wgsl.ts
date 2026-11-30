// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PHILOX_WGSL} from '../../analysis-core/kernels/philox-random';
import type {GPUSplatSimulateLiDAROutput} from './gpu-splat-simulate-lidar';
import {
  SPLAT_LIDAR_PARAMETER_WORD as WORD,
  SPLAT_LIDAR_RIGID_TOLERANCE,
  type GPUSplatLiDARPatternProps
} from './splat-lidar-parameters';

/** Largest reported layer count. Saturation bounds the survey column's useful range. @internal */
export const SPLAT_LIDAR_MAXIMUM_RETURN_COUNT = 255;

const read = (word: number): string => `readParameters(${word}u)`;

const LIDAR_GEOMETRY_WGSL = /* wgsl */ `
const LIDAR_HALF_PI = 1.5707963267948966f;
const LIDAR_CARDINAL_COSINE_SINE = array<vec2f, 4>(
  vec2f(1.0, 0.0), vec2f(0.0, 1.0), vec2f(-1.0, 0.0), vec2f(0.0, -1.0)
);

// Preserve the packed radian layout while recovering exact quarter turns from
// their rounded representations before beam interpolation.
fn getLidarQuarterTurns(radians: f32) -> f32 {
  let magnitude = abs(radians);
  if (magnitude == LIDAR_HALF_PI) { return sign(radians); }
  if (magnitude == 3.141592653589793) { return 2.0 * sign(radians); }
  if (magnitude == 4.71238898038469) { return 3.0 * sign(radians); }
  if (magnitude == 6.283185307179586) { return 4.0 * sign(radians); }
  return radians * 0.6366197723675814;
}

fn getLidarCosineSine(quarterTurns: f32) -> vec2f {
  let quadrant = round(quarterTurns);
  let axis = LIDAR_CARDINAL_COSINE_SINE[u32(i32(quadrant) + 8) & 3u];
  let remainder = quarterTurns - quadrant;
  if (remainder == 0.0) { return axis; }
  let radians = remainder * LIDAR_HALF_PI;
  let cosine = cos(radians);
  let sine = sin(radians);
  return vec2f(axis.x * cosine - axis.y * sine, axis.y * cosine + axis.x * sine);
}

fn isLidarRotation(forward: vec3f, left: vec3f, up: vec3f) -> bool {
  if (!isRayVectorFinite(forward) || !isRayVectorFinite(left) || !isRayVectorFinite(up) ||
      max(max(getRayLargestComponent(forward), getRayLargestComponent(left)),
        getRayLargestComponent(up)) > 2.0) { return false; }
  let tolerance = ${SPLAT_LIDAR_RIGID_TOLERANCE};
  let lengths = vec3f(dot(forward, forward), dot(left, left), dot(up, up));
  let crossTerms = vec3f(dot(forward, left), dot(forward, up), dot(left, up));
  return all(abs(lengths - vec3f(1.0)) <= vec3f(tolerance)) &&
    all(abs(crossTerms) <= vec3f(tolerance)) && dot(cross(forward, left), up) > 0.0;
}

fn isLidarProbability(value: f32) -> bool {
  return isSplatFinite(value) && value >= 0.0 && value <= 1.0;
}

// Squared distance falloff with mantissas kept in a normal range. At zero range the
// proxy has no physical meaning and is zero. Values beyond float32 saturate.
fn getLidarIntensity(base: f32, range: f32, reference: f32) -> f32 {
  if (base < 0x1p-126f || range < 0x1p-126f) { return 0.0; }
  let amplitude = frexp(base);
  let distance = frexp(range);
  let normalization = frexp(reference);
  let ratio = normalization.fract / distance.fract;
  let scaled = frexp(amplitude.fract * ratio * ratio);
  let exponent = amplitude.exp + 2 * (normalization.exp - distance.exp) + scaled.exp;
  if (exponent > 128) { return RAY_FAR; }
  if (exponent < -125) { return 0.0; }
  return ldexp(scaled.fract, exponent);
}

fn isLidarRange(range: f32, minimum: f32, maximum: f32) -> bool {
  return isSplatFinite(range) && range >= minimum && range <= maximum;
}

// Match Raycast's axial-sphere guard. Keep the ordinary FMA position unless the
// rounded distance displaced the point outside its selected sphere's axial support.
fn getLidarAxialPositionCorrection(peak: vec2f, axis: u32, origin: vec3f,
                                  axialDirection: f32, row: u32, supportSigma: f32) -> f32 {
  if (axis >= 3u || peak.y == 0.0) { return 0.0; }
  let scale = readRaySceneScales(row);
  let centre = readRayScenePositions(row);
  let roundedCoordinate = fma(peak.x, axialDirection, origin[axis]);
  return select(0.0, peak.y, all(scale == vec3f(scale.x)) &&
    abs(roundedCoordinate - centre[axis]) > supportSigma * scale.x);
}
`;

/** Emits one sensor ray per scan index, then lets the shared walk normalize the scene ray. @internal */
export function getSplatLiDARRayGeneration(
  shape: GPUSplatLiDARPatternProps,
  noise: boolean
): string {
  const first = read(WORD.patternFirst);
  const second = read(WORD.patternSecond);
  const start = read(WORD.azimuthStart);
  const span = read(WORD.azimuthSpan);
  let pattern: string;
  if (shape.pattern === 'spinning') {
    pattern = /* wgsl */ `
let elevationMinimum = ${first};
let elevationMaximum = ${second};
let azimuthStart = ${start};
let azimuthSpan = ${span};
invalidRay = invalidRay || !isSplatFinite(elevationMinimum) || !isSplatFinite(elevationMaximum) ||
  !isSplatFinite(azimuthStart) || !isSplatFinite(azimuthSpan) ||
  elevationMinimum < -1.5707963267948966 || elevationMaximum > 1.5707963267948966 ||
  elevationMinimum > elevationMaximum || abs(azimuthStart) > 6.283185307179586 ||
  azimuthSpan < 0x1p-126f || azimuthSpan > 6.283185307179586;
if (!invalidRay) {
  let channel = index % ${shape.channelCount}u;
  let step = index / ${shape.channelCount}u;
  let minimumTurn = getLidarQuarterTurns(elevationMinimum);
  let maximumTurn = getLidarQuarterTurns(elevationMaximum);
  let elevation = select(
    fma(f32(channel) / f32(${Math.max(1, shape.channelCount - 1)}u), maximumTurn - minimumTurn, minimumTurn),
    maximumTurn, channel == ${shape.channelCount - 1}u && channel != 0u
  );
  let azimuth = fma(f32(step) / f32(${shape.azimuthStepCount}u),
    getLidarQuarterTurns(azimuthSpan), getLidarQuarterTurns(azimuthStart));
  let elevationAxes = getLidarCosineSine(elevation);
  let azimuthAxes = getLidarCosineSine(azimuth);
  sensorDirection = vec3f(elevationAxes.x * azimuthAxes, elevationAxes.y);
}
`;
  } else if (shape.pattern === 'raster') {
    pattern = /* wgsl */ `
let halfHorizontal = ${first};
let halfVertical = ${second};
invalidRay = invalidRay || !isSplatFinite(halfHorizontal) || !isSplatFinite(halfVertical) ||
  halfHorizontal < 0x1p-126f || halfVertical < 0x1p-126f;
if (!invalidRay) {
  let column = index % ${shape.width}u;
  let row = index / ${shape.width}u;
  let left = 1.0 - (2.0 * (f32(column) + 0.5)) / f32(${shape.width}u);
  let up = 1.0 - (2.0 * (f32(row) + 0.5)) / f32(${shape.height}u);
  sensorDirection = vec3f(1.0, left * halfHorizontal, up * halfVertical);
}
`;
  } else {
    pattern = 'sensorDirection = readDirections(index);';
  }
  // Preserve the supplied ratios before applying the pose. Power-of-two scaling also
  // keeps the rotation safe for very large or all-subnormal direction vectors.
  const rotationInput =
    shape.pattern === 'directions'
      ? 'getRayDirectionRatios(sensorDirection, vec3f(0.0)).vector'
      : 'getSplatUnitVector(sensorDirection)';
  return /* wgsl */ `
let sensorForward = vec3f(${read(0)}, ${read(1)}, ${read(2)});
let sensorLeft = vec3f(${read(4)}, ${read(5)}, ${read(6)});
let sensorUp = vec3f(${read(8)}, ${read(9)}, ${read(10)});
origin = vec3f(${read(12)}, ${read(13)}, ${read(14)});
tMin = ${read(WORD.minimumRange)};
tMax = ${read(WORD.maximumRange)};
let lidarFirstSurfaceOpacity = ${read(WORD.firstSurfaceOpacity)};
let lidarLastMinimumWeight = ${read(WORD.lastMinimumWeight)};
let lidarLayerGap = ${read(WORD.layerGap)};
let lidarLayerMinimumWeight = ${read(WORD.layerMinimumWeight)};
let lidarFalloff = ${read(WORD.rangeFalloff)};
let lidarReferenceRange = ${read(WORD.referenceRange)};
let homogeneous = bitcast<vec4u>(vec4f(${read(3)}, ${read(7)}, ${read(11)}, ${read(15)})) &
  vec4u(0x7fffffffu, 0x7fffffffu, 0x7fffffffu, 0xffffffffu);
invalidRay = !isLidarRotation(sensorForward, sensorLeft, sensorUp) ||
  any(homogeneous != vec4u(0u, 0u, 0u, 0x3f800000u)) ||
  tMin < 0.0 || !isLidarProbability(${read(WORD.minimumAlpha)}) ||
  !isLidarProbability(lidarFirstSurfaceOpacity) || !isLidarProbability(lidarLastMinimumWeight) ||
  !isLidarProbability(lidarLayerMinimumWeight) || !isSplatFinite(lidarLayerGap) || lidarLayerGap < 0.0 ||
  !isSplatFinite(lidarFalloff) || (lidarFalloff != 0.0 && lidarFalloff != 1.0) ||
  !isSplatFinite(lidarReferenceRange) || lidarReferenceRange < 0x1p-126f;
${
  noise
    ? /* wgsl */ `
let lidarNoiseSpread = ${read(WORD.rangeNoise)};
let lidarDropout = ${read(WORD.dropout)};
let lidarSeedLow = ${read(WORD.seedLow)};
let lidarSeedHigh = ${read(WORD.seedHigh)};
invalidRay = invalidRay || !isSplatFinite(lidarNoiseSpread) || lidarNoiseSpread < 0.0 ||
  !isLidarProbability(lidarDropout) || !isSplatFinite(lidarSeedLow) || !isSplatFinite(lidarSeedHigh) ||
  lidarSeedLow < 0.0 || lidarSeedLow > 65535.0 || lidarSeedLow != floor(lidarSeedLow) ||
  lidarSeedHigh < 0.0 || lidarSeedHigh > 65535.0 || lidarSeedHigh != floor(lidarSeedHigh);
`
    : ''
}
var sensorDirection = vec3f(0.0);
var lidarPointGateDirectionLoss = false;
${pattern}
if (!invalidRay && isRayVectorFinite(sensorDirection) && !isRayDirectionZero(sensorDirection)) {
  direction = mat3x3f(sensorForward, sensorLeft, sensorUp) * ${rotationInput};
  ${
    shape.pattern === 'directions'
      ? ''
      : /* wgsl */ `
  // Pre-pose normalization can change an oblique beam's component ratios.
  let nonzeroAxes = u32(sensorDirection.x != 0.0) + u32(sensorDirection.y != 0.0) +
    u32(sensorDirection.z != 0.0);
  lidarPointGateDirectionLoss = tMin == tMax && isSplatFinite(tMin) && nonzeroAxes > 1u;`
  }
} else {
  invalidRay = true;
}
`;
}

/** Supplies return selection and publication to the shared ordered ray walk. @internal */
export function getSplatLiDARHooks(output: GPUSplatSimulateLiDAROutput, noisePurpose?: number) {
  const last = Boolean(output.lastRanges || output.lastPositions || output.lastSourceRows);
  const noise = noisePurpose !== undefined;
  const noiseless = noise ? 'lidarNoiseSpread == 0.0' : 'true';
  const positionCorrection =
    'getLidarAxialPositionCorrection(responsePeak, exactAxis, origin, axialDirection, row, supportSigma)';
  return {
    declarations: LIDAR_GEOMETRY_WGSL + (noise ? PHILOX_WGSL : ''),
    initialize: /* wgsl */ `
var firstFound = false;
var firstRange = 0.0;
var firstPositionCorrection = 0.0;
var firstIntensity = 0.0;
${output.sourceRows ? 'var firstSourceRow = 0xffffffffu;' : ''}
var layerCount = 0u;
var previousLayerPeak = vec2f(0.0);
${last ? 'var lastFound = false; var lastRange = 0.0;' : ''}
${output.lastPositions ? 'var lastPositionCorrection = 0.0;' : ''}
${output.lastSourceRows ? 'var lastSourceRow = 0xffffffffu;' : ''}
truncated = truncated || (!invalidRay && lidarPointGateDirectionLoss);
`,
    visit: /* wgsl */ `
if (!firstFound && weight > 0.0 &&
    rayReachesOpacity(transparencyAfterResponse, lidarFirstSurfaceOpacity)) {
  firstFound = true;
  firstRange = t;
  if (${noiseless}) { firstPositionCorrection = ${positionCorrection}; }
  ${output.sourceRows ? 'firstSourceRow = row;' : ''}
  let normal = getSplatShortestAxis(readRaySceneScales(row), readRaySceneRotations(row));
  let base = readRaySceneOpacity(row) * min(1.0, abs(dot(direction, normal)));
  firstIntensity = base;
  if (lidarFalloff == 1.0) { firstIntensity = getLidarIntensity(base, t, lidarReferenceRange); }
}
if (!rayLess(preciseWeight, vec2f(lidarLayerMinimumWeight, 0.0))) {
  let startsLayer = layerCount == 0u || t - previousLayerPeak.x > lidarLayerGap;
  if (layerCount > 0u && layerCount < ${SPLAT_LIDAR_MAXIMUM_RETURN_COUNT}u) {
    let preciseGap = rayAdd(responsePeak, -previousLayerPeak);
    let preciseStartsLayer = rayLess(vec2f(lidarLayerGap, 0.0), preciseGap);
    truncated = truncated || (startsLayer != preciseStartsLayer);
  }
  if (startsLayer) {
    layerCount = min(layerCount + 1u, ${SPLAT_LIDAR_MAXIMUM_RETURN_COUNT}u);
  }
  previousLayerPeak = responsePeak;
}
${
  last
    ? /* wgsl */ `
if (!rayLess(preciseWeight, vec2f(lidarLastMinimumWeight, 0.0))) {
  lastFound = true;
  lastRange = t;
  ${output.lastPositions ? `if (${noiseless}) { lastPositionCorrection = ${positionCorrection}; }` : ''}
  ${output.lastSourceRows ? 'lastSourceRow = row;' : ''}
}`
    : ''
}
`,
    finish: /* wgsl */ `
var lidarMissingBits = 0x7fc00000u;
let lidarMissing = bitcast<f32>(lidarMissingBits);
var lidarDropped = false;
${
  noise
    ? /* wgsl */ `
if (!invalidRay && (lidarDropout > 0.0 || lidarNoiseSpread > 0.0)) {
  let seed = u32(lidarSeedLow) | (u32(lidarSeedHigh) << 16u);
  let words = philox4x32(vec4u(index, 0u, 0u, 0u), vec2u(seed, ${noisePurpose}u));
  lidarDropped = philoxUnitFloat(words.z) < lidarDropout;
  if (!lidarDropped && lidarNoiseSpread > 0.0) {
    let radius = sqrt(-2.0 * log(philoxOpenUnitFloat(words.x)));
    let angle = 6.283185307179586 * philoxOpenUnitFloat(words.y);
    firstRange = fma(radius * cos(angle), lidarNoiseSpread, firstRange);
    ${last ? 'lastRange = fma(radius * sin(angle), lidarNoiseSpread, lastRange);' : ''}
  }
}
`
    : ''
}
var firstPosition = fma(vec3f(firstRange), direction, origin);
if (firstPositionCorrection != 0.0) {
  firstPosition[exactAxis] = fma(firstPositionCorrection, axialDirection, firstPosition[exactAxis]);
}
let lidarValid = !invalidRay && !lidarDropped && firstFound &&
  isLidarRange(firstRange, tMin, tMax) && isRayVectorFinite(firstPosition);
writeValidity(index, u32(lidarValid));
writeRanges(index, select(lidarMissing, firstRange, lidarValid));
writePositions(index, select(vec3f(lidarMissing), firstPosition, lidarValid));
writeIntensities(index, select(lidarMissing, firstIntensity, lidarValid));
writeReturnCounts(index, select(layerCount, 0u, invalidRay || lidarDropped));
${output.sourceRows ? 'writeSourceRows(index, select(0xffffffffu, firstSourceRow, lidarValid));' : ''}
${
  last
    ? /* wgsl */ `
var lastPosition = fma(vec3f(lastRange), direction, origin);
${
  output.lastPositions
    ? /* wgsl */ `
if (lastPositionCorrection != 0.0) {
  lastPosition[exactAxis] = fma(lastPositionCorrection, axialDirection, lastPosition[exactAxis]);
}`
    : ''
}
let hasLast = !invalidRay && !lidarDropped && lastFound &&
  isLidarRange(lastRange, tMin, tMax) && isRayVectorFinite(lastPosition);
${output.lastRanges ? 'writeLastRanges(index, select(lidarMissing, lastRange, hasLast));' : ''}
${output.lastPositions ? 'writeLastPositions(index, select(vec3f(lidarMissing), lastPosition, hasLast));' : ''}
${output.lastSourceRows ? 'writeLastSourceRows(index, select(0xffffffffu, lastSourceRow, hasLast));' : ''}
`
    : ''
}
`
  };
}
