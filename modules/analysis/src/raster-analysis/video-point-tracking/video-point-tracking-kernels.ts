// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_QUIET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  BOOTS_TAPIR_HIGH_CHANNELS,
  BOOTS_TAPIR_STATE_WIDTH
} from './video-point-tracking-parameters';

export const BOOTS_TAPIR_WORKGROUP_SIZE = 64;

/** PyTorch's tanh GELU with its float32 tails evaluated directly. */
export const BOOTS_TAPIR_GELU_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn activateBootsTapirGelu(value: f32) -> f32 {
  if (!isFiniteValue(value)) { return value; }
  // The inner tanh rounds to +/-1 by |value| = 8. Bound its argument so a
  // backend's exponential implementation cannot overflow on mixer activations.
  let bounded = clamp(value, -8.0, 8.0);
  let argument = 0.7978845608 * bounded * (1.0 + 0.044715 * bounded * bounded);
  if (value >= 8.0) { return value; }
  if (value <= -8.0) { return 0.0; }
  return 0.5 * value * (1.0 + tanh(argument));
}
`;

export const PREPARE_VIDEO_WGSL = (hasMask: boolean) => `
let start = videoOffset + index * 3u;
let color = vec3<f32>(video[start], video[start + 1u], video[start + 2u]);
let valid = isFiniteValue(color.x) && isFiniteValue(color.y) && isFiniteValue(color.z) &&
  all(abs(color) <= vec3<f32>(1.0)) ${hasMask ? '&& mask[maskOffset + index] != 0u' : ''};
if (!valid) { atomicOr(&frameState[frameStateOffset], 1u); }
let result = select(vec3<f32>(0.0), color, valid);
let outputStart = destinationOffset + index * 3u;
destination[outputStart] = result.x;
destination[outputStart + 1u] = result.y;
destination[outputStart + 2u] = result.z;
`;

export function prepareQueriesWGSL(width: number, height: number, frameCount: number): string {
  return `
let start = queriesOffset + index * 3u;
let frame = queries[start];
let y = queries[start + 1u];
let x = queries[start + 2u];
let valid = isFiniteValue(frame) && frame == floor(frame) &&
  frame >= 0.0 && frame < ${frameCount}.0 &&
  isFiniteValue(x) && x >= 0.0 && x < ${width}.0 &&
  isFiniteValue(y) && y >= 0.0 && y < ${height}.0;
let outputStart = destinationOffset + index * 4u;
destination[outputStart] = select(0.0, frame, valid);
destination[outputStart + 1u] = select(0.5, x, valid);
destination[outputStart + 2u] = select(0.5, y, valid);
destination[outputStart + 3u] = select(0.0, 1.0, valid);
`;
}

/** Reads packed NCHW features. Query interpolation clamps; correlation lookups use zeros. */
export function featureSamplingWGSL(width: number, height: number, channels: number): string {
  return /* wgsl */ `
const FEATURE_SIZE = vec2<i32>(${width}, ${height});

fn readFeature(plane: u32, point: vec2<i32>) -> f32 {
  if (any(point < vec2<i32>(0)) || any(point >= FEATURE_SIZE)) { return 0.0; }
  return source[sourceOffset + (plane * ${height}u + u32(point.y)) * ${width}u + u32(point.x)];
}

fn interpolateFeature(frame: u32, channel: u32, point: vec2<f32>) -> f32 {
  if (!isFiniteValue(point.x) || !isFiniteValue(point.y) ||
      any(point <= vec2<f32>(-1.0)) || any(point >= vec2<f32>(FEATURE_SIZE))) { return 0.0; }
  let plane = frame * ${channels}u + channel;
  let corner = vec2<i32>(floor(point));
  let fraction = fract(point);
  let upper = mix(readFeature(plane, corner), readFeature(plane, corner + vec2<i32>(1, 0)), fraction.x);
  let lower = mix(readFeature(plane, corner + vec2<i32>(0, 1)),
    readFeature(plane, corner + vec2<i32>(1, 1)), fraction.x);
  return mix(upper, lower, fraction.y);
}
`;
}

export function queryFeaturesWGSL(
  width: number,
  height: number,
  channels: number,
  videoWidth: number,
  videoHeight: number
): string {
  return `
let query = preparedQueriesOffset + (index / ${channels}u) * 4u;
let frame = u32(preparedQueries[query]);
let point = vec2<f32>(preparedQueries[query + 1u], preparedQueries[query + 2u]);
let coordinate = point * vec2<f32>(${width}.0 / ${videoWidth}.0, ${height}.0 / ${videoHeight}.0) - 0.5;
let clamped = clamp(coordinate, vec2<f32>(0.0), vec2<f32>(FEATURE_SIZE - vec2<i32>(1)));
destination[destinationOffset + index] = interpolateFeature(frame, index % ${channels}u, clamped);
`;
}

/**
 * Three 7 by 7 neighborhoods, indexed y-major. Rectangular grids extend the
 * square PyTorch model by scaling coordinates independently along each axis.
 */
export function localCorrelationWGSL(
  width: number,
  height: number,
  channels: number,
  frameCount: number,
  videoWidth: number,
  videoHeight: number,
  level: number,
  recurrent: boolean
): string {
  const descriptorOffset = level === 0 ? 4 : 4 + BOOTS_TAPIR_HIGH_CHANNELS;
  const templateRow = recurrent
    ? `row * ${BOOTS_TAPIR_STATE_WIDTH}u + ${descriptorOffset}u`
    : `(row / ${frameCount}u) * ${channels}u`;
  return `
let row = index / 49u;
let frame = row % ${frameCount}u;
let patchIndex = index % 49u;
let previous = stateOffset + row * ${recurrent ? BOOTS_TAPIR_STATE_WIDTH : 4}u;
let point = vec2<f32>(state[previous], state[previous + 1u]);
let offset = vec2<f32>(f32(patchIndex % 7u), f32(patchIndex / 7u)) - 3.0;
let coordinate = point * vec2<f32>(${width}.0 / ${videoWidth}.0, ${height}.0 / ${videoHeight}.0)
  - 0.5 + offset;
let descriptor = descriptorsOffset + ${templateRow};
var cost = 0.0;
// A fixed 128- or 256-channel feature vector, independent of clip/query shape.
for (var channel = 0u; channel < ${channels}u; channel++) {
  cost = fma(interpolateFeature(frame, channel, coordinate), descriptors[descriptor + channel], cost);
}
destination[destinationOffset + index] = cost;
`;
}

/** Fixed tree for one tile of heatmap entries, or for the (at most 64) tile winners. */
export function heatmapPeakWGSL(
  spatialCount: number,
  merge: boolean
): {
  declarations: string;
  body: string;
} {
  const lanes = BOOTS_TAPIR_WORKGROUP_SIZE;
  const tileCount = Math.ceil(spatialCount / lanes);
  return {
    declarations: /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
var<workgroup> indices: array<u32, ${lanes}>;
var<workgroup> scores: array<f32, ${lanes}>;
fn chooseRight(leftIndex: u32, leftScore: f32, rightIndex: u32, rightScore: f32) -> bool {
  if (rightIndex == 0xffffffffu) { return false; }
  if (leftIndex == 0xffffffffu) { return true; }
  let leftFinite = isFiniteValue(leftScore);
  let rightFinite = isFiniteValue(rightScore);
  if (leftFinite != rightFinite) { return !rightFinite; }
  if (!leftFinite || leftScore == rightScore) { return rightIndex < leftIndex; }
  return rightScore > leftScore;
}
`,
    body: /* wgsl */ `
let groupCount = INVOCATION_COUNT / ${lanes}u;
if (workgroupIndex >= groupCount) { return; }
let lane = localInvocationIndex;
let row = ${merge ? 'workgroupIndex' : `workgroupIndex / ${tileCount}u`};
var pixel = 0xffffffffu;
${
  merge
    ? `
if (lane < ${tileCount}u) {
  pixel = partials[partialsOffset + row * ${tileCount}u + lane];
}`
    : `
let candidate = (workgroupIndex % ${tileCount}u) * ${lanes}u + lane;
if (candidate < ${spatialCount}u) { pixel = candidate; }`
}
var score = 0.0;
if (pixel != 0xffffffffu) { score = scoresIn[scoresInOffset + row * ${spatialCount}u + pixel]; }
indices[lane] = pixel;
scores[lane] = score;
workgroupBarrier();
for (var span = ${lanes / 2}u; span > 0u; span /= 2u) {
  if (lane < span && chooseRight(indices[lane], scores[lane], indices[lane + span], scores[lane + span])) {
    indices[lane] = indices[lane + span];
    scores[lane] = scores[lane + span];
  }
  workgroupBarrier();
}
if (lane == 0u) { destination[destinationOffset + workgroupIndex] = indices[0]; }
`
  };
}

export function initializeTrajectoriesWGSL(
  width: number,
  height: number,
  frameCount: number,
  videoWidth: number,
  videoHeight: number
): string {
  return /* wgsl */ `
let winner = peaks[peaksOffset + index];
let probabilityStart = probabilitiesOffset + index * ${width * height}u;
let peakProbability = probabilities[probabilityStart + winner];
var position = vec2<f32>(getQuietNaN());
if (isFiniteValue(peakProbability)) {
  let peak = vec2<i32>(i32(winner % ${width}u), i32(winner / ${width}u));
  var weightedPosition = vec2<f32>(0.0);
  var mass = 0.0;
  // The strict radius-five disk contains at most 69 pixels and always includes the peak.
  for (var deltaY = -4; deltaY <= 4; deltaY++) {
    for (var deltaX = -4; deltaX <= 4; deltaX++) {
      let pixel = peak + vec2<i32>(deltaX, deltaY);
      if (deltaX * deltaX + deltaY * deltaY < 25 && all(pixel >= vec2<i32>(0)) &&
          all(pixel < vec2<i32>(${width}, ${height}))) {
        let weight = probabilities[probabilityStart + u32(pixel.y) * ${width}u + u32(pixel.x)];
        weightedPosition += (vec2<f32>(pixel) + 0.5) * weight;
        mass += weight;
      }
    }
  }
  position = (weightedPosition / max(mass, 1e-12)) *
    vec2<f32>(${videoWidth}.0 / ${width}.0, ${videoHeight}.0 / ${height}.0);
  let query = preparedQueriesOffset + index / ${frameCount}u * 4u;
  if (u32(preparedQueries[query]) == index % ${frameCount}u) {
    position = vec2<f32>(preparedQueries[query + 1u], preparedQueries[query + 2u]);
  }
}
let outputStart = destinationOffset + index * 4u;
destination[outputStart] = position.x;
destination[outputStart + 1u] = position.y;
destination[outputStart + 2u] = logits[logitsOffset + index * 2u];
destination[outputStart + 3u] = logits[logitsOffset + index * 2u + 1u];
`;
}

export const PUBLISH_TRACKING_DECLARATIONS = `
${IS_FINITE_VALUE_WGSL}
${GET_QUIET_NAN_WGSL}
`;

export const PUBLISH_TRACKING_WGSL = (frameCount: number, divisor: number) => `
let row = resultOffset + index * 4u;
let values = vec4<f32>(result[row], result[row + 1u], result[row + 2u], result[row + 3u]) / ${divisor}.0;
let valid = frameState[frameStateOffset] == 0u &&
  preparedQueries[preparedQueriesOffset + index / ${frameCount}u * 4u + 3u] == 1.0 &&
  isFiniteValue(values.x) && isFiniteValue(values.y) && isFiniteValue(values.z) && isFiniteValue(values.w);
let published = select(vec4<f32>(getQuietNaN()), values, valid);
positions[positionsOffset + index * 2u] = published.x;
positions[positionsOffset + index * 2u + 1u] = published.y;
occlusion[occlusionOffset + index] = published.z;
expectedDistance[expectedDistanceOffset + index] = published.w;
validity[validityOffset + index] = select(0u, 1u, valid);
if (!valid) { atomicAnd(&complete[completeOffset], 0u); }
`;
