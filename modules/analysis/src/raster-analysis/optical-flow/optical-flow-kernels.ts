// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Per-channel Welford reduction. First pass has one 64-pixel tile per workgroup. */
export const RAFT_MOMENT_WORKGROUP_SIZE = 64;

/** This frame-state word is cleared during reset and read as an integer rounding barrier. */
export const RAFT_FRAME_ROUNDING_ZERO_INDEX = 3;

export const RAFT_ROUNDING_WGSL = /* wgsl */ `
fn getRaftRoundedValue(value: f32, runtimeZero: u32) -> f32 {
  // Zero read from storage preserves the rounded bits and blocks float reassociation.
  return bitcast<f32>(bitcast<u32>(value) ^ runtimeZero);
}
`;

export const RAFT_INSTANCE_MOMENTS = /* wgsl */ `
var<workgroup> sharedMoments: array<vec3<f32>, ${RAFT_MOMENT_WORKGROUP_SIZE}>;

fn mergeMoments(left: vec3<f32>, right: vec3<f32>) -> vec3<f32> {
  if (left.z == 0.0) { return right; }
  if (right.z == 0.0) { return left; }
  let count = left.z + right.z;
  let delta = right.x - left.x;
  let rightFraction = right.z / count;
  // Store each group's contribution to the full channel variance. Scale the
  // difference before squaring to keep the accumulated terms in variance units.
  let scaledDelta = delta * sqrt((left.z / f32(PIXELS)) * rightFraction);
  return vec3<f32>(
    left.x + delta * rightFraction,
    left.y + right.y + scaledDelta * scaledDelta,
    count
  );
}

fn reduceMoments(moments: vec3<f32>, lane: u32) {
  sharedMoments[lane] = moments;
  workgroupBarrier();
  for (var step = ${RAFT_MOMENT_WORKGROUP_SIZE / 2}u; step > 0u; step /= 2u) {
    if (lane < step) {
      sharedMoments[lane] = mergeMoments(sharedMoments[lane], sharedMoments[lane + step]);
    }
    workgroupBarrier();
  }
}
`;

export const RAFT_INSTANCE_PARTIAL_BODY = /* wgsl */ `
if (workgroupIndex >= INVOCATION_COUNT / ${RAFT_MOMENT_WORKGROUP_SIZE}u) { return; }
let channel = workgroupIndex % CHANNELS;
let pixel = workgroupIndex / CHANNELS * ${RAFT_MOMENT_WORKGROUP_SIZE}u + localInvocationIndex;
var moments = vec3<f32>(0.0);
if (pixel < PIXELS) {
  // Every tile uses the same channel anchor so the merge retains small offsets.
  let anchor = source[sourceOffset + channel];
  moments = vec3<f32>(source[sourceOffset + pixel * CHANNELS + channel] - anchor, 0.0, 1.0);
}
reduceMoments(moments, localInvocationIndex);
if (localInvocationIndex == 0u) {
  let start = destinationOffset + workgroupIndex * 3u;
  destination[start] = sharedMoments[0].x;
  destination[start + 1u] = sharedMoments[0].y;
  destination[start + 2u] = sharedMoments[0].z;
}
`;

export const RAFT_INSTANCE_MERGE_BODY = /* wgsl */ `
if (workgroupIndex >= INVOCATION_COUNT / ${RAFT_MOMENT_WORKGROUP_SIZE}u) { return; }
let channel = workgroupIndex;
var moments = vec3<f32>(0.0);
// The image-area cap bounds this cooperative loop to four tile summaries per lane.
for (var tile = localInvocationIndex; tile < TILES; tile += ${RAFT_MOMENT_WORKGROUP_SIZE}u) {
  let start = sourceOffset + (tile * CHANNELS + channel) * 3u;
  moments = mergeMoments(moments, vec3<f32>(source[start], source[start + 1u], source[start + 2u]));
}
reduceMoments(moments, localInvocationIndex);
if (localInvocationIndex == 0u) {
  let result = sharedMoments[0];
  destination[destinationOffset + channel * 2u] = result.x;
  destination[destinationOffset + channel * 2u + 1u] = inverseSqrt(result.y + 0.00001);
}
`;

export const RAFT_CORRELATION_POOL_DECLARATIONS = /* wgsl */ `
override LEVEL_WIDTH: u32;
override LEVEL_HEIGHT: u32;
override SOURCE_WIDTH: u32;
override SOURCE_HEIGHT: u32;

${RAFT_ROUNDING_WGSL}
`;

export const RAFT_CORRELATION_POOL_BODY = /* wgsl */ `
let targetPixel = index % (LEVEL_WIDTH * LEVEL_HEIGHT);
let queryPixel = index / (LEVEL_WIDTH * LEVEL_HEIGHT);
let sourceIndex =
  sourceVolumeOffset + (queryPixel * SOURCE_HEIGHT + 2u * (targetPixel / LEVEL_WIDTH)) * SOURCE_WIDTH +
  2u * (targetPixel % LEVEL_WIDTH);
let runtimeZero = frameState[frameStateOffset + ${RAFT_FRAME_ROUNDING_ZERO_INDEX}u];
// Round each scaled term before summing. Factoring out 0.25 can overflow the sum.
destination[destinationOffset + index] =
  getRaftRoundedValue(0.25 * sourceVolume[sourceIndex], runtimeZero) +
  getRaftRoundedValue(0.25 * sourceVolume[sourceIndex + 1u], runtimeZero) +
  getRaftRoundedValue(0.25 * sourceVolume[sourceIndex + SOURCE_WIDTH], runtimeZero) +
  getRaftRoundedValue(0.25 * sourceVolume[sourceIndex + SOURCE_WIDTH + 1u], runtimeZero);
`;

export const RAFT_CORRELATION_LOOKUP_DECLARATIONS = /* wgsl */ `
override LEVEL_ZERO_WIDTH: u32;
override LEVEL_ZERO_HEIGHT: u32;

fn readCorrelation(level: u32, row: u32, coords: vec2<i32>, size: vec2<u32>) -> f32 {
  if (any(coords < vec2<i32>(0)) || any(coords >= vec2<i32>(size))) { return 0.0; }
  let source = (row * size.y + u32(coords.y)) * size.x + u32(coords.x);
  switch level {
    case 0u: { return levelZero[levelZeroOffset + source]; }
    case 1u: { return levelOne[levelOneOffset + source]; }
    case 2u: { return levelTwo[levelTwoOffset + source]; }
    default: { return levelThree[levelThreeOffset + source]; }
  }
}
`;

export const RAFT_CORRELATION_LOOKUP_BODY = /* wgsl */ `
let queryPixel = index / 196u;
let feature = index % 196u;
let level = feature / 49u;
// Torchvision stacks meshgrid(di, dj) as (x, y). The y offset varies fastest.
let delta = vec2<f32>(f32((feature % 49u) / 7u) - 3.0, f32(feature % 7u) - 3.0);
let size = vec2<u32>(LEVEL_ZERO_WIDTH >> level, LEVEL_ZERO_HEIGHT >> level);
let coordinate = coordinatesOffset + queryPixel * 2u;
let center = vec2<f32>(coordinates[coordinate], coordinates[coordinate + 1u]) / f32(1u << level);
let sample = center + delta;
var result = 0.0;
// Zero padding still permits partial contributions within one cell of an edge.
if (!isFiniteValue(sample.x) || !isFiniteValue(sample.y)) {
  result = getQuietNaN();
} else if (all(sample > vec2<f32>(-1.0)) && all(sample < vec2<f32>(size))) {
  let lower = vec2<i32>(floor(sample));
  let fraction = fract(sample);
  let top = mix(
    readCorrelation(level, queryPixel, lower, size),
    readCorrelation(level, queryPixel, lower + vec2<i32>(1, 0), size), fraction.x);
  let bottom = mix(
    readCorrelation(level, queryPixel, lower + vec2<i32>(0, 1), size),
    readCorrelation(level, queryPixel, lower + vec2<i32>(1, 1), size), fraction.x);
  result = mix(top, bottom, fraction.y);
}
destination[destinationOffset + index] = result;
`;

export const RAFT_UPSAMPLE_BODY = /* wgsl */ `
let column = index % WIDTH;
let row = index / WIDTH;
var result = vec2<f32>(getQuietNaN());
if (atomicLoad(&frameState[frameStateOffset]) == 0u) {
  // Interpolation aligns the corner pixel centers even when output and input scales differ.
  let coordinate = vec2<f32>(f32(column) * f32(LOW_WIDTH - 1u) / f32(WIDTH - 1u),
                             f32(row) * f32(LOW_HEIGHT - 1u) / f32(HEIGHT - 1u));
  let lower = vec2<u32>(floor(coordinate));
  let upper = min(lower + vec2<u32>(1u), vec2<u32>(LOW_WIDTH - 1u, LOW_HEIGHT - 1u));
  let fraction = fract(coordinate);
  let top = mix(readFlow(lower.x, lower.y), readFlow(upper.x, lower.y), fraction.x);
  let bottom = mix(readFlow(lower.x, upper.y), readFlow(upper.x, upper.y), fraction.x);
  result = mix(top, bottom, fraction.y) * 8.0;
}
let valid = isFiniteValue(result.x) && isFiniteValue(result.y);
`;
