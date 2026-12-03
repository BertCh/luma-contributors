// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {DEPTH_BICUBIC_WGSL} from '../monocular-depth/monocular-depth-kernels';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';

export function getMultiviewPositionKernel(
  width: number,
  height: number,
  channels: number,
  positionGridSize: number
) {
  const position =
    width === positionGridSize && height === positionGridSize
      ? 'source[sourceOffset + token * CHANNELS + channel]'
      : `sampleBicubic((vec2f(f32(patchIndex % ${width}u), f32(patchIndex / ${width}u)) + vec2f(0.5)) *
        vec2f(${positionGridSize}.0 / (${width}.0 + 0.1), ${positionGridSize}.0 / (${height}.0 + 0.1)) - vec2f(0.5),
        vec2u(${positionGridSize}u), CHANNELS, channel, sourceOffset + CHANNELS)`;
  return {
    declarations: DEPTH_BICUBIC_WGSL,
    body: `
const CHANNELS = ${channels}u;
let channel = index % CHANNELS;
let row = index / CHANNELS;
let token = row % ${width * height + 1}u;
let viewIndex = row / ${width * height + 1}u;
if (token == 0u) {
  destination[destinationOffset + index] = classToken[classTokenOffset + channel] + source[sourceOffset + channel];
  return;
}
let patchIndex = token - 1u;
let patchValue = patches[patchesOffset + (viewIndex * CHANNELS + channel) * ${width * height}u + patchIndex];
destination[destinationOffset + index] = patchValue + ${position};`
  };
}

export function getMultiviewReferenceMetricsBody(views: number, tokens: number, channels: number) {
  return `
let base = sourceOffset + index * ${tokens * channels}u;
let start = destinationOffset + index * 3u;
destination[start] = 0.0;
destination[start + 1u] = 0.0;
destination[start + 2u] = 0.0;
var squared = 0.0;
var sum = 0.0;
for (var channel = 0u; channel < ${channels}u; channel++) {
  let value = source[base + channel];
  squared += value * value;
  sum += value;
}
// Zero direction and accumulation overflow both make the scene unusable.
if (!(squared > 0.0) || !finite(squared) || !finite(sum)) {
  atomicOr(&invalid[invalidOffset], 1u);
  return;
}
let magnitude = sqrt(squared);
var similarities = 0.0;
for (var other = 0u; other < ${views}u; other++) {
  if (other == index) { continue; }
  let otherBase = sourceOffset + other * ${tokens * channels}u;
  var dotProduct = 0.0;
  var otherSquared = 0.0;
  for (var channel = 0u; channel < ${channels}u; channel++) {
    let value = source[otherBase + channel];
    dotProduct += value * source[base + channel];
    otherSquared += value * value;
  }
  let divisor = magnitude * sqrt(otherSquared);
  if (!(divisor > 0.0) || !finite(divisor) || !finite(dotProduct)) {
    atomicOr(&invalid[invalidOffset], 1u);
    return;
  }
  similarities += dotProduct / divisor;
}
var variance = 0.0;
let mean = sum / (magnitude * ${channels}.0);
for (var channel = 0u; channel < ${channels}u; channel++) {
  let centered = source[base + channel] / magnitude - mean;
  variance += centered * centered;
}
if (!finite(similarities) || !finite(variance)) {
  atomicOr(&invalid[invalidOffset], 1u);
  return;
}
destination[start] = similarities / ${views - 1}.0;
destination[start + 1u] = magnitude;
destination[start + 2u] = variance / ${channels - 1}.0;`;
}

export function getMultiviewReferenceSelectionBody(views: number) {
  return `
var minimum = vec3f(3.402823466e+38);
var maximum = -minimum;
for (var viewIndex = 0u; viewIndex < ${views}u; viewIndex++) {
  let start = sourceOffset + viewIndex * 3u;
  let metrics = vec3f(source[start], source[start + 1u], source[start + 2u]);
  minimum = min(minimum, metrics);
  maximum = max(maximum, metrics);
}
var best = 4.0;
var reference = 0u;
for (var viewIndex = 0u; viewIndex < ${views}u; viewIndex++) {
  let start = sourceOffset + viewIndex * 3u;
  let metrics = vec3f(source[start], source[start + 1u], source[start + 2u]);
  let score = dot(abs((metrics - minimum) / (maximum - minimum + vec3f(1e-8)) - vec3f(0.5)), vec3f(1.0));
  if (!finite(score)) {
    atomicOr(&invalid[invalidOffset], 1u);
    break;
  }
  if (score < best) {
    best = score;
    reference = viewIndex;
  }
}
destination[destinationOffset] = reference;`;
}

export function getMultiviewRotaryBody(
  patchWidth: number,
  tokensPerView: number,
  headWidth: number,
  sequenceLength: number,
  global: boolean
) {
  // Each axis occupies one half of the head and rotates split-half pairs within that axis.
  const axisWidth = headWidth / 2;
  const pairCount = headWidth / 4;
  return `
let channel = index % ${headWidth}u;
let token = (index / ${headWidth}u) % ${sequenceLength}u % ${tokensPerView}u;
if (token == 0u) {
  destination[destinationOffset + index] = source[sourceOffset + index];
  return;
}
let axisChannel = channel % ${axisWidth}u;
let first = axisChannel < ${pairCount}u;
let partner = select(index - ${pairCount}u, index + ${pairCount}u, first);
let spatial = channel < ${axisWidth}u;
let coordinate = ${global ? '1.0' : `1.0 + f32(select((token - 1u) % ${patchWidth}u, (token - 1u) / ${patchWidth}u, spatial))`};
let angle = coordinate * pow(100.0, -f32(axisChannel % ${pairCount}u) / ${pairCount}.0);
let value = source[sourceOffset + index];
let other = source[sourceOffset + partner];
destination[destinationOffset + index] = value * cos(angle) + select(other, -other, first) * sin(angle);`;
}

export function getMultiviewUvBody(
  width: number,
  height: number,
  channels: number,
  aspect: number
) {
  const diagonal = Math.hypot(aspect, 1);
  return `
let planeSize = ${width * height}u;
let channel = (index / planeSize) % ${channels}u;
let pixel = index % planeSize;
let x = f32(pixel % ${width}u);
let y = f32(pixel / ${width}u);
let horizontal = (2.0 * x + 1.0 - ${width}.0) / ${width}.0 * ${aspect / diagonal};
let vertical = (2.0 * y + 1.0 - ${height}.0) / ${height}.0 * ${1 / diagonal};
let axisChannel = channel % ${channels / 2}u;
let coordinate = select(vertical, horizontal, channel < ${channels / 2}u);
let angle = coordinate * pow(100.0, -f32(axisChannel % ${channels / 4}u) / ${channels / 4}.0);
let encoding = select(cos(angle), sin(angle), axisChannel < ${channels / 4}u);
destination[destinationOffset + index] = source[sourceOffset + index] + 0.1 * encoding;`;
}

/** Per-view, per-channel align-corners resampling on the NCHW DPT pyramid. */
export function getMultiviewResizeBody(
  inputWidth: number,
  inputHeight: number,
  outputWidth: number,
  outputHeight: number
) {
  return `
let pixel = index % ${outputWidth * outputHeight}u;
let plane = index / ${outputWidth * outputHeight}u;
let start = sourceOffset + plane * ${inputWidth * inputHeight}u;
let position = vec2f(f32(pixel % ${outputWidth}u), f32(pixel / ${outputWidth}u));
let last = vec2u(${inputWidth - 1}u, ${inputHeight - 1}u);
let coordinate = min(vec2f(last), position * vec2f(last) /
  vec2f(${Math.max(outputWidth - 1, 1)}.0, ${Math.max(outputHeight - 1, 1)}.0));
let first = vec2u(floor(coordinate));
let second = min(first + vec2u(1u), last);
let fraction = coordinate - vec2f(first);
let top = mix(source[start + first.y * ${inputWidth}u + first.x],
              source[start + first.y * ${inputWidth}u + second.x], fraction.x);
let bottom = mix(source[start + second.y * ${inputWidth}u + first.x],
                 source[start + second.y * ${inputWidth}u + second.x], fraction.x);
destination[destinationOffset + index] = mix(top, bottom, fraction.y);`;
}

/** One thread per view. Translate C2W to the OpenCV world-to-camera convention. */
export function getMultiviewCameraKernel(width: number, height: number) {
  return {
    declarations: RASTER_FINITE_WGSL,
    body: `
let translationBase = translationOffset + index * 3u;
let quaternionBase = quaternionOffset + index * 4u;
let fieldBase = fieldOfViewOffset + index * 2u;
let center = vec3f(translation[translationBase], translation[translationBase + 1u],
                   translation[translationBase + 2u]);
let vector = vec4f(quaternion[quaternionBase], quaternion[quaternionBase + 1u],
                   quaternion[quaternionBase + 2u], quaternion[quaternionBase + 3u]);
let vertical = fieldOfView[fieldBase];
let horizontal = fieldOfView[fieldBase + 1u];
let magnitude = max(max(abs(vector.x), abs(vector.y)), max(abs(vector.z), abs(vector.w)));
if (!(magnitude > 0.0) || !finite(magnitude) ||
    !finite(center.x) || !finite(center.y) || !finite(center.z) ||
    !finite(vector.x) || !finite(vector.y) || !finite(vector.z) || !finite(vector.w) ||
    !finite(vertical) || !finite(horizontal)) {
  atomicOr(&invalid[invalidOffset], 1u);
  return;
}
let scaled = vector / magnitude;
let unit = scaled * inverseSqrt(dot(scaled, scaled));
let x = unit.x;
let y = unit.y;
let z = unit.z;
let w = unit.w;
// These are the columns of R_c2w, and hence the rows of R_w2c.
let first = vec3f(1.0 - 2.0 * (y*y + z*z), 2.0 * (x*y + z*w), 2.0 * (x*z - y*w));
let second = vec3f(2.0 * (x*y - z*w), 1.0 - 2.0 * (x*x + z*z), 2.0 * (y*z + x*w));
let third = vec3f(2.0 * (x*z + y*w), 2.0 * (y*z - x*w), 1.0 - 2.0 * (x*x + y*y));
let shift = -vec3f(dot(first, center), dot(second, center), dot(third, center));
let focalLengthX = (${width}.0 * 0.5) / max(tan(horizontal * 0.5), 1e-6);
let focalLengthY = (${height}.0 * 0.5) / max(tan(vertical * 0.5), 1e-6);
if (!finite(shift.x) || !finite(shift.y) || !finite(shift.z) || !finite(focalLengthX) || !finite(focalLengthY)) {
  atomicOr(&invalid[invalidOffset], 1u);
  return;
}
let poseBase = posesOffset + index * 12u;
poses[poseBase] = first.x;
poses[poseBase + 1u] = first.y;
poses[poseBase + 2u] = first.z;
poses[poseBase + 3u] = shift.x;
poses[poseBase + 4u] = second.x;
poses[poseBase + 5u] = second.y;
poses[poseBase + 6u] = second.z;
poses[poseBase + 7u] = shift.y;
poses[poseBase + 8u] = third.x;
poses[poseBase + 9u] = third.y;
poses[poseBase + 10u] = third.z;
poses[poseBase + 11u] = shift.z;
let intrinsicBase = calibrationOffset + index * 9u;
calibration[intrinsicBase] = focalLengthX;
calibration[intrinsicBase + 1u] = 0.0;
calibration[intrinsicBase + 2u] = ${width}.0 * 0.5;
calibration[intrinsicBase + 3u] = 0.0;
calibration[intrinsicBase + 4u] = focalLengthY;
calibration[intrinsicBase + 5u] = ${height}.0 * 0.5;
calibration[intrinsicBase + 6u] = 0.0;
calibration[intrinsicBase + 7u] = 0.0;
calibration[intrinsicBase + 8u] = 1.0;`
  };
}
