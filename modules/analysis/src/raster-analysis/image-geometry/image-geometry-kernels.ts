// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';

export const IMAGE_GEOMETRY_WORKGROUP_SIZE = 64;
export const IMAGE_GEOMETRY_CONVOLUTION_TILE_SIZE = 8;
export const IMAGE_GEOMETRY_CONVOLUTION_WORKGROUP_BYTES = 2 * 64 * 4;

type GeometryImageShape = {width: number; height: number; channels: number};

export const IMAGE_GEOMETRY_UV_WGSL = /* wgsl */ `
fn viewPlane(pixel: u32, size: vec2u, span: vec2f) -> vec2f {
  let coordinate = vec2f(f32(pixel % size.x), f32(pixel / size.x));
  return ((coordinate + vec2f(0.5)) * 2.0 / vec2f(size) - vec2f(1.0)) * span;
}
`;

export const IMAGE_GEOMETRY_BILINEAR_WGSL = /* wgsl */ `
fn sampleLinear(coordinate: vec2f, size: vec2u, channels: u32, channel: u32) -> f32 {
  let location = clamp(coordinate, vec2f(0.0), vec2f(size - vec2u(1u)));
  let lower = vec2u(location);
  let upper = min(lower + vec2u(1u), size - vec2u(1u));
  let fraction = location - vec2f(lower);
  let upperLeft = source[sourceOffset + (lower.y * size.x + lower.x) * channels + channel];
  let upperRight = source[sourceOffset + (lower.y * size.x + upper.x) * channels + channel];
  let lowerLeft = source[sourceOffset + (upper.y * size.x + lower.x) * channels + channel];
  let lowerRight = source[sourceOffset + (upper.y * size.x + upper.x) * channels + channel];
  return mix(mix(upperLeft, upperRight, fraction.x), mix(lowerLeft, lowerRight, fraction.x), fraction.y);
}
`;

/** PyTorch's half-pixel antialiased triangle, truncated and renormalized at borders. */
export const IMAGE_GEOMETRY_TRIANGLE_WGSL = /* wgsl */ `
fn sourceCenter(index: u32, inputSize: u32, outputSize: u32) -> f32 {
  return (f32(index) + 0.5) * f32(inputSize) / f32(outputSize) - 0.5;
}
fn triangleRadius(inputSize: u32, outputSize: u32) -> f32 {
  return max(1.0, f32(inputSize) / f32(outputSize));
}
fn triangleRange(center: f32, radius: f32, size: u32) -> vec2i {
  return vec2i(max(0, i32(ceil(center - radius))), min(i32(size) - 1, i32(floor(center + radius))));
}
fn triangleWeight(index: i32, center: f32, radius: f32) -> f32 {
  return max(0.0, 1.0 - abs(f32(index) - center) / radius);
}
`;

/** NHWC by OIHW, replicated padding. Tile activations and filters without an im2col buffer. */
export function getImageGeometryConvolutionKernel(
  source: GeometryImageShape,
  destination: GeometryImageShape,
  kernelSize: number,
  resize: boolean,
  rectify: boolean
) {
  const tile = IMAGE_GEOMETRY_CONVOLUTION_TILE_SIZE;
  const pixelCount = destination.width * destination.height;
  const channelTiles = Math.ceil(destination.channels / tile);
  const groupCount = Math.ceil(pixelCount / tile) * channelTiles;
  const inner = source.channels * kernelSize ** 2;
  return {
    invocationCount: groupCount * IMAGE_GEOMETRY_WORKGROUP_SIZE,
    cooperative: true,
    declarations: /* wgsl */ `
${resize ? IMAGE_GEOMETRY_BILINEAR_WGSL : ''}
var<workgroup> samples: array<f32, ${tile ** 2}>;
var<workgroup> filters: array<f32, ${tile ** 2}>;
`,
    body: /* wgsl */ `
if (workgroupIndex >= ${groupCount}u) { return; }
let lane = localInvocationIndex;
let tileRow = lane / ${tile}u;
let tileColumn = lane % ${tile}u;
let pixel = (workgroupIndex / ${channelTiles}u) * ${tile}u + tileRow;
let outputBase = (workgroupIndex % ${channelTiles}u) * ${tile}u;
let outputChannel = outputBase + tileColumn;
let origin = vec2i(i32(pixel % ${destination.width}u), i32(pixel / ${destination.width}u));
var result = 0.0;
for (var start = 0u; start < ${inner}u; start += ${tile}u) {
  let sampleIndex = start + tileColumn;
  var sample = 0.0;
  if (pixel < ${pixelCount}u && sampleIndex < ${inner}u) {
    let cell = sampleIndex / ${source.channels}u;
    let inputChannel = sampleIndex % ${source.channels}u;
    let offset = vec2i(i32(cell % ${kernelSize}u), i32(cell / ${kernelSize}u)) - vec2i(${Math.floor(kernelSize / 2)});
    let coordinate = clamp(origin + offset, vec2i(0), vec2i(${destination.width - 1}, ${destination.height - 1}));
    ${
      resize
        ? `sample = sampleLinear((vec2f(coordinate) + vec2f(0.5)) * 0.5 - vec2f(0.5),
          vec2u(${source.width}u, ${source.height}u), ${source.channels}u, inputChannel);`
        : `sample = source[sourceOffset + (u32(coordinate.y) * ${source.width}u + u32(coordinate.x)) *
          ${source.channels}u + inputChannel];`
    }
    ${rectify ? 'sample = select(sample, 0.0, sample < 0.0);' : ''}
  }
  samples[lane] = sample;
  let filterIndex = start + tileRow;
  var filterValue = 0.0;
  if (outputChannel < ${destination.channels}u && filterIndex < ${inner}u) {
    let inputChannel = filterIndex % ${source.channels}u;
    let cell = filterIndex / ${source.channels}u;
    filterValue = weights[weightsOffset + (outputChannel * ${source.channels}u + inputChannel) * ${kernelSize ** 2}u + cell];
  }
  filters[lane] = filterValue;
  workgroupBarrier();
  for (var component = 0u; component < ${tile}u; component++) {
    result += samples[tileRow * ${tile}u + component] * filters[component * ${tile}u + tileColumn];
  }
  workgroupBarrier();
}
if (pixel < ${pixelCount}u && outputChannel < ${destination.channels}u) {
  destination[destinationOffset + pixel * ${destination.channels}u + outputChannel] =
    result + bias[biasOffset + outputChannel];
}
`
  };
}

/** Kernel and stride are both two, so exactly one source pixel contributes per output pixel. */
export function getImageGeometryTransposeBody(
  source: GeometryImageShape,
  channels: number
): string {
  return /* wgsl */ `
let pixel = index / ${channels}u;
let channel = index % ${channels}u;
let x = pixel % ${source.width * 2}u;
let y = pixel / ${source.width * 2}u;
let sourceBase = sourceOffset + ((y / 2u) * ${source.width}u + x / 2u) * ${source.channels}u;
let cell = 2u * (y % 2u) + x % 2u;
var result = bias[biasOffset + channel];
for (var inputChannel = 0u; inputChannel < ${source.channels}u; inputChannel++) {
  let filterIndex = (inputChannel * ${channels}u + channel) * 4u + cell;
  result += source[sourceBase + inputChannel] * weights[weightsOffset + filterIndex];
}
destination[destinationOffset + index] = result;
`;
}

export function getImageGeometryRemapBody(): string {
  return /* wgsl */ `
let base = index * 3u;
let depth = exp(source[sourceOffset + base + 2u]);
let resultBase = index * 4u;
destination[destinationOffset + resultBase] = source[sourceOffset + base] * depth;
destination[destinationOffset + resultBase + 1u] = source[sourceOffset + base + 1u] * depth;
destination[destinationOffset + resultBase + 2u] = depth;
destination[destinationOffset + resultBase + 3u] = maskLogits[maskLogitsOffset + index];
`;
}

export const IMAGE_GEOMETRY_FINITE_VECTOR_WGSL = /* wgsl */ `
${RASTER_FINITE_WGSL}
fn finiteVector(value: vec3f) -> bool {
  return finite(value.x) && finite(value.y) && finite(value.z);
}
`;

/** First logit whose float32 exp, addition and reciprocal produce sigmoid > 0.5.
 * At the lower adjacent logit, exp rounds to 1 - 2^-24, then the denominator rounds to 2.
 */
export const IMAGE_GEOMETRY_MASK_WGSL = /* wgsl */ `
fn keepImageGeometryMask(logit: f32) -> bool {
  return finite(logit) && logit >= bitcast<f32>(0x33c00001u);
}
`;

/** Evaluates a*b/c with finite a, positive finite b and c, and no range-limited intermediate. */
export const IMAGE_GEOMETRY_RATIO_WGSL = /* wgsl */ `
fn multiplyImageGeometryRatio(first: f32, second: f32, divisor: f32) -> f32 {
  if (first == 0.0) { return 0.0; }
  let left = frexp(first);
  let right = frexp(second);
  let denominator = frexp(divisor);
  let significand = frexp(left.fract * right.fract / denominator.fract);
  let exponent = left.exp + right.exp - denominator.exp + significand.exp;
  if (exponent > 128) { return missing(); }
  return ldexp(significand.fract, exponent);
}
`;

const IMAGE_GEOMETRY_METRIC_DEPTH_WGSL = /* wgsl */ `
fn getMetricDepth(shiftedDepth: f32, logScale: f32) -> f32 {
  if (!finite(shiftedDepth) || !finite(logScale)) { return missing(); }
  // Even the full f32 depth range cannot offset exp outside these bounds.
  if (shiftedDepth <= 0.0 || logScale < -256.0) { return 0.0; }
  if (logScale > 256.0) { return missing(); }
  // Split logScale into an integer power of two and a small residual. The high
  // part of ln(2) multiplies exactly over the bounded exponent range.
  let scaleExponent = round(logScale * 1.4426950408889634);
  let residual = (logScale - scaleExponent * 0.693115234375) -
    scaleExponent * 0.00003194618494530942;
  let depthParts = frexp(shiftedDepth);
  let significand = frexp(depthParts.fract * exp(residual));
  let exponent = depthParts.exp + i32(scaleExponent) + significand.exp;
  if (exponent > 128) { return missing(); }
  if (exponent < -149) { return 0.0; }
  return ldexp(significand.fract, exponent);
}
`;

const IMAGE_GEOMETRY_MINIMUM_NORMAL_LENGTH = 1e-12;

export function getImageGeometryPointPublicationKernel(width: number, height: number) {
  const span = `vec2f(${width}.0, ${height}.0) / length(vec2f(${width}.0, ${height}.0))`;
  return {
    invocationCount: width * height,
    declarations: `
${IMAGE_GEOMETRY_FINITE_VECTOR_WGSL}
${IMAGE_GEOMETRY_UV_WGSL}
${IMAGE_GEOMETRY_MASK_WGSL}
${IMAGE_GEOMETRY_RATIO_WGSL}
${IMAGE_GEOMETRY_METRIC_DEPTH_WGSL}`,
    body: `
let indexBase = 3u * index;
let rawBase = pointsOffset + 4u * index;
let point = vec3f(points[rawBase], points[rawBase + 1u], points[rawBase + 2u]);
let maskLogit = points[rawBase + 3u];
let normalBase = normalLogitsOffset + indexBase;
let normal = vec3f(normalLogits[normalBase], normalLogits[normalBase + 1u], normalLogits[normalBase + 2u]);
let hasCamera = imageFlags[imageFlagsOffset] == 0u && camera[cameraOffset + 2u] == 1.0;
let focal = select(1.0, camera[cameraOffset], hasCamera);
let shiftedDepth = (point.z - camera[cameraOffset + 1u]) + camera[cameraOffset + 6u];
let metricDepth = getMetricDepth(shiftedDepth, scale[scaleOffset]);
let uv = viewPlane(index, vec2u(${width}u, ${height}u), ${span});
var lateral = vec2f(0.0);
if (finite(metricDepth) && metricDepth > 0.0) {
  lateral = vec2f(multiplyImageGeometryRatio(uv.x, metricDepth, focal),
    multiplyImageGeometryRatio(uv.y, metricDepth, focal));
}
let projected = vec3f(lateral, metricDepth);
let keepMask = keepImageGeometryMask(maskLogit);
let normalMagnitude = max(abs(normal.x), max(abs(normal.y), abs(normal.z)));
let minimumNormalLength = ${IMAGE_GEOMETRY_MINIMUM_NORMAL_LENGTH};
let normalHasDirection = normalMagnitude >= minimumNormalLength ||
  length(normal / minimumNormalLength) >= 1.0;
let usableResult = finiteVector(point) && finiteVector(projected) && finite(maskLogit) &&
  finiteVector(normal) && (!keepMask || normalHasDirection);
let valid = hasCamera && usableResult && keepMask && metricDepth > 0.0;
let result = select(vec3f(missing()), projected, vec3<bool>(valid));
pointMap[pointMapOffset + indexBase] = result.x;
pointMap[pointMapOffset + indexBase + 1u] = result.y;
pointMap[pointMapOffset + indexBase + 2u] = result.z;
depth[depthOffset + index] = result.z;
availability[availabilityOffset + index] = select(select(0u, 2u, !usableResult), 1u, valid);`
  };
}

export function getImageGeometryNormalPublicationKernel(pixelCount: number) {
  return {
    invocationCount: pixelCount,
    body: `
let base = index * 3u;
let normal = vec3f(source[sourceOffset + base], source[sourceOffset + base + 1u], source[sourceOffset + base + 2u]);
let state = availability[availabilityOffset + index];
let valid = state == 1u;
var value = vec3f(0.0);
if (valid) {
  let magnitude = max(abs(normal.x), max(abs(normal.y), abs(normal.z)));
  // Cap the divisor at 2^125 so its reciprocal stays in the normal f32 range.
  let scaled = normal / min(magnitude, 4.253529586511731e37);
  value = scaled / length(scaled);
}
normals[normalsOffset + base] = value.x;
normals[normalsOffset + base + 1u] = value.y;
normals[normalsOffset + base + 2u] = value.z;
validity[validityOffset + index] = u32(valid);
if (valid) { atomicOr(&flags[flagsOffset], 1u); }
if (state == 2u) { atomicOr(&flags[flagsOffset], 2u); }`
  };
}
