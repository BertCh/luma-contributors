// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {IMAGE_GEOMETRY_WORD_BYTES} from './image-geometry-parameters';

export const IMAGE_GEOMETRY_WORKGROUP_SIZE = 64;
const IMAGE_GEOMETRY_TILE_SIZE = 8;
/** Register block per lane along pixels and output channels. */
const IMAGE_GEOMETRY_REGISTER_BLOCK = 4;
/** Reduction depth staged in workgroup memory per barrier pair. */
const IMAGE_GEOMETRY_REDUCTION_DEPTH = 16;
const IMAGE_GEOMETRY_TILE_SPAN = IMAGE_GEOMETRY_TILE_SIZE * IMAGE_GEOMETRY_REGISTER_BLOCK;
export const IMAGE_GEOMETRY_BLOCKED_WORKGROUP_BYTES =
  2 * IMAGE_GEOMETRY_REDUCTION_DEPTH * IMAGE_GEOMETRY_TILE_SPAN * IMAGE_GEOMETRY_WORD_BYTES;
const WIDE_MATRIX_ROWS = 32;
const WIDE_MATRIX_MAXIMUM_COLUMNS = 64;
const WIDE_MATRIX_INNER = 32;
export const IMAGE_GEOMETRY_WIDE_MATRIX_WORKGROUP_BYTES =
  WIDE_MATRIX_INNER * (WIDE_MATRIX_ROWS + WIDE_MATRIX_MAXIMUM_COLUMNS) * IMAGE_GEOMETRY_WORD_BYTES;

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
  rectify: boolean,
  options: {
    addSkip?: boolean;
    addOutputBias?: boolean;
    narrowOutput?: boolean;
    polyphase?: boolean;
  } = {}
) {
  // Each workgroup owns a 32-pixel by 32-channel output block; each of its 64 lanes accumulates a
  // 4 by 4 register block, so one shared-memory read feeds four multiply-adds.
  const pixelLanes = options.narrowOutput ? 16 : IMAGE_GEOMETRY_TILE_SIZE;
  const channelLanes = options.narrowOutput ? 4 : IMAGE_GEOMETRY_TILE_SIZE;
  const pixelBlock = options.narrowOutput ? 2 : IMAGE_GEOMETRY_REGISTER_BLOCK;
  const grid = options.polyphase ? {...source, channels: destination.channels * 4} : destination;
  const channelBlock = options.polyphase
    ? destination.channels
    : options.narrowOutput
      ? 1
      : IMAGE_GEOMETRY_REGISTER_BLOCK;
  const depth = IMAGE_GEOMETRY_REDUCTION_DEPTH;
  const lanes = IMAGE_GEOMETRY_WORKGROUP_SIZE;
  const pixelSpan = pixelLanes * pixelBlock;
  const channelSpan = channelLanes * channelBlock;
  const sampleLoads = (depth * pixelSpan) / lanes;
  const filterLoads = (depth * channelSpan) / lanes;
  const pixelCount = grid.width * grid.height;
  const channelTiles = Math.ceil(grid.channels / channelSpan);
  const groupCount = Math.ceil(pixelCount / pixelSpan) * channelTiles;
  const inner = source.channels * kernelSize ** 2;
  const pixels = Array.from({length: pixelBlock}, (_, index) => index);
  const channels = Array.from({length: channelBlock}, (_, index) => index);
  return {
    invocationCount: groupCount * lanes,
    cooperative: true,
    declarations: /* wgsl */ `
${resize ? IMAGE_GEOMETRY_BILINEAR_WGSL : ''}
var<workgroup> samples: array<f32, ${depth * pixelSpan}>;
var<workgroup> filters: array<f32, ${depth * channelSpan}>;
`,
    body: /* wgsl */ `
if (workgroupIndex >= ${groupCount}u) { return; }
let lane = localInvocationIndex;
let pixelLane = lane / ${channelLanes}u;
let channelLane = lane % ${channelLanes}u;
let pixelBase = (workgroupIndex / ${channelTiles}u) * ${pixelSpan}u;
let channelBase = (workgroupIndex % ${channelTiles}u) * ${channelSpan}u;
${pixels.flatMap(i => channels.map(j => `var result${i}${j} = 0.0;`)).join('\n')}
for (var start = 0u; start < ${inner}u; start += ${depth}u) {
  for (var load = 0u; load < ${sampleLoads}u; load++) {
    let element = lane + load * ${lanes}u;
    let component = element % ${depth}u;
    let row = element / ${depth}u;
    let sampleIndex = start + component;
    let pixel = pixelBase + row;
    var sample = 0.0;
    if (pixel < ${pixelCount}u && sampleIndex < ${inner}u) {
      let cell = sampleIndex / ${source.channels}u;
      let inputChannel = sampleIndex % ${source.channels}u;
      let origin = vec2i(i32(pixel % ${grid.width}u), i32(pixel / ${grid.width}u));
      let offset = vec2i(i32(cell % ${kernelSize}u), i32(cell / ${kernelSize}u)) - vec2i(${Math.floor(kernelSize / 2)});
      let coordinate = clamp(origin + offset, vec2i(0), vec2i(${grid.width - 1}, ${grid.height - 1}));
      ${
        resize
          ? `sample = sampleLinear((vec2f(coordinate) + vec2f(0.5)) * 0.5 - vec2f(0.5),
        vec2u(${source.width}u, ${source.height}u), ${source.channels}u, inputChannel);`
          : `sample = source[sourceOffset + (u32(coordinate.y) * ${source.width}u + u32(coordinate.x)) *
        ${source.channels}u + inputChannel];`
      }
      ${rectify ? 'sample = select(sample, 0.0, sample < 0.0);' : ''}
    }
    samples[component * ${pixelSpan}u + row] = sample;
${
  sampleLoads !== filterLoads
    ? `  }
  for (var load = 0u; load < ${filterLoads}u; load++) {
    let element = lane + load * ${lanes}u;
    let component = element % ${depth}u;
    let row = element / ${depth}u;
    let sampleIndex = start + component;`
    : ''
}
    let outputChannel = channelBase + row;
    var filterValue = 0.0;
    if (outputChannel < ${grid.channels}u && sampleIndex < ${inner}u) {
      let inputChannel = sampleIndex % ${source.channels}u;
      let cell = sampleIndex / ${source.channels}u;
      filterValue = weights[weightsOffset + (outputChannel * ${source.channels}u + inputChannel) * ${kernelSize ** 2}u + cell];
    }
    filters[component * ${channelSpan}u + row] = filterValue;
  }
  workgroupBarrier();
  for (var component = 0u; component < ${depth}u; component++) {
    let row = component * ${pixelSpan}u;
${pixels.map(i => `    let sample${i} = samples[row + pixelLane + ${i * pixelLanes}u];`).join('\n')}
${channels.map(j => `    let filter${j} = filters[${pixelSpan === channelSpan ? 'row' : `component * ${channelSpan}u`} + channelLane + ${j * channelLanes}u];`).join('\n')}
${pixels.flatMap(i => channels.map(j => `    result${i}${j} += sample${i} * filter${j};`)).join('\n')}
  }
  workgroupBarrier();
}
${pixels
  .flatMap(i =>
    channels.map(
      j => `{
  let pixel = pixelBase + pixelLane + ${i * pixelLanes}u;
  let outputChannel = channelBase + channelLane + ${j * channelLanes}u;
  if (pixel < ${pixelCount}u && outputChannel < ${grid.channels}u) {
    ${
      options.polyphase
        ? `let phase = outputChannel % 4u;
    let column = 2u * (pixel % ${source.width}u) + phase % 2u;
    let row = 2u * (pixel / ${source.width}u) + phase / 2u;
    let channel = outputChannel / 4u;
    let outputIndex = (row * ${destination.width}u + column) * ${destination.channels}u + channel;`
        : `let channel = outputChannel;
    let outputIndex = pixel * ${destination.channels}u + channel;`
    }
    destination[destinationOffset + outputIndex] = result${i}${j} + bias[biasOffset + channel]${
      options.addSkip ? ' + skip[skipOffset + outputIndex]' : ''
    }${options.addOutputBias ? ' + outputBias[outputBiasOffset + channel]' : ''};
  }
}`
    )
  )
  .join('\n')}
`
  };
}

/** Compose half-pixel 2× bilinear upsampling and a 3×3 filter on the four output parities. */
export function getImageGeometryPolyphaseFilterKernel(
  inputChannels: number,
  outputChannels: number
) {
  const filterSize = inputChannels * 9;
  return {
    invocationCount: outputChannels * 4 * filterSize,
    declarations: /* wgsl */ `
// For each output parity and high-grid tap, the weights on low-grid offsets -1, 0, and 1.
// At the edge, both bilinear neighbors of an out-of-range tap clamp to the same edge pixel.
const RESIZE_WEIGHTS = array<vec3f, 6>(
  vec3f(0.75, 0.25, 0.0), vec3f(0.25, 0.75, 0.0), vec3f(0.0, 0.75, 0.25),
  vec3f(0.25, 0.75, 0.0), vec3f(0.0, 0.75, 0.25), vec3f(0.0, 0.25, 0.75));`,
    body: /* wgsl */ `
let tap = index % 9u;
let inputChannel = (index / 9u) % ${inputChannels}u;
let phase = (index / ${filterSize}u) % 4u;
let outputChannel = index / ${4 * filterSize}u;
let sourceBase = sourceOffset + outputChannel * ${filterSize}u + inputChannel * 9u;
var value = 0.0;
for (var row = 0u; row < 3u; row++) {
  let vertical = RESIZE_WEIGHTS[(phase / 2u) * 3u + row][tap / 3u];
  for (var column = 0u; column < 3u; column++) {
    let horizontal = RESIZE_WEIGHTS[(phase % 2u) * 3u + column][tap % 3u];
    let coefficient = horizontal * vertical;
    if (coefficient != 0.0) { value += source[sourceBase + row * 3u + column] * coefficient; }
  }
}
destination[destinationOffset + index] = value;`
  };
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

// The two flag bits track whether any pixel is valid and whether any result failed numerically.
const IMAGE_GEOMETRY_VALIDITY_PUBLICATION_WGSL = /* wgsl */ `
validity[validityOffset + index] = u32(valid);
if (valid) { atomicOr(&flags[flagsOffset], 1u); }
if (state == 2u) { atomicOr(&flags[flagsOffset], 2u); }`;

export function getImageGeometryPointPublicationKernel(
  width: number,
  height: number,
  includeNormals: boolean
) {
  // When normals are requested, retain their contribution to validity and completeness.
  const loadNormal = includeNormals
    ? /* wgsl */ `
let normalBase = normalLogitsOffset + indexBase;
let normal = vec3f(normalLogits[normalBase], normalLogits[normalBase + 1u], normalLogits[normalBase + 2u]);`
    : '';
  const checkNormalDirection = includeNormals
    ? /* wgsl */ `
let normalMagnitude = max(abs(normal.x), max(abs(normal.y), abs(normal.z)));
let minimumNormalLength = ${IMAGE_GEOMETRY_MINIMUM_NORMAL_LENGTH};
let normalHasDirection = normalMagnitude >= minimumNormalLength ||
  length(normal / minimumNormalLength) >= 1.0;`
    : '';
  const availability = 'select(select(0u, 2u, !usableResult), 1u, valid)';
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
let maskLogit = points[rawBase + 3u];${loadNormal}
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
let keepMask = keepImageGeometryMask(maskLogit);${checkNormalDirection}
let usableResult = finiteVector(point) && finiteVector(projected) && finite(maskLogit)${
      includeNormals ? ' &&\n  finiteVector(normal) && (!keepMask || normalHasDirection)' : ''
    };
let valid = hasCamera && usableResult && keepMask && metricDepth > 0.0;
let result = select(vec3f(missing()), projected, vec3<bool>(valid));
pointMap[pointMapOffset + indexBase] = result.x;
pointMap[pointMapOffset + indexBase + 1u] = result.y;
pointMap[pointMapOffset + indexBase + 2u] = result.z;
depth[depthOffset + index] = result.z;
${
  includeNormals
    ? `availability[availabilityOffset + index] = ${availability};`
    : `let state = ${availability};${IMAGE_GEOMETRY_VALIDITY_PUBLICATION_WGSL}`
}`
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
normals[normalsOffset + base + 2u] = value.z;${IMAGE_GEOMETRY_VALIDITY_PUBLICATION_WGSL}`
  };
}

export function getImageGeometryMatrixInvocationCount(rows: number, columns: number): number {
  return (
    Math.ceil(rows / IMAGE_GEOMETRY_TILE_SPAN) *
    Math.ceil(columns / IMAGE_GEOMETRY_TILE_SPAN) *
    IMAGE_GEOMETRY_WORKGROUP_SIZE
  );
}

/**
 * Row-major `source` (rows by inner) times row-major `weights` (inner by columns) into `destination`,
 * with the same 32 by 32 output block and 4 by 4 register block per lane as the convolution.
 */
export function getImageGeometryMatrixKernel(
  rows: number,
  inner: number,
  columns: number,
  options: {
    batchCount?: number;
    store?: (row: string, column: string, value: string) => string;
    declarations?: string;
    wide?: boolean;
  } = {}
) {
  const {batchCount = 1, declarations = ''} = options;
  const store =
    options.store ??
    ((row, column, value) =>
      `destination[destinationOffset + ${batchCount > 1 ? `batch * ${rows * columns}u + ` : ''}${row} * ${columns}u + ${column}] = ${value};`);
  if (options.wide && rows >= 32 && columns % 32 === 0 && inner % WIDE_MATRIX_INNER === 0) {
    return getWideMatrixKernel(rows, inner, columns, batchCount, store, declarations);
  }
  const tile = IMAGE_GEOMETRY_TILE_SIZE;
  const block = IMAGE_GEOMETRY_REGISTER_BLOCK;
  const depth = IMAGE_GEOMETRY_REDUCTION_DEPTH;
  const lanes = IMAGE_GEOMETRY_WORKGROUP_SIZE;
  const span = IMAGE_GEOMETRY_TILE_SPAN;
  const loads = (depth * span) / lanes;
  const columnTiles = Math.ceil(columns / span);
  const batchGroups = getImageGeometryMatrixInvocationCount(rows, columns) / lanes;
  const groupCount = batchGroups * batchCount;
  const range = Array.from({length: block}, (_, index) => index);
  return {
    invocationCount: groupCount * lanes,
    cooperative: true,
    declarations: /* wgsl */ `
var<workgroup> leftTile: array<f32, ${depth * span}>;
var<workgroup> rightTile: array<f32, ${depth * span}>;
${declarations}
`,
    body: /* wgsl */ `
if (workgroupIndex >= ${groupCount}u) { return; }
let lane = localInvocationIndex;
let rowLane = lane / ${tile}u;
let columnLane = lane % ${tile}u;
${batchCount > 1 ? `let batch = workgroupIndex / ${batchGroups}u;` : ''}
let tileIndex = ${batchCount > 1 ? `workgroupIndex % ${batchGroups}u` : 'workgroupIndex'};
let rowBase = (tileIndex / ${columnTiles}u) * ${span}u;
let columnBase = (tileIndex % ${columnTiles}u) * ${span}u;
${range.flatMap(i => range.map(j => `var result${i}${j} = 0.0;`)).join('\n')}
for (var start = 0u; start < ${inner}u; start += ${depth}u) {
  for (var load = 0u; load < ${loads}u; load++) {
    let element = lane + load * ${lanes}u;
    let leftComponent = element % ${depth}u;
    let leftRow = element / ${depth}u;
    var leftValue = 0.0;
    if (rowBase + leftRow < ${rows}u && start + leftComponent < ${inner}u) {
      leftValue = source[sourceOffset + ${batchCount > 1 ? `batch * ${rows * inner}u + ` : ''}(rowBase + leftRow) * ${inner}u + start + leftComponent];
    }
    leftTile[leftComponent * ${span}u + leftRow] = leftValue;
    let rightColumn = element % ${span}u;
    let rightComponent = element / ${span}u;
    var rightValue = 0.0;
    if (columnBase + rightColumn < ${columns}u && start + rightComponent < ${inner}u) {
      rightValue = weights[weightsOffset + ${batchCount > 1 ? `batch * ${inner * columns}u + ` : ''}(start + rightComponent) * ${columns}u + columnBase + rightColumn];
    }
    rightTile[rightComponent * ${span}u + rightColumn] = rightValue;
  }
  workgroupBarrier();
  for (var component = 0u; component < ${depth}u; component++) {
    let base = component * ${span}u;
${range.map(i => `    let leftValue${i} = leftTile[base + rowLane + ${i * tile}u];`).join('\n')}
${range.map(j => `    let rightValue${j} = rightTile[base + columnLane + ${j * tile}u];`).join('\n')}
${range.flatMap(i => range.map(j => `    result${i}${j} += leftValue${i} * rightValue${j};`)).join('\n')}
  }
  workgroupBarrier();
}
${range
  .flatMap(i =>
    range.map(
      j => `{
  let row = rowBase + rowLane + ${i * tile}u;
  let column = columnBase + columnLane + ${j * tile}u;
  if (row < ${rows}u && column < ${columns}u) {
    ${store('row', 'column', `result${i}${j}`)}
  }
}`
    )
  )
  .join('\n')}
`
  };
}

/** Stage 32 reduction terms and accumulate contiguous groups of four output channels. */
function getWideMatrixKernel(
  rows: number,
  inner: number,
  columns: number,
  batchCount: number,
  store: (row: string, column: string, value: string) => string,
  declarations: string
) {
  const tileRows = WIDE_MATRIX_ROWS;
  const tileColumns =
    columns % WIDE_MATRIX_MAXIMUM_COLUMNS === 0 ? WIDE_MATRIX_MAXIMUM_COLUMNS : 32;
  const depth = WIDE_MATRIX_INNER;
  const lanes = IMAGE_GEOMETRY_WORKGROUP_SIZE;
  const rightVectors = tileColumns / 4;
  const columnTiles = columns / tileColumns;
  const batchGroups = Math.ceil(rows / tileRows) * columnTiles;
  const groupCount = batchCount * batchGroups;
  const rowRegisters = [0, 1, 2, 3];
  const columnRegisters = rightVectors === 16 ? [0, 1] : [0];
  const leftIndex = `sourceOffset + ${batchCount > 1 ? `batch * ${rows * inner}u + ` : ''}row * ${inner}u + start + slot % ${depth}u`;
  const rightIndex = `weightsOffset + ${batchCount > 1 ? `batch * ${inner * columns}u + ` : ''}(start + slot / ${rightVectors}u) * ${columns}u + columnBase + (slot % ${rightVectors}u) * 4u`;
  return {
    invocationCount: groupCount * lanes,
    cooperative: true,
    declarations: /* wgsl */ `
var<workgroup> leftTile: array<f32, ${depth * tileRows}>;
var<workgroup> rightTile: array<vec4f, ${depth * rightVectors}>;
${declarations}
`,
    body: /* wgsl */ `
if (workgroupIndex >= ${groupCount}u) { return; }
let lane = localInvocationIndex;
let rowLane = lane / 8u;
let columnLane = lane % 8u;
${batchCount > 1 ? `let batch = workgroupIndex / ${batchGroups}u;` : ''}
let tileIndex = ${batchCount > 1 ? `workgroupIndex % ${batchGroups}u` : 'workgroupIndex'};
let rowBase = (tileIndex / ${columnTiles}u) * ${tileRows}u;
let columnBase = (tileIndex % ${columnTiles}u) * ${tileColumns}u;
${rowRegisters.flatMap(row => columnRegisters.map(column => `var result${row}${column} = vec4f(0.0);`)).join('\n')}
for (var start = 0u; start < ${inner}u; start += ${depth}u) {
  for (var slot = lane; slot < ${tileRows * depth}u; slot += ${lanes}u) {
    let row = rowBase + slot / ${depth}u;
    ${
      rows % tileRows === 0
        ? `let value = source[${leftIndex}];`
        : `var value = 0.0;
    if (row < ${rows}u) { value = source[${leftIndex}]; }`
    }
    leftTile[(slot % ${depth}u) * ${tileRows}u + slot / ${depth}u] = value;
  }
  for (var slot = lane; slot < ${rightVectors * depth}u; slot += ${lanes}u) {
    let offset = ${rightIndex};
    rightTile[slot] = vec4f(weights[offset], weights[offset + 1u], weights[offset + 2u], weights[offset + 3u]);
  }
  workgroupBarrier();
  // Each register vector reuses one left scalar and four adjacent right values.
  for (var component = 0u; component < ${depth}u; component += 2u) {
    ${[0, 1]
      .map(
        step => `{
      let leftBase = (component + ${step}u) * ${tileRows}u + rowLane;
      let rightBase = (component + ${step}u) * ${rightVectors}u + columnLane;
      ${rowRegisters.map(row => `let left${row} = vec4f(leftTile[leftBase + ${row * 8}u]);`).join('\n      ')}
      ${columnRegisters.map(column => `let right${column} = rightTile[rightBase + ${column * 8}u];`).join('\n      ')}
      ${rowRegisters.flatMap(row => columnRegisters.map(column => `result${row}${column} = fma(left${row}, right${column}, result${row}${column});`)).join('\n      ')}
    }`
      )
      .join('\n    ')}
  }
  workgroupBarrier();
}
${rowRegisters
  .map(
    row => `{
  let row = rowBase + rowLane + ${row * 8}u;
  if (row < ${rows}u) {
    ${columnRegisters
      .flatMap(column =>
        [0, 1, 2, 3].map(
          component => `{
      let column = columnBase + columnLane * 4u + ${column * 32 + component}u;
      ${store('row', 'column', `result${row}${column}[${component}]`)}
    }`
        )
      )
      .join('\n    ')}
  }
}`
  )
  .join('\n')}
`
  };
}

/**
 * Kernel and stride two: each source pixel times the (input, output and 2 by 2 cell) filter bank,
 * read in place as a row-major matrix, scattered to its four destination pixels.
 */
export function getImageGeometryTransposeKernel(source: GeometryImageShape, channels: number) {
  return getImageGeometryMatrixKernel(source.width * source.height, source.channels, channels * 4, {
    store: (row, column, value) => `let channel = ${column} / 4u;
    let cell = ${column} % 4u;
    let x = 2u * (${row} % ${source.width}u) + cell % 2u;
    let y = 2u * (${row} / ${source.width}u) + cell / 2u;
    destination[destinationOffset + (y * ${source.width * 2}u + x) * ${channels}u + channel] =
      ${value} + bias[biasOffset + channel];`
  });
}
