// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {XFEAT_DESCRIPTOR_DIMENSIONS, type XFeatConvolution} from './image-feature-match-parameters';

export type XFeatTensorShape = {
  width: number;
  height: number;
  channels: number;
};

/** Select reciprocal top-one rows and correct identical descriptors at the exact cosine cutoff. */
export function getXFeatMutualMatchBody(secondCount: number): string {
  return /* wgsl */ `
rows[rowsOffset + index] = index;
let rightRow = forward[forwardOffset + index];
let threshold = parameters[parametersOffset + 1u];
var accept = false;
if (rightRow < ${secondCount}u && threshold >= -1.0 && threshold <= 1.0 &&
    backward[backwardOffset + rightRow] == index) {
  var score = clamp(scores[scoresOffset + index], -1.0, 1.0);
  // Rounding the two square roots can make identical descriptors score below one.
  if (threshold == 1.0 && score < threshold) {
    let firstStart = firstDescriptorsOffset + index * ${XFEAT_DESCRIPTOR_DIMENSIONS}u;
    let secondStart = secondDescriptorsOffset + rightRow * ${XFEAT_DESCRIPTOR_DIMENSIONS}u;
    var identical = true;
    for (var component = 0u; component < ${XFEAT_DESCRIPTOR_DIMENSIONS}u; component++) {
      if (firstDescriptors[firstStart + component] != secondDescriptors[secondStart + component]) {
        identical = false;
        break;
      }
    }
    if (identical) {
      score = 1.0;
      scores[scoresOffset + index] = score;
    }
  }
  accept = score >= threshold;
}
flags[flagsOffset + index] = select(0u, 1u, accept);`;
}

/** Publish the compact row pairs and their corrected, clamped cosine scores. */
export const XFEAT_PUBLISH_MATCHES_BODY = /* wgsl */ `
if (index >= matchCount[matchCountOffset]) { return; }
let row = compacted[compactedOffset + index];
leftRows[leftRowsOffset + index] = row;
rightRows[rightRowsOffset + index] = forward[forwardOffset + row];
scores[scoresOffset + index] = clamp(sourceScores[sourceScoresOffset + row], -1.0, 1.0);`;

export const XFEAT_CONVOLUTION_DECLARATIONS = /* wgsl */ `
override INPUT_WIDTH: u32;
override INPUT_HEIGHT: u32;
override INPUT_CHANNELS: u32;
override OUTPUT_WIDTH: u32;
override OUTPUT_CHANNELS: u32;
override FILTER_SIZE: u32;
override STRIDE: u32;
override WEIGHT_START: u32;
override ACTIVATION: u32;
`;

/** Strided NHWC/OIHW cross-correlation plus a folded bias and activation. */
export const XFEAT_CONVOLUTION_BODY = /* wgsl */ `
let channel = index % OUTPUT_CHANNELS;
let pixel = index / OUTPUT_CHANNELS;
let padding = vec2<i32>(i32(FILTER_SIZE / 2u));
let origin = vec2<i32>(vec2<u32>(pixel % OUTPUT_WIDTH, pixel / OUTPUT_WIDTH) * STRIDE) - padding;
let filterWords = INPUT_CHANNELS * FILTER_SIZE * FILTER_SIZE;
let weightBase = weightsOffset + WEIGHT_START;
var result = weights[weightBase + OUTPUT_CHANNELS * filterWords + channel];
for (var filterRow = 0u; filterRow < FILTER_SIZE; filterRow++) {
  for (var filterColumn = 0u; filterColumn < FILTER_SIZE; filterColumn++) {
    let imagePosition = origin + vec2<i32>(i32(filterColumn), i32(filterRow));
    if (any(imagePosition < vec2<i32>(0)) ||
        any(imagePosition >= vec2<i32>(i32(INPUT_WIDTH), i32(INPUT_HEIGHT)))) { continue; }
    let sourceBase = sourceOffset +
      (u32(imagePosition.y) * INPUT_WIDTH + u32(imagePosition.x)) * INPUT_CHANNELS;
    for (var inputChannel = 0u; inputChannel < INPUT_CHANNELS; inputChannel++) {
      let filterIndex = channel * filterWords +
        (inputChannel * FILTER_SIZE + filterRow) * FILTER_SIZE + filterColumn;
      result += source[sourceBase + inputChannel] * weights[weightBase + filterIndex];
    }
  }
}
switch ACTIVATION {
  case 1u: { result = max(result, 0.0); }
  case 2u: { result = 1.0 / (1.0 + exp(-result)); }
  default: {}
}
destination[destinationOffset + index] = result;
`;

export function getXFeatConvolutionConstants(
  input: XFeatTensorShape,
  output: XFeatTensorShape,
  layer: XFeatConvolution,
  weightStart: number
) {
  return {
    INPUT_WIDTH: input.width,
    INPUT_HEIGHT: input.height,
    INPUT_CHANNELS: input.channels,
    OUTPUT_WIDTH: output.width,
    OUTPUT_CHANNELS: output.channels,
    FILTER_SIZE: layer.kernel,
    STRIDE: layer.stride,
    WEIGHT_START: weightStart,
    ACTIVATION: {linear: 0, relu: 1, sigmoid: 2}[layer.activation]
  };
}

/** Generate a sampler for one named packed NHWC binding. */
export function getXFeatBilinearSampler(
  binding: string,
  {width, height, channels}: XFeatTensorShape,
  boundary: 'zero' | 'clamp'
): string {
  return /* wgsl */ `
fn read_${binding}(position: vec2<i32>, channel: u32) -> f32 {
  let maximum = vec2<i32>(${width - 1}, ${height - 1});
  ${
    boundary === 'zero'
      ? 'if (any(position < vec2<i32>(0)) || any(position > maximum)) { return 0.0; } let location = position;'
      : 'let location = clamp(position, vec2<i32>(0), maximum);'
  }
  return ${binding}[${binding}Offset + (u32(location.y) * ${width}u + u32(location.x)) * ${channels}u + channel];
}
fn sample_${binding}(position: vec2<f32>, channel: u32) -> f32 {
  let origin = vec2<i32>(floor(position));
  let fraction = position - vec2<f32>(origin);
  let top = mix(read_${binding}(origin, channel), read_${binding}(origin + vec2<i32>(1, 0), channel), fraction.x);
  let bottom = mix(read_${binding}(origin + vec2<i32>(0, 1), channel),
    read_${binding}(origin + vec2<i32>(1, 1), channel), fraction.x);
  return mix(top, bottom, fraction.y);
}
`;
}

export function getXFeatResizeCoordinates(
  input: Pick<XFeatTensorShape, 'width' | 'height'>,
  output: Pick<XFeatTensorShape, 'width' | 'height'>
) {
  return `(vec2<f32>(position) + vec2<f32>(0.5)) *
    (vec2<f32>(${input.width}, ${input.height}) / vec2<f32>(${output.width}, ${output.height})) - vec2<f32>(0.5)`;
}

export function getXFeatSparseCoordinates(width: number, height: number) {
  return `vec2<f32>(position) * (vec2<f32>(${width / 8}, ${height / 8}) /
    vec2<f32>(${width - 1}, ${height - 1})) - vec2<f32>(0.5)`;
}

/** One invocation per cell. Logit 64 is the dustbin and contributes only to the denominator. */
export function getXFeatSoftmaxBody(width: number): string {
  const cellWidth = width / 8;
  return /* wgsl */ `
let base = logitsOffset + index * 65u;
var largest = logits[base];
for (var channel = 1u; channel < 65u; channel++) {
  largest = max(largest, logits[base + channel]);
}
var denominator = 0.0;
for (var channel = 0u; channel < 65u; channel++) {
  denominator += exp(logits[base + channel] - largest);
}
let cellOrigin = (index / ${cellWidth}u) * 8u * ${width}u + (index % ${cellWidth}u) * 8u;
for (var channel = 0u; channel < 64u; channel++) {
  let row = cellOrigin + (channel / 8u) * ${width}u + channel % 8u;
  heatmap[heatmapOffset + row] = exp(logits[base + channel] - largest) / denominator;
}
`;
}

/** Local 5 × 5 maximum, reliability score and ascending stable-sort key. */
export function getXFeatCandidateBody(width: number, height: number): string {
  return /* wgsl */ `
let position = vec2<i32>(i32(index % ${width}u), i32(index / ${width}u));
let probability = heatmap[heatmapOffset + index];
let threshold = parameters[parametersOffset];
var accepted = invalidCount[invalidCountOffset] == 0u &&
  threshold >= 0.0 && threshold <= 1.0 && probability > threshold;
if (accepted) {
  for (var deltaRow = -2; deltaRow <= 2; deltaRow++) {
    for (var deltaColumn = -2; deltaColumn <= 2; deltaColumn++) {
      let neighbour = position + vec2<i32>(deltaColumn, deltaRow);
      if (all(neighbour >= vec2<i32>(0)) &&
          all(neighbour < vec2<i32>(${width}, ${height}))) {
        let neighbourRow = u32(neighbour.y) * ${width}u + u32(neighbour.x);
        accepted = accepted && heatmap[heatmapOffset + neighbourRow] <= probability;
      }
    }
  }
}
let score = probability * sample_reliability(${getXFeatSparseCoordinates(width, height)}, 0u);
accepted = accepted && score > 0.0 && score <= 1.0;
// Positive floats have monotonically increasing unsigned bit patterns.
keys[keysOffset + index] = select(0xffffffffu, ~bitcast<u32>(score), accepted);
flags[flagsOffset + index] = select(0u, 1u, accepted);
rows[rowsOffset + index] = index;
`;
}

/** Normalize each dense cell before sparse sampling. A zero vector stays zero. */
export const XFEAT_DENSE_NORMALIZATION_BODY = /* wgsl */ `
let base = index * ${XFEAT_DESCRIPTOR_DIMENSIONS}u;
var maxMagnitude = 0.0;
var allFinite = true;
for (var channel = 0u; channel < ${XFEAT_DESCRIPTOR_DIMENSIONS}u; channel++) {
  let component = source[sourceOffset + base + channel];
  allFinite = allFinite && isFiniteValue(component);
  maxMagnitude = max(maxMagnitude, abs(component));
}
if (!allFinite) {
  for (var channel = 0u; channel < ${XFEAT_DESCRIPTOR_DIMENSIONS}u; channel++) {
    destination[destinationOffset + base + channel] = getQuietNaN();
  }
  return;
}
// Use a power-of-two prescale for very large inputs so reciprocals of the scale stay normal.
let prescale = select(1.0, 0.25, maxMagnitude > 1e30);
let scale = max(maxMagnitude * prescale, 1e-12);
var normSquared = 0.0;
for (var channel = 0u; channel < ${XFEAT_DESCRIPTOR_DIMENSIONS}u; channel++) {
  let scaled = (source[sourceOffset + base + channel] * prescale) / scale;
  normSquared += scaled * scaled;
}
let norm = max(sqrt(normSquared), 1e-12 / scale);
for (var channel = 0u; channel < ${XFEAT_DESCRIPTOR_DIMENSIONS}u; channel++) {
  let scaled = (source[sourceOffset + base + channel] * prescale) / scale;
  destination[destinationOffset + base + channel] = scaled / norm;
}
`;

export function getXFeatGatherBody(
  width: number,
  height: number,
  sourceWidth: number,
  sourceHeight: number
) {
  return /* wgsl */ `
validity[validityOffset + index] = 0u;
if (index >= ${width * height}u) { return; }
let key = sortedKeys[sortedKeysOffset + index];
if (key == 0xffffffffu) { return; }
let row = sortedRows[sortedRowsOffset + index];
let position = vec2<u32>(row % ${width}u, row / ${width}u);
let original = ${getXFeatResizeCoordinates({width: sourceWidth, height: sourceHeight}, {width, height})};
coordinates[coordinatesOffset + 2u * index] = original.x;
coordinates[coordinatesOffset + 2u * index + 1u] = original.y;
scores[scoresOffset + index] = bitcast<f32>(~key);
var components: array<f32, ${XFEAT_DESCRIPTOR_DIMENSIONS}>;
// Bilinear interpolation of the normalized dense field bounds each finite component by one.
var normSquared = 0.0;
for (var channel = 0u; channel < ${XFEAT_DESCRIPTOR_DIMENSIONS}u; channel++) {
  let component = sample_source(${getXFeatSparseCoordinates(width, height)}, channel);
  components[channel] = component;
  normSquared += component * component;
}
let usable = normSquared > 1e-24 && isFiniteValue(normSquared);
validity[validityOffset + index] = select(0u, 1u, usable);
let norm = select(1.0, sqrt(normSquared), usable);
for (var channel = 0u; channel < ${XFEAT_DESCRIPTOR_DIMENSIONS}u; channel++) {
  descriptors[descriptorsOffset + index * ${XFEAT_DESCRIPTOR_DIMENSIONS}u + channel] =
    select(0.0, components[channel] / norm, usable);
}
`;
}
