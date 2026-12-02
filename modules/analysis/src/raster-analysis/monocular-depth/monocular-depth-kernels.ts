// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getTesseraNanoSoftmaxDeclarations,
  TESSERA_NANO_ATTENTION_WORKGROUP_SIZE
} from '../tessera-encoder/tessera-nano-kernels';
import {DEPTH_WORD_BYTES} from './monocular-depth-parameters';

// WebGPU rounds scores, maxima and totals independently when validating workgroup storage.
const WORKGROUP_VARIABLE_ALIGNMENT = 16;

export function getDepthAttentionWorkgroupByteLength(tokens: number): number {
  const alignedArrayBytes = (elements: number) =>
    Math.ceil((elements * DEPTH_WORD_BYTES) / WORKGROUP_VARIABLE_ALIGNMENT) *
    WORKGROUP_VARIABLE_ALIGNMENT;
  return alignedArrayBytes(tokens) + 2 * alignedArrayBytes(TESSERA_NANO_ATTENTION_WORKGROUP_SIZE);
}

export const DEPTH_BICUBIC_WGSL = /* wgsl */ `
fn cubicWeight(distance: f32) -> f32 {
  let magnitude = abs(distance);
  // PyTorch and OpenCV bicubic use a = -0.75 and replicated edge samples.
  if (magnitude <= 1.0) {
    return ((1.25 * magnitude - 2.25) * magnitude) * magnitude + 1.0;
  }
  if (magnitude < 2.0) {
    return ((-0.75 * magnitude + 3.75) * magnitude - 6.0) * magnitude + 3.0;
  }
  return 0.0;
}
fn sampleBicubic(coordinate: vec2f, size: vec2u, channels: u32, channel: u32, start: u32) -> f32 {
  let base = vec2i(floor(coordinate));
  let fraction = coordinate - vec2f(base);
  var value = 0.0;
  for (var row = -1; row <= 2; row++) {
    var horizontal = 0.0;
    let sourceY = u32(clamp(base.y + row, 0, i32(size.y) - 1));
    for (var column = -1; column <= 2; column++) {
      let sourceX = u32(clamp(base.x + column, 0, i32(size.x) - 1));
      horizontal += cubicWeight(f32(column) - fraction.x) *
        source[start + (sourceY * size.x + sourceX) * channels + channel];
    }
    value += cubicWeight(f32(row) - fraction.y) * horizontal;
  }
  return value;
}
`;

export const DEPTH_BILINEAR_WGSL = /* wgsl */ `
fn sampleAlignCorners(position: vec2u, size: vec2u, destinationSize: vec2u, channels: u32, channel: u32) -> f32 {
  let coordinate = min(vec2f(size - vec2u(1)), vec2f(position) *
    vec2f(size - vec2u(1)) / vec2f(max(destinationSize - vec2u(1), vec2u(1))));
  let first = vec2u(floor(coordinate));
  let second = min(first + vec2u(1), size - vec2u(1));
  let fraction = coordinate - vec2f(first);
  let top = mix(source[sourceOffset + (first.y * size.x + first.x) * channels + channel],
    source[sourceOffset + (first.y * size.x + second.x) * channels + channel], fraction.x);
  let bottom = mix(source[sourceOffset + (second.y * size.x + first.x) * channels + channel],
    source[sourceOffset + (second.y * size.x + second.x) * channels + channel], fraction.x);
  return mix(top, bottom, fraction.y);
}
`;

export const DEPTH_GELU_WGSL = /* wgsl */ `
fn gelu(value: f32) -> f32 {
  // Evaluate the complementary erf polynomial on the negative side to avoid cancellation.
  let magnitude = abs(value) * 0.7071067811865476;
  let reciprocal = 1.0 / (1.0 + 0.3275911 * magnitude);
  let complement = (((((1.061405429 * reciprocal - 1.453152027) * reciprocal +
    1.421413741) * reciprocal - 0.284496736) * reciprocal + 0.254829592) * reciprocal) *
    exp(-magnitude * magnitude);
  return 0.5 * value * select(complement, 2.0 - complement, value >= 0.0);
}
`;

export function getDepthLayerNormBody(width: number, firstRow: number): string {
  const scaleOperand = (name: string, offset: string) => /* wgsl */ `
let ${name}Unscaled = source[base + ${offset}];
let ${name}Bits = bitcast<u32>(${name}Unscaled);
let ${name}Exponent = (${name}Bits >> 23u) & 255u;
let ${name} = select(${name}Unscaled * rowScale, bitcast<f32>(${name}Bits - exponentShiftBits),
  ${name}Exponent > exponentShift && ${name}Exponent < 255u);
`;
  return /* wgsl */ `
let base = sourceOffset + (index + ${firstRow}u) * ${width}u;
var maximumExponent = 127u;
for (var channel = 0u; channel < ${width}u; channel++) {
  maximumExponent = max(maximumExponent, (bitcast<u32>(source[base + channel]) >> 23u) & 255u);
}
// Give normal scaled operands their new exponent as bits. Fast math can otherwise move
// a common float scale after subtraction and overflow for opposite-sign extremes.
// The fallback multiplier is normal even at the largest supported shift.
let exponentShift = min(maximumExponent - 127u, 126u);
let exponentShiftBits = exponentShift << 23u;
let rowScale = bitcast<f32>((127u - exponentShift) << 23u);
${scaleOperand('anchor', '0u')}
var total = 0.0;
for (var channel = 0u; channel < ${width}u; channel++) {
  ${scaleOperand('value', 'channel')}
  total += value - anchor;
}
let mean = total / ${width}.0;
var squared = 0.0;
for (var channel = 0u; channel < ${width}u; channel++) {
  ${scaleOperand('value', 'channel')}
  let centered = (value - anchor) - mean;
  squared += centered * centered;
}
let scaledEpsilon = sqrt(1e-6) * rowScale;
let variance = squared / ${width}.0 + scaledEpsilon * scaledEpsilon;
// Epsilon can underflow in scaled units for a large constant row, whose centered values are zero.
let inverseDeviation = inverseSqrt(select(variance, 1.0, variance == 0.0));
for (var channel = 0u; channel < ${width}u; channel++) {
  ${scaleOperand('value', 'channel')}
  let centered = (value - anchor) - mean;
  destination[destinationOffset + index * ${width}u + channel] =
    centered * inverseDeviation * gain[gainOffset + channel] + shift[shiftOffset + channel];
}
`;
}

export function getDepthAttentionKernel(tokens: number, width: number, heads: number) {
  const headWidth = width / heads;
  return {
    declarations: /* wgsl */ `
${getTesseraNanoSoftmaxDeclarations(tokens)}
const VALUE_CHANNEL_LANES = 4u;
const VALUE_KEY_LANES = ATTENTION_LANES / VALUE_CHANNEL_LANES;
`,
    body: /* wgsl */ `
if (workgroupIndex >= INVOCATION_COUNT / ATTENTION_LANES) { return; }
let lane = localInvocationIndex;
let head = workgroupIndex % ${heads}u;
let query = workgroupIndex / ${heads}u;
let headStart = head * ${headWidth}u;
let queryStart = projectionsOffset + query * ${3 * width}u + headStart;
let queryScale = inverseSqrt(${headWidth}.0);
var maximum = NEGATIVE_FLOAT_LIMIT;
for (var key = lane; key < TOKEN_CAPACITY; key += ATTENTION_LANES) {
  let keyStart = projectionsOffset + key * ${3 * width}u + ${width}u + headStart;
  var score = 0.0;
  for (var channel = 0u; channel < ${headWidth}u; channel++) {
    let scaledQuery = projections[queryStart + channel] * queryScale;
    score += scaledQuery * projections[keyStart + channel];
  }
  scores[key] = score;
  maximum = max(maximum, score);
}
let total = softmax(lane, TOKEN_CAPACITY, maximum);
// All lanes must read the softmax denominator before reusing its reduction array.
workgroupBarrier();
let channelLane = lane % VALUE_CHANNEL_LANES;
let keyLane = lane / VALUE_CHANNEL_LANES;
for (var tileStart = 0u; tileStart < ${headWidth}u; tileStart += VALUE_CHANNEL_LANES) {
  let channel = tileStart + channelLane;
  var partial = 0.0;
  if (channel < ${headWidth}u) {
    for (var key = keyLane; key < TOKEN_CAPACITY; key += VALUE_KEY_LANES) {
      let valueStart = projectionsOffset + key * ${3 * width}u + ${2 * width}u + headStart;
      partial += (scores[key] / total) * projections[valueStart + channel];
    }
  }
  totals[lane] = partial;
  workgroupBarrier();
  for (var stride = VALUE_KEY_LANES / 2u; stride > 0u; stride /= 2u) {
    if (keyLane < stride) { totals[lane] += totals[lane + stride * VALUE_CHANNEL_LANES]; }
    workgroupBarrier();
  }
  if (keyLane == 0u && channel < ${headWidth}u) {
    destination[destinationOffset + query * ${width}u + headStart + channel] = totals[lane];
  }
  // Hold the completed partials until every writer has consumed its sum.
  workgroupBarrier();
}
`
  };
}

/** Nonoverlapping ConvTranspose2d: exactly one source pixel contributes to each output pixel. */
export function getDepthTransposeConvolutionBody(
  width: number,
  channels: number,
  stride: number,
  biasStart: number
): string {
  return /* wgsl */ `
let channel = index % ${channels}u;
let pixel = index / ${channels}u;
let x = pixel % ${width * stride}u;
let y = pixel / ${width * stride}u;
let sourceBase = sourceOffset + ((y / ${stride}u) * ${width}u + x / ${stride}u) * ${channels}u;
let kernelCell = (y % ${stride}u) * ${stride}u + x % ${stride}u;
var value = 0.0;
for (var inputChannel = 0u; inputChannel < ${channels}u; inputChannel++) {
  let weightIndex = ((inputChannel * ${channels}u + channel) * ${stride ** 2}u) + kernelCell;
  value += source[sourceBase + inputChannel] * weights[weightsOffset + weightIndex];
}
destination[destinationOffset + index] = value + weights[weightsOffset + ${biasStart}u + channel];
`;
}
