// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ResolvedImageDenseFeaturesModel} from './image-dense-features-parameters';

/** Independent row and column phases at patch centres, shared by all heads and blocks. */
export function getImageDenseFeaturesRotaryTableBody(
  patchColumns: number,
  patchRows: number,
  headWidth: number
): string {
  const half = headWidth / 2;
  const quarter = headWidth / 4;
  return /* wgsl */ `
let slot = (index / 2u) % ${half}u;
let patchIndex = index / ${headWidth}u;
let row = f32(patchIndex / ${patchColumns}u);
let column = f32(patchIndex % ${patchColumns}u);
let axis = select((column + 0.5) / ${patchColumns}.0, (row + 0.5) / ${patchRows}.0, slot < ${quarter}u);
let coordinate = 2.0 * axis - 1.0;
let period = pow(100.0, f32(slot % ${quarter}u) / ${quarter}.0);
let phase = 6.283185307179586 * coordinate / period;
destination[destinationOffset + index] = select(cos(phase), sin(phase), index % 2u == 1u);
`;
}

/** Fuse the QKV bias epilogue with rotation of the spatial query and key pairs. */
export function getImageDenseFeaturesProjectionBody(
  model: ResolvedImageDenseFeaturesModel
): string {
  const {embeddingWidth, headWidth, registerCount} = model;
  const half = headWidth / 2;
  return /* wgsl */ `
let token = index / ${3 * embeddingWidth}u;
let channel = index % ${3 * embeddingWidth}u;
let projection = channel / ${embeddingWidth}u;
let layerBias = select(bias[biasOffset + channel], 0.0, projection == 1u);
let value = source[sourceOffset + index] + layerBias;
if (token <= ${registerCount}u || projection == 2u) {
  destination[destinationOffset + index] = value;
  return;
}
let headChannel = channel % ${headWidth}u;
let pair = headChannel % ${half}u;
let first = index - headChannel + pair;
let secondHalf = headChannel >= ${half}u;
let other = select(first + ${half}u, first, secondHalf);
let otherBias = select(bias[biasOffset + other % ${3 * embeddingWidth}u], 0.0, projection == 1u);
let partner = source[sourceOffset + other] + otherBias;
let phase = rotaryOffset + (token - ${registerCount + 1}u) * ${headWidth}u + pair * 2u;
let sine = select(-rotary[phase + 1u], rotary[phase + 1u], secondHalf);
destination[destinationOffset + index] = value * rotary[phase] + partner * sine;
`;
}

/** One separable Keys cubic pass for antialiased DINOv2 learned positions. */
export function getImageDenseFeaturesAntialiasBody(
  inputSize: number,
  outputSize: number,
  channels: number,
  axis: 'columns' | 'rows',
  skipClass: boolean,
  patchColumns = outputSize
): string {
  const columnPass = axis === 'columns';
  // Clipped support is bounded by the source axis, even for strong downsampling.
  return /* wgsl */ `
let channel = index % ${channels}u;
let cell = index / ${channels}u;
let coordinate = ${columnPass ? `cell % ${patchColumns}u` : `cell / ${patchColumns}u`};
let scale = ${inputSize}.0 / ${outputSize}.0;
let stretch = max(1.0, scale);
let centre = (f32(coordinate) + 0.5) * scale - 0.5;
let first = max(0, i32(ceil(centre - 2.0 * stretch)));
let last = min(${inputSize - 1}, i32(floor(centre + 2.0 * stretch)));
let baseCell = ${columnPass ? `(cell / ${patchColumns}u) * ${inputSize}u` : `cell % ${patchColumns}u`};
let baseAddress = sourceOffset + (baseCell${skipClass ? ' + 1u' : ''}) * ${channels}u + channel;
let tapStride = ${(columnPass ? 1 : patchColumns) * channels}u;
let firstSample = source[baseAddress + u32(first) * tapStride];
var magnitude = abs(firstSample);
var constantSamples = true;
for (var tap = first + 1; tap <= last; tap++) {
  let sample = source[baseAddress + u32(tap) * tapStride];
  magnitude = max(magnitude, abs(sample));
  constantSamples = constantSamples && sample == firstSample;
}
// Preserve constants exactly, including values at the float32 limit.
if (constantSamples) {
  destination[destinationOffset + index] = firstSample;
  return;
}
// The uint32-addressed square table has fewer than 2^16 taps per axis.
// If a sample reaches 2^110, divide by 2^18 to keep every finite tap below 2^110.
// The Keys weights have magnitude at most one, so the weighted sum stays below 2^126.
let sampleScale = select(1.0, 262144.0, magnitude >= 1.298074214633707e33);
var weighted = 0.0;
var total = 0.0;
for (var tap = first; tap <= last; tap++) {
  let distance = abs(f32(tap) - centre) / stretch;
  let nearWeight = (1.5 * distance - 2.5) * distance * distance + 1.0;
  let farWeight = ((-0.5 * distance + 2.5) * distance - 4.0) * distance + 2.0;
  let weight = select(select(0.0, farWeight, distance < 2.0), nearWeight, distance < 1.0);
  let sample = source[baseAddress + u32(tap) * tapStride] / sampleScale;
  weighted += sample * weight;
  total += weight;
}
destination[destinationOffset + index] = (weighted / total) * sampleScale;
`;
}
