// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {TinyCLIPEncoderPlan} from './gpu-tinyclip-encoder';
import {TINYCLIP_WORKGROUP_SIZE} from './tinyclip-parameters';

export function getTinyCLIPTextShaders(
  tower: Extract<TinyCLIPEncoderPlan['tower'], {kind: 'text'}>,
  width: number
) {
  const {rowCount, vocabularySize, startTokenId, endTokenId} = tower;
  return {
    embedding: /* wgsl */ `
let row = index / ${width}u;
let channel = index % ${width}u;
let endPosition = endTokenPosition[endTokenPositionOffset];
var component = 0.0;
if (row <= endPosition) {
  let tokenId = min(tokenIds[tokenIdsOffset + row], ${vocabularySize - 1}u);
  component = tokenEmbedding[tokenEmbeddingOffset + tokenId * ${width}u + channel]
    + positionEmbedding[positionEmbeddingOffset + index];
}
destination[destinationOffset + index] = component;
`,
    causalMask: /* wgsl */ `
let queryRow = index / ${rowCount}u;
let keyRow = index % ${rowCount}u;
attentionMask[attentionMaskOffset + index] =
  bitcast<f32>(select(0u, 0xff800000u, keyRow > queryRow));
`,
    pool: /* wgsl */ `
let lane = localInvocationIndex;
let endPosition = endTokenPosition[endTokenPositionOffset];
var invalid = u32(endPosition == 0u || endPosition >= ${rowCount}u);
for (var row = lane; row < ${rowCount}u; row += ${TINYCLIP_WORKGROUP_SIZE}u) {
  if (row <= endPosition) {
    let tokenId = tokenIds[tokenIdsOffset + row];
    let expectedSpecial = select(${startTokenId}u, ${endTokenId}u, row == endPosition);
    let boundary = row == 0u || row == endPosition;
    let validToken = select(tokenId < ${vocabularySize}u
      && tokenId != ${startTokenId}u && tokenId != ${endTokenId}u, tokenId == expectedSpecial, boundary);
    invalid |= u32(!validToken);
  }
}
invalidTokens[lane] = invalid;
workgroupBarrier();
for (var stride = ${TINYCLIP_WORKGROUP_SIZE / 2}u; stride > 0u; stride >>= 1u) {
  if (lane < stride) { invalidTokens[lane] |= invalidTokens[lane + stride]; }
  workgroupBarrier();
}
let valid = invalidTokens[0] == 0u;
if (lane == 0u && !valid) { modelComplete[modelCompleteOffset] = 0u; }
for (var channel = lane; channel < ${width}u; channel += ${TINYCLIP_WORKGROUP_SIZE}u) {
  var component = 0.0;
  if (valid) {
    component = source[sourceOffset + endPosition * ${width}u + channel];
  }
  destination[destinationOffset + channel] = component;
}
`
  };
}

export function getTinyCLIPImageEmbeddingShader(width: number, patchCount: number): string {
  return /* wgsl */ `
let row = index / ${width}u;
let channel = index % ${width}u;
var component = classEmbedding[classEmbeddingOffset + channel];
if (row > 0u) {
  component = patches[patchesOffset + channel * ${patchCount}u + row - 1u];
}
destination[destinationOffset + index] = component + positionEmbedding[positionEmbeddingOffset + index];
`;
}

export function getTinyCLIPAttentionLayoutShader(
  width: number,
  headWidth: number,
  rows: number
): string {
  return /* wgsl */ `
let row = index / ${width}u;
let channel = index % ${width}u;
let head = channel / ${headWidth}u;
let headChannel = channel % ${headWidth}u;
let headIndex = (head * ${rows}u + row) * ${headWidth}u + headChannel;
`;
}

// Abramowitz and Stegun 7.1.26, evaluated directly as the positive-tail polynomial.
// The upstream ViT-8M/16 Text-3M config uses GELU with the Gaussian CDF.
export const TINYCLIP_GELU_BODY = /* wgsl */ `
let value = source[sourceOffset + index];
var activated = getNaN();
if (isFiniteValue(value)) {
  let absolute = abs(value) * 0.7071067812;
  // Beyond |value| = 16, the negative GELU tail is smaller than the least
  // float32 subnormal. Avoid squaring arbitrarily large activations.
  if (abs(value) >= 16.0) {
    activated = max(value, 0.0);
  } else {
    let inverse = 1.0 / (1.0 + 0.3275911 * absolute);
    let polynomial = ((((1.061405429 * inverse - 1.453152027) * inverse
      + 1.421413741) * inverse - 0.284496736) * inverse + 0.254829592) * inverse;
    let tailCoefficient = 0.5 * polynomial;
    let exponent = -absolute * absolute;
    if (value < -1.0) {
      // Include value in the coefficient before exponentiation so the
      // intermediate probability cannot underflow before the activation.
      activated = -exp(exponent + log(-value * tailCoefficient));
    } else {
      let tailProbability = tailCoefficient * exp(exponent);
      activated = value * select(tailProbability, 1.0 - tailProbability, value >= 0.0);
    }
  }
}
destination[destinationOffset + index] = activated;
`;

export function getTinyCLIPNormalizationShader(width: number): string {
  return /* wgsl */ `
let lane = localInvocationIndex;
var magnitude = 0.0;
for (var channel = lane; channel < ${width}u; channel += ${TINYCLIP_WORKGROUP_SIZE}u) {
  let value = pooledEmbedding[pooledEmbeddingOffset + channel];
  if (!isFiniteValue(value)) { magnitude = -1.0; }
  else if (magnitude >= 0.0) { magnitude = max(magnitude, abs(value)); }
}
parts[lane] = magnitude;
workgroupBarrier();
for (var stride = ${TINYCLIP_WORKGROUP_SIZE / 2}u; stride > 0u; stride >>= 1u) {
  if (lane < stride) {
    let left = parts[lane];
    let right = parts[lane + stride];
    parts[lane] = select(max(left, right), -1.0, min(left, right) < 0.0);
  }
  workgroupBarrier();
}
let maximum = parts[0];
workgroupBarrier();
let usable = maximum > 0.0 && modelComplete[modelCompleteOffset] == 1u;
var squareSum = 0.0;
if (usable) {
  for (var channel = lane; channel < ${width}u; channel += ${TINYCLIP_WORKGROUP_SIZE}u) {
    let scaled = pooledEmbedding[pooledEmbeddingOffset + channel] / maximum;
    squareSum += scaled * scaled;
  }
}
parts[lane] = squareSum;
workgroupBarrier();
for (var stride = ${TINYCLIP_WORKGROUP_SIZE / 2}u; stride > 0u; stride >>= 1u) {
  if (lane < stride) { parts[lane] += parts[lane + stride]; }
  workgroupBarrier();
}
let sum = parts[0];
let valid = usable && isFiniteValue(sum) && sum > 0.0;
for (var channel = lane; channel < ${width}u; channel += ${TINYCLIP_WORKGROUP_SIZE}u) {
  var value = 0.0;
  if (valid) { value = (pooledEmbedding[pooledEmbeddingOffset + channel] / maximum) * inverseSqrt(sum); }
  embedding[embeddingOffset + channel] = value;
}
if (lane == 0u) { complete[completeOffset] = u32(valid); }
`;
}
