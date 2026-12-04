// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  GPU_SPLAT_TRAINING_PROJECTION_CAMERA_GRADIENT_LENGTH,
  GPU_SPLAT_TRAINING_PROJECTION_MAXIMUM_SPLATS
} from './splat-training-projection-parameters';

export const SPLAT_TRAINING_CAMERA_SUM_WGSL = /* wgsl */ `
${GET_NAN_WGSL}
override SPLAT_COUNT: u32;
const MAXIMUM_SPLATS: u32 = ${GPU_SPLAT_TRAINING_PROJECTION_MAXIMUM_SPLATS}u;
const CAMERA_GRADIENT_WORDS: u32 = ${GPU_SPLAT_TRAINING_PROJECTION_CAMERA_GRADIENT_LENGTH}u;
const CAMERA_ROW_WORDS: u32 = ${GPU_SPLAT_TRAINING_PROJECTION_CAMERA_GRADIENT_LENGTH + 1}u;
// Nine little-endian limbs in units of 2^-149. The magnitude of 256 terms bounded by
// 2^118 fits in bits 0–275, leaving room for the sign in a 288-bit sum.
const CAMERA_SUM_LIMBS: u32 = 9u;

fn addTrainingCameraTerm(sum: ptr<function, array<u32, CAMERA_SUM_LIMBS>>, term: f32) {
  let bits = bitcast<u32>(term);
  let biasedExponent = (bits >> 23u) & 255u;
  let mantissa = (bits & 0x7fffffu) | select(0u, 0x800000u, biasedExponent != 0u);
  if (mantissa == 0u) { return; }
  let shift = max(1u, biasedExponent) - 1u;
  let firstLimb = shift / 32u;
  let bit = shift % 32u;
  let low = mantissa << bit;
  let high = (mantissa >> 1u) >> (31u - bit);
  let negative = (bits >> 31u) != 0u;
  var carry = select(0u, 1u, negative);
  for (var limb = firstLimb; limb < CAMERA_SUM_LIMBS; limb++) {
    let magnitude = select(0u, low, limb == firstLimb) | select(0u, high, limb == firstLimb + 1u);
    let addend = select(magnitude, ~magnitude, negative);
    let previous = (*sum)[limb];
    let partial = previous + addend;
    let total = partial + carry;
    carry = select(0u, 1u, partial < previous || total < partial);
    (*sum)[limb] = total;
  }
}

fn decodeTrainingCameraSum(sum: ptr<function, array<u32, CAMERA_SUM_LIMBS>>) -> f32 {
  let sign = (*sum)[CAMERA_SUM_LIMBS - 1u] & 0x80000000u;
  if (sign != 0u) {
    var carry = 1u;
    for (var limb = 0u; limb < CAMERA_SUM_LIMBS; limb++) {
      let inverted = ~(*sum)[limb];
      let magnitude = inverted + carry;
      carry = select(0u, 1u, magnitude < inverted);
      (*sum)[limb] = magnitude;
    }
  }
  var leading = 0u;
  for (var limb = 0u; limb < CAMERA_SUM_LIMBS; limb++) {
    let word = (*sum)[limb];
    if (word != 0u) { leading = limb * 32u + firstLeadingBit(word); }
  }
  if (leading <= 23u) { return bitcast<f32>(sign | (*sum)[0]); }
  let discarded = leading - 23u;
  let firstLimb = discarded / 32u;
  let bit = discarded % 32u;
  // leading <= 275, so firstLimb <= 7 and the next limb always exists.
  let significand = ((*sum)[firstLimb] >> bit) | (((*sum)[firstLimb + 1u] << 1u) << (31u - bit));
  let guardPosition = discarded - 1u;
  let guardLimb = guardPosition / 32u;
  let guardMask = 1u << (guardPosition % 32u);
  let hasGuard = ((*sum)[guardLimb] & guardMask) != 0u;
  var sticky = ((*sum)[guardLimb] & (guardMask - 1u)) != 0u;
  for (var limb = 0u; limb < CAMERA_SUM_LIMBS; limb++) {
    sticky = sticky || (limb < guardLimb && (*sum)[limb] != 0u);
  }
  let increment = select(0u, 1u, hasGuard && (sticky || (significand & 1u) != 0u));
  let rounded = ((leading - 22u) << 23u) + (significand - 0x800000u) + increment;
  return bitcast<f32>(sign | rounded);
}`;

export const SUM_SPLAT_TRAINING_CAMERA_BODY = /* wgsl */ `
  var sum: array<u32, CAMERA_SUM_LIMBS>;
  var rejected = 0u;
  for (var row = 0u; row < MAXIMUM_SPLATS; row++) {
    if (row >= SPLAT_COUNT) { break; }
    let rowWord = cameraPartialsOffset + row * CAMERA_ROW_WORDS;
    rejected += u32(cameraPartials[rowWord + CAMERA_GRADIENT_WORDS]);
    addTrainingCameraTerm(&sum, cameraPartials[rowWord + index]);
  }
  let completeResult = rejected == 0u;
  if (index == 0u) {
    complete[completeOffset] = select(0u, 1u, completeResult);
    publishedInvalidCount[publishedInvalidCountOffset] = rejected;
    approximation[approximationOffset] = 1u;
  }
  cameraGradients[cameraGradientsOffset + index] = select(getNaN(), decodeTrainingCameraSum(&sum), completeResult);
`;
