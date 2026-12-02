// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {IS_FINITE_FLOAT_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {GPU_VIEW_FACTOR_MAXIMUM_SAMPLES_PER_ELEMENT} from './view-factor-radiosity-parameters';

export const SOLVE_CONTROL_WGSL = /* wgsl */ `
const RUNNING: u32 = 0u;
const ITERATION_COUNT: u32 = 1u;
const CONVERGED: u32 = 2u;
const LIMIT_REACHED: u32 = 3u;
const RESIDUAL_BITS: u32 = 4u;
const INPUT_INCOMPLETE: u32 = 5u;
const USABLE: u32 = 6u;
const NONFINITE_RESIDUAL: u32 = 0x7f800000u;
`;

export const RADIOSITY_CONTROL_LENGTH = 7;

// Allows small deviations from unit mass in stored Monte Carlo weights. The independent
// contraction check still requires an upper bound on reflectance times the row sum below one.
const ROW_SUM_ROUNDING_ALLOWANCE = 5e-4;
const ROW_SUM_UNIT = 2 ** 30;

export const PREPARE_RADIOSITY_WGSL = /* wgsl */ `
${IS_FINITE_FLOAT_WGSL}
${UINT64_WGSL}
override ELEMENT_COUNT: u32;
override CAPACITY: u32;
const MAXIMUM_ROW_HITS: u32 = ${GPU_VIEW_FACTOR_MAXIMUM_SAMPLES_PER_ELEMENT}u;
const MAXIMUM_ROW_SUM: f32 = ${1 + ROW_SUM_ROUNDING_ALLOWANCE};
const MAXIMUM_ROW_SUM_UNITS: u32 = ${Math.floor((1 + ROW_SUM_ROUNDING_ALLOWANCE) * ROW_SUM_UNIT)}u;

// Round each nonnegative term up to units of 2^-30. Inspect tiny values by bits so the
// upper bound also covers subnormal inputs on devices that flush float32 arithmetic.
fn upperRowSumUnits(value: f32) -> u32 {
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;
  if (magnitude < 0x30800000u) { return u32(magnitude != 0u); }
  return u32(ceil(value * ${ROW_SUM_UNIT}.0));
}
`;

export function getPrepareRadiosityBody(hasCapacity: boolean): string {
  return /* wgsl */ `
  if (certificate[certificateOffset] != 1u) {
    invalidRows[invalidRowsOffset + index] = 0u;
    return;
  }
  let first = offsets[offsetsOffset + index];
  let last = offsets[offsetsOffset + index + 1u];
  let usableElement = hitValidity[hitValidityOffset + index] != 0u;
  let source = materials[materialsOffset + 2u * index];
  let albedo = materials[materialsOffset + 2u * index + 1u];

  var valid = (index != 0u || first == 0u) && first <= last && last <= CAPACITY &&
    last - first <= MAXIMUM_ROW_HITS;
  if (!usableElement) {
    valid = valid && first == last;
  } else {
    valid = valid && isFiniteFloat(source) && bitcast<u32>(source) <= 0x80000000u &&
      isFiniteFloat(albedo) && bitcast<u32>(albedo) <= 0x80000000u && albedo < 1.0;
  }
  ${
    hasCapacity
      ? `
  if (valid && usableElement) {
    var upperSum = 0u;
    var previous = 0u;
    // contract-allow: single-invocation validation bounded by GPU_VIEW_FACTOR_MAXIMUM_SAMPLES_PER_ELEMENT
    for (var slot = first; slot < last; slot++) {
      let targetElement = targets[targetsOffset + slot];
      let weight = weights[weightsOffset + slot];
      let weightBits = bitcast<u32>(weight);
      let negativeWeight = weightBits > 0x80000000u;
      if (targetElement >= ELEMENT_COUNT || (slot > first && targetElement <= previous) ||
          !isFiniteFloat(weight) || negativeWeight || weight > MAXIMUM_ROW_SUM) {
        valid = false;
        break;
      }
      if (hitValidity[hitValidityOffset + targetElement] == 0u) {
        valid = false;
        break;
      }
      previous = targetElement;
      upperSum += upperRowSumUnits(weight);
      if (upperSum > MAXIMUM_ROW_SUM_UNITS) {
        valid = false;
        break;
      }
    }
    // All admitted integer products are below 2^61, so the high word tests the 2^60 bound exactly.
    valid = valid && multiplyUint32Wide(upperRowSumUnits(albedo), upperSum).x < 0x10000000u;
  }`
      : ''
  }
  invalidRows[invalidRowsOffset + index] = u32(!valid);
  materials[materialsOffset + 2u * index] = select(-1.0, source, valid && usableElement);
  materials[materialsOffset + 2u * index + 1u] = select(0.0, albedo, valid && usableElement);
  `;
}

export const EVALUATE_RADIOSITY_WGSL = /* wgsl */ `
${SOLVE_CONTROL_WGSL}
${IS_FINITE_FLOAT_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
`;

export function getEvaluateRadiosityBody(hasCapacity: boolean): string {
  return /* wgsl */ `
  let source = materials[materialsOffset + 2u * index];
  if (source < 0.0) {
    candidate[candidateOffset + index] = 0.0;
    residualRows[residualRowsOffset + index] = 0u;
    return;
  }

  var reflected = 0.0;
  ${
    hasCapacity
      ? `
  let albedo = materials[materialsOffset + 2u * index + 1u];
  if (albedo != 0.0) {
    reflected = albedo * incoming[incomingOffset + index];
  }`
      : ''
  }
  let next = source + reflected;
  candidate[candidateOffset + index] = next;
  if (!isFiniteFloat(next)) {
    residualRows[residualRowsOffset + index] = NONFINITE_RESIDUAL;
    return;
  }
  // E, reflected exchange and the current iterate are nonnegative. Cancel the
  // larger positive term against the iterate first so an arbitrarily smaller
  // normal term survives. Equal magnitudes can return the remainder directly.
  let current = estimate[estimateOffset + index];
  let sourceBits = bitcast<u32>(source) & 0x7fffffffu;
  let reflectedBits = bitcast<u32>(reflected) & 0x7fffffffu;
  let largerBits = max(sourceBits, reflectedBits);
  let smallerBits = min(sourceBits, reflectedBits);
  if (largerBits == (bitcast<u32>(current) & 0x7fffffffu)) {
    residualRows[residualRowsOffset + index] = smallerBits;
    return;
  }
  let largerTerm = bitcast<f32>(largerBits);
  let smallerTerm = bitcast<f32>(smallerBits);
  let difference = largerTerm - current;
  let differenceRoundingError = getAdditionRoundingError(largerTerm, -current, difference);
  let residual = abs((difference + smallerTerm) + differenceRoundingError);
  residualRows[residualRowsOffset + index] = select(NONFINITE_RESIDUAL, bitcast<u32>(residual),
    isFiniteFloat(residual));
  `;
}
