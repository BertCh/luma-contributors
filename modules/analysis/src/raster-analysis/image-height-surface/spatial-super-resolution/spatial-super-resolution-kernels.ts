// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {IS_FINITE_VALUE_BITS_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  GPU_RASTER_SPATIAL_SUPER_RESOLUTION_FACTOR,
  GPU_RASTER_SPATIAL_SUPER_RESOLUTION_PARAMETER_LENGTH
} from './spatial-super-resolution-parameters';

const COEFFICIENT_COUNT = GPU_RASTER_SPATIAL_SUPER_RESOLUTION_PARAMETER_LENGTH - 1;

export const SUPER_RESOLUTION_PREPARE_BODY = /* wgsl */ `
// Validate encoded gains before the GPU can flush a subnormal to zero.
let magnitudeMask = vec4u(0x7fffffffu);
let firstMagnitudes = vec4u(parameters[parametersOffset], parameters[parametersOffset + 1u],
  parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]) & magnitudeMask;
let lastMagnitudes = vec4u(parameters[parametersOffset + 4u], parameters[parametersOffset + 5u],
  parameters[parametersOffset + 6u], parameters[parametersOffset + 7u]) & magnitudeMask;
let minimumNormalGain = vec4u(0x00800000u);
let maximumGain = vec4u(0x3f800000u);
let gainsUsable = all(firstMagnitudes <= maximumGain) && all(lastMagnitudes <= maximumGain) &&
  all(select(firstMagnitudes, minimumNormalGain, firstMagnitudes == vec4u(0u)) >= minimumNormalGain) &&
  all(select(lastMagnitudes, minimumNormalGain, lastMagnitudes == vec4u(0u)) >= minimumNormalGain);
let limitWord = parameters[parametersOffset + ${COEFFICIENT_COUNT}u];
let usable = gainsUsable && ((limitWord & 0x7fffffffu) == 0u ||
  (limitWord >= 0x00800000u && limitWord <= 0x7f7fffffu));
complete[completeOffset] = u32(usable);
approximation[approximationOffset] = u32(usable && HAS_INSERTED_CELLS != 0u);
`;

export function getSuperResolutionWGSL(hasSourceValidity: boolean, noDataWord?: number): string {
  return /* wgsl */ `
override SOURCE_WIDTH: u32;
override SOURCE_HEIGHT: u32;
override OUTPUT_WIDTH: u32;
override PHASE_SHIFT: u32;
const REFINEMENT_FACTOR = ${GPU_RASTER_SPATIAL_SUPER_RESOLUTION_FACTOR}u;
const MISSING_WORD = 0x7fc00000u;
const MAXIMUM_FLOAT = 0x1.fffffep127f;

struct AxisSupport {
  nearest: u32,
  phase: u32,
  lower: u32,
  upper: u32,
  fraction: f32,
}

fn getAxisSupport(coordinate: u32, extent: u32) -> AxisSupport {
  let shifted = coordinate + PHASE_SHIFT;
  let nearest = shifted / REFINEMENT_FACTOR;
  let phase = shifted % REFINEMENT_FACTOR;
  // At the clamped edge or at an exact source center, only one index has positive weight.
  if (phase == 0u && nearest > 0u) {
    return AxisSupport(nearest, phase, nearest - 1u, nearest, 2.0 / 3.0);
  }
  if (phase == 2u && nearest + 1u < extent) {
    return AxisSupport(nearest, phase, nearest, nearest + 1u, 1.0 / 3.0);
  }
  return AxisSupport(nearest, phase, nearest, nearest, 0.0);
}

${IS_FINITE_VALUE_BITS_WGSL}

fn isSourceWordUsable(sourceIndex: u32, word: u32) -> bool {
  return isFiniteValueBits(word)
    ${hasSourceValidity ? '&& sourceValidity[sourceValidityOffset + sourceIndex] != 0u' : ''}
    ${
      noDataWord === undefined
        ? ''
        : noDataWord === 0
          ? '&& (word & 0x7fffffffu) != 0u'
          : `&& word != ${noDataWord}u`
    };
}

fn loadSourceWord(sourceIndex: u32) -> u32 {
  let word = sourceValues[sourceValuesOffset + sourceIndex];
  return select(MISSING_WORD, word, isSourceWordUsable(sourceIndex, word));
}

fn interpolate(first: f32, second: f32, fraction: f32) -> f32 {
  // Use the difference form for like signs (including equal values). With opposite signs,
  // scale each value before adding so the difference of two finite extremes cannot overflow.
  if (((bitcast<u32>(first) ^ bitcast<u32>(second)) & 0x80000000u) != 0u) {
    return first * (1.0 - fraction) + second * fraction;
  }
  return first + (second - first) * fraction;
}

fn interpolateWords(firstWord: u32, secondWord: u32, fraction: f32) -> u32 {
  if (!isFiniteValueBits(firstWord) || !isFiniteValueBits(secondWord)) { return MISSING_WORD; }
  return bitcast<u32>(interpolate(bitcast<f32>(firstWord), bitcast<f32>(secondWord), fraction));
}

fn interpolateRow(columns: AxisSupport, row: u32) -> u32 {
  let rowStart = row * SOURCE_WIDTH;
  let firstWord = loadSourceWord(rowStart + columns.lower);
  if (columns.lower == columns.upper) { return firstWord; }
  return interpolateWords(firstWord, loadSourceWord(rowStart + columns.upper), columns.fraction);
}

fn getAxisResidual(center: f32, beforeIndex: u32, afterIndex: u32) -> f32 {
  let beforeWord = loadSourceWord(beforeIndex);
  let afterWord = loadSourceWord(afterIndex);
  if (beforeWord == MISSING_WORD || afterWord == MISSING_WORD) { return 0.0; }
  let scaledCenter = center * 0.25;
  let beforeDifference = bitcast<f32>(beforeWord) * 0.25 - scaledCenter;
  let afterDifference = bitcast<f32>(afterWord) * 0.25 - scaledCenter;
  return beforeDifference + afterDifference;
}

fn addResidual(base: f32, residual: f32) -> f32 {
  // Adding rounded headroom back to the base can overflow. Return the endpoint directly.
  if (base > 0.0 && residual >= MAXIMUM_FLOAT - base) {
    return MAXIMUM_FLOAT;
  }
  if (base < 0.0 && residual <= -MAXIMUM_FLOAT - base) {
    return -MAXIMUM_FLOAT;
  }
  return base + residual;
}

fn writeInsertedCell(index: u32, word: u32) {
  let usable = isFiniteValueBits(word);
  values[valuesOffset + index] = select(MISSING_WORD, word, usable);
  validity[validityOffset + index] = u32(usable);
  synthesized[synthesizedOffset + index] = u32(usable);
}
`;
}

export const SUPER_RESOLUTION_PUBLISH_BODY = /* wgsl */ `
let columns = getAxisSupport(index % OUTPUT_WIDTH, SOURCE_WIDTH);
let rows = getAxisSupport(index / OUTPUT_WIDTH, SOURCE_HEIGHT);
let sourceIndex = rows.nearest * SOURCE_WIDTH + columns.nearest;
if (columns.phase == 1u && rows.phase == 1u) {
  // Preserve every anchor word. Keep its validity independent from the raw payload.
  let word = sourceValues[sourceValuesOffset + sourceIndex];
  values[valuesOffset + index] = word;
  validity[validityOffset + index] = u32(isSourceWordUsable(sourceIndex, word));
  synthesized[synthesizedOffset + index] = 0u;
  return;
}
if (complete[completeOffset] != 1u) {
  writeInsertedCell(index, MISSING_WORD);
  return;
}

var baseWord = interpolateRow(columns, rows.lower);
if (rows.lower != rows.upper) {
  baseWord = interpolateWords(baseWord, interpolateRow(columns, rows.upper), rows.fraction);
}
if (!isFiniteValueBits(baseWord)) {
  writeInsertedCell(index, MISSING_WORD);
  return;
}
let phase = rows.phase * REFINEMENT_FACTOR + columns.phase;
let coefficient = bitcast<f32>(parameters[parametersOffset + phase - u32(phase > 4u)]);
let maximumResidual = bitcast<f32>(parameters[parametersOffset + ${COEFFICIENT_COUNT}u]);
if (coefficient == 0.0 || maximumResidual == 0.0) {
  writeInsertedCell(index, baseWord);
  return;
}
let center = bitcast<f32>(loadSourceWord(sourceIndex));
var horizontal = 0.0;
var vertical = 0.0;
if (columns.nearest > 0u && columns.nearest + 1u < SOURCE_WIDTH) {
  horizontal = getAxisResidual(center, sourceIndex - 1u, sourceIndex + 1u);
}
if (rows.nearest > 0u && rows.nearest + 1u < SOURCE_HEIGHT) {
  vertical = getAxisResidual(center, sourceIndex - SOURCE_WIDTH, sourceIndex + SOURCE_WIDTH);
}
let residual = clamp(coefficient * (horizontal * 0.5 + vertical * 0.5),
  -maximumResidual, maximumResidual);
let value = addResidual(bitcast<f32>(baseWord), residual);
writeInsertedCell(index, bitcast<u32>(value));
`;
