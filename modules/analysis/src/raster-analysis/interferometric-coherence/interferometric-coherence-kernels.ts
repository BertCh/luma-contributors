// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {
  GET_QUIET_NAN_SEEDED_WGSL,
  GUARDED_ATAN2_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';

const LOAD_SOURCE_PAIR = /* wgsl */ `
fn loadPair(cellIndex: u32) -> vec4f {
  return vec4f(
    referenceReal[referenceRealOffset + cellIndex],
    referenceImaginary[referenceImaginaryOffset + cellIndex],
    secondaryReal[secondaryRealOffset + cellIndex],
    secondaryImaginary[secondaryImaginaryOffset + cellIndex]
  );
}`;

const LOAD_CALIBRATED_PAIR = /* wgsl */ `
fn addCalibrationOffset(product: f32, offset: f32, cellIndex: u32) -> f32 {
  if (!isFiniteValue(product) || !isFiniteValue(offset)) { return getQuietNaN(cellIndex); }
  return product + offset;
}

fn loadPair(cellIndex: u32) -> vec4f {
  let base = scaledComponentsOffset + cellIndex * 4u;
  return vec4f(
    addCalibrationOffset(scaledComponents[base], parameters[parametersOffset + 1u], cellIndex),
    addCalibrationOffset(scaledComponents[base + 1u], parameters[parametersOffset + 3u], cellIndex),
    addCalibrationOffset(scaledComponents[base + 2u], parameters[parametersOffset + 5u], cellIndex),
    addCalibrationOffset(scaledComponents[base + 3u], parameters[parametersOffset + 7u], cellIndex)
  );
}`;

export const COHERENCE_SCALE_DECLARATIONS = /* wgsl */ `
${GET_QUIET_NAN_SEEDED_WGSL}
${IS_FINITE_VALUE_WGSL}
${LOAD_SOURCE_PAIR}

fn scaleComponent(value: f32, scale: f32, cellIndex: u32) -> f32 {
  if (!isFiniteValue(value) || !isFiniteValue(scale)) { return getQuietNaN(cellIndex); }
  return value * scale;
}`;

// A storage boundary makes the product round to float32 before the focal pass adds the offset.
export const COHERENCE_SCALE_BODY = /* wgsl */ `
let pair = loadPair(index);
let base = scaledComponentsOffset + index * 4u;
scaledComponents[base] = scaleComponent(pair.x, parameters[parametersOffset], index);
scaledComponents[base + 1u] = scaleComponent(pair.y, parameters[parametersOffset + 2u], index);
scaledComponents[base + 2u] = scaleComponent(pair.z, parameters[parametersOffset + 4u], index);
scaledComponents[base + 3u] = scaleComponent(pair.w, parameters[parametersOffset + 6u], index);
`;

export function getInterferometricCoherenceDeclarations(
  width: number,
  height: number,
  radius: number,
  writePhase: boolean,
  hasCalibrationParameters: boolean
): string {
  return /* wgsl */ `
${GET_QUIET_NAN_SEEDED_WGSL}
${IS_FINITE_VALUE_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
${writePhase ? GUARDED_ATAN2_WGSL : ''}
const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
const RADIUS: u32 = ${radius}u;
const WINDOW_DIAMETER: u32 = ${2 * radius + 1}u;
const MINIMUM_NORMAL: f32 = bitcast<f32>(0x00800000u);
${writePhase ? 'const PI: f32 = 3.141592653589793;' : ''}

${hasCalibrationParameters ? LOAD_CALIBRATED_PAIR : LOAD_SOURCE_PAIR}

fn isPairValid(pair: vec4f) -> bool {
  return isFiniteValue(pair.x) && isFiniteValue(pair.y) &&
    isFiniteValue(pair.z) && isFiniteValue(pair.w);
}

// Adjust exponents before taking products. Dividing by a power of two preserves normal
// significands, and no floating-point reciprocal of a very small or large value is formed.
fn normalizeComponent(value: f32, peakExponent: i32) -> f32 {
  if (value == 0.0) { return 0.0; }
  let parts = frexp(value);
  return ldexp(parts.fract, parts.exp - peakExponent);
}

fn normalizeComplex(value: vec2f, peakExponent: i32) -> vec2f {
  return vec2f(
    normalizeComponent(value.x, peakExponent), normalizeComponent(value.y, peakExponent)
  );
}

fn addCrossTerm(total: vec2f, term: f32) -> vec2f {
  let rounded = total.x + term;
  return vec2f(rounded, total.y + getAdditionRoundingError(total.x, term, rounded));
}
`;
}

export function getInterferometricCoherenceBody(writePhase: boolean): string {
  return /* wgsl */ `
let column = index % WIDTH;
let row = index / WIDTH;
let left = min(column, RADIUS);
let above = min(row, RADIUS);
let firstColumn = column - left;
let firstRow = row - above;
let columnCount = left + min(WIDTH - 1u - column, RADIUS) + 1u;
let rowCount = above + min(HEIGHT - 1u - row, RADIUS) + 1u;

var pairCount = 0u;
var referencePeak = 0.0;
var secondaryPeak = 0.0;
for (var rowOffset = 0u; rowOffset < WINDOW_DIAMETER; rowOffset++) {
  if (rowOffset >= rowCount) { break; }
  let rowStart = (firstRow + rowOffset) * WIDTH + firstColumn;
  for (var columnOffset = 0u; columnOffset < WINDOW_DIAMETER; columnOffset++) {
    if (columnOffset >= columnCount) { break; }
    let pair = loadPair(rowStart + columnOffset);
    if (!isPairValid(pair)) { continue; }
    pairCount += 1u;
    referencePeak = max(referencePeak, max(abs(pair.x), abs(pair.y)));
    secondaryPeak = max(secondaryPeak, max(abs(pair.z), abs(pair.w)));
  }
}

// frexp is specified for normal values and zero. Count finite subnormal samples, but treat a
// window with only zero or subnormal components in either image as having unusable power.
let hasPower = referencePeak >= MINIMUM_NORMAL && secondaryPeak >= MINIMUM_NORMAL;
var coherenceMagnitude = getQuietNaN(index);
${writePhase ? 'var coherencePhase = getQuietNaN(index);' : ''}
if (hasPower) {
  let referenceExponent = frexp(referencePeak).exp;
  let secondaryExponent = frexp(secondaryPeak).exp;
  var referencePower = 0.0;
  var secondaryPower = 0.0;
  var crossReal = vec2f(0.0);
  var crossImaginary = vec2f(0.0);
  for (var rowOffset = 0u; rowOffset < WINDOW_DIAMETER; rowOffset++) {
    if (rowOffset >= rowCount) { break; }
    let rowStart = (firstRow + rowOffset) * WIDTH + firstColumn;
    for (var columnOffset = 0u; columnOffset < WINDOW_DIAMETER; columnOffset++) {
      if (columnOffset >= columnCount) { break; }
      let pair = loadPair(rowStart + columnOffset);
      if (!isPairValid(pair)) { continue; }
      let referenceValue = normalizeComplex(pair.xy, referenceExponent);
      let secondaryValue = normalizeComplex(pair.zw, secondaryExponent);
      referencePower += dot(referenceValue, referenceValue);
      secondaryPower += dot(secondaryValue, secondaryValue);
      crossReal = addCrossTerm(crossReal, referenceValue.x * secondaryValue.x);
      crossReal = addCrossTerm(crossReal, referenceValue.y * secondaryValue.y);
      crossImaginary = addCrossTerm(crossImaginary, referenceValue.y * secondaryValue.x);
      crossImaginary = addCrossTerm(crossImaginary, -(referenceValue.x * secondaryValue.y));
    }
  }
  coherenceMagnitude = 0.0;
  let crossSum = vec2f(crossReal.x + crossReal.y, crossImaginary.x + crossImaginary.y);
  let crossPeak = max(abs(crossSum.x), abs(crossSum.y));
  if (crossPeak > 0.0) {
    // Compute the complex norm at its own exponent so a small cross sum need not be squared.
    let crossExponent = frexp(crossPeak).exp;
    let normalizedCross = normalizeComplex(crossSum, crossExponent);
    let crossNorm = length(normalizedCross);
    let ratio = crossNorm / sqrt(referencePower * secondaryPower);
    let ratioParts = frexp(ratio);
    coherenceMagnitude = min(ldexp(ratioParts.fract, ratioParts.exp + crossExponent), 1.0);
    ${
      writePhase
        ? `if (normalizedCross.y == 0.0) {
      coherencePhase = select(0.0, PI, normalizedCross.x < 0.0);
    } else {
      coherencePhase = clamp(guardedAtan2(normalizedCross.y, normalizedCross.x), -PI, PI);
    }`
        : ''
    }
  }
}

magnitude[magnitudeOffset + index] = coherenceMagnitude;
validCount[validCountOffset + index] = pairCount;
validity[validityOffset + index] = select(0u, 1u, hasPower);
${writePhase ? 'phase[phaseOffset + index] = coherencePhase;' : ''}
`;
}
