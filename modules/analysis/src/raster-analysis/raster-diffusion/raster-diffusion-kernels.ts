// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {IS_FINITE_VALUE_WGSL, IS_NAN_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  DIFFUSION_ADDITION_WGSL,
  DIFFUSION_PRODUCT_WGSL,
  DIFFUSION_SCALE_WGSL
} from './raster-diffusion-arithmetic-wgsl';
import {DIFFUSION_MINIMUM_POSITIVE_VALUE} from './raster-diffusion-parameters';

export const DIFFUSION_SETTINGS_LENGTH = 7;
export const DIFFUSION_CONTROL_LENGTH = 8;

export const DIFFUSION_SETTINGS_WGSL = /* wgsl */ `
const TIME_STEP: u32 = 0u;
const UNIFORM_DIFFUSIVITY: u32 = 1u;
const BOUNDARY_VALUE: u32 = 2u;
const SOLVER_TOLERANCE: u32 = 3u;
const MASS_TOLERANCE: u32 = 4u;
const DIFFUSIVITY_BOUND: u32 = 5u;
const CELL_AREA: u32 = 6u;
`;

const DIFFUSION_COEFFICIENT_WGSL = /* wgsl */ `
fn isDiffusionCoefficient(value: f32, maximum: f32) -> bool {
  let bits = bitcast<u32>(value);
  return bits <= (bitcast<u32>(maximum) & 0x7fffffffu) || bits == 0x80000000u;
}
`;

export const DIFFUSION_CONTROL_WGSL = /* wgsl */ `
const INVALID_COUNT: u32 = 0u;
const COMPLETED_STEPS: u32 = 1u;
const TOTAL_ITERATIONS: u32 = 2u;
const LOCAL_ITERATIONS: u32 = 3u;
const LIMIT_REACHED: u32 = 4u;
const SOLVING: u32 = 5u;
const CHANGED: u32 = 6u;
const CANDIDATE_INVALID_COUNT: u32 = 7u;
`;

export const DIFFUSION_DOMAIN_WGSL = /* wgsl */ `
const INACTIVE: u32 = 0u;
const EVOLVING: u32 = 1u;
const PINNED: u32 = 2u;
`;

export const DIFFUSION_GRID_WGSL = /* wgsl */ `
override WIDTH: u32;
override HEIGHT: u32;
fn isBoundary(cell: u32) -> bool {
  let column = cell % WIDTH;
  let row = cell / WIDTH;
  return column == 0u || row == 0u || column + 1u == WIDTH || row + 1u == HEIGHT;
}
// An off-grid face returns its center. The conductance pass gives it zero weight.
fn getNeighbor(cell: u32, face: u32) -> u32 {
  let column = cell % WIDTH;
  let row = cell / WIDTH;
  switch face {
    case 0u: { if (column > 0u) { return cell - 1u; } }
    case 1u: { if (column + 1u < WIDTH) { return cell + 1u; } }
    case 2u: { if (row > 0u) { return cell - WIDTH; } }
    default: { if (row + 1u < HEIGHT) { return cell + WIDTH; } }
  }
  return cell;
}
`;

export function getDiffusionSetupWGSL(hasDiffusivity: boolean) {
  return {
    declarations: /* wgsl */ `${DIFFUSION_SETTINGS_WGSL}
${DIFFUSION_CONTROL_WGSL}
${IS_FINITE_VALUE_WGSL}
${DIFFUSION_SCALE_WGSL}
${DIFFUSION_PRODUCT_WGSL}
${hasDiffusivity ? '' : DIFFUSION_COEFFICIENT_WGSL}
override MAXIMUM_TIME_STEP: f32;
override MAXIMUM_DIFFUSIVITY: f32;
override MINIMUM_CELL_SIZE: f32;`,
    body: /* wgsl */ `
  let timeStep = parameters[parametersOffset];
  let uniformDiffusivity = parameters[parametersOffset + 1u];
  let boundaryValue = parameters[parametersOffset + 2u];
  let solverTolerance = parameters[parametersOffset + 3u];
  let packedMassTolerance = parameters[parametersOffset + 4u];
  let massTolerance = select(packedMassTolerance, 0.0, bitcast<u32>(packedMassTolerance) == 0x80000000u);
  let packedCellSize = parameters[parametersOffset + 5u];
  let cellSize = select(packedCellSize, MINIMUM_CELL_SIZE, bitcast<u32>(packedCellSize) == 0u);
  var cellArea = 0.0;
  if (isFiniteValue(cellSize) && cellSize >= MINIMUM_CELL_SIZE) {
    let area = multiplyDiffusionFloats(cellSize, cellSize, 0);
    cellArea = area.value;
  }
  let valid =
    isFiniteValue(timeStep) && timeStep >= ${DIFFUSION_MINIMUM_POSITIVE_VALUE} &&
    timeStep <= MAXIMUM_TIME_STEP &&
    isFiniteValue(cellArea) && cellArea >= ${DIFFUSION_MINIMUM_POSITIVE_VALUE} &&
    isFiniteValue(boundaryValue) &&
    isFiniteValue(solverTolerance) && solverTolerance >= 0.0 &&
    isFiniteValue(massTolerance) && massTolerance >= 0.0 && massTolerance <= 1.0
    ${hasDiffusivity ? '' : '&& isDiffusionCoefficient(uniformDiffusivity, MAXIMUM_DIFFUSIVITY)'};
  settings[settingsOffset + TIME_STEP] = select(0.0, timeStep, valid);
  settings[settingsOffset + UNIFORM_DIFFUSIVITY] = uniformDiffusivity;
  settings[settingsOffset + BOUNDARY_VALUE] = boundaryValue;
  settings[settingsOffset + SOLVER_TOLERANCE] = solverTolerance;
  settings[settingsOffset + MASS_TOLERANCE] = massTolerance;
  settings[settingsOffset + DIFFUSIVITY_BOUND] = MAXIMUM_DIFFUSIVITY;
  settings[settingsOffset + CELL_AREA] = select(1.0, cellArea, valid);
  atomicStore(&control[controlOffset + INVALID_COUNT], u32(!valid));
  atomicStore(&control[controlOffset + COMPLETED_STEPS], 0u);
  atomicStore(&control[controlOffset + TOTAL_ITERATIONS], 0u);
  atomicStore(&control[controlOffset + LOCAL_ITERATIONS], 0u);
  atomicStore(&control[controlOffset + LIMIT_REACHED], 0u);
  atomicStore(&control[controlOffset + SOLVING], 0u);
  atomicStore(&control[controlOffset + CHANGED], 0u);
  atomicStore(&control[controlOffset + CANDIDATE_INVALID_COUNT], 0u);`
  };
}

export function getDiffusionDomainWGSL(options: {
  hasValidity: boolean;
  hasDiffusivity: boolean;
  hasSource: boolean;
  dirichlet: boolean;
}) {
  return {
    declarations: /* wgsl */ `${options.dirichlet ? DIFFUSION_GRID_WGSL : ''}
${DIFFUSION_DOMAIN_WGSL}
${DIFFUSION_SETTINGS_WGSL}
${DIFFUSION_CONTROL_WGSL}
${IS_NAN_VALUE_WGSL}
${IS_FINITE_VALUE_WGSL}
${options.hasDiffusivity ? DIFFUSION_COEFFICIENT_WGSL : ''}
${
  options.hasSource
    ? `${DIFFUSION_SCALE_WGSL}
${DIFFUSION_PRODUCT_WGSL}`
    : ''
}`,
    body: /* wgsl */ `
  let value = state[stateOffset + index];
  domain[domainOffset + index] = INACTIVE;
  forcing[forcingOffset + index] = 0.0;
  if (isNanValue(value) ${options.hasValidity ? '|| validity[validityOffset + index] == 0u' : ''}) { return; }
  let pinned = ${options.dirichlet ? 'isBoundary(index)' : 'false'};
  domain[domainOffset + index] = select(EVOLVING, PINNED, pinned);
  var valid = isFiniteValue(value);
  ${
    options.hasDiffusivity
      ? `
  let coefficient = diffusivity[diffusivityOffset + index];
  valid = valid && isDiffusionCoefficient(coefficient, settings[settingsOffset + DIFFUSIVITY_BOUND]);`
      : ''
  }
  ${
    options.hasSource
      ? `
  if (!pinned) {
    let rate = sourceRate[sourceRateOffset + index];
    if (!isFiniteValue(rate)) {
      valid = false;
    } else {
      let increment = multiplyDiffusionFloats(settings[settingsOffset + TIME_STEP], rate, 0);
      valid = valid && increment.valid != 0u;
      forcing[forcingOffset + index] = increment.value;
    }
  }`
      : ''
  }
  if (!valid) { atomicAdd(&control[controlOffset + INVALID_COUNT], 1u); }`
  };
}

export function getDiffusionWeightsWGSL(hasDiffusivity: boolean) {
  return {
    declarations: /* wgsl */ `${DIFFUSION_GRID_WGSL}
${DIFFUSION_DOMAIN_WGSL}
${DIFFUSION_SETTINGS_WGSL}
${DIFFUSION_CONTROL_WGSL}
${DIFFUSION_SCALE_WGSL}
override MAXIMUM_WEIGHT: f32;

fn getDiffusionFaceWeight(first: f32, second: f32, time: DiffusionFloatParts,
    area: DiffusionFloatParts) -> DiffusionArithmeticResult {
  let firstBits = bitcast<u32>(first) & 0x7fffffffu;
  let secondBits = bitcast<u32>(second) & 0x7fffffffu;
  let smaller = splitDiffusionFloat(bitcast<f32>(min(firstBits, secondBits)));
  if (smaller.fraction == 0.0) { return DiffusionArithmeticResult(0.0, 1u); }
  let larger = splitDiffusionFloat(bitcast<f32>(max(firstBits, secondBits)));
  let gap = smaller.exponent - larger.exponent;
  // Terms below this range cannot affect the float32 denominator 1 + ratio.
  var ratio = 0.0;
  if (gap >= -25) {
    let scaledRatio = scaleDiffusionFloat(smaller.fraction / larger.fraction, gap);
    ratio = scaledRatio.value;
  }
  let fraction = (time.fraction * smaller.fraction) * (2.0 / (1.0 + ratio)) / area.fraction;
  let weight = scaleDiffusionFloat(fraction, time.exponent + smaller.exponent - area.exponent);
  // The construction envelope bounds the exact weight. Clamp division rounding at its edge.
  if (weight.valid == 0u || (bitcast<u32>(weight.value) & 0x7fffffffu) > bitcast<u32>(MAXIMUM_WEIGHT)) {
    return DiffusionArithmeticResult(MAXIMUM_WEIGHT, 1u);
  }
  // A positive weight rounded to zero can still give a representable flux for a large state.
  return DiffusionArithmeticResult(weight.value, u32(bitcast<u32>(weight.value) != 0u));
}`,
    body: /* wgsl */ `
  let time = splitDiffusionFloat(settings[settingsOffset + TIME_STEP]);
  let area = splitDiffusionFloat(settings[settingsOffset + CELL_AREA]);
  ${
    hasDiffusivity
      ? 'let coefficient = diffusivity[diffusivityOffset + index];'
      : `let coefficient = settings[settingsOffset + UNIFORM_DIFFUSIVITY];
  let uniformWeight = getDiffusionFaceWeight(coefficient, coefficient, time, area);`
  }
  var valid = true;
  for (var face = 0u; face < 4u; face += 1u) {
    let neighbor = getNeighbor(index, face);
    var weight = DiffusionArithmeticResult(0.0, 1u);
    if (neighbor != index && domain[domainOffset + index] == EVOLVING &&
        domain[domainOffset + neighbor] != INACTIVE) {
      weight = ${hasDiffusivity ? 'getDiffusionFaceWeight(coefficient, diffusivity[diffusivityOffset + neighbor], time, area)' : 'uniformWeight'};
    }
    faces[facesOffset + 4u * index + face] = weight.value;
    valid = valid && weight.valid != 0u;
  }
  if (!valid) { atomicAdd(&control[controlOffset + INVALID_COUNT], 1u); }`
  };
}

const DIFFUSION_EXPLICIT_WGSL = /* wgsl */ `
fn getDiffusionExplicitValue(cell: u32, previous: f32, weights: vec4f, centerWeight: f32,
    power: i32) -> DiffusionArithmeticResult {
  // A dominant center retains accuracy for small fluxes; near the stability limit a
  // direct weighted stencil avoids cancelling the center against rounded differences.
  let useStencil = centerWeight <= 0.5;
  var minimum = previous;
  var maximum = previous;
  var value = DiffusionArithmeticResult(0.0, 1u);
  if (useStencil) { value = multiplyDiffusionFloats(previous, centerWeight, power); }
  for (var face = 0u; face < 4u; face += 1u) {
    let weight = weights[face];
    if (bitcast<u32>(weight) != 0u) {
      let sampleValue = getDiffusionNeighborValue(cell, face);
      minimum = min(minimum, sampleValue);
      maximum = max(maximum, sampleValue);
      var contribution: DiffusionArithmeticResult;
      if (useStencil) {
        contribution = multiplyDiffusionFloats(sampleValue, weight, power);
      } else {
        contribution = getDiffusionWeightedDifference(sampleValue, previous, weight, power);
      }
      if (contribution.valid == 0u) { return contribution; }
      value = addDiffusionFloats(value.value, contribution.value);
      if (value.valid == 0u) { return value; }
    }
  }
  if (!useStencil) {
    let scaledPrevious = scaleDiffusionFloat(previous, power);
    value = addDiffusionFloats(scaledPrevious.value, value.value);
    if (value.valid == 0u) { return value; }
  }
  // The source-free result lies inside the stencil range, including exact constant fields.
  let lower = scaleDiffusionFloat(minimum, power);
  let upper = scaleDiffusionFloat(maximum, power);
  return scaleDiffusionFloat(clamp(value.value, lower.value, upper.value), -power);
}`;

const DIFFUSION_IMPLICIT_WGSL = /* wgsl */ `${ADDITION_ROUNDING_ERROR_WGSL}
fn getDiffusionCorrection(cell: u32, previous: f32, weights: vec4f, inverseDiagonal: f32,
    power: i32) -> DiffusionArithmeticResult {
  var correction = getDiffusionWeightedDifference(state[stateOffset + cell], previous, inverseDiagonal, power);
  if (correction.valid == 0u) { return correction; }
  // Recover each addition's float32 rounding error before larger terms can cancel.
  var roundingError = 0.0;
  for (var face = 0u; face < 4u; face += 1u) {
    if (bitcast<u32>(weights[face]) != 0u) {
      let weight = multiplyDiffusionFloats(weights[face], inverseDiagonal, 0);
      // A zero scaled weight would silently remove an open face before applying its gradient.
      if (bitcast<u32>(weight.value) == 0u) { return DiffusionArithmeticResult(0.0, 0u); }
      let sampleValue = getDiffusionNeighborValue(cell, face);
      let flux = getDiffusionWeightedDifference(sampleValue, previous, weight.value, power);
      if (flux.valid == 0u) { return flux; }
      let next = addDiffusionFloats(correction.value, flux.value);
      if (next.valid == 0u) { return next; }
      roundingError += getAdditionRoundingError(correction.value, flux.value, next.value);
      correction = next;
    }
  }
  let sourceCorrection = multiplyDiffusionFloats(forcing[forcingOffset + cell], inverseDiagonal, power);
  let total = addDiffusionFloats(correction.value, sourceCorrection.value);
  if (total.valid == 0u) { return total; }
  roundingError += getAdditionRoundingError(correction.value, sourceCorrection.value, total.value);
  return addDiffusionFloats(total.value, roundingError);
}`;

export function getDiffusionUpdateWGSL(implicit: boolean) {
  return {
    declarations: /* wgsl */ `${DIFFUSION_GRID_WGSL}
${DIFFUSION_DOMAIN_WGSL}
${DIFFUSION_SETTINGS_WGSL}
${DIFFUSION_CONTROL_WGSL}
${DIFFUSION_SCALE_WGSL}
${DIFFUSION_PRODUCT_WGSL}
${DIFFUSION_ADDITION_WGSL}

fn getDiffusionNeighborValue(cell: u32, face: u32) -> f32 {
  let neighbor = getNeighbor(cell, face);
  return select(estimate[estimateOffset + neighbor], settings[settingsOffset + BOUNDARY_VALUE],
    domain[domainOffset + neighbor] == PINNED);
}
${implicit ? DIFFUSION_IMPLICIT_WGSL : DIFFUSION_EXPLICIT_WGSL}`,
    body: /* wgsl */ `
  let cellType = domain[domainOffset + index];
  let previous = estimate[estimateOffset + index];
  if (cellType == INACTIVE) {
    candidate[candidateOffset + index] = previous;
    return;
  }
  if (cellType == PINNED) {
    candidate[candidateOffset + index] = settings[settingsOffset + BOUNDARY_VALUE];
    return;
  }
  let base = facesOffset + 4u * index;
  let weights = vec4f(faces[base], faces[base + 1u], faces[base + 2u], faces[base + 3u]);
  ${implicit ? DIFFUSION_IMPLICIT_UPDATE_WGSL : DIFFUSION_EXPLICIT_UPDATE_WGSL}`
  };
}

const DIFFUSION_EXPLICIT_UPDATE_WGSL = /* wgsl */ `
  // Sum deficits from the face stability limit to retain a small positive center weight.
  let centerWeight = (((0.25 - weights.x) + (0.25 - weights.y)) + (0.25 - weights.z)) +
    (0.25 - weights.w);
  var diffused = getDiffusionExplicitValue(index, previous, weights, centerWeight, 0);
  if (diffused.valid == 0u) {
    // Quarter units keep the weighted sum and the extreme signed inputs in range.
    diffused = getDiffusionExplicitValue(index, previous, weights, centerWeight, -2);
  }
  var updated = diffused;
  if (diffused.valid != 0u) {
    updated = addDiffusionFloats(diffused.value, forcing[forcingOffset + index]);
  }
  if (updated.valid == 0u) {
    atomicAdd(&control[controlOffset + INVALID_COUNT], 1u);
    candidate[candidateOffset + index] = previous;
    return;
  }
  candidate[candidateOffset + index] = updated.value;`;

const DIFFUSION_IMPLICIT_UPDATE_WGSL = /* wgsl */ `
  let inverseDiagonal = 1.0 / (1.0 + ((weights.x + weights.y) + weights.z) + weights.w);
  var power = 0;
  var correction = getDiffusionCorrection(index, previous, weights, inverseDiagonal, power);
  if (correction.valid == 0u) {
    // Scale the residual to quarter units before attempting cancellation with the old value.
    power = -2;
    correction = getDiffusionCorrection(index, previous, weights, inverseDiagonal, power);
  }
  if (correction.valid == 0u) {
    atomicAdd(&control[controlOffset + INVALID_COUNT], 1u);
    candidate[candidateOffset + index] = previous;
    return;
  }
  // The global residual decides acceptance even when a cell's candidate rounds back to previous.
  let tolerance = scaleDiffusionFloat(settings[settingsOffset + SOLVER_TOLERANCE], power);
  if (abs(correction.value) > tolerance.value) { atomicOr(&control[controlOffset + CHANGED], 1u); }
  let scaledPrevious = scaleDiffusionFloat(previous, power);
  let scaledCandidate = addDiffusionFloats(scaledPrevious.value, correction.value);
  if (scaledCandidate.valid != 0u) {
    let updated = scaleDiffusionFloat(scaledCandidate.value, -power);
    if (updated.valid != 0u) {
      candidate[candidateOffset + index] = updated.value;
      return;
    }
  }
  atomicAdd(&control[controlOffset + CANDIDATE_INVALID_COUNT], 1u);
  candidate[candidateOffset + index] = previous;`;
