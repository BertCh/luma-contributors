// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {MULTIPLICATION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/multiplication-rounding-error-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  ACOUSTIC_WAVE_PARAMETER_SLOTS,
  GPU_ACOUSTIC_WAVE_MAXIMUM_AMPLITUDE,
  GPU_ACOUSTIC_WAVE_VOLUME_MAXIMUM_AMPLITUDE
} from './acoustic-wave-parameters';

export const ACOUSTIC_WAVE_CONTROL_WORD_COUNT = 4;
export const ACOUSTIC_WAVE_CONTROL_WGSL = /* wgsl */ `
const COMPLETED_STEPS = 0u;
const AVAILABLE_STEPS = 1u;
const TRIAL_FAILED = 2u;
const INITIAL_VALID = 3u;
`;

export const ACOUSTIC_WAVE_GRID_WGSL = /* wgsl */ `
override WIDTH: u32;
override HEIGHT: u32;

fn hasNextColumn(cell: u32) -> bool {
  return cell % WIDTH + 1u < WIDTH;
}
fn hasNextRow(cell: u32) -> bool {
  return cell / WIDTH + 1u < HEIGHT;
}
`;

const ACOUSTIC_WAVE_ABSOLUTE_AMPLITUDE_WGSL = /* wgsl */ `
fn isUsableAmplitude(value: f32) -> bool {
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;`;

export const ACOUSTIC_WAVE_AMPLITUDE_WGSL = /* wgsl */ `${ACOUSTIC_WAVE_ABSOLUTE_AMPLITUDE_WGSL}
  return magnitude <= bitcast<u32>(0x1p${Math.log2(GPU_ACOUSTIC_WAVE_MAXIMUM_AMPLITUDE)}f);
}
`;

export const ACOUSTIC_WAVE_VOLUME_AMPLITUDE_WGSL = /* wgsl */ `${ACOUSTIC_WAVE_ABSOLUTE_AMPLITUDE_WGSL}
  return magnitude <= bitcast<u32>(0x1p${Math.log2(GPU_ACOUSTIC_WAVE_VOLUME_MAXIMUM_AMPLITUDE)}f);
}
`;

export const ACOUSTIC_WAVE_PREPARE_WGSL = /* wgsl */ `
${ACOUSTIC_WAVE_GRID_WGSL}
${ACOUSTIC_WAVE_AMPLITUDE_WGSL}
${IS_FINITE_VALUE_WGSL}
override MINIMUM_SOUND_SPEED: f32;
override MAXIMUM_SOUND_SPEED: f32;

fn isInitialCellUsable(cell: u32, speed: f32) -> bool {
  if (speedValidity[speedValidityOffset + cell] == 0u ||
      !isFiniteValue(speed) || speed < MINIMUM_SOUND_SPEED || speed > MAXIMUM_SOUND_SPEED) {
    return false;
  }
  if (!isUsableAmplitude(pressure[pressureOffset + cell])) { return false; }
  let faceWord = velocityOffset + 2u * cell;
  if (hasNextColumn(cell) && !isRigid(cell + 1u) &&
      !isUsableAmplitude(velocity[faceWord])) { return false; }
  if (hasNextRow(cell) && !isRigid(cell + WIDTH) &&
      !isUsableAmplitude(velocity[faceWord + 1u])) { return false; }
  return true;
}
`;

export const ACOUSTIC_WAVE_DAMPED_UPDATE_WGSL = /* wgsl */ `fn getDampedUpdate(current: f32, increment: f32, halfDrag: f32) -> f32 {
  // Form the net change before adding it to the state. Rounding 1 - halfDrag first
  // can erase drag even when the combined pressure or velocity decrement is representable.
  return current + (increment - 2.0 * halfDrag * current) / (1.0 + halfDrag);
}`;

const ACOUSTIC_WAVE_SPONGE_WGSL = /* wgsl */ `
fn getWaveCourant() -> vec2<f32> {
  return vec2<f32>(
    parameters[parametersOffset + ${ACOUSTIC_WAVE_PARAMETER_SLOTS.columnCourant}u],
    parameters[parametersOffset + ${ACOUSTIC_WAVE_PARAMETER_SLOTS.rowCourant}u]
  );
}

// Coordinates are in the affine's raster basis. Sample damping at the same staggered
// position as its state variable. Centered drag is dissipative in the leapfrog energy.
fn getSpongeHalfDrag(position: vec2<f32>, courant: vec2<f32>) -> f32 {
  let width = parameters[parametersOffset + ${ACOUSTIC_WAVE_PARAMETER_SLOTS.spongeWidth}u];
  if (width == 0.0) { return 0.0; }
  let extent = vec2<f32>(f32(WIDTH), f32(HEIGHT));
  let edgeDistance = min(position, extent - position);
  let depth = max(0.0, 1.0 - min(edgeDistance.x, edgeDistance.y) / width);
  return (3.0 * max(courant.x, courant.y) / width) * depth * depth;
}

${ACOUSTIC_WAVE_DAMPED_UPDATE_WGSL}

fn getCellCenter(cell: u32) -> vec2<f32> {
  return vec2<f32>(f32(cell % WIDTH) + 0.5, f32(cell / WIDTH) + 0.5);
}
`;

const ACOUSTIC_WAVE_TRIAL_WGSL = /* wgsl */ `
${ACOUSTIC_WAVE_GRID_WGSL}
${ACOUSTIC_WAVE_CONTROL_WGSL}
${ACOUSTIC_WAVE_AMPLITUDE_WGSL}
${ACOUSTIC_WAVE_SPONGE_WGSL}
var<workgroup> workgroupFailed: atomic<u32>;

fn isOpen(cell: u32) -> bool {
  return speedCoefficient[speedCoefficientOffset + cell] > 0.0;
}
`;

export const ACOUSTIC_WAVE_VELOCITY_WGSL = /* wgsl */ `
${ACOUSTIC_WAVE_TRIAL_WGSL}

fn advanceVelocity(cell: u32) -> bool {
  let trialWord = trialVelocityOffset + 2u * cell;
  var columnVelocity = 0.0;
  var rowVelocity = 0.0;
  if (isOpen(cell)) {
    let courant = getWaveCourant();
    let pressureHere = pressure[pressureOffset + cell];
    let center = getCellCenter(cell);
    let faceWord = velocityOffset + 2u * cell;
    if (hasNextColumn(cell) && isOpen(cell + 1u)) {
      let gradient = pressure[pressureOffset + cell + 1u] - pressureHere;
      let halfDrag = getSpongeHalfDrag(center + vec2<f32>(0.5, 0.0), courant);
      columnVelocity = getDampedUpdate(velocity[faceWord], -courant.x * gradient, halfDrag);
    }
    if (hasNextRow(cell) && isOpen(cell + WIDTH)) {
      let gradient = pressure[pressureOffset + cell + WIDTH] - pressureHere;
      let halfDrag = getSpongeHalfDrag(center + vec2<f32>(0.0, 0.5), courant);
      rowVelocity = getDampedUpdate(velocity[faceWord + 1u], -courant.y * gradient, halfDrag);
    }
  }
  trialVelocity[trialWord] = columnVelocity;
  trialVelocity[trialWord + 1u] = rowVelocity;
  return !isUsableAmplitude(columnVelocity) || !isUsableAmplitude(rowVelocity);
}
`;

export const ACOUSTIC_WAVE_PRESSURE_WGSL = /* wgsl */ `
${ACOUSTIC_WAVE_TRIAL_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
${MULTIPLICATION_ROUNDING_ERROR_WGSL}

fn roundWaveFlux(value: f32, roundingMask: u32) -> f32 {
  return bitcast<f32>(bitcast<u32>(value) ^ roundingMask);
}

fn getWeightedWaveDivergence(east: f32, west: f32, south: f32, north: f32, courant: vec2<f32>) -> f32 {
  // The validated Courant coefficient is positive. Its runtime sign bit is zero and
  // forces the float32 rounding needed to recover each error even with contraction or reassociation.
  let roundingMask = bitcast<u32>(courant.x) & 0x80000000u;
  let columnDifference = roundWaveFlux(east - west, roundingMask);
  let rowDifference = roundWaveFlux(south - north, roundingMask);
  let columnFlux = roundWaveFlux(courant.x * columnDifference, roundingMask);
  let rowFlux = roundWaveFlux(courant.y * rowDifference, roundingMask);
  let divergence = roundWaveFlux(columnFlux + rowFlux, roundingMask);

  // Combine the leading fluxes and their small corrections separately so opposing
  // fluxes can cancel before the remaining signal is added back.
  let differenceError = courant.x * getAdditionRoundingError(east, -west, columnDifference)
    + courant.y * getAdditionRoundingError(south, -north, rowDifference);
  let productError = getMultiplicationRoundingError(courant.x, columnDifference, columnFlux)
    + getMultiplicationRoundingError(courant.y, rowDifference, rowFlux);
  let sumError = getAdditionRoundingError(columnFlux, rowFlux, divergence);
  return divergence + (sumError + (productError + differenceError));
}

fn advancePressure(cell: u32) -> bool {
  var nextPressure = 0.0;
  if (isOpen(cell)) {
    let courant = getWaveCourant();
    let faceWord = trialVelocityOffset + 2u * cell;
    let east = trialVelocity[faceWord];
    let south = trialVelocity[faceWord + 1u];
    var west = 0.0;
    var north = 0.0;
    if (cell % WIDTH != 0u) { west = trialVelocity[faceWord - 2u]; }
    if (cell >= WIDTH) { north = trialVelocity[faceWord - 2u * WIDTH + 1u]; }
    let divergence = getWeightedWaveDivergence(east, west, south, north, courant);
    let pressureIncrement = -speedCoefficient[speedCoefficientOffset + cell] * divergence;
    let current = pressure[pressureOffset + cell];
    let halfDrag = getSpongeHalfDrag(getCellCenter(cell), courant);
    nextPressure = getDampedUpdate(current, pressureIncrement, halfDrag);
    if (halfDrag > 0.0 && all(vec4f(east, west, south, north) == vec4f(0.0))) {
      let isolated = (!hasNextColumn(cell) || !isOpen(cell + 1u)) &&
        (cell % WIDTH == 0u || !isOpen(cell - 1u)) &&
        (!hasNextRow(cell) || !isOpen(cell + WIDTH)) &&
        (cell < WIDTH || !isOpen(cell - WIDTH));
      if (isolated) {
        // With no open face, the sponge is the only change. Recover an exact decrement
        // if the device's approximate division missed one, without changing rounded quotients.
        let divisor = 1.0 + halfDrag;
        let decrement = (2.0 * halfDrag) * current;
        let quotient = decrement / divisor;
        let roundingMask = bitcast<u32>(courant.x) & 0x80000000u;
        let product = roundWaveFlux(quotient * divisor, roundingMask);
        let error = getMultiplicationRoundingError(quotient, divisor, product);
        let residual = (decrement - product) - error;
        let corrected = roundWaveFlux(quotient + residual / divisor, roundingMask);
        let correctedProduct = roundWaveFlux(corrected * divisor, roundingMask);
        // Below this bound the product error helper can return zero without certifying exactness.
        if (abs(decrement) >= 0x1p-79f && correctedProduct == decrement &&
            getMultiplicationRoundingError(corrected, divisor, correctedProduct) == 0.0) {
          nextPressure = current - corrected;
        }
      }
    }
  }
  trialPressure[trialPressureOffset + cell] = nextPressure;
  return !isUsableAmplitude(nextPressure);
}
`;

export const ACOUSTIC_WAVE_REPORT_FAILURE_WGSL = /* wgsl */ `
  workgroupBarrier();
  if (localInvocationIndex == 0u && atomicLoad(&workgroupFailed) != 0u) {
    atomicOr(&control[controlOffset + TRIAL_FAILED], 1u);
  }
`;
