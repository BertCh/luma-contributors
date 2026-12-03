// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {MULTIPLICATION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/multiplication-rounding-error-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  ACOUSTIC_WAVE_CONTROL_WGSL,
  ACOUSTIC_WAVE_DAMPED_UPDATE_WGSL,
  ACOUSTIC_WAVE_VOLUME_AMPLITUDE_WGSL
} from './acoustic-wave-kernels';
import {ACOUSTIC_WAVE_PARAMETER_SLOTS} from './acoustic-wave-parameters';

const ACOUSTIC_WAVE_VOLUME_GRID_WGSL = /* wgsl */ `
override WIDTH: u32;
override HEIGHT: u32;
override DEPTH: u32;

fn getVolumeDimensions() -> vec3<u32> {
  return vec3<u32>(WIDTH, HEIGHT, DEPTH);
}

fn getVolumeStrides() -> vec3<u32> {
  return vec3<u32>(1u, WIDTH, WIDTH * HEIGHT);
}

fn getWaveVoxel(cell: u32) -> vec3<u32> {
  return (vec3<u32>(cell) / getVolumeStrides()) % getVolumeDimensions();
}
`;

export const ACOUSTIC_WAVE_VOLUME_PREPARE_WGSL = /* wgsl */ `
${ACOUSTIC_WAVE_VOLUME_GRID_WGSL}
${ACOUSTIC_WAVE_VOLUME_AMPLITUDE_WGSL}
${IS_FINITE_VALUE_WGSL}
override MINIMUM_SOUND_SPEED: f32;
override MAXIMUM_SOUND_SPEED: f32;

fn isInitialCellUsable(cell: u32, speed: f32) -> bool {
  if (speedValidity[speedValidityOffset + cell] == 0u ||
      !isFiniteValue(speed) || speed < MINIMUM_SOUND_SPEED || speed > MAXIMUM_SOUND_SPEED) {
    return false;
  }
  if (!isUsableAmplitude(pressure[pressureOffset + cell])) { return false; }
  let position = getWaveVoxel(cell);
  let dimensions = getVolumeDimensions();
  let strides = getVolumeStrides();
  let faceWord = velocityOffset + 3u * cell;
  for (var axis = 0u; axis < 3u; axis++) {
    if (position[axis] + 1u < dimensions[axis] && !isRigid(cell + strides[axis]) &&
        !isUsableAmplitude(velocity[faceWord + axis])) { return false; }
  }
  return true;
}
`;

const ACOUSTIC_WAVE_VOLUME_TRIAL_WGSL = /* wgsl */ `
${ACOUSTIC_WAVE_VOLUME_GRID_WGSL}
${ACOUSTIC_WAVE_CONTROL_WGSL}
${ACOUSTIC_WAVE_VOLUME_AMPLITUDE_WGSL}
${ACOUSTIC_WAVE_DAMPED_UPDATE_WGSL}
var<workgroup> workgroupFailed: atomic<u32>;

fn isOpen(cell: u32) -> bool {
  return speedCoefficient[speedCoefficientOffset + cell] > 0.0;
}

fn getVolumeCourant() -> vec3<f32> {
  return vec3<f32>(
    parameters[parametersOffset + ${ACOUSTIC_WAVE_PARAMETER_SLOTS.columnCourant}u],
    parameters[parametersOffset + ${ACOUSTIC_WAVE_PARAMETER_SLOTS.rowCourant}u],
    parameters[parametersOffset + ${ACOUSTIC_WAVE_PARAMETER_SLOTS.layerCourant}u]
  );
}

fn getVolumeSpongeHalfDrag(position: vec3<f32>, courant: vec3<f32>) -> f32 {
  let width = parameters[parametersOffset + ${ACOUSTIC_WAVE_PARAMETER_SLOTS.spongeWidth}u];
  if (width == 0.0) { return 0.0; }
  let extent = vec3<f32>(getVolumeDimensions());
  let edgeDistance = min(position, extent - position);
  let nearestFace = min(min(edgeDistance.x, edgeDistance.y), edgeDistance.z);
  let spongeDepth = max(0.0, 1.0 - nearestFace / width);
  let maximumCourant = max(max(courant.x, courant.y), courant.z);
  return (3.0 * maximumCourant / width) * spongeDepth * spongeDepth;
}
`;

export const ACOUSTIC_WAVE_VOLUME_VELOCITY_WGSL = /* wgsl */ `
${ACOUSTIC_WAVE_VOLUME_TRIAL_WGSL}

fn advanceVelocity(cell: u32) -> bool {
  let trialWord = trialVelocityOffset + 3u * cell;
  let position = getWaveVoxel(cell);
  let dimensions = getVolumeDimensions();
  let strides = getVolumeStrides();
  let courant = getVolumeCourant();
  let center = vec3<f32>(position) + vec3<f32>(0.5);
  var failed = false;
  for (var axis = 0u; axis < 3u; axis++) {
    var nextVelocity = 0.0;
    if (isOpen(cell) && position[axis] + 1u < dimensions[axis] && isOpen(cell + strides[axis])) {
      let gradient = pressure[pressureOffset + cell + strides[axis]] - pressure[pressureOffset + cell];
      var faceCenter = center;
      faceCenter[axis] += 0.5;
      let halfDrag = getVolumeSpongeHalfDrag(faceCenter, courant);
      nextVelocity = getDampedUpdate(velocity[velocityOffset + 3u * cell + axis], -courant[axis] * gradient, halfDrag);
    }
    trialVelocity[trialWord + axis] = nextVelocity;
    failed = failed || !isUsableAmplitude(nextVelocity);
  }
  return failed;
}
`;

export const ACOUSTIC_WAVE_VOLUME_PRESSURE_WGSL = /* wgsl */ `
${ACOUSTIC_WAVE_VOLUME_TRIAL_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
${MULTIPLICATION_ROUNDING_ERROR_WGSL}

fn roundVolumeWaveFlux(value: f32, roundingMask: u32) -> f32 {
  return bitcast<f32>(bitcast<u32>(value) ^ roundingMask);
}

fn advancePressure(cell: u32) -> bool {
  var nextPressure = 0.0;
  if (isOpen(cell)) {
    let position = getWaveVoxel(cell);
    let strides = getVolumeStrides();
    let courant = getVolumeCourant();
    let faceWord = trialVelocityOffset + 3u * cell;
    // The positive Courant has a zero sign bit. The runtime bit operations force rounding
    // before the residual formulas, as in the 2D stencil.
    let roundingMask = bitcast<u32>(courant.x) & 0x80000000u;
    var divergence = 0.0;
    var correction = 0.0;
    for (var axis = 0u; axis < 3u; axis++) {
      let positiveVelocity = trialVelocity[faceWord + axis];
      var negativeVelocity = 0.0;
      if (position[axis] > 0u) {
        negativeVelocity = trialVelocity[faceWord - 3u * strides[axis] + axis];
      }
      let difference = roundVolumeWaveFlux(positiveVelocity - negativeVelocity, roundingMask);
      let flux = roundVolumeWaveFlux(courant[axis] * difference, roundingMask);
      let summed = roundVolumeWaveFlux(divergence + flux, roundingMask);
      correction += getAdditionRoundingError(divergence, flux, summed)
        + getMultiplicationRoundingError(courant[axis], difference, flux)
        + courant[axis] * getAdditionRoundingError(positiveVelocity, -negativeVelocity, difference);
      divergence = summed;
    }
    let pressureIncrement = -speedCoefficient[speedCoefficientOffset + cell] * (divergence + correction);
    let center = vec3<f32>(position) + vec3<f32>(0.5);
    nextPressure = getDampedUpdate(pressure[pressureOffset + cell], pressureIncrement, getVolumeSpongeHalfDrag(center, courant));
  }
  trialPressure[trialPressureOffset + cell] = nextPressure;
  return !isUsableAmplitude(nextPressure);
}
`;
