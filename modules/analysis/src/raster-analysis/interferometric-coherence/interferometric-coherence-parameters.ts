// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../analysis-core/kernels/gpu-contributor-utils';

const COHERENCE_COMPONENT_NAMES = [
  'referenceReal',
  'referenceImaginary',
  'secondaryReal',
  'secondaryImaginary'
] as const;

/** Caps each of the two focal walks at 17 × 17 pairs per output cell. */
export const MAXIMUM_INTERFEROMETRIC_COHERENCE_RADIUS = 8;

/** The published radius-zero `GPURasterNeighborhood` uses an 8 × 8 workgroup. @internal */
export const COHERENCE_CANONICALIZATION_WORKGROUP_SIDE = 8;

export const COHERENCE_COMPONENT_COUNT = COHERENCE_COMPONENT_NAMES.length;

/** The optional four-component scratch uses scalar uint32 addresses. @internal */
export const MAXIMUM_COHERENCE_CALIBRATION_CELL_COUNT = Math.floor(
  0xffffffff / COHERENCE_COMPONENT_COUNT
);

/** Four interleaved scale and offset pairs, in reference-real through secondary-imaginary order. */
export const INTERFEROMETRIC_COHERENCE_PARAMETER_LENGTH = COHERENCE_COMPONENT_COUNT * 2;

type ComponentCalibration = {scale?: number; offset?: number};

export type GPUInterferometricCoherenceCalibration = {
  referenceReal?: ComponentCalibration;
  referenceImaginary?: ComponentCalibration;
  secondaryReal?: ComponentCalibration;
  secondaryImaginary?: ComponentCalibration;
};

/** Packs optional per-component calibration for a caller-owned float32 GPUParameterBuffer. */
export function getGPURasterInterferometricCoherenceParameterValues(
  calibration: GPUInterferometricCoherenceCalibration = {}
): Float32Array {
  const id = 'raster-interferometric-coherence';
  const values = new Float32Array(INTERFEROMETRIC_COHERENCE_PARAMETER_LENGTH);
  for (const [componentIndex, name] of COHERENCE_COMPONENT_NAMES.entries()) {
    const component = calibration[name];
    const scale = component?.scale ?? 1;
    const offset = component?.offset ?? 0;
    validateFiniteNumber(id, `${name}.scale`, scale);
    validateFiniteNumber(id, `${name}.offset`, offset);
    values[componentIndex * 2] = scale;
    values[componentIndex * 2 + 1] = offset;
  }
  return values;
}
