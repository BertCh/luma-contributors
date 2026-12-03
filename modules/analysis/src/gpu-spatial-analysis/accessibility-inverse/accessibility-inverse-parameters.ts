// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../analysis-core/kernels/gpu-contributor-utils';

export const ACCESSIBILITY_INVERSE_ID = 'accessibility-inverse';
/** Bounds each observation's exhaustive distance and adjoint passes. */
export const MAXIMUM_ACCESSIBILITY_INVERSE_FACILITIES = 16;
/** Bounds contribution scratch and fixes at most 64 rows per lane in each segment sum. */
export const MAXIMUM_ACCESSIBILITY_INVERSE_OBSERVATIONS = 16_384;
/** Bounds the size of the unrolled GPU command graph. */
export const MAXIMUM_ACCESSIBILITY_INVERSE_ITERATIONS = 512;
export const DEFAULT_ACCESSIBILITY_INVERSE_ITERATIONS = 128;

/** Keeps differences, sums of squared residuals, and Adam moments in float32 range. */
export const ACCESSIBILITY_INVERSE_MAXIMUM_MAGNITUDE = Math.fround(1e12);
/** The squared smoothing radius is normal in float32, including on flush-to-zero devices. */
export const ACCESSIBILITY_INVERSE_MINIMUM_POSITIVE = Math.fround(1e-12);

export const GPU_ACCESSIBILITY_INVERSE_PARAMETER_LENGTH = 4;
export const ACCESSIBILITY_INVERSE_PARAMETER_INDEX = {
  temperature: 0,
  distanceSmoothing: 1,
  learningRate: 2,
  lossTolerance: 3
} as const;

export type GPUAccessibilityInverseSettings = {
  /** Soft-min temperature in the coordinate unit. Defaults to 1. */
  temperature?: number;
  /** Positive Euclidean smoothing radius in the coordinate unit. Defaults to 0.001. */
  distanceSmoothing?: number;
  /** Adam coordinate update scale in the coordinate unit. Defaults to 0.05. */
  learningRate?: number;
  /** Absolute RMSE threshold in the coordinate unit. Defaults to 0.001. */
  lossTolerance?: number;
};

/** Packs [temperature, distance smoothing, Adam learning rate, RMSE tolerance] for GPUParameterBuffer. */
export function getGPUAccessibilityInverseParameterValues(
  settings: GPUAccessibilityInverseSettings = {}
): Float32Array {
  const values = new Float32Array(GPU_ACCESSIBILITY_INVERSE_PARAMETER_LENGTH);
  const defaults = {
    temperature: 1,
    distanceSmoothing: 0.001,
    learningRate: 0.05,
    lossTolerance: 0.001
  };
  for (const [name, index] of Object.entries(ACCESSIBILITY_INVERSE_PARAMETER_INDEX)) {
    const setting = name as keyof GPUAccessibilityInverseSettings;
    const value = settings[setting] ?? defaults[setting];
    validateFiniteNumber(
      ACCESSIBILITY_INVERSE_ID,
      name,
      value,
      setting === 'lossTolerance' ? 0 : ACCESSIBILITY_INVERSE_MINIMUM_POSITIVE,
      ACCESSIBILITY_INVERSE_MAXIMUM_MAGNITUDE
    );
    values[index] = value;
  }
  return values;
}
