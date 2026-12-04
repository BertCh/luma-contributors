// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_WAVE_BREAKING_PARAMETER_LENGTH,
  WAVE_BREAKING_FRACTION_EXPONENT,
  WAVE_BREAKING_SLOTS,
  getGPUWaveBreakingParameterValues,
  type GPUWaveBreakingSettings
} from './wave-breaking-parameters';

/** Input of {@link computeWaveBreakingOnCPU}. */
export type CPUWaveBreakingInput = {
  /** Bed elevation per cell, row-major, positive up. NaN marks no data. */
  elevation: Float32Array;
  /** Optional validity per cell; zero marks no data. */
  elevationValidity?: Uint32Array;
  /** One entry per wave train, in the order of `settings.heights`. */
  components: readonly {
    /** Local energy over boundary energy per cell. */
    energyRatio: Float32Array;
    /** `[column, row]` unit vectors, two values per cell. */
    direction?: Float32Array;
  }[];
  /** The settings `getGPUWaveBreakingParameterValues` would pack. */
  settings: GPUWaveBreakingSettings;
};

/** Result of {@link computeWaveBreakingOnCPU}: the outputs of `GPUWaveBreaking`. */
export type CPUWaveBreakingResult = {
  significantHeight: Float32Array;
  breakingFraction: Float32Array;
  unbrokenHeight: Float32Array;
  /** `[column, row]` mean travel vectors, two values per cell; zero when a component has no direction. */
  direction: Float32Array;
  validity: Uint32Array;
};

/**
 * CPU reference for `GPUWaveBreaking`: the same energy sum and Thornton and Guza (1983)
 * saturation, taking the same settings.
 *
 * What differs from the GPU contributor: sums and roots are evaluated in float64 and rounded to
 * float32 at output. Depth is rounded to float32 before the wet test, as on the GPU, and an
 * elevation outside `(-1e30, 1e30)` is no data on both.
 */
export function computeWaveBreakingOnCPU(input: CPUWaveBreakingInput): CPUWaveBreakingResult {
  const {elevation, elevationValidity, components} = input;
  const cellCount = elevation.length;
  if (components.length !== input.settings.heights.length) {
    throw new Error('wave-breaking components must match settings.heights');
  }
  if (elevationValidity && elevationValidity.length !== cellCount) {
    throw new Error('wave-breaking elevationValidity must contain one value per cell');
  }
  for (const component of components) {
    if (component.energyRatio.length !== cellCount) {
      throw new Error('wave-breaking energyRatio must contain one value per cell');
    }
    if (component.direction && component.direction.length !== cellCount * 2) {
      throw new Error('wave-breaking direction must contain two values per cell');
    }
  }
  const parameters = getGPUWaveBreakingParameterValues(
    input.settings,
    new Float32Array(GPU_WAVE_BREAKING_PARAMETER_LENGTH)
  );
  const waterLevel = parameters[WAVE_BREAKING_SLOTS.waterLevel];
  const minimumDepth = parameters[WAVE_BREAKING_SLOTS.minimumDepth];
  const breakerIndex = parameters[WAVE_BREAKING_SLOTS.breakerIndex];
  const hasDirection = components.every(component => component.direction);

  const result: CPUWaveBreakingResult = {
    significantHeight: new Float32Array(cellCount),
    breakingFraction: new Float32Array(cellCount),
    unbrokenHeight: new Float32Array(cellCount),
    direction: new Float32Array(cellCount * 2),
    validity: new Uint32Array(cellCount)
  };
  for (let cell = 0; cell < cellCount; cell++) {
    const hasElevation =
      elevation[cell] > -1e30 &&
      elevation[cell] < 1e30 &&
      (!elevationValidity || elevationValidity[cell] !== 0);
    const depth = Math.fround(waterLevel - elevation[cell]);
    if (!hasElevation || !(depth > minimumDepth)) continue;
    let energy = 0;
    let momentColumn = 0;
    let momentRow = 0;
    components.forEach((component, index) => {
      const ratio = component.energyRatio[cell];
      if (!(ratio > 0 && ratio < 1e30)) return;
      const height = parameters[WAVE_BREAKING_SLOTS.heights + index];
      const contribution = height * height * ratio;
      energy += contribution;
      if (hasDirection && component.direction) {
        momentColumn += contribution * component.direction[cell * 2];
        momentRow += contribution * component.direction[cell * 2 + 1];
      }
    });
    const unbroken = Math.sqrt(energy);
    const saturated = breakerIndex * depth;
    const ratio = Math.min((unbroken * Math.SQRT1_2) / saturated, 1);
    result.validity[cell] = 1;
    result.unbrokenHeight[cell] = unbroken;
    result.significantHeight[cell] = Math.min(unbroken, saturated * Math.SQRT2);
    result.breakingFraction[cell] = ratio ** WAVE_BREAKING_FRACTION_EXPONENT;
    if (energy > 0) {
      result.direction[cell * 2] = momentColumn / energy;
      result.direction[cell * 2 + 1] = momentRow / energy;
    }
  }
  return result;
}
