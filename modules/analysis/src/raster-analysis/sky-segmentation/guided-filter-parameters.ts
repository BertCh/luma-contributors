// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {Device} from '@luma.gl/core/api';
import {
  validateCapacity,
  validateFiniteNumber
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {resolveGuidedWindows} from './guided-window-nodes';
import {validateSkyScratch, type SkyRasterGrid} from './sky-raster-validation';

export const GUIDE_MOMENT_PLANES = 13;
export const GUIDE_COEFFICIENT_PLANES = 4;
// Below this bound, cancellation in normalized float32 RGB moments can dominate regularization.
const MINIMUM_GUIDED_FILTER_EPSILON = Math.fround(1e-6);
// A stable upper end for normalized guide data; higher values are effectively a box mean.
const MAXIMUM_GUIDED_FILTER_EPSILON = 1e6;

export function getGPURasterGuidedFilterParameterValues(epsilon = 1e-3): Float32Array {
  validateGuidedFilterEpsilon('raster-guided-filter', epsilon);
  return Float32Array.of(epsilon);
}

function validateGuidedFilterEpsilon(id: string, epsilon: number) {
  validateFiniteNumber(
    id,
    'epsilon',
    epsilon,
    MINIMUM_GUIDED_FILTER_EPSILON,
    MAXIMUM_GUIDED_FILTER_EPSILON
  );
}

export function resolveGuidedFilterParameters(
  id: string,
  device: Device,
  grid: SkyRasterGrid,
  radius: number,
  epsilon: number
) {
  const {width, height} = grid;
  validateCapacity(id, 'radius', radius, 0, Math.max(width, height) - 1);
  validateGuidedFilterEpsilon(id, epsilon);
  const pixelCount = width * height;
  validateSkyScratch(id, device, 'guided filter moments', GUIDE_MOMENT_PLANES * pixelCount);
  const moments = resolveGuidedWindows(id, device, grid, radius, GUIDE_MOMENT_PLANES);
  const coefficients = resolveGuidedWindows(id, device, grid, radius, GUIDE_COEFFICIENT_PLANES);
  const rangePasses = moments.passes.flatMap(({vertical, radius: axisRadius}) => {
    const passes: {vertical: boolean; distance: number}[] = [];
    for (let covered = 0; covered < axisRadius; ) {
      const distance = Math.min(covered + 1, axisRadius - covered);
      passes.push({vertical, distance});
      covered += distance;
    }
    return passes;
  });
  // One kernel packs the moments and one solves the local regression.
  const commandNodeCount =
    2 +
    moments.commandNodeCount +
    coefficients.commandNodeCount +
    (rangePasses.length ? 1 + rangePasses.length : 0);
  return {width, height, pixelCount, moments, coefficients, rangePasses, epsilon, commandNodeCount};
}

export type GuidedFilterParameters = ReturnType<typeof resolveGuidedFilterParameters>;
