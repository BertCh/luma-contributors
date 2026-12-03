// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '@luma-contributors/analysis/analysis-core';

/** Inclusive threshold of GPUPointDensity's exact rectangular key path. */
export const POINT_DENSITY_WIDE_BOUND_MAGNITUDE = 2 ** 125;

/** Checks the encoded rectangle accepted by GPUPointDensity's ordinary and exact key routes. */
export function validateKeplerPointDensityGpuBounds(
  id: string,
  bounds: readonly [number, number, number, number]
): void {
  const [minimumX, minimumY, maximumX, maximumY] = bounds;
  validateRequirement(
    id,
    bounds.length === 4 &&
      bounds.every(value => Number.isFinite(Math.fround(value))) &&
      minimumX <= maximumX &&
      minimumY <= maximumY,
    `bounds must be finite float32 ordered [minX, minY, maxX, maxY]; received ${bounds}`,
    {
      code: 'NUMBER_RANGE',
      path: 'bounds',
      received: bounds,
      expected: {finiteFloat32: true, ordered: true}
    }
  );
}
