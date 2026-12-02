// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  getGPURasterWalkingCostParameterValues,
  GPU_RASTER_WALKING_COST_PARAMETER_LENGTH
} from '../../src/raster-analysis/gpu-raster-walking-cost';
import {makeGPURasterMetadata} from '../../src/raster-analysis/raster-grid/gpu-raster-grid';

it.each([
  {threshold: -1e-50, coefficients: [1, 0, 0, 0], path: /model\.downhillSlopeThreshold/},
  {threshold: 1e-50, coefficients: [1, 0, 0, 0], path: /model\.downhillSlopeThreshold/},
  {threshold: -1e100, coefficients: [1, 0, 0, 0], path: /model\.downhillSlopeThreshold/},
  {threshold: -0.2, coefficients: [1, 0, 0, 1e100], path: /model\.coefficients\[3\]/},
  {threshold: -0.2, coefficients: [1, -1e100, 0, 0], path: /model\.coefficients\[1\]/}
] as const)('rejects invalid encoded GRASS parameters without changing the target ($threshold, $coefficients)', ({
  threshold,
  coefficients,
  path
}) => {
  const grid = makeGPURasterMetadata({width: 2, height: 1});
  const target = new Float32Array(GPU_RASTER_WALKING_COST_PARAMETER_LENGTH + 1).fill(42);
  const before = new Uint32Array(target.buffer.slice(0));
  expect(() =>
    getGPURasterWalkingCostParameterValues(
      {model: {kind: 'grass', coefficients, downhillSlopeThreshold: threshold}},
      grid,
      target
    )
  ).toThrow(new RegExp(`^getGPURasterWalkingCostParameterValues ${path.source}`));
  expect(new Uint32Array(target.buffer)).toEqual(before);
});
