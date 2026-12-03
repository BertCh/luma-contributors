// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getCounterRandomSample} from '../../../src/analysis-core/counter-random-stream/index';

export const BASE_RAINFALL = 0.25;
export const RAINFALL_RANGE = 0.125;
export const INFILTRATION_RATE = 0.125;

export function getRunoffTestRainfall(
  seed: number,
  scenario: number,
  path: number,
  multiplier = 1
) {
  const {uniform} = getCounterRandomSample({seed, scenario, cell: path, step: 0, draw: 0});
  return Math.fround(Math.fround(BASE_RAINFALL + RAINFALL_RANGE * uniform) * multiplier);
}

/**
 * From conservation in a flat, initially dry, closed basin: no face transports water and the
 * infiltration loss is capped by rainfall. Equal-depth wet cells fill at (rain - infiltration).
 */
export function getClosedBasinLedger(
  area: number,
  elapsed: number,
  rainfallRate: number,
  infiltrationRate = INFILTRATION_RATE
) {
  const rainIn = area * elapsed * rainfallRate;
  const infiltrationLoss = area * elapsed * Math.min(rainfallRate, infiltrationRate);
  return {
    initialStorage: 0,
    rainIn,
    infiltrationLoss,
    outflow: 0,
    stored: rainIn - infiltrationLoss,
    residual: 0
  };
}

export function getVolumeObjective(predicted: readonly number[], observed: readonly number[]) {
  return (
    predicted.reduce((sum, value, index) => sum + (value - observed[index]) ** 2, 0) /
    predicted.length
  );
}

export function getPairOfSamplesMoments(first: number, second: number) {
  return {mean: (first + second) / 2, variance: (first - second) ** 2 / 2};
}
