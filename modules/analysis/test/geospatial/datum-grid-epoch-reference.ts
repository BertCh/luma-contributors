// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type DatumCoordinates = readonly [number, number, number];

// The north row has local row coordinate zero because the grid spacing in latitude is -1.
export const EPOCH_GRID = {
  width: 3,
  height: 2,
  sampleOffset: 0,
  origin: [100, 20],
  spacing: [1, -1],
  velocity: {sampleOffset: 6, referenceEpoch: 2010}
} as const;

export const BASE_SHIFT: DatumCoordinates = [1 / 64, -1 / 128, 1 / 2];
export const RATE_SAMPLES = new Float32Array([
  1 / 64,
  -1 / 128,
  1 / 8,
  2 / 64,
  -1 / 128,
  2 / 8,
  3 / 64,
  -1 / 128,
  3 / 8,
  1 / 64,
  -2 / 128,
  2 / 8,
  3 / 64,
  -2 / 128,
  4 / 8,
  5 / 64,
  -2 / 128,
  6 / 8
]);

/**
 * Closed forms for the analytic field sampled above. Terms in column × row distinguish
 * bilinear interpolation from nearest-neighbor, axis transposition and additive linear trends.
 */
export function computeEpochGridDisplacement(
  position: DatumCoordinates,
  targetEpoch: number,
  heightUnitMeters = 1
): DatumCoordinates {
  const column = position[0] - 100;
  const row = 20 - position[1];
  const longitudeRate = (1 + column + column * row) / 64;
  const latitudeRate = -(1 + row) / 128;
  const heightRate = (1 + column + row + column * row) / 8;
  const elapsedYears = targetEpoch - 2010;
  return [
    BASE_SHIFT[0] + elapsedYears * longitudeRate,
    BASE_SHIFT[1] + elapsedYears * latitudeRate,
    (BASE_SHIFT[2] + elapsedYears * heightRate) / heightUnitMeters
  ];
}

/** The first page's constant correction is inverted in closed form, with no fixed-point loop. */
export function invertConstantDatumPage(
  position: DatumCoordinates,
  targetEpoch: number,
  heightUnitMeters: number
): DatumCoordinates {
  const elapsedYears = targetEpoch - 2010;
  return [
    position[0] - (1 + elapsedYears) / 16,
    position[1],
    position[2] - (2 + elapsedYears) / heightUnitMeters
  ];
}
