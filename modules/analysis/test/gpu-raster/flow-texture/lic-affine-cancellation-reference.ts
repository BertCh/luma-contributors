// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPULineIntegralConvolutionSettings} from '../../../src/raster-analysis/flow-texture/line-integral-convolution-parameters';
import {getLICBinary32Units} from '../../oracles/line-integral-convolution-cpu';

const VELOCITY_INCREMENT = 2 ** -23;
export const NEAR_PARALLEL_VELOCITY = [
  1 + 2 * VELOCITY_INCREMENT,
  1 + VELOCITY_INCREMENT
] as const;
export const CANCELLATION_SETTINGS = {
  // The single field cell covers all centres, midpoints and landings without interpolation.
  fieldPlacement: {origin: [-8, -8], cellSize: [16, 16]},
  stepLength: 1,
  // Keep the backward ripple just inside the specified cosine error interval in binary32.
  phase: 0.25 - 2 ** -20,
  period: 4
} as const;
export const CANCELLATION_NOISE = Float32Array.of(0, 0.25, 0, 1, 0, 0.5, 0.75, 0.125, 0);

function createGrid(columnX: number): GPURasterMetadata {
  return {
    width: 3,
    height: 3,
    pixelInterpretation: 'area',
    affine: [columnX, 1 + VELOCITY_INCREMENT, 0, 0, 1, 0]
  };
}

type CancellationCase = {
  name: string;
  grid: GPURasterMetadata;
  scaledInverse: number;
  forwardLanding: number;
  velocity?: readonly [number, number];
  settings?: GPULineIntegralConvolutionSettings;
  noise?: Float32Array;
  probePixel?: number;
};

export const ROW_ALIGNED_CANCELLATION_CASE = {
  name: 'exact row alignment with a spurious rounded column component',
  grid: {...createGrid(2 ** -24), affine: [2 ** -24, 1, 0, 0, 6, 0]},
  velocity: [1, 6] as const,
  settings: {
    ...CANCELLATION_SETTINGS,
    fieldPlacement: {origin: [-8, -32], cellSize: [16, 64]}
  },
  // A row step from the centre lands at (1, 2), whose noise differs from both neighbours.
  noise: Float32Array.of(0.125, 0.375, 0.625, 0, 0.25, 0.5, 0.25, 0.625, 1),
  scaledInverse: 0,
  forwardLanding: 7
} satisfies CancellationCase;

export const CANCELLATION_CASES: CancellationCase[] = [
  {name: 'scaled inverse', grid: createGrid(2 ** -100), scaledInverse: 1, forwardLanding: 3},
  {name: 'reflected inverse', grid: createGrid(-(2 ** -100)), scaledInverse: 1, forwardLanding: 5},
  {name: 'unscaled inverse', grid: createGrid(2 ** -55), scaledInverse: 0, forwardLanding: 3},
  {
    name: 'swapped pixel axes',
    grid: {
      ...createGrid(2 ** -100),
      affine: [1 + VELOCITY_INCREMENT, 2 ** -100, 0, 1, 0, 0]
    },
    scaledInverse: 1,
    forwardLanding: 1
  },
  {
    name: 'products with different base exponents',
    grid: {
      ...createGrid(2 ** -100),
      affine: [2 ** -100, 1, 0, 0, 1 - 2 ** -24, 0]
    },
    // (1 + 2^-23)(1 - 2^-24) rounds to 1, but is greater than the second product, 1.
    velocity: [1 + VELOCITY_INCREMENT, 1],
    scaledInverse: 1,
    forwardLanding: 5
  },
  {
    name: 'two negative cancelling products',
    grid: createGrid(2 ** -100),
    velocity: [-NEAR_PARALLEL_VELOCITY[0], -NEAR_PARALLEL_VELOCITY[1]],
    scaledInverse: 1,
    forwardLanding: 5
  },
  {
    name: 'comparable recovered and ordinary components',
    grid: createGrid(2 ** -46),
    scaledInverse: 0,
    // The exact landing is (0, 2). Doubling the recovered column lands at (0, 1).
    forwardLanding: 6
  },
  {
    name: 'long step with a small transverse component',
    grid: {
      ...createGrid(2 ** -5),
      height: 18,
      affine: [2 ** -5, 2 ** 14 * (1 - VELOCITY_INCREMENT / 2), 0, 0, 1, 0]
    },
    velocity: [1, 2 ** -14 * (1 + VELOCITY_INCREMENT)],
    settings: {
      ...CANCELLATION_SETTINGS,
      fieldPlacement: {origin: [-(2 ** 20), -64], cellSize: [2 ** 21, 128]},
      stepLength: 17
    },
    // From (1.5, 0.5), the exact inverse reaches (0, 17). A zero column reaches (1, 17).
    noise: Float32Array.from({length: 54}, (_, index) =>
      index === 51 ? 1 : index === 52 ? 0.125 : 0
    ),
    scaledInverse: 0,
    probePixel: 1,
    forwardLanding: 51
  },
  ROW_ALIGNED_CANCELLATION_CASE
];

/** Adjugate numerators in units of 2^-298 and the exact determinant orientation. */
export function getExactPixelNumerators(
  grid: GPURasterMetadata,
  velocity: readonly [number, number]
) {
  const [columnX, rowX, , columnY, rowY] = grid.affine.map(getLICBinary32Units);
  const [velocityX, velocityY] = velocity.map(getLICBinary32Units);
  return {
    column: rowY * velocityX - rowX * velocityY,
    row: columnX * velocityY - columnY * velocityX,
    orientation: columnX * rowY > rowX * columnY ? 1 : -1
  };
}

/** Closed form for the one-step animated fixture with a spatially constant field. */
export function getCancellationLICReference(
  grid: GPURasterMetadata,
  velocity: readonly [number, number],
  noise: Float32Array,
  stepLength: number
) {
  const {column, row, orientation} = getExactPixelNumerators(grid, velocity);
  const length = Math.hypot(Number(column), Number(row));
  const stepX = (stepLength * orientation * Number(column)) / length;
  const stepY = (stepLength * orientation * Number(row)) / length;
  const forwardLandings = Int32Array.from(noise, (_, index) => {
    const landingColumn = Math.floor(index % grid.width + 0.5 + stepX);
    const landingRow = Math.floor(Math.floor(index / grid.width) + 0.5 + stepY);
    if (
      landingColumn < 0 ||
      landingColumn >= grid.width ||
      landingRow < 0 ||
      landingRow >= grid.height
    ) {
      return -1;
    }
    return landingRow * grid.width + landingColumn;
  });
  // The phase offset from 1/4 changes the nominal weights (1/2, 1/2, 0) by less than 10^-10.
  const values = noise.map((centreNoise, index) => {
    const landing = forwardLandings[index];
    return landing < 0 ? centreNoise : (centreNoise + noise[landing]) / 2;
  });
  return {values, forwardLandings};
}
