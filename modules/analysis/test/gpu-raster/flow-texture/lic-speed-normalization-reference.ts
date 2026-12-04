// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPULineIntegralConvolutionSettings} from '../../../src/raster-analysis/flow-texture/line-integral-convolution-parameters';
import {
  CANCELLATION_NOISE,
  CANCELLATION_SETTINGS,
  getCancellationLICReference,
  NEGATIVE_CANCELLATION_CASE
} from './lic-affine-cancellation-reference';

const IDENTITY_GRID: GPURasterMetadata = {
  width: 3,
  height: 3,
  pixelInterpretation: 'area',
  affine: [1, 0, 0, 0, 1, 0]
};
const DIRECTION_NOISE = Float32Array.of(0, 0.25, 1, 0.5, 0.125, 0.75, 0.25, 0.375, 0.5);
const MAXIMUM_FLOAT32 = 2 ** 128 - 2 ** 104;
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;
export const LIC_INFINITY_WORD = 0x7f800000;
export const LIC_NO_DATA_SPEED_WORD = 0x7fc00000;
// The near-overflow fixture allows the eight highest finite words as well as infinity.
export const LIC_OVERFLOW_BOUNDARY_MINIMUM_WORD = 0x7f7ffff8;
export const LIC_INTERPOLATION_LIMIT = {
  grid: {...IDENTITY_GRID, width: 4, height: 1},
  settings: {fieldPlacement: {origin: [-0.5, -8], cellSize: [2, 16]}},
  velocity: [MINIMUM_NORMAL_FLOAT32, 0],
  noise: Float32Array.of(0, 0.25, 0.5, 0.75),
  // The middle pixel is halfway between field centres. Either half-product can flush.
  midpointSpeedWords: [0, 0x00400000, 0x00800000],
  centreSpeedWord: 0x00800000
} as const;

type SpeedNormalizationCase = {
  name: string;
  velocity: readonly [number, number];
  grid?: GPURasterMetadata;
  noise?: Float32Array;
  fieldPlacement?: GPULineIntegralConvolutionSettings['fieldPlacement'];
  minimumSpeed?: number;
  period?: number;
  forwardLanding: number;
  backwardLanding?: number;
  centreValue: number;
  unscaledSquaredSpeed: number;
  nearOverflowBoundary?: boolean;
};

export const LIC_OVERFLOW_BOUNDARY_CASE = {
  name: 'speed just above the round-to-nearest overflow boundary',
  velocity: [MAXIMUM_FLOAT32, 2 ** 116],
  forwardLanding: 5,
  centreValue: 0.437499064,
  unscaledSquaredSpeed: Infinity,
  nearOverflowBoundary: true
} as const satisfies SpeedNormalizationCase;

export const SPEED_NORMALIZATION_CASES: readonly SpeedNormalizationCase[] = [
  {
    name: 'tiny negative near-parallel velocity on the sheared grid',
    grid: NEGATIVE_CANCELLATION_CASE.grid,
    noise: CANCELLATION_NOISE,
    velocity: [
      NEGATIVE_CANCELLATION_CASE.velocity[0] * 2 ** -80,
      NEGATIVE_CANCELLATION_CASE.velocity[1] * 2 ** -80
    ],
    forwardLanding: NEGATIVE_CANCELLATION_CASE.forwardLanding,
    centreValue: 0.249999251,
    unscaledSquaredSpeed: 0
  },
  {
    name: 'the smallest normal speed exactly at the threshold',
    velocity: [MINIMUM_NORMAL_FLOAT32, 0],
    minimumSpeed: MINIMUM_NORMAL_FLOAT32,
    forwardLanding: 5,
    centreValue: 0.437499064,
    unscaledSquaredSpeed: 0
  },
  {
    name: 'tiny positive speed below the world-space threshold',
    velocity: [3 * 2 ** -80, -4 * 2 ** -80],
    minimumSpeed: 6 * 2 ** -80,
    forwardLanding: -1,
    centreValue: 0.125,
    unscaledSquaredSpeed: 0
  },
  {
    name: 'both exceptional trace directions with a static Hann window',
    velocity: [3 * 2 ** -80, -4 * 2 ** -80],
    period: 0,
    forwardLanding: 2,
    backwardLanding: 6,
    centreValue: 0.375,
    unscaledSquaredSpeed: 0
  },
  {
    name: 'normal velocity with a smaller square that can flush at the guard boundary',
    velocity: [2 ** -63, 2 ** -64],
    minimumSpeed: (17 / 16) * 2 ** -63,
    forwardLanding: 5,
    centreValue: 0.437499064,
    unscaledSquaredSpeed: (5 / 4) * 2 ** -126
  },
  {
    name: 'subnormal squared speed on a reflected sheared grid',
    grid: {...IDENTITY_GRID, affine: [1, 0.25, 0, 0, -1, 0]},
    // The reflected inverse maps (3,-4) to (2,4). The centre lands in (1,2).
    velocity: [3 * 2 ** -68, -4 * 2 ** -68],
    forwardLanding: 7,
    centreValue: 0.249999625,
    unscaledSquaredSpeed: 25 * 2 ** -136
  },
  {
    name: 'overflow only when summing the finite squared components',
    velocity: [1.5 * 2 ** 63, -1.5 * 2 ** 63],
    forwardLanding: 2,
    centreValue: 0.562498689,
    unscaledSquaredSpeed: Infinity
  },
  {
    name: 'finite large speed above the world-space threshold',
    velocity: [3 * 2 ** 125, -4 * 2 ** 125],
    minimumSpeed: 4 * 2 ** 125,
    forwardLanding: 2,
    centreValue: 0.562498689,
    unscaledSquaredSpeed: Infinity
  },
  {
    name: 'finite large speed below the world-space threshold',
    velocity: [3 * 2 ** 125, -4 * 2 ** 125],
    minimumSpeed: 6 * 2 ** 125,
    forwardLanding: -1,
    centreValue: 0.125,
    unscaledSquaredSpeed: Infinity
  },
  {
    name: 'finite components whose world speed exceeds float32 range',
    velocity: [3 * 2 ** 126, -3 * 2 ** 126],
    minimumSpeed: MAXIMUM_FLOAT32,
    forwardLanding: 2,
    centreValue: 0.562498689,
    unscaledSquaredSpeed: Infinity
  },
  LIC_OVERFLOW_BOUNDARY_CASE,
  {
    name: 'tiny transverse velocity made visible by the inverse affine',
    velocity: [2 ** 100, -(2 ** -100)],
    grid: {...IDENTITY_GRID, affine: [2 ** 100, 0, 0, 0, 2 ** -100, 0]},
    fieldPlacement: {origin: [-(2 ** 103), -(2 ** -97)], cellSize: [2 ** 104, 2 ** -96]},
    forwardLanding: 2,
    centreValue: 0.562498689,
    unscaledSquaredSpeed: Infinity
  },
  {
    name: 'true signed zero at a zero threshold',
    velocity: [0, -0],
    forwardLanding: -1,
    centreValue: 0.125,
    unscaledSquaredSpeed: 0
  }
];

/** Closed form on a single constant field cell covering all centres, midpoints and landings. */
export function getLICSpeedNormalizationReference({
  velocity,
  grid = IDENTITY_GRID,
  noise = DIRECTION_NOISE,
  fieldPlacement = CANCELLATION_SETTINGS.fieldPlacement,
  minimumSpeed = 0,
  period = CANCELLATION_SETTINGS.period
}: SpeedNormalizationCase) {
  const packedVelocity = [Math.fround(velocity[0]), Math.fround(velocity[1])] as const;
  const speed = Math.fround(Math.hypot(...packedVelocity));
  const settings = {...CANCELLATION_SETTINGS, fieldPlacement, minimumSpeed, period};
  const expected =
    speed > 0 && speed >= Math.fround(minimumSpeed)
      ? getCancellationLICReference(grid, packedVelocity, noise, settings)
      : {
          values: noise,
          forwardLandings: new Int32Array(noise.length).fill(-1),
          backwardLandings: new Int32Array(noise.length).fill(-1)
        };
  return {grid, noise, settings, ...expected, speed};
}
