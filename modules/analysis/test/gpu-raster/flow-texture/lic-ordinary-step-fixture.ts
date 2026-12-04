// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

export const ORDINARY_STEP_CASES: {
  name: string;
  affine: GPURasterMetadata['affine'];
  velocity?: readonly [number, number];
  stepLength?: number;
  expectedWords?: readonly [number, number];
}[] = [
  {name: 'diagonal', affine: [0.75, 0, 0, 0, 0.625, 0]},
  {name: 'sheared', affine: [0.75, 0.125, 0, -0.125, 0.75, 0]},
  {name: 'reflected shear', affine: [0.75, 0.125, 0, -0.125, -0.75, 0]},
  {
    name: 'shear with an exactly zero numerator',
    affine: [2 ** -20, 3, 0, 0, 4, 0],
    velocity: [3, 4],
    stepLength: 0.875 + 2 ** -24,
    // Ordinary round-to-nearest operations yield 0.2f * 4.375f = 0.875f.
    expectedWords: [0, 0x3f600000]
  },
  {
    name: 'shear with an exactly zero numerator and a large finite squared norm',
    affine: [2 ** -20, 3, 0, 0, 4, 0],
    // The squared norm is 56.25 * 2^122, so this uses the same frozen arithmetic as (3,4).
    velocity: [4.5 * 2 ** 61, 6 * 2 ** 61],
    stepLength: 0.875 + 2 ** -24,
    expectedWords: [0, 0x3f600000]
  }
];

/** The enhanced and previous formulas share the input words and adapter in this probe. */
export const ORDINARY_STEP_COMPARISON_WGSL = /* wgsl */ `
  let velocity = vec2<f32>(velocities[velocitiesOffset], velocities[velocitiesOffset + 1u]);
  let speed = length(velocity);
  let stepLength = readParameter(8u);
  let actualSpeed = bitcast<f32>(getLICSpeedBits(velocity));
  let actual = getStepVector(vec3<f32>(velocity, actualSpeed), stepLength);
  let direction = velocity / speed;
  let diagonal = vec2<f32>(readParameter(6u), readParameter(7u));
  let offDiagonal = vec2<f32>(readParameter(12u), readParameter(13u));
  var pixelDirection: vec2<f32>;
  if (offDiagonal.x == 0.0 && offDiagonal.y == 0.0) {
    pixelDirection = direction / diagonal;
  } else {
    pixelDirection = (direction * diagonal.yx - direction.yx * offDiagonal) / readParameter(14u);
  }
  let previous = pixelDirection * (stepLength / length(pixelDirection));
  values[valuesOffset] = actual.x;
  values[valuesOffset + 1u] = actual.y;
  values[valuesOffset + 2u] = previous.x;
  values[valuesOffset + 3u] = previous.y;
  values[valuesOffset + 4u] = select(0.0, 1.0, needsScaledLICSpeed(velocity));`;
