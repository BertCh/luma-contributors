// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUFiniteSizeLyapunovExponentParameterValues as packParameters,
  GPU_FINITE_SIZE_LYAPUNOV_STATUS as STATUS,
  type GPUFiniteSizeLyapunovExponentSettings
} from '../../../src/gpu-spatial-analysis/finite-size-lyapunov';
import {makeVelocityGrid, type ReferenceInput} from './finite-size-lyapunov-reference';

type ReviewCase = {
  name: string;
  input: ReferenceInput;
  expectedStatus: number;
  expectedExponent?: number;
};

const BASE_SETTINGS: GPUFiniteSizeLyapunovExponentSettings = {
  fieldPlacement: {origin: [-4, -4], cellSize: [1, 1]},
  initialSeparation: 1,
  separationRatio: 1.25,
  timeBudget: 1
};

function createCase(
  name: string,
  input: ReferenceInput,
  expectedStatus: number,
  passageTime?: number
): ReviewCase {
  return {
    name,
    input,
    expectedStatus,
    expectedExponent:
      passageTime === undefined ? undefined : Math.log(input.parameters[5]) / passageTime
  };
}

function createShear(
  startShear: number,
  options: Partial<GPUFiniteSizeLyapunovExponentSettings> = {},
  endShear?: number
): ReferenceInput {
  const parameters = packParameters({...BASE_SETTINGS, ...options});
  return {
    parameters,
    field: makeVelocityGrid(8, 8, parameters, (_x, y) => [startShear * y, 0]),
    endField:
      endShear === undefined
        ? undefined
        : makeVelocityGrid(8, 8, parameters, (_x, y) => [endShear * y, 0]),
    seeds: Float32Array.of(0, 0),
    maximumSteps: 1
  };
}

export function createFSLEReviewCases(): ReviewCase[] {
  const distance = 2 ** -24;
  const translationParameters = packParameters({
    ...BASE_SETTINGS,
    initialSeparation: distance,
    separationRatio: 2
  });
  const translation = {
    parameters: translationParameters,
    field: makeVelocityGrid(8, 8, translationParameters, () => [3 * distance, 0]),
    seeds: Float32Array.of(1 - 2 * distance, 0),
    maximumSteps: 1
  };

  const exitSpacing = 2 ** -23;
  const exitParameters = packParameters({
    ...BASE_SETTINGS,
    fieldPlacement: {origin: [0, 0], cellSize: [1, 1]},
    initialSeparation: exitSpacing,
    separationRatio: 2
  });
  const slowExit = {
    parameters: exitParameters,
    field: makeVelocityGrid(2, 2, exitParameters, () => [2 ** -18, 0]),
    seeds: Float32Array.of(2 - 4 * exitSpacing, 1),
    maximumSteps: 1
  };

  const shearSettings: GPUFiniteSizeLyapunovExponentSettings = {
    ...BASE_SETTINGS,
    fieldPlacement: {origin: [0, 0], cellSize: [2 ** 24, 1]},
    initialSeparation: 0.125
  };
  const shearParameters = packParameters(shearSettings);
  const translatedShear = {
    parameters: shearParameters,
    field: makeVelocityGrid(1, 5, shearParameters, (_x, y) => [2 ** 23 + (y - 0.5), 0]),
    seeds: Float32Array.of(1, 2.5),
    maximumSteps: 1
  };
  const twoSnapshotShear = {
    ...translatedShear,
    parameters: packParameters({...shearSettings, snapshotDuration: 1}),
    endField: makeVelocityGrid(1, 5, shearParameters, (_x, y) => [2 ** 22 + (y - 0.5), 0])
  };

  const edgeCases = [1, -1].flatMap(direction => {
    const settings: GPUFiniteSizeLyapunovExponentSettings = {
      ...BASE_SETTINGS,
      fieldPlacement: {origin: [0, 0], cellSize: [direction * 0.1, 1]},
      initialSeparation: 0.125,
      separationRatio: 2
    };
    const parameters = packParameters(settings);
    const input = {
      parameters,
      field: makeVelocityGrid(5, 3, parameters, () => [0, 0]),
      seeds: Float32Array.of(direction * 0.375, 1),
      maximumSteps: 1
    };
    const axis = direction > 0 ? 'positive' : 'negative';
    return [
      createCase(
        `accepts a release at the rounded outer index on a ${axis} cell axis`,
        {...input, parameters: packParameters({...settings, timeBudget: 0})},
        STATUS.timeLimitReached
      ),
      createCase(
        `samples and sweeps an interior footprint at the rounded outer index on a ${axis} cell axis`,
        input,
        STATUS.timeLimitReached
      )
    ];
  });

  const stripParameters = packParameters({
    ...BASE_SETTINGS,
    fieldPlacement: {origin: [0, 0], cellSize: [1, 1]},
    initialSeparation: 0.125,
    separationRatio: 2
  });
  const strip = makeVelocityGrid(12, 5, stripParameters, () => [8, 0]);
  for (let row = 0; row < strip.height; row++) {
    strip.velocities[2 * (row * strip.width + 3)] = Number.NaN;
  }
  const crossingStrip = {
    parameters: stripParameters,
    field: strip,
    seeds: Float32Array.of(1.5, 2.5),
    maximumSteps: 1
  };

  const maskedParameters = packParameters({
    ...BASE_SETTINGS,
    fieldPlacement: {origin: [0, 0], cellSize: [1, 1]},
    initialSeparation: 0.125,
    snapshotDuration: 1
  });
  const unmasked = makeVelocityGrid(8, 8, maskedParameters, () => [0.125, 0]);
  const validity = new Uint32Array(64).fill(1);
  // At the seed this corner has zero interpolation weight. The full footprint still needs it.
  validity[3 * unmasked.width + 3] = 0;
  const masked = {...unmasked, validity};
  const maskInput = {
    parameters: maskedParameters,
    seeds: Float32Array.of(2.5, 2.5),
    maximumSteps: 1
  };

  return [
    createCase(
      'rigid float32 translation retains its initial separation',
      translation,
      STATUS.timeLimitReached
    ),
    createCase('detects a slow domain exit in one step', slowExit, STATUS.leftDomain),
    createCase(
      'detects the same domain exit with displacements smaller than a float32 position ulp',
      {...slowExit, maximumSteps: 256},
      STATUS.leftDomain
    ),
    createCase(
      'retains unit shear under a large uniform translation',
      translatedShear,
      STATUS.reached,
      0.75
    ),
    createCase(
      'retains unit shear when the two snapshots have different background translations',
      twoSnapshotShear,
      STATUS.reached,
      0.75
    ),
    ...edgeCases,
    createCase(
      'finds the interior event at one quarter even though separation returns below threshold',
      createShear(4, {snapshotDuration: 1}, -4),
      STATUS.reached,
      1 / 4
    ),
    createCase(
      'splits at the snapshot timestamp before the end snapshot becomes constant',
      createShear(8, {snapshotDuration: 0.25}, 0),
      STATUS.reached,
      1 / 8
    ),
    createCase(
      'refines passage at one in 65536 of a nominal step',
      createShear(49152, {fieldPlacement: {origin: [-65536, -4], cellSize: [16384, 1]}}),
      STATUS.reached,
      1 / 65536
    ),
    createCase(
      'orders passage just before a narrow domain exit',
      createShear(1, {
        fieldPlacement: {origin: [-1.7321, -4], cellSize: [1.7321 / 4, 1]},
        separationRatio: 2,
        timeBudget: 2
      }),
      STATUS.reached,
      Math.sqrt(3)
    ),
    createCase(
      'detects a missing strip skipped by all RK2 stage samples',
      crossingStrip,
      STATUS.leftDomain
    ),
    createCase(
      'treats a finite masked start corner as missing',
      {...maskInput, field: masked},
      STATUS.leftDomain
    ),
    createCase(
      'treats a finite masked end corner as missing',
      {...maskInput, field: unmasked, endField: masked},
      STATUS.leftDomain
    )
  ];
}
