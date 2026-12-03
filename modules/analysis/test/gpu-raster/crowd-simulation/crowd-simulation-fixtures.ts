// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {CrowdFixture} from './crowd-simulation-oracle';

export const FLOW_FIXTURE: CrowdFixture = {
  grid: {width: 4, height: 3, affine: [2, 0, 10, 0, -2, 40], pixelInterpretation: 'area'},
  navigation: [2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, Infinity],
  navigationValidity: [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1],
  passability: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
  passabilityValidity: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1],
  positions: [
    [11, 38.5],
    [13, 35],
    [11, 35]
  ],
  velocities: [
    [0, 0],
    [0, 0],
    [0, 0]
  ],
  goals: [
    [11, 37],
    [13, 37],
    [13, 37]
  ],
  options: {timeStep: 1, freeSpeed: 0.8, jamDensity: 2, arrivalTolerance: 0.125},
  maximumSteps: 2
};

const UNIT_GRID = {
  width: 4,
  height: 3,
  affine: [1, 0, 0, 0, 1, 0],
  pixelInterpretation: 'area'
} as const;

const OPEN_CELLS = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
const FLAT_FIELD = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];

export const HALO_FIXTURE: CrowdFixture = {
  grid: UNIT_GRID,
  passability: OPEN_CELLS,
  navigation: FLAT_FIELD,
  positions: [
    [0.75, 1.5],
    [1.25, 1.5]
  ],
  velocities: [
    [0, 0],
    [0, 0]
  ],
  goals: [
    [3.5, 2.5],
    [3.5, 2.5]
  ],
  options: {timeStep: 1, freeSpeed: 0.5, interactionRadius: 1, avoidanceStrength: 0.5},
  maximumSteps: 1
};

export const WALL_FIXTURE: CrowdFixture = {
  grid: UNIT_GRID,
  passability: [1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
  navigation: FLAT_FIELD,
  positions: [[0.875, 0.875]],
  velocities: [[0.25, 0.25]],
  goals: [[3.5, 2.5]],
  options: {timeStep: 1, freeSpeed: 0.5, relaxationTime: 2},
  maximumSteps: 1
};

export const JAM_FIXTURE: CrowdFixture = {
  grid: UNIT_GRID,
  passability: OPEN_CELLS,
  navigation: [3, 2, 1, 0, 3, 2, 1, 0, 3, 2, 1, 0],
  positions: [
    [0.25, 0.5],
    [0.5, 0.5],
    [0.25, 2.5]
  ],
  velocities: [
    [0, 0],
    [0, 0],
    [0, 0]
  ],
  goals: [
    [3.5, 0.5],
    [3.5, 0.5],
    [3.5, 2.5]
  ],
  options: {timeStep: 1, freeSpeed: 0.5, jamDensity: 2, avoidanceStrength: 0},
  maximumSteps: 1
};

export const GOAL_FIXTURE: CrowdFixture = {
  ...HALO_FIXTURE,
  grid: {...UNIT_GRID, width: 1, height: 1},
  navigation: [1],
  passability: [1],
  positions: [[0.625, 0.5]],
  velocities: [[0, 0]],
  goals: [[0.75, 0.5]],
  options: {timeStep: 1, freeSpeed: 0.5, arrivalTolerance: 0.01}
};

export const SPEED_CAP_FIXTURE: CrowdFixture = {
  ...HALO_FIXTURE,
  grid: {...UNIT_GRID, width: 2051, height: 1},
  navigation: Array.from({length: 2051}, (_, column) => 2050 - column),
  passability: Array<number>(2051).fill(1),
  positions: [[2048.5, 0.5]],
  velocities: [[0, 0]],
  goals: [[2050.5, 0.5]],
  options: {timeStep: 1 / 4096, freeSpeed: 0.875}
};

export const REPRESENTABLE_POSITION_FIXTURE: CrowdFixture = {
  ...HALO_FIXTURE,
  grid: {...UNIT_GRID, width: 2, height: 1, affine: [1, 0, 500_000, 0, 1, 0]},
  navigation: [1, 0],
  passability: [1, 1],
  positions: [[500_000.96875, 0.5]],
  velocities: [[0, 0]],
  goals: [[500_001.75, 0.5]],
  options: {timeStep: 1, freeSpeed: 0.03125}
};

export const POINT_GRID_FIXTURE: CrowdFixture = {
  ...JAM_FIXTURE,
  grid: {width: 4, height: 3, affine: [-2, 0, 10, 0, 2, 20], pixelInterpretation: 'point'},
  positions: [[10.75, 20.25]],
  velocities: [[0, 0]],
  goals: [[8, 20.25]],
  options: {timeStep: 1, freeSpeed: 1, jamDensity: 0.5, avoidanceStrength: 0}
};

export const OVERFLOW_FIXTURE: CrowdFixture = {
  ...HALO_FIXTURE,
  positions: Array.from({length: 34}, () => [1.5, 1.5] as const),
  velocities: Array.from({length: 34}, () => [0, 0] as const),
  goals: Array.from({length: 34}, () => [3.5, 2.5] as const),
  options: {timeStep: 1, freeSpeed: 0.25}
};
