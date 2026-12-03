// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '@luma-contributors/analysis/analysis-core';
import {
  getRasterGridAffineFromSplatGrid,
  type GPUSplatRasterGrid
} from '@luma-contributors/analysis/splat-analysis';

export const SCENE_SCENARIO_ID = 'resident-scene-scenario';
export const SCENE_GRID = {
  width: 3,
  height: 2,
  westEdge: 0,
  northEdge: 2,
  cellSize: 1
} as const satisfies GPUSplatRasterGrid;
export const TERRAIN_GRID = getRasterGridAffineFromSplatGrid(SCENE_GRID);
export const CELL_COUNT = SCENE_GRID.width * SCENE_GRID.height;
export const SPLAT_COUNT = CELL_COUNT + 1;
export const TILE_SIZE = 16;
// A pinhole ray crosses at most the two adjacent patches of this fixed grid.
export const MAXIMUM_SENSOR_ITERATIONS = 4;
export const TIME_STEP = 1 / 8;
export const INITIAL_DEPTH = 1 / 8;
export const SCENARIOS = [
  {name: 'baseline', rainfallRate: 0},
  {name: 'rainfall', rainfallRate: 1 / 2}
] as const;

/** Bounded switches for demonstrating loss and iteration exhaustion on the same scene. */
export type ResidentSceneScenarioOptions = {
  pairCapacity?: number;
  /** Traversal budget per virtual camera ray. */
  maximumIterations?: number;
};

export function resolveSceneScenarioOptions(options: ResidentSceneScenarioOptions) {
  const {pairCapacity = SPLAT_COUNT, maximumIterations = MAXIMUM_SENSOR_ITERATIONS} = options;
  // The scene is one tile, so each synthetic splat contributes at most one pair.
  validateCapacity(SCENE_SCENARIO_ID, 'pairCapacity', pairCapacity, 1, SPLAT_COUNT);
  validateCapacity(
    SCENE_SCENARIO_ID,
    'maximumIterations',
    maximumIterations,
    0,
    MAXIMUM_SENSOR_ITERATIONS
  );
  return {pairCapacity, maximumIterations};
}

export function makeSceneSplats() {
  const positions = new Float32Array(3 * SPLAT_COUNT);
  for (let row = 0; row < SCENE_GRID.height; row++) {
    for (let column = 0; column < SCENE_GRID.width; column++) {
      positions.set(
        [column + 0.5, SCENE_GRID.northEdge - row - 0.5, 2 + column / 2 + row / 4],
        3 * (row * SCENE_GRID.width + column)
      );
    }
  }
  // A roof one metre above the northeast vertex of the west patch. Its 3/4 opacity crosses
  // the first-surface threshold and leaves 1/4 of the light for the last-surface ground sample.
  positions.set([1.5, 1.5, 3.5], 3 * CELL_COUNT);
  const scales = new Float32Array(3 * SPLAT_COUNT);
  const rotations = new Float32Array(4 * SPLAT_COUNT);
  for (let row = 0; row < SPLAT_COUNT; row++) {
    // Three horizontal sigmas span 3/8 m, short of the next cell centre one metre away.
    scales.set([1 / 8, 1 / 8, 1 / 16], 3 * row);
    rotations[4 * row] = 1;
  }
  const opacities = new Float32Array(SPLAT_COUNT).fill(1);
  opacities[CELL_COUNT] = 3 / 4;
  return {positions, scales, rotations, opacities};
}
