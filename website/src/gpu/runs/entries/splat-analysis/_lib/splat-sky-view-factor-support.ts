// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSplatRayGridParameterValues,
  GPUSplatRayGrid,
  validateSplatRayGridQueryCompatibility
} from '@luma-contributors/analysis/splat-analysis';
import type {RunBuilder} from '../../../define-run';
import {allocateSplatStatus, getSplatMapGrid, uploadSplatScene} from './graph';
import {createSplatSceneData, type SplatSceneData} from './scene';

const TARGET_HEIGHT = 4;
const RAY_CELL_SIZE = 28;
const RAY_GRID_PADDING = 32;

export const SPLAT_SURVEY_WALK_LIMITS = {maximumRayCells: 256, maximumCellSplats: 384};

/** North-up targets in the same row order as the displayed raster. */
export function createSplatGroundTargets(aspect: number, rows: number) {
  const data = createSplatSceneData(aspect);
  const grid = getSplatMapGrid(data, rows);
  const targetCount = grid.width * grid.height;
  const positions = new Float32Array(targetCount * 3);
  for (let row = 0; row < grid.height; row++) {
    const north = grid.northEdge - (row + 0.5) * grid.cellSize;
    for (let column = 0; column < grid.width; column++) {
      const east = grid.westEdge + (column + 0.5) * grid.cellSize;
      const elevation = data.getGroundElevation(east, north) + TARGET_HEIGHT;
      positions.set([east, north, elevation], (row * grid.width + column) * 3);
    }
  }
  return {data, grid, positions, targetCount};
}

/** One GPU-built index over the unchanged survey, including support outside the target map. */
export function addSplatSurveyRayGrid(builder: RunBuilder, data: SplatSceneData) {
  validateSplatRayGridQueryCompatibility(data.count);
  const {scene} = uploadSplatScene(builder, data);
  // The forest and huts keep their eastings even on a narrow canvas.
  const halfEast = Math.max(400, data.extent.halfEast + RAY_GRID_PADDING);
  const halfNorth = data.extent.halfNorth + RAY_GRID_PADDING;
  const dimensions = [
    Math.ceil((2 * halfEast) / RAY_CELL_SIZE),
    Math.ceil((2 * halfNorth) / RAY_CELL_SIZE),
    Math.ceil((data.extent.top + 2 * RAY_GRID_PADDING) / RAY_CELL_SIZE)
  ] as const;
  const settings = builder.upload(
    'ray-grid-settings',
    'float32',
    getGPUSplatRayGridParameterValues({
      origin: [-halfEast, -halfNorth, -RAY_GRID_PADDING],
      cellSize: RAY_CELL_SIZE
    })
  );
  const cellCount = dimensions[0] * dimensions[1] * dimensions[2];
  const cellOffsets = builder.allocate('ray-grid-offsets', 'uint32', cellCount + 1);
  // Allow more than the average support-box fanout without sorting the worst case for every row.
  const sceneRows = builder.allocate('ray-grid-pairs', 'uint32', data.count * 12);
  const status = allocateSplatStatus(builder, 'ray-grid', [
    'count',
    'requiredCount',
    'overflow',
    'candidateOverflow',
    'invalidCount',
    'unresolvedCount',
    'complete'
  ]);
  const rayGrid = new GPUSplatRayGrid({
    scene,
    dimensions,
    parameters: settings.view,
    maximumRowCells: 27, // 3 cells per axis for supports narrower than two cells.
    output: {cellOffsets: cellOffsets.view, sceneRows: sceneRows.view, status: status.views}
  });
  builder.graph.add(rayGrid);
  return {scene, rayGrid: rayGrid.port};
}
