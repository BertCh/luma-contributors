// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUPointCloudNeighborhoodsParameterValues,
  GPUPointCloudNeighborhoods
} from '@luma-contributors/analysis/pointcloud-analysis';
import type {RunBuffer, RunBuilder} from '../../../define-run';
import {createSplatSceneData, SPLAT_CLASS, type SplatSceneData} from './scene';

const TERRAIN_SPACING = 10;
const BLOBS_PER_CROWN = 4;
const NEIGHBOR_GRID_CELL_SIZE = 24;
const NEIGHBOR_CAPACITY = 64;
const AXES = [0, 1, 2] as const;

/** Keep a representative subset for one 3D radius query per retained splat. */
export function createFieldSplatScene(aspect: number): SplatSceneData {
  const scene = createSplatSceneData(aspect);
  const {halfEast, halfNorth} = scene.extent;
  const terrainColumns = Math.round((2 * halfEast) / TERRAIN_SPACING);
  const terrainRows = Math.round((2 * halfNorth) / TERRAIN_SPACING);
  const terrainCount = terrainColumns * terrainRows;
  const forestCycle = BLOBS_PER_CROWN * scene.forests.length;
  const classCounts = new Uint32Array(SPLAT_CLASS.mast + 1);
  const retainedRows: number[] = [];
  for (let row = 0; row < scene.count; row++) {
    if (row < terrainCount) {
      const column = row % terrainColumns;
      const terrainRow = Math.floor(row / terrainColumns);
      if (column % 2 === 0 && terrainRow % 2 === 0) retainedRows.push(row);
      continue;
    }
    const landCover = scene.semanticIds[row];
    const classRow = classCounts[landCover]++;
    // Keep all four blobs of every third crown within each patch.
    if (landCover === SPLAT_CLASS.forest && Math.floor(classRow / forestCycle) % 3 !== 0) continue;
    if (landCover === SPLAT_CLASS.building && classRow % 4 !== 0) continue;
    if (landCover === SPLAT_CLASS.mast && classRow % 8 !== 0) continue;
    retainedRows.push(row);
  }

  const copyColumn = (column: Float32Array, stride: number) =>
    Float32Array.from({length: retainedRows.length * stride}, (_, word) => {
      const row = retainedRows[Math.floor(word / stride)];
      return column[row * stride + (word % stride)];
    });
  return {
    ...scene,
    count: retainedRows.length,
    positions: copyColumn(scene.positions, 3),
    scales: copyColumn(scene.scales, 3),
    rotations: copyColumn(scene.rotations, 4),
    opacities: copyColumn(scene.opacities, 1),
    colors: copyColumn(scene.colors, 4),
    semanticIds: Uint32Array.from(retainedRows, row => scene.semanticIds[row])
  };
}

/** Choose a crown for the readout using its input position in the survey. */
export function getFieldForestReferenceRow(
  data: SplatSceneData,
  east: number,
  north: number,
  visibility?: Uint32Array
): number {
  let nearestRow = 0;
  let smallestSquaredDistance = Infinity;
  for (let row = 0; row < data.count; row++) {
    if (data.semanticIds[row] !== SPLAT_CLASS.forest || visibility?.[row] === 0) continue;
    const squaredDistance =
      (data.positions[row * 3] - east) ** 2 + (data.positions[row * 3 + 1] - north) ** 2;
    if (squaredDistance < smallestSquaredDistance) {
      nearestRow = row;
      smallestSquaredDistance = squaredDistance;
    }
  }
  return nearestRow;
}

/** Builds scene-row-aligned neighbor lists, with a radius that can change without recompiling. */
export function addFieldSplatNeighbors(
  builder: RunBuilder,
  positions: RunBuffer<'float32x3'>,
  data: SplatSceneData,
  radius: number
) {
  const cellSize = NEIGHBOR_GRID_CELL_SIZE;
  const capacity = NEIGHBOR_CAPACITY;
  const origin: [number, number, number] = [Infinity, Infinity, Infinity];
  const maximum = [-Infinity, -Infinity, -Infinity];
  const dimensions: [number, number, number] = [0, 0, 0];
  // At narrow aspects a forest or hut can extend outside the nominal map rectangle.
  for (let row = 0; row < data.count; row++) {
    for (const axis of AXES) {
      const coordinate = data.positions[row * 3 + axis];
      origin[axis] = Math.min(origin[axis], coordinate);
      maximum[axis] = Math.max(maximum[axis], coordinate);
    }
  }
  for (const axis of AXES) {
    origin[axis] = (Math.floor(origin[axis] / cellSize) - 1) * cellSize;
    dimensions[axis] = Math.floor((maximum[axis] - origin[axis]) / cellSize) + 2;
  }
  const settings = builder.upload(
    'neighbor-settings',
    'float32',
    getGPUPointCloudNeighborhoodsParameterValues({radius})
  );
  const output = {
    indices: builder.allocate('neighbor-indices', 'uint32', data.count * capacity).view,
    squaredDistances: builder.allocate('neighbor-distances', 'float32', data.count * capacity).view,
    counts: builder.allocate('neighbor-counts', 'uint32', data.count).view,
    status: builder.allocate('neighbor-status', 'uint32', data.count).view
  };
  const neighborhood = new GPUPointCloudNeighborhoods({
    positions: positions.view,
    radius,
    capacity,
    parameters: settings.view,
    grid: {origin, cellSize, dimensions},
    output
  });
  builder.graph.add(neighborhood);
  return {
    neighbors: neighborhood.outputNeighbors,
    writeRadius: (nextRadius: number) =>
      settings.write(getGPUPointCloudNeighborhoodsParameterValues({radius: nextRadius}))
  };
}
