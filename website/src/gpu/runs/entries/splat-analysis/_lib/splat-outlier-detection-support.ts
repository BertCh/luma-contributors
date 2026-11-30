// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUPointCloudNeighborhoods} from '@luma-contributors/analysis/pointcloud-analysis';
import type {
  GPUSplatNeighborsPort,
  GPUSplatScene
} from '@luma-contributors/analysis/splat-analysis';
import type {RunBuilder} from '../../../define-run';
import {SPLAT_CLASS, type SplatSceneData} from './scene';

/** Keep the large-scale layout while bounding the work of one search per retained centre. */
export function sampleSplatGroupsScene(
  data: SplatSceneData,
  {preserveRidge = false}: {preserveRidge?: boolean} = {}
): SplatSceneData {
  const occupied = new Set<string>();
  const sourceRows: number[] = [];
  let crownBlob = 0;
  for (let row = 0; row < data.count; row++) {
    const landCover = data.semanticIds[row];
    if (landCover === SPLAT_CLASS.forest) {
      // The scene emits four blobs for every crown. Keep two on opposite sides.
      if (crownBlob++ % 2 === 0) sourceRows.push(row);
      continue;
    }

    const [east, north, elevation] = data.positions.subarray(row * 3, row * 3 + 3);
    let cell: string;
    if (landCover === SPLAT_CLASS.mast) {
      cell = `mast/${Math.floor(elevation / 3)}`;
    } else if (landCover === SPLAT_CLASS.building) {
      cell = `hut/${Math.floor(east / 7)}/${Math.floor(north / 7)}/${Math.floor(elevation / 7)}`;
    } else {
      // The finer ridge sample keeps nearby centres on steep rock and snow surfaces.
      const ridge = landCover === SPLAT_CLASS.rock || landCover === SPLAT_CLASS.snow;
      const spacing = preserveRidge && ridge ? 10 : 20;
      const column = Math.floor((east + data.extent.halfEast) / spacing);
      const band = Math.floor((north + data.extent.halfNorth) / spacing);
      cell = `ground/${spacing}/${column}/${band}`;
    }
    if (!occupied.has(cell)) {
      occupied.add(cell);
      sourceRows.push(row);
    }
  }

  const copyColumn = (source: Float32Array, components: number) => {
    const column = new Float32Array(sourceRows.length * components);
    for (const [row, sourceRow] of sourceRows.entries()) {
      column.set(
        source.subarray(sourceRow * components, (sourceRow + 1) * components),
        row * components
      );
    }
    return column;
  };
  return {
    ...data,
    count: sourceRows.length,
    positions: copyColumn(data.positions, 3),
    scales: copyColumn(data.scales, 3),
    rotations: copyColumn(data.rotations, 4),
    opacities: copyColumn(data.opacities, 1),
    colors: copyColumn(data.colors, 4),
    semanticIds: Uint32Array.from(sourceRows, row => data.semanticIds[row])
  };
}

/** Append distinct example rows for the three enabled tests, interleaved across the valley. */
export function addSplatSurveyDebris(data: SplatSceneData): SplatSceneData {
  const count = data.count + 36;
  const positions = new Float32Array(count * 3);
  const scales = new Float32Array(count * 3);
  const rotations = new Float32Array(count * 4);
  const opacities = new Float32Array(count);
  const colors = new Float32Array(count * 4);
  const semanticIds = new Uint32Array(count);
  positions.set(data.positions);
  scales.set(data.scales);
  rotations.set(data.rotations);
  opacities.set(data.opacities);
  colors.set(data.colors);
  semanticIds.set(data.semanticIds);

  for (let index = 0; index < count - data.count; index++) {
    const row = data.count + index;
    const column = index % 9;
    const band = Math.floor(index / 9);
    const example = (column + band) % 3;
    const east = data.extent.halfEast * (-0.8 + 0.2 * column + 0.055 * Math.sin(index * 2.4));
    const north = -378 + 73 * band + 24 * Math.sin(index * 2.05 + 0.3);
    const height = example === 0 ? 100 : 5;
    const scale = example === 1 ? 11 + (index % 13) * 1.4 : 3;
    positions.set([east, north, data.getGroundElevation(east, north) + height], row * 3);
    scales.set([scale, scale * 0.8, scale * 0.6], row * 3);
    rotations.set([1, 0, 0, 0], row * 4);
    opacities[row] = example === 2 ? 0.014 + (index % 8) * 0.012 : 0.72;
    colors.set([0.5, 0.5, 0.5, 1], row * 4);
    semanticIds[row] = SPLAT_CLASS.meadow;
  }
  return {...data, count, positions, scales, rotations, opacities, colors, semanticIds};
}

/** Scene-aligned radius lists with the producer's diagnostics and retained squared distances. */
export function addSplatGroupNeighbors(
  builder: RunBuilder,
  scene: GPUSplatScene,
  data: SplatSceneData,
  radius: number,
  capacity: number
): GPUSplatNeighborsPort {
  const {halfEast, halfNorth, bottom, top} = data.extent;
  const minimum = [-halfEast, -halfNorth, bottom];
  const maximum = [halfEast, halfNorth, top];
  // The forest margins can extend past the displayed map on narrow canvases.
  for (let word = 0; word < data.positions.length; word++) {
    const axis = word % 3;
    minimum[axis] = Math.min(minimum[axis], data.positions[word]);
    maximum[axis] = Math.max(maximum[axis], data.positions[word]);
  }
  const cellSize = radius;
  const origin = [minimum[0] - cellSize, minimum[1] - cellSize, minimum[2] - cellSize] as const;
  const getDimension = (axis: number) => Math.ceil((maximum[axis] - minimum[axis]) / cellSize) + 2;
  const dimensions = [getDimension(0), getDimension(1), getDimension(2)] as const;
  const output = {
    indices: builder.allocate('neighbor-indices', 'uint32', data.count * capacity).view,
    squaredDistances: builder.allocate('neighbor-distances', 'float32', data.count * capacity).view,
    counts: builder.allocate('neighbor-counts', 'uint32', data.count).view,
    status: builder.allocate('neighbor-status', 'uint32', data.count).view
  };
  builder.graph.add(
    new GPUPointCloudNeighborhoods({
      positions: scene.positions,
      radius,
      capacity,
      grid: {origin, cellSize, dimensions},
      output
    })
  );
  return {...output, capacity};
}
