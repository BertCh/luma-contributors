// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPURasterOccupancyFrontiersOutput} from '../../../src/raster-analysis/connected-components/frontiers/index';

type OccupancyCell = 'free' | 'occupied' | 'unknown';

export type FrontierScene = {
  width: number;
  height: number;
  occupancy: Uint32Array;
  validity?: Uint32Array;
  noDataValue?: number;
  sourceIds?: Uint32Array;
};

export function frontierGrid(width: number, height: number): GPURasterMetadata {
  return {width, height, affine: [2, 0.5, 200, 0, -3, 400], pixelInterpretation: 'area'};
}

export function frontierScene(pattern: readonly string[]): FrontierScene {
  const values: Record<string, number> = {'.': 0, '#': 1, '?': 0xffffffff};
  return {
    width: pattern[0].length,
    height: pattern.length,
    occupancy: Uint32Array.from(pattern.join(''), character => values[character])
  };
}

/** Independent enumeration of nearby coordinates, followed by breadth-first flood fill. */
export function enumerateFrontiers(scene: FrontierScene, connectivity: 4 | 8) {
  const {width, height, occupancy, validity, noDataValue, sourceIds} = scene;
  const cellCount = width * height;
  const states: OccupancyCell[] = Array.from(occupancy, (word, index) => {
    if (validity?.[index] === 0 || word === noDataValue || word === 0xffffffff) return 'unknown';
    return word === 0 ? 'free' : 'occupied';
  });
  const neighbors = states.map((_, index) => {
    const row = Math.floor(index / width);
    const column = index % width;
    const indices: number[] = [];
    for (
      let otherRow = Math.max(0, row - 1);
      otherRow <= Math.min(height - 1, row + 1);
      otherRow++
    ) {
      for (
        let otherColumn = Math.max(0, column - 1);
        otherColumn <= Math.min(width - 1, column + 1);
        otherColumn++
      ) {
        const distance = Math.abs(row - otherRow) + Math.abs(column - otherColumn);
        if (distance > 0 && (distance === 1 || connectivity === 8)) {
          indices.push(otherRow * width + otherColumn);
        }
      }
    }
    return indices;
  });
  const frontierValidity = states.map((state, index) =>
    Number(state === 'free' && neighbors[index].some(neighbor => states[neighbor] === 'unknown'))
  );
  const labels = Array<number>(cellCount).fill(0xffffffff);
  const frontiers: {id: number; sourceId: number; cellCount: number}[] = [];
  for (let representative = 0; representative < cellCount; representative++) {
    if (frontierValidity[representative] === 0 || labels[representative] !== 0xffffffff) continue;
    labels[representative] = representative;
    const queue = [representative];
    for (let next = 0; next < queue.length; next++) {
      for (const neighbor of neighbors[queue[next]]) {
        if (frontierValidity[neighbor] !== 0 && labels[neighbor] === 0xffffffff) {
          labels[neighbor] = representative;
          queue.push(neighbor);
        }
      }
    }
    frontiers.push({
      id: representative,
      sourceId: sourceIds?.[representative] ?? representative,
      cellCount: queue.length
    });
  }
  return {labels, validity: frontierValidity, frontiers};
}

export function createFrontierTestOutput(
  view: (length: number) => GraphDataView<'uint32'>,
  cellCount: number,
  capacity: number
): GPURasterOccupancyFrontiersOutput {
  return {
    labels: view(cellCount),
    validity: view(cellCount),
    frontiers: {
      ids: view(capacity),
      cellCount: view(capacity),
      sourceIds: view(capacity),
      status: {
        count: view(1),
        requiredCount: view(1),
        overflow: view(1),
        componentCount: view(1),
        iterationCount: view(1),
        converged: view(1),
        iterationLimitReached: view(1),
        complete: view(1)
      }
    }
  };
}
