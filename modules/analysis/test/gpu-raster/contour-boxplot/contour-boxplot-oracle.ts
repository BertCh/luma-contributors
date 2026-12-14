// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {
  GPUContourBoxplotOutput,
  GPUContourBoxplotParameters
} from '../../../src/raster-analysis/contour-boxplot/index';

export type RasterMember = {
  values: Float32Array;
  validity?: Uint32Array;
  noDataValue?: number;
  scale?: number;
  offset?: number;
};

export type ContourScene = {
  width: number;
  height: number;
  members: RasterMember[];
};

export function contourGrid(width: number, height: number): GPURasterMetadata {
  return {width, height, affine: [3, 1, 25, 0.5, -2, 40], pixelInterpretation: 'area'};
}

export function contourOutput(
  view: <Format extends 'uint32' | 'float32'>(
    format: Format,
    length: number
  ) => GraphDataView<Format>,
  memberCount: number,
  cellCount: number
): GPUContourBoxplotOutput {
  const raster = () => view('uint32', cellCount);
  const memberColumn = () => view('uint32', memberCount);
  const scalar = () => view('uint32', 1);
  return {
    depth: view('float32', memberCount),
    rank: memberColumn(),
    outliers: memberColumn(),
    medianMember: scalar(),
    median: raster(),
    centralLower: raster(),
    centralUpper: raster(),
    nonOutlierLower: raster(),
    nonOutlierUpper: raster(),
    validity: raster(),
    topology: {
      componentCounts: memberColumn(),
      holeCounts: memberColumn(),
      validity: memberColumn()
    },
    status: {
      validCount: scalar(),
      complete: scalar(),
      converged: scalar(),
      iterationCount: scalar(),
      iterationLimitReached: scalar()
    }
  };
}

export function nestedScene(): ContourScene {
  // Deliberately extend the background beyond one shader workgroup and one matrix tile.
  const width = 19;
  const height = 15;
  return {
    width,
    height,
    members: Array.from({length: 6}, (_, member) => ({
      values: Float32Array.from({length: width * height}, (_, index) => Number(index <= member))
    }))
  };
}

export function epsilonBoundaryScene(): ContourScene {
  return {
    width: 10,
    height: 1,
    members: Array.from({length: 3}, (_, member) => ({
      values: Float32Array.from({length: 10}, (_, cell) => Number(cell < 9 || member === 0))
    }))
  };
}

export function calibrationBoundaryScene(): ContourScene {
  return {
    width: 1,
    height: 1,
    members: Array.from({length: 3}, () => ({
      values: Float32Array.of(4097),
      scale: 4097,
      offset: -16_785_408
    }))
  };
}

export function topologyScene(): ContourScene {
  const width = 7;
  const height = 5;
  const cellCount = width * height;
  const enclosed = 2 + 2 * width;
  const corner = 1 + width;
  const isolated = width - 1;
  const ring = new Float32Array(cellCount);
  for (let row = 1; row <= 3; row++) {
    for (let column = 1; column <= 3; column++) {
      const index = column + row * width;
      if (index !== enclosed) ring[index] = 1;
    }
  }
  const calibrated = Float32Array.from(ring, value => 1 - value);
  calibrated[isolated] = 0;
  const diagonal = new Float32Array(cellCount);
  diagonal[0] = 1;
  diagonal[corner] = 1;
  diagonal[cellCount - 1] = -9;
  const openRing = ring.slice();
  openRing[corner] = 0;
  openRing[cellCount - 2] = NaN;
  return {
    width,
    height,
    members: [
      {values: calibrated, scale: -2, offset: 1},
      {values: diagonal, noDataValue: -9},
      {values: openRing},
      {values: ring, validity: new Uint32Array(cellCount).fill(7)}
    ]
  };
}

/** Test-only oracle using literal set operations and independent queue-based flood fills. */
export function computeContourBoxplot(
  scene: ContourScene,
  {isovalue, epsilon = 0}: GPUContourBoxplotParameters
) {
  const {width, height, members} = scene;
  const cellCount = width * height;
  const threshold = Math.fround(isovalue);
  const tolerance = Math.fround(epsilon);
  const settingsValid =
    Number.isFinite(threshold) && Number.isFinite(tolerance) && tolerance >= 0 && tolerance <= 1;
  const calibrated = members.map(member => {
    const scale = Math.fround(member.scale ?? 1);
    const offset = Math.fround(member.offset ?? 0);
    const nodata = Math.fround(member.noDataValue ?? NaN);
    return Array.from(member.values, (value, index) => {
      if (!Number.isFinite(value) || value === nodata || member.validity?.[index] === 0) {
        return NaN;
      }
      // Binary64 represents the product of any two binary32 inputs exactly.
      const product = value * scale;
      const productHigh = Math.fround(product);
      if (!Number.isFinite(productHigh)) return NaN;
      const productLow = Math.fround(product - productHigh);
      return Math.fround(productHigh + productLow + offset);
    });
  });
  const validity = Array.from({length: cellCount}, (_, index) =>
    Number(settingsValid && calibrated.every(values => Number.isFinite(values[index])))
  );
  const validCount = validity.reduce((sum, flag) => sum + flag, 0);
  const regions = calibrated.map(
    values =>
      new Set(
        values.flatMap((value, index) => (validity[index] && value > threshold ? [index] : []))
      )
  );
  const depth = regions.map((region, member) => {
    if (!validCount) return NaN;
    let accepted = 0;
    let compared = 0;
    for (const [firstIndex, first] of regions.entries()) {
      for (const [secondIndex, second] of regions.entries()) {
        if (firstIndex >= secondIndex || firstIndex === member || secondIndex === member) continue;
        const intersection = [...first].filter(cell => second.has(cell));
        const union = new Set([...first, ...second]);
        const outsideCount = [...region].filter(cell => !union.has(cell)).length;
        const missedCount = intersection.filter(cell => !region.has(cell)).length;
        // The binary32 epsilon times an area up to 65,536 is exact in binary64.
        if (
          (outsideCount === 0 || outsideCount < tolerance * region.size) &&
          (missedCount === 0 || missedCount < tolerance * intersection.length)
        ) {
          accepted++;
        }
        compared++;
      }
    }
    return accepted / compared;
  });
  const order = regions
    .map((_, index) => index)
    .sort((first, second) => depth[second] - depth[first] || first - second);
  const rank = regions.map((_, index) => (validCount ? order.indexOf(index) : 0xffffffff));
  const outliers = depth.map(value => Number(value === 0));
  const retained = order.filter(index => depth[index] > 0);
  const central = retained.slice(0, Math.ceil(retained.length / 2));
  const mask = (contains: (cell: number) => boolean) =>
    Array.from({length: cellCount}, (_, index) => Number(contains(index)));
  const intersectionMask = (indices: readonly number[]) =>
    mask(cell => indices.length > 0 && indices.every(index => regions[index].has(cell)));
  const unionMask = (indices: readonly number[]) =>
    mask(cell => indices.some(index => regions[index].has(cell)));
  const topology = regions.map(region => countRasterTopology(scene, region, validity));
  return {
    depth,
    rank,
    outliers,
    validity,
    validCount,
    medianMember: validCount ? order[0] : 0xffffffff,
    median: mask(cell => regions[order[0]].has(cell)),
    centralLower: intersectionMask(central),
    centralUpper: unionMask(central),
    nonOutlierLower: intersectionMask(retained),
    nonOutlierUpper: unionMask(retained),
    componentCounts: topology.map(counts => counts.componentCount),
    holeCounts: topology.map(counts => counts.holeCount)
  };
}

function countRasterTopology(
  {width, height}: ContourScene,
  region: ReadonlySet<number>,
  validity: readonly number[]
) {
  const visited = new Set<number>();
  let componentCount = 0;
  let holeCount = 0;
  for (let start = 0; start < width * height; start++) {
    if (visited.has(start)) continue;
    const foreground = region.has(start);
    let interior = true;
    const queue = [start];
    visited.add(start);
    for (let position = 0; position < queue.length; position++) {
      const cell = queue[position];
      const column = cell % width;
      const row = Math.floor(cell / width);
      if (
        !validity[cell] ||
        column === 0 ||
        row === 0 ||
        column === width - 1 ||
        row === height - 1
      ) {
        interior = false;
      }
      for (let rowDelta = -1; rowDelta <= 1; rowDelta++) {
        for (let columnDelta = -1; columnDelta <= 1; columnDelta++) {
          if (foreground && Math.abs(rowDelta) + Math.abs(columnDelta) !== 1) continue;
          const neighborColumn = column + columnDelta;
          const neighborRow = row + rowDelta;
          if (
            neighborColumn < 0 ||
            neighborColumn >= width ||
            neighborRow < 0 ||
            neighborRow >= height
          ) {
            continue;
          }
          const neighbor = neighborColumn + neighborRow * width;
          if (!visited.has(neighbor) && region.has(neighbor) === foreground) {
            visited.add(neighbor);
            queue.push(neighbor);
          }
        }
      }
    }
    if (foreground) componentCount++;
    if (!foreground && interior) holeCount++;
  }
  return {componentCount, holeCount};
}
