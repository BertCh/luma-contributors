// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {PointCloudGrid} from '../../src/pointcloud-analysis/operations/pointcloud-grid-index';

export const MAXIMUM_FINITE_FLOAT32 = 2 ** 128 - 2 ** 104;
export const ENDPOINT_RADIUS = 1;
export const ENDPOINT_NEIGHBOR_CAPACITY = 2;
export const ENDPOINT_QUERY_ROWS = Uint32Array.of(0, 2, 4, 5, 6, 7, 8);

export const ENDPOINT_GRID_CASES = [
  {
    name: 'positive endpoint across an overflowing displacement',
    endpoint: MAXIMUM_FINITE_FLOAT32,
    grid: {
      origin: [-MAXIMUM_FINITE_FLOAT32, 0, 0],
      cellSize: 2 ** 127,
      dimensions: [6, 6, 2]
    }
  },
  {
    name: 'negative endpoint at the grid origin',
    endpoint: -MAXIMUM_FINITE_FLOAT32,
    grid: {
      origin: [-MAXIMUM_FINITE_FLOAT32, 0, 0],
      cellSize: 1,
      dimensions: [6, 6, 2]
    }
  }
] as const;

export const THREE_CELL_ENDPOINT_GRID = {
  origin: [-(2 ** 127), 0, 0],
  cellSize: 2 ** 127,
  dimensions: [3, 1, 1]
} as const;

export const THREE_CELL_ENDPOINT_POSITIONS = Float32Array.of(
  MAXIMUM_FINITE_FLOAT32,
  0,
  0,
  MAXIMUM_FINITE_FLOAT32,
  0,
  0
);

export const ORDINARY_ROUNDING_GRID = {
  origin: [2 ** -26, 0, 0],
  cellSize: 1,
  dimensions: [1, 1, 1]
} as const;

export const ICP_CANCELLATION_CASE = {
  name: 'the inclusive cutoff after cancellation against the grid origin',
  grid: {origin: [-(2 ** -26), 0, 0], cellSize: 2 ** -28, dimensions: [8, 1, 1]},
  source: Float32Array.of(-1, 0, 0),
  target: Float32Array.of(0, 0, 0)
} as const;

export const LOWER_FACE_POSITIONS = Float32Array.of(
  MAXIMUM_FINITE_FLOAT32,
  -(2 ** -30),
  0,
  MAXIMUM_FINITE_FLOAT32,
  0,
  0,
  MAXIMUM_FINITE_FLOAT32,
  0,
  0
);

export function getEndpointPositions(endpoint: number): Float32Array {
  return Float32Array.from(
    [
      [endpoint, 2, 0],
      [endpoint, 3, 0],
      [endpoint, 1, 0],
      [endpoint, 2, 0],
      [endpoint, 5, 0],
      [NaN, 2, 0],
      [Infinity, 2, 0],
      [-Infinity, 2, 0]
    ].flat()
  );
}

export function getEndpointCorrespondencePoints(endpoint: number) {
  return {
    source: Float32Array.of(endpoint, -0.5, 0, endpoint, 4, 0, endpoint, 8, 0),
    target: Float32Array.of(endpoint, 4, 0, endpoint, 0, 0, Infinity, 0, 0)
  };
}

function getFloat32Words(values: readonly number[]): number[] {
  return [...new Uint32Array(Float32Array.from(values).buffer)];
}

/** Evaluate the cell formula in float64, where every test displacement is representable. */
export function getReferenceGridIndex(
  positions: Float32Array,
  grid: PointCloudGrid,
  mode: '3d' | 'north' | 'south'
) {
  const [width, height, depth] = grid.dimensions;
  const keys = Array.from({length: positions.length / 3}, (_, row) => {
    const position = positions.subarray(row * 3, row * 3 + 3);
    if (!position.every(Number.isFinite)) return 0xffffffff;
    const cell = Array.from(position, (value, axis) =>
      mode !== '3d' && axis === 2 ? 0 : Math.floor((value - grid.origin[axis]) / grid.cellSize)
    );
    if (cell.some((value, axis) => value < 0 || value >= grid.dimensions[axis])) return 0xffffffff;
    const gridRow = mode === 'south' ? height - 1 - cell[1] : cell[1];
    return (cell[2] * height + gridRow) * width + cell[0];
  });
  return {
    indices: keys
      .map((_, row) => row)
      .sort((first, second) => keys[first] - keys[second] || first - second),
    offsets: Array.from(
      {length: width * height * depth + 1},
      (_, key) => keys.filter(value => value < key).length
    )
  };
}

function getSquaredDistance(
  first: Float32Array,
  firstRow: number,
  second: Float32Array,
  secondRow: number
) {
  const firstOffset = firstRow * 3;
  const secondOffset = secondRow * 3;
  return (
    (first[firstOffset] - second[secondOffset]) ** 2 +
    (first[firstOffset + 1] - second[secondOffset + 1]) ** 2 +
    (first[firstOffset + 2] - second[secondOffset + 2]) ** 2
  );
}

/** Scan every row in float64 and sort by distance, then original row. */
export function getExhaustiveEndpointNeighborhoods(
  positions: Float32Array,
  queryRows = ENDPOINT_QUERY_ROWS
) {
  const indices: number[] = [];
  const squaredDistances: number[] = [];
  const counts: number[] = [];
  const status: number[] = [];
  const pointCount = positions.length / 3;
  for (const query of queryRows) {
    const valid =
      query < pointCount && positions.subarray(query * 3, query * 3 + 3).every(Number.isFinite);
    const matches = valid
      ? Array.from({length: pointCount}, (_, row) => ({
          row,
          distance: getSquaredDistance(positions, query, positions, row)
        }))
          .filter(match => match.row !== query && match.distance <= ENDPOINT_RADIUS ** 2)
          .sort((first, second) => first.distance - second.distance || first.row - second.row)
      : [];
    counts.push(matches.length);
    status.push(!valid ? 1 : matches.length > ENDPOINT_NEIGHBOR_CAPACITY ? 2 : 0);
    for (let slot = 0; slot < ENDPOINT_NEIGHBOR_CAPACITY; slot++) {
      indices.push(matches[slot]?.row ?? 0xffffffff);
      squaredDistances.push(matches[slot]?.distance ?? MAXIMUM_FINITE_FLOAT32);
    }
  }
  return {indices, squaredDistanceWords: getFloat32Words(squaredDistances), counts, status};
}

export function getExhaustiveEndpointCorrespondence(source: Float32Array, target: Float32Array) {
  const distances = Array.from({length: source.length / 3}, (_, row) => {
    const candidates = Array.from({length: target.length / 3}, (_, candidate) =>
      getSquaredDistance(source, row, target, candidate)
    ).filter(distance => distance <= ENDPOINT_RADIUS ** 2);
    return Math.min(...candidates);
  });
  const matches = distances.filter(Number.isFinite);
  return {
    mask: distances.map(distance => Number(Number.isFinite(distance))),
    count: matches.length,
    residual: Math.sqrt(matches.reduce((sum, distance) => sum + distance, 0) / matches.length)
  };
}
