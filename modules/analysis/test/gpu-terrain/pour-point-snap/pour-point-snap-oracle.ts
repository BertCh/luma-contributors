// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

export type PourPointSnapCase = {
  grid: GPURasterMetadata;
  searchDistance: number;
  accumulation: Float32Array;
  validity?: Uint32Array;
  noDataValue?: number;
  scale?: number;
  offset?: number;
  accumulationConverged?: number;
  pourPoints: Uint32Array;
  pourPointIds: Uint32Array;
};

/** Exhaustive float64 world-distance enumeration, without a pixel window, sorted by rank. */
export function enumeratePourPointSnaps(input: PourPointSnapCase) {
  const {grid, accumulation, pourPoints, pourPointIds} = input;
  const {width, height} = grid;
  const noDataValue = input.noDataValue === undefined ? undefined : Math.fround(input.noDataValue);
  const scale = Math.fround(input.scale ?? 1);
  const offset = Math.fround(input.offset ?? 0);
  const [columnToX, rowToX, , columnToY, rowToY] = grid.affine;
  // The common world origin and center offset cancel from pairwise center displacements.
  const centers = Array.from({length: width * height}, (_, cell) => {
    const column = cell % width;
    const row = Math.floor(cell / width);
    return [columnToX * column + rowToX * row, columnToY * column + rowToY * row];
  });
  const snappedCells: number[] = [];
  const distance: number[] = [];
  const validity: number[] = [];
  for (const outlet of pourPoints) {
    const candidates: {cell: number; accumulation: number; distance: number}[] = [];
    const source = centers[outlet];
    if (
      source &&
      (input.accumulationConverged === undefined || input.accumulationConverged === 1)
    ) {
      for (const [cell, center] of centers.entries()) {
        const value = accumulation[cell];
        const score = value * scale + offset;
        const separation = Math.hypot(center[0] - source[0], center[1] - source[1]);
        if (
          input.validity?.[cell] !== 0 &&
          Number.isFinite(value) &&
          value !== noDataValue &&
          score >= 0 &&
          score <= 2 ** 128 - 2 ** 104 &&
          separation <= input.searchDistance
        ) {
          candidates.push({cell, accumulation: score, distance: separation});
        }
      }
    }
    candidates.sort(
      (first, second) =>
        second.accumulation - first.accumulation ||
        first.distance - second.distance ||
        first.cell - second.cell
    );
    const winner = candidates[0];
    snappedCells.push(winner?.cell ?? 0xffffffff);
    distance.push(winner?.distance ?? NaN);
    validity.push(winner ? 1 : 0);
  }
  return {
    pourPoints: snappedCells,
    pourPointIds: Array.from(pourPointIds),
    distance,
    validity,
    unresolvedCount: validity.filter(value => value === 0).length
  };
}

type BoundaryCase = {
  name: string;
  input: PourPointSnapCase;
  winner: number;
  distance: number;
  unresolvedCount: number;
};

const TWO_CELL_OUTLET: Pick<
  PourPointSnapCase,
  'grid' | 'searchDistance' | 'pourPoints' | 'pourPointIds'
> = {
  grid: {width: 2, height: 1, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
  searchDistance: 1,
  pourPoints: Uint32Array.of(0),
  pourPointIds: Uint32Array.of(177)
};
const ONE_CELL_OUTLET = {
  ...TWO_CELL_OUTLET,
  grid: {...TWO_CELL_OUTLET.grid, width: 1},
  searchDistance: 0
};
const SLIGHTLY_SHEARED_AFFINE = [1, 0, 0, 1 / 8192, 1, 0] as const;

export const POUR_POINT_SNAP_BOUNDARY_CASES: BoundaryCase[] = [
  {
    name: 'excludes the higher-accumulation cell just beyond the radius',
    input: {
      ...TWO_CELL_OUTLET,
      grid: {...TWO_CELL_OUTLET.grid, affine: SLIGHTLY_SHEARED_AFFINE},
      accumulation: Float32Array.of(1, 9)
    },
    winner: 0,
    distance: 0,
    unresolvedCount: 0
  },
  {
    name: 'breaks near-equal distances before consulting the cell index',
    input: {
      ...TWO_CELL_OUTLET,
      grid: {...TWO_CELL_OUTLET.grid, height: 2, affine: SLIGHTLY_SHEARED_AFFINE},
      searchDistance: 1.25,
      accumulation: Float32Array.of(NaN, 9, 9, NaN)
    },
    winner: 2,
    distance: 1,
    unresolvedCount: 0
  },
  {
    name: 'ranks distinct accumulations that would round to the same calibrated float32',
    input: {
      ...TWO_CELL_OUTLET,
      accumulation: Float32Array.of(1, 1 + 2 ** -23),
      scale: 1,
      offset: 3
    },
    winner: 1,
    distance: 1,
    unresolvedCount: 0
  },
  {
    name: 'rejects a negative calibrated score that rounds to zero under separate operations',
    input: {
      ...ONE_CELL_OUTLET,
      accumulation: Float32Array.of(1 + 2 ** -23),
      scale: 1 - 2 ** -23,
      offset: -1
    },
    winner: 0xffffffff,
    distance: NaN,
    unresolvedCount: 1
  },
  {
    name: 'uses distance alone to break a zero-scale accumulation tie',
    input: {...TWO_CELL_OUTLET, accumulation: Float32Array.of(3, 100), scale: 0, offset: 5},
    winner: 0,
    distance: 0,
    unresolvedCount: 0
  },
  {
    name: 'rejects a calibrated score above the float32 finite limit',
    input: {
      ...ONE_CELL_OUTLET,
      accumulation: Float32Array.of(2 ** 128 - 2 ** 104),
      scale: 2
    },
    winner: 0xffffffff,
    distance: NaN,
    unresolvedCount: 1
  },
  {
    name: 'accepts the largest finite float32 as a calibrated score',
    input: {...ONE_CELL_OUTLET, accumulation: Float32Array.of(2 ** 128 - 2 ** 104)},
    winner: 0,
    distance: 0,
    unresolvedCount: 0
  }
];

export function createShearedPourPointSnapCase(): PourPointSnapCase {
  const accumulation = new Float32Array(35).fill(NaN);
  const validity = new Uint32Array(35).fill(2);
  accumulation[0] = Infinity;
  accumulation[7] = 999; // In range of outlet 0, but raw no-data.
  accumulation[8] = 300; // Wrong diagonal of the shear.
  accumulation[9] = 8;
  accumulation[10] = 12;
  accumulation[16] = 4;
  accumulation[17] = 400; // Too far in the column direction.
  accumulation[22] = 12;
  accumulation[23] = 100;
  validity[23] = 0;
  accumulation[26] = 7;
  accumulation[27] = -4;
  accumulation[33] = 7;
  return {
    grid: {
      width: 7,
      height: 5,
      affine: [2, 1, 2 ** 38, 0, -1, -(2 ** 38)],
      pixelInterpretation: 'area'
    },
    searchDistance: 1.5,
    accumulation,
    validity,
    noDataValue: 999,
    scale: 2,
    offset: 1,
    accumulationConverged: 1,
    pourPoints: Uint32Array.of(16, 16, 3, 0, 33, 34, 35, 0xffffffff),
    pourPointIds: Uint32Array.of(901, 17, 44, 7, 1234, 77, 0, 0xffffffff)
  };
}
