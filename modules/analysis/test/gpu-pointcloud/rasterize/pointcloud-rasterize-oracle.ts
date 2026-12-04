// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUPointCloudRasterizeOutput,
  GPUPointCloudRasterizeSettings
} from '../../../src/pointcloud-analysis/rasterize/index';

type RasterizeOracleInput = GPUPointCloudRasterizeSettings & {
  positions: Float32Array;
  values?: Float32Array;
  mask?: Uint32Array;
};

export type RasterizeOracleResult = Record<
  Exclude<keyof GPUPointCloudRasterizeOutput, 'status' | 'cellRows'>,
  number[]
>;

// Float64 terms are exact integers in units of 2^-1074. Convert the cancelled integer only
// once, using enough leading bits for a float64 result, before taking the statistical quotient.
function sumOracleTerms(terms: readonly number[]): number {
  const bytes = new DataView(new ArrayBuffer(8));
  let total = 0n;
  for (const term of terms) {
    bytes.setFloat64(0, term);
    const bits = bytes.getBigUint64(0);
    const exponent = Number((bits >> 52n) & 0x7ffn);
    const magnitude = (bits & 0xfffffffffffffn) | (exponent === 0 ? 0n : 1n << 52n);
    const units = magnitude << BigInt(Math.max(0, exponent - 1));
    total += bits >> 63n === 0n ? units : -units;
  }
  if (total === 0n) return 0;
  const magnitude = total < 0n ? -total : total;
  const shift = Math.max(0, magnitude.toString(2).length - 54);
  return (total < 0n ? -1 : 1) * Number(magnitude >> BigInt(shift)) * 2 ** (shift - 1074);
}

// Exhaustive cell-centric double-precision reference. The GPU walks a bounded stencil per point.
export function rasterizePointCloudOnCPU(input: RasterizeOracleInput): RasterizeOracleResult {
  const {grid, positions, mask, values, mode = 'radius', power = 1, emptyCellValue = -9999} = input;
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const determinant = columnX * rowY - rowX * columnY;
  const centreShift = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  const radius =
    input.radius ??
    Math.max(
      Math.hypot(columnX + rowX, columnY + rowY),
      Math.hypot(columnX - rowX, columnY - rowY)
    );
  const result: RasterizeOracleResult = {
    pointCount: [],
    minimum: [],
    maximum: [],
    mean: [],
    standardDeviation: [],
    idw: [],
    validity: []
  };

  for (let row = 0; row < grid.height; row++) {
    for (let column = 0; column < grid.width; column++) {
      const pixelColumn = column + centreShift;
      const pixelRow = row + centreShift;
      const centreX = originX + columnX * pixelColumn + rowX * pixelRow;
      const centreY = originY + columnY * pixelColumn + rowY * pixelRow;
      const observations: {value: number; distance: number}[] = [];
      let minimum = Infinity;
      let maximum = -Infinity;
      let nearest = Infinity;
      for (let point = 0; point < positions.length / 3; point++) {
        if (mask?.[point] === 0) continue;
        const positionX = positions[3 * point];
        const positionY = positions[3 * point + 1];
        const value = values?.[point] ?? positions[3 * point + 2];
        if (![positionX, positionY, value].every(Number.isFinite)) continue;

        let distance = 0;
        if (mode === 'bin') {
          const offsetX = positionX - originX;
          const offsetY = positionY - originY;
          const pointColumn = (rowY * offsetX - rowX * offsetY) / determinant;
          const pointRow = (columnX * offsetY - columnY * offsetX) / determinant;
          if (
            Math.floor(pointColumn + 0.5 - centreShift) !== column ||
            Math.floor(pointRow + 0.5 - centreShift) !== row
          ) {
            continue;
          }
        } else {
          distance = Math.hypot(positionX - centreX, positionY - centreY);
          if (!(distance < radius)) continue;
        }
        observations.push({value, distance});
        minimum = Math.min(minimum, value);
        maximum = Math.max(maximum, value);
        nearest = Math.min(nearest, distance);
      }

      const count = observations.length;
      result.pointCount.push(count);
      result.validity.push(Number(count > 0));
      if (count === 0) {
        for (const field of ['minimum', 'maximum', 'mean', 'standardDeviation', 'idw'] as const) {
          result[field].push(emptyCellValue);
        }
        continue;
      }
      const admitted = observations.map(({value}) => value);
      const mean = sumOracleTerms(admitted) / count;
      const variance = admitted.reduce((total, value) => total + (value - mean) ** 2, 0) / count;
      result.minimum.push(minimum);
      result.maximum.push(maximum);
      result.mean.push(mean);
      result.standardDeviation.push(Math.sqrt(variance));
      const exact = observations.find(({distance}) => distance === 0);
      if (exact) {
        result.idw.push(exact.value);
      } else {
        const weights = observations.map(({distance}) => (nearest / distance) ** power);
        const totalWeight = sumOracleTerms(weights);
        const weightedSum = sumOracleTerms(admitted.map((value, index) => value * weights[index]));
        result.idw.push(weightedSum / totalWeight);
      }
    }
  }
  return result;
}

export const BIN_GRID = {
  width: 3,
  height: 2,
  affine: [1, 0, -3, 0, -1, 1],
  pixelInterpretation: 'area'
} as const;

export const BIN_POINTS = Float32Array.of(
  -3,
  1,
  5, // Included at both initial edges.
  -2,
  0.5,
  9, // Internal column edge goes to column 1.
  -2.75,
  0,
  -3, // Internal row edge goes to row 1 with a southward affine.
  -2.5,
  0.5,
  1, // Exact centre, but bin IDW keeps the first admitted row.
  -2.75,
  0.75,
  -1,
  0,
  0.5,
  100, // Terminal column edge.
  -2,
  -1,
  -100, // Terminal row edge.
  NaN,
  0.5,
  1000,
  -1.5,
  -0.5,
  Infinity
);

export const RADIUS_GRID = {
  width: 4,
  height: 1,
  affine: [1, 0, -2, 0, -1, 0],
  pixelInterpretation: 'area'
} as const;

export const RADIUS_POINTS = Float32Array.of(
  -2.25,
  -0.5,
  10, // Outside the raster and within radius of cell 0.
  -1.5,
  -0.5,
  2, // Exact centre overrides nonzero distances.
  -1.5,
  -0.5,
  99, // The earlier of the exact-centre inputs wins.
  0.25,
  -0.5,
  8, // Exactly at the strict radius of cell 3.
  -0.75,
  -0.5,
  -4, // Exactly at the strict radius of cell 2.
  -0.5,
  0.75,
  100 // Exactly at the strict radius of cell 1.
);

const EXTERIOR_SCALE = 2 ** 125;
const DIAGONAL_SCALE = 2 ** 124;

export const RASTERIZE_REVIEW_CASES = [
  {
    name: 'an interior edge after a translation between float32 origins',
    settings: {
      grid: {
        width: 2,
        height: 1,
        affine: [1, 0, 16777217, 0, 1, 0],
        pixelInterpretation: 'area'
      },
      mode: 'bin'
    },
    positions: Float32Array.of(16777218, 0.5, 31),
    pointCount: [0, 1],
    cell: 1,
    idw: 31
  },
  {
    name: 'a point just below a skewed affine edge',
    settings: {
      grid: {
        width: 6,
        height: 1,
        affine: [1 + 2 ** -23, 1, 0, 0, 1, 0],
        pixelInterpretation: 'area'
      },
      mode: 'bin'
    },
    positions: Float32Array.of(5.500000476837158, 0.5, 29),
    pointCount: [0, 0, 0, 0, 1, 0],
    cell: 4,
    idw: 29
  },
  {
    name: 'points just inside, on, and just outside the strict radius',
    settings: {
      grid: {width: 1, height: 1, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'point'},
      radius: 5
    },
    positions: Float32Array.of(3 - 2 ** -22, 4, 17, 3, 4, 91, 3 + 2 ** -22, 4, 103),
    pointCount: [1],
    cell: 0,
    idw: 17
  },
  {
    name: 'forward affine edges with a rounded inverse',
    settings: {
      grid: {width: 2, height: 1, affine: [41, 0, 0, 0, 41, 0], pixelInterpretation: 'area'},
      mode: 'bin'
    },
    positions: Float32Array.of(41, 20, 13, 82, 20, 109),
    pointCount: [0, 1],
    cell: 1,
    idw: 13
  },
  {
    name: 'forward affine edges in a skewed grid',
    settings: {
      grid: {width: 2, height: 1, affine: [41, 3, -10, 2, -5, 20], pixelInterpretation: 'area'},
      mode: 'bin'
    },
    positions: Float32Array.of(32.5, 19.5, 17, 73.5, 21.5, 37),
    pointCount: [0, 1],
    cell: 1,
    idw: 17
  },
  {
    name: 'a near hit before an exact centre hit',
    settings: {
      grid: {width: 1, height: 1, affine: [1, 0, -0.5, 0, 1, -0.5], pixelInterpretation: 'area'},
      radius: 0.25
    },
    positions: Float32Array.of(2 ** -26, 0, 7, 0, 0, 23),
    pointCount: [2],
    cell: 0,
    idw: 23
  },
  {
    name: 'a weighted numerator 96 binary orders below the data scale',
    settings: {
      grid: {width: 1, height: 1, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'point'},
      radius: 2,
      power: 8
    },
    positions: Float32Array.of(2 ** -12, 0, 0, 1, 0, 2 ** 96),
    pointCount: [2],
    cell: 0,
    idw: 1
  },
  {
    name: 'a distance ratio below float32 with a representable powered weight',
    settings: {
      grid: {
        width: 1,
        height: 1,
        affine: [2 ** 80, 0, 0, 0, 2 ** 80, 0],
        pixelInterpretation: 'point'
      },
      radius: 2 ** 81,
      power: 1 / 32
    },
    positions: Float32Array.of(2 ** -80, 0, 0, 2 ** 80, 0, 33),
    pointCount: [2],
    cell: 0,
    idw: 1
  },
  {
    name: 'an exterior point with a world offset above float32 range',
    settings: {
      grid: {
        width: 6,
        height: 1,
        affine: [EXTERIOR_SCALE, 0, -2 * EXTERIOR_SCALE, 0, EXTERIOR_SCALE, 0],
        pixelInterpretation: 'area'
      },
      radius: 4 * EXTERIOR_SCALE
    },
    positions: Float32Array.of(6.5 * EXTERIOR_SCALE, 0.5 * EXTERIOR_SCALE, 19),
    pointCount: [0, 0, 0, 0, 0, 1],
    cell: 5,
    idw: 19
  },
  {
    name: 'the float32 predecessor and successor of the largest supported radius',
    settings: {
      grid: {
        width: 1,
        height: 1,
        affine: [EXTERIOR_SCALE, 0, 0, 0, EXTERIOR_SCALE, 0],
        pixelInterpretation: 'point'
      },
      radius: 4 * EXTERIOR_SCALE
    },
    positions: Float32Array.of(
      (1 - 2 ** -24) * 4 * EXTERIOR_SCALE,
      0,
      17,
      4 * EXTERIOR_SCALE,
      0,
      91,
      (1 + 2 ** -23) * 4 * EXTERIOR_SCALE,
      0,
      103
    ),
    pointCount: [1],
    cell: 0,
    idw: 17
  },
  {
    name: 'large diagonal distances for circular support and IDW',
    settings: {
      grid: {
        width: 1,
        height: 1,
        affine: [DIAGONAL_SCALE, 0, 0, 0, DIAGONAL_SCALE, 0],
        pixelInterpretation: 'point'
      },
      radius: 8 * DIAGONAL_SCALE
    },
    positions: Float32Array.of(
      3 * DIAGONAL_SCALE,
      4 * DIAGONAL_SCALE,
      0,
      4.5 * DIAGONAL_SCALE,
      6 * DIAGONAL_SCALE,
      5,
      6 * DIAGONAL_SCALE,
      6 * DIAGONAL_SCALE,
      103
    ),
    pointCount: [2],
    cell: 0,
    idw: 2
  }
] as const satisfies readonly {
  name: string;
  settings: GPUPointCloudRasterizeSettings;
  positions: Float32Array;
  pointCount: readonly number[];
  cell: number;
  idw: number;
}[];

export const CANCELLATION_SETTINGS = {
  grid: {width: 1, height: 1, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'point'},
  radius: 1
} as const;

const LARGE_CANCELLATION_VALUE = 2 ** 100;
export const CANCELLATION_ORDERS = [
  Float32Array.of(
    0.25,
    0,
    LARGE_CANCELLATION_VALUE,
    0,
    0.25,
    1,
    -0.25,
    0,
    -LARGE_CANCELLATION_VALUE
  ),
  Float32Array.of(
    0.25,
    0,
    LARGE_CANCELLATION_VALUE,
    -0.25,
    0,
    -LARGE_CANCELLATION_VALUE,
    0,
    0.25,
    1
  )
];

export const WEIGHTED_CANCELLATION_SETTINGS = {...CANCELLATION_SETTINGS, radius: 5, power: 1};
export const WEIGHTED_CANCELLATION_ORDERS = [
  Float32Array.of(3, 0, -12582911, 4, 0, 16777215),
  Float32Array.of(4, 0, 16777215, 3, 0, -12582911)
];
