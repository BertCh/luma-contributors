// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUPointCloudHeightProps} from '../../src/pointcloud-analysis/operations/gpu-pointcloud-height';

export const HEIGHT_GRID = {
  origin: [0, 0],
  cellSize: 1,
  width: 2,
  height: 2,
  rowDirection: 'north'
} as const;
export const HEIGHT_COVERAGE_BIT = 2;
const ELEVATION_SCALE = 2 ** 127;
export const MAXIMUM_FLOAT32 = (2 - 2 ** -23) * ELEVATION_SCALE;
const MAXIMUM_FLOAT32_ULP = 2 ** 104;
export const MINIMUM_ODD_NORMAL = 2 ** -126 + 2 ** -149;
const NEAR_CENTER_OFFSET = 7 / 32768;
export const NEAR_FIRST_CENTER = [0.5, 0.5 + NEAR_CENTER_OFFSET, 0] as const;
export const IDW_SETTINGS = {method: 'idw', radius: 2, power: 2, minimumSupport: 2} as const;

type Position = readonly [number, number, number];

export const HEIGHT_PRECISION_LIMIT_CASES = [
  {
    name: 'IDW rounds away two positive support weights',
    interpolation: IDW_SETTINGS,
    elevations: [MAXIMUM_FLOAT32, MAXIMUM_FLOAT32, -MAXIMUM_FLOAT32, 0],
    coverage: [2, 2, 2, 0],
    queries: [
      [NEAR_FIRST_CENTER[0], NEAR_FIRST_CENTER[1], -MAXIMUM_FLOAT32_ULP],
      [NEAR_FIRST_CENTER[0], NEAR_FIRST_CENTER[1], MAXIMUM_FLOAT32]
    ],
    // The normalized elevation rounds to M - 2U, giving -(M - U) and 2U.
    referenceHeightWords: [0xff7ffffe, 0x74000000]
  },
  {
    name: 'IDW loses the new weight when the closest cell is visited first',
    interpolation: IDW_SETTINGS,
    elevations: [MAXIMUM_FLOAT32, 0, 0, 0],
    coverage: [2, 2, 0, 0],
    queries: [[0.5 + NEAR_CENTER_OFFSET, 0.5, MAXIMUM_FLOAT32]],
    // In either traversal order, the normalized elevation M / (1 + (d / (1 - d))²)
    // rounds to M - U at offset d. The height at z = M is exactly U.
    referenceHeightWords: [0x73800000]
  },
  {
    name: 'IDW loses the previous weight when the closest cell is visited last',
    interpolation: IDW_SETTINGS,
    elevations: [0, MAXIMUM_FLOAT32, 0, 0],
    coverage: [2, 2, 0, 0],
    queries: [[1.5 - NEAR_CENTER_OFFSET, 0.5, MAXIMUM_FLOAT32]],
    referenceHeightWords: [0x73800000]
  },
  {
    name: 'IDW underflows the previous weight while rescaling to the closest cell',
    interpolation: {...IDW_SETTINGS, power: 8},
    elevations: [0, MAXIMUM_FLOAT32, 0, 0],
    coverage: [2, 2, 0, 0],
    queries: [[1.5 - 2 ** -20, 0.5, MAXIMUM_FLOAT32]],
    // The rescale factor is near 2^-160, below the smallest float32 subnormal. The
    // mathematical elevation differs from M by less than half an ULP and rounds to M.
    referenceHeightWords: [0]
  },
  {
    name: 'half-scale bilinear residual is midway between subnormals',
    interpolation: {method: 'bilinear'},
    elevations: [MAXIMUM_FLOAT32, -MAXIMUM_FLOAT32, 4 * MINIMUM_ODD_NORMAL, 0],
    coverage: [2, 2, 2, 2],
    queries: [[1, 1, 0]],
    // Four equal weights leave -N after the two signed endpoints cancel.
    referenceHeightWords: [0x80800001]
  },
  {
    name: 'a small bilinear term precedes the cancelling endpoints',
    interpolation: {method: 'bilinear'},
    elevations: [1, MAXIMUM_FLOAT32, -MAXIMUM_FLOAT32, 1],
    coverage: [2, 2, 2, 2],
    queries: [[1, 1, 0]],
    // The two outer quarter-weight terms contribute -0.5 together.
    referenceHeightWords: [0xbf000000]
  }
] as const;

/** Sum rounded float64 terms exactly in units of 2^-1074, then round to float64 once. */
function sumFiniteTerms(terms: readonly number[]): number {
  const bytes = new DataView(new ArrayBuffer(8));
  let total = 0n;
  for (const term of terms) {
    bytes.setFloat64(0, term);
    const bits = bytes.getBigUint64(0);
    const exponent = Number((bits >> 52n) & 0x7ffn);
    const significand = (bits & 0xfffffffffffffn) | (exponent === 0 ? 0n : 1n << 52n);
    const units = significand << BigInt(Math.max(0, exponent - 1));
    total += bits >> 63n === 0n ? units : -units;
  }
  const magnitude = total < 0n ? -total : total;
  const shift = Math.max(0, magnitude.toString(2).length - 53);
  let rounded = magnitude >> BigInt(shift);
  if (shift > 0) {
    const remainder = magnitude - (rounded << BigInt(shift));
    const halfway = 1n << BigInt(shift - 1);
    if (remainder > halfway || (remainder === halfway && (rounded & 1n) !== 0n)) rounded++;
  }
  return (total < 0n ? -1 : 1) * Number(rounded) * 2 ** (shift - 1074);
}

/** Direct float64 weighted sum on the fixed northward 2×2 grid, using the public status words. */
export function computeHeightReference(
  position: Position,
  terrain: Float32Array,
  coverage: Uint32Array,
  interpolation: GPUPointCloudHeightProps['interpolation']
): {height: number; status: number} {
  const [east, north, elevation] = position;
  if (!position.every(Number.isFinite) || east < 0 || east >= 2 || north < 0 || north >= 2) {
    return {height: 0, status: 1};
  }
  const supported = (cell: number) =>
    (coverage[cell] & HEIGHT_COVERAGE_BIT) !== 0 && Number.isFinite(terrain[cell]);
  const finish = (terrainElevation: number) => {
    const height = Math.fround(elevation - terrainElevation);
    return Number.isFinite(height) ? {height, status: 0} : {height: 0, status: 3};
  };
  const unsupported = {height: 0, status: 2};
  if (!interpolation) {
    const cell = Math.floor(north) * 2 + Math.floor(east);
    return supported(cell) ? finish(terrain[cell]) : unsupported;
  }

  if (
    interpolation.method === 'bilinear' &&
    (east < 0.5 || east > 1.5 || north < 0.5 || north > 1.5)
  ) {
    return unsupported;
  }

  const scaledTerms: number[] = [];
  const weights: number[] = [];
  for (let cell = 0; cell < 4; cell++) {
    const eastDistance = Math.abs(east - (0.5 + (cell % 2)));
    const northDistance = Math.abs(north - (0.5 + Math.floor(cell / 2)));
    let weight: number;
    if (interpolation.method === 'bilinear') {
      weight = (1 - eastDistance) * (1 - northDistance);
      if (weight === 0) continue;
      if (!supported(cell)) return unsupported;
    } else {
      const squaredDistance = eastDistance ** 2 + northDistance ** 2;
      if (!supported(cell) || squaredDistance > interpolation.radius ** 2) continue;
      if (squaredDistance === 0) return finish(terrain[cell]);
      weight = 1 / squaredDistance ** ((interpolation.power ?? 2) / 2);
    }
    scaledTerms.push((terrain[cell] / ELEVATION_SCALE) * weight);
    weights.push(weight);
  }
  if (interpolation.method === 'idw' && weights.length < (interpolation.minimumSupport ?? 1)) {
    return unsupported;
  }
  const scaledSum = sumFiniteTerms(scaledTerms);
  const weightSum = sumFiniteTerms(weights);
  return finish(Math.fround((scaledSum / weightSum) * ELEVATION_SCALE));
}
