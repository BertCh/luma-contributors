// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterScalarFormat} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const RASTER_WINDOW_FORMATS = ['float32', 'sint32', 'uint32'] as const;
// One edge pair per lane in a single 256-lane workgroup.
export const MAXIMUM_WINDOW_HISTOGRAM_EDGE_COUNT = 257;
// Matches GPURasterWindow's source cap. At most 16,000,000 × 255 fits uint32, and
// at most 16,000,000 × 127 fits sint32, even before cancellation between signs.
export const MAXIMUM_WINDOW_REDUCTION_CELL_COUNT = 16_000_000;
export const WINDOW_INTEGER_SUM_WORD_COUNT = 4;
// Every finite float32 is an integer multiple of 2^-149. Its highest magnitude bit is 276.
export const RASTER_WINDOW_FLOAT_SUM_UNIT = 2 ** -149;
export const WINDOW_FLOAT_DIGIT_BITS = 7;
export const RASTER_WINDOW_FLOAT_SUM_WORD_COUNT = Math.ceil(277 / WINDOW_FLOAT_DIGIT_BITS);
export const RASTER_WINDOW_WORKGROUP_SIZE = 256;

export function captureHistogramEdges(
  id: string,
  format: GPURasterScalarFormat,
  edges: readonly number[]
): readonly number[] {
  validateRequirement(
    id,
    Array.isArray(edges) &&
      edges.length >= 2 &&
      edges.length <= MAXIMUM_WINDOW_HISTOGRAM_EDGE_COUNT,
    `histogramEdges must contain 2 to ${MAXIMUM_WINDOW_HISTOGRAM_EDGE_COUNT} values`
  );
  const limits = format === 'uint32' ? [0, 0xffffffff] : [-0x80000000, 0x7fffffff];
  const captured = Array.from(edges, (value, index) => {
    const name = `histogramEdges[${index}]`;
    if (format !== 'float32') {
      validateCapacity(id, name, value, limits[0], limits[1]);
      return value;
    }
    const rounded = typeof value === 'number' ? Math.fround(value) : NaN;
    validateRequirement(
      id,
      Number.isFinite(rounded),
      `${name} must be finite after float32 rounding`
    );
    return rounded;
  });
  validateRequirement(
    id,
    captured.every((value, index) => index === 0 || value > captured[index - 1]),
    `histogramEdges must be strictly increasing in ${format} representation`
  );
  return Object.freeze(captured);
}

/** Decode signed base-128 digit totals into an exact coefficient in units of 2^-149. */
export function decodeRasterWindowFloatSum(words: Int32Array): bigint {
  validateRequirement(
    'raster-window-reduction',
    words instanceof Int32Array && words.length === RASTER_WINDOW_FLOAT_SUM_WORD_COUNT,
    `sum words must be an Int32Array of length ${RASTER_WINDOW_FLOAT_SUM_WORD_COUNT}`
  );
  let coefficient = 0n;
  for (let word = words.length - 1; word >= 0; word--) {
    coefficient = (coefficient << BigInt(WINDOW_FLOAT_DIGIT_BITS)) + BigInt(words[word]);
  }
  return coefficient;
}

/** Safe to round once: 2^-149 is exact in binary64 and all supported sums stay in range. */
export function roundRasterWindowSum(sum: bigint, format: GPURasterScalarFormat): number {
  return Number(sum) * (format === 'float32' ? RASTER_WINDOW_FLOAT_SUM_UNIT : 1);
}

export function getRasterWindowNoDataBits(
  id: string,
  format: GPURasterScalarFormat,
  noDataValue: number | undefined
): number | undefined {
  if (noDataValue === undefined) return undefined;
  if (format === 'float32') {
    if (Number.isNaN(noDataValue)) return undefined; // All nonfinite samples are excluded.
    const rounded = typeof noDataValue === 'number' ? Math.fround(noDataValue) : NaN;
    validateRequirement(
      id,
      Number.isFinite(rounded),
      'band.noDataValue must be finite in float32 or NaN'
    );
    return new Uint32Array(Float32Array.of(rounded).buffer)[0];
  }
  const [minimum, maximum] = format === 'uint32' ? [0, 0xffffffff] : [-0x80000000, 0x7fffffff];
  validateCapacity(id, 'band.noDataValue', noDataValue, minimum, maximum);
  return noDataValue >>> 0;
}

/** Decode the four little-endian byte totals emitted by GPURasterWindowReduction. */
export function decodeRasterWindowIntegerSum(
  words: Uint32Array,
  validCount: number,
  format: 'sint32' | 'uint32'
): bigint {
  const total =
    BigInt(words[0]) +
    (BigInt(words[1]) << 8n) +
    (BigInt(words[2]) << 16n) +
    (BigInt(words[3]) << 24n);
  return format === 'sint32' ? total - (BigInt(validCount) << 31n) : total;
}
