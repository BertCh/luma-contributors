// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMosaicRule} from '../../../src/raster-analysis/raster-mosaic/gpu-raster-mosaic';
import {
  GPU_RASTER_MOSAIC_FIT_STATUS,
  GPU_RASTER_MOSAIC_NO_SOURCE,
  type GPURasterMosaicSettings
} from '../../../src/raster-analysis/raster-mosaic/raster-mosaic-parameters';

export type MosaicOracleBand = {
  values: readonly number[];
  format?: 'float32' | 'uint32' | 'sint32';
  texture?: boolean;
  validity?: readonly number[];
  scale?: number;
  offset?: number;
  noDataValue?: number;
};

export type MosaicOracleSource = {
  bands: readonly MosaicOracleBand[];
  mask?: readonly number[];
  quality?: MosaicOracleBand;
  edgeDistance?: MosaicOracleBand;
};

export type MosaicOracleInput = {
  width: number;
  height: number;
  sources: readonly MosaicOracleSource[];
  rule: GPURasterMosaicRule['kind'];
  dates?: readonly number[];
  balance?: boolean;
  settings?: GPURasterMosaicSettings;
};

/** Direct binary64 reference: two-pass least squares over explicit overlap pairs and sort-based median. */
export function computeMosaicOracle(input: MosaicOracleInput) {
  const {width, height, sources, rule, dates} = input;
  const {
    featherWidth = 0,
    targetDate = 0,
    minimumOverlapCount = 2,
    referenceSourceIndex = 0,
    pixelBounds = []
  } = input.settings ?? {};
  const targetTicks = getFloat32DateTicks(targetDate);
  const acquisitionTicks = dates?.map(getFloat32DateTicks);
  const cellCount = width * height;
  const bandCount = sources[0].bands.length;

  const inputRows = sources.map((source, sourceIndex) =>
    Array.from({length: cellCount}, (_, cell) => {
      const column = cell % width;
      const row = Math.floor(cell / width);
      const [left, top, right, bottom] = pixelBounds[sourceIndex] ?? [0, 0, width, height];
      if (
        column < left ||
        column >= right ||
        row < top ||
        row >= bottom ||
        source.mask?.[cell] === 0
      ) {
        return undefined;
      }
      const bands = source.bands.map(band => readBand(band, cell));
      if (!bands.every(Number.isFinite)) return undefined;
      const rectangularDistance = Math.min(
        column + 0.5 - left,
        right - column - 0.5,
        row + 0.5 - top,
        bottom - row - 0.5
      );
      const suppliedDistance = source.edgeDistance
        ? readBand(source.edgeDistance, cell)
        : rectangularDistance;
      return {
        bands,
        score: source.quality ? readBand(source.quality, cell) : NaN,
        distance: Number.isFinite(suppliedDistance) ? Math.max(0, suppliedDistance) : 0
      };
    })
  );

  const fits = !input.balance
    ? undefined
    : inputRows
        .map((rows, sourceIndex) =>
          Array.from({length: bandCount}, (_, band) => {
            const pairs = rows.flatMap((row, cell) => {
              const reference = inputRows[referenceSourceIndex][cell];
              return row && reference ? [[row.bands[band], reference.bands[band]]] : [];
            });
            const count = pairs.length;
            const {success, insufficientOverlap, singular, numericalFailure} =
              GPU_RASTER_MOSAIC_FIT_STATUS;
            const refusedFit = (status: number) => ({
              gain: 1,
              offset: 0,
              count,
              residual: NaN,
              status
            });
            if (sourceIndex === referenceSourceIndex)
              return {gain: 1, offset: 0, count, residual: 0, status: success};
            if (count < minimumOverlapCount) {
              return refusedFit(insufficientOverlap);
            }
            const predictorMean = pairs.reduce((sum, pair) => sum + pair[0], 0) / count;
            const responseMean = pairs.reduce((sum, pair) => sum + pair[1], 0) / count;
            const sumSquares = pairs.reduce(
              (sum, [predictor]) => sum + (predictor - predictorMean) ** 2,
              0
            );
            if (sumSquares === 0) {
              return refusedFit(singular);
            }
            const crossProduct = pairs.reduce(
              (sum, [predictor, response]) =>
                sum + (predictor - predictorMean) * (response - responseMean),
              0
            );
            const gain = Math.fround(crossProduct / sumSquares);
            if (!Number.isFinite(gain) || (gain === 0 && crossProduct !== 0)) {
              return refusedFit(numericalFailure);
            }
            const offset = Math.fround(responseMean - gain * predictorMean);
            if (!Number.isFinite(offset)) return refusedFit(numericalFailure);
            // Evaluate the published transform, rounding its output to the raster representation.
            const residual = Math.fround(
              Math.sqrt(
                pairs.reduce(
                  (sum, [predictor, response]) =>
                    sum + (Math.fround(gain * predictor + offset) - response) ** 2,
                  0
                ) / count
              )
            );
            if (!Number.isFinite(residual)) return refusedFit(numericalFailure);
            return {gain, offset, count, residual, status: success};
          })
        )
        .flat();

  const values = Array.from({length: bandCount}, () => Array<number>(cellCount).fill(NaN));
  const sourceIndex = Array<number>(cellCount).fill(GPU_RASTER_MOSAIC_NO_SOURCE);
  const validity = Array<number>(cellCount).fill(0);
  for (let cell = 0; cell < cellCount; cell++) {
    const candidates = inputRows.flatMap((rows, source) => {
      const row = rows[cell];
      if (!row) return [];
      if (rule === 'highest-quality' && !Number.isFinite(row.score)) return [];
      const acquisition = acquisitionTicks?.[source];
      if (rule === 'closest-date' && (acquisition === undefined || targetTicks === undefined))
        return [];
      const difference = (acquisition ?? 0n) - (targetTicks ?? 0n);
      const distanceToDate = difference < 0n ? -difference : difference;
      const bands = row.bands.map((value, band) => {
        const fit = fits?.[source * bandCount + band];
        return fit ? Math.fround(fit.gain * value + fit.offset) : value;
      });
      return bands.every(Number.isFinite) ? [{...row, bands, source, distanceToDate}] : [];
    });
    if (candidates.length === 0) continue;

    let winner = candidates[0];
    if (rule === 'highest-quality') {
      winner = candidates.slice().sort((first, second) => second.score - first.score)[0];
    } else if (rule === 'closest-date') {
      winner = candidates
        .slice()
        .sort((first, second) =>
          first.distanceToDate < second.distanceToDate
            ? -1
            : first.distanceToDate > second.distanceToDate
              ? 1
              : 0
        )[0];
    }

    const crispValues = winner.bands.slice();
    if (rule === 'median') {
      for (let band = 0; band < bandCount; band++) {
        const ordered = candidates
          .map(candidate => candidate.bands[band])
          .sort((first, second) => first - second);
        const lower = ordered[Math.floor((ordered.length - 1) / 2)];
        const upper = ordered[Math.floor(ordered.length / 2)];
        crispValues[band] = Math.fround((lower + upper) / 2);
        if (band === 0) {
          winner = candidates.find(
            candidate => candidate.bands[band] === lower || candidate.bands[band] === upper
          )!;
        }
      }
    }

    sourceIndex[cell] = winner.source;
    validity[cell] = 1;
    const weights = candidates.map(row =>
      featherWidth > 0 ? Math.min(1, row.distance / featherWidth) : 1
    );
    const weightSum = weights.reduce((sum, weight) => sum + weight, 0);
    const feather = weights.some(weight => weight < 1) && weightSum > 0;
    for (let band = 0; band < bandCount; band++) {
      values[band][cell] = feather
        ? Math.fround(
            candidates.reduce((sum, row, index) => sum + weights[index] * row.bands[band], 0) /
              weightSum
          )
        : crispValues[band];
    }
  }
  return {values, validity, sourceIndex, fits};
}

function readBand(band: MosaicOracleBand, cell: number): number {
  function encode(value: number): number {
    if (band.format === 'uint32') return value >>> 0;
    if (band.format === 'sint32') return value | 0;
    return Math.fround(value);
  }
  const raw = encode(band.values[cell]);
  const noData = band.noDataValue === undefined ? undefined : encode(band.noDataValue);
  if (band.validity?.[cell] === 0 || !Number.isFinite(raw) || raw === noData) return NaN;
  const calibrated =
    Math.fround(raw) * Math.fround(band.scale ?? 1) + Math.fround(band.offset ?? 0);
  return Math.fround(calibrated);
}

function getFloat32DateTicks(date: number): bigint | undefined {
  const storage = new Float32Array([date]);
  if (!Number.isFinite(storage[0])) return undefined;
  const [bits] = new Uint32Array(storage.buffer);
  const exponent = (bits >>> 23) & 0xff;
  const significand = (bits & 0x7fffff) + (exponent === 0 ? 0 : 0x800000);
  return (bits >>> 31 ? -1n : 1n) * (BigInt(significand) << BigInt(Math.max(0, exponent - 1)));
}

export const selectionFixture: MosaicOracleInput = {
  width: 5,
  height: 1,
  rule: 'highest-quality',
  dates: [12, 8, 20],
  settings: {targetDate: 10},
  sources: [
    {
      bands: [{values: [10, 20, 30, 40, 50]}, {values: [90, 80, 70, 60, 50]}],
      mask: [1, 0, 1, 0, 0],
      quality: {values: [3, 9, NaN, 5, 8]}
    },
    {
      bands: [{values: [14, 24, 34, 44, 54]}, {values: [1, 2, 3, 4, 5], validity: [1, 1, 0, 1, 0]}],
      quality: {values: [3, 3, 5, 4, 8]}
    },
    {
      bands: [{values: [12, 26, 32, 46, 52]}, {values: [9, 8, 7, 6, 5]}],
      mask: [1, 1, 1, 1, 0],
      quality: {values: [1, 4, 1, 4, 8]}
    }
  ]
};

export const featherFixture: MosaicOracleInput = {
  width: 7,
  height: 5,
  rule: 'first-valid',
  settings: {
    featherWidth: 2,
    pixelBounds: [
      [0, 0, 4, 5],
      [2, 0, 7, 5],
      [2, 0, 7, 5]
    ]
  },
  sources: [
    {bands: [{values: Array<number>(35).fill(10)}]},
    {bands: [{values: Array<number>(35).fill(30)}]},
    {
      bands: [{values: Array<number>(35).fill(50)}],
      mask: Array.from({length: 35}, (_, cell) => (cell === 17 ? 0 : 1)),
      edgeDistance: {values: Array<number>(35).fill(1.5)}
    }
  ]
};

export function createBalanceFixture(): MosaicOracleInput {
  const width = 13;
  const height = 11;
  const cells = Array.from({length: width * height}, (_, cell) => cell);
  const first = cells.map(cell => 2 * (cell % 17) - 10);
  const second = cells.map(cell => 4 * (Math.floor(cell / 3) % 11) + 20);
  return {
    width,
    height,
    rule: 'first-valid',
    balance: true,
    settings: {referenceSourceIndex: 1},
    sources: [
      {
        bands: [
          {values: first.map(value => (value - 6) / 2)},
          {values: second.map(value => (value + 8) / 4)}
        ],
        mask: cells.map(cell => Number(cell % 7 !== 0))
      },
      {
        bands: [{values: first}, {values: second}],
        mask: cells.map(cell => Number(cell % 5 !== 0))
      },
      {
        bands: [
          {values: first.map(value => (value + 5) * 2)},
          {
            values: second.map(value => (value - 3) / -2),
            validity: cells.map(cell => Number(cell % 3 !== 0))
          }
        ]
      }
    ]
  };
}

export const noisyFitFixture: MosaicOracleInput = {
  width: 4,
  height: 1,
  rule: 'first-valid',
  balance: true,
  settings: {referenceSourceIndex: 1},
  sources: [
    {bands: [{values: [-1, 0, 1, 2]}]},
    {bands: [{values: [-1, 2, 3, 8]}]},
    {bands: [{values: [7, 7, 7, 7]}]}
  ]
};

export const equalFeatherFixture: MosaicOracleInput = {
  width: 2,
  height: 1,
  rule: 'highest-quality',
  settings: {featherWidth: 2},
  sources: [
    {bands: [{values: [10, 10]}], quality: {values: [1, 0]}},
    {bands: [{values: [30, 30]}], quality: {values: [0, 1]}}
  ]
};

export const cancellingFeatherFixture: MosaicOracleInput = {
  width: 1,
  height: 1,
  rule: 'first-valid',
  settings: {featherWidth: 1},
  sources: [2 ** 36, 1, -(2 ** 36)].map(value => ({bands: [{values: [value]}]}))
};

export const adjacentMedianFixture: MosaicOracleInput = {
  width: 1,
  height: 1,
  rule: 'median',
  sources: [{bands: [{values: [16777216]}]}, {bands: [{values: [16777218]}]}]
};

export const exactDateFixture: MosaicOracleInput = {
  width: 1,
  height: 1,
  rule: 'closest-date',
  dates: [0, 1],
  settings: {targetDate: 0.5},
  sources: [{bands: [{values: [10]}]}, {bands: [{values: [30]}]}]
};

export const anchoredFitFixture: MosaicOracleInput = {
  width: 2,
  height: 1,
  rule: 'first-valid',
  balance: true,
  settings: {referenceSourceIndex: 1},
  sources: [{bands: [{values: [16777216, 16777218]}]}, {bands: [{values: [0, 2]}]}]
};

export const largeFitFixture: MosaicOracleInput = {
  ...anchoredFitFixture,
  sources: [{bands: [{values: [-(2 ** 70), 2 ** 70]}]}, {bands: [{values: [-(2 ** 70), 2 ** 70]}]}]
};

export const overflowReplayFixture: MosaicOracleInput = {
  width: 3,
  height: 1,
  rule: 'first-valid',
  balance: true,
  settings: {referenceSourceIndex: 1, minimumOverlapCount: 3},
  sources: [{bands: [{values: [1, 2, 2 ** 127]}]}, {bands: [{values: [2, 4, 0]}], mask: [1, 1, 0]}]
};

export const overflowFitFixture: MosaicOracleInput = {
  ...anchoredFitFixture,
  sources: [{bands: [{values: [0, 1]}]}, {bands: [{values: [-(2 ** 127), 2 ** 127]}]}]
};

export const underflowFitFixture: MosaicOracleInput = {
  ...anchoredFitFixture,
  sources: [{bands: [{values: [0, 2 ** 120]}]}, {bands: [{values: [0, 2 ** -40]}]}]
};

export const encodedNoDataFixture: MosaicOracleInput = {
  width: 3,
  height: 1,
  rule: 'first-valid',
  sources: [
    {bands: [{values: [Math.fround(0.1), 1, Math.fround(0.1)], noDataValue: 0.1}]},
    {bands: [{values: [6, 7, 99], format: 'uint32', scale: 2, offset: 1, noDataValue: 99}]},
    {bands: [{values: [7, 8, 9], texture: true, scale: 2}]}
  ]
};
