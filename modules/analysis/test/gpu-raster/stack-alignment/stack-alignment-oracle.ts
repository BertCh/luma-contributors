// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

export type OracleBand = {
  grid: GPURasterMetadata;
  method: 'bilinear' | 'average' | 'mode' | 'total';
  values: readonly number[];
  validity?: readonly number[];
  scale?: number;
  offset?: number;
  noDataValue?: number;
};

export const MISSING_ZONE = 0xffffffff;

export function makeAreaGrid(
  width: number,
  height: number,
  left: number,
  top: number,
  columnSize: number,
  rowSize: number
): GPURasterMetadata {
  return {
    width,
    height,
    affine: [columnSize, 0, left, 0, -rowSize, top],
    pixelInterpretation: 'area'
  };
}

export const overviewDestination = makeAreaGrid(5, 4, -2, 6, 2, 2);
const overviewSource = makeAreaGrid(5, 3, 0, 4, 1, 1);
const bilinearSource = makeAreaGrid(4, 3, -1, 7, 2, 2);
const largeLabel = 33554435;
export const overviewBands: readonly OracleBand[] = [
  {
    method: 'bilinear',
    grid: bilinearSource,
    values: [0, 1, 2, 3, 10, 12, 14, 16, 20, 23, 26, 29]
  },
  {
    method: 'average',
    grid: overviewSource,
    values: [2, 4, 8, 16, 32, 3, 6, 9, 12, 15, 5, 10, 15, 20, 25],
    validity: [1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  },
  {
    method: 'mode',
    grid: overviewSource,
    values: [largeLabel, 7, 1, 2, 4, largeLabel, largeLabel, 2, 2, 4, 9, 9, 8, 8, 6]
  },
  {
    method: 'total',
    grid: overviewSource,
    values: [2, 4, 8, 16, 32, 3, 6, 9, 12, 15, 5, 10, 15, 20, 25],
    noDataValue: 16,
    scale: 2,
    offset: 1
  }
];

export const shiftedDestination = makeAreaGrid(4, 2, -0.5, 4, 1.5, 2);
const shiftedSource = makeAreaGrid(2, 2, 0, 4, 2, 2);
export const shiftedBands: readonly OracleBand[] = [
  {grid: shiftedSource, values: [8, 12, 20, 24], method: 'average'},
  {grid: shiftedSource, values: [8, 12, 20, 24], method: 'total'}
];

export const sliverDestination = makeAreaGrid(1, 1, 1 - 2 ** -23, 1, 1, 1);
const unitSource = makeAreaGrid(1, 1, 0, 1, 1, 1);
export const sliverBands: readonly OracleBand[] = [
  {grid: unitSource, values: [8], method: 'average'},
  {grid: unitSource, values: [8], method: 'total'}
];

export const tinyTapDestination = makeAreaGrid(1, 1, 2 ** -21, 2 - 2 ** -21, 1, 1);
const tinyTapBand: OracleBand = {
  grid: makeAreaGrid(2, 2, 0, 2, 1, 1),
  method: 'bilinear',
  values: [8, 8, 8, 8]
};
export const tinyTapBands: readonly OracleBand[] = [
  tinyTapBand,
  {...tinyTapBand, validity: [1, 1, 1, 0]}
];

type OracleClip = {
  window?: readonly [number, number, number, number];
  zones?: readonly number[];
  overflow?: boolean;
};

/**
 * Binary64 oracle for tiny north-up area grids. Bilinear selects its four neighboring centers
 * in pixel space. Average, total and mode evaluate all source footprints in world coordinates.
 */
export function computeStackOracle(
  source: OracleBand,
  destination: GPURasterMetadata,
  clip: OracleClip = {}
) {
  const [sourceColumnSize, , sourceLeft, , sourceRowStep, sourceTop] = source.grid.affine;
  const [destinationColumnSize, , destinationLeft, , destinationRowStep, destinationTop] =
    destination.affine;
  const categorical = source.method === 'mode';
  const [left, top, right, bottom] = clip.window ?? [0, 0, destination.width, destination.height];
  const output = Array.from(
    {length: destination.width * destination.height},
    (_, destinationIndex) => {
      const column = destinationIndex % destination.width;
      const row = Math.floor(destinationIndex / destination.width);
      if (
        clip.overflow ||
        column < left ||
        column >= right ||
        row < top ||
        row >= bottom ||
        clip.zones?.[destinationIndex] === MISSING_ZONE
      )
        return undefined;
      const destinationWest = destinationLeft + column * destinationColumnSize;
      const destinationNorth = destinationTop + row * destinationRowStep;
      if (source.method === 'bilinear') {
        return computeStrictBilinear(
          source,
          (destinationWest + destinationColumnSize / 2 - sourceLeft) / sourceColumnSize - 0.5,
          (destinationNorth + destinationRowStep / 2 - sourceTop) / sourceRowStep - 0.5
        );
      }
      let numerator = 0;
      let weightSum = 0;
      const populations = new Map<number, number>();
      for (const [sourceIndex, raw] of source.values.entries()) {
        const calibrated = getValidSample(source, sourceIndex);
        if (calibrated === undefined) continue;
        const sourceColumn = sourceIndex % source.grid.width;
        const sourceRow = Math.floor(sourceIndex / source.grid.width);
        const west = sourceLeft + sourceColumn * sourceColumnSize;
        const north = sourceTop + sourceRow * sourceRowStep;
        const overlapX =
          Math.min(west + sourceColumnSize, destinationWest + destinationColumnSize) -
          Math.max(west, destinationWest);
        const overlapY =
          Math.min(north, destinationNorth) -
          Math.max(north + sourceRowStep, destinationNorth + destinationRowStep);
        const weight = Math.max(0, overlapX) * Math.max(0, overlapY);
        if (weight <= 0) continue;
        weightSum += weight;
        numerator += calibrated * weight;
        if (categorical) populations.set(raw, (populations.get(raw) ?? 0) + 1);
      }
      if (weightSum === 0) return undefined;
      if (categorical) {
        return [...populations.entries()].sort(
          ([label, population], [otherLabel, otherPopulation]) =>
            otherPopulation - population || label - otherLabel
        )[0][0];
      }
      return (
        numerator / (source.method === 'total' ? sourceColumnSize * -sourceRowStep : weightSum)
      );
    }
  );
  return {
    validity: output.map(value => Number(value !== undefined)),
    values: output.map(value => value ?? (categorical ? MISSING_ZONE : NaN)),
    invalidCount: output.filter(value => value === undefined).length
  };
}

function getValidSample(source: OracleBand, index: number): number | undefined {
  const raw = source.values[index];
  const value = (source.scale ?? 1) * raw + (source.offset ?? 0);
  return Number.isFinite(raw) &&
    raw !== source.noDataValue &&
    source.validity?.[index] !== 0 &&
    Number.isFinite(value)
    ? value
    : undefined;
}

function computeStrictBilinear(
  source: OracleBand,
  centerColumn: number,
  centerRow: number
): number | undefined {
  const left = Math.floor(centerColumn);
  const top = Math.floor(centerRow);
  let value = 0;
  for (const row of [top, top + 1]) {
    for (const column of [left, left + 1]) {
      const weight = (1 - Math.abs(centerColumn - column)) * (1 - Math.abs(centerRow - row));
      if (weight <= 0) continue;
      if (row < 0 || row >= source.grid.height || column < 0 || column >= source.grid.width)
        return undefined;
      const sample = getValidSample(source, row * source.grid.width + column);
      if (sample === undefined) return undefined;
      value += sample * weight;
    }
  }
  return value;
}
