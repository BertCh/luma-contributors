// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {evaluateVariogramModel} from '../../../src/dataframe-analysis/pair-statistics/variogram-model';
import type {
  GPURasterFillProvenanceProps,
  GPURasterFillProvenanceVariogram
} from '../../../src/raster-analysis/fill-provenance/index';

export type FillFixture = {
  grid: GPURasterMetadata;
  values: Float32Array;
  validity?: Uint32Array;
  noDataValue?: number;
  scale?: number;
  offset?: number;
  maximumDistance: number;
  method?: GPURasterFillProvenanceProps['method'];
  variogram?: GPURasterFillProvenanceVariogram;
};

export function makeGrid(
  width: number,
  height: number,
  affine: GPURasterMetadata['affine'] = [1, 0, 0, 0, -1, 0]
): GPURasterMetadata {
  return {width, height, affine, pixelInterpretation: 'area'};
}

function getAxisDisplacement(horizontal: number, vertical: number, column: number, row: number) {
  const columnProduct = horizontal * column;
  const rowProduct = vertical * row;
  if (
    (!Number.isSafeInteger(columnProduct) || !Number.isSafeInteger(rowProduct)) &&
    Number.isInteger(column) &&
    Number.isInteger(row)
  ) {
    // Preserve exact integer products even when binary64 rounds them before cancellation.
    return Number(BigInt(horizontal) * BigInt(column) + BigInt(vertical) * BigInt(row));
  }
  return columnProduct + rowProduct;
}

const UNFILLED_CELL = {
  value: NaN,
  validity: 0,
  filled: 0,
  provenance: 0,
  distance: NaN,
  sampleCount: 0,
  standardDeviation: NaN,
  semivariance: NaN
};

/** Explicit donor selection and float64 moments, with float32 checks for fill failure. */
export function computeFillProvenanceReference(fixture: FillFixture) {
  const {width, affine} = fixture.grid;
  const [columnWorldX, rowWorldX, , columnWorldY, rowWorldY] = affine;
  // These fixtures use native float32 storage. The shader rounds the nodata and calibration
  // literals to that format before comparing the raw sample or computing its calibrated value.
  const noData = fixture.noDataValue === undefined ? undefined : Math.fround(fixture.noDataValue);
  const scale = Math.fround(fixture.scale ?? 1);
  const offset = Math.fround(fixture.offset ?? 0);
  const observations = Array.from(fixture.values, (raw, index) => {
    const value = Math.fround(raw * scale + offset);
    return fixture.validity?.[index] === 0 ||
      raw === noData ||
      !Number.isFinite(raw) ||
      !Number.isFinite(value)
      ? NaN
      : value;
  });
  return observations.map((observation, index) => {
    if (Number.isFinite(observation)) {
      return {
        value: observation,
        validity: 1,
        filled: 0,
        provenance: 1,
        distance: 0,
        sampleCount: 0,
        standardDeviation: 0,
        semivariance: 0
      };
    }

    const column = index % width;
    const row = Math.floor(index / width);
    const candidates = [];
    const squaredRadius = fixture.maximumDistance ** 2;
    let distance = Infinity;
    for (const [donorIndex, value] of observations.entries()) {
      if (!Number.isFinite(value)) continue;
      const horizontal = (donorIndex % width) - column;
      const vertical = Math.floor(donorIndex / width) - row;
      const squaredDistance = horizontal ** 2 + vertical ** 2;
      distance = Math.min(
        distance,
        Math.hypot(
          getAxisDisplacement(horizontal, vertical, columnWorldX, rowWorldX),
          getAxisDisplacement(horizontal, vertical, columnWorldY, rowWorldY)
        )
      );
      if (squaredDistance <= squaredRadius) {
        candidates.push({value, donorIndex, horizontal, vertical, squaredDistance});
      }
    }
    if (candidates.length === 0) return UNFILLED_CELL;

    let provenance = 3;
    let selected = candidates;
    if (fixture.method === 'nearest') {
      provenance = 2;
      selected = candidates
        .sort(
          (first, second) =>
            first.squaredDistance - second.squaredDistance || first.donorIndex - second.donorIndex
        )
        .slice(0, 1);
    } else if (fixture.method === 'gdal-four-quadrant') {
      provenance = 4;
      const ranked = candidates.sort(
        (first, second) =>
          first.squaredDistance - second.squaredDistance ||
          Math.abs(first.horizontal) - Math.abs(second.horizontal)
      );
      const left = ranked.filter(({horizontal}) => horizontal <= 0);
      const right = ranked.filter(({horizontal}) =>
        column === width - 1 ? horizontal === 0 : horizontal > 0
      );
      selected = [left, right].flatMap(side => {
        const upper = side.find(({vertical}) => vertical <= 0);
        const lower = side.find(({vertical}) => vertical > 0);
        return [upper, lower].filter(donor => donor !== undefined);
      });
    }
    if (fixture.method !== 'nearest') {
      let fillTotal = 0;
      let fillWeight = 0;
      for (const {value, squaredDistance} of selected) {
        const pixelDistance = Math.sqrt(squaredDistance);
        const weight = Math.fround(
          1 / (fixture.method === 'gdal-four-quadrant' ? pixelDistance : Math.fround(pixelDistance))
        );
        fillTotal = Math.fround(fillTotal + Math.fround(value * weight));
        fillWeight = Math.fround(fillWeight + weight);
      }
      if (!Number.isFinite(Math.fround(fillTotal / fillWeight))) return UNFILLED_CELL;
    }
    const weighted = selected.map(({value, squaredDistance}) => ({
      value,
      weight: 1 / Math.sqrt(squaredDistance)
    }));
    const totalWeight = weighted.reduce((sum, {weight}) => sum + weight, 0);
    const mean = weighted.reduce((sum, {value, weight}) => sum + value * weight, 0) / totalWeight;
    const variance =
      weighted.reduce((sum, {value, weight}) => sum + weight * (value - mean) ** 2, 0) /
      totalWeight;
    return {
      value: mean,
      validity: 1,
      filled: 1,
      provenance,
      distance,
      sampleCount: new Set(selected.map(({donorIndex}) => donorIndex)).size,
      standardDeviation: Math.sqrt(variance),
      semivariance: fixture.variogram ? evaluateVariogramModel(fixture.variogram, distance) : NaN
    };
  });
}

export const GRADIENT: FillFixture = {
  grid: makeGrid(3, 3, [5, 2, 1e12, 3, -1, -1e12]),
  values: Float32Array.of(9, 4, 9, 0, NaN, 8, 9, 4, 9),
  maximumDistance: 1
};

export const NEAREST_TIE: FillFixture = {
  ...GRADIENT,
  values: Float32Array.of(9, 3, 9, 0, NaN, 8, 9, 4, 9),
  method: 'nearest'
};

export const DIAGONAL_HOLE: FillFixture = {
  grid: makeGrid(2, 2, [2, 1, 100, 3, -4, 500]),
  values: Float32Array.of(NaN, NaN, NaN, 7),
  maximumDistance: 2
};

export const QUADRANT_TIE: FillFixture = {
  grid: makeGrid(3, 3, [1, 3, 0, 0, -4, 0]),
  values: Float32Array.of(NaN, 10, NaN, 30, NaN, 50, NaN, NaN, NaN),
  maximumDistance: 1,
  method: 'gdal-four-quadrant'
};

export const RIGHT_EDGE: FillFixture = {
  grid: makeGrid(3, 2),
  values: Float32Array.of(NaN, 30, NaN, NaN, NaN, 10),
  maximumDistance: 1,
  method: 'gdal-four-quadrant'
};

export const MASKED_STRIP: FillFixture = {
  grid: makeGrid(7, 1),
  values: Float32Array.of(2, 500, -9999, Infinity, 4, NaN, -9999),
  validity: Uint32Array.of(1, 0, 1, 1, 1, 1, 1),
  noDataValue: -9999,
  scale: 2,
  offset: 1,
  maximumDistance: 1,
  method: 'inverse-distance'
};

export const DECIMAL_NODATA: FillFixture = {
  grid: makeGrid(2, 1),
  values: Float32Array.of(0.1, 7),
  noDataValue: 0.1,
  maximumDistance: 1
};

export const ANISOTROPIC_NEAREST: FillFixture = {
  grid: makeGrid(2, 3, [100, 0, 0, 0, -1, 0]),
  values: Float32Array.of(NaN, 7, NaN, NaN, 99, NaN),
  maximumDistance: 1,
  variogram: {model: 'spherical', nugget: 0, sill: 5, range: 10}
};

export const AFFINE_CANCELLATION: FillFixture = {
  grid: makeGrid(2, 2, [100000000, 100000001, 0, 0, 1, 0]),
  values: Float32Array.of(NaN, 7, NaN, NaN),
  maximumDistance: 2
};

const SHEAR_BASE = 2 ** 52 + 2 ** 29;
export const SHEARED_GRID: FillFixture = {
  grid: makeGrid(4, 4, [SHEAR_BASE + 1, SHEAR_BASE, 0, 1, 1, 0]),
  values: new Float32Array(16).fill(NaN).fill(7, 3, 4),
  maximumDistance: 5
};

export const OVERFLOWING_FILL: FillFixture = {
  grid: makeGrid(3, 1),
  values: Float32Array.of(2e38, NaN, 2e38),
  maximumDistance: 1,
  method: 'inverse-distance',
  variogram: {model: 'spherical', nugget: 1, sill: 0, range: 1}
};

export function makeMaximumRadiusFixture() {
  const maximumDistance = 256;
  const width = 2 * maximumDistance + 1;
  const hole = maximumDistance * (width + 1);
  const values = new Float32Array(width * width).fill(1024);
  values[maximumDistance] = 0;
  values[hole] = NaN;
  const fixture: FillFixture = {grid: makeGrid(width, width), values, maximumDistance};

  // The four axes and four identical open quadrants give the full disk weight.
  let quadrantWeight = 0;
  for (let row = 1; row <= maximumDistance; row++) {
    quadrantWeight += 1 / row;
    const lastColumn = Math.floor(Math.sqrt(maximumDistance ** 2 - row ** 2));
    for (let column = 1; column <= lastColumn; column++) {
      quadrantWeight += 1 / Math.hypot(row, column);
    }
  }
  const zeroFraction = 1 / (maximumDistance * 4 * quadrantWeight);
  const standardDeviation = 1024 * Math.sqrt(zeroFraction * (1 - zeroFraction));
  return {fixture, hole, standardDeviation};
}

export const LARGE_ORTHOGONAL_AXES: FillFixture = {
  grid: makeGrid(3, 3, [1e38, 0, 0, 0, 1e38, 0]),
  values: Float32Array.of(NaN, NaN, 7, NaN, NaN, NaN, NaN, NaN, NaN),
  maximumDistance: 2
};

export const SMALL_GAUSSIAN_SEMIVARIANCE: FillFixture = {
  ...DECIMAL_NODATA,
  variogram: {model: 'gaussian', nugget: 0, sill: 2 ** 126, range: 2 ** 80}
};

export function adjacentDonors(reverse: boolean): FillFixture {
  const lower = 16777215;
  const upper = 16777216;
  return {
    grid: makeGrid(3, 1),
    values: Float32Array.of(reverse ? upper : lower, NaN, reverse ? lower : upper),
    maximumDistance: 1
  };
}
