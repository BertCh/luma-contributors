// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import fixture from './similarity-oracle.json';

export const {size, features, patch, tiles, scenarios, landmarks, regressions} = fixture;
export type SimilarityScenario = (typeof scenarios)[number];
export type SimilarityRegression = (typeof regressions)[number];
export type SimilarityImages = {
  reference: Float32Array;
  moving: Float32Array;
  movingValidity: Uint32Array;
  referenceValidity?: Uint32Array;
  movingCalibration?: {scale: number; offset: number; noDataValue: number};
};

export const grid: GPURasterMetadata = {
  width: size,
  height: size,
  affine: [
    fixture.affine[0],
    fixture.affine[1],
    fixture.affine[2],
    fixture.affine[3],
    fixture.affine[4],
    fixture.affine[5]
  ],
  pixelInterpretation: 'area'
};

function makeSignal(
  width: number,
  height: number,
  landmarks: readonly (readonly number[])[],
  scale = 1
): Float32Array {
  return Float32Array.from({length: width * height}, (_, index) => {
    const column = ((index % width) - (width - 1) / 2) / scale;
    const row = (Math.floor(index / width) - (height - 1) / 2) / scale;
    let value = 0;
    for (const [sourceColumn, sourceRow, spreadColumn, spreadRow, amplitude] of landmarks) {
      const deltaRow = row - sourceRow;
      const deltaColumn = column - sourceColumn + 0.25 * deltaRow;
      value +=
        amplitude * Math.exp(-((deltaColumn / spreadColumn) ** 2) - (deltaRow / spreadRow) ** 2);
    }
    return value;
  });
}

function makeWarped(
  source: Float32Array,
  width: number,
  height: number,
  degrees: number,
  scale: number,
  [translationColumn, translationRow]: readonly number[]
): Float32Array {
  const columnCenter = (width - 1) / 2;
  const rowCenter = (height - 1) / 2;
  const radians = (degrees * Math.PI) / 180;
  const cosine = Math.abs(Math.cos(radians)) < 1e-14 ? 0 : Math.cos(radians);
  const sine = Math.abs(Math.sin(radians)) < 1e-14 ? 0 : Math.sin(radians);
  return Float32Array.from(source, (_, index) => {
    const column = (index % width) - columnCenter - translationColumn;
    const row = Math.floor(index / width) - rowCenter - translationRow;
    return readBilinear(
      source,
      width,
      height,
      columnCenter + (column * cosine + row * sine) / scale,
      rowCenter + (-column * sine + row * cosine) / scale
    );
  });
}

export function makePair(scenario: SimilarityScenario): SimilarityImages {
  const reference = makeSignal(size, size, features);
  const moving = makeWarped(
    reference,
    size,
    size,
    scenario.rotationDegrees,
    scenario.scale,
    scenario.translation
  );
  const movingValidity = new Uint32Array(size * size).fill(1);
  if (scenario.local) {
    for (const tile of tiles) {
      const changed = tile.id === 'changed';
      const shifted = tile.id === 'shifted';
      const masked = tile.id === 'no-support';
      for (let row = tile.row; row < tile.row + tile.height; row++) {
        const start = row * size + tile.column;
        reference.fill(0, start, start + tile.width);
        moving.fill(changed ? 0.75 : masked ? 99 : 0, start, start + tile.width);
        if (masked) movingValidity.fill(0, start, start + tile.width);
      }
      for (const [column, row, value] of patch) {
        reference[(tile.row + row) * size + tile.column + column] = value;
        const movedIndex =
          (tile.row + row - Number(shifted)) * size + tile.column + column + 2 * Number(shifted);
        moving[movedIndex] = value + (changed ? 0.75 : 0);
      }
    }
  }
  return {reference, moving, movingValidity};
}

export function makeRegressionPair(regression: SimilarityRegression): SimilarityImages {
  const {kind, width, height} = regression;
  const tile = regression.tiles[0];
  const count = width * height;
  const movingValidity = new Uint32Array(count).fill(1);
  if (kind === 'flat') {
    return {reference: new Float32Array(count), moving: new Float32Array(count), movingValidity};
  }
  if (kind === 'rectangle') {
    const reference = new Float32Array(count);
    for (const [column, row, value] of fixture.reviewPatch) {
      reference[(tile.row + row) * width + tile.column + column] = value === 2 ? -4 : value;
    }
    return {reference, moving: reference.slice(), movingValidity};
  }
  if (kind === 'wrap-global') {
    const reference = makeSignal(width, height, fixture.wrapFeatures);
    return {reference, moving: makeWarped(reference, width, height, 0, 1, [64, 0]), movingValidity};
  }
  if (kind === 'scale-minimum' || kind === 'scale-maximum' || kind === 'scale-translation') {
    const narrow = makeSignal(width, height, fixture.endpointFeatures);
    const wide = makeSignal(width, height, fixture.endpointFeatures, 2);
    if (kind === 'scale-translation') {
      return {
        reference: wide,
        moving: makeWarped(narrow, width, height, 0, 1, [-2, 0]),
        movingValidity
      };
    }
    return {
      reference: kind === 'scale-minimum' ? narrow : wide,
      moving: kind === 'scale-minimum' ? wide : narrow,
      movingValidity
    };
  }

  const reference = makeSignal(width, height, features);
  if (kind === 'checkerboard-mask') {
    const validity = movingValidity.map(
      (_, index) => 1 - (((index % width) + Math.floor(index / width)) % 2)
    );
    return {
      reference,
      moving: reference.slice(),
      referenceValidity: validity,
      movingValidity: validity
    };
  }
  if (kind === 'tied') {
    const symmetric = reference.map((value, index) => value + reference[count - 1 - index]);
    return {reference: symmetric, moving: symmetric.slice(), movingValidity};
  }
  if (
    kind === 'wrap-tile' ||
    kind === 'dynamic-range' ||
    kind === 'residual-range' ||
    kind === 'calibration'
  ) {
    if (kind === 'wrap-tile') {
      for (const [column, row, , , amplitude] of features) {
        const index = (height / 2 + Math.floor(row)) * width + width / 2 + Math.floor(column);
        reference[index] += amplitude * 4;
      }
    }
    if (kind === 'dynamic-range' || kind === 'residual-range') {
      const exponent = kind === 'dynamic-range' ? 30 : 100;
      const maximum = reference.reduce((largest, value) => Math.max(largest, value), 0);
      for (let index = 0; index < reference.length; index++) {
        reference[index] = Math.fround(Math.max(reference[index], 0) / maximum) * 2 ** exponent;
      }
    }
    if (kind === 'calibration') {
      for (let index = 0; index < reference.length; index++)
        reference[index] = Math.round(reference[index] * 32);
    }
    const moving = reference.slice();
    for (let row = tile.row; row < tile.row + tile.height; row++) {
      const start = row * width + tile.column;
      reference.fill(0, start, start + tile.width);
      moving.fill(0, start, start + tile.width);
    }
    const localShift = kind === 'wrap-tile' ? 8 : kind === 'calibration' ? 0 : 2;
    for (const [column, row, value] of fixture.reviewPatch) {
      const index = (tile.row + row) * width + tile.column + column;
      reference[index] = kind === 'residual-range' ? value * 2 ** -70 : value;
      moving[index + localShift] = kind === 'residual-range' ? reference[index] * 1.25 : value;
    }
    if (kind === 'calibration') {
      const raw = moving.map(value => 4 * value + 16);
      raw[(tile.row + 3) * width + tile.column + 8] = -999;
      return {
        reference,
        moving: raw,
        movingValidity,
        movingCalibration: {scale: 0.25, offset: -4, noDataValue: -999}
      };
    }
    return {reference, moving, movingValidity};
  }

  const latent = reference.slice();
  if (kind === 'nonidentity-tile') {
    for (let row = tile.row; row < tile.row + tile.height; row++) {
      for (let column = tile.column; column < tile.column + tile.width; column++) {
        latent[row * width + column] = reference[(row - 2) * width + column + 2];
      }
    }
  }
  const moving =
    kind === 'quarter-turn'
      ? makeWarped(latent, width, height, 90, 1, [0, 0])
      : makeWarped(latent, width, height, 17, 1.25, [-3, 2]);
  if (kind === 'coarse-noise') {
    // Packed signs come from the NumPy oracle's independent seed-2026 draws for each image.
    const packed = atob(fixture.coarseNoiseSigns);
    const blockCount = count / 4;
    for (const [imageIndex, image] of [reference, moving].entries()) {
      for (let index = 0; index < count; index++) {
        const column = index % width;
        const row = Math.floor(index / width);
        const block =
          imageIndex * blockCount + Math.floor(row / 2) * (width / 2) + Math.floor(column / 2);
        const sign = packed.charCodeAt(Math.floor(block / 8)) & (128 >> (block % 8)) ? 1 : -1;
        image[index] += ((row + column) % 2 === 0 ? 2 : -2) * sign;
      }
    }
  }
  return {reference, moving, movingValidity};
}

function readBilinear(
  values: Float32Array,
  width: number,
  height: number,
  column: number,
  row: number
): number {
  const lowerColumn = Math.floor(column);
  const lowerRow = Math.floor(row);
  const columnFraction = column - lowerColumn;
  const rowFraction = row - lowerRow;
  const read = (column: number, row: number) =>
    column >= 0 && row >= 0 && column < width && row < height ? values[row * width + column] : 0;
  return (
    (1 - rowFraction) *
      ((1 - columnFraction) * read(lowerColumn, lowerRow) +
        columnFraction * read(lowerColumn + 1, lowerRow)) +
    rowFraction *
      ((1 - columnFraction) * read(lowerColumn, lowerRow + 1) +
        columnFraction * read(lowerColumn + 1, lowerRow + 1))
  );
}

export function transformPoint(
  transform: readonly number[],
  point: readonly number[],
  center = size / 2
): number[] {
  const [scale, radians, translationColumn, translationRow] = transform;
  const [column, row] = point.map(value => value - center);
  return [
    center + scale * (Math.cos(radians) * column - Math.sin(radians) * row) + translationColumn,
    center + scale * (Math.sin(radians) * column + Math.cos(radians) * row) + translationRow
  ];
}

export function applyAffine(affine: readonly number[], [column, row]: readonly number[]): number[] {
  return [
    affine[0] * column + affine[1] * row + affine[2],
    affine[3] * column + affine[4] * row + affine[5]
  ];
}

export function angleDistance(first: number, second: number): number {
  return Math.abs(Math.atan2(Math.sin(first - second), Math.cos(first - second)));
}
