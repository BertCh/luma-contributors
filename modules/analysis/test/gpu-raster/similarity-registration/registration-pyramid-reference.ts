// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterSimilarityRegistrationTile} from '../../../src/raster-analysis/similarity-registration/gpu-raster-similarity-registration';
import type {SimilarityImages} from './similarity-test-data';

export type PyramidImage = {width: number; height: number; values: Float32Array};

export function makePyramidFixture(): PyramidImage {
  const width = 9;
  const height = 7;
  const values = Float32Array.from({length: width * height}, (_, index) => {
    const row = Math.floor(index / width);
    const column = index % width;
    if ((column < 3 && row < 3) || (column === 5 && row === 4)) return NaN;
    return (column - 4) ** 2 + (row - 3) * (column - 1) + 3 * row;
  });
  return {width, height, values};
}

/** Float64 convolution reference with a reflecting border excluding the edge pixel. */
export function decimateGaussianOnCPU(
  image: PyramidImage,
  width: number,
  height: number
): PyramidImage {
  const radius = 3;
  const sigma = 2 / 3;
  const reflect = (coordinate: number, length: number) => {
    if (length === 1) return 0;
    while (coordinate < 0 || coordinate >= length) {
      coordinate = coordinate < 0 ? -coordinate : 2 * (length - 1) - coordinate;
    }
    return coordinate;
  };
  const blurAxis = (source: ArrayLike<number>, horizontal: boolean) =>
    Float64Array.from(source, (center, index) => {
      if (!Number.isFinite(center)) return NaN;
      const column = index % image.width;
      const row = Math.floor(index / image.width);
      let numerator = 0;
      let denominator = 0;
      for (let delta = -radius; delta <= radius; delta++) {
        const sampleColumn = reflect(column + (horizontal ? delta : 0), image.width);
        const sampleRow = reflect(row + (horizontal ? 0 : delta), image.height);
        const intensity = source[sampleRow * image.width + sampleColumn];
        if (Number.isFinite(intensity)) {
          const weight = Math.exp(-(delta ** 2) / (2 * sigma ** 2));
          numerator += weight * intensity;
          denominator += weight;
        }
      }
      return numerator / denominator;
    });
  const blurred = blurAxis(blurAxis(image.values, true), false);
  const values = Float32Array.from({length: width * height}, (_, index) => {
    const column = (((index % width) + 0.5) * image.width) / width - 0.5;
    const row = ((Math.floor(index / width) + 0.5) * image.height) / height - 0.5;
    const lowerColumn = Math.floor(column);
    const lowerRow = Math.floor(row);
    let sum = 0;
    for (
      let sampleRow = lowerRow;
      sampleRow <= Math.min(lowerRow + 1, image.height - 1);
      sampleRow++
    ) {
      for (
        let sampleColumn = lowerColumn;
        sampleColumn <= Math.min(lowerColumn + 1, image.width - 1);
        sampleColumn++
      ) {
        const weight = (1 - Math.abs(row - sampleRow)) * (1 - Math.abs(column - sampleColumn));
        if (weight > 0) sum += weight * blurred[sampleRow * image.width + sampleColumn];
      }
    }
    return sum;
  });
  return {width, height, values};
}

export function gradientOnCPU({width, height, values}: PyramidImage): Float32Array {
  const output = new Float32Array(2 * values.length);
  for (let index = 0; index < values.length; index++) {
    const column = index % width;
    const row = Math.floor(index / width);
    const startColumn = Math.max(0, column - 1);
    const endColumn = Math.min(width - 1, column + 1);
    const startRow = Math.max(0, row - 1);
    const endRow = Math.min(height - 1, row + 1);
    const columnDifference = values[row * width + endColumn] - values[row * width + startColumn];
    const rowDifference = values[endRow * width + column] - values[startRow * width + column];
    const valid = [values[index], columnDifference, rowDifference].every(Number.isFinite);
    output[2 * index] = valid ? columnDifference / (endColumn - startColumn) : NaN;
    output[2 * index + 1] = valid ? rowDifference / (endRow - startRow) : NaN;
  }
  return output;
}

export const PYRAMID_REGISTRATION_SIZE = 128;
/** Exact moving-to-reference transform used to sample the continuous fixture. */
export const PYRAMID_REGISTRATION_TRUTH = [1.09, 0.19, 23.5, -16.25] as const;

export function makePyramidRegistrationPair(): SimilarityImages {
  const side = PYRAMID_REGISTRATION_SIZE;
  const center = (side - 1) / 2;
  const [scale, angle, columnShift, rowShift] = PYRAMID_REGISTRATION_TRUTH;
  const cosine = Math.cos(angle);
  const sine = Math.sin(angle);
  const features = [
    [-16, -7, 6, 2.7, 1],
    [-5, 10, 3.8, 7, 0.95],
    [10, -13, 4, 4, 1.6],
    [15, 7, 7, 3.3, 1.2],
    [-19, 17, 3.2, 4.8, 0.75],
    [2, -3, 3, 2, 1.25],
    [22, -1, 2.5, 4, 0.6],
    [4, 21, 6, 2.7, 0.8]
  ];
  function scene(column: number, row: number): number {
    let value = 0;
    for (const [featureColumn, featureRow, columnSpread, rowSpread, amplitude] of features) {
      const deltaRow = row - featureRow;
      const deltaColumn = column - featureColumn + 0.2 * deltaRow;
      value +=
        amplitude * Math.exp(-((deltaColumn / columnSpread) ** 2) - (deltaRow / rowSpread) ** 2);
    }
    return value;
  }
  const reference = Float32Array.from({length: side ** 2}, (_, index) =>
    scene((index % side) - center, Math.floor(index / side) - center)
  );
  const moving = Float32Array.from(reference, (_, index) => {
    const column = (index % side) - center;
    const row = Math.floor(index / side) - center;
    return (
      0.2 +
      1.4 *
        scene(
          scale * (cosine * column - sine * row) + columnShift,
          scale * (sine * column + cosine * row) + rowShift
        )
    );
  });
  return {reference, moving, movingValidity: new Uint32Array(side ** 2).fill(1)};
}

/** Float64 compositor for the successful synthetic tile, whose source has no missing values. */
export function measurePyramidTileOnCPU(
  images: SimilarityImages,
  tile: GPURasterSimilarityRegistrationTile,
  transform: readonly number[],
  displacement: readonly number[]
): {overlap: number; residualError: number} {
  const width = PYRAMID_REGISTRATION_SIZE;
  const center = (width - 1) / 2;
  const [scale, angle, columnShift, rowShift] = transform;
  const [localColumnShift, localRowShift] = displacement;
  const cosine = Math.cos(angle);
  const sine = Math.sin(angle);
  let overlap = 0;
  let difference = 0;
  let energy = 0;
  for (let row = tile.row; row < tile.row + tile.height; row++) {
    const localRow = row - localRowShift;
    if (localRow < tile.row || localRow > tile.row + tile.height - 1) continue;
    for (let column = tile.column; column < tile.column + tile.width; column++) {
      const localColumn = column - localColumnShift;
      if (localColumn < tile.column || localColumn > tile.column + tile.width - 1) continue;
      const relativeColumn = localColumn - columnShift - center;
      const relativeRow = localRow - rowShift - center;
      const movingColumn = center + (cosine * relativeColumn + sine * relativeRow) / scale;
      const movingRow = center + (cosine * relativeRow - sine * relativeColumn) / scale;
      if (movingColumn < 0 || movingColumn > width - 1 || movingRow < 0 || movingRow > width - 1)
        continue;
      const left = Math.floor(movingColumn);
      const top = Math.floor(movingRow);
      const right = Math.min(width - 1, left + 1);
      const bottom = Math.min(width - 1, top + 1);
      const columnFraction = movingColumn - left;
      const rowFraction = movingRow - top;
      const upper =
        (1 - columnFraction) * images.moving[top * width + left] +
        columnFraction * images.moving[top * width + right];
      const lower =
        (1 - columnFraction) * images.moving[bottom * width + left] +
        columnFraction * images.moving[bottom * width + right];
      const actual = (1 - rowFraction) * upper + rowFraction * lower;
      const expected = images.reference[row * width + column];
      overlap++;
      difference += Math.abs(actual - expected);
      energy += Math.abs(actual) + Math.abs(expected);
    }
  }
  return {overlap, residualError: difference / energy};
}
