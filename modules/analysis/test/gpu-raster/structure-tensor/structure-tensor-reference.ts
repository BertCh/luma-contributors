// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {
  GPURasterStructureTensorProps,
  GPURasterStructureTensorSettings
} from '../../../src/raster-analysis/structure-tensor/index';

type ReferenceOptions = Pick<
  GPURasterStructureTensorProps,
  | 'grid'
  | 'boundaryMode'
  | 'gradientOperator'
  | 'integrationSigma'
  | 'cornerSuppressionRadius'
  | 'cornerResponse'
> &
  GPURasterStructureTensorSettings & {
    values: ArrayLike<number>;
    validity?: ArrayLike<number>;
    noDataValue?: number;
    scale?: number;
    offset?: number;
    cornerCapacity?: number;
    frameParameters?: Float32Array;
  };

/** Independent Float64 reference using direct derivative pairs and a full 2D Gaussian sum. */
export function computeStructureTensorReference({
  grid,
  values,
  validity: mask,
  noDataValue,
  scale = 1,
  boundaryMode = 'reflect',
  gradientOperator = 'sobel',
  integrationSigma = 1,
  harrisK = 0.05,
  minimumResponse = 0,
  cornerCapacity,
  cornerSuppressionRadius = 1,
  cornerResponse = 'harris',
  frameParameters
}: ReferenceOptions) {
  // scikit-image uses raw directional Sobel, then Gaussian averages of products. With
  // order='rc' the identity-affine results [Arr, Arc, Acc] map to [Ayy, Axy, Axx].
  // Calibration, missing-gradient renormalization, world derivatives and NMS extend that model.
  const {width, height} = grid;
  const count = width * height;
  const [columnX, rowX, , columnY, rowY] = grid.affine;
  const affineDeterminant = columnX * rowY - columnY * rowX;
  const [basisXX, basisXY, basisYX, basisYY, packedK, packedThreshold] =
    frameParameters ??
    Float32Array.of(
      rowY / affineDeterminant,
      -columnY / affineDeterminant,
      -rowX / affineDeterminant,
      columnX / affineDeterminant,
      harrisK,
      minimumResponse
    );
  const basisUsable =
    [basisXX, basisXY, basisYX, basisYY].every(Number.isFinite) &&
    basisXX * basisYY !== basisXY * basisYX;
  const sampleScale = Math.fround(scale);
  const integerValues = values instanceof Int32Array || values instanceof Uint32Array;
  const sentinel =
    noDataValue === undefined || integerValues ? noDataValue : Math.fround(noDataValue);
  const maximumFloat32 = Math.fround(3.4028234663852886e38);
  const fitsFloat32 = (value: number) => Math.abs(value) <= maximumFloat32;
  const products = new Float64Array(count * 3).fill(NaN);
  const productOverflow = new Uint8Array(count);
  const tensor = new Float64Array(count * 3).fill(NaN);
  const eigenvalues = new Float64Array(count * 2).fill(NaN);
  const coherence = new Float64Array(count).fill(NaN);
  const orientation = new Float64Array(count).fill(NaN);
  const harrisResponse = new Float64Array(count).fill(NaN);
  const validity = new Uint32Array(count);

  const extend = (coordinate: number, size: number): number => {
    if (boundaryMode === 'nearest') return Math.min(Math.max(coordinate, 0), size - 1);
    if (coordinate < 0) return extend(-coordinate - 1, size);
    if (coordinate >= size) return extend(2 * size - coordinate - 1, size);
    return coordinate;
  };
  const sourceIndex = (column: number, row: number) =>
    extend(row, height) * width + extend(column, width);
  const read = (column: number, row: number) => {
    const index = sourceIndex(column, row);
    const value = integerValues ? values[index] : Math.fround(values[index]);
    return mask?.[index] === 0 || value === sentinel || !Number.isFinite(value) ? NaN : value;
  };

  for (let cell = 0; basisUsable && cell < count; cell++) {
    const column = cell % width;
    const row = Math.floor(cell / width);
    if (!Number.isFinite(read(column, row))) continue;
    let columnDerivative = 0;
    let rowDerivative = 0;
    if (gradientOperator === 'sobel') {
      for (const [transverse, weight] of [
        [-1, 1],
        [0, 2],
        [1, 1]
      ]) {
        columnDerivative +=
          weight * (read(column + 1, row + transverse) - read(column - 1, row + transverse));
        rowDerivative +=
          weight * (read(column + transverse, row + 1) - read(column + transverse, row - 1));
      }
    } else {
      columnDerivative = (read(column + 1, row) - read(column - 1, row)) / 2;
      rowDerivative = (read(column, row + 1) - read(column, row - 1)) / 2;
    }
    const worldX = sampleScale * (basisXX * columnDerivative + basisXY * rowDerivative);
    const worldY = sampleScale * (basisYX * columnDerivative + basisYY * rowDerivative);
    const terms = [worldX ** 2, worldX * worldY, worldY ** 2];
    if (terms.every(fitsFloat32)) {
      products.set(terms, 3 * cell);
    } else if (terms.every(Number.isFinite)) {
      productOverflow[cell] = 1;
    }
  }

  const radius = Math.floor(4 * integrationSigma + 0.5);
  for (let cell = 0; cell < count; cell++) {
    if (!Number.isFinite(products[3 * cell]) || !(packedK >= 0 && packedK <= 1)) continue;
    const column = cell % width;
    const row = Math.floor(cell / width);
    let weightSum = 0;
    let sumXX = 0;
    let sumXY = 0;
    let sumYY = 0;
    let overflow = false;
    for (let deltaRow = -radius; deltaRow <= radius; deltaRow++) {
      for (let deltaColumn = -radius; deltaColumn <= radius; deltaColumn++) {
        const neighbor = sourceIndex(column + deltaColumn, row + deltaRow);
        const word = 3 * neighbor;
        overflow ||= productOverflow[neighbor] !== 0;
        if (!Number.isFinite(products[word])) continue;
        const weight =
          radius === 0
            ? 1
            : Math.exp(-(deltaColumn ** 2 + deltaRow ** 2) / (2 * integrationSigma ** 2));
        weightSum += weight;
        sumXX += weight * products[word];
        sumXY += weight * products[word + 1];
        sumYY += weight * products[word + 2];
      }
    }
    if (overflow) continue;
    const [tensorXX, tensorXY, tensorYY] = [
      sumXX / weightSum,
      sumXY / weightSum,
      sumYY / weightSum
    ];
    const trace = tensorXX + tensorYY;
    const difference = tensorXX - tensorYY;
    const gap = Math.hypot(difference, 2 * tensorXY);
    const determinant = radius === 0 ? 0 : tensorXX * tensorYY - tensorXY ** 2;
    const largest =
      radius === 0 ? trace : tensorXY === 0 ? Math.max(tensorXX, tensorYY) : (trace + gap) / 2;
    // The product stays within Float64 when both entries are within Float32.
    let smallest = 0;
    if (radius > 0 && largest > 0) {
      smallest = tensorXY === 0 ? Math.min(tensorXX, tensorYY) : Math.max(0, determinant / largest);
    }
    const harris = determinant - packedK * trace ** 2;
    if (![tensorXX, tensorXY, tensorYY, largest, smallest, harris].every(fitsFloat32)) continue;
    tensor.set([tensorXX, tensorXY, tensorYY], 3 * cell);
    eigenvalues.set([largest, smallest], 2 * cell);
    coherence[cell] = trace > 0 ? (radius === 0 ? 1 : Math.min(1, gap / trace)) : 0;
    orientation[cell] =
      gap === 0 ? 0 : Math.atan2(tensorXY === 0 ? 0 : 2 * tensorXY, difference) / 2;
    harrisResponse[cell] = harris;
    validity[cell] = 1;
  }

  const peaks: number[] = [];
  if (cornerCapacity !== undefined && Number.isFinite(packedThreshold)) {
    const responseAt = (cell: number) =>
      Math.fround(cornerResponse === 'harris' ? harrisResponse[cell] : eigenvalues[2 * cell + 1]);
    for (let cell = 0; cell < count; cell++) {
      const response = responseAt(cell);
      if (!validity[cell] || response <= packedThreshold) continue;
      const column = cell % width;
      const row = Math.floor(cell / width);
      let maximum = true;
      for (let other = 0; other < count; other++) {
        if (
          !validity[other] ||
          Math.abs(column - (other % width)) > cornerSuppressionRadius ||
          Math.abs(row - Math.floor(other / width)) > cornerSuppressionRadius
        )
          continue;
        const otherResponse = responseAt(other);
        if (otherResponse > response || (otherResponse === response && other < cell)) {
          maximum = false;
          break;
        }
      }
      if (maximum) peaks.push(cell);
    }
  }
  const ids = peaks.slice(0, cornerCapacity);
  return {
    tensor,
    eigenvalues,
    coherence,
    orientation,
    harrisResponse,
    validity,
    corners: {
      ids,
      count: ids.length,
      requiredCount: peaks.length,
      overflow: Number(peaks.length > ids.length)
    }
  };
}

export function makeStructureTensorGrid(
  width: number,
  height: number,
  affine: GPURasterMetadata['affine'] = [1, 0, 0, 0, 1, 0]
): GPURasterMetadata {
  return {width, height, affine, pixelInterpretation: 'area'};
}

export function makeStructureTensorValues(
  width: number,
  height: number,
  evaluate: (column: number, row: number) => number
): Float32Array {
  return Float32Array.from({length: width * height}, (_, cell) =>
    evaluate(cell % width, Math.floor(cell / width))
  );
}
