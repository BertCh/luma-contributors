// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata, GPURasterPixelBounds} from '@luma.gl/graph/gpu-raster';
import type {
  RasterWindow,
  RasterWindowPlanProps
} from '../../../src/raster-analysis/raster-window-planning/index';

type Pixel = readonly [column: number, row: number];

/** Enumerate taps from every owned core cell and deduplicate their coordinates. */
export function enumerateReferenceWindow(
  width: number,
  height: number,
  core: GPURasterPixelBounds,
  [horizontalRadius, verticalRadius]: Pixel
) {
  const requested = new Map<string, Pixel>();
  const owned: Pixel[] = [];
  for (let row = core[1]; row < core[3]; row++) {
    for (let column = core[0]; column < core[2]; column++) {
      owned.push([column, row]);
      for (let offsetRow = -verticalRadius; offsetRow <= verticalRadius; offsetRow++) {
        for (
          let offsetColumn = -horizontalRadius;
          offsetColumn <= horizontalRadius;
          offsetColumn++
        ) {
          const pixel = [column + offsetColumn, row + offsetRow] as const;
          requested.set(pixel.join(','), pixel);
        }
      }
    }
  }
  const padded = [...requested.values()];
  const available = padded.filter(
    ([column, row]) => column >= 0 && column < width && row >= 0 && row < height
  );
  const getBounds = (pixels: readonly Pixel[]) => {
    const columns = pixels.map(pixel => pixel[0]);
    const rows = pixels.map(pixel => pixel[1]);
    return [
      Math.min(...columns),
      Math.min(...rows),
      Math.max(...columns) + 1,
      Math.max(...rows) + 1
    ];
  };
  const paddedBounds = getBounds(padded);
  const availableBounds = getBounds(available);
  const padding = [
    new Set(padded.filter(([column]) => column < 0).map(([column]) => column)).size,
    new Set(padded.filter(([, row]) => row < 0).map(([, row]) => row)).size,
    new Set(padded.filter(([column]) => column >= width).map(([column]) => column)).size,
    new Set(padded.filter(([, row]) => row >= height).map(([, row]) => row)).size
  ];
  return {owned, padded, available, paddedBounds, availableBounds, padding};
}

export type FocalRaster = {
  readonly width: number;
  readonly height: number;
  readonly values: ArrayLike<number>;
  readonly validity: ArrayLike<number>;
};

export const FOCAL_GRID: GPURasterMetadata = {
  width: 7,
  height: 5,
  affine: [2, 3, 10, 1, -4, 20],
  pixelInterpretation: 'area'
};
export const FOCAL_RADIUS = [2, 1] as const;
export const FOCAL_KERNEL = [2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3] as const;

export function getFocalPlanProps(inputLayout: 'clipped' | 'padded'): RasterWindowPlanProps {
  return {
    grid: FOCAL_GRID,
    halo: FOCAL_RADIUS,
    maximumByteLength: 1088,
    concurrentSlots: 2,
    inputLayout,
    input: {bandByteWidths: [4], validity: 'shared'},
    output: {bandByteWidths: [4], validity: 'shared'},
    scratch: {bytesPerInputCell: 8},
    readback: {bandByteWidths: [4], validity: 'shared'}
  };
}

export function makeFocalRasterFixture() {
  const {width, height} = FOCAL_GRID;
  const values = Float32Array.from({length: width * height}, (_, index) => {
    const column = index % width;
    const row = Math.floor(index / width);
    return (column + 1) ** 2 - 3 * row + 4 * column * row;
  });
  const validity = new Uint32Array(values.length).fill(7);
  values[6] = NaN;
  values[3 * width + 5] += 75;
  values[2 * width + 3] = 900;
  validity[2 * width + 3] = 0;
  validity[4 * width] = 0;
  return {width, height, values, validity};
}

/** Visit every source cell directly and sum only valid taps in the focal support. */
export function computeReferenceFocal(raster: FocalRaster) {
  const {width, height, values, validity} = raster;
  const resultValues = new Float32Array(width * height).fill(NaN);
  const resultValidity = new Uint32Array(resultValues.length);
  const [horizontalRadius, verticalRadius] = FOCAL_RADIUS;
  const kernelWidth = 2 * horizontalRadius + 1;
  for (let center = 0; center < resultValues.length; center++) {
    if (validity[center] === 0 || !Number.isFinite(values[center])) continue;
    let sum = 0;
    let weightSum = 0;
    for (let neighbor = 0; neighbor < resultValues.length; neighbor++) {
      const columnOffset = (neighbor % width) - (center % width);
      const rowOffset = Math.floor(neighbor / width) - Math.floor(center / width);
      if (
        Math.abs(columnOffset) > horizontalRadius ||
        Math.abs(rowOffset) > verticalRadius ||
        validity[neighbor] === 0 ||
        !Number.isFinite(values[neighbor])
      )
        continue;
      const kernelIndex =
        (rowOffset + verticalRadius) * kernelWidth + columnOffset + horizontalRadius;
      const weight = FOCAL_KERNEL[kernelIndex];
      sum += weight * values[neighbor];
      weightSum += weight;
    }
    resultValues[center] = sum / weightSum;
    resultValidity[center] = 1;
  }
  return {values: resultValues, validity: resultValidity};
}

/** Test-side staging of decoded pixels, with virtual cells represented by zero validity. */
export function readFocalWindow(
  source: FocalRaster,
  window: RasterWindow,
  inputLayout: 'clipped' | 'padded'
) {
  const padded = inputLayout === 'padded';
  const {width, height} = padded ? window.paddedInputGrid : window.inputGrid;
  const [left, top, right, bottom] = window.availablePixelBounds;
  const [paddingLeft, paddingTop] = padded ? window.padding : [0, 0];
  const values = new Float32Array(width * height);
  const validity = new Uint32Array(values.length);
  for (let row = top; row < bottom; row++) {
    for (let column = left; column < right; column++) {
      const localIndex = (row - top + paddingTop) * width + column - left + paddingLeft;
      const globalIndex = row * source.width + column;
      values[localIndex] = source.values[globalIndex];
      validity[localIndex] = source.validity[globalIndex];
    }
  }
  return {width, height, values, validity};
}
