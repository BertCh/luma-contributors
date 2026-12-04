// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata, GPURasterPixelBounds} from '@luma.gl/graph/gpu-raster';

export type RoadProbabilityCore = {
  pixelBounds: GPURasterPixelBounds;
  grade?: number;
  probabilities: Float32Array;
  validity: Uint32Array;
  noDataValue?: number;
  scale?: number;
  offset?: number;
};

export const preparationThresholds = Float32Array.of(0.5, 0.75);
export const sideGrid: GPURasterMetadata = {
  width: 16,
  height: 11,
  affine: [1, 0, 0, 0, -1, 11],
  pixelInterpretation: 'area'
};

export function cropRoadCore<ArrayType extends Float32Array | Uint32Array>(
  values: ArrayType,
  width: number,
  [left, top, right, bottom]: GPURasterPixelBounds
): number[] {
  return Array.from({length: bottom - top}, (_, row) =>
    Array.from(values.subarray((top + row) * width + left, (top + row) * width + right))
  ).flat();
}

export function makeSideCrossings(): RoadProbabilityCore[] {
  const {width, height} = sideGrid;
  const probabilities = new Float32Array(width * height);
  const validity = new Uint32Array(probabilities.length).fill(1);
  const cell = (column: number, row: number) => row * width + column;
  // Thirteen weak steps, the farthest farther from the only seed than any closing halo.
  for (let column = 1; column <= 14; column++) probabilities[cell(column, 2)] = 0.5;
  probabilities[cell(1, 2)] = 0.75;
  // Two adjacent background cells straddle the seam. The cell at column seven needs access
  // to the source at column nine through the dilation at column eight.
  for (const column of [3, 4, 5, 6, 9, 10, 11, 12, 13]) {
    probabilities[cell(column, 7)] = 0.5;
  }
  for (const column of [3, 9, 13]) probabilities[cell(column, 7)] = 0.75;
  validity[cell(11, 7)] = 0;
  probabilities[cell(4, 9)] = 0.5;
  probabilities[cell(8, 9)] = 0.875;
  probabilities[cell(9, 9)] = NaN;
  probabilities[cell(10, 9)] = 1.25;
  probabilities[cell(11, 9)] = Infinity;

  return [8, 0, 12, 4].map(left => {
    const pixelBounds: GPURasterPixelBounds = [left, 0, left + 4, height];
    const samples = cropRoadCore(probabilities, width, pixelBounds);
    const scale = left === 12 ? 0.5 : 1;
    const offset = left === 12 ? 0.25 : 0;
    return {
      pixelBounds,
      probabilities: Float32Array.from(samples, value => (value - offset) / scale),
      validity: Uint32Array.from(cropRoadCore(validity, width, pixelBounds)),
      noDataValue: 0.875,
      scale,
      offset
    };
  });
}

export const cornerGrid: GPURasterMetadata = {
  width: 8,
  height: 8,
  affine: [1, 0, 0, 0, -1, 8],
  pixelInterpretation: 'area'
};

export function makeCornerCrossings(): RoadProbabilityCore[] {
  const first = new Float32Array(16);
  const second = new Float32Array(16);
  const overpass = new Float32Array(16);
  first[2 * 4 + 2] = 0.75;
  first[3 * 4 + 3] = 0.5;
  second[0] = 0.5;
  second[1 * 4 + 1] = 0.5;
  overpass[0] = 0.5;
  overpass[1 * 4 + 1] = 0.5;
  return [
    {pixelBounds: [4, 4, 8, 8], probabilities: second, validity: new Uint32Array(16).fill(1)},
    {pixelBounds: [0, 0, 4, 4], probabilities: first, validity: new Uint32Array(16).fill(1)},
    {
      pixelBounds: [4, 4, 8, 8],
      grade: 1,
      probabilities: overpass,
      validity: new Uint32Array(16).fill(1)
    }
  ];
}

export const separatedHaloGrid: GPURasterMetadata = {
  width: 5,
  height: 1,
  affine: [1, 0, 0, 0, -1, 1],
  pixelInterpretation: 'area'
};

export function makeSeparatedHaloCores(): RoadProbabilityCore[] {
  return [
    {pixelBounds: [1, 0, 2, 1], probabilities: Float32Array.of(0), validity: Uint32Array.of(1)},
    {pixelBounds: [3, 0, 4, 1], probabilities: Float32Array.of(1), validity: Uint32Array.of(1)}
  ];
}

export const decimalNoDataGrid: GPURasterMetadata = {...separatedHaloGrid, width: 1};

export function makeDecimalNoDataCore(): RoadProbabilityCore {
  return {
    pixelBounds: [0, 0, 1, 1],
    probabilities: Float32Array.of(0.8),
    validity: Uint32Array.of(1),
    noDataValue: 0.8
  };
}

/** Independent monolithic, multi-source breadth-first hysteresis and direct two-pass morphology. */
export function prepareRoadCoresOnCPU(
  {width, height}: Pick<GPURasterMetadata, 'width' | 'height'>,
  cores: readonly RoadProbabilityCore[],
  closingRadius: number,
  [lower, upper] = preparationThresholds,
  maximumIterations = Infinity
) {
  const length = width * height;
  const thresholdValidity = Number(0 <= lower && lower <= upper && upper <= 1);
  const layers = new Map<number, {probabilities: Float32Array; validity: Uint32Array}>();
  for (const core of cores) {
    const grade = core.grade ?? 0;
    let layer = layers.get(grade);
    if (!layer) {
      layer = {probabilities: new Float32Array(length), validity: new Uint32Array(length)};
      layers.set(grade, layer);
    }
    const [left, top, right, bottom] = core.pixelBounds;
    const coreWidth = right - left;
    const noDataValue = core.noDataValue === undefined ? undefined : Math.fround(core.noDataValue);
    const scale = Math.fround(core.scale ?? 1);
    const offset = Math.fround(core.offset ?? 0);
    for (let row = top; row < bottom; row++) {
      for (let column = left; column < right; column++) {
        const source = (row - top) * coreWidth + column - left;
        const raw = core.probabilities[source];
        const calibrated = Math.fround(raw * scale + offset);
        if (
          core.validity[source] &&
          Number.isFinite(raw) &&
          raw !== noDataValue &&
          0 <= calibrated &&
          calibrated <= 1
        ) {
          const cell = row * width + column;
          layer.probabilities[cell] = calibrated;
          layer.validity[cell] = 1;
        }
      }
    }
  }

  const masks = new Map<
    number,
    {hysteresis: Uint32Array; values: Uint32Array; validity: Uint32Array}
  >();
  for (const [grade, {probabilities, validity}] of layers) {
    const hysteresis = new Uint32Array(length);
    const queue: {cell: number; distance: number}[] = [];
    const visit = (cell: number, distance: number) => {
      hysteresis[cell] = 1;
      queue.push({cell, distance});
    };
    if (thresholdValidity) {
      for (let cell = 0; cell < length; cell++) {
        if (validity[cell] && probabilities[cell] >= upper) visit(cell, 0);
      }
    }
    for (const {cell, distance} of queue) {
      if (distance >= maximumIterations) break;
      const row = Math.floor(cell / width);
      const column = cell % width;
      for (
        let nextRow = Math.max(0, row - 1);
        nextRow <= Math.min(height - 1, row + 1);
        nextRow++
      ) {
        for (
          let nextColumn = Math.max(0, column - 1);
          nextColumn <= Math.min(width - 1, column + 1);
          nextColumn++
        ) {
          const neighbour = nextRow * width + nextColumn;
          if (validity[neighbour] && !hysteresis[neighbour] && probabilities[neighbour] >= lower) {
            visit(neighbour, distance + 1);
          }
        }
      }
    }
    // At a real edge, omitting out-of-grid indices is equivalent to clamping: repeated edge
    // samples do not change any/every over the valid square neighbourhood.
    function morphology(source: Uint32Array, erode: boolean): Uint32Array {
      return source.map((_, cell) => {
        if (!validity[cell]) return 0;
        const row = Math.floor(cell / width);
        const column = cell % width;
        const observed: number[] = [];
        for (
          let nextRow = Math.max(0, row - closingRadius);
          nextRow <= Math.min(height - 1, row + closingRadius);
          nextRow++
        ) {
          for (
            let nextColumn = Math.max(0, column - closingRadius);
            nextColumn <= Math.min(width - 1, column + closingRadius);
            nextColumn++
          ) {
            const neighbour = nextRow * width + nextColumn;
            if (validity[neighbour]) observed.push(source[neighbour]);
          }
        }
        return Number(erode ? observed.every(Boolean) : observed.some(Boolean));
      });
    }
    masks.set(grade, {
      hysteresis,
      values: morphology(morphology(hysteresis, false), true),
      validity
    });
  }

  return cores.map(({grade, pixelBounds}) => {
    const {hysteresis, values, validity} = masks.get(grade ?? 0)!;
    return {
      hysteresis: cropRoadCore(hysteresis, width, pixelBounds),
      values: cropRoadCore(values, width, pixelBounds),
      validity: cropRoadCore(validity, width, pixelBounds)
    };
  });
}
