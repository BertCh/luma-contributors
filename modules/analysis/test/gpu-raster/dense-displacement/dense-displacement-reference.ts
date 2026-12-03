// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Image = {width: number; height: number; values: Float64Array};
type ImagePair = {reference: Image; moving: Image};
type Flow = {row: Float64Array; column: Float64Array};
type Window = {radius: number; weights: number[]};

export type DenseDisplacementReferenceOptions = {
  width: number;
  height: number;
  reference: ArrayLike<number>;
  moving: ArrayLike<number>;
  affine?: readonly [number, number, number, number, number, number];
  radius?: number;
  gaussian?: boolean;
  prefilter?: boolean;
  maximumIterations?: number;
  maximumPyramidLevels?: number;
  tolerance?: number;
};

/**
 * Float64 iLK oracle derived from the normal equations and warped-gradient scheme described by
 * Le Besnerais and Champagnat (doi:10.1109/ICIP.2005.1529706) and scikit-image optical_flow_ilk.
 * Integrates the window directly in 2D and solves by the closed-form determinant. GPU uses
 * separable integration and a Cholesky solve. The local pyramid uses whole-sample mirroring; the
 * pinned scikit-image fixture separately exercises the upstream pipeline.
 */
export function computeDenseDisplacementReference(options: DenseDisplacementReferenceOptions) {
  const {
    width,
    height,
    maximumIterations = 10,
    maximumPyramidLevels = 10,
    tolerance = 0.01
  } = options;
  const finest: ImagePair = {
    reference: {width, height, values: Float64Array.from(options.reference)},
    moving: {width, height, values: Float64Array.from(options.moving)}
  };
  const levels = [finest];
  for (;;) {
    const previous = levels[levels.length - 1];
    if (
      maximumIterations === 0 ||
      levels.length >= maximumPyramidLevels ||
      Math.min(previous.reference.width, previous.reference.height) <= 32
    )
      break;
    levels.push({reference: reduceImage(previous.reference), moving: reduceImage(previous.moving)});
  }
  const window = makeWindow(options.radius ?? 7, options.gaussian ?? false);
  let iterationCount = 0;
  let iterationLimitReached = 0;
  let displacement: Flow | undefined;
  let coarseSize: {width: number; height: number} | undefined;
  for (const level of levels.reverse()) {
    const {width, height} = level.reference;
    displacement =
      displacement && coarseSize
        ? upscaleFlow(displacement, coarseSize, width, height)
        : {row: new Float64Array(width * height), column: new Float64Array(width * height)};
    let converged = false;
    for (let iteration = 0; iteration < maximumIterations; iteration++) {
      const estimate = options.prefilter ? medianFlow(displacement, width, height) : displacement;
      const warped = warp(level.moving, estimate);
      const linearization = linearize(level, warped, estimate);
      const nextRow = new Float64Array(width * height);
      const nextColumn = new Float64Array(width * height);
      let largestChange = 0;
      for (let index = 0; index < nextRow.length; index++) {
        const [rowSquare, cross, columnSquare, rowResidual, columnResidual] = integrate(
          linearization,
          width,
          height,
          index,
          window
        );
        const determinant = rowSquare * columnSquare - cross * cross;
        if (determinant >= 1e-14) {
          nextRow[index] = bound(
            (columnSquare * rowResidual - cross * columnResidual) / determinant,
            height - 1
          );
          nextColumn[index] = bound(
            (rowSquare * columnResidual - cross * rowResidual) / determinant,
            width - 1
          );
        }
        largestChange = Math.max(
          largestChange,
          Math.abs(nextRow[index] - displacement.row[index]),
          Math.abs(nextColumn[index] - displacement.column[index])
        );
      }
      displacement = {row: nextRow, column: nextColumn};
      iterationCount++;
      if (largestChange <= tolerance) {
        converged = true;
        break;
      }
    }
    if (!converged) iterationLimitReached = 1;
    coarseSize = {width, height};
  }

  const flow = displacement!;
  const warped = warp(finest.moving, flow);
  const linearization = linearize(finest, warped, flow, false);
  const confidence = new Float64Array(width * height);
  const validity = new Uint32Array(width * height);
  const pixelDisplacement = new Float64Array(width * height * 2);
  const worldDisplacement = new Float64Array(width * height * 2);
  const [columnX, rowX, , columnY, rowY] = (options.affine ?? [1, 0, 0, 0, 1, 0]).map(Math.fround);
  for (let index = 0; index < flow.row.length; index++) {
    const worldX = columnX * flow.column[index] + rowX * flow.row[index];
    const worldY = columnY * flow.column[index] + rowY * flow.row[index];
    if (
      !(
        Number.isFinite(warped[index]) &&
        Number.isFinite(finest.reference.values[index]) &&
        Number.isFinite(Math.fround(worldX)) &&
        Number.isFinite(Math.fround(worldY))
      )
    ) {
      pixelDisplacement.fill(NaN, 2 * index, 2 * index + 2);
      worldDisplacement.fill(NaN, 2 * index, 2 * index + 2);
      continue;
    }
    validity[index] = 1;
    pixelDisplacement.set([flow.row[index], flow.column[index]], 2 * index);
    worldDisplacement.set([worldX, worldY], 2 * index);
    const [first, cross, second] = integrate(linearization, width, height, index, window);
    const largestEigenvalue = (first + second + Math.hypot(first - second, 2 * cross)) / 2;
    if (largestEigenvalue > 0) {
      const smallestEigenvalue = (first * second - cross * cross) / largestEigenvalue;
      confidence[index] = Math.max(0, Math.min(smallestEigenvalue, 3.4028234663852886e38));
    }
  }
  return {
    pixelDisplacement,
    worldDisplacement,
    confidence,
    validity,
    iterationCount,
    iterationLimitReached,
    flow
  };
}

function makeWindow(radius: number, gaussian: boolean): Window {
  const nominalWidth = radius * 2 + 1;
  const effectiveRadius = gaussian ? nominalWidth : radius;
  return {
    radius: effectiveRadius,
    weights: Array.from({length: 2 * effectiveRadius + 1}, (_, index) =>
      gaussian ? Math.exp(-8 * ((index - effectiveRadius) / nominalWidth) ** 2) : 1
    )
  };
}

function clamp(value: number, maximum: number): number {
  return Math.min(Math.max(value, 0), maximum);
}

function bound(value: number, maximum: number): number {
  return Math.min(Math.max(value, -maximum), maximum);
}

function mirror(value: number, side: number): number {
  while (value < 0 || value >= side) {
    value = value < 0 ? -value : 2 * side - value - 2;
  }
  return value;
}

function bilinear(image: Image, row: number, column: number): number {
  row = clamp(row, image.height - 1);
  column = clamp(column, image.width - 1);
  const rowStart = Math.floor(row);
  const columnStart = Math.floor(column);
  let total = 0;
  for (let sourceRow = rowStart; sourceRow <= Math.ceil(row); sourceRow++) {
    for (let sourceColumn = columnStart; sourceColumn <= Math.ceil(column); sourceColumn++) {
      total +=
        image.values[sourceRow * image.width + sourceColumn] *
        (1 - Math.abs(row - sourceRow)) *
        (1 - Math.abs(column - sourceColumn));
    }
  }
  return total;
}

function reduceImage(input: Image): Image {
  const {width, height} = input;
  const weights = Array.from({length: 7}, (_, index) => Math.exp((-((index - 3) ** 2) * 9) / 8));
  const horizontal = input.values.map((center, index) => {
    if (!Number.isFinite(center)) return NaN;
    const row = Math.floor(index / width);
    const column = index % width;
    let value = 0;
    let weightSum = 0;
    for (let offset = -3; offset <= 3; offset++) {
      const sampleValue = input.values[row * width + mirror(column + offset, width)];
      if (!Number.isFinite(sampleValue)) continue;
      const weight = weights[offset + 3];
      value += weight * sampleValue;
      weightSum += weight;
    }
    return value / weightSum;
  });
  const smoothed = horizontal.map((center, index) => {
    if (!Number.isFinite(center)) return NaN;
    const column = index % width;
    const row = Math.floor(index / width);
    let value = 0;
    let weightSum = 0;
    for (let offset = -3; offset <= 3; offset++) {
      const sampleValue = horizontal[mirror(row + offset, height) * width + column];
      if (!Number.isFinite(sampleValue)) continue;
      const weight = weights[offset + 3];
      value += weight * sampleValue;
      weightSum += weight;
    }
    return value / weightSum;
  });
  const coarseWidth = Math.ceil(width / 2);
  const coarseHeight = Math.ceil(height / 2);
  const blurred = {width, height, values: smoothed};
  const values = Float64Array.from({length: coarseWidth * coarseHeight}, (_, index) =>
    bilinear(
      blurred,
      ((Math.floor(index / coarseWidth) + 0.5) * height) / coarseHeight - 0.5,
      (((index % coarseWidth) + 0.5) * width) / coarseWidth - 0.5
    )
  );
  return {width: coarseWidth, height: coarseHeight, values};
}

function upscaleFlow(
  flow: Flow,
  coarse: {width: number; height: number},
  width: number,
  height: number
): Flow {
  function upscale(values: Float64Array, scale: number, maximum: number) {
    return Float64Array.from({length: width * height}, (_, index) => {
      const row = Math.round((Math.floor(index / width) * (coarse.height - 1)) / (height - 1));
      const column = Math.round(((index % width) * (coarse.width - 1)) / (width - 1));
      return bound(scale * values[row * coarse.width + column], maximum);
    });
  }
  return {
    row: upscale(flow.row, height / coarse.height, height - 1),
    column: upscale(flow.column, width / coarse.width, width - 1)
  };
}

function medianFlow(flow: Flow, width: number, height: number): Flow {
  function filter(values: Float64Array) {
    return values.map((_, index) => {
      const row = Math.floor(index / width);
      const column = index % width;
      const neighborhood = [];
      for (let rowDelta = -1; rowDelta <= 1; rowDelta++) {
        for (let columnDelta = -1; columnDelta <= 1; columnDelta++) {
          neighborhood.push(
            values[
              clamp(row + rowDelta, height - 1) * width + clamp(column + columnDelta, width - 1)
            ]
          );
        }
      }
      return neighborhood.sort((first, second) => first - second)[4];
    });
  }
  return {row: filter(flow.row), column: filter(flow.column)};
}

function warp(moving: Image, flow: Flow): Float64Array {
  return moving.values.map((_, index) =>
    bilinear(
      moving,
      Math.floor(index / moving.width) + flow.row[index],
      (index % moving.width) + flow.column[index]
    )
  );
}

function linearize(level: ImagePair, warped: Float64Array, flow: Flow, includeResidual = true) {
  const {width, height, values} = level.reference;
  const rowGradients = new Float64Array(warped.length);
  const columnGradients = new Float64Array(warped.length);
  const residuals = new Float64Array(warped.length);
  const support = new Uint8Array(warped.length);
  for (let index = 0; index < warped.length; index++) {
    const row = Math.floor(index / width);
    const column = index % width;
    const top = Math.max(row - 1, 0);
    const bottom = Math.min(row + 1, height - 1);
    const left = Math.max(column - 1, 0);
    const right = Math.min(column + 1, width - 1);
    const rowGradient =
      (warped[bottom * width + column] - warped[top * width + column]) / (bottom - top);
    const columnGradient =
      (warped[row * width + right] - warped[row * width + left]) / (right - left);
    if (
      !(
        Number.isFinite(rowGradient) &&
        Number.isFinite(columnGradient) &&
        Number.isFinite(values[index]) &&
        Number.isFinite(warped[index])
      )
    )
      continue;
    const error = includeResidual
      ? values[index] -
        warped[index] +
        rowGradient * flow.row[index] +
        columnGradient * flow.column[index]
      : 0;
    rowGradients[index] = rowGradient;
    columnGradients[index] = columnGradient;
    residuals[index] = error;
    support[index] = 1;
  }
  return {rowGradients, columnGradients, residuals, support};
}

function integrate(
  fields: ReturnType<typeof linearize>,
  width: number,
  height: number,
  index: number,
  window: Window
) {
  const column = index % width;
  const row = Math.floor(index / width);
  let rowSquare = 0;
  let cross = 0;
  let columnSquare = 0;
  let rowResidual = 0;
  let columnResidual = 0;
  let weightSum = 0;
  for (let rowDelta = -window.radius; rowDelta <= window.radius; rowDelta++) {
    const rowAddress = mirror(row + rowDelta, height) * width;
    const rowWeight = window.weights[rowDelta + window.radius];
    for (let columnDelta = -window.radius; columnDelta <= window.radius; columnDelta++) {
      const neighbor = rowAddress + mirror(column + columnDelta, width);
      if (!fields.support[neighbor]) continue;
      const weight = rowWeight * window.weights[columnDelta + window.radius];
      const rowGradient = fields.rowGradients[neighbor];
      const columnGradient = fields.columnGradients[neighbor];
      const error = fields.residuals[neighbor];
      rowSquare += weight * rowGradient * rowGradient;
      cross += weight * rowGradient * columnGradient;
      columnSquare += weight * columnGradient * columnGradient;
      rowResidual += weight * rowGradient * error;
      columnResidual += weight * columnGradient * error;
      weightSum += weight;
    }
  }
  if (weightSum === 0) return [0, 0, 0, 0, 0];
  return [rowSquare, cross, columnSquare, rowResidual, columnResidual].map(
    moment => moment / weightSum
  );
}
