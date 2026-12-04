// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Pair = readonly [number, number];
type Extent = readonly [number, number, number, number];

export type OracleField = {
  width: number;
  height: number;
  extent: Extent;
  velocities: Float32Array;
  validity?: Uint32Array;
};

/** Tensor-product basis in float64, independent of the forward kernel's two lerps. */
export function interpolateVelocity(field: OracleField, x: number, y: number): Pair {
  const [originX, originY, cellWidth, cellHeight] = field.extent;
  const column = (x - originX) / cellWidth;
  const row = (y - originY) / cellHeight;
  if (!(column >= 0 && column < field.width && row >= 0 && row < field.height)) {
    return [NaN, NaN];
  }

  const centreColumn = Math.min(Math.max(column - 0.5, 0), field.width - 1);
  const centreRow = Math.min(Math.max(row - 0.5, 0), field.height - 1);
  const firstColumn = Math.floor(centreColumn);
  const firstRow = Math.floor(centreRow);
  const fractionColumn = centreColumn - firstColumn;
  const fractionRow = centreRow - firstRow;
  const result: [number, number] = [0, 0];
  for (const [rowStep, rowWeight] of [1 - fractionRow, fractionRow].entries()) {
    for (const [columnStep, columnWeight] of [1 - fractionColumn, fractionColumn].entries()) {
      const index =
        Math.min(firstRow + rowStep, field.height - 1) * field.width +
        Math.min(firstColumn + columnStep, field.width - 1);
      const first = field.velocities[2 * index];
      const second = field.velocities[2 * index + 1];
      if (field.validity?.[index] === 0 || !Number.isFinite(first) || !Number.isFinite(second)) {
        return [NaN, NaN];
      }
      result[0] += rowWeight * columnWeight * first;
      result[1] += rowWeight * columnWeight * second;
    }
  }
  return result;
}

export function differenceVelocity(field: OracleField, x: number, y: number): number[] {
  const step = 1 / 512;
  const west = interpolateVelocity(field, x - step, y);
  const east = interpolateVelocity(field, x + step, y);
  const south = interpolateVelocity(field, x, y - step);
  const north = interpolateVelocity(field, x, y + step);
  return [
    (east[0] - west[0]) / (2 * step),
    (east[1] - west[1]) / (2 * step),
    (north[0] - south[0]) / (2 * step),
    (north[1] - south[1]) / (2 * step)
  ];
}

type FieldShape = Omit<OracleField, 'velocities' | 'validity'>;

function buildField(shape: FieldShape, velocity: (x: number, y: number) => Pair): OracleField {
  const {width, height, extent} = shape;
  const [originX, originY, cellWidth, cellHeight] = extent;
  const velocities = new Float32Array(2 * width * height);
  for (let index = 0; index < width * height; index++) {
    velocities.set(
      velocity(
        originX + ((index % width) + 0.5) * cellWidth,
        originY + (Math.floor(index / width) + 0.5) * cellHeight
      ),
      2 * index
    );
  }
  return {...shape, velocities};
}

export const SIGNED_FIELD = buildField({width: 3, height: 2, extent: [10, 20, 2, -4]}, (x, y) => [
  1 + 2 * (x - 11) - 3 * (y - 18),
  -2 - 1.5 * (x - 11) + 0.5 * (y - 18)
]);

export const AFFINE_FIELD = buildField({width: 4, height: 4, extent: [0, 4, 1, -1]}, (x, y) => [
  2 * x - 3 * y + 1,
  x + 4 * y - 2
]);

export const PRODUCT_FIELD = buildField({width: 2, height: 2, extent: [0, 0, 1, 1]}, (x, y) => [
  (x - 0.5) * (y - 0.5),
  0
]);

export const FIT_POSITIONS = Float32Array.of(1.25, 2.5, 1.75, 1.25);
export const FIT_DIRECTIONS = Float32Array.of(0.5, -0.25, -0.25, 0.5);

export function predictVelocities(
  field: OracleField,
  positions: ArrayLike<number>,
  directions: ArrayLike<number>,
  parameter: number
): number[] {
  const result: number[] = [];
  for (let word = 0; word < positions.length; word += 2) {
    result.push(
      ...interpolateVelocity(
        field,
        positions[word] + parameter * directions[word],
        positions[word + 1] + parameter * directions[word + 1]
      )
    );
  }
  return result;
}

export function computeVectorLoss(
  predicted: ArrayLike<number>,
  observed: ArrayLike<number>
): number {
  let squareSum = 0;
  for (let word = 0; word < predicted.length; word++) {
    squareSum += (predicted[word] - observed[word]) ** 2;
  }
  return squareSum / predicted.length;
}

/** Independent single-parameter normal equation for an unsaturated affine fixture. */
export function fitAffineLag(
  observed: ArrayLike<number>,
  minimumParameter: number,
  maximumParameter: number
): number {
  const intercepts = predictVelocities(AFFINE_FIELD, FIT_POSITIONS, FIT_DIRECTIONS, 0);
  const slopes = [1.75, -0.5, -2, 1.75];
  let numerator = 0;
  let denominator = 0;
  for (const [word, slope] of slopes.entries()) {
    numerator += (observed[word] - intercepts[word]) * slope;
    denominator += slope * slope;
  }
  return Math.min(Math.max(numerator / denominator, minimumParameter), maximumParameter);
}
