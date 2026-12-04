// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const RASTER_GCP_WARP_ID = 'raster-gcp-warp';

/** An affine needs a constant and two independent image axes. */
const MINIMUM_CONTROL_POINT_COUNT = 3;
/** Relative rank floor for the centered design directions and the fitted transform. */
const RASTER_GCP_RANK_TOLERANCE = 1e-12;
/** The slope rescaling divides by these spans in float64. Require normal rather than subnormal spans. */
const MINIMUM_IMAGE_AXIS_SPAN = 2 ** -1022;
/** An origin rounded by this much can change nearest sampling by at least one pixel. */
const MAXIMUM_ORIGIN_SHIFT_PIXELS = 0.5;

type CoordinatePair = readonly [number, number];

/** An image coordinate paired with a ground coordinate in one planar coordinate system. */
export type RasterGroundControlPoint = {
  /** [column, row] in source affine coordinates, with fractional locations allowed. */
  image: CoordinatePair;
  /** [x, y] in destination-grid world units and axis order. */
  ground: CoordinatePair;
};

/** Float64 fit diagnostics in the order of the supplied controls. */
export type RasterGCPWarpFit = {
  /** Source image to ground affine in raster metadata order [a, b, c, d, e, f]. */
  readonly affine: GPURasterMetadata['affine'];
  /** Fitted minus supplied [x, y] for each control, in ground units. */
  readonly residuals: readonly CoordinatePair[];
  /** Square root of the mean squared Euclidean residual, in ground units. */
  readonly rootMeanSquareError: number;
};

function centerAxis(values: number[]): {mean: number; scale: number} {
  const scale = values.reduce((maximum, value) => Math.max(maximum, Math.abs(value)), 0) || 1;
  const normalizedMean = values.reduce((sum, value) => sum + value / scale, 0) / values.length;
  for (let index = 0; index < values.length; index++) {
    values[index] = values[index] / scale - normalizedMean;
  }
  return {mean: normalizedMean * scale, scale};
}

function innerProduct(first: readonly number[], second: readonly number[]): number {
  return first.reduce((sum, value, index) => sum + value * second[index], 0);
}

/**
 * Fits an unweighted order-one image-to-ground polynomial on the host. Coordinates are centered
 * in float64 and the two centered image columns are orthogonalized before fitting. Throws on
 * image design rank loss, a singular fitted ground transform, or nonfinite input or results.
 * Nonzero image spans from the first control must be at least 2^-1022. The absolute affine
 * origin must round to within half a source pixel along each image axis.
 * For an area grid the first pixel center is (0.5, 0.5); for a point grid it is (0, 0).
 */
export function fitRasterGroundControlPoints(
  controlPoints: readonly RasterGroundControlPoint[],
  id: string = RASTER_GCP_WARP_ID
): RasterGCPWarpFit {
  const pointCount = controlPoints?.length ?? 0;
  validateCapacity(id, 'controlPoints.length', pointCount, MINIMUM_CONTROL_POINT_COUNT);
  const imageColumns: number[] = [];
  const imageRows: number[] = [];
  const groundFirst: number[] = [];
  const groundSecond: number[] = [];
  let anchor: readonly [number, number, number, number] = [0, 0, 0, 0];

  for (let index = 0; index < pointCount; index++) {
    const control = controlPoints[index];
    const image = control?.image;
    const ground = control?.ground;
    validateRequirement(
      id,
      image?.length === 2 && Number.isFinite(image[0]) && Number.isFinite(image[1]),
      `controlPoints[${index}].image must contain two finite column and row coordinates`
    );
    validateRequirement(
      id,
      ground?.length === 2 && Number.isFinite(ground[0]) && Number.isFinite(ground[1]),
      `controlPoints[${index}].ground must contain two finite x and y coordinates`
    );
    const coordinates = [image[0], image[1], ground[0], ground[1]] as const;
    if (index === 0) anchor = coordinates;
    const column = coordinates[0] - anchor[0];
    const row = coordinates[1] - anchor[1];
    const first = coordinates[2] - anchor[2];
    const second = coordinates[3] - anchor[3];
    validateRequirement(
      id,
      Number.isFinite(column) &&
        Number.isFinite(row) &&
        Number.isFinite(first) &&
        Number.isFinite(second),
      `controlPoints[${index}] must have finite coordinate differences from controlPoints[0]`
    );
    imageColumns.push(column);
    imageRows.push(row);
    groundFirst.push(first);
    groundSecond.push(second);
  }

  const columnAxis = centerAxis(imageColumns);
  const rowAxis = centerAxis(imageRows);
  const firstAxis = centerAxis(groundFirst);
  const secondAxis = centerAxis(groundSecond);
  validateRequirement(
    id,
    columnAxis.scale >= MINIMUM_IMAGE_AXIS_SPAN && rowAxis.scale >= MINIMUM_IMAGE_AXIS_SPAN,
    'controlPoints.image nonzero axis spans from the first control must be at least 2^-1022'
  );

  // QR on the centered two-column system. Explicitly subtracting the projected row column
  // avoids obtaining its squared norm by differencing two nearly equal normal-equation terms.
  const columnSquare = innerProduct(imageColumns, imageColumns);
  const rowSquare = innerProduct(imageRows, imageRows);
  let rowProjection = innerProduct(imageColumns, imageRows) / columnSquare;
  const perpendicularRows = imageRows.map(
    (row, index) => row - rowProjection * imageColumns[index]
  );
  const correction = innerProduct(imageColumns, perpendicularRows) / columnSquare;
  rowProjection += correction;
  for (let index = 0; index < pointCount; index++) {
    perpendicularRows[index] -= correction * imageColumns[index];
  }
  const perpendicularSquare = innerProduct(perpendicularRows, perpendicularRows);
  validateRequirement(
    id,
    columnSquare > 0 &&
      rowSquare > 0 &&
      perpendicularSquare > rowSquare * RASTER_GCP_RANK_TOLERANCE ** 2,
    `controlPoints.image must have design rank 3 (non-collinear, relative rank tolerance ${RASTER_GCP_RANK_TOLERANCE})`
  );

  const firstRowSlope = innerProduct(perpendicularRows, groundFirst) / perpendicularSquare;
  const secondRowSlope = innerProduct(perpendicularRows, groundSecond) / perpendicularSquare;
  const firstColumnSlope =
    innerProduct(imageColumns, groundFirst) / columnSquare - rowProjection * firstRowSlope;
  const secondColumnSlope =
    innerProduct(imageColumns, groundSecond) / columnSquare - rowProjection * secondRowSlope;
  const normalizedDeterminant =
    firstColumnSlope * secondRowSlope - firstRowSlope * secondColumnSlope;
  const largestGroundSingularValue =
    (Math.hypot(firstColumnSlope + secondRowSlope, secondColumnSlope - firstRowSlope) +
      Math.hypot(firstColumnSlope - secondRowSlope, secondColumnSlope + firstRowSlope)) /
    2;
  const smallestGroundSingularValue = Math.abs(normalizedDeterminant) / largestGroundSingularValue;
  // The product of the design's singular values is the area of its two QR columns.
  // Dividing it by the design's Frobenius norm gives a lower bound for the smaller one.
  const designNorm = Math.sqrt(columnSquare + rowSquare);
  const minimumDesignSingularValue = Math.sqrt(columnSquare * perpendicularSquare) / designNorm;
  const observationsNorm = Math.sqrt(
    innerProduct(groundFirst, groundFirst) + innerProduct(groundSecond, groundSecond)
  );
  // Account for roundoff of the reductions even when one row of the true fit is zero.
  // The factor of 16 allows for centering, orthogonalization and both back substitutions.
  const solveError =
    (16 *
      pointCount *
      Number.EPSILON *
      (observationsNorm + designNorm * largestGroundSingularValue)) /
    minimumDesignSingularValue;
  validateRequirement(
    id,
    smallestGroundSingularValue >
      Math.max(RASTER_GCP_RANK_TOLERANCE * largestGroundSingularValue, solveError),
    `controlPoints.ground must yield a transform of rank 2 (relative rank tolerance ${RASTER_GCP_RANK_TOLERANCE} and float64 solve-error floor)`
  );

  const columnToFirst = (firstColumnSlope / columnAxis.scale) * firstAxis.scale;
  const rowToFirst = (firstRowSlope / rowAxis.scale) * firstAxis.scale;
  const columnToSecond = (secondColumnSlope / columnAxis.scale) * secondAxis.scale;
  const rowToSecond = (secondRowSlope / rowAxis.scale) * secondAxis.scale;
  const meanColumn = anchor[0] + columnAxis.mean;
  const meanRow = anchor[1] + rowAxis.mean;
  const firstOriginOffset = firstAxis.mean - columnToFirst * meanColumn - rowToFirst * meanRow;
  const secondOriginOffset = secondAxis.mean - columnToSecond * meanColumn - rowToSecond * meanRow;
  const affine = Object.freeze([
    columnToFirst,
    rowToFirst,
    anchor[2] + firstOriginOffset,
    columnToSecond,
    rowToSecond,
    anchor[3] + secondOriginOffset
  ] as const);
  const determinant = columnToFirst * rowToSecond - rowToFirst * columnToSecond;
  validateRequirement(
    id,
    affine.every(Number.isFinite) && Number.isFinite(determinant) && determinant !== 0,
    'controlPoints must yield six finite affine coefficients and a finite nonzero determinant'
  );
  const firstOriginError = affine[2] - anchor[2] - firstOriginOffset;
  const secondOriginError = affine[5] - anchor[3] - secondOriginOffset;
  const columnShift =
    (rowToSecond * firstOriginError - rowToFirst * secondOriginError) / determinant;
  const rowShift =
    (columnToFirst * secondOriginError - columnToSecond * firstOriginError) / determinant;
  validateRequirement(
    id,
    Math.max(Math.abs(columnShift), Math.abs(rowShift)) < MAXIMUM_ORIGIN_SHIFT_PIXELS,
    'controlPoints must yield an absolute affine origin that rounds within half a source pixel on each axis'
  );

  const residuals = imageColumns.map((column, index) => {
    const row = imageRows[index];
    return Object.freeze([
      (firstColumnSlope * column + firstRowSlope * row - groundFirst[index]) * firstAxis.scale +
        firstOriginError,
      (secondColumnSlope * column + secondRowSlope * row - groundSecond[index]) * secondAxis.scale +
        secondOriginError
    ] as const);
  });
  const residualScale =
    residuals.reduce(
      (maximum, [first, second]) => Math.max(maximum, Math.abs(first), Math.abs(second)),
      0
    ) || 1;
  const squaredError = residuals.reduce(
    (sum, [first, second]) => sum + (first / residualScale) ** 2 + (second / residualScale) ** 2,
    0
  );
  const rootMeanSquareError = Math.sqrt(squaredError / pointCount) * residualScale;
  validateRequirement(
    id,
    Number.isFinite(rootMeanSquareError),
    'controlPoints must yield finite residuals and rootMeanSquareError'
  );
  return Object.freeze({affine, residuals: Object.freeze(residuals), rootMeanSquareError});
}
