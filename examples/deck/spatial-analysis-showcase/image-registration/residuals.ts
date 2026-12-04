// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ImageRegistrationResult} from './registration-graph';
import type {PixelPoint, RegistrationControlPoint} from './registration-inputs';

export function getRegistrationResiduals(
  result: Omit<ImageRegistrationResult, 'nodeOrder'>,
  controlPoints: readonly RegistrationControlPoint[] = []
) {
  const {affine, first, second, matches, inlierRadius} = result;
  const fitAvailable = affine.validity !== 0 && affine.coefficients.every(Number.isFinite);
  function measure(point: PixelPoint, observed: PixelPoint) {
    if (!fitAvailable) return undefined;
    const [column, row] = point;
    const [columnScale, columnShear, columnTranslation, rowShear, rowScale, rowTranslation] =
      affine.coefficients;
    const recovered: PixelPoint = [
      columnScale * column + columnShear * row + columnTranslation,
      rowShear * column + rowScale * row + rowTranslation
    ];
    const distance = Math.hypot(recovered[0] - observed[0], recovered[1] - observed[1]);
    return {recovered, distance};
  }

  const matchedFirst = new Set(matches.leftRows);
  const matchedSecond = new Set(matches.rightRows);
  const pairs = Array.from(matches.leftRows, (leftRow, index) => {
    const rightRow = matches.rightRows[index];
    const source = getPoint(first.coordinates, leftRow);
    const observed = getPoint(second.coordinates, rightRow);
    const residual = measure(source, observed);
    const classification = residual
      ? residual.distance <= inlierRadius
        ? 'Host inlier'
        : 'Host outlier'
      : 'Fit unavailable';
    return {
      leftRow,
      rightRow,
      source,
      observed,
      score: matches.scores[index],
      residual,
      classification
    };
  });
  const unmatched = [
    ...getUnmatched('First', first, matchedFirst, matches.status.complete !== 0),
    ...getUnmatched('Second', second, matchedSecond, matches.status.complete !== 0)
  ];
  const controls = controlPoints.map(point => ({
    ...point,
    residual: measure(point.first, point.second)
  }));
  return {pairs, unmatched, controls};
}

function getPoint(coordinates: Float32Array, row: number): PixelPoint {
  return [coordinates[row * 2], coordinates[row * 2 + 1]];
}

function getUnmatched(
  image: 'First' | 'Second',
  features: ImageRegistrationResult['first'],
  matched: ReadonlySet<number>,
  complete: boolean
) {
  const rows = [];
  for (let row = 0; row < features.validity.length; row++) {
    if (!matched.has(row)) {
      const classification = features.validity[row]
        ? complete
          ? 'Unmatched'
          : 'Match unavailable'
        : 'Invalid feature';
      rows.push({
        image,
        row,
        point: getPoint(features.coordinates, row),
        classification
      });
    }
  }
  return rows;
}
