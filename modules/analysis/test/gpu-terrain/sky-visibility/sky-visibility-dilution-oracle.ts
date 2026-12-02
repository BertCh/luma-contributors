// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type SatelliteDirection = readonly [azimuthDegrees: number, elevationDegrees: number];

type ReferenceCell = {
  visibleCount: number;
  dilution: readonly number[] | null;
  reason: 'available' | 'insufficient' | 'singular' | 'incomplete';
};

const RADIANS_PER_DEGREE = Math.PI / 180;

/**
 * Float64 reference. Factors the rectangular design matrix by modified Gram-Schmidt and obtains
 * the variances from row norms of R^-1. The GPU uses principal cofactors of the normal matrix.
 */
function solveDilution(rows: readonly number[][]): readonly number[] | null {
  const basis: number[][] = [];
  const upper = Array.from({length: 4}, () => Array<number>(4).fill(0));
  for (let column = 0; column < 4; column++) {
    const residual = rows.map(row => row[column]);
    for (let prior = 0; prior < column; prior++) {
      const projection = residual.reduce((sum, value, row) => sum + value * basis[prior][row], 0);
      upper[prior][column] = projection;
      for (let row = 0; row < residual.length; row++) {
        residual[row] -= projection * basis[prior][row];
      }
    }
    const length = Math.hypot(...residual);
    if (length < 1e-12) return null;
    upper[column][column] = length;
    basis.push(residual.map(value => value / length));
  }

  const variances = [0, 0, 0, 0];
  for (let column = 0; column < 4; column++) {
    const inverseColumn = [0, 0, 0, 0];
    for (let row = column; row >= 0; row--) {
      let residual = Number(row === column);
      for (let inner = row + 1; inner <= column; inner++) {
        residual -= upper[row][inner] * inverseColumn[inner];
      }
      inverseColumn[row] = residual / upper[row][row];
      variances[row] += inverseColumn[row] ** 2;
    }
  }
  const horizontal = variances[0] + variances[1];
  const position = horizontal + variances[2];
  const geometric = position + variances[3];
  // Every row has unit spatial length and a unit clock term, so trace(G^T G) = 2N.
  if (2 * rows.length * geometric > 10_000) return null;
  return [
    Math.sqrt(geometric),
    Math.sqrt(position),
    Math.sqrt(horizontal),
    Math.sqrt(variances[2])
  ];
}

/** An omitted horizon represents open sky; optional validity applies to the entire cell. */
export function referenceSkyVisibility(
  directions: readonly SatelliteDirection[],
  elevationMask: number,
  horizon?: ArrayLike<number>,
  cellValid = true
): ReferenceCell {
  const incomplete: ReferenceCell = {visibleCount: 0, dilution: null, reason: 'incomplete'};
  if (!cellValid || !Number.isFinite(elevationMask) || elevationMask < 0 || elevationMask > 90) {
    return incomplete;
  }
  const rows: number[][] = [];
  for (const [azimuth, elevation] of directions) {
    if (
      !Number.isFinite(azimuth) ||
      azimuth < 0 ||
      azimuth > 360 ||
      !Number.isFinite(elevation) ||
      elevation < -90 ||
      elevation > 90
    ) {
      return incomplete;
    }
    if (elevation < elevationMask) continue;
    if (horizon) {
      const sector = Math.round((azimuth / 360) * horizon.length) % horizon.length;
      const obstruction = horizon[sector];
      if (!Number.isFinite(obstruction) || obstruction < -90 || obstruction > 90) return incomplete;
      if (elevation < obstruction) continue;
    }
    const altitudeRadians = elevation * RADIANS_PER_DEGREE;
    const bearingRadians = azimuth * RADIANS_PER_DEGREE;
    rows.push([
      Math.cos(altitudeRadians) * Math.sin(bearingRadians),
      Math.cos(altitudeRadians) * Math.cos(bearingRadians),
      Math.sin(altitudeRadians),
      1
    ]);
  }
  const visibleCount = rows.length;
  if (visibleCount < 4) return {visibleCount, dilution: null, reason: 'insufficient'};
  const dilution = solveDilution(rows);
  return {visibleCount, dilution, reason: dilution ? 'available' : 'singular'};
}
