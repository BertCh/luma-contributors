// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type KrigingReferencePoint = readonly [number, number];
export type KrigingReferenceObservation = readonly [
  value: number,
  observationErrorVariance: number
];

type DenseKrigingInput = {
  positions: readonly KrigingReferencePoint[];
  observations: readonly KrigingReferenceObservation[];
  queries: readonly KrigingReferencePoint[];
  mask?: readonly number[];
  range: number;
  sill: number;
  nugget: number;
  mean: number;
};

/** Float64 dense Cholesky oracle. It evaluates every training and prediction pair. */
export function predictDenseSphericalKriging(input: DenseKrigingInput): number[] {
  const {positions, observations, queries, mask, range, sill, nugget, mean} = input;
  const rows = positions.flatMap(([x, y], row) => {
    const [value, observationErrorVariance] = observations[row];
    return (mask === undefined || mask[row] !== 0) &&
      [x, y, value, observationErrorVariance].every(Number.isFinite) &&
      observationErrorVariance >= 0
      ? [row]
      : [];
  });
  const count = rows.length;
  if (count === 0) return queries.map(() => NaN);
  function covariance(first: KrigingReferencePoint, second: KrigingReferencePoint): number {
    const x = first[0] - second[0];
    const y = first[1] - second[1];
    const scaled = Math.hypot(x, y) / range;
    if (scaled >= 1) return 0;
    // Use the expanded geostatistical correlation polynomial, independently of the GPU's factorization.
    return sill * (1 - (3 * scaled) / 2 + scaled ** 3 / 2) + (x === 0 && y === 0 ? nugget : 0);
  }

  const matrix = rows.map(row =>
    Float64Array.from(
      rows,
      column =>
        covariance(positions[row], positions[column]) + (row === column ? observations[row][1] : 0)
    )
  );
  const lower = rows.map(() => new Float64Array(count));
  for (let row = 0; row < count; row++) {
    for (let column = 0; column <= row; column++) {
      let value = matrix[row][column];
      for (let inner = 0; inner < column; inner++)
        value -= lower[row][inner] * lower[column][inner];
      if (row === column && !(value > 0))
        throw new Error('Dense oracle requires a positive-definite system');
      lower[row][column] = row === column ? Math.sqrt(value) : value / lower[column][column];
    }
  }
  const intermediate = new Float64Array(count);
  for (let row = 0; row < count; row++) {
    let value = observations[rows[row]][0] - mean;
    for (let column = 0; column < row; column++) value -= lower[row][column] * intermediate[column];
    intermediate[row] = value / lower[row][row];
  }
  const coefficients = new Float64Array(count);
  for (let row = count - 1; row >= 0; row--) {
    let value = intermediate[row];
    for (let column = row + 1; column < count; column++)
      value -= lower[column][row] * coefficients[column];
    coefficients[row] = value / lower[row][row];
  }
  return queries.map(query => {
    if (!query.every(Number.isFinite)) return NaN;
    return rows.reduce(
      (prediction, row, index) =>
        prediction + covariance(query, positions[row]) * coefficients[index],
      mean
    );
  });
}
