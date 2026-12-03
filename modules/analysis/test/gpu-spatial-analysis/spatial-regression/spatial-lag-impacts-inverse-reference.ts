// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export function createLagImpactRingInputs(
  rowCount: number,
  maximumPower: number,
  rho: number,
  coefficient: number,
  infinityNorm = 1
) {
  return {
    options: {
      coefficientStride: 2,
      rhoIndex: 3,
      predictorCount: 2,
      rowCount,
      maximumPower
    },
    input: {
      coefficients: Float32Array.of(99, 99, coefficient, 99, -coefficient, 99, rho),
      powerTraces: Float32Array.from({length: maximumPower}, (_, power) =>
        (power + 1) % rowCount === 0 ? rowCount : 0
      ),
      powerSums: new Float32Array(maximumPower).fill(rowCount),
      infinityNorm: Float32Array.of(infinityNorm),
      status: Uint32Array.of(0)
    }
  };
}

/** Float64 partial-pivot Gauss-Jordan inverse, for tests with a small directed ring. */
export function getRingImpactsFromInverse(
  rowCount: number,
  scaledRho: number,
  coefficient: number,
  maximumPower?: number
): number[] {
  const augmented = Array.from({length: rowCount}, (_, row) =>
    Array.from({length: 2 * rowCount}, (_, column) => {
      if (column >= rowCount) return Number(column - rowCount === row);
      return Number(column === row) - scaledRho * Number(column === (row + 1) % rowCount);
    })
  );
  for (let column = 0; column < rowCount; column++) {
    let pivot = column;
    for (let row = column + 1; row < rowCount; row++) {
      if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivot][column])) pivot = row;
    }
    [augmented[column], augmented[pivot]] = [augmented[pivot], augmented[column]];
    const diagonal = augmented[column][column];
    augmented[column] = augmented[column].map(value => value / diagonal);
    for (let row = 0; row < rowCount; row++) {
      if (row === column) continue;
      const factor = augmented[row][column];
      augmented[row] = augmented[row].map((value, entry) => value - factor * augmented[column][entry]);
    }
  }
  // S_Q = (I - (rho W)^(Q+1)) (I - rho W)^-1. Each row of W on the unit ring
  // selects the next row, so the omitted tail correction needs one row rotation.
  const rotation = maximumPower === undefined ? 0 : (maximumPower + 1) % rowCount;
  const tailFactor = maximumPower === undefined ? 0 : scaledRho ** (maximumPower + 1);
  let diagonal = 0;
  let offDiagonal = 0;
  for (let row = 0; row < rowCount; row++) {
    for (let column = 0; column < rowCount; column++) {
      const inverseColumn = column + rowCount;
      const multiplier = augmented[row][inverseColumn] -
        tailFactor * augmented[(row + rotation) % rowCount][inverseColumn];
      if (row === column) {
        diagonal += multiplier;
      } else {
        offDiagonal += multiplier;
      }
    }
  }
  return [diagonal, offDiagonal, diagonal + offDiagonal].map(value => (value / rowCount) * coefficient);
}

export function getLagImpactRingExpected(
  rowCount: number,
  maximumPower: number,
  scaledRho: number,
  coefficient: number,
  inversePower?: number
): Float32Array {
  return Float32Array.from([coefficient, -coefficient].flatMap(value =>
    // For one power the directed ring has zero trace and every row sum is one.
    // Use the exact finite polynomial here because the near-pole inverse would
    // lose digits when removing its long omitted tail.
    maximumPower === 1
      ? [value, value * scaledRho, value * (1 + scaledRho)]
      : getRingImpactsFromInverse(rowCount, scaledRho, value, inversePower)
  ));
}

export const EXTREME_LAG_IMPACT_CASES = [
  {
    name: 'four-node ring near minus one',
    rho: -1 + 2 ** -13,
    coefficient: 1,
    maximumPower: 2,
    inversePower: 2
  },
  {
    name: 'near-minus-one cancellation with large coefficients',
    rho: -1 + 2 ** -13,
    coefficient: 1.125 * 2 ** 125,
    maximumPower: 2,
    inversePower: 2
  },
  {
    name: 'near-minus-one cancellation with a rounded Horner product',
    rowCount: 5,
    rho: -1 + 2 ** -24,
    coefficient: 1,
    maximumPower: 2,
    inversePower: 2
  },
  {
    name: 'near-minus-one total with an inexact scaled rho',
    infinityNorm: 3,
    rho: -11184809 * 2 ** -25,
    coefficient: 1,
    maximumPower: 1
  },
  {
    name: 'two-power polynomial above unit magnitude',
    rho: -1 - 2 ** -13,
    rhoBound: 2,
    coefficient: 1,
    maximumPower: 2,
    inversePower: 2
  },
  {
    name: 'finite total despite an overflowing numerator',
    rho: 0.625,
    coefficient: 1.125 * 2 ** 125,
    maximumPower: 64
  },
  {
    name: 'finite indirect despite both full impacts overflowing',
    rho: 0.5,
    coefficient: Math.fround(3.4028234663852886e38),
    maximumPower: 64
  }
];
