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
      augmented[row] = augmented[row].map(
        (value, entry) => value - factor * augmented[column][entry]
      );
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
      const multiplier =
        augmented[row][inverseColumn] -
        tailFactor * augmented[(row + rotation) % rowCount][inverseColumn];
      if (row === column) {
        diagonal += multiplier;
      } else {
        offDiagonal += multiplier;
      }
    }
  }
  return [diagonal, offDiagonal, diagonal + offDiagonal].map(
    value => (value / rowCount) * coefficient
  );
}

export function getLagImpactRingExpected(
  rowCount: number,
  maximumPower: number,
  scaledRho: number,
  coefficient: number,
  inversePower?: number
): Float32Array {
  return Float32Array.from(
    [coefficient, -coefficient].flatMap(value =>
      // For one power the directed ring has zero trace and every row sum is one.
      // Use the exact finite polynomial here because the near-pole inverse would
      // lose digits when removing its long omitted tail.
      maximumPower === 1
        ? [value, value * scaledRho, value * (1 + scaledRho)]
        : getRingImpactsFromInverse(rowCount, scaledRho, value, inversePower)
    )
  );
}

const MAXIMUM_FLOAT32 = (1 - 2 ** -24) * 2 ** 128;

const identicalMoments = createLagImpactRingInputs(4, 1, 0.5, MAXIMUM_FLOAT32);
// An all-ones Hutchinson probe can give the first-power trace the same value as the sum.
identicalMoments.input.powerTraces[0] = 4;

// For the four-power unit ring, only the fourth power contributes to the trace.
// At rho = 17/32, the off-diagonal factor is rho + rho² + rho³ = 31569/32768.
const finiteIndirect = MAXIMUM_FLOAT32 * (31569 / 32768);

function createLagImpactMomentInputs(
  rowCount: number,
  maximumPower: number,
  rho: number,
  coefficient: number,
  trace: number,
  firstSums: readonly number[] = []
) {
  const fixture = createLagImpactRingInputs(rowCount, maximumPower, rho, coefficient);
  fixture.input.powerTraces.fill(trace);
  fixture.input.powerSums.fill(trace);
  fixture.input.powerSums.set(firstSums);
  return fixture;
}

const roundedCancellation = createLagImpactMomentInputs(8, 27, -2, 2 ** 127, 1, [3, 2]);
roundedCancellation.input.powerTraces[0] = 1 - 2 ** -24;

export const LAG_IMPACT_FULL_OVERFLOW_CASES = [
  {
    name: 'identical moments cancel exactly',
    fixture: identicalMoments,
    rhoBound: 1,
    expected: Float32Array.of(Infinity, 0, Infinity, -Infinity, 0, -Infinity),
    relativeTolerance: 0
  },
  {
    // The direct factor is below 2 and the total factor is above 2, so their
    // carried exponents differ even though the indirect impact is finite.
    name: 'different exponents leave a finite difference',
    fixture: createLagImpactRingInputs(4, 4, 17 / 32, MAXIMUM_FLOAT32),
    rhoBound: 1,
    expected: Float32Array.of(
      Infinity,
      finiteIndirect,
      Infinity,
      -Infinity,
      -finiteIndirect,
      -Infinity
    ),
    relativeTolerance: 3e-6
  },
  {
    // The off-diagonal factor at rho = 3/4 is 111/64, above the overflow threshold.
    name: 'the difference overflows with the sign of the full impacts',
    fixture: createLagImpactRingInputs(4, 4, 0.75, MAXIMUM_FLOAT32),
    rhoBound: 1,
    expected: Float32Array.of(Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity),
    relativeTolerance: 0
  },
  {
    // At rho = -3/2 the full factors are 97/16 and 55/16, so their difference is -21/8.
    name: 'the difference overflows with the opposite sign from the full impacts',
    fixture: createLagImpactRingInputs(4, 4, -1.5, MAXIMUM_FLOAT32),
    rhoBound: 2,
    expected: Float32Array.of(Infinity, -Infinity, Infinity, -Infinity, Infinity, -Infinity),
    relativeTolerance: 0
  },
  {
    // Only the first power differs, giving an indirect impact of 8 * beta / 4.
    // Rounding the two full Horner multipliers erases the first-power difference.
    name: 'the independent series certifies overflow after the full multipliers round equal',
    fixture: createLagImpactMomentInputs(4, 10, 8, MAXIMUM_FLOAT32, 2, [3]),
    rhoBound: 9,
    expected: Float32Array.of(Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity),
    relativeTolerance: 0
  },
  {
    // The per-power differences give 2 * (-2) + 1 * (-2)^2 = 0, even though
    // rounding the full multipliers leaves a difference of -8.
    name: 'the independent series certifies exact cancellation across powers',
    fixture: createLagImpactMomentInputs(8, 27, -2, 2 ** 127, 1, [3, 2]),
    rhoBound: 3,
    expected: Float32Array.of(-Infinity, 0, -Infinity, Infinity, 0, Infinity),
    relativeTolerance: 0
  },
  {
    // The first-power coefficient difference rounds to 2, leaving a high word of zero.
    // Its residual gives an indirect impact of -2 * 2^-24 * beta / 8.
    name: 'rounding in the per-power difference rules out exact zero',
    fixture: roundedCancellation,
    rhoBound: 3,
    expected: Float32Array.of(-Infinity, -(2 ** 101), -Infinity, Infinity, 2 ** 101, Infinity),
    relativeTolerance: 3e-6
  }
];

// The identical polynomials give zero indirect impact. Each full multiplier
// is 4 * (2^129 - 1), which overflows float32 during Horner evaluation.
export const LAG_IMPACT_HORNER_OVERFLOW_CASE = {
  fixture: createLagImpactMomentInputs(4, 128, 2, 1, 4),
  rhoBound: 3,
  expected: Float32Array.of(Infinity, 0, Infinity, -Infinity, 0, -Infinity),
  rounded: Float32Array.of(Infinity, NaN, Infinity, -Infinity, NaN, -Infinity)
};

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
