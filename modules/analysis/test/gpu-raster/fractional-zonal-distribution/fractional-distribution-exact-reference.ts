// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const BALANCED_VALUE = 2 ** -60;

export function createBalancedStripeFixture() {
  const width = 256;
  const height = 66;
  const values = Array.from({length: width * height}, (_, cell) =>
    cell < (height / 2) * width ? -1 : 1
  );
  const weights = Array.from({length: width * height}, (_, cell) =>
    cell < width || cell >= (height - 1) * width ? 1 : 2 ** -24
  );
  return {width, height, values, weights};
}

export const FRACTIONAL_CENTERED_VARIANCE_LIMIT_CASE = {
  values: [-1, -1 + 2 ** -23, 1, 1 + 2 ** -23],
  weights: [2 ** -120, 2 ** -120, 1, 1]
};

export const FRACTIONAL_FIRST_MOMENT_CASES = [
  {
    name: 'negative anchor, dominant zero',
    values: [-(2 ** -40), 0],
    weights: [2 ** -120, 2 ** -90]
  },
  {
    // The dominant weighted offset is 2^-152, below even the float32 subnormal range.
    name: 'centered product rounds to zero while the mean remains representable',
    values: [-(2 ** -52), 0],
    weights: [2 ** -120, 2 ** -100]
  },
  {
    name: 'zero anchor, tiny positive observation',
    values: [0, 2 ** -40],
    weights: [2 ** -90, 2 ** -120]
  },
  {
    name: 'exactly balanced with underflowing products',
    values: [-BALANCED_VALUE, -BALANCED_VALUE, BALANCED_VALUE, BALANCED_VALUE],
    weights: Array<number>(4).fill(2 ** -100)
  },
  {
    name: 'mean lost to anchor cancellation',
    values: [-(2 ** -10), 0, 2 ** -40, 2 ** -10],
    weights: [1, 2 ** -120, 1, 1]
  },
  {
    name: 'tiny observation rounded out by centring',
    values: [-256, -256 + 2 ** -16, 2 ** -122, 256 - 2 ** -16, 256],
    weights: [2 ** -36, 2 ** -120, 2 ** -36, 2 ** -120, 2 ** -36]
  },
  {
    name: 'mean rounds to anchor but variance uses the centered offset',
    values: [1, 1 + 2 ** -23],
    weights: [2 ** -120, 2 ** -120]
  },
  ...[25, 54].map(exponent => {
    const value = 2 ** -exponent;
    return {
      name: `centered observations lose their residuals at 2^-${exponent}`,
      values: [-1, -value, value, 1],
      weights: [value ** 2, 1, 1, value ** 2]
    };
  })
];

export function getFloat32Word(value: number): number {
  return new Uint32Array(Float32Array.of(value).buffer)[0];
}

function getFloat32AtWord(word: number): number {
  return new Float32Array(Uint32Array.of(word).buffer)[0];
}

// Rescaling a binary32 by a power of two is exact in binary64. All fixture values are
// integral in these units, so BigInt captures their complete binary-rational values.
function getFloat32Units(value: number): bigint {
  return BigInt(Math.fround(value) * 2 ** 149);
}

function roundBinaryRational(numerator: bigint, denominator: bigint, exponent: -149 | -298) {
  if (numerator === 0n) return 0;
  const negative = numerator < 0n;
  const magnitude = negative ? -numerator : numerator;
  let word = getFloat32Word((Number(magnitude) / Number(denominator)) * 2 ** exponent);
  // The double approximation locates an adjacent float32. Compare the exact fraction
  // with their midpoint to disambiguate the result, including halfway cases.
  const divisor = denominator << BigInt(-149 - exponent);
  const candidate = getFloat32Units(getFloat32AtWord(word)) * divisor;
  if (magnitude !== candidate) {
    const adjacent = magnitude < candidate ? word - 1 : word + 1;
    const otherCandidate = getFloat32Units(getFloat32AtWord(adjacent)) * divisor;
    const firstError = magnitude > candidate ? magnitude - candidate : candidate - magnitude;
    const secondError =
      magnitude > otherCandidate ? magnitude - otherCandidate : otherCandidate - magnitude;
    if (secondError < firstError || (secondError === firstError && (word & 1) !== 0)) {
      word = adjacent;
    }
  }
  return getFloat32AtWord(word + (negative ? 0x80000000 : 0));
}

/** Independent raw-moment identity for unit coverage with finite values and positive weights. */
export function getExactFractionalDistributionMoments(
  values: readonly number[],
  weights: readonly number[]
) {
  let totalWeight = 0n;
  let squaredWeight = 0n;
  let weightedValue = 0n;
  let weightedSquare = 0n;
  for (const [index, value] of values.entries()) {
    const valueUnits = getFloat32Units(value);
    const weightUnits = getFloat32Units(weights[index]);
    totalWeight += weightUnits;
    squaredWeight += weightUnits ** 2n;
    weightedValue += weightUnits * valueUnits;
    weightedSquare += weightUnits * valueUnits ** 2n;
  }
  const squaredTotalWeight = totalWeight ** 2n;
  const varianceNumerator = weightedSquare * totalWeight - weightedValue ** 2n;
  return {
    mean: roundBinaryRational(weightedValue, totalWeight, -149),
    populationVariance: roundBinaryRational(varianceNumerator, squaredTotalWeight, -298),
    sampleVariance: roundBinaryRational(varianceNumerator, squaredTotalWeight - squaredWeight, -298)
  };
}

/** An explicit sort of the usable observations, independent of any rounded cumulative weight. */
export function getSortedFractionalEndpoints(values: Float32Array, weights: Float32Array) {
  const sorted = Array.from(values)
    .filter((value, index) => Number.isFinite(value) && weights[index] > 0)
    .sort((first, second) => first - second);
  return [sorted[0], sorted[sorted.length - 1]];
}
