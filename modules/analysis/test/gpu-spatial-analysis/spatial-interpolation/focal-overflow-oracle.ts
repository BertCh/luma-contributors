// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const FLOAT32_SIGN_BIT = 0x80000000;
const FLOAT32_INFINITY_WORD = 0x7f800000;

function getMagnitudeUnits(word: number): bigint {
  const exponent = word >>> 23;
  const fraction = BigInt(word & 0x7fffff);
  if (exponent === 0) {
    return fraction;
  }
  // Count units of 2^-149. Treat the infinity encoding as the next binade's
  // endpoint for midpoint comparisons, so ties at the overflow boundary round up.
  return (0x800000n + fraction) << BigInt(exponent - 1);
}

function roundRatioToFloat32Word(total: bigint, count: number): number {
  const magnitude = total < 0n ? -total : total;
  const divisor = BigInt(count);
  let lowerWord = 0;
  let upperWord = FLOAT32_INFINITY_WORD;
  // Find adjacent encodings, then compare the exact rational value to their midpoint.
  while (upperWord - lowerWord > 1) {
    const middleWord = Math.floor((upperWord + lowerWord) / 2);
    if (divisor * getMagnitudeUnits(middleWord) <= magnitude) {
      lowerWord = middleWord;
    } else {
      upperWord = middleWord;
    }
  }
  const twiceMidpoint = divisor * (getMagnitudeUnits(lowerWord) + getMagnitudeUnits(upperWord));
  const twiceMagnitude = 2n * magnitude;
  const roundUp =
    twiceMagnitude > twiceMidpoint || (twiceMagnitude === twiceMidpoint && lowerWord % 2 !== 0);
  return (total < 0n ? FLOAT32_SIGN_BIT : 0) + (roundUp ? upperWord : lowerWord);
}

/** Exact sum and mean of one already-selected window, from the represented float32 inputs. */
export function getExactFocalMoments(values: Float32Array): {
  count: number;
  sumWord: number;
  meanWord: number;
} {
  const words = new Uint32Array(values.buffer, values.byteOffset, values.length);
  let total = 0n;
  let count = 0;
  for (const word of words) {
    const magnitudeWord = word & 0x7fffffff;
    if (magnitudeWord >= FLOAT32_INFINITY_WORD) {
      continue;
    }
    const magnitude = getMagnitudeUnits(magnitudeWord);
    total += word >= FLOAT32_SIGN_BIT ? -magnitude : magnitude;
    count++;
  }
  if (count === 0) {
    return {count, sumWord: 0x7fc00000, meanWord: 0x7fc00000};
  }
  return {
    count,
    sumWord: roundRatioToFloat32Word(total, 1),
    meanWord: roundRatioToFloat32Word(total, count)
  };
}

const OVERFLOW_TERM = 2 ** 127;
const CANCELLING_TERM = OVERFLOW_TERM - 2 ** 103;
const RESIDUAL = 2 ** -80;
const MAXIMUM_FLOAT32 = OVERFLOW_TERM * 2 - 2 ** 104;

/** Four positions in the roadmap sequence, plus independent overflow and rounding controls. */
export const FOCAL_OVERFLOW_CASES = [
  ...[0, 3, 5, 7].map(position => {
    const values = [
      OVERFLOW_TERM,
      OVERFLOW_TERM,
      -OVERFLOW_TERM,
      -OVERFLOW_TERM,
      CANCELLING_TERM,
      -CANCELLING_TERM / 2,
      -CANCELLING_TERM / 2
    ];
    values.splice(position, 0, RESIDUAL);
    return {
      label: `roadmap residual at position ${position}`,
      values,
      sumWord: 0x17800000,
      meanWord: 0x16000000
    };
  }),
  {
    label: 'negative residual between cancelling terms',
    values: [OVERFLOW_TERM, OVERFLOW_TERM, -RESIDUAL, -OVERFLOW_TERM, -OVERFLOW_TERM],
    sumWord: 0x97800000,
    meanWord: 0x964ccccd
  },
  {
    label: 'residual at the old scaling cutoff',
    values: [
      OVERFLOW_TERM,
      OVERFLOW_TERM,
      -OVERFLOW_TERM,
      -OVERFLOW_TERM,
      CANCELLING_TERM,
      2 ** 74,
      -CANCELLING_TERM / 2,
      -CANCELLING_TERM / 2
    ],
    sumWord: 0x64800000,
    meanWord: 0x63000000
  },
  {
    label: 'residual below the old small-term correction word',
    values: [
      OVERFLOW_TERM,
      OVERFLOW_TERM,
      -OVERFLOW_TERM,
      -OVERFLOW_TERM,
      2 ** 70,
      1,
      RESIDUAL,
      -1,
      -(2 ** 70)
    ],
    sumWord: 0x17800000,
    meanWord: 0x15e38e39
  },
  {
    label: 'exact addition above the finite endpoint that can round down',
    values: [MAXIMUM_FLOAT32, 2 ** 102, -MAXIMUM_FLOAT32],
    sumWord: 0x72800000,
    meanWord: 0x71aaaaab
  },
  {
    label: 'subnormal replay words from normal operands',
    values: [
      OVERFLOW_TERM,
      OVERFLOW_TERM,
      -OVERFLOW_TERM,
      -OVERFLOW_TERM,
      2 ** -126,
      -(2 ** -126 + 9 * 2 ** -149)
    ],
    sumWord: 0x80000009,
    meanWord: 0x80000002
  },
  {
    label: 'exact mean halfway with an even lower word',
    values: [OVERFLOW_TERM, OVERFLOW_TERM, -OVERFLOW_TERM, -OVERFLOW_TERM, 6, 6 * 2 ** -24],
    sumWord: 0x40c00001,
    meanWord: 0x3f800000
  },
  {
    label: 'mean just above halfway',
    values: [
      OVERFLOW_TERM,
      OVERFLOW_TERM,
      -OVERFLOW_TERM,
      -OVERFLOW_TERM,
      7,
      7 * 2 ** -24,
      RESIDUAL
    ],
    sumWord: 0x40e00001,
    meanWord: 0x3f800001
  },
  {
    label: 'negative sum outside float32 range with a finite mean',
    values: [-OVERFLOW_TERM, -OVERFLOW_TERM],
    sumWord: 0xff800000,
    meanWord: 0xff000000
  }
];
