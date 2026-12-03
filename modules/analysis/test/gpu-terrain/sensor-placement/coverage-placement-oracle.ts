// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type CoverageFixture = {
  targetsByCandidate: readonly (readonly number[])[];
  targetCount: number;
  maximumSiteCount: number;
  weights?: ArrayLike<number>;
  fixedSites?: readonly number[];
  costs?: readonly number[];
  costBudget?: number;
  maximumIterations?: number;
};

/** Test-only BigInt sum in units of the smallest float32 subnormal, 2^-149. */
function getExactWeights(targetCount: number, weights?: ArrayLike<number>): bigint[] {
  const values = weights ? Float32Array.from(weights) : new Float32Array(targetCount).fill(1);
  return Array.from(new Uint32Array(values.buffer), bits => {
    const exponent = (bits >>> 23) & 0xff;
    const fraction = bits & 0x7fffff;
    return exponent === 0 ? BigInt(fraction) : BigInt(fraction + 2 ** 23) << BigInt(exponent - 1);
  });
}

/** Round the exact integer to 24 significant bits before converting to Number. */
function roundExactWeight(weight: bigint): number {
  const shift = BigInt(Math.max(0, weight.toString(2).length - 24));
  const scale = 1n << shift;
  const significand = weight / scale;
  const twiceRemainder = 2n * (weight % scale);
  const roundUp = twiceRemainder > scale || (twiceRemainder === scale && significand % 2n !== 0n);
  return Number(significand + BigInt(roundUp)) * 2 ** (Number(shift) - 149);
}

/** Straightforward reference on lists of target identities, independent of the GPU bit operations. */
export function computeGreedyCoverage({
  targetsByCandidate,
  targetCount,
  maximumSiteCount,
  weights,
  fixedSites = [],
  costs,
  costBudget = 0,
  maximumIterations = maximumSiteCount - fixedSites.length
}: CoverageFixture) {
  const coverageCounts = new Array<number>(targetCount).fill(0);
  const chosenSites: number[] = [];
  const marginalGains: number[] = [];
  const exactWeights = getExactWeights(targetCount, weights);
  const selected = new Set(fixedSites);
  const updateCounts = (candidate: number) => {
    for (const targetIndex of targetsByCandidate[candidate]) coverageCounts[targetIndex]++;
  };
  for (const candidate of fixedSites) updateCounts(candidate);
  let remainingBudget = costBudget;
  const choose = () => {
    let bestCandidate = -1;
    let bestGain = 0n;
    let bestCost = 1n;
    for (const [candidate, targets] of targetsByCandidate.entries()) {
      if (selected.has(candidate) || (costs && costs[candidate] > remainingBudget)) continue;
      const gain = targets.reduce(
        (sum, targetIndex) =>
          sum + (coverageCounts[targetIndex] === 0 ? exactWeights[targetIndex] : 0n),
        0n
      );
      const cost = BigInt(costs?.[candidate] ?? 1);
      if (gain * bestCost > bestGain * cost) {
        bestCandidate = candidate;
        bestGain = gain;
        bestCost = cost;
      }
    }
    return {candidate: bestCandidate, gain: bestGain};
  };
  while (selected.size < maximumSiteCount && chosenSites.length < maximumIterations) {
    const {candidate, gain} = choose();
    if (candidate < 0) break;
    selected.add(candidate);
    chosenSites.push(candidate);
    marginalGains.push(roundExactWeight(gain));
    if (costs) remainingBudget -= costs[candidate];
    updateCounts(candidate);
  }
  const coveredWeight = roundExactWeight(
    coverageCounts.reduce(
      (sum, count, targetIndex) => sum + (count > 0 ? exactWeights[targetIndex] : 0n),
      0n
    )
  );
  const iterationLimitReached = Number(selected.size < maximumSiteCount && choose().candidate >= 0);
  return {chosenSites, marginalGains, coveredWeight, coverageCounts, iterationLimitReached};
}

/** Enumerates all feasible subsets. Only used with small case sizes. */
export function computeOptimalCoverage({
  targetsByCandidate,
  targetCount,
  maximumSiteCount,
  weights,
  fixedSites = [],
  costs,
  costBudget = 0
}: CoverageFixture): number {
  const fixed = new Set(fixedSites);
  const exactWeights = getExactWeights(targetCount, weights);
  let maximum = 0n;
  for (let subset = 0; subset < 2 ** targetsByCandidate.length; subset++) {
    const covered = new Set<number>();
    let siteCount = 0;
    let cost = 0;
    for (const [candidate, targets] of targetsByCandidate.entries()) {
      if ((subset & (1 << candidate)) === 0 && !fixed.has(candidate)) continue;
      siteCount++;
      if (!fixed.has(candidate)) cost += costs?.[candidate] ?? 0;
      for (const targetIndex of targets) covered.add(targetIndex);
    }
    if (siteCount > maximumSiteCount || cost > costBudget) continue;
    const weight = Array.from(covered).reduce(
      (sum, targetIndex) => sum + exactWeights[targetIndex],
      0n
    );
    if (weight > maximum) maximum = weight;
  }
  return roundExactWeight(maximum);
}

export function packCandidateMasks(
  targetsByCandidate: CoverageFixture['targetsByCandidate'],
  targetCount: number,
  dirtyPadding = false
): Uint32Array {
  const wordCount = Math.ceil(targetCount / 32);
  const masks = new Uint32Array(wordCount * targetsByCandidate.length);
  for (const [candidate, targets] of targetsByCandidate.entries()) {
    for (const targetIndex of targets) {
      masks[candidate * wordCount + Math.floor(targetIndex / 32)] |= 1 << (targetIndex % 32);
    }
    if (dirtyPadding && targetCount % 32 !== 0) {
      masks[(candidate + 1) * wordCount - 1] |= 0xffffffff << (targetCount % 32);
    }
  }
  return masks;
}

export const NESTED_COVERAGE: CoverageFixture = {
  targetsByCandidate: [[0, 1, 31, 32], [0, 1, 31, 32], [0, 1], [31, 34], []],
  targetCount: 35,
  maximumSiteCount: 5
};

export const FIXED_COVERAGE: CoverageFixture = {
  targetsByCandidate: [
    [0, 1, 31],
    [31, 32, 34],
    [0, 33],
    [0, 1],
    [33, 34]
  ],
  targetCount: 35,
  maximumSiteCount: 3,
  fixedSites: [3]
};

export const WEIGHTED_COVERAGE: CoverageFixture = {
  ...FIXED_COVERAGE,
  weights: Float32Array.from({length: FIXED_COVERAGE.targetCount}, (_, targetIndex) =>
    targetIndex === 33 ? 10.5 : 1
  )
};

export const BUDGETED_COVERAGE: CoverageFixture = {
  targetsByCandidate: [
    [0, 1, 2, 3],
    [0, 4, 5],
    [6, 7],
    [7, 8]
  ],
  targetCount: 9,
  maximumSiteCount: 3,
  costs: [4, 2, 1, 1],
  costBudget: 4
};

export const SUBOPTIMAL_GREEDY_COVERAGE: CoverageFixture = {
  targetsByCandidate: [
    [0, 1, 2, 3],
    [0, 1, 4],
    [2, 3, 5]
  ],
  targetCount: 6,
  maximumSiteCount: 2
};

/** Hand-computed witnesses for exact selection and one-time rounding of outputs. */
export const EXACT_RANKING_CASES: readonly {
  name: string;
  fixture: CoverageFixture;
  coveredWeight: number;
  coverageCounts: number[];
}[] = [
  {
    name: 'retains a gain below one float32 ulp',
    fixture: {
      targetsByCandidate: [[0], [0, 1]],
      targetCount: 2,
      maximumSiteCount: 1,
      weights: [1, 2 ** -25]
    },
    coveredWeight: 1,
    coverageCounts: [1, 1]
  },
  {
    name: 'retains a gain below one binary64 ulp',
    fixture: {
      targetsByCandidate: [[0], [0, 1]],
      targetCount: 2,
      maximumSiteCount: 1,
      weights: [2 ** 80, 1]
    },
    coveredWeight: 2 ** 80,
    coverageCounts: [1, 1]
  },
  {
    name: 'retains a small weight from a different scoring tile',
    fixture: {
      targetsByCandidate: [[0], [0, 8192]],
      targetCount: 8193,
      maximumSiteCount: 1,
      weights: Float32Array.from({length: 8193}, (_, targetIndex) => {
        if (targetIndex === 0) return 2 ** 80;
        return Number(targetIndex === 8192);
      })
    },
    coveredWeight: 2 ** 80,
    coverageCounts: Array.from({length: 8193}, (_, targetIndex) =>
      Number(targetIndex === 0 || targetIndex === 8192)
    )
  },
  {
    name: 'orders unequal-cost sites with indistinguishable floating-point ratios',
    fixture: {
      targetsByCandidate: [[0], [1, 2]],
      targetCount: 3,
      maximumSiteCount: 1,
      weights: [2 ** 80, 2 ** 79, 1],
      costs: [2, 1],
      costBudget: 2
    },
    coveredWeight: 2 ** 79,
    coverageCounts: [0, 1, 1]
  },
  {
    name: 'keeps the ninth cross-product word for large integer costs',
    fixture: {
      targetsByCandidate: [
        Array.from({length: 511}, (_, targetIndex) => targetIndex),
        Array.from({length: 512}, (_, targetIndex) => targetIndex)
      ],
      targetCount: 512,
      maximumSiteCount: 1,
      weights: new Float32Array(512).fill(2 ** 100),
      costs: [2 ** 24, 2 ** 24],
      costBudget: 2 ** 24
    },
    coveredWeight: 2 ** 109,
    coverageCounts: new Array<number>(512).fill(1)
  },
  {
    name: 'rounds an exact midpoint to even',
    fixture: {
      targetsByCandidate: [[0], [0, 1]],
      targetCount: 2,
      maximumSiteCount: 1,
      weights: [1, 2 ** -24]
    },
    coveredWeight: 1,
    coverageCounts: [1, 1]
  },
  {
    name: 'rounds above a midpoint even when the excess is below a binary64 ulp',
    fixture: {
      targetsByCandidate: [
        [0, 1],
        [0, 1, 2]
      ],
      targetCount: 3,
      maximumSiteCount: 1,
      weights: [1, 2 ** -24, 2 ** -100]
    },
    coveredWeight: 1 + 2 ** -23,
    coverageCounts: [1, 1, 1]
  }
];
