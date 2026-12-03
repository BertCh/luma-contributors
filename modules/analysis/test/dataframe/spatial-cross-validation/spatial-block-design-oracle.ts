// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const MISSING_FOLD = 0xffffffff;

/** Independently builds fold-major masks for the fixed scenes. */
export function getExpectedFoldOutputs(
  positions: Float32Array,
  folds: readonly number[],
  bufferDistance: number,
  foldCount: number = 2
) {
  const testing: number[] = [];
  const training: number[] = [];
  const counts: number[] = [];
  const status: number[] = [];
  for (let fold = 0; fold < foldCount; fold++) {
    const testRows = folds.flatMap((value, row) => (value === fold ? [row] : []));
    const otherRows = folds.flatMap((value, row) =>
      value < foldCount && value !== fold ? [row] : []
    );
    const trainingRows = otherRows.filter(row =>
      testRows.every(
        other =>
          Math.hypot(
            positions[row * 2] - positions[other * 2],
            positions[row * 2 + 1] - positions[other * 2 + 1]
          ) > bufferDistance
      )
    );
    testing.push(...folds.map((_, row) => Number(testRows.includes(row))));
    training.push(...folds.map((_, row) => Number(trainingRows.includes(row))));
    counts.push(trainingRows.length, testRows.length, otherRows.length - trainingRows.length);
    status.push(Number(trainingRows.length === 0) + 2 * Number(testRows.length === 0));
  }
  return {folds: [...folds], training, testing, counts, status};
}

type BalancedFixture = {
  name: string;
  input: {
    positions: Float32Array;
    blocks: Uint32Array;
    response: Uint32Array | Float32Array;
    mask?: Uint32Array;
  };
  design: {mode: 'balanced-blocks'} & (
    | {responseKind: 'classes'; classCount: number}
    | {responseKind: 'quantiles'; quantileCount: number}
  );
  foldCount: number;
  seed?: number;
  folds: readonly number[];
  diagnostics: readonly number[];
};

/** The six zeros and seven sixes separate only with four requested bins. */
function getQuantileEdgeFixture(quantileCount: 2 | 4): BalancedFixture {
  const blocks = Uint32Array.of(
    30,
    30,
    30,
    30,
    30,
    45,
    45,
    45,
    45,
    2,
    2,
    2,
    7,
    7,
    MISSING_FOLD,
    MISSING_FOLD
  );
  // The two missing block rows would move the median from 6 down to 0 if included in ranking.
  const response = Float32Array.of(0, 0, 0, 0, 6, 6, 6, 6, 12, 6, 6, 6, 0, 0, -100, -99);
  return {
    name: `uses the eligible response ranks with ${quantileCount} bins`,
    input: {
      positions: Float32Array.from(Array.from(blocks, (_, row) => [3 * row, 0]).flat()),
      blocks,
      response
    },
    design: {mode: 'balanced-blocks', responseKind: 'quantiles', quantileCount},
    foldCount: 2,
    // With edge 6, the third block goes to fold 1 (cost 9 versus 15).
    // With edges 0, 6, 6, it goes to fold 0 (cost 3 versus 9).
    folds:
      quantileCount === 2
        ? [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, MISSING_FOLD, MISSING_FOLD]
        : [0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, MISSING_FOLD, MISSING_FOLD],
    diagnostics: [0, 4, quantileCount === 2 ? 4 : 12, NaN]
  };
}

/** Independently evaluates the Philox4x32 integer bijection using exact 64-bit products. */
function getSeededBlockKey(block: number, seed: number): bigint {
  const wordMask = 0xffffffffn;
  let words = [BigInt(block), 0n, 0n, 0n];
  for (let round = 0n; round < 10n; round++) {
    const firstProduct = words[0] * 0xd2511f53n;
    const secondProduct = words[2] * 0xcd9e8d57n;
    const firstKey = (BigInt(seed) + round * 0x9e3779b9n) & wordMask;
    const secondKey = (0x464f4c44n + round * 0xbb67ae85n) & wordMask;
    words = [
      (secondProduct >> 32n) ^ words[1] ^ firstKey,
      secondProduct & wordMask,
      (firstProduct >> 32n) ^ words[3] ^ secondKey,
      firstProduct & wordMask
    ];
  }
  return words[0];
}

export const SEEDED_BALANCE_FIXTURES: readonly BalancedFixture[] = [0, 19].map(
  (seed): BalancedFixture => {
    const blocks = Uint32Array.of(17, 2, 51, 10, 0, 900, 70, 85);
    const foldCount = blocks.length;
    const order = Array.from(blocks, (block, row) => ({
      block,
      row,
      key: getSeededBlockKey(block, seed)
    }));
    order.sort((first, second) =>
      first.key === second.key ? first.block - second.block : first.key < second.key ? -1 : 1
    );
    const folds = Array<number>(foldCount);
    for (const [fold, {row}] of order.entries()) folds[row] = fold;
    return {
      name: `assigns an equal-size block to its independent Philox rank for seed ${seed}`,
      input: {
        positions: Float32Array.from(Array.from(blocks, (_, row) => [3 * row, 0]).flat()),
        blocks,
        response: new Uint32Array(foldCount)
      },
      design: {mode: 'balanced-blocks', responseKind: 'classes', classCount: 1},
      foldCount,
      seed,
      folds,
      diagnostics: [0, foldCount, 0, NaN]
    };
  }
);

export const BALANCED_FIXTURES: readonly BalancedFixture[] = [
  {name: 'balances classes', ...getResponseFixture('classes'), foldCount: 2},
  {
    name: 'keeps tied quantiles and signed zeros together',
    ...getResponseFixture('quantiles'),
    foldCount: 2
  },
  getQuantileEdgeFixture(2),
  getQuantileEdgeFixture(4),
  {
    name: 'reports infeasibility with a missing block ID',
    input: {
      positions: Float32Array.of(0, 0, 5, 0),
      blocks: Uint32Array.of(7, MISSING_FOLD),
      response: Uint32Array.of(0, 1)
    },
    design: {mode: 'balanced-blocks', responseKind: 'classes', classCount: 2},
    foldCount: 2,
    folds: [MISSING_FOLD, MISSING_FOLD],
    diagnostics: [2, 1, NaN, NaN]
  },
  ...SEEDED_BALANCE_FIXTURES
];

/** Four blocks of sizes 5, 4, 3, 2. Three other rows fail response, mask and position respectively. */
export function getResponseFixture(responseKind: 'classes' | 'quantiles') {
  const blocks = Uint32Array.of(30, 30, 30, 30, 30, 45, 45, 45, 45, 2, 2, 2, 7, 7, 90, 91, 92);
  const positions = Float32Array.from(
    Array.from(blocks, (_, row) => [row === 16 ? NaN : row * 3, -1]).flat()
  );
  const mask = new Uint32Array(blocks.length).fill(1);
  mask[15] = 0;
  const response =
    responseKind === 'classes'
      ? Uint32Array.of(0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, MISSING_FOLD, 1, 0)
      : Float32Array.of(-0, -0, -0, -0, -0, 10, 10, 10, 10, 10, 10, 10, 0, 0, Infinity, 100, -100);
  // Fold 0 starts with class 0 (5 rows), fold 1 with class 1 (4).
  // Class 1's 3-row block goes to fold 0 despite its larger load; class 0's last two go to fold 1.
  // Totals [7, 7] give squared imbalance (10-7)^2 + (6-7)^2 + (4-7)^2 + (8-7)^2 = 20.
  // The four-bin quantile ranks are 4, 7 and 11, so the zeros share one bin and tens another.
  return {
    input: {positions, blocks, mask, response},
    design:
      responseKind === 'classes'
        ? ({mode: 'balanced-blocks', responseKind, classCount: 2} as const)
        : ({mode: 'balanced-blocks', responseKind, quantileCount: 4} as const),
    folds: [0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, MISSING_FOLD, MISSING_FOLD, MISSING_FOLD],
    diagnostics: [0, 4, 20, NaN]
  };
}

type HierarchicalFixture = {
  name: string;
  positions: Float32Array;
  predictionPositions: Float32Array;
  candidateCount?: number;
  foldCount?: number;
  maximumFoldFraction: number;
  bufferDistance: number;
  folds: readonly number[];
  diagnostics: readonly number[];
  objectiveTolerance?: number;
};

export const HIERARCHICAL_FIXTURES: readonly HierarchicalFixture[] = [
  {
    name: 'an undersized merge wins before an inclusive buffer empties one training fold',
    positions: Float32Array.of(0, 10, 0, 0, 0, 12, 0, 1, 0, 30),
    predictionPositions: Float32Array.of(0, 11),
    candidateCount: 2,
    maximumFoldFraction: 0.8,
    bufferDistance: 11,
    // q=3 gives {1,3}, {0,2}, {4} in principal-axis order. Merge the first and third.
    // Pre-buffer distances [9,10,11,9,18] against a point mass at 1 give W=57/5-1.
    // The radius removes both potential training rows of fold 0, including y=12 at distance 11.
    folds: [1, 0, 1, 0, 0],
    diagnostics: [0, 2, 10.4, 1]
  },
  {
    name: 'Ward cost weights the change in within-cluster sum of squares',
    positions: Float32Array.of(0, 0, 1, 0, 5, 0, 10, 0),
    predictionPositions: Float32Array.of(2, 0),
    candidateCount: 1,
    maximumFoldFraction: 0.8,
    bufferDistance: 0,
    // After merging [0,1], costs are 2*4.5^2/3=13.5 and 5^2/2=12.5.
    // Merge [5,10]. NNDs [5,4,4,9] against a point mass at 1 give W=4.5.
    folds: [0, 0, 1, 1],
    diagnostics: [0, 1, 4.5, 0]
  },
  {
    name: 'a cluster exactly at the equal share keeps a dedicated fold',
    positions: Float32Array.of(0, 0, 1, 0, 10, 0, 11, 0, 20, 0, 22, 0),
    predictionPositions: Float32Array.of(12, 0),
    foldCount: 3,
    candidateCount: 2,
    maximumFoldFraction: 0.8,
    bufferDistance: 0,
    // q=4 reserves both two-row clusters and combines the singletons, reproducing q=3.
    // Distances [10,9,9,9,9,11] against a point mass at 1 give W=57/6-1.
    folds: [0, 0, 1, 1, 2, 2],
    diagnostics: [0, 2, 8.5, 0]
  },
  {
    name: 'rejects a three-row fold when the fraction is just below three quarters',
    positions: Float32Array.of(0, 0, 1, 0, 2, 0, 20, 0),
    predictionPositions: Float32Array.of(0, 0),
    candidateCount: 1,
    maximumFoldFraction: 0.74999999,
    bufferDistance: 0,
    folds: [MISSING_FOLD, MISSING_FOLD, MISSING_FOLD, MISSING_FOLD],
    diagnostics: [2, 1, NaN, NaN]
  },
  {
    name: 'preserves the closest pair beside a remote first row',
    positions: Float32Array.of(1_000_000, 0, 0.02, 0, 0, 0, 0.001, 0),
    predictionPositions: Float32Array.of(0, 0),
    foldCount: 3,
    candidateCount: 1,
    maximumFoldFraction: 0.8,
    bufferDistance: 0,
    // Rows 2 and 3 are 0.001 apart. Rows 1 and 2 are 0.020 apart.
    folds: [2, 1, 0, 0],
    diagnostics: [0, 1, 250000.0095, 0],
    objectiveTolerance: 0.0625
  },
  {
    name: 'a cluster above the equal share keeps a dedicated fold',
    positions: Float32Array.of(0, 0, 1, 0, 2, 0, 3, 0, 20, 0, 40, 0),
    predictionPositions: Float32Array.of(60, 0),
    candidateCount: 3,
    maximumFoldFraction: 0.9,
    bufferDistance: 0,
    // q=3 reserves the four-row cluster and merges the two singleton clusters.
    // q=2 gives the same folds, so candidate 0 wins the tie. Target distance is 20.
    // Unreserved cycling wrongly makes [0,1,2,3,5] a fold and improves W to 9/6.
    folds: [0, 0, 0, 0, 1, 1],
    diagnostics: [0, 3, 26 / 6, 0]
  },
  {
    name: 'off-diagonal PCA scatter reverses two clusters relative to the larger-variance axis',
    positions: Float32Array.of(0, 0, 1, 0, 12, 8, 13, 8, 11, 14),
    predictionPositions: Float32Array.of(0, 0),
    candidateCount: 2,
    maximumFoldFraction: 0.8,
    bufferDistance: 0,
    // Scatter entries (161.2, 132, 144) give PC1 with positive y/x near 0.94.
    // It puts (11,14) after the pair centered at (12.5,8), even though x variance is greater.
    folds: [0, 0, 1, 1, 0],
    diagnostics: [
      0,
      2,
      (Math.sqrt(208) + Math.sqrt(185) + 2 * Math.sqrt(37) + Math.sqrt(40)) / 5,
      1
    ]
  },
  {
    name: 'finds the first feasible cut beyond the old eight coarse cuts',
    positions: Float32Array.from({length: 128}, (_, element) => Number(element === 126)),
    predictionPositions: Float32Array.of(0, 0),
    maximumFoldFraction: 0.8,
    bufferDistance: 0,
    // Grid [2,3,5,9,14,23,38,62]. At q=14 the coincident cluster first drops to 51 rows.
    // All feasible cuts have one NND of 1 (the remote row) and all other NNDs 0.
    folds: Array.from({length: 64}, (_, row) => Number(row >= 51)),
    diagnostics: [0, 8, 1 / 64, 4]
  }
];
