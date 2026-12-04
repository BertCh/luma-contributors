// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getPhilox4x32, PHILOX_PURPOSES} from '../../../src/analysis-core/kernels/philox-random';

export const MISSING = 0xffffffff;

export type ForestTrainingFixture = {
  rowCount: number;
  featureCount: number;
  binCount: number;
  outputCount: number;
  treeCount: number;
  maximumDepth: number;
  bootstrapRowCount: number;
  featureBins: Uint32Array;
  labels: Uint32Array;
  bootstrapRows: Uint32Array;
  /** Row-major features in the inference representation. */
  queryFeatures: Float32Array;
};

type ReferenceSplit = {
  feature: number;
  bin: number;
  missingLeft: boolean;
  left: number[];
  right: number[];
  numerator: bigint;
  denominator: bigint;
};

type ReferenceNode = {split?: ReferenceSplit; classCounts: number[]; total: number};

// Derived with exact 32-bit-word Philox rounds for the fixed 'FBST' counter word, then mapped
// to seven rows using the full 64-bit products. Both trees use key (9, 0), with 16 draws each.
export const PINNED_BOOTSTRAP_ROWS = Uint32Array.of(
  2,
  1,
  6,
  2,
  6,
  1,
  6,
  0,
  5,
  1,
  0,
  4,
  3,
  4,
  3,
  5,
  6,
  4,
  0,
  4,
  6,
  0,
  6,
  6,
  0,
  0,
  0,
  4,
  2,
  4,
  1,
  0
);

/** Produce the row numbers separately from the oracle's training algorithm. */
export function getSeededReferenceRows(
  fixture: ForestTrainingFixture,
  seed: readonly [number, number]
): Uint32Array {
  const rowCount = BigInt(fixture.rowCount);
  const wordBase = 2n ** 32n;
  const remainder = wordBase % rowCount;
  return Uint32Array.from({length: fixture.treeCount * fixture.bootstrapRowCount}, (_, index) => {
    const draw = index % fixture.bootstrapRowCount;
    const tree = Math.floor(index / fixture.bootstrapRowCount);
    for (const block of [0, 1]) {
      for (const word of getPhilox4x32(
        [draw, tree, block, PHILOX_PURPOSES.forestBootstrap.id],
        seed
      )) {
        const product = rowCount * BigInt(word);
        if (product % wordBase >= remainder) return Number(product / wordBase);
      }
    }
    return MISSING;
  });
}

function getCounts(fixture: ForestTrainingFixture, rows: number[]): number[] {
  const counts = Array<number>(fixture.outputCount).fill(0);
  for (const row of rows) counts[fixture.labels[row]]++;
  return counts;
}

function enumerateBestSplit(
  fixture: ForestTrainingFixture,
  rows: number[]
): ReferenceSplit | undefined {
  let best: ReferenceSplit | undefined;
  for (let feature = 0; feature < fixture.featureCount; feature++) {
    for (let bin = 0; bin < fixture.binCount; bin++) {
      for (const missingLeft of [false, true]) {
        // Partition the sampled rows again for each candidate. There is no histogram or prefix.
        const left: number[] = [];
        const right: number[] = [];
        for (const row of rows) {
          const value = fixture.featureBins[feature * fixture.rowCount + row];
          const goesLeft = value >= fixture.binCount ? missingLeft : value <= bin;
          (goesLeft ? left : right).push(row);
        }
        if (!left.length || !right.length) continue;
        const leftCounts = getCounts(fixture, left);
        const rightCounts = getCounts(fixture, right);
        const leftLength = BigInt(left.length);
        const rightLength = BigInt(right.length);
        // Weighted Gini reduction is the between-child variance in the class indicator means:
        // leftSize * rightSize * ||pLeft - pRight||^2 / totalSize^2. Omit the common totalSize^2.
        const numerator = leftCounts.reduce((sum, count, classIndex) => {
          const difference =
            BigInt(count) * rightLength - BigInt(rightCounts[classIndex]) * leftLength;
          return sum + difference ** 2n;
        }, 0n);
        const denominator = leftLength * rightLength;
        if (numerator === 0n) continue;
        if (!best || best.numerator * denominator < numerator * best.denominator) {
          best = {feature, bin, missingLeft, left, right, numerator, denominator};
        }
      }
    }
  }
  return best;
}

export function computeReferenceForest(fixture: ForestTrainingFixture) {
  const {outputCount, treeCount, maximumDepth, bootstrapRowCount} = fixture;
  const slotsPerTree = 2 ** (maximumDepth + 1) - 1;
  const slots = new Array<ReferenceNode | undefined>(treeCount * slotsPerTree).fill(undefined);
  const trees: number[] = [];
  let invalidCount = 0;
  for (let tree = 0; tree < treeCount; tree++) {
    const root = tree * slotsPerTree;
    const rows = Array.from(
      fixture.bootstrapRows.subarray(tree * bootstrapRowCount, (tree + 1) * bootstrapRowCount)
    ).filter(row => row < fixture.rowCount && fixture.labels[row] < outputCount);
    invalidCount += bootstrapRowCount - rows.length;
    function grow(localNode: number, depth: number, rowsAtNode: number[]): void {
      if (!rowsAtNode.length) return;
      const split = depth < maximumDepth ? enumerateBestSplit(fixture, rowsAtNode) : undefined;
      slots[root + localNode] = {
        split,
        classCounts: split ? [] : getCounts(fixture, rowsAtNode),
        total: rowsAtNode.length
      };
      if (split) {
        grow(2 * localNode + 1, depth + 1, split.left);
        grow(2 * localNode + 2, depth + 1, split.right);
      }
    }
    grow(0, 0, rows);
    const end = rows.length === bootstrapRowCount ? root + slotsPerTree : root;
    trees.push(root, end, floatWord(1 / treeCount), 0);
  }
  const nodes = slots.flatMap((node, index) => {
    if (!node?.split) return [MISSING, MISSING, MISSING, 0, 0, index % slotsPerTree];
    const localNode = index % slotsPerTree;
    const left = index - localNode + 2 * localNode + 1;
    const {feature, bin, missingLeft} = node.split;
    return [feature, left, left + 1, floatWord(bin), missingLeft ? 3 : 2, MISSING];
  });
  const leafValues = slots.flatMap(node =>
    node && !node.split
      ? node.classCounts.map(count => count / node.total)
      : Array<number>(outputCount).fill(0)
  );
  const complete = Number(invalidCount === 0);
  const parameters = [1, ...Array<number>(outputCount).fill(0)];

  const predictions: number[] = [];
  const scores: number[] = [];
  const leafIndices: number[] = [];
  const validity: number[] = [];
  for (
    let queryBase = 0;
    queryBase < fixture.queryFeatures.length;
    queryBase += fixture.featureCount
  ) {
    validity.push(complete);
    if (!complete) {
      predictions.push(NaN);
      scores.push(...Array<number>(outputCount).fill(NaN));
      leafIndices.push(...Array<number>(treeCount).fill(MISSING));
      continue;
    }
    const numerators = Array<bigint>(outputCount).fill(0n);
    let denominator = 1n;
    for (let tree = 0; tree < treeCount; tree++) {
      const root = tree * slotsPerTree;
      let localNode = 0;
      for (;;) {
        const node = slots[root + localNode];
        if (!node) throw new Error('Oracle reached a node without sampled rows');
        if (!node.split) {
          leafIndices.push(localNode);
          const leafTotal = BigInt(node.total);
          node.classCounts.forEach((count, classIndex) => {
            numerators[classIndex] =
              numerators[classIndex] * leafTotal + BigInt(count) * denominator;
          });
          denominator *= leafTotal;
          break;
        }
        const {feature, bin, missingLeft} = node.split;
        const value = fixture.queryFeatures[queryBase + feature];
        const goesLeft = Number.isNaN(value) ? missingLeft : value <= bin;
        localNode = 2 * localNode + (goesLeft ? 1 : 2);
      }
    }
    // Exact rational votes select the first mathematical maximum before conversion to binary64.
    const bestClass = numerators.reduce(
      (best, value, classIndex) => (value > numerators[best] ? classIndex : best),
      0
    );
    predictions.push(bestClass);
    const voteDenominator = Number(denominator * BigInt(treeCount));
    scores.push(...numerators.map(numerator => Number(numerator) / voteDenominator));
  }
  return {
    nodes,
    trees,
    leafValues,
    parameters,
    complete,
    invalidCount,
    predictions,
    scores,
    validity,
    leafIndices
  };
}

function floatWord(value: number): number {
  return new Uint32Array(Float32Array.of(value).buffer)[0];
}

export function makeMulticlassFixture(replication = 1): ForestTrainingFixture {
  const firstTree = [0, 1, 2, 3, 4, 5, 6, 7];
  const secondTree = [0, 0, 0, 1, 2, 3, 4, 7];
  return {
    rowCount: 8,
    featureCount: 2,
    binCount: 3,
    outputCount: 3,
    treeCount: 2,
    maximumDepth: 2,
    bootstrapRowCount: 8 * replication,
    // Code 3 lies just outside the configured bin range and takes the missing route.
    featureBins: Uint32Array.of(0, 0, 0, 1, 1, 2, 2, 3, 0, 0, 2, 2, 2, 0, 2, 0),
    labels: Uint32Array.of(0, 0, 1, 1, 1, 2, 2, 0),
    bootstrapRows: Uint32Array.from([
      ...Array.from({length: replication}, () => firstTree).flat(),
      ...Array.from({length: replication}, () => secondTree).flat()
    ]),
    queryFeatures: Float32Array.of(0, 0, 1, 2, 2, 0, NaN, 2, 0, NaN, 2, 2)
  };
}

export function makeZeroGainFixture(): ForestTrainingFixture {
  return {
    rowCount: 4,
    featureCount: 2,
    binCount: 2,
    outputCount: 2,
    treeCount: 1,
    maximumDepth: 3,
    bootstrapRowCount: 4,
    featureBins: Uint32Array.of(0, 0, 1, 1, 0, 1, 0, 1),
    labels: Uint32Array.of(0, 1, 1, 0),
    bootstrapRows: Uint32Array.of(0, 1, 2, 3),
    queryFeatures: Float32Array.of(0, 0, 1, 0, 0, 1, 1, 1)
  };
}

export function makeSeededFixture(): ForestTrainingFixture {
  return {
    rowCount: 7,
    featureCount: 1,
    binCount: 2,
    outputCount: 7,
    treeCount: 2,
    maximumDepth: 0,
    bootstrapRowCount: 16,
    featureBins: Uint32Array.of(0, 0, 0, 1, 1, 1, 1),
    labels: Uint32Array.of(0, 1, 2, 3, 4, 5, 6),
    bootstrapRows: PINNED_BOOTSTRAP_ROWS,
    queryFeatures: Float32Array.of(0, 1)
  };
}

export function makeClassTieFixture(): ForestTrainingFixture {
  return {
    rowCount: 2,
    featureCount: 1,
    binCount: 2,
    outputCount: 2,
    treeCount: 4,
    maximumDepth: 0,
    bootstrapRowCount: 10,
    featureBins: Uint32Array.of(0, 1),
    labels: Uint32Array.of(0, 1),
    bootstrapRows: Uint32Array.from(
      [3, 3, 7, 7].flatMap(count => Array.from({length: 10}, (_, draw) => Number(draw >= count)))
    ),
    queryFeatures: Float32Array.of(0)
  };
}

export function makeSmallGainFixture(): ForestTrainingFixture {
  return {
    rowCount: 4,
    featureCount: 1,
    binCount: 2,
    outputCount: 2,
    treeCount: 1,
    maximumDepth: 1,
    bootstrapRowCount: 2047,
    featureBins: Uint32Array.of(0, 0, 1, 1),
    labels: Uint32Array.of(0, 1, 0, 1),
    bootstrapRows: Uint32Array.from({length: 2047}, (_, draw) =>
      draw < 2 ? draw : draw < 1025 ? 2 : 3
    ),
    queryFeatures: Float32Array.of(0, 1)
  };
}
