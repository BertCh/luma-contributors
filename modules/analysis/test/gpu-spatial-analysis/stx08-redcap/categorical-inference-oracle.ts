// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getPhilox4x32, PHILOX_PURPOSES} from '../../../src/analysis-core/kernels/philox-random';
import type {CPUWeights} from '../catchment-accessibility/rig';

const MISSING = 0xffffffff;
const WORD_RANGE = 1n << 32n;

type Randomization = {seed: number; scenario: number; permutationCount: number};

export const RANDOMIZATION: Randomization = {seed: 831, scenario: 17, permutationCount: 31};

function shuffle(
  labels: number[],
  cell: number,
  replicate: number,
  random: Randomization
): number[] {
  const result = [...labels];
  for (let end = result.length - 1; end > 0; end--) {
    const length = BigInt(end + 1);
    for (let attempt = 0; ; attempt++) {
      const [word] = getPhilox4x32(
        [cell, replicate, attempt * 64 + end, PHILOX_PURPOSES.counterRandomStream.id],
        [random.seed, random.scenario]
      );
      const product = BigInt(word) * length;
      if (product % WORD_RANGE < WORD_RANGE % length) continue;
      const chosen = Number(product / WORD_RANGE);
      [result[end], result[chosen]] = [result[chosen], result[end]];
      break;
    }
  }
  return result;
}

export function twoSidedProbability(observed: number, draws: number[]): number {
  if (!Number.isFinite(observed) || !draws.length) return NaN;
  const upper = draws.filter(value => value >= observed).length;
  const lower = draws.filter(value => value <= observed).length;
  return Math.min(1, (2 * (1 + Math.min(upper, lower))) / (draws.length + 1));
}

function neighborsOf(
  csr: CPUWeights,
  row: number,
  categoryLabels: number[],
  categoryCount: number
) {
  const edges: {neighbor: number; weight: number}[] = [];
  for (let slot = csr.offsets[row]; slot < csr.offsets[row + 1]; slot++) {
    const neighbor = csr.neighbors[slot];
    const weight = csr.weights[slot];
    if (
      neighbor !== row &&
      categoryLabels[neighbor] < categoryCount &&
      Number.isFinite(weight) &&
      weight > 0
    ) {
      edges.push({neighbor, weight});
    }
  }
  return edges;
}

export function referenceLocalConfiguration(
  csr: CPUWeights,
  categories: number[],
  categoryCount: number,
  random: Randomization
) {
  const pairCount = (categoryCount * (categoryCount + 1)) / 2;
  return categories.map((label, row) => {
    const window = [
      row,
      ...neighborsOf(csr, row, categories, categoryCount).map(edge => edge.neighbor)
    ];
    if (label >= categoryCount || window.length < 2) {
      return {
        joins: new Array<number>(pairCount).fill(0),
        joinPValues: new Array<number>(pairCount).fill(NaN),
        chiSquare: NaN,
        pValue: NaN,
        valid: 0
      };
    }
    const edges: [number, number][] = [];
    for (const [first, firstRow] of window.entries()) {
      for (let second = first + 1; second < window.length; second++) {
        const secondRow = window[second];
        if (
          neighborsOf(csr, firstRow, categories, categoryCount).some(
            edge => edge.neighbor === secondRow
          ) ||
          neighborsOf(csr, secondRow, categories, categoryCount).some(
            edge => edge.neighbor === firstRow
          )
        ) {
          edges.push([first, second]);
        }
      }
    }
    const observedLabels = window.map(member => categories[member]);
    const joinBin = (left: number, right: number) =>
      (Math.max(left, right) * (Math.max(left, right) + 1)) / 2 + Math.min(left, right);
    const expected = new Array<number>(pairCount).fill(0);
    // Enumerate the two positions' ordered draws directly, independent of the closed form.
    for (const [left, leftLabel] of observedLabels.entries()) {
      for (const [right, rightLabel] of observedLabels.entries()) {
        if (left !== right) expected[joinBin(leftLabel, rightLabel)]++;
      }
    }
    for (let pair = 0; pair < expected.length; pair++) {
      expected[pair] *= edges.length / (window.length * (window.length - 1));
    }
    const joinsFor = (labels: number[]) => {
      const joins = new Array<number>(pairCount).fill(0);
      for (const [first, second] of edges) joins[joinBin(labels[first], labels[second])]++;
      return joins;
    };
    const chiSquareFor = (joins: number[]) =>
      joins.reduce(
        (score, count, pair) =>
          score + (expected[pair] > 0 ? (count - expected[pair]) ** 2 / expected[pair] : 0),
        0
      );
    const joins = joinsFor(observedLabels);
    const chiSquare = chiSquareFor(joins);
    const samples = Array.from({length: random.permutationCount}, (_, draw) =>
      joinsFor(shuffle(observedLabels, 0x80000200 + row, draw + 1, random))
    );
    return {
      joins,
      joinPValues: joins.map((count, pair) =>
        expected[pair] > 0
          ? twoSidedProbability(
              count,
              samples.map(sample => sample[pair])
            )
          : NaN
      ),
      chiSquare,
      // Both orderings of the two-color counts yield the same real Pearson statistic.
      pValue:
        (1 + samples.filter(sample => chiSquareFor(sample) >= chiSquare - 1e-12).length) /
        (random.permutationCount + 1),
      valid: 1
    };
  });
}

export function referenceColocationInference(
  csr: CPUWeights,
  categories: number[],
  categoryCount: number,
  random: Randomization
) {
  const positions = categories.flatMap((label, row) => (label < categoryCount ? [row] : []));
  const relabel = (replicate: number, focal = -1) => {
    const mutable = positions.filter(row => row !== focal);
    const permutation = shuffle(
      mutable.map(row => categories[row]),
      focal === -1 ? 0x80000000 : 0x80000100 + focal,
      replicate,
      random
    );
    const labels = [...categories];
    mutable.forEach((row, position) => {
      labels[row] = permutation[position];
    });
    return labels;
  };
  const sharesFor = (labels: number[], row: number) => {
    if (labels[row] >= categoryCount) return undefined;
    const edges = neighborsOf(csr, row, labels, categoryCount);
    const total = edges.reduce((sum, edge) => sum + edge.weight, 0);
    if (!total) return undefined;
    const fractions = new Array<number>(categoryCount).fill(0);
    for (const {neighbor, weight} of edges) fractions[labels[neighbor]] += weight / total;
    return fractions;
  };
  const globalFor = (labels: number[]) => {
    const groups: number[][][] = Array.from({length: categoryCount}, () => []);
    labels.forEach((label, row) => {
      const shares = sharesFor(labels, row);
      if (shares) groups[label].push(shares);
    });
    return groups.flatMap(group =>
      Array.from(
        {length: categoryCount},
        (_, other) => group.reduce((sum, shares) => sum + shares[other], 0) / group.length
      )
    );
  };
  const hasChance = (own: number, other: number) =>
    own < categoryCount &&
    categories.filter(label => label === other).length > Number(own === other);
  const expectedGlobal = globalFor(categories);
  const globalDraws = Array.from({length: random.permutationCount}, (_, draw) =>
    globalFor(relabel(draw + 1))
  );
  const validPermutationCounts: number[] = [];
  const global = expectedGlobal.map((observed, index) => {
    const own = Math.floor(index / categoryCount);
    const other = index % categoryCount;
    const draws = globalDraws.map(values => values[index]).filter(Number.isFinite);
    validPermutationCounts.push(
      hasChance(own, other) && Number.isFinite(observed) ? draws.length : 0
    );
    return hasChance(own, other) ? twoSidedProbability(observed, draws) : NaN;
  });
  const local = categories.flatMap((own, row) => {
    const observed = sharesFor(categories, row);
    const draws = Array.from({length: random.permutationCount}, (_, draw) =>
      sharesFor(relabel(draw + 1, row), row)
    );
    return Array.from({length: categoryCount}, (_, other) =>
      observed && hasChance(own, other)
        ? twoSidedProbability(
            observed[other],
            draws.map(shares => shares?.[other] ?? NaN)
          )
        : NaN
    );
  });
  return {global, local, validPermutationCounts};
}

export const LICD_FIXTURE = {
  // The induced window at row 0 contains a triangle and a leaf. The 1–2 edge is only
  // listed in one direction but still counts exactly once.
  csr: {offsets: [0, 3, 4, 4, 4], neighbors: [1, 2, 3, 2], weights: [4, 1, 1, 9]},
  categories: [0, 0, 1, 1],
  categoryCount: 3
};

export const COLOCATION_FIXTURE = {
  csr: {
    offsets: [0, 3, 5, 7, 8, 8, 9],
    neighbors: [1, 2, 5, 2, 3, 0, 3, 0, 0],
    weights: [1, 3, 9, 1, 3, 2, 2, 0, 1]
  },
  categories: [0, 0, 1, 1, 2, MISSING],
  categoryCount: 3
};

export const COLOCATION_CHANCE_ZERO_FIXTURE = {
  csr: {offsets: [0, 1, 2, 3], neighbors: [1, 0, 0], weights: [1, 1, 1]},
  categories: [0, 0, 1],
  categoryCount: 2
};

// A is valid globally only when it lands on row 0. Then the sole B mark is
// uniformly placed on the 16 leaves and only its observed edge is heavier.
export const COLOCATION_NEAR_TIE_FIXTURE = {
  csr: {
    offsets: [0, ...new Array<number>(17).fill(16)],
    neighbors: Array.from({length: 16}, (_, leaf) => leaf + 1),
    weights: [1 + 2 ** -23, ...new Array<number>(15).fill(1)]
  },
  categories: [0, 1, ...new Array<number>(15).fill(2)],
  categoryCount: 3
};

export const COLOCATION_NEAR_TIE_RANDOMIZATION: Randomization = {
  ...RANDOMIZATION,
  permutationCount: 255
};
