// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type CellSpan = readonly [first: number, end: number];
type Pair = readonly [predictionRow: number, referenceRow: number];

export type ObjectAgreementScene = {
  prediction: readonly CellSpan[];
  reference: readonly CellSpan[];
  pairs: readonly Pair[];
};

/** Disjoint y=[0,1) footprints. The split and merge have unique best overlaps. */
export const OBJECT_AGREEMENT_SCENE: ObjectAgreementScene = {
  prediction: [
    [0, 1],
    [10, 13],
    [13, 14],
    [20, 23],
    [30, 31],
    [40, 41]
  ],
  reference: [
    [0, 1],
    [10, 14],
    [20, 22],
    [22, 23],
    [30, 32],
    [50, 51]
  ],
  pairs: [
    [0, 0],
    [1, 1],
    [3, 2],
    [4, 4]
  ]
};

export const OBJECT_AGREEMENT_CASES = [
  {
    name: 'exact match',
    scene: {
      prediction: [[0, 1]],
      reference: [[0, 1]],
      pairs: [[0, 0]]
    },
    counts: [1, 0, 0],
    overlapSum: 1,
    quality: 1
  },
  {
    name: 'split',
    scene: {
      prediction: [
        [0, 3],
        [3, 4]
      ],
      reference: [[0, 4]],
      pairs: [[0, 0]]
    },
    counts: [1, 1, 0],
    overlapSum: 3 / 4,
    quality: 1 / 2
  },
  {
    name: 'merge',
    scene: {
      prediction: [[0, 3]],
      reference: [
        [0, 2],
        [2, 3]
      ],
      pairs: [[0, 0]]
    },
    counts: [1, 0, 1],
    overlapSum: 2 / 3,
    quality: 4 / 9
  },
  {
    name: 'exactly half IoU',
    scene: {
      prediction: [[0, 1]],
      reference: [[0, 2]],
      pairs: [[0, 0]]
    },
    counts: [0, 1, 1],
    overlapSum: 0,
    quality: 0
  },
  {
    name: 'unmatched reference',
    scene: {
      prediction: [],
      reference: [[0, 1]],
      pairs: []
    },
    counts: [0, 0, 1],
    overlapSum: 0,
    quality: 0
  },
  {
    name: 'unmatched prediction',
    scene: {
      prediction: [[0, 1]],
      reference: [],
      pairs: []
    },
    counts: [0, 1, 0],
    overlapSum: 0,
    quality: 0
  },
  {
    name: 'empty class',
    scene: {
      prediction: [],
      reference: [],
      pairs: []
    },
    counts: [0, 0, 0],
    overlapSum: 0,
    quality: NaN
  }
] satisfies {
  name: string;
  scene: ObjectAgreementScene;
  counts: number[];
  overlapSum: number;
  quality: number;
}[];

export function computePairIoU(prediction: CellSpan, reference: CellSpan): number {
  const cells = ([first, end]: CellSpan) =>
    Array.from({length: end - first}, (_, index) => first + index);
  const predictedCells = cells(prediction);
  const referenceCells = new Set(cells(reference));
  const intersection = predictedCells.filter(cell => referenceCells.has(cell));
  return intersection.length / new Set([...predictedCells, ...referenceCells]).size;
}

/** Enumerates accepted pairs and their unmatched complements directly from the objects. */
export function computeObjectAgreementOracle(
  scene: ObjectAgreementScene,
  livePredictionCount: number,
  threshold: number
) {
  const predicted = scene.prediction.slice(0, livePredictionCount);
  const accepted: Pair[] = [];
  let overlapSum = 0;
  for (const pair of scene.pairs) {
    const [predictionRow, referenceRow] = pair;
    if (predictionRow >= predicted.length) continue;
    const intersectionOverUnion = computePairIoU(
      predicted[predictionRow],
      scene.reference[referenceRow]
    );
    if (Math.fround(intersectionOverUnion) > Math.fround(threshold)) {
      accepted.push(pair);
      overlapSum += intersectionOverUnion;
    }
  }
  const falsePositives = predicted.filter(
    (_, row) => !accepted.some(([predictionRow]) => predictionRow === row)
  );
  const falseNegatives = scene.reference.filter(
    (_, row) => !accepted.some(([, referenceRow]) => referenceRow === row)
  );
  return {
    counts: [accepted.length, falsePositives.length, falseNegatives.length],
    // Every object contributes one half unit of the divisor, irrespective of correspondence.
    metrics: [overlapSum, (2 * overlapSum) / (predicted.length + scene.reference.length)],
    complete: 1
  };
}

/** Uses event support and a set-union test over labelled cells, independent of matrix layout. */
export function computeBinaryExtentOracle(
  reference: readonly number[],
  prediction: readonly number[],
  positiveClass: number,
  weights = reference.map(() => 1)
) {
  const predictedRows = reference.map((_, index) => prediction[index] === positiveClass);
  const observedRows = reference.map(label => label === positiveClass);
  const mass = (selected: readonly boolean[]) =>
    weights.reduce((total, weight, index) => total + (selected[index] ? weight : 0), 0);
  const union = mass(observedRows.map((observed, index) => observed || predictedRows[index]));
  const intersection = mass(
    observedRows.map((observed, index) => observed && predictedRows[index])
  );
  const observed = mass(observedRows);
  return [
    union === 0 ? NaN : intersection / union,
    observed === 0 ? NaN : mass(predictedRows) / observed
  ];
}

export const BINARY_AGREEMENT_LABELS = {
  reference: [9, 9, 9, 9, 4, 4, 4],
  prediction: [9, 9, 4, 4, 9, 4, 4],
  weights: [1, 1, 1, 2, 1, 4, 3]
};
