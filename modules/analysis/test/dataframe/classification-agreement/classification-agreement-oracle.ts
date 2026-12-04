// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Labels = Uint32Array | Int32Array | Float32Array;

export type AgreementFixture = {
  classOrder: readonly number[];
  reference: Labels;
  prediction: Labels;
  referenceMask?: Uint32Array;
  predictionMask?: Uint32Array;
  referenceNoData?: number;
  predictionNoData?: number;
  mask?: Uint32Array;
  weights?: Float32Array;
};

export const ASYMMETRIC_AGREEMENT: AgreementFixture = {
  classOrder: [17, 4, 92],
  reference: Uint32Array.of(17, 17, 17, 17, 4, 4, 4),
  prediction: Uint32Array.of(17, 17, 4, 4, 17, 4, 4)
};

export const WEIGHTED_AGREEMENT: AgreementFixture = {
  ...ASYMMETRIC_AGREEMENT,
  weights: Float32Array.of(1, 2, 0.5, 1.5, 1, 1, 4)
};

/** The oracle computes each statistic directly from the selected pairs in float64. */
export function computeAgreementOracle(fixture: AgreementFixture) {
  const {classOrder, reference, prediction, weights, mask, referenceMask, predictionMask} = fixture;
  const pairs: {referenceLabel: number; predictedLabel: number; weight: number}[] = [];
  let invalidCount = 0;
  for (let row = 0; row < reference.length; row++) {
    const referenceLabel = reference[row];
    const predictedLabel = prediction[row];
    const weight = weights?.[row] ?? 1;
    if (
      mask?.[row] === 0 ||
      referenceMask?.[row] === 0 ||
      predictionMask?.[row] === 0 ||
      isMissing(reference, referenceLabel, fixture.referenceNoData) ||
      isMissing(prediction, predictedLabel, fixture.predictionNoData) ||
      weight === 0
    )
      continue;
    if (
      !classOrder.includes(referenceLabel) ||
      !classOrder.includes(predictedLabel) ||
      !Number.isFinite(weight) ||
      weight < 2 ** -32 ||
      weight > 2 ** 32
    ) {
      invalidCount++;
      continue;
    }
    pairs.push({referenceLabel, predictedLabel, weight});
  }

  function sumWeight(accept: (pair: (typeof pairs)[number]) => boolean): number {
    return pairs.reduce((sum, pair) => sum + (accept(pair) ? pair.weight : 0), 0);
  }
  const confusionMatrix = classOrder.flatMap(referenceLabel =>
    classOrder.map(predictedLabel =>
      sumWeight(
        pair => pair.referenceLabel === referenceLabel && pair.predictedLabel === predictedLabel
      )
    )
  );
  const classScores = classOrder.map(label => {
    const referenceMass = sumWeight(pair => pair.referenceLabel === label);
    const predictedMass = sumWeight(pair => pair.predictedLabel === label);
    const truePositive = sumWeight(
      pair => pair.referenceLabel === label && pair.predictedLabel === label
    );
    const unionMass = sumWeight(
      pair => pair.referenceLabel === label || pair.predictedLabel === label
    );
    return {
      support: referenceMass,
      precision: predictedMass ? truePositive / predictedMass : 0,
      recall: referenceMass ? truePositive / referenceMass : 0,
      f1: unionMass ? (2 * truePositive) / (referenceMass + predictedMass) : 0,
      intersectionOverUnion: unionMass ? truePositive / unionMass : 0,
      validity: (predictedMass ? 1 : 0) + (referenceMass ? 2 : 0) + (unionMass ? 12 : 0)
    };
  });
  const totalWeight = sumWeight(() => true);
  const agreement = sumWeight(pair => pair.referenceLabel === pair.predictedLabel);
  const disagreement = sumWeight(pair => pair.referenceLabel !== pair.predictedLabel);
  // Under chance agreement, independently pair every reference margin with every predicted margin.
  let expectedUnequalPairWeight = 0;
  for (const referenceLabel of classOrder) {
    for (const predictedLabel of classOrder) {
      if (referenceLabel !== predictedLabel) {
        expectedUnequalPairWeight +=
          sumWeight(pair => pair.referenceLabel === referenceLabel) *
          sumWeight(pair => pair.predictedLabel === predictedLabel);
      }
    }
  }
  return {
    confusionMatrix,
    support: classScores.map(score => score.support),
    precision: classScores.map(score => score.precision),
    recall: classScores.map(score => score.recall),
    f1: classScores.map(score => score.f1),
    intersectionOverUnion: classScores.map(score => score.intersectionOverUnion),
    validity: classScores.map(score => score.validity),
    overallAccuracy: [totalWeight ? agreement / totalWeight : 0],
    kappa: [
      expectedUnequalPairWeight ? 1 - (disagreement * totalWeight) / expectedUnequalPairWeight : 0
    ],
    status: {
      validCount: pairs.length,
      invalidCount,
      complete: Number(invalidCount === 0),
      code: totalWeight === 0 ? 1 : expectedUnequalPairWeight === 0 ? 2 : 0
    }
  };
}

function isMissing(values: Labels, label: number, noData: number | undefined): boolean {
  return (
    Number.isNaN(label) ||
    (values instanceof Uint32Array && label === 0xffffffff) ||
    (noData !== undefined &&
      label === (values instanceof Float32Array ? Math.fround(noData) : noData))
  );
}
