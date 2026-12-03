// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type PredictionCell = readonly (readonly number[])[];
type ProbabilityTerms = readonly [high: number, low: number];

export type ConfidenceReferenceCell = {
  argmaxClass: number;
  validity: number;
  maximumProbability: number;
  margin: number;
  normalizedEntropy: number;
  meanProbability: number[];
  predictiveEntropy: number;
  expectedEntropy: number;
  mutualInformation: number;
  variationRatio: number;
};

// Independent float64 definitions. See Gal et al. (2017) for predictive entropy
// and BALD. The voting form of variation ratio is the proportion outside the mode.
export function referenceConfidence(
  cell: PredictionCell,
  inputKind: 'logit' | 'probability',
  temperature = 1
): ConfidenceReferenceCell {
  const classCount = cell[0].length;
  const memberTerms = cell.map((values): ProbabilityTerms[] | undefined => {
    if (values.some(value => !Number.isFinite(value))) return undefined;
    if (inputKind === 'logit') {
      const winner = values.indexOf(Math.max(...values));
      const shifted = values.map(value => (value - values[winner]) / temperature);
      const tail = sum(
        shifted.flatMap((value, classIndex) => (classIndex === winner ? [] : [Math.exp(value)]))
      );
      const logNormalizer = Math.log1p(tail);
      return shifted.map(value => {
        const logProbability = value - logNormalizer;
        const probability = Math.exp(logProbability);
        // Retain the deficit of an almost-certain member even when exp rounds to one.
        return [probability, probability === 1 ? Math.expm1(logProbability) : 0];
      });
    }
    const mass = sum(values);
    return values.some(value => value < 0 || value > 1) || Math.abs(mass - 1) > 1e-4
      ? undefined
      : values.map(value => [value / mass, 0]);
  });
  if (!memberTerms.every(terms => terms !== undefined)) {
    return {
      argmaxClass: 0xffffffff,
      validity: 0,
      maximumProbability: NaN,
      margin: NaN,
      normalizedEntropy: NaN,
      meanProbability: Array(classCount).fill(NaN),
      predictiveEntropy: NaN,
      expectedEntropy: NaN,
      mutualInformation: NaN,
      variationRatio: NaN
    };
  }
  const classTotals = cell[0].map((_, classIndex) =>
    sumWithResidual(memberTerms.flatMap(terms => terms[classIndex]))
  );
  const meanProbability = classTotals.map(([high, low]) => (high + low) / cell.length);
  const rankedClasses = classTotals
    .map((_, classIndex) => classIndex)
    .sort((first, second) => {
      const [firstHigh, firstLow] = classTotals[first];
      const [secondHigh, secondLow] = classTotals[second];
      return secondHigh - firstHigh || secondLow - firstLow;
    });
  const [winner, runnerUp] = rankedClasses;
  const [bestHigh, bestLow] = classTotals[winner];
  const [runnerUpHigh, runnerUpLow] = classTotals[runnerUp];
  const argmaxClass = cell.length === 1 ? cell[0].indexOf(Math.max(...cell[0])) : winner;
  const predictiveEntropy = entropy(meanProbability);
  const expectedEntropy =
    sum(memberTerms.map(terms => entropy(terms.map(([high, low]) => high + low)))) / cell.length;
  const votes = Array<number>(classCount).fill(0);
  cell.forEach(member => votes[member.indexOf(Math.max(...member))]++);
  return {
    argmaxClass,
    validity: 1,
    maximumProbability: meanProbability[winner],
    margin: (bestHigh - runnerUpHigh + (bestLow - runnerUpLow)) / cell.length,
    normalizedEntropy: predictiveEntropy / Math.log(classCount),
    meanProbability,
    predictiveEntropy,
    expectedEntropy,
    mutualInformation: Math.max(0, predictiveEntropy - expectedEntropy),
    variationRatio: (cell.length - Math.max(...votes)) / cell.length
  };
}

// Top-label confidence against correctness, with the netcal ECE/MCE weighting convention.
// Each bin is left-closed and right-open, with the final bin also containing exactly 1.
// Calibration bins and confidence statistics use the published float32 surface.
// Brier is scikit-learn's multiclass brier_score_loss(..., scale_by_half=False), also used for C=2.
export function referenceCalibration(
  cells: readonly ConfidenceReferenceCell[],
  labels: readonly number[],
  binCount: number,
  storedConfidence?: readonly number[]
) {
  const bins: {confidence: number; correct: number; brier: number}[][] = Array.from(
    {length: binCount},
    () => []
  );
  cells.forEach((cell, index) => {
    const label = labels[index];
    if (
      !cell.validity ||
      !Number.isInteger(label) ||
      label < 0 ||
      label >= cell.meanProbability.length
    ) {
      return;
    }
    const confidence = storedConfidence?.[index] ?? Math.fround(cell.maximumProbability);
    let bin = binCount - 1;
    while (confidence < bin / binCount) bin--;
    bins[bin].push({
      confidence,
      correct: Number(cell.argmaxClass === label),
      brier: sum(
        cell.meanProbability.map(
          (probability, classIndex) => (probability - Number(classIndex === label)) ** 2
        )
      )
    });
  });
  const binCounts = bins.map(bin => bin.length);
  const meanConfidence = bins.map(bin => sum(bin.map(item => item.confidence)) / bin.length);
  const accuracy = bins.map(bin => sum(bin.map(item => item.correct)) / bin.length);
  const gaps = bins.flatMap((bin, index) =>
    bin.length ? [Math.abs(meanConfidence[index] - accuracy[index])] : []
  );
  const validCount = sum(binCounts);
  return {
    binCounts,
    meanConfidence,
    accuracy,
    validCount,
    expectedCalibrationError:
      sum(
        bins.map((bin, index) =>
          bin.length ? bin.length * Math.abs(meanConfidence[index] - accuracy[index]) : 0
        )
      ) / validCount,
    maximumCalibrationError: validCount ? Math.max(...gaps) : NaN,
    brierScore: sum(bins.flatMap(bin => bin.map(item => item.brier))) / validCount
  };
}

// Negative log likelihood of the predictive mixture after temperature scaling. Use a CPU
// float64 log-sum-exp in unscaled nats. Each term comes from log-softmax, which retains the
// likelihood even when directly exponentiating the true-class logit would underflow.
export function referenceNegativeLogLikelihood(
  cells: readonly PredictionCell[],
  labels: readonly number[],
  temperature: number
): number {
  const losses = cells.flatMap((cell, index) => {
    const label = labels[index];
    if (
      !Number.isInteger(label) ||
      label < 0 ||
      label >= cell[0].length ||
      cell.some(member => member.some(value => !Number.isFinite(value)))
    ) {
      return [];
    }
    const memberLosses = cell.map(member => {
      const winner = member.indexOf(Math.max(...member));
      const largest = member[winner];
      const shifted = member.map(value => (value - largest) / temperature);
      const tail = sum(
        shifted.flatMap((value, classIndex) => (classIndex === winner ? [] : [Math.exp(value)]))
      );
      return Math.log1p(tail) - shifted[label];
    });
    const smallest = Math.min(...memberLosses);
    const shifted = memberLosses.map(loss => smallest - loss);
    const meanDeficit = -sum(shifted.map(Math.expm1)) / shifted.length;
    const mixtureCorrection =
      meanDeficit < 0.5
        ? -Math.log1p(-meanDeficit)
        : Math.log(shifted.length / sum(shifted.map(Math.exp)));
    return [smallest + mixtureCorrection];
  });
  return sum(losses) / losses.length;
}

function sum(values: readonly number[]): number {
  return values.reduce((total, value) => total + value, 0);
}

/** Float64 Neumaier expansion. Keep both words when comparing near-equal ensemble totals. */
function sumWithResidual(values: readonly number[]): ProbabilityTerms {
  let total = 0;
  let residual = 0;
  for (const value of values) {
    const next = total + value;
    residual += additionResidual(total, value, next);
    total = next;
  }
  const rounded = total + residual;
  return [rounded, additionResidual(total, residual, rounded)];
}

function additionResidual(first: number, second: number, rounded: number): number {
  return Math.abs(first) >= Math.abs(second) ? first - rounded + second : second - rounded + first;
}

function entropy(probabilities: readonly number[]): number {
  return probabilities.reduce(
    (total, probability) => (probability > 0 ? total - probability * Math.log(probability) : total),
    0
  );
}
