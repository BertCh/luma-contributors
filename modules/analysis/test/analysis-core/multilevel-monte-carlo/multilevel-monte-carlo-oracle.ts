// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getCounterRandomSample} from '../../../src/analysis-core/counter-random-stream/counter-random-stream-numerics';

type ForwardModel = (level: number, scenario: number, sampleIndex: number) => number;

export function summarizeSamples(samples: readonly number[]) {
  const mean = samples.reduce((sum, sampleValue) => sum + sampleValue, 0) / samples.length;
  const variance =
    samples.reduce((sum, sampleValue) => sum + (sampleValue - mean) ** 2, 0) / (samples.length - 1);
  return {mean, variance};
}

export function fitControlCoefficient(coarse: readonly number[], fine: readonly number[]): number {
  const {mean: coarseMean, variance: coarseVariance} = summarizeSamples(coarse);
  const {mean: fineMean} = summarizeSamples(fine);
  if (coarseVariance === 0) return 0;
  const crossSum = coarse.reduce(
    (sum, sampleValue, index) => sum + (sampleValue - coarseMean) * (fine[index] - fineMean),
    0
  );
  return crossSum / ((coarse.length - 1) * coarseVariance);
}

/** Inverts the cost/variance curve, clipped at both bounds, by bisection. */
export function allocateSamples(
  variances: readonly number[],
  costs: readonly number[],
  targetMSE: number,
  cap: number
): number[] {
  const countWeights = variances.map((variance, index) => Math.sqrt(variance / costs[index]));
  const positiveWeights = countWeights.filter(weight => weight > 0);
  if (variances.reduce((sum, variance) => sum + variance / 2, 0) <= targetMSE) {
    return variances.map(() => 2);
  }
  if (variances.reduce((sum, variance) => sum + variance / cap, 0) >= targetMSE) {
    return variances.map(variance => (variance > 0 ? cap : 2));
  }
  let lower = 0;
  let upper = cap / Math.min(...positiveWeights);
  for (let iteration = 0; iteration < 96; iteration++) {
    const middle = (lower + upper) / 2;
    const mse = variances.reduce((sum, variance, index) => {
      return sum + variance / Math.max(2, Math.min(cap, middle * countWeights[index]));
    }, 0);
    if (mse > targetMSE) lower = middle;
    else upper = middle;
  }
  return countWeights.map(weight => {
    const count = upper * weight;
    // Give an exact integer quota room for a few float64 rounding errors in the bisection.
    const roundingTolerance = 8 * Number.EPSILON * Math.max(1, count);
    return Math.max(2, Math.min(cap, Math.ceil(count - roundingTolerance)));
  });
}

export function computeMonteCarloReference(options: {
  model: ForwardModel;
  costs: readonly number[];
  pilotSampleCount: number;
  maximumSampleCount: number;
  targetMSE: number;
  scenarioOffset: number;
  coarseMean?: number;
}) {
  const {
    model,
    costs,
    pilotSampleCount,
    maximumSampleCount,
    targetMSE,
    scenarioOffset,
    coarseMean
  } = options;
  const controlVariate = coarseMean !== undefined;
  const termCount = controlVariate ? 1 : costs.length;
  const termCost = controlVariate
    ? [costs[0] + costs[1]]
    : costs.map((cost, index) => cost + (index === 0 ? 0 : costs[index - 1]));
  const fitCount = controlVariate && pilotSampleCount >= 4 ? Math.floor(pilotSampleCount / 2) : 0;
  let coefficient = 0;
  function evaluate(term: number, production: boolean, count: number, firstPath = 0): number[] {
    const scenario = scenarioOffset + 2 * term + Number(production);
    return Array.from({length: count}, (_, path) => {
      const index = firstPath + path;
      if (coarseMean !== undefined) {
        return model(1, scenario, index) - coefficient * (model(0, scenario, index) - coarseMean);
      }
      const fine = model(term, scenario, index);
      return term === 0 ? fine : fine - model(term - 1, scenario, index);
    });
  }
  if (fitCount > 0) {
    const indices = Array.from({length: fitCount}, (_, index) => index);
    coefficient = fitControlCoefficient(
      indices.map(index => model(0, scenarioOffset, index)),
      indices.map(index => model(1, scenarioOffset, index))
    );
  }
  const pilotVariance = Array.from(
    {length: termCount},
    (_, term) =>
      summarizeSamples(evaluate(term, false, pilotSampleCount - fitCount, fitCount)).variance
  );
  const sampleCount = allocateSamples(pilotVariance, termCost, targetMSE, maximumSampleCount);
  const moments = sampleCount.map((count, term) => summarizeSamples(evaluate(term, true, count)));
  return {
    mean: moments.map(moment => moment.mean),
    variance: moments.map(moment => moment.variance),
    pilotVariance,
    sampleCount,
    estimate: moments.reduce((sum, moment) => sum + moment.mean, 0),
    estimatedMSE: moments.reduce(
      (sum, moment, term) => sum + moment.variance / sampleCount[term],
      0
    ),
    estimatedCost: termCost.reduce(
      (sum, cost, term) => sum + cost * (pilotSampleCount + sampleCount[term]),
      0
    ),
    controlCoefficient: coefficient
  };
}

/** Shares only the pre-existing random stream. Estimation uses float64 two-pass moments. */
export function drawSign(
  seed: number,
  scenario: number,
  sampleIndex: number,
  draw: number
): number {
  const {uint32} = getCounterRandomSample({seed, scenario, cell: sampleIndex, step: 9, draw});
  return uint32 < 0x80000000 ? -1 : 1;
}
