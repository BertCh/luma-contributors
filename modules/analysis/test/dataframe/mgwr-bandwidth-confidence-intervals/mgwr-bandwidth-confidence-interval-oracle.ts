// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Evaluation = readonly [bandwidth: number, score: number];

/** Independent float64 normalization and rank-prefix oracle for a finite candidate set. */
export function getReferenceBandwidthBounds(
  evaluations: readonly Evaluation[],
  level = 0.95,
  selectedBandwidth = NaN
): [number, number] {
  const finite = evaluations.filter(
    ([bandwidth, score]) => bandwidth > 0 && Number.isFinite(bandwidth) && Number.isFinite(score)
  );
  const unique = finite.filter(
    ([bandwidth], index) => finite.findIndex(([other]) => other === bandwidth) === index
  );
  if (!unique.length || !(level > 0 && level <= 1)) return [NaN, NaN];
  const ranked = unique.sort(
    ([leftBandwidth, leftScore], [rightBandwidth, rightScore]) =>
      leftScore - rightScore ||
      Number(rightBandwidth === selectedBandwidth) - Number(leftBandwidth === selectedBandwidth) ||
      leftBandwidth - rightBandwidth
  );
  const weights = ranked.map(([, score]) => Math.exp(-(score - ranked[0][1]) / 2));
  const sum = weights.reduce((total, weight) => total + weight, 0);
  let cumulativeProbability = 0;
  const crossing = weights.findIndex(weight => {
    cumulativeProbability += weight / sum;
    return cumulativeProbability >= level;
  });
  const prefix = level === 1 || crossing < 0 ? ranked : ranked.slice(0, crossing + 1);
  const distances = prefix.map(([bandwidth]) => bandwidth);
  return [Math.min(...distances), Math.max(...distances)];
}

/** Four distinct finite scores with relative weights 1, 1/2, 1/4 and 1/8. */
export function makeWeightedBandwidthEvaluations(): Evaluation[] {
  return [
    [100, 1000000 + 6 * Math.LN2],
    [20, 1000000 + 4 * Math.LN2],
    [40, 1000000],
    [60, 1000000 + 2 * Math.LN2],
    [40, 1000000],
    [200, NaN],
    [-1, 0]
  ];
}

export const ROW_COUNT = 8;
export const LOCAL_BANDWIDTH = 1;
export const SHARED_BANDWIDTH = 65536;

/** Two groups of four co-located observations with opposite slopes and equal initial means. */
export function makeTwoClusterInput() {
  return {
    positions: Float32Array.of(0, 0, 0, 0, 0, 0, 0, 0, 16, 0, 16, 0, 16, 0, 16, 0),
    predictors: Float32Array.of(1, 1, 1, -1, 1, 1, 1, -1),
    response: Float32Array.of(1, 1, 1, -3, -1, -1, -1, 3),
    parameters: Float32Array.of(1e-6, LOCAL_BANDWIDTH, LOCAL_BANDWIDTH),
    bandwidthCandidates: Float32Array.of(
      LOCAL_BANDWIDTH,
      SHARED_BANDWIDTH,
      LOCAL_BANDWIDTH,
      LOCAL_BANDWIDTH
    )
  };
}

/** Closed-form forward check for the two intercept searches, with the predictor fixed local. */
export function getTwoClusterInterceptEvaluations(sweep: 1 | 2): Evaluation[] {
  // Global OLS starts at zero (sum(y) = sum(x*y) = 0). The first intercept fit also
  // vanishes at both bandwidths. The local slope in A is (1 + 1 + 1 + 3) / 4,
  // and the local slope in B is its negative.
  const partialMean = sweep === 1 ? 0 : -0.75;
  // For group A the partial responses are [1, 1, 1, -3], then [-0.5, -0.5, -0.5, -1.5].
  // Group B has the opposite sign, with the same within-group sum of squares.
  const withinGroupSquares = sweep === 1 ? 12 : 0.75;
  return [LOCAL_BANDWIDTH, SHARED_BANDWIDTH].map(bandwidth => {
    const crossWeight = bandwidth <= 16 ? 0 : (1 - (16 / bandwidth) ** 2) ** 2;
    const trace = ROW_COUNT / (4 * (1 + crossWeight));
    const meanResidual = (2 * crossWeight * partialMean) / (1 + crossWeight);
    const residualVariance = (2 * withinGroupSquares) / ROW_COUNT + meanResidual ** 2;
    const score =
      ROW_COUNT * Math.log(2 * Math.PI * residualVariance) +
      (ROW_COUNT * (ROW_COUNT + trace)) / (ROW_COUNT - trace - 2);
    return [bandwidth, score] as const;
  });
}
