// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** @internal One candidate already scored by a component bandwidth search. */
export type MGWRBandwidthEvaluation = {bandwidth: number; score: number};

/** @internal Float64 interval reduction over one component's already computed search evaluations. */
export function getMGWRBandwidthConfidenceBounds(
  evaluations: readonly MGWRBandwidthEvaluation[],
  confidenceLevel: number,
  selectedBandwidth = NaN
): [number, number] | undefined {
  if (!(confidenceLevel > 0 && confidenceLevel <= 1)) return undefined;
  const scores = new Map<number, number>();
  for (const {bandwidth, score} of evaluations) {
    // The public distance is float32, including distances calculated in the CPU golden search.
    const representedBandwidth = Math.fround(bandwidth);
    if (
      representedBandwidth > 0 &&
      Number.isFinite(representedBandwidth) &&
      Number.isFinite(score) &&
      !scores.has(representedBandwidth)
    ) {
      scores.set(representedBandwidth, score);
    }
  }
  const preferredBandwidth = Math.fround(selectedBandwidth);
  const ranked = Array.from(scores).sort(
    ([leftBandwidth, leftScore], [rightBandwidth, rightScore]) =>
      leftScore - rightScore ||
      Number(rightBandwidth === preferredBandwidth) -
        Number(leftBandwidth === preferredBandwidth) ||
      leftBandwidth - rightBandwidth
  );
  if (!ranked.length) return undefined;

  const [bestBandwidth, minimumScore] = ranked[0];
  const weights = ranked.map(([, score]) => Math.exp(0.5 * minimumScore - 0.5 * score));
  const requiredWeight = confidenceLevel * weights.reduce((total, weight) => total + weight, 0);
  let accumulatedWeight = 0;
  let lower = bestBandwidth;
  let upper = bestBandwidth;
  for (const [rank, [bandwidth]] of ranked.entries()) {
    accumulatedWeight += weights[rank];
    lower = Math.min(lower, bandwidth);
    upper = Math.max(upper, bandwidth);
    if (confidenceLevel < 1 && accumulatedWeight >= requiredWeight) break;
  }
  return [lower, upper];
}
