// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** @internal Reduce independently fitted float64 coefficients and round the reported bounds once. */
export function getMGWRCoefficientConfidenceIntervalOnCPU(
  draws: readonly Float64Array[],
  confidenceLevel: number,
  iterationLimitReached: boolean
) {
  const coefficientCount = draws[0].length;
  const bounds = new Float32Array(coefficientCount * 2).fill(NaN);
  const validity = new Uint32Array(coefficientCount);
  const validCount = new Uint32Array(coefficientCount);
  const validLevel = confidenceLevel > 0 && confidenceLevel <= 1;
  const lastRank = draws.length - 1;
  const tailPosition = (1 - confidenceLevel) * 0.5 * lastRank;
  const tailRank = Math.floor(tailPosition);
  const fraction = tailPosition - tailRank;
  for (let coefficient = 0; coefficient < coefficientCount; coefficient++) {
    const values = draws.map(draw => draw[coefficient]).filter(Number.isFinite);
    validCount[coefficient] = values.length;
    if (!validLevel || values.length !== draws.length) continue;
    values.sort((left, right) => left - right);
    const interpolate = (endpoint: number, inward: number) =>
      values[endpoint] * (1 - fraction) + values[inward] * fraction;
    bounds[2 * coefficient] = interpolate(tailRank, tailRank + 1);
    bounds[2 * coefficient + 1] = interpolate(lastRank - tailRank, lastRank - tailRank - 1);
    validity[coefficient] = 1;
  }
  return {
    bounds,
    validity,
    validCount,
    status: {iterationLimitReached: Uint32Array.of(Number(iterationLimitReached))}
  };
}
