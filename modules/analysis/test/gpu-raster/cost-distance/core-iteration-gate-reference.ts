// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * A test process improves for a known number of rounds, then reaches an idempotent fixed point.
 * Derive logical rounds from that sequence and physical rounds from the closing group boundary.
 */
export function computeIterationGateReference(
  maximumIterations: number,
  groupSize: number,
  improvingRounds: number
) {
  const converged = improvingRounds < maximumIterations;
  const iterationCount = Math.min(maximumIterations, improvingRounds + 1);
  return {
    dispatchedRounds: Math.min(
      maximumIterations,
      Math.ceil(iterationCount / groupSize) * groupSize
    ),
    status: [0, 0, iterationCount, Number(converged)],
    iterationLimitReached: Number(!converged)
  };
}
