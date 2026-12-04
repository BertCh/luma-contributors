// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type ReferenceWorld = {arrivals: readonly number[]; converged: number};

/** Closed form for the two disconnected unit-length corridors and the seed-only capacity exit. */
export function getParallelWorldsReference() {
  // A unit head rate gives a unit time eastward. For the ratio-two ellipse, its eccentricity
  // is sqrt(1 - 1/4), and the backing rate is (1 - e) / (1 + e). Crossing one metre takes 1/R.
  const eccentricity = Math.sqrt(3) / 2;
  const backingTime = (1 + eccentricity) / (1 - eccentricity);
  // One round reaches the neighbour. The second round returns to a seed already at zero.
  const converged = {
    iterationCount: 2,
    converged: 1,
    iterationLimitReached: 0,
    candidateOverflow: 0
  };
  return {
    west: {
      arrivals: [0, 1, Infinity, Infinity, Infinity],
      directions: [0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
      ...converged
    },
    dual: {
      arrivals: [0, Infinity, Infinity, Infinity, 0],
      directions: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0,
      candidateOverflow: 1
    },
    east: {
      arrivals: [Infinity, Infinity, Infinity, backingTime, 0],
      directions: [0, 0, 0, 0, 0, 0, -1, 0, 0, 0],
      ...converged
    }
  };
}

/** Count directly from independent arrival results, without the GPU event or moment outputs. */
export function foldParallelWorldsReference(
  worlds: readonly ReferenceWorld[],
  cellCount: number,
  deadline: number
) {
  const eligible = worlds.filter(world => world.converged === 1);
  const validCount = Array<number>(cellCount).fill(eligible.length);
  const probability = validCount.map((count, cell) => {
    if (count === 0) return NaN;
    const reached = eligible.filter(
      ({arrivals}) => Number.isFinite(arrivals[cell]) && arrivals[cell] <= deadline
    ).length;
    return reached / count;
  });
  return {validCount, probability};
}
