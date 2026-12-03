// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** The fixture has normal = sun = eye = +Z, unit roughness and no metal. */
export function getRelightOracle(): Record<string, number[]> {
  const albedo = [0.77, 0.65, 0.44];
  const sky = 1 / 4;
  // At this single angle Smith visibility times incidence is 1/4 and GGX density is 1/pi.
  // The normal-incidence Fresnel coefficient is 1/25, leaving 24/25 for diffuse light.
  const relitColors = [2, 1, 0].flatMap(beam => [
    ...albedo.map(channel => sky * channel + beam * (0.96 * channel + 0.01) / Math.PI),
    0.97
  ]);
  return {
    relitColors: [...relitColors, NaN, NaN, NaN, 0],
    validity: [1, 1, 1, 0],
    candidateOverflow: [1],
    inputIncomplete: [1],
    invalidCount: [1],
    approximation: [0]
  };
}

/** Each centre line cuts a sphere through a diameter of length 1/2 m. */
export function getWalkableOracle(): Record<string, number[]> {
  const floor = 1 / 2 + 1 / 4;
  const obstacleBottom = 3 / 2 - 1 / 4;
  const headroom = [4 - floor, 4 - floor, obstacleBottom - floor];
  const validity = headroom.map(gap => Number(gap >= 1));
  return {
    occupancy: [1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0],
    elevation: validity.map(walkable => (walkable ? floor : NaN)),
    slowness: validity.map(walkable => (walkable ? 2 : NaN)),
    validity,
    regionLabels: [0, 0, 0xffffffff],
    invalidCount: [0],
    unresolvedCount: [0],
    candidateOverflow: [0],
    approximation: [1],
    // The single edge hooks cell 1 to cell 0 in round one. Round two confirms no changes.
    iterationCount: [2],
    converged: [1],
    iterationLimitReached: [0],
    complete: [1]
  };
}

/** Optimizer state supplied to the one-pixel replay, independently tabulated. */
export function getTrainingStateBefore(resumed: boolean): Record<string, number[]> {
  const weights = [0, 0, 1, 0, 0.5, 0.5, 0, 0, 0, 1, 0, 0, 0, 0.5, 0.5, 0, 0, 0];
  const magnitudes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18];
  return {
    weights,
    firstMoment: magnitudes.map(value => (resumed ? value * (-1) ** (value - 1) / 64 : 0)),
    secondMoment: magnitudes.map(value => (resumed ? value / 128 : 0)),
    lossHistory: resumed ? [0.375, NaN, NaN] : [NaN, NaN],
    iterationCount: [resumed ? 1 : 0],
    converged: [0],
    iterationLimitReached: [0],
    optimizerInvalidCount: [0]
  };
}

/** One pixel at the Gaussian means; geometric derivatives vanish. Derive L1 in closed form. */
export function getTrainingOracle(refuse: boolean): Record<string, number[]> {
  const before = getTrainingStateBefore(refuse);
  const rawGradient = [
    -1 / 12, 0, 1 / 12, 1 / 6, 0, 0, 0, 0, 0,
    -1 / 6, 0, 1 / 6, -1 / 2, 0, 0, 0, 0, 0
  ];
  // With both RGB layers present, loss = (1 - nearAlpha + (1 - nearAlpha) * farAlpha) / 3.
  // The derivative of each logit is the physical alpha derivative times 1/4.
  const parameterGradient = rawGradient.map((value, word) => (word % 9 === 3 ? value / 4 : value));
  const missing = rawGradient.map(() => NaN);
  return {
    renderedColors: [1 / 2, 0, refuse ? 0 : 1 / 4],
    loss: [refuse ? NaN : 1 / 4],
    gradients: refuse ? missing : rawGradient,
    optimizerGradients: refuse ? missing : parameterGradient,
    complete: [refuse ? 0 : 1],
    invalidCount: [0],
    candidateOverflow: [refuse ? 1 : 0],
    approximation: [1],
    weights: refuse
      ? before.weights
      : before.weights.map((value, word) => {
          const gradient = parameterGradient[word];
          return value - gradient / (16 * (Math.abs(gradient) + 1 / 8));
        }),
    firstMoment: refuse ? before.firstMoment : parameterGradient.map(gradient => gradient / 2),
    secondMoment: refuse ? before.secondMoment : parameterGradient.map(gradient => gradient ** 2 / 4),
    lossHistory: refuse ? before.lossHistory : [1 / 4, NaN],
    iterationCount: [1],
    converged: [0],
    iterationLimitReached: [refuse ? 0 : 1],
    optimizerInvalidCount: [refuse ? 1 : 0]
  };
}

/** Two scene spheres on the X axis. Both scene radii at two sigma and pose radii are one. */
export function getCollisionOracle(): Record<string, number[]> {
  const poseCentres = [0, -2, -(2 + 1 / 32768), 5];
  const margins = poseCentres.map(centre => [0, 2].map(splat => ((centre - splat) / 2) ** 2 - 1));
  // The documented contact tolerance is dimensionless and includes small positive separation.
  const counts = margins.map(row => row.filter(margin => margin <= 0.0001).length);
  return {
    collides: [...counts.map(count => Number(count > 0)), 0],
    collisionCount: [...counts.map(count => Math.min(1, count)), 0],
    nearestMargin: [...margins.map(row => Math.min(...row)), NaN],
    validity: [...poseCentres.map(() => 1), 0],
    invalidCount: [1],
    unresolvedCount: [0],
    overflow: [Number(counts.some(count => count > 1))]
  };
}
