// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type ForwardSettings = {
  temperature: number;
  distanceSmoothing: number;
};

export type AccessibilityOracleInput = ForwardSettings & {
  positions: ArrayLike<number>;
  observations: ArrayLike<number>;
  facilities: ArrayLike<number>;
  mask?: ArrayLike<number>;
};

/** Independent double-precision forward model with native expm1/log1p and Math.hypot. */
export function predictAccessibilityOnCPU(
  positions: ArrayLike<number>,
  facilities: ArrayLike<number>,
  {temperature, distanceSmoothing}: ForwardSettings
): number[] {
  return Array.from({length: positions.length / 2}, (_, observation) => {
    const distances = Array.from({length: facilities.length / 2}, (_, facility) =>
      Math.hypot(
        positions[2 * observation] - facilities[2 * facility],
        positions[2 * observation + 1] - facilities[2 * facility + 1],
        distanceSmoothing
      )
    );
    const minimum = Math.min(...distances);
    const meanWeightDifference =
      distances.reduce((sum, distance) => sum + Math.expm1((minimum - distance) / temperature), 0) /
      distances.length;
    return minimum - temperature * Math.log1p(meanWeightDifference);
  });
}

export function computeAccessibilityLossOnCPU({
  positions,
  observations,
  facilities,
  mask,
  temperature,
  distanceSmoothing
}: AccessibilityOracleInput): number {
  const predictions = predictAccessibilityOnCPU(positions, facilities, {
    temperature,
    distanceSmoothing
  });
  let squaredError = 0;
  let validCount = 0;
  for (const [observation, prediction] of predictions.entries()) {
    const observed = observations[observation];
    if (
      mask?.[observation] === 0 ||
      !Number.isFinite(observed) ||
      observed < 0 ||
      observed > 1e12 ||
      !(Math.abs(positions[observation * 2]) <= 1e12) ||
      !(Math.abs(positions[observation * 2 + 1]) <= 1e12)
    ) {
      continue;
    }
    squaredError += (prediction - observed) ** 2;
    validCount++;
  }
  return squaredError / (2 * validCount);
}

/** Evaluates only perturbed forward losses, independently of the production adjoint. */
export function differentiateAccessibilityLossOnCPU(
  input: AccessibilityOracleInput,
  increment = 1e-4
): number[] {
  return Array.from(input.facilities, (value, coordinate) => {
    const perturbed = Array.from(input.facilities);
    perturbed[coordinate] = value + increment;
    const upper = computeAccessibilityLossOnCPU({...input, facilities: perturbed});
    perturbed[coordinate] = value - increment;
    const lower = computeAccessibilityLossOnCPU({...input, facilities: perturbed});
    return (upper - lower) / (2 * increment);
  });
}

/** Textbook Adam on the finite-difference gradients, with production's fixed beta and epsilon. */
export function fitAccessibilityOnCPU(
  input: AccessibilityOracleInput,
  learningRate: number,
  maximumIterations: number
): {facilities: number[]; lossHistory: number[]} {
  const facilities = Array.from(input.facilities);
  const firstMoment = facilities.map(() => 0);
  const secondMoment = facilities.map(() => 0);
  const lossHistory = [computeAccessibilityLossOnCPU(input)];
  for (let iterationCount = 1; iterationCount <= maximumIterations; iterationCount++) {
    const gradients = differentiateAccessibilityLossOnCPU({...input, facilities});
    for (const [coordinate, gradient] of gradients.entries()) {
      firstMoment[coordinate] = 0.9 * firstMoment[coordinate] + 0.1 * gradient;
      secondMoment[coordinate] = 0.999 * secondMoment[coordinate] + 0.001 * gradient ** 2;
      const correctedFirst = firstMoment[coordinate] / (1 - 0.9 ** iterationCount);
      const correctedSecond = secondMoment[coordinate] / (1 - 0.999 ** iterationCount);
      facilities[coordinate] -=
        (learningRate * correctedFirst) / (Math.sqrt(correctedSecond) + 1e-8);
    }
    lossHistory.push(computeAccessibilityLossOnCPU({...input, facilities}));
  }
  return {facilities, lossHistory};
}

export function createAccessibilityTwinExperiment() {
  const positions = Float32Array.of(
    -3.4,
    -1.3,
    -2.3,
    0.4,
    -1.1,
    -1.5,
    -1.8,
    -2.0,
    -2.6,
    -0.2,
    -0.6,
    0.1,
    0.6,
    0.4,
    1.6,
    1.8,
    2.6,
    2.3,
    3.4,
    0.7,
    2.0,
    0.2,
    3.1,
    1.9
  );
  const truth = Float32Array.of(-2, -0.8, 2.3, 1.1);
  const facilities = Float32Array.of(-1.65, -1.15, 1.95, 1.45);
  const temperature = Math.fround(0.6);
  const distanceSmoothing = Math.fround(0.15);
  const learningRate = Math.fround(0.08);
  const observations = Float32Array.from(
    predictAccessibilityOnCPU(positions, truth, {temperature, distanceSmoothing})
  );
  return {positions, truth, facilities, temperature, distanceSmoothing, learningRate, observations};
}
