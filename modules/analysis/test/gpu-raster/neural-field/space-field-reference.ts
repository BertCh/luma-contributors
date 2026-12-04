// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPURasterNeuralFieldModel} from '../../../src/raster-analysis/neural-field/index';

export const SPACE_FIELD_GRID: GPURasterMetadata = {
  width: 2,
  height: 1,
  affine: [1, 0, 0, 0, 1, 0],
  pixelInterpretation: 'point'
};
export const SPACE_FIELD_MODEL = {
  bandCount: 2,
  encoding: {kind: 'siren'},
  hiddenWidths: [1],
  temporalLayout: 'aligned-frames'
} as const satisfies GPURasterNeuralFieldModel;

// The next acquisition crosses the low-word wrap, and all four times alias in absolute float64.
export const SPACE_FIELD_ORIGIN = (1n << 58n) + 0xfffffffen;
export const SPACE_FIELD_TIMES = [
  SPACE_FIELD_ORIGIN,
  SPACE_FIELD_ORIGIN + 3n,
  SPACE_FIELD_ORIGIN + 8n,
  SPACE_FIELD_ORIGIN + 12n
] as const;
export const SPACE_FIELD_TRUTH = Float32Array.of(0.5, 0, 0.75, 0, 1, -0.5, 0.125, 0.75);
export const SPACE_FIELD_INITIAL = Float32Array.of(0.5, 0, 0.25, 0, 1, -0.5, 0.125, 0.75);
export const SPACE_FIELD_MASK = Uint32Array.of(1, 1, 0, 1, 1, 1, 1, 1);
export const SPACE_FIELD_LEARNING_RATE = 1 / 16;

function getHiddenPhase(weights: Float32Array, horizontal: number, time: number): number {
  return weights[0] * horizontal + weights[2] * time + weights[3];
}

/** Direct analytic evaluation of the one-neuron fixture on the two training cell centers. */
export function evaluateSpaceField(weights: Float32Array, offsetTicks: number): number[] {
  return [-0.5, 0.5].flatMap(horizontal => {
    const hidden = Math.sin(getHiddenPhase(weights, horizontal, offsetTicks / 12));
    return [weights[4] * hidden + weights[6], weights[5] * hidden + weights[7]];
  });
}

/** A full batch with one masked observation and a different nonfinite band in two more. */
export function fitSpaceFieldReference() {
  const offsets = [0, 3, 8, 12];
  const horizontalCoordinates = [-0.5, 0.5];
  const samples = Float32Array.from(
    offsets.flatMap(offset => evaluateSpaceField(SPACE_FIELD_TRUTH, offset))
  );
  samples.set([999, -999], 4);
  samples.set([999, NaN], 8);
  samples.set([NaN, 999], 14);
  const gradients = new Float64Array(SPACE_FIELD_INITIAL.length);
  // Keep both early cells, the right cells at ticks 3 and 8, and the left cell at tick 12.
  const acceptedObservations = [0, 1, 3, 5, 6];
  const validValueCount = 2 * acceptedObservations.length;
  let initialLoss = 0;
  for (const observationIndex of acceptedObservations) {
    const horizontal = horizontalCoordinates[observationIndex % 2];
    const time = offsets[Math.floor(observationIndex / 2)] / 12;
    const [first, second] = samples.subarray(2 * observationIndex, 2 * observationIndex + 2);
    const phase = getHiddenPhase(SPACE_FIELD_INITIAL, horizontal, time);
    const hidden = Math.sin(phase);
    const residuals = [hidden + 0.125 - first, -0.5 * hidden + 0.75 - second];
    const phaseGradient =
      (2 * Math.cos(phase) * (residuals[0] - 0.5 * residuals[1])) / validValueCount;
    gradients[0] += phaseGradient * horizontal;
    gradients[2] += phaseGradient * time;
    gradients[3] += phaseGradient;
    for (const [bandIndex, residual] of residuals.entries()) {
      const outputGradient = (2 * residual) / validValueCount;
      gradients[4 + bandIndex] += outputGradient * hidden;
      gradients[6 + bandIndex] += outputGradient;
      initialLoss += residual ** 2 / validValueCount;
    }
  }
  // With both decays zero and epsilon one, the first update is -rate * g / (|g| + 1).
  const weights = SPACE_FIELD_INITIAL.map(
    (weight, index) =>
      weight - (SPACE_FIELD_LEARNING_RATE * gradients[index]) / (Math.abs(gradients[index]) + 1)
  );
  const finalPredictions = offsets.flatMap(offset => evaluateSpaceField(weights, offset));
  const finalLoss = acceptedObservations.reduce(
    (sum, observation) =>
      sum +
      ((finalPredictions[2 * observation] - samples[2 * observation]) ** 2 +
        (finalPredictions[2 * observation + 1] - samples[2 * observation + 1]) ** 2) /
        validValueCount,
    0
  );
  return {samples, weights, history: [initialLoss, finalLoss]};
}
