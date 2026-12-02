// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUDenseNetworkControlValues,
  getGPUDenseNetworkLayout,
  initializeGPUDenseNetworkParameters,
  type GPUDenseNetworkLayout
} from '../../../src/analysis-core/dense-network';

type Layer = GPUDenseNetworkLayout['layers'][number];
type Objective =
  | {outputGradients: ArrayLike<number>}
  | {targets: ArrayLike<number>; loss: 'mse' | 'huber'};

/** Row-wise float64 oracle. LayerNorm backward multiplies by the full analytic Jacobian. */
export function evaluateDenseNetworkReference(
  layout: GPUDenseNetworkLayout,
  controls: ArrayLike<number>,
  inputs: ArrayLike<number>,
  parameters: ArrayLike<number>,
  objective?: Objective
) {
  const rowCount = inputs.length / layout.inputWidth;
  const predictions = new Float64Array(rowCount * layout.outputWidth);
  const inputGradients = new Float64Array(inputs.length);
  const parameterGradients = new Float64Array(layout.parameterCount);
  let meanLoss = 0;

  for (let row = 0; row < rowCount; row++) {
    let values = Array.from(
      {length: layout.inputWidth},
      (_, channel) => inputs[row * layout.inputWidth + channel]
    );
    const cache = layout.layers.map((layer, layerIndex) => {
      const {width, weightOffset, biasOffset, scaleOffset, shiftOffset} = layer;
      const previous = values;
      const affine = Array.from(
        {length: width},
        (_, channel) =>
          previous.reduce(
            (total, input, inputChannel) =>
              total + input * parameters[weightOffset + inputChannel * width + channel],
            0
          ) + parameters[biasOffset + channel]
      );
      const mean = affine.reduce((total, value) => total + value, 0) / width;
      const variance = affine.reduce((total, value) => total + (value - mean) ** 2, 0) / width;
      const standardDeviation = Math.sqrt(variance + controls[2 * layerIndex + 1]);
      const normalized = affine.map(value => (value - mean) / standardDeviation);
      const activationInputs =
        scaleOffset === undefined
          ? affine
          : normalized.map(
              (value, channel) =>
                value * parameters[scaleOffset + channel] + parameters[shiftOffset! + channel]
            );
      const frequency = controls[2 * layerIndex];
      values = activationInputs.map(value => getActivation(layer.activation, value, frequency));
      return {previous, normalized, standardDeviation, activationInputs, frequency};
    });

    const outputStart = row * layout.outputWidth;
    predictions.set(values, outputStart);
    if (!objective) continue;
    let upstream = values.map((value, channel) => {
      const position = outputStart + channel;
      if ('outputGradients' in objective) return objective.outputGradients[position];
      const residual = value - objective.targets[position];
      const magnitude = Math.abs(residual);
      const delta = controls[2 * layout.layers.length];
      if (objective.loss === 'mse') {
        meanLoss += residual ** 2 / predictions.length;
        return (2 * residual) / predictions.length;
      }
      if (magnitude <= delta) {
        meanLoss += (0.5 * residual ** 2) / predictions.length;
        return residual / predictions.length;
      }
      meanLoss += (delta * (magnitude - delta / 2)) / predictions.length;
      return (Math.sign(residual) * delta) / predictions.length;
    });

    for (let layerIndex = layout.layers.length - 1; layerIndex >= 0; layerIndex--) {
      const layer = layout.layers[layerIndex];
      const {width, inputWidth, weightOffset, biasOffset, scaleOffset, shiftOffset} = layer;
      const {previous, normalized, standardDeviation, activationInputs, frequency} =
        cache[layerIndex];
      const afterNorm = activationInputs.map(
        (value, channel) => upstream[channel] * getDerivative(layer.activation, value, frequency)
      );
      let affineGradient = afterNorm;
      if (scaleOffset !== undefined && shiftOffset !== undefined) {
        const gainGradient = afterNorm.map((gradient, channel) => {
          parameterGradients[scaleOffset + channel] += normalized[channel] * gradient;
          parameterGradients[shiftOffset + channel] += gradient;
          return parameters[scaleOffset + channel] * gradient;
        });
        affineGradient = normalized.map((inputNormalized, inputChannel) =>
          gainGradient.reduce((total, gradient, outputChannel) => {
            const jacobian =
              ((outputChannel === inputChannel ? 1 : 0) -
                (1 + inputNormalized * normalized[outputChannel]) / width) /
              standardDeviation;
            return total + gradient * jacobian;
          }, 0)
        );
      }
      const previousGradients = new Array<number>(inputWidth).fill(0);
      for (const [channel, gradient] of affineGradient.entries()) {
        parameterGradients[biasOffset + channel] += gradient;
        for (let inputChannel = 0; inputChannel < inputWidth; inputChannel++) {
          const index = weightOffset + inputChannel * width + channel;
          parameterGradients[index] += gradient * previous[inputChannel];
          previousGradients[inputChannel] += gradient * parameters[index];
        }
      }
      upstream = previousGradients;
    }
    inputGradients.set(upstream, row * layout.inputWidth);
  }
  return {predictions, parameterGradients, inputGradients, meanLoss};
}

function getActivation(activation: Layer['activation'], value: number, frequency: number): number {
  switch (activation) {
    case 'relu':
      return Math.max(0, value);
    case 'gelu':
      return value / (1 + Math.exp(-getGeluArgument(value)));
    case 'sine':
      return Math.sin(frequency * value);
    case 'tanh':
      return Math.tanh(value);
    case 'sigmoid':
      return 1 / (1 + Math.exp(-value));
    case 'identity':
      return value;
  }
}

function getDerivative(activation: Layer['activation'], value: number, frequency: number): number {
  switch (activation) {
    case 'relu':
      return Number(value > 0);
    case 'gelu': {
      const slope = Math.sqrt(8 / Math.PI) * (1 + 3 * 0.044715 * value ** 2);
      const argument = getGeluArgument(value);
      const probability = 1 / (1 + Math.exp(-argument));
      const complement = 1 / (1 + Math.exp(argument));
      return probability * (1 + value * slope * complement);
    }
    case 'sine':
      return frequency * Math.cos(frequency * value);
    case 'tanh':
      return 1 / Math.cosh(value) ** 2;
    case 'sigmoid': {
      const tail = Math.exp(-Math.abs(value));
      return tail / (1 + tail) ** 2;
    }
    case 'identity':
      return 1;
  }
}

function getGeluArgument(value: number): number {
  return Math.sqrt(8 / Math.PI) * (value + 0.044715 * value ** 3);
}

export function getReferenceAdamHistory(
  layout: GPUDenseNetworkLayout,
  controls: Float32Array,
  input: Float32Array,
  initial: Float32Array,
  targets: Float32Array,
  settings: {steps: number; learningRate: number; beta1: number; beta2: number; epsilon: number}
): number[] {
  const {steps, learningRate, beta1, beta2, epsilon} = settings;
  const model = Float64Array.from(initial);
  const firstMoment = new Float64Array(model.length);
  const secondMoment = new Float64Array(model.length);
  const history: number[] = [];
  for (let step = 0; step <= steps; step++) {
    const {meanLoss, parameterGradients} = evaluateDenseNetworkReference(
      layout,
      controls,
      input,
      model,
      {targets, loss: 'mse'}
    );
    history.push(meanLoss);
    if (step === steps) break;
    for (const [index, gradient] of parameterGradients.entries()) {
      firstMoment[index] = beta1 * firstMoment[index] + (1 - beta1) * gradient;
      secondMoment[index] = beta2 * secondMoment[index] + (1 - beta2) * gradient ** 2;
      const correctedFirst = firstMoment[index] / (1 - beta1 ** (step + 1));
      const correctedSecond = secondMoment[index] / (1 - beta2 ** (step + 1));
      model[index] -= (learningRate * correctedFirst) / (Math.sqrt(correctedSecond) + epsilon);
    }
  }
  return history;
}

/** A fixed, smooth scalar field sampled on a 5-by-5 grid. */
export function createDenseNetworkTrainingCase() {
  const rowCount = 25;
  const layers = [
    {width: 16, activation: 'tanh'},
    {width: 16, activation: 'tanh'},
    {width: 1}
  ] as const;
  const layout = getGPUDenseNetworkLayout(2, layers);
  const inputs = new Float32Array(rowCount * 2);
  const targets = new Float32Array(rowCount);
  for (let row = 0; row < rowCount; row++) {
    const horizontal = ((row % 5) - 2) / 2;
    const vertical = (Math.floor(row / 5) - 2) / 2;
    inputs.set([horizontal, vertical], 2 * row);
    targets[row] = 0.4 * horizontal - 0.3 * vertical + 0.25 * horizontal * vertical + 0.1;
  }
  const controls = getGPUDenseNetworkControlValues(layout);
  const initial = initializeGPUDenseNetworkParameters(layout, [192, 81]);
  const settings = {steps: 48, learningRate: 0.018, beta1: 0.9, beta2: 0.99, epsilon: 1e-6};
  return {rowCount, layers, layout, inputs, targets, controls, initial, settings};
}
