// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {getPhilox4x32, PHILOX_PURPOSES} from '../../../src/analysis-core/kernels/philox-random';
import type {GPURasterNeuralFieldModel} from '../../../src/raster-analysis/neural-field';

type ReferenceBand = {
  values: Float32Array;
  validity?: Uint32Array;
  noDataValue?: number;
  scale?: number;
  offset?: number;
};

type ReferenceModel = {
  model: GPURasterNeuralFieldModel;
  denseControls: Float32Array;
  frequencies?: Float32Array;
};

export type ReferenceFit = ReferenceModel & {
  width: number;
  height: number;
  gridParameters: Float32Array;
  bands: readonly ReferenceBand[];
  minibatchParameters: Uint32Array;
  initialWeights: Float32Array;
  adamParameters: Float32Array;
  batchSize: number;
  maximumIterations: number;
};

type Layer = {
  inputWidth: number;
  width: number;
  weightOffset: number;
  biasOffset: number;
  transform: 'linear' | 'tanh' | 'sine';
  frequency: number;
};
type Shape = {featureCount: number; layers: Layer[]};

const roundFloat = Math.fround;

function getShape(reference: ReferenceModel): Shape {
  const {model, denseControls} = reference;
  const featureCount = model.encoding.kind === 'fourier' ? 2 * model.encoding.frequencyCount : 2;
  let inputWidth = featureCount;
  let weightOffset = 0;
  const widths = [...model.hiddenWidths, model.bandCount];
  const layers = widths.map((width, index): Layer => {
    const biasOffset = weightOffset + inputWidth * width;
    const result: Layer = {
      inputWidth,
      width,
      weightOffset,
      biasOffset,
      transform:
        index === widths.length - 1 ? 'linear' : model.encoding.kind === 'siren' ? 'sine' : 'tanh',
      frequency: denseControls[2 * index]
    };
    weightOffset = biasOffset + width;
    inputWidth = width;
    return result;
  });
  return {featureCount, layers};
}

function encodeFeatures(
  cell: number,
  width: number,
  grid: Float32Array,
  frequencies?: Float32Array
): Float32Array {
  const column = cell % width;
  const row = Math.floor(cell / width);
  const horizontal = roundFloat(
    roundFloat(roundFloat(column * grid[0]) + roundFloat(row * grid[1])) + grid[2]
  );
  const vertical = roundFloat(
    roundFloat(roundFloat(column * grid[3]) + roundFloat(row * grid[4])) + grid[5]
  );
  if (!frequencies) return Float32Array.of(horizontal, vertical);
  const features = new Float32Array(frequencies.length);
  for (let index = 0; index < frequencies.length; index += 2) {
    const cycles = roundFloat(
      roundFloat(horizontal * frequencies[index]) + roundFloat(vertical * frequencies[index + 1])
    );
    const phase = cycles * (2 * Math.PI);
    if (!Number.isFinite(phase) || Math.abs(phase) > 8192) return features.fill(NaN);
    features[index] = Math.cos(phase);
    features[index + 1] = Math.sin(phase);
  }
  return features;
}

function evaluateRow(inputs: Float32Array, layers: readonly Layer[], weights: Float32Array) {
  if (!inputs.every(Number.isFinite)) return undefined;
  const activations = [inputs];
  const derivatives: Float32Array[] = [];
  for (const layer of layers) {
    const previous = activations[activations.length - 1];
    const current = new Float32Array(layer.width);
    const derivative = new Float32Array(layer.width);
    for (let output = 0; output < layer.width; output++) {
      let product = 0;
      for (let input = 0; input < layer.inputWidth; input++) {
        product = roundFloat(
          product +
            roundFloat(previous[input] * weights[layer.weightOffset + input * layer.width + output])
        );
      }
      const argument = roundFloat(product + weights[layer.biasOffset + output]);
      if (!Number.isFinite(argument)) return undefined;
      if (layer.transform === 'sine') {
        if (!(layer.frequency >= Math.fround(1e-6) && layer.frequency <= 1e6)) return undefined;
        const phase = roundFloat(layer.frequency * argument);
        if (!Number.isFinite(phase) || Math.abs(phase) > 128) return undefined;
        current[output] = Math.sin(phase);
        derivative[output] = layer.frequency * Math.cos(phase);
      } else if (layer.transform === 'tanh') {
        current[output] = Math.tanh(argument);
        derivative[output] = 1 - current[output] ** 2;
      } else {
        current[output] = argument;
        derivative[output] = 1;
      }
    }
    activations.push(current);
    derivatives.push(derivative);
  }
  return {activations, derivatives, predictions: activations[activations.length - 1]};
}

function accumulateRowGradient(
  shape: Shape,
  row: NonNullable<ReturnType<typeof evaluateRow>>,
  weights: Float32Array,
  lastAdjoint: Float32Array,
  gradients: Float32Array
) {
  let adjoints = lastAdjoint;
  for (let layerIndex = shape.layers.length - 1; layerIndex >= 0; layerIndex--) {
    const {inputWidth, width, weightOffset, biasOffset} = shape.layers[layerIndex];
    const inputs = row.activations[layerIndex];
    const previousAdjoints = new Float32Array(inputWidth);
    for (let output = 0; output < width; output++) {
      const adjoint = roundFloat(adjoints[output] * row.derivatives[layerIndex][output]);
      gradients[biasOffset + output] += adjoint;
      for (let input = 0; input < inputWidth; input++) {
        const parameter = weightOffset + input * width + output;
        gradients[parameter] += roundFloat(adjoint * inputs[input]);
        previousAdjoints[input] += roundFloat(adjoint * weights[parameter]);
      }
    }
    if (!previousAdjoints.every(Number.isFinite)) return false;
    adjoints = previousAdjoints;
  }
  return gradients.every(Number.isFinite);
}

function sourceRows(props: ReferenceFit) {
  const seed: [number, number] = [props.minibatchParameters[0], props.minibatchParameters[1]];
  const epoch = props.minibatchParameters[2];
  const accepted = [];
  for (let cell = 0; cell < props.width * props.height; cell++) {
    const target = new Float32Array(props.bands.length);
    let valid = true;
    for (const [bandIndex, band] of props.bands.entries()) {
      const sample = band.values[cell];
      target[bandIndex] = roundFloat(
        roundFloat(sample * roundFloat(band.scale ?? 1)) + roundFloat(band.offset ?? 0)
      );
      valid &&=
        (band.validity?.[cell] ?? 1) !== 0 &&
        sample !== roundFloat(band.noDataValue ?? NaN) &&
        Number.isFinite(sample) &&
        Number.isFinite(target[bandIndex]);
    }
    if (valid) {
      const [order] = getPhilox4x32(
        [cell, epoch, 0, PHILOX_PURPOSES.fittingMinibatchOrder.id],
        seed
      );
      accepted.push({cell, target, order});
    }
  }
  return accepted.sort((left, right) => left.order - right.order || left.cell - right.cell);
}

/**
 * Tiny CPU reference with a separate implementation of evaluation, masked MSE, manual
 * differentiation, and Adam. Matrix arithmetic is rounded on float32 writes. Browser
 * trigonometry, reduction order and multiply-add rounding can differ.
 */
export function fitNeuralFieldReference(props: ReferenceFit) {
  const {
    width,
    gridParameters,
    frequencies,
    initialWeights,
    batchSize,
    maximumIterations,
    adamParameters
  } = props;
  const rows = sourceRows(props);
  const shape = getShape(props);
  const slices = rows.map(row => ({
    ...row,
    features: encodeFeatures(row.cell, width, gridParameters, frequencies)
  }));
  const [learningRate, firstDecay, secondDecay, epsilon, tolerance, skipZero] = adamParameters;
  const weights = initialWeights.slice();
  const firstMoment = new Float32Array(weights.length);
  const secondMoment = new Float32Array(weights.length);
  const history = new Float32Array(maximumIterations + 1).fill(NaN);
  let iterationCount = 0;
  let converged = 0;
  let invalidCount = Number(
    rows.length === 0 ||
      !weights.every(Number.isFinite) ||
      !adamParameters.every(Number.isFinite) ||
      learningRate <= 0 ||
      firstDecay < 0 ||
      firstDecay >= 1 ||
      secondDecay < 0 ||
      secondDecay >= 1 ||
      epsilon < Math.fround(1e-30) ||
      tolerance < 0 ||
      (skipZero !== 0 && skipZero !== 1)
  );
  if (invalidCount === 0) {
    const active = Math.min(batchSize, rows.length);
    const divisor = active * props.model.bandCount;
    rounds: for (let round = 0; round <= maximumIterations; round++) {
      const gradient = new Float32Array(weights.length);
      let squaredError = 0;
      for (let index = 0; index < active; index++) {
        const row = slices[(round * batchSize + index) % slices.length];
        const evaluated = evaluateRow(row.features, shape.layers, weights);
        if (!evaluated) {
          invalidCount = 1;
          break rounds;
        }
        const residual = evaluated.predictions.map(
          (prediction, band) => prediction - row.target[band]
        );
        if (!residual.every(Number.isFinite)) {
          invalidCount = 1;
          break rounds;
        }
        for (const value of residual) squaredError += value * value;
        if (
          round < maximumIterations &&
          !accumulateRowGradient(
            shape,
            evaluated,
            weights,
            residual.map(value => (2 * value) / divisor),
            gradient
          )
        ) {
          invalidCount = 1;
          break rounds;
        }
      }
      // Independently compute the mean in float64 and round the result once. This also
      // covers subnormal losses without reusing the GPU's exponent-scaling approach.
      const loss = roundFloat(squaredError / divisor);
      if (!Number.isFinite(loss)) {
        invalidCount = 1;
        break;
      }
      history[round] = loss;
      if (
        rows.length <= batchSize &&
        tolerance > 0 &&
        round > 0 &&
        Math.abs(loss - history[round - 1]) <= tolerance * Math.max(1, Math.abs(history[round - 1]))
      ) {
        converged = 1;
        break;
      }
      if (round === maximumIterations) break;

      iterationCount++;
      const firstCorrection = 1 - firstDecay ** iterationCount;
      const secondCorrection = 1 - secondDecay ** iterationCount;
      for (const [parameter, value] of gradient.entries()) {
        if (skipZero !== 0 && value === 0) continue;
        firstMoment[parameter] = firstDecay * firstMoment[parameter] + (1 - firstDecay) * value;
        secondMoment[parameter] =
          secondDecay * secondMoment[parameter] + (1 - secondDecay) * value * value;
        const denominator = Math.sqrt(secondMoment[parameter] / secondCorrection) + epsilon;
        weights[parameter] -=
          (learningRate * firstMoment[parameter]) / (firstCorrection * denominator);
      }
      if (![weights, firstMoment, secondMoment].every(values => values.every(Number.isFinite))) {
        invalidCount = 1;
        break;
      }
    }
  }
  return {
    weights,
    history,
    status: {
      iterationCount,
      converged,
      invalidCount,
      approximation: 1,
      complete: Number(invalidCount === 0),
      iterationLimitReached: Number(
        invalidCount === 0 && converged === 0 && iterationCount === maximumIterations
      )
    }
  };
}

export function decodeNeuralFieldReference(
  reference: ReferenceModel,
  width: number,
  height: number,
  grid: Float32Array,
  weights: Float32Array
) {
  const shape = getShape(reference);
  const values = new Float32Array(width * height * reference.model.bandCount);
  if (!weights.every(Number.isFinite)) return values.fill(NaN);
  for (let cell = 0; cell < width * height; cell++) {
    const features = encodeFeatures(cell, width, grid, reference.frequencies);
    const evaluated = evaluateRow(features, shape.layers, weights);
    if (!evaluated) return values.fill(NaN);
    values.set(evaluated.predictions, cell * reference.model.bandCount);
  }
  return values;
}

export function makeUnitRasterGrid(width: number, height: number): GPURasterMetadata {
  return {
    width,
    height,
    affine: [2 / width, 0, -1, 0, -2 / height, 1],
    pixelInterpretation: 'area'
  };
}

export function sampleAnalyticRaster(
  grid: GPURasterMetadata,
  field: (column: number, row: number) => number
) {
  return Float32Array.from({length: grid.width * grid.height}, (_, cell) =>
    field(
      (2 * (cell % grid.width) + 1) / grid.width - 1,
      (2 * Math.floor(cell / grid.width) + 1) / grid.height - 1
    )
  );
}

/** Unit-peak PSNR, with nonfinite predictions producing a failing score. */
export function getUnitPeakPSNR(values: ArrayLike<number>, expected: Float32Array): number {
  let squaredError = 0;
  for (const [cell, value] of expected.entries()) squaredError += (values[cell] - value) ** 2;
  return -10 * Math.log10(squaredError / expected.length);
}
