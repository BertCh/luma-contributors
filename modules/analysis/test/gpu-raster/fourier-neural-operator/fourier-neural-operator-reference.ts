// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  FourierNeuralOperatorAffineWeights,
  FourierNeuralOperatorLayerShape,
  FourierNeuralOperatorShape,
  FourierNeuralOperatorWeights
} from '../../../src/raster-analysis/fourier-neural-operator/index';

export type FourierTestFixture = {
  shape: FourierNeuralOperatorShape;
  input: Float32Array;
  weights: FourierNeuralOperatorWeights<Float32Array>;
};

export const FOURIER_CHECKPOINT_SHAPE: FourierNeuralOperatorShape = {
  grid: {width: 2, height: 2},
  inputChannelCount: 1,
  hiddenChannelCount: 2,
  outputChannelCount: 1,
  layers: [{modeCountX: 1, modeCountY: 1, activation: 'identity'}]
};

/** Builds a tiny mixed F32/F16 checkpoint with independent values and tensor metadata. */
export function makeFourierCheckpoint({
  liftShape = [1, 2],
  spectralShape = [1, 1, 2, 2, 2],
  spectralType = 'F16'
}: {
  liftShape?: number[];
  spectralShape?: number[];
  spectralType?: 'F16' | 'I16';
} = {}): Uint8Array {
  const tensors = [
    {name: 'lifting.weight', shape: liftShape, dtype: 'F32', values: [1, 2]},
    {name: 'lifting.bias', shape: [2], dtype: 'F32', values: [0, 1]},
    {
      name: 'layers.0.spectral.weight',
      shape: spectralShape,
      dtype: spectralType,
      // F16 bits for the input-major complex matrix [1+.5i, 2-.5i; 4+.25i, 3-i].
      values: [0x3c00, 0x3800, 0x4000, 0xb800, 0x4400, 0x3400, 0x4200, 0xbc00]
    },
    {name: 'layers.0.skip.weight', shape: [2, 2], dtype: 'F32', values: [0, 0, 0, 0]},
    {name: 'layers.0.skip.bias', shape: [2], dtype: 'F32', values: [2, -1]},
    {name: 'projection.weight', shape: [2, 1], dtype: 'F32', values: [2, -1]},
    {name: 'projection.bias', shape: [1], dtype: 'F32', values: [1]}
  ];
  const header: Record<string, {dtype: string; shape: number[]; data_offsets: number[]}> = {};
  const payloadLength = tensors.reduce(
    (sum, {dtype, values}) => sum + (dtype === 'F32' ? 4 : 2) * values.length,
    0
  );
  const payload = new Uint8Array(payloadLength);
  const data = new DataView(payload.buffer);
  let byteOffset = 0;
  for (const {name, shape, dtype, values} of tensors) {
    const start = byteOffset;
    for (const value of values) {
      if (dtype === 'F32') {
        data.setFloat32(byteOffset, value, true);
        byteOffset += 4;
      } else {
        data.setUint16(byteOffset, value, true);
        byteOffset += 2;
      }
    }
    header[name] = {dtype, shape, data_offsets: [start, byteOffset]};
  }
  const headerBytes = new TextEncoder().encode(JSON.stringify(header));
  const source = new Uint8Array(8 + headerBytes.length + payloadLength);
  new DataView(source.buffer).setBigUint64(0, BigInt(headerBytes.length), true);
  source.set(headerBytes, 8);
  source.set(payload, 8 + headerBytes.length);
  return source;
}

/** Tiny-grid float64 oracle. Sums only stored bins, using pair multiplicity for the real result. */
export function evaluateFourierNeuralOperator({
  input,
  shape,
  weights
}: FourierTestFixture): number[] {
  const {width, height} = shape.grid;
  const cellCount = width * height;
  const {inputChannelCount, hiddenChannelCount, outputChannelCount} = shape;
  let hidden = affine(input, weights.lifting, inputChannelCount, hiddenChannelCount);
  for (const [layerIndex, layer] of shape.layers.entries()) {
    const {spectralWeights, skip} = weights.layers[layerIndex];
    const skipValues = affine(hidden, skip, hiddenChannelCount, hiddenChannelCount);
    const spectralValues = new Float64Array(hidden.length);

    const rows = Array.from({length: height}, (_, row) => row).filter(
      row => Math.min(row, height - row) < layer.modeCountY
    );
    let weightIndex = 0;
    for (const frequencyRow of rows) {
      for (let frequencyColumn = 0; frequencyColumn < layer.modeCountX; frequencyColumn++) {
        const angles = Array.from(
          {length: cellCount},
          (_, cell) =>
            2 *
            Math.PI *
            ((frequencyColumn * (cell % width)) / width +
              (frequencyRow * Math.floor(cell / width)) / height)
        );
        const multiplicity = frequencyColumn === 0 || frequencyColumn === width / 2 ? 1 : 2;
        for (let inputChannel = 0; inputChannel < hiddenChannelCount; inputChannel++) {
          let real = 0;
          let imaginary = 0;
          for (const [cell, angle] of angles.entries()) {
            const value = hidden[cell * hiddenChannelCount + inputChannel];
            real += value * Math.cos(angle);
            imaginary -= value * Math.sin(angle);
          }
          for (let outputChannel = 0; outputChannel < hiddenChannelCount; outputChannel++) {
            const weightReal = spectralWeights[weightIndex++];
            const weightImaginary = spectralWeights[weightIndex++];
            const productReal = real * weightReal - imaginary * weightImaginary;
            const productImaginary = real * weightImaginary + imaginary * weightReal;
            for (const [cell, angle] of angles.entries()) {
              spectralValues[cell * hiddenChannelCount + outputChannel] +=
                (multiplicity *
                  (productReal * Math.cos(angle) - productImaginary * Math.sin(angle))) /
                cellCount;
            }
          }
        }
      }
    }

    hidden = skipValues.map((value, index) =>
      activate(layer.activation, value + spectralValues[index])
    );
  }
  return affine(hidden, weights.projection, hiddenChannelCount, outputChannelCount);
}

function affine(
  values: ArrayLike<number>,
  {weights, bias}: FourierNeuralOperatorAffineWeights<Float32Array>,
  inputChannelCount: number,
  outputChannelCount: number
): number[] {
  return Array.from(
    {length: (values.length / inputChannelCount) * outputChannelCount},
    (_, index) => {
      const channel = index % outputChannelCount;
      const cell = Math.floor(index / outputChannelCount);
      return weights.reduce(
        (sum, weight, weightIndex) =>
          weightIndex % outputChannelCount === channel
            ? sum +
              weight *
                values[cell * inputChannelCount + Math.floor(weightIndex / outputChannelCount)]
            : sum,
        bias[channel]
      );
    }
  );
}

function activate(
  activation: FourierNeuralOperatorLayerShape['activation'],
  value: number
): number {
  switch (activation) {
    case 'identity':
      return value;
    case 'relu':
      return Math.max(0, value);
    case 'gelu':
      return (
        value * 0.5 * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (value + 0.044715 * value ** 3)))
      );
    case 'silu':
      return value / (1 + Math.exp(-value));
    case 'sigmoid':
      return 1 / (1 + Math.exp(-value));
    case 'tanh':
      return Math.tanh(value);
  }
}

export function scalarFourierFixture(
  width: number,
  height: number,
  input: Float32Array,
  spectralWeights: Float32Array,
  modeCountX: number,
  modeCountY: number
): FourierTestFixture {
  const identity = {weights: Float32Array.of(1), bias: Float32Array.of(0)};
  return {
    shape: {
      grid: {width, height},
      inputChannelCount: 1,
      hiddenChannelCount: 1,
      outputChannelCount: 1,
      layers: [{modeCountX, modeCountY, activation: 'identity'}]
    },
    input,
    weights: {
      lifting: identity,
      layers: [{spectralWeights, skip: {weights: Float32Array.of(0), bias: Float32Array.of(0)}}],
      projection: identity
    }
  };
}

export function makePhaseShiftFixture(): {fixture: FourierTestFixture; expected: number[]} {
  const width = 8;
  const height = 4;
  const angles = Array.from({length: width * height}, (_, cell) => ({
    column: (2 * Math.PI * (cell % width)) / width,
    row: (2 * Math.PI * Math.floor(cell / width)) / height
  }));
  const input = Float32Array.from(
    angles,
    ({column, row}) => Math.cos(column - row) + 0.5 * Math.cos(2 * column + row)
  );
  const spectralWeights = Float32Array.of(
    0,
    0,
    0,
    0, // row 0
    0,
    0,
    3,
    2, // row +1, deliberately distinct from row -1
    0,
    0,
    0,
    1 // row -1
  );
  return {
    fixture: scalarFourierFixture(width, height, input, spectralWeights, 2, 2),
    expected: angles.map(({column, row}) => -Math.sin(column - row))
  };
}

export function makeNyquistFixture(): {fixture: FourierTestFixture; expected: number[]} {
  const grid = Array.from({length: 16}, (_, cell) => ({
    columnSign: (-1) ** (cell % 4),
    rowSign: (-1) ** Math.floor(cell / 4),
    rowAngle: (Math.PI * Math.floor(cell / 4)) / 2
  }));
  const input = Float32Array.from(
    grid,
    ({columnSign, rowSign, rowAngle}) =>
      1 + 2 * columnSign * rowSign + columnSign * Math.cos(rowAngle)
  );
  const spectralWeights = new Float32Array(4 * 3 * 2);
  spectralWeights.set([2, 5], 0); // DC discards the imaginary part.
  spectralWeights.set([1, 2], 10); // (+1, Nyquist X)
  spectralWeights.set([3, 7], 16); // (Nyquist Y, Nyquist X)
  spectralWeights.set([3, -4], 22); // (-1, Nyquist X)
  return {
    fixture: scalarFourierFixture(4, 4, input, spectralWeights, 3, 3),
    // The two horizontal-Nyquist boundary coefficients combine as (1+2i + conj(3-4i))/2.
    expected: grid.map(
      ({columnSign, rowSign, rowAngle}) =>
        2 +
        6 * columnSign * rowSign +
        columnSign * (2 * Math.cos(rowAngle) - 3 * Math.sin(rowAngle))
    )
  };
}

export function makeMultichannelFixture(): FourierTestFixture {
  const affineWeights = (weights: number[], bias: number[]) => ({
    weights: Float32Array.from(weights),
    bias: Float32Array.from(bias)
  });
  const spectralWeights = new Float32Array(3 * 2 * 2 * 2 * 2);
  spectralWeights.set([0.25, 0, 0, 0, -0.5, 0, 1, 0], 0);
  spectralWeights.set([0, 0, 1, -0.5, 0.75, 0.25, 0, 0], 40);
  return {
    shape: {
      grid: {width: 8, height: 4},
      inputChannelCount: 2,
      hiddenChannelCount: 2,
      outputChannelCount: 3,
      layers: [
        {modeCountX: 2, modeCountY: 2, activation: 'relu'},
        {modeCountX: 1, modeCountY: 1, activation: 'gelu'}
      ]
    },
    input: Float32Array.from({length: 64}, (_, index) => (((11 * index) % 17) - 8) / 4),
    weights: {
      lifting: affineWeights([2, -1, 0.5, 1], [-0.5, 0.25]),
      layers: [
        {spectralWeights, skip: affineWeights([0.5, -1, 1, 0.25], [0.25, 0.5])},
        {
          spectralWeights: Float32Array.of(0.5, 0, -0.25, 0, 0.75, 0, 0.5, 0),
          skip: affineWeights([-1, 0.5, 0.25, 1], [0.125, -0.25])
        }
      ],
      projection: affineWeights([0.5, 1, -0.125, -0.25, -0.5, 0.25], [0.125, 0.25, 0.5])
    }
  };
}
