// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  MAXIMUM_TRANSFORM_SIDE,
  MINIMUM_TRANSFORM_SIDE
} from '../../analysis-core/kernels/analysis-spectral-limits';
import {makeGPUFFT2DStats} from '@luma.gl/graph/gpu-primitives';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateMaximumCount,
  validatePowerOfTwo,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getNeuralSafetensorsFloat32,
  parseNeuralSafetensors,
  type GPUNeuralActivationKind,
  type NeuralSafetensors
} from '../../analysis-core/neural-kernels/index';
import {getNeuralActivationWGSL} from '../../analysis-core/neural-kernels/neural-activation-wgsl';
import {NEURAL_MAXIMUM_WORD_COUNT} from '../../analysis-core/neural-kernels/neural-kernel';

export const FOURIER_NEURAL_OPERATOR_ID = 'fourier-neural-operator';
/** Bounds the channel contraction per retained bin and the number of FFT batches. */
export const MAXIMUM_FOURIER_NEURAL_OPERATOR_CHANNEL_COUNT = 64;
/** Bounds the number of pairs of batched transforms in the declared graph. */
export const MAXIMUM_FOURIER_NEURAL_OPERATOR_LAYER_COUNT = 8;
/** Bounds logical graph allocations before lifetime reuse, including upstream FFT scratch. */
export const MAXIMUM_FOURIER_NEURAL_OPERATOR_SCRATCH_BYTES = 256 * 1024 * 1024;

export type FourierNeuralOperatorLayerShape = {
  /** Nonnegative column frequencies retained, including DC and optionally Nyquist. */
  modeCountX: number;
  /** Nonnegative row frequencies retained, including DC and optionally Nyquist. */
  modeCountY: number;
  /** Applied to the sum of the spatial and spectral branches. */
  activation: GPUNeuralActivationKind;
};

export type FourierNeuralOperatorShape = {
  grid: {width: number; height: number};
  inputChannelCount: number;
  hiddenChannelCount: number;
  outputChannelCount: number;
  layers: readonly FourierNeuralOperatorLayerShape[];
};

export type FourierNeuralOperatorAffineWeights<Values> = {
  /** Row-major [inputChannelCount, outputChannelCount] for this affine. */
  weights: Values;
  /** One value per output channel. */
  bias: Values;
};

export type FourierNeuralOperatorWeights<Values> = {
  lifting: FourierNeuralOperatorAffineWeights<Values>;
  layers: readonly {
    /** [retained row frequency, nonnegative column frequency, input channel, output channel, 2]. */
    spectralWeights: Values;
    skip: FourierNeuralOperatorAffineWeights<Values>;
  }[];
  projection: FourierNeuralOperatorAffineWeights<Values>;
};

export function planFourierNeuralOperator(
  id: string,
  shape: FourierNeuralOperatorShape
): FourierNeuralOperatorPlan {
  const {grid, inputChannelCount, hiddenChannelCount, outputChannelCount, layers} =
    captureConstructionFields(shape, [
      'grid',
      'inputChannelCount',
      'hiddenChannelCount',
      'outputChannelCount',
      'layers'
    ]);
  validateRequirement(id, Boolean(grid), 'grid must supply width and height');
  const {width, height} = captureConstructionFields(grid, ['width', 'height']);
  for (const [name, dimension] of [
    ['grid.width', width],
    ['grid.height', height]
  ] as const) {
    validatePowerOfTwo(id, name, dimension, MINIMUM_TRANSFORM_SIDE, MAXIMUM_TRANSFORM_SIDE);
  }
  for (const [name, count] of [
    ['inputChannelCount', inputChannelCount],
    ['hiddenChannelCount', hiddenChannelCount],
    ['outputChannelCount', outputChannelCount]
  ] as const) {
    validateCapacity(id, name, count, 1, MAXIMUM_FOURIER_NEURAL_OPERATOR_CHANNEL_COUNT);
  }
  validateRequirement(id, Array.isArray(layers), 'layers must be an array');
  validateCapacity(
    id,
    'layers.length',
    layers.length,
    1,
    MAXIMUM_FOURIER_NEURAL_OPERATOR_LAYER_COUNT
  );
  const layerPlans = Array.from(layers, (layer, layerIndex) => {
    validateRequirement(id, Boolean(layer), `layers[${layerIndex}] must supply a layer shape`);
    const {modeCountX, modeCountY, activation} = captureConstructionFields(layer, [
      'modeCountX',
      'modeCountY',
      'activation'
    ]);
    const name = `layers[${layerIndex}]`;
    validateCapacity(id, `${name}.modeCountX`, modeCountX, 1, width / 2 + 1);
    validateCapacity(id, `${name}.modeCountY`, modeCountY, 1, height / 2 + 1);
    const activationWGSL = getNeuralActivationWGSL(`${id} ${name}`, activation);
    const negativeRowModeCount = modeCountY - 1 - Number(modeCountY === height / 2 + 1);
    const retainedRowModeCount = modeCountY + negativeRowModeCount;
    const spectralWeightCount =
      retainedRowModeCount * modeCountX * hiddenChannelCount * hiddenChannelCount * 2;
    validateMaximumCount(
      id,
      `weights.${name}.spectralWeights element count`,
      spectralWeightCount,
      NEURAL_MAXIMUM_WORD_COUNT
    );
    return {
      modeCountX,
      modeCountY,
      negativeRowModeCount,
      retainedRowModeCount,
      spectralWeightCount,
      activationWGSL
    };
  });
  const cellCount = width * height;
  const hiddenLength = cellCount * hiddenChannelCount;
  const inputLength = cellCount * inputChannelCount;
  const outputLength = cellCount * outputChannelCount;
  const transformStatistics = makeGPUFFT2DStats(width, height, hiddenChannelCount);
  const scratchByteLength =
    4 * (3 * hiddenLength + outputLength + 1) +
    2 * transformStatistics.complexBufferByteLength +
    2 *
      layerPlans.length *
      (transformStatistics.scratchBufferByteLength + transformStatistics.parameterBufferByteLength);
  validateMaximumCount(
    id,
    'scratchByteLength',
    scratchByteLength,
    MAXIMUM_FOURIER_NEURAL_OPERATOR_SCRATCH_BYTES
  );
  return {
    width,
    height,
    inputChannelCount,
    hiddenChannelCount,
    outputChannelCount,
    cellCount,
    hiddenLength,
    inputLength,
    outputLength,
    transformStatistics,
    layers: layerPlans
  };
}

export type FourierNeuralOperatorPlan = FourierNeuralOperatorShape['grid'] &
  Omit<FourierNeuralOperatorShape, 'grid' | 'layers'> & {
    cellCount: number;
    hiddenLength: number;
    inputLength: number;
    outputLength: number;
    transformStatistics: ReturnType<typeof makeGPUFFT2DStats>;
    layers: {
      modeCountX: number;
      modeCountY: number;
      negativeRowModeCount: number;
      retainedRowModeCount: number;
      spectralWeightCount: number;
      activationWGSL: string;
    }[];
  };

/**
 * Decodes caller-provided F32, F16 or BF16 checkpoint tensors into upload-ready float32 arrays.
 * Names: lifting.{weight,bias}, layers.N.spectral.weight, layers.N.skip.{weight,bias},
 * projection.{weight,bias}. Matrices are input-major. Shapes must match exactly.
 * Other checkpoint tensor names are ignored.
 */
export function packFourierNeuralOperatorSafetensors(
  source: ArrayBuffer | Uint8Array,
  shape: FourierNeuralOperatorShape
): FourierNeuralOperatorWeights<Float32Array> {
  const plan = planFourierNeuralOperator(FOURIER_NEURAL_OPERATOR_ID, shape);
  const checkpoint = parseNeuralSafetensors(source);
  const {inputChannelCount, hiddenChannelCount, outputChannelCount} = plan;
  return {
    lifting: decodeAffine(checkpoint, 'lifting', inputChannelCount, hiddenChannelCount),
    layers: plan.layers.map(({retainedRowModeCount, modeCountX}, layerIndex) => ({
      spectralWeights: decodeTensor(checkpoint, `layers.${layerIndex}.spectral.weight`, [
        retainedRowModeCount,
        modeCountX,
        hiddenChannelCount,
        hiddenChannelCount,
        2
      ]),
      skip: decodeAffine(
        checkpoint,
        `layers.${layerIndex}.skip`,
        hiddenChannelCount,
        hiddenChannelCount
      )
    })),
    projection: decodeAffine(checkpoint, 'projection', hiddenChannelCount, outputChannelCount)
  };
}

function decodeAffine(
  checkpoint: NeuralSafetensors,
  name: string,
  inputChannelCount: number,
  outputChannelCount: number
): FourierNeuralOperatorAffineWeights<Float32Array> {
  return {
    weights: decodeTensor(checkpoint, `${name}.weight`, [inputChannelCount, outputChannelCount]),
    bias: decodeTensor(checkpoint, `${name}.bias`, [outputChannelCount])
  };
}

function decodeTensor(
  checkpoint: NeuralSafetensors,
  name: string,
  shape: readonly number[]
): Float32Array {
  const tensor = checkpoint.tensors.get(name);
  validateRequirement(
    FOURIER_NEURAL_OPERATOR_ID,
    tensor !== undefined &&
      tensor.shape.length === shape.length &&
      tensor.shape.every((dimension, index) => dimension === shape[index]),
    `checkpoint "${name}" must supply a tensor with shape [${shape.join(', ')}]`
  );
  validateRequirement(
    FOURIER_NEURAL_OPERATOR_ID,
    tensor.dtype === 'F32' || tensor.dtype === 'F16' || tensor.dtype === 'BF16',
    `checkpoint "${name}".dtype must be F32, F16 or BF16`
  );
  return getNeuralSafetensorsFloat32(tensor);
}
