// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getNeuralSafetensorsFloat32,
  parseNeuralSafetensors,
  type NeuralSafetensorsTensor
} from '../../analysis-core/neural-kernels/index';
import {
  CLOUD_MASK_DEFAULT_WEIGHT_BUFFER_BYTES,
  CLOUD_MASK_ID,
  CLOUD_MASK_WORD_BYTES,
  MINIMUM_CLOUD_MASK_TILE_AXIS,
  validateCloudMaskModel,
  type RasterCloudMaskEncoder,
  type RasterCloudMaskModelVersion
} from './cloud-mask-parameters';
import {getCloudWeightLength, planCloudNetwork} from './cloud-mask-plan';

/** Starts each layer at the storage-view alignment used by the published graph. */
const WEIGHT_ALIGNMENT_WORDS = 256 / CLOUD_MASK_WORD_BYTES;
/** The aligned binding prefix and layer index must fit in one uint32. */
const MAXIMUM_WEIGHT_BUFFER_BYTES = 0xffff_ff00;

export type RasterCloudMaskWeightLayoutProps = {
  modelVersion: RasterCloudMaskModelVersion;
  encoder: RasterCloudMaskEncoder;
  maximumWeightBufferByteLength?: number;
};

export type RasterCloudMaskWeightLayout = {
  readonly bufferLengths: readonly number[];
  readonly layers: readonly {
    readonly name: string;
    readonly bufferIndex: number;
    readonly offset: number;
    readonly length: number;
  }[];
};

export function getCloudMaskWeightLayout(id: string, props: RasterCloudMaskWeightLayoutProps) {
  const {
    modelVersion,
    encoder,
    maximumWeightBufferByteLength = CLOUD_MASK_DEFAULT_WEIGHT_BUFFER_BYTES
  } = props;
  validateCloudMaskModel(id, modelVersion, encoder);
  validateCapacity(
    id,
    'maximumWeightBufferByteLength',
    maximumWeightBufferByteLength,
    CLOUD_MASK_WORD_BYTES,
    MAXIMUM_WEIGHT_BUFFER_BYTES
  );
  const maximumWords = Math.floor(maximumWeightBufferByteLength / CLOUD_MASK_WORD_BYTES);
  const size = MINIMUM_CLOUD_MASK_TILE_AXIS;
  const network = planCloudNetwork(size, size, [{modelVersion, encoder}]);
  const weights = network.steps.flatMap(step => (step.weight ? [step.weight] : []));
  const bufferLengths = [0];
  const layers = weights.map(weight => {
    const length = getCloudWeightLength(weight);
    validateCapacity(
      id,
      `weights ${weight.name} byteLength (maximumWeightBufferByteLength)`,
      length * CLOUD_MASK_WORD_BYTES,
      CLOUD_MASK_WORD_BYTES,
      maximumWeightBufferByteLength
    );
    let bufferIndex = bufferLengths.length - 1;
    let offset =
      Math.ceil(bufferLengths[bufferIndex] / WEIGHT_ALIGNMENT_WORDS) * WEIGHT_ALIGNMENT_WORDS;
    if (offset + length > maximumWords) {
      bufferIndex++;
      offset = 0;
    }
    bufferLengths[bufferIndex] = offset + length;
    return {name: weight.name, bufferIndex, offset, length};
  });
  return {weights, layers, bufferLengths};
}

/** Lists exact upload lengths and packed layer ranges, all measured in float32 elements. */
export function planRasterCloudMaskWeights(
  props: RasterCloudMaskWeightLayoutProps
): RasterCloudMaskWeightLayout {
  const {layers, bufferLengths} = getCloudMaskWeightLayout(CLOUD_MASK_ID, props);
  return {layers, bufferLengths};
}

function getTensor(
  tensors: ReadonlyMap<string, NeuralSafetensorsTensor>,
  name: string,
  shape: readonly number[]
) {
  const tensor = tensors.get(name);
  validateRequirement(
    CLOUD_MASK_ID,
    tensor !== undefined &&
      tensor.shape.length === shape.length &&
      tensor.shape.every((dimension, index) => dimension === shape[index]),
    `weights ${name} must have shape [${shape.join(', ')}]`
  );
  validateRequirement(
    CLOUD_MASK_ID,
    tensor.dtype === 'F32' || tensor.dtype === 'F16' || tensor.dtype === 'BF16',
    `weights ${name} dtype must be F32, F16 or BF16`
  );
  const values = getNeuralSafetensorsFloat32(tensor);
  validateRequirement(
    CLOUD_MASK_ID,
    values.every(Number.isFinite),
    `weights ${name} must contain finite values`
  );
  return values;
}

function getAffine(
  tensors: ReadonlyMap<string, NeuralSafetensorsTensor>,
  name: string,
  channels: number,
  batchNorm: boolean
) {
  const shape = [channels];
  const scale = getTensor(tensors, `${name}.weight`, shape);
  const offset = getTensor(tensors, `${name}.bias`, shape);
  if (batchNorm) {
    const mean = getTensor(tensors, `${name}.running_mean`, shape);
    const variance = getTensor(tensors, `${name}.running_var`, shape);
    validateRequirement(
      CLOUD_MASK_ID,
      variance.every(value => value >= 0),
      `weights ${name}.running_var must contain non-negative values`
    );
    for (let channel = 0; channel < channels; channel++) {
      scale[channel] /= Math.sqrt(variance[channel] + 0.00001);
      offset[channel] -= mean[channel] * scale[channel];
    }
  }
  return {scale, offset};
}

/**
 * Packs caller-supplied official V2–V4 Safetensors bytes into float32 upload shards. Evaluation
 * batch normalization is folded into kernels or stored as affine coefficients. Caller owns
 * the returned arrays and their subsequent GPU buffers.
 */
export function packRasterCloudMaskWeights(
  props: RasterCloudMaskWeightLayoutProps & {safetensors: ArrayBuffer | Uint8Array}
): readonly Float32Array[] {
  const {weights, layers, bufferLengths} = getCloudMaskWeightLayout(CLOUD_MASK_ID, props);
  const {tensors} = parseNeuralSafetensors(props.safetensors);
  const buffers = bufferLengths.map(length => new Float32Array(length));
  for (const [index, weight] of weights.entries()) {
    const {bufferIndex, offset, length} = layers[index];
    const destination = buffers[bufferIndex].subarray(offset, offset + length);
    if (weight.kind === 'affine') {
      const {scale, offset: bias} = getAffine(
        tensors,
        weight.name,
        weight.channels,
        weight.batchNorm
      );
      destination.set(scale);
      destination.set(bias, weight.channels);
    } else if (weight.kind === 'vector') {
      destination.set(getTensor(tensors, weight.name, weight.shape));
    } else {
      const values = getTensor(tensors, `${weight.name}.weight`, weight.shape);
      const channels = weight.shape[0];
      const bias = weight.bias
        ? getTensor(tensors, `${weight.name}.bias`, [channels])
        : new Float32Array(channels);
      if (weight.batchNorm) {
        const {scale, offset: normalizationOffset} = getAffine(
          tensors,
          weight.batchNorm,
          channels,
          true
        );
        const rows = values.length / channels;
        for (let channel = 0; channel < channels; channel++) {
          const start = channel * rows;
          for (let tap = start; tap < start + rows; tap++) values[tap] *= scale[channel];
          bias[channel] = bias[channel] * scale[channel] + normalizationOffset[channel];
        }
      }
      destination.set(values);
      destination.set(bias, values.length);
    }
    validateRequirement(
      CLOUD_MASK_ID,
      destination.every(Number.isFinite),
      `weights ${weight.name} must remain finite after packing`
    );
  }
  return buffers;
}
