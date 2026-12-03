// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getNeuralSafetensorsFloat32,
  parseNeuralSafetensors,
  type NeuralSafetensorsTensor
} from '../../analysis-core/neural-kernels/index';
import {
  GALILEO_BASE_PATCH_SIZE,
  GALILEO_CHANNEL_TENSORS,
  GALILEO_GROUP_NAMES,
  GALILEO_ID,
  GALILEO_MAXIMUM_TIME_COUNT,
  GALILEO_MLP_RATIO,
  GALILEO_MONTH_COUNT,
  getGalileoGroup,
  resolveGalileoModel,
  validateGalileoPatchSize,
  type GalileoEncoderModel
} from './galileo-parameters';
import {getGalileoPatchResampling} from './galileo-patch-weights';

// Tensor starts align independently as storage ranges in the packed weight buffer.
const ALIGNMENT_WORDS = 64;

export function planGalileoWeights(id: string, model: GalileoEncoderModel, patchSize: number) {
  const {embeddingWidth, blockCount} = resolveGalileoModel(id, model);
  validateGalileoPatchSize(id, patchSize);
  const quarter = embeddingWidth / 4;
  const expandedWidth = embeddingWidth * GALILEO_MLP_RATIO;
  const tensors = new Map<string, {offset: number; length: number}>();
  let length = 0;
  const add = (name: string, count: number) => {
    const offset = Math.ceil(length / ALIGNMENT_WORDS) * ALIGNMENT_WORDS;
    tensors.set(name, {offset, length: count});
    length = offset + count;
  };
  const addAffine = (name: string, outputWidth: number, inputWidth = 1) => {
    add(`${name}.weight`, outputWidth * inputWidth);
    add(`${name}.bias`, outputWidth);
  };
  add('temporal', (GALILEO_MAXIMUM_TIME_COUNT + GALILEO_MONTH_COUNT) * quarter);
  for (const {name, count} of Object.values(GALILEO_CHANNEL_TENSORS)) add(name, count * quarter);
  for (const name of GALILEO_GROUP_NAMES) {
    const group = getGalileoGroup(name);
    addAffine(
      group.projection,
      embeddingWidth,
      group.bandNames.length * (group.spatial ? patchSize ** 2 : 1)
    );
  }
  for (let block = 0; block < blockCount; block++) {
    const prefix = `blocks.${block}`;
    addAffine(`${prefix}.norm1`, embeddingWidth);
    addAffine(`${prefix}.attn.qkv`, 3 * embeddingWidth, embeddingWidth);
    addAffine(`${prefix}.attn.proj`, embeddingWidth, embeddingWidth);
    addAffine(`${prefix}.norm2`, embeddingWidth);
    addAffine(`${prefix}.mlp.fc1`, expandedWidth, embeddingWidth);
    addAffine(`${prefix}.mlp.fc2`, embeddingWidth, expandedWidth);
  }
  addAffine('norm', embeddingWidth);
  return {length, tensors};
}

/** Number of packed float32 words produced by loadGalileoEncoderSafetensors. */
export function getGalileoEncoderWeightLength(
  model: GalileoEncoderModel,
  patchSize: number
): number {
  return planGalileoWeights(GALILEO_ID, model, patchSize).length;
}

/**
 * Packs an in-memory NASA Harvest encoder state dict serialized as safetensors.
 * Converts [output, input, …] weights to GPU matrix order, fuses Q/K/V and resamples spatial
 * kernels for the selected patch size. The caller owns the returned upload and its GPU buffer.
 */
export function loadGalileoEncoderSafetensors(
  source: ArrayBuffer | Uint8Array,
  model: GalileoEncoderModel,
  patchSize: number
): Float32Array {
  const id = GALILEO_ID;
  const {length, tensors} = planGalileoWeights(id, model, patchSize);
  const {embeddingWidth: width, blockCount} = resolveGalileoModel(id, model);
  const quarter = width / 4;
  const expandedWidth = width * GALILEO_MLP_RATIO;
  const packed = new Float32Array(length);
  const checkpoint = readGalileoCheckpoint(source);
  const resampling =
    patchSize === GALILEO_BASE_PATCH_SIZE ? undefined : getGalileoPatchResampling(patchSize);
  const read = (name: string, shape: readonly number[]) => {
    const tensor = checkpoint.get(name);
    validateRequirement(
      id,
      tensor !== undefined &&
        tensor.shape.length === shape.length &&
        shape.every((dimension, index) => tensor.shape[index] === dimension),
      `weights.${name} must have shape [${shape.join(', ')}]`
    );
    validateRequirement(
      id,
      tensor.dtype === 'F32' || tensor.dtype === 'F16' || tensor.dtype === 'BF16',
      `weights.${name} dtype must be F32, F16 or BF16`
    );
    const values = getNeuralSafetensorsFloat32(tensor);
    validateRequirement(
      id,
      values.every(Number.isFinite),
      `weights.${name} must contain finite values`
    );
    return values;
  };
  const offset = (name: string) => tensors.get(name)!.offset;
  const copy = (name: string, shape: readonly number[]) =>
    packed.set(read(name, shape), offset(name));
  const linear = (name: string, inputWidth: number, outputWidth: number) => {
    const matrix = read(`${name}.weight`, [outputWidth, inputWidth]);
    const start = offset(`${name}.weight`);
    for (let feature = 0; feature < inputWidth; feature++) {
      for (let output = 0; output < outputWidth; output++) {
        packed[start + feature * outputWidth + output] = matrix[output * inputWidth + feature];
      }
    }
    copy(`${name}.bias`, [outputWidth]);
  };
  const norm = (name: string) => {
    copy(`${name}.weight`, [width]);
    copy(`${name}.bias`, [width]);
  };

  const temporal = offset('temporal');
  packed.set(read('pos_embed', [GALILEO_MAXIMUM_TIME_COUNT, quarter]), temporal);
  packed.set(
    read('month_embed.weight', [GALILEO_MONTH_COUNT, quarter]),
    temporal + GALILEO_MAXIMUM_TIME_COUNT * quarter
  );
  for (const {name, count} of Object.values(GALILEO_CHANNEL_TENSORS)) copy(name, [count, quarter]);

  for (const name of GALILEO_GROUP_NAMES) {
    const {projection, spatial, bandNames} = getGalileoGroup(name);
    const bandCount = bandNames.length;
    if (!spatial) {
      linear(projection, bandCount, width);
      continue;
    }
    const baseSize = GALILEO_BASE_PATCH_SIZE;
    const sourceArea = baseSize ** 2;
    const patchArea = patchSize ** 2;
    const tensorName = `${projection}.weight`;
    const matrix = read(tensorName, [width, bandCount, baseSize, baseSize]);
    const start = offset(tensorName);
    // One separable transform per output/band. First transform columns, then rows.
    const horizontal = new Float64Array(baseSize * patchSize);
    for (let output = 0; output < width; output++) {
      for (let band = 0; band < bandCount; band++) {
        const sourceStart = (output * bandCount + band) * sourceArea;
        if (resampling) {
          for (let row = 0; row < baseSize; row++) {
            for (let column = 0; column < patchSize; column++) {
              let value = 0;
              for (let sourceColumn = 0; sourceColumn < baseSize; sourceColumn++) {
                value +=
                  matrix[sourceStart + row * baseSize + sourceColumn] *
                  resampling[column][sourceColumn];
              }
              horizontal[row * patchSize + column] = value;
            }
          }
        }
        for (let row = 0; row < patchSize; row++) {
          for (let column = 0; column < patchSize; column++) {
            let value = matrix[sourceStart + row * baseSize + column];
            if (resampling) {
              value = 0;
              for (let sourceRow = 0; sourceRow < baseSize; sourceRow++) {
                value += horizontal[sourceRow * patchSize + column] * resampling[row][sourceRow];
              }
            }
            const feature = band * patchArea + row * patchSize + column;
            packed[start + feature * width + output] = value;
          }
        }
      }
    }
    validateRequirement(
      id,
      packed.subarray(start, start + bandCount * patchArea * width).every(Number.isFinite),
      `weights.${tensorName} patchSize conversion must produce finite float32 values`
    );
    copy(`${projection}.bias`, [width]);
  }

  for (let block = 0; block < blockCount; block++) {
    const name = `blocks.${block}`;
    const attention = `${name}.attn`;
    norm(`${name}.norm1`);
    const queryKeyValueWidth = 3 * width;
    const matrixStart = offset(`${attention}.qkv.weight`);
    const biasStart = offset(`${attention}.qkv.bias`);
    for (const [index, kind] of ['q', 'k', 'v'].entries()) {
      const matrix = read(`${attention}.${kind}.weight`, [width, width]);
      for (let feature = 0; feature < width; feature++) {
        for (let output = 0; output < width; output++) {
          packed[matrixStart + feature * queryKeyValueWidth + index * width + output] =
            matrix[output * width + feature];
        }
      }
      packed.set(read(`${attention}.${kind}.bias`, [width]), biasStart + index * width);
    }
    linear(`${attention}.proj`, width, width);
    norm(`${name}.norm2`);
    linear(`${name}.mlp.fc1`, width, expandedWidth);
    linear(`${name}.mlp.fc2`, expandedWidth, width);
  }
  norm('norm');
  return packed;
}

function readGalileoCheckpoint(source: ArrayBuffer | Uint8Array) {
  const id = GALILEO_ID;
  let tensors: ReadonlyMap<string, NeuralSafetensorsTensor>;
  try {
    ({tensors} = parseNeuralSafetensors(source));
  } catch (error) {
    validateRequirement(id, false, `weights must be a valid safetensors file (${String(error)})`);
  }
  const canonical = new Map<string, NeuralSafetensorsTensor>();
  for (const [original, tensor] of tensors) {
    const name = original.replaceAll('.backbone', '');
    validateRequirement(
      id,
      !canonical.has(name),
      `weights.${name} must have one checkpoint tensor`
    );
    canonical.set(name, tensor);
  }
  return canonical;
}
