// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {planMobileSAMDecoder} from './mobile-sam-decoder';
import {planMobileSAMEncoder} from './mobile-sam-encoder';
import {
  captureMobileSAMConfiguration,
  MOBILE_SAM_ID,
  resolveMobileSAMGrid,
  type MobileSAMConfiguration
} from './mobile-sam-parameters';

export type MobileSAMCheckpointLayout = {
  elementCount: number;
  tensors: Readonly<Record<string, {offset: number; shape: readonly number[]}>>;
};

function planMobileSAMWeightPrograms(configuration?: MobileSAMConfiguration) {
  const id = MOBILE_SAM_ID;
  const model = captureMobileSAMConfiguration(id, configuration);
  const grid = resolveMobileSAMGrid(id, model.imageSize, model.imageSize, model.imageSize);
  return [
    planMobileSAMEncoder(model, grid, [false, false, false]),
    planMobileSAMDecoder(model, grid, {
      pointCount: 1,
      box: false,
      multimask: false,
      inputComplete: false,
      promptEmbedding: false
    })
  ];
}

/** Returns the names and float32 allocation sizes of the packed groups without checkpoint data. */
export function getMobileSAMPackedWeightByteLengths(
  configuration?: MobileSAMConfiguration
): Readonly<Record<string, number>> {
  return Object.fromEntries(
    planMobileSAMWeightPrograms(configuration).flatMap(program =>
      Array.from(
        program.weightGroups,
        ([name, group]) => [name, group.length * Float32Array.BYTES_PER_ELEMENT] as const
      )
    )
  );
}

/**
 * Pack checkpoint tensors into the exact storage groups used by the GPU programs. The source is
 * a named float32 tensor archive in PyTorch shape/order. No model file loading or GPU allocation
 * happens here. Upload each returned array to a caller-owned STORAGE buffer.
 */
export function prepareMobileSAMWeights(
  values: Float32Array,
  layout: MobileSAMCheckpointLayout,
  configuration?: MobileSAMConfiguration
): Readonly<Record<string, Float32Array>> {
  const id = MOBILE_SAM_ID;
  validateRequirement(id, values instanceof Float32Array, 'checkpoint values must be Float32Array');
  validateRequirement(
    id,
    layout?.elementCount === values.length && Boolean(layout.tensors),
    'checkpoint layout must supply tensors and elementCount equal to values.length'
  );
  const programs = planMobileSAMWeightPrograms(configuration);
  const weights: Record<string, Float32Array> = {};
  const read = (name: string, shape: readonly number[]) => {
    const entry = layout.tensors[name];
    validateRequirement(
      id,
      Array.isArray(entry?.shape) &&
        entry.shape.length === shape.length &&
        shape.every((size, axis) => size === entry.shape[axis]),
      `checkpoint ${name}.shape must equal [${shape.join(', ')}]`
    );
    const length = shape.reduce((product, dimension) => product * dimension, 1);
    validateCapacity(id, `checkpoint ${name}.offset`, entry.offset, 0, values.length - length);
    const tensor = values.subarray(entry.offset, entry.offset + length);
    validateRequirement(
      id,
      tensor.every(Number.isFinite),
      `checkpoint ${name} must contain only finite float32 values`
    );
    return tensor;
  };
  const getBatchNorm = (name: string, channels: number) => {
    const gain = read(`${name}.weight`, [channels]);
    const shift = read(`${name}.bias`, [channels]);
    const mean = read(`${name}.running_mean`, [channels]);
    const variance = read(`${name}.running_var`, [channels]);
    validateRequirement(
      id,
      variance.every(value => value >= 0),
      `checkpoint ${name}.running_var must contain nonnegative values`
    );
    return {
      shift,
      mean,
      multiplier: Array.from(gain, (value, index) => value / Math.sqrt(variance[index] + 1e-5))
    };
  };
  for (const program of programs) {
    for (const [name, group] of program.weightGroups)
      weights[name] = new Float32Array(group.length);
    const normalizations = new Map<string, ReturnType<typeof getBatchNorm>>();
    for (const weight of program.weights.values()) {
      const {name, shape, group, offset, length, packing, batchNorm} = weight;
      const outputWidth = shape[0];
      const rowWidth = length / outputWidth;
      const destination = weights[group].subarray(offset, offset + length);
      let normalization = batchNorm && normalizations.get(batchNorm);
      if (batchNorm && !normalization) {
        normalization = getBatchNorm(batchNorm, outputWidth);
        normalizations.set(batchNorm, normalization);
      }
      if (packing === 'batchnorm-bias' && normalization) {
        const {shift, mean, multiplier} = normalization;
        for (let channel = 0; channel < outputWidth; channel++)
          destination[channel] = shift[channel] - mean[channel] * multiplier[channel];
      } else {
        const source = read(name, shape);
        if (packing === 'raw' && !normalization) {
          destination.set(source);
        } else {
          for (let row = 0; row < outputWidth; row++) {
            const multiplier = normalization ? normalization.multiplier[row] : 1;
            for (let column = 0; column < rowWidth; column++) {
              const sourceIndex = row * rowWidth + column;
              const targetIndex =
                packing === 'transpose' ? column * outputWidth + row : sourceIndex;
              destination[targetIndex] = source[sourceIndex] * multiplier;
            }
          }
        }
      }
      validateRequirement(
        id,
        destination.every(Number.isFinite),
        `checkpoint ${name} must remain finite after float32 packing`
      );
    }
  }
  return weights;
}
