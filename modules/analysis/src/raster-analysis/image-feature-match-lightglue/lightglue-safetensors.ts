// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {validateCapacity, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {
  getNeuralSafetensorsFloat32,
  type NeuralSafetensors,
  parseNeuralSafetensors
} from '../../analysis-core/neural-kernels/safetensors';
import {
  ALIKED_WEIGHTS,
  LIGHTGLUE_ASSIGNMENT_LAYER_LENGTH,
  LIGHTGLUE_ASSIGNMENT_WEIGHTS,
  LIGHTGLUE_ID,
  LIGHTGLUE_LAYER_COUNT,
  LIGHTGLUE_LAYER_WEIGHTS,
  LIGHTGLUE_PROJECTION_WEIGHTS,
  type WeightLayout
} from './image-feature-match-lightglue-parameters';

/** Packed checkpoint records. Upload each array to its own packed float32 storage view. */
export type GPUImageFeatureMatchLightGlueWeightValues = {
  aliked: Float32Array;
  projection: Float32Array;
  layers: readonly Float32Array[];
  assignment: Float32Array;
};

/**
 * Decode the folded Rigi ALIKED-n16 and grouped-QKV LightGlue-ALIKED checkpoints.
 * The LightGlue checkpoint must declare `qkv: "grouped"` in its safetensors metadata.
 */
export function readGPUImageFeatureMatchLightGlueSafetensors(
  aliked: ArrayBufferLike | Uint8Array,
  lightGlue: ArrayBufferLike | Uint8Array,
  maximumIterations = LIGHTGLUE_LAYER_COUNT
): GPUImageFeatureMatchLightGlueWeightValues {
  validateCapacity(LIGHTGLUE_ID, 'maximumIterations', maximumIterations, 1, LIGHTGLUE_LAYER_COUNT);
  const extractor = readHeader('aliked', aliked);
  const matcher = readHeader('lightGlue', lightGlue);
  return {
    aliked: pack(extractor, ALIKED_WEIGHTS),
    projection: pack(matcher, LIGHTGLUE_PROJECTION_WEIGHTS),
    layers: LIGHTGLUE_LAYER_WEIGHTS.slice(0, maximumIterations).map(layout =>
      pack(matcher, layout)
    ),
    assignment: pack(
      matcher,
      LIGHTGLUE_ASSIGNMENT_WEIGHTS,
      maximumIterations * LIGHTGLUE_ASSIGNMENT_LAYER_LENGTH
    )
  };
}

function readHeader(name: string, source: ArrayBufferLike | Uint8Array) {
  let checkpoint: NeuralSafetensors;
  try {
    checkpoint = parseNeuralSafetensors(
      source instanceof Uint8Array ? source : new Uint8Array(source)
    );
  } catch (error) {
    throw new Error(`${LIGHTGLUE_ID}: ${name} safetensors container is invalid: ${error}`, {
      cause: error
    });
  }
  const {layout, qkv} = checkpoint.metadata;
  validateRequirement(
    LIGHTGLUE_ID,
    layout === undefined || layout === 'rigi-features-1',
    `${name} safetensors metadata layout must be rigi-features-1 when specified`
  );
  validateRequirement(
    LIGHTGLUE_ID,
    name !== 'lightGlue' || qkv === 'grouped',
    'lightGlue safetensors metadata qkv must be grouped'
  );
  return {name, tensors: checkpoint.tensors};
}

function pack(
  checkpoint: ReturnType<typeof readHeader>,
  layout: WeightLayout,
  length = layout.length
) {
  const packed = new Float32Array(length);
  for (const tensor of layout.entries.values()) {
    if (tensor.offset >= length) break;
    const record = checkpoint.tensors.get(tensor.name);
    const label = `${checkpoint.name}.${tensor.name}`;
    validateRequirement(
      LIGHTGLUE_ID,
      record !== undefined &&
        record.shape.length === tensor.shape.length &&
        tensor.shape.every((axis, index) => record.shape[index] === axis),
      `${label} must have shape [${tensor.shape.join(', ')}]`
    );
    validateRequirement(
      LIGHTGLUE_ID,
      record.dtype === 'F16' || record.dtype === 'F32',
      `${label} dtype must be F16 or F32`
    );
    const values = getNeuralSafetensorsFloat32(record);
    for (const [index, value] of values.entries()) {
      validateRequirement(LIGHTGLUE_ID, Number.isFinite(value), `${label} values must be finite`);
      const target = tensor.transpose
        ? (index % tensor.shape[1]) * tensor.shape[0] + Math.floor(index / tensor.shape[1])
        : index;
      packed[tensor.offset + target] = value;
    }
  }
  return packed;
}
