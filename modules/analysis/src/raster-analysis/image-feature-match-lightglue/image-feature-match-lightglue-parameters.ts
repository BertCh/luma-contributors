// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {validateFiniteNumber} from '@luma-contributors/analysis/analysis-core';

export const LIGHTGLUE_ID = 'image-feature-match-lightglue';
export const ALIKED_DESCRIPTOR_DIMENSIONS = 128;
export const ALIKED_SAMPLE_POSITIONS = 16;
// The ALIKED encoder has a total downsampling stride of 32.
export const ALIKED_IMAGE_ALIGNMENT = 32;
export const LIGHTGLUE_HEAD_COUNT = 4;
export const LIGHTGLUE_DIMENSIONS = 256;
export const LIGHTGLUE_HEAD_DIMENSIONS = LIGHTGLUE_DIMENSIONS / LIGHTGLUE_HEAD_COUNT;
// The checkpoint supplies nine distinct transformer blocks and assignment heads.
export const LIGHTGLUE_LAYER_COUNT = 9;
export const LIGHTGLUE_PARAMETER_COUNT = 4;

export type GPUImageFeatureMatchLightGlueParameters = {
  detectionThreshold?: number;
  matchThreshold?: number;
  depthConfidence?: number;
  widthConfidence?: number;
};

/** Pack detection, match, depth, and width thresholds in that order. One disables depth or width. */
export function getGPUImageFeatureMatchLightGlueParameterValues(
  parameters: GPUImageFeatureMatchLightGlueParameters = {}
): Float32Array {
  const values = {
    detectionThreshold: parameters.detectionThreshold ?? 0.01,
    matchThreshold: parameters.matchThreshold ?? 0.1,
    depthConfidence: parameters.depthConfidence ?? 0.95,
    widthConfidence: parameters.widthConfidence ?? 0.99
  };
  for (const [name, value] of Object.entries(values)) {
    validateFiniteNumber(LIGHTGLUE_ID, name, value, 0, 1);
  }
  return Float32Array.of(...Object.values(values));
}

type TensorDefinition = {name: string; shape: readonly number[]; transpose?: true};

function makeLayout(tensors: readonly TensorDefinition[]) {
  let length = 0;
  const entries = new Map<string, TensorDefinition & {offset: number; length: number}>();
  for (const tensor of tensors) {
    const words = tensor.shape.reduce((product, axis) => product * axis, 1);
    entries.set(tensor.name, {...tensor, offset: length, length: words});
    length += words;
  }
  return {
    length,
    entries,
    get(name: string) {
      const entry = entries.get(name);
      if (!entry) throw new Error(`${LIGHTGLUE_ID}: unknown checkpoint tensor ${name}`);
      return entry;
    }
  };
}

export type WeightLayout = ReturnType<typeof makeLayout>;

function convolution(
  name: string,
  inputChannels: number,
  outputChannels: number,
  kernel: number,
  bias = true
): TensorDefinition[] {
  const weight = {name: `${name}.w`, shape: [outputChannels, inputChannels, kernel, kernel]};
  return bias ? [weight, {name: `${name}.b`, shape: [outputChannels]}] : [weight];
}

export const ALIKED_WEIGHTS = makeLayout([
  ...convolution('block1.conv1', 3, 16, 3),
  ...convolution('block1.conv2', 16, 16, 3),
  ...[32, 64, 128].flatMap((channels, index) => {
    const name = `block${index + 2}`;
    const inputChannels = channels / 2;
    return [
      ...convolution(`${name}.conv1`, inputChannels, channels, 3),
      ...convolution(`${name}.conv2`, channels, channels, 3),
      ...convolution(`${name}.down`, inputChannels, channels, 1),
      ...(index === 0
        ? []
        : [
            ...convolution(`${name}.conv1.offset`, inputChannels, 18, 3),
            ...convolution(`${name}.conv2.offset`, channels, 18, 3)
          ])
    ];
  }),
  ...[16, 32, 64, 128].flatMap((channels, index) => [
    ...convolution(`agg${index + 1}`, channels, 32, 1, false),
    ...convolution(`score.in${index + 1}`, 32, 8, 1, false)
  ]),
  ...convolution('score.c1', 8, 4, 3, false),
  ...convolution('score.c2', 4, 4, 3, false),
  ...convolution('score.c3', 4, 1, 3, false),
  ...convolution('desc.offset1', 128, 32, 3),
  ...convolution('desc.offset2', 32, 32, 1),
  {name: 'desc.sf.w', shape: [128, 128]},
  {name: 'desc.agg.w', shape: [2048, 128]}
]);

const dimensions = LIGHTGLUE_DIMENSIONS;
function linear(name: string, input: number, output: number, transpose?: true): TensorDefinition[] {
  return [
    {name: `${name}.weight`, shape: [output, input], transpose},
    {name: `${name}.bias`, shape: [output]}
  ];
}

function feedForward(name: string): TensorDefinition[] {
  return [
    ...linear(`${name}.ffn.0`, dimensions * 2, dimensions * 2),
    {name: `${name}.ffn.1.weight`, shape: [dimensions * 2]},
    {name: `${name}.ffn.1.bias`, shape: [dimensions * 2]},
    ...linear(`${name}.ffn.3`, dimensions * 2, dimensions)
  ];
}

export const LIGHTGLUE_PROJECTION_WEIGHTS = makeLayout([
  ...linear('input_proj', ALIKED_DESCRIPTOR_DIMENSIONS, dimensions, true),
  {name: 'posenc.Wr.weight', shape: [LIGHTGLUE_HEAD_DIMENSIONS / 2, 2]}
]);

export const LIGHTGLUE_LAYER_WEIGHTS = Array.from({length: LIGHTGLUE_LAYER_COUNT}, (_, layer) => {
  const self = `transformers.${layer}.self_attn`;
  const cross = `transformers.${layer}.cross_attn`;
  return makeLayout([
    ...linear(`${self}.Wqkv`, dimensions, dimensions * 3),
    ...linear(`${self}.out_proj`, dimensions, dimensions),
    ...feedForward(self),
    ...linear(`${cross}.to_qk`, dimensions, dimensions),
    ...linear(`${cross}.to_v`, dimensions, dimensions),
    ...linear(`${cross}.to_out`, dimensions, dimensions),
    ...feedForward(cross),
    ...(layer + 1 === LIGHTGLUE_LAYER_COUNT
      ? []
      : linear(`token_confidence.${layer}.token.0`, dimensions, 1))
  ]);
});

export const LIGHTGLUE_ASSIGNMENT_WEIGHTS = makeLayout(
  Array.from({length: LIGHTGLUE_LAYER_COUNT}, (_, layer) => [
    ...linear(`log_assignment.${layer}.final_proj`, dimensions, dimensions),
    ...linear(`log_assignment.${layer}.matchability`, dimensions, 1)
  ]).flat()
);

export const LIGHTGLUE_ASSIGNMENT_LAYER_LENGTH =
  LIGHTGLUE_ASSIGNMENT_WEIGHTS.length / LIGHTGLUE_LAYER_COUNT;
