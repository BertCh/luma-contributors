// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getGPUNeuralLayerNormParameterValues} from '@luma-contributors/analysis/analysis-core';
import {
  GPUTinyCLIPEncoder,
  TinyCLIPTokenizer,
  type GPUTinyCLIPEncoderProps
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuilder} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './tinyclip-encoder.parameters';

export const TINYCLIP_DEMO_PROMPTS = ['red', 'red red'] as const;

function createIllustrativeTower(builder: RunBuilder, kind: 'text' | 'image') {
  const floats = (name: string, ...values: number[]) =>
    builder.upload(`tinyclip-${kind}-${name}`, 'float32', Float32Array.of(...values));
  const output = {
    pooledEmbedding: builder.allocate(`tinyclip-${kind}-pooled`, 'float32', 2),
    embedding: builder.allocate(`tinyclip-${kind}-embedding`, 'float32', 2),
    complete: builder.allocate(`tinyclip-${kind}-complete`, 'uint32', 1)
  };
  const shift = floats('shift', 0, 0).view;
  const norm = {scale: floats('scale', 1, 1).view, shift};
  const zeroLinear = {weights: floats('zero-linear', 0, 0, 0, 0).view, bias: shift};
  const identity = {weights: floats('identity', 1, 0, 0, 1).view, bias: shift};
  const epsilon = floats('epsilon', 0.26);
  const props: Omit<GPUTinyCLIPEncoderProps, 'tower' | 'positionEmbedding' | 'projection'> = {
    id: `tinyclip-demo-${kind}`,
    modelWidth: 2,
    headCount: 1,
    hiddenWidth: 1,
    embeddingWidth: 2,
    parameters: epsilon.view,
    blocks: [
      {
        attentionNorm: norm,
        query: zeroLinear,
        key: zeroLinear,
        value: identity,
        attentionOutput: kind === 'image' ? identity : zeroLinear,
        feedForwardNorm: norm,
        feedForwardExpansion: {weights: shift, bias: floats('hidden-bias', 0).view},
        feedForwardOutput: {weights: shift, bias: shift}
      }
    ],
    outputNorm: norm,
    output: {
      pooledEmbedding: output.pooledEmbedding.view,
      embedding: output.embedding.view,
      status: {complete: output.complete.view}
    }
  };
  return {floats, props, output, epsilon};
}

export function addIllustrativeTinyCLIPText(builder: RunBuilder) {
  const {floats, props, output, epsilon} = createIllustrativeTower(builder, 'text');
  const tokenizer = new TinyCLIPTokenizer({
    contextLength: 4,
    vocabularySize: 6,
    startTokenId: 1,
    endTokenId: 2,
    paddingTokenId: 0,
    vocabulary: {r: 3, e: 4, 'red</w>': 5},
    merges: [
      ['r', 'e'],
      ['re', 'd</w>']
    ]
  });
  const prompts = TINYCLIP_DEMO_PROMPTS.map(prompt => tokenizer.tokenize(prompt));
  const tokenIds = builder.upload('tinyclip-token-ids', 'uint32', prompts[0].tokenIds);
  const endTokenPosition = builder.upload(
    'tinyclip-end-position',
    'uint32',
    prompts[0].endTokenPosition
  );
  // As in the grounding fixture, the two prompts place EOT on opposite position rows.
  builder.graph.add(
    new GPUTinyCLIPEncoder({
      ...props,
      tower: {
        kind: 'text',
        contextLength: tokenizer.contextLength,
        vocabularySize: tokenizer.vocabularySize,
        startTokenId: tokenizer.startTokenId,
        endTokenId: tokenizer.endTokenId,
        tokenIds: tokenIds.view,
        endTokenPosition: endTokenPosition.view,
        tokenEmbedding: floats('tokens', ...new Float32Array(12)).view
      },
      positionEmbedding: floats('positions', 0, 0, 0, 0, 1, -1, -1, 1).view,
      projection: floats('projection', 1, 0, 0, 0).view
    })
  );
  return {
    ...output,
    text: {embedding: output.embedding.view, status: {complete: output.complete.view}},
    update(promptIndex: number, value: number) {
      tokenIds.write(prompts[promptIndex].tokenIds);
      endTokenPosition.write(prompts[promptIndex].endTokenPosition);
      epsilon.write(getGPUNeuralLayerNormParameterValues(value));
    }
  };
}

export default defineOperationRun({
  parameters,
  caption: 'Projected text and RGB rows with deterministic illustrative TinyCLIP weights.',
  createInputs: ({world}) => ({
    rgb: Float32Array.of(0.8, 0.5, 0.7, 0.9, 0.1, 0.5, 0.3, 0.2, 0.2, 0.1, 0.2, 0.1),
    axis: Float32Array.of(
      0.04 * world.width,
      0.525,
      0.46 * world.width,
      0.525,
      0.54 * world.width,
      0.525,
      0.96 * world.width,
      0.525
    )
  }),
  build(builder, {rgb, axis}) {
    const text = addIllustrativeTinyCLIPText(builder);
    const image = createIllustrativeTower(builder, 'image');
    builder.graph.add(
      new GPUTinyCLIPEncoder({
        ...image.props,
        tower: {
          kind: 'image',
          imageSize: 2,
          patchSize: 1,
          image: image.floats('rgb', ...rgb).view,
          patchEmbedding: image.floats('patch', 1, -1, 0, -1, 1, 0).view,
          classEmbedding: image.floats('class', 0.1, 0).view,
          inputNorm: image.props.outputNorm
        },
        positionEmbedding: image.floats('positions', 0, 0, 0.1, 0, 0.1, 0, 0.1, 0, 0.1, 0).view,
        projection: image.floats('projection', 1, 0, 0, 1).view
      })
    );
    return {
      outputs: {
        text: text.pooledEmbedding,
        image: image.output.pooledEmbedding,
        axis: builder.upload('zero-guides', 'float32x4', axis)
      },
      update(values) {
        text.update(values.tokenIds, values.epsilon);
        image.epsilon.write(getGPUNeuralLayerNormParameterValues(values.epsilon));
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'change prompt and epsilon',
    x: 'tokenIds',
    y: 'epsilon',
    decorate: (values, pointer) => ({
      glyphs: [{shape: 'dot', at: [pointer.x, pointer.y]}],
      readout: `${TINYCLIP_DEMO_PROMPTS[values.tokenIds]} · epsilon ${values.epsilon.toFixed(2)}`
    })
  }),
  draw: ({outputs, theme}) => [
    {
      layer: 'chart',
      kind: 'bars',
      values: outputs.text,
      range: [-1, 1],
      rectangle: [0.04, 0.15, 0.46, 0.9],
      color: [...theme.categories[0], 1] as const
    },
    {
      layer: 'chart',
      kind: 'bars',
      values: outputs.image,
      range: [-1, 1],
      rectangle: [0.54, 0.15, 0.96, 0.9],
      color: [...theme.categories[1], 1] as const
    },
    {layer: 'lines', context: true, segments: outputs.axis, color: [...theme.ink, 0.5] as const}
  ]
});
