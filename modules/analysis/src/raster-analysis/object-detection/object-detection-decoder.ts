// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUSort} from '@luma.gl/graph/gpu-primitives';
import {type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {GET_ORDERED_KEY_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  GPUNeuralDeformableConvolution,
  GPUNeuralFlashAttention
} from '../../analysis-core/neural-kernels/index';
import type {ObjectDetectionPlan} from './gpu-image-object-detection';
import type {DetectionFloatView, ObjectDetectionGraph} from './object-detection-graph';
import {
  getObjectDetectionSelfAttentionShape,
  type ImageObjectDetectionTopology
} from './object-detection-parameters';

const REFINE_BOX_WGSL = /* wgsl */ `
fn refineBox(reference: vec4f, delta: vec4f) -> vec4f {
  return vec4f(reference.xy + delta.xy * reference.zw, reference.zw * exp(delta.zw));
}
`;

export function createObjectDetectionDecoder<Parameters>(
  commands: ObjectDetectionGraph<Parameters>,
  plan: ObjectDetectionPlan,
  memory: DetectionFloatView,
  invalid: GraphDataView<'uint32'>
) {
  const {topology, classCount} = plan;
  const {hiddenWidth, queryCount, inputSize, patchSize, decoderLayers, feedForwardWidth} = topology;
  const side = inputSize / patchSize;
  const spatialSize = side ** 2;
  const encoderPrefix = 'transformer.enc_output';
  // At the two stock resolutions every P4 centre is strictly inside (0.01, 0.99).
  const proposalFeatures = commands.normalize(
    `${encoderPrefix}_norm.0`,
    commands.linear(`${encoderPrefix}.0`, memory, [spatialSize, hiddenWidth, hiddenWidth], invalid),
    spatialSize,
    hiddenWidth,
    '1e-5'
  );
  const proposalLogits = commands.linear(
    'transformer.enc_out_class_embed.0',
    proposalFeatures,
    [spatialSize, hiddenWidth, classCount],
    invalid
  );
  const proposalKeys = commands.integers('proposal-keys', spatialSize);
  const proposalRows = commands.integers('proposal-rows', spatialSize);
  commands.dispatch(
    'proposal-rank',
    spatialSize,
    [
      ['logits', proposalLogits],
      ['keys', proposalKeys, 'read_write'],
      ['rows', proposalRows, 'read_write']
    ],
    /* wgsl */ `
// contract-allow: single-invocation bounded class axis, at most 256 checkpoint classes.
var maximum = -3.4028234663852886e38;
for (var classIndex = 0u; classIndex < ${classCount}u; classIndex++) {
  maximum = max(maximum, logits[logitsOffset + index * ${classCount}u + classIndex]);
}
let canonicalScore = select(maximum, 0.0, maximum == 0.0);
keys[keysOffset + index] = getOrderedKey(canonicalScore);
rows[rowsOffset + index] = index;
`,
    GET_ORDERED_KEY_WGSL
  );
  const sortedRows = commands.integers('sorted-proposal-rows', spatialSize);
  commands.add(
    new GPUSort({
      id: commands.name('sort-proposals'),
      keys: proposalKeys,
      values: proposalRows,
      outputKeys: commands.integers('sorted-proposal-keys', spatialSize),
      outputValues: sortedRows,
      algorithm: 'bitonic',
      direction: 'descending'
    })
  );
  const selected = commands.write(
    'selected-proposal-features',
    queryCount * hiddenWidth,
    [
      ['source', proposalFeatures],
      ['rows', sortedRows]
    ],
    `let row = rows[rowsOffset + index / ${hiddenWidth}u];
destination[destinationOffset + index] = source[sourceOffset + row * ${hiddenWidth}u + index % ${hiddenWidth}u];`
  );
  const proposalDeltas = commands.boxHead(
    'transformer.enc_out_bbox_embed.0',
    selected,
    queryCount,
    hiddenWidth,
    invalid
  );
  const references = commands.floats('decoder-reference-boxes', queryCount * 4);
  commands.dispatch(
    'decoder-reference-boxes',
    queryCount,
    [
      ['rows', sortedRows],
      ['deltas', proposalDeltas],
      ['learned', commands.weight('refpoint_embed.weight')],
      ['destination', references, 'read_write']
    ],
    /* wgsl */ `
let row = rows[rowsOffset + index];
let center = (vec2f(f32(row % ${side}u), f32(row / ${side}u)) + 0.5) / ${side}.0;
let anchor = vec4f(center, vec2f(0.05));
let base = index * 4u;
let delta = vec4f(deltas[deltasOffset + base], deltas[deltasOffset + base + 1u],
  deltas[deltasOffset + base + 2u], deltas[deltasOffset + base + 3u]);
let learnedDelta = vec4f(learned[learnedOffset + base], learned[learnedOffset + base + 1u],
  learned[learnedOffset + base + 2u], learned[learnedOffset + base + 3u]);
let reference = refineBox(refineBox(anchor, delta), learnedDelta);
for (var component = 0u; component < 4u; component++) {
  destination[destinationOffset + base + component] = reference[component];
}
`,
    REFINE_BOX_WGSL
  );
  const sine = createObjectDetectionReferenceSine(commands, topology, references);
  const positionPrefix = 'transformer.decoder.ref_point_head.layers';
  const positionHidden = commands.linear(
    `${positionPrefix}.0`,
    sine,
    [queryCount, 2 * hiddenWidth, hiddenWidth],
    invalid,
    'relu'
  );
  const queryPosition = commands.linear(
    `${positionPrefix}.1`,
    positionHidden,
    [queryCount, hiddenWidth, hiddenWidth],
    invalid
  );
  let state = commands.weight('query_feat.weight');
  // Lite refinement reuses the same references for every decoder layer.
  for (let layer = 0; layer < decoderLayers; layer++) {
    const prefix = `transformer.decoder.layers.${layer}`;
    const self = createDecoderSelfAttention(
      commands,
      plan,
      `${prefix}.self_attn`,
      state,
      queryPosition,
      invalid
    );
    state = commands.normalize(`${prefix}.norm1`, self, queryCount, hiddenWidth, '1e-5', state);
    const cross = createDecoderCrossAttention(
      commands,
      plan,
      `${prefix}.cross_attn`,
      commands.sum(state, queryPosition),
      memory,
      references,
      invalid
    );
    state = commands.normalize(`${prefix}.norm2`, cross, queryCount, hiddenWidth, '1e-5', state);
    const expanded = commands.linear(
      `${prefix}.linear1`,
      state,
      [queryCount, hiddenWidth, feedForwardWidth],
      invalid,
      'relu'
    );
    const feedForward = commands.linear(
      `${prefix}.linear2`,
      expanded,
      [queryCount, feedForwardWidth, hiddenWidth],
      invalid
    );
    state = commands.normalize(
      `${prefix}.norm3`,
      feedForward,
      queryCount,
      hiddenWidth,
      '1e-5',
      state
    );
  }
  const final = commands.normalize(
    'transformer.decoder.norm',
    state,
    queryCount,
    hiddenWidth,
    '1e-5'
  );
  const logits = commands.linear(
    'class_embed',
    final,
    [queryCount, hiddenWidth, classCount],
    invalid
  );
  const deltas = commands.boxHead('bbox_embed', final, queryCount, hiddenWidth, invalid);
  const boxes = commands.write(
    'regressed-boxes',
    queryCount * 4,
    [
      ['references', references],
      ['deltas', deltas]
    ],
    /* wgsl */ `
let base = (index / 4u) * 4u;
let reference = vec4f(references[referencesOffset + base], references[referencesOffset + base + 1u],
  references[referencesOffset + base + 2u], references[referencesOffset + base + 3u]);
let delta = vec4f(deltas[deltasOffset + base], deltas[deltasOffset + base + 1u],
  deltas[deltasOffset + base + 2u], deltas[deltasOffset + base + 3u]);
destination[destinationOffset + index] = refineBox(reference, delta)[index % 4u];
`,
    REFINE_BOX_WGSL
  );
  return {logits, boxes};
}

export function createObjectDetectionReferenceSine<Parameters>(
  commands: ObjectDetectionGraph<Parameters>,
  topology: ImageObjectDetectionTopology,
  references: DetectionFloatView
): DetectionFloatView {
  const {hiddenWidth, queryCount} = topology;
  const coordinateWidth = hiddenWidth / 2;
  return commands.write(
    'reference-sine',
    queryCount * 2 * hiddenWidth,
    [['reference', references]],
    /* wgsl */ `
let channel = index % ${2 * hiddenWidth}u;
let axis = channel / ${coordinateWidth}u;
let lane = channel % ${coordinateWidth}u;
let component = select(axis, axis ^ 1u, axis < 2u);
let referenceIndex = (index / ${2 * hiddenWidth}u) * 4u + component;
let angle = reference[referenceOffset + referenceIndex] * 6.283185307179586 /
  pow(10000.0, f32((lane / 2u) * 2u) / ${coordinateWidth}.0);
destination[destinationOffset + index] = select(sin(angle), cos(angle), lane % 2u != 0u);
`
  );
}

function createDecoderSelfAttention<Parameters>(
  commands: ObjectDetectionGraph<Parameters>,
  plan: ObjectDetectionPlan,
  prefix: string,
  state: DetectionFloatView,
  position: DetectionFloatView,
  invalid: GraphDataView<'uint32'>
): DetectionFloatView {
  const {queryCount, hiddenWidth} = plan.topology;
  const attentionShape = getObjectDetectionSelfAttentionShape(plan.topology);
  const headWidth = attentionShape.queryWidth;
  const length = queryCount * hiddenWidth;
  const positioned = commands.sum(state, position);
  const project = (name: string, source: DetectionFloatView) => {
    const projected = commands.linear(
      `${prefix}.${name}`,
      source,
      [queryCount, hiddenWidth, hiddenWidth],
      invalid
    );
    return commands.write(
      'self-attention-heads',
      length,
      [['source', projected]],
      /* wgsl */ `
let head = index / ${queryCount * headWidth}u;
let row = (index / ${headWidth}u) % ${queryCount}u;
let channel = head * ${headWidth}u + index % ${headWidth}u;
destination[destinationOffset + index] = source[sourceOffset + row * ${hiddenWidth}u + channel];
`
    );
  };
  const query = project('query', positioned);
  const key = project('key', positioned);
  const inputValues = project('value', state);
  const values = commands.floats('self-attention-values', length);
  const complete = commands.integers('self-attention-complete', 1);
  commands.add(
    new GPUNeuralFlashAttention({
      id: commands.name('decoder-self-attention'),
      device: commands.graph.device,
      ...attentionShape,
      query,
      key,
      inputValues,
      output: {values, status: {complete}}
    })
  );
  commands.recordNeuralStatus(complete, invalid);
  const merged = commands.write(
    'merge-self-attention-heads',
    length,
    [['source', values]],
    /* wgsl */ `
let row = index / ${hiddenWidth}u;
let channel = index % ${hiddenWidth}u;
let head = channel / ${headWidth}u;
destination[destinationOffset + index] =
  source[sourceOffset + (head * ${queryCount}u + row) * ${headWidth}u + channel % ${headWidth}u];
`
  );
  return commands.linear(
    `${prefix}.out_proj`,
    merged,
    [queryCount, hiddenWidth, hiddenWidth],
    invalid
  );
}

export function createDecoderCrossAttention<Parameters>(
  commands: ObjectDetectionGraph<Parameters>,
  plan: Pick<ObjectDetectionPlan, 'topology'>,
  prefix: string,
  query: DetectionFloatView,
  memory: DetectionFloatView,
  references: DetectionFloatView,
  invalid: GraphDataView<'uint32'>
): DetectionFloatView {
  const {queryCount, hiddenWidth, crossAttentionHeads, inputSize, patchSize} = plan.topology;
  const side = inputSize / patchSize;
  const area = side ** 2;
  const projected = commands.linear(
    `${prefix}.value_proj`,
    memory,
    [area, hiddenWidth, hiddenWidth],
    invalid
  );
  const input = commands.write(
    'deformable-values-chw',
    area * hiddenWidth,
    [['source', projected]],
    `destination[destinationOffset + index] = source[sourceOffset + (index % ${area}u) * ${hiddenWidth}u + index / ${area}u];`
  );
  const offsets = commands.linear(
    `${prefix}.sampling_offsets`,
    query,
    [queryCount, hiddenWidth, crossAttentionHeads * 4],
    invalid
  );
  const logits = commands.linear(
    `${prefix}.attention_weights`,
    query,
    [queryCount, hiddenWidth, crossAttentionHeads * 2],
    invalid
  );
  // Symmetric padding needs three convolution taps to retain the same grid. The first two
  // carry RF-DETR's two samples; the last is disabled. Each head shares offsets across its
  // channels, while depthwise weight groups keep the channels independent.
  const tapCount = 3;
  const tapRows = crossAttentionHeads * tapCount * area;
  const convolutionOffsets = commands.floats('deformable-offsets', tapRows * 2);
  const modulation = commands.floats('deformable-modulation', tapRows);
  commands.dispatch(
    'deformable-sampling',
    tapRows,
    [
      ['learnedOffsets', offsets],
      ['logits', logits],
      ['references', references],
      ['convolutionOffsets', convolutionOffsets, 'read_write'],
      ['modulation', modulation, 'read_write']
    ],
    /* wgsl */ `
let pixel = index % ${area}u;
let tap = (index / ${area}u) % 3u;
let head = index / ${area * tapCount}u;
let offsetWord = (head * 3u + tap) * ${area * 2}u + pixel;
var displacement = vec2f(33554432.0);
var probability = 0.0;
if (pixel < ${queryCount}u && tap < 2u) {
  let referenceWord = referencesOffset + pixel * 4u;
  let center = vec2f(references[referenceWord], references[referenceWord + 1u]);
  let extent = vec2f(references[referenceWord + 2u], references[referenceWord + 3u]);
  let learnedWord = learnedOffsetsOffset + (pixel * ${crossAttentionHeads}u + head) * 4u + tap * 2u;
  let learned = vec2f(learnedOffsets[learnedWord], learnedOffsets[learnedWord + 1u]);
  // RF-DETR uses box-relative offsets divided by twice the sample count.
  let normalized = center + learned * extent * 0.25;
  let pixelCenter = normalized * ${side}.0 - vec2f(0.5);
  let convolutionCenter = vec2f(f32(pixel % ${side}u) + f32(tap) - 1.0, f32(pixel / ${side}u));
  displacement = pixelCenter - convolutionCenter;
  let logitWord = logitsOffset + (pixel * ${crossAttentionHeads}u + head) * 2u;
  let first = logits[logitWord];
  let second = logits[logitWord + 1u];
  let maximum = max(first, second);
  let firstWeight = exp(first - maximum);
  let secondWeight = exp(second - maximum);
  probability = select(firstWeight, secondWeight, tap == 1u) / (firstWeight + secondWeight);
}
convolutionOffsets[convolutionOffsetsOffset + offsetWord] = displacement.y;
convolutionOffsets[convolutionOffsetsOffset + offsetWord + ${area}u] = displacement.x;
modulation[modulationOffset + index] = probability;
`
  );
  const tapWeights = commands.floats('deformable-unit-weights', hiddenWidth * tapCount);
  commands.dispatch(
    'deformable-unit-weights',
    tapWeights.length,
    [['weights', tapWeights, 'read_write']],
    'weights[weightsOffset + index] = 1.0;'
  );
  const sampled = commands.floats('deformable-values', area * hiddenWidth);
  const complete = commands.integers('deformable-complete', 1);
  commands.add(
    new GPUNeuralDeformableConvolution({
      id: commands.name('decoder-deformable-attention'),
      device: commands.graph.device,
      shape: {
        batchSize: 1,
        inputHeight: side,
        inputWidth: side,
        inputChannels: hiddenWidth,
        outputChannels: hiddenWidth,
        kernelHeight: 1,
        kernelWidth: tapCount,
        paddingX: 1
      },
      input,
      groups: hiddenWidth,
      offsetGroups: crossAttentionHeads,
      offsets: convolutionOffsets,
      modulation,
      weights: {format: 'float32', values: tapWeights},
      output: {values: sampled, status: {complete}}
    })
  );
  commands.recordNeuralStatus(complete, invalid);
  const merged = commands.write(
    'deformable-values-hwc',
    queryCount * hiddenWidth,
    [['source', sampled]],
    `destination[destinationOffset + index] = source[sourceOffset + (index % ${hiddenWidth}u) * ${area}u + index / ${hiddenWidth}u];`
  );
  return commands.linear(
    `${prefix}.output_proj`,
    merged,
    [queryCount, hiddenWidth, hiddenWidth],
    invalid
  );
}
