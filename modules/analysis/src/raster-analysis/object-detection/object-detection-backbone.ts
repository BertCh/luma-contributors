// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUMatMul} from '@luma.gl/graph/gpu-primitives';
import {type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {GPUNeuralActivation, GPUNeuralConvolution} from '../../analysis-core/neural-kernels/index';
import {
  createImageDenseFeaturesPlan,
  IMAGE_DENSE_FEATURES_WORKGROUP_SIZE,
  type ImageDenseFeaturesScratch,
  type ImageDenseFeaturesStorage
} from '../image-dense-features/image-dense-features-plan';
import {getDepthAttentionKernel} from '../monocular-depth/monocular-depth-kernels';
import type {DetectionFloatView, ObjectDetectionGraph} from './object-detection-graph';
import type {ObjectDetectionPlan} from './gpu-image-object-detection';
import type {ImageObjectDetectionTopology} from './object-detection-parameters';

export function createObjectDetectionBackbone<Parameters>(
  commands: ObjectDetectionGraph<Parameters>,
  plan: ObjectDetectionPlan
): {memory: DetectionFloatView; invalid: GraphDataView<'uint32'>} {
  const {topology, backboneModel, backboneLayout, inputs} = plan;
  const {inputSize, patchSize, backboneWidth, backboneHeads, featureStages, globalBlocks} =
    topology;
  const patchSide = inputSize / patchSize;
  const windowSide = patchSide / 2;
  const windowTokens = windowSide ** 2 + 1;
  const tokenCount = 4 * windowTokens;
  const scratch = new Map<ImageDenseFeaturesScratch, GraphDataView>();
  const invalid = commands.integers('invalid-image', 1);
  const external: Record<string, GraphDataView | undefined> = {...inputs};
  const resolve = (storage: ImageDenseFeaturesStorage): GraphDataView => {
    if (typeof storage === 'string') return external[storage]!;
    if ('buffer' in storage) return commands.weight(`backbone.${storage.name}`);
    let view = scratch.get(storage);
    if (!view) {
      // The original image plan already owns the invalid flag's clear and RGB validation.
      view = storage.format === 'uint32' ? invalid : commands.floats(storage.name, storage.length);
      scratch.set(storage, view);
    }
    return view;
  };
  const options = {
    width: inputSize,
    height: inputSize,
    layout: backboneLayout,
    masks: [Boolean(inputs['redMask']), Boolean(inputs['greenMask']), Boolean(inputs['blueMask'])],
    initialTokens: false,
    pixelEmbeddings: false,
    patchValidity: false,
    pixelValidity: false
  };
  // Position embeddings are added once in full-image order, before copying CLS to each window.
  const embeddingSteps = createImageDenseFeaturesPlan({
    ...options,
    model: {...backboneModel, blockCount: 0}
  });
  // In the reused block plan, the three extra rows simply reserve storage for the extra CLS
  // tokens. Initial tokens replace its own assembly step, so no register weights are read.
  const blockSteps = createImageDenseFeaturesPlan({
    ...options,
    initialTokens: true,
    model: {...backboneModel, registerCount: 3}
  });
  const runStep = (step: (typeof blockSteps)[number]) => {
    if ('matrix' in step) {
      const {source, weights, destination, rows, inner, columns} = step.matrix;
      commands.add(
        new GPUMatMul({
          id: commands.name(step.name),
          left: resolve(source) as DetectionFloatView,
          right: resolve(weights) as DetectionFloatView,
          output: resolve(destination) as DetectionFloatView,
          m: rows,
          k: inner,
          n: columns
        })
      );
      return;
    }
    const {invocationCount, cooperative, body, declarations, bindings} = step.kernel;
    commands.dispatch(
      step.name,
      invocationCount,
      bindings.map(({name, storage, access}) => [name, resolve(storage), access] as const),
      body.replace(/\bsample\b/g, 'pixelValue'),
      declarations,
      IMAGE_DENSE_FEATURES_WORKGROUP_SIZE,
      !cooperative
    );
  };
  for (const step of embeddingSteps) {
    if (step.name === 'patch-features') break;
    runStep(step);
  }
  const embeddingStep = embeddingSteps.find(step => step.name === 'tokens');
  // The encoder captures its assembled DINOv2 tokens here.
  if (!embeddingStep || !('kernel' in embeddingStep) || !embeddingStep.capture) {
    throw new Error(`${plan.id} backbone plan must expose the DINOv2 token assembly`);
  }
  external['initialTokens'] = commands.write(
    'window-tokens',
    tokenCount * backboneWidth,
    [['source', resolve(embeddingStep.capture)]],
    /* wgsl */ `
let item = index / ${backboneWidth}u;
let channel = index % ${backboneWidth}u;
let windowIndex = item / ${windowTokens}u;
let localToken = item % ${windowTokens}u;
var sourceRow = 0u;
if (localToken != 0u) {
  let patchIndex = localToken - 1u;
  let row = (windowIndex / 2u) * ${windowSide}u + patchIndex / ${windowSide}u;
  let column = (windowIndex % 2u) * ${windowSide}u + patchIndex % ${windowSide}u;
  sourceRow = 1u + row * ${patchSide}u + column;
}
destination[destinationOffset + index] = source[sourceOffset + sourceRow * ${backboneWidth}u + channel];
`
  );

  const stageViews: DetectionFloatView[] = [];
  const lastStage = featureStages[featureStages.length - 1];
  for (const step of blockSteps) {
    if (step.name === 'clear-invalid') continue;
    if (step.name === 'patch-features') break;
    const match = /^block-(\d+)-attention$/.exec(step.name);
    if (match && !globalBlocks.includes(Number(match[1])) && 'kernel' in step) {
      const [projections, result] = step.kernel.bindings.map(
        ({storage}) => resolve(storage) as DetectionFloatView
      );
      const {body, declarations} = getDepthAttentionKernel(
        windowTokens,
        backboneWidth,
        backboneHeads
      );
      for (let windowIndex = 0; windowIndex < 4; windowIndex++) {
        const outputLength = windowTokens * backboneWidth;
        const projectionLength = 3 * outputLength;
        commands.dispatch(
          'window-attention',
          windowTokens * backboneHeads * IMAGE_DENSE_FEATURES_WORKGROUP_SIZE,
          [
            [
              'projections',
              commands.slice(projections, windowIndex * projectionLength, projectionLength)
            ],
            [
              'destination',
              commands.slice(result, windowIndex * outputLength, outputLength),
              'read_write'
            ]
          ],
          body,
          declarations,
          IMAGE_DENSE_FEATURES_WORKGROUP_SIZE,
          false
        );
      }
    } else {
      runStep(step);
    }
    if (
      'kernel' in step &&
      step.capture &&
      featureStages.some(stage => step.name === `block-${stage - 1}`)
    ) {
      stageViews.push(
        commands.normalize(
          'backbone.norm',
          resolve(step.capture) as DetectionFloatView,
          tokenCount,
          backboneWidth,
          '1e-6'
        )
      );
      if (step.name === `block-${lastStage - 1}`) break;
    }
  }

  const features = interleaveObjectDetectionFeatureTaps(commands, topology, stageViews, invalid);
  return {memory: createObjectDetectionProjector(commands, plan, features, invalid), invalid};
}

export function interleaveObjectDetectionFeatureTaps<Parameters>(
  commands: ObjectDetectionGraph<Parameters>,
  topology: ImageObjectDetectionTopology,
  stageViews: readonly DetectionFloatView[],
  invalid: GraphDataView<'uint32'>
): DetectionFloatView {
  const {inputSize, patchSize, backboneWidth} = topology;
  const patchSide = inputSize / patchSize;
  const patchCount = patchSide ** 2;
  const windowSide = patchSide / 2;
  const windowTokens = windowSide ** 2 + 1;
  const concatWidth = stageViews.length * backboneWidth;
  const features = commands.floats('projector-features', patchCount * concatWidth);
  for (const [stage, feature] of stageViews.entries()) {
    commands.dispatch(
      'unwindow-features',
      patchCount * backboneWidth,
      [
        ['source', feature],
        ['destination', features, 'read_write'],
        ['invalid', invalid, 'atomic']
      ],
      /* wgsl */ `
let patchIndex = index / ${backboneWidth}u;
let channel = index % ${backboneWidth}u;
let row = patchIndex / ${patchSide}u;
let column = patchIndex % ${patchSide}u;
let windowIndex = (row / ${windowSide}u) * 2u + column / ${windowSide}u;
let localToken = 1u + (row % ${windowSide}u) * ${windowSide}u + column % ${windowSide}u;
let sourceRow = windowIndex * ${windowTokens}u + localToken;
let value = source[sourceOffset + sourceRow * ${backboneWidth}u + channel];
if (!isFiniteValue(value)) { atomicOr(&invalid[invalidOffset], 1u); }
destination[destinationOffset + patchIndex * ${concatWidth}u + ${stage * backboneWidth}u + channel] = value;
`,
      IS_FINITE_VALUE_WGSL
    );
  }
  return features;
}

function activateProjector<Parameters>(
  commands: ObjectDetectionGraph<Parameters>,
  input: DetectionFloatView,
  width: number,
  invalid: GraphDataView<'uint32'>
): DetectionFloatView {
  const values = commands.floats('projector-silu', input.length);
  const complete = commands.integers('projector-silu-complete', 1);
  commands.add(
    new GPUNeuralActivation({
      id: commands.name('projector-silu'),
      device: commands.graph.device,
      rowCount: input.length / width,
      width,
      input,
      activation: 'silu',
      output: {values, status: {complete}}
    })
  );
  commands.recordNeuralStatus(complete, invalid);
  return values;
}

export function createObjectDetectionProjectorPointwise<Parameters>(
  commands: ObjectDetectionGraph<Parameters>,
  name: string,
  source: DetectionFloatView,
  rows: number,
  width: number,
  invalid: GraphDataView<'uint32'>
): DetectionFloatView {
  const projected = commands.linear(
    `${name}.conv`,
    source,
    [rows, source.length / rows, width],
    invalid,
    'identity',
    false
  );
  const normalized = commands.normalize(`${name}.bn`, projected, rows, width, '1e-6');
  return activateProjector(commands, normalized, width, invalid);
}

function createObjectDetectionProjector<Parameters>(
  commands: ObjectDetectionGraph<Parameters>,
  plan: ObjectDetectionPlan,
  features: DetectionFloatView,
  invalid: GraphDataView<'uint32'>
): DetectionFloatView {
  const {topology} = plan;
  const {hiddenWidth, inputSize, patchSize} = topology;
  const side = inputSize / patchSize;
  const rows = side ** 2;
  const halfWidth = hiddenWidth / 2;
  const spatial = (name: string, source: DetectionFloatView) => {
    const input = commands.write(
      'projector-to-chw',
      rows * halfWidth,
      [['source', source]],
      `destination[destinationOffset + index] = source[sourceOffset + (index % ${rows}u) * ${halfWidth}u + index / ${rows}u];`
    );
    const result = commands.floats('projector-convolution', rows * halfWidth);
    const complete = commands.integers('projector-convolution-complete', 1);
    commands.add(
      new GPUNeuralConvolution({
        id: commands.name('projector-convolution'),
        device: commands.graph.device,
        shape: {
          batchSize: 1,
          inputChannels: halfWidth,
          outputChannels: halfWidth,
          inputHeight: side,
          inputWidth: side,
          kernelHeight: 3,
          kernelWidth: 3,
          paddingX: 1,
          paddingY: 1
        },
        input,
        weights: {format: 'float32', values: commands.weight(`${name}.conv.weight`)},
        output: {values: result, status: {complete}}
      })
    );
    commands.recordNeuralStatus(complete, invalid);
    const interleaved = commands.write(
      'projector-to-hwc',
      result.length,
      [['source', result]],
      `destination[destinationOffset + index] = source[sourceOffset + (index % ${halfWidth}u) * ${rows}u + index / ${halfWidth}u];`
    );
    return activateProjector(
      commands,
      commands.normalize(`${name}.bn`, interleaved, rows, halfWidth, '1e-6'),
      halfWidth,
      invalid
    );
  };
  const split = createObjectDetectionProjectorPointwise(
    commands,
    'projector.cv1',
    features,
    rows,
    hiddenWidth,
    invalid
  );
  const parts = [0, 1].map(part =>
    commands.write(
      'projector-split',
      rows * halfWidth,
      [['source', split]],
      `destination[destinationOffset + index] = source[sourceOffset + (index / ${halfWidth}u) * ${hiddenWidth}u + ${part * halfWidth}u + index % ${halfWidth}u];`
    )
  );
  for (let block = 0; block < 3; block++) {
    const first = spatial(`projector.m.${block}.cv1`, parts[parts.length - 1]);
    parts.push(spatial(`projector.m.${block}.cv2`, first));
  }
  const mergedWidth = parts.length * halfWidth;
  const merged = commands.write(
    'projector-merge',
    rows * mergedWidth,
    parts.map((part, index) => [`part${index}`, part] as const),
    /* wgsl */ `
let channel = index % ${mergedWidth}u;
let word = (index / ${mergedWidth}u) * ${halfWidth}u + channel % ${halfWidth}u;
switch channel / ${halfWidth}u {
  ${parts.map((_, index) => `case ${index}u: { destination[destinationOffset + index] = part${index}[part${index}Offset + word]; }`).join('\n')}
  default: {}
}
`
  );
  return commands.normalize(
    'projector.norm',
    createObjectDetectionProjectorPointwise(
      commands,
      'projector.cv2',
      merged,
      rows,
      hiddenWidth,
      invalid
    ),
    rows,
    hiddenWidth,
    '1e-6'
  );
}
