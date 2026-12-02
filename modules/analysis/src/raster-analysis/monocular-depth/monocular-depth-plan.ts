// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  RAFT_CONVOLUTION_DECLARATIONS,
  getRaftConvolutionBody
} from '../optical-flow/optical-flow-convolution';
import {TESSERA_NANO_ATTENTION_WORKGROUP_SIZE} from '../tessera-encoder/tessera-nano-kernels';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {
  DEPTH_BICUBIC_WGSL,
  DEPTH_BILINEAR_WGSL,
  DEPTH_GELU_WGSL,
  getDepthAttentionKernel,
  getDepthLayerNormBody,
  getDepthTransposeConvolutionBody
} from './monocular-depth-kernels';
import {
  MONOCULAR_DEPTH_PATCH_SIZE,
  getDepthElementCount,
  type MonocularDepthModel,
  type MonocularDepthWeightLayout
} from './monocular-depth-parameters';

export type DepthActivation = {name: string; length: number; format: 'float32' | 'uint32'};
type DepthWeight = {name: string; buffer: number; offset: number; length: number};
export type DepthStorage = string | DepthActivation | DepthWeight;
type DepthBinding = {name: string; storage: DepthStorage; access?: 'read_write' | 'atomic'};
type DepthKernel = {
  invocationCount: number;
  bindings: DepthBinding[];
  body: string;
  declarations?: string;
  constants?: Record<string, number>;
  cooperative?: boolean;
};
type DepthMatrix = {
  source: DepthStorage;
  weights: DepthWeight;
  destination: DepthActivation;
  rows: number;
  inner: number;
  columns: number;
};
export type DepthStep =
  | {name: string; kernel: DepthKernel; capture?: DepthActivation}
  | {name: string; matrix: DepthMatrix};
type DepthShape = {width: number; height: number; channels: number};
type DepthImage = DepthShape & {storage: DepthActivation};
type DepthPlanOptions = {
  width: number;
  height: number;
  modelWidth: number;
  modelHeight: number;
  model: MonocularDepthModel;
  layout: MonocularDepthWeightLayout;
  masks: readonly boolean[];
  publishValidity: boolean;
};

export const DEPTH_KERNEL_WORKGROUP_SIZE = TESSERA_NANO_ATTENTION_WORKGROUP_SIZE;
const PATCH = MONOCULAR_DEPTH_PATCH_SIZE;
const PATCH_ELEMENTS = 3 * PATCH ** 2;
const RGB_NAMES = ['red', 'green', 'blue'] as const;

export function createMonocularDepthPlan(options: DepthPlanOptions) {
  const {width, height, modelWidth, modelHeight, model, layout, masks, publishValidity} = options;
  const {embeddingWidth, blockCount, headCount, positionGridSize} = model;
  const patchWidth = modelWidth / PATCH;
  const patchHeight = modelHeight / PATCH;
  const tokenCount = patchWidth * patchHeight + 1;
  const steps: DepthStep[] = [];
  const activation = (name: string, length: number): DepthActivation => ({
    name,
    length,
    format: 'float32'
  });
  const image = (name: string, shape: DepthShape): DepthImage => ({
    ...shape,
    storage: activation(name, shape.width * shape.height * shape.channels)
  });
  const read = (name: string, storage: DepthStorage): DepthBinding => ({name, storage});
  const write = (name: string, storage: DepthStorage): DepthBinding => ({
    name,
    storage,
    access: 'read_write'
  });
  const weight = (name: string): DepthWeight => {
    const {buffer, offset, shape} = layout.tensors[name];
    return {name, buffer, offset, length: getDepthElementCount(shape)};
  };
  const pair = (name: string): {storage: DepthWeight; biasStart: number} => {
    const weights = weight(`${name}.weight`);
    const bias = weight(`${name}.bias`);
    return {
      storage: {...weights, length: weights.length + bias.length},
      biasStart: weights.length
    };
  };
  const kernel = (name: string, description: DepthKernel, capture?: DepthActivation) => {
    steps.push({name, kernel: description, capture});
  };
  const elementwise = (
    name: string,
    destination: DepthActivation,
    bindings: DepthBinding[],
    body: string,
    declarations?: string,
    capture?: boolean
  ) =>
    kernel(
      name,
      {
        invocationCount: destination.length,
        bindings: [...bindings, write('destination', destination)],
        body,
        declarations
      },
      capture ? destination : undefined
    );
  const project = (
    stage: string,
    name: string,
    source: DepthStorage,
    rows: number,
    options: {
      gelu?: boolean;
      residual?: {source: DepthActivation; scale: string};
      capture?: boolean;
    } = {}
  ) => {
    const [inner, columns] = layout.tensors[`${name}.weight`].shape;
    const matrix = activation(`${stage}-matrix`, rows * columns);
    const result = activation(stage, rows * columns);
    steps.push({
      name: `${stage}-matmul`,
      matrix: {
        source,
        weights: weight(`${name}.weight`),
        destination: matrix,
        rows,
        inner,
        columns
      }
    });
    const bindings = [read('source', matrix), read('bias', weight(`${name}.bias`))];
    if (options.residual) {
      bindings.push(
        read('residual', options.residual.source),
        read('gain', weight(options.residual.scale))
      );
    }
    const value = 'source[sourceOffset + index] + bias[biasOffset + channel]';
    elementwise(
      stage,
      result,
      bindings,
      `
let channel = index % ${columns}u;
let value = ${value};
destination[destinationOffset + index] = ${
        options.gelu
          ? 'gelu(value)'
          : options.residual
            ? 'residual[residualOffset + index] + gain[gainOffset + channel] * value'
            : 'value'
      };`,
      options.gelu ? DEPTH_GELU_WGSL : undefined,
      options.capture
    );
    return result;
  };
  const normalize = (
    stage: string,
    name: string,
    source: DepthActivation,
    removeClass = false,
    capture = false
  ) => {
    const rows = removeClass ? tokenCount - 1 : tokenCount;
    const result = activation(stage, rows * embeddingWidth);
    kernel(
      stage,
      {
        invocationCount: rows,
        bindings: [
          read('source', source),
          read('gain', weight(`${name}.weight`)),
          read('shift', weight(`${name}.bias`)),
          write('destination', result)
        ],
        body: getDepthLayerNormBody(embeddingWidth, Number(removeClass))
      },
      capture ? result : undefined
    );
    return result;
  };
  const convolve = (
    stage: string,
    name: string,
    source: DepthImage,
    stride = 1,
    capture = false
  ) => {
    const [channels, inputChannels, kernelSize] = layout.tensors[`${name}.weight`].shape;
    const result = image(stage, {
      channels,
      width: Math.ceil(source.width / stride),
      height: Math.ceil(source.height / stride)
    });
    const {storage, biasStart} = pair(name);
    kernel(
      stage,
      {
        invocationCount: result.storage.length,
        bindings: [
          read('source', source.storage),
          read('weights', storage),
          write('destination', result.storage)
        ],
        declarations: RAFT_CONVOLUTION_DECLARATIONS,
        constants: {
          INPUT_WIDTH: source.width,
          INPUT_HEIGHT: source.height,
          INPUT_CHANNELS: inputChannels,
          OUTPUT_WIDTH: result.width,
          OUTPUT_CHANNELS: channels,
          KERNEL_SIZE: kernelSize,
          STRIDE: stride,
          WEIGHT_START: 0,
          BIAS_START: biasStart
        },
        body: getRaftConvolutionBody('linear')
      },
      capture ? result.storage : undefined
    );
    return result;
  };
  const transpose = (stage: string, name: string, source: DepthImage, stride: number) => {
    const result = image(stage, {
      channels: source.channels,
      width: source.width * stride,
      height: source.height * stride
    });
    const {storage, biasStart} = pair(name);
    elementwise(
      stage,
      result.storage,
      [read('source', source.storage), read('weights', storage)],
      getDepthTransposeConvolutionBody(source.width, source.channels, stride, biasStart)
    );
    return result;
  };
  const resize = (
    stage: string,
    source: DepthImage,
    shape: Pick<DepthShape, 'width' | 'height'>
  ) => {
    if (source.width === shape.width && source.height === shape.height) return source;
    const result = image(stage, {
      width: shape.width,
      height: shape.height,
      channels: source.channels
    });
    elementwise(
      stage,
      result.storage,
      [read('source', source.storage)],
      `
let pixel = index / ${source.channels}u;
let position = vec2u(pixel % ${result.width}u, pixel / ${result.width}u);
destination[destinationOffset + index] = sampleAlignCorners(position, vec2u(${source.width}u, ${source.height}u),
  vec2u(${result.width}u, ${result.height}u), ${source.channels}u, index % ${source.channels}u);
`,
      DEPTH_BILINEAR_WGSL
    );
    return result;
  };
  const relu = (stage: string, source: DepthImage, capture = false) => {
    const result = image(stage, source);
    elementwise(
      stage,
      result.storage,
      [read('source', source.storage)],
      `
let value = source[sourceOffset + index];
destination[destinationOffset + index] = select(value, 0.0, finite(value) && value < 0.0);
`,
      RASTER_FINITE_WGSL,
      capture
    );
    return result;
  };
  const add = (stage: string, left: DepthImage, right: DepthImage) => {
    const result = image(stage, left);
    elementwise(
      stage,
      result.storage,
      [read('source', left.storage), read('skip', right.storage)],
      'destination[destinationOffset + index] = source[sourceOffset + index] + skip[skipOffset + index];'
    );
    return result;
  };
  const residualUnit = (stage: string, name: string, source: DepthImage) => {
    const first = convolve(`${stage}-conv1`, `${name}.conv1`, relu(`${stage}-relu1`, source));
    const second = convolve(`${stage}-conv2`, `${name}.conv2`, relu(`${stage}-relu2`, first));
    return add(`${stage}-add`, source, second);
  };

  const invalid: DepthActivation = {name: 'invalid-image', length: 1, format: 'uint32'};
  const invalidBinding: DepthBinding = {name: 'invalid', storage: invalid, access: 'atomic'};
  kernel('reset', {
    invocationCount: 1,
    bindings: [write('invalid', invalid)],
    body: 'invalid[invalidOffset] = 0u;'
  });
  const rgb = activation('rgb', width * height * 3);
  elementwise(
    'rgb',
    rgb,
    [
      ...RGB_NAMES.map(name => read(name, name)),
      ...RGB_NAMES.flatMap((name, index) =>
        masks[index] ? [read(`${name}Mask`, `${name}Mask`)] : []
      ),
      invalidBinding
    ],
    `
let channel = index % 3u;
let pixel = index / 3u;
var sample = 0.0;
var present = true;
switch channel {
  ${RGB_NAMES.map(
    (name, index) => `case ${index}u: {
    sample = ${name}[${name}Offset + pixel];
    ${masks[index] ? `present = ${name}Mask[${name}MaskOffset + pixel] != 0u;` : ''}
  }`
  ).join('\n')}
  default: {}
}
let valid = present && finite(sample) && sample >= 0.0 && sample <= 1.0;
if (!valid) { atomicOr(&invalid[invalidOffset], 1u); }
let means = vec3f(0.485, 0.456, 0.406);
let deviations = vec3f(0.229, 0.224, 0.225);
destination[destinationOffset + index] = (select(0.0, sample, valid) - means[channel]) / deviations[channel];
`,
    RASTER_FINITE_WGSL
  );
  const patches = activation('patches', (tokenCount - 1) * PATCH_ELEMENTS);
  const resizeInput = width !== modelWidth || height !== modelHeight;
  elementwise(
    'patches',
    patches,
    [read('source', rgb)],
    `
let patchIndex = index / ${PATCH_ELEMENTS}u;
let component = index % ${PATCH_ELEMENTS}u;
let channel = component / ${PATCH ** 2}u;
let x = (patchIndex % ${patchWidth}u) * ${PATCH}u + component % ${PATCH}u;
let y = (patchIndex / ${patchWidth}u) * ${PATCH}u + (component / ${PATCH}u) % ${PATCH}u;
${
  resizeInput
    ? `
let coordinate = (vec2f(f32(x), f32(y)) + vec2f(0.5)) *
  vec2f(${width}.0 / ${modelWidth}.0, ${height}.0 / ${modelHeight}.0) - vec2f(0.5);
let value = sampleBicubic(coordinate, vec2u(${width}u, ${height}u), 3u, channel, sourceOffset);
`
    : `let value = source[sourceOffset + (y * ${width}u + x) * 3u + channel];`
}
destination[destinationOffset + index] = value;
`,
    resizeInput ? DEPTH_BICUBIC_WGSL : undefined
  );
  const embedded = project(
    'patch-embedding',
    'pretrained.patch_embed.proj',
    patches,
    tokenCount - 1,
    {capture: true}
  );
  let hidden = activation('tokens', tokenCount * embeddingWidth);
  const resizePosition = patchWidth !== positionGridSize || patchHeight !== positionGridSize;
  elementwise(
    'tokens',
    hidden,
    [
      read('embedding', embedded),
      read('source', weight('pretrained.pos_embed')),
      read('classToken', weight('pretrained.cls_token'))
    ],
    `
let token = index / ${embeddingWidth}u;
let channel = index % ${embeddingWidth}u;
if (token == 0u) {
  destination[destinationOffset + index] = classToken[classTokenOffset + channel] + source[sourceOffset + channel];
  return;
}
${
  resizePosition
    ? `
let patchIndex = token - 1u;
let inverseScale = vec2f(${positionGridSize}.0 / (${patchWidth}.0 + 0.1),
  ${positionGridSize}.0 / (${patchHeight}.0 + 0.1));
let coordinate = (vec2f(f32(patchIndex % ${patchWidth}u), f32(patchIndex / ${patchWidth}u)) + vec2f(0.5)) *
  inverseScale - vec2f(0.5);
let position = sampleBicubic(coordinate, vec2u(${positionGridSize}u), ${embeddingWidth}u, channel,
  sourceOffset + ${embeddingWidth}u);
`
    : 'let position = source[sourceOffset + index];'
}
destination[destinationOffset + index] = embedding[embeddingOffset + index - ${embeddingWidth}u] + position;
`,
    resizePosition ? DEPTH_BICUBIC_WGSL : undefined,
    true
  );

  const taps = [1, 2, 3, 4].map(fraction => Math.ceil((blockCount * fraction) / 4) - 1);
  const features: DepthActivation[] = [];
  const attention = getDepthAttentionKernel(tokenCount, embeddingWidth, headCount);
  for (let block = 0; block < blockCount; block++) {
    const name = `pretrained.blocks.${block}`;
    const stage = `block-${block}`;
    const normalized = normalize(`${stage}-norm1`, `${name}.norm1`, hidden);
    const projections = project(`${stage}-qkv`, `${name}.attn.qkv`, normalized, tokenCount);
    const attended = activation(`${stage}-attention`, tokenCount * embeddingWidth);
    kernel(
      attended.name,
      {
        invocationCount: tokenCount * headCount * DEPTH_KERNEL_WORKGROUP_SIZE,
        cooperative: true,
        bindings: [read('projections', projections), write('destination', attended)],
        ...attention
      },
      attended
    );
    hidden = project(`${stage}-attention-residual`, `${name}.attn.proj`, attended, tokenCount, {
      residual: {source: hidden, scale: `${name}.ls1.gamma`}
    });
    const feedForward = project(
      `${stage}-gelu`,
      `${name}.mlp.fc1`,
      normalize(`${stage}-norm2`, `${name}.norm2`, hidden),
      tokenCount,
      {gelu: true}
    );
    hidden = project(stage, `${name}.mlp.fc2`, feedForward, tokenCount, {
      residual: {source: hidden, scale: `${name}.ls2.gamma`},
      capture: true
    });
    if (taps.includes(block)) {
      const feature = normalize(`features-${block}`, 'pretrained.norm', hidden, true, true);
      for (const tap of taps) if (tap === block) features.push(feature);
    }
  }

  const scratch = 'depth_head.scratch';
  const reassemble = (level: number) => {
    const source = {
      width: patchWidth,
      height: patchHeight,
      channels: embeddingWidth,
      storage: features[level]
    };
    const projection = convolve(`project-${level}`, `depth_head.projects.${level}`, source);
    let scaled = projection;
    if (level < 2) {
      scaled = transpose(
        `transpose-${level}`,
        `depth_head.resize_layers.${level}`,
        projection,
        level === 0 ? 4 : 2
      );
    }
    if (level === 3) scaled = convolve('stride-3', 'depth_head.resize_layers.3', projection, 2);
    return convolve(`reassemble-${level}`, `${scratch}.layer${level + 1}_rn`, scaled, 1, true);
  };

  let path = reassemble(3);
  for (let level = 3; level >= 0; level--) {
    const stage = `fusion-${level}`;
    const name = `${scratch}.refinenet${level + 1}`;
    if (level < 3) {
      const skip = residualUnit(`${stage}-skip`, `${name}.resConfUnit1`, reassemble(level));
      path = add(`${stage}-merge`, path, skip);
    }
    const feature = residualUnit(`${stage}-main`, `${name}.resConfUnit2`, path);
    const scale = [8, 4, 2, 1][level];
    path = convolve(
      stage,
      `${name}.out_conv`,
      resize(`${stage}-resize`, feature, {
        width: patchWidth * scale,
        height: patchHeight * scale
      }),
      1,
      true
    );
  }

  const halfChannels = convolve('head-conv1', `${scratch}.output_conv1`, path);
  const full = resize('head-resize', halfChannels, {width: modelWidth, height: modelHeight});
  const head = relu('head-relu2', convolve('head-conv2', `${scratch}.output_conv2.0`, full));
  const modelDepth = relu(
    'model-depth',
    convolve('head-conv3', `${scratch}.output_conv2.2`, head),
    true
  );
  const depth = resize('input-grid-depth', modelDepth, {width, height});

  kernel('check-depth', {
    invocationCount: depth.storage.length,
    bindings: [read('source', depth.storage), invalidBinding],
    declarations: RASTER_FINITE_WGSL,
    body: 'if (!finite(source[sourceOffset + index])) { atomicOr(&invalid[invalidOffset], 1u); }'
  });
  kernel('publish', {
    invocationCount: depth.storage.length,
    bindings: [
      read('source', depth.storage),
      read('invalid', invalid),
      write('destination', 'depth'),
      ...(publishValidity ? [write('validity', 'validity')] : []),
      write('complete', 'complete')
    ],
    declarations: RASTER_FINITE_WGSL,
    body: `
let valid = invalid[invalidOffset] == 0u;
destination[destinationOffset + index] = select(missing(), source[sourceOffset + index], valid);
${publishValidity ? 'validity[validityOffset + index] = u32(valid);' : ''}
if (index == 0u) { complete[completeOffset] = u32(valid); }`
  });
  return {steps, tokenCount};
}

export function getDepthStepStorage(step: DepthStep): readonly DepthStorage[] {
  return 'kernel' in step
    ? step.kernel.bindings.map(binding => binding.storage)
    : [step.matrix.source, step.matrix.weights, step.matrix.destination];
}
