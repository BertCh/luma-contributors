// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {
  GPUNeuralActivationKind,
  NeuralConvolutionShape
} from '../../analysis-core/neural-kernels/index';
import {DEPTH_GELU_WGSL} from '../monocular-depth/monocular-depth-kernels';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {
  getMultiviewCameraKernel,
  getMultiviewPositionKernel,
  getMultiviewReferenceMetricsBody,
  getMultiviewReferenceSelectionBody,
  getMultiviewResizeBody,
  getMultiviewRotaryBody,
  getMultiviewUvBody
} from './multiview-depth-kernels';
import {
  MULTIVIEW_DEPTH_ALTERNATION_START,
  MULTIVIEW_DEPTH_BACKBONE,
  MULTIVIEW_DEPTH_BLOCK_COUNT,
  MULTIVIEW_DEPTH_CAMERA,
  MULTIVIEW_DEPTH_CAMERA_ENCODER,
  MULTIVIEW_DEPTH_CAMERA_ENCODER_BLOCK_COUNT,
  MULTIVIEW_DEPTH_CAMERA_ENCODER_HEAD_COUNT,
  MULTIVIEW_DEPTH_CAMERA_POSE_WIDTH,
  MULTIVIEW_DEPTH_HEAD,
  MULTIVIEW_DEPTH_PATCH_SIZE,
  MULTIVIEW_DEPTH_TAPS,
  MULTIVIEW_DEPTH_WORD_BYTES,
  type MultiviewDepthModel
} from './multiview-depth-parameters';

export const MULTIVIEW_DEPTH_WORKGROUP_SIZE = 64;
/** WebGPU core minimum. The fixed Small heads and shared GEMM tiles fit this profile. */
export const MULTIVIEW_DEPTH_WORKGROUP_STORAGE_BYTES = 16 * 1024;
// The shared attention can cache a full 16-key tile at width 64 in this profile.
// One extra metadata word keeps the model's resource bound above the current summaries.
const ATTENTION_KEYS_PER_TILE = 16;
const ATTENTION_SUMMARY_METADATA_WORD_BOUND = 4;
/** The attention merge holds two generations of tile summaries. Bound each primary binding. */
const ATTENTION_MAXIMUM_SUMMARY_BYTES = 32 * 1024 * 1024;

type Binding = readonly [name: string, storage: string, access?: 'read' | 'read_write' | 'atomic'];
type Kernel = {body: string; declarations?: string};
type Step = {name: string} & (
  | {kind: 'kernel'; invocationCount: number; bindings: readonly Binding[]; kernel: Kernel}
  | {
      kind: 'matmul';
      source: string;
      weight: string;
      bias?: string;
      destination: string;
      rows: number;
      inner: number;
      columns: number;
      activation?: GPUNeuralActivationKind;
    }
  | {
      kind: 'convolution';
      source: string;
      weight: string;
      bias?: string;
      destination: string;
      shape: NeuralConvolutionShape;
      activation?: GPUNeuralActivationKind;
      residual?: string;
    }
  | {
      kind: 'normalize';
      source: string;
      scale: string;
      shift: string;
      epsilon: 'blockEpsilon' | 'headEpsilon';
      destination: string;
      rows: number;
      columns: number;
    }
  | {
      kind: 'attention';
      query: string;
      key: string;
      value: string;
      destination: string;
      shape: {
        batchSize: number;
        headCount: number;
        queryCount: number;
        keyCount: number;
        queryWidth: number;
        valueWidth: number;
      };
      invocationCount: number;
      mergePasses: number;
    }
);

type Activation = {name: string; format: 'float32' | 'uint32'; length: number};
type Image = {storage: string; width: number; height: number; channels: number};
type Size = Pick<Image, 'width' | 'height'>;
type StageOptions = {
  id: string;
  device: Device;
  width: number;
  height: number;
  viewCount: number;
  model: MultiviewDepthModel;
  masks: readonly boolean[];
  publishValidity: boolean;
  referenceViewStrategy: 'first' | 'saddle-balanced';
  maximumAttentionSummaryBytes?: number;
  cameraConditioning?: {slots: readonly number[]; poseCount: number};
};

const read = (name: string, storage: string): Binding => [name, storage];
const write = (name: string, storage: string): Binding => [name, storage, 'read_write'];
const invalidBinding: Binding = ['invalid', 'invalid', 'atomic'];

export function createMultiviewDepthPlan(options: StageOptions) {
  const {
    id,
    device,
    width,
    height,
    viewCount,
    model,
    masks,
    publishValidity,
    referenceViewStrategy,
    maximumAttentionSummaryBytes = ATTENTION_MAXIMUM_SUMMARY_BYTES,
    cameraConditioning
  } = options;
  const {
    width: channels,
    headCount,
    positionGridSize,
    projectionWidths,
    fusionWidth,
    predictionWidth
  } = model;
  const patchWidth = width / MULTIVIEW_DEPTH_PATCH_SIZE;
  const patchHeight = height / MULTIVIEW_DEPTH_PATCH_SIZE;
  const patchCount = patchWidth * patchHeight;
  const tokens = patchCount + 1;
  const rows = viewCount * tokens;
  const headWidth = channels / headCount;
  const pixels = width * height;
  const steps: Step[] = [];
  const activations = new Map<string, Activation>();
  const captures = new Map<string, string>();

  function allocate(name: string, length: number, format: Activation['format'] = 'float32') {
    activations.set(name, {name, length, format});
    return name;
  }

  function kernel(
    name: string,
    invocationCount: number,
    bindings: readonly Binding[],
    code: string | Kernel
  ) {
    steps.push({
      name,
      kind: 'kernel',
      invocationCount,
      bindings,
      kernel: typeof code === 'string' ? {body: code} : code
    });
  }

  function transform(
    name: string,
    source: string,
    length: number,
    body: string,
    extra: readonly Binding[] = []
  ) {
    const destination = allocate(name, length);
    kernel(
      name,
      length,
      [read('source', source), write('destination', destination), ...extra],
      body
    );
    return destination;
  }

  function linear(
    name: string,
    layer: string,
    source: string,
    rowCount: number,
    inner: number,
    columns: number,
    activation?: GPUNeuralActivationKind
  ) {
    const destination = allocate(name, rowCount * columns);
    steps.push({
      name,
      kind: 'matmul',
      source,
      weight: `${layer}.weight`,
      bias: `${layer}.bias`,
      destination,
      rows: rowCount,
      inner,
      columns,
      activation
    });
    return destination;
  }

  function normalize(
    name: string,
    layer: string,
    source: string,
    rowCount: number,
    columns: number,
    epsilon: 'blockEpsilon' | 'headEpsilon' = 'headEpsilon'
  ) {
    const destination = allocate(name, rowCount * columns);
    steps.push({
      name,
      kind: 'normalize',
      source,
      scale: `${layer}.weight`,
      shift: `${layer}.bias`,
      destination,
      epsilon,
      rows: rowCount,
      columns
    });
    return destination;
  }

  function scaledResidual(
    name: string,
    source: string,
    residual: string,
    scale: string,
    rowCount = rows
  ) {
    return transform(
      name,
      source,
      rowCount * channels,
      `
destination[destinationOffset + index] = residual[residualOffset + index] +
  source[sourceOffset + index] * scale[scaleOffset + index % ${channels}u];`,
      [read('residual', residual), read('scale', scale)]
    );
  }

  function splitHeads(
    stage: string,
    packed: string,
    sequence: number,
    heads: number,
    rowCount: number
  ) {
    const widthPerHead = channels / heads;
    const query = allocate(`${stage}-query`, rowCount * channels);
    const key = allocate(`${stage}-key`, rowCount * channels);
    const value = allocate(`${stage}-value`, rowCount * channels);
    kernel(
      `${stage}-split-heads`,
      rowCount * channels,
      [read('source', packed), write('query', query), write('keys', key), write('values', value)],
      `
let channel = index % ${widthPerHead}u;
let token = (index / ${widthPerHead}u) % ${sequence}u;
let head = (index / ${widthPerHead * sequence}u) % ${heads}u;
let batch = index / ${widthPerHead * sequence * heads}u;
let start = sourceOffset + (batch * ${sequence}u + token) * ${3 * channels}u + head * ${widthPerHead}u + channel;
query[queryOffset + index] = source[start];
keys[keysOffset + index] = source[start + ${channels}u];
values[valuesOffset + index] = source[start + ${2 * channels}u];`
    );
    return {query, key, value};
  }

  function joinHeadsBody(sequence: number, queryCount: number, first: number, heads: number) {
    const widthPerHead = channels / heads;
    return `
let channel = index % ${widthPerHead}u;
let token = (index / ${widthPerHead}u) % ${queryCount}u + ${first}u;
let head = (index / ${widthPerHead * queryCount}u) % ${heads}u;
let batch = index / ${widthPerHead * queryCount * heads}u;
let row = batch * ${sequence}u + token;
destination[destinationOffset + row * ${channels}u + head * ${widthPerHead}u + channel] = source[sourceOffset + index];`;
  }

  function activateGelu(name: string, source: string, length: number) {
    const destination = allocate(name, length);
    kernel(destination, length, [read('source', source), write('destination', destination)], {
      declarations: DEPTH_GELU_WGSL,
      body: 'destination[destinationOffset + index] = gelu(source[sourceOffset + index]);'
    });
    return destination;
  }

  function encodeCameraTokens(poseCount: number) {
    const encoder = MULTIVIEW_DEPTH_CAMERA_ENCODER;
    const heads = MULTIVIEW_DEPTH_CAMERA_ENCODER_HEAD_COUNT;
    const widthPerHead = channels / heads;
    const embedded = linear(
      'camera-pose-embed',
      `${encoder}.pose_branch.fc1`,
      'cameraPoseParameters',
      poseCount,
      MULTIVIEW_DEPTH_CAMERA_POSE_WIDTH,
      channels / 2
    );
    const projected = linear(
      'camera-pose-project',
      `${encoder}.pose_branch.fc2`,
      activateGelu('camera-pose-gelu', embedded, (poseCount * channels) / 2),
      poseCount,
      channels / 2,
      channels
    );
    let encoded = normalize(
      'camera-token-norm',
      `${encoder}.token_norm`,
      projected,
      poseCount,
      channels
    );
    captures.set(encoded, encoded);
    for (let block = 0; block < MULTIVIEW_DEPTH_CAMERA_ENCODER_BLOCK_COUNT; block++) {
      const stage = `camera-encoder-block-${block}`;
      const layer = `${encoder}.trunk.${block}`;
      const normalized = normalize(
        `${stage}-norm1`,
        `${layer}.norm1`,
        encoded,
        poseCount,
        channels
      );
      const packed = linear(
        `${stage}-qkv`,
        `${layer}.attn.qkv`,
        normalized,
        poseCount,
        channels,
        3 * channels
      );
      const {query, key, value} = splitHeads(stage, packed, poseCount, heads, poseCount);
      const attendedHeads = allocate(`${stage}-attention`, poseCount * channels);
      steps.push({
        name: attendedHeads,
        kind: 'attention',
        query,
        key,
        value,
        destination: attendedHeads,
        shape: {
          batchSize: 1,
          headCount: heads,
          queryCount: poseCount,
          keyCount: poseCount,
          queryWidth: widthPerHead,
          valueWidth: widthPerHead
        },
        // At most eight keys, so one tile and no summary merge passes.
        invocationCount: heads * poseCount * MULTIVIEW_DEPTH_WORKGROUP_SIZE,
        mergePasses: 0
      });
      const attended = transform(
        `${stage}-join`,
        attendedHeads,
        poseCount * channels,
        joinHeadsBody(poseCount, poseCount, 0, heads)
      );
      if (block === 0) captures.set(attended, attended);
      const residual = scaledResidual(
        `${stage}-attention-residual`,
        linear(`${stage}-proj`, `${layer}.attn.proj`, attended, poseCount, channels, channels),
        encoded,
        `${layer}.ls1.gamma`,
        poseCount
      );
      const preactivation = linear(
        `${stage}-mlp-expand`,
        `${layer}.mlp.fc1`,
        normalize(`${stage}-norm2`, `${layer}.norm2`, residual, poseCount, channels),
        poseCount,
        channels,
        4 * channels
      );
      const expanded = activateGelu(`${stage}-gelu`, preactivation, poseCount * 4 * channels);
      encoded = scaledResidual(
        `${stage}-output`,
        linear(
          `${stage}-mlp-contract`,
          `${layer}.mlp.fc2`,
          expanded,
          poseCount,
          4 * channels,
          channels
        ),
        residual,
        `${layer}.ls2.gamma`,
        poseCount
      );
    }
    const output = normalize(
      'camera-encoder-tokens',
      `${encoder}.trunk_norm`,
      encoded,
      poseCount,
      channels
    );
    captures.set(output, output);
    return output;
  }

  function convolution(
    name: string,
    layer: string,
    image: Image,
    outputChannels: number,
    kernelSize: number,
    config: {
      stride?: number;
      padding?: number;
      bias?: boolean;
      activation?: GPUNeuralActivationKind;
      residual?: string;
    } = {}
  ): Image {
    const {
      stride = 1,
      padding = Math.floor(kernelSize / 2),
      bias = true,
      activation,
      residual
    } = config;
    const shape = {
      batchSize: viewCount,
      inputChannels: image.channels,
      outputChannels,
      inputHeight: image.height,
      inputWidth: image.width,
      kernelHeight: kernelSize,
      kernelWidth: kernelSize,
      strideX: stride,
      strideY: stride,
      paddingX: padding,
      paddingY: padding
    };
    const outputWidth = 1 + Math.floor((image.width + 2 * padding - kernelSize) / stride);
    const outputHeight = 1 + Math.floor((image.height + 2 * padding - kernelSize) / stride);
    const destination = allocate(name, viewCount * outputChannels * outputWidth * outputHeight);
    steps.push({
      name,
      kind: 'convolution',
      source: image.storage,
      weight: `${layer}.weight`,
      bias: bias ? `${layer}.bias` : undefined,
      destination,
      shape,
      activation,
      residual
    });
    return {
      storage: destination,
      width: outputWidth,
      height: outputHeight,
      channels: outputChannels
    };
  }

  function transposeConvolution(name: string, layer: string, source: Image, stride: number): Image {
    const {channels: count, width: inputWidth, height: inputHeight} = source;
    const inputArea = inputWidth * inputHeight;
    const outputArea = inputArea * stride ** 2;
    const outputWidth = inputWidth * stride;
    const outputHeight = inputHeight * stride;
    const columns = count * stride ** 2;
    const patches = transform(
      `${name}-patch-major`,
      source.storage,
      viewCount * inputArea * count,
      `
let channel = index % ${count}u;
let patchIndex = (index / ${count}u) % ${inputArea}u;
let viewIndex = index / ${count * inputArea}u;
destination[destinationOffset + index] = source[sourceOffset + (viewIndex * ${count}u + channel) * ${inputArea}u + patchIndex];`
    );
    const tiles = allocate(`${name}-tiles`, viewCount * inputArea * columns);
    // The weight already has the [input, output * kernel area] layout. With kernel == stride
    // each output receives exactly one projected patch, so scattering does not need atomics.
    steps.push({
      name: tiles,
      kind: 'matmul',
      source: patches,
      weight: `${layer}.weight`,
      destination: tiles,
      rows: viewCount * inputArea,
      inner: count,
      columns
    });
    const storage = transform(
      name,
      tiles,
      viewCount * count * outputArea,
      `
let pixel = index % ${outputArea}u;
let channel = (index / ${outputArea}u) % ${count}u;
let viewIndex = index / ${outputArea * count}u;
let x = pixel % ${outputWidth}u;
let y = pixel / ${outputWidth}u;
let patchIndex = viewIndex * ${inputArea}u + (y / ${stride}u) * ${inputWidth}u + x / ${stride}u;
let tap = (y % ${stride}u) * ${stride}u + x % ${stride}u;
destination[destinationOffset + index] =
  source[sourceOffset + patchIndex * ${columns}u + channel * ${stride ** 2}u + tap] + bias[biasOffset + channel];`,
      [read('bias', `${layer}.bias`)]
    );
    return {storage, width: outputWidth, height: outputHeight, channels: count};
  }

  function addUv(name: string, image: Image) {
    const storage = transform(
      name,
      image.storage,
      viewCount * image.width * image.height * image.channels,
      getMultiviewUvBody(image.width, image.height, image.channels, width / height)
    );
    return {...image, storage};
  }

  function resize(name: string, image: Image, size: Size) {
    if (size.width === image.width && size.height === image.height) return image;
    const storage = transform(
      name,
      image.storage,
      viewCount * size.width * size.height * image.channels,
      getMultiviewResizeBody(image.width, image.height, size.width, size.height)
    );
    return {...size, channels: image.channels, storage};
  }

  function residualUnit(name: string, layer: string, image: Image) {
    const relu = (stage: string, value: Image) => ({
      ...value,
      storage: transform(
        stage,
        value.storage,
        viewCount * value.width * value.height * value.channels,
        'destination[destinationOffset + index] = max(source[sourceOffset + index], 0.0);'
      )
    });
    const first = convolution(
      `${name}-conv1`,
      `${layer}.conv1`,
      relu(`${name}-relu1`, image),
      image.channels,
      3,
      {activation: 'relu'}
    );
    return convolution(name, `${layer}.conv2`, first, image.channels, 3, {residual: image.storage});
  }

  allocate('invalid', 1, 'uint32');
  allocate('stageComplete', 1, 'uint32');
  allocate('blockEpsilon', 1);
  allocate('headEpsilon', 1);
  kernel(
    'initialize',
    1,
    [
      write('invalid', 'invalid'),
      write('blockEpsilon', 'blockEpsilon'),
      write('headEpsilon', 'headEpsilon')
    ],
    `
invalid[invalidOffset] = 0u;
blockEpsilon[blockEpsilonOffset] = 1e-6;
headEpsilon[headEpsilonOffset] = 1e-5;`
  );
  const colors = ['red', 'green', 'blue'];
  const input = allocate('normalized-image', viewCount * pixels * 3);
  kernel(
    'normalize-image',
    viewCount * pixels,
    [
      ...colors.map(color => read(color, color)),
      ...colors.flatMap((color, index) =>
        masks[index] ? [read(`${color}Mask`, `${color}Mask`)] : []
      ),
      write('destination', input),
      invalidBinding
    ],
    {
      declarations: RASTER_FINITE_WGSL,
      body: `
let viewIndex = index / ${pixels}u;
let pixel = index % ${pixels}u;
let start = destinationOffset + viewIndex * ${pixels * 3}u + pixel;
${colors
  .map(
    (color, index) => `
let ${color}Value = ${color}[${color}Offset + index];
let ${color}Valid = finite(${color}Value) && ${color}Value >= 0.0 && ${color}Value <= 1.0
  ${masks[index] ? `&& ${color}Mask[${color}MaskOffset + index] != 0u` : ''};
destination[start + ${index * pixels}u] = (select(0.0, ${color}Value, ${color}Valid) - ${[0.485, 0.456, 0.406][index]}) / ${[0.229, 0.224, 0.225][index]};`
  )
  .join('')}
if (!(redValid && greenValid && blueValid)) { atomicOr(&invalid[invalidOffset], 1u); }`
    }
  );
  const backbone = MULTIVIEW_DEPTH_BACKBONE;
  const embedded = convolution(
    'patch-projection',
    `${backbone}.patch_embed.proj`,
    {storage: input, width, height, channels: 3},
    channels,
    MULTIVIEW_DEPTH_PATCH_SIZE,
    {stride: MULTIVIEW_DEPTH_PATCH_SIZE, padding: 0}
  );
  let hidden = allocate('input-tokens', rows * channels);
  kernel(
    hidden,
    rows * channels,
    [
      read('source', `${backbone}.pos_embed`),
      read('classToken', `${backbone}.cls_token`),
      read('patches', embedded.storage),
      write('destination', hidden)
    ],
    getMultiviewPositionKernel(patchWidth, patchHeight, channels, positionGridSize)
  );
  captures.set('input-tokens', hidden);

  let local = hidden;
  const featureStorage: string[] = [];
  let cameraTokens = hidden;
  const selectReference =
    !cameraConditioning && viewCount >= 3 && referenceViewStrategy === 'saddle-balanced';
  for (let block = 0; block < MULTIVIEW_DEPTH_BLOCK_COUNT; block++) {
    const stage = `block-${block}`;
    const name = `${backbone}.blocks.${block}`;
    if (selectReference && block === MULTIVIEW_DEPTH_ALTERNATION_START - 1) {
      const metrics = allocate('reference-metrics', viewCount * 3);
      // Score the tokens entering block 3. The chosen index stays live until block 4.
      kernel(
        metrics,
        viewCount,
        [read('source', hidden), write('destination', metrics), invalidBinding],
        {
          declarations: RASTER_FINITE_WGSL,
          body: getMultiviewReferenceMetricsBody(viewCount, tokens, channels)
        }
      );
      allocate('reference-index', 1, 'uint32');
      kernel(
        'reference-index',
        1,
        [read('source', metrics), write('destination', 'reference-index'), invalidBinding],
        {
          declarations: RASTER_FINITE_WGSL,
          body: getMultiviewReferenceSelectionBody(viewCount)
        }
      );
    }
    if (block === MULTIVIEW_DEPTH_ALTERNATION_START) {
      if (cameraConditioning) {
        const {slots, poseCount} = cameraConditioning;
        const conditioned = encodeCameraTokens(poseCount);
        // Slots match the compact encoder rows. An unconditioned view keeps its learned token.
        const destination = allocate('camera-token-injection', rows * channels);
        kernel(
          destination,
          rows * channels,
          [
            read('source', hidden),
            write('destination', destination),
            read('cameraWeight', `${backbone}.camera_token`),
            read('encoded', conditioned)
          ],
          {
            declarations: `const cameraSlots = array<u32, ${viewCount}>(${slots.map(slot => `${slot}u`).join(', ')});`,
            body: `
let row = index / ${channels}u;
let channel = index % ${channels}u;
let viewIndex = row / ${tokens}u;
if (row % ${tokens}u != 0u) {
  destination[destinationOffset + index] = source[sourceOffset + index];
} else {
  let slot = cameraSlots[viewIndex];
  if (slot < ${poseCount}u) {
    destination[destinationOffset + index] = encoded[encodedOffset + slot * ${channels}u + channel];
  } else {
    let token = select(1u, 0u, viewIndex == 0u);
    destination[destinationOffset + index] = cameraWeight[cameraWeightOffset + token * ${channels}u + channel];
  }
}`
          }
        );
        hidden = destination;
      } else {
        hidden = transform(
          'camera-token-injection',
          hidden,
          rows * channels,
          `
let row = index / ${channels}u;
let channel = index % ${channels}u;
let viewIndex = row / ${tokens}u;
let reference = ${selectReference ? 'referenceView[referenceViewOffset]' : '0u'};
if (row % ${tokens}u == 0u) {
  let token = select(1u, 0u, viewIndex == reference);
  destination[destinationOffset + index] = cameraWeight[cameraWeightOffset + token * ${channels}u + channel];
} else {
  destination[destinationOffset + index] = source[sourceOffset + index];
}`,
          [
            read('cameraWeight', `${backbone}.camera_token`),
            ...(selectReference ? [read('referenceView', 'reference-index')] : [])
          ]
        );
      }
      captures.set('camera-token-injection', hidden);
    }

    const global = block >= MULTIVIEW_DEPTH_ALTERNATION_START && block % 2 === 1;
    const batchSize = global ? 1 : viewCount;
    const sequence = global ? rows : tokens;
    const normalized = normalize(
      `${stage}-norm1`,
      `${name}.norm1`,
      hidden,
      rows,
      channels,
      'blockEpsilon'
    );
    const packed = linear(
      `${stage}-qkv`,
      `${name}.attn.qkv`,
      normalized,
      rows,
      channels,
      3 * channels
    );
    const split = splitHeads(stage, packed, sequence, headCount, rows);
    let {query, key} = split;
    const {value} = split;
    if (block >= MULTIVIEW_DEPTH_ALTERNATION_START) {
      const rotate = getMultiviewRotaryBody(patchWidth, tokens, headWidth, sequence, global);
      const normalizedQuery = normalize(
        `${stage}-query-norm`,
        `${name}.attn.q_norm`,
        query,
        rows * headCount,
        headWidth
      );
      if (block === MULTIVIEW_DEPTH_ALTERNATION_START) {
        captures.set(`${stage}-query-norm`, normalizedQuery);
      }
      query = transform(`${stage}-rotary-query`, normalizedQuery, rows * channels, rotate);
      key = transform(
        `${stage}-rotary-key`,
        normalize(`${stage}-key-norm`, `${name}.attn.k_norm`, key, rows * headCount, headWidth),
        rows * channels,
        rotate
      );
      captures.set(`${stage}-rotary-query`, query);
    }
    const attended = allocate(`${stage}-attended`, rows * channels);
    const limits = device.limits;
    const tileCount = Math.ceil(sequence / ATTENTION_KEYS_PER_TILE);
    const mergePasses = Math.ceil(Math.log2(tileCount));
    const summaryWidthBound = headWidth + ATTENTION_SUMMARY_METADATA_WORD_BOUND;
    const bytesPerQuery =
      batchSize * headCount * tileCount * summaryWidthBound * MULTIVIEW_DEPTH_WORD_BYTES;
    const attentionLimit = Math.min(
      maximumAttentionSummaryBytes,
      limits.maxStorageBufferBindingSize,
      limits.maxBufferSize
    );
    const stripeSize = Math.min(
      sequence,
      tileCount === 1 ? sequence : Math.floor(attentionLimit / bytesPerQuery)
    );
    validateCapacity(id, 'attention query stripe size', stripeSize, 1, sequence);
    for (let first = 0; first < sequence; first += stripeSize) {
      const queryCount = Math.min(stripeSize, sequence - first);
      const stripe = `${stage}-attention-${first}`;
      const stripeQuery =
        queryCount === sequence
          ? query
          : transform(
              `${stripe}-queries`,
              query,
              batchSize * headCount * queryCount * headWidth,
              `
let head = index / ${queryCount * headWidth}u;
let withinHead = index % ${queryCount * headWidth}u;
destination[destinationOffset + index] = source[sourceOffset + head * ${sequence * headWidth}u + ${first * headWidth}u + withinHead];`
            );
      const destination = allocate(stripe, batchSize * headCount * queryCount * headWidth);
      const shape = {
        batchSize,
        headCount,
        queryCount,
        keyCount: sequence,
        queryWidth: headWidth,
        valueWidth: headWidth
      };
      const queryHeads = batchSize * headCount * queryCount;
      const invocationCount = Math.max(
        queryHeads * tileCount * MULTIVIEW_DEPTH_WORKGROUP_SIZE,
        queryHeads * Math.ceil(tileCount / 2) * summaryWidthBound
      );
      steps.push({
        name: stripe,
        kind: 'attention',
        query: stripeQuery,
        key,
        value,
        destination,
        shape,
        invocationCount,
        mergePasses
      });
      kernel(
        first + queryCount === sequence ? attended : `${stripe}-join`,
        batchSize * headCount * queryCount * headWidth,
        [read('source', destination), write('destination', attended)],
        joinHeadsBody(sequence, queryCount, first, headCount)
      );
    }
    captures.set(`${stage}-attended`, attended);
    hidden = scaledResidual(
      `${stage}-attention-residual`,
      linear(
        `${stage}-attention-projection`,
        `${name}.attn.proj`,
        attended,
        rows,
        channels,
        channels
      ),
      hidden,
      `${name}.ls1.gamma`
    );
    const preactivation = linear(
      `${stage}-mlp-expand`,
      `${name}.mlp.fc1`,
      normalize(`${stage}-norm2`, `${name}.norm2`, hidden, rows, channels, 'blockEpsilon'),
      rows,
      channels,
      4 * channels
    );
    const expanded = activateGelu(`${stage}-gelu`, preactivation, rows * 4 * channels);
    hidden = scaledResidual(
      `${stage}-output`,
      linear(`${stage}-mlp-contract`, `${name}.mlp.fc2`, expanded, rows, 4 * channels, channels),
      hidden,
      `${name}.ls2.gamma`
    );
    if (!global) local = hidden;
    if (MULTIVIEW_DEPTH_TAPS.some(tap => tap === block)) {
      const current = normalize(
        `tap-${block}-normalized`,
        `${backbone}.norm`,
        hidden,
        rows,
        channels
      );
      const features = transform(
        `tap-${block}`,
        local,
        viewCount * patchCount * 2 * channels,
        `
let channel = index % ${2 * channels}u;
let patchIndex = index / ${2 * channels}u;
let row = (patchIndex / ${patchCount}u) * ${tokens}u + patchIndex % ${patchCount}u + 1u;
if (channel < ${channels}u) {
  destination[destinationOffset + index] = source[sourceOffset + row * ${channels}u + channel];
} else {
  destination[destinationOffset + index] = current[currentOffset + row * ${channels}u + channel - ${channels}u];
}`,
        [read('current', current)]
      );
      featureStorage.push(features);
      captures.set(`tap-${block}`, features);
      if (block === MULTIVIEW_DEPTH_TAPS[MULTIVIEW_DEPTH_TAPS.length - 1]) {
        cameraTokens = transform(
          'camera-features',
          local,
          viewCount * 2 * channels,
          `
let channel = index % ${2 * channels}u;
let base = (index / ${2 * channels}u) * ${tokens * channels}u;
if (channel < ${channels}u) {
  destination[destinationOffset + index] = source[sourceOffset + base + channel];
} else {
  destination[destinationOffset + index] = current[currentOffset + base + channel - ${channels}u];
}`,
          [read('current', hidden)]
        );
        captures.set('camera-features', cameraTokens);
      }
    }
  }

  const head = MULTIVIEW_DEPTH_HEAD;
  const scratch = `${head}.scratch`;
  const pyramid = featureStorage.map((features, level) => {
    const stage = `reassemble-${level}`;
    const normalized = normalize(
      `${stage}-norm`,
      `${head}.norm`,
      features,
      viewCount * patchCount,
      2 * channels
    );
    const storage = transform(
      `${stage}-planes`,
      normalized,
      viewCount * patchCount * 2 * channels,
      `
let patchIndex = index % ${patchCount}u;
let channel = (index / ${patchCount}u) % ${2 * channels}u;
let viewIndex = index / ${patchCount * 2 * channels}u;
destination[destinationOffset + index] = source[sourceOffset + (viewIndex * ${patchCount}u + patchIndex) * ${2 * channels}u + channel];`
    );
    let image = addUv(
      `${stage}-uv`,
      convolution(
        `${stage}-project`,
        `${head}.projects.${level}`,
        {storage, width: patchWidth, height: patchHeight, channels: 2 * channels},
        projectionWidths[level],
        1
      )
    );
    if (level <= 1)
      image = transposeConvolution(
        `${stage}-transpose`,
        `${head}.resize_layers.${level}`,
        image,
        level === 0 ? 4 : 2
      );
    if (level === 3)
      image = convolution(
        `${stage}-stride`,
        `${head}.resize_layers.3`,
        image,
        projectionWidths[level],
        3,
        {stride: 2}
      );
    const reassembled = convolution(
      stage,
      `${scratch}.layer${level + 1}_rn`,
      image,
      fusionWidth,
      3,
      {bias: false}
    );
    captures.set(stage, reassembled.storage);
    return reassembled;
  });
  let fused = pyramid[3];
  for (let level = 3; level >= 0; level--) {
    const stage = `fusion-${level}`;
    const layer = `${scratch}.refinenet${level + 1}`;
    if (level < 3) {
      const skip = residualUnit(`${stage}-skip`, `${layer}.resConfUnit1`, pyramid[level]);
      const storage = transform(
        `${stage}-merge`,
        fused.storage,
        viewCount * fused.width * fused.height * fusionWidth,
        'destination[destinationOffset + index] = source[sourceOffset + index] + skip[skipOffset + index];',
        [read('skip', skip.storage)]
      );
      fused = {...fused, storage};
    }
    const feature = residualUnit(`${stage}-main`, `${layer}.resConfUnit2`, fused);
    const size =
      level > 0 ? pyramid[level - 1] : {width: feature.width * 2, height: feature.height * 2};
    fused = convolution(
      stage,
      `${layer}.out_conv`,
      resize(`${stage}-resize`, feature, size),
      fusionWidth,
      1
    );
    captures.set(stage, fused.storage);
  }
  const neck = convolution('depth-neck', `${scratch}.output_conv1`, fused, fusionWidth / 2, 3);
  const expanded = addUv('depth-uv', resize('depth-resize', neck, {width, height}));
  const logits = convolution(
    'depth-logits',
    `${scratch}.output_conv2.2`,
    convolution('depth-refine', `${scratch}.output_conv2.0`, expanded, predictionWidth, 3, {
      activation: 'relu'
    }),
    2,
    1
  );
  captures.set('depth-logits', logits.storage);

  const camera = MULTIVIEW_DEPTH_CAMERA;
  const cameraHidden = linear(
    'camera-layer-2',
    `${camera}.backbone.2`,
    linear(
      'camera-layer-1',
      `${camera}.backbone.0`,
      cameraTokens,
      viewCount,
      channels * 2,
      channels * 2,
      'relu'
    ),
    viewCount,
    channels * 2,
    channels * 2,
    'relu'
  );
  const translation = linear(
    'camera-translation',
    `${camera}.fc_t`,
    cameraHidden,
    viewCount,
    channels * 2,
    3
  );
  const quaternion = linear(
    'camera-quaternion',
    `${camera}.fc_qvec`,
    cameraHidden,
    viewCount,
    channels * 2,
    4
  );
  const fieldOfView = linear(
    'camera-fov',
    `${camera}.fc_fov.0`,
    cameraHidden,
    viewCount,
    channels * 2,
    2,
    'relu'
  );
  const poses = allocate('estimated-poses', viewCount * 12);
  const calibration = allocate('estimated-calibration', viewCount * 9);
  kernel(
    'camera-calibration',
    viewCount,
    [
      read('translation', translation),
      read('quaternion', quaternion),
      read('fieldOfView', fieldOfView),
      write('poses', poses),
      write('calibration', calibration),
      invalidBinding
    ],
    getMultiviewCameraKernel(width, height)
  );

  const depth = allocate('estimated-depth', viewCount * pixels);
  const confidence = allocate('estimated-confidence', viewCount * pixels);
  kernel(
    'activate-depth',
    viewCount * pixels,
    [
      read('source', logits.storage),
      write('depth', depth),
      write('confidence', confidence),
      invalidBinding
    ],
    {
      declarations: RASTER_FINITE_WGSL,
      body: `
let viewIndex = index / ${pixels}u;
let start = sourceOffset + viewIndex * ${pixels * 2}u + index % ${pixels}u;
let distance = exp(source[start]);
let certainty = exp(source[start + ${pixels}u]) + 1.0;
depth[depthOffset + index] = distance;
confidence[confidenceOffset + index] = certainty;
if (!finite(distance) || !(distance > 0.0) || !finite(certainty)) {
  atomicOr(&invalid[invalidOffset], 1u);
}`
    }
  );
  kernel(
    'publish-raster',
    viewCount * pixels,
    [
      read('depth', depth),
      read('confidence', confidence),
      read('invalid', 'invalid'),
      write('depthResult', 'depth'),
      write('confidenceResult', 'confidence'),
      ...(publishValidity ? [write('validity', 'validity')] : []),
      write('complete', 'complete')
    ],
    {
      declarations: RASTER_FINITE_WGSL,
      body: `
let valid = invalid[invalidOffset] == 0u;
depthResult[depthResultOffset + index] = select(missing(), depth[depthOffset + index], valid);
confidenceResult[confidenceResultOffset + index] = select(missing(), confidence[confidenceOffset + index], valid);
${publishValidity ? 'validity[validityOffset + index] = u32(valid);' : ''}
if (index == 0u) { complete[completeOffset] = u32(valid); }`
    }
  );
  for (const [name, storage, elements] of [
    ['extrinsics', poses, 12],
    ['intrinsics', calibration, 9]
  ] as const) {
    kernel(
      `publish-${name}`,
      viewCount * elements,
      [read('source', storage), read('invalid', 'invalid'), write('destination', name)],
      {
        declarations: RASTER_FINITE_WGSL,
        body: `
var result = missing();
if (invalid[invalidOffset] == 0u) { result = source[sourceOffset + index]; }
destination[destinationOffset + index] = result;`
      }
    );
  }
  return {steps, activations, captures};
}

export type MultiviewDepthPlan = ReturnType<typeof createMultiviewDepthPlan>;
