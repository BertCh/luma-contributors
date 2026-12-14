// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  DEPTH_BICUBIC_WGSL,
  DEPTH_GELU_WGSL,
  getDepthAttentionKernel,
  getDepthAttentionWorkgroupByteLength,
  getDepthLayerNormBody
} from '../monocular-depth/monocular-depth-kernels';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {TESSERA_NANO_ATTENTION_WORKGROUP_SIZE} from '../tessera-encoder/tessera-nano-kernels';
import {getImageGeometryTiledAttention} from './image-geometry-attention';
import {
  getImageGeometryCameraKernel,
  IMAGE_GEOMETRY_CAMERA_COARSE_PROBES,
  IMAGE_GEOMETRY_CAMERA_SAMPLE_COUNT,
  IMAGE_GEOMETRY_CAMERA_SAMPLE_WORDS,
  IMAGE_GEOMETRY_CAMERA_WORDS
} from './image-geometry-camera';
import {
  getImageGeometryConvolutionKernel,
  getImageGeometryMatrixKernel,
  getImageGeometryPolyphaseFilterKernel,
  getImageGeometryRemapBody,
  getImageGeometryPointPublicationKernel,
  getImageGeometryNormalPublicationKernel,
  getImageGeometryTransposeKernel,
  IMAGE_GEOMETRY_BILINEAR_WGSL,
  IMAGE_GEOMETRY_TRIANGLE_WGSL,
  IMAGE_GEOMETRY_UV_WGSL,
  IMAGE_GEOMETRY_WIDE_MATRIX_WORKGROUP_BYTES
} from './image-geometry-kernels';
import {
  type IMAGE_GEOMETRY_HEADS,
  IMAGE_GEOMETRY_PATCH_SIZE,
  IMAGE_GEOMETRY_WORD_BYTES,
  type ImageGeometryModel
} from './image-geometry-parameters';
import {getImageGeometryWinograd4x4Kernels, WINOGRAD_TILE_SIZE} from './image-geometry-winograd';

export const IMAGE_GEOMETRY_RGB = ['red', 'green', 'blue'] as const;

export type ImageGeometryActivation = {
  name: string;
  length: number;
  format: 'float32' | 'uint32';
};
export type ImageGeometryStorage = string | ImageGeometryActivation;
type ImageGeometryBinding = {
  name: string;
  storage: ImageGeometryStorage;
  access?: 'read_write' | 'atomic';
};
type ImageGeometryKernel = {
  invocationCount: number;
  body: string;
  cooperative?: boolean;
  workgroupSize?: number;
  declarations?: string;
};
type ImageGeometryStep = {
  name: string;
  bindings: ImageGeometryBinding[];
  kernel: ImageGeometryKernel;
  capture?: ImageGeometryActivation;
};

type ImageShape = {width: number; height: number};
type ImageTensor = ImageShape & {channels: number; data: ImageGeometryActivation};

/** Kernel choices used for controlled performance comparisons within the optimized mode. */
export type ImageGeometryKernelVariants = {
  wideMatrix: boolean;
  preparedCamera: boolean;
};

export function createImageGeometryPlan(options: {
  width: number;
  height: number;
  patchWidth: number;
  patchHeight: number;
  model: ImageGeometryModel;
  masks: readonly boolean[];
  includeNormals: boolean;
  maximumIterations: number;
  executionMode: 'reference' | 'optimized';
  maximumTransformBytes: number;
  maximumWorkgroupBytes: number;
  variants?: Partial<ImageGeometryKernelVariants>;
}) {
  const {
    width,
    height,
    patchWidth,
    patchHeight,
    model,
    masks,
    includeNormals,
    maximumIterations,
    executionMode,
    maximumTransformBytes,
    maximumWorkgroupBytes
  } = options;
  const optimized = executionMode === 'optimized';
  const {wideMatrix = true, preparedCamera = true} = options.variants ?? {};
  const useWideMatrix =
    optimized && wideMatrix && maximumWorkgroupBytes >= IMAGE_GEOMETRY_WIDE_MATRIX_WORKGROUP_BYTES;
  const {
    embeddingWidth,
    decoderWidths,
    headCount,
    blockCount,
    feedForwardWidth,
    positionGridSize,
    featureBlocks,
    scaleHiddenWidth
  } = model;
  const steps: ImageGeometryStep[] = [];
  const backbone = 'encoder.backbone';
  const patchSize = IMAGE_GEOMETRY_PATCH_SIZE;
  const patchElements = 3 * patchSize ** 2;
  const patchCount = patchWidth * patchHeight;
  const tokenCount = patchCount + 1;
  const tiledAttention = optimized
    ? getImageGeometryTiledAttention(tokenCount, embeddingWidth, headCount, maximumWorkgroupBytes)
    : undefined;
  const attentionKernel = tiledAttention ?? {
    ...getDepthAttentionKernel(tokenCount, embeddingWidth, headCount),
    invocationCount: tokenCount * headCount * TESSERA_NANO_ATTENTION_WORKGROUP_SIZE,
    workgroupSize: TESSERA_NANO_ATTENTION_WORKGROUP_SIZE,
    cooperative: true
  };
  const attentionWorkgroupBytes =
    tiledAttention?.workgroupBytes ?? getDepthAttentionWorkgroupByteLength(tokenCount);
  const pixelCount = width * height;
  const modelWidth = patchWidth * patchSize;
  const modelHeight = patchHeight * patchSize;
  const span = `vec2f(${width}.0, ${height}.0) / length(vec2f(${width}.0, ${height}.0))`;
  const activation = (
    name: string,
    length: number,
    format: ImageGeometryActivation['format'] = 'float32'
  ): ImageGeometryActivation => ({name, length, format});
  const tensor = (name: string, shape: ImageShape, channels: number): ImageTensor => ({
    width: shape.width,
    height: shape.height,
    channels,
    data: activation(name, shape.width * shape.height * channels)
  });
  const read = (name: string, storage: ImageGeometryStorage): ImageGeometryBinding => ({
    name,
    storage
  });
  const write = (name: string, storage: ImageGeometryStorage): ImageGeometryBinding => ({
    name,
    storage,
    access: 'read_write'
  });
  const atomic = (name: string, storage: ImageGeometryActivation): ImageGeometryBinding => ({
    name,
    storage,
    access: 'atomic'
  });
  const kernel = (
    name: string,
    description: ImageGeometryKernel,
    bindings: ImageGeometryBinding[],
    capture?: ImageGeometryActivation
  ) => {
    steps.push({name, kernel: description, bindings, capture});
  };
  const elementwise = (
    destination: ImageGeometryActivation,
    bindings: ImageGeometryBinding[],
    body: string,
    declarations?: string,
    capture = false
  ) =>
    kernel(
      destination.name,
      {invocationCount: destination.length, body, declarations},
      [...bindings, write('destination', destination)],
      capture ? destination : undefined
    );
  const projection = (
    stage: string,
    prefix: string,
    source: ImageGeometryStorage,
    rows: number,
    inner: number,
    columns: number,
    settings: {
      activation?: 'relu' | 'gelu';
      residual?: ImageGeometryActivation;
      gain?: string;
      capture?: boolean;
      wide?: boolean;
    } = {}
  ) => {
    const destination = activation(stage, rows * columns);
    const bindings = [read('bias', `${prefix}.bias`)];
    let result = 'value';
    if (settings.activation === 'gelu') result = 'gelu(value)';
    if (settings.activation === 'relu') result = 'select(value, 0.0, value < 0.0)';
    if (settings.residual && settings.gain) {
      bindings.push(read('residual', settings.residual), read('gain', settings.gain));
      result = 'residual[residualOffset + index] + gain[gainOffset + channel] * value';
    }
    const declarations = settings.activation === 'gelu' ? DEPTH_GELU_WGSL : undefined;
    if (optimized) {
      kernel(
        stage,
        getImageGeometryMatrixKernel(rows, inner, columns, {
          wide: useWideMatrix && settings.wide,
          declarations,
          store: (row, column, value) => `let index = ${row} * ${columns}u + ${column};
    let channel = ${column};
    let value = ${value} + bias[biasOffset + channel];
    destination[destinationOffset + index] = ${result};`
        }),
        [
          read('source', source),
          read('weights', `${prefix}.weight`),
          ...bindings,
          write('destination', destination)
        ],
        settings.capture ? destination : undefined
      );
      return destination;
    }
    const product = activation(`${stage}-product`, destination.length);
    kernel(product.name, getImageGeometryMatrixKernel(rows, inner, columns), [
      read('source', source),
      read('weights', `${prefix}.weight`),
      write('destination', product)
    ]);
    elementwise(
      destination,
      [read('source', product), ...bindings],
      `
let channel = index % ${columns}u;
let value = source[sourceOffset + index] + bias[biasOffset + channel];
destination[destinationOffset + index] = ${result};`,
      declarations,
      settings.capture
    );
    return destination;
  };
  const normalize = (
    stage: string,
    name: string,
    source: ImageGeometryActivation,
    rows: number,
    start = 0
  ) => {
    const destination = activation(stage, rows * embeddingWidth);
    kernel(
      stage,
      {invocationCount: rows, body: getDepthLayerNormBody(embeddingWidth, start)},
      [
        read('source', source),
        read('gain', `${name}.weight`),
        read('shift', `${name}.bias`),
        write('destination', destination)
      ],
      destination
    );
    return destination;
  };
  const add = (
    stage: string,
    source: ImageGeometryActivation,
    skip: ImageGeometryActivation,
    capture = false
  ) => {
    const destination = activation(stage, source.length);
    elementwise(
      destination,
      [read('source', source), read('skip', skip)],
      `
destination[destinationOffset + index] = source[sourceOffset + index] + skip[skipOffset + index];`,
      undefined,
      capture
    );
    return destination;
  };

  const imageFlags = activation('flags', 1, 'uint32');
  const outputFlags = activation('output-flags', 1, 'uint32');
  kernel(
    'reset',
    {
      invocationCount: 1,
      body: 'imageFlags[imageFlagsOffset] = 0u; outputFlags[outputFlagsOffset] = 0u;'
    },
    [write('imageFlags', imageFlags), write('outputFlags', outputFlags)]
  );
  // Keep three mask bindings available by applying the checkpoint normalization after patch sampling.
  const rgb = activation('rgb', pixelCount * 3);
  elementwise(
    rgb,
    [
      ...IMAGE_GEOMETRY_RGB.map(name => read(name, name)),
      ...IMAGE_GEOMETRY_RGB.flatMap((name, channel) =>
        masks[channel] ? [read(`${name}Mask`, `${name}Mask`)] : []
      ),
      atomic('flags', imageFlags)
    ],
    `
let pixel = index / 3u;
var value = 0.0;
var present = true;
switch index % 3u {
  ${IMAGE_GEOMETRY_RGB.map(
    (name, channel) => `case ${channel}u: {
    value = ${name}[${name}Offset + pixel];
    ${masks[channel] ? `present = ${name}Mask[${name}MaskOffset + pixel] != 0u;` : ''}
  }`
  ).join('\n')}
  default: {}
}
let valid = present && finite(value) && value >= 0.0 && value <= 1.0;
if (!valid) { atomicOr(&flags[flagsOffset], 1u); }
destination[destinationOffset + index] = select(0.0, value, valid);`,
    RASTER_FINITE_WGSL
  );

  let horizontal = rgb;
  if (width !== modelWidth) {
    horizontal = activation('horizontal-image-resize', modelWidth * height * 3);
    elementwise(
      horizontal,
      [read('source', rgb)],
      `
let column = (index / 3u) % ${modelWidth}u;
let row = index / ${modelWidth * 3}u;
let center = sourceCenter(column, ${width}u, ${modelWidth}u);
let radius = triangleRadius(${width}u, ${modelWidth}u);
let range = triangleRange(center, radius, ${width}u);
var total = 0.0;
var value = 0.0;
for (var sample = range.x; sample <= range.y; sample++) {
  let weight = triangleWeight(sample, center, radius);
  value += weight * source[sourceOffset + (row * ${width}u + u32(sample)) * 3u + index % 3u];
  total += weight;
}
destination[destinationOffset + index] = value / total;`,
      IMAGE_GEOMETRY_TRIANGLE_WGSL
    );
  }
  const patches = activation('patches', patchCount * patchElements);
  elementwise(
    patches,
    [
      read('source', horizontal),
      read('means', 'encoder.image_mean'),
      read('deviations', 'encoder.image_std')
    ],
    `
let patchIndex = index / ${patchElements}u;
let component = index % ${patchElements}u;
let channel = component / ${patchSize ** 2}u;
let x = patchIndex % ${patchWidth}u * ${patchSize}u + component % ${patchSize}u;
let y = patchIndex / ${patchWidth}u * ${patchSize}u + component / ${patchSize}u % ${patchSize}u;
${
  height === modelHeight
    ? `let value = source[sourceOffset + (y * ${modelWidth}u + x) * 3u + channel];`
    : `
let center = sourceCenter(y, ${height}u, ${modelHeight}u);
let radius = triangleRadius(${height}u, ${modelHeight}u);
let range = triangleRange(center, radius, ${height}u);
var total = 0.0;
var sum = 0.0;
for (var sample = range.x; sample <= range.y; sample++) {
  let weight = triangleWeight(sample, center, radius);
  sum += weight * source[sourceOffset + (u32(sample) * ${modelWidth}u + x) * 3u + channel];
  total += weight;
}
let value = sum / total;`
}
destination[destinationOffset + index] = (value - means[meansOffset + channel]) / deviations[deviationsOffset + channel];`,
    height === modelHeight ? undefined : IMAGE_GEOMETRY_TRIANGLE_WGSL,
    true
  );
  const embedded = projection(
    'patch-embedding',
    `${backbone}.patch_embed.proj`,
    patches,
    patchCount,
    patchElements,
    embeddingWidth,
    {capture: true}
  );
  let tokens = activation('positioned-tokens', tokenCount * embeddingWidth);
  const nativeGrid = patchWidth === positionGridSize && patchHeight === positionGridSize;
  elementwise(
    tokens,
    [
      read('embedded', embedded),
      read('classToken', `${backbone}.cls_token`),
      read('source', `${backbone}.pos_embed`)
    ],
    `
let token = index / ${embeddingWidth}u;
let channel = index % ${embeddingWidth}u;
var value = classToken[classTokenOffset + channel] + source[sourceOffset + channel];
if (token != 0u) {
  let patchIndex = token - 1u;
  ${
    nativeGrid
      ? 'let position = source[sourceOffset + index];'
      : `
  let coordinate = (vec2f(f32(patchIndex % ${patchWidth}u), f32(patchIndex / ${patchWidth}u)) + vec2f(0.5)) *
      ${positionGridSize}.0 / vec2f(${patchWidth + 0.1}, ${patchHeight + 0.1}) - vec2f(0.5);
  let position = sampleBicubic(coordinate, vec2u(${positionGridSize}u), ${embeddingWidth}u,
    channel, sourceOffset + ${embeddingWidth}u);`
  }
  value = embedded[embeddedOffset + patchIndex * ${embeddingWidth}u + channel] + position;
}
destination[destinationOffset + index] = value;`,
    nativeGrid ? undefined : DEPTH_BICUBIC_WGSL,
    true
  );

  const features: ImageGeometryActivation[] = [];
  let lastTap = tokens;
  for (let block = 0; block <= featureBlocks[1] && block < blockCount; block++) {
    const stage = `block-${block}`;
    const prefix = `${backbone}.blocks.${block}`;
    const attentionInput = normalize(`${stage}-norm1`, `${prefix}.norm1`, tokens, tokenCount);
    const projections = projection(
      `${stage}-qkv`,
      `${prefix}.attn.qkv`,
      attentionInput,
      tokenCount,
      embeddingWidth,
      3 * embeddingWidth,
      {capture: true, wide: true}
    );
    const attention = activation(`${stage}-attention`, tokenCount * embeddingWidth);
    kernel(
      attention.name,
      attentionKernel,
      [read('projections', projections), write('destination', attention)],
      attention
    );
    const residual = projection(
      `${stage}-attention-residual`,
      `${prefix}.attn.proj`,
      attention,
      tokenCount,
      embeddingWidth,
      embeddingWidth,
      {residual: tokens, gain: `${prefix}.ls1.gamma`, wide: true}
    );
    const mlpInput = normalize(`${stage}-norm2`, `${prefix}.norm2`, residual, tokenCount);
    const hidden = projection(
      `${stage}-gelu`,
      `${prefix}.mlp.fc1`,
      mlpInput,
      tokenCount,
      embeddingWidth,
      feedForwardWidth,
      {activation: 'gelu'}
    );
    tokens = projection(
      `${stage}-output`,
      `${prefix}.mlp.fc2`,
      hidden,
      tokenCount,
      feedForwardWidth,
      embeddingWidth,
      {residual, gain: `${prefix}.ls2.gamma`, capture: true, wide: true}
    );
    const tap = featureBlocks.indexOf(block);
    if (tap !== -1) {
      const normalized = normalize(`tap-${tap}`, `${backbone}.norm`, tokens, patchCount, 1);
      features.push(
        projection(
          `feature-${tap}`,
          `encoder.output_projections.${tap}`,
          normalized,
          patchCount,
          embeddingWidth,
          decoderWidths[0],
          {capture: true}
        )
      );
      lastTap = tokens;
    }
  }
  const classRow = normalize('class-normalization', `${backbone}.norm`, lastTap, 1);
  const scaleFirst = projection(
    'scale-hidden-0',
    'scale_head.0',
    classRow,
    1,
    embeddingWidth,
    scaleHiddenWidth,
    {activation: 'relu'}
  );
  const scaleSecond = projection(
    'scale-hidden-1',
    'scale_head.2',
    scaleFirst,
    1,
    scaleHiddenWidth,
    scaleHiddenWidth,
    {activation: 'relu'}
  );
  const scale = projection('scale-logit', 'scale_head.4', scaleSecond, 1, scaleHiddenWidth, 1, {
    capture: true
  });

  const convolution = (
    stage: string,
    prefix: string,
    source: ImageTensor,
    channels: number,
    size: number,
    settings: {
      resize?: boolean;
      rectify?: boolean;
      capture?: boolean;
      skip?: ImageGeometryActivation;
      outputBias?: string;
      polyphase?: boolean;
      parameters?: {weights: ImageGeometryStorage; bias: ImageGeometryStorage};
    } = {}
  ) => {
    const factor = settings.resize ? 2 : 1;
    const destination = tensor(
      stage,
      {width: source.width * factor, height: source.height * factor},
      channels
    );
    const {weights, bias} = settings.parameters ?? {
      weights: `${prefix}.weight`,
      bias: `${prefix}.bias`
    };
    const tail = [read('bias', bias)];
    if (settings.skip) tail.push(read('skip', settings.skip));
    if (settings.outputBias) tail.push(read('outputBias', settings.outputBias));
    tail.push(write('destination', destination.data));
    const capture = settings.capture ? destination.data : undefined;
    const tileColumns = Math.ceil(destination.width / WINOGRAD_TILE_SIZE);
    const tileCount = tileColumns * Math.ceil(destination.height / WINOGRAD_TILE_SIZE);
    const transformLengths = [
      tileCount * source.channels,
      source.channels * channels,
      tileCount * channels
    ].map(length => length * (WINOGRAD_TILE_SIZE + 2) ** 2);
    const [inputLength, weightLength, outputLength] = transformLengths;
    if (
      optimized &&
      size === 3 &&
      tileCount >= 16 &&
      Math.min(source.channels, channels) >= 16 &&
      (inputLength + weightLength + outputLength) * IMAGE_GEOMETRY_WORD_BYTES <=
        maximumTransformBytes
    ) {
      const input = activation(`${stage}-winograd-input`, inputLength);
      const filters = activation(`${stage}-winograd-filters`, weightLength);
      const product = activation(`${stage}-winograd-product`, outputLength);
      const shader = getImageGeometryWinograd4x4Kernels(
        source,
        destination,
        tileColumns,
        tileCount,
        {
          resize: Boolean(settings.resize),
          rectify: Boolean(settings.rectify),
          addSkip: Boolean(settings.skip)
        }
      );
      kernel(input.name, shader.input, [read('source', source.data), write('destination', input)]);
      kernel(filters.name, shader.weights, [
        read('source', weights),
        write('destination', filters)
      ]);
      kernel(product.name, shader.matrix, [
        read('source', input),
        read('weights', filters),
        write('destination', product)
      ]);
      kernel(stage, shader.output, [read('source', product), ...tail], capture);
    } else {
      kernel(
        stage,
        getImageGeometryConvolutionKernel(
          source,
          destination,
          size,
          Boolean(settings.resize && !settings.polyphase),
          Boolean(settings.rectify),
          {
            addSkip: Boolean(settings.skip),
            addOutputBias: Boolean(settings.outputBias),
            narrowOutput: optimized && channels <= 4,
            polyphase: Boolean(settings.polyphase)
          }
        ),
        [read('source', source.data), read('weights', weights), ...tail],
        capture
      );
    }
    return destination;
  };
  const composeOutputProjection = (
    stage: string,
    prefix: string,
    head: string,
    inputChannels: number,
    outputChannels: number,
    kernelSize: number
  ) => {
    const intermediateChannels = decoderWidths[4];
    const kernelArea = kernelSize ** 2;
    const weightsPerChannel = inputChannels * kernelArea;
    const weights = activation(`${stage}-filters`, outputChannels * weightsPerChannel);
    const bias = activation(`${stage}-bias`, outputChannels);
    const bindings = [
      read('weights', `${prefix}.weight`),
      read('bias', `${prefix}.bias`),
      read('projection', `${head}.output_blocks.4.weight`)
    ];
    // The final head is linear: H(P(neck) + U(previous)) = HP(neck) + HU(previous).
    // Compose each branch with H on the GPU so replay sees any updated weight shard.
    kernel(
      `${stage}-compose`,
      {
        invocationCount: weights.length + bias.length,
        body: /* wgsl */ `
let outputChannel = index / ${weightsPerChannel + 1}u;
let coefficient = index % ${weightsPerChannel + 1}u;
let isBias = coefficient == ${weightsPerChannel}u;
var value = 0.0;
for (var channel = 0u; channel < ${intermediateChannels}u; channel++) {
  var weight: f32;
  if (isBias) {
    weight = bias[biasOffset + channel];
  } else {
    weight = weights[weightsOffset + channel * ${weightsPerChannel}u + coefficient];
  }
  value += projection[projectionOffset + outputChannel * ${intermediateChannels}u + channel] * weight;
}
if (isBias) {
  destinationBias[destinationBiasOffset + outputChannel] = value;
} else {
  destination[destinationOffset + outputChannel * ${weightsPerChannel}u + coefficient] = value;
}`
      },
      [...bindings, write('destination', weights), write('destinationBias', bias)]
    );
    return {weights, bias};
  };
  const transpose = (stage: string, prefix: string, source: ImageTensor, channels: number) => {
    const destination = tensor(
      stage,
      {width: source.width * 2, height: source.height * 2},
      channels
    );
    kernel(stage, getImageGeometryTransposeKernel(source, channels), [
      read('source', source.data),
      read('weights', `${prefix}.weight`),
      read('bias', `${prefix}.bias`),
      write('destination', destination.data)
    ]);
    return destination;
  };
  const pyramid = decoderWidths.map((channels, level) => ({
    width: patchWidth * 2 ** level,
    height: patchHeight * 2 ** level,
    channels
  }));
  const neckInputs = pyramid.map((shape, level) => {
    const featureChannels = level === 0 ? decoderWidths[0] : 0;
    const input = tensor(`neck-input-${level}`, shape, featureChannels + 2);
    const bindings = level === 0 ? [read('first', features[0]), read('second', features[1])] : [];
    elementwise(
      input.data,
      bindings,
      `
let channel = index % ${input.channels}u;
let pixel = index / ${input.channels}u;
var value = 0.0;
${
  level === 0
    ? `if (channel < ${featureChannels}u) {
  let featureIndex = pixel * ${featureChannels}u + channel;
  value = first[firstOffset + featureIndex] + second[secondOffset + featureIndex];
} else `
    : ''
}
{
  let uv = viewPlane(pixel, vec2u(${shape.width}u, ${shape.height}u), ${span});
  value = uv[channel - ${featureChannels}u];
}
destination[destinationOffset + index] = value;`,
      IMAGE_GEOMETRY_UV_WGSL,
      level === 0
    );
    return input;
  });
  const decode = (name: string, inputs: readonly ImageTensor[], outputChannels?: number) => {
    let previous: ImageTensor | undefined;
    const outputs: ImageTensor[] = [];
    for (const [level, input] of inputs.entries()) {
      const channels = decoderWidths[level];
      const stage = `${name}-level-${level}`;
      if (level === 4 && outputChannels !== undefined && previous) {
        const project = composeOutputProjection(
          `${stage}-project`,
          `${name}.input_blocks.4`,
          name,
          input.channels,
          outputChannels,
          1
        );
        const upsample = composeOutputProjection(
          `${stage}-upsample`,
          `${name}.resamplers.3.1`,
          name,
          previous.channels,
          outputChannels,
          3
        );
        const projected = convolution(
          `${stage}-project`,
          `${name}.input_blocks.4`,
          input,
          outputChannels,
          1,
          {parameters: project}
        );
        // Fold the bilinear taps into four filters on the low-resolution lattice. One
        // block then reuses the same low-resolution samples across the four output parities.
        const phaseKernel = getImageGeometryPolyphaseFilterKernel(
          previous.channels,
          outputChannels
        );
        const upsampleWeights = activation(`${stage}-phase-filters`, phaseKernel.invocationCount);
        kernel(upsampleWeights.name, phaseKernel, [
          read('source', upsample.weights),
          write('destination', upsampleWeights)
        ]);
        outputs.push(
          convolution(`${name}-logits`, `${name}.resamplers.3.1`, previous, outputChannels, 3, {
            resize: true,
            polyphase: true,
            parameters: {weights: upsampleWeights, bias: upsample.bias},
            skip: projected.data,
            // Preserve the final bias across cancellation between the two projected branches.
            outputBias: `${name}.output_blocks.4.bias`,
            capture: true
          })
        );
        continue;
      }
      let current = convolution(
        `${stage}-project`,
        `${name}.input_blocks.${level}`,
        input,
        channels,
        1,
        optimized ? {skip: previous?.data} : undefined
      );
      if (!optimized && previous)
        current = {...current, data: add(`${stage}-fuse`, current.data, previous.data)};
      if (level >= 1 && level <= 3) {
        const residual = `${name}.res_blocks.${level}.0.layers`;
        const first = convolution(`${stage}-residual-0`, `${residual}.2`, current, channels, 3, {
          rectify: true
        });
        const second = convolution(
          optimized ? `${stage}-output` : `${stage}-residual-1`,
          `${residual}.5`,
          first,
          channels,
          3,
          {
            rectify: true,
            ...(optimized ? {skip: current.data, capture: true} : {})
          }
        );
        current = optimized
          ? second
          : {...current, data: add(`${stage}-output`, current.data, second.data, true)};
      }
      outputs.push(current);
      if (level < 4) {
        // The composed final head consumes the level-three tensor directly in its resize kernel.
        if (level === 3 && outputChannels !== undefined) {
          previous = current;
          continue;
        }
        const next = decoderWidths[level + 1];
        const resampler = `${name}.resamplers.${level}`;
        const upsampled =
          level < 3 ? transpose(`${stage}-transpose`, `${resampler}.0`, current, next) : current;
        previous = convolution(`${stage}-upsample`, `${resampler}.1`, upsampled, next, 3, {
          resize: level === 3
        });
      }
    }
    return outputs;
  };
  const neck = decode('neck', neckInputs);
  const decodeHead = (name: (typeof IMAGE_GEOMETRY_HEADS)[number]) => {
    const channels = name === 'mask_head' ? 1 : 3;
    const decoded = decode(name, neck, optimized ? channels : undefined)[4];
    const logits = optimized
      ? decoded
      : convolution(`${name}-logits`, `${name}.output_blocks.4`, decoded, channels, 1, {
          capture: true
        });
    const resized = tensor(`${name}-resized`, {width, height}, channels);
    elementwise(
      resized.data,
      [read('source', logits.data)],
      `
let pixel = index / ${channels}u;
let coordinate = (vec2f(f32(pixel % ${width}u), f32(pixel / ${width}u)) + vec2f(0.5)) *
  vec2f(${logits.width}.0, ${logits.height}.0) / vec2f(${width}.0, ${height}.0) - vec2f(0.5);
destination[destinationOffset + index] = sampleLinear(coordinate, vec2u(${logits.width}u, ${logits.height}u),
  ${channels}u, index % ${channels}u);`,
      IMAGE_GEOMETRY_BILINEAR_WGSL,
      true
    );
    return resized;
  };
  const pointLogits = decodeHead('points_head');
  const normalLogits = includeNormals ? decodeHead('normal_head') : undefined;
  const maskLogits = decodeHead('mask_head');
  const points = tensor('affine-points', {width, height}, 4);
  kernel(
    points.data.name,
    {invocationCount: pixelCount, body: getImageGeometryRemapBody()},
    [
      read('source', pointLogits.data),
      read('maskLogits', maskLogits.data),
      write('destination', points.data)
    ],
    points.data
  );
  const camera = activation('camera-fit', IMAGE_GEOMETRY_CAMERA_WORDS);
  if (optimized && preparedCamera) {
    const range = activation('camera-range', 4);
    const samples = activation(
      'camera-samples',
      IMAGE_GEOMETRY_CAMERA_SAMPLE_COUNT * IMAGE_GEOMETRY_CAMERA_SAMPLE_WORDS
    );
    const coarse = activation('camera-coarse', 2 * IMAGE_GEOMETRY_CAMERA_COARSE_PROBES);
    kernel(range.name, getImageGeometryCameraKernel(width, height, maximumIterations, 'range'), [
      read('points', points.data),
      read('imageFlags', imageFlags),
      write('destination', range)
    ]);
    kernel(
      samples.name,
      getImageGeometryCameraKernel(width, height, maximumIterations, 'samples'),
      [read('points', points.data), read('cameraRange', range), write('destination', samples)]
    );
    const inputs = [read('cameraRange', range), read('cameraSamples', samples)];
    kernel(coarse.name, getImageGeometryCameraKernel(width, height, maximumIterations, 'coarse'), [
      ...inputs,
      write('destination', coarse)
    ]);
    kernel(
      camera.name,
      getImageGeometryCameraKernel(width, height, maximumIterations, 'refine'),
      [...inputs, read('coarseScores', coarse), write('destination', camera)],
      camera
    );
  } else {
    kernel(
      camera.name,
      getImageGeometryCameraKernel(width, height, maximumIterations),
      [read('points', points.data), read('imageFlags', imageFlags), write('destination', camera)],
      camera
    );
  }

  const pointsBinding = read('points', points.data);
  const projectionBindings = [
    read('camera', camera),
    read('scale', scale),
    read('imageFlags', imageFlags),
    write('pointMap', 'pointMap'),
    write('depth', 'depth')
  ];
  if (normalLogits) {
    // Split geometry and normals publication to fit the minimum eight storage bindings.
    const availability = activation('availability', pixelCount, 'uint32');
    kernel('publish-points', getImageGeometryPointPublicationKernel(width, height, true), [
      pointsBinding,
      read('normalLogits', normalLogits.data),
      ...projectionBindings,
      write('availability', availability)
    ]);
    kernel('publish-normals', getImageGeometryNormalPublicationKernel(pixelCount), [
      read('source', normalLogits.data),
      read('availability', availability),
      write('normals', 'normals'),
      write('validity', 'validity'),
      atomic('flags', outputFlags)
    ]);
  } else {
    kernel('publish-points', getImageGeometryPointPublicationKernel(width, height, false), [
      pointsBinding,
      ...projectionBindings,
      write('validity', 'validity'),
      atomic('flags', outputFlags)
    ]);
  }
  kernel(
    'publish-camera',
    {
      invocationCount: 1,
      declarations: RASTER_FINITE_WGSL,
      body: `
let valid = camera[cameraOffset + 2u] == 1.0 && imageFlags[imageFlagsOffset] == 0u;
let focal = select(1.0, camera[cameraOffset], valid);
let angles = 2.0 * atan2(${span}, vec2f(focal)) * 57.29577951308232;
fov[fovOffset] = select(missing(), angles.x, valid);
fov[fovOffset + 1u] = select(missing(), angles.y, valid);
let settled = valid && camera[cameraOffset + 3u] == 0.0 && camera[cameraOffset + 4u] == 0.0;
complete[completeOffset] = u32(settled && flags[flagsOffset] == 1u);
converged[convergedOffset] = u32(settled);
approximation[approximationOffset] = u32(valid);
iterationLimitReached[iterationLimitReachedOffset] = u32(valid && camera[cameraOffset + 3u] != 0.0);`
    },
    [
      read('camera', camera),
      read('flags', outputFlags),
      read('imageFlags', imageFlags),
      write('fov', 'fieldOfView'),
      write('complete', 'complete'),
      write('approximation', 'approximation'),
      write('converged', 'converged'),
      write('iterationLimitReached', 'iterationLimitReached')
    ]
  );
  kernel(
    'publish-camera-diagnostics',
    {
      invocationCount: 1,
      body: `
cameraBoundary[cameraBoundaryOffset] = u32(camera[cameraOffset + 4u] != 0.0);
iterationCount[iterationCountOffset] = u32(camera[cameraOffset + 5u]);`
    },
    [
      read('camera', camera),
      write('cameraBoundary', 'cameraBoundary'),
      write('iterationCount', 'iterationCount')
    ]
  );
  return {steps, attentionWorkgroupBytes};
}
