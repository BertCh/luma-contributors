// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  DEPTH_BICUBIC_WGSL,
  DEPTH_GELU_WGSL,
  getDepthAttentionKernel,
  getDepthLayerNormBody
} from '../monocular-depth/monocular-depth-kernels';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {TESSERA_NANO_ATTENTION_WORKGROUP_SIZE} from '../tessera-encoder/tessera-nano-kernels';
import {getImageGeometryCameraKernel, IMAGE_GEOMETRY_CAMERA_WORDS} from './image-geometry-camera';
import {
  getImageGeometryConvolutionKernel,
  getImageGeometryRemapBody,
  getImageGeometryPointPublicationKernel,
  getImageGeometryNormalPublicationKernel,
  getImageGeometryTransposeBody,
  IMAGE_GEOMETRY_BILINEAR_WGSL,
  IMAGE_GEOMETRY_TRIANGLE_WGSL,
  IMAGE_GEOMETRY_UV_WGSL
} from './image-geometry-kernels';
import {
  IMAGE_GEOMETRY_HEADS,
  IMAGE_GEOMETRY_PATCH_SIZE,
  type ImageGeometryModel
} from './image-geometry-parameters';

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
type ImageGeometryMatrix = {
  source: ImageGeometryStorage;
  weights: string;
  destination: ImageGeometryActivation;
  rows: number;
  inner: number;
  columns: number;
};
export type ImageGeometryStep =
  | {
      name: string;
      bindings: ImageGeometryBinding[];
      kernel: ImageGeometryKernel;
      capture?: ImageGeometryActivation;
    }
  | {name: string; matrix: ImageGeometryMatrix};

type ImageShape = {width: number; height: number};
type ImageTensor = ImageShape & {channels: number; data: ImageGeometryActivation};

export function getImageGeometryStepStorage(
  step: ImageGeometryStep
): readonly ImageGeometryStorage[] {
  if ('matrix' in step) return [step.matrix.source, step.matrix.weights, step.matrix.destination];
  return step.bindings.map(binding => binding.storage);
}

export function createImageGeometryPlan(options: {
  width: number;
  height: number;
  patchWidth: number;
  patchHeight: number;
  model: ImageGeometryModel;
  masks: readonly boolean[];
  maximumIterations: number;
}) {
  const {width, height, patchWidth, patchHeight, model, masks, maximumIterations} = options;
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
    } = {}
  ) => {
    const product = activation(`${stage}-product`, rows * columns);
    const destination = activation(stage, product.length);
    steps.push({
      name: product.name,
      matrix: {
        source,
        weights: `${prefix}.weight`,
        destination: product,
        rows,
        inner,
        columns
      }
    });
    const bindings = [read('source', product), read('bias', `${prefix}.bias`)];
    let result = 'value';
    if (settings.activation === 'gelu') result = 'gelu(value)';
    if (settings.activation === 'relu') result = 'select(value, 0.0, value < 0.0)';
    if (settings.residual && settings.gain) {
      bindings.push(read('residual', settings.residual), read('gain', settings.gain));
      result = 'residual[residualOffset + index] + gain[gainOffset + channel] * value';
    }
    elementwise(
      destination,
      bindings,
      `
let channel = index % ${columns}u;
let value = source[sourceOffset + index] + bias[biasOffset + channel];
destination[destinationOffset + index] = ${result};`,
      settings.activation === 'gelu' ? DEPTH_GELU_WGSL : undefined,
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
      {capture: true}
    );
    const attention = activation(`${stage}-attention`, tokenCount * embeddingWidth);
    kernel(
      attention.name,
      {
        ...getDepthAttentionKernel(tokenCount, embeddingWidth, headCount),
        invocationCount: tokenCount * headCount * TESSERA_NANO_ATTENTION_WORKGROUP_SIZE,
        workgroupSize: TESSERA_NANO_ATTENTION_WORKGROUP_SIZE,
        cooperative: true
      },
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
      {residual: tokens, gain: `${prefix}.ls1.gamma`}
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
      {residual, gain: `${prefix}.ls2.gamma`, capture: true}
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
    settings: {resize?: boolean; rectify?: boolean; capture?: boolean} = {}
  ) => {
    const factor = settings.resize ? 2 : 1;
    const destination = tensor(
      stage,
      {width: source.width * factor, height: source.height * factor},
      channels
    );
    kernel(
      stage,
      getImageGeometryConvolutionKernel(
        source,
        destination,
        size,
        Boolean(settings.resize),
        Boolean(settings.rectify)
      ),
      [
        read('source', source.data),
        read('weights', `${prefix}.weight`),
        read('bias', `${prefix}.bias`),
        write('destination', destination.data)
      ],
      settings.capture ? destination.data : undefined
    );
    return destination;
  };
  const transpose = (stage: string, prefix: string, source: ImageTensor, channels: number) => {
    const destination = tensor(
      stage,
      {width: source.width * 2, height: source.height * 2},
      channels
    );
    elementwise(
      destination.data,
      [
        read('source', source.data),
        read('weights', `${prefix}.weight`),
        read('bias', `${prefix}.bias`)
      ],
      getImageGeometryTransposeBody(source, channels)
    );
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
  const decode = (name: string, inputs: readonly ImageTensor[]) => {
    let previous: ImageTensor | undefined;
    const outputs: ImageTensor[] = [];
    for (const [level, input] of inputs.entries()) {
      const channels = decoderWidths[level];
      const stage = `${name}-level-${level}`;
      let current = convolution(
        `${stage}-project`,
        `${name}.input_blocks.${level}`,
        input,
        channels,
        1
      );
      if (previous) current = {...current, data: add(`${stage}-fuse`, current.data, previous.data)};
      if (level >= 1 && level <= 3) {
        const residual = `${name}.res_blocks.${level}.0.layers`;
        const first = convolution(`${stage}-residual-0`, `${residual}.2`, current, channels, 3, {
          rectify: true
        });
        const second = convolution(`${stage}-residual-1`, `${residual}.5`, first, channels, 3, {
          rectify: true
        });
        current = {...current, data: add(`${stage}-output`, current.data, second.data, true)};
      }
      outputs.push(current);
      if (level < 4) {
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
  const heads = IMAGE_GEOMETRY_HEADS.map(name => {
    const decoded = decode(name, neck)[4];
    const channels = name === 'mask_head' ? 1 : 3;
    const logits = convolution(`${name}-logits`, `${name}.output_blocks.4`, decoded, channels, 1, {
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
  });
  const [pointLogits, normalLogits, maskLogits] = heads;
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
  kernel(
    camera.name,
    getImageGeometryCameraKernel(width, height, maximumIterations),
    [read('points', points.data), read('imageFlags', imageFlags), write('destination', camera)],
    camera
  );

  // Split geometry and normals publication to fit the minimum eight storage bindings.
  const availability = activation('availability', pixelCount, 'uint32');
  kernel('publish-points', getImageGeometryPointPublicationKernel(width, height), [
    read('points', points.data),
    read('normalLogits', normalLogits.data),
    read('camera', camera),
    read('scale', scale),
    read('imageFlags', imageFlags),
    write('pointMap', 'pointMap'),
    write('depth', 'depth'),
    write('availability', availability)
  ]);
  kernel('publish-normals', getImageGeometryNormalPublicationKernel(pixelCount), [
    read('source', normalLogits.data),
    read('availability', availability),
    write('normals', 'normals'),
    write('validity', 'validity'),
    atomic('flags', outputFlags)
  ]);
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
  return {steps, tokenCount};
}
