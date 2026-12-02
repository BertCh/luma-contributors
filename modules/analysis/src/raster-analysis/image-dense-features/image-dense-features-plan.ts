// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  DEPTH_BICUBIC_WGSL,
  DEPTH_BILINEAR_WGSL,
  DEPTH_GELU_WGSL,
  getDepthAttentionKernel,
  getDepthLayerNormBody
} from '../monocular-depth/monocular-depth-kernels';
import {getDepthElementCount} from '../monocular-depth/monocular-depth-parameters';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {TESSERA_NANO_ATTENTION_WORKGROUP_SIZE} from '../tessera-encoder/tessera-nano-kernels';
import {
  getImageDenseFeaturesAntialiasBody,
  getImageDenseFeaturesProjectionBody,
  getImageDenseFeaturesRotaryTableBody
} from './image-dense-features-kernels';
import type {
  ImageDenseFeaturesWeightLayout,
  ResolvedImageDenseFeaturesModel
} from './image-dense-features-parameters';

export const IMAGE_DENSE_FEATURES_WORKGROUP_SIZE = TESSERA_NANO_ATTENTION_WORKGROUP_SIZE;
export const IMAGE_DENSE_FEATURES_BANDS = ['red', 'green', 'blue'] as const;

type ExternalView =
  | 'red'
  | 'green'
  | 'blue'
  | 'redMask'
  | 'greenMask'
  | 'blueMask'
  | 'initialTokens'
  | 'patchEmbeddings'
  | 'patchValidity'
  | 'pixelEmbeddings'
  | 'pixelValidity'
  | 'complete';
export type ImageDenseFeaturesScratch = {
  name: string;
  length: number;
  format: 'float32' | 'uint32';
};
type Weight = {name: string; buffer: number; offset: number; length: number};
export type ImageDenseFeaturesStorage = ExternalView | Weight | ImageDenseFeaturesScratch;
type Binding = {
  name: string;
  storage: ImageDenseFeaturesStorage;
  access?: 'read_write' | 'atomic';
};
type KernelStep = {
  name: string;
  kernel: {
    invocationCount: number;
    bindings: Binding[];
    body: string;
    declarations?: string;
    cooperative?: boolean;
  };
  capture?: ImageDenseFeaturesScratch;
};
type MatrixStep = {
  name: string;
  matrix: {
    source: ImageDenseFeaturesStorage;
    weights: Weight;
    destination: ImageDenseFeaturesScratch;
    rows: number;
    inner: number;
    columns: number;
  };
};
export type ImageDenseFeaturesStep = KernelStep | MatrixStep;

export function getImageDenseFeaturesStepStorage(step: ImageDenseFeaturesStep) {
  if ('kernel' in step) return step.kernel.bindings.map(binding => binding.storage);
  const {source, weights, destination} = step.matrix;
  return [source, weights, destination];
}

export function createImageDenseFeaturesPlan(options: {
  width: number;
  height: number;
  model: ResolvedImageDenseFeaturesModel;
  layout: ImageDenseFeaturesWeightLayout;
  masks: readonly boolean[];
  initialTokens: boolean;
  pixelEmbeddings: boolean;
  patchValidity: boolean;
  pixelValidity: boolean;
}) {
  const {width, height, model, layout, masks} = options;
  const {
    embeddingWidth,
    headWidth,
    headCount,
    patchSize,
    positionGridSize,
    registerCount,
    variant
  } = model;
  const rotaryMode = variant === 'dinov3';
  const patchColumns = width / patchSize;
  const patchRows = height / patchSize;
  const patchCount = patchColumns * patchRows;
  const prefixTokens = 1 + registerCount;
  const tokenCount = prefixTokens + patchCount;
  const patchElements = 3 * patchSize ** 2;
  const steps: ImageDenseFeaturesStep[] = [];
  const scratch = (
    name: string,
    length: number,
    format: ImageDenseFeaturesScratch['format'] = 'float32'
  ): ImageDenseFeaturesScratch => ({name, length, format});
  const read = (name: string, storage: ImageDenseFeaturesStorage): Binding => ({name, storage});
  const write = (name: string, storage: ImageDenseFeaturesStorage): Binding => ({
    name,
    storage,
    access: 'read_write'
  });
  const weight = (name: string): Weight => {
    const {buffer, offset, shape} = layout.tensors[name];
    return {name, buffer, offset, length: getDepthElementCount(shape)};
  };
  const kernel = (
    name: string,
    description: KernelStep['kernel'],
    capture?: ImageDenseFeaturesScratch
  ) => steps.push({name, kernel: description, capture});
  const writeScratch = (
    destination: ImageDenseFeaturesScratch,
    bindings: Binding[],
    body: string,
    declarations?: string,
    capture = false
  ) =>
    kernel(
      destination.name,
      {
        invocationCount: destination.length,
        bindings: [...bindings, write('destination', destination)],
        body,
        declarations
      },
      capture ? destination : undefined
    );

  const invalid = scratch('invalid-image', 1, 'uint32');
  const invalidAtomic: Binding = {name: 'invalid', storage: invalid, access: 'atomic'};
  kernel('clear-invalid', {
    invocationCount: 1,
    bindings: [write('invalid', invalid)],
    body: 'invalid[invalidOffset] = 0u;'
  });

  const patches = options.initialTokens
    ? undefined
    : scratch('patch-input', patchCount * patchElements);
  if (patches)
    writeScratch(
      patches,
      [
        ...IMAGE_DENSE_FEATURES_BANDS.map(name => read(name, name)),
        ...IMAGE_DENSE_FEATURES_BANDS.flatMap((name, channel) =>
          masks[channel] ? [read(`${name}Mask`, `${name}Mask`)] : []
        ),
        invalidAtomic
      ],
      /* wgsl */ `
let patchIndex = index / ${patchElements}u;
let component = index % ${patchElements}u;
let channel = component / ${patchSize ** 2}u;
let column = (patchIndex % ${patchColumns}u) * ${patchSize}u + component % ${patchSize}u;
let row = (patchIndex / ${patchColumns}u) * ${patchSize}u + (component / ${patchSize}u) % ${patchSize}u;
let pixel = row * ${width}u + column;
var sample = 0.0;
var present = true;
switch channel {
  ${IMAGE_DENSE_FEATURES_BANDS.map(
    (name, channel) => `case ${channel}u: {
    sample = ${name}[${name}Offset + pixel];
    ${masks[channel] ? `present = ${name}Mask[${name}MaskOffset + pixel] != 0u;` : ''}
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
      RASTER_FINITE_WGSL,
      true
    );

  const rotary = rotaryMode ? scratch('rotary-table', patchCount * headWidth) : undefined;
  if (rotary)
    writeScratch(
      rotary,
      [],
      getImageDenseFeaturesRotaryTableBody(patchColumns, patchRows, headWidth),
      undefined,
      true
    );

  const project = (
    name: string,
    layer: string,
    source: ImageDenseFeaturesScratch,
    rows: number,
    epilogue?: {
      gelu?: boolean;
      rotary?: ImageDenseFeaturesScratch;
      residual?: {source: ImageDenseFeaturesStorage; scale: string};
    }
  ) => {
    const [inner, columns] = layout.tensors[`${layer}.weight`].shape;
    const matrix = scratch(`${name}-matrix`, rows * columns);
    const destination = scratch(name, rows * columns);
    steps.push({
      name: matrix.name,
      matrix: {
        source,
        weights: weight(`${layer}.weight`),
        destination: matrix,
        rows,
        inner,
        columns
      }
    });
    const bindings = [read('source', matrix), read('bias', weight(`${layer}.bias`))];
    if (epilogue?.rotary) {
      bindings.push(read('rotary', epilogue.rotary));
      writeScratch(
        destination,
        bindings,
        getImageDenseFeaturesProjectionBody(model),
        undefined,
        true
      );
      return destination;
    }
    if (epilogue?.residual)
      bindings.push(
        read('residual', epilogue.residual.source),
        read('gain', weight(epilogue.residual.scale))
      );
    const value = epilogue?.gelu
      ? 'gelu(value)'
      : epilogue?.residual
        ? 'residual[residualOffset + index] + gain[gainOffset + channel] * value'
        : 'value';
    writeScratch(
      destination,
      bindings,
      /* wgsl */ `
let channel = index % ${columns}u;
let value = source[sourceOffset + index] + bias[biasOffset + channel];
destination[destinationOffset + index] = ${value};
`,
      epilogue?.gelu ? DEPTH_GELU_WGSL : undefined,
      true
    );
    return destination;
  };

  let hidden: ImageDenseFeaturesStorage = 'initialTokens';
  if (patches) {
    const embedded = project('patch-embedding', 'patch_embed.proj', patches, patchCount);
    const tokens = scratch('tokens', tokenCount * embeddingWidth);
    const resizePosition =
      !rotaryMode && (patchColumns !== positionGridSize || patchRows !== positionGridSize);
    const antialias = resizePosition && model.positionInterpolation === 'antialiased';
    let positionTable: ImageDenseFeaturesScratch | undefined;
    if (antialias) {
      const horizontal = scratch(
        'position-columns',
        positionGridSize * patchColumns * embeddingWidth
      );
      positionTable = scratch('position-rows', patchCount * embeddingWidth);
      writeScratch(
        horizontal,
        [read('source', weight('pos_embed'))],
        getImageDenseFeaturesAntialiasBody(
          positionGridSize,
          patchColumns,
          embeddingWidth,
          'columns',
          true
        )
      );
      writeScratch(
        positionTable,
        [read('source', horizontal)],
        getImageDenseFeaturesAntialiasBody(
          positionGridSize,
          patchRows,
          embeddingWidth,
          'rows',
          false,
          patchColumns
        )
      );
    }
    const interpolationOffset = model.positionInterpolation === 'legacy' ? '0.1' : '0.0';
    const positionBody = antialias
      ? `let position = positions[positionsOffset + patchIndex * ${embeddingWidth}u + channel];`
      : resizePosition
        ? /* wgsl */ `
let inverseScale = vec2f(${positionGridSize}.0 / (${patchColumns}.0 + ${interpolationOffset}),
  ${positionGridSize}.0 / (${patchRows}.0 + ${interpolationOffset}));
let coordinate = (vec2f(f32(patchIndex % ${patchColumns}u), f32(patchIndex / ${patchColumns}u)) + vec2f(0.5)) *
  inverseScale - vec2f(0.5);
let position = sampleBicubic(coordinate, vec2u(${positionGridSize}u), ${embeddingWidth}u, channel, sourceOffset + ${embeddingWidth}u);
`
        : /* wgsl */ `
let position = ${rotaryMode ? '0.0' : `source[sourceOffset + (patchIndex + 1u) * ${embeddingWidth}u + channel]`};
`;
    writeScratch(
      tokens,
      [
        read('embedding', embedded),
        read('classToken', weight('cls_token')),
        ...(registerCount ? [read('registers', weight('register_tokens'))] : []),
        ...(!rotaryMode ? [read('source', weight('pos_embed'))] : []),
        ...(positionTable ? [read('positions', positionTable)] : [])
      ],
      /* wgsl */ `
let token = index / ${embeddingWidth}u;
let channel = index % ${embeddingWidth}u;
if (token == 0u) {
  destination[destinationOffset + index] = classToken[classTokenOffset + channel]${rotaryMode ? '' : ' + source[sourceOffset + channel]'};
  return;
}
${
  registerCount
    ? `
if (token < ${prefixTokens}u) {
  destination[destinationOffset + index] = registers[registersOffset + index - ${embeddingWidth}u];
  return;
}`
    : ''
}
let patchIndex = token - ${prefixTokens}u;
${positionBody}
destination[destinationOffset + index] = embedding[embeddingOffset + patchIndex * ${embeddingWidth}u + channel] + position;
`,
      resizePosition && !antialias ? DEPTH_BICUBIC_WGSL : undefined,
      true
    );

    hidden = tokens;
  }

  const normalize = (
    name: string,
    layer: string,
    source: ImageDenseFeaturesStorage,
    firstRow = 0
  ) => {
    const rows = tokenCount - firstRow;
    const destination = scratch(name, rows * embeddingWidth);
    const depthNormBody = getDepthLayerNormBody(embeddingWidth, firstRow);
    // Depth Anything uses epsilon 1e-6. The ViT-S/16 DINOv3 preset uses epsilon 1e-5.
    const body = rotaryMode ? depthNormBody.replace('sqrt(1e-6)', 'sqrt(1e-5)') : depthNormBody;
    kernel(
      name,
      {
        invocationCount: rows,
        bindings: [
          read('source', source),
          read('gain', weight(`${layer}.weight`)),
          read('shift', weight(`${layer}.bias`)),
          write('destination', destination)
        ],
        body
      },
      destination
    );
    return destination;
  };

  const attention = getDepthAttentionKernel(tokenCount, embeddingWidth, headCount);
  for (let block = 0; block < model.blockCount; block++) {
    const layer = `blocks.${block}`;
    const stage = `block-${block}`;
    const normalized = normalize(`${stage}-norm1`, `${layer}.norm1`, hidden);
    const projections = project(
      `${stage}-projections`,
      `${layer}.attn.qkv`,
      normalized,
      tokenCount,
      {rotary}
    );
    const attended = scratch(`${stage}-attention`, tokenCount * embeddingWidth);
    kernel(
      attended.name,
      {
        invocationCount: tokenCount * headCount * IMAGE_DENSE_FEATURES_WORKGROUP_SIZE,
        cooperative: true,
        bindings: [read('projections', projections), write('destination', attended)],
        ...attention
      },
      attended
    );
    hidden = project(`${stage}-attention-residual`, `${layer}.attn.proj`, attended, tokenCount, {
      residual: {source: hidden, scale: `${layer}.ls1.gamma`}
    });
    const feedForward = project(
      `${stage}-gelu`,
      `${layer}.mlp.fc1`,
      normalize(`${stage}-norm2`, `${layer}.norm2`, hidden),
      tokenCount,
      {gelu: true}
    );
    hidden = project(stage, `${layer}.mlp.fc2`, feedForward, tokenCount, {
      residual: {source: hidden, scale: `${layer}.ls2.gamma`}
    });
  }

  const patchFeatures = normalize('patch-features', 'norm', hidden, prefixTokens);
  kernel('check-patches', {
    invocationCount: patchFeatures.length,
    bindings: [read('source', patchFeatures), invalidAtomic],
    declarations: RASTER_FINITE_WGSL,
    body: 'if (!finite(source[sourceOffset + index])) { atomicOr(&invalid[invalidOffset], 1u); }'
  });
  if (options.pixelEmbeddings) {
    // The caller's pixel view doubles as the tentative output to avoid pixel-sized scratch.
    kernel('upsample-pixels', {
      invocationCount: width * height * embeddingWidth,
      bindings: [
        read('source', patchFeatures),
        invalidAtomic,
        write('destination', 'pixelEmbeddings')
      ],
      declarations: DEPTH_BILINEAR_WGSL + RASTER_FINITE_WGSL,
      body: /* wgsl */ `
let featureRow = index / ${embeddingWidth}u;
let pixel = vec2u(featureRow % ${width}u, featureRow / ${width}u);
// Use a doubled lattice so that the first patch centre has coordinate patchSize - 1.
let origin = vec2u(${patchSize - 1}u);
let position = max(2u * pixel, origin) - origin;
let dimensions = vec2u(${patchColumns}u, ${patchRows}u);
let destinationSize = 2u * ${patchSize}u * (dimensions - vec2u(1)) + vec2u(1);
let value = sampleAlignCorners(position, dimensions, destinationSize, ${embeddingWidth}u, index % ${embeddingWidth}u);
if (!finite(value)) { atomicOr(&invalid[invalidOffset], 1u); }
destination[destinationOffset + index] = value;
`
    });
  }

  const publish = (kind: 'patch' | 'pixel', invocationCount: number, publishValidity: boolean) =>
    kernel(`publish-${kind}`, {
      invocationCount,
      bindings: [
        read('invalid', invalid),
        write('destination', `${kind}Embeddings`),
        ...(kind === 'patch' ? [read('source', patchFeatures)] : []),
        ...(publishValidity ? [write('validity', `${kind}Validity`)] : [])
      ],
      declarations: RASTER_FINITE_WGSL,
      body: /* wgsl */ `
let valid = invalid[invalidOffset] == 0u;
${
  kind === 'patch'
    ? `
destination[destinationOffset + index] = select(missing(), source[sourceOffset + index], valid);
`
    : `
if (!valid) { destination[destinationOffset + index] = missing(); }
`
}
${
  publishValidity
    ? `
if (index % ${embeddingWidth}u == 0u) {
  validity[validityOffset + index / ${embeddingWidth}u] = u32(valid);
}`
    : ''
}
`
    });
  publish('patch', patchFeatures.length, options.patchValidity);
  if (options.pixelEmbeddings)
    publish('pixel', width * height * embeddingWidth, options.pixelValidity);
  kernel('publish-status', {
    invocationCount: 1,
    bindings: [read('invalid', invalid), write('complete', 'complete')],
    body: 'complete[completeOffset] = u32(invalid[invalidOffset] == 0u);'
  });
  return steps;
}
