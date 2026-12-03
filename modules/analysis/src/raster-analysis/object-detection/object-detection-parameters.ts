// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {normalizeCRSIdentifier, parseWKTCRS} from '@math.gl/geospatial/crs';
import type {GPUSpatialFrame} from '../../analysis-core/contracts/spatial-context';
import {getKnownGPUSpatialFrameUnit} from '../../analysis-core/contracts/spatial-frame';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  planImageDenseFeaturesWeights,
  resolveImageDenseFeaturesModel,
  type ImageDenseFeaturesWeightLayout
} from '../image-dense-features/image-dense-features-parameters';
import {validateSpectralPoissonPlanarCRS} from '../spectral-poisson/spectral-poisson-parameters';

export const IMAGE_OBJECT_DETECTION_ID = 'image-object-detection';
export const IMAGE_OBJECT_DETECTION_PARAMETER_LENGTH = 7;
export const IMAGE_OBJECT_DETECTION_WEIGHT_ALIGNMENT = 256;
export const IMAGE_OBJECT_DETECTION_DEFAULT_SHARD_BYTES = 32 * 1024 * 1024;
// Bound the per-query class reduction and final query/class sort.
export const IMAGE_OBJECT_DETECTION_MAXIMUM_CLASS_COUNT = 256;
export const IMAGE_OBJECT_DETECTION_DEFAULT_CLASS_COUNT = 91;
export const IMAGE_OBJECT_DETECTION_DEFAULT_SCORE_THRESHOLD = 0.5;

export type ImageObjectDetectionModel = 'nano' | 'small';

export type ImageObjectDetectionWeightLayout = ImageDenseFeaturesWeightLayout;

export type ImageObjectDetectionTopology = Readonly<{
  inputSize: number;
  patchSize: number;
  backboneWidth: number;
  backboneHeads: number;
  featureStages: readonly number[];
  globalBlocks: readonly number[];
  hiddenWidth: number;
  selfAttentionHeads: number;
  crossAttentionHeads: number;
  decoderLayers: number;
  feedForwardWidth: number;
  queryCount: number;
}>;

const COMMON_TOPOLOGY = {
  patchSize: 16,
  backboneWidth: 384,
  backboneHeads: 6,
  featureStages: [3, 6, 9, 12],
  // Zero-based attention blocks. Feature stages are one-based, as in RF-DETR.
  globalBlocks: [3, 6, 9],
  hiddenWidth: 256,
  selfAttentionHeads: 8,
  crossAttentionHeads: 16,
  feedForwardWidth: 2048,
  queryCount: 300
} as const;

export function resolveImageObjectDetectionModel(
  id: string,
  model: ImageObjectDetectionModel
): ImageObjectDetectionTopology {
  validateRequirement(id, model === 'nano' || model === 'small', "model must be 'nano' or 'small'");
  return model === 'nano'
    ? {...COMMON_TOPOLOGY, inputSize: 384, decoderLayers: 2}
    : {...COMMON_TOPOLOGY, inputSize: 512, decoderLayers: 3};
}

export function getObjectDetectionSelfAttentionShape(topology: ImageObjectDetectionTopology) {
  const {queryCount, selfAttentionHeads, hiddenWidth} = topology;
  return {
    batchSize: 1,
    headCount: selfAttentionHeads,
    queryCount,
    keyCount: queryCount,
    queryWidth: hiddenWidth / selfAttentionHeads,
    valueWidth: hiddenWidth / selfAttentionHeads
  };
}

export function getObjectDetectionBackboneModel(
  id: string,
  topology: ImageObjectDetectionTopology
) {
  return resolveImageDenseFeaturesModel(id, {
    variant: 'dinov2',
    patchSize: topology.patchSize,
    embeddingWidth: topology.backboneWidth,
    headCount: topology.backboneHeads,
    blockCount: topology.featureStages[topology.featureStages.length - 1],
    registerCount: 0,
    positionGridSize: topology.inputSize / topology.patchSize
  });
}

/** Canonical float32 shapes and offsets. Dense kernels are [input, output]; 3x3 kernels are OIHW. */
export function getImageObjectDetectionWeightLayout(
  options: {
    model?: ImageObjectDetectionModel;
    classCount?: number;
    maximumBufferBytes?: number;
  } = {}
): ImageObjectDetectionWeightLayout {
  const {
    model = 'nano',
    classCount = IMAGE_OBJECT_DETECTION_DEFAULT_CLASS_COUNT,
    maximumBufferBytes = IMAGE_OBJECT_DETECTION_DEFAULT_SHARD_BYTES
  } = captureConstructionFields(options, ['model', 'classCount', 'maximumBufferBytes']);
  const id = IMAGE_OBJECT_DETECTION_ID;
  return planImageObjectDetectionWeights(
    id,
    resolveImageObjectDetectionModel(id, model),
    classCount,
    maximumBufferBytes
  ).layout;
}

export function planImageObjectDetectionWeights(
  id: string,
  topology: ImageObjectDetectionTopology,
  classCount: number,
  maximumBufferBytes: number
) {
  validateCapacity(id, 'classCount', classCount, 1, IMAGE_OBJECT_DETECTION_MAXIMUM_CLASS_COUNT);
  validateCapacity(id, 'weights.maximumBufferBytes', maximumBufferBytes, 4, 0xffffffff);
  const backboneModel = getObjectDetectionBackboneModel(id, topology);
  const backboneLayout = planImageDenseFeaturesWeights(id, backboneModel, maximumBufferBytes);
  const bufferLengths = [...backboneLayout.bufferLengths, 0];
  const tensors: Record<string, ImageObjectDetectionWeightLayout['tensors'][string]> =
    Object.fromEntries(
      Object.entries(backboneLayout.tensors).map(([name, tensor]) => [`backbone.${name}`, tensor])
    );
  const append = (name: string, ...shape: number[]) => {
    const length = shape.reduce((product, axis) => product * axis, 1);
    validateMaximumCount(id, `weights.${name} bytes`, length * 4, maximumBufferBytes);
    const alignment = IMAGE_OBJECT_DETECTION_WEIGHT_ALIGNMENT / 4;
    let buffer = bufferLengths.length - 1;
    let offset = Math.ceil(bufferLengths[buffer] / alignment) * alignment;
    if ((offset + length) * 4 > maximumBufferBytes) {
      buffer = bufferLengths.push(0) - 1;
      offset = 0;
    }
    tensors[name] = {buffer, offset, shape};
    bufferLengths[buffer] = offset + length;
  };
  const linear = (name: string, inputWidth: number, outputWidth: number) => {
    append(`${name}.weight`, inputWidth, outputWidth);
    append(`${name}.bias`, outputWidth);
  };
  const norm = (name: string, width: number) => {
    append(`${name}.weight`, width);
    append(`${name}.bias`, width);
  };
  const {
    backboneWidth,
    featureStages,
    hiddenWidth,
    crossAttentionHeads,
    feedForwardWidth,
    queryCount
  } = topology;
  const projectorWidth = hiddenWidth / 2;
  append('projector.cv1.conv.weight', backboneWidth * featureStages.length, hiddenWidth);
  norm('projector.cv1.bn', hiddenWidth);
  for (let block = 0; block < 3; block++) {
    for (const branch of ['cv1', 'cv2']) {
      const name = `projector.m.${block}.${branch}`;
      append(`${name}.conv.weight`, projectorWidth, projectorWidth, 3, 3);
      norm(`${name}.bn`, projectorWidth);
    }
  }
  append('projector.cv2.conv.weight', 5 * projectorWidth, hiddenWidth);
  norm('projector.cv2.bn', hiddenWidth);
  norm('projector.norm', hiddenWidth);
  linear('transformer.enc_output.0', hiddenWidth, hiddenWidth);
  norm('transformer.enc_output_norm.0', hiddenWidth);
  linear('transformer.enc_out_class_embed.0', hiddenWidth, classCount);
  const boxHead = (name: string) => {
    linear(`${name}.layers.0`, hiddenWidth, hiddenWidth);
    linear(`${name}.layers.1`, hiddenWidth, hiddenWidth);
    linear(`${name}.layers.2`, hiddenWidth, 4);
  };
  boxHead('transformer.enc_out_bbox_embed.0');
  append('query_feat.weight', queryCount, hiddenWidth);
  append('refpoint_embed.weight', queryCount, 4);
  linear('transformer.decoder.ref_point_head.layers.0', 2 * hiddenWidth, hiddenWidth);
  linear('transformer.decoder.ref_point_head.layers.1', hiddenWidth, hiddenWidth);
  for (let layer = 0; layer < topology.decoderLayers; layer++) {
    const name = `transformer.decoder.layers.${layer}`;
    for (const projection of ['query', 'key', 'value']) {
      linear(`${name}.self_attn.${projection}`, hiddenWidth, hiddenWidth);
    }
    linear(`${name}.self_attn.out_proj`, hiddenWidth, hiddenWidth);
    norm(`${name}.norm1`, hiddenWidth);
    linear(`${name}.cross_attn.value_proj`, hiddenWidth, hiddenWidth);
    linear(`${name}.cross_attn.sampling_offsets`, hiddenWidth, crossAttentionHeads * 4);
    linear(`${name}.cross_attn.attention_weights`, hiddenWidth, crossAttentionHeads * 2);
    linear(`${name}.cross_attn.output_proj`, hiddenWidth, hiddenWidth);
    norm(`${name}.norm2`, hiddenWidth);
    linear(`${name}.linear1`, hiddenWidth, feedForwardWidth);
    linear(`${name}.linear2`, feedForwardWidth, hiddenWidth);
    norm(`${name}.norm3`, hiddenWidth);
  }
  norm('transformer.decoder.norm', hiddenWidth);
  linear('class_embed', hiddenWidth, classCount);
  boxHead('bbox_embed');
  return {layout: {maximumBufferBytes, bufferLengths, tensors}, backboneLayout, backboneModel};
}

type DetectionGrid = Pick<
  GPURasterMetadata,
  'width' | 'height' | 'affine' | 'pixelInterpretation' | 'coordinateReferenceSystem'
>;

export function validateImageObjectDetectionCRS(
  id: string,
  metadata: DetectionGrid['coordinateReferenceSystem'],
  frame?: GPUSpatialFrame
): void {
  validateSpectralPoissonPlanarCRS(id, metadata);
  const frameIdentifier = frame?.crs === undefined ? undefined : normalizeCRSIdentifier(frame.crs);
  validateRequirement(
    id,
    frame?.unit?.degreesPerUnit === undefined &&
      (frameIdentifier === undefined ||
        getKnownGPUSpatialFrameUnit(frameIdentifier)?.degreesPerUnit === undefined),
    'spatialContext.frame must identify planar linear coordinates'
  );
  if (!metadata) return;

  const {authority, wellKnownText, projectionJson} = metadata;
  const jsonIdentifier = projectionJson?.['id'] as
    | {authority?: unknown; code?: unknown}
    | undefined;
  const rootIdentifier =
    wellKnownText === undefined
      ? undefined
      : parseWKTCRS(wellKnownText).root.values.find(
          value =>
            value.type === 'node' && (value.keyword === 'ID' || value.keyword === 'AUTHORITY')
        );
  const [wktAuthority, wktCode] = rootIdentifier?.type === 'node' ? rootIdentifier.values : [];
  const identifiers = [
    authority === undefined ? undefined : normalizeCRSIdentifier(authority),
    getDetectionCRSIdentifier(jsonIdentifier?.authority, jsonIdentifier?.code),
    getDetectionCRSIdentifier(
      wktAuthority?.type === 'string' ? wktAuthority.value : undefined,
      wktCode?.type === 'number' || wktCode?.type === 'string' ? wktCode.value : undefined
    )
  ].filter(identifier => identifier !== undefined);
  const [gridIdentifier] = identifiers;
  validateRequirement(
    id,
    identifiers.every(identifier => identifier === gridIdentifier),
    'grid.coordinateReferenceSystem authority identifiers must agree'
  );
  if (frame && gridIdentifier !== undefined) {
    validateRequirement(
      id,
      frame.kind === 'crs' && frameIdentifier === gridIdentifier,
      `grid.coordinateReferenceSystem (${gridIdentifier}) must match spatialContext.frame.crs`
    );
  }
}

function getDetectionCRSIdentifier(authority: unknown, code: unknown): string | undefined {
  return typeof authority === 'string' && (typeof code === 'string' || typeof code === 'number')
    ? normalizeCRSIdentifier(`${authority}:${code}`)
    : undefined;
}

export function validateImageObjectDetectionAffine(
  id: string,
  affine: GPURasterMetadata['affine']
) {
  validateRequirement(
    id,
    Array.isArray(affine) && affine.length === 6,
    'grid.affine must supply six finite float32 coefficients'
  );
  const coefficients = Array.from(affine);
  validateRequirement(
    id,
    coefficients.every(Number.isFinite),
    'grid.affine must supply six finite numeric coefficients'
  );
  const values = coefficients.map(Math.fround);
  validateRequirement(
    id,
    values.every(Number.isFinite),
    'grid.affine must supply six finite float32 coefficients'
  );
  const [columnX, rowX, , columnY, rowY] = values;
  const determinant = Math.fround(Math.fround(columnX * rowY) - Math.fround(rowX * columnY));
  validateRequirement(
    id,
    Number.isFinite(determinant) && determinant !== 0,
    'grid.affine must have a finite nonzero float32 determinant'
  );
  return [values[0], values[1], values[2], values[3], values[4], values[5]] as const;
}

/** Fill a caller-owned float32 GPUParameterBuffer with the frame's threshold and grid affine. */
export function getGPUImageObjectDetectionParameterValues(
  grid: DetectionGrid,
  scoreThreshold = IMAGE_OBJECT_DETECTION_DEFAULT_SCORE_THRESHOLD
): Float32Array {
  const id = IMAGE_OBJECT_DETECTION_ID;
  validateRequirement(
    id,
    Number.isFinite(scoreThreshold) && scoreThreshold >= 0 && scoreThreshold <= 1,
    'scoreThreshold must be finite and in [0, 1]'
  );
  validateRequirement(id, Boolean(grid), 'grid must supply an affine');
  validateImageObjectDetectionCRS(id, grid.coordinateReferenceSystem);
  return Float32Array.of(scoreThreshold, ...validateImageObjectDetectionAffine(id, grid.affine));
}
