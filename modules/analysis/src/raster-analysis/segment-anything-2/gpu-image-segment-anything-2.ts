// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  validateCapacity,
  validateRequirement,
  validateViewLength,
  type GPUCompletenessStatusPort,
  type GPUSpatialContext
} from '@luma-contributors/analysis/analysis-core';
import {
  captureConstructionFields,
  captureConstructionFieldSubset,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGraphOutputsDisjointFromInputs,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {MobileSAMImageBands} from '../segment-anything/gpu-image-segment-anything';
import type {MobileSAMBindings} from '../segment-anything/mobile-sam-program';
import {planSAM2Decoder} from './sam2-decoder';
import {planSAM2Encoder} from './sam2-encoder';
import {
  getSAM2FeatureSizes,
  getSAM2OutputSizesForModel,
  resolveSAM2Grid,
  SAM2_HIERA_TINY,
  SAM2_ID,
  SAM2_MAXIMUM_POINTS,
  type SAM2Grid
} from './sam2-parameters';
import {getSAM2CommandNodes, preflightSAM2Program, type SAM2Program} from './sam2-program';

type CompleteStatus = Required<Pick<GPUCompletenessStatusPort, 'complete'>>;
export type SAM2Weights = Readonly<Record<string, GraphDataView<'float32'>>>;

export type GPUImageSegmentAnything2EncodeOutput = {
  /** 64 × 64 pixels with 256 interleaved channels. Image mode includes the learned no-memory vector. */
  embedding: GraphDataView<'float32'>;
  /** 256 × 256 × 32, then 128 × 128 × 64. Each feature map is pixel-major with interleaved channels. */
  highResolutionFeatures: readonly [GraphDataView<'float32'>, GraphDataView<'float32'>];
  /** One certifies valid RGB, finite weight groups, completed attention, and finite feature maps. */
  status: CompleteStatus;
};

export type GPUImageSegmentAnything2DecodeOutput = {
  /** Mask-major native 256 × 256 logits, clamped to [-32, 32] for reuse as a mask prompt. */
  lowResolutionLogits: GraphDataView<'float32'>;
  /** Mask-major unclamped logits resized to the original grid, with each plane row-major. */
  maskLogits: GraphDataView<'float32'>;
  /** Sigmoid IoU head predictions in output mask order. */
  iou: GraphDataView<'float32'>;
  /** Raw scalar from the object token. Image logits are independent of its sign. */
  objectScoreLogit: GraphDataView<'float32'>;
  /** One certifies valid prompts, certified finite features, valid weights and projections, and finite predictions. */
  status: CompleteStatus;
};

export type GPUImageSegmentAnything2Output =
  | GPUImageSegmentAnything2EncodeOutput
  | GPUImageSegmentAnything2DecodeOutput;

type SharedProps = {
  id?: string;
  device: Device;
  /** Dimensions of the original raster grid, identical for encoding and decoding. */
  grid: SAM2Grid;
  /** Caller-owned packed checkpoint groups. Every word of each required group must be finite. */
  weights: SAM2Weights;
};

export type GPUImageSegmentAnything2EncodeProps = SharedProps & {
  stage: 'encode';
  /** Defaults to image. Video returns raw features for GPUVideoSegmentAnything2. */
  embeddingMode?: 'image' | 'video';
  /** Three planar float32 RGB buffer bands calibrated to [0, 255]. */
  image: MobileSAMImageBands;
  output: GPUImageSegmentAnything2EncodeOutput;
};

export type GPUImageSegmentAnything2DecodeProps = SharedProps & {
  stage: 'decode';
  /** Pass the complete encoder result, including both skip feature maps and its certificate. */
  features: GPUImageSegmentAnything2EncodeOutput;
  /** Zero-based original-grid coordinates, x right and y down. */
  points?: {
    count: number;
    /** Packed x,y per point. */
    coordinates: GraphDataView<'float32'>;
    /** Zero is a negative prompt and one is a positive prompt. */
    labels: GraphDataView<'uint32'>;
  };
  /** One box in left, top, right, bottom order, in original-grid coordinates. */
  box?: GraphDataView<'float32'>;
  /** Optional 256 × 256 prior mask logits, in row-major order. */
  maskPrompt?: GraphDataView<'float32'>;
  /** Planar Euclidean image-pixel coordinates. */
  spatialContext?: GPUSpatialContext;
  /** Defaults to true for mask tokens 1–3. False requests a single mask. */
  multimask?: boolean;
  /** In single-mask mode, defaults to replacing an unstable token zero with the best of tokens 1–3. */
  dynamicMultimask?: boolean;
  output: GPUImageSegmentAnything2DecodeOutput;
};

export type GPUImageSegmentAnything2Props =
  | GPUImageSegmentAnything2EncodeProps
  | GPUImageSegmentAnything2DecodeProps;

/**
 * Native WebGPU SAM 2.1 Hiera-Tiny in image mode. Encode one RGB image, then reuse its features
 * for one or more point, box and mask prompts. All external views and checkpoint buffers are
 * caller-owned. Encode and decode publish NaNs and complete=0 if their input or result is invalid.
 * Decoder query and key projection components must be finite with absolute value at most 1e18.
 *
 * Compile-time: stage, device, grid, view topology, point count, prompt presence, embedding mode, output mode and
 * coordinate model. Per-frame: the contents of all bound views. Raster rows are consumed in the
 * input grid's order. Geometry prompts use zero-based image pixels, independent of world CRS.
 */
export class GPUImageSegmentAnything2 implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly device: Device;
  private readonly stage: GPUImageSegmentAnything2Props['stage'];
  private readonly program: SAM2Program;
  private readonly bindings: MobileSAMBindings;

  constructor(props: GPUImageSegmentAnything2Props) {
    const {
      id = SAM2_ID,
      device,
      grid: inputGrid,
      stage,
      weights
    } = captureConstructionFields(props, ['id', 'device', 'grid', 'stage', 'weights']);
    validateRequirement(
      id,
      stage === 'encode' || stage === 'decode',
      "stage must be 'encode' or 'decode'"
    );
    const grid = resolveSAM2Grid(id, inputGrid);
    const {inputs, outputs, program} =
      stage === 'encode'
        ? resolveEncoder(id, props as GPUImageSegmentAnything2EncodeProps, grid)
        : resolveDecoder(id, props as GPUImageSegmentAnything2DecodeProps, grid);
    validateRequirement(id, Boolean(weights), 'weights must supply the required packed groups');
    const groups = captureConstructionFieldSubset(weights, [...program.weightGroups.keys()]);
    for (const [group, tensor] of program.weightGroups) {
      inputs[tensor.name] = checkView(id, tensor.name, groups[group], 'float32', tensor.length);
    }
    validateDisjointWritableViews(id, outputs);
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    const bindings = {...inputs, ...outputs};
    preflightSAM2Program(id, device, program, bindings);
    this.id = id;
    this.device = device;
    this.stage = stage;
    this.program = program;
    this.bindings = bindings;
    this.estimatedCommandNodeCount = program.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return getSAM2CommandNodes(
      graph,
      `${this.id}-${this.stage}`,
      this.device,
      this.program,
      this.bindings
    );
  }
}

export function checkView<Format extends 'float32' | 'uint32'>(
  id: string,
  name: string,
  view: GraphDataView<Format> | undefined,
  format: Format,
  length: number
): GraphDataView<Format> {
  validateRequirement(
    id,
    view != null,
    `${name} must be a packed ${format} view with ${length} rows`
  );
  validateSinglePackedView(view!, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view!, length);
  validateRequirement(
    id,
    (view!.buffer.usage & Buffer.STORAGE) !== 0,
    `${name} buffer must have STORAGE usage`
  );
  return view!;
}

function checkStatus(id: string, name: string, status: CompleteStatus) {
  validateRequirement(
    id,
    Boolean(status) && typeof status === 'object',
    `${name} must supply complete`
  );
  const {complete} = captureWritableStatusFields(id, status, ['complete'], name);
  return checkView(id, `${name}.complete`, complete, 'uint32', 1);
}

export function resolveFeatureViews(
  id: string,
  name: string,
  features: GPUImageSegmentAnything2EncodeOutput
): MobileSAMBindings {
  validateRequirement(
    id,
    Boolean(features) && typeof features === 'object',
    `${name} must supply embedding, highResolutionFeatures and status.complete`
  );
  const {embedding, highResolutionFeatures, status} = captureConstructionFields(features, [
    'embedding',
    'highResolutionFeatures',
    'status'
  ]);
  validateRequirement(
    id,
    Array.isArray(highResolutionFeatures) && highResolutionFeatures.length === 2,
    `${name}.highResolutionFeatures must contain exactly two feature maps`
  );
  const sizes = getSAM2FeatureSizes(SAM2_HIERA_TINY);
  return {
    [`${name}.embedding`]: checkView(
      id,
      `${name}.embedding`,
      embedding,
      'float32',
      sizes.embedding
    ),
    [`${name}.highResolutionFeatures[0]`]: checkView(
      id,
      `${name}.highResolutionFeatures[0]`,
      highResolutionFeatures[0],
      'float32',
      sizes.highResolutionFeatures[0]
    ),
    [`${name}.highResolutionFeatures[1]`]: checkView(
      id,
      `${name}.highResolutionFeatures[1]`,
      highResolutionFeatures[1],
      'float32',
      sizes.highResolutionFeatures[1]
    ),
    [`${name}.status.complete`]: checkStatus(id, `${name}.status`, status)
  };
}

function resolveEncoder(id: string, props: GPUImageSegmentAnything2EncodeProps, grid: SAM2Grid) {
  const {
    image,
    output,
    embeddingMode = 'image'
  } = captureConstructionFields(props, ['image', 'output', 'embeddingMode']);
  validateRequirement(
    id,
    embeddingMode === 'image' || embeddingMode === 'video',
    "embeddingMode must be 'image' or 'video'"
  );
  validateRequirement(
    id,
    Array.isArray(image) && image.length === 3,
    'image must contain three planar RGB bands'
  );
  const inputs: MobileSAMBindings = {};
  const pixelCount = grid.width * grid.height;
  const masks = ['red', 'green', 'blue'].map((color, channel) => {
    const path = `image[${channel}]`;
    const band = image[channel];
    validateRequirement(id, Boolean(band), `${path} must be a float32 buffer band`);
    const {format, storage, validity, noDataValue, scale, offset} = captureConstructionFields(
      band,
      ['format', 'storage', 'validity', 'noDataValue', 'scale', 'offset']
    );
    validateRequirement(
      id,
      format === 'float32' && storage?.kind === 'buffer',
      `${path} must be a float32 buffer band`
    );
    validateRequirement(
      id,
      noDataValue === undefined,
      `${path}.noDataValue must be undefined; supply validity`
    );
    validateRequirement(
      id,
      (scale === undefined || scale === 1) && (offset === undefined || offset === 0),
      `${path}.scale and offset must be 1 and 0; supply calibrated RGB samples`
    );
    inputs[color] = checkView(id, `${path}.storage.values`, storage.values, 'float32', pixelCount);
    if (validity !== undefined) {
      inputs[`${color}Mask`] = checkView(id, `${path}.validity`, validity, 'uint32', pixelCount);
    }
    return validity !== undefined;
  });
  const outputs = resolveFeatureViews(id, 'output', output);
  return {inputs, outputs, program: planSAM2Encoder(SAM2_HIERA_TINY, grid, masks, embeddingMode)};
}

function resolveDecoder(id: string, props: GPUImageSegmentAnything2DecodeProps, grid: SAM2Grid) {
  const {
    features,
    points,
    box,
    maskPrompt,
    multimask = true,
    dynamicMultimask = true,
    output,
    spatialContext
  } = captureConstructionFields(props, [
    'features',
    'points',
    'box',
    'maskPrompt',
    'multimask',
    'dynamicMultimask',
    'output',
    'spatialContext'
  ]);
  resolveGPUSpatialContext(id, spatialContext);
  validateRequirement(id, typeof multimask === 'boolean', 'multimask must be a boolean');
  validateRequirement(
    id,
    typeof dynamicMultimask === 'boolean',
    'dynamicMultimask must be a boolean'
  );
  validateRequirement(id, points !== null, 'points must supply count, coordinates and labels');
  validateRequirement(
    id,
    points !== undefined || box !== undefined || maskPrompt !== undefined,
    'points, box or maskPrompt must supply at least one prompt'
  );
  const inputs = resolveFeatureViews(id, 'features', features);
  const prompt = resolveSAM2PromptViews(id, {points, box, maskPrompt}, inputs);
  const outputs = resolveSAM2DecodeOutputViews(id, output, grid, multimask);
  return {
    inputs,
    outputs,
    program: planSAM2Decoder(SAM2_HIERA_TINY, grid, {...prompt, multimask, dynamicMultimask})
  };
}

export function resolveSAM2PromptViews(
  id: string,
  {
    points,
    box,
    maskPrompt
  }: Pick<GPUImageSegmentAnything2DecodeProps, 'points' | 'box' | 'maskPrompt'>,
  inputs: MobileSAMBindings
) {
  let pointCount = 0;
  if (points !== undefined) {
    const {count, coordinates, labels} = captureConstructionFields(points, [
      'count',
      'coordinates',
      'labels'
    ]);
    validateCapacity(id, 'points.count', count, 1, SAM2_MAXIMUM_POINTS);
    pointCount = count;
    inputs['points.coordinates'] = checkView(
      id,
      'points.coordinates',
      coordinates,
      'float32',
      pointCount * 2
    );
    inputs['points.labels'] = checkView(id, 'points.labels', labels, 'uint32', pointCount);
  }
  if (box !== undefined) inputs['box'] = checkView(id, 'box', box, 'float32', 4);
  if (maskPrompt !== undefined) {
    inputs['maskPrompt'] = checkView(
      id,
      'maskPrompt',
      maskPrompt,
      'float32',
      (SAM2_HIERA_TINY.imageSize / 4) ** 2
    );
  }
  return {pointCount, hasBox: box !== undefined, hasMask: maskPrompt !== undefined};
}

export function resolveSAM2DecodeOutputViews(
  id: string,
  output: GPUImageSegmentAnything2DecodeOutput,
  grid: SAM2Grid,
  multimask: boolean
) {
  validateRequirement(
    id,
    Boolean(output),
    'output must supply logits, iou, objectScoreLogit and status.complete'
  );
  const {lowResolutionLogits, maskLogits, iou, objectScoreLogit, status} =
    captureConstructionFields(output, [
      'lowResolutionLogits',
      'maskLogits',
      'iou',
      'objectScoreLogit',
      'status'
    ]);
  const sizes = getSAM2OutputSizesForModel(grid, multimask, SAM2_HIERA_TINY);
  return {
    'output.lowResolutionLogits': checkView(
      id,
      'output.lowResolutionLogits',
      lowResolutionLogits,
      'float32',
      sizes.lowResolutionLogits
    ),
    'output.maskLogits': checkView(
      id,
      'output.maskLogits',
      maskLogits,
      'float32',
      sizes.maskLogits
    ),
    'output.iou': checkView(id, 'output.iou', iou, 'float32', sizes.iou),
    'output.objectScoreLogit': checkView(
      id,
      'output.objectScoreLogit',
      objectScoreLogit,
      'float32',
      sizes.objectScoreLogit
    ),
    'output.status.complete': checkStatus(id, 'output.status', status)
  };
}
