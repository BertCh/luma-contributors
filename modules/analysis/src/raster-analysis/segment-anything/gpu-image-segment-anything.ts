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
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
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
  captureConstructionFieldSubset
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGraphOutputsDisjointFromInputs,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {planMobileSAMDecoder} from './mobile-sam-decoder';
import {planMobileSAMEncoder} from './mobile-sam-encoder';
import {
  captureMobileSAMConfiguration,
  getMobileSAMOutputSizesForModel,
  MOBILE_SAM_ID,
  MOBILE_SAM_MAXIMUM_POINTS,
  resolveMobileSAMGrid,
  type MobileSAMConfiguration
} from './mobile-sam-parameters';
import {
  getMobileSAMCommandNodes,
  preflightMobileSAMProgram,
  type MobileSAMBindings,
  type MobileSAMProgram
} from './mobile-sam-program';

export type MobileSAMImageBands = readonly [
  GPURasterBufferBand<'float32'>,
  GPURasterBufferBand<'float32'>,
  GPURasterBufferBand<'float32'>
];
export type MobileSAMWeights = Readonly<Record<string, GraphDataView<'float32'>>>;
type CompleteStatus = Required<Pick<GPUCompletenessStatusPort, 'complete'>>;

export type GPUImageSegmentAnythingEncodeOutput = {
  /** Packed embedding, row-major pixels with interleaved embedding channels. */
  embedding: GraphDataView<'float32'>;
  /** A finite embedding produced from entirely valid RGB samples. */
  status: CompleteStatus;
};
export type GPUImageSegmentAnythingDecodeOutput = {
  /** Unthresholded native logits, mask-major and then row-major on the low-resolution square. */
  lowResolutionLogits: GraphDataView<'float32'>;
  /** Unthresholded mask-major, row-major logits on the original input grid. */
  maskLogits: GraphDataView<'float32'>;
  /** IoU head predictions, in the same order as masks. */
  iou: GraphDataView<'float32'>;
  /** Optional row-major decoder input tokens: IoU, four masks, then sparse prompts. */
  promptEmbedding?: GraphDataView<'float32'>;
  /** Finite native logits and IoU scores from a valid embedding and valid prompts. */
  status: CompleteStatus;
};

export type GPUImageSegmentAnythingOutput =
  | GPUImageSegmentAnythingEncodeOutput
  | GPUImageSegmentAnythingDecodeOutput;

type SharedProps = {
  id?: string;
  device: Device;
  grid: Pick<GPURasterMetadata, 'width' | 'height'>;
  configuration?: MobileSAMConfiguration;
  weights: MobileSAMWeights;
};
export type GPUImageSegmentAnythingEncodeProps = SharedProps & {
  stage: 'encode';
  /** Three planar float32 RGB bands in [0, 255], rounded to bytes with half ties upward. */
  image: MobileSAMImageBands;
  output: GPUImageSegmentAnythingEncodeOutput;
};

export type GPUImageSegmentAnythingDecodeProps = SharedProps & {
  stage: 'decode';
  embedding: GraphDataView<'float32'>;
  /** Supply the encoder's completeness certificate when chaining stages. */
  inputStatus?: CompleteStatus;
  /** Coordinates are packed x,y pairs in zero-based original image pixels. */
  points?: {
    count: number;
    coordinates: GraphDataView<'float32'>;
    /** Zero for a negative point, one for a positive point. */
    labels: GraphDataView<'uint32'>;
  };
  /** One box, packed left, top, right, bottom in original image pixels. */
  box?: GraphDataView<'float32'>;
  /** Planar Euclidean coordinates on the image grid. */
  spatialContext?: GPUSpatialContext;
  /** False selects mask token zero. True selects tokens one through three in model order. */
  multimask?: boolean;
  output: GPUImageSegmentAnythingDecodeOutput;
};
export type GPUImageSegmentAnythingProps =
  | GPUImageSegmentAnythingEncodeProps
  | GPUImageSegmentAnythingDecodeProps;

/**
 * Native WebGPU MobileSAM inference. Encode RGB imagery once and reuse its embedding for each
 * point and/or box prompt set. The caller owns all input, output, and model-weight buffers.
 *
 * Compile-time: stage, GPU device, grid dimensions, configuration, number of points, box presence,
 * multimask, coordinate model and view topology. Per-frame: the contents of all bound views.
 * Pixel interpretation is top-left origin, x right, y down. Pass the original grid to both stages.
 */
export class GPUImageSegmentAnything implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly stage: GPUImageSegmentAnythingProps['stage'];
  private readonly device: Device;
  private readonly program: MobileSAMProgram;
  private readonly bindings: MobileSAMBindings;

  constructor(props: GPUImageSegmentAnythingProps) {
    const {
      id = MOBILE_SAM_ID,
      device,
      weights,
      stage,
      configuration,
      grid: inputGrid
    } = captureConstructionFields(props, [
      'id',
      'device',
      'weights',
      'stage',
      'configuration',
      'grid'
    ]);
    this.id = id;
    this.device = device;
    this.stage = stage;
    validateRequirement(
      id,
      stage === 'encode' || stage === 'decode',
      "stage must be 'encode' or 'decode'"
    );
    validateRequirement(id, Boolean(inputGrid), 'grid must specify width and height');
    const {width, height} = captureConstructionFields(inputGrid, ['width', 'height']);
    const model = captureMobileSAMConfiguration(id, configuration);
    const grid = resolveMobileSAMGrid(id, width, height, model.imageSize);
    const resolved =
      stage === 'encode'
        ? resolveEncoder(id, props as GPUImageSegmentAnythingEncodeProps, model, grid)
        : resolveDecoder(id, props as GPUImageSegmentAnythingDecodeProps, model, grid);
    const {inputs, outputs, program} = resolved;
    validateRequirement(id, Boolean(weights), 'weights must supply the required packed groups');
    const groups = captureConstructionFieldSubset(weights, [...program.weightGroups.keys()]);
    for (const [group, tensor] of program.weightGroups) {
      inputs[tensor.name] = checkView(id, tensor.name, groups[group], 'float32', tensor.length);
    }
    validateDisjointWritableViews(id, outputs);
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    const bindings = {...inputs, ...outputs};
    preflightMobileSAMProgram(id, device, program, bindings);
    this.estimatedCommandNodeCount = program.estimatedCommandNodeCount;
    this.program = program;
    this.bindings = bindings;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return getMobileSAMCommandNodes(
      graph,
      `${this.id}-${this.stage}`,
      this.device,
      this.program,
      this.bindings
    );
  }
}

function checkView<Format extends 'float32' | 'uint32'>(
  id: string,
  name: string,
  view: GraphDataView<Format> | undefined,
  format: Format,
  length: number
): GraphDataView<Format> {
  validateRequirement(
    id,
    view !== undefined && view !== null,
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
  validateRequirement(id, Boolean(status), `${name} must supply complete`);
  for (const field of Object.keys(status)) {
    validateRequirement(id, field === 'complete', `${name}.${field} must be complete`);
  }
  const {complete} = captureConstructionFields(status, ['complete']);
  return checkView(id, `${name}.complete`, complete, 'uint32', 1);
}

function resolveEncoder(
  id: string,
  props: GPUImageSegmentAnythingEncodeProps,
  model: MobileSAMConfiguration,
  grid: ReturnType<typeof resolveMobileSAMGrid>
) {
  const {image, output} = captureConstructionFields(props, ['image', 'output']);
  validateRequirement(
    id,
    Array.isArray(image) && image.length === 3,
    'image must contain three planar RGB bands'
  );
  const inputs: MobileSAMBindings = {};
  const masks = ['red', 'green', 'blue'].map((name, index) => {
    const band = image[index];
    const path = `image[${index}]`;
    validateRequirement(id, Boolean(band), `${path} must be a float32 buffer band`);
    const {format, storage, validity, noDataValue, offset, scale} = captureConstructionFields(
      band,
      ['format', 'storage', 'validity', 'noDataValue', 'offset', 'scale']
    );
    validateRequirement(
      id,
      format === 'float32' && storage?.kind === 'buffer',
      `${path} must be a float32 buffer band`
    );
    validateRequirement(
      id,
      noDataValue === undefined,
      `${path}.noDataValue must be undefined; supply a validity view`
    );
    validateRequirement(
      id,
      (scale === undefined || scale === 1) && (offset === undefined || offset === 0),
      `${path}.scale and offset must be 1 and 0; supply calibrated RGB samples`
    );
    const pixels = grid.width * grid.height;
    inputs[name] = checkView(id, `${path}.storage.values`, storage.values, 'float32', pixels);
    if (validity !== undefined)
      inputs[`${name}Mask`] = checkView(id, `${path}.validity`, validity, 'uint32', pixels);
    return validity !== undefined;
  });
  validateRequirement(id, Boolean(output), 'output must supply embedding and status.complete');
  const {embedding, status} = captureConstructionFields(output, ['embedding', 'status']);
  const sizes = getMobileSAMOutputSizesForModel(grid, 0, false, false, model);
  const outputs: MobileSAMBindings = {
    'output.embedding': checkView(id, 'output.embedding', embedding, 'float32', sizes.embedding),
    'output.status.complete': checkStatus(id, 'output.status', status)
  };
  return {inputs, outputs, program: planMobileSAMEncoder(model, grid, masks)};
}

function resolveDecoder(
  id: string,
  props: GPUImageSegmentAnythingDecodeProps,
  model: MobileSAMConfiguration,
  grid: ReturnType<typeof resolveMobileSAMGrid>
) {
  const {
    embedding,
    points,
    box,
    multimask = false,
    output,
    inputStatus,
    spatialContext
  } = captureConstructionFields(props, [
    'embedding',
    'points',
    'box',
    'multimask',
    'output',
    'inputStatus',
    'spatialContext'
  ]);
  resolveGPUSpatialContext(id, spatialContext);
  validateRequirement(id, typeof multimask === 'boolean', 'multimask must be a boolean');
  validateRequirement(id, points !== null, 'points must specify count, coordinates and labels');
  validateRequirement(
    id,
    points !== undefined || box !== undefined,
    'points or box must supply at least one prompt'
  );
  const pointFields =
    points && captureConstructionFields(points, ['count', 'coordinates', 'labels']);
  const pointCount = pointFields?.count ?? 0;
  if (points !== undefined)
    validateCapacity(id, 'points.count', pointCount, 1, MOBILE_SAM_MAXIMUM_POINTS);
  const sizes = getMobileSAMOutputSizesForModel(
    grid,
    pointCount,
    box !== undefined,
    multimask,
    model
  );
  const inputs: MobileSAMBindings = {
    embedding: checkView(id, 'embedding', embedding, 'float32', sizes.embedding)
  };
  if (pointFields) {
    inputs['points.coordinates'] = checkView(
      id,
      'points.coordinates',
      pointFields.coordinates,
      'float32',
      pointCount * 2
    );
    inputs['points.labels'] = checkView(
      id,
      'points.labels',
      pointFields.labels,
      'uint32',
      pointCount
    );
  }
  if (box !== undefined) inputs['box'] = checkView(id, 'box', box, 'float32', 4);
  if (inputStatus !== undefined)
    inputs['inputStatus.complete'] = checkStatus(id, 'inputStatus', inputStatus);
  validateRequirement(
    id,
    Boolean(output),
    'output must supply lowResolutionLogits, maskLogits, iou and status.complete'
  );
  const {lowResolutionLogits, maskLogits, iou, promptEmbedding, status} = captureConstructionFields(
    output,
    ['lowResolutionLogits', 'maskLogits', 'iou', 'promptEmbedding', 'status']
  );
  const outputs: MobileSAMBindings = {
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
    'output.status.complete': checkStatus(id, 'output.status', status)
  };
  if (promptEmbedding !== undefined)
    outputs['output.promptEmbedding'] = checkView(
      id,
      'output.promptEmbedding',
      promptEmbedding,
      'float32',
      sizes.promptEmbedding
    );
  const program = planMobileSAMDecoder(model, grid, {
    pointCount,
    box: box !== undefined,
    multimask,
    inputComplete: inputStatus !== undefined,
    promptEmbedding: promptEmbedding !== undefined
  });
  return {inputs, outputs, program};
}
