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
  validateCommandNodeBudget,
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
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGraphOutputsDisjointFromInputs,
  validateSinglePackedView,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  preflightMobileSAMProgram,
  type MobileSAMBindings
} from '../segment-anything/mobile-sam-program';
import {planEfficientTAMFrame} from './efficienttam-frame';
import {
  captureEfficientTAMConfiguration,
  EFFICIENT_TAM_MAXIMUM_POINTS,
  getEfficientTAMGrid,
  getEfficientTAMOutputSizesForModel,
  validateEfficientTAMDirection,
  VIDEO_SEGMENT_ANYTHING_ID,
  type EfficientTAMConfiguration,
  type EfficientTAMDirection
} from './efficienttam-parameters';
import type {EfficientTAMProgram} from './efficienttam-program';

type Format = 'float32' | 'uint32';

export type GPUVideoSegmentAnythingOutput = {
  /** One selected mask in row-major input-grid order. Positive logits indicate foreground. */
  maskLogits: GraphDataView<'float32'>;
  /** The selected mask at one-quarter of the model's input resolution on each axis. */
  lowResolutionLogits: GraphDataView<'float32'>;
  /** IoU confidence from the selected token, or one for a direct mask prompt. */
  iou: GraphDataView<'float32'>;
  /** Positive means present. Occluded frames publish -1024 mask logits on the SAM path. */
  objectScoreLogit: GraphDataView<'float32'>;
  /** One certifies that all outputs and the corresponding memory update were produced. */
  status: Required<Pick<GPUCompletenessStatusPort, 'complete'>>;
};

export type GPUVideoSegmentAnythingProps = {
  id?: string;
  device: Device;
  /** Initialization takes the single conditioning prompt. Tracking frames are prompt-free. */
  stage: 'initialize' | 'track';
  /** Defaults to forward submission order. Reverse requires consecutive descending indices. */
  direction?: EfficientTAMDirection;
  /** One packed uint32 row giving the current frame index. Required only in reverse. */
  frameIndex?: GraphDataView<'uint32'>;
  /** Outputs use this raster's existing row order and pixel-to-world affine. */
  grid: Pick<GPURasterMetadata, 'width' | 'height'> & Partial<GPURasterMetadata>;
  /** Planar, calibrated RGB bands in [0, 1]. Invalid samples invalidate the frame. */
  image: readonly [
    GPURasterBufferBand<'float32'>,
    GPURasterBufferBand<'float32'>,
    GPURasterBufferBand<'float32'>
  ];
  configuration?: EfficientTAMConfiguration;
  /** Caller-owned STORAGE groups from prepareEfficientTAMWeights. */
  weights: Readonly<Record<string, GraphDataView<'float32'>>>;
  /** Persistent compact spatial features followed by packed object pointers. */
  memory: GraphDataView<'float32'>;
  /** Persistent uint32 state with three forward rows or four reverse rows. */
  memoryState: GraphDataView<'uint32'>;
  /** Planar image coordinates, with origin in the upper-left corner of the input frame. */
  spatialContext?: GPUSpatialContext;
  points?: {
    count: number;
    /** Packed x,y pairs in zero-based input-grid pixel coordinates. */
    coordinates: GraphDataView<'float32'>;
    /** Zero for background and one for foreground. */
    labels: GraphDataView<'uint32'>;
  };
  /** One left, top, right, bottom box in input-grid pixel coordinates. */
  box?: GraphDataView<'float32'>;
  /** Binary 0/1 prompt on the square model-input canvas. Exclusive with points or box. */
  maskPrompt?: GraphDataView<'uint32'>;
  output: GPUVideoSegmentAnythingOutput;
};

/**
 * One EfficientTAM frame for a single object. Bind the same caller-owned memory and memoryState
 * across ordered submissions. Successful initialization supplies a new anchor and resets history.
 * Reverse tracking accepts exactly one less than the last accepted frame index, down to zero.
 * Failed frames publish NaN and leave the bank and its state unchanged.
 *
 * Compile-time: stage, direction, grid dimensions, configuration, view identities, prompt kind and
 * point count. Per-frame: image, prompt, frame index, weight and state contents.
 */
export class GPUVideoSegmentAnything implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly device: Device;
  private readonly program: EfficientTAMProgram;
  private readonly bindings: MobileSAMBindings;

  constructor(props: GPUVideoSegmentAnythingProps) {
    const {
      id = VIDEO_SEGMENT_ANYTHING_ID,
      device,
      stage,
      direction = 'forward',
      frameIndex,
      grid: inputGrid,
      image,
      configuration,
      weights,
      memory,
      memoryState,
      spatialContext,
      points,
      box,
      maskPrompt,
      output
    } = captureConstructionFields(props, [
      'id',
      'device',
      'stage',
      'direction',
      'frameIndex',
      'grid',
      'image',
      'configuration',
      'weights',
      'memory',
      'memoryState',
      'spatialContext',
      'points',
      'box',
      'maskPrompt',
      'output'
    ]);
    this.id = id;
    this.device = device;
    validateRequirement(
      id,
      stage === 'initialize' || stage === 'track',
      "stage must be 'initialize' or 'track'"
    );
    validateEfficientTAMDirection(id, direction);
    const reverse = direction === 'reverse';
    validateRequirement(
      id,
      reverse || frameIndex === undefined,
      'frameIndex must be omitted for direction forward'
    );
    validateRequirement(id, Boolean(inputGrid), 'grid must specify width and height');
    const {width, height} = captureConstructionFields(inputGrid, ['width', 'height']);
    const grid = getEfficientTAMGrid(id, width, height);
    const model = captureEfficientTAMConfiguration(id, configuration);
    resolveGPUSpatialContext(id, spatialContext);
    validateRequirement(id, points !== null, 'points must supply count, coordinates and labels');
    const hasPrompt = points !== undefined || box !== undefined || maskPrompt !== undefined;
    validateRequirement(
      id,
      stage !== 'track' || !hasPrompt,
      'stage track requires points, box and maskPrompt to be omitted'
    );
    validateRequirement(
      id,
      maskPrompt === undefined || (points === undefined && box === undefined),
      'maskPrompt must be supplied without points or box'
    );
    validateRequirement(
      id,
      stage === 'track' || hasPrompt,
      'stage initialize requires points, box or maskPrompt'
    );

    const sizes = getEfficientTAMOutputSizesForModel(grid, model, reverse);
    validateRequirement(
      id,
      Array.isArray(image) && image.length === 3,
      'image must contain exactly three planar RGB bands'
    );
    const inputs: MobileSAMBindings = {};
    if (reverse) inputs['frameIndex'] = checkView(id, 'frameIndex', frameIndex, 'uint32', 1);
    const imageValidity = (['red', 'green', 'blue'] as const).map((name, index) => {
      const band = image[index];
      const path = `image[${index}]`;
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
        `${path}.noDataValue must be undefined; use a validity view`
      );
      validateRequirement(
        id,
        (scale === undefined || scale === 1) && (offset === undefined || offset === 0),
        `${path}.scale and offset must be 1 and 0; supply calibrated RGB values`
      );
      inputs[name] = checkView(
        id,
        `${path}.storage.values`,
        storage.values,
        'float32',
        sizes.maskLogits
      );
      if (validity !== undefined)
        inputs[`${name}Validity`] = checkView(
          id,
          `${path}.validity`,
          validity,
          'uint32',
          sizes.maskLogits
        );
      return validity !== undefined;
    });
    let pointCount = 0;
    if (points !== undefined) {
      const {count, coordinates, labels} = captureConstructionFields(points, [
        'count',
        'coordinates',
        'labels'
      ]);
      validateCapacity(id, 'points.count', count, 1, EFFICIENT_TAM_MAXIMUM_POINTS);
      pointCount = count;
      inputs['points.coordinates'] = checkView(
        id,
        'points.coordinates',
        coordinates,
        'float32',
        count * 2
      );
      inputs['points.labels'] = checkView(id, 'points.labels', labels, 'uint32', count);
    }
    if (box !== undefined) inputs['box'] = checkView(id, 'box', box, 'float32', 4);
    if (maskPrompt !== undefined)
      inputs['maskPrompt'] = checkView(
        id,
        'maskPrompt',
        maskPrompt,
        'uint32',
        model.imageSize ** 2
      );

    validateRequirement(
      id,
      Boolean(output),
      'output must supply maskLogits, lowResolutionLogits, iou, objectScoreLogit and status.complete'
    );
    const {lowResolutionLogits, maskLogits, iou, objectScoreLogit, status} =
      captureConstructionFields(output, [
        'lowResolutionLogits',
        'maskLogits',
        'iou',
        'objectScoreLogit',
        'status'
      ]);
    validateRequirement(id, Boolean(status), 'output.status must supply complete');
    const {complete} = captureWritableStatusFields(id, status, ['complete']);
    const outputs: MobileSAMBindings = {
      'output.maskLogits': checkView(
        id,
        'output.maskLogits',
        maskLogits,
        'float32',
        sizes.maskLogits
      ),
      'output.lowResolutionLogits': checkView(
        id,
        'output.lowResolutionLogits',
        lowResolutionLogits,
        'float32',
        sizes.lowResolutionLogits
      ),
      'output.iou': checkView(id, 'output.iou', iou, 'float32', 1),
      'output.objectScoreLogit': checkView(
        id,
        'output.objectScoreLogit',
        objectScoreLogit,
        'float32',
        1
      ),
      'output.status.complete': checkView(id, 'output.status.complete', complete, 'uint32', 1),
      memory: checkView(id, 'memory', memory, 'float32', sizes.memory),
      memoryState: checkView(id, 'memoryState', memoryState, 'uint32', sizes.memoryState)
    };
    const program = planEfficientTAMFrame(model, grid, {
      initialize: stage === 'initialize',
      reverse,
      pointCount,
      hasBox: box !== undefined,
      hasMask: maskPrompt !== undefined,
      imageValidity
    });
    validateRequirement(
      id,
      Boolean(weights),
      'weights must supply the required packed storage groups'
    );
    const groups = captureConstructionFieldSubset(weights, [...program.weightGroups.keys()]);
    for (const [group, tensor] of program.weightGroups)
      inputs[tensor.name] = checkView(
        id,
        tensor.name,
        groups[group],
        'float32',
        tensor.length,
        true
      );
    validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    const {'output.status.complete': completeView, ...completeConsumers} = outputs;
    validateWritableBuffersDisjointFromReadOnly(id, completeConsumers, {
      'output.status.complete': completeView
    });
    if (stage === 'track') {
      validateWritableBuffersDisjointFromReadOnly(
        id,
        {memory: outputs['memory']},
        {memoryState: outputs['memoryState']}
      );
    }
    this.estimatedCommandNodeCount = program.estimatedCommandNodeCount;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.program = program;
    this.bindings = {...inputs, ...outputs};
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateRequirement(
      this.id,
      graph.device === this.device,
      'graph.device must match the construction device'
    );
    validateGraphChunkBindingRanges(graph, this.id, this.bindings);
    preflightMobileSAMProgram(this.id, this.device, this.program, this.bindings);
    return this.program.lower(graph, this.id, this.device, this.bindings);
  }
}

function checkView<Scalar extends Format>(
  id: string,
  name: string,
  view: GraphDataView<Scalar> | undefined,
  format: Scalar,
  length: number,
  allowSuffix = false
): GraphDataView<Scalar> {
  validateRequirement(
    id,
    view !== undefined && view !== null,
    `${name} must be a packed ${format} view with ${allowSuffix ? 'at least ' : ''}${length} rows`
  );
  validateSinglePackedView(view!, [format], {id, contributor: 'GPUVideoSegmentAnything'}, name);
  if (allowSuffix) {
    validateRequirement(id, view!.length >= length, `${name} must have at least ${length} rows`);
  } else {
    validateViewLength(id, name, view!, length);
  }
  validateRequirement(
    id,
    (view!.buffer.usage & Buffer.STORAGE) !== 0,
    `${name} buffer must have STORAGE usage`
  );
  return view!;
}
