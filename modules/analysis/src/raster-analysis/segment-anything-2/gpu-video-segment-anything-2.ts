// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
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
  type GPUCompletenessStatusPort,
  type GPUOverflowStatusPort,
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
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {MobileSAMBindings} from '../segment-anything/mobile-sam-program';
import {
  checkView,
  resolveFeatureViews,
  resolveSAM2DecodeOutputViews,
  resolveSAM2PromptViews,
  type GPUImageSegmentAnything2DecodeProps,
  type GPUImageSegmentAnything2EncodeOutput,
  type SAM2Weights
} from './gpu-image-segment-anything-2';
import {resolveSAM2Grid, SAM2_HIERA_TINY, type SAM2Grid} from './sam2-parameters';
import {getSAM2CommandNodes, preflightSAM2Program, type SAM2Program} from './sam2-program';
import {planSAM2VideoFrame} from './sam2-video-frame';
import {
  getSAM2VideoMemoryLayout,
  SAM2_VIDEO_ID,
  SAM2_VIDEO_MAXIMUM_MEMORY_CAPACITY,
  SAM2_VIDEO_MEMORY_CHANNELS,
  SAM2_VIDEO_PARAMETER_LENGTH,
  SAM2_VIDEO_STATE_LENGTH,
  validateSAM2VideoInputMode
} from './sam2-video-parameters';

type VideoStatus = Required<
  Pick<GPUCompletenessStatusPort & GPUOverflowStatusPort, 'complete' | 'overflow'>
> & {
  /** One when features.status.complete failed to certify this frame. */
  inputIncomplete: GraphDataView<'uint32'>;
};

export type GPUVideoSegmentAnything2Output = {
  /** One native row-major 256 × 256 mask, with unclamped logits. */
  lowResolutionLogits: GraphDataView<'float32'>;
  /** One mask resized from lowResolutionLogits to the original frame grid, in row-major order. */
  maskLogits: GraphDataView<'float32'>;
  /** One sigmoid IoU score for the selected mask. Binary mode publishes one. */
  iou: GraphDataView<'float32'>;
  /** Decoder score, with a nonpositive score producing occluded logits (-1024), or ±10 for binary mask presence. */
  objectScoreLogit: GraphDataView<'float32'>;
  /** complete certifies the mask and memory commit. overflow reports a full bank for a valid next frame. */
  status: VideoStatus;
};

type PromptPorts = Pick<GPUImageSegmentAnything2DecodeProps, 'points' | 'box' | 'maskPrompt'>;

export type GPUVideoSegmentAnything2Props = {
  id?: string;
  device: Device;
  /** Original raster grid; use the same grid and checkpoint for every frame of a sequence. */
  grid: SAM2Grid;
  /** Pass raw features from GPUImageSegmentAnything2 with embeddingMode: 'video'. */
  features: GPUImageSegmentAnything2EncodeOutput;
  /** Packed [frameIndex, objectId, totalVideoFrames]. Use the same length for a sequence, or zero if unknown. */
  parameters: GraphDataView<'uint32'>;
  /** Caller-owned packed spatial tokens and pointer, with contiguous slots in commit order. */
  memory: GraphDataView<'float32'>;
  /** Caller-owned [count, lastFrameIndex, objectId]. Set count to zero for a fresh bank. */
  memoryState: GraphDataView<'uint32'>;
  /** Number of stored frames including the prompt frame. Defaults to seven. */
  memoryCapacity?: number;
  /** Packed caller-owned weight groups for the selected stage. */
  weights: SAM2Weights;
  /** Planar Euclidean image-pixel coordinates for point and box prompts. */
  spatialContext?: GPUSpatialContext;
  output: GPUVideoSegmentAnything2Output;
} & (
  | ({stage: 'initialize'; inputMode?: 'decoder'; binaryMask?: never} & PromptPorts)
  | {
      stage: 'initialize';
      /** Use the supplied model-canvas mask as the prediction and spatial memory source. */
      inputMode: 'binary-mask';
      /** Exactly 1024 × 1024 packed uint32 values in row-major order. Only 0 and 1 are valid. */
      binaryMask: GraphDataView<'uint32'>;
      points?: never;
      box?: never;
      maskPrompt?: never;
    }
  | {
      stage: 'track';
      inputMode?: 'decoder';
      points?: never;
      box?: never;
      maskPrompt?: never;
      binaryMask?: never;
    }
);

/**
 * Forward SAM 2.1 Hiera-Tiny mask propagation for one object per caller-owned bank.
 * Successful initialization starts a new sequence at any frame index and writes slot zero.
 * Tracking accepts only the next consecutive frame of that object within the declared
 * clip length and bank capacity. Any failed frame publishes NaNs, leaves the bank and header
 * untouched, and can be retried with the same index. Submit bank accesses in order
 * on the construction device, and reserve distinct banks for independent objects.
 * Single-mask stability fallback selects only the mask and its IoU. The pointer still
 * uses token zero. Sparse prompt masks are binarized on the model canvas for memory.
 * Binary-mask initialization supplies the native logits. Spatial memory uses their
 * bilinear reconstruction on the model canvas, binarized at zero.
 * The single-mask decoder on raw features still computes the pointer. An empty
 * mask uses the learned absent pointer and adds the spatial occlusion embedding.
 *
 * Compile-time: stage, input mode, device, grid, capacity, view topology, point count, and
 * prompt presence. Per-frame: contents of all views, including frame index and object ID.
 */
export class GPUVideoSegmentAnything2 implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly device: Device;
  private readonly stage: GPUVideoSegmentAnything2Props['stage'];
  private readonly program: SAM2Program;
  private readonly bindings: MobileSAMBindings;

  constructor(props: GPUVideoSegmentAnything2Props) {
    const {
      id = SAM2_VIDEO_ID,
      device,
      grid: inputGrid,
      stage,
      features,
      parameters,
      memory,
      memoryState,
      memoryCapacity = SAM2_VIDEO_MAXIMUM_MEMORY_CAPACITY,
      weights,
      points,
      box,
      maskPrompt,
      binaryMask,
      inputMode = 'decoder',
      spatialContext,
      output
    } = captureConstructionFields(props, [
      'id',
      'device',
      'grid',
      'stage',
      'features',
      'parameters',
      'memory',
      'memoryState',
      'memoryCapacity',
      'weights',
      'points',
      'box',
      'maskPrompt',
      'binaryMask',
      'inputMode',
      'spatialContext',
      'output'
    ]);
    validateRequirement(
      id,
      stage === 'initialize' || stage === 'track',
      "stage must be 'initialize' or 'track'"
    );
    validateSAM2VideoInputMode(id, stage, inputMode);
    const grid = resolveSAM2Grid(id, inputGrid);
    resolveGPUSpatialContext(id, spatialContext);
    validateCapacity(id, 'memoryCapacity', memoryCapacity, 1, SAM2_VIDEO_MAXIMUM_MEMORY_CAPACITY);
    const hasPrompt = points !== undefined || box !== undefined || maskPrompt !== undefined;
    validateRequirement(
      id,
      points === undefined || (points !== null && typeof points === 'object'),
      'points must supply count, coordinates and labels'
    );
    if (inputMode === 'binary-mask') {
      validateRequirement(
        id,
        !hasPrompt,
        'inputMode binary-mask requires points, box and maskPrompt to be omitted'
      );
    } else {
      validateRequirement(
        id,
        binaryMask === undefined,
        'binaryMask requires inputMode binary-mask'
      );
      validateRequirement(
        id,
        stage === 'initialize' ? hasPrompt : !hasPrompt,
        stage === 'initialize'
          ? 'stage initialize requires points, box or maskPrompt'
          : 'stage track requires points, box and maskPrompt to be omitted'
      );
    }
    const inputs = resolveFeatureViews(id, 'features', features);
    if (inputMode === 'binary-mask') {
      inputs['binaryMask'] = checkView(
        id,
        'binaryMask',
        binaryMask,
        'uint32',
        SAM2_HIERA_TINY.imageSize ** 2
      );
    }
    const prompt = resolveSAM2PromptViews(id, {points, box, maskPrompt}, inputs);
    inputs['parameters'] = checkView(
      id,
      'parameters',
      parameters,
      'uint32',
      SAM2_VIDEO_PARAMETER_LENGTH
    );

    validateRequirement(
      id,
      Boolean(output) && typeof output === 'object',
      'output must supply logits, scores and status'
    );
    const {lowResolutionLogits, maskLogits, iou, objectScoreLogit, status} =
      captureConstructionFields(output, [
        'lowResolutionLogits',
        'maskLogits',
        'iou',
        'objectScoreLogit',
        'status'
      ]);
    validateRequirement(
      id,
      Boolean(status) && typeof status === 'object',
      'output.status must supply complete, overflow and inputIncomplete'
    );
    const {complete, overflow, inputIncomplete} = captureWritableStatusFields(
      id,
      status,
      ['complete', 'overflow', 'inputIncomplete'],
      'output.status'
    );
    const {memoryLength} = getSAM2VideoMemoryLayout(
      memoryCapacity,
      SAM2_HIERA_TINY,
      SAM2_VIDEO_MEMORY_CHANNELS
    );
    const memoryView = checkView(id, 'memory', memory, 'float32', memoryLength);
    const stateView = checkView(id, 'memoryState', memoryState, 'uint32', SAM2_VIDEO_STATE_LENGTH);
    validateRequirement(
      id,
      !memoryView.buffer.transient,
      'memory must use an imported persistent buffer'
    );
    validateRequirement(
      id,
      !stateView.buffer.transient,
      'memoryState must use an imported persistent buffer'
    );
    const outputs: MobileSAMBindings = {
      ...resolveSAM2DecodeOutputViews(
        id,
        {lowResolutionLogits, maskLogits, iou, objectScoreLogit, status: {complete}},
        grid,
        false
      ),
      'output.status.overflow': checkView(id, 'output.status.overflow', overflow, 'uint32', 1),
      'output.status.inputIncomplete': checkView(
        id,
        'output.status.inputIncomplete',
        inputIncomplete,
        'uint32',
        1
      ),
      memory: memoryView,
      memoryState: stateView
    };
    const program = planSAM2VideoFrame(SAM2_HIERA_TINY, grid, {
      stage,
      inputMode,
      memoryCapacity,
      ...prompt
    });
    validateRequirement(
      id,
      Boolean(weights) && typeof weights === 'object',
      'weights must supply the required packed groups'
    );
    const groups = captureConstructionFieldSubset(weights, [...program.weightGroups.keys()]);
    for (const [group, tensor] of program.weightGroups) {
      inputs[tensor.name] = checkView(id, tensor.name, groups[group], 'float32', tensor.length);
    }
    validateDisjointWritableViews(id, outputs);
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    if (stage === 'track') {
      validateWritableBuffersDisjointFromReadOnly(
        id,
        {
          'output.status.overflow': outputs['output.status.overflow'],
          'output.status.inputIncomplete': outputs['output.status.inputIncomplete']
        },
        {memoryState: stateView}
      );
    }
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
