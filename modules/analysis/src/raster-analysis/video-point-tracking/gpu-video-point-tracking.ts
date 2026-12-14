// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUCompletenessStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createVideoPointTrackingNodes} from './video-point-tracking-nodes';
import {
  BOOTS_TAPIR_DEFAULT_AXIS,
  BOOTS_TAPIR_GRID_MULTIPLE,
  BOOTS_TAPIR_ITERATIONS_PER_GRID,
  MAXIMUM_BOOTS_TAPIR_FRAME_COUNT,
  MAXIMUM_BOOTS_TAPIR_MODEL_AXIS,
  MAXIMUM_BOOTS_TAPIR_QUERY_COUNT,
  MAXIMUM_BOOTS_TAPIR_REFINEMENT_GRIDS,
  MAXIMUM_BOOTS_TAPIR_VIDEO_AXIS,
  getBootsTapirWeightLayout,
  type BootsTapirGrid
} from './video-point-tracking-parameters';

export type GPUVideoPointTrackingStatus = Required<
  Pick<GPUIterationStatusPort, 'iterationCount' | 'iterationLimitReached'> &
    GPUCompletenessStatusPort
>;

export type GPUVideoPointTrackingOutput = {
  /** Packed [query, frame, 2]; x then y in source raster coordinates. */
  positions: GraphDataView<'float32'>;
  /** Packed [query, frame]; greater logits indicate more likely occlusion. */
  occlusion: GraphDataView<'float32'>;
  /** Packed [query, frame]; logits estimating the risk of localization error. */
  expectedDistance: GraphDataView<'float32'>;
  /** Packed [query, frame]; 1 for a usable prediction, independent of visibility. */
  validity: GraphDataView<'uint32'>;
  /** Complete certifies the full configured schedule and a usable prediction for every row. */
  status: GPUVideoPointTrackingStatus;
};

export type GPUVideoPointTrackingProps = {
  id?: string;
  device: Device;
  grid: BootsTapirGrid;
  frameCount: number;
  queryCount: number;
  /** Optional declaration of unprojected planar raster coordinates, with metric 'none'. */
  spatialContext?: GPUSpatialContext;
  /** Packed [frame, y, x, 3] RGB, finite and already normalized to [-1, 1]. */
  video: GraphDataView<'float32'>;
  /** Optional packed [frame, y, x] mask; zero invalidates the clip. */
  mask?: GraphDataView<'uint32'>;
  /** Packed [query, 3] as (frame, y, x); frame is an integer, raster centers are at half-integers. */
  queries: GraphDataView<'float32'>;
  /** Per-tensor views in contiguous PyTorch state-dict order. Views may share read-only storage. */
  weights: Readonly<Record<string, GraphDataView<'float32'>>>;
  /** Initialization model size; defaults to 256 by 256. */
  initialGrid?: BootsTapirGrid;
  /**
   * One to three ordered resolutions, defaulting to [initialGrid]. Rectangular grids extend
   * PyTorch with axis-wise sampling. To keep the multi-grid float32 sum in range, terminal
   * prediction components must have absolute magnitude at most 1e38.
   */
  refinementGrids?: readonly BootsTapirGrid[];
  /** Overall learned round budget; defaults to four per refinement grid. */
  maximumIterations?: number;
  output: GPUVideoPointTrackingOutput;
};

export const VIDEO_POINT_TRACKING_STATUS_FIELDS = [
  'complete',
  'iterationCount',
  'iterationLimitReached'
] as const;
const OUTPUT_FIELDS = ['positions', 'occlusion', 'expectedDistance', 'validity', 'status'] as const;
// WGSL uses u32 words; leave room for aligned binding prefixes and dispatch tails.
const MAXIMUM_ADDRESSABLE_WORDS = 0xffffffff - 256;

/**
 * Offline, bidirectional BootsTAPIR v2 inference. Frame indices are the clip's discrete time
 * axis. The coordinate model is the video raster, with origin at its upper-left edge. View
 * coordinates are independent of any geospatial affine on the caller's source video.
 *
 * Compile-time: grids, frame/query counts, round budget, device and view topology.
 * Per-frame: RGB, mask, queries and weight buffer contents. Callers own all input/output
 * buffers. Graph-owned activations live for the compiled graph. Use graph.add(producer).
 */
export class GPUVideoPointTracking implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: VideoPointTrackingPlan;

  constructor(props: GPUVideoPointTrackingProps) {
    this.plan = resolveVideoPointTrackingProps(props);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return createVideoPointTrackingNodes(graph, this.plan);
  }
}

/** Snapshot scalar settings before resolving GPU/operation ports. */
export function resolveVideoPointTrackingShape(
  props: Pick<
    GPUVideoPointTrackingProps,
    | 'id'
    | 'device'
    | 'grid'
    | 'frameCount'
    | 'queryCount'
    | 'initialGrid'
    | 'refinementGrids'
    | 'maximumIterations'
    | 'spatialContext'
  >
) {
  const {
    id = 'video-point-tracking',
    device,
    grid,
    initialGrid,
    refinementGrids,
    frameCount,
    queryCount,
    maximumIterations,
    spatialContext
  } = captureConstructionFields(props, [
    'id',
    'device',
    'grid',
    'initialGrid',
    'refinementGrids',
    'frameCount',
    'queryCount',
    'maximumIterations',
    'spatialContext'
  ]);
  validateRequirement(id, device?.type === 'webgpu', 'device must be a WebGPU device');
  const context = resolveGPUSpatialContext(
    `${id} spatialContext`,
    spatialContext ?? {coordinateSpace: 'planar', metric: 'none'},
    {coordinateSpaces: ['planar'], metrics: ['none']}
  );
  validateRequirement(
    id,
    context.frame === undefined && context.datum === undefined,
    'spatialContext must describe raster coordinates without a frame or datum'
  );
  validateCapacity(id, 'frameCount', frameCount, 1, MAXIMUM_BOOTS_TAPIR_FRAME_COUNT);
  validateCapacity(id, 'queryCount', queryCount, 1, MAXIMUM_BOOTS_TAPIR_QUERY_COUNT);

  function checkGrid(path: string, supplied: BootsTapirGrid, model: boolean): BootsTapirGrid {
    validateRequirement(id, Boolean(supplied), `${path} must supply width and height`);
    const dimensions = captureConstructionFields(supplied, ['width', 'height']);
    for (const axis of ['width', 'height'] as const) {
      const size = dimensions[axis];
      validateCapacity(
        id,
        `${path}.${axis}`,
        size,
        model ? BOOTS_TAPIR_GRID_MULTIPLE : 1,
        model ? MAXIMUM_BOOTS_TAPIR_MODEL_AXIS : MAXIMUM_BOOTS_TAPIR_VIDEO_AXIS
      );
      if (model) {
        validateRequirement(
          id,
          size % BOOTS_TAPIR_GRID_MULTIPLE === 0,
          `${path}.${axis} must be a multiple of ${BOOTS_TAPIR_GRID_MULTIPLE}`
        );
      }
    }
    return dimensions;
  }

  const videoGrid = checkGrid('grid', grid, false);
  const initializationGrid = checkGrid(
    'initialGrid',
    initialGrid ?? {width: BOOTS_TAPIR_DEFAULT_AXIS, height: BOOTS_TAPIR_DEFAULT_AXIS},
    true
  );
  const requestedGrids = refinementGrids ?? [initializationGrid];
  validateRequirement(id, Array.isArray(requestedGrids), 'refinementGrids must be a grid array');
  validateCapacity(
    id,
    'refinementGrids.length',
    requestedGrids.length,
    1,
    MAXIMUM_BOOTS_TAPIR_REFINEMENT_GRIDS
  );
  const grids = Array.from(requestedGrids, (resolution, index) =>
    checkGrid(`refinementGrids[${index}]`, resolution, true)
  );
  const requiredIterations = BOOTS_TAPIR_ITERATIONS_PER_GRID * grids.length;
  const iterationCount = maximumIterations ?? requiredIterations;
  validateCapacity(id, 'maximumIterations', iterationCount, 0, requiredIterations);
  return {
    id,
    device,
    grid: videoGrid,
    initialGrid: initializationGrid,
    refinementGrids: grids,
    frameCount,
    queryCount,
    rowCount: frameCount * queryCount,
    pixelCount: frameCount * videoGrid.width * videoGrid.height,
    requiredIterations,
    iterationCount
  };
}

function resolveVideoPointTrackingProps(props: GPUVideoPointTrackingProps) {
  const shape = resolveVideoPointTrackingShape(props);
  const {id, device, rowCount, pixelCount, queryCount, iterationCount} = shape;
  const {video, mask, queries, weights, output} = captureConstructionFields(props, [
    'video',
    'mask',
    'queries',
    'weights',
    'output'
  ]);
  function checkView<Format extends 'float32' | 'uint32'>(
    path: string,
    view: GraphDataView<Format>,
    format: Format,
    length: number
  ): GraphDataView<Format> {
    validateSinglePackedView(view, [format], `${id} ${path}`, id);
    validateViewLength(id, path, view, length);
    validateRequirement(
      id,
      (view.buffer.usage & Buffer.STORAGE) !== 0,
      `${path} buffer usage must include Buffer.STORAGE`
    );
    const prefix = getViewElementOffset(view);
    const bindingOffset = view.byteOffset - 4 * prefix;
    validateRequirement(
      id,
      bindingOffset % device.limits.minStorageBufferOffsetAlignment === 0,
      `${path} binding offset must be aligned to ${device.limits.minStorageBufferOffsetAlignment} bytes`
    );
    validateMaximumCount(
      id,
      `${path} buffer bytes`,
      view.buffer.byteLength,
      device.limits.maxBufferSize,
      'maxBufferSize'
    );
    validateCapacity(
      id,
      `${path} addressable words`,
      prefix + view.length,
      1,
      MAXIMUM_ADDRESSABLE_WORDS
    );
    validateGPUStorageBindingByteLength(
      device,
      id,
      path,
      4 * (prefix + view.length),
      'reduce the view length'
    );
    return view;
  }

  const inputViews = {
    video: checkView('video', video, 'float32', pixelCount * 3),
    mask: mask === undefined ? undefined : checkView('mask', mask, 'uint32', pixelCount),
    queries: checkView('queries', queries, 'float32', queryCount * 3)
  };
  validateRequirement(id, Boolean(weights), 'weights must supply the BootsTAPIR v2 tensor views');
  const tensorViews = Object.fromEntries(
    Object.entries(getBootsTapirWeightLayout().tensors).map(([name, dimensions]) => [
      name,
      checkView(
        `weights.${name}`,
        weights[name],
        'float32',
        dimensions.reduce((product, dimension) => product * dimension, 1)
      )
    ])
  );

  validateRequirement(
    id,
    Boolean(output),
    'output must supply positions, occlusion, expectedDistance, validity and status'
  );
  const fields = captureConstructionFields(output, OUTPUT_FIELDS);
  validateRequirement(
    id,
    Boolean(fields.status),
    'output.status must supply the three status views'
  );
  const status = captureWritableStatusFields(id, fields.status, VIDEO_POINT_TRACKING_STATUS_FIELDS);
  const result: GPUVideoPointTrackingOutput = {
    positions: checkView('output.positions', fields.positions, 'float32', rowCount * 2),
    occlusion: checkView('output.occlusion', fields.occlusion, 'float32', rowCount),
    expectedDistance: checkView(
      'output.expectedDistance',
      fields.expectedDistance,
      'float32',
      rowCount
    ),
    validity: checkView('output.validity', fields.validity, 'uint32', rowCount),
    status: {
      complete: checkView('output.status.complete', status.complete, 'uint32', 1),
      iterationCount: checkView('output.status.iterationCount', status.iterationCount, 'uint32', 1),
      iterationLimitReached: checkView(
        'output.status.iterationLimitReached',
        status.iterationLimitReached,
        'uint32',
        1
      )
    }
  };
  const outputViews = {
    'output.positions': result.positions,
    'output.occlusion': result.occlusion,
    'output.expectedDistance': result.expectedDistance,
    'output.validity': result.validity,
    'output.status.complete': result.status.complete,
    'output.status.iterationCount': result.status.iterationCount,
    'output.status.iterationLimitReached': result.status.iterationLimitReached
  };
  const weightViews = Object.fromEntries(
    Object.entries(tensorViews).map(([name, view]) => [`weights.${name}`, view])
  );
  validateGraphOutputsDisjointFromInputs(id, outputViews, {...inputViews, ...weightViews});
  for (const [name, view] of Object.entries(outputViews)) {
    validateGraphOutputsDisjointFromInputs(
      id,
      {[name]: view},
      Object.fromEntries(Object.entries(outputViews).filter(([port]) => name !== port))
    );
  }

  const levelCount = Math.ceil(iterationCount / BOOTS_TAPIR_ITERATIONS_PER_GRID);
  // 320 nodes per feature grid bounds the backbone, including the shared kernels' status
  // dispatches. A mixer round uses fewer than 384 nodes including its 12 temporal blocks.
  const estimatedCommandNodeCount = 96 + 320 * (1 + levelCount) + 384 * iterationCount;
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    ...shape,
    ...inputViews,
    weights: tensorViews,
    output: result,
    estimatedCommandNodeCount,
    views: [
      ...Object.values(inputViews),
      ...Object.values(weightViews),
      ...Object.values(outputViews)
    ]
  };
}

export type VideoPointTrackingPlan = ReturnType<typeof resolveVideoPointTrackingProps>;
