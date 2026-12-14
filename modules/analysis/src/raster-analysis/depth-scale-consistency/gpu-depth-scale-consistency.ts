// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPU_POSE_RECORD_LAYOUT} from '../../analysis-core/contracts/camera-geometry';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges,
  type GraphChunkDispatchViews
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUDepthOdometryPose} from '../image-feature-match/depth-odometry/gpu-depth-odometry';
import {createDepthScaleConsistencyNodes} from './depth-scale-consistency-nodes';
import {
  DEPTH_SCALE_CONSISTENCY_ID,
  DEPTH_SCALE_PARAMETER_COUNT,
  DEPTH_SCALE_SAMPLE_WORD_COUNT,
  DEPTH_SCALE_STATE_LENGTH,
  MAXIMUM_DEPTH_SCALE_AFFINE_SAMPLE_COUNT,
  MAXIMUM_DEPTH_SCALE_IMAGE_AXIS,
  MAXIMUM_DEPTH_SCALE_SAMPLE_COUNT
} from './depth-scale-consistency-parameters';

type FloatView = GraphDataView<'float32'>;
type UnsignedView = GraphDataView<'uint32'>;
type DepthBand = GPURasterBufferBand<'float32'>;

export type GPUDepthScaleReference = {
  /** Positive camera-axis Z in metres, in reference raster or landmark order. */
  depth: DepthBand;
  /** Per-sample integer weight in [0, 4095]. Zero excludes the sample. Defaults to unit weights. */
  weights?: UnsignedView;
  /** Optional upstream certificate. A supplied complete word must equal one. */
  status?: GPUCompletenessStatusPort;
  /** Nonzero when the reference includes depth propagated from the filter's own output. */
  propagated?: GPUStatusScalar;
} & (
  | {
      layout?: 'raster';
      /** Select raster pixels. Repeated rows can vote, and count once toward inlier support. */
      pixelRows?: UnsignedView;
    }
  | {
      layout: 'landmarks';
      /** For each packed landmark depth, its zero-based linear pixel row in the network grid. */
      pixelRows: UnsignedView;
    }
);

export type GPUDepthScaleConsistencyOutput = {
  /** Corrected camera-axis Z in metres, with required per-pixel validity. */
  depth: DepthBand & {validity: UnsignedView};
  scale: FloatView;
  /** Posterior uncertainty in natural-log scale units squared. */
  variance: FloatView;
  /** Affine offset in depth or inverse-depth units. Zero for a usable scale-only correction. */
  shift?: FloatView;
  /** One when a correction is available, including a prediction from initialized state. */
  validity: GPUStatusScalar;
  /** Unweighted raw fit support, counted once per raster pixel or per landmark row. */
  inlierCount: GPUStatusScalar;
  drift?: {
    /** Distance between camera centers in metres, followed by rotation error in radians. */
    values: FloatView;
    validity: GPUStatusScalar;
  };
  status: {
    /** One for a fresh supported correction and a valid pose comparison if requested. */
    complete: Required<GPUCompletenessStatusPort>['complete'];
    /** Number of sample rows excluded at gather, including explicitly zero-weight rows. */
    invalidCount: Required<GPUInvalidStatusPort>['invalidCount'];
    /** One when a supplied reference completeness word differs from one. */
    inputIncomplete: GPUStatusScalar;
    /** One for a usable affine result, which uses a bounded reference sample set. */
    approximation: Required<GPUApproximationStatusPort>['approximation'];
  };
};

export type GPUDepthScaleConsistencyProps = {
  id?: string;
  /** Common row-major model and reference grid with integer pixel centres. */
  grid: Pick<GPURasterMetadata, 'width' | 'height'>;
  reference: GPUDepthScaleReference;
  /** Defaults to scale-only. Affine mode accepts signed model values and estimates a shift. */
  estimateShift?: boolean;
  /** Float32 record from getGPUDepthScaleConsistencyParameterValues. */
  parameters: FloatView;
  /**
   * Imported persistent float32 view [logScale, variance, shift, initialized]. Start with four
   * zeros, and reuse it for each successive frame. Keep one state per stream and fit domain.
   */
  state: FloatView;
  /** Optional odometry path in the same world origin as knownWorldToCamera, in metres. */
  estimatedWorldToCamera?: GPUDepthOdometryPose;
  /** Row-major float32 3×4 [R | t] mapping world points into the known camera, in metres. */
  knownWorldToCamera?: FloatView;
  /** Local camera coordinates. A native metric uses metres for the reference, result and drift. */
  spatialContext?: GPUSpatialContext;
  output: GPUDepthScaleConsistencyOutput;
} & (
  | {
      /** Model prediction along the camera Z axis, in metric or relative depth units. */
      depth: DepthBand;
      inverseDepth?: never;
    }
  | {
      /** Model prediction in inverse-depth space, such as GPURasterMonocularDepth output. */
      inverseDepth: DepthBand;
      depth?: never;
    }
);

const OUTPUT_STATUS_FIELDS = [
  'complete',
  'invalidCount',
  'inputIncomplete',
  'approximation'
] as const;
// At most eight radix digits with histogram, hierarchical scan and scatter per digit.
// A single standalone scan or reduction at the sample cap takes fewer than 16 nodes.
const SORT_NODE_ALLOWANCE = 128;
const SCAN_OR_REDUCTION_NODE_ALLOWANCE = 16;

/**
 * Aligns monocular depth or inverse depth to a metric depth reference. A stable weighted log-scale
 * median produces one observation per submission. A scalar random-walk Kalman filter persists on
 * the GPU. Affine mode pairs distinct values within a bounded set of reference samples and requires
 * support that survives removing any one raster pixel or landmark row. Propagation preserves
 * predicted uncertainty, including process noise for the elapsed source frames.
 *
 * Compile-time: grid, spatial context, depth representation, mode, layout, view shapes and ports.
 * Per-frame: all view contents. Submit processed frames in queue order with their source-frame gap.
 */
export class GPUDepthScaleConsistency implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: DepthScaleConsistencyPlan;

  constructor(props: GPUDepthScaleConsistencyProps) {
    this.plan = resolveDepthScaleConsistencyProps(props);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, inputs, outputs, sampleCount, pairCount, storageBindingCount} = this.plan;
    validateRequirement(id, graph.device.type === 'webgpu', 'graph.device must support WebGPU');
    validateCapacity(
      id,
      'graph.device.maxStorageBuffersPerShaderStage',
      graph.device.limits.maxStorageBuffersPerShaderStage,
      storageBindingCount
    );
    validateGraphChunkBindingRanges(graph, id, {...inputs, ...outputs});
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'reference sample scratch',
      sampleCount * DEPTH_SCALE_SAMPLE_WORD_COUNT * Float32Array.BYTES_PER_ELEMENT,
      'reduce the reference sample count with reference.pixelRows'
    );
    if (pairCount > 0) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'affine pair scratch',
        pairCount * Uint32Array.BYTES_PER_ELEMENT,
        'reduce the affine reference sample count with reference.pixelRows'
      );
    }
    return createDepthScaleConsistencyNodes(graph, this.plan);
  }
}

function validateDepthScaleView<Format extends 'float32' | 'uint32'>(
  id: string,
  name: string,
  view: GraphDataView<Format>,
  format: Format,
  length: number
): void {
  validateViewLength(id, name, view, length);
  validateSinglePackedView(view, [format], {id, contributor: 'GPUDepthScaleConsistency'}, name);
}

function captureDepthBand(id: string, name: string, band: DepthBand, length: number) {
  validateRequirement(id, Boolean(band), `${name} must be a float32 buffer band`);
  const {format, storage, validity, scale, offset, noDataValue} = captureConstructionFields(band, [
    'format',
    'storage',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  validateRequirement(
    id,
    format === 'float32' && storage?.kind === 'buffer',
    `${name} must be a float32 buffer band`
  );
  validateRequirement(
    id,
    (scale === undefined || scale === 1) && (offset === undefined || offset === 0),
    `${name}.scale and offset must be identity (1 and 0)`
  );
  validateRequirement(
    id,
    noDataValue === undefined,
    `${name}.noDataValue must be undefined and missing depth must use validity`
  );
  const values = storage.values;
  validateDepthScaleView(id, `${name}.storage.values`, values, 'float32', length);
  if (validity !== undefined) {
    validateDepthScaleView(id, `${name}.validity`, validity, 'uint32', length);
  }
  return {values, validity};
}

function captureDepthReference(id: string, reference: GPUDepthScaleReference, cellCount: number) {
  validateRequirement(id, Boolean(reference), 'reference must supply a depth band');
  const {
    depth,
    pixelRows,
    weights,
    status,
    propagated,
    layout = 'raster'
  } = captureConstructionFields(reference, [
    'depth',
    'pixelRows',
    'weights',
    'status',
    'propagated',
    'layout'
  ]);
  validateRequirement(
    id,
    layout === 'raster' || layout === 'landmarks',
    'reference.layout must be raster or landmarks'
  );
  validateRequirement(
    id,
    layout !== 'landmarks' || Boolean(pixelRows),
    'reference.pixelRows must be supplied for landmarks'
  );
  const sampleCount = pixelRows?.length ?? cellCount;
  validateCapacity(id, 'reference sample count', sampleCount, 1, MAXIMUM_DEPTH_SCALE_SAMPLE_COUNT);
  if (pixelRows !== undefined) {
    validateDepthScaleView(id, 'reference.pixelRows', pixelRows, 'uint32', sampleCount);
  }
  if (weights !== undefined) {
    validateDepthScaleView(id, 'reference.weights', weights, 'uint32', sampleCount);
  }
  const complete = status && captureConstructionFields(status, ['complete']).complete;
  if (complete !== undefined) {
    validateDepthScaleView(id, 'reference.status.complete', complete, 'uint32', 1);
  }
  if (propagated !== undefined) {
    validateDepthScaleView(id, 'reference.propagated', propagated, 'uint32', 1);
  }
  return {
    ...captureDepthBand(
      id,
      'reference.depth',
      depth,
      layout === 'raster' ? cellCount : sampleCount
    ),
    layout,
    pixelRows,
    weights,
    complete,
    propagated,
    sampleCount
  };
}

function captureDriftPorts(
  id: string,
  estimatedWorldToCamera: GPUDepthScaleConsistencyProps['estimatedWorldToCamera'],
  knownWorldToCamera: GPUDepthScaleConsistencyProps['knownWorldToCamera'],
  drift: GPUDepthScaleConsistencyOutput['drift']
) {
  if (
    estimatedWorldToCamera === undefined &&
    knownWorldToCamera === undefined &&
    drift === undefined
  ) {
    return undefined;
  }
  validateRequirement(
    id,
    Boolean(estimatedWorldToCamera && knownWorldToCamera && drift),
    'estimatedWorldToCamera, knownWorldToCamera and output.drift must be supplied together'
  );
  const {transform, validity} = captureConstructionFields(estimatedWorldToCamera!, [
    'transform',
    'validity'
  ]);
  const driftOutput = captureConstructionFields(drift!, ['values', 'validity']);
  validateDepthScaleView(
    id,
    'estimatedWorldToCamera.transform',
    transform,
    'float32',
    GPU_POSE_RECORD_LAYOUT.wordCount
  );
  validateDepthScaleView(id, 'estimatedWorldToCamera.validity', validity, 'uint32', 1);
  validateDepthScaleView(
    id,
    'knownWorldToCamera',
    knownWorldToCamera!,
    'float32',
    GPU_POSE_RECORD_LAYOUT.wordCount
  );
  validateDepthScaleView(id, 'output.drift.values', driftOutput.values, 'float32', 2);
  validateDepthScaleView(id, 'output.drift.validity', driftOutput.validity, 'uint32', 1);
  return {transform, validity, knownWorldToCamera: knownWorldToCamera!, output: driftOutput};
}

function resolveDepthScaleConsistencyProps(props: GPUDepthScaleConsistencyProps) {
  const {
    id = DEPTH_SCALE_CONSISTENCY_ID,
    grid,
    depth,
    inverseDepth,
    reference,
    estimateShift = false,
    parameters,
    state,
    estimatedWorldToCamera,
    knownWorldToCamera,
    spatialContext,
    output
  } = captureConstructionFields(props, [
    'id',
    'grid',
    'depth',
    'inverseDepth',
    'reference',
    'estimateShift',
    'parameters',
    'state',
    'estimatedWorldToCamera',
    'knownWorldToCamera',
    'spatialContext',
    'output'
  ]);
  validateRequirement(id, Boolean(grid), 'grid must supply width and height');
  const {width, height} = captureConstructionFields(grid, ['width', 'height']);
  validateCapacity(id, 'grid.width', width, 1, MAXIMUM_DEPTH_SCALE_IMAGE_AXIS);
  validateCapacity(id, 'grid.height', height, 1, MAXIMUM_DEPTH_SCALE_IMAGE_AXIS);
  validateRequirement(id, typeof estimateShift === 'boolean', 'estimateShift must be a boolean');
  validateRequirement(
    id,
    (depth !== undefined) !== (inverseDepth !== undefined),
    'exactly one of depth or inverseDepth must be supplied'
  );
  const context = resolveGPUSpatialContext(`${id} spatialContext`, spatialContext, {
    coordinateSpaces: ['planar'],
    metrics: ['native'],
    units: ['meters', 'native']
  });
  validateRequirement(
    id,
    !context.frame && !context.datum,
    'spatialContext must describe a local camera with no projected frame or datum'
  );
  const cellCount = width * height;
  const modelPortName = inverseDepth === undefined ? 'depth' : 'inverseDepth';
  const model = captureDepthBand(id, modelPortName, (depth ?? inverseDepth)!, cellCount);
  const metric = captureDepthReference(id, reference, cellCount);
  const {sampleCount} = metric;
  if (estimateShift) {
    validateCapacity(
      id,
      'affine reference sample count',
      sampleCount,
      3,
      MAXIMUM_DEPTH_SCALE_AFFINE_SAMPLE_COUNT
    );
  }
  validateDepthScaleView(id, 'parameters', parameters, 'float32', DEPTH_SCALE_PARAMETER_COUNT);
  validateDepthScaleView(id, 'state', state, 'float32', DEPTH_SCALE_STATE_LENGTH);
  validateRequirement(
    id,
    !state.buffer.transient,
    'state must be an imported persistent buffer view'
  );

  validateRequirement(
    id,
    Boolean(output),
    'output must supply depth, scale, variance, validity, inlierCount and status'
  );
  const {
    depth: outputDepth,
    scale,
    variance,
    shift,
    validity,
    inlierCount,
    status,
    drift
  } = captureConstructionFields(output, [
    'depth',
    'scale',
    'variance',
    'shift',
    'validity',
    'inlierCount',
    'status',
    'drift'
  ]);
  const corrected = captureDepthBand(id, 'output.depth', outputDepth, cellCount);
  const depthValidity = corrected.validity;
  validateRequirement(id, depthValidity !== undefined, 'output.depth.validity must be supplied');
  validateRequirement(
    id,
    !estimateShift || Boolean(shift),
    'output.shift must be supplied when estimateShift is true'
  );
  validateDepthScaleView(id, 'output.scale', scale, 'float32', 1);
  validateDepthScaleView(id, 'output.variance', variance, 'float32', 1);
  if (shift !== undefined) validateDepthScaleView(id, 'output.shift', shift, 'float32', 1);
  validateDepthScaleView(id, 'output.validity', validity, 'uint32', 1);
  validateDepthScaleView(id, 'output.inlierCount', inlierCount, 'uint32', 1);
  validateRequirement(
    id,
    Boolean(status),
    'output.status must supply complete, invalidCount, inputIncomplete and approximation'
  );
  const outputStatus = captureWritableStatusFields(id, status, OUTPUT_STATUS_FIELDS);
  for (const name of OUTPUT_STATUS_FIELDS) {
    validateDepthScaleView(id, `output.status.${name}`, outputStatus[name], 'uint32', 1);
  }
  const driftPorts = captureDriftPorts(id, estimatedWorldToCamera, knownWorldToCamera, drift);
  const inputs = {
    [`${modelPortName}.storage.values`]: model.values,
    [`${modelPortName}.validity`]: model.validity,
    'reference.depth.storage.values': metric.values,
    'reference.depth.validity': metric.validity,
    'reference.pixelRows': metric.pixelRows,
    'reference.weights': metric.weights,
    'reference.status.complete': metric.complete,
    'reference.propagated': metric.propagated,
    parameters,
    'estimatedWorldToCamera.transform': driftPorts?.transform,
    'estimatedWorldToCamera.validity': driftPorts?.validity,
    knownWorldToCamera: driftPorts?.knownWorldToCamera
  };
  const depthOutputs = {
    'output.depth.storage.values': corrected.values,
    'output.depth.validity': depthValidity
  };
  const scalarOutputs = {
    'output.scale': scale,
    'output.variance': variance,
    'output.shift': shift,
    'output.validity': validity
  };
  const statusOutputs = {
    'output.status.complete': outputStatus.complete,
    'output.status.inputIncomplete': outputStatus.inputIncomplete,
    'output.status.approximation': outputStatus.approximation
  };
  const driftOutputs = {
    'output.drift.values': driftPorts?.output.values,
    'output.drift.validity': driftPorts?.output.validity
  };
  const outputs = {
    ...depthOutputs,
    ...scalarOutputs,
    ...statusOutputs,
    ...driftOutputs,
    'output.inlierCount': inlierCount,
    'output.status.invalidCount': outputStatus.invalidCount,
    state
  };
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  validateDisjointWritableViews(id, outputs, {separateDispatches: true});
  for (const writes of [
    depthOutputs,
    scalarOutputs,
    statusOutputs,
    driftOutputs
  ] satisfies GraphChunkDispatchViews[]) {
    validateDisjointWritableViews(id, writes);
  }
  const medianCount = estimateShift ? 3 : 1;
  const pairCount = estimateShift ? sampleCount ** 2 : 0;
  // An indexed raster may repeat pixels. One bit per pixel gives an exact, bounded distinct count.
  const inlierPixelWordCount =
    metric.layout === 'raster' && metric.pixelRows ? Math.ceil(cellCount / 32) : 0;
  // Include the selected gather, classify, filter and drift layouts. Published sort, scan and
  // reduction kernels fit within the five-binding floor, as do the other local stages.
  const storageBindingCount = Math.max(
    5,
    3 +
      Number(Boolean(model.validity)) +
      Number(Boolean(metric.validity)) +
      Number(Boolean(metric.pixelRows)) +
      Number(Boolean(metric.weights)),
    5 + Number(estimateShift) + Number(Boolean(metric.complete)),
    5 + Number(estimateShift) + Number(Boolean(metric.propagated)),
    driftPorts ? 6 : 0
  );
  const estimatedCommandNodeCount =
    7 +
    Number(Boolean(driftPorts)) +
    (estimateShift ? 3 : 0) +
    (inlierPixelWordCount ? 2 : 0) +
    2 * SCAN_OR_REDUCTION_NODE_ALLOWANCE +
    medianCount * (2 + SORT_NODE_ALLOWANCE + SCAN_OR_REDUCTION_NODE_ALLOWANCE);
  validateCommandNodeBudget(id, estimatedCommandNodeCount);

  return {
    id,
    inputs,
    outputs,
    cellCount,
    sampleCount,
    pairCount,
    inlierPixelWordCount,
    storageBindingCount,
    model,
    metric,
    estimateShift,
    inverseDepth: inverseDepth !== undefined,
    parameters,
    state,
    drift: driftPorts,
    estimatedCommandNodeCount,
    output: {
      corrected: {values: corrected.values, validity: depthValidity},
      scale,
      variance,
      shift,
      validity,
      inlierCount,
      status: outputStatus
    }
  };
}

/** @internal */
export type DepthScaleConsistencyPlan = ReturnType<typeof resolveDepthScaleConsistencyProps>;
