// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUBoundedResultStatusPort,
  type GPUCompactOutput,
  type GPUCompletenessStatusPort,
  type GPUIterationStatusPort,
  type GPUSpatialContext,
  type GPUStatusScalar,
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateViewLength
} from '@luma-contributors/analysis/analysis-core';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {validateSinglePackedView} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {createKeyframeSelectionNodes} from './keyframe-selection-nodes';
import {
  KEYFRAME_PARAMETER_COUNT,
  KEYFRAME_POSE_WORD_COUNT,
  MAXIMUM_KEYFRAME_FRAME_COUNT,
  MAXIMUM_KEYFRAME_MATCH_COUNT,
  MAXIMUM_KEYFRAME_TRACK_COUNT
} from './keyframe-selection-parameters';

type UIntView = GraphDataView<'uint32'>;

export type GPUKeyframeSelectionStatus = Required<
  Pick<
    GPUBoundedResultStatusPort,
    'count' | 'requiredCount' | 'overflow' | 'complete' | 'invalidCount' | 'approximation'
  > &
    Pick<GPUIterationStatusPort, 'iterationCount' | 'iterationLimitReached'>
>;

export type GPUKeyframeSelectionMatches = {
  /** Owning frame per source match row. Out-of-range rows have no association. */
  frameRows: UIntView;
  /** Optional live prefix and evidence from a producer such as GPUImageFeatureMatch. */
  status?: GPUCompletenessStatusPort & {count?: GPUStatusScalar; overflow?: GPUStatusScalar};
};

export type GPUKeyframeSelectionOutput = Omit<GPUCompactOutput, 'status'> & {
  /** Compact IDs are zero-based source frame rows in chronological order. */
  ids: UIntView;
  /** Twelve original float32 pose words per retained frame, in the supplied direction. */
  poses: GraphDataView<'float32'>;
  /** One flag per source match row. One means the row belongs to a retained keyframe. */
  matches?: {validity: UIntView};
  /**
   * `count` is retained and `requiredCount` is selected in the processed prefix.
   * `invalidCount` counts processed frames with unusable poses or zero usable observations.
   * `complete` certifies the full sequence with usable frames, explicit input certificates
   * and sufficient output capacity. `approximation` flags use of quantized angular evidence.
   */
  status: GPUKeyframeSelectionStatus;
};

export type GPUKeyframeSelectionProps = {
  id?: string;
  frameCount: number;
  trackCount: number;
  /** Frame budget, including the seed frame. Defaults to frameCount. */
  maximumIterations?: number;
  /** Optional planar pixel context, with metric 'none'. */
  spatialContext?: GPUSpatialContext;
  /** Float32 row-major [frame, 3, 4] rigid transforms in OpenCV camera axes. */
  poses: GraphDataView<'float32'>;
  /** Pose direction. Defaults to world-to-camera. */
  extrinsicDirection?: 'world-to-camera' | 'camera-to-world';
  /**
   * Packed [track, frame, 2] undistorted pixel coordinates (x, y), with integer pixel centers.
   * An observation outside ±MAXIMUM_KEYFRAME_PIXEL_COORDINATE is unusable.
   */
  positions: GraphDataView<'float32'>;
  /** Packed [track, frame]; nonzero marks a usable, visible observation of that track. */
  mask: UIntView;
  /** A value of one in complete certifies the observations. Omission leaves them uncertified. */
  observationStatus?: GPUCompletenessStatusPort;
  matches?: GPUKeyframeSelectionMatches;
  /** Record from getGPUKeyframeSelectionParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUKeyframeSelectionOutput;
};

const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'invalidCount',
  'iterationCount',
  'iterationLimitReached',
  'complete',
  'approximation'
] as const;

// One level for at most 256 rows plus final publication, with room for one extra node.
const REDUCTION_NODE_ALLOWANCE = 3;

/**
 * Greedy chronological selection against the most recent selected keyframe. The first usable
 * frame seeds the sequence. A later frame enters for overlap loss, track loss or rotation-
 * compensated angular parallax. Selection continues past the publication capacity.
 *
 * Compile-time: frame and track counts, frame budget, planar context and view topology.
 * Per-frame: poses, positions, mask, source match associations, input status and parameters.
 */
export class GPUKeyframeSelection implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: KeyframeSelectionPlan;

  constructor(props: GPUKeyframeSelectionProps) {
    this.plan = resolveKeyframeSelectionProps(props);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return createKeyframeSelectionNodes(graph, this.plan);
  }
}

export type KeyframeSelectionPlan = ReturnType<typeof resolveKeyframeSelectionProps>;

function resolveKeyframeSelectionProps(props: GPUKeyframeSelectionProps) {
  const fields = captureConstructionFields(props, [
    'id',
    'frameCount',
    'trackCount',
    'maximumIterations',
    'spatialContext',
    'poses',
    'extrinsicDirection',
    'positions',
    'mask',
    'observationStatus',
    'matches',
    'parameters',
    'output'
  ]);
  const {
    id = 'keyframe-selection',
    frameCount,
    trackCount,
    poses,
    positions,
    mask,
    parameters
  } = fields;
  const {extrinsicDirection = 'world-to-camera'} = fields;
  validateRequirement(
    id,
    extrinsicDirection === 'world-to-camera' || extrinsicDirection === 'camera-to-world',
    'extrinsicDirection must be world-to-camera or camera-to-world'
  );
  validateCapacity(id, 'frameCount', frameCount, 1, MAXIMUM_KEYFRAME_FRAME_COUNT);
  validateCapacity(id, 'trackCount', trackCount, 1, MAXIMUM_KEYFRAME_TRACK_COUNT);
  const maximumIterations = fields.maximumIterations ?? frameCount;
  validateCapacity(id, 'maximumIterations', maximumIterations, 0, frameCount);
  const spatialContext = resolveGPUSpatialContext(
    `${id} spatialContext`,
    fields.spatialContext ?? {coordinateSpace: 'planar', metric: 'none'},
    {coordinateSpaces: ['planar'], metrics: ['none']}
  );
  validateRequirement(
    id,
    spatialContext.frame === undefined && spatialContext.datum === undefined,
    'spatialContext must describe camera pixels without a frame or datum'
  );

  const inputs: Record<string, GraphDataView> = {};
  const outputs: Record<string, GraphDataView> = {};
  function checkView<Format extends 'float32' | 'uint32'>(
    ports: Record<string, GraphDataView>,
    name: string,
    view: GraphDataView<Format>,
    format: Format,
    length: number
  ): void {
    validateSinglePackedView(view, [format], `${id} ${name}`, id);
    validateViewLength(id, name, view, length);
    validateRequirement(
      id,
      (view.buffer.usage & Buffer.STORAGE) !== 0,
      `${name} buffer usage must include Buffer.STORAGE`
    );
    ports[name] = view;
  }
  checkView(inputs, 'parameters', parameters, 'float32', KEYFRAME_PARAMETER_COUNT);
  // Identity only: every view must share this graph (its owner type is not a public luma.gl export).
  const graph: object = parameters.buffer.graph;
  checkView(inputs, 'poses', poses, 'float32', frameCount * KEYFRAME_POSE_WORD_COUNT);
  checkView(inputs, 'positions', positions, 'float32', trackCount * frameCount * 2);
  checkView(inputs, 'mask', mask, 'uint32', trackCount * frameCount);
  const observationComplete =
    fields.observationStatus &&
    captureConstructionFields(fields.observationStatus, ['complete']).complete;
  if (observationComplete !== undefined) {
    checkView(inputs, 'observationStatus.complete', observationComplete, 'uint32', 1);
  }

  validateRequirement(id, Boolean(fields.output), 'output must supply ids, poses and status');
  const destinations = captureConstructionFields(fields.output, [
    'ids',
    'poses',
    'matches',
    'status'
  ]);
  const capacity = destinations.ids?.length;
  validateCapacity(id, 'output.ids length', capacity, 1, frameCount);
  checkView(outputs, 'output.ids', destinations.ids, 'uint32', capacity);
  checkView(
    outputs,
    'output.poses',
    destinations.poses,
    'float32',
    capacity * KEYFRAME_POSE_WORD_COUNT
  );
  validateRequirement(
    id,
    Boolean(destinations.status),
    `output.status must supply ${STATUS_FIELDS.join(', ')}`
  );
  const status = captureWritableStatusFields(id, destinations.status, STATUS_FIELDS);
  for (const field of STATUS_FIELDS) {
    checkView(outputs, `output.status.${field}`, status[field], 'uint32', 1);
  }
  validateRequirement(
    id,
    Boolean(fields.matches) === Boolean(destinations.matches),
    'matches and output.matches must be supplied together'
  );
  let matches;
  if (fields.matches && destinations.matches) {
    const source = captureConstructionFields(fields.matches, ['frameRows', 'status']);
    const matchStatus =
      source.status && captureConstructionFields(source.status, ['count', 'complete', 'overflow']);
    const matchCount = source.frameRows?.length;
    validateCapacity(id, 'matches.frameRows length', matchCount, 1, MAXIMUM_KEYFRAME_MATCH_COUNT);
    checkView(inputs, 'matches.frameRows', source.frameRows, 'uint32', matchCount);
    for (const field of ['count', 'complete', 'overflow'] as const) {
      const view = matchStatus?.[field];
      if (view !== undefined) checkView(inputs, `matches.status.${field}`, view, 'uint32', 1);
    }
    const {validity} = captureConstructionFields(destinations.matches, ['validity']);
    checkView(outputs, 'output.matches.validity', validity, 'uint32', matchCount);
    matches = {frameRows: source.frameRows, status: matchStatus, validity};
  }

  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
  let largestBindingByteLength = 0;
  for (const [name, view] of [...Object.entries(inputs), ...Object.entries(outputs)]) {
    validateRequirement(
      id,
      view.buffer.graph === graph,
      `${name} must belong to the parameters graph`
    );
    largestBindingByteLength = Math.max(
      largestBindingByteLength,
      (view.length + getViewElementOffset(view)) * 4
    );
  }
  const estimatedCommandNodeCount =
    5 +
    Number(maximumIterations > 0) +
    Number(Boolean(matches)) +
    maximumIterations * (2 + 2 * REDUCTION_NODE_ALLOWANCE);
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    id,
    graph,
    frameCount,
    trackCount,
    maximumIterations,
    parameters,
    poses,
    extrinsicDirection,
    positions,
    mask,
    observationComplete,
    matches,
    capacity,
    largestBindingByteLength,
    estimatedCommandNodeCount,
    output: {ids: destinations.ids, poses: destinations.poses, status}
  };
}
