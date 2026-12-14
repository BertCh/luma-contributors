// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUStatusScalar,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_OBJECT_BOX_RECORD_LAYOUT} from '../object-boxes-3d/object-box-record';
import {getObjectRelationsNodes} from './object-relations-nodes';
import {
  GPU_OBJECT_RELATIONS_MAXIMUM_OBJECT_COUNT,
  GPU_OBJECT_RELATIONS_PARAMETER_LENGTH,
  OBJECT_RELATIONS_ID,
  packObjectRelationsParameters,
  type GPUObjectRelationsSettings
} from './object-relations-parameters';

/** Every status is a required caller-owned one-row uint32 view. */
export type GPUObjectRelationsStatus = Required<
  GPUCompletenessStatusPort &
    GPUInvalidStatusPort &
    Pick<GPUUncertaintyStatusPort, 'unresolvedCount'>
>;

/** Caller-owned results. Pair rows use `subject * objectCount + reference`. */
export type GPUObjectRelationsOutput = {
  /** `GPU_OBJECT_RELATION_FLAGS` bit mask. Zero marks a diagonal or unavailable pair. */
  flags: GraphDataView<'uint32'>;
  /** Minimum solid-to-solid distance in scene units. NaN on the diagonal or unavailable pairs. */
  distance: GraphDataView<'float32'>;
  /** Each subject has objectCount slots. Valid reference rows sort by distance, then row index.
   * Unfilled slots contain GPU_OBJECT_RELATIONS_MISSING_ROW. Rows address `boxes`, not object IDs.
   */
  nearestRows: GraphDataView<'uint32'>;
  /** One uint32 per object. One for an unobstructed center ray, zero for occluded/unavailable. */
  visibility: GraphDataView<'uint32'>;
  /**
   * `invalidCount` counts unusable box rows. `unresolvedCount` counts ordered usable pairs whose
   * gravity-based relations are unavailable because their up directions differ by more than the
   * angular tolerance or their extents span more than 2^20. `complete` additionally requires usable
   * runtime settings, resolved gravity for usable pairs, and `ok` fits with no quality flags.
   * The informational `occupied` bit is allowed. When supplied, `inputComplete` must equal one.
   * A zero-capacity table checks only the optional input certificate and requires `liveCount`
   * to be zero when supplied.
   */
  status: GPUObjectRelationsStatus;
};

export type GPUObjectRelationsProps = GPUObjectRelationsSettings & {
  /** Graph node/resource prefix. Defaults to gpu-object-relations. */
  id?: string;
  /** Packed SP-OBJ3D-01 v1 records in one metric Cartesian frame. Transform other frames first. */
  boxes: GraphDataView<'uint32'>;
  /** Optional live prefix length, such as the count from box fusion. Outputs keep their capacity stride. */
  liveCount?: GPUStatusScalar;
  /** Optional upstream scene completeness certificate. Only one certifies completeness. */
  inputComplete?: GPUStatusScalar;
  /** Planar, native-distance coordinates in metres. Defaults to a local metric frame. */
  spatialContext?: GPUSpatialContext;
  /** Optional float32 settings view from getGPUObjectRelationsParameterValues. */
  parameters?: GraphDataView<'float32'>;
  output: GPUObjectRelationsOutput;
};

export const OBJECT_RELATIONS_STATUS_FIELDS = [
  'complete',
  'invalidCount',
  'unresolvedCount'
] as const;

/** Resolves the common metric frame for both command-graph and named-operation forms. @internal */
export function resolveObjectRelationsSpatialContext(
  id: string,
  spatialContext?: GPUSpatialContext
) {
  return resolveGPUSpatialContext(
    id,
    spatialContext ?? {
      coordinateSpace: 'planar',
      metric: 'native',
      units: 'meters'
    },
    {coordinateSpaces: ['planar'], metrics: ['native'], units: ['meters'], measure: 'distance'}
  );
}

/**
 * Dense, bounded scene relations for gravity-aligned oriented boxes. A footprint SAT test and
 * vertex-to-rectangle minimum give exact planar separation in real arithmetic. A box is the
 * Cartesian product of that footprint and an up-axis interval, so the two orthogonal separations
 * give the exact 3D minimum. Pairs with different frames use 3D SAT and closest features for
 * distance and still get camera directions, visibility and nearest ranks. Gravity-based flags
 * require up directions within the angular tolerance and an extent ratio at most 2^20. With
 * differing up directions, the flags describe boxes leveled to their mean up, with the pair's
 * `approximation` bit set. WGSL evaluates geometry in float32.
 *
 * `on` requires the subject to sit higher, have bottom-to-top gap within contactTolerance (small
 * penetration is allowed), and meet minimumSupportFraction with positive overlap. `inside` uses
 * positive intersection volume as a fraction of the subject's volume. The `visible` bit describes
 * the subject. `nearestOfClass` identifies the first reference of each known class in the list.
 *
 * Compile-time: spatial context, graph views, record count and presence of optional ports.
 * Per-frame: box records, the optional input certificate and runtime parameter values. Without a
 * parameter view, validated settings are captured and uploaded by the compiled graph.
 */
export class GPUObjectRelations implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly objectCount: number;
  /** Five custom nodes, two equal-width segmented sorts and at most one parameter upload. */
  readonly estimatedCommandNodeCount = 8;
  private readonly props: Readonly<
    Pick<GPUObjectRelationsProps, 'boxes' | 'liveCount' | 'inputComplete' | 'output'>
  >;
  private readonly inputViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly outputViews: Readonly<Record<string, GraphDataView>>;
  private readonly perFrameParameters: GraphDataView<'float32'> | Float32Array;

  constructor(inputProps: GPUObjectRelationsProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'boxes',
      'liveCount',
      'inputComplete',
      'spatialContext',
      'parameters',
      'output',
      'viewpoint',
      'cameraRight',
      'cameraForward',
      'verticalGapThreshold',
      'contactTolerance',
      'minimumSupportFraction',
      'minimumContainmentFraction',
      'directionTolerance',
      'visibilityTolerance',
      'maximumUpAngleDegrees'
    ]);
    const {boxes, liveCount, inputComplete, parameters} = captured;
    const id = captured.id ?? OBJECT_RELATIONS_ID;
    const identity = {id, contributor: OBJECT_RELATIONS_ID};
    this.id = id;
    this.spatialContext = resolveObjectRelationsSpatialContext(id, captured.spatialContext);
    validateSinglePackedView(boxes, ['uint32'], identity, 'boxes');
    const {strideWords} = GPU_OBJECT_BOX_RECORD_LAYOUT;
    validateRequirement(
      id,
      boxes.length % strideWords === 0,
      `boxes.length must be a multiple of ${strideWords} words`
    );
    const objectCount = boxes.length / strideWords;
    validateMaximumCount(
      id,
      'boxes object count',
      objectCount,
      GPU_OBJECT_RELATIONS_MAXIMUM_OBJECT_COUNT,
      'GPU_OBJECT_RELATIONS_MAXIMUM_OBJECT_COUNT'
    );
    this.objectCount = objectCount;
    if (liveCount !== undefined) {
      validateSinglePackedView(liveCount, ['uint32'], identity, 'liveCount');
      validateViewLength(id, 'liveCount', liveCount, 1);
    }
    if (inputComplete !== undefined) {
      validateSinglePackedView(inputComplete, ['uint32'], identity, 'inputComplete');
      validateViewLength(id, 'inputComplete', inputComplete, 1);
    }
    if (parameters !== undefined) {
      validateSinglePackedView(parameters, ['float32'], identity, 'parameters');
      validateViewLength(id, 'parameters', parameters, GPU_OBJECT_RELATIONS_PARAMETER_LENGTH);
    }
    const literalParameters = packObjectRelationsParameters(id, captured);
    this.perFrameParameters = parameters ?? literalParameters;

    validateRequirement(
      id,
      captured.output && typeof captured.output === 'object',
      'output must be a record of caller-owned views'
    );
    const outputFields = captureConstructionFields(captured.output, [
      'flags',
      'distance',
      'nearestRows',
      'visibility',
      'status'
    ]);
    validateRequirement(
      id,
      outputFields.status && typeof outputFields.status === 'object',
      'output.status must be a record of caller-owned uint32 scalar views'
    );
    validateStatusFields(
      id,
      outputFields.status,
      OBJECT_RELATIONS_STATUS_FIELDS,
      key => `output.status.${String(key)} is unsupported`
    );
    const status = captureConstructionFields(outputFields.status, OBJECT_RELATIONS_STATUS_FIELDS);
    const output = Object.freeze({...outputFields, status});
    const pairCount = objectCount ** 2;
    validateSinglePackedView(output.flags, ['uint32'], identity, 'output.flags');
    validateViewLength(id, 'output.flags', output.flags, pairCount);
    validateSinglePackedView(output.distance, ['float32'], identity, 'output.distance');
    validateViewLength(id, 'output.distance', output.distance, pairCount);
    validateSinglePackedView(output.nearestRows, ['uint32'], identity, 'output.nearestRows');
    validateViewLength(id, 'output.nearestRows', output.nearestRows, pairCount);
    validateSinglePackedView(output.visibility, ['uint32'], identity, 'output.visibility');
    validateViewLength(id, 'output.visibility', output.visibility, objectCount);

    const outputs: Record<string, GraphDataView> = {
      'output.flags': output.flags,
      'output.distance': output.distance,
      'output.nearestRows': output.nearestRows,
      'output.visibility': output.visibility
    };
    for (const field of OBJECT_RELATIONS_STATUS_FIELDS) {
      const name = `output.status.${field}`;
      validateSinglePackedView(status[field], ['uint32'], identity, name);
      validateViewLength(id, name, status[field], 1);
      outputs[name] = status[field];
    }
    const inputs = {boxes, liveCount, parameters, inputComplete};
    const writableOutputs = Object.fromEntries(
      Object.entries(outputs).filter(([, view]) => view.length > 0)
    );
    validateGraphOutputsDisjointFromInputs(id, writableOutputs, inputs);
    validateDisjointWritableViews(id, writableOutputs, {separateDispatches: true});
    validateDisjointWritableViews(id, {
      'output.status.complete': status.complete,
      'output.status.invalidCount': status.invalidCount,
      'output.status.unresolvedCount': status.unresolvedCount
    });
    if (objectCount > 0) {
      validateDisjointWritableViews(id, {
        'output.flags': output.flags,
        'output.distance': output.distance,
        'output.visibility': output.visibility
      });
    }
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.inputViews = Object.freeze(inputs);
    this.outputViews = Object.freeze(outputs);
    this.props = Object.freeze({boxes, liveCount, inputComplete, output});
  }

  getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>): GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, [
      ...Object.values(this.inputViews),
      ...Object.values(this.outputViews)
    ]);
    const nonempty = this.objectCount !== 0;
    const boundViews = Object.fromEntries(
      Object.entries({...this.inputViews, ...this.outputViews}).filter(
        ([, view]) => view && view.length > 0
      )
    );
    validateGraphChunkBindingRanges(graph, this.id, boundViews);
    if (nonempty) {
      validateGPUStorageBindingByteLength(
        graph.device,
        this.id,
        'relation ranking and parameter scratch',
        Math.max(this.objectCount ** 2, GPU_OBJECT_RELATIONS_PARAMETER_LENGTH) *
          Uint32Array.BYTES_PER_ELEMENT,
        'reduce boxes object count or use a larger storage binding limit'
      );
    }
    return getObjectRelationsNodes(
      graph,
      this.id,
      this.objectCount,
      this.props,
      this.perFrameParameters
    );
  }
}
