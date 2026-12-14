// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPU_POSE_RECORD_LAYOUT} from '../../analysis-core/contracts/camera-geometry';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUApproximationStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_OBJECT_BOX_RECORD_LAYOUT as BOX} from '../object-boxes-3d/object-box-record';
import {getObjectBoxTransformNodes} from './object-box-transform-nodes';
import {
  getGPUObjectBoxTransformParameterValues,
  GPU_OBJECT_BOX_TRANSFORM_MAXIMUM_MERGE_OBJECTS,
  GPU_OBJECT_BOX_TRANSFORM_MAXIMUM_OBJECTS,
  GPU_OBJECT_BOX_TRANSFORM_PARAMETER_LENGTH,
  OBJECT_BOX_TRANSFORM_ID,
  type GPUObjectBoxTransformSettings
} from './object-box-transform-parameters';

const MERGE_STATUS_FIELDS = ['count', 'requiredCount', 'overflow', 'approximation'] as const;
// Four local kernels, one optional upload, and room for the published scan and reduction nodes.
const MERGE_COMMAND_NODE_BUDGET = 16;

/** Compact merge status. All fields are caller-owned single uint32 rows. */
export type GPUObjectBoxTransformMergeStatus = Required<
  Pick<GPUCompactOutput['status'], 'count' | 'requiredCount' | 'overflow'> &
    GPUApproximationStatusPort
>;

export type GPUObjectBoxTransformOutput = {
  /** Packed v1 words. Transform-only mode preserves source row order. */
  boxes: GraphDataView<'uint32'>;
  /** Required in merge mode. First contributing source row for each compact result. */
  sourceRows?: GPUCompactOutput['ids'];
  /** Required in merge mode. Only [0, count) is live. Approximation describes that prefix. */
  status?: GPUObjectBoxTransformMergeStatus;
};

export type GPUObjectBoxTransformProps = GPUObjectBoxTransformSettings & {
  id?: string;
  /** Number of source records to transform. The view may have spare capacity. */
  objectCount: number;
  boxes: GraphDataView<'uint32'>;
  /** Packed float32 row-major 3×4 [R | t] poses with a common target frame. */
  sourceToTarget: GraphDataView<'float32'>;
  /** Optional zero-based index into sourceToTarget, one uint32 per source box. */
  poseIndices?: GraphDataView<'uint32'>;
  /** Fuse equal nonmissing object IDs. Requires sourceRows and status in output. Defaults to false. */
  merge?: boolean;
  /** Runtime values from getGPUObjectBoxTransformParameterValues, overriding the literal settings. */
  parameters?: GraphDataView<'float32'>;
  /** Local Cartesian coordinates in meters in both frames. The poses supply the frame change. */
  spatialContext?: GPUSpatialContext;
  output: GPUObjectBoxTransformOutput;
};

/**
 * Transforms packed v1 box records to one common target frame. Zero yaw is target +X projected
 * perpendicular to transformed up, or target +Z when abs(up.x) > 0.9. Size, record status, support,
 * confidence and IDs are copied in transform-only mode. Check flags for non-rigid or invalid poses.
 *
 * Merge mode uses at most 256 source rows. It retains the first usable member's axes and class,
 * and symmetrically encloses all member corners on those axes. The support-weighted center
 * uses order-independent accumulation and rounds to nearest-even float32. All-zero groups
 * use equal weights. Failed rows and missing object IDs do not participate in fusion.
 *
 * Compile-time: objectCount, merge, spatialContext, port presence and view shapes.
 * Per-frame: all view contents, including sourceToTarget, poseIndices and rigidityTolerance.
 * Scratch belongs to the graph. The caller owns all input and output views.
 */
export class GPUObjectBoxTransform implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;
  private readonly objectCount: number;
  private readonly poseCount: number;
  private readonly inputs: Pick<
    GPUObjectBoxTransformProps,
    'boxes' | 'sourceToTarget' | 'poseIndices'
  >;
  private readonly outputBoxes: GraphDataView<'uint32'>;
  private readonly mergeOutput?: {
    capacity: number;
    sourceRows: GraphDataView<'uint32'>;
    status: GPUObjectBoxTransformMergeStatus;
  };
  private readonly graphViews: Record<string, GraphDataView | undefined>;
  private readonly frameParameters: Float32Array | GraphDataView<'float32'>;

  constructor(props: GPUObjectBoxTransformProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'objectCount',
      'boxes',
      'sourceToTarget',
      'poseIndices',
      'merge',
      'parameters',
      'rigidityTolerance',
      'spatialContext',
      'output'
    ]);
    const id = captured.id ?? OBJECT_BOX_TRANSFORM_ID;
    this.id = id;
    const identity = {id, contributor: 'GPUObjectBoxTransform'};
    const {objectCount, boxes, sourceToTarget, poseIndices, parameters} = captured;
    validateCapacity(id, 'objectCount', objectCount, 1, GPU_OBJECT_BOX_TRANSFORM_MAXIMUM_OBJECTS);
    validateRequirement(
      id,
      captured.merge === undefined || typeof captured.merge === 'boolean',
      'merge must be a boolean when supplied'
    );
    const merge = captured.merge ?? false;
    if (merge) {
      validateMaximumCount(
        id,
        'objectCount with merge enabled',
        objectCount,
        GPU_OBJECT_BOX_TRANSFORM_MAXIMUM_MERGE_OBJECTS
      );
    }

    const declaredContext: GPUSpatialContext = captured.spatialContext ?? {
      coordinateSpace: 'planar',
      metric: 'native',
      units: 'meters'
    };
    const contextRequirement =
      'spatialContext must be local planar with native metric and meter coordinates';
    validateRequirement(id, typeof declaredContext === 'object', contextRequirement);
    const spatialContext = snapshotConstructionSpatialContext(declaredContext);
    validateRequirement(
      id,
      spatialContext.coordinateSpace === 'planar' &&
        spatialContext.metric === 'native' &&
        (spatialContext.units === undefined || spatialContext.units === 'meters') &&
        spatialContext.frame === undefined,
      contextRequirement
    );
    this.spatialContext = resolveGPUSpatialContext(id, spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      units: ['meters']
    });

    validateSinglePackedView(boxes, ['uint32'], identity, 'boxes');
    const boxWords = objectCount * BOX.strideWords;
    validateRequirement(id, boxes.length >= boxWords, `boxes must have at least ${boxWords} rows`);
    validateSinglePackedView(sourceToTarget, ['float32'], identity, 'sourceToTarget');
    const poseCount = sourceToTarget.length / GPU_POSE_RECORD_LAYOUT.wordCount;
    validateCapacity(
      id,
      `sourceToTarget pose count (whole ${GPU_POSE_RECORD_LAYOUT.wordCount}-word records)`,
      poseCount,
      1,
      GPU_OBJECT_BOX_TRANSFORM_MAXIMUM_OBJECTS
    );
    if (poseIndices === undefined) {
      validateViewLength(
        id,
        'sourceToTarget without poseIndices',
        sourceToTarget,
        GPU_POSE_RECORD_LAYOUT.wordCount
      );
    } else {
      validateSinglePackedView(poseIndices, ['uint32'], identity, 'poseIndices');
      validateViewLength(id, 'poseIndices', poseIndices, objectCount);
    }
    if (parameters !== undefined) {
      validateSinglePackedView(parameters, ['float32'], identity, 'parameters');
      validateViewLength(id, 'parameters', parameters, GPU_OBJECT_BOX_TRANSFORM_PARAMETER_LENGTH);
    }

    validateRequirement(
      id,
      typeof captured.output === 'object' && captured.output !== null,
      'output must supply boxes'
    );
    const {
      boxes: outputBoxes,
      sourceRows,
      status: declaredStatus
    } = captureConstructionFields(captured.output, ['boxes', 'sourceRows', 'status']);
    validateSinglePackedView(outputBoxes, ['uint32'], identity, 'output.boxes');
    const minimumOutputWords = merge ? BOX.strideWords : boxWords;
    validateRequirement(
      id,
      outputBoxes.length >= minimumOutputWords,
      `output.boxes must have at least ${minimumOutputWords} rows`
    );
    const outputCapacity = Math.min(objectCount, Math.floor(outputBoxes.length / BOX.strideWords));
    const geometryDestinations = {'output.boxes': outputBoxes, 'output.sourceRows': sourceRows};
    const statusDestinations: Record<string, GraphDataView> = {};
    if (merge) {
      validateRequirement(
        id,
        sourceRows !== undefined,
        'output.sourceRows must supply a packed uint32 view in merge mode'
      );
      validateSinglePackedView(sourceRows, ['uint32'], identity, 'output.sourceRows');
      validateRequirement(
        id,
        sourceRows.length >= outputCapacity,
        `output.sourceRows must have at least ${outputCapacity} rows`
      );
      validateRequirement(
        id,
        typeof declaredStatus === 'object' && declaredStatus !== null,
        'output.status in merge mode must supply count, requiredCount, overflow and approximation'
      );
      const status = captureWritableStatusFields(identity, declaredStatus, MERGE_STATUS_FIELDS);
      for (const field of MERGE_STATUS_FIELDS) {
        const path = `output.status.${field}`;
        validateSinglePackedView(status[field], ['uint32'], identity, path);
        validateViewLength(id, path, status[field], 1);
        statusDestinations[path] = status[field];
      }
      this.mergeOutput = {capacity: outputCapacity, sourceRows, status};
    } else {
      validateRequirement(
        id,
        sourceRows === undefined && declaredStatus === undefined,
        'output.sourceRows and output.status require merge enabled'
      );
    }

    this.inputs = {boxes, sourceToTarget, poseIndices};
    const inputViews = {...this.inputs, parameters};
    const writable = {...geometryDestinations, ...statusDestinations};
    validateGraphOutputsDisjointFromInputs(id, writable, inputViews);
    // Only co-bound views need separate aligned ranges. Every output needs a separate logical range.
    validateDisjointWritableViews(id, writable, {separateDispatches: true});
    validateDisjointWritableViews(id, geometryDestinations);
    validateDisjointWritableViews(id, statusDestinations);
    this.graphViews = {...inputViews, ...writable};
    this.outputBoxes = outputBoxes;
    this.objectCount = objectCount;
    this.poseCount = poseCount;
    const defaultParameters = getGPUObjectBoxTransformParameterValues(captured, id);
    this.frameParameters = parameters ?? defaultParameters;
    this.estimatedCommandNodeCount = merge ? MERGE_COMMAND_NODE_BUDGET : parameters ? 1 : 2;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, Object.values(this.graphViews));
    validateGraphChunkBindingRanges(graph, this.id, this.graphViews);
    if (this.mergeOutput) {
      validateGPUStorageBindingByteLength(
        graph.device,
        this.id,
        'transformed box records',
        this.objectCount * BOX.strideBytes,
        'reduce objectCount'
      );
    }
    return getObjectBoxTransformNodes(graph, this.id, {
      ...this.inputs,
      outputBoxes: this.outputBoxes,
      mergeOutput: this.mergeOutput,
      objectCount: this.objectCount,
      poseCount: this.poseCount,
      frameParameters: this.frameParameters
    });
  }
}
