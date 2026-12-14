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
  GPUApproximationStatusPort,
  GPUCardinalityPort,
  GPUIterationStatusPort,
  GPUOverflowStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  PLANE_MEMBERSHIP_WORDS_PER_TILE,
  PLANE_PROPOSAL_WORDS,
  PLANE_SCORE_WORDS
} from './plane-segmentation-kernels';
import {
  PLANE_SEGMENTATION_COMMAND_NODE_BUDGET,
  getPlaneScoreTileCount,
  getPlaneSegmentationNodes
} from './plane-segmentation-nodes';
import {
  GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ITERATIONS,
  GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS,
  GPU_POINT_CLOUD_PLANE_SEGMENTATION_PARAMETER_LENGTH,
  PLANE_SEGMENTATION_ID,
  packPlaneSegmentationParameters,
  type GPUPointCloudPlaneSegmentationSettings
} from './plane-segmentation-parameters';

/** All fields are required one-row uint32 views. */
export type GPUPointCloudPlaneSegmentationStatus = Required<
  GPUCardinalityPort & GPUOverflowStatusPort & GPUIterationStatusPort & GPUApproximationStatusPort
> & {
  /**
   * 0 valid; 1 degenerate (fewer than three input rows or no usable sampled triangle);
   * 2 a usable proposal was sampled but fewer than three rows supported the winner;
   * 3 invalid per-frame parameter words on a cloud with at least three rows.
   */
  code: GPUStatusScalar;
};

/** Caller-owned destinations, rewritten each submission except for unused sourceRows. */
export type GPUPointCloudPlaneSegmentationOutput = {
  /** Ascending input row indices in [0, status.count). Tail rows are unspecified. */
  sourceRows: GraphDataView<'uint32'>;
  /** One row [nx, ny, nz, offset], or NaNs. Offset is rounded separately from the normal. */
  coefficients: GraphDataView<'float32x4'>;
  /** Sampled XYZ, or NaNs. Use abs(dot(normal, XYZ - anchor)) for membership and residuals. */
  anchor: GraphDataView<'float32x3'>;
  /** One row: RMS orthogonal residual over the full winning support, or NaN. */
  rootMeanSquareError: GraphDataView<'float32'>;
  /** One row: 1 for a usable plane, even if sourceRows overflowed; otherwise 0. */
  validity: GPUStatusScalar;
  /** Compact output bounds, proposal budget, and outcome. */
  status: GPUPointCloudPlaneSegmentationStatus;
};

export type GPUPointCloudPlaneSegmentationProps = GPUPointCloudPlaneSegmentationSettings & {
  /** Graph node and resource prefix. Defaults to gpu-pointcloud-plane-segmentation. */
  id?: string;
  /** Packed local Cartesian XYZ. Nonfinite coordinates or magnitudes above 2^120 are excluded. */
  positions: GraphDataView<'float32x3'>;
  /** Optional one uint32 per input row. Zero excludes the row. */
  mask?: GraphDataView<'uint32'>;
  /**
   * Optional row-aligned normals, e.g. GPUPointCloudFeatures output. Orientation is ignored.
   * A nonfinite normal or one with maximum component magnitude outside [2^-60, 2^120] is excluded.
   */
  normals?: GraphDataView<'float32x3'>;
  /** Optional GPUPointCloudFeatures row status. Every nonzero word excludes that normal and row. */
  normalStatus?: GraphDataView<'uint32'>;
  /** Local planar/native context with the same linear units on all three axes. */
  spatialContext?: GPUSpatialContext;
  /** Number of independent sampled triples, 1–256. Defaults to 128. */
  maximumIterations?: number;
  /** Three packed uint32 parameter words. Overrides the literal seed and thresholds. */
  parameters?: GraphDataView<'uint32'>;
  output: GPUPointCloudPlaneSegmentationOutput;
};

export const PLANE_SEGMENTATION_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'approximation',
  'code'
] as const satisfies readonly (keyof GPUPointCloudPlaneSegmentationStatus)[];

/**
 * Searches for one plane with bounded, seeded three-row proposals and parallel orthogonal scoring.
 * Ranking maximizes support, minimizes summed squared inlier residual, then picks the earliest
 * proposal. The normal has unit length to float32 precision; its largest-magnitude component is
 * positive, resolving axis ties in X, Y, Z order. The coefficients come from the selected triangle.
 *
 * Compile-time: all view shapes and optional ports, maximumIterations and spatialContext.
 * Per-frame: view contents, including the seed, threshold and normal angle in parameters.
 * Without parameters, the validated literal values are uploaded by the compiled graph.
 *
 * The graph evaluates the entire proposal batch. A frame with at least three input rows and usable
 * parameters reports iterationCount = maximumIterations, iterationLimitReached = 1,
 * approximation = 1 and converged = 0. Short clouds and bad parameters report zero attempts.
 * A limited batch can miss a stronger plane, especially with many excluded rows. Scratch is
 * graph-owned. The caller supplies results and handles submission, synchronization and readback.
 */
export class GPUPointCloudPlaneSegmentation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount = PLANE_SEGMENTATION_COMMAND_NODE_BUDGET;
  private readonly props: Readonly<
    Pick<
      GPUPointCloudPlaneSegmentationProps,
      'positions' | 'mask' | 'normals' | 'normalStatus' | 'output'
    >
  >;
  private readonly inputViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly outputViews: Readonly<Record<string, GraphDataView>>;
  private readonly maximumIterations: number;
  private readonly perFrameParameters: GraphDataView<'uint32'> | Uint32Array;

  constructor(inputProps: GPUPointCloudPlaneSegmentationProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'positions',
      'mask',
      'normals',
      'normalStatus',
      'spatialContext',
      'maximumIterations',
      'seed',
      'distanceThreshold',
      'maximumNormalAngleDegrees',
      'parameters',
      'output'
    ]);
    const {positions, mask, normals, normalStatus, parameters} = captured;
    const id = captured.id ?? PLANE_SEGMENTATION_ID;
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(id, captured.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      measure: 'distance'
    });
    validateRequirement(
      id,
      captured.output && typeof captured.output === 'object',
      'output must be a record of caller-owned views'
    );
    const outputFields = captureConstructionFields(captured.output, [
      'sourceRows',
      'coefficients',
      'anchor',
      'rootMeanSquareError',
      'validity',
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
      PLANE_SEGMENTATION_STATUS_FIELDS,
      key => `output.status.${String(key)} is unsupported`
    );
    const status = captureConstructionFields(outputFields.status, PLANE_SEGMENTATION_STATUS_FIELDS);
    const output = Object.freeze({...outputFields, status});
    const identity = {id, contributor: PLANE_SEGMENTATION_ID};
    validateSinglePackedView(positions, ['float32x3'], identity, 'positions');
    validateCapacity(
      id,
      'positions.length',
      positions.length,
      0,
      GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS,
      'GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS'
    );
    validateRequirement(
      id,
      normalStatus === undefined || normals !== undefined,
      'normalStatus requires normals'
    );
    validateRequirement(
      id,
      captured.maximumNormalAngleDegrees === undefined || normals !== undefined,
      'maximumNormalAngleDegrees requires normals'
    );
    if (mask !== undefined) {
      validateSinglePackedView(mask, ['uint32'], identity, 'mask');
      validateViewLength(id, 'mask', mask, positions.length);
    }
    if (normals !== undefined) {
      validateSinglePackedView(normals, ['float32x3'], identity, 'normals');
      validateViewLength(id, 'normals', normals, positions.length);
    }
    if (normalStatus !== undefined) {
      validateSinglePackedView(normalStatus, ['uint32'], identity, 'normalStatus');
      validateViewLength(id, 'normalStatus', normalStatus, positions.length);
    }
    if (parameters !== undefined) {
      validateSinglePackedView(parameters, ['uint32'], identity, 'parameters');
      validateViewLength(
        id,
        'parameters',
        parameters,
        GPU_POINT_CLOUD_PLANE_SEGMENTATION_PARAMETER_LENGTH
      );
    }
    validateSinglePackedView(output.sourceRows, ['uint32'], identity, 'output.sourceRows');
    validateCapacity(
      id,
      'output.sourceRows.length',
      output.sourceRows.length,
      0,
      GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS,
      'GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS'
    );
    validateSinglePackedView(output.coefficients, ['float32x4'], identity, 'output.coefficients');
    validateViewLength(id, 'output.coefficients', output.coefficients, 1);
    validateSinglePackedView(output.anchor, ['float32x3'], identity, 'output.anchor');
    validateViewLength(id, 'output.anchor', output.anchor, 1);
    validateSinglePackedView(
      output.rootMeanSquareError,
      ['float32'],
      identity,
      'output.rootMeanSquareError'
    );
    validateViewLength(id, 'output.rootMeanSquareError', output.rootMeanSquareError, 1);
    validateSinglePackedView(output.validity, ['uint32'], identity, 'output.validity');
    validateViewLength(id, 'output.validity', output.validity, 1);

    const outputs: Record<string, GraphDataView> = {
      'output.sourceRows': output.sourceRows,
      'output.coefficients': output.coefficients,
      'output.anchor': output.anchor,
      'output.rootMeanSquareError': output.rootMeanSquareError,
      'output.validity': output.validity
    };
    for (const field of PLANE_SEGMENTATION_STATUS_FIELDS) {
      const name = `output.status.${field}`;
      validateSinglePackedView(status[field], ['uint32'], identity, name);
      validateViewLength(id, name, status[field], 1);
      outputs[name] = status[field];
    }
    const inputs = {positions, mask, normals, normalStatus, parameters};
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(id, {
      'output.coefficients': output.coefficients,
      'output.anchor': output.anchor,
      'output.rootMeanSquareError': output.rootMeanSquareError
    });
    validateDisjointWritableViews(id, {
      'output.status.count': status.count,
      'output.status.requiredCount': status.requiredCount,
      'output.status.overflow': status.overflow,
      'output.validity': output.validity
    });
    validateDisjointWritableViews(id, {
      'output.status.code': status.code,
      'output.status.iterationCount': status.iterationCount,
      'output.status.converged': status.converged,
      'output.status.iterationLimitReached': status.iterationLimitReached,
      'output.status.approximation': status.approximation
    });
    this.inputViews = Object.freeze(inputs);
    this.outputViews = Object.freeze(outputs);
    this.maximumIterations = captured.maximumIterations ?? 128;
    validateCapacity(
      id,
      'maximumIterations',
      this.maximumIterations,
      1,
      GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ITERATIONS,
      'GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ITERATIONS'
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    const literalParameters = packPlaneSegmentationParameters(id, captured);
    this.perFrameParameters = parameters ?? literalParameters;
    this.props = Object.freeze({positions, mask, normals, normalStatus, output});
  }

  getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>): GPUCommandNode<Parameters>[] {
    const pointCount = this.props.positions.length;
    const hasProposals = pointCount >= 3;
    const {sourceRows} = this.props.output;
    validateGraphViewsBelongToGraph(this.id, graph, [
      ...Object.values(this.inputViews),
      ...Object.values(this.outputViews)
    ]);
    validateGraphChunkBindingRanges(graph, this.id, {
      ...this.outputViews,
      'output.sourceRows': hasProposals && sourceRows.length > 0 ? sourceRows : undefined,
      ...(hasProposals ? this.inputViews : {})
    });
    if (hasProposals) {
      const wordBytes = Uint32Array.BYTES_PER_ELEMENT;
      const scoreGroupCount = this.maximumIterations * getPlaneScoreTileCount(pointCount);
      const bindings = {
        'proposal storage': this.maximumIterations * PLANE_PROPOSAL_WORDS * wordBytes,
        'score tiles': scoreGroupCount * PLANE_SCORE_WORDS * wordBytes,
        'proposal memberships': scoreGroupCount * PLANE_MEMBERSHIP_WORDS_PER_TILE * wordBytes,
        'inlier flags and scan prefixes (each)': pointCount * wordBytes
      };
      for (const [name, byteLength] of Object.entries(bindings)) {
        validateGPUStorageBindingByteLength(
          graph.device,
          this.id,
          name,
          byteLength,
          'reduce positions.length or maximumIterations'
        );
      }
    }
    return getPlaneSegmentationNodes(
      graph,
      this.id,
      this.props,
      this.maximumIterations,
      this.perFrameParameters
    );
  }
}
