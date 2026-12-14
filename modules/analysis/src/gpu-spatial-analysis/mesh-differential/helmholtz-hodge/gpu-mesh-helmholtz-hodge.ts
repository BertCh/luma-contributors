// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUSolverStatusPort} from '../../../analysis-core/contracts/inference';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import type {GPUCompletenessStatusPort} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {MESH_FACE_WORD_COUNT} from '../mesh-differential-kernels';
import {
  getMeshDifferentialEntryCapacity,
  MESH_DIFFERENTIAL_MAXIMUM_ITERATIONS,
  MESH_DIFFERENTIAL_MAXIMUM_TRIANGLE_COUNT,
  MESH_DIFFERENTIAL_MAXIMUM_VERTEX_COUNT
} from '../mesh-differential-parameters';
import {buildMeshHelmholtzHodgeNodes} from './mesh-helmholtz-hodge-nodes';
import {
  MESH_HODGE_DEFAULT_ITERATIONS,
  MESH_HODGE_DEFAULT_TOLERANCE_SQUARED,
  MESH_HODGE_FIXED_NODE_ALLOWANCE,
  MESH_HODGE_ID,
  MESH_HODGE_MAXIMUM_TOLERANCE_SQUARED,
  MESH_HODGE_MINIMUM_TOLERANCE_SQUARED,
  MESH_HODGE_NODES_PER_ITERATION,
  MESH_HODGE_OPERATION,
  MESH_HODGE_STATUS_FIELDS
} from './mesh-helmholtz-hodge-parameters';

export type GPUMeshHelmholtzHodgeStatus = Required<
  Pick<GPUSolverStatusPort & GPUCompletenessStatusPort, (typeof MESH_HODGE_STATUS_FIELDS)[number]>
>;

export type GPUMeshHelmholtzHodgeOutput = {
  /** Piecewise-linear potential at vertices, zero at the lowest vertex ID of each component. */
  potential: GraphDataView<'float32'>;
  /** Tangential gradient in ambient Cartesian coordinates, one vector per triangle. */
  gradient: GraphDataView<'float32x3'>;
  /** Original vector minus gradient, one vector per triangle. */
  residual: GraphDataView<'float32x3'>;
  /** One float32 row: squared Euclidean norm of the integrated weak residual at all vertices. */
  residualSquared: GraphDataView<'float32'>;
  /** Four one-row uint32 views. See MESH_HODGE_CODE for failure codes. */
  status: GPUMeshHelmholtzHodgeStatus;
};

export type GPUMeshHelmholtzHodgeProps = {
  id?: string;
  /** Native linear Cartesian coordinates, with the mesh intrinsic metric from its XYZ embedding. */
  spatialContext?: GPUSpatialContext;
  positions: GraphDataView<'float32x3'>;
  /** Vertex index triplets. Either winding is accepted. */
  triangles: GraphDataView<'uint32x3'>;
  /** Ambient Cartesian vectors, one constant vector per triangle. */
  faceVectors: GraphDataView<'float32x3'>;
  /** PCG round budget, from 1 through 128. Default 64. */
  maximumIterations?: number;
  /** Absolute tolerance on output.residualSquared. Default 1e-12. Changing it rebuilds the graph. */
  toleranceSquared?: number;
  output: GPUMeshHelmholtzHodgeOutput;
};

/**
 * Area-weighted L2 projection of a piecewise-constant triangle field onto gradients of continuous
 * piecewise-linear vertex potentials. The natural boundary condition matches the tangential
 * co-normal flux of the input along open boundaries in the weak sense. The residual is weakly
 * divergence-free up to solver tolerance. Any ambient normal component stays in the residual.
 *
 * Each vertex-connected component uses a zero potential at its lowest vertex ID. An isolated
 * vertex has zero potential. Every triangle must pass the existing mesh assembly checks.
 * Complete and converged are one only for a finite projection meeting the measured weak residual
 * tolerance. A finite PCG budget exit publishes the current iterate with iterationLimitReached
 * set. Fatal status codes publish NaN for every result word. Component-labeling exhaustion also
 * sets iterationLimitReached, since the available labels cannot certify the gauge.
 * All result views are caller-owned.
 *
 * Compile-time: context, port identities and shapes, maximumIterations, toleranceSquared.
 * The tolerance is a per-frame parameter contract exception. Published GPUJacobiPCG accepts a
 * host tolerance, so changing it rebuilds the graph. The initial solve rejects free-row loads
 * above 2^63 / sqrt(vertexCount) to keep their squared norm representable in float32.
 * Per-frame: all view contents, including geometry, topology and vectors.
 */
export class GPUMeshHelmholtzHodge implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPUMeshHelmholtzHodgeProps>;
  private readonly maximumIterations: number;
  private readonly toleranceSquared: number;

  constructor(props: GPUMeshHelmholtzHodgeProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'positions',
      'triangles',
      'faceVectors',
      'maximumIterations',
      'toleranceSquared',
      'output'
    ]);
    const id = captured.id ?? MESH_HODGE_ID;
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(id, captured.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });
    validateRequirement(
      id,
      captured.output && typeof captured.output === 'object',
      'output must be an object'
    );
    const output = captureConstructionFields(captured.output, [
      'potential',
      'gradient',
      'residual',
      'residualSquared',
      'status'
    ]);
    validateRequirement(
      id,
      output.status && typeof output.status === 'object',
      'output.status must be an object'
    );
    const status = captureWritableStatusFields(id, output.status, MESH_HODGE_STATUS_FIELDS);
    this.props = Object.freeze({
      ...captured,
      spatialContext: this.spatialContext,
      output: Object.freeze({...output, status})
    });

    const identity = {id, contributor: MESH_HODGE_OPERATION};
    validateSinglePackedView(captured.positions, ['float32x3'], identity, 'positions');
    validateSinglePackedView(captured.triangles, ['uint32x3'], identity, 'triangles');
    const vertexCount = captured.positions.length;
    const triangleCount = captured.triangles.length;
    validateCapacity(
      id,
      'positions.length',
      vertexCount,
      3,
      MESH_DIFFERENTIAL_MAXIMUM_VERTEX_COUNT
    );
    validateCapacity(
      id,
      'triangles.length',
      triangleCount,
      1,
      MESH_DIFFERENTIAL_MAXIMUM_TRIANGLE_COUNT
    );
    const validatePort = (
      path: string,
      view: GraphDataView,
      format: GraphDataView['format'],
      length: number
    ) => {
      validateSinglePackedView(view, [format], identity, path);
      validateViewLength(id, path, view, length);
    };
    validatePort('faceVectors', captured.faceVectors, 'float32x3', triangleCount);
    validatePort('output.potential', output.potential, 'float32', vertexCount);
    validatePort('output.gradient', output.gradient, 'float32x3', triangleCount);
    validatePort('output.residual', output.residual, 'float32x3', triangleCount);
    validatePort('output.residualSquared', output.residualSquared, 'float32', 1);
    for (const field of MESH_HODGE_STATUS_FIELDS) {
      validatePort(`output.status.${field}`, status[field], 'uint32', 1);
    }
    this.maximumIterations = captured.maximumIterations ?? MESH_HODGE_DEFAULT_ITERATIONS;
    validateCapacity(
      id,
      'maximumIterations',
      this.maximumIterations,
      1,
      MESH_DIFFERENTIAL_MAXIMUM_ITERATIONS
    );
    const toleranceSquared = captured.toleranceSquared ?? MESH_HODGE_DEFAULT_TOLERANCE_SQUARED;
    validateFiniteNumber(
      id,
      'toleranceSquared',
      toleranceSquared,
      MESH_HODGE_MINIMUM_TOLERANCE_SQUARED,
      MESH_HODGE_MAXIMUM_TOLERANCE_SQUARED
    );
    this.toleranceSquared = Math.fround(toleranceSquared);

    const {inputs, outputs} = getMeshHodgeViews(this.props);
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(
      id,
      {'output.gradient': output.gradient, 'output.residual': output.residual},
      {strictAlignedBindings: true}
    );
    validateDisjointWritableViews(
      id,
      {
        'output.residualSquared': output.residualSquared,
        ...Object.fromEntries(
          MESH_HODGE_STATUS_FIELDS.map(field => [`output.status.${field}`, status[field]])
        )
      },
      {strictAlignedBindings: true}
    );
    this.estimatedCommandNodeCount =
      MESH_HODGE_FIXED_NODE_ALLOWANCE + MESH_HODGE_NODES_PER_ITERATION * this.maximumIterations;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {inputs, outputs} = getMeshHodgeViews(props);
    validateGraphChunkBindingRanges(graph, id, {...inputs, ...outputs});
    const {limits} = graph.device;
    validateMaximumCount(
      id,
      'storage bindings per mesh kernel',
      8,
      limits.maxStorageBuffersPerShaderStage
    );
    validateMaximumCount(
      id,
      'mesh workgroup size',
      256,
      Math.min(limits.maxComputeWorkgroupSizeX, limits.maxComputeInvocationsPerWorkgroup)
    );
    const vertexCount = props.positions.length;
    const triangleCount = props.triangles.length;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'mesh CSR and sort scratch',
      4 * getMeshDifferentialEntryCapacity(vertexCount, triangleCount),
      'reduce positions.length or triangles.length'
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'mesh face geometry and vector scratch',
      4 * MESH_FACE_WORD_COUNT * triangleCount,
      'reduce triangles.length'
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'mesh vertex scratch',
      8 * vertexCount,
      'reduce positions.length'
    );
    return buildMeshHelmholtzHodgeNodes(
      graph,
      id,
      props,
      this.maximumIterations,
      this.toleranceSquared
    );
  }
}

function getMeshHodgeViews(props: GPUMeshHelmholtzHodgeProps) {
  const {positions, triangles, faceVectors, output} = props;
  return {
    inputs: {positions, triangles, faceVectors},
    outputs: {
      'output.potential': output.potential,
      'output.gradient': output.gradient,
      'output.residual': output.residual,
      'output.residualSquared': output.residualSquared,
      'output.status.code': output.status.code,
      'output.status.complete': output.status.complete,
      'output.status.converged': output.status.converged,
      'output.status.iterationLimitReached': output.status.iterationLimitReached
    }
  };
}
