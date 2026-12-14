// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUSolverStatusPort} from '../../analysis-core/contracts/inference';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {MESH_FACE_WORD_COUNT} from './mesh-differential-kernels';
import {buildMeshDifferentialNodes} from './mesh-differential-nodes';
import {
  getMeshDifferentialEntryCapacity,
  MESH_DIFFERENTIAL_DEFAULT_TOLERANCE_SQUARED,
  MESH_DIFFERENTIAL_MAXIMUM_ITERATIONS,
  MESH_DIFFERENTIAL_MAXIMUM_TRIANGLE_COUNT,
  MESH_DIFFERENTIAL_MAXIMUM_VERTEX_COUNT,
  MESH_DIFFERENTIAL_PARAMETER_LENGTH
} from './mesh-differential-parameters';
import {buildMeshHeatGeodesicNodes} from './mesh-heat-geodesic-nodes';

const ASSEMBLY_STATUS_FIELDS = ['code', 'complete', 'invalidCount'] as const;
const GEODESIC_STATUS_FIELDS = [
  'code',
  'complete',
  'converged',
  'iterationLimitReached',
  'approximation'
] as const;

/** Covers assembly primitives, component labeling, PCG setup and the potential minimum. */
const MESH_FIXED_NODE_ALLOWANCE = 1024;
/** Per solve and round, including gated dot products and every 4096-vertex SpMV block. */
const MESH_NODES_PER_SOLVE_ITERATION = 96;
const MESH_DEFAULT_ITERATIONS = 64;

export type GPUMeshDifferentialStatus = Required<
  Pick<
    GPUSolverStatusPort & GPUCompletenessStatusPort & GPUInvalidStatusPort,
    (typeof ASSEMBLY_STATUS_FIELDS)[number]
  >
>;

export type GPUMeshHeatGeodesicStatus = Required<
  Pick<
    GPUSolverStatusPort & GPUCompletenessStatusPort & GPUApproximationStatusPort,
    (typeof GEODESIC_STATUS_FIELDS)[number]
  >
>;

export type GPUMeshHeatGeodesicOptions = {
  /** Per-frame packed [sourceVertex, timeStep]. See getGPUMeshDifferentialParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Budget for each PCG solve, 1..128. Default 64. */
  maximumIterations?: number;
  /**
   * Absolute squared residual tolerance in the scaled systems. Default 1e-12.
   * Compile-time integration exception: published GPUJacobiPCG takes a host number.
   */
  toleranceSquared?: number;
};

export type GPUMeshHeatGeodesicOutput = {
  /** One approximate distance per vertex in native units, shifted by the component minimum. */
  distance: GraphDataView<'float32'>;
  /** One for a finite estimate in the source component, including a finite budget exit. */
  validity: GraphDataView<'uint32'>;
  status: GPUMeshHeatGeodesicStatus;
};

export type GPUMeshDifferentialOperatorsOutput = {
  /**
   * Float32 coefficients of the positive semidefinite cotangent stiffness K in exact arithmetic.
   * The strong Laplacian is −M⁻¹K. Consume the matrix only when status.code is zero.
   */
  laplacian: {
    rowOffsets: GraphDataView<'uint32'>;
    columnIndices: GraphDataView<'uint32'>;
    values: GraphDataView<'float32'>;
  };
  /** Diagonal of the lumped mass matrix, in squared coordinate units. */
  mass: GraphDataView<'float32'>;
  /** Tangential gradient per triangle, in triangle input order. */
  gradient?: GraphDataView<'float32x3'>;
  /** Mass-normalized negative adjoint of the gradient, one scalar per vertex. */
  divergence?: GraphDataView<'float32'>;
  geodesic?: GPUMeshHeatGeodesicOutput;
  status: GPUMeshDifferentialStatus;
};

export type GPUMeshDifferentialOperatorsProps = {
  id?: string;
  /** The native linear Cartesian context of the embedded mesh. Defaults to native. */
  spatialContext?: GPUSpatialContext;
  /** Packed XYZ coordinates. The supplied embedding defines the piecewise-flat intrinsic metric. */
  positions: GraphDataView<'float32x3'>;
  /** Packed vertex-index triplets. Either winding is accepted. */
  triangles: GraphDataView<'uint32x3'>;
  /** A scalar field per vertex. Required with output.gradient. */
  vertexValues?: GraphDataView<'float32'>;
  /** An ambient XYZ vector field per triangle. Required with output.divergence. */
  faceVectors?: GraphDataView<'float32x3'>;
  /** Optional heat-method geodesics. Required with output.geodesic. */
  geodesic?: GPUMeshHeatGeodesicOptions;
  output: GPUMeshDifferentialOperatorsOutput;
};

/**
 * Assembles the cotangent stiffness and lumped area mass of a piecewise-flat triangle mesh.
 * Each CSR row has sorted distinct columns and an explicit diagonal, including isolated
 * vertices. Only the prefix ending at rowOffsets[vertexCount] contains entries. Invalid faces
 * (bad indices, repeated corners, nonfinite coordinates, or a degenerate or out-of-scale
 * triangle) are omitted and counted. At most 128 retained triangles may meet at one vertex.
 * Assembly status.code is 1 on excess valence, which makes the bounded CSR/mass unusable.
 * It is 2 when float32 cannot resolve local stiffness or loses an entire diagonal contribution,
 * which makes the CSR unusable. Code 0 and complete certify assembly of every supplied face.
 *
 * Optional fields provide the piecewise-linear gradient and weak divergence: invalid faces or
 * nonfinite vertex observations have NaN gradients. Gradient differences and results must
 * fit float32, or the gradient is NaN. Vertices with zero mass or nonfinite incident face
 * vectors have NaN divergence. The fields do not affect assembly status.
 *
 * Optional single-source heat geodesics use natural boundary conditions for heat and ground the
 * source in the Poisson system. The public field uses one additive shift to put its minimum at
 * zero. Unseeded components and isolated vertices have NaN distances. Geodesic status.code is 0
 * for ordinary estimates. Codes 1 through 9 identify invalid parameters, an isolated source,
 * unsupported mesh assembly, component budget exhaustion, heat solver failure, Poisson solver
 * failure, nonfinite distances, unresolved heat directions and material source undershoot.
 * Codes 8 and 9 retain finite estimates and clear completeness. Complete also requires both
 * solves to converge and every supplied face to participate in the mesh. PCG budget exhaustion
 * publishes the finite last estimate. Approximation marks heat-method estimates.
 *
 * Compile-time: context, port presence and shapes, maximumIterations and toleranceSquared.
 * Per-frame: all view contents, including XYZ, topology, fields, heat source and time step.
 * The caller owns every output. Each port is a packed view and writes its entire declared range.
 */
export class GPUMeshDifferentialOperators implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPUMeshDifferentialOperatorsProps>;
  private readonly maximumIterations: number;
  private readonly toleranceSquared: number;

  constructor(props: GPUMeshDifferentialOperatorsProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'positions',
      'triangles',
      'vertexValues',
      'faceVectors',
      'geodesic',
      'output'
    ]);
    const id = captured.id ?? 'mesh-differential-operators';
    this.id = id;
    const identity = {id, contributor: 'GPUMeshDifferentialOperators'};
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
      'laplacian',
      'mass',
      'gradient',
      'divergence',
      'geodesic',
      'status'
    ]);
    validateRequirement(
      id,
      output.laplacian && typeof output.laplacian === 'object',
      'output.laplacian must be an object'
    );
    validateRequirement(
      id,
      output.status && typeof output.status === 'object',
      'output.status must be an object'
    );
    const laplacian = captureConstructionFields(output.laplacian, [
      'rowOffsets',
      'columnIndices',
      'values'
    ]);
    const status = captureWritableStatusFields(id, output.status, ASSEMBLY_STATUS_FIELDS);
    validateRequirement(
      id,
      (captured.vertexValues === undefined) === (output.gradient === undefined),
      'vertexValues and output.gradient must be supplied together'
    );
    validateRequirement(
      id,
      (captured.faceVectors === undefined) === (output.divergence === undefined),
      'faceVectors and output.divergence must be supplied together'
    );
    validateRequirement(
      id,
      (captured.geodesic === undefined) === (output.geodesic === undefined),
      'geodesic and output.geodesic must be supplied together'
    );
    if (captured.geodesic !== undefined) {
      validateRequirement(
        id,
        captured.geodesic !== null && typeof captured.geodesic === 'object',
        'geodesic must be an object'
      );
    }
    if (output.geodesic !== undefined) {
      validateRequirement(
        id,
        output.geodesic !== null && typeof output.geodesic === 'object',
        'output.geodesic must be an object'
      );
    }
    const geodesic =
      captured.geodesic &&
      captureConstructionFields(captured.geodesic, [
        'parameters',
        'maximumIterations',
        'toleranceSquared'
      ]);
    const geodesicOutput =
      output.geodesic &&
      captureConstructionFields(output.geodesic, ['distance', 'validity', 'status']);
    if (geodesicOutput) {
      validateRequirement(
        id,
        geodesicOutput.status && typeof geodesicOutput.status === 'object',
        'output.geodesic.status must be an object'
      );
    }
    const capturedGeodesicOutput =
      geodesicOutput &&
      Object.freeze({
        ...geodesicOutput,
        status: captureWritableStatusFields(
          id,
          geodesicOutput.status,
          GEODESIC_STATUS_FIELDS,
          'output.geodesic.status'
        )
      });
    this.props = Object.freeze({
      ...captured,
      spatialContext: this.spatialContext,
      geodesic,
      output: Object.freeze({...output, laplacian, status, geodesic: capturedGeodesicOutput})
    });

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
    const capacity = getMeshDifferentialEntryCapacity(vertexCount, triangleCount);
    const validatePort = (
      path: string,
      view: GraphDataView,
      format: GraphDataView['format'],
      length: number
    ) => {
      validateSinglePackedView(view, [format], identity, path);
      validateViewLength(id, path, view, length);
    };
    validatePort('output.laplacian.rowOffsets', laplacian.rowOffsets, 'uint32', vertexCount + 1);
    validatePort('output.laplacian.columnIndices', laplacian.columnIndices, 'uint32', capacity);
    validatePort('output.laplacian.values', laplacian.values, 'float32', capacity);
    validatePort('output.mass', output.mass, 'float32', vertexCount);
    for (const field of ASSEMBLY_STATUS_FIELDS)
      validatePort(`output.status.${field}`, status[field], 'uint32', 1);
    if (captured.vertexValues !== undefined && output.gradient !== undefined) {
      validatePort('vertexValues', captured.vertexValues, 'float32', vertexCount);
      validatePort('output.gradient', output.gradient, 'float32x3', triangleCount);
    }
    if (captured.faceVectors !== undefined && output.divergence !== undefined) {
      validatePort('faceVectors', captured.faceVectors, 'float32x3', triangleCount);
      validatePort('output.divergence', output.divergence, 'float32', vertexCount);
    }

    this.maximumIterations = geodesic?.maximumIterations ?? MESH_DEFAULT_ITERATIONS;
    const toleranceSquared =
      geodesic?.toleranceSquared ?? MESH_DIFFERENTIAL_DEFAULT_TOLERANCE_SQUARED;
    if (geodesic && capturedGeodesicOutput) {
      validateCapacity(
        id,
        'geodesic.maximumIterations',
        this.maximumIterations,
        1,
        MESH_DIFFERENTIAL_MAXIMUM_ITERATIONS
      );
      validateFiniteNumber(id, 'geodesic.toleranceSquared', toleranceSquared, 0);
      validatePort(
        'geodesic.parameters',
        geodesic.parameters,
        'float32',
        MESH_DIFFERENTIAL_PARAMETER_LENGTH
      );
      validatePort(
        'output.geodesic.distance',
        capturedGeodesicOutput.distance,
        'float32',
        vertexCount
      );
      validatePort(
        'output.geodesic.validity',
        capturedGeodesicOutput.validity,
        'uint32',
        vertexCount
      );
      for (const field of GEODESIC_STATUS_FIELDS) {
        validatePort(
          `output.geodesic.status.${field}`,
          capturedGeodesicOutput.status[field],
          'uint32',
          1
        );
      }
    }
    this.toleranceSquared = Math.fround(toleranceSquared);
    const {inputs, outputs} = getMeshViews(this.props);
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(
      id,
      {
        'output.status.code': status.code,
        'output.status.complete': status.complete,
        'output.status.invalidCount': status.invalidCount
      },
      {strictAlignedBindings: true}
    );
    if (capturedGeodesicOutput) {
      validateDisjointWritableViews(
        id,
        {
          'output.geodesic.distance': capturedGeodesicOutput.distance,
          'output.geodesic.validity': capturedGeodesicOutput.validity
        },
        {strictAlignedBindings: true}
      );
      validateDisjointWritableViews(
        id,
        Object.fromEntries(
          GEODESIC_STATUS_FIELDS.map(field => [
            `output.geodesic.status.${field}`,
            capturedGeodesicOutput.status[field]
          ])
        ),
        {strictAlignedBindings: true}
      );
    }
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {'output.divergence': output.divergence},
      {'output.mass': output.mass}
    );
    this.estimatedCommandNodeCount =
      MESH_FIXED_NODE_ALLOWANCE +
      (geodesic ? 2 * MESH_NODES_PER_SOLVE_ITERATION * this.maximumIterations : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {output} = props;
    const {inputs, outputs} = getMeshViews(props);
    validateGraphChunkBindingRanges(graph, id, {...inputs, ...outputs});
    validateMaximumCount(
      id,
      'storage bindings per mesh kernel',
      8,
      graph.device.limits.maxStorageBuffersPerShaderStage
    );
    validateMaximumCount(
      id,
      'mesh workgroup size',
      256,
      Math.min(
        graph.device.limits.maxComputeWorkgroupSizeX,
        graph.device.limits.maxComputeInvocationsPerWorkgroup
      )
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'mesh CSR and sort scratch',
      4 * output.laplacian.values.length,
      'reduce positions.length or triangles.length'
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'mesh face geometry',
      4 * MESH_FACE_WORD_COUNT * props.triangles.length,
      'reduce triangles.length'
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'mesh face incidence ranges',
      8 * props.positions.length,
      'reduce positions.length'
    );

    const nodes: GPUCommandNode<Parameters>[] = [];
    const assembly = buildMeshDifferentialNodes(graph, nodes, id, props);
    if (props.geodesic && output.geodesic) {
      buildMeshHeatGeodesicNodes(graph, nodes, {
        id,
        assembly,
        triangles: props.triangles,
        laplacian: output.laplacian,
        mass: output.mass,
        options: props.geodesic,
        output: output.geodesic,
        maximumIterations: this.maximumIterations,
        toleranceSquared: this.toleranceSquared
      });
    }
    return nodes;
  }
}

function getMeshViews(props: GPUMeshDifferentialOperatorsProps) {
  const {positions, triangles, vertexValues, faceVectors, geodesic, output} = props;
  return {
    inputs: {
      positions,
      triangles,
      vertexValues,
      faceVectors,
      'geodesic.parameters': geodesic?.parameters
    },
    outputs: {
      'output.laplacian.rowOffsets': output.laplacian.rowOffsets,
      'output.laplacian.columnIndices': output.laplacian.columnIndices,
      'output.laplacian.values': output.laplacian.values,
      'output.mass': output.mass,
      'output.gradient': output.gradient,
      'output.divergence': output.divergence,
      'output.status.code': output.status.code,
      'output.status.complete': output.status.complete,
      'output.status.invalidCount': output.status.invalidCount,
      'output.geodesic.distance': output.geodesic?.distance,
      'output.geodesic.validity': output.geodesic?.validity,
      'output.geodesic.status.code': output.geodesic?.status.code,
      'output.geodesic.status.complete': output.geodesic?.status.complete,
      'output.geodesic.status.converged': output.geodesic?.status.converged,
      'output.geodesic.status.iterationLimitReached': output.geodesic?.status.iterationLimitReached,
      'output.geodesic.status.approximation': output.geodesic?.status.approximation
    }
  };
}
