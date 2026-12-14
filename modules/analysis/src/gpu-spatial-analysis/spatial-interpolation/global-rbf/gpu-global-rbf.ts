// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUJacobiPCG, GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUSolverStatusPort} from '../../../analysis-core/contracts/inference';
import type {GPUCompletenessStatusPort} from '../../../analysis-core/contracts/status';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import {
  captureWritableStatusFields,
  captureConstructionFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {getPackedPredictionAccessors} from '../../../analysis-core/kernels/gpu-prediction-utils';
import {createSpatialStatisticsParameterNodes} from '../../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateInterpolationOutputsDisjointFromInputs,
  validateInterpolationPorts
} from '../interpolation-view-validation';
import {snapshotInterpolationConstructionProps} from '../interpolation-construction-snapshot';
import {
  getGlobalRBFRadialWGSL,
  GLOBAL_RBF_PARAMETER_WGSL,
  type GPUGlobalRBFKernel
} from './global-rbf-kernels';
import {
  getGPUGlobalRBFParameterValues,
  GPU_GLOBAL_RBF_PARAMETER_LENGTH
} from './global-rbf-parameters';

/** Bounds both dense CSR arrays to 4 MiB each, with at most 1,024 nonzeros per row. */
export const GPU_GLOBAL_RBF_MAXIMUM_SAMPLE_COUNT = 1024;
/** Published PCG emits a fixed graph of gated dispatches for this many iterations. */
export const GPU_GLOBAL_RBF_MAXIMUM_ITERATIONS = 128;
const GLOBAL_RBF_QUERY_WORKGROUP_SIZE = 32;
/** Fits the bounded dispatch's uint32 invocation count with one whole workgroup per query. */
const GLOBAL_RBF_MAXIMUM_QUERY_COUNT = Math.floor(0xffffffff / GLOBAL_RBF_QUERY_WORKGROUP_SIZE);
/** Covers the fixed PCG initialization, graph setup and result passes. */
const GLOBAL_RBF_FIXED_NODE_ALLOWANCE = 256;
/** Upper bound for the packed CSR PCG strategy and reductions at the sample cap. */
const GLOBAL_RBF_NODES_PER_ITERATION = 64;
const GLOBAL_RBF_STATUS_FIELDS = [
  'code',
  'complete',
  'converged',
  'iterationLimitReached'
] as const;
const GLOBAL_RBF_DEFAULT_PARAMETERS = getGPUGlobalRBFParameterValues();

export type GPUGlobalRBFOutput = {
  /** One prediction per query. An invalid query or unavailable fit writes NaN. */
  values: GraphDataView<'float32'>;
  /** One for a finite prediction with representable basis values, including iteration-limited fits. */
  validity: GraphDataView<'uint32'>;
  /** All status views are one row. See the contributor docs for solver codes. */
  status: Required<
    Pick<GPUSolverStatusPort & GPUCompletenessStatusPort, (typeof GLOBAL_RBF_STATUS_FIELDS)[number]>
  >;
};

export type GPUGlobalRBFProps = {
  id?: string;
  /** Native planar coordinates and Euclidean distance. */
  spatialContext?: GPUSpatialContext;
  positions: GraphDataView<'float32x2'>;
  values: GraphDataView<'float32'>;
  /** Nonzero keeps the sample. Nonfinite coordinates and values are excluded independently. */
  mask?: GraphDataView<'uint32'>;
  queries: GraphDataView<'float32x2'>;
  /** Positive-definite radial basis. Default Gaussian. */
  kernel?: GPUGlobalRBFKernel;
  /** Per-frame [epsilon, smoothing]. Omitted uses the parameter packer's defaults. */
  parameters?: GraphDataView<'float32'>;
  /** 1..128 PCG iterations. Default 64. */
  maximumIterations?: number;
  /**
   * Absolute squared threshold for the recursive PCG residual. Default 1e-12.
   * Set at construction because published GPUJacobiPCG accepts a host number.
   */
  toleranceSquared?: number;
  output: GPUGlobalRBFOutput;
};

/**
 * Fits a single polynomial-free radial basis function using all usable sample rows, with optional
 * diagonal regularization. An unregularized fit requires distinct usable sites and a well-conditioned
 * float32 system.
 * Forms the dense SPD kernel matrix in CSR and solves with published GPUJacobiPCG. Invalid rows
 * contribute an independent identity equation and zero RHS, which preserves the usable system
 * without readback or shape changes. Compile-time: ports and row counts, spatial context, kernel,
 * maximumIterations and toleranceSquared. All view contents are per-frame. Every submission
 * initializes the PCG coefficients to zero. The sample cap bounds quadratic storage and work.
 *
 * status.code is 0 for a usable fit (including budget exhaustion), 1 for no usable samples,
 * 2 for invalid runtime parameters and 3 for PCG breakdown or a nonfinite residual. For a usable
 * fit, converged and complete report that PCG's recursively updated squared residual met its
 * threshold. This reports the solver's stopping test for the assembled float32 system; an
 * independently recomputed residual from the stored coefficients can differ. iterationLimitReached
 * is the complementary outcome for a usable fit. Failure clears all three flags.
 *
 * Iteration-limited predictions use the last iterate. An inverse-kernel basis that rounds to zero
 * against any usable center makes that query invalid. Inverse-kernel matrix entries may round to
 * zero at extreme separations, so the fit's status applies to the assembled float32 matrix.
 */
export class GPUGlobalRBF implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: GPUGlobalRBFProps;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;
  readonly maximumIterations: number;
  private readonly kernel: GPUGlobalRBFKernel;
  private readonly toleranceSquared: number;

  constructor(props: GPUGlobalRBFProps) {
    const captured = snapshotInterpolationConstructionProps(
      props,
      [
        'id',
        'spatialContext',
        'positions',
        'values',
        'mask',
        'queries',
        'kernel',
        'parameters',
        'maximumIterations',
        'toleranceSquared',
        'output'
      ],
      ['values', 'validity', 'status']
    );
    this.id = captured.id ?? 'global-rbf';
    validateRequirement(
      this.id,
      Boolean(captured.output?.status) && typeof captured.output.status === 'object',
      'output.status must supply scalar solver views'
    );
    const status = captureWritableStatusFields(
      this.id,
      captured.output.status,
      GLOBAL_RBF_STATUS_FIELDS
    );
    this.props = props = Object.freeze({
      ...captured,
      output: Object.freeze({...captured.output, status})
    });
    validateInterpolationPorts({id: this.id, contributor: 'GPUGlobalRBF'}, props, {
      positions: {required: true, viewType: 'data', formats: ['float32x2']},
      values: {required: true, viewType: 'data', formats: ['float32']},
      mask: {required: false, viewType: 'data', formats: ['uint32']},
      queries: {required: true, viewType: 'data', formats: ['float32x2']},
      parameters: {required: false, viewType: 'data', formats: ['float32']},
      'output.values': {required: true, viewType: 'data', formats: ['float32']},
      'output.validity': {required: true, viewType: 'data', formats: ['uint32']},
      'output.status.code': {required: true, viewType: 'data', formats: ['uint32']},
      'output.status.complete': {required: true, viewType: 'data', formats: ['uint32']},
      'output.status.converged': {required: true, viewType: 'data', formats: ['uint32']},
      'output.status.iterationLimitReached': {required: true, viewType: 'data', formats: ['uint32']}
    });
    this.spatialContext = resolveGPUSpatialContext(this.id, props.spatialContext, {
      ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
      measure: 'distance'
    });
    this.kernel = props.kernel ?? 'gaussian';
    validateRequirement(
      this.id,
      ['gaussian', 'inverse-multiquadric', 'inverse-quadratic'].includes(this.kernel),
      'kernel must be gaussian, inverse-multiquadric or inverse-quadratic'
    );
    this.maximumIterations = props.maximumIterations ?? 64;
    validateCapacity(
      this.id,
      'maximumIterations',
      this.maximumIterations,
      1,
      GPU_GLOBAL_RBF_MAXIMUM_ITERATIONS
    );
    const toleranceSquared = props.toleranceSquared ?? 1e-12;
    validateFiniteNumber(this.id, 'toleranceSquared', toleranceSquared, 0);
    this.toleranceSquared = Math.fround(toleranceSquared);
    validateCapacity(
      this.id,
      'positions.length',
      props.positions.length,
      1,
      GPU_GLOBAL_RBF_MAXIMUM_SAMPLE_COUNT
    );
    validateMaximumCount(
      this.id,
      'queries.length',
      props.queries.length,
      GLOBAL_RBF_MAXIMUM_QUERY_COUNT
    );
    validateViewLength(this.id, 'values', props.values, props.positions.length);
    if (props.mask) validateViewLength(this.id, 'mask', props.mask, props.positions.length);
    const output = captureConstructionFields(props.output, ['values', 'validity']);
    for (const [name, view] of Object.entries(output)) {
      validateRequirement(
        this.id,
        view.length >= props.queries.length,
        `output.${name} must cover queries.length (${props.queries.length})`
      );
    }
    for (const name of GLOBAL_RBF_STATUS_FIELDS)
      validateViewLength(this.id, `output.status.${name}`, status[name], 1);
    if (props.parameters)
      validateViewLength(this.id, 'parameters', props.parameters, GPU_GLOBAL_RBF_PARAMETER_LENGTH);
    const writes = {...output, ...status};
    validateDisjointWritableViews(this.id, writes);
    validateInterpolationOutputsDisjointFromInputs(this.id, Object.values(writes), [
      props.positions,
      props.values,
      props.mask,
      props.queries,
      props.parameters
    ]);
    if (props.queries.length > 0)
      validateWritableBuffersDisjointFromReadOnly(
        this.id,
        {'output.values': output.values, 'output.validity': output.validity},
        {'output.status.code': status.code}
      );
    this.estimatedCommandNodeCount =
      GLOBAL_RBF_FIXED_NODE_ALLOWANCE + GLOBAL_RBF_NODES_PER_ITERATION * this.maximumIterations;
    validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {positions, queries, values, mask, output} = props;
    const operation = 'GPUGlobalRBF';
    const inverseKernel = this.kernel !== 'gaussian';
    const sampleCount = positions.length;
    const entryCount = sampleCount * sampleCount;
    const tolerance = getWGSLFloatLiteral(this.toleranceSquared);
    validateGraphChunkBindingRanges(graph, id, {
      positions,
      queries,
      values,
      mask,
      parameters: props.parameters,
      prediction: output.values,
      validity: output.validity,
      ...output.status
    });
    validateMaximumCount(
      id,
      'storage bindings',
      8,
      graph.device.limits.maxStorageBuffersPerShaderStage
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'CSR values and column indices (each)',
      entryCount * 4,
      'reduce positions.length'
    );
    const {nodes, parameters} = createSpatialStatisticsParameterNodes(
      graph,
      `${id}-parameters`,
      props.parameters ?? GLOBAL_RBF_DEFAULT_PARAMETERS
    );
    const rowOffsets = createTransientView(graph, `${id}-offsets`, 'uint32', sampleCount + 1);
    const columnIndices = createTransientView(graph, `${id}-columns`, 'uint32', entryCount);
    const matrix = createTransientView(graph, `${id}-matrix`, 'float32', entryCount);
    const usable = createTransientView(graph, `${id}-usable`, 'uint32', sampleCount);
    const usableCount = createTransientView(graph, `${id}-usable-count`, 'uint32', 1);
    const rightHandSide = createTransientView(
      graph,
      `${id}-right-hand-side`,
      'float32',
      sampleCount
    );
    const solution = createTransientView(graph, `${id}-solution`, 'float32', sampleCount);
    const positionWGSL = getPackedPredictionAccessors({positions: 2});
    const radialWGSL = getGlobalRBFRadialWGSL(this.kernel);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-prepare-rows`,
        operation,
        variant: 'prepare-rows',
        invocationCount: sampleCount + 1,
        bindings: [
          {name: 'positions', view: positions, type: 'f32', access: 'read'},
          {name: 'values', view: values, type: 'f32', access: 'read'},
          ...(mask
            ? [{name: 'mask', view: mask, type: 'u32' as const, access: 'read' as const}]
            : []),
          {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
          {name: 'offsets', view: rowOffsets, type: 'u32', access: 'read_write'},
          {name: 'usable', view: usable, type: 'u32', access: 'read_write'},
          {name: 'right', view: rightHandSide, type: 'f32', access: 'read_write'},
          {name: 'coefficients', view: solution, type: 'f32', access: 'read_write'}
        ],
        declarations: `${positionWGSL}\n${IS_FINITE_VALUE_WGSL}\n${GLOBAL_RBF_PARAMETER_WGSL}`,
        body: `offsets[offsetsOffset + index] = index * ${sampleCount}u;
if (index == ${sampleCount}u) { return; }
let point = read_positions(index);
let observation = values[valuesOffset + index];
let keep = isFiniteValue(point.x) && isFiniteValue(point.y) && isFiniteValue(observation)${mask ? ' && mask[maskOffset + index] != 0u' : ''};
usable[usableOffset + index] = select(0u, 1u, keep);
right[rightOffset + index] = select(0.0, observation, keep && validRBFParameters());
coefficients[coefficientsOffset + index] = 0.0;`
      })
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-assemble`,
        operation,
        variant: this.kernel,
        invocationCount: entryCount,
        bindings: [
          {name: 'positions', view: positions, type: 'f32', access: 'read'},
          {name: 'usable', view: usable, type: 'u32', access: 'read'},
          {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
          {name: 'columns', view: columnIndices, type: 'u32', access: 'read_write'},
          {name: 'matrix', view: matrix, type: 'f32', access: 'read_write'}
        ],
        declarations: `${positionWGSL}\n${IS_FINITE_VALUE_WGSL}\n${GLOBAL_RBF_PARAMETER_WGSL}\n${radialWGSL}`,
        body: `let row = index / ${sampleCount}u;
let column = index % ${sampleCount}u;
columns[columnsOffset + index] = column;
var entry = select(0.0, 1.0, row == column);
if (validRBFParameters() && usable[usableOffset + row] != 0u && usable[usableOffset + column] != 0u) {
  if (row == column) { entry = 1.0 + parameters[parametersOffset + 1u]; }
  else { entry = evaluateRadial(read_positions(min(row, column)), read_positions(max(row, column))); }
}
matrix[matrixOffset + index] = entry;`
      })
    );
    nodes.push(
      ...new GPUReduction({
        id: `${id}-usable-count`,
        input: usable,
        operation: 'sum',
        output: usableCount
      }).getCommandNodes(graph)
    );
    const solver = new GPUJacobiPCG({
      id: `${id}-pcg`,
      rowOffsets,
      columnIndices,
      values: matrix,
      rhs: rightHandSide,
      solution,
      columns: sampleCount,
      iterations: this.maximumIterations,
      toleranceSquared: this.toleranceSquared,
      spmvStatistics: {maxNonZerosPerRow: sampleCount}
    });
    nodes.push(...solver.getCommandNodes(graph));
    const {residualSquared, breakdown} = solver.getResult();
    // A caller's status view can occupy the same arena as PCG's scalar reads. Publish from
    // a separate binding to avoid overlapping a read-only arena binding with a writable one.
    const solverDiagnostics = createTransientView(graph, `${id}-solver-diagnostics`, 'uint32', 2);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-stage-solver-diagnostics`,
        operation,
        variant: 'stage-solver-diagnostics',
        invocationCount: 1,
        bindings: [
          {name: 'residualSquared', view: residualSquared.view, type: 'f32', access: 'read'},
          {name: 'breakdown', view: breakdown.view, type: 'u32', access: 'read'},
          {name: 'solverDiagnostics', view: solverDiagnostics, type: 'u32', access: 'read_write'}
        ],
        body: `solverDiagnostics[solverDiagnosticsOffset] = bitcast<u32>(residualSquared[residualSquaredOffset]);
solverDiagnostics[solverDiagnosticsOffset + 1u] = breakdown[breakdownOffset];`
      })
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-status`,
        operation,
        variant: 'solver-status',
        invocationCount: 1,
        bindings: [
          {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
          {name: 'usableCount', view: usableCount, type: 'u32', access: 'read'},
          {name: 'solverDiagnostics', view: solverDiagnostics, type: 'u32', access: 'read'},
          {name: 'code', view: output.status.code, type: 'u32', access: 'read_write'},
          {name: 'complete', view: output.status.complete, type: 'u32', access: 'read_write'},
          {name: 'converged', view: output.status.converged, type: 'u32', access: 'read_write'},
          {
            name: 'iterationLimitReached',
            view: output.status.iterationLimitReached,
            type: 'u32',
            access: 'read_write'
          }
        ],
        declarations: `${IS_FINITE_VALUE_WGSL}\n${GLOBAL_RBF_PARAMETER_WGSL}`,
        body: `let recursiveResidualSquared = bitcast<f32>(solverDiagnostics[solverDiagnosticsOffset]);
let solverBreakdown = solverDiagnostics[solverDiagnosticsOffset + 1u];
var resultCode = 0u;
if (!validRBFParameters()) { resultCode = 2u; }
else if (usableCount[usableCountOffset] == 0u) { resultCode = 1u; }
else if (solverBreakdown != 0u || !isFiniteValue(recursiveResidualSquared) || recursiveResidualSquared < 0.0) { resultCode = 3u; }
let metTolerance = resultCode == 0u && recursiveResidualSquared <= ${tolerance};
code[codeOffset] = resultCode;
complete[completeOffset] = select(0u, 1u, metTolerance);
converged[convergedOffset] = select(0u, 1u, metTolerance);
iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, resultCode == 0u && !metTolerance);`
      })
    );
    if (queries.length > 0)
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-predict`,
          operation,
          variant: this.kernel,
          invocationCount: queries.length * GLOBAL_RBF_QUERY_WORKGROUP_SIZE,
          workgroupSize: GLOBAL_RBF_QUERY_WORKGROUP_SIZE,
          guardIndex: false,
          bindings: [
            {name: 'positions', view: positions, type: 'f32', access: 'read'},
            {name: 'queries', view: queries, type: 'f32', access: 'read'},
            {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
            {name: 'usable', view: usable, type: 'u32', access: 'read'},
            {name: 'coefficients', view: solution, type: 'f32', access: 'read'},
            {name: 'code', view: output.status.code, type: 'u32', access: 'read'},
            {name: 'predictions', view: output.values, type: 'f32', access: 'read_write'},
            {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'}
          ],
          declarations: `${getPackedPredictionAccessors({positions: 2, queries: 2})}\n${GET_NAN_WGSL}\n${IS_FINITE_VALUE_WGSL}\n${radialWGSL}
var<workgroup> partialPrediction: array<f32, ${GLOBAL_RBF_QUERY_WORKGROUP_SIZE}>;
${inverseKernel ? `var<workgroup> partialRangeFailure: array<u32, ${GLOBAL_RBF_QUERY_WORKGROUP_SIZE}>;` : ''}`,
          body: `if (workgroupIndex >= INVOCATION_COUNT / ${GLOBAL_RBF_QUERY_WORKGROUP_SIZE}u) { return; }
let row = workgroupIndex;
let lane = localInvocationIndex;
let query = read_queries(row);
let validQuery = isFiniteValue(query.x) && isFiniteValue(query.y) && code[codeOffset] == 0u;
var prediction = 0.0;
${inverseKernel ? 'var rangeFailure = 0u;' : ''}
if (validQuery) {
  for (var sourceRow = lane; sourceRow < ${sampleCount}u; sourceRow += ${GLOBAL_RBF_QUERY_WORKGROUP_SIZE}u) {
    if (usable[usableOffset + sourceRow] != 0u) {
      let basis = evaluateRadial(query, read_positions(sourceRow));
      ${inverseKernel ? 'if (basis == 0.0) { rangeFailure = 1u; break; }' : ''}
      prediction += coefficients[coefficientsOffset + sourceRow] * basis;
    }
  }
}
partialPrediction[lane] = prediction;
${inverseKernel ? 'partialRangeFailure[lane] = rangeFailure;' : ''}
workgroupBarrier();
for (var stride = ${GLOBAL_RBF_QUERY_WORKGROUP_SIZE / 2}u; stride > 0u; stride /= 2u) {
  if (lane < stride) {
    partialPrediction[lane] += partialPrediction[lane + stride];
    ${inverseKernel ? 'partialRangeFailure[lane] |= partialRangeFailure[lane + stride];' : ''}
  }
  workgroupBarrier();
}
if (lane == 0u) {
  let usablePrediction = validQuery && isFiniteValue(partialPrediction[0])${inverseKernel ? ' && partialRangeFailure[0] == 0u' : ''};
  predictions[predictionsOffset + row] = select(getNaN(), partialPrediction[0], usablePrediction);
  validity[validityOffset + row] = select(0u, 1u, usablePrediction);
}`
        })
      );
    return nodes;
  }
}
