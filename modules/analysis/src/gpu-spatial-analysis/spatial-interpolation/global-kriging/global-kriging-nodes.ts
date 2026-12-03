// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUAdaptiveSpMV,
  GPUJacobiPCG,
  GPUReduction,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import type {GPUSpatialContext} from '../../../analysis-core/contracts/spatial-context';
import {getBoundsReductionNodes} from '../../../analysis-core/graph-support/bounds-reduction';
import {getPackedPredictionAccessors} from '../../../analysis-core/kernels/gpu-prediction-utils';
import {createLoadBalancedForEachNode} from '../../../analysis-core/kernels/load-balanced-for-each';
import {createSpatialStatisticsParameterNodes} from '../../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode, getWGSLFloatLiteral} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUNeighborSearch} from '../../neighbor-search/gpu-neighbor-search';
import {GPU_NEIGHBOR_SEARCH_PARAMETER_LENGTH} from '../../neighbor-search/neighbor-search-parameters';
import type {GPUGlobalKrigingProps} from './gpu-global-kriging';
import {
  getPrepareKrigingRowsWGSL,
  GLOBAL_KRIGING_ASSEMBLE_WGSL,
  GLOBAL_KRIGING_CENTERING_WGSL,
  GLOBAL_KRIGING_CROSS_COVARIANCE_WGSL,
  GLOBAL_KRIGING_SEARCH_PARAMETERS_WGSL,
  GPU_GLOBAL_KRIGING_STATUS
} from './global-kriging-kernels';
import {
  GLOBAL_KRIGING_COVARIANCE_WGSL,
  GLOBAL_KRIGING_PARAMETERS_WGSL
} from './global-kriging-parameters';

const OPERATION = 'GPUGlobalKriging';
const POSITION_ACCESSORS = getPackedPredictionAccessors({positions: 2});
const QUERY_ACCESSORS = getPackedPredictionAccessors({queries: 2});

function createSupportRelation<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  settings: {
    id: string;
    positions: GraphDataView<'float32x2'>;
    queries?: GraphDataView<'float32x2'>;
    usable: GraphDataView<'uint32'>;
    parameters: GraphDataView<'float32'>;
    spatialContext: GPUSpatialContext;
    capacity: number;
  }
) {
  const {id, positions, queries, usable, parameters, spatialContext, capacity} = settings;
  const offsets = createTransientView(graph, `${id}-offsets`, 'uint32', (queries ?? positions).length + 1);
  const neighbors = createTransientView(graph, `${id}-neighbors`, 'uint32', capacity);
  const weights = createTransientView(graph, `${id}-weights`, 'float32', capacity);
  const overflow = createTransientView(graph, `${id}-overflow`, 'uint32', 1);
  const gridSide = Math.ceil(Math.sqrt(positions.length / 2));
  const nodes = new GPUNeighborSearch({
    id: `${id}-index`,
    mode: 'radius',
    searchStructure: 'grid',
    spatialContext,
    positions,
    queryPositions: queries,
    mask: usable,
    parameters,
    gridSize: [gridSide, gridSide],
    rowStandardize: false,
    weightTransform: 'binary',
    output: {offsets, neighbors, weights, status: {overflow}}
  }).getCommandNodes(graph);
  return {offsets, neighbors, overflow, nodes};
}

export function createGlobalKrigingNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  settings: {
    id: string;
    props: GPUGlobalKrigingProps;
    spatialContext: GPUSpatialContext;
    parameterSource: GraphDataView<'float32'> | Float32Array;
    sampleCapacity: number;
    queryCapacity: number;
    maximumIterations: number;
    toleranceSquared: number;
  }
): GPUCommandNode<Parameters>[] {
  const {id, props, spatialContext, parameterSource, sampleCapacity, queryCapacity, maximumIterations, toleranceSquared} = settings;
  const {positions, observations, mask, queries, output} = props;
  const sampleCount = positions.length;
  const {nodes, parameters} = createSpatialStatisticsParameterNodes(graph, `${id}-model`, parameterSource);
  const rowState = createTransientView(graph, `${id}-row-state`, 'uint32', sampleCount);
  const maximumRowState = createTransientView(graph, `${id}-maximum-row-state`, 'uint32', 1);
  const usable = createTransientView(graph, `${id}-usable`, 'uint32', sampleCount);
  const diagonal = createTransientView(graph, `${id}-diagonal`, 'float32', sampleCount);
  const rightHandSide = createTransientView(graph, `${id}-right-hand-side`, 'float32', sampleCount);
  const solution = createTransientView(graph, `${id}-solution`, 'float32', sampleCount);
  const bounds = createTransientView(graph, `${id}-sample-extent`, 'float32', 4);
  const searchParameters = createTransientView(graph, `${id}-search-parameters`, 'float32', GPU_NEIGHBOR_SEARCH_PARAMETER_LENGTH);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-rows`,
      operation: OPERATION,
      variant: 'prepare-rows',
      invocationCount: sampleCount,
      bindings: [
        {name: 'positions', view: positions, type: 'f32', access: 'read'},
        {name: 'observations', view: observations, type: 'f32', access: 'read'},
        {name: 'params', view: parameters, type: 'f32', access: 'read'},
        ...(mask ? [{name: 'mask', view: mask, type: 'u32' as const, access: 'read' as const}] : []),
        {name: 'rowState', view: rowState, type: 'u32', access: 'read_write'},
        {name: 'usable', view: usable, type: 'u32', access: 'read_write'},
        {name: 'rightHandSide', view: rightHandSide, type: 'f32', access: 'read_write'},
        {name: 'diagonal', view: diagonal, type: 'f32', access: 'read_write'}
      ],
      declarations: `${getPackedPredictionAccessors({positions: 2, observations: 2})}
${GLOBAL_KRIGING_PARAMETERS_WGSL}
${GLOBAL_KRIGING_CENTERING_WGSL}`,
      body: getPrepareKrigingRowsWGSL(Boolean(mask))
    }),
    ...new GPUReduction({id: `${id}-reduce-row-state`, input: rowState, operation: 'max', output: maximumRowState}).getCommandNodes(graph),
    ...getBoundsReductionNodes(graph, {
      id: `${id}-usable-bounds`,
      operation: OPERATION,
      variant: 'usable-bounds',
      itemCount: sampleCount,
      output: bounds,
      bindings: [
        {name: 'positions', view: positions, type: 'f32', access: 'read'},
        {name: 'usable', view: usable, type: 'u32', access: 'read'}
      ],
      declarations: `${POSITION_ACCESSORS}
fn readItem(row: u32) -> vec4f {
  return vec4f(read_positions(row), f32(usable[usableOffset + row]), 0.0);
}`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-radius-parameters`,
      operation: OPERATION,
      variant: 'radius-parameters',
      invocationCount: 1,
      bindings: [
        {name: 'params', view: parameters, type: 'f32', access: 'read'},
        {name: 'bounds', view: bounds, type: 'f32', access: 'read'},
        {name: 'searchParameters', view: searchParameters, type: 'f32', access: 'read_write'}
      ],
      declarations: GLOBAL_KRIGING_PARAMETERS_WGSL,
      body: GLOBAL_KRIGING_SEARCH_PARAMETERS_WGSL
    })
  );
  const sampleRelation = createSupportRelation(graph, {
    id: `${id}-sample-support`, positions, usable, parameters: searchParameters, spatialContext, capacity: sampleCapacity
  });
  nodes.push(...sampleRelation.nodes);
  const entryCapacity = sampleCount + sampleCapacity;
  const rowOffsets = createTransientView(graph, `${id}-matrix-offsets`, 'uint32', sampleCount + 1);
  const columnIndices = createTransientView(graph, `${id}-matrix-columns`, 'uint32', entryCapacity);
  const matrix = createTransientView(graph, `${id}-matrix-values`, 'float32', entryCapacity);
  const fitCode = createTransientView(graph, `${id}-fit-code`, 'uint32', 1);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-matrix`,
      operation: OPERATION,
      variant: 'prepare-matrix',
      invocationCount: sampleCount + 1,
      bindings: [
        {name: 'params', view: parameters, type: 'f32', access: 'read'},
        {name: 'maximumRowState', view: maximumRowState, type: 'u32', access: 'read'},
        {name: 'supportOffsets', view: sampleRelation.offsets, type: 'u32', access: 'read'},
        {name: 'supportOverflow', view: sampleRelation.overflow, type: 'u32', access: 'read'},
        {name: 'matrixOffsets', view: rowOffsets, type: 'u32', access: 'read_write'},
        {name: 'rightHandSide', view: rightHandSide, type: 'f32', access: 'read_write'},
        {name: 'solution', view: solution, type: 'f32', access: 'read_write'},
        {name: 'fitCode', view: fitCode, type: 'u32', access: 'read_write'}
      ],
      declarations: GLOBAL_KRIGING_PARAMETERS_WGSL,
      body: `let rowState = maximumRowState[maximumRowStateOffset];
var code = 0u;
if (!hasKrigingParameters() || rowState == 2u) { code = 2u; }
else if (rowState == 0u) { code = 1u; }
else if (rowState >= ${GPU_GLOBAL_KRIGING_STATUS.centeringPrecisionLoss}u) { code = rowState; }
else if (supportOverflow[supportOverflowOffset] != 0u) { code = 4u; }
// Use only a diagonal system with zero RHS on failure, including either precision refusal.
matrixOffsets[matrixOffsetsOffset + index] = index + select(0u, supportOffsets[supportOffsetsOffset + index], code == 0u);
if (index < ${sampleCount}u) {
  solution[solutionOffset + index] = 0.0;
  if (code != 0u) { rightHandSide[rightHandSideOffset + index] = 0.0; }
}
if (index == 0u) { fitCode[fitCodeOffset] = code; }`
    }),
    createLoadBalancedForEachNode(graph, {
      id: `${id}-assemble`,
      operation: OPERATION,
      variant: 'assemble-covariance',
      offsets: rowOffsets,
      itemCapacity: entryCapacity,
      bindings: [
        {name: 'positions', view: positions, type: 'f32', access: 'read'},
        {name: 'params', view: parameters, type: 'f32', access: 'read'},
        {name: 'diagonal', view: diagonal, type: 'f32', access: 'read'},
        {name: 'neighbors', view: sampleRelation.neighbors, type: 'u32', access: 'read'},
        {name: 'columns', view: columnIndices, type: 'u32', access: 'read_write'},
        {name: 'matrix', view: matrix, type: 'f32', access: 'read_write'}
      ],
      declarations: `${POSITION_ACCESSORS}\n${GLOBAL_KRIGING_COVARIANCE_WGSL}\n${GLOBAL_KRIGING_ASSEMBLE_WGSL}`
    })
  );

  const spmvStatistics = {maxNonZerosPerRow: Math.min(sampleCount, sampleCapacity + 1)};
  const solver = new GPUJacobiPCG({
    id: `${id}-pcg`, rowOffsets, columnIndices, values: matrix, rhs: rightHandSide, solution,
    columns: sampleCount, iterations: maximumIterations, toleranceSquared, spmvStatistics
  });
  nodes.push(...solver.getCommandNodes(graph));
  const {residualSquared, breakdown} = solver.getResult();
  const diagnostics = createTransientView(graph, `${id}-solver-diagnostics`, 'uint32', 2);
  const product = createTransientView(graph, `${id}-verified-product`, 'float32', sampleCount);
  const squaredErrors = createTransientView(graph, `${id}-squared-errors`, 'float32', sampleCount);
  const verifiedResidual = createTransientView(graph, `${id}-verified-residual`, 'float32', 1);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-stage-solver-diagnostics`,
      operation: OPERATION,
      variant: 'stage-solver-diagnostics',
      invocationCount: 1,
      bindings: [
        {name: 'residualSquared', view: residualSquared.view, type: 'f32', access: 'read'},
        {name: 'breakdown', view: breakdown.view, type: 'u32', access: 'read'},
        {name: 'diagnostics', view: diagnostics, type: 'u32', access: 'read_write'}
      ],
      // Separate the PCG arena reads from the caller's possibly arena-backed status writes.
      body: `diagnostics[diagnosticsOffset] = bitcast<u32>(residualSquared[residualSquaredOffset]);
diagnostics[diagnosticsOffset + 1u] = breakdown[breakdownOffset];`
    }),
    ...new GPUAdaptiveSpMV({
      id: `${id}-verify-product`, rowOffsets, columnIndices, values: matrix, vector: solution,
      output: product, columns: sampleCount, statistics: spmvStatistics
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-verify-squared-errors`,
      operation: OPERATION,
      variant: 'verify-squared-errors',
      invocationCount: sampleCount,
      bindings: [
        {name: 'rightHandSide', view: rightHandSide, type: 'f32', access: 'read'},
        {name: 'product', view: product, type: 'f32', access: 'read'},
        {name: 'squaredErrors', view: squaredErrors, type: 'f32', access: 'read_write'}
      ],
      body: `let error = rightHandSide[rightHandSideOffset + index] - product[productOffset + index];
squaredErrors[squaredErrorsOffset + index] = error * error;`
    }),
    ...new GPUReduction({id: `${id}-sum-squared-errors`, input: squaredErrors, operation: 'sum', output: verifiedResidual}).getCommandNodes(graph)
  );

  const queryRelation = queries.length > 0 ? createSupportRelation(graph, {
    id: `${id}-query-support`, positions, queries, usable, parameters: searchParameters, spatialContext, capacity: queryCapacity
  }) : undefined;
  if (queryRelation) nodes.push(...queryRelation.nodes);
  const tolerance = getWGSLFloatLiteral(toleranceSquared);
  // Keep [code, converged, iterationLimitReached, candidateOverflow, residualSquared bits]
  // in scratch so the prediction pass never reads the caller's output buffers.
  const resultState = createTransientView(graph, `${id}-result-state`, 'uint32', 5);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-classify`,
      operation: OPERATION,
      variant: 'classify',
      invocationCount: 1,
      bindings: [
        {name: 'fitCode', view: fitCode, type: 'u32', access: 'read'},
        {name: 'diagnostics', view: diagnostics, type: 'u32', access: 'read'},
        {name: 'verifiedResidual', view: verifiedResidual, type: 'f32', access: 'read'},
        {name: 'sampleOverflow', view: sampleRelation.overflow, type: 'u32', access: 'read'},
        ...(queryRelation ? [{name: 'queryOverflow', view: queryRelation.overflow, type: 'u32' as const, access: 'read' as const}] : []),
        {name: 'resultState', view: resultState, type: 'u32', access: 'read_write'}
      ],
      declarations: `${IS_FINITE_VALUE_WGSL}\n${GET_NAN_WGSL}`,
      body: `var code = fitCode[fitCodeOffset];
let overflow = sampleOverflow[sampleOverflowOffset] != 0u${queryRelation ? ' || queryOverflow[queryOverflowOffset] != 0u' : ''};
let recursive = bitcast<f32>(diagnostics[diagnosticsOffset]);
let verified = verifiedResidual[verifiedResidualOffset];
if (code == 0u) {
  if (overflow) { code = 4u; }
  else if (diagnostics[diagnosticsOffset + 1u] != 0u || !isFiniteValue(recursive) || recursive < 0.0 || !isFiniteValue(verified) || verified < 0.0) { code = 3u; }
  else if (recursive <= ${tolerance} && verified > ${tolerance}) { code = 5u; }
}
let converged = code == 0u && recursive <= ${tolerance};
resultState[resultStateOffset] = code;
resultState[resultStateOffset + 1u] = select(0u, 1u, converged);
resultState[resultStateOffset + 2u] = select(0u, 1u, code == 0u && !converged);
resultState[resultStateOffset + 3u] = select(0u, 1u, overflow);
resultState[resultStateOffset + 4u] = bitcast<u32>(select(getNaN(), verified, code == 0u || code == 5u));`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      variant: 'publish-status',
      invocationCount: 1,
      bindings: [
        {name: 'resultState', view: resultState, type: 'u32', access: 'read'},
        {name: 'code', view: output.status.code, type: 'u32', access: 'read_write'},
        {name: 'complete', view: output.status.complete, type: 'u32', access: 'read_write'},
        {name: 'converged', view: output.status.converged, type: 'u32', access: 'read_write'},
        {name: 'iterationLimitReached', view: output.status.iterationLimitReached, type: 'u32', access: 'read_write'},
        {name: 'candidateOverflow', view: output.status.candidateOverflow, type: 'u32', access: 'read_write'},
        {name: 'residualSquared', view: output.residualSquared, type: 'f32', access: 'read_write'}
      ],
      body: `code[codeOffset] = resultState[resultStateOffset];
complete[completeOffset] = resultState[resultStateOffset + 1u];
converged[convergedOffset] = resultState[resultStateOffset + 1u];
iterationLimitReached[iterationLimitReachedOffset] = resultState[resultStateOffset + 2u];
candidateOverflow[candidateOverflowOffset] = resultState[resultStateOffset + 3u];
residualSquared[residualSquaredOffset] = bitcast<f32>(resultState[resultStateOffset + 4u]);`
    })
  );
  if (queryRelation) {
    const crossValues = createTransientView(graph, `${id}-cross-values`, 'float32', queryCapacity);
    const increments = createTransientView(graph, `${id}-prediction-increments`, 'float32', queries.length);
    nodes.push(
      createLoadBalancedForEachNode(graph, {
        id: `${id}-cross-covariance`,
        operation: OPERATION,
        variant: 'cross-covariance',
        offsets: queryRelation.offsets,
        itemCapacity: queryCapacity,
        bindings: [
          {name: 'positions', view: positions, type: 'f32', access: 'read'},
          {name: 'queries', view: queries, type: 'f32', access: 'read'},
          {name: 'params', view: parameters, type: 'f32', access: 'read'},
          {name: 'neighbors', view: queryRelation.neighbors, type: 'u32', access: 'read'},
          {name: 'crossValues', view: crossValues, type: 'f32', access: 'read_write'}
        ],
        declarations: `${POSITION_ACCESSORS}\n${QUERY_ACCESSORS}\n${GLOBAL_KRIGING_COVARIANCE_WGSL}\n${GLOBAL_KRIGING_CROSS_COVARIANCE_WGSL}`
      }),
      ...new GPUAdaptiveSpMV({
        id: `${id}-predict-product`, rowOffsets: queryRelation.offsets, columnIndices: queryRelation.neighbors,
        values: crossValues, vector: solution, output: increments, columns: sampleCount,
        statistics: {maxNonZerosPerRow: Math.min(sampleCount, queryCapacity)}
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${id}-predict`,
        operation: OPERATION,
        variant: 'publish-prediction',
        invocationCount: queries.length,
        bindings: [
          {name: 'queries', view: queries, type: 'f32', access: 'read'},
          {name: 'params', view: parameters, type: 'f32', access: 'read'},
          {name: 'resultState', view: resultState, type: 'u32', access: 'read'},
          {name: 'increments', view: increments, type: 'f32', access: 'read'},
          {name: 'predictions', view: output.values, type: 'f32', access: 'read_write'},
          {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'}
        ],
        declarations: `${QUERY_ACCESSORS}\n${IS_FINITE_VALUE_WGSL}\n${GET_NAN_WGSL}`,
        body: `let code = resultState[resultStateOffset];
let point = read_queries(index);
let prediction = params[paramsOffset + 1u] + increments[incrementsOffset + index];
let valid = (code == 0u || code == 5u) && isFiniteValue(point.x) && isFiniteValue(point.y) && isFiniteValue(prediction);
predictions[predictionsOffset + index] = select(getNaN(), prediction, valid);
validity[validityOffset + index] = select(0u, 1u, valid);`
      })
    );
  }
  return nodes;
}
