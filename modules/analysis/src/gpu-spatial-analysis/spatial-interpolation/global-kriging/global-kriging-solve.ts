// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUAdaptiveSpMV, GPUJacobiPCG, GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {createWGSLKernelNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';

export type GlobalKrigingSolveAudit = {
  diagnostics: GraphDataView<'uint32'>;
  verifiedResidual: GraphDataView<'float32'>;
};

/** Solve one right-hand side and audit its residual with a separate sparse product. */
export function appendGlobalKrigingSolve<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  settings: {
    id: string;
    rowOffsets: GraphDataView<'uint32'>;
    columnIndices: GraphDataView<'uint32'>;
    matrix: GraphDataView<'float32'>;
    rightHandSide: GraphDataView<'float32'>;
    solution: GraphDataView<'float32'>;
    maximumIterations: number;
    toleranceSquared: number;
    maxNonZerosPerRow: number;
  }
): GlobalKrigingSolveAudit {
  const {
    id,
    rowOffsets,
    columnIndices,
    matrix,
    rightHandSide,
    solution,
    maximumIterations,
    toleranceSquared,
    maxNonZerosPerRow
  } = settings;
  const sampleCount = solution.length;
  const spmvStatistics = {maxNonZerosPerRow};
  const solver = new GPUJacobiPCG({
    id: `${id}-pcg`,
    rowOffsets,
    columnIndices,
    values: matrix,
    rhs: rightHandSide,
    solution,
    columns: sampleCount,
    iterations: maximumIterations,
    toleranceSquared,
    spmvStatistics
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
      operation: 'GPUGlobalKriging',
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
      id: `${id}-verify-product`,
      rowOffsets,
      columnIndices,
      values: matrix,
      vector: solution,
      output: product,
      columns: sampleCount,
      statistics: spmvStatistics
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-verify-squared-errors`,
      operation: 'GPUGlobalKriging',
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
    ...new GPUReduction({
      id: `${id}-sum-squared-errors`,
      input: squaredErrors,
      operation: 'sum',
      output: verifiedResidual
    }).getCommandNodes(graph)
  );
  return {diagnostics, verifiedResidual};
}
