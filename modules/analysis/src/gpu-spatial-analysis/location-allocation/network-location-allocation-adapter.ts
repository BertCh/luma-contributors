// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUTranspose} from '@luma.gl/graph/gpu-primitives';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  getStorageBindingElementLimit,
  validateCapacity,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUNetworkCostMatrixResult} from '../../analysis-core/contracts/network-cost-matrix-result';
import {
  getGPULocationAllocationMaximumDemandCount,
  getGPULocationAllocationMaximumFacilityCount,
  GPULocationAllocation,
  type GPULocationAllocationProps
} from './gpu-location-allocation';

/** Storage axes are explicit even for square matrices; trips describe the original directed costs. */
export type GPUNetworkLocationAllocationAdapterProps = Omit<
  GPULocationAllocationProps,
  'costs' | 'sparseCosts' | 'facilityCount' | 'costsComplete' | 'costLimit'
> & {
  matrix: GPUNetworkCostMatrixResult;
  facilityAxis: 'rows' | 'columns';
  trips: 'demand-to-facility' | 'facility-to-demand';
  /** Optional assignment in the matrix's network-node domain; 0xffffffff for unassigned demand. */
  assignmentNodes?: GraphDataView<'uint32'>;
};

/**
 * Adds allocation on a labelled network matrix, transposing storage with public GPUTranspose when
 * facilities occupy rows. Transposition preserves trip direction. Ordinary assignments remain
 * facility-axis rows; assignmentNodes maps them through the target list (or one start per row).
 * Convergence and source completeness are combined on-device, and the horizon is always forwarded.
 */
export function addNetworkLocationAllocationAdapter<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  suppliedProps: GPUNetworkLocationAllocationAdapterProps
): {contributor: GPULocationAllocation; facilityNodes?: GraphDataView<'uint32'>} {
  const {
    matrix: suppliedMatrix,
    output: suppliedOutput,
    facilityAxis,
    trips,
    assignmentNodes,
    ...allocationProps
  } = captureConstructionFields(suppliedProps, [
    'matrix',
    'output',
    'facilityAxis',
    'trips',
    'assignmentNodes',
    'id',
    'demandWeights',
    'operation',
    'maximumFacilityCount',
    'maximumSwapIterations',
    'coverageDistance'
  ]);
  const matrix = captureConstructionFields(suppliedMatrix, [
    'values',
    'rowCount',
    'columnCount',
    'startNodes',
    'startRows',
    'startsPerRow',
    'targetNodes',
    'direction',
    'converged',
    'sourceComplete',
    'costLimit'
  ]);
  const output = captureConstructionFields(suppliedOutput, [
    'selectedFacilities',
    'assignments',
    'assignedCosts',
    'objective',
    'status'
  ]);
  const id = allocationProps.id ?? 'network-location-allocation-adapter';
  validateCapacity(id, 'matrix.rowCount', matrix.rowCount);
  validateCapacity(id, 'matrix.columnCount', matrix.columnCount);
  validateCapacity(id, 'matrix.startsPerRow', matrix.startsPerRow);
  validateRequirement(
    id,
    ['rows', 'columns'].includes(facilityAxis),
    'facilityAxis must be rows or columns'
  );
  validateRequirement(
    id,
    ['start-to-target', 'target-to-start'].includes(matrix.direction),
    'matrix.direction must be start-to-target or target-to-start'
  );
  validateRequirement(
    id,
    ['demand-to-facility', 'facility-to-demand'].includes(trips),
    'trips must be demand-to-facility or facility-to-demand'
  );
  const facilitiesInColumns = facilityAxis === 'columns';
  const demandToFacility = facilitiesInColumns
    ? matrix.direction === 'start-to-target'
    : matrix.direction === 'target-to-start';
  validateRequirement(
    id,
    demandToFacility === (trips === 'demand-to-facility'),
    'trips must match matrix.direction and facilityAxis; transposing storage does not reverse trips'
  );
  validateSinglePackedView(matrix.values, ['float32'], `${id} matrix.values`);
  validateRequirement(
    id,
    matrix.values.length === matrix.rowCount * matrix.columnCount,
    `matrix.values length must equal rowCount * columnCount; received ${matrix.values.length}`
  );
  validateRequirement(
    id,
    Boolean(matrix.converged),
    'matrix.converged is required; request the matrix convergence output'
  );
  for (const [name, view] of [
    ['matrix.converged', matrix.converged],
    ['matrix.sourceComplete', matrix.sourceComplete]
  ] as const) {
    if (!view) continue;
    validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
    validateRequirement(
      id,
      view.length === 1,
      `${name} length must equal 1; received ${view.length}`
    );
  }
  const facilityCount = facilitiesInColumns ? matrix.columnCount : matrix.rowCount;
  const demandCount = facilitiesInColumns ? matrix.rowCount : matrix.columnCount;
  validateSinglePackedView(matrix.startNodes, ['uint32'], `${id} matrix.startNodes`);
  if (matrix.startRows) {
    validateSinglePackedView(matrix.startRows, ['uint32'], `${id} matrix.startRows`);
    validateRequirement(
      id,
      matrix.startRows.length === matrix.startNodes.length,
      `matrix.startRows length must equal matrix.startNodes length; received ${matrix.startRows.length}`
    );
  }
  if (matrix.targetNodes) {
    validateSinglePackedView(matrix.targetNodes, ['uint32'], `${id} matrix.targetNodes`);
    validateRequirement(
      id,
      matrix.targetNodes.length === matrix.columnCount,
      `matrix.targetNodes length must equal columnCount ${matrix.columnCount}; received ${matrix.targetNodes.length}`
    );
  }
  validateRequirement(
    id,
    facilitiesInColumns ||
      (!matrix.startRows &&
        matrix.startsPerRow === 1 &&
        matrix.startNodes.length === matrix.rowCount),
    'facility rows require one start node per row without startRows; use a target-list matrix with facilityAxis columns for grouped starts'
  );
  const facilityNodes = facilitiesInColumns ? matrix.targetNodes : matrix.startNodes;
  if (assignmentNodes) {
    validateSinglePackedView(assignmentNodes, ['uint32'], `${id} assignmentNodes`);
    validateRequirement(
      id,
      assignmentNodes.length === demandCount,
      `assignmentNodes length must equal demandCount ${demandCount}; received ${assignmentNodes.length}`
    );
  }
  const inputs = {
    'matrix.values': matrix.values,
    'matrix.converged': matrix.converged,
    'matrix.sourceComplete': matrix.sourceComplete,
    'matrix.costLimit': matrix.costLimit,
    'matrix.startNodes': matrix.startNodes,
    'matrix.startRows': matrix.startRows,
    'matrix.targetNodes': matrix.targetNodes,
    demandWeights: allocationProps.demandWeights,
    coverageDistance: allocationProps.coverageDistance
  };
  const outputs = {
    'output.selectedFacilities': output.selectedFacilities,
    'output.assignments': output.assignments,
    'output.assignedCosts': output.assignedCosts,
    'output.objective': output.objective,
    'output.status': output.status,
    assignmentNodes
  };
  // Every supplied view must belong to this graph; storage usage and binding limits apply only to
  // the views a dispatch binds. Node-label maps are read only by the optional mapping pass.
  validateGraphViewsBelongToGraph(id, graph, [...Object.values(inputs), ...Object.values(outputs)]);
  const facilityNodesName = facilitiesInColumns ? 'matrix.targetNodes' : 'matrix.startNodes';
  validateGraphChunkBindingRanges(graph, id, {
    'matrix.values': matrix.values,
    'matrix.converged': matrix.converged,
    'matrix.sourceComplete': matrix.sourceComplete,
    'matrix.costLimit': matrix.costLimit,
    demandWeights: allocationProps.demandWeights,
    ...(allocationProps.operation !== 'p-median'
      ? {coverageDistance: allocationProps.coverageDistance}
      : {}),
    ...(assignmentNodes ? {[facilityNodesName]: facilityNodes} : {}),
    ...outputs
  });
  // Compare each input to the destinations independently so read-only inputs can alias one another.
  for (const [name, input] of Object.entries(inputs)) {
    if (input) {
      validateDisjointWritableViews(id, {...outputs, [name]: input}, {separateDispatches: true});
    }
  }
  // The mapping pass binds both reads and the destination in the same WebGPU usage scope.
  validateGraphOutputsDisjointFromInputs(
    id,
    {assignmentNodes},
    {
      'output.assignments': output.assignments,
      [facilityNodesName]: facilityNodes
    }
  );
  // Validate allocation dimensions/options before registering any adapter scratch. Validation
  // depends on the dense dimensions, not its axis order; the final binding is replaced below.
  const validated = new GPULocationAllocation({
    ...allocationProps,
    id,
    output,
    costs: matrix.values,
    facilityCount,
    costsComplete: matrix.converged,
    costLimit: matrix.costLimit
  });
  const {device} = graph;
  validateMaximumCount(
    id,
    'facilityCount',
    facilityCount,
    getGPULocationAllocationMaximumFacilityCount(device)
  );
  validateMaximumCount(
    id,
    'demand rows',
    demandCount,
    getGPULocationAllocationMaximumDemandCount(device)
  );
  if (validated.maximumSwapIterations > 0) {
    // Each selected slot and candidate pair needs two float32 scores in a single binding.
    validateMaximumCount(
      id,
      'maximumFacilityCount * facilityCount for swaps',
      validated.props.maximumFacilityCount * facilityCount,
      getStorageBindingElementLimit(device, 2 * Float32Array.BYTES_PER_ELEMENT)
    );
  }
  let costs = matrix.values;
  if (!facilitiesInColumns)
    costs = createTransientView(graph, `${id}-demand-major`, 'float32', matrix.values.length);
  let costsComplete = matrix.converged!;
  if (matrix.sourceComplete)
    costsComplete = createTransientView(graph, `${id}-costs-complete`, 'uint32', 1);
  const contributor =
    costs === matrix.values && costsComplete === matrix.converged
      ? validated
      : new GPULocationAllocation({
          ...validated.props,
          id,
          costs,
          facilityCount,
          costsComplete,
          costLimit: matrix.costLimit
        });
  if (!facilitiesInColumns)
    graph.add(
      new GPUTranspose({
        id: `${id}-transpose`,
        input: matrix.values,
        output: costs,
        rows: matrix.rowCount,
        columns: matrix.columnCount
      })
    );
  if (matrix.sourceComplete)
    graph.add(
      createWGSLKernelNode(graph, {
        id: `${id}-combine-costs-complete`,
        operation: 'NetworkLocationAllocationAdapter',
        invocationCount: 2,
        bindings: [
          {name: 'search', view: matrix.converged!, type: 'u32', access: 'read'},
          {name: 'source', view: matrix.sourceComplete, type: 'u32', access: 'read'},
          {name: 'complete', view: costsComplete, type: 'u32', access: 'read_write'}
        ],
        body: 'if (index == 0u) { complete[completeOffset] = u32(search[searchOffset] != 0u && source[sourceOffset] != 0u); }'
      })
    );
  graph.add(contributor);
  if (assignmentNodes)
    graph.add(
      createWGSLKernelNode(graph, {
        id: `${id}-assignment-nodes`,
        operation: 'NetworkLocationAllocationAdapter',
        invocationCount: demandCount,
        bindings: [
          {name: 'assignments', view: output.assignments, type: 'u32', access: 'read'},
          ...(facilityNodes
            ? [
                {
                  name: 'facilityNodes',
                  view: facilityNodes,
                  type: 'u32' as const,
                  access: 'read' as const
                }
              ]
            : []),
          {name: 'nodes', view: assignmentNodes, type: 'u32', access: 'read_write'}
        ],
        body: `let facility = assignments[assignmentsOffset + index];
  var node = 0xffffffffu;
  if (facility < ${facilityCount}u) { node = ${facilityNodes ? 'facilityNodes[facilityNodesOffset + facility]' : 'facility'}; }
  nodes[nodesOffset + index] = node;`
      })
    );
  return {contributor, facilityNodes};
}
