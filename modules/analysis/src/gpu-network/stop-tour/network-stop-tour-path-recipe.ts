// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUNetworkCostMatrixResult} from '../../analysis-core/contracts/network-cost-matrix-result';
import {validateGPUNetworkTopology} from '../../analysis-core/contracts/network-topology';
import {
  addPreparedRecipe,
  capturePreparedRecipeStatusFields
} from '../../analysis-core/graph-support/prepared-recipe';
import {
  RecipeBuilder,
  type GPURecipeResult
} from '../../analysis-core/graph-support/recipe-builder';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  validateCapacity,
  validateCompactOutput,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createPublishNode,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPU_NETWORK_PATH_MAXIMUM_LENGTH,
  GPUNetworkPathExtraction,
  type GPUNetworkPathExtractionOutput
} from '../network-analysis/gpu-network-path-extraction';
import {
  GPUNetworkReachability,
  type GPUNetworkReachabilityProps
} from '../network-reachability/index';
import {
  getNetworkPhysicalBuffer,
  getSubView,
  validateNetworkViewBindings
} from '../network-view-utils';
import type {GPUNetworkStopTourOutput} from './gpu-network-stop-tour';

const OPERATION = 'addNetworkStopTourLegPathRecipe';

/** One selected leg of a GPU-resident stop order and its caller-owned path destinations. */
export type NetworkStopTourLegPathRecipeProps = {
  id?: string;
  tour: Pick<GPUNetworkStopTourOutput, 'stopNodes' | 'validity'>;
  /** Zero-based leg position, from position legIndex to position legIndex + 1. */
  legIndex: number;
  /** The CSR and live weights used by the matrix producer, with its certificate if supplied. */
  topology: GPUNetworkReachabilityProps['topology'];
  /** Pass the matrix result to retain its search direction and optional per-frame cutoff. */
  matrix?: Pick<GPUNetworkCostMatrixResult, 'direction' | 'costLimit'>;
  maximumIterations?: number;
  maximumTieIterations?: number;
  maximumPathLength?: number;
  nodeIds?: GraphDataView<'uint32'>;
  output: GPUNetworkPathExtractionOutput;
};

/** Named output and resident handoff views of a reconstructed leg. */
export type NetworkStopTourLegPathRecipeResult = GPURecipeResult<
  {path: GPUNetworkPathExtractionOutput},
  {
    /** The endpoints as read by the search, swapped for reverse CSR. */
    startNodes: GraphDataView<'uint32'>;
    targetNodes: GraphDataView<'uint32'>;
    searchConverged: GraphDataView<'uint32'>;
  }
>;

/**
 * Recomputes one chosen leg's predecessor tree with existing reachability and extracts the
 * directed node path. Declare the tour before this recipe. The two endpoints are subviews of its
 * ordered nodes, and validity gates both stages on every submission. Use the matrix's actual
 * search CSR and zero seed costs. With a reverse matrix, pass `matrix.result` and its reverse
 * CSR. The recipe searches from the leg's end, then publishes the path in physical travel
 * order, including the travel-order prefix when the caller's capacity is smaller than the path.
 * A supplied topology certificate qualifies the `leg-reachability` stage. Its `complete`
 * requires a complete topology and converged search. A failed certificate suppresses the path.
 */
export function addNetworkStopTourLegPathRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: NetworkStopTourLegPathRecipeProps
): NetworkStopTourLegPathRecipeResult {
  return addPreparedRecipe(graph, props, declareNetworkStopTourLegPathRecipe, 'declared');
}

function declareNetworkStopTourLegPathRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: NetworkStopTourLegPathRecipeProps
): NetworkStopTourLegPathRecipeResult {
  const id = props.id ?? 'network-stop-tour-leg-path';
  const {tour, topology, legIndex, nodeIds} = props;
  const direction = props.matrix?.direction ?? 'start-to-target';
  const costLimit = props.matrix?.costLimit;
  validateRequirement(
    id,
    direction === 'start-to-target' || direction === 'target-to-start',
    "matrix.direction must be 'start-to-target' or 'target-to-start'"
  );
  const reverseSearch = direction === 'target-to-start';
  const {stopNodes, validity} = tour;
  validateSinglePackedView(stopNodes, ['uint32'], `${id} tour.stopNodes`);
  validateSinglePackedView(validity, ['uint32'], `${id} tour.validity`);
  validateViewLength(id, 'tour.validity', validity, 1);
  validateCapacity(id, 'legIndex', legIndex, 0, stopNodes.length - 2);
  const {nodeCount} = validateGPUNetworkTopology(id, topology, {weights: true});
  const topologyStatus = topology.status;
  const topologyComplete = topologyStatus?.complete;
  validateRequirement(
    id,
    topologyStatus === undefined || Boolean(topologyComplete),
    'topology.status.complete is required when topology.status is supplied'
  );
  if (topologyComplete) {
    validateSinglePackedView(topologyComplete, ['uint32'], `${id} topology.status.complete`);
    validateViewLength(id, 'topology.status.complete', topologyComplete, 1);
  }
  validateRequirement(id, props.output != null, 'output must supply path destinations');
  const ports = captureConstructionFields(props.output, [
    'ids',
    'nodeRows',
    'lineOffsets',
    'pathFound',
    'pathCosts',
    'status'
  ]);
  validateRequirement(
    id,
    ports.status != null,
    'output.status must supply count and overflow destinations'
  );
  const output = Object.freeze({
    ...ports,
    status: capturePreparedRecipeStatusFields(id, ports.status, [
      'count',
      'overflow',
      'requiredCount',
      'candidateOverflow',
      'unrepresentable'
    ])
  });
  const inputViews = {
    'tour.stopNodes': stopNodes,
    'tour.validity': validity,
    'topology.offsets': topology.offsets,
    'topology.neighbors': topology.neighbors,
    'topology.weights': topology.weights,
    'topology.nodePositions': topology.nodePositions,
    'topology.status.complete': topologyComplete,
    'matrix.costLimit': costLimit,
    nodeIds
  };
  const outputViews = {
    'output.ids': output.ids,
    'output.nodeRows': output.nodeRows,
    'output.lineOffsets': output.lineOffsets,
    'output.pathFound': output.pathFound,
    'output.pathCosts': output.pathCosts,
    'output.status.count': output.status.count,
    'output.status.overflow': output.status.overflow,
    'output.status.requiredCount': output.status.requiredCount,
    'output.status.candidateOverflow': output.status.candidateOverflow,
    'output.status.unrepresentable': output.status.unrepresentable
  };
  validateGraphOutputsDisjointFromInputs(id, outputViews, inputViews);

  // A predecessor chain that reaches its root cannot visit more nodes than the CSR contains.
  const reverseCapacity = reverseSearch ? Math.min(nodeCount, GPU_NETWORK_PATH_MAXIMUM_LENGTH) : 0;
  if (reverseSearch) {
    validateCompactOutput(id, output);
    if (output.nodeRows) {
      validateSinglePackedView(output.nodeRows, ['uint32'], `${id} output.nodeRows`);
      validateViewLength(id, 'output.nodeRows', output.nodeRows, output.ids.length);
    }
    const buffers = Object.values(outputViews)
      .filter(view => view !== undefined)
      .map(getNetworkPhysicalBuffer);
    validateRequirement(
      id,
      new Set(buffers).size === buffers.length,
      'output views must use separate physical buffers'
    );
  }
  validateNetworkViewBindings(
    id,
    graph,
    [...Object.values(inputViews), ...Object.values(outputViews)],
    {'leg search values': nodeCount * 4, 'reverse path values': reverseCapacity * 4}
  );

  const startNodes = getSubView(graph, stopNodes, legIndex + Number(reverseSearch), 1);
  const targetNodes = getSubView(graph, stopNodes, legIndex + Number(!reverseSearch), 1);
  const createScratch = <Format extends 'uint32' | 'float32'>(
    role: string,
    format: Format,
    length: number
  ) => createContributorTransientView(graph, `${id}-internal-${role}`, format, length);
  const costs = createScratch('costs', 'float32', nodeCount);
  const predecessors = createScratch('predecessors', 'uint32', nodeCount);
  const searchConverged = createScratch('converged', 'uint32', 1);
  const inputIncomplete = topologyComplete
    ? createScratch('input-incomplete', 'uint32', 1)
    : undefined;
  const predecessorsComplete = inputIncomplete
    ? createScratch('predecessors-complete', 'uint32', 1)
    : searchConverged;
  const search = new GPUNetworkReachability({
    id: `${id}-search`,
    topology,
    startNodes,
    startCount: validity,
    costLimit,
    maximumIterations: props.maximumIterations,
    maximumTieIterations: props.maximumTieIterations,
    output: {costs, predecessors, status: {converged: searchConverged, inputIncomplete}}
  });
  const searchOutput = reverseSearch
    ? {
        ...output,
        ids: createScratch('reverse-ids', 'uint32', reverseCapacity),
        nodeRows: output.nodeRows
          ? createScratch('reverse-rows', 'uint32', reverseCapacity)
          : undefined,
        status: {
          ...output.status,
          count: createScratch('reverse-count', 'uint32', 1),
          overflow: createScratch('reverse-overflow', 'uint32', 1)
        }
      }
    : output;
  const extraction = new GPUNetworkPathExtraction({
    id: `${id}-extract`,
    predecessors,
    costs,
    targets: targetNodes,
    targetCount: validity,
    predecessorsComplete,
    maximumPathLength: props.maximumPathLength,
    nodeIds,
    output: searchOutput
  });
  const builder = new RecipeBuilder(graph);
  builder.add(search);
  if (inputIncomplete) {
    builder.addGlue(
      'leg-reachability-completeness',
      createWGSLKernelNode(graph, {
        id: `${id}-reachability-completeness`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          {name: 'searchConverged', view: searchConverged, type: 'u32', access: 'read'},
          {name: 'inputIncomplete', view: inputIncomplete, type: 'u32', access: 'read'},
          {name: 'complete', view: predecessorsComplete, type: 'u32', access: 'read_write'}
        ],
        body: `complete[completeOffset] = u32(
    searchConverged[searchConvergedOffset] != 0u && inputIncomplete[inputIncompleteOffset] == 0u
  );`
      })
    );
  }
  builder.add(extraction);
  if (reverseSearch) addReverseLegPublication(builder, id, searchOutput, output);
  return {
    contributors: builder.contributors,
    outputs: {path: output},
    intermediates: {startNodes, targetNodes, searchConverged},
    status: {
      stages: [
        {
          stage: 'leg-reachability',
          status: {
            converged: searchConverged,
            ...(inputIncomplete ? {complete: predecessorsComplete} : {})
          }
        },
        {stage: 'leg-path-extraction', status: output.status}
      ]
    }
  };
}

function addReverseLegPublication<Parameters>(
  builder: RecipeBuilder<Parameters>,
  id: string,
  reversed: GPUNetworkPathExtractionOutput,
  output: GPUNetworkPathExtractionOutput
): void {
  const {graph} = builder;
  const count = reversed.status.count;
  const capacity = Math.min(output.ids.length, reversed.ids.length);
  if (capacity > 0) {
    const bindings: WGSLKernelBinding[] = [
      {name: 'pathCount', view: count, type: 'u32', access: 'read'},
      {name: 'reverseIds', view: reversed.ids, type: 'u32', access: 'read'},
      {name: 'outIds', view: output.ids, type: 'u32', access: 'read_write'}
    ];
    if (reversed.nodeRows && output.nodeRows) {
      bindings.push(
        {name: 'reverseRows', view: reversed.nodeRows, type: 'u32', access: 'read'},
        {name: 'outRows', view: output.nodeRows, type: 'u32', access: 'read_write'}
      );
    }
    builder.addGlue(
      'leg-travel-order',
      createWGSLKernelNode(graph, {
        id: `${id}-travel-order`,
        operation: OPERATION,
        bindings,
        invocationCount: capacity,
        body: /* wgsl */ `
  let length = pathCount[pathCountOffset];
  if (index >= length) { return; }
  let reverseIndex = length - index - 1u;
  outIds[outIdsOffset + index] = reverseIds[reverseIdsOffset + reverseIndex];
  ${output.nodeRows ? 'outRows[outRowsOffset + index] = reverseRows[reverseRowsOffset + reverseIndex];' : ''}
`
      })
    );
  }
  builder.addGlue(
    'leg-capacity',
    createPublishNode(graph, {
      id: `${id}-capacity`,
      operation: OPERATION,
      requiredCount: count,
      overflowSources: [reversed.status.overflow],
      // The extractor already writes optional status words and unclamped path offsets.
      output: {
        ids: output.ids,
        status: {count: output.status.count, overflow: output.status.overflow}
      }
    })
  );
}
