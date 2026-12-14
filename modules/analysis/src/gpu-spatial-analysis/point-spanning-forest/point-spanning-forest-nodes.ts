// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCompaction} from '@luma.gl/graph/gpu-primitives';
import {type GPUCommandGraph} from '@luma.gl/graph/api';
import {createParallelTreeBuilder} from '../../analysis-core/kernels/parallel-merge-tree';
import {getWGSLKernelBinding} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUPointMinimumSpanningForestProps} from './gpu-point-minimum-spanning-forest';
import {createForestCandidateNodes} from './point-spanning-forest-candidates';
import {
  FOREST_DISTANCE_KEY_WGSL,
  FOREST_EDGE_ENDPOINTS_WGSL
} from './point-spanning-forest-kernels';
import {POINT_SPANNING_FOREST_OPERATION} from './point-spanning-forest-parameters';
import {createForestRoundNodes} from './point-spanning-forest-rounds';
import {createForestTreeNodes} from './point-spanning-forest-tree';
import {createForestVerificationNodes} from './point-spanning-forest-verification';

export function getPointSpanningForestNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUPointMinimumSpanningForestProps & {
    id: string;
    vertexCount: number;
    edgeCount: number;
    maximumIterations: number;
  }
) {
  const {id, input, output, parameters, vertexCount, edgeCount, maximumIterations} = props;
  const {status} = output;
  const candidates = createForestCandidateNodes(
    graph,
    `${id}-candidates`,
    input,
    vertexCount,
    edgeCount
  );
  const {
    candidateCount,
    endpoints,
    indices,
    sortedIndices,
    sortedWeights,
    invalidCount,
    candidateOverflow,
    exponentRange,
    precisionLimited
  } = candidates;
  const rounds = createForestRoundNodes(graph, {
    id: `${id}-boruvka`,
    vertexCount,
    maximumIterations,
    endpoints,
    sortedIndices,
    sortedWeights
  });
  const {nodes, createWordView, appendKernel} = createParallelTreeBuilder(
    graph,
    id,
    POINT_SPANNING_FOREST_OPERATION
  );
  const compactRanks = createWordView('compact-ranks', candidateCount);
  const total = createWordView('forest-edge-total', 1);
  nodes.push(
    ...candidates.nodes,
    ...rounds.nodes,
    ...new GPUCompaction({
      id: `${id}-compact-ranks`,
      input: indices,
      flags: rounds.flags,
      output: compactRanks,
      count: total
    }).getCommandNodes(graph)
  );
  const tree = createForestTreeNodes(graph, {
    id: `${id}-tree`,
    vertexCount,
    maximumForestEdges: Math.min(vertexCount - 1, edgeCount),
    compactRanks,
    total,
    endpoints,
    sortedIndices,
    sortedWeights,
    parameters,
    clusterLabels: output.clusterLabels
  });
  nodes.push(...tree.nodes);

  const capacity = output.ids.length;
  const totalBinding = getWGSLKernelBinding('total', total);
  const parametersBinding = {
    name: 'parameters',
    view: parameters,
    type: 'u32',
    access: 'read'
  } as const;
  const statusBindings = [
    getWGSLKernelBinding('progress', rounds.progress),
    getWGSLKernelBinding('invalidCount', invalidCount),
    getWGSLKernelBinding('candidateOverflow', candidateOverflow)
  ];
  appendKernel(
    'publish-counts',
    1,
    [
      totalBinding,
      getWGSLKernelBinding('count', status.count, 'read_write'),
      getWGSLKernelBinding('requiredCount', status.requiredCount, 'read_write'),
      getWGSLKernelBinding('overflow', status.overflow, 'read_write'),
      getWGSLKernelBinding('componentCount', status.componentCount, 'read_write')
    ],
    `let forestEdges = total[totalOffset];
count[countOffset] = min(forestEdges, ${capacity}u);
requiredCount[requiredCountOffset] = forestEdges;
overflow[overflowOffset] = select(0u, 1u, forestEdges > ${capacity}u);
componentCount[componentCountOffset] = ${vertexCount}u - forestEdges;`
  );
  appendKernel(
    'publish-diagnostics',
    1,
    [
      ...statusBindings,
      getWGSLKernelBinding('outIterationCount', status.iterationCount, 'read_write'),
      getWGSLKernelBinding('outConverged', status.converged, 'read_write'),
      getWGSLKernelBinding('outIterationLimitReached', status.iterationLimitReached, 'read_write'),
      getWGSLKernelBinding('outInvalidCount', status.invalidCount, 'read_write'),
      getWGSLKernelBinding('outCandidateOverflow', status.candidateOverflow, 'read_write')
    ],
    `outIterationCount[outIterationCountOffset] = progress[progressOffset + 1u];
outConverged[outConvergedOffset] = 1u - progress[progressOffset];
outIterationLimitReached[outIterationLimitReachedOffset] = progress[progressOffset];
outInvalidCount[outInvalidCountOffset] = invalidCount[invalidCountOffset];
outCandidateOverflow[outCandidateOverflowOffset] = candidateOverflow[candidateOverflowOffset];`
  );
  appendKernel(
    'publish-completeness',
    1,
    [
      parametersBinding,
      totalBinding,
      ...statusBindings,
      ...(precisionLimited ? [getWGSLKernelBinding('precisionLimited', precisionLimited)] : []),
      getWGSLKernelBinding('complete', status.complete, 'read_write')
    ],
    `let admissible = getDistanceKey(parameters[parametersOffset]) <= 0x7f800000u;
complete[completeOffset] = select(0u, 1u,
  admissible && total[totalOffset] <= ${capacity}u && progress[progressOffset] == 0u &&
  invalidCount[invalidCountOffset] == 0u && candidateOverflow[candidateOverflowOffset] == 0u
  ${precisionLimited ? '&& precisionLimited[precisionLimitedOffset] == 0u' : ''}
);`,
    FOREST_DISTANCE_KEY_WGSL
  );
  if (capacity > 0) {
    const edgeBindings = [
      totalBinding,
      getWGSLKernelBinding('compactRanks', compactRanks),
      getWGSLKernelBinding('sortedWeights', sortedWeights)
    ];
    const readRank = `if (index >= total[totalOffset]) { return; }
let rank = compactRanks[compactRanksOffset + index];`;
    appendKernel(
      'publish-edges',
      capacity,
      [
        ...edgeBindings,
        getWGSLKernelBinding('sortedIndices', sortedIndices),
        getWGSLKernelBinding('endpoints', endpoints),
        getWGSLKernelBinding('outputIds', output.ids, 'read_write'),
        getWGSLKernelBinding('outputEndpoints', output.endpoints, 'read_write'),
        {name: 'outputWeights', view: output.weights, type: 'u32', access: 'read_write'}
      ],
      `${readRank}
let source = sortedIndices[sortedIndicesOffset + rank];
let endpointsKey = endpoints[endpointsOffset + source];
outputIds[outputIdsOffset + index] = source;
outputEndpoints[outputEndpointsOffset + 2u * index] = getLowerEndpoint(endpointsKey);
outputEndpoints[outputEndpointsOffset + 2u * index + 1u] = getHigherEndpoint(endpointsKey);
outputWeights[outputWeightsOffset + index] = sortedWeights[sortedWeightsOffset + rank];`,
      FOREST_EDGE_ENDPOINTS_WGSL
    );
    appendKernel(
      'publish-persistence',
      capacity,
      [
        ...edgeBindings,
        {name: 'persistencePairs', view: output.persistencePairs, type: 'u32', access: 'read_write'}
      ],
      `${readRank}
persistencePairs[persistencePairsOffset + 2u * index] = 0u;
persistencePairs[persistencePairsOffset + 2u * index + 1u] = sortedWeights[sortedWeightsOffset + rank];`
    );
  }

  const approximation = getWGSLKernelBinding('approximation', status.approximation, 'read_write');
  if (input.kind === 'points' && input.verification && exponentRange) {
    const {nodeCount, parents} = tree;
    const verification = createForestVerificationNodes(graph, {
      id: `${id}-verify`,
      vertexCount,
      nodeCount,
      positions: input.positions,
      parameters,
      parents,
      exponentRange,
      compactRanks,
      total,
      endpoints,
      sortedIndices,
      invalidCount
    });
    nodes.push(...verification.nodes);
    // Fold the two loss-count checks into one word before the final certificate, to stay
    // within eight storage bindings per dispatch.
    const eligible = createWordView('verification-eligible', 1);
    appendKernel(
      'verification-eligibility',
      1,
      [...statusBindings, getWGSLKernelBinding('eligible', eligible, 'read_write')],
      `eligible[eligibleOffset] = select(0u, 1u, progress[progressOffset] == 0u &&
  invalidCount[invalidCountOffset] == 0u && candidateOverflow[candidateOverflowOffset] == 0u);`
    );
    appendKernel(
      'publish-certificates',
      1,
      [
        totalBinding,
        getWGSLKernelBinding('verificationState', verification.verificationState),
        getWGSLKernelBinding('eligible', eligible),
        getWGSLKernelBinding('violation', verification.violation),
        getWGSLKernelBinding('cutPropertyVerified', status.cutPropertyVerified!, 'read_write'),
        getWGSLKernelBinding(
          'euclideanVerified',
          status.euclideanMinimumSpanningTreeVerified!,
          'read_write'
        ),
        approximation
      ],
      `let cutVerified = verificationState[verificationStateOffset] != 0u &&
  eligible[eligibleOffset] != 0u && violation[violationOffset] == 0u;
let forestEdges = total[totalOffset];
let coversMaximum = verificationState[verificationStateOffset + 4u] != 0u;
let euclidean = cutVerified && forestEdges == ${vertexCount - 1}u && coversMaximum;
cutPropertyVerified[cutPropertyVerifiedOffset] = select(0u, 1u, cutVerified);
euclideanVerified[euclideanVerifiedOffset] = select(0u, 1u, euclidean);
approximation[approximationOffset] = select(1u, 0u, euclidean);`
    );
  } else {
    appendKernel(
      'publish-approximation',
      1,
      [approximation],
      `approximation[approximationOffset] = ${input.kind === 'points' ? 1 : 0}u;`
    );
  }
  return nodes;
}
