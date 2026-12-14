// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {fp64arithmetic} from '@luma.gl/shaders';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPULinearNetworkConflationProps} from './gpu-linear-network-conflation';
import {CONFLATION_MISSING_WGSL, CONFLATION_SEGMENT_WORDS} from './network-conflation-kernels';
import {NETWORK_CONFLATION_OPERATION} from './network-conflation-parameters';
import {
  getTopologyEdgeDeclarations,
  getTopologyEnumerateBody,
  getTopologyPathDeclarations,
  getTopologyPublishBody,
  getTopologySummaryDeclarations,
  TOPOLOGY_ENUMERATE_DECLARATIONS,
  TOPOLOGY_OPTION_HEADER_WORDS,
  TOPOLOGY_ROW_WORDS,
  TOPOLOGY_SELECTION_HEADER_WORDS,
  TOPOLOGY_SOLVE_BODY,
  TOPOLOGY_SOLVE_DECLARATIONS,
  TOPOLOGY_SUMMARY_BODY,
  TOPOLOGY_SUMMARY_WORDS
} from './network-conflation-topology-kernels';
import {
  NETWORK_CONFLATION_TOPOLOGY_LIMITS,
  TOPOLOGY_STATUS_FIELDS,
  type GPULinearNetworkConflationPathOutput,
  type GPULinearNetworkConflationTopology
} from './network-conflation-topology-parameters';

const OPERATION = NETWORK_CONFLATION_OPERATION;
// Eight stages here, the station projection and the candidate join's segment truncation writer.
export const CONFLATION_TOPOLOGY_COMMAND_NODE_ALLOWANCE = 10;

export type ConflationTopologyStage = {
  topology: GPULinearNetworkConflationTopology;
  paths: GPULinearNetworkConflationPathOutput;
  geometryStatus: GPULinearNetworkConflationProps['output']['status'];
};

type ScoredConflationGroups = {
  sortedKeys: GraphDataView<'uint32'>;
  sortedIndices: GraphDataView<'uint32'>;
  aggregates: GraphDataView<'float32x3'>;
  candidatePairs: GraphDataView<'uint32x2'>;
  candidateTruncated: GraphDataView<'uint32'>;
  targetSegments: GraphDataView<'uint32'>;
  stationEvidence: GraphDataView<'uint32'>;
  scores: GraphDataView<'float32'>;
  winningRow: GraphDataView<'uint32'>;
  featureUnresolved: GraphDataView<'uint32'>;
};

function getTopologyScratchLengths(topology: GPULinearNetworkConflationTopology) {
  const {sourceEdges, targetEdges, maximumPathEdgeCount} = topology;
  const targetCount = targetEdges.length;
  return {
    summaries: Math.max(1, sourceEdges.length * targetCount * TOPOLOGY_SUMMARY_WORDS),
    pathOptions: Math.max(
      1,
      targetCount *
        NETWORK_CONFLATION_TOPOLOGY_LIMITS.maximumPathOptionCount *
        (TOPOLOGY_OPTION_HEADER_WORDS + maximumPathEdgeCount)
    ),
    rows: Math.max(1, targetCount * TOPOLOGY_ROW_WORDS),
    truncatedFeatures: Math.max(1, targetCount),
    selection: TOPOLOGY_SELECTION_HEADER_WORDS + targetCount
  };
}

export function getTopologyScratchBytes(topology: GPULinearNetworkConflationTopology) {
  return Object.fromEntries(
    Object.entries(getTopologyScratchLengths(topology)).map(([name, words]) => [
      `topology ${name} scratch`,
      words * Uint32Array.BYTES_PER_ELEMENT
    ])
  );
}

export function getConflationTopologyNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  stage: ConflationTopologyStage,
  groups?: ScoredConflationGroups
): GPUCommandNode<Parameters>[] {
  const {topology, paths, geometryStatus} = stage;
  const {sourceEdges, targetEdges, maximumPathEdgeCount} = topology;
  const lengths = getTopologyScratchLengths(topology);
  const summaries = createTransientView(graph, `${id}-path-summaries`, 'uint32', lengths.summaries);
  const pathOptions = createTransientView(
    graph,
    `${id}-path-options`,
    'uint32',
    lengths.pathOptions
  );
  const topologyRows = createTransientView(graph, `${id}-path-rows`, 'uint32', lengths.rows);
  const selection = createTransientView(graph, `${id}-path-selection`, 'uint32', lengths.selection);
  const truncatedFeatures = groups
    ? createTransientView(graph, `${id}-truncated-features`, 'uint32', lengths.truncatedFeatures)
    : undefined;
  const pathDeclarations = getTopologyPathDeclarations(
    sourceEdges.length,
    targetEdges.length,
    maximumPathEdgeCount
  );
  const edgeDeclarations = getTopologyEdgeDeclarations(
    sourceEdges.length > 0,
    targetEdges.length > 0
  );
  const edgeBindings = [
    ...(sourceEdges.length > 0 ? [getWGSLKernelBinding('sourceEdges', sourceEdges)] : []),
    ...(targetEdges.length > 0 ? [getWGSLKernelBinding('targetEdges', targetEdges)] : [])
  ];
  const nodes = [
    createFillNode(graph, {
      id: `${id}-clear-path-summaries`,
      operation: OPERATION,
      view: summaries,
      type: 'u32',
      value: '0u'
    })
  ];
  if (groups && truncatedFeatures) {
    nodes.push(
      createFillNode(graph, {
        id: `${id}-clear-truncated-features`,
        operation: OPERATION,
        view: truncatedFeatures,
        type: 'u32',
        value: '0u'
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-collect-truncated-features`,
        operation: OPERATION,
        variant: 'collect-truncated-features',
        invocationCount: groups.candidateTruncated.length,
        bindings: [
          getWGSLKernelBinding('candidateTruncated', groups.candidateTruncated),
          getWGSLKernelBinding('targetSegments', groups.targetSegments),
          getWGSLKernelBinding('truncatedFeatures', truncatedFeatures, 'atomic')
        ],
        declarations: `${CONFLATION_MISSING_WGSL}
const SEGMENT_WORDS: u32 = ${CONFLATION_SEGMENT_WORDS}u;`,
        body: `if (candidateTruncated[candidateTruncatedOffset + index] == 0u) { return; }
  let feature = targetSegments[targetSegmentsOffset + index * SEGMENT_WORDS + 4u];
  if (feature != NO_MATCH) { atomicStore(&truncatedFeatures[truncatedFeaturesOffset + feature], 1u); }`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-summarize-path-candidates`,
        operation: OPERATION,
        variant: 'summarize-path-candidates',
        invocationCount: groups.sortedKeys.length,
        bindings: [
          getWGSLKernelBinding('sortedKeys', groups.sortedKeys),
          getWGSLKernelBinding('sortedIndices', groups.sortedIndices),
          getWGSLKernelBinding('aggregates', groups.aggregates),
          getWGSLKernelBinding('candidatePairs', groups.candidatePairs),
          getWGSLKernelBinding('stationEvidence', groups.stationEvidence),
          getWGSLKernelBinding('scores', groups.scores),
          getWGSLKernelBinding('summaries', summaries, 'read_write')
        ],
        modules: [fp64arithmetic],
        declarations: getTopologySummaryDeclarations(sourceEdges.length, groups.sortedKeys.length),
        body: TOPOLOGY_SUMMARY_BODY
      })
    );
  }
  if (targetEdges.length > 0) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-enumerate-paths`,
        operation: OPERATION,
        variant: 'enumerate-paths',
        invocationCount: targetEdges.length,
        bindings: [
          ...edgeBindings,
          getWGSLKernelBinding('summaries', summaries),
          getWGSLKernelBinding('pathOptions', pathOptions, 'read_write'),
          getWGSLKernelBinding('topologyRows', topologyRows, 'read_write'),
          ...(groups && truncatedFeatures
            ? [
                getWGSLKernelBinding('featureUnresolved', groups.featureUnresolved),
                getWGSLKernelBinding('truncatedFeatures', truncatedFeatures)
              ]
            : [])
        ],
        declarations: `${pathDeclarations}\n${edgeDeclarations}\n${TOPOLOGY_ENUMERATE_DECLARATIONS}`,
        body: getTopologyEnumerateBody(Boolean(groups && truncatedFeatures))
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-solve-paths`,
      operation: OPERATION,
      variant: 'solve-paths',
      // Reference-tier search validates bounded input edge tables and tests partial assignments.
      // contract-allow: single-invocation TOPOLOGY_MAXIMUM_SOURCE_EDGE_COUNT = 32, TOPOLOGY_MAXIMUM_TARGET_EDGE_COUNT = 16, TOPOLOGY_MAXIMUM_ITERATIONS = 4096.
      invocationCount: 1,
      bindings: [
        ...edgeBindings,
        getWGSLKernelBinding('pathOptions', pathOptions),
        getWGSLKernelBinding('topologyRows', topologyRows),
        getWGSLKernelBinding('selection', selection, 'read_write'),
        getWGSLKernelBinding('geometryInvalid', geometryStatus.invalidCount),
        getWGSLKernelBinding('geometryOverflow', geometryStatus.candidateOverflow)
      ],
      declarations: `${pathDeclarations}\n${edgeDeclarations}\n${TOPOLOGY_SOLVE_DECLARATIONS}
override MAXIMUM_ITERATIONS: u32;`,
      constants: {
        MAXIMUM_ITERATIONS:
          topology.maximumIterations ?? NETWORK_CONFLATION_TOPOLOGY_LIMITS.defaultMaximumIterations
      },
      body: TOPOLOGY_SOLVE_BODY
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-path-status`,
      operation: OPERATION,
      variant: 'publish-path-status',
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('selection', selection),
        ...TOPOLOGY_STATUS_FIELDS.map(field =>
          getWGSLKernelBinding(field, paths.status[field], 'read_write')
        )
      ],
      body: TOPOLOGY_STATUS_FIELDS.map(
        (field, word) => `${field}[${field}Offset] = selection[selectionOffset + ${word}u];`
      ).join('\n')
    })
  );
  if (targetEdges.length > 0) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-paths`,
        operation: OPERATION,
        variant: 'publish-paths',
        invocationCount: targetEdges.length,
        bindings: [
          getWGSLKernelBinding('pathOptions', pathOptions),
          getWGSLKernelBinding('selection', selection),
          ...(groups ? [getWGSLKernelBinding('winningRow', groups.winningRow, 'read_write')] : []),
          getWGSLKernelBinding('pathState', paths.pathState, 'read_write'),
          getWGSLKernelBinding('edgeCount', paths.edgeCount, 'read_write'),
          getWGSLKernelBinding('sourceEdgeRows', paths.sourceEdgeRows, 'read_write'),
          getWGSLKernelBinding('sourceEdgeDirections', paths.sourceEdgeDirections, 'read_write')
        ],
        declarations: pathDeclarations,
        body: getTopologyPublishBody(Boolean(groups))
      })
    );
  }
  return nodes;
}
