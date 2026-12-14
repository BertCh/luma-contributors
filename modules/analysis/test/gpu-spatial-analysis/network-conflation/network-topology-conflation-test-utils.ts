// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPULinearNetworkConflationProps} from '../../../src/gpu-spatial-analysis/network-conflation/gpu-linear-network-conflation';
import type {
  GPULinearNetworkConflationPathOutput,
  GPULinearNetworkConflationTopology
} from '../../../src/gpu-spatial-analysis/network-conflation/network-conflation-topology-parameters';

export type TopologyTestFormat = 'float32' | 'float32x2' | 'uint32' | 'uint32x3';
type CreateView = <Format extends TopologyTestFormat>(
  name: string,
  format: Format,
  length: number
) => GraphDataView<Format>;

export function createTopologyTestProps({
  view,
  sourceCount,
  targetCount,
  sourceVertexCount,
  targetVertexCount,
  maximumPathEdgeCount = 2,
  maximumIterations,
  candidateCapacity = 32
}: {
  view: CreateView;
  sourceCount: number;
  targetCount: number;
  sourceVertexCount: number;
  targetVertexCount: number;
  maximumPathEdgeCount?: number;
  maximumIterations?: number;
  candidateCapacity?: number;
}) {
  const topology: GPULinearNetworkConflationTopology = {
    sourceEdges: view('source-edges', 'uint32x3', sourceCount),
    targetEdges: view('target-edges', 'uint32x3', targetCount),
    maximumPathEdgeCount,
    maximumIterations
  };
  const paths: GPULinearNetworkConflationPathOutput = {
    edgeCount: view('path-edge-count', 'uint32', targetCount),
    pathState: view('path-state', 'uint32', targetCount),
    sourceEdgeRows: view('path-rows', 'uint32', targetCount * maximumPathEdgeCount),
    sourceEdgeDirections: view('path-directions', 'uint32', targetCount * maximumPathEdgeCount),
    status: {
      complete: view('path-complete', 'uint32', 1),
      unresolvedCount: view('path-unresolved', 'uint32', 1),
      invalidCount: view('path-invalid', 'uint32', 1),
      candidateOverflow: view('path-overflow', 'uint32', 1),
      iterationCount: view('path-iterations', 'uint32', 1),
      iterationLimitReached: view('path-limit', 'uint32', 1),
      converged: view('path-converged', 'uint32', 1)
    }
  };
  const output = {
    matchedSourceRows: view('matched', 'uint32', targetCount),
    matchedLength: view('length', 'float32', targetCount),
    coveredFraction: view('fraction', 'float32', targetCount),
    matchedSourceInterval: view('interval', 'float32x2', targetCount),
    maximumDeviation: view('deviation', 'float32', targetCount),
    validity: view('validity', 'uint32', targetCount),
    attribute: view('attribute', 'uint32', targetCount),
    status: {
      complete: view('complete', 'uint32', 1),
      invalidCount: view('invalid', 'uint32', 1),
      requiredCandidateCount: view('required-candidates', 'uint32', 1),
      candidateOverflow: view('overflow', 'uint32', 1),
      unresolvedCount: view('unresolved', 'uint32', 1)
    },
    paths
  };
  return {
    id: 'road-correspondence',
    source: {
      positions: view('source-positions', 'float32x2', sourceVertexCount),
      lineOffsets: view('source-offsets', 'uint32', sourceCount + 1)
    },
    target: {
      positions: view('target-positions', 'float32x2', targetVertexCount),
      lineOffsets: view('target-offsets', 'uint32', targetCount + 1)
    },
    parameters: view('parameters', 'float32', 3),
    candidateCapacity,
    sourceAttribute: view('source-values', 'uint32', sourceCount),
    topology,
    output
  } satisfies GPULinearNetworkConflationProps;
}
