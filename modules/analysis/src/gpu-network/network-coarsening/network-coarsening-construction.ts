// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import type {GPUNetworkCoarseningProps} from './gpu-network-coarsening';

/** Capture topology descriptors and nested writer selections, retaining graph views. @internal */
export function snapshotCoarseningConstructionProps(props: GPUNetworkCoarseningProps) {
  const snapshot = captureConstructionFields(props, [
    'id',
    'topology',
    'directed',
    'nodeMask',
    'edgeMask',
    'labels',
    'labelsComplete',
    'nodeValues',
    'groupCapacity',
    'fixedPointScale',
    'output'
  ]);
  const output = captureConstructionFields(snapshot.output, [
    'groupNodeCount',
    'groupIntraEdgeCount',
    'groupIntraWeight',
    'groupCentroid',
    'groupBounds',
    'groupValueSum',
    'edges',
    'edgeTargetGroups',
    'edgeCounts',
    'edgeWeights',
    'summary',
    'labelsComplete'
  ]);
  const edges = captureConstructionFields(output.edges, ['ids', 'status']);
  return Object.freeze({
    ...snapshot,
    topology: captureConstructionFields(snapshot.topology, [
      'offsets',
      'neighbors',
      'weights',
      'nodePositions'
    ]),
    output: Object.freeze({
      ...output,
      edges: Object.freeze({
        ...edges,
        status: captureConstructionFields(edges.status, [
          'count',
          'requiredCount',
          'overflow',
          'candidateOverflow'
        ])
      })
    })
  });
}
