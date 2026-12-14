// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {NetworkFlowOperationProps} from '../../../src/gpu-network/network-optimization/gpu-network-flow-operation';
import {PATH_NAMES} from './network-flow-path-decomposition-oracle';

export function getPathDecompositionOutputs(
  output: (name: string, length: number) => GraphDataView<'uint32'>,
  nodeCount: number,
  pathCapacity: number
) {
  return {
    edgeRows: output(PATH_NAMES.edgeRows, pathCapacity * (nodeCount - 1)),
    lengths: output(PATH_NAMES.lengths, pathCapacity),
    volumes: output(PATH_NAMES.volumes, pathCapacity),
    status: {
      count: output(PATH_NAMES.status.count, 1),
      requiredCount: output(PATH_NAMES.status.requiredCount, 1),
      iterationCount: output(PATH_NAMES.status.iterationCount, 1),
      overflow: output(PATH_NAMES.status.overflow, 1),
      invalidCount: output(PATH_NAMES.status.invalidCount, 1),
      converged: output(PATH_NAMES.status.converged, 1),
      iterationLimitReached: output(PATH_NAMES.status.iterationLimitReached, 1)
    }
  };
}

export function getPathDecompositionOperationProps(
  nodeCount = 5,
  edgeCount = 7,
  pathCapacity = 2
): NetworkFlowOperationProps {
  return {
    id: 'lr25',
    nodeCount,
    edgeCount,
    pathCapacity,
    pathDecomposition: {},
    edges: 'edges',
    capacities: 'capacities',
    parameters: 'parameters',
    output: {flow: 'flow', cut: 'cut', summary: 'summary', paths: PATH_NAMES}
  };
}
