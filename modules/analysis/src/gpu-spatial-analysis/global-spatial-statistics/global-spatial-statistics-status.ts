// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUGlobalSpatialStatisticsProps} from './gpu-global-spatial-statistics';

/** Publish the existing exact count of negative analysis values on every submission. @internal */
export function getGlobalSpatialStatisticsInvalidCountNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUGlobalSpatialStatisticsProps,
  counters: GraphDataView<'uint32'>
): GPUCommandNode<Parameters>[] {
  const invalidCount = props.output.status?.invalidCount;
  return invalidCount
    ? [
        createWGSLKernelNode(graph, {
          id: `${props.id ?? 'global-spatial-statistics'}-invalid-count`,
          operation: 'GPUGlobalSpatialStatistics',
          invocationCount: 1,
          bindings: [
            {name: 'counters', view: counters, type: 'u32', access: 'read'},
            {name: 'invalidCount', view: invalidCount, type: 'u32', access: 'read_write'}
          ],
          body: `invalidCount[invalidCountOffset] = ${props.statistics.includes('getisOrdG') ? 'counters[countersOffset + 1u]' : '0u'};`
        })
      ]
    : [];
}

/** Folds weights loss for inference while forwarding each cause independently. @internal */
export function getGlobalSpatialStatisticsStatusNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUGlobalSpatialStatisticsProps
): {nodes: GPUCommandNode<Parameters>[]; incomplete?: GraphDataView<'uint32'>} {
  const id = props.id ?? 'global-spatial-statistics';
  const input = props.weights.status;
  const output = props.output.status;
  const incomplete =
    input?.overflow || input?.candidateOverflow || input?.complete
      ? createTransientView(graph, `${id}-weights-incomplete`, 'uint32', 1)
      : undefined;
  if (!incomplete && !output?.overflow && !output?.candidateOverflow && !output?.inputIncomplete) {
    return {nodes: []};
  }
  const bindings: WGSLKernelBinding[] = [];
  for (const [name, view, access] of [
    ['inputOverflow', input?.overflow, 'read'],
    ['inputCandidateOverflow', input?.candidateOverflow, 'read'],
    ['inputComplete', input?.complete, 'read'],
    ['incomplete', incomplete, 'read_write'],
    ['overflow', output?.overflow, 'read_write'],
    ['candidateOverflow', output?.candidateOverflow, 'read_write'],
    ['inputIncomplete', output?.inputIncomplete, 'read_write']
  ] as const) {
    if (view) bindings.push({name, view, type: 'u32', access});
  }
  return {
    incomplete,
    nodes: [
      createWGSLKernelNode(graph, {
        id: `${id}-weights-status`,
        operation: 'GPUGlobalSpatialStatistics',
        invocationCount: 1,
        bindings,
        body: `let finalLoss = ${input?.overflow ? 'u32(inputOverflow[inputOverflowOffset] != 0u)' : '0u'};
  let candidateLoss = ${input?.candidateOverflow ? 'u32(inputCandidateOverflow[inputCandidateOverflowOffset] != 0u)' : '0u'};
  ${input?.complete ? 'let certificateLoss = u32(inputComplete[inputCompleteOffset] == 0u);' : ''}
  ${incomplete ? `incomplete[incompleteOffset] = finalLoss | candidateLoss${input?.complete ? ' | certificateLoss' : ''};` : ''}
  ${output?.overflow ? 'overflow[overflowOffset] = finalLoss;' : ''}
  ${output?.candidateOverflow ? 'candidateOverflow[candidateOverflowOffset] = candidateLoss;' : ''}
  ${output?.inputIncomplete ? `inputIncomplete[inputIncompleteOffset] = ${input?.complete ? 'certificateLoss' : '0u'};` : ''}`
      })
    ]
  };
}
