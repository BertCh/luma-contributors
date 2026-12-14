// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {IS_FINITE_VALUE_BITS_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUPhysarumTrailNetworkRecipeProps} from './physarum-trail-network-recipe';

/** Clear published classifications that depend on nonfinite Float32 storage words. */
export function getPhysarumTrailThresholdGuardNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  trail: GraphDataView<'float32'>,
  threshold: GraphDataView<'float32'>,
  mask: GraphDataView<'uint32'>,
  thresholdComplete: GraphDataView<'uint32'>
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-guard-threshold`,
    operation: 'physarum-trail-threshold-guard',
    invocationCount: mask.length,
    bindings: [
      {name: 'trailBits', view: trail, type: 'u32', access: 'read'},
      {name: 'thresholdBits', view: threshold, type: 'u32', access: 'read'},
      {name: 'mask', view: mask, type: 'u32', access: 'read_write'},
      {name: 'thresholdComplete', view: thresholdComplete, type: 'u32', access: 'read_write'}
    ],
    declarations: IS_FINITE_VALUE_BITS_WGSL,
    body: `let thresholdUsable = isFiniteValueBits(thresholdBits[thresholdBitsOffset]);
  if (!thresholdUsable || !isFiniteValueBits(trailBits[trailBitsOffset + index])) {
    mask[maskOffset + index] = 0u;
  }
  if (index == 0u) {
    thresholdComplete[thresholdCompleteOffset] = u32(thresholdUsable);
  }`
  });
}

export function getPhysarumTrailNetworkStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  inputStatus: GPUPhysarumTrailNetworkRecipeProps['inputStatus'],
  skeletonComplete: GraphDataView<'uint32'>,
  physarumComplete: GraphDataView<'uint32'>,
  thresholdComplete: GraphDataView<'uint32'>,
  complete: GraphDataView<'uint32'>
) {
  const snapshotEvidence = inputStatus.complete
    ? {name: 'inputComplete', view: inputStatus.complete}
    : {name: 'stepsExecuted', view: inputStatus.iterationCount};
  const snapshotCertified = inputStatus.complete
    ? 'inputComplete[inputCompleteOffset] == 1u'
    : 'stepsExecuted[stepsExecutedOffset] > 0u';
  return createWGSLKernelNode(graph, {
    id: `${id}-recipe-status`,
    operation: 'physarum-trail-network-status',
    invocationCount: 1,
    bindings: [
      {name: 'stepLimit', view: inputStatus.iterationLimitReached, type: 'u32', access: 'read'},
      {name: 'invalidAgents', view: inputStatus.invalidCount, type: 'u32', access: 'read'},
      {...snapshotEvidence, type: 'u32', access: 'read'},
      {name: 'skeletonComplete', view: skeletonComplete, type: 'u32', access: 'read'},
      {name: 'physarumComplete', view: physarumComplete, type: 'u32', access: 'read_write'},
      {name: 'thresholdComplete', view: thresholdComplete, type: 'u32', access: 'read'},
      {name: 'complete', view: complete, type: 'u32', access: 'read_write'}
    ],
    body: `let trailComplete = stepLimit[stepLimitOffset] == 0u
    && invalidAgents[invalidAgentsOffset] == 0u
    && ${snapshotCertified};
  physarumComplete[physarumCompleteOffset] = u32(trailComplete);
  complete[completeOffset] = u32(trailComplete && thresholdComplete[thresholdCompleteOffset] == 1u
    && skeletonComplete[skeletonCompleteOffset] == 1u);`
  });
}
