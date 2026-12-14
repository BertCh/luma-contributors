// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  isGraphDataView,
  isGraphVectorView,
  validateCapacity,
  validateGPUStorageBindingByteLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {
  GPUGraphDataView as GraphDataView,
  GPUGraphVectorView as GraphVectorView,
  GPUCommandGraph
} from '@luma.gl/graph/api';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges,
  type GraphChunkDispatchViews
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {isPlainRecordPrototype} from '../../analysis-core/kernels/construction-snapshot';

/** Collects trajectory-family view metadata; never visits rows or graph/resource objects. */
export function getTrajectoryBindingViews(value: object): GraphChunkDispatchViews {
  const views: Record<string, GraphDataView | GraphVectorView> = {};
  const visit = (item: unknown, path: string): void => {
    if (isGraphDataView(item) || isGraphVectorView(item)) {
      views[path] = item;
    } else if (
      item &&
      typeof item === 'object' &&
      (Array.isArray(item) || isPlainRecordPrototype(Object.getPrototypeOf(item)))
    ) {
      for (const [name, child] of Object.entries(item))
        visit(child, path ? `${path}.${name}` : name);
    }
  };
  visit(value, '');
  return views;
}

/** Preflights every caller view, including storage usage and aligned containment, before declaration. */
export function validateTrajectoryBindings<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: object
): void {
  validateGraphChunkBindingRanges(graph, id, getTrajectoryBindingViews(props));
}

/**
 * Checks aligned writable ranges within each dispatch, and logical writes across dispatches.
 * Keep port names in the logical range check so conflicts identify both caller views.
 */
export function validateTrajectoryWritableDispatches(
  id: string,
  groups: readonly GraphChunkDispatchViews[]
): void {
  const fields = new Map(groups.flatMap(group => Object.entries(group)));
  const outputs = Object.fromEntries(
    [...fields].filter(([, view]) => isGraphDataView(view) && view.length > 0)
  );
  validateDisjointWritableViews(id, outputs, {separateDispatches: true});
  for (const group of groups) validateDisjointWritableViews(id, group);
}

/** Rejects logical output aliasing even when fields are published by different kernels. */
export function validateTrajectoryOutputRanges(id: string, output: object): void {
  const fields = getTrajectoryBindingViews(output);
  validateTrajectoryWritableDispatches(
    id,
    Object.entries(fields).map(([name, view]) => ({[name]: view}))
  );
}

/** Checks derived trajectory records before creating any scratch buffer. */
export function validateTrajectoryScratch<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  sizes: Readonly<Record<string, number>>
): void {
  for (const [name, requestedBytes] of Object.entries(sizes)) {
    const byteLength = Math.max(4, requestedBytes);
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      byteLength,
      'reduce the input or output capacity'
    );
    validateCapacity(
      id,
      `${name} allocation bytes`,
      byteLength,
      4,
      graph.device.limits.maxBufferSize
    );
  }
}
