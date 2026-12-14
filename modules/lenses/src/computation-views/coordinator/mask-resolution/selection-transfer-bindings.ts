// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {isGraphDataView, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import type {GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';

/** GPUTransferMask clears its target, then scatters from its source and relation views. */
export function getSelectionTransferBindings(id: string, nodes: readonly GPUCommandNode[]) {
  const [clearNode, scatterNode] = nodes;
  const clear = clearNode?.resources;
  const scatter = scatterNode?.resources;
  validateRequirement(
    id,
    nodes.length === 2 &&
      clearNode?.type === 'compute' &&
      scatterNode?.type === 'compute' &&
      clear?.length === 1 &&
      (scatter?.length === 3 || scatter?.length === 4),
    'transfer must declare a clear target and a scatter with source, index or CSR views, and target'
  );
  const target = getTransferView(id, clear[0]);
  const scatterViews = Array.from(scatter, resource => getTransferView(id, resource));
  validateRequirement(
    id,
    scatterViews.at(-1) === target,
    'transfer clear and scatter must use the same target view'
  );
  return {target, source: scatterViews[0], relationViews: scatterViews.slice(1, -1)};
}

function getTransferView(id: string, resource: NonNullable<GPUCommandNode['resources']>[number]) {
  const view =
    resource && typeof resource === 'object' && 'buffer' in resource ? resource.buffer : undefined;
  validateRequirement(id, isGraphDataView(view), 'transfer resources must be graph data views');
  return view;
}
