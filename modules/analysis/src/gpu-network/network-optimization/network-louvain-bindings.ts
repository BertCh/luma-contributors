// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph} from '@luma.gl/graph/api';
import {validateNetworkOptimizationBindings} from './network-optimization-bindings';
import type {GPUNetworkLouvainProps} from './gpu-network-louvain';

/** Checks caller bindings, including their aligned prefixes, before either route declares resources. @internal */
export function validateNetworkLouvainBindings<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUNetworkLouvainProps
): void {
  validateNetworkOptimizationBindings(graph, id, {
    weights: props.weights,
    parameters: props.parameters,
    'topology.offsets': props.topology?.offsets,
    'topology.neighbors': props.topology?.neighbors,
    'topology.weights': props.topology?.weights,
    'topology.nodePositions': props.topology?.nodePositions,
    'output.communities': props.output.communities,
    'output.objectiveTrace': props.output.objectiveTrace,
    'output.summary': props.output.summary,
    ...Object.fromEntries(
      Object.entries(props.output.status ?? {}).map(([name, view]) => [
        `output.status.${name}`,
        view
      ])
    )
  });
}
