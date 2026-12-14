// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {addGPUGraphAlgorithmsConnectedComponents} from '@luma.gl/graph/gpu-graph-algorithms';
import {
  captureGraphCommandNodes,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode
} from '../../analysis-core/kernels/wgsl-kernel-nodes';

// Match the published direct dispatch shapes when replacing them with GPU-gated dispatches.
const COMPONENT_WORKGROUP_SIZE = 256;
const COMPONENT_PASSES = ['reset', 'hook', 'jump'] as const;
// Allow one round per input feature plus a final fixed-point check.
const EXTRA_CONVERGENCE_ROUND = 1;

export function getMapGeneralizationComponentNodeCount(featureCount: number): number {
  return 4 + (featureCount + EXTRA_CONVERGENCE_ROUND) * (COMPONENT_PASSES.length + 1);
}

export function getMapGeneralizationComponents<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  adjacency: GraphDataView<'uint32'>,
  frame: GraphDataView<'uint32'>
) {
  const featureCount = adjacency.length;
  const maximumIterations = featureCount + EXTRA_CONVERGENCE_ROUND;
  const words = (name: string, length: number) =>
    createTransientView(graph, `${id}-component-${name}`, 'uint32', length);
  const offsets = words('offsets', featureCount + 1);
  const neighbors = words('neighbors', featureCount ** 2);
  const adjacencyMask = words('adjacency-mask', featureCount ** 2);
  const labels = words('labels', featureCount);
  const converged = words('converged', 1);
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-component-gate`,
    operation: 'GPUMapGeneralization',
    shapes: [
      [1, COMPONENT_WORKGROUP_SIZE],
      [featureCount, COMPONENT_WORKGROUP_SIZE]
    ]
  });
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-component-offsets`,
      operation: 'GPUMapGeneralization',
      invocationCount: featureCount + 1,
      bindings: [{name: 'offsets', view: offsets, type: 'u32', access: 'read_write'}],
      body: `offsets[offsetsOffset + index] = index * ${featureCount}u;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-component-edges`,
      operation: 'GPUMapGeneralization',
      invocationCount: featureCount ** 2,
      bindings: [
        {name: 'adjacency', view: adjacency, type: 'u32', access: 'read'},
        {name: 'neighbors', view: neighbors, type: 'u32', access: 'read_write'},
        {name: 'adjacencyMask', view: adjacencyMask, type: 'u32', access: 'read_write'}
      ],
      body: `let row = index / ${featureCount}u;
let neighbor = index % ${featureCount}u;
let edge = (adjacency[adjacencyOffset + row] & (1u << neighbor)) != 0u;
neighbors[neighborsOffset + index] = neighbor;
adjacencyMask[adjacencyMaskOffset + index] = u32(neighbor > row && edge);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-arm-components`,
      operation: 'GPUMapGeneralization',
      invocationCount: 1,
      bindings: [{name: 'frame', view: frame, type: 'u32', access: 'read'}, gate.binding],
      body: `if (frame[frameOffset] != 0u) {
  ${gate.armWGSL}
} else {
  ${gate.disarmWGSL}
}`
    })
  ];

  const solverId = `${id}-weak-components`;
  const [initialize, ...rounds] = captureGraphCommandNodes(graph, () =>
    addGPUGraphAlgorithmsConnectedComponents(graph, {
      id: solverId,
      offsets,
      neighbors,
      adjacencyMask,
      output: labels,
      converged,
      iterations: maximumIterations
    })
  );
  validateRequirement(
    id,
    initialize?.id === `${solverId}-initialize` &&
      rounds.length === maximumIterations * COMPONENT_PASSES.length,
    'published component solver must declare an initializer and three passes per round'
  );
  nodes.push(initialize);
  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    for (const [pass, name] of COMPONENT_PASSES.entries()) {
      const node = rounds[iteration * COMPONENT_PASSES.length + pass];
      validateRequirement(
        id,
        node?.type === 'compute' &&
          !node.condition &&
          node.id === `${solverId}-iteration-${iteration}-${name}`,
        `published component solver iteration ${iteration} must declare an unconditional ${name} pass`
      );
      const {condition, extraResources} = gate.getGate(pass === 0 ? 0 : 1);
      nodes.push({...node, condition, resources: [...(node.resources ?? []), ...extraResources]});
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-component-stop-${iteration}`,
        operation: 'GPUMapGeneralization',
        invocationCount: 1,
        bindings: [{name: 'converged', view: converged, type: 'u32', access: 'read'}, gate.binding],
        body: `if (converged[convergedOffset] != 0u) { ${gate.disarmWGSL} }`
      })
    );
  }
  return {nodes, labels, converged};
}
