// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {createParallelTreeBuilder} from '../../analysis-core/kernels/parallel-merge-tree';
import {
  createWGSLDispatchGate,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {FOREST_EDGE_ENDPOINTS_WGSL} from './point-spanning-forest-kernels';
import {POINT_SPANNING_FOREST_OPERATION} from './point-spanning-forest-parameters';

type WordView = GraphDataView<'uint32'>;

/** Edge-parallel Boruvka selections, with immutable round labels and separate hooks. */
export function createForestRoundNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    vertexCount: number;
    maximumIterations: number;
    endpoints: WordView;
    sortedIndices: WordView;
    sortedWeights: WordView;
  }
) {
  const {id, vertexCount, maximumIterations, endpoints, sortedIndices, sortedWeights} = props;
  const {nodes, createWordView, appendKernel} = createParallelTreeBuilder(
    graph,
    id,
    POINT_SPANNING_FOREST_OPERATION
  );
  const candidateCount = sortedIndices.length;
  const flags = createWordView('flags', candidateCount);
  const component = createWordView('components', vertexCount);
  const bestEdge = createWordView('best-edge', vertexCount);
  const parents = createWordView('parents', vertexCount);
  const grandparents = createWordView('grandparents', vertexCount);
  // Word zero is the existence of any crossing edge. Word one counts rounds that did work.
  const progress = createWordView('progress', 2);
  const edgeBindings = [
    getWGSLKernelBinding('endpoints', endpoints),
    getWGSLKernelBinding('sortedIndices', sortedIndices),
    getWGSLKernelBinding('sortedWeights', sortedWeights),
    getWGSLKernelBinding('component', component)
  ];
  const readEdge = /* wgsl */ `
let endpointsKey = endpoints[endpointsOffset + sortedIndices[sortedIndicesOffset + edgeRank]];
let first = component[componentOffset + getLowerEndpoint(endpointsKey)];
let second = component[componentOffset + getHigherEndpoint(endpointsKey)];
`;
  const readCrossingEdge = /* wgsl */ `
let edgeRank = index;
if (sortedWeights[sortedWeightsOffset + edgeRank] == NONE) { return; }
${readEdge}
if (first == second) { return; }
`;
  const pendingBindings = [...edgeBindings, getWGSLKernelBinding('progress', progress, 'atomic')];
  const pendingBody = `${readCrossingEdge}\natomicOr(&progress[progressOffset], 1u);`;

  appendKernel(
    'initialize-components',
    vertexCount,
    [getWGSLKernelBinding('component', component, 'read_write')],
    'component[componentOffset + index] = index;'
  );
  appendKernel(
    'initialize-flags',
    candidateCount,
    [getWGSLKernelBinding('flags', flags, 'read_write')],
    'flags[flagsOffset + index] = 0u;'
  );
  appendKernel(
    'initialize-progress',
    1,
    [getWGSLKernelBinding('progress', progress, 'read_write')],
    'progress[progressOffset] = 0u; progress[progressOffset + 1u] = 0u;'
  );
  appendKernel(
    'initial-crossing-edges',
    candidateCount,
    pendingBindings,
    pendingBody,
    FOREST_EDGE_ENDPOINTS_WGSL
  );
  const gate =
    maximumIterations > 0
      ? createWGSLDispatchGate(graph, {
          id: `${id}-dispatch`,
          operation: POINT_SPANNING_FOREST_OPERATION,
          shapes: [[candidateCount], [vertexCount]]
        })
      : undefined;
  for (let round = 0; gate && round < maximumIterations; round++) {
    appendKernel(
      `gate-${round}`,
      1,
      [getWGSLKernelBinding('progress', progress, 'read_write'), gate.binding],
      `if (progress[progressOffset] != 0u) {
  ${gate.armWGSL}
  progress[progressOffset + 1u] = progress[progressOffset + 1u] + 1u;
} else {
  ${gate.disarmWGSL}
}
progress[progressOffset] = 0u;`
    );
    appendKernel(
      `clear-choices-${round}`,
      vertexCount,
      [getWGSLKernelBinding('bestEdge', bestEdge, 'read_write')],
      'bestEdge[bestEdgeOffset + index] = NONE;',
      '',
      gate.getGate(1)
    );
    appendKernel(
      `choose-edges-${round}`,
      candidateCount,
      [...edgeBindings, getWGSLKernelBinding('bestEdge', bestEdge, 'atomic')],
      `${readCrossingEdge}
atomicMin(&bestEdge[bestEdgeOffset + first], edgeRank);
atomicMin(&bestEdge[bestEdgeOffset + second], edgeRank);`,
      FOREST_EDGE_ENDPOINTS_WGSL,
      gate.getGate(0)
    );
    // Distinct ranks prohibit directed cycles of length > 2. Both ends of a mutual choice
    // publish the same flag atomically, and the smaller root stays its own parent.
    appendKernel(
      `hook-${round}`,
      vertexCount,
      [
        ...edgeBindings.filter(binding => binding.name !== 'sortedWeights'),
        getWGSLKernelBinding('bestEdge', bestEdge),
        getWGSLKernelBinding('parentOut', parents, 'read_write'),
        getWGSLKernelBinding('flags', flags, 'atomic')
      ],
      `var parent = index;
let edgeRank = bestEdge[bestEdgeOffset + index];
if (edgeRank != NONE) {
  ${readEdge}
  parent = select(first, second, first == index);
  if (index < parent && bestEdge[bestEdgeOffset + parent] == edgeRank) { parent = index; }
  atomicOr(&flags[flagsOffset + edgeRank], 1u);
}
parentOut[parentOutOffset + index] = parent;`,
      FOREST_EDGE_ENDPOINTS_WGSL,
      gate.getGate(1)
    );
    let source = parents;
    let destination = grandparents;
    // Only components that still have crossing edges can participate in a hook chain.
    // Their count at least halves per completed round, even with isolated components.
    const jumpCount = Math.max(0, Math.ceil(Math.log2(Math.ceil(vertexCount / 2 ** round))));
    for (let jump = 0; jump < jumpCount; jump++) {
      appendKernel(
        `jump-${round}-${jump}`,
        vertexCount,
        [
          getWGSLKernelBinding('parentIn', source),
          getWGSLKernelBinding('parentOut', destination, 'read_write')
        ],
        'parentOut[parentOutOffset + index] = parentIn[parentInOffset + parentIn[parentInOffset + index]];',
        '',
        gate.getGate(1)
      );
      [source, destination] = [destination, source];
    }
    appendKernel(
      `relabel-${round}`,
      vertexCount,
      [
        getWGSLKernelBinding('parents', source),
        getWGSLKernelBinding('component', component, 'read_write')
      ],
      'component[componentOffset + index] = parents[parentsOffset + component[componentOffset + index]];',
      '',
      gate.getGate(1)
    );
    appendKernel(
      `crossing-edges-${round}`,
      candidateCount,
      pendingBindings,
      pendingBody,
      FOREST_EDGE_ENDPOINTS_WGSL,
      gate.getGate(0)
    );
  }
  return {nodes, flags, progress};
}
