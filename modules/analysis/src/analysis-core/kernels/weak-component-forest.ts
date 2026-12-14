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
import {captureGraphCommandNodes, validateRequirement} from './gpu-contributor-utils';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLDispatchGate
} from './wgsl-kernel-nodes';

/** Dispatch width of the published weak-component passes in luma.gl 10.0. */
export const COMPONENT_WORKGROUP_SIZE = 256;

const SOLVER_PASSES_PER_ROUND = ['reset', 'hook', 'jump'] as const;
// The published solver uses UINT32_MAX for excluded vertices.
const MISSING_PARENT = '4294967295u';

type WordView = GraphDataView<'uint32'>;

/** Two alternating buffers end in the original buffer. Each pass doubles the ancestor distance. @internal */
export function getComponentFlattenPassCount(vertexCount: number): number {
  return vertexCount < 2 ? 0 : 2 * Math.ceil(Math.ceil(Math.log2(vertexCount)) / 2);
}

/** Counts the arm, initialization, gated rounds, and provisional normalization. @internal */
export function getWeakComponentForestNodeCount(
  vertexCount: number,
  maximumIterations: number
): number {
  return (
    2 +
    maximumIterations * (SOLVER_PASSES_PER_ROUND.length + 1) +
    getComponentFlattenPassCount(vertexCount)
  );
}

/** Schedules gated weak components on a prepared nonempty CSR and flattens any provisional forest. @internal */
export function getWeakComponentForestNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    offsets: WordView;
    neighbors: WordView;
    vertexMask: WordView;
    parents: WordView;
    converged: WordView;
    iterationCount: WordView;
    forestReady?: WordView;
    maximumIterations: number;
    solverWorkgroupCount: number;
  }
): GPUCommandNode<Parameters>[] {
  const {
    id,
    operation,
    offsets,
    neighbors,
    vertexMask,
    parents,
    converged,
    iterationCount,
    forestReady,
    maximumIterations,
    solverWorkgroupCount
  } = props;
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-component-gate`,
    operation,
    shapes: [
      [1, COMPONENT_WORKGROUP_SIZE],
      [parents.length, COMPONENT_WORKGROUP_SIZE]
    ]
  });
  const solverId = `${id}-weak-components`;
  const [initialize, ...roundNodes] = captureGraphCommandNodes(graph, () =>
    addGPUGraphAlgorithmsConnectedComponents(graph, {
      id: solverId,
      offsets,
      neighbors,
      output: parents,
      vertexMask,
      converged,
      iterations: maximumIterations
    })
  );
  // The public graph condition replaces the direct dispatch with an indirect dispatch using
  // the same shape. Check the published schedule before assigning a gate slot to each pass.
  validateRequirement(
    id,
    initialize?.type === 'compute' &&
      initialize.id === `${solverId}-initialize` &&
      !initialize.condition &&
      roundNodes.length === maximumIterations * SOLVER_PASSES_PER_ROUND.length,
    'upstream weak-component solver must declare initialization and three passes per round'
  );
  const vertexWorkload = {
    operation,
    commandCount: 1,
    maximumWorkgroupCount: solverWorkgroupCount,
    maximumInvocationCount: solverWorkgroupCount * COMPONENT_WORKGROUP_SIZE
  };
  const resetWorkload = {
    ...vertexWorkload,
    maximumWorkgroupCount: 1,
    maximumInvocationCount: COMPONENT_WORKGROUP_SIZE
  };
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-arm`,
      operation,
      variant: 'iteration-start',
      bindings: [
        gate.binding,
        getWGSLKernelBinding('iterationCount', iterationCount, 'read_write'),
        ...(forestReady ? [getWGSLKernelBinding('forestReady', forestReady, 'read_write')] : [])
      ],
      invocationCount: 1,
      body: `iterationCount[iterationCountOffset] = 0u;
  ${forestReady ? 'forestReady[forestReadyOffset] = 1u;\n  ' : ''}${gate.armWGSL}`
    }),
    {...initialize, workload: {...vertexWorkload, variant: 'weak-components-initialize'}}
  ];
  for (let round = 0; round < maximumIterations; round++) {
    for (const [passIndex, passName] of SOLVER_PASSES_PER_ROUND.entries()) {
      const node = roundNodes[round * SOLVER_PASSES_PER_ROUND.length + passIndex];
      validateRequirement(
        id,
        node?.type === 'compute' &&
          node.id === `${solverId}-iteration-${round}-${passName}` &&
          !node.condition,
        `upstream weak-component round ${round} must declare an unconditional ${passName} compute pass`
      );
      const {condition, extraResources} = gate.getGate(passIndex === 0 ? 0 : 1);
      nodes.push({
        ...node,
        condition,
        resources: [...(node.resources ?? []), ...extraResources],
        workload: {
          ...(passIndex === 0 ? resetWorkload : vertexWorkload),
          variant: `weak-components-${passName}`
        }
      });
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-advance-${round}`,
        operation,
        variant: 'iteration-advance',
        bindings: [
          getWGSLKernelBinding('converged', converged),
          getWGSLKernelBinding('iterationCount', iterationCount, 'read_write'),
          gate.binding
        ],
        invocationCount: 1,
        body: `if (dispatch[dispatchOffset] != 0u) {
    iterationCount[iterationCountOffset] += 1u;
    if (converged[convergedOffset] != 0u) { ${gate.disarmWGSL} }
  }`
      })
    );
  }
  nodes.push(...getWeakComponentFlattenNodes(graph, id, operation, parents, gate.getGate(1)));
  return nodes;
}

/** Resolves provisional roots using the armed vertex dispatch after budget exhaustion. @internal */
export function getWeakComponentFlattenNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  parents: WordView,
  vertexDispatch: ReturnType<WGSLDispatchGate<Parameters>['getGate']>
): GPUCommandNode<Parameters>[] {
  const vertexCount = parents.length;
  // Parent indices decrease toward their roots. Doubling reads an immutable snapshot on each pass.
  const flattenPassCount = getComponentFlattenPassCount(vertexCount);
  if (flattenPassCount === 0) return [];
  const alternate = createTransientView(graph, `${id}-alternate-parents`, 'uint32', vertexCount);
  return Array.from({length: flattenPassCount}, (_, pass) => {
    const [source, destination] = pass % 2 === 0 ? [parents, alternate] : [alternate, parents];
    return createWGSLKernelNode(graph, {
      ...vertexDispatch,
      id: `${id}-flatten-${pass}`,
      operation,
      variant: 'flatten-partial-forest',
      bindings: [
        getWGSLKernelBinding('source', source),
        getWGSLKernelBinding('destination', destination, 'read_write')
      ],
      invocationCount: vertexCount,
      workgroupSize: COMPONENT_WORKGROUP_SIZE,
      body: `var parent = source[sourceOffset + index];
  if (parent != ${MISSING_PARENT}) { parent = source[sourceOffset + parent]; }
  destination[destinationOffset + index] = parent;`
    });
  });
}
