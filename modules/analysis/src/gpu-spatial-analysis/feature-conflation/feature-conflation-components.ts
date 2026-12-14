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
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {CONFLATION_PARAMETERS_WGSL, FEATURE_CONFLATION_ID} from './feature-conflation-parameters';

// Public graph conditions gate upstream direct passes at their original dispatch shape.
export const COMPONENT_WORKGROUP_SIZE = 256;
const PASSES_PER_COMPONENT_ROUND = 3;

export const CONFLATION_GROUP_MEMBERSHIP_WGSL = /* wgsl */ `
${IS_FINITE_BITS_WGSL}
${CONFLATION_PARAMETERS_WGSL}
fn isConflationGroupEdge(intersectionOverUnion: f32) -> bool {
  return isFiniteBits(intersectionOverUnion) && intersectionOverUnion > 0.0 &&
    intersectionOverUnion >= minimumGroupIoU();
}`;

function read(name: string, view: GraphDataView, type: 'u32' | 'f32' = 'u32'): WGSLKernelBinding {
  return {name, view, type, access: 'read'};
}

function write(name: string, view: GraphDataView): WGSLKernelBinding {
  return {name, view, type: 'u32', access: 'read_write'};
}

export function getConflationComponentNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    leftOffsets: GraphDataView<'uint32'>;
    candidatePairs: GraphDataView<'uint32x2'>;
    requiredCount: GraphDataView<'uint32'>;
    parameters: GraphDataView<'float32'>;
    scores: GraphDataView<'float32x3'>;
    labels: GraphDataView<'uint32'>;
    iterationCount: GraphDataView<'uint32'>;
    maximumIterations: number;
    componentActivity?: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters>[] {
  const {
    id,
    leftOffsets,
    candidatePairs,
    requiredCount,
    parameters,
    scores,
    labels,
    iterationCount,
    maximumIterations,
    componentActivity
  } = props;
  const vertexCount = labels.length;
  const leftCount = leftOffsets.length;
  const capacity = candidatePairs.length;
  const words = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const offsets = words('component-offsets', vertexCount + 1);
  const neighbors = words('component-neighbors', capacity);
  const adjacencyMask = words('component-mask', capacity);
  const stable = words('component-stable', 1);
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-component-gate`,
    operation: FEATURE_CONFLATION_ID,
    shapes: [
      [1, COMPONENT_WORKGROUP_SIZE],
      [vertexCount, COMPONENT_WORKGROUP_SIZE]
    ]
  });
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-component-offsets`,
      operation: FEATURE_CONFLATION_ID,
      invocationCount: vertexCount + 1,
      bindings: [
        read('leftOffsets', leftOffsets),
        read('requiredCount', requiredCount),
        write('offsets', offsets)
      ],
      body: `let count = min(requiredCount[requiredCountOffset], ${capacity}u);
  var start = count;
  if (index < ${leftCount}u) { start = min(count, leftOffsets[leftOffsetsOffset + index]); }
  offsets[offsetsOffset + index] = start;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-component-edges`,
      operation: FEATURE_CONFLATION_ID,
      invocationCount: capacity,
      bindings: [
        read('candidatePairs', candidatePairs),
        read('requiredCount', requiredCount),
        read('parameters', parameters, 'f32'),
        read('scores', scores, 'f32'),
        write('neighbors', neighbors),
        write('adjacencyMask', adjacencyMask)
      ],
      declarations: CONFLATION_GROUP_MEMBERSHIP_WGSL,
      body: `if (index >= requiredCount[requiredCountOffset]) { return; }
  neighbors[neighborsOffset + index] = ${leftCount}u + candidatePairs[candidatePairsOffset + 2u * index + 1u];
  adjacencyMask[adjacencyMaskOffset + index] = u32(isConflationGroupEdge(scores[scoresOffset + index * 3u]));`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-arm-components`,
      operation: FEATURE_CONFLATION_ID,
      invocationCount: 1,
      bindings: [
        gate.binding,
        ...(componentActivity ? [read('componentActivity', componentActivity)] : [])
      ],
      // Initialize every dispatch word, including on the first inactive submission.
      body: componentActivity
        ? `${gate.armWGSL}
  if (componentActivity[componentActivityOffset] == 0u) {
    ${gate.disarmWGSL}
  }`
        : gate.armWGSL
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
      converged: stable,
      iterations: maximumIterations
    })
  );
  validateRequirement(
    id,
    initialize?.id === `${solverId}-initialize` &&
      rounds.length === maximumIterations * PASSES_PER_COMPONENT_ROUND,
    'published component solver must declare an initializer and three passes per round'
  );
  nodes.push(initialize);
  for (let round = 0; round < maximumIterations; round++) {
    for (const [pass, name] of ['reset', 'hook', 'jump'].entries()) {
      const node = rounds[round * PASSES_PER_COMPONENT_ROUND + pass];
      validateRequirement(
        id,
        node?.type === 'compute' &&
          node.id === `${solverId}-iteration-${round}-${name}` &&
          !node.condition,
        `published component solver round ${round} must declare an unconditional ${name} compute pass`
      );
      const {condition, extraResources} = gate.getGate(pass === 0 ? 0 : 1);
      nodes.push({...node, condition, resources: [...(node.resources ?? []), ...extraResources]});
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-component-round-${round}`,
        operation: FEATURE_CONFLATION_ID,
        invocationCount: 1,
        bindings: [read('stable', stable), write('iterationCount', iterationCount), gate.binding],
        body: `if (dispatch[dispatchOffset] == 0u) { return; }
  iterationCount[iterationCountOffset]++;
  if (stable[stableOffset] != 0u) { ${gate.disarmWGSL} }`
      })
    );
  }

  // Resolve roots of the provisional monotone forest. Squaring an immutable parent snapshot
  // per pass resolves chains of up to vertexCount nodes. Use an even pass count to end in labels.
  const alternate = words('alternate-component-labels', vertexCount);
  const passes = Math.ceil(Math.log2(vertexCount) / 2) * 2;
  for (let pass = 0; pass < passes; pass++) {
    const [source, destination] = pass % 2 === 0 ? [labels, alternate] : [alternate, labels];
    nodes.push(
      createWGSLKernelNode(graph, {
        ...gate.getGate(1),
        id: `${id}-flatten-components-${pass}`,
        operation: FEATURE_CONFLATION_ID,
        invocationCount: vertexCount,
        workgroupSize: COMPONENT_WORKGROUP_SIZE,
        bindings: [read('source', source), write('destination', destination)],
        body: `let parent = source[sourceOffset + index];
  destination[destinationOffset + index] = source[sourceOffset + parent];`
      })
    );
  }
  return nodes;
}
