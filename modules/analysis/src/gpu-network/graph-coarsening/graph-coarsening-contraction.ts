// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getWGSLKernelBinding,
  type WGSLDispatchGate
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUNetworkCoarsening} from '../network-coarsening/index';
import {gateNetworkLouvainPrimitive} from '../network-optimization/network-louvain-dispatch';
import {
  COARSENING_CHOICE_WGSL,
  COARSENING_CONTRACTION_PREDICATE,
  COARSENING_STAGE_WGSL,
  type AddCoarseningKernel,
  type CoarseningRoundInput
} from './graph-coarsening-kernels';
import type {CoarseningMatchScratch} from './graph-coarsening-matching';
import type {GPUGraphCoarseningLevel} from './graph-coarsening-parameters';

export type CoarseningContractionScratch = {
  quotientSources: GraphDataView<'uint32'>;
  quotientEdgeCounts: GraphDataView<'uint32'>;
  quotientCount: GraphDataView<'uint32'>;
  quotientOverflow: GraphDataView<'uint32'>;
  quotientGroupCounts: GraphDataView<'uint32'>;
  crossingNeighbors: GraphDataView<'uint32'>;
  bridgeCosts: GraphDataView<'uint32'>;
  /** Interleaved minimum and maximum words for each quotient slot. */
  edgeBounds: GraphDataView<'uint32'>;
};

/** Reuses the network quotient and augments it with CSR offsets and original-cost bounds. */
export function addCoarseningContractionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  addKernel: AddCoarseningKernel<Parameters>,
  id: string,
  source: CoarseningRoundInput,
  output: GPUGraphCoarseningLevel,
  matching: CoarseningMatchScratch,
  scratch: CoarseningContractionScratch,
  gate: WGSLDispatchGate<Parameters>
): void {
  const {
    quotientSources,
    quotientEdgeCounts,
    quotientCount,
    quotientOverflow,
    quotientGroupCounts,
    crossingNeighbors,
    bridgeCosts,
    edgeBounds
  } = scratch;
  const {partners, stage, nodeMask, edgeSources} = matching;
  const mapping = output.fineToCoarse;
  const bind = getWGSLKernelBinding;
  // A quotient cannot contain more arcs than the input slot capacity. Using directed mode
  // preserves both directions of reciprocal CSR and does not invent a missing reverse arc.
  // Give the quotient exactly the crossing slots so its fixed-point scale follows the largest
  // contributing edge weight.
  addKernel({
    id: 'crossing-neighbors',
    bindings: [
      bind('edgeSources', edgeSources),
      bind('neighborsIn', source.topology.neighbors),
      bind('mapping', mapping),
      bind('crossing', crossingNeighbors, 'read_write')
    ],
    invocationCount: edgeSources.length,
    ...gate.getGate(1),
    declarations: COARSENING_CHOICE_WGSL,
    body: `let sourceNode = edgeSources[edgeSourcesOffset + index];
  var destination = MISSING;
  if (sourceNode != MISSING) {
    let peer = neighborsIn[neighborsInOffset + index];
    if (mapping[mappingOffset + sourceNode] != mapping[mappingOffset + peer]) {
      destination = peer;
    }
  }
  crossing[crossingOffset + index] = destination;`
  });
  const quotientNodes = new GPUNetworkCoarsening({
    id: `${id}-quotient`,
    topology: {...source.topology, neighbors: crossingNeighbors},
    labels: mapping,
    nodeMask,
    nodeValues: source.nodeWeights,
    directed: true,
    groupCapacity: mapping.length,
    output: {
      groupNodeCount: quotientGroupCounts,
      groupValueSum: output.nodeWeights,
      edges: {
        ids: quotientSources,
        status: {count: quotientCount, overflow: quotientOverflow}
      },
      edgeTargetGroups: output.topology.neighbors,
      edgeCounts: quotientEdgeCounts,
      edgeWeights: output.topology.weights
    }
  }).getCommandNodes(graph);
  for (const command of quotientNodes) {
    validateRequirement(id, command.type === 'compute', 'the quotient must declare compute nodes');
    // As in sparse Louvain, observe the public encode dispatch geometry. The quotient includes
    // an upstream sort whose workgroup dimensions are not exposed in its graph node metadata.
    nodes.push(gateNetworkLouvainPrimitive(command, stage, COARSENING_CONTRACTION_PREDICATE));
  }
  addKernel({
    id: 'publish-edge-count',
    bindings: [
      bind('stage', stage),
      bind('quotientCount', quotientCount),
      bind('edgeCountOut', output.edgeCount, 'read_write')
    ],
    invocationCount: 1,
    declarations: COARSENING_STAGE_WGSL,
    body: `var edgeCount = 0u;
  if (stage[stageOffset + ACCEPTED_PAIR_COUNT] != 0u) {
    edgeCount = quotientCount[quotientCountOffset];
  }
  edgeCountOut[edgeCountOutOffset] = edgeCount;`
  });
  addKernel({
    id: 'csr-offsets',
    bindings: [
      bind('quotientSources', quotientSources),
      bind('edgeCountIn', output.edgeCount),
      bind('offsetsOut', output.topology.offsets, 'read_write')
    ],
    invocationCount: output.topology.offsets.length,
    ...gate.getGate(2),
    declarations: getBinarySearchWGSL('quotientSources'),
    body: `offsetsOut[offsetsOutOffset + index] =
    lowerBoundQuotientSources(0u, edgeCountIn[edgeCountInOffset], index);`
  });
  addKernel({
    id: 'initialize-edge-bounds',
    bindings: [bind('edgeBounds', edgeBounds, 'read_write')],
    invocationCount: edgeSources.length,
    ...gate.getGate(1),
    body: `edgeBounds[edgeBoundsOffset + 2u * index] = 0x7f800000u;
  edgeBounds[edgeBoundsOffset + 2u * index + 1u] = 0u;`
  });
  const edgeMinimum = source.edgeMinimum ?? source.topology.weights;
  const edgeMaximum = source.edgeMaximum;
  addKernel({
    id: 'reduce-edge-bounds',
    bindings: [
      bind('edgeSources', edgeSources),
      bind('neighborsIn', source.topology.neighbors),
      bind('mapping', mapping),
      bind('offsetsOut', output.topology.offsets),
      bind('neighborsOut', output.topology.neighbors),
      bind('minimumIn', edgeMinimum),
      ...(edgeMaximum ? [bind('maximumIn', edgeMaximum)] : []),
      bind('edgeBounds', edgeBounds, 'atomic')
    ],
    invocationCount: edgeSources.length,
    ...gate.getGate(1),
    declarations: COARSENING_CHOICE_WGSL + getBinarySearchWGSL('neighborsOut'),
    body: `let oldSource = edgeSources[edgeSourcesOffset + index];
  if (oldSource == MISSING) { return; }
  let coarseSource = mapping[mappingOffset + oldSource];
  let coarseDestination = mapping[mappingOffset + neighborsIn[neighborsInOffset + index]];
  if (coarseSource == coarseDestination) { return; }
  let start = offsetsOut[offsetsOutOffset + coarseSource];
  let end = offsetsOut[offsetsOutOffset + coarseSource + 1u];
  let quotientSlot = lowerBoundNeighborsOut(start, end, coarseDestination);
  if (quotientSlot == end || neighborsOut[neighborsOutOffset + quotientSlot] != coarseDestination) { return; }
  let minimumCost = bitcast<u32>(minimumIn[minimumInOffset + index]) & 0x7fffffffu;
  let maximumCost = ${edgeMaximum ? 'bitcast<u32>(maximumIn[maximumInOffset + index]) & 0x7fffffffu' : 'minimumCost'};
  let base = edgeBoundsOffset + 2u * quotientSlot;
  atomicMin(&edgeBounds[base], minimumCost);
  atomicMax(&edgeBounds[base + 1u], maximumCost);`
  });
  addKernel({
    id: 'publish-edge-bounds',
    bindings: [
      bind('edgeCountIn', output.edgeCount),
      bind('edgeBounds', edgeBounds),
      bind('minimumOut', output.edgeMinimum, 'read_write'),
      bind('maximumOut', output.edgeMaximum, 'read_write')
    ],
    invocationCount: edgeSources.length,
    ...gate.getGate(1),
    body: `if (index >= edgeCountIn[edgeCountInOffset]) { return; }
  let base = edgeBoundsOffset + 2u * index;
  minimumOut[minimumOutOffset + index] = bitcast<f32>(edgeBounds[base]);
  maximumOut[maximumOutOffset + index] = bitcast<f32>(edgeBounds[base + 1u]);`
  });
  addKernel({
    id: 'initialize-bridge-costs',
    bindings: [bind('bridgeCosts', bridgeCosts, 'read_write')],
    invocationCount: bridgeCosts.length,
    ...gate.getGate(0),
    body: 'bridgeCosts[bridgeCostsOffset + index] = 0u;'
  });
  addKernel({
    id: 'reduce-bridge-costs',
    bindings: [
      bind('partners', partners),
      bind('edgeSources', edgeSources),
      bind('neighborsIn', source.topology.neighbors),
      bind('maximumIn', source.edgeMaximum ?? source.topology.weights),
      bind('bridgeCosts', bridgeCosts, 'atomic')
    ],
    invocationCount: edgeSources.length,
    ...gate.getGate(1),
    declarations: COARSENING_CHOICE_WGSL,
    body: `let sourceNode = edgeSources[edgeSourcesOffset + index];
  if (sourceNode == MISSING) { return; }
  let destination = neighborsIn[neighborsInOffset + index];
  if (partners[partnersOffset + sourceNode] == destination) {
    let representative = min(sourceNode, destination);
    let weight = bitcast<u32>(maximumIn[maximumInOffset + index]) & 0x7fffffffu;
    atomicMax(&bridgeCosts[bridgeCostsOffset + representative], weight);
  }`
  });
  const oldDiameter = source.diameterUpperBound;
  addKernel({
    id: 'publish-diameter',
    bindings: [
      bind('stage', stage),
      bind('partners', partners),
      bind('mapping', mapping),
      bind('bridgeCosts', bridgeCosts),
      ...(oldDiameter ? [bind('diameterIn', oldDiameter)] : []),
      bind('diameterOut', output.diameterUpperBound, 'read_write')
    ],
    invocationCount: mapping.length,
    ...gate.getGate(0),
    declarations:
      COARSENING_CHOICE_WGSL +
      COARSENING_STAGE_WGSL +
      `
fn addUpward(first: f32, second: f32) -> f32 {
  if (first == 0.0 || second == 0.0) { return max(first, second); }
  // The permitted range keeps positive path costs normal and this sum below float32 overflow.
  return bitcast<f32>(bitcast<u32>(first + second) + 1u);
}`,
    body: `if (index >= stage[stageOffset + PREVIOUS_COUNT]) { return; }
  let peer = partners[partnersOffset + index];
  if (peer < index) { return; }
  var diameter = ${oldDiameter ? 'diameterIn[diameterInOffset + index]' : '0.0'};
  if (peer != MISSING) {
    let bridge = bitcast<f32>(bridgeCosts[bridgeCostsOffset + index]);
    let peerDiameter = ${oldDiameter ? 'diameterIn[diameterInOffset + peer]' : '0.0'};
    diameter = addUpward(addUpward(diameter, peerDiameter), bridge);
  }
  diameterOut[diameterOutOffset + mapping[mappingOffset + index]] = diameter;`
  });
}
