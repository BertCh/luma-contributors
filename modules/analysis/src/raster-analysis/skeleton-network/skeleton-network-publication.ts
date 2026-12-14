// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPURasterSkeletonNetworkProps} from './gpu-raster-skeleton-network';
import {
  SKELETON_ARC_WGSL,
  SKELETON_NETWORK_OPERATION,
  SKELETON_READ_PATH_WGSL,
  SKELETON_REPRESENTATIVES_WGSL,
  SKELETON_WORLD_WGSL
} from './skeleton-network-kernels';
import type {SkeletonNetworkPruning} from './skeleton-network-pruning';
import type {SkeletonNetworkTopology} from './skeleton-network-topology';

export function getSkeletonNetworkPublicationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {grid, parameters, output, cellSizeMode = 'uniform'}: GPURasterSkeletonNetworkProps,
  topology: SkeletonNetworkTopology<Parameters>,
  {degrees, pruneState}: SkeletonNetworkPruning<Parameters>
): GPUCommandNode<Parameters>[] {
  const operation = SKELETON_NETWORK_OPERATION;
  const {initiallyIncident, nodeCells, edges, paths} = topology;
  const cellCount = nodeCells.length;
  const arcCount = cellCount * 8;
  const nodeCapacity = output.nodes.positions.length;
  const edgeCapacity = output.edges.endpoints.length;
  const vertexCapacity = output.edges.vertices.length;
  const plane = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  // A zero sentinel row exposes each unclamped total in its exclusive scan.
  const nodeFlags = plane('node-flags', cellCount + 1);
  const nodeOffsets = plane('node-offsets', cellCount + 1);
  const edgeFlags = plane('edge-flags', arcCount + 1);
  const edgeOffsets = plane('edge-offsets', arcCount + 1);
  const vertexSizes = plane('vertex-sizes', arcCount + 1);
  const vertexOffsets = plane('vertex-offsets', arcCount + 1);
  const boundary = plane('first-unpublished-arc', 1);
  const topologyConverged = plane('topology-converged', 1);
  const read = (name: string, view: GraphDataView, type: 'u32' | 'f32' = 'u32') =>
    ({name, view, type, access: 'read'}) as const;
  const write = (name: string, view: GraphDataView, type: 'u32' | 'f32' | 'atomic<u32>' = 'u32') =>
    ({name, view, type, access: 'read_write'}) as const;

  const cellLimit = 'override CELL_COUNT: u32;';
  const arcLimit = 'override ARC_COUNT: u32;';
  const nodeLimit = 'override NODE_CAPACITY: u32;';
  const representatives = `${SKELETON_ARC_WGSL}\n${SKELETON_REPRESENTATIVES_WGSL}`;
  const world = `${SKELETON_ARC_WGSL}
override WIDTH: u32;
override PIXEL_SHIFT: f32;
${SKELETON_WORLD_WGSL}`;
  const worldConstants = {
    WIDTH: grid.width,
    PIXEL_SHIFT: grid.pixelInterpretation === 'area' ? 0.5 : 0
  };
  const {status: nodeStatus} = output.nodes;
  const {status: edgeStatus} = output.edges;
  const {status} = output;

  return [
    createWGSLKernelNode(graph, {
      id: `${id}-count-nodes`,
      operation,
      invocationCount: cellCount + 1,
      declarations: cellLimit,
      constants: {CELL_COUNT: cellCount},
      bindings: [
        read('initiallyIncident', initiallyIncident),
        read('nodeCells', nodeCells),
        read('degrees', degrees),
        write('nodeFlags', nodeFlags)
      ],
      body: `nodeFlags[nodeFlagsOffset + index] = 0u;
  if (index == CELL_COUNT) { return; }
  if (nodeCells[nodeCellsOffset + index] == index &&
      (degrees[degreesOffset + index] != 0u || initiallyIncident[initiallyIncidentOffset + index] == 0u)) {
    nodeFlags[nodeFlagsOffset + index] = 1u;
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-count-edges`,
      operation,
      invocationCount: arcCount + 1,
      declarations: `${arcLimit}\n${SKELETON_ARC_WGSL}`,
      constants: {ARC_COUNT: arcCount},
      bindings: [
        read('edges', edges),
        write('edgeFlags', edgeFlags),
        write('vertexSizes', vertexSizes)
      ],
      body: `var live = 0u;
  var size = 0u;
  if (index < ARC_COUNT) {
    let base = edgesOffset + index * RECORD_WORDS;
    if (edges[base] != MISSING) {
      live = 1u;
      size = edges[base + 1u] + 1u;
    }
  }
  edgeFlags[edgeFlagsOffset + index] = live;
  vertexSizes[vertexSizesOffset + index] = size;`
    }),
    ...new GPUScan({id: `${id}-scan-nodes`, input: nodeFlags, output: nodeOffsets}).getCommandNodes(
      graph
    ),
    ...new GPUScan({id: `${id}-scan-edges`, input: edgeFlags, output: edgeOffsets}).getCommandNodes(
      graph
    ),
    ...new GPUScan({
      id: `${id}-scan-vertices`,
      input: vertexSizes,
      output: vertexOffsets
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-reset-publication`,
      operation,
      invocationCount: 1,
      declarations: arcLimit,
      constants: {ARC_COUNT: arcCount},
      bindings: [write('boundary', boundary)],
      body: 'boundary[boundaryOffset] = ARC_COUNT;'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-find-publication-boundary`,
      operation,
      invocationCount: arcCount,
      declarations: `${representatives}\n${nodeLimit}
override EDGE_CAPACITY: u32;
override VERTEX_CAPACITY: u32;`,
      constants: {
        NODE_CAPACITY: nodeCapacity,
        EDGE_CAPACITY: edgeCapacity,
        VERTEX_CAPACITY: vertexCapacity
      },
      bindings: [
        read('edges', edges),
        read('nodeCells', nodeCells),
        read('nodeOffsets', nodeOffsets),
        read('edgeOffsets', edgeOffsets),
        read('vertexOffsets', vertexOffsets),
        write('boundary', boundary, 'atomic<u32>')
      ],
      body: `let base = edgesOffset + index * RECORD_WORDS;
  let endArc = edges[base];
  if (endArc == MISSING) { return; }
  let nodes = edgeRepresentatives(index, endArc);
  if (nodeOffsets[nodeOffsetsOffset + nodes.x] >= NODE_CAPACITY ||
      nodeOffsets[nodeOffsetsOffset + nodes.y] >= NODE_CAPACITY ||
      edgeOffsets[edgeOffsetsOffset + index] >= EDGE_CAPACITY ||
      vertexOffsets[vertexOffsetsOffset + index + 1u] > VERTEX_CAPACITY) {
    atomicMin(&boundary[boundaryOffset], index);
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-nodes`,
      operation,
      invocationCount: cellCount,
      declarations: `${world}\n${nodeLimit}`,
      constants: {...worldConstants, NODE_CAPACITY: nodeCapacity},
      bindings: [
        read('nodeFlags', nodeFlags),
        read('nodeOffsets', nodeOffsets),
        read('parameters', parameters, 'f32'),
        write('positions', output.nodes.positions, 'f32')
      ],
      body: `let row = nodeOffsets[nodeOffsetsOffset + index];
  if (nodeFlags[nodeFlagsOffset + index] == 0u || row >= NODE_CAPACITY) { return; }
  let point = cellCentre(index);
  positions[positionsOffset + 2u * row] = point.x;
  positions[positionsOffset + 2u * row + 1u] = point.y;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-edges`,
      operation,
      invocationCount: arcCount,
      declarations: representatives,
      bindings: [
        read('edges', edges),
        read('nodeCells', nodeCells),
        read('nodeOffsets', nodeOffsets),
        read('edgeOffsets', edgeOffsets),
        read('boundary', boundary),
        write('endpoints', output.edges.endpoints),
        write('lengths', output.edges.lengths, 'f32'),
        write('sourceFeatureRows', output.edges.sourceFeatureRows)
      ],
      body: `if (index >= boundary[boundaryOffset]) { return; }
  let base = edgesOffset + index * RECORD_WORDS;
  let endArc = edges[base];
  if (endArc == MISSING) { return; }
  let row = edgeOffsets[edgeOffsetsOffset + index];
  let nodes = edgeRepresentatives(index, endArc);
  endpoints[endpointsOffset + 2u * row] = nodeOffsets[nodeOffsetsOffset + nodes.x];
  endpoints[endpointsOffset + 2u * row + 1u] = nodeOffsets[nodeOffsetsOffset + nodes.y];
  lengths[lengthsOffset + row] = bitcast<f32>(edges[base + 2u]);
  sourceFeatureRows[sourceFeatureRowsOffset + row] = arcCell(index);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-polyline-ends`,
      operation,
      invocationCount: arcCount + 1,
      declarations: `${world}
fn writeVertex(row: u32, cell: u32) {
  let point = cellCentre(cell);
  vertices[verticesOffset + 2u * row] = point.x;
  vertices[verticesOffset + 2u * row + 1u] = point.y;
}`,
      constants: worldConstants,
      bindings: [
        read('edges', edges),
        read('edgeOffsets', edgeOffsets),
        read('vertexOffsets', vertexOffsets),
        read('boundary', boundary),
        read('parameters', parameters, 'f32'),
        write('polylineOffsets', output.edges.polylineOffsets),
        write('vertices', output.edges.vertices, 'f32'),
        write('endAttachmentCells', output.edges.endAttachmentCells)
      ],
      body: `let stop = boundary[boundaryOffset];
  if (index > stop) { return; }
  let first = vertexOffsets[vertexOffsetsOffset + index];
  let row = edgeOffsets[edgeOffsetsOffset + index];
  if (index == stop) {
    polylineOffsets[polylineOffsetsOffset + row] = first;
    return;
  }
  let base = edgesOffset + index * RECORD_WORDS;
  let endArc = edges[base];
  if (endArc == MISSING) { return; }
  polylineOffsets[polylineOffsetsOffset + row] = first;
  writeVertex(first, arcCell(index));
  let endCell = arcCell(endArc);
  writeVertex(first + edges[base + 1u], endCell);
  endAttachmentCells[endAttachmentCellsOffset + row] = endCell;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-polyline-interiors`,
      operation,
      invocationCount: cellCount,
      declarations: `${world}\n${SKELETON_READ_PATH_WGSL}`,
      constants: worldConstants,
      bindings: [
        read('paths', paths),
        read('edges', edges),
        read('boundary', boundary),
        read('vertexOffsets', vertexOffsets),
        read('parameters', parameters, 'f32'),
        write('vertices', output.edges.vertices, 'f32')
      ],
      body: `let first = loadPath(index * 2u);
  let second = loadPath(index * 2u + 1u);
  if (first.x == MISSING || second.x == MISSING || !isTerminal(first.x) || !isTerminal(second.x)) { return; }
  let startArc = terminalArc(min(first.x, second.x));
  let endArc = terminalArc(max(first.x, second.x));
  if (startArc >= boundary[boundaryOffset] || edges[edgesOffset + startArc * RECORD_WORDS] != endArc) { return; }
  let stepsFromStart = select(second.y, first.y, first.x < second.x);
  let row = vertexOffsets[vertexOffsetsOffset + startArc] + stepsFromStart;
  let point = cellCentre(index);
  vertices[verticesOffset + 2u * row] = point.x;
  vertices[verticesOffset + 2u * row + 1u] = point.y;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-node-status`,
      operation,
      invocationCount: 1,
      declarations: `${cellLimit}\n${nodeLimit}`,
      constants: {CELL_COUNT: cellCount, NODE_CAPACITY: nodeCapacity},
      bindings: [
        read('nodeOffsets', nodeOffsets),
        write('count', nodeStatus.count),
        write('requiredCount', nodeStatus.requiredCount),
        write('overflow', nodeStatus.overflow)
      ],
      body: `let total = nodeOffsets[nodeOffsetsOffset + CELL_COUNT];
  count[countOffset] = min(total, NODE_CAPACITY);
  requiredCount[requiredCountOffset] = total;
  overflow[overflowOffset] = u32(total > NODE_CAPACITY);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-edge-status`,
      operation,
      invocationCount: 1,
      declarations: arcLimit,
      constants: {ARC_COUNT: arcCount},
      bindings: [
        read('edgeOffsets', edgeOffsets),
        read('vertexOffsets', vertexOffsets),
        read('boundary', boundary),
        write('count', edgeStatus.count),
        write('requiredCount', edgeStatus.requiredCount),
        write('overflow', edgeStatus.overflow),
        write('vertexCount', edgeStatus.vertexCount),
        write('requiredVertexCount', edgeStatus.requiredVertexCount)
      ],
      body: `let stop = boundary[boundaryOffset];
  count[countOffset] = edgeOffsets[edgeOffsetsOffset + stop];
  requiredCount[requiredCountOffset] = edgeOffsets[edgeOffsetsOffset + ARC_COUNT];
  overflow[overflowOffset] = u32(stop < ARC_COUNT);
  vertexCount[vertexCountOffset] = vertexOffsets[vertexOffsetsOffset + stop];
  requiredVertexCount[requiredVertexCountOffset] = vertexOffsets[vertexOffsetsOffset + ARC_COUNT];`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-topology-status`,
      operation,
      invocationCount: 1,
      bindings: [
        read('thinningConverged', topology.thinningConverged),
        read('junctionsConverged', topology.junctionsConverged),
        read('chainsConverged', topology.chainsConverged),
        write('topologyConverged', topologyConverged),
        write('approximation', status.approximation)
      ],
      body: `topologyConverged[topologyConvergedOffset] = thinningConverged[thinningConvergedOffset]
    & junctionsConverged[junctionsConvergedOffset] & chainsConverged[chainsConvergedOffset];
  approximation[approximationOffset] = ${cellSizeMode === 'uniform' ? '0u' : '1u'};`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-network-status`,
      operation,
      invocationCount: 1,
      declarations: `${cellLimit}\n${arcLimit}\n${nodeLimit}`,
      constants: {CELL_COUNT: cellCount, ARC_COUNT: arcCount, NODE_CAPACITY: nodeCapacity},
      bindings: [
        read('topologyConverged', topologyConverged),
        read('pruneState', pruneState),
        read('boundary', boundary),
        read('nodeOffsets', nodeOffsets),
        write('complete', status.complete),
        write('converged', status.converged),
        write('iterationLimitReached', status.iterationLimitReached),
        write('iterationCount', status.iterationCount)
      ],
      body: `let stable = topologyConverged[topologyConvergedOffset] != 0u && pruneState[pruneStateOffset + 2u] == 0u;
  converged[convergedOffset] = u32(stable);
  iterationLimitReached[iterationLimitReachedOffset] = u32(!stable);
  iterationCount[iterationCountOffset] = pruneState[pruneStateOffset + 1u];
  complete[completeOffset] = u32(stable && boundary[boundaryOffset] == ARC_COUNT &&
    nodeOffsets[nodeOffsetsOffset + CELL_COUNT] <= NODE_CAPACITY);`
    })
  ];
}
