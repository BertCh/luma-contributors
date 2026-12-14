// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createSortedEdgeOffsets} from '../../analysis-core/kernels/sorted-edge-offsets';
import {GPUScan, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPURoadExtractionRecipeOutput} from './road-extraction-recipe';

const OPERATION = 'addRoadExtractionRecipe';

export function getRoadReconstructionInputNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  views: {
    thresholds: GraphDataView<'float32'>;
    domain: GraphDataView<'uint32'>;
    candidates: GraphDataView<'uint32'>;
    seeds: GraphDataView<'uint32'>;
    marker: GraphDataView<'float32'>;
    mask: GraphDataView<'float32'>;
    thresholdComplete: GraphDataView<'uint32'>;
  }
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-prepare-hysteresis`,
    operation: OPERATION,
    invocationCount: views.domain.length,
    declarations: IS_FINITE_VALUE_WGSL,
    bindings: [
      {name: 'thresholds', view: views.thresholds, type: 'f32', access: 'read'},
      {name: 'domain', view: views.domain, type: 'u32', access: 'read'},
      {name: 'candidates', view: views.candidates, type: 'u32', access: 'read'},
      {name: 'seeds', view: views.seeds, type: 'u32', access: 'read'},
      {name: 'marker', view: views.marker, type: 'f32', access: 'read_write'},
      {name: 'mask', view: views.mask, type: 'f32', access: 'read_write'},
      {name: 'complete', view: views.thresholdComplete, type: 'u32', access: 'read_write'}
    ],
    body: `let lowThreshold = thresholds[thresholdsOffset];
  let highThreshold = thresholds[thresholdsOffset + 1u];
  let ordered = isFiniteValue(lowThreshold) && isFiniteValue(highThreshold) &&
    0.0 <= lowThreshold && lowThreshold <= highThreshold && highThreshold <= 1.0;
  if (index == 0u) { complete[completeOffset] = u32(ordered); }
  let allowed = ordered && domain[domainOffset + index] != 0u && candidates[candidatesOffset + index] != 0u;
  mask[maskOffset + index] = select(0.0, 1.0, allowed);
  marker[markerOffset + index] = select(0.0, 1.0, allowed && seeds[seedsOffset + index] != 0u);`
  });
}

export function getRoadBinaryMaskNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  reconstructed: GraphDataView<'float32'>,
  binary: GraphDataView<'uint32'>
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-binary-mask`,
    operation: OPERATION,
    invocationCount: binary.length,
    bindings: [
      {name: 'reconstructed', view: reconstructed, type: 'f32', access: 'read'},
      {name: 'binary', view: binary, type: 'u32', access: 'read_write'}
    ],
    body: 'binary[binaryOffset + index] = u32(reconstructed[reconstructedOffset + index] == 1.0);'
  });
}

/**
 * One sorted slot per orientation, with a single slot for a self-edge. A supplied count delimits
 * the packed live prefix. Without a count, idle rows use nodeCapacity for both endpoints.
 */
export function getRoadCSRNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  edges: Pick<GPURoadExtractionRecipeOutput['skeleton']['edges'], 'endpoints' | 'lengths'>,
  topology: GPURoadExtractionRecipeOutput['csrStorage'],
  edgeCount?: GraphDataView<'uint32'>,
  operation: string = OPERATION
) {
  const nodeCapacity = topology.offsets.length - 1;
  const slotCapacity = topology.neighbors.length;
  const keys = createTransientView(graph, `${id}-csr-row-keys`, 'uint32', slotCapacity);
  const slotRows = createTransientView(graph, `${id}-csr-slot-rows`, 'uint32', slotCapacity);
  const sortedKeys = createTransientView(graph, `${id}-csr-sorted-keys`, 'uint32', slotCapacity);
  const sortedSlotRows = createTransientView(
    graph,
    `${id}-csr-sorted-slot-rows`,
    'uint32',
    slotCapacity
  );
  const columns = createTransientView(graph, `${id}-csr-columns`, 'uint32', slotCapacity);
  const values = createTransientView(graph, `${id}-csr-values`, 'float32', slotCapacity);
  const rowKeys = createWGSLKernelNode(graph, {
    id: `${id}-csr-orient-edges`,
    operation,
    invocationCount: slotCapacity,
    declarations: 'override NODE_CAPACITY: u32;',
    constants: {NODE_CAPACITY: nodeCapacity},
    bindings: [
      {name: 'endpoints', view: edges.endpoints, type: 'u32', access: 'read'},
      ...(edgeCount
        ? [{name: 'edgeCount', view: edgeCount, type: 'u32', access: 'read'} as const]
        : []),
      {name: 'rowKeys', view: keys, type: 'u32', access: 'read_write'},
      {name: 'slotRows', view: slotRows, type: 'u32', access: 'read_write'}
    ],
    body: `let edge = index / 2u;
  let orientation = index % 2u;
  var rowKey = NODE_CAPACITY;
  if (edge < ${edgeCount ? 'edgeCount[edgeCountOffset]' : `${edges.endpoints.length}u`}) {
    let firstNode = endpoints[endpointsOffset + 2u * edge];
    let secondNode = endpoints[endpointsOffset + 2u * edge + 1u];
    if (orientation == 0u || firstNode != secondNode) {
      rowKey = select(firstNode, secondNode, orientation == 1u);
    }
  }
  rowKeys[rowKeysOffset + index] = rowKey;
  slotRows[slotRowsOffset + index] = index;`
  });
  const sort = new GPUSort({
    id: `${id}-csr-sort`,
    keys,
    values: slotRows,
    outputKeys: sortedKeys,
    outputValues: sortedSlotRows,
    keyBits: Math.ceil(Math.log2(nodeCapacity + 1))
  });
  const gather = createWGSLKernelNode(graph, {
    id: `${id}-csr-gather`,
    operation,
    invocationCount: slotCapacity,
    declarations: 'override NODE_CAPACITY: u32;',
    constants: {NODE_CAPACITY: nodeCapacity},
    bindings: [
      {name: 'sortedKeys', view: sortedKeys, type: 'u32', access: 'read'},
      {name: 'sortedSlotRows', view: sortedSlotRows, type: 'u32', access: 'read'},
      {name: 'endpoints', view: edges.endpoints, type: 'u32', access: 'read'},
      {name: 'lengths', view: edges.lengths, type: 'f32', access: 'read'},
      {name: 'columns', view: columns, type: 'u32', access: 'read_write'},
      {name: 'values', view: values, type: 'f32', access: 'read_write'}
    ],
    body: `var column = 0xffffffffu;
  var weightBits = 0x7fc00000u;
  if (sortedKeys[sortedKeysOffset + index] < NODE_CAPACITY) {
    let slot = sortedSlotRows[sortedSlotRowsOffset + index];
    let edge = slot / 2u;
    column = endpoints[endpointsOffset + 2u * edge + 1u - (slot % 2u)];
    weightBits = bitcast<u32>(lengths[lengthsOffset + edge]);
  }
  columns[columnsOffset + index] = column;
  values[valuesOffset + index] = bitcast<f32>(weightBits);`
  });
  // The published conversion uses lower bounds even for its terminal offset. The sorted sentinel
  // key equal to rows therefore excludes the padding from the live CSR without a count readback.
  const csr = createSortedEdgeOffsets({
    id: `${id}-csr-convert`,
    rows: nodeCapacity,
    rowIndices: sortedKeys,
    columnIndices: columns,
    values,
    rowOffsets: topology.offsets,
    outputColumnIndices: topology.neighbors,
    outputValues: topology.weights
  });
  return [rowKeys, ...sort.getCommandNodes(graph), gather, ...csr.getCommandNodes(graph)];
}

export function getRoadPublicationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {skeleton, csrStorage: topology, status}: GPURoadExtractionRecipeOutput,
  upstream: {
    thresholdComplete: GraphDataView<'uint32'>;
    converged: GraphDataView<'uint32'>;
  },
  uncertainCount: GraphDataView<'uint32'>
) {
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-pad-line-offsets`,
      operation: OPERATION,
      invocationCount: skeleton.edges.polylineOffsets.length,
      bindings: [
        {name: 'edgeCount', view: skeleton.edges.status.count, type: 'u32', access: 'read'},
        {name: 'vertexCount', view: skeleton.edges.status.vertexCount, type: 'u32', access: 'read'},
        {
          name: 'lineOffsets',
          view: skeleton.edges.polylineOffsets,
          type: 'u32',
          access: 'read_write'
        }
      ],
      body: `if (index > edgeCount[edgeCountOffset]) {
    lineOffsets[lineOffsetsOffset + index] = vertexCount[vertexCountOffset];
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      invocationCount: 1,
      declarations: 'override NODE_CAPACITY: u32;',
      constants: {NODE_CAPACITY: topology.offsets.length - 1},
      bindings: [
        {name: 'rowOffsets', view: topology.offsets, type: 'u32', access: 'read'},
        {name: 'thresholdComplete', view: upstream.thresholdComplete, type: 'u32', access: 'read'},
        {name: 'converged', view: upstream.converged, type: 'u32', access: 'read'},
        {name: 'skeletonComplete', view: skeleton.status.complete, type: 'u32', access: 'read'},
        {name: 'count', view: status.count, type: 'u32', access: 'read_write'},
        {name: 'complete', view: status.complete, type: 'u32', access: 'read_write'}
      ],
      body: `let success = thresholdComplete[thresholdCompleteOffset] == 1u &&
    converged[convergedOffset] == 1u && skeletonComplete[skeletonCompleteOffset] == 1u;
  count[countOffset] = rowOffsets[rowOffsetsOffset + NODE_CAPACITY];
  complete[completeOffset] = u32(success);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-capacity-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        {name: 'nodeOverflow', view: skeleton.nodes.status.overflow, type: 'u32', access: 'read'},
        {name: 'edgeOverflow', view: skeleton.edges.status.overflow, type: 'u32', access: 'read'},
        {name: 'overflow', view: status.overflow, type: 'u32', access: 'read_write'},
        {name: 'uncertainCount', view: uncertainCount, type: 'u32', access: 'read_write'}
      ],
      body: `overflow[overflowOffset] = nodeOverflow[nodeOverflowOffset] | edgeOverflow[edgeOverflowOffset];
  uncertainCount[uncertainCountOffset] = 0u;`
    })
  ];
}

/** Keep the original polylines and add a straight segment at each displaced attachment. */
export function getRoadNodingGeometryNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {skeleton: {nodes, edges}, noding}: GPURoadExtractionRecipeOutput
) {
  const offsetCount = edges.polylineOffsets.length;
  const connectorCounts = createTransientView(
    graph,
    `${id}-connector-counts`,
    'uint32',
    offsetCount
  );
  const connectorOffsets = createTransientView(
    graph,
    `${id}-connector-offsets`,
    'uint32',
    offsetCount
  );
  const startFlags = createTransientView(graph, `${id}-start-connectors`, 'uint32', offsetCount);
  const rawOffsets = {
    name: 'rawOffsets',
    view: edges.polylineOffsets,
    type: 'u32',
    access: 'read'
  } as const;
  const rawPositions = {
    name: 'rawPositions',
    view: edges.vertices,
    type: 'f32',
    access: 'read'
  } as const;
  const representatives = {
    name: 'representatives',
    view: nodes.positions,
    type: 'f32',
    access: 'read'
  } as const;
  const endpoints = {
    name: 'endpoints',
    view: edges.endpoints,
    type: 'u32',
    access: 'read'
  } as const;
  const edgeCount = {
    name: 'edgeCount',
    view: edges.status.count,
    type: 'u32',
    access: 'read'
  } as const;
  const scanned = {
    name: 'connectorOffsets',
    view: connectorOffsets,
    type: 'u32',
    access: 'read'
  } as const;
  const flags = {name: 'startFlags', view: startFlags, type: 'u32', access: 'read'} as const;
  const lineOffsets = {
    name: 'lineOffsets',
    view: noding.lineOffsets,
    type: 'u32',
    access: 'read'
  } as const;
  const positions = {
    name: 'positions',
    view: noding.positions,
    type: 'f32',
    access: 'read_write'
  } as const;

  return [
    createWGSLKernelNode(graph, {
      id: `${id}-count-connectors`,
      operation: OPERATION,
      invocationCount: offsetCount,
      bindings: [
        rawOffsets,
        rawPositions,
        representatives,
        endpoints,
        edgeCount,
        {...flags, access: 'read_write'},
        {name: 'counts', view: connectorCounts, type: 'u32', access: 'read_write'}
      ],
      declarations: `fn needsConnector(vertex: u32, node: u32) -> bool {
  let source = rawPositionsOffset + 2u * vertex;
  let representative = representativesOffset + 2u * node;
  return rawPositions[source] != representatives[representative] ||
    rawPositions[source + 1u] != representatives[representative + 1u];
}`,
      body: `var first = 0u;
  var last = 0u;
  if (index < edgeCount[edgeCountOffset]) {
    let endpoint = endpointsOffset + 2u * index;
    let firstVertex = rawOffsets[rawOffsetsOffset + index];
    let lastVertex = rawOffsets[rawOffsetsOffset + index + 1u] - 1u;
    first = u32(needsConnector(firstVertex, endpoints[endpoint]));
    last = u32(needsConnector(lastVertex, endpoints[endpoint + 1u]));
  }
  counts[countsOffset + index] = first + last;
  startFlags[startFlagsOffset + index] = first;`
    }),
    ...new GPUScan({
      id: `${id}-scan-connectors`,
      input: connectorCounts,
      output: connectorOffsets
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-noding-offsets`,
      operation: OPERATION,
      invocationCount: offsetCount,
      bindings: [rawOffsets, scanned, {...lineOffsets, access: 'read_write'}],
      body: `lineOffsets[lineOffsetsOffset + index] =
    rawOffsets[rawOffsetsOffset + index] + connectorOffsets[connectorOffsetsOffset + index];`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-copy-attachment-vertices`,
      operation: OPERATION,
      invocationCount: edges.vertices.length,
      bindings: [rawOffsets, rawPositions, scanned, flags, edgeCount, positions],
      declarations: getBinarySearchWGSL('rawOffsets'),
      body: `let liveEdges = edgeCount[edgeCountOffset];
  if (index >= rawOffsets[rawOffsetsOffset + liveEdges]) { return; }
  let edge = upperBoundRawOffsets(0u, liveEdges, index) - 1u;
  let destination = positionsOffset + 2u * (index + connectorOffsets[connectorOffsetsOffset + edge]
    + startFlags[startFlagsOffset + edge]);
  let source = rawPositionsOffset + 2u * index;
  positions[destination] = rawPositions[source];
  positions[destination + 1u] = rawPositions[source + 1u];`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-write-connector-vertices`,
      operation: OPERATION,
      invocationCount: edges.endpoints.length,
      bindings: [representatives, endpoints, scanned, flags, lineOffsets, edgeCount, positions],
      declarations: `fn writeRepresentative(vertex: u32, node: u32) {
  let destination = positionsOffset + 2u * vertex;
  let source = representativesOffset + 2u * node;
  positions[destination] = representatives[source];
  positions[destination + 1u] = representatives[source + 1u];
}`,
      body: `if (index >= edgeCount[edgeCountOffset]) { return; }
  let first = startFlags[startFlagsOffset + index];
  let added = connectorOffsets[connectorOffsetsOffset + index + 1u] -
    connectorOffsets[connectorOffsetsOffset + index];
  let endpoint = endpointsOffset + 2u * index;
  if (first != 0u) {
    writeRepresentative(lineOffsets[lineOffsetsOffset + index], endpoints[endpoint]);
  }
  if (added > first) {
    writeRepresentative(lineOffsets[lineOffsetsOffset + index + 1u] - 1u, endpoints[endpoint + 1u]);
  }`
    })
  ];
}
