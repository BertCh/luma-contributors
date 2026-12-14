// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {getBinarySearchWGSL} from '../../../analysis-core/kernels/binary-search-wgsl';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUSegmentRingAssembly} from '../../../analysis-core/ring-assembly/index';
import {createPolygonizeDanglePruningNodes} from '../../../gpu-spatial-analysis/geometry-topology/polygonize-dangle-pruning';
import type {GPUStreetParcelExtractionProps} from './gpu-street-parcel-extraction';
import {
  STREET_PARCEL_BUILD_SEGMENTS_WGSL,
  STREET_PARCEL_COORDINATE_WGSL,
  STREET_PARCEL_FIT_PREFIX_WGSL,
  STREET_PARCEL_NODE_POSITION_WGSL,
  STREET_PARCEL_NONE_WGSL,
  STREET_PARCEL_READ_HALF_EDGE_WGSL,
  STREET_PARCEL_SEGMENTS_WGSL
} from './street-parcel-kernels';
import {STREET_PARCEL_MATCH_TOLERANCE, STREET_PARCEL_OPERATION} from './street-parcel-parameters';
import {getStreetParcelRingNodes} from './street-parcel-ring-nodes';

export function getStreetParcelNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUStreetParcelExtractionProps
): readonly GPUCommandNode<Parameters>[] {
  const {network, output, spatialContext} = props;
  const {pieces, nodes: streetNodes, edges} = network;
  const {geometry, status} = output;
  const positionCapacity = pieces.geometry.positions.length;
  const edgeCapacity = edges.fromNodes.length;
  const halfEdgeCapacity = 2 * positionCapacity;
  const walkCapacity = halfEdgeCapacity;
  const closedPositionCapacity = 2 * halfEdgeCapacity;
  const ringCapacity = closedPositionCapacity;
  const parcelCapacity = output.sourceFeatureRows.length;
  const outputRingCapacity = geometry.ringOffsets.length - 1;
  // Each directed segment belongs to at most one cycle. Each cycle needs one extra closing
  // vertex. Bound four float32s per sparse ring and each two-float node of the power-of-two BVH.
  const scratchBytes = 32 * 2 ** Math.ceil(Math.log2(halfEdgeCapacity));
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'face walk scratch',
    scratchBytes,
    'reduce network piece position capacity'
  );
  validateCapacity(
    id,
    'face walk scratch byteLength',
    scratchBytes,
    0,
    graph.device.limits.maxBufferSize
  );

  const transient = <Format extends 'uint32' | 'float32' | 'float32x2' | 'float32x4'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${id}-scratch-${name}`, format, length);
  const word = (name: string, length = 1) => transient(name, 'uint32', length);
  const read = (
    name: string,
    view: GraphDataView,
    type: 'u32' | 'f32' = 'u32'
  ): WGSLKernelBinding => ({name, view, type, access: 'read'});
  const write = (
    name: string,
    view: GraphDataView,
    type: 'u32' | 'f32' | 'atomic<u32>' = 'u32'
  ): WGSLKernelBinding => ({name, view, type, access: 'read_write'});
  const kernel = (
    name: string,
    configuration: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ) =>
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-${name}`,
      operation: STREET_PARCEL_OPERATION,
      variant: name,
      ...configuration
    });
  const clear = (name: string, view: GraphDataView<'uint32'>, value: string) =>
    createFillNode(graph, {
      id: `${id}-${name}`,
      operation: STREET_PARCEL_OPERATION,
      view,
      type: 'u32',
      value
    });

  // Source header: piece count, node count, position count, inherited loss, candidate loss,
  // malformed header. Keep raw counts for comparisons with upstream diagnostics.
  const source = word('source', 6);
  const invalid = word('invalid');
  const halfEdgeCount = word('half-edge-count');
  const endpoints = transient('endpoints', 'float32x4', halfEdgeCapacity);
  const groups = word('groups', halfEdgeCapacity);
  const edgeRows = word('edge-rows', positionCapacity);
  const edgeNodes = word('edge-nodes', 2 * edgeCapacity);
  const sourceBinding = read('source', source);
  const pieceOffsets = read('pieceOffsets', pieces.geometry.lineOffsets);
  const fromNodes = read('fromNodes', edges.fromNodes);
  const toNodes = read('toNodes', edges.toNodes);
  const nodePositions = read('nodePositions', streetNodes.positions, 'f32');
  const requiredCounts = [
    {name: 'requiredPieces', view: pieces.status.requiredCount, sourceWord: 0},
    {name: 'requiredNodes', view: streetNodes.status.requiredCount, sourceWord: 1},
    {name: 'requiredPositions', view: pieces.status.requiredVertexCount, sourceWord: 2}
  ];
  const countComparison = (operator: '<' | '>') =>
    requiredCounts
      .filter(({view}) => view !== undefined)
      .map(
        ({name, sourceWord}) =>
          `|| ${name}[${name}Offset] ${operator} source[sourceOffset + ${sourceWord}u]`
      )
      .join('\n    ');

  const nodes: GPUCommandNode<Parameters>[] = [
    kernel('check-source', {
      invocationCount: 1,
      bindings: [
        read('pieceCount', pieces.status.count),
        read('nodeCount', streetNodes.status.count),
        pieceOffsets,
        read('pieceLoss', pieces.status.overflow),
        read('networkLoss', network.status.overflow),
        read('uncertain', network.status.uncertainCount),
        write('source', source),
        write('invalid', invalid)
      ],
      body: /* wgsl */ `
  let count = pieceCount[pieceCountOffset];
  let nodeRows = nodeCount[nodeCountOffset];
  let terminal = pieceOffsets[pieceOffsetsOffset + min(count, ${edgeCapacity}u)];
  let malformed = count > ${edgeCapacity}u || nodeRows > ${streetNodes.positions.length}u ||
    terminal > ${positionCapacity}u || pieceOffsets[pieceOffsetsOffset] != 0u;
  invalid[invalidOffset] = u32(malformed);
  source[sourceOffset] = count;
  source[sourceOffset + 1u] = nodeRows;
  source[sourceOffset + 2u] = terminal;
  source[sourceOffset + 3u] = u32(pieceLoss[pieceLossOffset] != 0u ||
    networkLoss[networkLossOffset] != 0u || uncertain[uncertainOffset] != 0u);
  source[sourceOffset + 4u] = 0u;
  source[sourceOffset + 5u] = u32(malformed);`
    }),
    kernel('check-source-diagnostics', {
      invocationCount: 1,
      bindings: [
        read('candidateLoss', pieces.status.candidateOverflow),
        ...requiredCounts.flatMap(({name, view}) => (view ? [read(name, view)] : [])),
        ...(pieces.status.vertexCount ? [read('writtenPositions', pieces.status.vertexCount)] : []),
        ...(pieces.status.complete ? [read('sourceComplete', pieces.status.complete)] : []),
        write('source', source),
        write('invalid', invalid)
      ],
      body: /* wgsl */ `
  let candidateOverflow = u32(candidateLoss[candidateLossOffset] != 0u);
  source[sourceOffset + 4u] = candidateOverflow;
  if (candidateOverflow != 0u
    ${countComparison('>')}
    ${pieces.status.complete ? '|| sourceComplete[sourceCompleteOffset] != 1u' : ''}
  ) { source[sourceOffset + 3u] = 1u; }
  if (invalid[invalidOffset] != 0u
    ${countComparison('<')}
    ${pieces.status.vertexCount ? '|| writtenPositions[writtenPositionsOffset] != source[sourceOffset + 2u]' : ''}
  ) {
    invalid[invalidOffset] = 1u;
    source[sourceOffset + 5u] = 1u;
  }`
    }),
    kernel('check-piece-layout', {
      invocationCount: edgeCapacity,
      bindings: [
        sourceBinding,
        pieceOffsets,
        fromNodes,
        toNodes,
        nodePositions,
        write('invalid', invalid, 'atomic<u32>'),
        write('edgeNodes', edgeNodes)
      ],
      declarations: STREET_PARCEL_COORDINATE_WGSL + STREET_PARCEL_NODE_POSITION_WGSL,
      body: /* wgsl */ `
  if (index >= source[sourceOffset] || source[sourceOffset + 3u] != 0u ||
      source[sourceOffset + 5u] != 0u) { return; }
  let first = pieceOffsets[pieceOffsetsOffset + index];
  let last = pieceOffsets[pieceOffsetsOffset + index + 1u];
  let startNode = fromNodes[fromNodesOffset + index];
  let endNode = toNodes[toNodesOffset + index];
  let nodeCount = source[sourceOffset + 1u];
  if (last <= first || last - first < 2u || last > source[sourceOffset + 2u] ||
      startNode >= nodeCount || endNode >= nodeCount) {
    atomicAdd(&invalid[invalidOffset], 1u);
    return;
  }
  if (!supportedPoint(nodePosition(startNode)) || !supportedPoint(nodePosition(endNode))) {
    atomicAdd(&invalid[invalidOffset], 1u);
    return;
  }
  edgeNodes[edgeNodesOffset + 2u * index] = startNode;
  edgeNodes[edgeNodesOffset + 2u * index + 1u] = endNode;`
    }),
    kernel('check-piece-positions', {
      invocationCount: positionCapacity,
      bindings: [
        sourceBinding,
        read('positions', pieces.geometry.positions, 'f32'),
        write('invalid', invalid, 'atomic<u32>')
      ],
      declarations: STREET_PARCEL_COORDINATE_WGSL,
      body: /* wgsl */ `
  if (index >= source[sourceOffset + 2u] || source[sourceOffset + 3u] != 0u ||
      source[sourceOffset + 5u] != 0u) { return; }
  let address = positionsOffset + 2u * index;
  if (!supportedPoint(vec2f(positions[address], positions[address + 1u]))) {
    atomicAdd(&invalid[invalidOffset], 1u);
  }`
    }),
    kernel('half-edge-count', {
      invocationCount: 1,
      bindings: [sourceBinding, read('invalid', invalid), write('halfEdgeCount', halfEdgeCount)],
      body: `halfEdgeCount[halfEdgeCountOffset] = select(0u, 2u * source[sourceOffset + 2u],
        invalid[invalidOffset] == 0u && source[sourceOffset + 3u] == 0u);`
    }),
    kernel('street-half-edges', {
      invocationCount: positionCapacity,
      bindings: [
        read('halfEdgeCount', halfEdgeCount),
        sourceBinding,
        pieceOffsets,
        read('positions', pieces.geometry.positions, 'f32'),
        nodePositions,
        write('endpoints', endpoints, 'f32'),
        write('edgeRows', edgeRows),
        read('edgeNodes', edgeNodes)
      ],
      declarations:
        STREET_PARCEL_NONE_WGSL +
        STREET_PARCEL_NODE_POSITION_WGSL +
        STREET_PARCEL_SEGMENTS_WGSL +
        getBinarySearchWGSL('pieceOffsets'),
      body: STREET_PARCEL_BUILD_SEGMENTS_WGSL
    }),
    kernel('group-padding', {
      invocationCount: positionCapacity,
      bindings: [read('edgeRows', edgeRows), write('groups', groups)],
      declarations: STREET_PARCEL_NONE_WGSL,
      body: /* wgsl */ `
  // Give non-segments private groups so their zero positions do not form a dense contact bucket.
  let group = select(0u, index + 1u, edgeRows[edgeRowsOffset + index] == NONE);
  groups[groupsOffset + 2u * index] = group;
  groups[groupsOffset + 2u * index + 1u] = group;`
    })
  ];

  // Shared planar polygonization machinery. Pruning removes the degree-one fringe, so
  // the paired-opposite walk can always leave a retained vertex without taking the twin.
  const pruned = createPolygonizeDanglePruningNodes(graph, {
    id: `${id}-prune`,
    endpoints,
    groups,
    count: halfEdgeCount,
    vertexTolerance: 0
  });
  const ringOffsets = word('walk-ring-offsets', walkCapacity + 1);
  const ringPositions = transient('walk-ring-positions', 'float32x2', closedPositionCapacity);
  const ringCount = word('walk-ring-count');
  const ringOverflow = word('walk-ring-overflow');
  const walkedRings = word('walk-rings', halfEdgeCapacity);
  const bridgeFree = transient('bridge-free', 'float32x4', halfEdgeCapacity);
  const boundaryRings = word('boundary-rings', halfEdgeCapacity);
  const boundaryVertices = word('boundary-vertices', halfEdgeCapacity);
  const walk = {
    count: halfEdgeCount,
    spatialContext,
    groups,
    vertexTolerance: STREET_PARCEL_MATCH_TOLERANCE,
    pairedOpposites: true,
    interiorSide: 'left' as const
  };
  const walkOutput = {
    ringOffsets,
    positions: ringPositions,
    status: {count: ringCount, overflow: ringOverflow}
  };
  nodes.push(
    ...pruned.nodes,
    ...new GPUSegmentRingAssembly({
      ...walk,
      id: `${id}-walk`,
      endpoints: pruned.endpoints,
      splitTouchingRings: false,
      output: {...walkOutput, segmentRings: walkedRings}
    }).getCommandNodes(graph),
    kernel('remove-bridges', {
      invocationCount: halfEdgeCapacity,
      bindings: [
        read('endpoints', pruned.endpoints, 'f32'),
        read('walkedRings', walkedRings),
        write('bridgeFree', bridgeFree, 'f32')
      ],
      declarations: STREET_PARCEL_NONE_WGSL + STREET_PARCEL_READ_HALF_EDGE_WGSL,
      body: /* wgsl */ `
  let face = walkedRings[walkedRingsOffset + index];
  // In a planar embedding a bridge has the same face on both sides.
  let bridge = face != NONE && face == walkedRings[walkedRingsOffset + (index ^ 1u)];
  let start = firstPoint(index);
  let end = select(lastPoint(index), start, bridge);
  let address = bridgeFreeOffset + 4u * index;
  bridgeFree[address] = start.x;
  bridgeFree[address + 1u] = start.y;
  bridgeFree[address + 2u] = end.x;
  bridgeFree[address + 3u] = end.y;`
    }),
    ...new GPUSegmentRingAssembly({
      ...walk,
      id: `${id}-boundaries`,
      endpoints: bridgeFree,
      splitTouchingRings: false,
      output: {
        ...walkOutput,
        segmentRings: boundaryRings,
        segmentVertices: boundaryVertices
      }
    }).getCommandNodes(graph)
  );

  const vertexProvenance = word('vertex-provenance', closedPositionCapacity);
  const unresolved = word('unresolved');
  nodes.push(
    clear('clear-provenance', vertexProvenance, '0xffffffffu'),
    clear('clear-unresolved', unresolved, '0u'),
    kernel('boundary-provenance', {
      invocationCount: halfEdgeCapacity,
      bindings: [
        read('halfEdgeCount', halfEdgeCount),
        read('endpoints', bridgeFree, 'f32'),
        read('boundaryRings', boundaryRings),
        read('boundaryVertices', boundaryVertices),
        read('edgeRows', edgeRows),
        write('unresolved', unresolved, 'atomic<u32>'),
        write('provenance', vertexProvenance, 'atomic<u32>')
      ],
      declarations: STREET_PARCEL_NONE_WGSL + STREET_PARCEL_READ_HALF_EDGE_WGSL,
      body: /* wgsl */ `
  if (index >= halfEdgeCount[halfEdgeCountOffset] || all(firstPoint(index) == lastPoint(index))) { return; }
  let face = boundaryRings[boundaryRingsOffset + index];
  let vertex = boundaryVertices[boundaryVerticesOffset + index];
  if (vertex == NONE || face == NONE || face == boundaryRings[boundaryRingsOffset + (index ^ 1u)]) {
    atomicAdd(&unresolved[unresolvedOffset], 1u);
    return;
  }
  let streetHalfEdge = 2u * edgeRows[edgeRowsOffset + index / 2u] + (index & 1u);
  // Exact coincident directions share a vertex slot after assembly.
  atomicMin(&provenance[provenanceOffset + vertex], streetHalfEdge);`
    })
  );

  const simpleRings = getStreetParcelRingNodes(graph, `${id}-simple`, {
    count: ringCount,
    offsets: ringOffsets,
    positions: ringPositions,
    provenance: vertexProvenance,
    unresolved
  });
  nodes.push(...simpleRings.nodes);

  const ringKeys = word('ring-keys', ringCapacity);
  const ringIds = word('ring-ids', ringCapacity);
  const sortedKeys = word('sorted-ring-keys', ringCapacity);
  const sortedIds = word('sorted-ring-ids', ringCapacity);
  const ringSizes = word('ring-sizes', ringCapacity);
  const shellFlags = word('shell-flags', ringCapacity);
  const vertexScan = word('vertex-scan', ringCapacity);
  const shellScan = word('shell-scan', ringCapacity);
  const polygonStarts = word('polygon-starts', ringCapacity);
  // Publication words hold written parcels, required parcels, written rings and written vertices.
  const publication = word('publication', 4);
  const publicationBinding = read('publication', publication);
  const scan = (
    name: string,
    input: GraphDataView<'uint32'>,
    destination: GraphDataView<'uint32'>
  ) =>
    new GPUScan({
      id: `${id}-${name}`,
      input,
      output: destination,
      mode: 'inclusive'
    }).getCommandNodes(graph);
  const sortedKeyBinding = read('sortedKeys', sortedKeys);
  const sortedIdBinding = read('sortedIds', sortedIds);
  const ringSpanBinding = read('ringSpans', simpleRings.ringSpans);
  const vertexScanBinding = read('vertexScan', vertexScan);
  const polygonStartBinding = read('polygonStarts', polygonStarts);
  nodes.push(
    kernel('parcel-ring-keys', {
      invocationCount: ringCapacity,
      bindings: [
        read('shells', simpleRings.shells),
        read('isHole', simpleRings.isHole),
        write('ringKeys', ringKeys),
        write('ringIds', ringIds),
        read('unresolved', unresolved)
      ],
      declarations: STREET_PARCEL_NONE_WGSL,
      body: /* wgsl */ `
  ringIds[ringIdsOffset + index] = index;
  var key = NONE;
  if (unresolved[unresolvedOffset] == 0u) {
    let shell = shells[shellsOffset + index];
    if (shell != NONE) {
      key = 2u * shell + isHole[isHoleOffset + index];
    }
  }
  ringKeys[ringKeysOffset + index] = key;`
    }),
    ...new GPUSort({
      id: `${id}-ring-sort`,
      keys: ringKeys,
      values: ringIds,
      outputKeys: sortedKeys,
      outputValues: sortedIds
    }).getCommandNodes(graph),
    kernel('parcel-ring-sizes', {
      invocationCount: ringCapacity,
      bindings: [
        sortedKeyBinding,
        sortedIdBinding,
        ringSpanBinding,
        write('ringSizes', ringSizes),
        write('shellFlags', shellFlags)
      ],
      declarations: STREET_PARCEL_NONE_WGSL,
      body: /* wgsl */ `
  let key = sortedKeys[sortedKeysOffset + index];
  var size = 0u;
  if (key != NONE) {
    let row = sortedIds[sortedIdsOffset + index];
    let address = ringSpansOffset + 2u * row;
    size = ringSpans[address + 1u] - ringSpans[address];
  }
  ringSizes[ringSizesOffset + index] = size;
  shellFlags[shellFlagsOffset + index] = u32(key != NONE && (key & 1u) == 0u);`
    }),
    ...scan('vertex-scan', ringSizes, vertexScan),
    ...scan('shell-scan', shellFlags, shellScan),
    kernel('parcel-starts', {
      invocationCount: ringCapacity,
      bindings: [
        read('shellFlags', shellFlags),
        read('shellScan', shellScan),
        write('polygonStarts', polygonStarts)
      ],
      body: /* wgsl */ `
  if (shellFlags[shellFlagsOffset + index] != 0u) {
    let rank = shellScan[shellScanOffset + index] - 1u;
    polygonStarts[polygonStartsOffset + rank] = index;
  }`
    }),
    kernel('fit-whole-parcels', {
      // contract-allow: single-invocation — two binary searches over bounded monotone offsets.
      invocationCount: 1,
      bindings: [
        sortedKeyBinding,
        read('shellScan', shellScan),
        polygonStartBinding,
        vertexScanBinding,
        write('publication', publication)
      ],
      declarations:
        STREET_PARCEL_NONE_WGSL + STREET_PARCEL_FIT_PREFIX_WGSL + getBinarySearchWGSL('sortedKeys'),
      body: /* wgsl */ `
  let requiredCount = shellScan[shellScanOffset + ${ringCapacity - 1}u];
  let validRingCount = lowerBoundSortedKeys(0u, ${ringCapacity}u, NONE);
  var low = 0u;
  var high = min(requiredCount, ${parcelCapacity}u);
  while (low < high) {
    let middle = low + (high - low + 1u) / 2u;
    let ringEnd = ringEndForParcelCount(middle, requiredCount, validRingCount);
    let vertexEnd = vertexEndForRingCount(ringEnd);
    if (ringEnd <= ${outputRingCapacity}u && vertexEnd <= ${geometry.positions.length}u) { low = middle; }
    else { high = middle - 1u; }
  }
  let writtenRings = ringEndForParcelCount(low, requiredCount, validRingCount);
  publication[publicationOffset] = low;
  publication[publicationOffset + 1u] = requiredCount;
  publication[publicationOffset + 2u] = writtenRings;
  publication[publicationOffset + 3u] = vertexEndForRingCount(writtenRings);`
    }),
    kernel('publish-parcel-offsets', {
      invocationCount: parcelCapacity + 1,
      bindings: [
        publicationBinding,
        polygonStartBinding,
        sortedIdBinding,
        ringSpanBinding,
        read('provenance', simpleRings.provenance),
        write('featureOffsets', geometry.featureOffsets),
        write('polygonOffsets', geometry.polygonOffsets),
        write('sourceRows', output.sourceFeatureRows)
      ],
      body: /* wgsl */ `
  let count = publication[publicationOffset];
  featureOffsets[featureOffsetsOffset + index] = min(index, count);
  var ring = publication[publicationOffset + 2u];
  if (index < count) {
    ring = polygonStarts[polygonStartsOffset + index];
    let oldRing = sortedIds[sortedIdsOffset + ring];
    let first = ringSpans[ringSpansOffset + 2u * oldRing];
    sourceRows[sourceRowsOffset + index] = provenance[provenanceOffset + first] / 2u;
  }
  polygonOffsets[polygonOffsetsOffset + index] = ring;`
    }),
    kernel('publish-ring-offsets', {
      invocationCount: geometry.ringOffsets.length,
      bindings: [
        publicationBinding,
        vertexScanBinding,
        write('outputOffsets', geometry.ringOffsets)
      ],
      body: /* wgsl */ `
  let row = min(index, publication[publicationOffset + 2u]);
  var offset = 0u;
  if (row != 0u) { offset = vertexScan[vertexScanOffset + row - 1u]; }
  outputOffsets[outputOffsetsOffset + index] = offset;`
    }),
    kernel('publish-boundary', {
      invocationCount: geometry.positions.length,
      bindings: [
        publicationBinding,
        vertexScanBinding,
        sortedIdBinding,
        ringSpanBinding,
        read('positions', simpleRings.positions, 'f32'),
        read('provenance', simpleRings.provenance),
        write('outputPositions', geometry.positions, 'f32'),
        write('outputHalfEdges', output.boundaryHalfEdges)
      ],
      declarations: getBinarySearchWGSL('vertexScan'),
      body: /* wgsl */ `
  if (index >= publication[publicationOffset + 3u]) { return; }
  let ring = upperBoundVertexScan(0u, publication[publicationOffset + 2u], index);
  var start = 0u;
  if (ring != 0u) { start = vertexScan[vertexScanOffset + ring - 1u]; }
  let oldRing = sortedIds[sortedIdsOffset + ring];
  let sourceVertex = ringSpans[ringSpansOffset + 2u * oldRing] + index - start;
  let address = outputPositionsOffset + 2u * index;
  outputPositions[address] = positions[positionsOffset + 2u * sourceVertex];
  outputPositions[address + 1u] = positions[positionsOffset + 2u * sourceVertex + 1u];
  outputHalfEdges[outputHalfEdgesOffset + index] = provenance[provenanceOffset + sourceVertex];`
    }),
    kernel('publish-counts', {
      invocationCount: 1,
      bindings: [
        publicationBinding,
        sourceBinding,
        write('countOut', status.count),
        write('requiredOut', status.requiredCount),
        write('overflowOut', status.overflow),
        write('inputIncompleteOut', status.inputIncomplete),
        write('candidateOverflowOut', status.candidateOverflow)
      ],
      body: /* wgsl */ `
  let count = publication[publicationOffset];
  let required = publication[publicationOffset + 1u];
  countOut[countOutOffset] = count;
  requiredOut[requiredOutOffset] = required;
  overflowOut[overflowOutOffset] = u32(count < required);
  inputIncompleteOut[inputIncompleteOutOffset] = source[sourceOffset + 3u];
  candidateOverflowOut[candidateOverflowOutOffset] = source[sourceOffset + 4u];`
    }),
    kernel('publish-completeness', {
      invocationCount: 1,
      bindings: [
        publicationBinding,
        sourceBinding,
        read('invalid', invalid),
        read('unresolved', unresolved),
        write('invalidOut', status.invalidCount),
        write('unresolvedOut', status.unresolvedCount),
        write('completeOut', status.complete)
      ],
      body: /* wgsl */ `
  let malformed = invalid[invalidOffset];
  let unfinished = unresolved[unresolvedOffset];
  invalidOut[invalidOutOffset] = malformed;
  unresolvedOut[unresolvedOutOffset] = unfinished;
  completeOut[completeOutOffset] = u32(malformed == 0u && unfinished == 0u &&
    source[sourceOffset + 3u] == 0u && publication[publicationOffset] == publication[publicationOffset + 1u]);`
    })
  );
  return nodes;
}
