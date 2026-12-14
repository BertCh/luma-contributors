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
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {createStableLexicographicIndexSortNodes} from '../../analysis-core/kernels/stable-lexicographic-index-sort';
import {
  createFillNode,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getVoronoiPolygonRingWGSL,
  VORONOI_POLYGON_BOUNDS_WGSL,
  VORONOI_POLYGON_COORDINATE_WGSL,
  VORONOI_POLYGON_LINK_WGSL,
  VORONOI_POLYGON_POSITION_WGSL,
  VORONOI_POLYGON_RING_BODY,
  VORONOI_POLYGON_STATE_WGSL,
  VORONOI_POLYGON_STATE_WORD_COUNT
} from './voronoi-polygon-kernels';
import {
  getVoronoiPolygonScratchSizes,
  getVoronoiPolygonStatusFields,
  VORONOI_POLYGON_MAXIMUM_VERTEX_COUNT,
  VORONOI_POLYGON_STATUS_WORD_COUNT,
  type GPUVoronoiPolygonOutput
} from './voronoi-polygon-parameters';

const OPERATION = 'GPUVoronoiDiagram';

type VoronoiPolygonNodeProps = {
  id: string;
  positions: GraphDataView<'float32x2'>;
  clipBounds: GraphDataView<'float32x4'>;
  requestedTriangleCount: GraphDataView<'uint32'>;
  triangleCapacity: number;
  /** The legacy edge stage's inspected topology and upstream control, before edge clipping. */
  invalidTriangleCount: GraphDataView<'uint32'>;
  upstreamIncomplete?: GraphDataView<'uint32'>;
  sortedEdges: GraphDataView<'uint32'>;
  sortedMinimumKeys: GraphDataView<'uint32'>;
  edgeMaximumKeys: GraphDataView<'uint32'>;
  output: GPUVoronoiPolygonOutput;
};

function read(name: string, view: GraphDataView, type: 'u32' | 'f32' = 'u32'): WGSLKernelBinding {
  return {name, view, type, access: 'read'};
}

function write(
  name: string,
  view: GraphDataView,
  type: 'u32' | 'f32' | 'atomic<u32>' = 'u32'
): WGSLKernelBinding {
  return {name, view, type, access: 'read_write'};
}

export function createVoronoiPolygonNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: VoronoiPolygonNodeProps
): GPUCommandNode<Parameters>[] {
  const {id, positions, clipBounds, output, triangleCapacity} = props;
  const siteCount = positions.length;
  const edgeCount = props.sortedEdges.length;
  const {vertexWords, linkWords} = getVoronoiPolygonScratchSizes(siteCount, edgeCount);
  const scratch = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const state = scratch('state', VORONOI_POLYGON_STATE_WORD_COUNT);
  const vertexCounts = scratch('vertex-counts', siteCount);
  const ringFlags = scratch('ring-flags', siteCount);
  const vertexOffsets = scratch('vertex-offsets', siteCount);
  const featureIndices = scratch('feature-indices', siteCount);
  const publication = scratch('publication', VORONOI_POLYGON_STATUS_WORD_COUNT);
  const scratchPositions = createTransientView(graph, `${id}-positions`, 'float32', vertexWords);
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-prepare`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        read('clipBounds', clipBounds, 'f32'),
        read('requested', props.requestedTriangleCount),
        read('invalidTriangles', props.invalidTriangleCount),
        ...(props.upstreamIncomplete ? [read('upstreamIncomplete', props.upstreamIncomplete)] : []),
        write('state', state)
      ],
      declarations: `${VORONOI_POLYGON_STATE_WGSL}
${VORONOI_POLYGON_COORDINATE_WGSL}
${VORONOI_POLYGON_BOUNDS_WGSL}`,
      body: `let bounds = readBounds();
let boundsValid = coordinateIsUsable(bounds.x) && coordinateIsUsable(bounds.y) &&
  coordinateIsUsable(bounds.z) && coordinateIsUsable(bounds.w) && all(bounds.xy < bounds.zw);
let requestedCount = requested[requestedOffset];
let upstream = ${props.upstreamIncomplete ? 'upstreamIncomplete[upstreamIncompleteOffset]' : '0u'};
let capacityLoss = requestedCount > ${triangleCapacity}u || (upstream & 1u) != 0u;
let invalidCount = invalidTriangles[invalidTrianglesOffset] + select(1u, 0u, boundsValid);
state[stateOffset + READY] = select(0u, 1u, !capacityLoss && upstream == 0u && invalidCount == 0u);
state[stateOffset + TRIANGLE_COUNT] = min(requestedCount, ${triangleCapacity}u);
state[stateOffset + INVALID_COUNT] = invalidCount;
state[stateOffset + CANDIDATE_OVERFLOW] = select(0u, 1u, capacityLoss);
state[stateOffset + UNRESOLVED_COUNT] = 0u;
state[stateOffset + TOPOLOGY_FAILURE] = 0u;`
    })
  ];

  if (siteCount > 0) {
    const siteRows = scratch('site-rows', siteCount);
    const horizontalKeys = scratch('x-keys', siteCount);
    const verticalKeys = scratch('y-keys', siteCount);
    const sortedCoordinates = scratch('sorted-coordinate-keys', 2 * siteCount);
    // Pack link heads and malformed-neighborhood marks in one binding for the cell kernel.
    const heads = scratch('neighbor-heads', 2 * siteCount);
    const links = scratch('neighbor-links', linkWords);
    const siteSort = createStableLexicographicIndexSortNodes<Parameters>(graph, {
      id: `${id}-site-sort`,
      operation: OPERATION,
      indices: siteRows,
      indicesAreIdentity: true,
      keys: [{view: horizontalKeys}, {view: verticalKeys}]
    });
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-site-keys`,
        operation: OPERATION,
        invocationCount: siteCount,
        bindings: [
          read('positions', positions, 'f32'),
          write('siteRows', siteRows),
          write('firstKeys', horizontalKeys),
          write('secondKeys', verticalKeys),
          write('state', state, 'atomic<u32>')
        ],
        declarations: `${VORONOI_POLYGON_STATE_WGSL}
${VORONOI_POLYGON_POSITION_WGSL}
const INVALID_COORDINATE_KEY: u32 = 0xffffffffu;`,
        body: `let point = readPosition(index);
let usable = coordinateIsUsable(point.x) && coordinateIsUsable(point.y);
if (!usable) { atomicAdd(&state[stateOffset + INVALID_COUNT], 1u); }
siteRows[siteRowsOffset + index] = index;
let keys = positionKey(point);
firstKeys[firstKeysOffset + index] = select(INVALID_COORDINATE_KEY, keys.x, usable);
secondKeys[secondKeysOffset + index] = select(INVALID_COORDINATE_KEY, keys.y, usable);`
      }),
      ...siteSort.nodes,
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-pack-collinear-site-keys`,
        operation: OPERATION,
        invocationCount: siteCount,
        bindings: [
          read('sortedSites', siteSort.sortedIndices),
          read('sortedFirstKeys', siteSort.sortedPrimaryKeys),
          read('secondKeys', verticalKeys),
          read('state', state),
          write('coordinates', sortedCoordinates)
        ],
        declarations: VORONOI_POLYGON_STATE_WGSL,
        body: `if (state[stateOffset + READY] == 0u ||
    state[stateOffset + INVALID_COUNT] != 0u || state[stateOffset + TRIANGLE_COUNT] != 0u) { return; }
let site = sortedSites[sortedSitesOffset + index];
let base = coordinatesOffset + 2u * index;
coordinates[base] = secondKeys[secondKeysOffset + site];
coordinates[base + 1u] = sortedFirstKeys[sortedFirstKeysOffset + index];`
      }),
      createFillNode<Parameters>(graph, {
        id: `${id}-clear-neighbor-heads`,
        operation: OPERATION,
        view: heads,
        type: 'u32',
        value: '0xffffffffu'
      })
    );

    if (edgeCount > 0) {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-link-delaunay-neighbors`,
          operation: OPERATION,
          invocationCount: edgeCount,
          bindings: [
            read('sortedEdges', props.sortedEdges),
            read('sortedMinimumKeys', props.sortedMinimumKeys),
            read('edgeMaximumKeys', props.edgeMaximumKeys),
            write('heads', heads, 'atomic<u32>'),
            write('links', links),
            write('state', state, 'atomic<u32>')
          ],
          declarations: `${VORONOI_POLYGON_STATE_WGSL}
${VORONOI_POLYGON_LINK_WGSL}
fn edgeKey(rank: u32) -> vec2u {
  let edge = sortedEdges[sortedEdgesOffset + rank];
  return vec2u(sortedMinimumKeys[sortedMinimumKeysOffset + rank], edgeMaximumKeys[edgeMaximumKeysOffset + edge]);
}`,
          body: `if (atomicLoad(&state[stateOffset + READY]) == 0u ||
    atomicLoad(&state[stateOffset + INVALID_COUNT]) != 0u ||
    atomicLoad(&state[stateOffset + TRIANGLE_COUNT]) == 0u) { return; }
let key = edgeKey(index);
if (key.x >= ${siteCount}u || (index > 0u && all(edgeKey(index - 1u) == key))) { return; }
// The first occurrence represents the undirected edge (one hull or two interior incidences).
if (index + 2u < ${edgeCount}u && all(edgeKey(index + 2u) == key)) {
  atomicStore(&state[stateOffset + TOPOLOGY_FAILURE], 1u);
  atomicStore(&heads[headsOffset + ${siteCount}u + key.x], 0u);
  atomicStore(&heads[headsOffset + ${siteCount}u + key.y], 0u);
}
linkNeighbors(index, key.x, key.y);`
        })
      );
    }

    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-link-collinear-neighbors`,
        operation: OPERATION,
        invocationCount: siteCount,
        bindings: [
          read('sortedSites', siteSort.sortedIndices),
          read('coordinates', sortedCoordinates),
          write('heads', heads, 'atomic<u32>'),
          write('links', links),
          read('state', state)
        ],
        declarations: `${VORONOI_POLYGON_STATE_WGSL}
${VORONOI_POLYGON_LINK_WGSL}
${getBinarySearchWGSL('coordinates', 'u64')}
fn keyAt(rank: u32) -> vec2u {
  let base = coordinatesOffset + 2u * rank;
  return vec2u(coordinates[base + 1u], coordinates[base]);
}`,
        body: `if (index == 0u || state[stateOffset + READY] == 0u ||
    state[stateOffset + INVALID_COUNT] != 0u || state[stateOffset + TRIANGLE_COUNT] != 0u) { return; }
let previousKey = keyAt(index - 1u);
if (all(keyAt(index) == previousKey)) { return; }
// The previous coordinate run may contain duplicates. Its first sorted row owns the site.
let previousOwner = lowerBoundCoordinates(0u, index, previousKey);
linkNeighbors(index, sortedSites[sortedSitesOffset + previousOwner], sortedSites[sortedSitesOffset + index]);`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-clip-cells`,
        operation: OPERATION,
        invocationCount: siteCount,
        bindings: [
          read('positions', positions, 'f32'),
          read('clipBounds', clipBounds, 'f32'),
          read('sortedSites', siteSort.sortedIndices),
          read('heads', heads),
          read('links', links),
          write('state', state, 'atomic<u32>'),
          write('vertexCounts', vertexCounts),
          write('scratchPositions', scratchPositions, 'f32')
        ],
        declarations: getVoronoiPolygonRingWGSL(siteCount),
        body: VORONOI_POLYGON_RING_BODY
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-flag-rings`,
        operation: OPERATION,
        invocationCount: siteCount,
        bindings: [read('vertexCounts', vertexCounts), write('ringFlags', ringFlags)],
        body: 'ringFlags[ringFlagsOffset + index] = select(0u, 1u, vertexCounts[vertexCountsOffset + index] != 0u);'
      }),
      ...new GPUScan({
        id: `${id}-vertex-scan`,
        input: vertexCounts,
        output: vertexOffsets
      }).getCommandNodes(graph),
      ...new GPUScan({
        id: `${id}-feature-scan`,
        input: ringFlags,
        output: featureIndices
      }).getCommandNodes(graph)
    );
  }

  const featureCapacity = output.sourceFeatureRows.length;
  const vertexCapacity = output.geometry.positions.length;
  nodes.push(
    createFillNode<Parameters>(graph, {
      id: `${id}-clear-source-rows`,
      operation: OPERATION,
      view: output.sourceFeatureRows,
      type: 'u32',
      value: '0xffffffffu'
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-select-whole-ring-prefix`,
      operation: OPERATION,
      // contract-allow: single-invocation -- two uint32 prefix searches, at most 32 bisections each.
      invocationCount: 1,
      bindings: [
        read('state', state),
        ...(siteCount > 0
          ? [
              read('featureIndices', featureIndices),
              read('vertexOffsets', vertexOffsets),
              read('vertexCounts', vertexCounts)
            ]
          : []),
        write('publication', publication)
      ],
      declarations: `${VORONOI_POLYGON_STATE_WGSL}
${
  siteCount > 0
    ? `${getBinarySearchWGSL('featureIndices')}${getBinarySearchWGSL('vertexOffsets')}
fn inclusiveCounts(row: u32) -> vec2u {
  let vertexCount = vertexCounts[vertexCountsOffset + row];
  return vec2u(
    featureIndices[featureIndicesOffset + row] + select(0u, 1u, vertexCount != 0u),
    vertexOffsets[vertexOffsetsOffset + row] + vertexCount
  );
}`
    : ''
}`,
      body: `let invalidCount = state[stateOffset + INVALID_COUNT];
let candidateOverflow = state[stateOffset + CANDIDATE_OVERFLOW];
let unresolvedCount = state[stateOffset + UNRESOLVED_COUNT];
let ready = state[stateOffset + READY] != 0u && invalidCount == 0u &&
  state[stateOffset + TOPOLOGY_FAILURE] == 0u;
var required = vec2u(0u);
var written = vec2u(0u);
${
  siteCount > 0
    ? `if (ready) {
  required = inclusiveCounts(${siteCount - 1}u);
  let capacity = vec2u(${featureCapacity}u, ${vertexCapacity}u);
  if (all(required <= capacity)) {
    written = required;
  } else {
    // If an inclusive total exceeds capacity, the first exclusive prefix above
    // capacity follows the offending ring. When only the last ring overflows,
    // the search returns SITE_COUNT, so subtracting one still locates the ring.
    var firstDropped = ${siteCount}u;
    if (required.x > capacity.x) {
      firstDropped = upperBoundFeatureIndices(0u, ${siteCount}u, capacity.x) - 1u;
    }
    if (required.y > capacity.y) {
      firstDropped = min(firstDropped, upperBoundVertexOffsets(0u, ${siteCount}u, capacity.y) - 1u);
    }
    written = vec2u(
      featureIndices[featureIndicesOffset + firstDropped],
      vertexOffsets[vertexOffsetsOffset + firstDropped]
    );
  }
}`
    : ''
}
let overflow = any(written < required);
let complete = ready && !overflow && candidateOverflow == 0u && unresolvedCount == 0u;
publication[publicationOffset] = written.x;
publication[publicationOffset + 1u] = required.x;
publication[publicationOffset + 2u] = written.y;
publication[publicationOffset + 3u] = required.y;
publication[publicationOffset + 4u] = select(0u, 1u, overflow);
publication[publicationOffset + 5u] = select(0u, 1u, complete);
publication[publicationOffset + 6u] = invalidCount;
publication[publicationOffset + 7u] = candidateOverflow;
publication[publicationOffset + 8u] = unresolvedCount;`
    })
  );

  if (siteCount > 0 && featureCapacity > 0 && vertexCapacity > 0) {
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-publish-rings`,
        operation: OPERATION,
        invocationCount: siteCount,
        bindings: [
          read('publication', publication),
          read('featureIndices', featureIndices),
          read('vertexOffsets', vertexOffsets),
          read('vertexCounts', vertexCounts),
          read('scratchPositions', scratchPositions, 'f32'),
          write('positionsOut', output.geometry.positions, 'f32'),
          write('sourceRows', output.sourceFeatureRows),
          write('ringOffsets', output.geometry.ringOffsets)
        ],
        declarations: `const MAXIMUM_CLOSED_VERTEX_COUNT: u32 = ${VORONOI_POLYGON_MAXIMUM_VERTEX_COUNT}u;`,
        body: `let length = vertexCounts[vertexCountsOffset + index];
let feature = featureIndices[featureIndicesOffset + index];
if (length == 0u || feature >= publication[publicationOffset]) { return; }
let start = vertexOffsets[vertexOffsetsOffset + index];
sourceRows[sourceRowsOffset + feature] = index;
ringOffsets[ringOffsetsOffset + feature] = start;
let sourceBase = scratchPositionsOffset + 2u * MAXIMUM_CLOSED_VERTEX_COUNT * index;
let outputBase = positionsOutOffset + 2u * start;
for (var corner = 0u; corner < MAXIMUM_CLOSED_VERTEX_COUNT; corner++) {
  if (corner == length) { break; }
  positionsOut[outputBase + 2u * corner] = scratchPositions[sourceBase + 2u * corner];
  positionsOut[outputBase + 2u * corner + 1u] = scratchPositions[sourceBase + 2u * corner + 1u];
}`
      })
    );
  }

  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-publish-offsets`,
      operation: OPERATION,
      invocationCount: output.geometry.featureOffsets.length,
      bindings: [
        read('publication', publication),
        write('featureOffsets', output.geometry.featureOffsets),
        write('polygonOffsets', output.geometry.polygonOffsets),
        write('ringOffsets', output.geometry.ringOffsets)
      ],
      body: `let count = publication[publicationOffset];
// Empty capacity rows share the live terminal at each level.
let polygonAndRingOffset = min(index, count);
featureOffsets[featureOffsetsOffset + index] = polygonAndRingOffset;
polygonOffsets[polygonOffsetsOffset + index] = polygonAndRingOffset;
if (index >= count) {
  ringOffsets[ringOffsetsOffset + index] = publication[publicationOffset + 2u];
}`
    })
  );
  for (const {field, word, view} of getVoronoiPolygonStatusFields(output)) {
    if (!view) continue;
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-publish-${field}`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [read('publication', publication), write('statusOut', view)],
        body: `statusOut[statusOutOffset] = publication[publicationOffset + ${word}u];`
      })
    );
  }
  return nodes;
}
