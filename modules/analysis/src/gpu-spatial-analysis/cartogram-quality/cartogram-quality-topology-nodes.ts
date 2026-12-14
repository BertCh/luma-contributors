// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUGridIndex} from '@luma.gl/graph/gpu-geospatial';
import {GPUReduction, GPUScan} from '@luma.gl/graph/gpu-primitives';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {createSegmentTableNode} from '../segment-intersection/segment-table';
import {
  getSegmentTableAccessorsWGSL,
  SEGMENT_PREDICATES_WGSL,
  SEGMENT_TABLE_STRIDE
} from '../segment-intersection/segment-intersection-wgsl';
import {CARTOGRAM_CROSSING_CONTACT_WGSL} from './cartogram-quality-kernels';
import type {
  GPUCartogramQualityCrossings,
  GPUCartogramQualityGeometry
} from './gpu-cartogram-quality-report';

function getWordsPerEdge(vertexCount: number): number {
  return Math.ceil(vertexCount / 32);
}

export function getCrossingWordCount(vertexCount: number): number {
  return vertexCount * getWordsPerEdge(vertexCount);
}

export function createCartogramQualityTopologyNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  geometry: GPUCartogramQualityGeometry,
  invalidRegions: GraphDataView<'uint32'>,
  incompleteCount: GraphDataView<'uint32'>,
  prefix: string,
  gridSize: number,
  maximumCrossingPairs: number,
  output?: GPUCartogramQualityCrossings
) {
  const nodes: GPUCommandNode<Parameters>[] = [];
  const vertexCount = geometry.positions.length;
  const wordsPerEdge = getWordsPerEdge(vertexCount);
  const selfCrossings = createTransientView(
    graph,
    `${prefix}-self-crossings`,
    'uint32',
    geometry.featureOffsets.length - 1
  );
  nodes.push(
    createFillNode(graph, {
      id: `${prefix}-clear-self-crossings`,
      operation: id,
      view: selfCrossings,
      type: 'u32',
      value: '0u'
    })
  );
  const table = createTransientView(
    graph,
    `${prefix}-outgoing-edges`,
    'uint32',
    vertexCount * SEGMENT_TABLE_STRIDE
  );
  nodes.push(
    createSegmentTableNode(graph, {
      id: `${prefix}-assemble-segments`,
      operation: id,
      geometry: {kind: 'polygons', ...geometry},
      table
    })
  );
  const centerX = createTransientView(graph, `${prefix}-midpoint-x`, 'float32', vertexCount);
  const centerY = createTransientView(graph, `${prefix}-midpoint-y`, 'float32', vertexCount);
  const span = createTransientView(graph, `${prefix}-edge-span`, 'float32', vertexCount);
  const boundsX = createTransientView(graph, `${prefix}-midpoint-x-bounds`, 'float32', 2);
  const boundsY = createTransientView(graph, `${prefix}-midpoint-y-bounds`, 'float32', 2);
  const indexed = createTransientView(graph, `${prefix}-valid-edge-centers`, 'uint32', vertexCount);
  const maximumSpan = createTransientView(graph, `${prefix}-maximum-edge-span`, 'float32', 1);
  const edgeTable = getWGSLKernelBinding('edgeTable', table);
  const segmentAccess = getSegmentTableAccessorsWGSL('edge');
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${prefix}-edge-midpoints`,
      operation: id,
      bindings: [
        edgeTable,
        getWGSLKernelBinding('invalidRegions', invalidRegions),
        getWGSLKernelBinding('centerX', centerX, 'read_write'),
        getWGSLKernelBinding('centerY', centerY, 'read_write'),
        getWGSLKernelBinding('span', span, 'read_write'),
        getWGSLKernelBinding('indexed', indexed, 'read_write')
      ],
      invocationCount: vertexCount,
      declarations: /* wgsl */ `
const SEGMENT_NONE: u32 = 0xffffffffu;
${segmentAccess}
`,
      body: /* wgsl */ `
var midpoint = vec2f(0.0);
var edgeSpan = 0.0;
var usable = false;
if (edgeValid(index)) {
  let feature = edgeFeature(index);
  if (feature < ${geometry.featureOffsets.length - 1}u) {
    usable = invalidRegions[invalidRegionsOffset + feature] == 0u;
  }
}
if (usable) {
  let start = edgeStart(index);
  let end = edgeEnd(index);
  let difference = abs(end - start);
  edgeSpan = max(difference.x, difference.y);
  midpoint = (start + end) * 0.5;
}
centerX[centerXOffset + index] = midpoint.x;
centerY[centerYOffset + index] = midpoint.y;
span[spanOffset + index] = edgeSpan;
indexed[indexedOffset + index] = u32(usable);
`
    })
  );
  nodes.push(
    ...new GPUReduction({
      id: `${prefix}-midpoint-x-extent`,
      input: centerX,
      mask: indexed,
      output: boundsX,
      operation: 'extent'
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${prefix}-midpoint-y-extent`,
      input: centerY,
      mask: indexed,
      output: boundsY,
      operation: 'extent'
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${prefix}-max-edge-span`,
      input: span,
      output: maximumSpan,
      operation: 'max'
    }).getCommandNodes(graph)
  );

  const gridPositions = createTransientView(
    graph,
    `${prefix}-grid-positions`,
    'float32x2',
    vertexCount
  );
  const cellOffsets = createTransientView(
    graph,
    `${prefix}-grid-offsets`,
    'uint32',
    gridSize ** 2 + 1
  );
  const objectIds = createTransientView(graph, `${prefix}-grid-edges`, 'uint32', vertexCount);
  const indexCount = createTransientView(graph, `${prefix}-grid-count`, 'uint32', 1);
  const indexOverflow = createTransientView(graph, `${prefix}-grid-overflow`, 'uint32', 1);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${prefix}-grid-coordinates`,
      operation: id,
      bindings: [
        getWGSLKernelBinding('centerX', centerX),
        getWGSLKernelBinding('centerY', centerY),
        getWGSLKernelBinding('boundsX', boundsX),
        getWGSLKernelBinding('boundsY', boundsY),
        getWGSLKernelBinding('maximumSpan', maximumSpan),
        getWGSLKernelBinding('indexed', indexed),
        getWGSLKernelBinding('gridPositions', gridPositions, 'read_write')
      ],
      invocationCount: vertexCount,
      body: /* wgsl */ `
let midpoint = vec2f(centerX[centerXOffset + index], centerY[centerYOffset + index]);
var cell = vec2f(-1.0);
if (indexed[indexedOffset + index] != 0u) {
  let low = vec2f(boundsX[boundsXOffset], boundsY[boundsYOffset]);
  let high = vec2f(boundsX[boundsXOffset + 1u], boundsY[boundsYOffset + 1u]);
  // Intersecting edges' true midpoint difference on either axis is at most maximumSpan.
  // The factor of two leaves room for float32 rounding in both midpoints and cell assignment.
  let minimumStep = max(2.0 * maximumSpan[maximumSpanOffset], 1e-12);
  let step = max(vec2f(minimumStep), (high - low) / ${gridSize - 1}.0);
  cell = clamp(floor((midpoint - low) / step), vec2f(0.0), vec2f(${gridSize - 1}.0)) + 0.5;
}
let word = gridPositionsOffset + 2u * index;
gridPositions[word] = cell.x;
gridPositions[word + 1u] = cell.y;
`
    })
  );
  nodes.push(
    ...new GPUGridIndex({
      id: `${prefix}-grid`,
      positions: gridPositions,
      gridSize: [gridSize, gridSize],
      bounds: [0, 0, gridSize, gridSize],
      cellOffsets,
      objectIds,
      count: indexCount,
      overflow: indexOverflow
    }).getCommandNodes(graph)
  );

  const bits =
    maximumCrossingPairs > 0
      ? createTransientView(
          graph,
          `${prefix}-crossing-bits`,
          'uint32',
          getCrossingWordCount(vertexCount)
        )
      : undefined;
  const counts = output
    ? createTransientView(graph, `${prefix}-edge-counts`, 'uint32', vertexCount)
    : undefined;
  const unresolved = output
    ? createTransientView(graph, `${prefix}-edge-unresolved`, 'uint32', vertexCount)
    : undefined;
  if (bits) {
    nodes.push(
      createFillNode(graph, {
        id: `${prefix}-clear-crossings`,
        operation: id,
        view: bits,
        type: 'u32',
        value: '0u'
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${prefix}-test-neighbor-edges`,
      operation: id,
      bindings: [
        edgeTable,
        getWGSLKernelBinding('gridPositions', gridPositions),
        getWGSLKernelBinding('cellOffsets', cellOffsets),
        getWGSLKernelBinding('objectIds', objectIds),
        ...(bits ? [getWGSLKernelBinding('bits', bits, 'read_write')] : []),
        ...(counts && unresolved
          ? [
              getWGSLKernelBinding('counts', counts, 'read_write'),
              getWGSLKernelBinding('unresolved', unresolved, 'read_write')
            ]
          : []),
        getWGSLKernelBinding('selfCrossings', selfCrossings, 'atomic')
      ],
      invocationCount: vertexCount,
      declarations: `${SEGMENT_PREDICATES_WGSL}\n${segmentAccess}\n${CARTOGRAM_CROSSING_CONTACT_WGSL}`,
      body: /* wgsl */ `
let word = gridPositionsOffset + 2u * index;
let cell = vec2i(floor(vec2f(gridPositions[word], gridPositions[word + 1u])));
var count = 0u;
var unresolvedCount = 0u;
if (all(cell >= vec2i(0))) {
  let start = edgeStart(index);
  let end = edgeEnd(index);
  let low = max(cell - vec2i(1), vec2i(0));
  let high = min(cell + vec2i(1), vec2i(${gridSize - 1}));
  for (var row = low.y; row <= high.y; row++) {
    for (var column = low.x; column <= high.x; column++) {
      let neighbor = cellOffsetsOffset + u32(row) * ${gridSize}u + u32(column);
      let first = cellOffsets[neighbor];
      let last = cellOffsets[neighbor + 1u];
      // The grid owns one entry per edge. The global edge cap bounds even a fully clustered cell.
      for (var slot = first; slot < last; slot++) {
        let right = objectIds[objectIdsOffset + slot];
        if (right <= index || edgeSuccessor(index) == right || edgeSuccessor(right) == index) { continue; }
        let feature = edgeFeature(index);
        let sameFeature = feature == edgeFeature(right);
        ${output ? '' : 'if (!sameFeature) { continue; }'}
        let hit = classifySegments(start, end, edgeStart(right), edgeEnd(right), false);
        var kind = hit.kind;
        if (kind == KIND_TOUCH || kind == KIND_COLLINEAR_TOUCH) {
          kind = classifyContact(index, right, hit.point);
        }
        if (sameFeature && (kind == KIND_PROPER || kind == KIND_UNCERTAIN || kind == KIND_OVERLAP)) {
          atomicOr(&selfCrossings[selfCrossingsOffset + feature], 1u);
        }
        if (kind == KIND_PROPER) {
          ${
            bits
              ? `let address = bitsOffset + index * ${wordsPerEdge}u + right / 32u;
          bits[address] = bits[address] | (1u << (right % 32u));`
              : ''
          }
          count++;
        } else if (kind == KIND_UNCERTAIN) {
          unresolvedCount++;
        }
      }
    }
  }
}
${
  output
    ? `counts[countsOffset + index] = count;
unresolved[unresolvedOffset + index] = unresolvedCount;`
    : ''
}
`
    })
  );

  if (!output || !counts || !unresolved) return {nodes, selfCrossings};

  const requiredCount = createTransientView(graph, `${prefix}-all-crossings`, 'uint32', 1);
  const unresolvedCount = createTransientView(graph, `${prefix}-all-unresolved`, 'uint32', 1);
  for (const [name, input, scalar] of [
    ['crossing', counts, requiredCount],
    ['unresolved', unresolved, unresolvedCount]
  ] as const) {
    nodes.push(
      ...new GPUReduction({
        id: `${prefix}-reduce-${name}-count`,
        input,
        output: scalar,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
  }
  if (bits) {
    const starts = createTransientView(graph, `${prefix}-pair-offsets`, 'uint32', vertexCount);
    nodes.push(
      ...new GPUScan({
        id: `${prefix}-scan-crossings`,
        input: counts,
        output: starts
      }).getCommandNodes(graph)
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${prefix}-publish-crossing-pairs`,
        operation: id,
        bindings: [
          getWGSLKernelBinding('bits', bits),
          getWGSLKernelBinding('counts', counts),
          getWGSLKernelBinding('starts', starts),
          getWGSLKernelBinding('leftRows', output.leftRows, 'read_write'),
          getWGSLKernelBinding('rightRows', output.rightRows, 'read_write')
        ],
        invocationCount: vertexCount,
        body: /* wgsl */ `
var destination = starts[startsOffset + index];
let end = min(destination + counts[countsOffset + index], ${maximumCrossingPairs}u);
for (var word = index / 32u; word < ${wordsPerEdge}u && destination < end; word++) {
  var hits = bits[bitsOffset + index * ${wordsPerEdge}u + word];
  while (hits != 0u && destination < end) {
    let bit = firstTrailingBit(hits);
    leftRows[leftRowsOffset + destination] = index;
    rightRows[rightRowsOffset + destination] = word * 32u + u32(bit);
    hits &= hits - 1u;
    destination++;
  }
}
`
      })
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${prefix}-publish-crossing-status`,
      operation: id,
      bindings: [
        getWGSLKernelBinding('requiredCount', requiredCount),
        getWGSLKernelBinding('unresolvedCount', unresolvedCount),
        getWGSLKernelBinding('incompleteCount', incompleteCount),
        getWGSLKernelBinding('outRequired', output.status.requiredCount, 'read_write'),
        getWGSLKernelBinding('outCount', output.status.count, 'read_write'),
        getWGSLKernelBinding('outOverflow', output.status.overflow, 'read_write'),
        getWGSLKernelBinding('outComplete', output.status.complete, 'read_write'),
        getWGSLKernelBinding('outUnresolved', output.status.unresolvedCount, 'read_write')
      ],
      invocationCount: 1,
      body: /* wgsl */ `
let required = requiredCount[requiredCountOffset];
let unresolved = unresolvedCount[unresolvedCountOffset] + incompleteCount[incompleteCountOffset];
let written = min(required, ${maximumCrossingPairs}u);
outRequired[outRequiredOffset] = required;
outCount[outCountOffset] = written;
outOverflow[outOverflowOffset] = u32(required > written);
outUnresolved[outUnresolvedOffset] = unresolved;
outComplete[outCompleteOffset] = u32(required == written && unresolved == 0u);
`
    })
  );
  return {nodes, selfCrossings};
}
