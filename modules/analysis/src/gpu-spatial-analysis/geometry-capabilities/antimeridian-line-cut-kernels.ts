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
import {validateGPUStorageBindingByteLength} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUAntimeridianLineCutOutput} from './gpu-antimeridian-line-cut';

const OPERATION = 'GPUAntimeridianLineCut';

const EDGE_FLAGS_WGSL = /* wgsl */ `
const STARTS_PIECE: u32 = 1u;
const CROSSES_SEAM: u32 = 2u;
const HAS_EDGE: u32 = 4u;
`;

const EDGE_WGSL = /* wgsl */ `
fn getPosition(row: u32) -> vec2f {
  let word = positionsOffset + 2u * row;
  return vec2f(positions[word], positions[word + 1u]);
}

fn getSeam(longitude: f32) -> f32 {
  return select(-180.0, 180.0, longitude >= 0.0);
}

fn getEndpointLongitude(endpoint: f32, other: f32) -> f32 {
  if (abs(endpoint) != 180.0) { return endpoint; }
  if (abs(other) == 180.0) { return 180.0; }
  if (other == 0.0) { return endpoint; }
  return getSeam(other);
}
`;

export function createAntimeridianLineCutNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  positions: GraphDataView<'float32x2'>,
  lineOffsets: GraphDataView<'uint32'>,
  output: GPUAntimeridianLineCutOutput
): GPUCommandNode<Parameters>[] {
  const rowCount = positions.length;
  const lineCount = lineOffsets.length - 1;
  const pieceCapacity = output.sourceFeatureRows.length;
  const vertexCapacity = output.geometry.positions.length;
  const maximumPieces = 2 * rowCount;
  // This is the largest row-proportional scratch binding.
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'piece starts',
    (maximumPieces + 1) * 4,
    'reduce positions.length'
  );
  const transient = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const invalid = transient('invalid', 1);
  const pieceCounts = transient('piece-counts', rowCount);
  const vertexCounts = transient('vertex-counts', rowCount);
  const pieceRanks = transient('piece-ranks', rowCount);
  const vertexRanks = transient('vertex-ranks', rowCount);
  const edges = transient('edges', rowCount * 2);
  const pieceStarts = transient('piece-starts', maximumPieces + 1);
  const pieceSources = transient('piece-sources', maximumPieces);
  const requiredPieces = transient('required-pieces', 1);
  // count, requiredCount, vertexCount, requiredVertexCount, overflow, invalidCount, complete
  const summary = transient('summary', 7);
  const kernel = (
    variant: string,
    invocationCount: number,
    bindings: ReturnType<typeof getWGSLKernelBinding>[],
    body: string,
    declarations?: string
  ) =>
    createWGSLKernelNode(graph, {
      id: `${id}-${variant}`,
      operation: OPERATION,
      variant,
      bindings,
      invocationCount,
      body,
      declarations
    });
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) => read(name, view, 'read_write');

  return [
    createFillNode(graph, {
      id: `${id}-clear-invalid`,
      operation: OPERATION,
      view: invalid,
      type: 'u32',
      value: '0u'
    }),
    kernel(
      'validate-input',
      Math.max(rowCount, lineOffsets.length),
      [
        {name: 'positionWords', view: positions, type: 'u32', access: 'read'},
        read('lineOffsets', lineOffsets),
        read('invalid', invalid, 'atomic')
      ],
      `
  var invalidRows = 0u;
  if (index <= ${lineCount}u) {
    let offset = lineOffsets[lineOffsetsOffset + index];
    var previous = 0u;
    if (index > 0u) { previous = lineOffsets[lineOffsetsOffset + index - 1u]; }
    if (offset < previous || offset > ${rowCount}u || (index == 0u && offset != 0u)) {
      invalidRows += 1u;
    }
  }
  if (index < min(${rowCount}u, lineOffsets[lineOffsetsOffset + ${lineCount}u])) {
    // Check stored magnitudes as integers so a subnormal longitude cannot become a zero tie.
    let word = positionWordsOffset + 2u * index;
    let longitude = positionWords[word] & 0x7fffffffu;
    let latitude = positionWords[word + 1u] & 0x7fffffffu;
    if (longitude > bitcast<u32>(180.0) || latitude > bitcast<u32>(90.0) ||
        (longitude != 0u && longitude < 0x00800000u)) {
      invalidRows += 1u;
    }
  }
  if (invalidRows != 0u) { atomicAdd(&invalid[invalidOffset], invalidRows); }`
    ),
    kernel(
      'count',
      rowCount,
      [
        read('positions', positions),
        read('lineOffsets', lineOffsets),
        read('invalid', invalid),
        write('pieceCounts', pieceCounts),
        write('vertexCounts', vertexCounts),
        write('edges', edges)
      ],
      `
  pieceCounts[pieceCountsOffset + index] = 0u;
  vertexCounts[vertexCountsOffset + index] = 0u;
  edges[edgesOffset + 2u * index] = 0u;
  if (invalid[invalidOffset] != 0u || index >= lineOffsets[lineOffsetsOffset + ${lineCount}u]) {
    return;
  }
  let line = upperBoundLineOffsets(0u, ${lineOffsets.length}u, index) - 1u;
  if (index + 1u >= lineOffsets[lineOffsetsOffset + line + 1u]) { return; }
  let first = getPosition(index);
  let second = getPosition(index + 1u);
  let startLongitude = getEndpointLongitude(first.x, second.x);
  var startsPiece = true;
  if (index > lineOffsets[lineOffsetsOffset + line]) {
    startsPiece = getEndpointLongitude(first.x, getPosition(index - 1u).x) != startLongitude;
  }
  // Test the shorter gap without adding opposite longitudes and rounding to exactly 180.
  // The subtraction is exact whenever the larger magnitude is at least 90 degrees.
  let farther = max(abs(first.x), abs(second.x));
  let nearer = min(abs(first.x), abs(second.x));
  let oppositeSides = (first.x < 0.0) != (second.x < 0.0);
  let crosses = farther < 180.0 && oppositeSides && nearer > 180.0 - farther;
  let startExtra = u32(startsPiece);
  let crossExtra = u32(crosses);
  pieceCounts[pieceCountsOffset + index] = startExtra + crossExtra;
  vertexCounts[vertexCountsOffset + index] = 1u + startExtra + 2u * crossExtra;
  edges[edgesOffset + 2u * index] = HAS_EDGE | (STARTS_PIECE * startExtra) | (CROSSES_SEAM * crossExtra);
  edges[edgesOffset + 2u * index + 1u] = line;`,
      EDGE_FLAGS_WGSL + EDGE_WGSL + getBinarySearchWGSL('lineOffsets')
    ),
    ...new GPUScan({
      id: `${id}-scan-pieces`,
      input: pieceCounts,
      output: pieceRanks,
      mode: 'exclusive'
    }).getCommandNodes(graph),
    ...new GPUScan({
      id: `${id}-scan-vertices`,
      input: vertexCounts,
      output: vertexRanks,
      mode: 'exclusive'
    }).getCommandNodes(graph),
    kernel(
      'piece-starts',
      rowCount,
      [
        read('edges', edges),
        read('pieceRanks', pieceRanks),
        read('vertexRanks', vertexRanks),
        read('pieceCounts', pieceCounts),
        read('vertexCounts', vertexCounts),
        write('pieceStarts', pieceStarts),
        write('pieceSources', pieceSources),
        write('requiredPieces', requiredPieces)
      ],
      `
  let flags = edges[edgesOffset + 2u * index];
  let piece = pieceRanks[pieceRanksOffset + index];
  let vertex = vertexRanks[vertexRanksOffset + index];
  let startsPiece = u32((flags & STARTS_PIECE) != 0u);
  if (startsPiece != 0u) {
    pieceStarts[pieceStartsOffset + piece] = vertex;
    pieceSources[pieceSourcesOffset + piece] = edges[edgesOffset + 2u * index + 1u];
  }
  if ((flags & CROSSES_SEAM) != 0u) {
    pieceStarts[pieceStartsOffset + piece + startsPiece] = vertex + startsPiece + 1u;
    pieceSources[pieceSourcesOffset + piece + startsPiece] = edges[edgesOffset + 2u * index + 1u];
  }
  if (index == ${rowCount - 1}u) {
    let total = piece + pieceCounts[pieceCountsOffset + index];
    pieceStarts[pieceStartsOffset + total] = vertex + vertexCounts[vertexCountsOffset + index];
    requiredPieces[requiredPiecesOffset] = total;
  }`,
      EDGE_FLAGS_WGSL
    ),
    kernel(
      'summarize',
      1,
      [
        read('pieceStarts', pieceStarts),
        read('requiredPieces', requiredPieces),
        read('invalid', invalid),
        write('summary', summary)
      ],
      `
  let needed = requiredPieces[requiredPiecesOffset];
  let fitting = upperBoundPieceStarts(0u, needed + 1u, ${vertexCapacity}u) - 1u;
  let written = min(fitting, ${pieceCapacity}u);
  let invalidCount = invalid[invalidOffset];
  summary[summaryOffset] = written;
  summary[summaryOffset + 1u] = needed;
  summary[summaryOffset + 2u] = pieceStarts[pieceStartsOffset + written];
  summary[summaryOffset + 3u] = pieceStarts[pieceStartsOffset + needed];
  summary[summaryOffset + 4u] = u32(written < needed);
  summary[summaryOffset + 5u] = invalidCount;
  summary[summaryOffset + 6u] = u32(written == needed && invalidCount == 0u);`,
      getBinarySearchWGSL('pieceStarts')
    ),
    kernel(
      'publish-metadata',
      pieceCapacity + 1,
      [
        read('summary', summary),
        read('pieceStarts', pieceStarts),
        read('pieceSources', pieceSources),
        write('lineOffsets', output.geometry.lineOffsets),
        write('sourceRows', output.sourceFeatureRows)
      ],
      `
  let count = summary[summaryOffset];
  lineOffsets[lineOffsetsOffset + index] = pieceStarts[pieceStartsOffset + min(count, index)];
  if (index < ${pieceCapacity}u) {
    var source = 0xffffffffu;
    if (index < count) { source = pieceSources[pieceSourcesOffset + index]; }
    sourceRows[sourceRowsOffset + index] = source;
  }`
    ),
    kernel(
      'emit-positions',
      rowCount,
      [
        read('positions', positions),
        read('edges', edges),
        read('vertexRanks', vertexRanks),
        read('summary', summary),
        write('outputPositions', output.geometry.positions)
      ],
      `
  let flags = edges[edgesOffset + 2u * index];
  var vertex = vertexRanks[vertexRanksOffset + index];
  if ((flags & HAS_EDGE) == 0u || vertex >= summary[summaryOffset + 2u]) { return; }
  let first = getPosition(index);
  let second = getPosition(index + 1u);
  if ((flags & STARTS_PIECE) != 0u) {
    writePosition(vertex, vec2f(getEndpointLongitude(first.x, second.x), first.y));
    vertex += 1u;
  }
  if ((flags & CROSSES_SEAM) != 0u) {
    let firstGap = 180.0 - abs(first.x);
    let secondGap = 180.0 - abs(second.x);
    let fraction = firstGap / (firstGap + secondGap);
    let latitude = clamp(mix(first.y, second.y, fraction), -90.0, 90.0);
    let seam = getSeam(first.x);
    writePosition(vertex, vec2f(seam, latitude));
    writePosition(vertex + 1u, vec2f(-seam, latitude));
    vertex += 2u;
  }
  writePosition(vertex, vec2f(getEndpointLongitude(second.x, first.x), second.y));`,
      EDGE_FLAGS_WGSL +
        EDGE_WGSL +
        `
fn writePosition(row: u32, position: vec2f) {
  if (row < summary[summaryOffset + 2u]) {
    let word = outputPositionsOffset + 2u * row;
    outputPositions[word] = position.x;
    outputPositions[word + 1u] = position.y;
  }
}`
    ),
    kernel(
      'publish-status',
      1,
      [
        read('summary', summary),
        write('count', output.status.count),
        write('requiredCount', output.status.requiredCount),
        write('vertexCount', output.status.vertexCount),
        write('requiredVertexCount', output.status.requiredVertexCount),
        write('overflow', output.status.overflow),
        write('invalidCount', output.status.invalidCount),
        write('complete', output.status.complete)
      ],
      `
  count[countOffset] = summary[summaryOffset];
  requiredCount[requiredCountOffset] = summary[summaryOffset + 1u];
  vertexCount[vertexCountOffset] = summary[summaryOffset + 2u];
  requiredVertexCount[requiredVertexCountOffset] = summary[summaryOffset + 3u];
  overflow[overflowOffset] = summary[summaryOffset + 4u];
  invalidCount[invalidCountOffset] = summary[summaryOffset + 5u];
  complete[completeOffset] = summary[summaryOffset + 6u];`
    )
  ];
}
