// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {GET_ORDERED_KEY_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding as bindView
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  createSegmentizeCountNode,
  FIND_LINE_WGSL,
  getLineGeometrySource
} from '../../gpu-spatial-analysis/line-segmentize/line-segmentize-kernels';
import type {GPUTerrainEdgeCostsProps} from './gpu-terrain-edge-costs';

const OPERATION = 'GPUTerrainEdgeCosts';
/** Allow roughly eight binary32 epsilons relative to requested spacing. */
const PROFILE_SPACING_RELATIVE_TOLERANCE = 2 ** -20;

export const TERRAIN_HYPOT_WGSL = /* wgsl */ `
fn getTerrainLegLength(first: f32, second: f32) -> f32 {
  let larger = max(abs(first), abs(second));
  if (larger == 0.0) { return 0.0; }
  let ratio = min(abs(first), abs(second)) / larger;
  return larger * sqrt(1.0 + ratio * ratio);
}`;

/** Shared outgoing-leg topology for both the spacing audit and the sampled measurements. */
export function getTerrainProfileLegDeclarations(props: GPUTerrainEdgeCostsProps): string {
  return /* wgsl */ `
const LINE_COUNT: u32 = ${props.output.lineOffsets.length - 1}u;
const VERTEX_CAPACITY: u32 = ${props.output.positions.length}u;
const CLOSED_LINES: bool = ${props.closedLines === true};
${FIND_LINE_WGSL}
${TERRAIN_HYPOT_WGSL}

fn loadPosition(vertex: u32) -> vec2<f32> {
  let base = positionsOffset + 2u * vertex;
  return vec2<f32>(positions[base], positions[base + 1u]);
}

fn getNextProfileVertex(vertex: u32, part: u32) -> u32 {
  let first = lineOffsets[lineOffsetsOffset + part];
  let end = lineOffsets[lineOffsetsOffset + part + 1u];
  if (vertex + 1u < end) { return vertex + 1u; }
  if (CLOSED_LINES && end - first > 1u && (end < VERTEX_CAPACITY || overflow[overflowOffset] == 0u)) {
    return first;
  }
  return NO_LINE;
}`;
}

/** Canonicalize the segmentizer's interior positions before querying the raster. */
export function createTerrainProfileNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUTerrainEdgeCostsProps,
  maximumPieceCount: number
): readonly GPUCommandNode<Parameters>[] {
  const {output} = props;
  const {status} = output;
  const counts = createContributorTransientView(
    graph,
    `${id}-internal-profile-counts`,
    'uint32',
    props.positions.length
  );
  const starts = createContributorTransientView(
    graph,
    `${id}-internal-profile-starts`,
    'uint32',
    props.positions.length
  );
  return [
    // Use the segmentizer's count pass so the final visible source edge keeps its full piece
    // count even when the output capacity cuts that edge mid-segment.
    createSegmentizeCountNode(graph, {
      id: `${id}-count-profile-pieces`,
      operation: OPERATION,
      positions: props.positions,
      lineOffsets: props.lineOffsets,
      parameters: props.segmentizeParameters,
      coordinateSystem: 'planar',
      radius: 1,
      maximumPieceCount,
      closedLines: props.closedLines,
      approximation: status.approximation,
      counts
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-find-profile-starts`,
      operation: OPERATION,
      variant: 'find-profile-starts',
      bindings: [
        bindView('sourceRows', output.sourceEdgeRows),
        bindView('vertexCount', status.vertexCount),
        bindView('starts', starts, 'read_write')
      ],
      invocationCount: output.positions.length,
      body: `if (index >= vertexCount[vertexCountOffset]) { return; }
  let sourceRow = sourceRows[sourceRowsOffset + index];
  if (index == 0u || sourceRows[sourceRowsOffset + index - 1u] != sourceRow) {
    starts[startsOffset + sourceRow] = index;
  }`
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-canonicalize-profile-vertices`,
      operation: OPERATION,
      variant: 'canonicalize-profile-vertices',
      bindings: [
        bindView('positions', props.positions),
        ...(props.closedLines ? [bindView('lineOffsets', props.lineOffsets)] : []),
        bindView('sourceRows', output.sourceEdgeRows),
        bindView('starts', starts),
        bindView('counts', counts),
        bindView('vertexCount', status.vertexCount),
        bindView('profilePositions', output.positions, 'read_write')
      ],
      invocationCount: output.positions.length,
      declarations: `${getLineGeometrySource('planar', 1)}
${GET_ORDERED_KEY_WGSL}
${
  props.closedLines
    ? `const LINE_COUNT: u32 = ${props.lineOffsets.length - 1}u;
${FIND_LINE_WGSL}`
    : ''
}

fn precedes(first: vec2<f32>, second: vec2<f32>) -> bool {
  let firstEast = getOrderedKey(first.x);
  let secondEast = getOrderedKey(second.x);
  return firstEast < secondEast ||
    (firstEast == secondEast && getOrderedKey(first.y) <= getOrderedKey(second.y));
}`,
      body: `if (index >= vertexCount[vertexCountOffset]) { return; }
  let sourceRow = sourceRows[sourceRowsOffset + index];
  let piece = index - starts[startsOffset + sourceRow];
  if (piece == 0u) { return; }
  let pieces = counts[countsOffset + sourceRow];
  ${
    props.closedLines
      ? `let part = findLine(sourceRow);
  let first = lineOffsets[lineOffsetsOffset + part];
  let end = lineOffsets[lineOffsetsOffset + part + 1u];
  let nextRow = select(sourceRow + 1u, first, sourceRow + 1u >= end);`
      : 'let nextRow = sourceRow + 1u;'
  }
  let startPosition = getPosition(sourceRow);
  let endPosition = getPosition(nextRow);
  let followsCanonicalOrder = precedes(startPosition, endPosition);
  let canonicalStart = select(endPosition, startPosition, followsCanonicalOrder);
  let canonicalEnd = select(startPosition, endPosition, followsCanonicalOrder);
  let canonicalPiece = select(pieces - piece, piece, followsCanonicalOrder);
  let point = mix(canonicalStart, canonicalEnd, f32(canonicalPiece) / f32(pieces));
  let base = profilePositionsOffset + 2u * index;
  profilePositions[base] = point.x;
  profilePositions[base + 1u] = point.y;`
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-check-profile-spacing`,
      operation: OPERATION,
      variant: 'check-profile-spacing',
      bindings: [
        bindView('positions', output.positions),
        bindView('lineOffsets', output.lineOffsets),
        bindView('overflow', status.overflow),
        bindView('parameters', props.segmentizeParameters),
        bindView('approximation', status.approximation, 'atomic')
      ],
      invocationCount: output.positions.length,
      declarations: `${getTerrainProfileLegDeclarations(props)}
${IS_FINITE_VALUE_WGSL}
const SPACING_TOLERANCE: f32 = ${PROFILE_SPACING_RELATIVE_TOLERANCE};`,
      body: `let spacing = parameters[parametersOffset];
  if (!(spacing > 0.0) || !isFiniteValue(spacing)) { return; }
  let part = findLine(index);
  if (part == NO_LINE) { return; }
  let nextVertex = getNextProfileVertex(index, part);
  if (nextVertex == NO_LINE) { return; }
  let delta = loadPosition(nextVertex) - loadPosition(index);
  if (!isFiniteValue(delta.x) || !isFiniteValue(delta.y)) {
    atomicStore(&approximation[approximationOffset], 1u);
    return;
  }
  let run = getTerrainLegLength(delta.x, delta.y);
  if (!isFiniteValue(run) || (run > spacing && run - spacing > spacing * SPACING_TOLERANCE)) {
    atomicStore(&approximation[approximationOffset], 1u);
  }`
    })
  ];
}
