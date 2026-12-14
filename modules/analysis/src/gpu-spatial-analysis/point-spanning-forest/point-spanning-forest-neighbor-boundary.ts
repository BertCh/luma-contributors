// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {type GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {createParallelTreeBuilder} from '../../analysis-core/kernels/parallel-merge-tree';
import {getWGSLKernelBinding} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_NEIGHBOR_SEARCH_MAXIMUM_K} from '../neighbor-search/neighbor-search-limits';
import {FOREST_EXACT_SQUARED_DISTANCE_WGSL} from '../../analysis-core/kernels/exact-planar-squared-distance-wgsl';
import {POINT_SPANNING_FOREST_OPERATION} from './point-spanning-forest-parameters';

/** Ask the indexed search for the first excluded neighbor when its k limit allows. */
export function getForestSearchNeighborCount(vertexCount: number, neighborCount: number): number {
  return Math.min(
    neighborCount + Number(neighborCount < vertexCount - 1),
    GPU_NEIGHBOR_SEARCH_MAXIMUM_K
  );
}

/** Verify a sparse row's candidate membership and remove the optional lookahead CSR slot. */
export function createForestNeighborBoundaryNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    neighborCount: number;
    searchNeighborCount: number;
    positions: GraphDataView<'float32x2'>;
    scaledPositions: GraphDataView<'float32x2'>;
    offsets: GraphDataView<'uint32'>;
    neighbors: GraphDataView<'uint32'>;
    precisionLimited: GraphDataView<'uint32'>;
  }
) {
  const {
    id,
    neighborCount,
    searchNeighborCount,
    positions,
    scaledPositions,
    offsets,
    neighbors,
    precisionLimited
  } = props;
  const vertexCount = positions.length;
  const hasLookahead = searchNeighborCount > neighborCount;
  const {nodes, createWordView, appendKernel} = createParallelTreeBuilder(
    graph,
    id,
    POINT_SPANNING_FOREST_OPERATION
  );
  const counts = createWordView('counts', vertexCount + 1);
  const droppedSlots = createWordView('dropped-slots', vertexCount);
  appendKernel(
    'check-neighbor-boundary',
    vertexCount + 1,
    [
      {name: 'positions', view: positions, type: 'u32', access: 'read'},
      {name: 'scaledPositions', view: scaledPositions, type: 'u32', access: 'read'},
      getWGSLKernelBinding('offsets', offsets),
      getWGSLKernelBinding('neighbors', neighbors),
      getWGSLKernelBinding('counts', counts, 'read_write'),
      getWGSLKernelBinding('droppedSlots', droppedSlots, 'read_write'),
      getWGSLKernelBinding('precisionLimited', precisionLimited, 'atomic')
    ],
    `if (index == ${vertexCount}u) {
  counts[countsOffset + index] = 0u;
  return;
}
let start = offsets[offsetsOffset + index];
let end = offsets[offsetsOffset + index + 1u];
let count = end - start;
counts[countsOffset + index] = min(count, ${neighborCount}u);
droppedSlots[droppedSlotsOffset + index] = NONE;
if (count ${hasLookahead ? '<=' : '<'} ${neighborCount}u) { return; }
let query = readScaledPoint(index);
var dropped = NONE;
${
  hasLookahead
    ? /* wgsl */ `
var furthestKey = 0u;
var boundaryKey = 0u;
// Search emits the row in ascending neighbor ID order, so the last equal key loses the tie.
for (var slot = start; slot < end; slot++) {
  let key = getSearchSquaredKey(query, readNeighbor(slot));
  if (key >= furthestKey) {
    boundaryKey = furthestKey;
    furthestKey = key;
    dropped = slot;
  } else {
    boundaryKey = max(boundaryKey, key);
  }
}
droppedSlots[droppedSlotsOffset + index] = dropped;
if (isBeyondSearchMargin(furthestKey, boundaryKey)) { return; }
`
    : ''
}
if (atomicLoad(&precisionLimited[precisionLimitedOffset]) != 0u) { return; }
// A close boundary (or k at the search limit) requires checking omitted rows. Only
// candidates whose rounded distance can cross the boundary need an exact comparison.
let originalQuery = getPointWords(index);
var worstKey = 0u;
var worstNeighbor = NONE;
var worstSquared: ForestSquaredDistance;
for (var slot = start; slot < end; slot++) {
  if (slot == dropped) { continue; }
  let neighbor = readNeighbor(slot);
  let key = getSearchSquaredKey(query, neighbor);
  if (isBeyondSearchMargin(worstKey, key)) { continue; }
  var squared = getForestSquaredDistance(originalQuery, getPointWords(neighbor));
  let comparison = compareForestSquaredDistances(&squared, &worstSquared);
  if (worstNeighbor == NONE || comparison >= 0i) {
    worstNeighbor = neighbor;
    worstKey = key;
    worstSquared = squared;
  }
}
for (var neighbor = 0u; neighbor < ${vertexCount}u; neighbor++) {
  if (neighbor == index || !isAdmittedNeighbor(neighbor) ||
      isBeyondSearchMargin(getSearchSquaredKey(query, neighbor), worstKey) ||
      isRetainedNeighbor(neighbor, start, end, dropped)) { continue; }
  var squared = getForestSquaredDistance(originalQuery, getPointWords(neighbor));
  let comparison = compareForestSquaredDistances(&squared, &worstSquared);
  if (comparison < 0i || (comparison == 0i && neighbor < worstNeighbor)) {
    atomicOr(&precisionLimited[precisionLimitedOffset], 1u);
    return;
  }
}`,
    `${FOREST_EXACT_SQUARED_DISTANCE_WGSL}
fn readNeighbor(slot: u32) -> u32 { return neighbors[neighborsOffset + slot]; }
fn readScaledPoint(point: u32) -> vec2<f32> {
  let word = scaledPositionsOffset + 2u * point;
  return bitcast<vec2<f32>>(vec2<u32>(scaledPositions[word], scaledPositions[word + 1u]));
}
fn isAdmittedNeighbor(point: u32) -> bool {
  // Coordinate scaling writes this sentinel to both words of every invalid row.
  return scaledPositions[scaledPositionsOffset + 2u * point] != 0x7fc00000u;
}
fn getSearchSquaredKey(query: vec2<f32>, neighbor: u32) -> u32 {
  let delta = readScaledPoint(neighbor) - query;
  return bitcast<u32>(delta.x * delta.x + delta.y * delta.y);
}
fn isBeyondSearchMargin(further: u32, nearer: u32) -> bool {
  // Within the admitted search exponent span, each nonzero delta and square is normal.
  // 32 ULPs covers both evaluations' subtraction, squaring, addition and possible fusion.
  return further > nearer + 32u;
}
fn isRetainedNeighbor(neighbor: u32, start: u32, end: u32, dropped: u32) -> bool {
  var low = start;
  var high = end;
  while (low < high) {
    let middle = low + (high - low) / 2u;
    if (readNeighbor(middle) < neighbor) { low = middle + 1u; }
    else { high = middle; }
  }
  return low < end && low != dropped && readNeighbor(low) == neighbor;
}`
  );
  if (!hasLookahead) return {nodes, offsets};
  const retainedOffsets = createWordView('retained-offsets', vertexCount + 1);
  nodes.push(
    ...new GPUScan({
      id: `${id}-retained-scan`,
      input: counts,
      output: retainedOffsets,
      mode: 'exclusive'
    }).getCommandNodes(graph)
  );
  return {nodes, offsets: retainedOffsets, droppedSlots};
}
