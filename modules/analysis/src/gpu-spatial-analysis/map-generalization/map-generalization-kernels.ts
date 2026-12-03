// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {IS_FINITE_FLOAT_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getReadPointWGSL} from '../shared/spatial-wgsl-point-helpers';
import {SPATIAL_PREDICATE_COMMON_WGSL} from '../spatial-join/spatial-predicate-wgsl';
import {
  MAXIMUM_MAP_GENERALIZATION_AREA,
  MAXIMUM_MAP_GENERALIZATION_COORDINATE,
  MAXIMUM_MAP_GENERALIZATION_DISTANCE,
  MAXIMUM_MAP_GENERALIZATION_FEATURES,
  MAXIMUM_MAP_GENERALIZATION_RING_VERTICES,
  MINIMUM_MAP_GENERALIZATION_INPUT_AREA
} from './map-generalization-parameters';

export const GEOMETRY_CONSTANTS = /* wgsl */ `
const MAXIMUM_RING_VERTICES = ${MAXIMUM_MAP_GENERALIZATION_RING_VERTICES}u;
const MISSING = 0xffffffffu;
const POINT_KIND = 1u;
const LINE_KIND = 2u;
const POLYGON_KIND = 3u;
const REPLACEMENT_BIT = 4u;
`;

export const SETTINGS_WGSL = /* wgsl */ `${IS_FINITE_FLOAT_WGSL}
fn validSettings() -> bool {
  let area = parameters[parametersOffset];
  let separation = parameters[parametersOffset + 1u];
  let width = parameters[parametersOffset + 2u];
  let aggregation = parameters[parametersOffset + 3u];
  let desiredCount = parameters[parametersOffset + 4u];
  return isFiniteFloat(area) && isFiniteFloat(separation) && isFiniteFloat(width) &&
    isFiniteFloat(aggregation) && isFiniteFloat(desiredCount) &&
    area >= 0.0 && area <= ${MAXIMUM_MAP_GENERALIZATION_AREA}.0 &&
    separation >= 0.0 && separation <= ${MAXIMUM_MAP_GENERALIZATION_DISTANCE}.0 &&
    width >= 0.0 && width <= ${MAXIMUM_MAP_GENERALIZATION_DISTANCE}.0 &&
    aggregation >= 0.0 && aggregation <= ${MAXIMUM_MAP_GENERALIZATION_DISTANCE}.0 &&
    desiredCount >= 1.0 && desiredCount <= ${MAXIMUM_MAP_GENERALIZATION_FEATURES}.0 &&
    floor(desiredCount) == desiredCount;
}
`;

export const CLASSIFY_RINGS_WGSL = /* wgsl */ `
let firstVertex = ringOffsets[ringOffsetsOffset + index];
let endVertex = ringOffsets[ringOffsetsOffset + index + 1u];
ringRanges[ringRangesOffset + index * 2u] = 0u;
ringRanges[ringRangesOffset + index * 2u + 1u] = 0u;
let measureOffset = measuresOffset + index * 4u;
for (var component = 0u; component < 4u; component++) {
  measures[measureOffset + component] = 0.0;
}
if (endVertex > VERTEX_COUNT || firstVertex >= endVertex) { return; }
var vertexCount = endVertex - firstVertex;
if (vertexCount < 3u || vertexCount > MAXIMUM_RING_VERTICES + 1u) { return; }
let origin = readOriginal(firstVertex);
if (all(origin == readOriginal(endVertex - 1u))) { vertexCount--; }
if (vertexCount < 3u || vertexCount > MAXIMUM_RING_VERTICES) { return; }
for (var vertex = 0u; vertex < vertexCount; vertex++) {
  let position = readOriginal(firstVertex + vertex);
  if (!isFiniteFloat(position.x) || !isFiniteFloat(position.y) ||
      any(abs(position) > vec2f(${MAXIMUM_MAP_GENERALIZATION_COORDINATE}.0))) { return; }
}
let winding = orientSign(origin, readOriginal(firstVertex + 1u), readOriginal(firstVertex + 2u));
if (winding != -1 && winding != 1) { return; }
var minimumWidth = 3.0e38;
var doubleArea = 0.0;
var weightedCenter = vec2f(0.0);
for (var vertex = 0u; vertex < vertexCount; vertex++) {
  let nextVertex = (vertex + 1u) % vertexCount;
  let start = readOriginal(firstVertex + vertex);
  let ending = readOriginal(firstVertex + nextVertex);
  let edge = ending - start;
  let edgeLength = length(edge);
  if (!(edgeLength > 0.0)) { return; }
  var supportWidth = 0.0;
  for (var other = 0u; other < vertexCount; other++) {
    if (other == vertex || other == nextVertex) { continue; }
    let position = readOriginal(firstVertex + other);
    // Every nonincident vertex must be strictly on the interior side of every edge.
    let numerator = orientExactDeterminant(start, ending, position);
    if (!isFiniteFloat(numerator) || sign(numerator) != f32(winding)) { return; }
    supportWidth = max(supportWidth, abs(numerator) / edgeLength);
  }
  minimumWidth = min(minimumWidth, supportWidth);
  if (vertex > 0u && nextVertex != 0u) {
    let firstRay = start - origin;
    let secondRay = ending - origin;
    let triangleDoubleArea = orientExactDeterminant(origin, start, ending);
    if (!isFiniteFloat(triangleDoubleArea)) { return; }
    doubleArea += triangleDoubleArea;
    weightedCenter += (firstRay + secondRay) * triangleDoubleArea;
  }
}
if (!(minimumWidth > 0.0) || !isFiniteFloat(minimumWidth) || !isFiniteFloat(doubleArea) ||
    abs(doubleArea) < ${2 * MINIMUM_MAP_GENERALIZATION_INPUT_AREA}) { return; }
let center = origin + weightedCenter / (3.0 * doubleArea);
if (!isFiniteFloat(center.x) || !isFiniteFloat(center.y)) { return; }
ringRanges[ringRangesOffset + index * 2u] = firstVertex;
ringRanges[ringRangesOffset + index * 2u + 1u] = vertexCount;
measures[measureOffset] = center.x;
measures[measureOffset + 1u] = center.y;
measures[measureOffset + 2u] = abs(doubleArea) * 0.5;
measures[measureOffset + 3u] = minimumWidth;
`;

export const SOURCE_GEOMETRY_WGSL = /* wgsl */ `
struct Footprint {
  firstVertex: u32,
  vertexCount: u32,
  kind: u32,
  replacement: bool,
}
${getReadPointWGSL('readOriginal', 'positions')}
fn originalFootprint(row: u32) -> Footprint {
  let offset = ringRangesOffset + row * 2u;
  return Footprint(ringRanges[offset], ringRanges[offset + 1u], POLYGON_KIND, false);
}
`;

export const PROPOSED_GEOMETRY_WGSL = /* wgsl */ `
${getReadPointWGSL('readReplacement', 'replacements')}
fn proposedFootprint(row: u32) -> Footprint {
  let offset = proposalsOffset + row * 4u;
  return Footprint(proposals[offset], proposals[offset + 1u], proposals[offset + 2u], true);
}
`;

export function getFootprintPredicatesWGSL(withProposals: boolean): string {
  return /* wgsl */ `${SPATIAL_PREDICATE_COMMON_WGSL}
fn footprintVertex(shape: Footprint, vertex: u32) -> vec2f {
  ${withProposals ? 'if (shape.replacement) { return readReplacement(shape.firstVertex + vertex); }' : ''}
  return readOriginal(shape.firstVertex + vertex);
}
fn containsVertex(shape: Footprint, position: vec2f) -> bool {
  var positive = false;
  var negative = false;
  for (var vertex = 0u; vertex < shape.vertexCount; vertex++) {
    let side = orient(
      footprintVertex(shape, vertex),
      footprintVertex(shape, (vertex + 1u) % shape.vertexCount),
      position
    );
    positive = positive || side > 0.0;
    negative = negative || side < 0.0;
    if (positive && negative) { return false; }
  }
  return positive || negative;
}
fn boundaryEdgeCount(shape: Footprint) -> u32 {
  return select(1u, shape.vertexCount, shape.kind == POLYGON_KIND);
}
fn boundaryEnd(shape: Footprint, edge: u32) -> vec2f {
  return footprintVertex(shape, (edge + 1u) % shape.vertexCount);
}
fn withinClearance(firstShape: Footprint, secondShape: Footprint, clearance: f32) -> bool {
  // Edge checks alone would miss one occupied footprint entirely within another.
  if (firstShape.kind == POLYGON_KIND && containsVertex(firstShape, footprintVertex(secondShape, 0u))) { return true; }
  if (secondShape.kind == POLYGON_KIND && containsVertex(secondShape, footprintVertex(firstShape, 0u))) { return true; }
  let firstEdgeCount = boundaryEdgeCount(firstShape);
  let secondEdgeCount = boundaryEdgeCount(secondShape);
  for (var firstEdge = 0u; firstEdge < firstEdgeCount; firstEdge++) {
    let firstStart = footprintVertex(firstShape, firstEdge);
    let firstEnd = boundaryEnd(firstShape, firstEdge);
    for (var secondEdge = 0u; secondEdge < secondEdgeCount; secondEdge++) {
      if (segmentWithinDistance(
        firstStart, firstEnd, footprintVertex(secondShape, secondEdge),
        boundaryEnd(secondShape, secondEdge), clearance
      )) { return true; }
    }
  }
  // The caller checks uncertainOrientation before accepting the result of this predicate.
  return false;
}
`;
}

export const GRID_PRIORITY_WGSL = /* wgsl */ `
fn readCenter(row: u32) -> vec2f {
  let offset = measuresOffset + row * 4u;
  return vec2f(measures[offset], measures[offset + 1u]);
}
fn gridPosition(row: u32, minimum: vec2f, cellWidth: f32, gridSide: u32) -> vec2f {
  // Zero span puts every feature in the same cell.
  if (!(cellWidth > 0.0)) { return vec2f(0.0); }
  return clamp((readCenter(row) - minimum) / cellWidth, vec2f(0.0), vec2f(f32(gridSide)));
}
fn spreadCellBits(value: u32) -> u32 {
  return (value & 1u) | ((value & 2u) << 1u) | ((value & 4u) << 2u);
}
fn gridCell(position: vec2f, gridSide: u32) -> vec2u {
  return min(vec2u(position), vec2u(gridSide - 1u));
}
`;

export const ASSIGN_GRID_PRIORITY_WGSL = /* wgsl */ `
priorities[prioritiesOffset + index] = MISSING;
if (frame[frameOffset] == 0u) { return; }
let desiredCount = min(FEATURE_COUNT, u32(parameters[parametersOffset + 4u]));
var gridSide = 1u;
while (gridSide * gridSide < desiredCount) { gridSide++; }
var minimum = readCenter(index);
var maximum = minimum;
for (var other = 0u; other < FEATURE_COUNT; other++) {
  minimum = min(minimum, readCenter(other));
  maximum = max(maximum, readCenter(other));
}
let span = maximum - minimum;
let cellWidth = max(span.x, span.y) / f32(gridSide);
let position = gridPosition(index, minimum, cellWidth, gridSide);
let cell = gridCell(position, gridSide);
let cellCenter = vec2f(cell) + 0.5;
let deviation = position - cellCenter;
let score = dot(deviation, deviation);
var layer = 0u;
for (var other = 0u; other < FEATURE_COUNT; other++) {
  let otherPosition = gridPosition(other, minimum, cellWidth, gridSide);
  if (any(gridCell(otherPosition, gridSide) != cell)) { continue; }
  let otherDeviation = otherPosition - cellCenter;
  let otherScore = dot(otherDeviation, otherDeviation);
  if (otherScore < score || (otherScore == score && other < index)) { layer++; }
}
// Visit spatially interleaved cells within each layer, ahead of taking duplicates in any cell.
let morton = spreadCellBits(cell.x) | (spreadCellBits(cell.y) << 1u);
priorities[prioritiesOffset + index] = layer * 64u + (reverseBits(morton) >> 26u);
`;

export const SELECT_GRID_FEATURES_WGSL = /* wgsl */ `
var retained = 0u;
if (frame[frameOffset] != 0u) {
  let desiredCount = min(FEATURE_COUNT, u32(parameters[parametersOffset + 4u]));
  var available = 0xffffffffu >> (32u - FEATURE_COUNT);
  for (var slot = 0u; slot < desiredCount; slot++) {
    if (available == 0u) { break; }
    var selected = 0u;
    var bestPriority = MISSING;
    var remaining = available;
    while (remaining != 0u) {
      let row = firstTrailingBit(remaining);
      remaining &= remaining - 1u;
      let priority = priorities[prioritiesOffset + row];
      if (priority < bestPriority) {
        bestPriority = priority;
        selected = row;
      }
    }
    retained |= 1u << selected;
    available &= ~neighbors[neighborsOffset + selected];
  }
}
for (var row = 0u; row < FEATURE_COUNT; row++) {
  decisions[decisionsOffset + row] = (retained >> row) & 1u;
}
`;

export const COLLAPSE_SEGMENT_ORDER_WGSL = /* wgsl */ `
fn coordinateOrder(first: vec2f, second: vec2f) -> bool {
  return first.x < second.x || (first.x == second.x && first.y < second.y);
}
`;

export const SELECT_COLLAPSE_SEGMENT_WGSL = /* wgsl */ `
let measureOffset = measuresOffset + index * 4u;
let proposalOffset = proposalsOffset + index * 4u;
let firstVertex = index * 2u;
proposals[proposalOffset] = firstVertex;
proposals[proposalOffset + 1u] = 0u;
proposals[proposalOffset + 2u] = 0u;
proposals[proposalOffset + 3u] = 0u;
if (frame[frameOffset] == 0u) { return; }
if (measures[measureOffset + 2u] < parameters[parametersOffset]) {
  replacements[replacementsOffset + firstVertex * 2u] = measures[measureOffset];
  replacements[replacementsOffset + firstVertex * 2u + 1u] = measures[measureOffset + 1u];
  proposals[proposalOffset + 1u] = 1u;
  proposals[proposalOffset + 2u] = POINT_KIND;
  proposals[proposalOffset + 3u] = 1u;
  return;
}
if (measures[measureOffset + 3u] >= parameters[parametersOffset + 2u]) { return; }
proposals[proposalOffset + 3u] = 1u;
let skeletonOffset = skeletonStatusOffset + index * 4u;
if (skeletonStatus[skeletonOffset + 3u] != 0u) { return; }
let arcCount = min(skeletonStatus[skeletonOffset], SEGMENT_CAPACITY);
var bestLength = 0.0;
var bestIsRidge = false;
var bestArc = vec4f(0.0);
for (var arc = 0u; arc < arcCount; arc++) {
  let row = index * SEGMENT_CAPACITY + arc;
  let offset = segmentsOffset + row * 4u;
  let segment = vec4f(segments[offset], segments[offset + 1u], segments[offset + 2u], segments[offset + 3u]);
  let ridge = sourceEdges[sourceEdgesOffset + row * 2u] == MISSING &&
    sourceEdges[sourceEdgesOffset + row * 2u + 1u] == MISSING;
  let arcLength = length(segment.zw - segment.xy);
  if (!(arcLength > 0.0) || !isFiniteFloat(arcLength)) { continue; }
  let ordered = select(segment, segment.zwxy, coordinateOrder(segment.zw, segment.xy));
  let earlier = coordinateOrder(ordered.xy, bestArc.xy) ||
    (all(ordered.xy == bestArc.xy) && coordinateOrder(ordered.zw, bestArc.zw));
  let betterLength = arcLength > bestLength || (arcLength == bestLength && earlier);
  if ((ridge && !bestIsRidge) || (ridge == bestIsRidge && betterLength)) {
    bestIsRidge = ridge;
    bestLength = arcLength;
    bestArc = ordered;
  }
}
if (!(bestLength > 0.0)) { return; }
let offset = replacementsOffset + firstVertex * 2u;
replacements[offset] = bestArc.x;
replacements[offset + 1u] = bestArc.y;
replacements[offset + 2u] = bestArc.z;
replacements[offset + 3u] = bestArc.w;
proposals[proposalOffset + 1u] = 2u;
proposals[proposalOffset + 2u] = LINE_KIND;
`;
