// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {EXACT_ORIENTATION_WGSL} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {GET_ORDERED_KEY_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {TRIANGLE_SCALE_WGSL} from '../shared/triangle-circumcircle-wgsl';
import {
  VORONOI_POLYGON_MAXIMUM_NEIGHBOR_COUNT,
  VORONOI_POLYGON_MAXIMUM_VERTEX_COUNT
} from './voronoi-polygon-parameters';

export const VORONOI_POLYGON_STATE_WORD_COUNT = 6;

/** State words are initialized together, then only the diagnostic words are atomically updated. */
export const VORONOI_POLYGON_STATE_WGSL = /* wgsl */ `
const READY: u32 = 0u;
const TRIANGLE_COUNT: u32 = 1u;
const INVALID_COUNT: u32 = 2u;
const CANDIDATE_OVERFLOW: u32 = 3u;
const UNRESOLVED_COUNT: u32 = 4u;
const TOPOLOGY_FAILURE: u32 = 5u;
const NO_LINK: u32 = 0xffffffffu;
`;

export const VORONOI_POLYGON_COORDINATE_WGSL = /* wgsl */ `
fn coordinateIsUsable(value: f32) -> bool {
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;
  return magnitude == 0u || (magnitude >= 0x00800000u && magnitude < 0x7f800000u);
}
`;

export const VORONOI_POLYGON_POSITION_WGSL = /* wgsl */ `
${VORONOI_POLYGON_COORDINATE_WGSL}
${GET_ORDERED_KEY_WGSL}
fn readPosition(row: u32) -> vec2f {
  let base = positionsOffset + 2u * row;
  return vec2f(positions[base], positions[base + 1u]);
}
// Finite f32 in numerical order, with both zero signs sharing a key.
fn orderedCoordinateKey(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  if ((bits & 0x7fffffffu) == 0u) { return 0x80000000u; }
  return getOrderedKey(value);
}
fn positionKey(point: vec2f) -> vec2u {
  return vec2u(orderedCoordinateKey(point.x), orderedCoordinateKey(point.y));
}
`;

export const VORONOI_POLYGON_BOUNDS_WGSL = /* wgsl */ `
fn readBounds() -> vec4f {
  return vec4f(
    clipBounds[clipBoundsOffset], clipBounds[clipBoundsOffset + 1u],
    clipBounds[clipBoundsOffset + 2u], clipBounds[clipBoundsOffset + 3u]
  );
}
`;

/** Each edge invocation owns its two link records. Heads are the only shared writes. */
export const VORONOI_POLYGON_LINK_WGSL = /* wgsl */ `
fn linkNeighbors(edge: u32, firstSite: u32, secondSite: u32) {
  let firstLink = 2u * edge;
  let secondLink = firstLink + 1u;
  let firstPrevious = atomicExchange(&heads[headsOffset + firstSite], firstLink);
  let secondPrevious = atomicExchange(&heads[headsOffset + secondSite], secondLink);
  let firstBase = linksOffset + 2u * firstLink;
  let secondBase = linksOffset + 2u * secondLink;
  links[firstBase] = secondSite;
  links[firstBase + 1u] = firstPrevious;
  links[secondBase] = firstSite;
  links[secondBase + 1u] = secondPrevious;
}
`;

const VORONOI_POLYGON_RING_WGSL = /* wgsl */ `
${EXACT_ORIENTATION_WGSL}
${TRIANGLE_SCALE_WGSL}
${VORONOI_POLYGON_POSITION_WGSL}
${VORONOI_POLYGON_BOUNDS_WGSL}
${VORONOI_POLYGON_STATE_WGSL}
const MAXIMUM_NEIGHBOR_COUNT: u32 = ${VORONOI_POLYGON_MAXIMUM_NEIGHBOR_COUNT}u;
const MAXIMUM_OPEN_VERTEX_COUNT: u32 = ${VORONOI_POLYGON_MAXIMUM_VERTEX_COUNT - 1}u;
const MAXIMUM_CLOSED_VERTEX_COUNT: u32 = ${VORONOI_POLYGON_MAXIMUM_VERTEX_COUNT}u;

struct VoronoiRing {
  // Allow a repeated first vertex until the closing duplicate is removed.
  vertices: array<vec2f, MAXIMUM_CLOSED_VERTEX_COUNT>,
  length: u32,
}

fn appendVertex(ring: ptr<function, VoronoiRing>, point: vec2f) -> bool {
  let length = (*ring).length;
  if (length > 0u && all((*ring).vertices[length - 1u] == point)) { return true; }
  if (length == MAXIMUM_CLOSED_VERTEX_COUNT) { return false; }
  (*ring).vertices[length] = point;
  (*ring).length = length + 1u;
  return true;
}

fn maximumMagnitude(point: vec2f) -> f32 {
  return max(abs(point.x), abs(point.y));
}

fn survivesScaling(point: vec2f, scaledPoint: vec2f) -> bool {
  let zero = vec2u(0u);
  let magnitudeMask = vec2u(0x7fffffffu);
  return coordinateIsUsable(scaledPoint.x) && coordinateIsUsable(scaledPoint.y) &&
    all(((bitcast<vec2u>(point) & magnitudeMask) == zero) ==
      ((bitcast<vec2u>(scaledPoint) & magnitudeMask) == zero));
}

struct VoronoiSide {
  distance: f32,
  usable: bool,
}

fn bisectorSide(point: vec2f, first: vec2f, second: vec2f, direction: vec2f) -> VoronoiSide {
  if (direction.x == 0.0 || direction.y == 0.0) {
    let axis = select(0u, 1u, direction.x == 0.0);
    // Add the sites before subtracting, so nearby points survive cancellation
    // between opposite sites. Omitting the normal's magnitude only rescales t.
    // Rounding the sum cannot cross the exactly representable doubled point.
    let distance = 2.0 * point[axis] - (first[axis] + second[axis]);
    if (distance == 0.0) {
      // This determinant is first + second - 2 * point. Check that a rounded
      // zero is a true tie before accepting it on both sides of the bisector.
      let orientation = orientSign(
        vec2f(first[axis], -1.0), vec2f(second[axis], 1.0), vec2f(point[axis], 0.0)
      );
      if (orientation != 0) { return VoronoiSide(0.0, false); }
    }
    return VoronoiSide(select(-distance, distance, direction[axis] > 0.0), true);
  }
  // Keeping the point-to-site displacements separate avoids rounding the
  // midpoint onto a close site in the usual oblique case.
  return VoronoiSide(dot((point - first) + (point - second), direction), true);
}

fn clipVoronoiRing(
  ring: ptr<function, VoronoiRing>, first: vec2f, second: vec2f, bounds: vec4f, keepLowSide: bool
) -> bool {
  let extent = max(max(maximumMagnitude(first), maximumMagnitude(second)),
    max(maximumMagnitude(bounds.xy), maximumMagnitude(bounds.zw)));
  let power = frexp(extent).exp;
  let scaledFirst = scaleTrianglePosition(first, -power);
  let scaledSecond = scaleTrianglePosition(second, -power);
  let scaledMinimum = scaleTrianglePosition(bounds.xy, -power);
  let scaledMaximum = scaleTrianglePosition(bounds.zw, -power);
  if (!survivesScaling(first, scaledFirst) || !survivesScaling(second, scaledSecond) ||
      !survivesScaling(bounds.xy, scaledMinimum) ||
      !survivesScaling(bounds.zw, scaledMaximum)) { return false; }
  let direction = getScaledTriangleEdge(first, second).direction;
  if (all(direction == vec2f(0.0)) ||
      (first.x != second.x && (direction.x == 0.0 || scaledFirst.x == scaledSecond.x)) ||
      (first.y != second.y && (direction.y == 0.0 || scaledFirst.y == scaledSecond.y))) {
    return false;
  }
  let sideMultiplier = select(-1.0, 1.0, keepLowSide);
  var clipped: VoronoiRing;
  var previous = (*ring).vertices[(*ring).length - 1u];
  var scaledPrevious = scaleTrianglePosition(previous, -power);
  if (!survivesScaling(previous, scaledPrevious)) { return false; }
  let initialSide = bisectorSide(scaledPrevious, scaledFirst, scaledSecond, direction);
  if (!initialSide.usable) { return false; }
  var previousSide = sideMultiplier * initialSide.distance;
  var maximumSideMagnitude = abs(previousSide);
  for (var vertexIndex = 0u; vertexIndex < MAXIMUM_OPEN_VERTEX_COUNT; vertexIndex++) {
    if (vertexIndex == (*ring).length) { break; }
    let current = (*ring).vertices[vertexIndex];
    let scaledCurrent = scaleTrianglePosition(current, -power);
    if (!survivesScaling(current, scaledCurrent)) { return false; }
    let side = bisectorSide(scaledCurrent, scaledFirst, scaledSecond, direction);
    if (!side.usable) { return false; }
    let currentSide = sideMultiplier * side.distance;
    maximumSideMagnitude = max(maximumSideMagnitude, abs(currentSide));
    if ((previousSide < 0.0 && currentSide > 0.0) || (previousSide > 0.0 && currentSide < 0.0)) {
      let previousMagnitude = abs(previousSide);
      let currentMagnitude = abs(currentSide);
      // Interpolate from the closer endpoint so the fraction never exceeds one half.
      let closer = select(scaledCurrent, scaledPrevious, previousMagnitude < currentMagnitude);
      let farther = select(scaledPrevious, scaledCurrent, previousMagnitude < currentMagnitude);
      let fraction = min(previousMagnitude, currentMagnitude) / (previousMagnitude + currentMagnitude);
      let scaledCrossing = select(
        closer + fraction * (farther - closer),
        0.5 * (scaledPrevious + scaledCurrent),
        previousMagnitude == currentMagnitude
      );
      // Preserve constant coordinates (in particular rectangle sides), and keep the rounded
      // crossing within its edge's coordinate intervals when restoring the original scale.
      let crossing = scaleTrianglePosition(scaledCrossing, power);
      if (!appendVertex(&clipped, clamp(crossing, min(previous, current), max(previous, current)))) {
        return false;
      }
    }
    if (currentSide <= 0.0 && !appendVertex(&clipped, current)) { return false; }
    previous = current;
    scaledPrevious = scaledCurrent;
    previousSide = currentSide;
  }
  if (direction.x != 0.0 && direction.y != 0.0) {
    // Treat a whole ring in the float32 cancellation band as unresolved. This
    // includes a vanished oblique bisector for which both cells see only ties.
    let termMagnitude = 2.0 * max(abs(scaledMinimum), abs(scaledMaximum)) +
      abs(scaledFirst) + abs(scaledSecond);
    let cancellationBound = 9.5367431640625e-7 * dot(termMagnitude, abs(direction));
    if (maximumSideMagnitude <= cancellationBound) { return false; }
  }
  if (clipped.length > 1u && all(clipped.vertices[0] == clipped.vertices[clipped.length - 1u])) {
    clipped.length--;
  }
  if (clipped.length > MAXIMUM_OPEN_VERTEX_COUNT) { return false; }
  *ring = clipped;
  return true;
}
`;

export function getVoronoiPolygonRingWGSL(siteCount: number): string {
  return `const SITE_COUNT: u32 = ${siteCount}u;\n${VORONOI_POLYGON_RING_WGSL}`;
}

export const VORONOI_POLYGON_RING_BODY = /* wgsl */ `
// Dispatch over sorted ranks for duplicate detection, but write by source row for stable scans.
let site = sortedSites[sortedSitesOffset + index];
vertexCounts[vertexCountsOffset + site] = 0u;
if (atomicLoad(&state[stateOffset + READY]) == 0u ||
    atomicLoad(&state[stateOffset + INVALID_COUNT]) != 0u) { return; }
let point = readPosition(site);
let triangleCount = atomicLoad(&state[stateOffset + TRIANGLE_COUNT]);
// The second half of heads is a per-site mark written by malformed edge invocations.
// This sole writer of the count for this site runs before other per-site failure paths.
if (heads[headsOffset + SITE_COUNT + site] == 0u) {
  atomicAdd(&state[stateOffset + UNRESOLVED_COUNT], 1u);
  return;
}
var link = heads[headsOffset + site];
if (index > 0u) {
  let previousSite = sortedSites[sortedSitesOffset + index - 1u];
  if (all(positionKey(point) == positionKey(readPosition(previousSite)))) {
    if (link != NO_LINK) {
      atomicAdd(&state[stateOffset + UNRESOLVED_COUNT], 1u);
      atomicStore(&state[stateOffset + TOPOLOGY_FAILURE], 1u);
    }
    return;
  }
}
if (triangleCount == 0u) {
  let first = readPosition(sortedSites[sortedSitesOffset]);
  let last = readPosition(sortedSites[sortedSitesOffset + SITE_COUNT - 1u]);
  if (orientSign(first, last, point) != 0) {
    atomicAdd(&state[stateOffset + UNRESOLVED_COUNT], 1u);
    atomicStore(&state[stateOffset + TOPOLOGY_FAILURE], 1u);
    return;
  }
} else if (link == NO_LINK) {
  atomicAdd(&state[stateOffset + UNRESOLVED_COUNT], 1u);
  atomicStore(&state[stateOffset + TOPOLOGY_FAILURE], 1u);
  return;
}

// Atomic insertion order is arbitrary. Sort the bounded list by source row before clipping.
var neighborRows: array<u32, MAXIMUM_NEIGHBOR_COUNT>;
var neighborCount = 0u;
for (var neighborIndex = 0u; neighborIndex < MAXIMUM_NEIGHBOR_COUNT; neighborIndex++) {
  if (link == NO_LINK) { break; }
  let base = linksOffset + 2u * link;
  let neighbor = links[base];
  link = links[base + 1u];
  var insertion = neighborIndex;
  for (var shift = 0u; shift < MAXIMUM_NEIGHBOR_COUNT; shift++) {
    if (insertion == 0u || neighborRows[insertion - 1u] < neighbor) { break; }
    neighborRows[insertion] = neighborRows[insertion - 1u];
    insertion--;
  }
  neighborRows[insertion] = neighbor;
  neighborCount++;
}
if (link != NO_LINK) {
  atomicStore(&state[stateOffset + CANDIDATE_OVERFLOW], 1u);
  atomicAdd(&state[stateOffset + UNRESOLVED_COUNT], 1u);
  return;
}

let bounds = readBounds();
var ring: VoronoiRing;
ring.length = 4u;
ring.vertices[0] = bounds.xy;
ring.vertices[1] = vec2f(bounds.z, bounds.y);
ring.vertices[2] = bounds.zw;
ring.vertices[3] = vec2f(bounds.x, bounds.w);
for (var neighborIndex = 0u; neighborIndex < MAXIMUM_NEIGHBOR_COUNT; neighborIndex++) {
  if (neighborIndex == neighborCount || ring.length < 3u) { break; }
  let neighbor = neighborRows[neighborIndex];
  let first = readPosition(min(site, neighbor));
  let second = readPosition(max(site, neighbor));
  if (!clipVoronoiRing(&ring, first, second, bounds, site < neighbor)) {
    atomicAdd(&state[stateOffset + UNRESOLVED_COUNT], 1u);
    return;
  }
}
if (ring.length < 3u) { return; }

// The retained region is convex and in rectangle winding. An orientation fan
// distinguishes positive-area geometry from line or point contacts after rounding.
var areaSign = 0i;
for (var corner = 2u; corner < MAXIMUM_OPEN_VERTEX_COUNT; corner++) {
  if (corner == ring.length) { break; }
  let orientation = orientSign(ring.vertices[0], ring.vertices[corner - 1u], ring.vertices[corner]);
  if (orientation == 1) { areaSign = 1i; break; }
  if (orientation != 0) { areaSign = orientation; }
}
if (areaSign != 1i) {
  if (areaSign != 0i) { atomicAdd(&state[stateOffset + UNRESOLVED_COUNT], 1u); }
  return;
}

let vertexBase = scratchPositionsOffset + 2u * MAXIMUM_CLOSED_VERTEX_COUNT * site;
for (var corner = 0u; corner < MAXIMUM_CLOSED_VERTEX_COUNT; corner++) {
  if (corner > ring.length) { break; }
  let position = ring.vertices[select(corner, 0u, corner == ring.length)];
  scratchPositions[vertexBase + 2u * corner] = position.x;
  scratchPositions[vertexBase + 2u * corner + 1u] = position.y;
}
vertexCounts[vertexCountsOffset + site] = ring.length + 1u;
`;
