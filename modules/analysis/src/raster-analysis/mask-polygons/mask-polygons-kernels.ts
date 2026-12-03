// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getContourPlacementWGSL} from '../isolines/contour-placement';

export const MASK_POLYGON_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'ringCount',
  'requiredRingCount',
  'vertexCount',
  'requiredVertexCount',
  'overflow',
  'complete'
] as const;

export const MASK_POLYGON_NONE_WGSL = 'const MISSING: u32 = 0xffffffffu;';

export const MASK_POLYGON_LATTICE_WGSL = /* wgsl */ `
override GRID_WIDTH: u32;
${MASK_POLYGON_NONE_WGSL}

// Directed cell sides start at the upper-left corner and turn left in the (column,row) plane.
const SIDE_START = array<vec2<i32>, 4>(
  vec2<i32>(0, 0), vec2<i32>(1, 0), vec2<i32>(1, 1), vec2<i32>(0, 1)
);
const SIDE_OUTWARD = array<vec2<i32>, 4>(
  vec2<i32>(0, -1), vec2<i32>(1, 0), vec2<i32>(0, 1), vec2<i32>(-1, 0)
);
fn getCellPosition(cell: u32) -> vec2<i32> {
  return vec2<i32>(i32(cell % GRID_WIDTH), i32(cell / GRID_WIDTH));
}
fn getEdgeEnd(edge: u32) -> vec2<i32> {
  return getCellPosition(edge / 4u) + SIDE_START[(edge + 1u) % 4u];
}
`;

export const MASK_POLYGON_PLACEMENT_WGSL = /* wgsl */ `
${getContourPlacementWGSL(0)}
fn placeVertex(vertex: vec2<i32>) -> vec2<f32> {
  return getWorldPosition(
    f32(vertex.x - getContourColumnAnchor()) - 0.5,
    f32(vertex.y - getContourRowAnchor()) - 0.5
  );
}
`;

export const MASK_POLYGON_WORLD_LOOKUP_WGSL = /* wgsl */ `
fn getEdgeWorldEnd(edge: u32) -> vec2<f32> {
  let vertex = getEdgeEnd(edge);
  let word = worldVerticesOffset + 2u * (u32(vertex.y) * (GRID_WIDTH + 1u) + u32(vertex.x));
  return vec2<f32>(worldVertices[word], worldVertices[word + 1u]);
}
`;

export const MASK_POLYGON_TRACE_DECLARATIONS = /* wgsl */ `
${MASK_POLYGON_LATTICE_WGSL}
override GRID_HEIGHT: u32;
override CORNER_CONNECTED: u32;

fn getClass(position: vec2<i32>) -> u32 {
  if (any(position < vec2<i32>(0)) ||
      position.x >= i32(GRID_WIDTH) || position.y >= i32(GRID_HEIGHT)) {
    return MISSING;
  }
  return classes[classesOffset + u32(position.y) * GRID_WIDTH + u32(position.x)];
}
`;

// Each cell side has a fixed slot. Edges hold (successor, keep-end flag). Cycle state holds
// (doubled successor, smallest retained endpoint's edge, earliest vertical crossing's edge).
export function getMaskPolygonTraceBody(matchOwner: boolean): string {
  return /* wgsl */ `
  let side = index % 4u;
  let owner = index / 4u;
  let cell = getCellPosition(owner);
  let ownClass = classes[classesOffset + owner];
  let across = getClass(cell + SIDE_OUTWARD[side]);
  var nextEdge = MISSING;
  var keepEnd = 0u;
  var verticalEdge = MISSING;
  if (ownClass != MISSING && ownClass != across) {
    let vertex = getEdgeEnd(index);
    let firstTurn = select(1u, 3u, CORNER_CONNECTED != 0u);
    let turns = array<u32, 3>(firstTurn, 0u, 4u - firstTurn);
    for (var choice = 0u; choice < 3u; choice++) {
      let nextSide = (side + turns[choice]) % 4u;
      let nextCell = vertex - SIDE_START[nextSide];
      let nextAcross = getClass(nextCell + SIDE_OUTWARD[nextSide]);
      if (getClass(nextCell) == ownClass && nextAcross != ownClass) {
        let candidate = 4u * (u32(nextCell.y) * GRID_WIDTH + u32(nextCell.x)) + nextSide;
        ${matchOwner ? 'if (owners[ownersOffset + candidate] != owners[ownersOffset + index]) { continue; }' : ''}
        nextEdge = candidate;
        // Retain a collinear coverage junction where the class across the segment changes.
        keepEnd = u32(nextSide != side || nextAcross != across);
        break;
      }
    }
    verticalEdge = select(MISSING, index, side % 2u == 1u);
  }
  edges[edgesOffset + 2u * index] = nextEdge;
  edges[edgesOffset + 2u * index + 1u] = keepEnd;
  state[stateOffset + 4u * index] = nextEdge;
  state[stateOffset + 4u * index + 1u] = select(MISSING, index, keepEnd != 0u);
  state[stateOffset + 4u * index + 2u] = verticalEdge;
`;
}

export const MASK_POLYGON_CYCLE_DECLARATIONS = /* wgsl */ `
${MASK_POLYGON_LATTICE_WGSL}
${MASK_POLYGON_WORLD_LOOKUP_WGSL}

fn earlierVertex(first: u32, second: u32) -> u32 {
  if (first == MISSING) { return second; }
  if (second == MISSING || first == second) { return first; }
  let firstPosition = getEdgeWorldEnd(first);
  let secondPosition = getEdgeWorldEnd(second);
  if (all(firstPosition == secondPosition)) { return min(first, second); }
  if (firstPosition.x < secondPosition.x ||
      (firstPosition.x == secondPosition.x && firstPosition.y < secondPosition.y)) {
    return first;
  }
  return second;
}

fn getCrossingKey(edge: u32) -> u32 {
  if (edge == MISSING) { return MISSING; }
  // Vertical edges are compared at their row midpoint, then by their grid column.
  let cell = edge / 4u;
  let eastSide = u32(edge % 4u == 1u);
  return cell + cell / GRID_WIDTH + eastSide;
}
`;

export const MASK_POLYGON_CYCLE_BODY = /* wgsl */ `
  let row = priorOffset + 4u * index;
  let jump = prior[row];
  var bestVertex = prior[row + 1u];
  var bestCrossing = prior[row + 2u];
  var nextJump = MISSING;
  if (jump != MISSING) {
    let other = priorOffset + 4u * jump;
    nextJump = prior[other];
    bestVertex = earlierVertex(bestVertex, prior[other + 1u]);
    let crossing = prior[other + 2u];
    if (getCrossingKey(crossing) < getCrossingKey(bestCrossing)) { bestCrossing = crossing; }
  }
  let destination = stateOffset + 4u * index;
  state[destination] = nextJump;
  state[destination + 1u] = bestVertex;
  state[destination + 2u] = bestCrossing;
`;

// Cutting just before the leader yields a finite list. Rank state carries its successor,
// retained endpoint count and signed lattice area integral, encoded modulo 2^32.
export const MASK_POLYGON_RANK_INITIAL_BODY = /* wgsl */ `
  let nextEdge = edges[edgesOffset + 2u * index];
  let side = index % 4u;
  let column = (index / 4u) % GRID_WIDTH;
  var areaIntegral = 0u;
  if (side == 1u) { areaIntegral = column + 1u; }
  if (side == 3u) { areaIntegral = 0u - column; }
  let leader = cycle[cycleOffset + 4u * index + 1u];
  let destination = stateOffset + 4u * index;
  state[destination] = select(nextEdge, MISSING, nextEdge == leader);
  state[destination + 1u] = edges[edgesOffset + 2u * index + 1u];
  state[destination + 2u] = select(0u, areaIntegral, nextEdge != MISSING);
`;

export const MASK_POLYGON_RANK_BODY = /* wgsl */ `
  let row = priorOffset + 4u * index;
  let jump = prior[row];
  var keptCount = prior[row + 1u];
  var areaIntegral = prior[row + 2u];
  var nextJump = MISSING;
  if (jump != MISSING) {
    let other = priorOffset + 4u * jump;
    nextJump = prior[other];
    keptCount += prior[other + 1u];
    areaIntegral += prior[other + 2u];
  }
  let destination = stateOffset + 4u * index;
  state[destination] = nextJump;
  state[destination + 1u] = keptCount;
  state[destination + 2u] = areaIntegral;
`;

// At a hole's earliest crossing, the material is to the left. Follow that same-class row run
// to its entry edge. The ring there has an earlier crossing, so pointer jumps reach a shell.
export const MASK_POLYGON_PARENT_BODY = /* wgsl */ `
  var nextRing = MISSING;
  if (cycle[cycleOffset + 4u * index + 1u] == index) {
    nextRing = index;
    if (bitcast<i32>(ranks[ranksOffset + 4u * index + 2u]) < 0) {
      let crossingCell = cycle[cycleOffset + 4u * index + 2u] / 4u;
      let firstCell = crossingCell + 1u - runLengths[runLengthsOffset + crossingCell];
      let entryEdge = 4u * firstCell + 3u;
      nextRing = cycle[cycleOffset + 4u * entryEdge + 1u];
    }
  }
  state[stateOffset + index] = nextRing;
`;
