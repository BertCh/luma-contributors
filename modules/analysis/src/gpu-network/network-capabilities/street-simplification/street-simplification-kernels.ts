// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  CYCLE_STATE_WORD_COUNT,
  MINIMUM_STREET_COORDINATE_EXPONENT,
  PATH_STATE_WORD_COUNT
} from './street-simplification-parameters';

const NONE_WGSL = 'const NONE: u32 = 0xffffffffu;';
const COST_WGSL = `
const CLOSED_COST: u32 = 0x7f800000u;
fn isOpenCost(bits: u32) -> bool {
  return bits != CLOSED_COST;
}`;

const EDGE_NODES_WGSL = `
fn getStartNode(halfEdge: u32) -> u32 {
  return edgeNodes[edgeNodesOffset + halfEdge];
}
fn getEndNode(halfEdge: u32) -> u32 {
  return getStartNode(halfEdge ^ 1u);
}`;

const EDGE_COSTS_WGSL = `
${COST_WGSL}
fn getCostBits(halfEdge: u32) -> u32 {
  return bitcast<u32>(edgeCosts[edgeCostsOffset + halfEdge]);
}`;

const EDGE_DIRECTION_WGSL = `
fn getPosition(node: u32) -> vec2<f32> {
  let base = nodePositionsOffset + node * 2u;
  return vec2<f32>(nodePositions[base], nodePositions[base + 1u]);
}
fn getOutwardDirection(halfEdge: u32) -> vec2<f32> {
  // Keep both displacement components for the turn predicate before any slope normalization.
  return getPosition(getEndNode(halfEdge)) - getPosition(getStartNode(halfEdge));
}`;

export const REGISTER_STREET_INCIDENCE_DECLARATIONS = `
${NONE_WGSL}
${EDGE_COSTS_WGSL}
const MINIMUM_NORMAL_BITS: u32 = 0x00800000u;
const MINIMUM_COORDINATE_MAGNITUDE: f32 = 0x1p${MINIMUM_STREET_COORDINATE_EXPONENT}f;
fn isAcceptedCost(bits: u32) -> bool {
  // 2^95 times at most 2^20 edges is at most 2^115, including tree rounding.
  return bits == CLOSED_COST || (bits & 0x7fffffffu) == 0u ||
    (bits >= MINIMUM_NORMAL_BITS && bits <= bitcast<u32>(0x1p95f));
}
fn isAcceptedCoordinate(word: u32) -> bool {
  let magnitude = word & 0x7fffffffu;
  return magnitude == 0u ||
    (magnitude >= bitcast<u32>(MINIMUM_COORDINATE_MAGNITUDE) &&
      magnitude <= bitcast<u32>(0x1p120f));
}
fn isAcceptedNode(node: u32) -> bool {
  let base = nodePositionsOffset + node * 2u;
  return isAcceptedCoordinate(nodePositions[base]) &&
    isAcceptedCoordinate(nodePositions[base + 1u]);
}`;

export const REGISTER_STREET_INCIDENCE_WGSL = `
  let firstHalfEdge = index * 2u;
  let firstNode = edgeNodes[edgeNodesOffset + firstHalfEdge];
  let secondNode = edgeNodes[edgeNodesOffset + firstHalfEdge + 1u];
  let forwardCost = getCostBits(firstHalfEdge);
  let reverseCost = getCostBits(firstHalfEdge + 1u);
  edgeValidity[edgeValidityOffset + index] = 0u;
  if (firstNode >= NODE_COUNT || secondNode >= NODE_COUNT ||
      edgeIds[edgeIdsOffset + index] == NONE ||
      !isAcceptedCost(forwardCost) || !isAcceptedCost(reverseCost) ||
      (!isOpenCost(forwardCost) && !isOpenCost(reverseCost))) {
    atomicAdd(&invalidCount[invalidCountOffset], 1u);
    return;
  }
  if (!isAcceptedNode(firstNode) || !isAcceptedNode(secondNode)) {
    atomicAdd(&invalidCount[invalidCountOffset], 1u);
    return;
  }
  edgeValidity[edgeValidityOffset + index] = 1u;
  // A self-loop contributes two different incidences, both at the same node.
  atomicAdd(&degree[degreeOffset + firstNode], 1u);
  atomicAdd(&degree[degreeOffset + secondNode], 1u);
  atomicXor(&incidence[incidenceOffset + firstNode], firstHalfEdge);
  atomicXor(&incidence[incidenceOffset + secondNode], firstHalfEdge + 1u);`;

export const SEED_STREET_CYCLES_DECLARATIONS = `
${NONE_WGSL}
${EDGE_NODES_WGSL}
${EDGE_COSTS_WGSL}
const CYCLE_WORDS: u32 = ${CYCLE_STATE_WORD_COUNT}u;
fn getStreetSuccessor(halfEdge: u32, endNode: u32) -> u32 {
  if (getStartNode(halfEdge) == endNode || degree[degreeOffset + endNode] != 2u
      || isPreservedNode(endNode)) {
    return NONE;
  }
  let returnHalfEdge = halfEdge ^ 1u;
  // With precisely two incidences, XOR cancels the known incidence and gives the other one.
  let other = incidence[incidenceOffset + endNode] ^ returnHalfEdge;
  if (getEndNode(other) == getStartNode(halfEdge) || getEndNode(other) == endNode) {
    return NONE;
  }
  if (isOpenCost(getCostBits(halfEdge)) != isOpenCost(getCostBits(other)) ||
      isOpenCost(getCostBits(returnHalfEdge)) != isOpenCost(getCostBits(other ^ 1u))) {
    return NONE;
  }
  return other;
}`;

export const SEED_STREET_CYCLES_WGSL = `
  let base = index * CYCLE_WORDS;
  var successor = NONE;
  var startNode = NONE;
  if (edgeValidity[edgeValidityOffset + index / 2u] != 0u) {
    startNode = getStartNode(index);
    successor = getStreetSuccessor(index, getEndNode(index));
  }
  links[linksOffset + index] = successor;
  state[stateOffset + base] = successor;
  state[stateOffset + base + 1u] = startNode;`;

export const JUMP_STREET_CYCLES_WGSL = `
  let base = index * STATE_WORDS;
  var successor = state[stateOffset + base];
  var minimumNode = state[stateOffset + base + 1u];
  if (successor != NONE) {
    let extension = successor * STATE_WORDS;
    successor = state[stateOffset + extension];
    minimumNode = min(minimumNode, state[stateOffset + extension + 1u]);
  }
  nextState[nextStateOffset + base] = successor;
  nextState[nextStateOffset + base + 1u] = minimumNode;`;

const STREET_PATH_WORDS_WGSL = `
const PATH_WORDS: u32 = ${PATH_STATE_WORD_COUNT}u;
const LAST_HALF_EDGE_WORD: u32 = 1u;
const LENGTH_WORD: u32 = 2u;
const BEARING_HALF_EDGE_WORD: u32 = 3u;
const COST_WORD: u32 = 4u;`;

export const SEED_STREET_PATHS_DECLARATIONS = `
${NONE_WGSL}
${EDGE_NODES_WGSL}
${EDGE_COSTS_WGSL}
${EDGE_DIRECTION_WGSL}
${STREET_PATH_WORDS_WGSL}
const CYCLE_WORDS: u32 = ${CYCLE_STATE_WORD_COUNT}u;`;

export const SEED_STREET_PATHS_WGSL = `
  let base = index * PATH_WORDS;
  var successor = NONE;
  var bearingHalfEdge = NONE;
  var length = 0u;
  var costBits = CLOSED_COST;
  if (edgeValidity[edgeValidityOffset + index / 2u] != 0u) {
    let cycleBase = cycleStateOffset + index * CYCLE_WORDS;
    successor = links[linksOffset + index];
    // Any successor that survived a span covering every physical edge is on a pure cycle.
    // Both orientations computed the same minimum node. Break the link arriving there.
    if (cycleState[cycleBase] != NONE && getEndNode(index) == cycleState[cycleBase + 1u]) {
      successor = NONE;
    }
    if (any(getOutwardDirection(index) != vec2<f32>(0.0))) {
      bearingHalfEdge = index;
    }
    costBits = getCostBits(index);
    length = 1u;
  }
  state[stateOffset + base] = successor;
  state[stateOffset + base + LAST_HALF_EDGE_WORD] = index;
  state[stateOffset + base + LENGTH_WORD] = length;
  state[stateOffset + base + BEARING_HALF_EDGE_WORD] = bearingHalfEdge;
  state[stateOffset + base + COST_WORD] = costBits;`;

export const JUMP_STREET_PATHS_DECLARATIONS = `${COST_WGSL}
${STREET_PATH_WORDS_WGSL}`;
export const JUMP_STREET_PATHS_WGSL = `
  let base = stateOffset + index * STATE_WORDS;
  var successor = state[base];
  var lastHalfEdge = state[base + LAST_HALF_EDGE_WORD];
  var length = state[base + LENGTH_WORD];
  var bearingHalfEdge = state[base + BEARING_HALF_EDGE_WORD];
  var costBits = state[base + COST_WORD];
  if (successor != NONE) {
    let extension = stateOffset + successor * STATE_WORDS;
    successor = state[extension];
    lastHalfEdge = state[extension + LAST_HALF_EDGE_WORD];
    length += state[extension + LENGTH_WORD];
    if (bearingHalfEdge == NONE) {
      bearingHalfEdge = state[extension + BEARING_HALF_EDGE_WORD];
    }
    let extensionCostBits = state[extension + COST_WORD];
    if (isOpenCost(costBits) && isOpenCost(extensionCostBits)) {
      // This is a chain summary. Routing with the original rounding uses the source edge costs.
      costBits = bitcast<u32>(bitcast<f32>(costBits) + bitcast<f32>(extensionCostBits));
    } else {
      costBits = CLOSED_COST;
    }
  }
  let destination = nextStateOffset + index * STATE_WORDS;
  nextState[destination] = successor;
  nextState[destination + LAST_HALF_EDGE_WORD] = lastHalfEdge;
  nextState[destination + LENGTH_WORD] = length;
  nextState[destination + BEARING_HALF_EDGE_WORD] = bearingHalfEdge;
  nextState[destination + COST_WORD] = costBits;`;

export const COUNT_STREET_HEADS_DECLARATIONS = STREET_PATH_WORDS_WGSL;
export const COUNT_STREET_HEADS_WGSL = `
  let base = pathStateOffset + index * PATH_WORDS;
  let reverseBase = pathStateOffset + (index ^ 1u) * PATH_WORDS;
  let lastHalfEdge = pathState[base + LAST_HALF_EDGE_WORD];
  let length = pathState[base + LENGTH_WORD];
  // The opposite walk ends immediately only at a chain head. Between the two heads, use
  // the smaller outward half-edge so row ordering is independent of atomics and travel rights.
  let isHead = length > 0u && pathState[reverseBase + LENGTH_WORD] == 1u &&
    index < (lastHalfEdge ^ 1u);
  headCounts[headCountsOffset + index] = select(0u, 1u, isHead);
  sourceCounts[sourceCountsOffset + index] = select(0u, length, isHead);`;

export const SCATTER_STREET_CHAINS_DECLARATIONS = `
${EDGE_NODES_WGSL}
${STREET_PATH_WORDS_WGSL}`;
export const SCATTER_STREET_CHAINS_WGSL = `
  let chainRow = headStarts[headStartsOffset + index];
  if (chainRow >= CHAIN_CAPACITY || sourceCounts[sourceCountsOffset + index] == 0u) { return; }
  let base = pathStateOffset + index * PATH_WORDS;
  let lastHalfEdge = pathState[base + LAST_HALF_EDGE_WORD];
  let reverseBase = pathStateOffset + (lastHalfEdge ^ 1u) * PATH_WORDS;
  ids[idsOffset + chainRow] = index;
  chainNodes[chainNodesOffset + chainRow * 2u] = getStartNode(index);
  chainNodes[chainNodesOffset + chainRow * 2u + 1u] = getEndNode(lastHalfEdge);
  chainCosts[chainCostsOffset + chainRow * 2u] = bitcast<f32>(pathState[base + COST_WORD]);
  chainCosts[chainCostsOffset + chainRow * 2u + 1u] = bitcast<f32>(pathState[reverseBase + COST_WORD]);`;

export const SCATTER_STREET_BEARINGS_DECLARATIONS = `
${NONE_WGSL}
${EDGE_NODES_WGSL}
${EDGE_DIRECTION_WGSL}
${STREET_PATH_WORDS_WGSL}
fn getBearing(halfEdge: u32) -> vec2<f32> {
  if (halfEdge == NONE) { return vec2<f32>(0.0); }
  return getOutwardDirection(halfEdge);
}`;
export const SCATTER_STREET_BEARINGS_WGSL = `
  let chainRow = headStarts[headStartsOffset + index];
  let sourceCount = sourceCounts[sourceCountsOffset + index];
  if (chainRow >= CHAIN_CAPACITY || sourceCount == 0u) { return; }
  let base = pathStateOffset + index * PATH_WORDS;
  let reverseHead = pathState[base + LAST_HALF_EDGE_WORD] ^ 1u;
  let reverseBase = pathStateOffset + reverseHead * PATH_WORDS;
  let first = getBearing(pathState[base + BEARING_HALF_EDGE_WORD]);
  let second = getBearing(pathState[reverseBase + BEARING_HALF_EDGE_WORD]);
  let bearingBase = endpointBearingsOffset + chainRow * 4u;
  endpointBearings[bearingBase] = first.x;
  endpointBearings[bearingBase + 1u] = first.y;
  endpointBearings[bearingBase + 2u] = second.x;
  endpointBearings[bearingBase + 3u] = second.y;
  chainOffsets[chainOffsetsOffset + chainRow + 1u] =
    sourceStarts[sourceStartsOffset + index] + sourceCount;`;

export const SCATTER_STREET_SOURCES_DECLARATIONS = STREET_PATH_WORDS_WGSL;
export const SCATTER_STREET_SOURCES_WGSL = `
  let forwardHalfEdge = index * 2u;
  let forwardBase = pathStateOffset + forwardHalfEdge * PATH_WORDS;
  let reverseBase = forwardBase + PATH_WORDS;
  let forwardLength = pathState[forwardBase + LENGTH_WORD];
  if (forwardLength == 0u) { return; }
  let forwardHead = pathState[reverseBase + LAST_HALF_EDGE_WORD] ^ 1u;
  let reverseHead = pathState[forwardBase + LAST_HALF_EDGE_WORD] ^ 1u;
  let canonicalHead = min(forwardHead, reverseHead);
  if (headStarts[headStartsOffset + canonicalHead] >= CHAIN_CAPACITY) { return; }
  let useForward = forwardHead < reverseHead;
  // The opposite walk includes this edge, so its length minus one is the rank from the head.
  let precedingCount = select(forwardLength, pathState[reverseBase + LENGTH_WORD], useForward) - 1u;
  let destination = sourceStarts[sourceStartsOffset + canonicalHead] + precedingCount;
  sourceEdgeIds[sourceEdgeIdsOffset + destination] = edgeIds[edgeIdsOffset + index];
  sourceEdgeRows[sourceEdgeRowsOffset + destination] = index;
  sourceEdgeDirections[sourceEdgeDirectionsOffset + destination] = select(1u, 0u, useForward);`;
