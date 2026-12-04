// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {GPU_NETWORK_AUDIT_ISSUE} from './network-audit-parameters';

const ISSUE = GPU_NETWORK_AUDIT_ISSUE;
export const AUDIT_NONE_WGSL = 'const NONE: u32 = 0xffffffffu;';
export const AUDIT_DEGREE_BITS_WGSL = `
const CLOSED_INCIDENCE: u32 = 0x20000000u;
const NON_LOOP_INCOMING: u32 = 0x40000000u;
const NON_LOOP_OUTGOING: u32 = 0x80000000u;
const NEIGHBOR_XOR_MASK: u32 = 0x1fffffffu;`;

/** Edge records have four u32 words: low node, high node, directions/flags, equivalence key. */
export const AUDIT_EDGE_RECORDS_WGSL = `
${AUDIT_NONE_WGSL}
const DIRECTION_MASK: u32 = 3u;
const ZERO_LENGTH: u32 = 4u;
const INVALID_EDGE: u32 = 8u;
fn readEdgeRecord(sourceRow: u32) -> vec4<u32> {
  let start = recordsOffset + sourceRow * 4u;
  return vec4<u32>(records[start], records[start + 1u], records[start + 2u], records[start + 3u]);
}`;

export function getPrepareAuditEdgesWGSL(hasDirections: boolean, hasGroups: boolean): string {
  return `
  let recordStart = recordsOffset + index * 4u;
  records[recordStart] = NONE;
  records[recordStart + 1u] = NONE;
  records[recordStart + 2u] = 0u;
  records[recordStart + 3u] = NONE;
  invalidFlags[invalidFlagsOffset + index] = 0u;
  if (index >= frame[frameOffset + 1u]) { return; }

  let firstNode = fromNodes[fromNodesOffset + index];
  let secondNode = toNodes[toNodesOffset + index];
  let liveNodes = frame[frameOffset];
  let directionBits = ${hasDirections ? 'edgeDirections[edgeDirectionsOffset + index]' : '3u'};
  let lengthBits = edgeLengths[edgeLengthsOffset + index];
  let magnitude = lengthBits & 0x7fffffffu;
  let zeroLength = select(0u, ZERO_LENGTH, magnitude == 0u);
  let invalidLength = magnitude >= 0x7f800000u || ((lengthBits >> 31u) != 0u && magnitude != 0u);
  if (firstNode >= liveNodes || secondNode >= liveNodes || directionBits > DIRECTION_MASK || invalidLength) {
    records[recordStart + 2u] = INVALID_EDGE | zeroLength;
    invalidFlags[invalidFlagsOffset + index] = 1u;
    return;
  }

  let reversed = ((directionBits & 1u) << 1u) | (directionBits >> 1u);
  let directions = select(directionBits, reversed, firstNode > secondNode);
  records[recordStart] = min(firstNode, secondNode);
  records[recordStart + 1u] = max(firstNode, secondNode);
  records[recordStart + 2u] = directions | zeroLength;
  records[recordStart + 3u] = ${hasGroups ? 'edgeGroups[edgeGroupsOffset + index]' : 'NONE'};`;
}

/** Both u64 search bindings store low word first, as required by the shared binary search. */
export const AUDIT_SORTED_KEYS_WGSL = `
  let edge = readEdgeRecord(sortedRows[sortedRowsOffset + index]);
  let pairStart = pairKeysOffset + index * 2u;
  pairKeys[pairStart] = edge.y;
  pairKeys[pairStart + 1u] = edge.x;
  let equivalenceStart = equivalenceKeysOffset + index * 2u;
  equivalenceKeys[equivalenceStart] = edge.w;
  equivalenceKeys[equivalenceStart + 1u] = edge.z & DIRECTION_MASK;`;

export const AUDIT_EDGE_CLASSIFICATION_DECLARATIONS = `
${AUDIT_EDGE_RECORDS_WGSL}
${getBinarySearchWGSL('pairKeys', 'u64')}
${getBinarySearchWGSL('equivalenceKeys', 'u64')}
fn readEquivalenceKey(sortedRow: u32) -> vec2<u32> {
  let start = equivalenceKeysOffset + sortedRow * 2u;
  return vec2<u32>(equivalenceKeys[start + 1u], equivalenceKeys[start]);
}`;

export const AUDIT_EDGE_CLASSIFICATION_WGSL = `
  let sourceRow = sortedRows[sortedRowsOffset + index];
  let edge = readEdgeRecord(sourceRow);
  let evidenceStart = candidatesOffset + (NODE_COUNT + sourceRow) * 2u;
  var issues = select(0u, ${ISSUE.zeroLengthEdge}u, (edge.z & ZERO_LENGTH) != 0u);
  var related = NONE;
  var adjacent = NONE;
  if (edge.x == NONE) {
    issues |= select(0u, ${ISSUE.invalidEdge}u, (edge.z & INVALID_EDGE) != 0u);
  } else {
    let endpoints = edge.xy;
    let first = lowerBoundPairKeys(0u, EDGE_COUNT, endpoints);
    let after = upperBoundPairKeys(first, EDGE_COUNT, endpoints);
    let equivalence = readEquivalenceKey(index);
    let representative = lowerBoundEquivalenceKeys(first, after, equivalence);
    let known = edge.w != NONE;
    let duplicate = known && representative < index;
    if (duplicate) {
      issues |= ${ISSUE.duplicateEdge}u;
      related = sortedRows[sortedRowsOffset + representative];
    } else {
      let directions = equivalence.x;
      let firstDirection = lowerBoundEquivalenceKeys(first, after, vec2<u32>(directions, 0u));
      let afterDirection = upperBoundEquivalenceKeys(firstDirection, after, vec2<u32>(directions, NONE));
      let firstUnknown = lowerBoundEquivalenceKeys(firstDirection, afterDirection, vec2<u32>(directions, NONE));
      var distinct = firstDirection > first || afterDirection < after;
      var unresolved = afterDirection - firstDirection > 1u;
      if (known) {
        // Known keys precede unknown keys, so this representative is inside the known prefix.
        let distinctGroups = readEquivalenceKey(firstDirection).y != equivalence.y ||
          readEquivalenceKey(firstUnknown - 1u).y != equivalence.y;
        distinct = distinct || distinctGroups;
        unresolved = firstUnknown < afterDirection;
        if (edge.x == edge.y) {
          // A mask on an unknown ring has no common orientation with this ring.
          distinct = distinctGroups;
          for (var otherDirection = 0u; otherDirection <= DIRECTION_MASK; otherDirection++) {
            if (otherDirection == directions) { continue; }
            let otherFirst = lowerBoundEquivalenceKeys(first, after, vec2<u32>(otherDirection, 0u));
            let otherUnknown = lowerBoundEquivalenceKeys(otherFirst, after, vec2<u32>(otherDirection, NONE));
            distinct = distinct || otherFirst < otherUnknown;
            unresolved = unresolved ||
              (otherUnknown < after && readEquivalenceKey(otherUnknown).x == otherDirection);
          }
        }
      } else if (edge.x == edge.y) {
        distinct = false;
        unresolved = after - first > 1u;
      }
      if (distinct) { issues |= ${ISSUE.parallelEdge}u; }
      if (unresolved) { issues |= ${ISSUE.unresolvedEdgeMatch}u; }
      if (directions != 0u) { adjacent = edge.y; }
    }
  }
  candidates[evidenceStart] = issues;
  candidates[evidenceStart + 1u] = related;
  unresolvedFlags[unresolvedFlagsOffset + index] = u32((issues & ${ISSUE.unresolvedEdgeMatch}u) != 0u);
  neighbors[neighborsOffset + index] = adjacent;`;

export function getRegisterAuditDegreesWGSL(checkConnectivity: boolean): string {
  return `
  let edge = readEdgeRecord(index);
  let directionBits = edge.z & DIRECTION_MASK;
  let issues = candidates[candidatesOffset + (NODE_COUNT + index) * 2u];
  if (edge.x == NONE || (issues & ${ISSUE.duplicateEdge}u) != 0u) { return; }
  let first = degreeDataOffset + edge.x * 4u;
  let second = degreeDataOffset + edge.y * 4u;
  // Both physical incidences count, even on a closed link or a self-loop.
  atomicAdd(&degreeData[first], 1u);
  atomicAdd(&degreeData[second], 1u);
  if (directionBits == 0u) {
    atomicOr(&degreeData[first + 3u], CLOSED_INCIDENCE);
    atomicOr(&degreeData[second + 3u], CLOSED_INCIDENCE);
    return;
  }
  let forward = directionBits & 1u;
  let reverse = directionBits >> 1u;
  atomicAdd(&degreeData[first + 1u], reverse);
  atomicAdd(&degreeData[second + 1u], forward);
  atomicAdd(&degreeData[first + 2u], forward);
  atomicAdd(&degreeData[second + 2u], reverse);
  if (edge.x != edge.y) {
    // The node cap keeps neighbor XOR disjoint from the three high evidence bits.
    atomicXor(&degreeData[first + 3u], edge.y);
    atomicXor(&degreeData[second + 3u], edge.x);
    atomicOr(&degreeData[first + 3u], (reverse * NON_LOOP_INCOMING) | (forward * NON_LOOP_OUTGOING));
    atomicOr(&degreeData[second + 3u], (forward * NON_LOOP_INCOMING) | (reverse * NON_LOOP_OUTGOING));
    ${checkConnectivity ? 'atomicStore(&frame[frameOffset + 3u], 1u);' : ''}
  }`;
}

export function getClassifyAuditNodesWGSL(hasPreservedNodes: boolean): string {
  return `
  let evidenceStart = candidatesOffset + index * 2u;
  candidates[evidenceStart] = 0u;
  candidates[evidenceStart + 1u] = NONE;
  if (index >= frame[frameOffset]) { return; }

  let degreeStart = degreeDataOffset + index * 4u;
  let physicalDegree = degreeData[degreeStart];
  let incomingDegree = degreeData[degreeStart + 1u];
  let outgoingDegree = degreeData[degreeStart + 2u];
  let neighborEvidence = degreeData[degreeStart + 3u];
  let neighborXor = neighborEvidence & NEIGHBOR_XOR_MASK;
  let hasExternalArrival = (neighborEvidence & NON_LOOP_INCOMING) != 0u;
  let hasExternalDeparture = (neighborEvidence & NON_LOOP_OUTGOING) != 0u;
  let preserved = ${hasPreservedNodes ? 'preservedNodes[preservedNodesOffset + index] != 0u' : 'false'};
  let legalTerminus = preserved && physicalDegree == 1u;
  var issues = 0u;
  if (physicalDegree == 1u) {
    issues |= select(${ISSUE.dangle}u, ${ISSUE.legalTerminus}u, legalTerminus);
  }
  // With exactly two incidences, XOR is nonzero iff the two opposite endpoints differ.
  if (!preserved && physicalDegree == 2u && (neighborEvidence & CLOSED_INCIDENCE) == 0u && neighborXor != 0u &&
      incomingDegree == outgoingDegree && incomingDegree != 0u) {
    issues |= ${ISSUE.pseudoNode}u;
  }
  if (!legalTerminus && hasExternalArrival && !hasExternalDeparture) {
    issues |= ${ISSUE.oneWayDeadEnd}u;
  }
  if (!legalTerminus && hasExternalDeparture && !hasExternalArrival) {
    issues |= ${ISSUE.oneWaySource}u;
  }

  let component = parents[parentsOffset + index];
  if (incomingDegree == 0u && outgoingDegree == 0u) {
    issues |= ${ISSUE.island}u;
    candidates[evidenceStart + 1u] = index;
  } else if (convergence[convergenceOffset] != 0u && component != mainRoot[mainRootOffset]) {
    issues |= ${ISSUE.island}u;
    candidates[evidenceStart + 1u] = component;
  }
  candidates[evidenceStart] = issues;`;
}
