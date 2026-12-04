// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {
  CONFLATION_FEATURE_TAIL_WGSL,
  CONFLATION_MISSING_WGSL,
  CONFLATION_SCORE_WORDS,
  CONFLATION_STATION_MATH_WGSL
} from './network-conflation-kernels';
import {
  NETWORK_CONFLATION_PATH_STATE,
  NETWORK_CONFLATION_TOPOLOGY_LIMITS,
  TOPOLOGY_STATUS_FIELDS
} from './network-conflation-topology-parameters';

export const TOPOLOGY_STATION_WORDS = 5; // Orientation and two compensated projections.
const ORIENTED_SUMMARY_WORDS = 8; // Two coverage words and two three-word target stations.
export const TOPOLOGY_SUMMARY_WORDS = 3 + 2 * ORIENTED_SUMMARY_WORDS;
export const TOPOLOGY_OPTION_HEADER_WORDS = 4; // Length, two coverage words, singleton group tail.
export const TOPOLOGY_ROW_WORDS = 3; // Positive candidates, enumerated paths, loss flags.
export const TOPOLOGY_SELECTION_HEADER_WORDS = TOPOLOGY_STATUS_FIELDS.length + 2; // Work and anchor masks.

const STATUS_DECLARATIONS = TOPOLOGY_STATUS_FIELDS.map(
  (field, word) => `const ${field.toUpperCase()}_WORD: u32 = ${word}u;`
).join('\n');

const SUMMARY_DECLARATIONS = /* wgsl */ `
const SUMMARY_WORDS: u32 = ${TOPOLOGY_SUMMARY_WORDS}u;
const ORIENTED_SUMMARY_WORDS: u32 = ${ORIENTED_SUMMARY_WORDS}u;
const TAIL_WORD: u32 = 1u;
const EVIDENCE_LIMIT_WORD: u32 = 2u;
const FIRST_STATION_WORD: u32 = 2u;
const LAST_STATION_WORD: u32 = 5u;
fn summaryBase(targetEdge: u32, sourceEdge: u32) -> u32 {
  return summariesOffset + (targetEdge * SOURCE_EDGE_COUNT + sourceEdge) * SUMMARY_WORDS;
}
fn orientedSummaryBase(summary: u32, direction: u32) -> u32 {
  return summary + 3u + direction * ORIENTED_SUMMARY_WORDS;
}
`;

export function getTopologySummaryDeclarations(sourceCount: number, candidateCapacity: number) {
  return /* wgsl */ `
const SOURCE_EDGE_COUNT: u32 = ${sourceCount}u;
const CANDIDATE_CAPACITY: u32 = ${candidateCapacity}u;
const SCORE_WORDS: u32 = ${CONFLATION_SCORE_WORDS}u;
const STATION_WORDS: u32 = ${TOPOLOGY_STATION_WORDS}u;
const MAXIMUM_EVIDENCE_PAIR_COUNT: u32 = ${NETWORK_CONFLATION_TOPOLOGY_LIMITS.maximumEvidencePairCount}u;
${CONFLATION_FEATURE_TAIL_WGSL}
${CONFLATION_STATION_MATH_WGSL}
${getBinarySearchWGSL('sortedKeys')}
${SUMMARY_DECLARATIONS}
${TOPOLOGY_COVERAGE_DECLARATIONS}

struct OrientedCoverage {
  hasEvidence: bool,
  reversedOrder: bool,
  sourceRow: u32,
  upperProjection: vec2f,
  firstStation: vec3u,
  lastStation: vec3u,
  coverage: vec2f,
}

fn storeOrientedCoverage(base: u32, evidence: OrientedCoverage) {
  if (!evidence.hasEvidence || evidence.reversedOrder || !(evidence.coverage.x > 0.0)) { return; }
  summaries[base] = bitcast<u32>(evidence.coverage.x);
  summaries[base + 1u] = bitcast<u32>(evidence.coverage.y);
  summaries[base + FIRST_STATION_WORD] = evidence.firstStation.x;
  summaries[base + FIRST_STATION_WORD + 1u] = evidence.firstStation.y;
  summaries[base + FIRST_STATION_WORD + 2u] = evidence.firstStation.z;
  summaries[base + LAST_STATION_WORD] = evidence.lastStation.x;
  summaries[base + LAST_STATION_WORD + 1u] = evidence.lastStation.y;
  summaries[base + LAST_STATION_WORD + 2u] = evidence.lastStation.z;
}
`;
}

export const TOPOLOGY_SUMMARY_BODY = /* wgsl */ `
  let key = sortedKeys[sortedKeysOffset + index];
  if (!isFeaturePairTail(index, key)) { return; }
  let legacyCoverage = aggregates[aggregatesOffset + index * 3u];
  if (!(legacyCoverage > 0.0)) { return; }
  let destination = summaryBase(key >> 16u, key & 0xffffu);
  summaries[destination] = 1u;
  summaries[destination + TAIL_WORD] = index;
  let first = lowerBoundSortedKeys(0u, index, key);
  let pairCount = index - first + 1u;
  if (pairCount > MAXIMUM_EVIDENCE_PAIR_COUNT) {
    summaries[destination + EVIDENCE_LIMIT_WORD] = 1u;
    return;
  }

  // Target intervals arrive in target segment and ascending start-station order.
  var orientations: array<OrientedCoverage, 2>;
  for (var pair = 0u; pair < pairCount; pair++) {
    let original = sortedIndices[sortedIndicesOffset + first + pair];
    let pairBase = candidatePairsOffset + 2u * original;
    let targetRow = candidatePairs[pairBase];
    let sourceRow = candidatePairs[pairBase + 1u];
    let stationBase = stationEvidenceOffset + original * STATION_WORDS;
    let direction = stationEvidence[stationBase];
    var evidence = orientations[direction];
    if (evidence.reversedOrder) { continue; }

    let scoreBase = scoresOffset + original * SCORE_WORDS;
    let lower = vec2f(scores[scoreBase], scores[scoreBase + 1u]);
    let upper = vec2f(scores[scoreBase + 2u], scores[scoreBase + 3u]);
    let lowerProjection = vec2f(
      bitcast<f32>(stationEvidence[stationBase + 1u]), bitcast<f32>(stationEvidence[stationBase + 2u]));
    let upperProjection = vec2f(
      bitcast<f32>(stationEvidence[stationBase + 3u]), bitcast<f32>(stationEvidence[stationBase + 4u]));
    let lowerKey = orderedStation(lower);
    var unionUpper = upper;
    var contribution = stationSpan(lower, upper);
    if (evidence.hasEvidence) {
      let backwards = select(
        (sourceRow < evidence.sourceRow), (sourceRow > evidence.sourceRow), direction == 1u);
      if (backwards || (sourceRow == evidence.sourceRow && stationLess(lowerProjection, evidence.upperProjection))) {
        evidence.reversedOrder = true;
        orientations[direction] = evidence;
        continue;
      }
      if (evidence.lastStation.x == targetRow) {
        let precedingUpper = vec2f(fromOrderedFloat(evidence.lastStation.y), fromOrderedFloat(evidence.lastStation.z));
        if (stationLess(lower, precedingUpper)) {
          contribution = stationSpan(precedingUpper, upper);
        }
        if (stationLess(upper, precedingUpper)) { unionUpper = precedingUpper; }
      }
    } else {
      evidence.firstStation = vec3u(targetRow, lowerKey.x, lowerKey.y);
    }
    let upperKey = orderedStation(unionUpper);
    evidence.lastStation = vec3u(targetRow, upperKey.x, upperKey.y);
    evidence.sourceRow = sourceRow;
    evidence.upperProjection = upperProjection;
    evidence.hasEvidence = true;
    evidence.coverage = addPathCoverage(evidence.coverage, vec2f(contribution * scores[scoreBase + 9u], 0.0));
    orientations[direction] = evidence;
  }
  storeOrientedCoverage(orientedSummaryBase(destination, 0u), orientations[0u]);
  storeOrientedCoverage(orientedSummaryBase(destination, 1u), orientations[1u]);
`;

export function getTopologyPathDeclarations(
  sourceCount: number,
  targetCount: number,
  maximumPathEdgeCount: number
) {
  const limits = NETWORK_CONFLATION_TOPOLOGY_LIMITS;
  return /* wgsl */ `
${CONFLATION_MISSING_WGSL}
const SOURCE_EDGE_COUNT: u32 = ${sourceCount}u;
const TARGET_EDGE_COUNT: u32 = ${targetCount}u;
const MAXIMUM_PATH_EDGES: u32 = ${maximumPathEdgeCount}u;
const MAXIMUM_PATH_OPTIONS: u32 = ${limits.maximumPathOptionCount}u;
const MAXIMUM_PATH_ENUMERATION_ITERATIONS: u32 = ${limits.maximumPathEnumerationIterations}u;
const OPTION_HEADER_WORDS: u32 = ${TOPOLOGY_OPTION_HEADER_WORDS}u;
const OPTION_COVERAGE_HIGH_WORD: u32 = 1u;
const OPTION_COVERAGE_LOW_WORD: u32 = 2u;
const OPTION_TAIL_WORD: u32 = 3u;
const OPTION_WORDS: u32 = OPTION_HEADER_WORDS + MAXIMUM_PATH_EDGES;
const ROW_WORDS: u32 = ${TOPOLOGY_ROW_WORDS}u;
const PATH_STORAGE_LOSS: u32 = 1u;
const PATH_WORK_LIMIT: u32 = 2u;
const SCORING_LOSS: u32 = 4u;
const TRUNCATED_CANDIDATES: u32 = 8u;
const SELECTION_HEADER_WORDS: u32 = ${TOPOLOGY_SELECTION_HEADER_WORDS}u;
const WORK_MASK_WORD: u32 = SELECTION_HEADER_WORDS - 2u;
const ANCHOR_MASK_WORD: u32 = SELECTION_HEADER_WORDS - 1u;
const PATH_UNMATCHED: u32 = ${NETWORK_CONFLATION_PATH_STATE.unmatched}u;
const PATH_RESOLVED: u32 = ${NETWORK_CONFLATION_PATH_STATE.resolved}u;
const PATH_UNRESOLVED: u32 = ${NETWORK_CONFLATION_PATH_STATE.unresolved}u;
${STATUS_DECLARATIONS}
fn optionBase(targetEdge: u32, option: u32) -> u32 {
  return pathOptionsOffset + (targetEdge * MAXIMUM_PATH_OPTIONS + option) * OPTION_WORDS;
}
`;
}

export function getTopologyEdgeDeclarations(hasSourceEdges: boolean, hasTargetEdges: boolean) {
  return /* wgsl */ `
fn readSourceEdge(edge: u32) -> vec3u {
  ${
    hasSourceEdges
      ? `let base = sourceEdgesOffset + 3u * edge;
  return vec3u(sourceEdges[base], sourceEdges[base + 1u], sourceEdges[base + 2u]);`
      : 'return vec3u(NO_MATCH, NO_MATCH, 0u);'
  }
}
fn readTargetEdge(edge: u32) -> vec3u {
  ${
    hasTargetEdges
      ? `let base = targetEdgesOffset + 3u * edge;
  return vec3u(targetEdges[base], targetEdges[base + 1u], targetEdges[base + 2u]);`
      : 'return vec3u(NO_MATCH, NO_MATCH, 0u);'
  }
}
`;
}

const TOPOLOGY_COVERAGE_DECLARATIONS = /* wgsl */ `
${ADDITION_ROUNDING_ERROR_WGSL}
// A path sums at most four disjoint coverage groups, and a solution sums at most sixteen paths.
fn addPathCoverage(first: vec2f, second: vec2f) -> vec2f {
  let sum = first.x + second.x;
  let remainder = first.y + second.y + getAdditionRoundingError(first.x, second.x, sum);
  let high = sum + remainder;
  return vec2f(high, getAdditionRoundingError(sum, remainder, high));
}
`;

export const TOPOLOGY_ENUMERATE_DECLARATIONS = /* wgsl */ `
${SUMMARY_DECLARATIONS}
${TOPOLOGY_COVERAGE_DECLARATIONS}
fn precedesOnTarget(previous: u32, following: u32) -> bool {
  let last = previous + LAST_STATION_WORD;
  let first = following + FIRST_STATION_WORD;
  return summaries[last] < summaries[first] ||
    (summaries[last] == summaries[first] &&
      (summaries[last + 1u] < summaries[first + 1u] ||
        (summaries[last + 1u] == summaries[first + 1u] &&
          summaries[last + 2u] <= summaries[first + 2u])));
}
`;

/** One bounded depth-first walk per target; each accepted path is written by one invocation. */
export function getTopologyEnumerateBody(hasScoring: boolean): string {
  return /* wgsl */ `
  let rowBase = topologyRowsOffset + index * ROW_WORDS;
  let targetEdge = readTargetEdge(index);
  var loss = ${
    hasScoring
      ? `select(0u, SCORING_LOSS, featureUnresolved[featureUnresolvedOffset + index] != 0u) |
    select(0u, TRUNCATED_CANDIDATES, truncatedFeatures[truncatedFeaturesOffset + index] != 0u)`
      : '0u'
  };
  var candidateCount = 0u;
  for (var sourceEdge = 0u; sourceEdge < SOURCE_EDGE_COUNT; sourceEdge++) {
    let summary = summaryBase(index, sourceEdge);
    candidateCount += summaries[summary];
    if (summaries[summary + EVIDENCE_LIMIT_WORD] != 0u) { loss |= PATH_WORK_LIMIT; }
  }
  topologyRows[rowBase] = candidateCount;
  topologyRows[rowBase + 1u] = 0u;
  topologyRows[rowBase + 2u] = loss;
  if (candidateCount == 0u || targetEdge.z == 0u || targetEdge.z > 3u) { return; }
  let closesAtStart = targetEdge.x == targetEdge.y;
  var pathCount = 0u;
  var depth = 0u;
  var nextEdge: array<u32, MAXIMUM_PATH_EDGES + 1u>;
  var pathEdges: array<u32, MAXIMUM_PATH_EDGES>;
  var pathNodes: array<u32, MAXIMUM_PATH_EDGES + 1u>;
  var coverageAtDepth: array<vec2f, MAXIMUM_PATH_EDGES + 1u>;
  nextEdge[0u] = 0u;
  coverageAtDepth[0u] = vec2f(0.0);
  for (var iteration = 0u; iteration < MAXIMUM_PATH_ENUMERATION_ITERATIONS; iteration++) {
    let directed = nextEdge[depth];
    if (directed == 2u * SOURCE_EDGE_COUNT) {
      if (depth == 0u) { return; }
      depth--;
      continue;
    }
    nextEdge[depth]++;
    let sourceRow = directed >> 1u;
    let direction = directed & 1u;
    let group = summaryBase(index, sourceRow);
    let summary = orientedSummaryBase(group, direction);
    let coverage = vec2f(bitcast<f32>(summaries[summary]), bitcast<f32>(summaries[summary + 1u]));
    if (!(coverage.x > 0.0)) { continue; }
    let sourceEdge = readSourceEdge(sourceRow);
    let reverse = direction == 1u;
    let allowed = select(sourceEdge.z, ((sourceEdge.z & 1u) << 1u) | ((sourceEdge.z & 2u) >> 1u), reverse);
    if ((allowed & targetEdge.z) != targetEdge.z) { continue; }
    let startNode = select(sourceEdge.x, sourceEdge.y, reverse);
    let endNode = select(sourceEdge.y, sourceEdge.x, reverse);
    if (depth == 0u) {
      pathNodes[0u] = startNode;
    } else {
      if (pathNodes[depth] != startNode) { continue; }
      let previous = pathEdges[depth - 1u];
      let previousSummary = orientedSummaryBase(summaryBase(index, previous >> 1u), previous & 1u);
      if (!precedesOnTarget(previousSummary, summary)) { continue; }
    }
    let closesPath = endNode == pathNodes[0u];
    if (closesPath && !closesAtStart) { continue; }
    var repeatsEdgeOrJunction = false;
    // The start junction may close a loop. Every source edge is used once, in either direction.
    for (var prefixEdge = 0u; prefixEdge < depth; prefixEdge++) {
      if ((pathEdges[prefixEdge] >> 1u) == sourceRow || pathNodes[prefixEdge + 1u] == endNode) {
        repeatsEdgeOrJunction = true;
        break;
      }
    }
    if (repeatsEdgeOrJunction) { continue; }
    if (depth == MAXIMUM_PATH_EDGES) {
      topologyRows[rowBase + 2u] |= PATH_STORAGE_LOSS;
      continue;
    }

    let length = depth + 1u;
    pathEdges[depth] = directed;
    pathNodes[length] = endNode;
    let pathCoverage = addPathCoverage(coverageAtDepth[depth], coverage);
    coverageAtDepth[length] = pathCoverage;
    if (closesPath == closesAtStart) {
      if (pathCount == MAXIMUM_PATH_OPTIONS) {
        topologyRows[rowBase + 2u] |= PATH_STORAGE_LOSS;
        return;
      }
      let destination = optionBase(index, pathCount);
      pathOptions[destination] = length;
      pathOptions[destination + OPTION_COVERAGE_HIGH_WORD] = bitcast<u32>(pathCoverage.x);
      pathOptions[destination + OPTION_COVERAGE_LOW_WORD] = bitcast<u32>(pathCoverage.y);
      pathOptions[destination + OPTION_TAIL_WORD] = select(NO_MATCH, summaries[group + TAIL_WORD], length == 1u);
      for (var station = 0u; station < length; station++) {
        pathOptions[destination + OPTION_HEADER_WORDS + station] = pathEdges[station];
      }
      pathCount++;
      topologyRows[rowBase + 1u] = pathCount;
    }
    // A unique corridor owner is an anchor. A closed loop cannot be extended.
    if (candidateCount > 1u && !closesPath) {
      depth = length;
      nextEdge[depth] = 0u;
    }
  }
  topologyRows[rowBase + 2u] |= PATH_WORK_LIMIT;
`;
}

export const TOPOLOGY_SOLVE_DECLARATIONS = /* wgsl */ `
${TOPOLOGY_COVERAGE_DECLARATIONS}
fn validEdgeTopology(edge: vec3u) -> bool {
  return edge.x != NO_MATCH && edge.y != NO_MATCH && edge.z <= 3u;
}
fn pathJunction(base: u32, length: u32, station: u32) -> u32 {
  let directed = pathOptions[base + OPTION_HEADER_WORDS + min(station, length - 1u)];
  let edge = readSourceEdge(directed >> 1u);
  let endpoint = (directed & 1u) ^ select(0u, 1u, station == length);
  return edge[endpoint];
}
fn compatiblePaths(firstTarget: u32, firstBase: u32, secondTarget: u32, secondBase: u32) -> bool {
  let firstLength = pathOptions[firstBase];
  let secondLength = pathOptions[secondBase];
  let firstEdge = readTargetEdge(firstTarget);
  let secondEdge = readTargetEdge(secondTarget);
  for (var firstStation = 0u; firstStation <= firstLength; firstStation++) {
    let firstNode = pathJunction(firstBase, firstLength, firstStation);
    let firstIsEndpoint = firstStation == 0u || firstStation == firstLength;
    let firstTargetNode = firstEdge[select(0u, 1u, firstStation == firstLength)];
    for (var secondStation = 0u; secondStation <= secondLength; secondStation++) {
      if (firstStation < firstLength && secondStation < secondLength) {
        let firstRow = pathOptions[firstBase + OPTION_HEADER_WORDS + firstStation] >> 1u;
        let secondRow = pathOptions[secondBase + OPTION_HEADER_WORDS + secondStation] >> 1u;
        if (firstRow == secondRow) { return false; }
      }
      let secondNode = pathJunction(secondBase, secondLength, secondStation);
      let secondIsEndpoint = secondStation == 0u || secondStation == secondLength;
      let secondTargetNode = secondEdge[select(0u, 1u, secondStation == secondLength)];
      let mustMeet = firstIsEndpoint && secondIsEndpoint && firstTargetNode == secondTargetNode;
      if ((firstNode == secondNode) != mustMeet) { return false; }
    }
  }
  return true;
}
`;

/** Serial reference search over the bounded set of participating target edges. */
export const TOPOLOGY_SOLVE_BODY = /* wgsl */ `
  let destination = selectionOffset + SELECTION_HEADER_WORDS;
  var participating: array<u32, ${NETWORK_CONFLATION_TOPOLOGY_LIMITS.maximumTargetEdgeCount}>;
  var participatingCount = 0u;
  var invalid = 0u;
  var storageLoss = false;
  var workLimit = false;
  let geometryInvalidFrame = geometryInvalid[geometryInvalidOffset] != 0u;
  var inputLoss = geometryInvalidFrame || geometryOverflow[geometryOverflowOffset] != 0u;
  var workMask = 0u;
  var anchorMask = 0u;
  for (var sourceRow = 0u; sourceRow < SOURCE_EDGE_COUNT; sourceRow++) {
    if (!validEdgeTopology(readSourceEdge(sourceRow))) { invalid++; }
  }
  for (var targetRow = 0u; targetRow < TARGET_EDGE_COUNT; targetRow++) {
    selection[destination + targetRow] = NO_MATCH;
    let targetEdge = readTargetEdge(targetRow);
    if (!validEdgeTopology(targetEdge)) { invalid++; }
    let base = topologyRowsOffset + targetRow * ROW_WORDS;
    let candidateCount = topologyRows[base];
    let loss = topologyRows[base + 2u];
    let rowBit = 1u << targetRow;
    if (candidateCount == 1u && !geometryInvalidFrame && (loss & (SCORING_LOSS | TRUNCATED_CANDIDATES)) == 0u) {
      anchorMask |= rowBit;
    }
    if (targetEdge.z == 0u) { continue; }
    if (candidateCount > 0u || loss != 0u) { workMask |= rowBit; }
    inputLoss = inputLoss || (loss & (SCORING_LOSS | TRUNCATED_CANDIDATES)) != 0u;
    storageLoss = storageLoss || (loss & PATH_STORAGE_LOSS) != 0u;
    workLimit = workLimit || (loss & PATH_WORK_LIMIT) != 0u;
    if (topologyRows[base + 1u] == 0u) { continue; }
    participating[participatingCount] = targetRow;
    participatingCount++;
  }

  var iterationCount = 0u;
  var searchExhausted = false;
  var searchFinished = false;
  if (!inputLoss && invalid == 0u) {
    if (participatingCount == 0u) {
      searchFinished = true;
    } else {
      var nextOption: array<u32, ${NETWORK_CONFLATION_TOPOLOGY_LIMITS.maximumTargetEdgeCount}>;
      var chosenOption: array<u32, ${NETWORK_CONFLATION_TOPOLOGY_LIMITS.maximumTargetEdgeCount}>;
      var matchedAtDepth: array<u32, ${NETWORK_CONFLATION_TOPOLOGY_LIMITS.maximumTargetEdgeCount}>;
      var coverageAtDepth: array<vec2f, ${NETWORK_CONFLATION_TOPOLOGY_LIMITS.maximumTargetEdgeCount}>;
      var bestMatched = 0u;
      var bestScore = vec2f(0.0);
      var depth = 0u;
      nextOption[0u] = 0u;
      matchedAtDepth[0u] = 0u;
      coverageAtDepth[0u] = vec2f(0.0);
      for (var iteration = 0u; iteration < MAXIMUM_ITERATIONS; iteration++) {
        iterationCount++;
        let targetRow = participating[depth];
        let option = nextOption[depth];
        let optionCount = topologyRows[topologyRowsOffset + targetRow * ROW_WORDS + 1u];
        if (option > optionCount) {
          if (depth == 0u) { searchFinished = true; break; }
          depth--;
          continue;
        }
        nextOption[depth]++;
        let matched = option < optionCount;
        let matchCount = matchedAtDepth[depth] + select(0u, 1u, matched);
        if (matchCount + participatingCount - depth - 1u < bestMatched) { continue; }
        var score = coverageAtDepth[depth];
        chosenOption[depth] = NO_MATCH;
        if (matched) {
          let base = optionBase(targetRow, option);
          var compatible = true;
          for (var earlier = 0u; earlier < depth; earlier++) {
            if (chosenOption[earlier] == NO_MATCH) { continue; }
            let otherRow = participating[earlier];
            if (!compatiblePaths(targetRow, base, otherRow, optionBase(otherRow, chosenOption[earlier]))) {
              compatible = false;
              break;
            }
          }
          if (!compatible) { continue; }
          chosenOption[depth] = option;
          score = addPathCoverage(score, vec2f(
            bitcast<f32>(pathOptions[base + OPTION_COVERAGE_HIGH_WORD]),
            bitcast<f32>(pathOptions[base + OPTION_COVERAGE_LOW_WORD])
          ));
        }
        if (depth + 1u == participatingCount) {
          let greaterScore = score.x > bestScore.x || (score.x == bestScore.x && score.y > bestScore.y);
          if (matchCount > bestMatched || (matchCount == bestMatched && greaterScore)) {
            bestMatched = matchCount;
            bestScore = score;
            // Equal results keep the first assignment in target and directed source row order.
            for (var row = 0u; row < participatingCount; row++) {
              selection[destination + participating[row]] = chosenOption[row];
            }
          }
        } else {
          depth++;
          nextOption[depth] = 0u;
          matchedAtDepth[depth] = matchCount;
          coverageAtDepth[depth] = score;
        }
      }
      searchExhausted = !searchFinished;
    }
  }
  let complete = searchFinished && !storageLoss && !workLimit;
  if (geometryInvalidFrame || invalid != 0u) { workMask = (1u << TARGET_EDGE_COUNT) - 1u; }
  selection[selectionOffset + COMPLETE_WORD] = select(0u, 1u, complete);
  selection[selectionOffset + UNRESOLVEDCOUNT_WORD] = select(countOneBits(workMask), 0u, complete);
  selection[selectionOffset + INVALIDCOUNT_WORD] = invalid;
  selection[selectionOffset + CANDIDATEOVERFLOW_WORD] = select(0u, 1u, storageLoss);
  selection[selectionOffset + ITERATIONCOUNT_WORD] = iterationCount;
  selection[selectionOffset + ITERATIONLIMITREACHED_WORD] = select(0u, 1u, workLimit || searchExhausted);
  selection[selectionOffset + CONVERGED_WORD] = select(0u, 1u, complete);
  selection[selectionOffset + WORK_MASK_WORD] = workMask;
  selection[selectionOffset + ANCHOR_MASK_WORD] = anchorMask;
`;

export function getTopologyPublishBody(hasWinners: boolean): string {
  return /* wgsl */ `
  let option = selection[selectionOffset + SELECTION_HEADER_WORDS + index];
  let complete = selection[selectionOffset + COMPLETE_WORD] != 0u;
  let rowBit = 1u << index;
  let work = (selection[selectionOffset + WORK_MASK_WORD] & rowBit) != 0u;
  var state = PATH_UNMATCHED;
  if (!complete && work) {
    state = PATH_UNRESOLVED;
  } else if (option != NO_MATCH) {
    state = PATH_RESOLVED;
  }
  var length = 0u;
  var base = 0u;
  if (option != NO_MATCH) {
    base = optionBase(index, option);
    length = pathOptions[base];
  }
  pathState[pathStateOffset + index] = state;
  edgeCount[edgeCountOffset + index] = length;
  ${
    hasWinners
      ? `
  if (state == PATH_RESOLVED && length == 1u) {
    winningRow[winningRowOffset + index] = pathOptions[base + OPTION_TAIL_WORD];
  } else if (state == PATH_RESOLVED ||
      (selection[selectionOffset + ANCHOR_MASK_WORD] & rowBit) == 0u) {
    winningRow[winningRowOffset + index] = NO_MATCH;
  }`
      : ''
  }
  for (var station = 0u; station < MAXIMUM_PATH_EDGES; station++) {
    var row = NO_MATCH;
    var direction = NO_MATCH;
    if (station < length) {
      let directed = pathOptions[base + OPTION_HEADER_WORDS + station];
      row = directed >> 1u;
      direction = directed & 1u;
    }
    let destination = index * MAXIMUM_PATH_EDGES + station;
    sourceEdgeRows[sourceEdgeRowsOffset + destination] = row;
    sourceEdgeDirections[sourceEdgeDirectionsOffset + destination] = direction;
  }
`;
}
