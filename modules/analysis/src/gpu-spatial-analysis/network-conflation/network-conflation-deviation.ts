// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {fp64arithmetic} from '@luma.gl/shaders';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  CONFLATION_MISSING_WGSL,
  CONFLATION_SCORE_WORDS,
  CONFLATION_STATION_MATH_WGSL
} from './network-conflation-kernels';
import {NETWORK_CONFLATION_OPERATION} from './network-conflation-parameters';

// Bound the local lower-envelope work of one invocation. Length and assignment still have
// their full candidate capacity when a winning target segment exceeds this diagnostic limit.
export const MAXIMUM_DEVIATION_NEIGHBOUR_COUNT = 32;

type DeviationViews = {
  id: string;
  sortedKeys: GraphDataView<'uint32'>;
  sortedIndices: GraphDataView<'uint32'>;
  /** Lexicographic 64-bit keys with target segment row low and feature-pair key high. */
  orderedSegments: GraphDataView<'uint32x2'>;
  upperEnds: GraphDataView<'uint32x2'>;
  scores: GraphDataView<'float32'>;
  winningRow: GraphDataView<'uint32'>;
  maximumDeviations: GraphDataView<'uint32'>;
  featureUnresolved: GraphDataView<'uint32'>;
};

/**
 * On a target segment, the distance to each accepted projection is the absolute value of
 * an affine function on its clipped interval. The maximum of the lower envelope occurs
 * at an interval boundary (possibly as a one-sided limit), or at an equality crossing.
 * Each accepted winning pair supplies its boundaries and its crossings with its neighbours.
 */
export function createConflationDeviationNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  views: DeviationViews
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${views.id}-nearest-deviation`,
    operation: NETWORK_CONFLATION_OPERATION,
    variant: 'nearest-deviation',
    invocationCount: views.sortedKeys.length,
    bindings: [
      getWGSLKernelBinding('sortedKeys', views.sortedKeys),
      getWGSLKernelBinding('sortedIndices', views.sortedIndices),
      getWGSLKernelBinding('orderedSegments', views.orderedSegments),
      getWGSLKernelBinding('scores', views.scores),
      getWGSLKernelBinding('upperEnds', views.upperEnds),
      getWGSLKernelBinding('winningRow', views.winningRow),
      getWGSLKernelBinding('maximumDeviations', views.maximumDeviations, 'atomic'),
      getWGSLKernelBinding('featureUnresolved', views.featureUnresolved, 'atomic')
    ],
    modules: [fp64arithmetic],
    declarations: /* wgsl */ `
${CONFLATION_MISSING_WGSL}
${CONFLATION_STATION_MATH_WGSL}
${getBinarySearchWGSL('orderedSegments', 'u64')}
${getBinarySearchWGSL('upperEnds', 'u64')}
const SCORE_WORDS: u32 = ${CONFLATION_SCORE_WORDS}u;
const MAXIMUM_DEVIATION_NEIGHBOUR_COUNT: u32 = ${MAXIMUM_DEVIATION_NEIGHBOUR_COUNT}u;
const CANDIDATE_CAPACITY: u32 = ${views.sortedKeys.length}u;

struct DistanceInterval {
  lower: vec2f,
  upper: vec2f,
  distances: vec2f,
}

fn getDistanceInterval(row: u32) -> DistanceInterval {
  let base = scoresOffset + sortedIndices[sortedIndicesOffset + row] * SCORE_WORDS;
  return DistanceInterval(vec2f(scores[base], scores[base + 1u]),
    vec2f(scores[base + 2u], scores[base + 3u]), vec2f(scores[base + 6u], scores[base + 7u]));
}

fn signedDistance(interval: DistanceInterval, station: vec2f) -> f32 {
  if (interval.distances.x == interval.distances.y) { return interval.distances.x; }
  let before = stationSpan(interval.lower, station);
  let after = stationSpan(station, interval.upper);
  let width = before + after;
  if (width == 0.0) { return interval.distances.x; }
  if (before <= after) {
    return mix(interval.distances.x, interval.distances.y, before / width);
  }
  return mix(interval.distances.y, interval.distances.x, after / width);
}

fn nearestDistance(groupStart: u32, groupCount: u32, station: vec2f, side: i32) -> f32 {
  var nearest = 3.4028234e38;
  // contract-allow: bounded neighbourhood, MAXIMUM_DEVIATION_NEIGHBOUR_COUNT = 32 checked before this walk.
  for (var neighbour = 0u; neighbour < MAXIMUM_DEVIATION_NEIGHBOUR_COUNT; neighbour++) {
    if (neighbour >= groupCount) { break; }
    let interval = getDistanceInterval(groupStart + neighbour);
    if (stationLess(station, interval.lower) || stationLess(interval.upper, station)) { continue; }
    if (side > 0 && !stationLess(station, interval.upper)) { continue; }
    if (side < 0 && !stationLess(interval.lower, station)) { continue; }
    nearest = min(nearest, abs(signedDistance(interval, station)));
  }
  return nearest;
}

fn crossingDeviation(
  lower: vec2f, upper: vec2f, firstDelta: f32, secondDelta: f32, groupStart: u32, groupCount: u32
) -> f32 {
  if (!((firstDelta < 0.0 && secondDelta > 0.0) ||
        (firstDelta > 0.0 && secondDelta < 0.0))) { return 0.0; }
  let fraction = abs(firstDelta) / (abs(firstDelta) + abs(secondDelta));
  let crossing = interpolateStation(lower, upper, vec2f(fraction, 0.0));
  return nearestDistance(groupStart, groupCount, crossing, 0);
}
`,
    body: /* wgsl */ `
  let key = sortedKeys[sortedKeysOffset + index];
  if (key == NO_MATCH) { return; }
  let targetFeature = key >> 16u;
  let winner = winningRow[winningRowOffset + targetFeature];
  if (winner == NO_MATCH || key != sortedKeys[sortedKeysOffset + winner]) { return; }
  let own = getDistanceInterval(index);
  // A zero-distance interval contributes zero on its inward sides. Any nonzero interval
  // spanning one of its boundaries samples the outward side in the loop below.
  if (all(own.distances == vec2f(0.0))) { return; }
  let groupKey = vec2u(key, orderedSegments[orderedSegmentsOffset + 2u * index]);
  let first = lowerBoundOrderedSegments(0u, index, groupKey);
  let last = upperBoundOrderedSegments(index + 1u, CANDIDATE_CAPACITY, groupKey);
  // Earlier rows with prefix ends at or left of own.lower cannot affect any
  // interior or one-sided sample. Later rows starting at own.upper behave likewise.
  let groupStart = upperBoundUpperEnds(first, index + 1u, orderedStation(own.lower));
  let groupEnd = min(last, groupStart + MAXIMUM_DEVIATION_NEIGHBOUR_COUNT);
  let groupCount = groupEnd - groupStart;
  let outputRow = maximumDeviationsOffset + targetFeature;
  if (groupEnd < last && stationLess(getDistanceInterval(groupEnd).lower, own.upper)) {
    atomicMax(&maximumDeviations[outputRow], MISSING_FLOAT_BITS);
    atomicStore(&featureUnresolved[featureUnresolvedOffset + targetFeature], 1u);
    return;
  }

  var deviation = max(nearestDistance(groupStart, groupCount, own.lower, 1),
    nearestDistance(groupStart, groupCount, own.upper, -1));
  if (groupCount > 1u) {
    // contract-allow: bounded neighbourhood, MAXIMUM_DEVIATION_NEIGHBOUR_COUNT = 32 checked before this walk.
    for (var neighbour = 0u; neighbour < MAXIMUM_DEVIATION_NEIGHBOUR_COUNT; neighbour++) {
      let otherRow = groupStart + neighbour;
      if (otherRow >= groupEnd) { break; }
      if (otherRow == index) { continue; }
      let other = getDistanceInterval(otherRow);
      if (!stationLess(other.lower, own.upper)) { break; }
      // A boundary inside own has coverage even on the side where other is inactive.
      // The inside limit belongs to other's invocation and is zero for a zero-distance interval.
      if (stationLess(own.lower, other.lower)) {
        deviation = max(deviation, nearestDistance(groupStart, groupCount, other.lower, -1));
      }
      if (stationLess(own.lower, other.upper) && stationLess(other.upper, own.upper)) {
        deviation = max(deviation, nearestDistance(groupStart, groupCount, other.upper, 1));
      }
      // Visit each pair of intervals only once for crossings.
      if (otherRow > index) { continue; }
      let lower = select(own.lower, other.lower, stationLess(own.lower, other.lower));
      let upper = select(own.upper, other.upper, stationLess(other.upper, own.upper));
      if (!stationLess(lower, upper)) { continue; }
      let first = vec2f(signedDistance(own, lower), signedDistance(own, upper));
      let second = vec2f(signedDistance(other, lower), signedDistance(other, upper));
      let difference = first - second;
      let reflection = first + second;
      deviation = max(deviation, crossingDeviation(lower, upper, difference.x, difference.y, groupStart, groupCount));
      deviation = max(deviation, crossingDeviation(lower, upper, reflection.x, reflection.y, groupStart, groupCount));
    }
  }
  atomicMax(&maximumDeviations[outputRow], bitcast<u32>(deviation));`
  });
}
