// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {NEAREST_COMMON_WGSL} from '../spatial-join/nearest-wgsl';
import {POINT_CLOUD_SECTION_OPERATION} from './pointcloud-section-kernels';

/** Four words per candidate, as written by getSpatialJoinProbeNodes with packedCandidates. */
export const SECTION_CANDIDATE_WORD_COUNT = 4;

const SECTION_PROJECTION_WGSL = /* wgsl */ `
struct SectionSegment { start: vec2f, end: vec2f }

fn sectionSegment(segmentRow: u32) -> SectionSegment {
  let first = alignmentOffset + segmentRow * 2u;
  return SectionSegment(
    vec2f(alignment[first], alignment[first + 1u]),
    vec2f(alignment[first + 2u], alignment[first + 3u]));
}

fn sectionCoordinateScale(edge: SectionSegment) -> f32 {
  let magnitude = max(abs(edge.start), abs(edge.end));
  return max(magnitude.x, magnitude.y);
}

// Coordinates are exact integers in units of 2^-149. With |XY| <= 2^40, each coordinate
// difference is <= 2^190 in those units. A dot product or determinant is <= 2^381.
// Comparing two fractions by cross multiplication needs at most 1144 bits, within the
// shared 36-word SpatialInteger.
fn sectionDistanceOrder(point: vec2f, first: SectionSegment, second: SectionSegment) -> i32 {
  let firstDistance = exactPointSegmentSquaredDistance(point, first.start, first.end);
  let secondDistance = exactPointSegmentSquaredDistance(point, second.start, second.end);
  return spatialCompareMagnitude(
    spatialMultiply(firstDistance.numerator, secondDistance.denominator),
    spatialMultiply(secondDistance.numerator, firstDistance.denominator));
}

fn sectionProjection(point: vec2f, edge: SectionSegment, segmentRow: u32) -> vec2f {
  let direction = getPlanarDistanceVector(edge.end, edge.start);
  let lengthValue = getPlanarDistanceVectorLength(direction);
  let distanceFromStart = nearestPointSegmentProjection(point, edge.start, edge.end, direction);
  let reverseDirection = getPlanarDistanceVector(edge.start, edge.end);
  let distanceFromEnd = nearestPointSegmentProjection(point, edge.end, edge.start, reverseDirection);
  var chainage = vertexMeasures[vertexMeasuresOffset + segmentRow];
  var magnitude = 0.0;
  if (lengthValue.significand == 0.0) {
    return vec2f(chainage, 0.0);
  }
  if (all(point == edge.start) || distanceFromStart.significand <= 0.0) {
    magnitude = convertPlanarDistanceValue(getPlanarDistanceVectorLength(getPlanarDistanceVector(point, edge.start)));
  } else if (all(point == edge.end) || distanceFromEnd.significand <= 0.0) {
    chainage = vertexMeasures[vertexMeasuresOffset + segmentRow + 1u];
    magnitude = convertPlanarDistanceValue(getPlanarDistanceVectorLength(getPlanarDistanceVector(point, edge.end)));
  } else {
    chainage += convertPlanarDistanceValue(getPlanarDistanceValue(
      distanceFromStart.significand / lengthValue.significand, distanceFromStart.exponent - lengthValue.exponent));
    let determinant = nearestPointSegmentCross(point, edge.start, edge.end, getPlanarDistanceVector(point, edge.start), direction);
    magnitude = convertPlanarDistanceValue(getPlanarDistanceValue(
      abs(determinant.significand) / lengthValue.significand, determinant.exponent - lengthValue.exponent));
  }
  var side = orientSign(edge.start, edge.end, point);
  if (side == 2i) {
    side = spatialSign(spatialCross(
      spatialSubtract(spatialInteger(edge.end.x), spatialInteger(edge.start.x)),
      spatialSubtract(spatialInteger(edge.end.y), spatialInteger(edge.start.y)),
      spatialSubtract(spatialInteger(point.x), spatialInteger(edge.start.x)),
      spatialSubtract(spatialInteger(point.y), spatialInteger(edge.start.y))));
  }
  return vec2f(chainage, select(0.0, f32(side) * magnitude, side != 0i));
}
`;

/** Selects a segment within each point's counted BVH candidate span and writes its section values. */
export function createSectionProjectionNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  input: {
    alignment: GraphDataView<'float32x2'>;
    vertexMeasures: GraphDataView<'float32'>;
    radius: GraphDataView<'float32'>;
    candidates: GraphDataView<'uint32x2'>;
    candidateCapacity: number;
    candidateCounts: GraphDataView<'uint32'>;
    candidateOffsets: GraphDataView<'uint32'>;
    flags: GraphDataView<'uint32'>;
    profile: GraphDataView<'float32x2'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-project`,
    operation: POINT_CLOUD_SECTION_OPERATION,
    variant: 'project',
    invocationCount: input.flags.length,
    bindings: [
      getWGSLKernelBinding('alignment', input.alignment),
      getWGSLKernelBinding('vertexMeasures', input.vertexMeasures),
      getWGSLKernelBinding('radius', input.radius),
      getWGSLKernelBinding('candidates', input.candidates),
      getWGSLKernelBinding('candidateCounts', input.candidateCounts),
      getWGSLKernelBinding('candidateOffsets', input.candidateOffsets),
      getWGSLKernelBinding('flags', input.flags, 'read_write'),
      getWGSLKernelBinding('profile', input.profile, 'read_write')
    ],
    declarations: /* wgsl */ `
${NEAREST_COMMON_WGSL}
const CANDIDATE_CAPACITY: u32 = ${input.candidateCapacity}u;
const CANDIDATE_WORD_COUNT: u32 = ${SECTION_CANDIDATE_WORD_COUNT}u;
// Each of the two rounded distances gets the same coordinate-scale envelope as the shared
// radius test. Compare exactly within their combined envelope.
const DISTANCE_ORDER_ERROR: f32 = 0x1p-17f;
${SECTION_PROJECTION_WGSL}`,
    body: /* wgsl */ `flags[flagsOffset + index] = 0u;
  let halfWidth = radius[radiusOffset];
  let firstSlot = min(candidateOffsets[candidateOffsetsOffset + index], CANDIDATE_CAPACITY);
  let slotCount = min(candidateCounts[candidateCountsOffset + index], CANDIDATE_CAPACITY - firstSlot);
  if (halfWidth < 0.0 || slotCount == 0u) { return; }
  let firstBase = candidatesOffset + CANDIDATE_WORD_COUNT * firstSlot;
  let point = vec2f(bitcast<f32>(candidates[firstBase + 2u]), bitcast<f32>(candidates[firstBase + 3u]));
  let pointScale = max(abs(point.x), abs(point.y));
  var bestRow = NO_SEGMENT;
  var bestEdge: SectionSegment;
  var bestDistance = FLOAT32_MAXIMUM;
  // Indexed neighborhood: at most alignment.length - 1 candidates and only the retained span.
  for (var localSlot = 0u; localSlot < slotCount; localSlot++) {
    let candidateBase = candidatesOffset + CANDIDATE_WORD_COUNT * (firstSlot + localSlot);
    let segmentRow = candidates[candidateBase + 1u];
    let edge = sectionSegment(segmentRow);
    if (!pointWithinSegmentDistance(point, edge.start, edge.end, halfWidth)) { continue; }
    let distance = decodeNearestDistance(pointSegmentDistanceSq(point, edge.start, edge.end));
    if (bestRow != NO_SEGMENT) {
      let coordinateScale = max(pointScale, max(sectionCoordinateScale(edge), sectionCoordinateScale(bestEdge)));
      var order = select(1i, -1i, distance < bestDistance);
      if (abs(distance - bestDistance) <= coordinateScale * DISTANCE_ORDER_ERROR) {
        order = sectionDistanceOrder(point, edge, bestEdge);
      }
      if (order > 0i || (order == 0i && segmentRow >= bestRow)) { continue; }
    }
    bestRow = segmentRow;
    bestEdge = edge;
    bestDistance = distance;
  }
  if (bestRow == NO_SEGMENT) { return; }
  let result = sectionProjection(point, bestEdge, bestRow);
  let profileRow = profileOffset + 2u * index;
  profile[profileRow] = result.x;
  profile[profileRow + 1u] = result.y;
  flags[flagsOffset + index] = 1u;`
  });
}
