// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  EXACT_ORIENTATION_MAGNITUDE_WGSL,
  EXACT_ORIENTATION_WGSL
} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  GPU_MESH_MEASURES_MAXIMUM_ABSOLUTE_COORDINATE,
  GPU_MESH_MEASURES_MINIMUM_NORMAL_SCALE,
  GPU_MESH_MEASURES_MINIMUM_VOLUME_PRODUCT_EXPONENT
} from './mesh-measures-parameters';

// meshState is [live vertex count, live face count, upstream loss].
export const MESH_MEASURES_STATE_WGSL = /* wgsl */ `
const LIVE_VERTEX_COUNT: u32 = 0u;
const LIVE_FACE_COUNT: u32 = 1u;
const INPUT_INCOMPLETE: u32 = 2u;
`;

export const MESH_MEASURES_READ_FACE_WGSL = /* wgsl */ `
fn readTriangle(face: u32) -> vec3<u32> {
  let word = trianglesOffset + 3u * face;
  return vec3<u32>(triangles[word], triangles[word + 1u], triangles[word + 2u]);
}
fn readPosition(vertex: u32) -> vec3<f32> {
  let word = positionsOffset + 3u * vertex;
  return vec3<f32>(positions[word], positions[word + 1u], positions[word + 2u]);
}
`;

export const MESH_MEASURES_FACE_DECLARATIONS_WGSL = /* wgsl */ `
${MESH_MEASURES_STATE_WGSL}
${MESH_MEASURES_READ_FACE_WGSL}
${EXACT_ORIENTATION_WGSL}
${EXACT_ORIENTATION_MAGNITUDE_WGSL}
const COORDINATE_LIMIT: f32 = ${GPU_MESH_MEASURES_MAXIMUM_ABSOLUTE_COORDINATE}.0;
const NORMAL_SCALE_LIMIT: f32 = ${GPU_MESH_MEASURES_MINIMUM_NORMAL_SCALE};
const OUTSIDE_BOUND: f32 = 2.0 * COORDINATE_LIMIT;

fn isSupportedPoint(position: vec3<f32>) -> bool {
  return isFiniteBits(position.x) && isFiniteBits(position.y) && isFiniteBits(position.z) &&
    all(abs(position) <= vec3<f32>(COORDINATE_LIMIT));
}

fn maximumMagnitude(edge: vec3<f32>) -> f32 {
  let magnitude = abs(edge);
  return max(magnitude.x, max(magnitude.y, magnitude.z));
}

fn ranksAfter(length: f32, endpoints: vec2<u32>, otherLength: f32, otherEndpoints: vec2<u32>) -> bool {
  if (length != otherLength) { return length > otherLength; }
  let lower = min(endpoints.x, endpoints.y);
  let otherLower = min(otherEndpoints.x, otherEndpoints.y);
  if (lower != otherLower) { return lower > otherLower; }
  return max(endpoints.x, endpoints.y) > max(otherEndpoints.x, otherEndpoints.y);
}

fn measureProjectedDeterminant(
  first: vec2<f32>, second: vec2<f32>, third: vec2<f32>,
  firstEdge: vec2<f32>, secondEdge: vec2<f32>
) -> f32 {
  if ((second.x == first.x || third.y == second.y) &&
      (second.y == first.y || third.x == second.x)) { return 0.0; }
  let left = firstEdge.x * secondEdge.y;
  let right = firstEdge.y * secondEdge.x;
  let determinant = left - right;
  // Use the mesh sampling filter margin. The floor covers flushed products.
  let errorBound = max(1.0e-6 * (abs(left) + abs(right)), 0x1p-124f);
  if (abs(determinant) > errorBound) { return determinant; }
  // Edge subtraction already rounded, so the fallback must use the stored coordinates.
  return orientExactDeterminant(first, second, third);
}

fn measureNormalFromEdges(
  first: vec3<f32>, second: vec3<f32>, third: vec3<f32>,
  firstEdge: vec3<f32>, secondEdge: vec3<f32>
) -> vec3<f32> {
  return vec3<f32>(
    measureProjectedDeterminant(first.yz, second.yz, third.yz, firstEdge.yz, secondEdge.yz),
    measureProjectedDeterminant(first.zx, second.zx, third.zx, firstEdge.zx, secondEdge.zx),
    measureProjectedDeterminant(first.xy, second.xy, third.xy, firstEdge.xy, secondEdge.xy)
  );
}

fn measureNormal(first: vec3<f32>, second: vec3<f32>, third: vec3<f32>, corners: vec3<u32>) -> vec3<f32> {
  let firstEdge = second - first;
  let secondEdge = third - second;
  let thirdEdge = first - third;
  let firstLength = maximumMagnitude(firstEdge);
  let secondLength = maximumMagnitude(secondEdge);
  let thirdLength = maximumMagnitude(thirdEdge);
  // Drop the longest edge. A short edge computed directly survives a large common offset
  // to the third corner. The undirected tie-break picks the same pair under cyclic rotation.
  if (ranksAfter(firstLength, corners.xy, secondLength, corners.yz) &&
      ranksAfter(firstLength, corners.xy, thirdLength, corners.zx)) {
    return measureNormalFromEdges(second, third, first, secondEdge, thirdEdge);
  }
  if (ranksAfter(secondLength, corners.yz, thirdLength, corners.zx)) {
    return measureNormalFromEdges(third, first, second, thirdEdge, firstEdge);
  }
  return measureNormalFromEdges(first, second, third, firstEdge, secondEdge);
}

fn writeEdge(edge: u32, startVertex: u32, endVertex: u32, usable: bool) {
  lowerKeys[lowerKeysOffset + edge] = select(VERTEX_CAPACITY, min(startVertex, endVertex), usable);
  upperKeys[upperKeysOffset + edge] = select(VERTEX_CAPACITY, max(startVertex, endVertex), usable);
  // Preserve the original row and its direction through both stable sorts.
  edgeReferences[edgeReferencesOffset + edge] = 2u * edge + u32(startVertex < endVertex);
}
`;

export const MESH_MEASURES_FACE_WGSL = /* wgsl */ `
  let live = index < meshState[meshStateOffset + LIVE_FACE_COUNT];
  var corners = vec3<u32>(0u);
  var area = 0.0;
  var normal = vec3<f32>(0.0);
  var minimum = vec3<f32>(OUTSIDE_BOUND);
  var maximum = vec3<f32>(-OUTSIDE_BOUND);
  if (live) {
    corners = readTriangle(index);
    if (all(corners < vec3<u32>(meshState[meshStateOffset + LIVE_VERTEX_COUNT])) &&
        corners.x != corners.y && corners.y != corners.z && corners.z != corners.x) {
      let first = readPosition(corners.x);
      let second = readPosition(corners.y);
      let third = readPosition(corners.z);
      if (isSupportedPoint(first) && isSupportedPoint(second) && isSupportedPoint(third)) {
        normal = measureNormal(first, second, third, corners);
        if (isFiniteBits(normal.x) && isFiniteBits(normal.y) && isFiniteBits(normal.z)) {
          let scale = maximumMagnitude(normal);
          if (scale >= NORMAL_SCALE_LIMIT) {
            // Scaling before length avoids squaring large or very small cross products.
            area = 0.5 * scale * length(normal / scale);
            minimum = min(first, min(second, third));
            maximum = max(first, max(second, third));
          }
        }
      }
    }
  }
  let usable = area > 0.0;
  let faceWord = faceMetricsOffset + index;
  faceMetrics[faceWord] = area;
  faceMetrics[faceWord + FACE_CAPACITY] = minimum.x;
  faceMetrics[faceWord + 2u * FACE_CAPACITY] = minimum.y;
  faceMetrics[faceWord + 3u * FACE_CAPACITY] = minimum.z;
  faceMetrics[faceWord + 4u * FACE_CAPACITY] = maximum.x;
  faceMetrics[faceWord + 5u * FACE_CAPACITY] = maximum.y;
  faceMetrics[faceWord + 6u * FACE_CAPACITY] = maximum.z;
  faceMetrics[faceWord + 7u * FACE_CAPACITY] = normal.x;
  faceMetrics[faceWord + 8u * FACE_CAPACITY] = normal.y;
  faceMetrics[faceWord + 9u * FACE_CAPACITY] = normal.z;
  invalidFlags[invalidFlagsOffset + index] = u32(live && !usable);
  let firstEdge = 3u * index;
  writeEdge(firstEdge, corners.x, corners.y, usable);
  writeEdge(firstEdge + 1u, corners.y, corners.z, usable);
  writeEdge(firstEdge + 2u, corners.z, corners.x, usable);
`;

export const MESH_MEASURES_EDGE_DECLARATIONS_WGSL = /* wgsl */ `
fn readReference(edge: u32) -> u32 {
  return sortedReferences[sortedReferencesOffset + edge];
}
fn sameEdge(first: u32, second: u32) -> bool {
  return sortedLowerKeys[sortedLowerKeysOffset + first] == sortedLowerKeys[sortedLowerKeysOffset + second] &&
    upperKeys[upperKeysOffset + (readReference(first) >> 1u)] ==
      upperKeys[upperKeysOffset + (readReference(second) >> 1u)];
}
`;

export const MESH_MEASURES_EDGE_WGSL = /* wgsl */ `
  var boundary = false;
  var nonManifold = false;
  var inconsistent = false;
  if (sortedLowerKeys[sortedLowerKeysOffset + index] < VERTEX_CAPACITY &&
      (index == 0u || !sameEdge(index, index - 1u))) {
    // Only the head of a key run classifies the edge. Two successors distinguish 1, 2 and 3+.
    if (index + 1u < EDGE_COUNT && sameEdge(index, index + 1u)) {
      nonManifold = index + 2u < EDGE_COUNT && sameEdge(index, index + 2u);
      inconsistent = !nonManifold && ((readReference(index) ^ readReference(index + 1u)) & 1u) == 0u;
    } else {
      boundary = true;
    }
  }
  let edgeWord = edgeFlagsOffset + index;
  edgeFlags[edgeWord] = u32(boundary);
  edgeFlags[edgeWord + EDGE_COUNT] = u32(nonManifold);
  edgeFlags[edgeWord + 2u * EDGE_COUNT] = u32(inconsistent);
`;

export const MESH_MEASURES_VOLUME_DIAGNOSTICS_WGSL = /* wgsl */ `
const VOLUME_COMPONENTS_CONVERGED: u32 = 0u;
const VOLUME_COMPONENT_LIMIT_REACHED: u32 = 1u;
const VOLUME_UNRESOLVED_COUNT: u32 = 2u;
`;

export const MESH_MEASURES_VOLUME_DECLARATIONS_WGSL = /* wgsl */ `
${MESH_MEASURES_READ_FACE_WGSL}
${MESH_MEASURES_VOLUME_DIAGNOSTICS_WGSL}
const MINIMUM_PRODUCT_EXPONENT: i32 = ${GPU_MESH_MEASURES_MINIMUM_VOLUME_PRODUCT_EXPONENT};

fn volumeProductMayFlush(first: f32, second: f32) -> bool {
  let firstBits = bitcast<u32>(first) & 0x7fffffffu;
  let secondBits = bitcast<u32>(second) & 0x7fffffffu;
  let firstExponent = i32(firstBits >> 23u) - 127;
  let secondExponent = i32(secondBits >> 23u) - 127;
  return firstBits != 0u && secondBits != 0u &&
    (firstExponent < -126 || secondExponent < -126 ||
      firstExponent + secondExponent < MINIMUM_PRODUCT_EXPONENT);
}
`;

export const MESH_MEASURES_VOLUME_WGSL = /* wgsl */ `
  var contribution = 0.0;
  var unresolved = false;
  let faceWord = faceMetricsOffset + index;
  if (volumeDiagnostics[volumeDiagnosticsOffset + VOLUME_COMPONENTS_CONVERGED] != 0u &&
      faceMetrics[faceWord] > 0.0) {
    let corners = readTriangle(index);
    let anchor = componentLabels[componentLabelsOffset + corners.x];
    let displacement = readPosition(corners.x) - readPosition(anchor);
    let normal = vec3<f32>(faceMetrics[faceWord + 7u * FACE_CAPACITY],
      faceMetrics[faceWord + 8u * FACE_CAPACITY], faceMetrics[faceWord + 9u * FACE_CAPACITY]);
    unresolved = volumeProductMayFlush(displacement.x, normal.x) ||
      volumeProductMayFlush(displacement.y, normal.y) || volumeProductMayFlush(displacement.z, normal.z);
    let determinant = dot(displacement, normal);
    unresolved = unresolved || volumeProductMayFlush(determinant, 1.0);
    if (!unresolved) { contribution = determinant / 6.0; }
  }
  volumeTerms[volumeTermsOffset + index] = contribution;
  unresolvedFlags[unresolvedFlagsOffset + index] = u32(unresolved);
`;

// edgeSummary is [excluded faces, boundary edges, non-manifold edges, winding conflicts].
// geometrySummary is [area, minimum XYZ, maximum XYZ, signed volume].
export const MESH_MEASURES_VOLUME_CANDIDATE_WGSL = /* wgsl */ `
${MESH_MEASURES_STATE_WGSL}
fn isComplete() -> bool {
  return meshState[meshStateOffset + INPUT_INCOMPLETE] == 0u && edgeSummary[edgeSummaryOffset] == 0u;
}
fn isVolumeCandidate() -> bool {
  return isComplete() && geometrySummary[geometrySummaryOffset] > 0.0 &&
    edgeSummary[edgeSummaryOffset + 1u] == 0u && edgeSummary[edgeSummaryOffset + 2u] == 0u &&
    edgeSummary[edgeSummaryOffset + 3u] == 0u;
}
`;

export const MESH_MEASURES_PUBLICATION_WGSL = /* wgsl */ `
${MESH_MEASURES_VOLUME_CANDIDATE_WGSL}
${MESH_MEASURES_VOLUME_DIAGNOSTICS_WGSL}
${IS_FINITE_VALUE_WGSL}
fn isSignedVolumeValid() -> bool {
  return volumeDiagnostics[volumeDiagnosticsOffset + VOLUME_COMPONENTS_CONVERGED] != 0u &&
    volumeDiagnostics[volumeDiagnosticsOffset + VOLUME_UNRESOLVED_COUNT] == 0u &&
    isFiniteValue(geometrySummary[geometrySummaryOffset + 7u]);
}
`;

export const MESH_MEASURES_PUBLISH_GEOMETRY_WGSL = /* wgsl */ `
  let measuredArea = geometrySummary[geometrySummaryOffset];
  let hasFaces = measuredArea > 0.0;
  let missing = getNaN();
  area[areaOffset] = measuredArea;
  minimum[minimumOffset] = select(missing, geometrySummary[geometrySummaryOffset + 1u], hasFaces);
  minimum[minimumOffset + 1u] = select(missing, geometrySummary[geometrySummaryOffset + 2u], hasFaces);
  minimum[minimumOffset + 2u] = select(missing, geometrySummary[geometrySummaryOffset + 3u], hasFaces);
  maximum[maximumOffset] = select(missing, geometrySummary[geometrySummaryOffset + 4u], hasFaces);
  maximum[maximumOffset + 1u] = select(missing, geometrySummary[geometrySummaryOffset + 5u], hasFaces);
  maximum[maximumOffset + 2u] = select(missing, geometrySummary[geometrySummaryOffset + 6u], hasFaces);
  signedVolume[signedVolumeOffset] = select(missing, geometrySummary[geometrySummaryOffset + 7u], isSignedVolumeValid());
`;
