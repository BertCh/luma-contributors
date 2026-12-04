// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_NEIGHBORHOOD_STATUS_INCOMPLETE_SUPPORT,
  GPU_NEIGHBORHOOD_STATUS_INVALID_QUERY,
  GPU_NEIGHBORHOOD_STATUS_TRUNCATED
} from '../../analysis-core/contracts/neighborhoods';
import {SCALED_QUOTIENT_WGSL} from '../../analysis-core/kernels/scaled-quotient-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  GPU_POINT_CLOUD_FEATURES_STATUS_DEGENERATE,
  GPU_POINT_CLOUD_FEATURES_STATUS_INCOMPLETE_SUPPORT,
  GPU_POINT_CLOUD_FEATURES_STATUS_NOT_CONVERGED,
  GPU_POINT_CLOUD_FEATURES_STATUS_TRUNCATED
} from '../operations/gpu-pointcloud-features';

export function getNormalOrientationDeclarations(pointCount: number, capacity: number): string {
  return /* wgsl */ `
const POINT_COUNT: u32 = ${pointCount}u;
const NEIGHBOR_CAPACITY: u32 = ${capacity}u;
const NEIGHBOR_SLOT_COUNT: u32 = ${pointCount * capacity}u;
const NONE: u32 = 0xffffffffu;
const FLIP: u32 = 0x80000000u;
const LOW_BITS: u32 = 0x7fffffffu;
const PENDING: u32 = 0u;
const ITERATION_COUNT: u32 = 1u;
const CANDIDATE_OVERFLOW: u32 = 2u;
const INPUT_INCOMPLETE: u32 = 3u;
`;
}

export const NORMAL_ORIENTATION_AXIS_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${SCALED_QUOTIENT_WGSL}
fn getUnitAxis(vector: vec3f, magnitudeBits: u32) -> vec3f {
  let scale = bitcast<f32>(magnitudeBits);
  let scaled = vec3f(
    getScaledQuotient(vector.x, scale, 1.0, 0),
    getScaledQuotient(vector.y, scale, 1.0, 0),
    getScaledQuotient(vector.z, scale, 1.0, 0)
  );
  return scaled * inverseSqrt(dot(scaled, scaled));
}
`;

export function getNormalOrientationInitializeRowsBody(
  hasNeighborhoodStatus: boolean,
  hasFeatureStatus: boolean,
  automatic?: {hasMask: boolean}
): string {
  const rowFilter = automatic ? 'rowIncluded && (' : '';
  const closeFilter = automatic ? ')' : '';
  return /* wgsl */ `
${
  automatic
    ? `let rowIncluded = ${automatic.hasMask ? 'mask[maskOffset + index] != 0u' : 'true'};
let positionUsable = rowIncluded && isUsablePosition(readPositionWords(index));
`
    : ''
}let neighborhoodFlags = ${hasNeighborhoodStatus ? 'neighborhoodStatus[neighborhoodStatusOffset + index]' : '0u'};
let featureFlags = ${hasFeatureStatus ? 'featureStatus[featureStatusOffset + index]' : '0u'};
let normalStart = normalsOffset + 3u * index;
let normalVector = vec3f(normals[normalStart], normals[normalStart + 1u], normals[normalStart + 2u]);
let finite = isFiniteValue(normalVector.x) && isFiniteValue(normalVector.y) && isFiniteValue(normalVector.z);
let magnitudeBits = bitcast<vec3u>(normalVector) & vec3u(LOW_BITS);
let largest = max(magnitudeBits.x, max(magnitudeBits.y, magnitudeBits.z));
if (${rowFilter}${automatic ? '' : 'counts[countsOffset + index] > NEIGHBOR_CAPACITY ||\n    '}(neighborhoodFlags & ${GPU_NEIGHBORHOOD_STATUS_TRUNCATED}u) != 0u ||
    (featureFlags & ${GPU_POINT_CLOUD_FEATURES_STATUS_TRUNCATED}u) != 0u${closeFilter}) {
  atomicOr(&state[stateOffset + CANDIDATE_OVERFLOW], 1u);
}
if (${rowFilter}${automatic ? '!positionUsable || ' : ''}!finite ||
    (neighborhoodFlags & ${GPU_NEIGHBORHOOD_STATUS_INCOMPLETE_SUPPORT}u) != 0u ||
    (featureFlags & ${GPU_POINT_CLOUD_FEATURES_STATUS_INCOMPLETE_SUPPORT | GPU_POINT_CLOUD_FEATURES_STATUS_NOT_CONVERGED}u) != 0u${closeFilter}) {
  atomicOr(&state[stateOffset + INPUT_INCOMPLETE], 1u);
}
var axis = vec3f(0.0);
if (${automatic ? 'positionUsable && ' : ''}finite && largest >= 0x00800000u &&
    (neighborhoodFlags & ${GPU_NEIGHBORHOOD_STATUS_INVALID_QUERY}u) == 0u &&
    (featureFlags & ${GPU_POINT_CLOUD_FEATURES_STATUS_DEGENERATE | GPU_POINT_CLOUD_FEATURES_STATUS_NOT_CONVERGED}u) == 0u) {
  axis = getUnitAxis(normalVector, largest);
}
let axisStart = axesOffset + 3u * index;
axes[axisStart] = axis.x;
axes[axisStart + 1u] = axis.y;
axes[axisStart + 2u] = axis.z;
components[componentsOffset + index] = index;
anchors[anchorsOffset + index] = NONE;`;
}

export const NORMAL_ORIENTATION_BUILD_EDGES_BODY = /* wgsl */ `
edgeWords[edgeWordsOffset + index] = NONE;
let isNeighborhoodSlot = index < NEIGHBOR_SLOT_COUNT;
if (isNeighborhoodSlot &&
    index % NEIGHBOR_CAPACITY >= counts[countsOffset + index / NEIGHBOR_CAPACITY]) {
  return;
}
let endpoints = readEdgeEndpoints(index);
let source = endpoints.x;
let neighbor = endpoints.y;
if (source >= POINT_COUNT || neighbor >= POINT_COUNT || (!isNeighborhoodSlot && source == neighbor)) {
  atomicOr(&state[stateOffset + INPUT_INCOMPLETE], 1u);
  return;
}
if (neighbor == source) { return; }
let first = readAxis(source);
let second = readAxis(neighbor);
if (all(first == vec3f(0.0)) || all(second == vec3f(0.0))) { return; }
let agreement = dot(first, second);
// Ranking by decreasing absolute dot product orders Hoppe's costs without subtractive rounding.
let costRank = 0x3f800000u - bitcast<u32>(min(1.0, abs(agreement)));
let flip = isNormalInputDotNegative(readNormalWords(source), readNormalWords(neighbor));
edgeWords[edgeWordsOffset + index] = costRank | select(0u, FLIP, flip);`;

export function getNormalOrientationReadEndpointsWGSL(hasEuclideanEdges: boolean): string {
  return /* wgsl */ `
fn readEdgeEndpoints(slot: u32) -> vec2u {
  ${
    hasEuclideanEdges
      ? `if (slot >= NEIGHBOR_SLOT_COUNT) {
    let start = euclideanTreeEdgesOffset + 2u * (slot - NEIGHBOR_SLOT_COUNT);
    return vec2u(euclideanTreeEdges[start], euclideanTreeEdges[start + 1u]);
  }`
      : ''
  }
  return vec2u(slot / NEIGHBOR_CAPACITY, indices[indicesOffset + slot]);
}`;
}

export const NORMAL_ORIENTATION_READ_NORMAL_WORDS_WGSL = /* wgsl */ `
fn readNormalWords(row: u32) -> vec3u {
  let start = normalWordsOffset + 3u * row;
  return vec3u(normalWords[start], normalWords[start + 1u], normalWords[start + 2u]);
}`;

export const NORMAL_ORIENTATION_READ_AXIS_WGSL = /* wgsl */ `
fn readAxis(row: u32) -> vec3f {
  let start = axesOffset + 3u * row;
  return vec3f(axes[start], axes[start + 1u], axes[start + 2u]);
}`;

export const NORMAL_ORIENTATION_READ_CUT_EDGE_WGSL = /* wgsl */ `
let edgeWord = edgeWords[edgeWordsOffset + index];
if (edgeWord == NONE) { return; }
let endpoints = readEdgeEndpoints(index);
let firstRoot = components[componentsOffset + endpoints.x] & LOW_BITS;
let secondRoot = components[componentsOffset + endpoints.y] & LOW_BITS;
if (firstRoot == secondRoot) { return; }`;

export const NORMAL_ORIENTATION_CHOOSE_COST_BODY = /* wgsl */ `
${NORMAL_ORIENTATION_READ_CUT_EDGE_WGSL}
let costRank = edgeWord & LOW_BITS;
atomicMin(&bestCosts[bestCostsOffset + firstRoot], costRank);
atomicMin(&bestCosts[bestCostsOffset + secondRoot], costRank);`;

export function getNormalOrientationChooseSlotBody(indexed: boolean): string {
  // Indexed storage is in sorted-axis order. Ties still use original endpoint order.
  const edgeOrder = indexed ? 'endpoints.x * POINT_COUNT + endpoints.y' : 'index';
  return /* wgsl */ `
${NORMAL_ORIENTATION_READ_CUT_EDGE_WGSL}
let costRank = edgeWord & LOW_BITS;
if (costRank == bestCosts[bestCostsOffset + firstRoot]) {
  atomicMin(&bestSlots[bestSlotsOffset + firstRoot], ${edgeOrder});
}
if (costRank == bestCosts[bestCostsOffset + secondRoot]) {
  atomicMin(&bestSlots[bestSlotsOffset + secondRoot], ${edgeOrder});
}`;
}

export function getNormalOrientationLinkBody(indexed: boolean): string {
  return /* wgsl */ `
parentOut[parentOutOffset + index] = index;
let edgeOrder = bestSlots[bestSlotsOffset + index];
if (edgeOrder == NONE) { return; }
let slot = ${indexed ? 'getIndexedEdgeSlot(edgeOrder)' : 'edgeOrder'};
let endpoints = readEdgeEndpoints(slot);
let first = components[componentsOffset + endpoints.x];
let second = components[componentsOffset + endpoints.y];
let firstRoot = first & LOW_BITS;
let secondRoot = second & LOW_BITS;
let otherRoot = select(firstRoot, secondRoot, firstRoot == index);
// The global (cost, edgeOrder) order prevents cycles longer than two. Keep the mutual edge once.
if (bestSlots[bestSlotsOffset + otherRoot] == edgeOrder && index < otherRoot) { return; }
// Relate the existing component signs through the two points incident on this edge.
let flip = (first ^ second ^ edgeWords[edgeWordsOffset + slot]) & FLIP;
parentOut[parentOutOffset + index] = otherRoot | flip;
atomicOr(&state[stateOffset + PENDING], 1u);`;
}

export const NORMAL_ORIENTATION_JUMP_BODY = /* wgsl */ `
let parent = parentIn[parentInOffset + index];
let ancestor = parentIn[parentInOffset + (parent & LOW_BITS)];
parentOut[parentOutOffset + index] = (ancestor & LOW_BITS) | ((ancestor ^ parent) & FLIP);`;

export const NORMAL_ORIENTATION_COMMIT_BODY = /* wgsl */ `
let component = components[componentsOffset + index];
let parent = parentIn[parentInOffset + (component & LOW_BITS)];
components[componentsOffset + index] = (parent & LOW_BITS) | ((parent ^ component) & FLIP);`;

export const NORMAL_ORIENTATION_PUBLISH_ROWS_BODY = /* wgsl */ `
let outputStart = resultNormalsOffset + 3u * index;
if (all(readAxis(index) == vec3f(0.0))) {
  resultNormals[outputStart] = 0.0;
  resultNormals[outputStart + 1u] = 0.0;
  resultNormals[outputStart + 2u] = 0.0;
  componentRows[componentRowsOffset + index] = NONE;
  validity[validityOffset + index] = 0u;
  return;
}
let component = components[componentsOffset + index];
let anchor = anchors[anchorsOffset + (component & LOW_BITS)];
let flip = (components[componentsOffset + anchor] ^ component) & FLIP;
let inputStart = normalsOffset + 3u * index;
resultNormals[outputStart] = bitcast<f32>(bitcast<u32>(normals[inputStart]) ^ flip);
resultNormals[outputStart + 1u] = bitcast<f32>(bitcast<u32>(normals[inputStart + 1u]) ^ flip);
resultNormals[outputStart + 2u] = bitcast<f32>(bitcast<u32>(normals[inputStart + 2u]) ^ flip);
componentRows[componentRowsOffset + index] = anchor;
validity[validityOffset + index] = 1u;`;
