// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getExactFloat32ProductWGSL} from '../../analysis-core/kernels/exact-float32-product-wgsl';
import {PHILOX_WGSL} from '../../analysis-core/kernels/philox-random';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_DISTANCE_THRESHOLD,
  PLANE_MAXIMUM_COORDINATE,
  PLANE_MINIMUM_SCALE,
  PLANE_PROPOSAL_DOMAIN
} from './plane-segmentation-parameters';

export const PLANE_SCORE_WORKGROUP_SIZE = 64;
// Packed unit normal, sampled anchor, and area direction before unit normalization.
export const PLANE_PROPOSAL_WORDS = 9;
export const PLANE_SCORE_WORDS = 2;
export const PLANE_MEMBERSHIP_WORDS_PER_TILE = PLANE_SCORE_WORKGROUP_SIZE / 32;

export const PLANE_PARAMETERS_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
const MINIMUM_SCALE: f32 = ${getWGSLFloatLiteral(PLANE_MINIMUM_SCALE)};
const MAXIMUM_COORDINATE: f32 = ${getWGSLFloatLiteral(PLANE_MAXIMUM_COORDINATE)};
const MAXIMUM_DISTANCE_THRESHOLD: f32 = ${getWGSLFloatLiteral(GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_DISTANCE_THRESHOLD)};
const MISSING_PROPOSAL: u32 = 0xffffffffu;

fn readDistanceThreshold() -> f32 {
  return bitcast<f32>(parameters[parametersOffset + 1u]);
}

fn readNormalSineSquared() -> f32 {
  return bitcast<f32>(parameters[parametersOffset + 2u]);
}

fn parametersAreValid() -> bool {
  let distanceThreshold = readDistanceThreshold();
  let normalSineSquared = readNormalSineSquared();
  return isFiniteValue(distanceThreshold) && distanceThreshold >= MINIMUM_SCALE &&
    distanceThreshold <= MAXIMUM_DISTANCE_THRESHOLD && isFiniteValue(normalSineSquared) &&
    normalSineSquared >= 0.0 && normalSineSquared <= 1.0;
}
`;

/** Packed inputs use scalar offsets so a float32x3 row occupies exactly three words. */
export function getPlaneInputsWGSL(
  hasMask: boolean,
  hasNormals: boolean,
  hasNormalStatus: boolean
): string {
  return /* wgsl */ `
${PLANE_PARAMETERS_WGSL}

struct PlaneRow {
  position: vec3f,
  normal: vec3f,
  eligible: bool,
}

fn planeMaximumComponent(vector: vec3f) -> f32 {
  let magnitude = abs(vector);
  return max(magnitude.x, max(magnitude.y, magnitude.z));
}

fn planeVectorIsFinite(vector: vec3f) -> bool {
  return isFiniteValue(vector.x) && isFiniteValue(vector.y) && isFiniteValue(vector.z);
}

${
  hasNormals
    ? /* wgsl */ `
fn getPlaneDirectionRatios(vector: vec3f, scale: f32) -> vec3f {
  // The dominant component is exactly ±1, even if division uses a rounded reciprocal.
  return select(vector / scale, sign(vector), abs(vector) == vec3f(scale));
}
`
    : ''
}

fn readPlaneRow(row: u32) -> PlaneRow {
  var result: PlaneRow;
  ${hasMask ? 'if (mask[maskOffset + row] == 0u) { return result; }' : ''}
  ${hasNormalStatus ? 'if (normalStatus[normalStatusOffset + row] != 0u) { return result; }' : ''}
  let positionBase = positionsOffset + row * 3u;
  result.position = vec3f(positions[positionBase], positions[positionBase + 1u], positions[positionBase + 2u]);
  if (!planeVectorIsFinite(result.position) || planeMaximumComponent(result.position) > MAXIMUM_COORDINATE) {
    return result;
  }
  ${
    hasNormals
      ? /* wgsl */ `
  let normalBase = normalsOffset + row * 3u;
  let suppliedNormal = vec3f(normals[normalBase], normals[normalBase + 1u], normals[normalBase + 2u]);
  if (!planeVectorIsFinite(suppliedNormal)) { return result; }
  let normalScale = planeMaximumComponent(suppliedNormal);
  if (normalScale < MINIMUM_SCALE || normalScale > MAXIMUM_COORDINATE) { return result; }
  result.normal = suppliedNormal;
  `
      : ''
  }
  result.eligible = true;
  return result;
}
`;
}

export const PLANE_PROPOSAL_WGSL = /* wgsl */ `
struct PlaneProposal {
  normal: vec3f,
  anchor: vec3f,
  areaDirection: vec3f,
}

fn planeIsUsable(plane: PlaneProposal) -> bool {
  return any(plane.normal != vec3f(0.0));
}
`;

export const READ_PLANE_PROPOSAL_WGSL = /* wgsl */ `
${PLANE_PROPOSAL_WGSL}

fn readPlaneProposal(proposal: u32) -> PlaneProposal {
  let base = proposalsOffset + proposal * ${PLANE_PROPOSAL_WORDS}u;
  return PlaneProposal(
    vec3f(proposals[base], proposals[base + 1u], proposals[base + 2u]),
    vec3f(proposals[base + 3u], proposals[base + 4u], proposals[base + 5u]),
    vec3f(proposals[base + 6u], proposals[base + 7u], proposals[base + 8u])
  );
}
`;

export const GENERATE_PLANE_PROPOSAL_WGSL = /* wgsl */ `
${PHILOX_WGSL}
${PLANE_PROPOSAL_WGSL}

fn drawPlaneRows(proposal: u32) -> vec3u {
  let key = vec2u(parameters[parametersOffset], POINT_COUNT);
  let bounds = vec3u(POINT_COUNT, POINT_COUNT - 1u, POINT_COUNT - 2u);
  var ranks = bounds;
  // Retain the initial address and retry each rejected lane independently within this proposal.
  for (var retry = 0u; retry < 4u; retry++) {
    let randomWords = philox4x32(vec4u(proposal, 1u, retry, ${PLANE_PROPOSAL_DOMAIN}u), key);
    for (var lane = 0u; lane < 3u; lane++) {
      if (ranks[lane] == bounds[lane]) {
        ranks[lane] = philoxBelow(randomWords[lane], bounds[lane]);
      }
    }
    if (all(ranks < bounds)) { break; }
  }
  if (any(ranks >= bounds)) { return vec3u(POINT_COUNT); }
  let firstRow = ranks.x;
  let secondRank = ranks.y;
  let secondRow = secondRank + select(0u, 1u, secondRank >= firstRow);
  let lowerRow = min(firstRow, secondRow);
  let upperRow = max(firstRow, secondRow);
  let thirdRank = ranks.z;
  let afterLower = thirdRank + select(0u, 1u, thirdRank >= lowerRow);
  let thirdRow = afterLower + select(0u, 1u, afterLower >= upperRow);
  // Sort the distinct rows so a triangle's anchor and orientation do not depend on draw order.
  return vec3u(min(lowerRow, thirdRow), clamp(thirdRow, lowerRow, upperRow), max(upperRow, thirdRow));
}

fn generatePlaneProposal(proposal: u32) -> PlaneProposal {
  var result: PlaneProposal;
  if (!parametersAreValid()) { return result; }
  let rows = drawPlaneRows(proposal);
  if (rows.x == POINT_COUNT) { return result; }
  let firstRow = readPlaneRow(rows.x);
  let secondRow = readPlaneRow(rows.y);
  let thirdRow = readPlaneRow(rows.z);
  if (!firstRow.eligible || !secondRow.eligible || !thirdRow.eligible) { return result; }
  let firstEdge = secondRow.position - firstRow.position;
  let secondEdge = thirdRow.position - firstRow.position;
  let thirdEdge = thirdRow.position - secondRow.position;
  let edgeScale = max(
    planeMaximumComponent(firstEdge),
    max(planeMaximumComponent(secondEdge), planeMaximumComponent(thirdEdge))
  );
  if (edgeScale < MINIMUM_SCALE) { return result; }
  let areaVector = cross(firstEdge / edgeScale, secondEdge / edgeScale);
  let areaSquared = dot(areaVector, areaVector);
  // Twice the area must exceed 1e-6 times the square of the largest edge component.
  if (areaSquared <= 1e-12) { return result; }
  var normal = areaVector * inverseSqrt(areaSquared);
  let magnitude = abs(normal);
  var leadingComponent = normal.x;
  if (magnitude.y > magnitude.x && magnitude.y >= magnitude.z) {
    leadingComponent = normal.y;
  } else if (magnitude.z > max(magnitude.x, magnitude.y)) {
    leadingComponent = normal.z;
  }
  normal = select(normal, -normal, leadingComponent < 0.0);
  result.normal = normal;
  result.anchor = firstRow.position;
  result.areaDirection = areaVector;
  return result;
}
`;

/** Returns minus one for an excluded row; inliers return a normalized, nonnegative residual. */
export function getPlaneResidualWGSL(hasNormals: boolean): string {
  return /* wgsl */ `
${
  hasNormals
    ? /* wgsl */ `
${UINT64_WGSL}
${getExactFloat32ProductWGSL(14)}

// Make the finite product's significand odd so equality ignores how the input powers of two
// were distributed. The exponent fits well below the bit reserved for the product sign.
fn getPlaneDirectionProduct(first: f32, second: f32) -> vec3u {
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  let firstSignificand = getExactFloat32Significand(firstBits);
  let secondSignificand = getExactFloat32Significand(secondBits);
  if (firstSignificand == 0u || secondSignificand == 0u) { return vec3u(0u); }
  let firstTrailingZeros = countTrailingZeros(firstSignificand);
  let secondTrailingZeros = countTrailingZeros(secondSignificand);
  let product = multiplyUint32Wide(
    firstSignificand >> firstTrailingZeros, secondSignificand >> secondTrailingZeros
  );
  let exponent = getExactFloat32Shift(firstBits) + getExactFloat32Shift(secondBits) +
    firstTrailingZeros + secondTrailingZeros;
  return vec3u(product, exponent | ((firstBits ^ secondBits) & 0x80000000u));
}

fn planeDirectionsAreParallel(area: vec3f, rowNormal: vec3f) -> bool {
  return all(getPlaneDirectionProduct(area.y, rowNormal.z) == getPlaneDirectionProduct(area.z, rowNormal.y)) &&
    all(getPlaneDirectionProduct(area.z, rowNormal.x) == getPlaneDirectionProduct(area.x, rowNormal.z)) &&
    all(getPlaneDirectionProduct(area.x, rowNormal.y) == getPlaneDirectionProduct(area.y, rowNormal.x));
}

fn planeNormalAgrees(plane: PlaneProposal, rowNormal: vec3f) -> bool {
  let sineSquared = readNormalSineSquared();
  if (sineSquared == 1.0) { return true; }
  if (sineSquared == 0.0) {
    return planeDirectionsAreParallel(plane.areaDirection, rowNormal);
  }
  let rowDirection = getPlaneDirectionRatios(rowNormal, planeMaximumComponent(rowNormal));
  let planeNormal = plane.normal;
  let crossDirection = cross(planeNormal, rowDirection);
  return dot(crossDirection, crossDirection) <=
    sineSquared * dot(planeNormal, planeNormal) * dot(rowDirection, rowDirection);
}
`
    : ''
}

fn getPlaneResidual(plane: PlaneProposal, row: PlaneRow) -> f32 {
  if (!row.eligible) { return -1.0; }
  let orthogonalDistance = abs(dot(plane.normal, row.position - plane.anchor));
  let distanceThreshold = readDistanceThreshold();
  if (orthogonalDistance > distanceThreshold) { return -1.0; }
  ${hasNormals ? 'if (!planeNormalAgrees(plane, row.normal)) { return -1.0; }' : ''}
  return min(1.0, orthogonalDistance / distanceThreshold);
}
`;
}

export function getPlaneScoreReductionWGSL(saveMembership = false): string {
  return /* wgsl */ `
const SCORE_GROUP_SIZE: u32 = ${PLANE_SCORE_WORKGROUP_SIZE}u;
var<workgroup> tileSupport: array<u32, SCORE_GROUP_SIZE>;
var<workgroup> tileSquaredError: array<f32, SCORE_GROUP_SIZE>;
${saveMembership ? 'var<workgroup> tileMembership: array<vec2u, SCORE_GROUP_SIZE>;' : ''}

fn reducePlaneTile(lane: u32, support: u32, squaredError: f32) {
  tileSupport[lane] = support;
  tileSquaredError[lane] = squaredError;
  ${
    saveMembership
      ? /* wgsl */ `
  let memberBit = support << (lane % 32u);
  tileMembership[lane] = select(vec2u(0u, memberBit), vec2u(memberBit, 0u), lane < 32u);
  `
      : ''
  }
  workgroupBarrier();
  for (var stride = SCORE_GROUP_SIZE / 2u; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      tileSupport[lane] += tileSupport[lane + stride];
      tileSquaredError[lane] += tileSquaredError[lane + stride];
      ${saveMembership ? 'tileMembership[lane] |= tileMembership[lane + stride];' : ''}
    }
    workgroupBarrier();
  }
}

fn writePlaneTile(tile: u32) {
  let base = nextScoresOffset + tile * ${PLANE_SCORE_WORDS}u;
  nextScores[base] = tileSupport[0];
  nextScores[base + 1u] = bitcast<u32>(tileSquaredError[0]);
  ${
    saveMembership
      ? /* wgsl */ `
  let membershipBase = membershipsOffset + tile * ${PLANE_MEMBERSHIP_WORDS_PER_TILE}u;
  memberships[membershipBase] = tileMembership[0].x;
  memberships[membershipBase + 1u] = tileMembership[0].y;
  `
      : ''
  }
}
`;
}
