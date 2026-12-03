// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

/** Two vec4-sized records per face: [grad(lambda1), area], [grad(lambda2), 0]. */
export const MESH_FACE_WORD_COUNT = 8;

// Bounds the float32 area/basis intermediates and drops nearly collinear elements. Scale is the
// maximum absolute component over the three edges. The quality test uses the cross product of
// the two edges from the first corner after division by that scale.
const MESH_MINIMUM_EDGE_SCALE = 1e-8;
const MESH_MAXIMUM_EDGE_SCALE = 1e8;
const MESH_MINIMUM_SCALED_DOUBLE_AREA = 1e-6;
// The smaller nonzero eigenvalue of the local 3x3 stiffness must be resolvable in float32.
// Its ratio to the larger is at least (3/4) / trace^2. Leave two float32 epsilons of margin.
const MESH_MINIMUM_STIFFNESS_EIGENVALUE_RATIO = 2 ** -22;

export const MESH_FINITE_VECTOR_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn finiteVector(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}
fn maximumComponentMagnitude(value: vec3f) -> f32 {
  let magnitude = abs(value);
  return max(magnitude.x, max(magnitude.y, magnitude.z));
}
`;

export const MESH_TRIANGLE_WGSL = /* wgsl */ `
fn readTriangle(face: u32) -> vec3u {
  let first = trianglesOffset + 3u * face;
  return vec3u(triangles[first], triangles[first + 1u], triangles[first + 2u]);
}
`;

export const MESH_FACE_READ_WGSL = /* wgsl */ `
fn readArea(face: u32) -> f32 {
  return geometry[geometryOffset + ${MESH_FACE_WORD_COUNT}u * face + 3u];
}
fn readBasis(face: u32, corner: u32) -> vec3f {
  let first = geometryOffset + ${MESH_FACE_WORD_COUNT}u * face;
  let basisOne = vec3f(geometry[first], geometry[first + 1u], geometry[first + 2u]);
  let basisTwo = vec3f(geometry[first + 4u], geometry[first + 5u], geometry[first + 6u]);
  if (corner == 1u) { return basisOne; }
  if (corner == 2u) { return basisTwo; }
  return -basisOne - basisTwo;
}
`;

export const MESH_BUILD_GEOMETRY_WGSL = /* wgsl */ `
${MESH_TRIANGLE_WGSL}
${MESH_FINITE_VECTOR_WGSL}
fn readPosition(vertex: u32) -> vec3f {
  let first = positionsOffset + 3u * vertex;
  return vec3f(positions[first], positions[first + 1u], positions[first + 2u]);
}
struct FaceGeometry {
  basisOne: vec3f,
  basisTwo: vec3f,
  area: f32,
  stiffnessSupported: bool,
}
fn getFaceGeometry(corners: vec3u) -> FaceGeometry {
  let invalid = FaceGeometry(vec3f(0.0), vec3f(0.0), 0.0, true);
  if (any(corners >= vec3u(VERTEX_COUNT)) ||
      corners.x == corners.y || corners.x == corners.z || corners.y == corners.z) {
    return invalid;
  }
  let origin = readPosition(corners.x);
  let positionOne = readPosition(corners.y);
  let positionTwo = readPosition(corners.z);
  if (!finiteVector(origin) || !finiteVector(positionOne) || !finiteVector(positionTwo)) {
    return invalid;
  }
  let edgeOne = positionOne - origin;
  let edgeTwo = positionTwo - origin;
  let edgeThree = positionTwo - positionOne;
  if (!finiteVector(edgeOne) || !finiteVector(edgeTwo) || !finiteVector(edgeThree)) { return invalid; }
  let scale = max(
    maximumComponentMagnitude(edgeOne),
    max(maximumComponentMagnitude(edgeTwo), maximumComponentMagnitude(edgeThree))
  );
  if (scale < ${MESH_MINIMUM_EDGE_SCALE} || scale > ${MESH_MAXIMUM_EDGE_SCALE}) { return invalid; }
  let first = edgeOne / scale;
  let second = edgeTwo / scale;
  let normal = cross(first, second);
  let doubleArea = length(normal);
  if (doubleArea < ${MESH_MINIMUM_SCALED_DOUBLE_AREA}) { return invalid; }
  let third = edgeThree / scale;
  // Each diagonal is the squared opposite edge length divided by twice the scaled double area.
  // Each principal 2x2 minor is 1/4, so the product of the two nonzero eigenvalues is 3/4.
  let trace = (dot(first, first) + dot(second, second) + dot(third, third)) / (2.0 * doubleArea);
  let stiffnessSupported = 0.75 / (trace * trace) >= ${MESH_MINIMUM_STIFFNESS_EIGENVALUE_RATIO};
  let unitNormal = normal / doubleArea;
  let inverseHeightScale = 1.0 / (doubleArea * scale);
  // The first basis has dot(edgeOne, basisOne) = 1 and dot(edgeTwo, basisOne) = 0.
  let basisOne = cross(second, unitNormal) * inverseHeightScale;
  let basisTwo = cross(unitNormal, first) * inverseHeightScale;
  return FaceGeometry(basisOne, basisTwo, (0.5 * doubleArea * scale) * scale, stiffnessSupported);
}
`;

export const MESH_FIELD_GRADIENT_WGSL = /* wgsl */ `
${MESH_TRIANGLE_WGSL}
${MESH_FACE_READ_WGSL}
${MESH_FINITE_VECTOR_WGSL}
${GET_NAN_WGSL}
fn getGradient(face: u32) -> vec3f {
  if (readArea(face) == 0.0) { return vec3f(getNaN()); }
  let corners = readTriangle(face);
  let field = vec3f(
    vertexValues[vertexValuesOffset + corners.x],
    vertexValues[vertexValuesOffset + corners.y],
    vertexValues[vertexValuesOffset + corners.z]
  );
  if (!finiteVector(field)) { return vec3f(getNaN()); }
  let differences = vec2f(field.y - field.x, field.z - field.x);
  if (!isFiniteValue(differences.x) || !isFiniteValue(differences.y)) { return vec3f(getNaN()); }
  return differences.x * readBasis(face, 1u) + differences.y * readBasis(face, 2u);
}
`;

export const MESH_FIELD_DIVERGENCE_WGSL = /* wgsl */ `
${MESH_FACE_READ_WGSL}
${MESH_FINITE_VECTOR_WGSL}
${GET_NAN_WGSL}
// This is G^T A field. A normalized divergence uses its negative divided by lumped mass.
fn getIntegratedGradientAdjoint(vertex: u32) -> f32 {
  let first = incidences[incidencesOffset + 2u * vertex];
  let count = incidences[incidencesOffset + 2u * vertex + 1u];
  var result = 0.0;
  for (var incidence = 0u; incidence < MAXIMUM_INCIDENT_TRIANGLES; incidence++) {
    if (incidence >= count) { break; }
    let element = sortedElements[sortedElementsOffset + first + incidence];
    if (element >= FACE_ELEMENT_COUNT) { continue; }
    let face = element / 9u;
    let corner = (element % 9u) / 3u;
    let fieldFirst = faceFieldOffset + 3u * face;
    let value = vec3f(faceField[fieldFirst], faceField[fieldFirst + 1u], faceField[fieldFirst + 2u]);
    if (!finiteVector(value)) { return getNaN(); }
    result += dot(readArea(face) * readBasis(face, corner), value);
  }
  return result;
}
`;
