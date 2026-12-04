// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_MESH_SIMPLIFICATION_MAXIMUM_COORDINATE,
  GPU_MESH_SIMPLIFICATION_MAXIMUM_INCIDENT_FACES
} from './mesh-simplification-parameters';

export const MESH_COLLAPSE_INCIDENT_STRIDE = 2 + GPU_MESH_SIMPLIFICATION_MAXIMUM_INCIDENT_FACES;
export const MESH_COLLAPSE_QUADRIC_STRIDE = 6;
export const MESH_COLLAPSE_CANDIDATE_STRIDE = 5;
export const MESH_COLLAPSE_STATE_LENGTH = 13;

export const MESH_COLLAPSE_STATE_WGSL = /* wgsl */ `
const MISSING: u32 = 0xffffffffu;
const LIVE_VERTICES: u32 = 0u;
const LIVE_TRIANGLES: u32 = 1u;
const INPUT_INCOMPLETE: u32 = 2u;
const INVALID_COUNT: u32 = 3u;
const CANDIDATE_OVERFLOW: u32 = 4u;
const INVALID_PARAMETER: u32 = 5u;
const ERROR_LIMIT_REACHED: u32 = 6u;
const COLLAPSE_COUNT: u32 = 7u;
const MAXIMUM_DISPLACEMENT: u32 = 8u;
const OUTPUT_VERTICES: u32 = 9u;
const OUTPUT_TRIANGLES: u32 = 10u;
const INVALID_TRIANGLE_COUNT: u32 = 11u;
const INVALID_LINK_COUNT: u32 = 12u;
`;

export const MESH_COLLAPSE_ATOMIC_STATE_WGSL = /* wgsl */ `
${MESH_COLLAPSE_STATE_WGSL}
fn canProcessInput() -> bool {
  return atomicLoad(&state[stateOffset + INPUT_INCOMPLETE]) == 0u &&
    atomicLoad(&state[stateOffset + INVALID_PARAMETER]) == 0u;
}
`;

export const MESH_COLLAPSE_VALID_STATE_WGSL = /* wgsl */ `
${MESH_COLLAPSE_STATE_WGSL}
fn canPublish() -> bool {
  return state[stateOffset + INPUT_INCOMPLETE] == 0u &&
    state[stateOffset + INVALID_PARAMETER] == 0u &&
    state[stateOffset + INVALID_COUNT] == 0u &&
    state[stateOffset + INVALID_TRIANGLE_COUNT] == 0u &&
    state[stateOffset + CANDIDATE_OVERFLOW] == 0u;
}
fn isComplete() -> bool {
  return canPublish() && state[stateOffset + INVALID_LINK_COUNT] == 0u;
}
`;

export const MESH_COLLAPSE_ADJACENCY_WGSL = /* wgsl */ `
const MAXIMUM_INCIDENT: u32 = ${GPU_MESH_SIMPLIFICATION_MAXIMUM_INCIDENT_FACES}u;
const INCIDENT_STRIDE: u32 = ${MESH_COLLAPSE_INCIDENT_STRIDE}u;
fn incidentBase(vertex: u32) -> u32 {
  return incidenceOffset + vertex * INCIDENT_STRIDE;
}
`;

export const MESH_COLLAPSE_TRIANGLES_WGSL = /* wgsl */ `
fn loadTriangle(row: u32) -> vec3<u32> {
  let word = trianglesOffset + 3u * row;
  return vec3<u32>(triangles[word], triangles[word + 1u], triangles[word + 2u]);
}
fn includesVertex(face: vec3<u32>, vertex: u32) -> bool {
  return any(face == vec3<u32>(vertex));
}
fn getLinkEdge(face: vec3<u32>, vertex: u32) -> vec2<u32> {
  if (vertex == face.x) { return face.yz; }
  if (vertex == face.y) { return face.zx; }
  return face.xy;
}
fn getEdgeEndpoints(face: vec3<u32>, corner: u32) -> vec2<u32> {
  let first = face[corner];
  let second = face[(corner + 1u) % 3u];
  return vec2<u32>(min(first, second), max(first, second));
}
`;

export const MESH_COLLAPSE_POSITIONS_WGSL = /* wgsl */ `
fn loadPositionBits(row: u32) -> vec3<u32> {
  let word = positionsOffset + 3u * row;
  return vec3<u32>(positions[word], positions[word + 1u], positions[word + 2u]);
}
fn loadPosition(row: u32) -> vec3<f32> {
  return bitcast<vec3<f32>>(loadPositionBits(row));
}
fn isNormalOrZero(bits: u32) -> bool {
  return bits == 0u || bits >= 0x00800000u;
}
fn isStoredPositionValid(bits: vec3<u32>) -> bool {
  // Compare binary32 magnitudes so NaNs and infinities cannot pass a relaxed float comparison.
  let magnitudes = bits & vec3<u32>(0x7fffffffu);
  // Subnormal coordinates cannot be moved or certified consistently by every backend.
  return all(magnitudes <= vec3<u32>(bitcast<u32>(${GPU_MESH_SIMPLIFICATION_MAXIMUM_COORDINATE}.0f))) &&
    isNormalOrZero(magnitudes.x) && isNormalOrZero(magnitudes.y) && isNormalOrZero(magnitudes.z);
}
fn maximumComponent(value: vec3<f32>) -> f32 {
  let magnitude = abs(value);
  return max(magnitude.x, max(magnitude.y, magnitude.z));
}
fn precedesPosition(first: vec3<f32>, second: vec3<f32>) -> bool {
  if (first.x != second.x) { return first.x < second.x; }
  if (first.y != second.y) { return first.y < second.y; }
  return first.z < second.z;
}
fn getFaceNormal(first: vec3<f32>, second: vec3<f32>, third: vec3<f32>) -> vec3<f32> {
  // Keep winding while making the cross product identical under a cyclic corner rotation.
  var origin = first;
  var next = second;
  var last = third;
  if (precedesPosition(second, first) && precedesPosition(second, third)) {
    origin = second;
    next = third;
    last = first;
  } else if (precedesPosition(third, first) && precedesPosition(third, second)) {
    origin = third;
    next = first;
    last = second;
  }
  let left = next - origin;
  let right = last - origin;
  let scale = max(maximumComponent(last - next), max(maximumComponent(left), maximumComponent(right)));
  if (scale < 0.000000000931322574615478515625) { return vec3<f32>(0.0); } // 2^-30
  let area = cross(left / scale, right / scale);
  let magnitude = length(area);
  // The relative floor and the orientation margin together withhold ill-conditioned faces.
  if (magnitude < 0.0001) { return vec3<f32>(0.0); }
  return area / magnitude;
}
`;

export const MESH_COLLAPSE_VERTEX_TOPOLOGY_WGSL = /* wgsl */ `
${MESH_COLLAPSE_ATOMIC_STATE_WGSL}
${MESH_COLLAPSE_ADJACENCY_WGSL}
${MESH_COLLAPSE_TRIANGLES_WGSL}
const QUADRIC_STRIDE: u32 = ${MESH_COLLAPSE_QUADRIC_STRIDE}u;

fn getLinkType(base: u32, degree: u32, vertex: u32) -> u32 {
  if (degree == 0u) { return 0u; }
  var edges: array<vec2<u32>, MAXIMUM_INCIDENT>;
  var successors: array<u32, MAXIMUM_INCIDENT>;
  for (var slot = 0u; slot < degree; slot++) {
    edges[slot] = getLinkEdge(loadTriangle(incidence[base + 2u + slot]), vertex);
  }
  var start = 0u;
  var starts = 0u;
  var ends = 0u;
  for (var slot = 0u; slot < degree; slot++) {
    let edge = edges[slot];
    var predecessor = MISSING;
    var successor = MISSING;
    for (var otherSlot = 0u; otherSlot < degree; otherSlot++) {
      if (otherSlot == slot) { continue; }
      let other = edges[otherSlot];
      if (edge.x == other.x || edge.y == other.y || all(edge == other.yx)) { return MISSING; }
      if (other.y == edge.x) { predecessor = otherSlot; }
      if (other.x == edge.y) { successor = otherSlot; }
    }
    successors[slot] = successor;
    if (predecessor == MISSING) { start = slot; starts++; }
    if (successor == MISSING) { ends++; }
  }
  if (starts != ends || starts > 1u) { return MISSING; }
  var cursor = start;
  for (var slot = 0u; slot < degree; slot++) {
    if (cursor == MISSING || (slot > 0u && cursor == start)) { return MISSING; }
    cursor = successors[cursor];
  }
  if (starts == 0u && cursor == start) { return 0u; }
  if (starts == 1u && cursor == MISSING) { return 1u; }
  return MISSING;
}
`;

export const MESH_COLLAPSE_VERTEX_TOPOLOGY_BODY = /* wgsl */ `
  // Face scattering has finished. Only this invocation sorts and reads this vertex's row.
  if (!canProcessInput() || atomicLoad(&state[stateOffset + INVALID_COUNT]) != 0u ||
      atomicLoad(&state[stateOffset + INVALID_TRIANGLE_COUNT]) != 0u ||
      atomicLoad(&state[stateOffset + CANDIDATE_OVERFLOW]) != 0u ||
      index >= atomicLoad(&state[stateOffset + LIVE_VERTICES])) { return; }
  let base = incidentBase(index);
  let degree = incidence[base];
  if (degree > MAXIMUM_INCIDENT) { return; }
  for (var slot = 1u; slot < degree; slot++) {
    let face = incidence[base + 2u + slot];
    var insertion = slot;
    for (var previous = slot; previous > 0u; previous--) {
      let previousFace = incidence[base + 1u + previous];
      if (previousFace <= face) { break; }
      incidence[base + 2u + previous] = previousFace;
      insertion = previous - 1u;
    }
    incidence[base + 2u + insertion] = face;
  }
  let linkType = getLinkType(base, degree, index);
  incidence[base + 1u] = linkType;
  if (linkType == MISSING) {
    atomicAdd(&state[stateOffset + INVALID_LINK_COUNT], 1u);
    return;
  }

  // Vertex-relative quadric. Its planes pass through this endpoint so the linear and constant
  // terms vanish in local coordinates. Store the six unique entries of sum(normal * normal^T).
  var diagonal = vec3<f32>(0.0);
  var offDiagonal = vec3<f32>(0.0);
  for (var slot = 0u; slot < degree; slot++) {
    let word = normalsOffset + 3u * incidence[base + 2u + slot];
    let normal = vec3<f32>(normals[word], normals[word + 1u], normals[word + 2u]);
    diagonal += normal * normal;
    offDiagonal += normal.xxy * normal.yzz;
  }
  let word = quadricsOffset + QUADRIC_STRIDE * index;
  quadrics[word] = diagonal.x;
  quadrics[word + 1u] = diagonal.y;
  quadrics[word + 2u] = diagonal.z;
  quadrics[word + 3u] = offDiagonal.x;
  quadrics[word + 4u] = offDiagonal.y;
  quadrics[word + 5u] = offDiagonal.z;
`;

export const MESH_COLLAPSE_CANDIDATE_HEADER_WGSL = /* wgsl */ `
const CANDIDATE_STRIDE: u32 = ${MESH_COLLAPSE_CANDIDATE_STRIDE}u;
fn candidateBase(edgeRow: u32) -> u32 {
  return candidatesOffset + edgeRow * CANDIDATE_STRIDE;
}
`;

export const MESH_COLLAPSE_CANDIDATE_WGSL = /* wgsl */ `
${MESH_COLLAPSE_ATOMIC_STATE_WGSL}
${MESH_COLLAPSE_ADJACENCY_WGSL}
${MESH_COLLAPSE_TRIANGLES_WGSL}
${MESH_COLLAPSE_POSITIONS_WGSL}
${MESH_COLLAPSE_CANDIDATE_HEADER_WGSL}
const QUADRIC_STRIDE: u32 = ${MESH_COLLAPSE_QUADRIC_STRIDE}u;

fn getQuadricCost(vertex: u32, displacement: vec3<f32>) -> f32 {
  let word = quadricsOffset + QUADRIC_STRIDE * vertex;
  let diagonal = vec3<f32>(quadrics[word], quadrics[word + 1u], quadrics[word + 2u]);
  let offDiagonal = vec3<f32>(quadrics[word + 3u], quadrics[word + 4u], quadrics[word + 5u]);
  return dot(diagonal, displacement * displacement) +
    2.0 * dot(offDiagonal, displacement.xxy * displacement.yzz);
}

fn getDisplacementBound(before: vec3<f32>, after: vec3<f32>) -> f32 {
  let difference = after - before;
  let scale = maximumComponent(difference);
  if (scale < 0.000000000931322574615478515625) {
    let beforeBits = bitcast<vec3<u32>>(before);
    let afterBits = bitcast<vec3<u32>>(after);
    let bothZero = ((beforeBits | afterBits) & vec3<u32>(0x7fffffffu)) == vec3<u32>(0u);
    if (all(select(beforeBits == afterBits, vec3<bool>(true), bothZero))) { return 0.0; }
    return 0.0000000037252902984619140625; // 2^-28 bounds the norm below the scale floor.
  }
  // Scaled norm. The outward margin exceeds binary32 rounding on subtraction, scaling,
  // dot, sqrt and the final product. This bound is evaluated at the stored rounded position.
  return (scale * length(difference / scale)) * 1.00001;
}

fn hasSurvivingNeighbor(center: u32, removed: u32, neighbor: u32) -> bool {
  let base = incidentBase(center);
  let degree = min(incidence[base], MAXIMUM_INCIDENT);
  for (var slot = 0u; slot < degree; slot++) {
    let face = loadTriangle(incidence[base + 2u + slot]);
    if (!includesVertex(face, removed) && includesVertex(face, neighbor)) { return true; }
  }
  return false;
}

fn hasLegalLink(endpoints: vec2<u32>, opposites: vec2<u32>, oppositeCount: u32) -> bool {
  let firstBase = incidentBase(endpoints.x);
  let secondBase = incidentBase(endpoints.y);
  if (incidence[firstBase + 1u] == 1u && incidence[secondBase + 1u] == 1u &&
      oppositeCount == 2u) { return false; } // interior chord between two boundary vertices
  // Both vertex links are paths or cycles. Their common vertices must be exactly the edge's
  // opposite vertices, and there must be no common link edge (a duplicate surviving face).
  for (var firstSlot = 0u; firstSlot < min(incidence[firstBase], MAXIMUM_INCIDENT); firstSlot++) {
    let firstLink = getLinkEdge(loadTriangle(incidence[firstBase + 2u + firstSlot]), endpoints.x);
    let firstSurvives = !any(firstLink == vec2<u32>(endpoints.y));
    for (var secondSlot = 0u; secondSlot < min(incidence[secondBase], MAXIMUM_INCIDENT); secondSlot++) {
      let secondLink = getLinkEdge(loadTriangle(incidence[secondBase + 2u + secondSlot]), endpoints.y);
      let secondSurvives = !any(secondLink == vec2<u32>(endpoints.x));
      if (!firstSurvives && !secondSurvives) { continue; }
      if (firstSurvives && secondSurvives &&
          (all(firstLink == secondLink) || all(firstLink == secondLink.yx))) { return false; }
      for (var component = 0u; component < 2u; component++) {
        let neighbor = firstLink[component];
        if (neighbor != endpoints.y && any(secondLink == vec2<u32>(neighbor)) &&
            !any(opposites == vec2<u32>(neighbor))) { return false; }
      }
    }
  }
  // An erased face maps to [placement, opposite]. Require a surviving face containing that
  // segment. Among other cases this prevents deleting an isolated one-triangle component.
  for (var slot = 0u; slot < oppositeCount; slot++) {
    if (!hasSurvivingNeighbor(endpoints.x, endpoints.y, opposites[slot]) &&
        !hasSurvivingNeighbor(endpoints.y, endpoints.x, opposites[slot])) { return false; }
  }
  return true;
}

fn hasManifoldFootprint(center: u32) -> bool {
  let base = incidentBase(center);
  if (incidence[base + 1u] == MISSING) { return false; }
  for (var slot = 0u; slot < min(incidence[base], MAXIMUM_INCIDENT); slot++) {
    let link = getLinkEdge(loadTriangle(incidence[base + 2u + slot]), center);
    if (incidence[incidentBase(link.x) + 1u] == MISSING ||
        incidence[incidentBase(link.y) + 1u] == MISSING) { return false; }
  }
  return true;
}

fn preservesOrientation(center: u32, removed: u32, placement: vec3<f32>) -> bool {
  let base = incidentBase(center);
  let degree = min(incidence[base], MAXIMUM_INCIDENT);
  for (var slot = 0u; slot < degree; slot++) {
    let face = loadTriangle(incidence[base + 2u + slot]);
    if (includesVertex(face, removed)) { continue; }
    let first = loadPosition(face.x);
    let second = loadPosition(face.y);
    let third = loadPosition(face.z);
    let previousNormal = getFaceNormal(first, second, third);
    let nextNormal = getFaceNormal(
      select(first, placement, face.x == center),
      select(second, placement, face.y == center),
      select(third, placement, face.z == center)
    );
    if (dot(previousNormal, nextNormal) <= 0.05) { return false; }
  }
  return true;
}
`;

export const MESH_COLLAPSE_CANDIDATE_BODY = /* wgsl */ `
  let destination = candidateBase(index);
  candidates[destination] = MISSING;
  let faceRow = index / 3u;
  if (!canProcessInput() || atomicLoad(&state[stateOffset + INVALID_COUNT]) != 0u ||
      atomicLoad(&state[stateOffset + INVALID_TRIANGLE_COUNT]) != 0u ||
      atomicLoad(&state[stateOffset + CANDIDATE_OVERFLOW]) != 0u ||
      faceRow >= atomicLoad(&state[stateOffset + LIVE_TRIANGLES])) { return; }
  let endpoints = getEdgeEndpoints(loadTriangle(faceRow), index % 3u);
  if (!hasManifoldFootprint(endpoints.x) || !hasManifoldFootprint(endpoints.y)) { return; }
  let firstBase = incidentBase(endpoints.x);
  let secondBase = incidentBase(endpoints.y);
  var opposites = vec2<u32>(MISSING);
  var oppositeCount = 0u;
  for (var slot = 0u; slot < min(incidence[firstBase], MAXIMUM_INCIDENT); slot++) {
    let incidentRow = incidence[firstBase + 2u + slot];
    let face = loadTriangle(incidentRow);
    if (!includesVertex(face, endpoints.y)) { continue; }
    if (incidentRow < faceRow || oppositeCount == 2u) { return; }
    let link = getLinkEdge(face, endpoints.x);
    opposites[oppositeCount] = select(link.x, link.y, link.x == endpoints.y);
    oppositeCount++;
  }
  if (oppositeCount == 0u || !hasLegalLink(endpoints, opposites, oppositeCount)) { return; }

  let first = loadPosition(endpoints.x);
  let second = loadPosition(endpoints.y);
  let firstBoundary = incidence[firstBase + 1u] != 0u;
  let secondBoundary = incidence[secondBase + 1u] != 0u;
  var bestCost = MISSING;
  var bestBound = 0.0;
  var bestPosition = vec3<f32>(0.0);
  var rejectedByLimit = false;
  // Endpoint/midpoint QEM. Mixed boundary/interior edges only test the boundary endpoint.
  for (var choice = 0u; choice < 3u; choice++) {
    if (firstBoundary != secondBoundary &&
        choice != select(2u, 1u, firstBoundary)) { continue; }
    var placement = (first + second) * 0.5;
    if (choice == 1u) { placement = first; }
    if (choice == 2u) { placement = second; }
    if (!isStoredPositionValid(bitcast<vec3<u32>>(placement)) ||
        !preservesOrientation(endpoints.x, endpoints.y, placement) ||
        !preservesOrientation(endpoints.y, endpoints.x, placement)) { continue; }
    let bound = max(getDisplacementBound(first, placement), getDisplacementBound(second, placement));
    if (bound > parameters[parametersOffset]) {
      rejectedByLimit = true;
      continue;
    }
    let score = getQuadricCost(endpoints.x, placement - first) +
      getQuadricCost(endpoints.y, placement - second);
    let cost = select(0u, bitcast<u32>(score), score > 0.0);
    if (cost < bestCost || (cost == bestCost && bound < bestBound)) {
      bestCost = cost;
      bestBound = bound;
      bestPosition = placement;
    }
  }
  if (bestCost == MISSING) {
    if (rejectedByLimit) { atomicStore(&state[stateOffset + ERROR_LIMIT_REACHED], 1u); }
    return;
  }
  candidates[destination] = bestCost;
  candidates[destination + 1u] = bitcast<u32>(bestBound);
  candidates[destination + 2u] = bitcast<u32>(bestPosition.x);
  candidates[destination + 3u] = bitcast<u32>(bestPosition.y);
  candidates[destination + 4u] = bitcast<u32>(bestPosition.z);
`;

export const MESH_COLLAPSE_PRIORITY_WGSL = /* wgsl */ `
${MESH_COLLAPSE_ADJACENCY_WGSL}
${MESH_COLLAPSE_TRIANGLES_WGSL}
${MESH_COLLAPSE_CANDIDATE_HEADER_WGSL}

override PRIORITY_PASS: u32;
const CLAIM_COST: u32 = 0u;
const CLAIM_EDGE: u32 = 1u;
const TEST_EDGE: u32 = 2u;

fn processFootprint(center: u32, cost: u32, edgeRow: u32) -> bool {
  let base = incidentBase(center);
  let degree = min(incidence[base], MAXIMUM_INCIDENT);
  for (var slot = 0u; slot < degree; slot++) {
    let face = loadTriangle(incidence[base + 2u + slot]);
    for (var corner = 0u; corner < 3u; corner++) {
      let word = prioritiesOffset + 2u * face[corner];
      if (PRIORITY_PASS == CLAIM_COST) {
        atomicMin(&priorities[word], cost);
      } else if (PRIORITY_PASS == CLAIM_EDGE) {
        if (atomicLoad(&priorities[word]) == cost) {
          atomicMin(&priorities[word + 1u], edgeRow);
        }
      } else if (atomicLoad(&priorities[word + 1u]) != edgeRow) {
        return false;
      }
    }
  }
  return true;
}
`;
