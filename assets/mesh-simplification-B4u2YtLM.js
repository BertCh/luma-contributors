import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,M as r,N as i,_ as a,j as o,v as s,w as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as u}from"./spatial-context-DmS4L1rK.js";import{d,n as f}from"./construction-snapshot-DoJVhTks.js";import{a as p,i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as h}from"./gpu-indexed-mesh-DbjwLq6N.js";import{t as g}from"./indexed-mesh-cartesian-frame-CqFbQEpn.js";import{n as _}from"./representation-frame-Bqfzy5Xr.js";import{t as v}from"./gpu-scan-DYqXBYCv.js";import{d as ee,s as te}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as ne}from"./wgsl-common-BKrfDSni.js";import{n as y}from"./define-run-CmSjKmXo.js";import{a as b}from"./pointer-overlay-BrluZLp7.js";import{Nf as x}from"./entry-preview-BpX85BBF.js";var S=131072,C=262144,w=2**20,T=2**24;function E(t){let n=`mesh-simplification`;l(n,`maximumError`,t,0,T),e(n,t>=0&&t<=T,`maximumError must be in [0, ${T}]`);let r=Float32Array.of(t);return r[0]>t&&new Uint32Array(r.buffer)[0]--,r}var D=34,O=`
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
`,k=`
${O}
fn canProcessInput() -> bool {
  return atomicLoad(&state[stateOffset + INPUT_INCOMPLETE]) == 0u &&
    atomicLoad(&state[stateOffset + INVALID_PARAMETER]) == 0u;
}
`,A=`
${O}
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
`,j=`
const MAXIMUM_INCIDENT: u32 = 32u;
const INCIDENT_STRIDE: u32 = ${D}u;
fn incidentBase(vertex: u32) -> u32 {
  return incidenceOffset + vertex * INCIDENT_STRIDE;
}
`,M=`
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
`,N=`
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
  return all(magnitudes <= vec3<u32>(bitcast<u32>(${w}.0f))) &&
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
`,P=`
${k}
${j}
${M}
const QUADRIC_STRIDE: u32 = 6u;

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
`,F=`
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
`,I=`
const CANDIDATE_STRIDE: u32 = 5u;
fn candidateBase(edgeRow: u32) -> u32 {
  return candidatesOffset + edgeRow * CANDIDATE_STRIDE;
}
`,re=`
${k}
${j}
${M}
${N}
${I}
const QUADRIC_STRIDE: u32 = 6u;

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
`,ie=`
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
`,ae=`
${j}
${M}
${I}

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
`,L=8;function R(n,r,i,a){e(r,n.device.limits.maxStorageBuffersPerShaderStage>=L,`device.limits.maxStorageBuffersPerShaderStage must be at least ${L}`);for(let[e,o]of[[`incidence`,Math.max(i,1)*D],[`edge candidates`,Math.max(3*a,1)*5],[`state`,13]])t(n.device,r,e,o*Uint32Array.BYTES_PER_ELEMENT,`reduce mesh view capacities`)}function z(e,t,n,r,i){let a=n.positions.length,o=n.triangles.length,s=3*o,c=Math.max(a,1),l=Math.max(o,1),u=n.status,f=i.status,p=`${t}-internal`,m=(t,n)=>d(e,`${p}-${t}`,`uint32`,n),h=m(`state`,13),g=m(`incidence`,c*D),_=m(`candidates`,Math.max(s,1)*5),y=m(`priorities`,2*c),b=m(`representatives`,2*c),x=m(`vertex-flags`,c),S=m(`vertex-offsets`,c),C=m(`triangle-flags`,l),w=m(`triangle-offsets`,l),E=d(e,`${p}-quadrics`,`float32`,c*6),L=d(e,`${p}-normals`,`float32x3`,l),R=a>0?n.positions:d(e,`${p}-empty-positions`,`float32x3`,1),z=o>0?n.triangles:d(e,`${p}-empty-triangles`,`uint32x3`,1),B=ee,V=B(`state`,h,`atomic`),H=B(`state`,h,`read_write`),U=B(`state`,h),W={...B(`positions`,R),type:`u32`},G=B(`triangles`,z),K=B(`candidates`,_),q=B(`incidence`,g),J=B(`representatives`,b),Y=[];function X(n,r,i,a,o,s){Y.push(te(e,{id:`${t}-${n}`,operation:t,variant:n,invocationCount:r,bindings:i,declarations:a,body:o,constants:s}))}X(`initialize`,1,[H,B(`parameters`,r),B(`vertexCountIn`,u.vertexCount),B(`requiredVertexCountIn`,u.requiredVertexCount),B(`triangleCountIn`,u.count),B(`requiredTriangleCountIn`,u.requiredCount),B(`overflowIn`,u.overflow),B(`completeIn`,u.complete)],`
${O}
${ne}
override VERTEX_CAPACITY: u32;
override TRIANGLE_CAPACITY: u32;
const STATE_LENGTH: u32 = 13u;
`,`
  for (var word = 0u; word < STATE_LENGTH; word++) { state[stateOffset + word] = 0u; }
  let vertices = vertexCountIn[vertexCountInOffset];
  let faces = triangleCountIn[triangleCountInOffset];
  if (completeIn[completeInOffset] != 1u || overflowIn[overflowInOffset] != 0u ||
      vertices > VERTEX_CAPACITY || faces > TRIANGLE_CAPACITY || (vertices < 3u && faces != 0u) ||
      vertices != requiredVertexCountIn[requiredVertexCountInOffset] ||
      faces != requiredTriangleCountIn[requiredTriangleCountInOffset]) {
    state[stateOffset + INPUT_INCOMPLETE] = 1u;
  } else {
    state[stateOffset + LIVE_VERTICES] = vertices;
    state[stateOffset + LIVE_TRIANGLES] = faces;
  }
  let limit = parameters[parametersOffset];
  let limitBits = bitcast<u32>(limit);
  if (!isFiniteValue(limit) ||
      (limitBits > 0x80000000u) || limit > ${T}.0) {
    state[stateOffset + INVALID_PARAMETER] = 1u;
  }
`,{VERTEX_CAPACITY:a,TRIANGLE_CAPACITY:o}),u.iterationLimitReached!==void 0&&X(`check-smoothing`,1,[H,B(`smoothingLimit`,u.iterationLimitReached)],O,`
  if (smoothingLimit[smoothingLimitOffset] != 0u) { state[stateOffset + INPUT_INCOMPLETE] = 1u; }
`),X(`initialize-vertices`,c,[V,W,B(`incidence`,g,`read_write`),B(`priorities`,y,`read_write`),B(`representatives`,b,`read_write`)],`
${k}
${j}
${N}
`,`
  incidence[incidentBase(index)] = 0u;
  priorities[prioritiesOffset + 2u * index] = MISSING;
  priorities[prioritiesOffset + 2u * index + 1u] = MISSING;
  representatives[representativesOffset + 2u * index] = index;
  representatives[representativesOffset + 2u * index + 1u] = MISSING;
  if (canProcessInput() && index < atomicLoad(&state[stateOffset + LIVE_VERTICES]) &&
      !isStoredPositionValid(loadPositionBits(index))) {
    atomicAdd(&state[stateOffset + INVALID_COUNT], 1u);
  }
`),X(`scatter-faces`,o,[V,W,G,B(`incidence`,g,`atomic`),B(`normals`,L,`read_write`)],`
${k}
${j}
${N}
${M}
`,`
  if (!canProcessInput() || atomicLoad(&state[stateOffset + INVALID_COUNT]) != 0u ||
      index >= atomicLoad(&state[stateOffset + LIVE_TRIANGLES])) { return; }
  let face = loadTriangle(index);
  if (any(face >= vec3<u32>(atomicLoad(&state[stateOffset + LIVE_VERTICES]))) ||
      face.x == face.y || face.y == face.z || face.z == face.x) {
    atomicAdd(&state[stateOffset + INVALID_TRIANGLE_COUNT], 1u);
    return;
  }
  let normal = getFaceNormal(loadPosition(face.x), loadPosition(face.y), loadPosition(face.z));
  if (all(normal == vec3<f32>(0.0))) {
    atomicAdd(&state[stateOffset + INVALID_TRIANGLE_COUNT], 1u);
    return;
  }
  let word = normalsOffset + 3u * index;
  normals[word] = normal.x;
  normals[word + 1u] = normal.y;
  normals[word + 2u] = normal.z;
  for (var corner = 0u; corner < 3u; corner++) {
    let base = incidentBase(face[corner]);
    let slot = atomicAdd(&incidence[base], 1u);
    if (slot < MAXIMUM_INCIDENT) {
      atomicStore(&incidence[base + 2u + slot], index);
    } else {
      atomicStore(&state[stateOffset + CANDIDATE_OVERFLOW], 1u);
    }
  }
`),X(`build-vertex-quadrics-and-links`,a,[V,G,B(`incidence`,g,`read_write`),B(`normals`,L),B(`quadrics`,E,`read_write`)],P,F),X(`evaluate-candidates`,s,[V,W,G,q,B(`quadrics`,E),B(`candidates`,_,`read_write`),B(`parameters`,r)],re,ie);for(let[e,t]of[`claim-costs`,`break-ties`,`select-independent-edges`].entries()){let n=e===2;X(t,s,[K,G,q,B(`priorities`,y,`atomic`),...n?[V,B(`representatives`,b,`read_write`)]:[]],`
${O}
${ae}
`,`
  let candidate = candidateBase(index);
  let cost = candidates[candidate];
  if (cost == MISSING) { return; }
  let endpoints = getEdgeEndpoints(loadTriangle(index / 3u), index % 3u);
  if (!processFootprint(endpoints.x, cost, index) ||
      !processFootprint(endpoints.y, cost, index)) { return; }
  ${n?`
  // Winners share no vertex in their closed stars, so both writes have a unique writer.
  representatives[representativesOffset + 2u * endpoints.y] = endpoints.x;
  representatives[representativesOffset + 2u * endpoints.x + 1u] = index;
  atomicAdd(&state[stateOffset + COLLAPSE_COUNT], 1u);
  atomicMax(&state[stateOffset + MAXIMUM_DISPLACEMENT], candidates[candidate + 1u]);
`:``}
`,{PRIORITY_PASS:e})}X(`mark-vertices`,c,[U,J,B(`flags`,x,`read_write`)],A,`
  var keep = false;
  if (canPublish() && index < state[stateOffset + LIVE_VERTICES]) {
    keep = representatives[representativesOffset + 2u * index] == index;
  }
  flags[flagsOffset + index] = select(0u, 1u, keep);
`);let Z=`
${M}
fn remapTriangle(face: vec3<u32>) -> vec3<u32> {
  return vec3<u32>(representatives[representativesOffset + 2u * face.x],
    representatives[representativesOffset + 2u * face.y],
    representatives[representativesOffset + 2u * face.z]);
}
`;return X(`mark-triangles`,l,[U,J,G,B(`flags`,C,`read_write`)],`
${A}
${Z}
`,`
  var keep = false;
  if (canPublish() && index < state[stateOffset + LIVE_TRIANGLES]) {
    let face = remapTriangle(loadTriangle(index));
    keep = face.x != face.y && face.y != face.z && face.z != face.x;
  }
  flags[flagsOffset + index] = select(0u, 1u, keep);
`),Y.push(...new v({id:`${p}-scan-vertices`,input:x,output:S}).getCommandNodes(e)),Y.push(...new v({id:`${p}-scan-triangles`,input:C,output:w}).getCommandNodes(e)),a>0&&X(`emit-vertices`,a,[U,J,W,K,B(`offsets`,S),B(`positionsOut`,i.positions,`read_write`),B(`sourcesOut`,i.vertexSourceRows,`read_write`),B(`remapOut`,i.remap,`read_write`)],`
${A}
${N}
${I}
`,`
  remapOut[remapOutOffset + index] = MISSING;
  if (!canPublish() || index >= state[stateOffset + LIVE_VERTICES]) { return; }
  let representative = representatives[representativesOffset + 2u * index];
  let compactRow = offsets[offsetsOffset + representative];
  remapOut[remapOutOffset + index] = compactRow;
  if (representative != index) { return; }
  let edgeRow = representatives[representativesOffset + 2u * index + 1u];
  var point = loadPosition(index);
  if (edgeRow != MISSING) {
    let word = candidateBase(edgeRow) + 2u;
    point = bitcast<vec3<f32>>(vec3<u32>(candidates[word], candidates[word + 1u], candidates[word + 2u]));
  }
  let word = positionsOutOffset + 3u * compactRow;
  positionsOut[word] = point.x;
  positionsOut[word + 1u] = point.y;
  positionsOut[word + 2u] = point.z;
  sourcesOut[sourcesOutOffset + compactRow] = index;
`),o>0&&X(`emit-triangles`,o,[G,J,B(`flags`,C),B(`vertexOffsets`,S),B(`triangleOffsets`,w),B(`trianglesOut`,i.triangles,`read_write`),B(`sourcesOut`,i.triangleSourceRows,`read_write`)],Z,`
  if (flags[flagsOffset + index] == 0u) { return; }
  let face = remapTriangle(loadTriangle(index));
  let compactRow = triangleOffsets[triangleOffsetsOffset + index];
  let word = trianglesOutOffset + 3u * compactRow;
  trianglesOut[word] = vertexOffsets[vertexOffsetsOffset + face.x];
  trianglesOut[word + 1u] = vertexOffsets[vertexOffsetsOffset + face.y];
  trianglesOut[word + 2u] = vertexOffsets[vertexOffsetsOffset + face.z];
  sourcesOut[sourcesOutOffset + compactRow] = index;
`),X(`totals`,1,[H,B(`vertexFlags`,x),B(`vertexOffsets`,S),B(`triangleFlags`,C),B(`triangleOffsets`,w)],`
${O}
override LAST_VERTEX_ROW: u32;
override LAST_TRIANGLE_ROW: u32;
`,`
  state[stateOffset + OUTPUT_VERTICES] = vertexOffsets[vertexOffsetsOffset + LAST_VERTEX_ROW] +
    vertexFlags[vertexFlagsOffset + LAST_VERTEX_ROW];
  state[stateOffset + OUTPUT_TRIANGLES] = triangleOffsets[triangleOffsetsOffset + LAST_TRIANGLE_ROW] +
    triangleFlags[triangleFlagsOffset + LAST_TRIANGLE_ROW];
`,{LAST_VERTEX_ROW:c-1,LAST_TRIANGLE_ROW:l-1}),X(`publish-geometry`,1,[U,B(`verticesOut`,f.vertexCount,`read_write`),B(`requiredVerticesOut`,f.requiredVertexCount,`read_write`),B(`facesOut`,f.count,`read_write`),B(`requiredFacesOut`,f.requiredCount,`read_write`),B(`overflowOut`,f.overflow,`read_write`),B(`completeOut`,f.complete,`read_write`)],A,`
  let vertices = state[stateOffset + OUTPUT_VERTICES];
  let faces = state[stateOffset + OUTPUT_TRIANGLES];
  verticesOut[verticesOutOffset] = vertices;
  requiredVerticesOut[requiredVerticesOutOffset] = vertices;
  facesOut[facesOutOffset] = faces;
  requiredFacesOut[requiredFacesOutOffset] = faces;
  overflowOut[overflowOutOffset] = 0u;
  completeOut[completeOutOffset] = select(0u, 1u, isComplete());
`),X(`publish-diagnostics`,1,[U,B(`candidateOverflowOut`,f.candidateOverflow,`read_write`),B(`inputIncompleteOut`,f.inputIncomplete,`read_write`),B(`invalidCountOut`,f.invalidCount,`read_write`),B(`approximationOut`,f.approximation,`read_write`),B(`collapseCountOut`,f.collapseCount,`read_write`),B(`errorLimitOut`,f.errorLimitReached,`read_write`),B(`displacementOut`,i.maximumDisplacement,`read_write`)],A,`
  candidateOverflowOut[candidateOverflowOutOffset] = state[stateOffset + CANDIDATE_OVERFLOW];
  inputIncompleteOut[inputIncompleteOutOffset] = state[stateOffset + INPUT_INCOMPLETE];
  invalidCountOut[invalidCountOutOffset] = state[stateOffset + INVALID_COUNT] +
    state[stateOffset + INVALID_TRIANGLE_COUNT] + state[stateOffset + INVALID_LINK_COUNT];
  let collapses = state[stateOffset + COLLAPSE_COUNT];
  approximationOut[approximationOutOffset] = select(0u, 1u, collapses != 0u);
  collapseCountOut[collapseCountOutOffset] = collapses;
  errorLimitOut[errorLimitOutOffset] = state[stateOffset + ERROR_LIMIT_REACHED];
  displacementOut[displacementOutOffset] = bitcast<f32>(
    select(0x7fc00000u, state[stateOffset + MAXIMUM_DISPLACEMENT], canPublish())
  );
`),Y}var B=[`vertexCount`,`requiredVertexCount`,`count`,`requiredCount`,`overflow`,`complete`],V=[`candidateOverflow`,`inputIncomplete`,`invalidCount`,`approximation`,`collapseCount`,`errorLimitReached`],H=[...B,...V],U=class{id;spatialContext;mesh;estimatedCommandNodeCount;input;parameters;output;constructor(t){let{id:n=`mesh-simplification`,input:r,spatialContext:a,parameters:l,output:u}=f(t,[`id`,`input`,`spatialContext`,`parameters`,`output`]);this.id=n,this.input=new h(n,r),this.spatialContext=q(n,this.input.frame,a),G(n,this.input.positions.length,this.input.triangles.length),o(l,[`float32`],`${n} parameters`,n),i(n,`parameters`,l,1),this.parameters=l,e(n,u!=null,`output must supply caller-owned views`);let d=f(u,[`positions`,`triangles`,`vertexSourceRows`,`triangleSourceRows`,`remap`,`maximumDisplacement`,`status`]),p=W(n,d.status);this.output=Object.freeze({...d,status:p}),this.mesh=new h(n,{frame:a===void 0?this.input.frame:{...this.input.frame,spatialContext:this.spatialContext},positions:d.positions,triangles:d.triangles,vertexSourceRows:d.vertexSourceRows,triangleSourceRows:d.triangleSourceRows,status:f(p,B)});let g=this.input.positions.length,_=this.input.triangles.length;K(n,g,_,d.positions.length,d.triangles.length);for(let[e,t,r]of[[`vertexSourceRows`,d.vertexSourceRows,d.positions.length],[`triangleSourceRows`,d.triangleSourceRows,d.triangles.length],[`remap`,d.remap,g]])o(t,[`uint32`],`${n} output.${e}`,n),i(n,`output.${e}`,t,r);o(d.maximumDisplacement,[`float32`],`${n} output.maximumDisplacement`,n),i(n,`output.maximumDisplacement`,d.maximumDisplacement,1);for(let e of V)o(p[e],[`uint32`],`${n} output.status.${e}`,n),i(n,`output.status.${e}`,p[e],1);let v=this.getOutputViews();c(n,v,this.getInputViews()),m(n,v,{separateDispatches:!0});for(let e of[[`output.positions`,`output.vertexSourceRows`,`output.remap`],[`output.triangles`,`output.triangleSourceRows`],B.map(e=>`output.status.${e}`),[...V.map(e=>`output.status.${e}`),`output.maximumDisplacement`]]){let t=Object.fromEntries(e.map(e=>[e,v[e]]));m(n,J(t),{strictAlignedBindings:!0})}this.estimatedCommandNodeCount=48,s(n,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,input:r,parameters:i,output:a}=this,{"input.normals":o,"input.vertexSourceRows":s,"input.triangleSourceRows":c,...l}=this.getInputViews();n(t,e,[o,s,c]);let u={...l,...this.getOutputViews()};return n(t,e,Object.values(u)),p(e,t,J(u)),R(e,t,r.positions.length,r.triangles.length),z(e,t,r,i,a)}getInputViews(){let{input:e,parameters:t}=this;return{parameters:t,"input.positions":e.positions,"input.triangles":e.triangles,"input.normals":e.normals,"input.vertexSourceRows":e.vertexSourceRows,"input.triangleSourceRows":e.triangleSourceRows,...Object.fromEntries(Object.entries(e.status).map(([e,t])=>[`input.status.${e}`,t]))}}getOutputViews(){let{status:e,...t}=this.output;return{...Object.fromEntries(Object.entries(t).map(([e,t])=>[`output.${e}`,t])),...Object.fromEntries(Object.entries(e).map(([e,t])=>[`output.status.${e}`,t]))}}};function W(t,n){return e(t,typeof n==`object`&&!!n,`output.status must supply scalar destinations`),r(t,n,H,e=>`output.status.${String(e)} is unsupported; use ${H.join(`, `)}`),f(n,H)}function G(e,t,n){a(e,`input.positions.length`,t,0,S),a(e,`input.triangles.length`,n,0,C)}function K(e,t,n,r,i){a(e,`output.positions.length`,r,t,S),a(e,`output.triangles.length`,i,n,C)}function q(e,t,n){let r=u(`${e} spatialContext`,n??t.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],units:[`native`,`meters`,`kilometers`]}),i={...t,spatialContext:r};return n!==void 0&&t.spatialContext!==void 0&&_(e,t,i),g(e,i,r),r}function J(e){return Object.fromEntries(Object.entries(e).filter(([,e])=>e!==void 0&&e.length>0))}var Y=Float32Array.of(0,0,0,2,0,0,0,2,0,2,2,0,6,0,0,3,0,0,3,3,0,3,0,3,3,3,3),X=Uint32Array.of(0,1,2,1,3,2,4,5,6,5,7,6,7,8,6),Z=Y.length/3,Q=X.length/3;function $(e,t){let n=new Float32Array(e.length/3*2);for(let r=0;r<e.length/3;r++){let[i,a,o]=e.subarray(3*r,3*r+3);n[2*r]=t*(.1+.8*(i+.65*o)/6),n[2*r+1]=.19+.16*(a+.35*o)}return n}var oe=y({parameters:x,caption:`One collapse round on synthetic planar and folded patches. Faint edges show the input.`,createInputs:({world:e})=>({worldWidth:e.width}),build(e,{worldWidth:t}){let n=e.upload(`mesh-input-positions`,`float32x3`,Y),r=e.upload(`mesh-input-triangles`,`uint32x3`,X),i=(t,n)=>e.upload(`mesh-input-${t}`,`uint32`,Uint32Array.of(n)).view,a=t=>e.allocate(`mesh-output-${t}`,`uint32`,1),o=e.allocate(`mesh-positions`,`float32x3`,Z),s=e.allocate(`mesh-triangles`,`uint32x3`,Q),c=a(`count`),l=e.allocate(`mesh-parameters`,`float32`,1);return e.graph.add(new U({input:{frame:{id:`collapse-preview`,axes:[`x`,`y`,`z`],units:[`native`,`native`,`native`]},positions:n.view,triangles:r.view,status:{vertexCount:i(`vertex-count`,Z),requiredVertexCount:i(`required-vertex-count`,Z),count:i(`count`,Q),requiredCount:i(`required-count`,Q),overflow:i(`overflow`,0),complete:i(`complete`,1)}},parameters:l.view,output:{positions:o.view,triangles:s.view,vertexSourceRows:e.allocate(`vertex-source-rows`,`uint32`,Z).view,triangleSourceRows:e.allocate(`triangle-source-rows`,`uint32`,Q).view,remap:e.allocate(`vertex-remap`,`uint32`,Z).view,maximumDisplacement:e.allocate(`maximum-displacement`,`float32`,1).view,status:{vertexCount:a(`vertex-count`).view,requiredVertexCount:a(`required-vertex-count`).view,count:c.view,requiredCount:a(`required-count`).view,overflow:a(`overflow`).view,complete:a(`complete`).view,candidateOverflow:a(`candidate-overflow`).view,inputIncomplete:a(`input-incomplete`).view,invalidCount:a(`invalid-count`).view,approximation:a(`approximation`).view,collapseCount:a(`collapse-count`).view,errorLimitReached:a(`error-limit-reached`).view}}})),{outputs:{inputProjected:e.upload(`mesh-input-projected`,`float32x2`,$(Y,t)),inputTriangles:r,positions:o,triangles:s,triangleCount:c},update:({maximumError:e})=>l.write(E(e))}},async afterRun({inputs:e,outputs:t,read:n,upload:r}){let[i,a,o]=await Promise.all([n(t.positions),n(t.triangles),n(t.triangleCount)]),s=new Float32Array(i.buffer,i.byteOffset,i.byteLength/4),c=new Uint32Array(a.buffer,a.byteOffset,a.byteLength/4),l=new Uint32Array(o.buffer,o.byteOffset,1)[0];return{positions:r(`mesh-output-projected`,`float32x2`,$(s,e.worldWidth)),triangles:r(`mesh-output-indices`,`uint32x3`,c),count:l}},interaction:b(x,{kind:`reach`,hint:`set error limit`,x:`maximumError`,decorate:(e,t)=>({glyphs:[{shape:`dot`,at:[t.x,t.y]}]})}),draw:({outputs:e,extra:t})=>[{layer:`triangles`,context:!0,positions:e.inputProjected,triangles:e.inputTriangles,count:Q,alpha:.55},...t?[{layer:`triangles`,positions:t.positions,triangles:t.triangles,count:t.count}]:[]]});export{oe as default};