import{d as e}from"./construction-snapshot-DoJVhTks.js";import{t}from"./gpu-coo-to-csr-BKYZqoNQ.js";import{t as n}from"./gpu-scan-DYqXBYCv.js";import{t as r}from"./gpu-sort-DJW-ayr2.js";import{t as i}from"./binary-search-wgsl-KqEjkes6.js";import{a}from"./sorted-segment-sums-CXGMYNg_.js";import{s as o,t as s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as c,r as l}from"./wgsl-common-BKrfDSni.js";import{_ as u,x as d}from"./gpu-contributor-utils-OuVhDNj4.js";var f=1e-8,p=1e8,m=1e-6,h=2**-22,g=`
${c}
fn finiteVector(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}
fn maximumComponentMagnitude(value: vec3f) -> f32 {
  let magnitude = abs(value);
  return max(magnitude.x, max(magnitude.y, magnitude.z));
}
`,_=`
fn readTriangle(face: u32) -> vec3u {
  let first = trianglesOffset + 3u * face;
  return vec3u(triangles[first], triangles[first + 1u], triangles[first + 2u]);
}
`,v=`
fn readArea(face: u32) -> f32 {
  return geometry[geometryOffset + 8u * face + 3u];
}
fn readBasis(face: u32, corner: u32) -> vec3f {
  let first = geometryOffset + 8u * face;
  let basisOne = vec3f(geometry[first], geometry[first + 1u], geometry[first + 2u]);
  let basisTwo = vec3f(geometry[first + 4u], geometry[first + 5u], geometry[first + 6u]);
  if (corner == 1u) { return basisOne; }
  if (corner == 2u) { return basisTwo; }
  return -basisOne - basisTwo;
}
`,y=`
${_}
${g}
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
  if (scale < ${f} || scale > ${p}) { return invalid; }
  let first = edgeOne / scale;
  let second = edgeTwo / scale;
  let normal = cross(first, second);
  let doubleArea = length(normal);
  if (doubleArea < ${m}) { return invalid; }
  let third = edgeThree / scale;
  // Each diagonal is the squared opposite edge length divided by twice the scaled double area.
  // Each principal 2x2 minor is 1/4, so the product of the two nonzero eigenvalues is 3/4.
  let trace = (dot(first, first) + dot(second, second) + dot(third, third)) / (2.0 * doubleArea);
  let stiffnessSupported = 0.75 / (trace * trace) >= ${h};
  let unitNormal = normal / doubleArea;
  let inverseHeightScale = 1.0 / (doubleArea * scale);
  // The first basis has dot(edgeOne, basisOne) = 1 and dot(edgeTwo, basisOne) = 0.
  let basisOne = cross(second, unitNormal) * inverseHeightScale;
  let basisTwo = cross(unitNormal, first) * inverseHeightScale;
  return FaceGeometry(basisOne, basisTwo, (0.5 * doubleArea * scale) * scale, stiffnessSupported);
}
`,b=`
${_}
${v}
${g}
${l}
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
`,x=`
${v}
${g}
${l}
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
`,S=65535,C=131072,w=1e-16,T=0x2386f26fc10000,E=1e-12;function D(e,t){return e+9*t}function O(e){let t=`mesh-differential-operators`,{sourceVertex:n,timeStep:r}=e;return u(t,`sourceVertex`,n,0,65534),d(t,`timeStep`,r,Math.fround(w),Math.fround(T)),new Float32Array([n,r])}var k=`GPUMeshDifferentialOperators`,A=`
const INVALID_TRIANGLES: u32 = 0u;
const INCIDENT_LIMIT_EXCEEDED: u32 = 1u;
const STIFFNESS_UNSUPPORTED: u32 = 2u;
`;function j(c,l,u,d){let{positions:f,triangles:p,vertexValues:m,faceVectors:h,output:g}=d,x=f.length,S=p.length,C=S*9,w=D(x,S),T=x*x,E=e(c,`${u}-diagnostics`,`uint32`,3),O=e(c,`${u}-geometry`,`float32`,S*8),j=(t,n)=>e(c,`${u}-${t}`,`uint32`,n),N=j(`keys`,w),P=j(`element-ids`,w),F=j(`sorted-keys`,w),I=j(`sorted-elements`,w),L=j(`head-flags`,w),R=j(`head-offsets`,w),z=j(`entry-rows`,w),B=j(`entry-columns`,w),V=e(c,`${u}-entry-values`,`float32`,w),H=j(`incidences`,2*x),U=`
const VERTEX_COUNT: u32 = ${x}u;
const FACE_ELEMENT_COUNT: u32 = ${C}u;
const INVALID_KEY: u32 = ${T}u;
const MAXIMUM_INCIDENT_TRIANGLES: u32 = 128u;
`;l.push(s(c,{id:`${u}-clear-diagnostics`,operation:k,view:E,type:`u32`,value:`0u`}),o(c,{id:`${u}-face-geometry`,operation:k,invocationCount:S,bindings:[{name:`positions`,view:f,type:`f32`,access:`read`},{name:`triangles`,view:p,type:`u32`,access:`read`},{name:`geometry`,view:O,type:`f32`,access:`read_write`},{name:`diagnostics`,view:E,type:`atomic<u32>`,access:`read_write`}],declarations:U+A+y,body:`
  let face = getFaceGeometry(readTriangle(index));
  let first = geometryOffset + 8u * index;
  geometry[first] = face.basisOne.x;
  geometry[first + 1u] = face.basisOne.y;
  geometry[first + 2u] = face.basisOne.z;
  geometry[first + 3u] = face.area;
  geometry[first + 4u] = face.basisTwo.x;
  geometry[first + 5u] = face.basisTwo.y;
  geometry[first + 6u] = face.basisTwo.z;
  geometry[first + 7u] = 0.0;
  if (face.area == 0.0) {
    atomicAdd(&diagnostics[diagnosticsOffset + INVALID_TRIANGLES], 1u);
  } else if (!face.stiffnessSupported) {
    atomicStore(&diagnostics[diagnosticsOffset + STIFFNESS_UNSUPPORTED], 1u);
  }`}),o(c,{id:`${u}-element-keys`,operation:k,invocationCount:w,bindings:[{name:`triangles`,view:p,type:`u32`,access:`read`},{name:`geometry`,view:O,type:`f32`,access:`read`},{name:`keys`,view:N,type:`u32`,access:`read_write`},{name:`elementIds`,view:P,type:`u32`,access:`read_write`}],declarations:U+_+v,body:`
  var key = INVALID_KEY;
  if (index >= FACE_ELEMENT_COUNT) {
    let vertex = index - FACE_ELEMENT_COUNT;
    key = vertex * VERTEX_COUNT + vertex;
  } else {
    let face = index / 9u;
    let element = index % 9u;
    if (readArea(face) > 0.0) {
      let corners = readTriangle(face);
      key = corners[element / 3u] * VERTEX_COUNT + corners[element % 3u];
    }
  }
  keys[keysOffset + index] = key;
  elementIds[elementIdsOffset + index] = index;`}),...new r({id:`${u}-sort-elements`,keys:N,values:P,outputKeys:F,outputValues:I,keyBits:a(T)}).getCommandNodes(c),o(c,{id:`${u}-mark-runs`,operation:k,invocationCount:w,bindings:[{name:`sortedKeys`,view:F,type:`u32`,access:`read`},{name:`headFlags`,view:L,type:`u32`,access:`read_write`}],declarations:U,body:`
  let key = sortedKeys[sortedKeysOffset + index];
  var beginsRun = key < INVALID_KEY;
  if (index > 0u) {
    beginsRun = beginsRun && key != sortedKeys[sortedKeysOffset + index - 1u];
  }
  headFlags[headFlagsOffset + index] = u32(beginsRun);`}),...new n({id:`${u}-scan-runs`,input:L,output:R,mode:`exclusive`}).getCommandNodes(c),o(c,{id:`${u}-initialize-entries`,operation:k,invocationCount:w,bindings:[{name:`entryRows`,view:z,type:`u32`,access:`read_write`},{name:`entryColumns`,view:B,type:`u32`,access:`read_write`},{name:`entryValues`,view:V,type:`f32`,access:`read_write`}],declarations:U,body:`
  entryRows[entryRowsOffset + index] = VERTEX_COUNT;
  entryColumns[entryColumnsOffset + index] = 0u;
  entryValues[entryValuesOffset + index] = 0.0;`}),o(c,{id:`${u}-assemble-stiffness`,operation:k,invocationCount:w,bindings:[{name:`sortedKeys`,view:F,type:`u32`,access:`read`},{name:`sortedElements`,view:I,type:`u32`,access:`read`},{name:`geometry`,view:O,type:`f32`,access:`read`},{name:`headOffsets`,view:R,type:`u32`,access:`read`},{name:`entryRows`,view:z,type:`u32`,access:`read_write`},{name:`entryColumns`,view:B,type:`u32`,access:`read_write`},{name:`entryValues`,view:V,type:`f32`,access:`read_write`},{name:`diagnostics`,view:E,type:`atomic<u32>`,access:`read_write`}],declarations:U+v+A,body:`
  let key = sortedKeys[sortedKeysOffset + index];
  if (key == INVALID_KEY) { return; }
  if (index > 0u) {
    if (sortedKeys[sortedKeysOffset + index - 1u] == key) { return; }
  }
  var stiffness = 0.0;
  var lostDiagonal = false;
  let diagonal = key / VERTEX_COUNT == key % VERTEX_COUNT;
  // All runs are bounded by their diagonal incidence count, certified in the mass pass.
  for (var incidence = 0u; incidence <= MAXIMUM_INCIDENT_TRIANGLES; incidence++) {
    let slot = index + incidence;
    if (slot >= INVOCATION_COUNT) { break; }
    if (sortedKeys[sortedKeysOffset + slot] != key) { break; }
    let element = sortedElements[sortedElementsOffset + slot];
    if (element >= FACE_ELEMENT_COUNT) { break; }
    let face = element / 9u;
    let cornerPair = element % 9u;
    // Piecewise-linear FEM stiffness: area * grad(lambda_row) dot grad(lambda_column).
    // This equals minus one half of the opposite cotangent off the diagonal.
    let contribution = readArea(face) * dot(
      readBasis(face, cornerPair / 3u), readBasis(face, cornerPair % 3u)
    );
    let sum = stiffness + contribution;
    if (diagonal && stiffness > 0.0 && contribution > 0.0) {
      let sumBits = bitcast<u32>(sum);
      lostDiagonal = lostDiagonal || sumBits == bitcast<u32>(max(stiffness, contribution));
    }
    stiffness = sum;
  }
  if (lostDiagonal) {
    atomicStore(&diagnostics[diagnosticsOffset + STIFFNESS_UNSUPPORTED], 1u);
  }
  let destination = headOffsets[headOffsetsOffset + index];
  entryRows[entryRowsOffset + destination] = key / VERTEX_COUNT;
  entryColumns[entryColumnsOffset + destination] = key % VERTEX_COUNT;
  entryValues[entryValuesOffset + destination] = stiffness;`}),...new t({id:`${u}-csr`,rowIndices:z,columnIndices:B,values:V,rows:x,rowOffsets:g.laplacian.rowOffsets,outputColumnIndices:g.laplacian.columnIndices,outputValues:g.laplacian.values}).getCommandNodes(c),o(c,{id:`${u}-assemble-mass`,operation:k,invocationCount:x,bindings:[{name:`sortedKeys`,view:F,type:`u32`,access:`read`},{name:`sortedElements`,view:I,type:`u32`,access:`read`},{name:`geometry`,view:O,type:`f32`,access:`read`},{name:`diagnostics`,view:E,type:`atomic<u32>`,access:`read_write`},{name:`incidences`,view:H,type:`u32`,access:`read_write`},{name:`mass`,view:g.mass,type:`f32`,access:`read_write`}],declarations:U+A+v+i(`sortedKeys`),body:`
  let diagonalKey = index * VERTEX_COUNT + index;
  let first = lowerBoundSortedKeys(0u, ${w}u, diagonalKey);
  let end = upperBoundSortedKeys(first, ${w}u, diagonalKey);
  // The stable sort places the one explicit diagonal after all its face incidence entries.
  let faceCount = end - first - 1u;
  if (faceCount > MAXIMUM_INCIDENT_TRIANGLES) {
    atomicStore(&diagnostics[diagnosticsOffset + INCIDENT_LIMIT_EXCEEDED], 1u);
  }
  let boundedCount = min(faceCount, MAXIMUM_INCIDENT_TRIANGLES);
  incidences[incidencesOffset + 2u * index] = first;
  incidences[incidencesOffset + 2u * index + 1u] = boundedCount;
  var meshMass = 0.0;
  for (var incidence = 0u; incidence < MAXIMUM_INCIDENT_TRIANGLES; incidence++) {
    if (incidence >= boundedCount) { break; }
    let face = sortedElements[sortedElementsOffset + first + incidence] / 9u;
    meshMass += readArea(face) / 3.0;
  }
  mass[massOffset + index] = meshMass;`}),o(c,{id:`${u}-assembly-status`,operation:k,invocationCount:1,bindings:[{name:`diagnostics`,view:E,type:`u32`,access:`read`},{name:`code`,view:g.status.code,type:`u32`,access:`read_write`},{name:`complete`,view:g.status.complete,type:`u32`,access:`read_write`},{name:`invalidCount`,view:g.status.invalidCount,type:`u32`,access:`read_write`}],declarations:A,body:`
  let invalid = diagnostics[diagnosticsOffset + INVALID_TRIANGLES];
  let exceeded = diagnostics[diagnosticsOffset + INCIDENT_LIMIT_EXCEEDED];
  let numericallyUnsupported = diagnostics[diagnosticsOffset + STIFFNESS_UNSUPPORTED] != 0u;
  code[codeOffset] = select(select(0u, 2u, numericallyUnsupported), 1u, exceeded != 0u);
  complete[completeOffset] = u32(invalid == 0u && exceeded == 0u && !numericallyUnsupported);
  invalidCount[invalidCountOffset] = invalid;`})),m&&g.gradient&&l.push(o(c,{id:`${u}-gradient`,operation:k,invocationCount:S,bindings:[{name:`triangles`,view:p,type:`u32`,access:`read`},{name:`geometry`,view:O,type:`f32`,access:`read`},{name:`vertexValues`,view:m,type:`f32`,access:`read`},{name:`gradient`,view:g.gradient,type:`f32`,access:`read_write`}],declarations:b,body:`
  let value = getGradient(index);
  let result = select(vec3f(getNaN()), value, finiteVector(value));
  let first = gradientOffset + 3u * index;
  gradient[first] = result.x;
  gradient[first + 1u] = result.y;
  gradient[first + 2u] = result.z;`}));let W={geometry:O,sortedElements:I,incidences:H,entryRows:z,diagnostics:E};return h&&g.divergence&&l.push(M(c,{id:`${u}-divergence`,vertexCount:x,faceElementCount:C,assembly:W,faceVectors:h,mass:g.mass,result:g.divergence})),W}function M(e,t){let{id:n,vertexCount:r,faceElementCount:i,assembly:a,faceVectors:s,mass:c,result:l}=t;return o(e,{id:n,operation:k,invocationCount:r,bindings:[{name:`geometry`,view:a.geometry,type:`f32`,access:`read`},{name:`sortedElements`,view:a.sortedElements,type:`u32`,access:`read`},{name:`incidences`,view:a.incidences,type:`u32`,access:`read`},{name:`faceField`,view:s,type:`f32`,access:`read`},{name:`diagnostics`,view:a.diagnostics,type:`u32`,access:`read`},...c?[{name:`mass`,view:c,type:`f32`,access:`read`}]:[],{name:`result`,view:l,type:`f32`,access:`read_write`}],declarations:`
const FACE_ELEMENT_COUNT: u32 = ${i}u;
const MAXIMUM_INCIDENT_TRIANGLES: u32 = 128u;
${A}
${x}`,body:`
  var value = ${c?`getNaN()`:`0.0`};
  if (diagnostics[diagnosticsOffset + INCIDENT_LIMIT_EXCEEDED] == 0u) {
    ${c?`
    let vertexMass = mass[massOffset + index];
    if (vertexMass > 0.0) {
      let divergence = -getIntegratedGradientAdjoint(index) / vertexMass;
      if (isFiniteValue(divergence)) { value = divergence; }
    }`:`value = getIntegratedGradientAdjoint(index);`}
  }
  result[resultOffset + index] = value;`})}export{E as a,S as c,D as d,b as f,M as i,w as l,k as n,T as o,j as r,C as s,A as t,O as u};