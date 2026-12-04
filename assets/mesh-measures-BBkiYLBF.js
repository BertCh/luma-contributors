import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{t as n}from"./validate-writable-import-handles-G4nkyxoD.js";import{d as r,n as i,r as a}from"./construction-snapshot-DoJVhTks.js";import{C as o,D as s,N as c,_ as l,j as u,v as d,w as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as p,i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as h}from"./gpu-indexed-mesh-DbjwLq6N.js";import{t as g}from"./indexed-mesh-cartesian-frame-CqFbQEpn.js";import{t as _}from"./gpu-reduction-3lRYdrui.js";import{t as v}from"./gpu-sort-DJW-ayr2.js";import{t as y}from"./binary-search-wgsl-KqEjkes6.js";import{a as b}from"./sorted-segment-sums-CXGMYNg_.js";import{p as x,r as S}from"./wgsl-common-BKrfDSni.js";import{d as C,s as w,t as T}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as E}from"./mesh-component-labeling-CjX7ejLy.js";import{n as D,t as O}from"./exact-orientation-wgsl-Dp1z44NC.js";import{n as k}from"./define-run-CmSjKmXo.js";import{Ff as A}from"./entry-preview-BpX85BBF.js";var j=2**23,M=2**20,N=2**30,P=2**-120,F=-123,I=[`vertexCount`,`count`,`requiredVertexCount`,`requiredCount`,`overflow`,`complete`,`iterationLimitReached`],L=[`converged`,`iterationLimitReached`,`unresolvedCount`],R=[`complete`,`inputIncomplete`,`invalidCount`,...L],z=[`area`,`minimum-x`,`minimum-y`,`minimum-z`,`maximum-x`,`maximum-y`,`maximum-z`],B=z.length+3,V=[`boundary`,`non-manifold`,`inconsistent-winding`],H=`
const LIVE_VERTEX_COUNT: u32 = 0u;
const LIVE_FACE_COUNT: u32 = 1u;
const INPUT_INCOMPLETE: u32 = 2u;
`,U=`
fn readTriangle(face: u32) -> vec3<u32> {
  let word = trianglesOffset + 3u * face;
  return vec3<u32>(triangles[word], triangles[word + 1u], triangles[word + 2u]);
}
fn readPosition(vertex: u32) -> vec3<f32> {
  let word = positionsOffset + 3u * vertex;
  return vec3<f32>(positions[word], positions[word + 1u], positions[word + 2u]);
}
`,ee=`
${H}
${U}
${D}
${O}
const COORDINATE_LIMIT: f32 = ${N}.0;
const NORMAL_SCALE_LIMIT: f32 = ${P};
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
`,te=`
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
`,ne=`
fn readReference(edge: u32) -> u32 {
  return sortedReferences[sortedReferencesOffset + edge];
}
fn sameEdge(first: u32, second: u32) -> bool {
  return sortedLowerKeys[sortedLowerKeysOffset + first] == sortedLowerKeys[sortedLowerKeysOffset + second] &&
    upperKeys[upperKeysOffset + (readReference(first) >> 1u)] ==
      upperKeys[upperKeysOffset + (readReference(second) >> 1u)];
}
`,re=`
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
`,W=`
const VOLUME_COMPONENTS_CONVERGED: u32 = 0u;
const VOLUME_COMPONENT_LIMIT_REACHED: u32 = 1u;
const VOLUME_UNRESOLVED_COUNT: u32 = 2u;
`,ie=`
${U}
${W}
const MINIMUM_PRODUCT_EXPONENT: i32 = ${F};

fn volumeProductMayFlush(first: f32, second: f32) -> bool {
  let firstBits = bitcast<u32>(first) & 0x7fffffffu;
  let secondBits = bitcast<u32>(second) & 0x7fffffffu;
  let firstExponent = i32(firstBits >> 23u) - 127;
  let secondExponent = i32(secondBits >> 23u) - 127;
  return firstBits != 0u && secondBits != 0u &&
    (firstExponent < -126 || secondExponent < -126 ||
      firstExponent + secondExponent < MINIMUM_PRODUCT_EXPONENT);
}
`,ae=`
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
`,G=`
${H}
fn isComplete() -> bool {
  return meshState[meshStateOffset + INPUT_INCOMPLETE] == 0u && edgeSummary[edgeSummaryOffset] == 0u;
}
fn isVolumeCandidate() -> bool {
  return isComplete() && geometrySummary[geometrySummaryOffset] > 0.0 &&
    edgeSummary[edgeSummaryOffset + 1u] == 0u && edgeSummary[edgeSummaryOffset + 2u] == 0u &&
    edgeSummary[edgeSummaryOffset + 3u] == 0u;
}
`,K=`
${G}
${W}
${x}
fn isSignedVolumeValid() -> bool {
  return volumeDiagnostics[volumeDiagnosticsOffset + VOLUME_COMPONENTS_CONVERGED] != 0u &&
    volumeDiagnostics[volumeDiagnosticsOffset + VOLUME_UNRESOLVED_COUNT] == 0u &&
    isFiniteValue(geometrySummary[geometrySummaryOffset + 7u]);
}
`,oe=`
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
`,q=`GPUMeshMeasures`;function se(e,t,n,i){let a=`${t}-internal`,{positions:o,triangles:s,status:c}=n,l=o.length,u=s.length,d=3*u,f=`
const VERTEX_CAPACITY: u32 = ${l}u;
const FACE_CAPACITY: u32 = ${u}u;
const EDGE_COUNT: u32 = ${d}u;
`,p=(t,n,i)=>r(e,`${a}-${t}`,n,i),m=(t,n,r)=>e.createDataView(t.buffer,{format:t.format,byteOffset:t.byteOffset+n*4,length:r}),h=p(`mesh-state`,`uint32`,3),g=p(`geometry-summary`,`float32`,8),x=p(`edge-summary`,`uint32`,4),D=p(`volume-diagnostics`,`uint32`,3),O=C,k=c.iterationLimitReached,A=[O(`liveVertexCount`,c.vertexCount),O(`liveFaceCount`,c.count),O(`requiredVertexCount`,c.requiredVertexCount),O(`requiredFaceCount`,c.requiredCount),O(`sourceOverflow`,c.overflow),O(`sourceComplete`,c.complete),...k?[O(`smoothingLimit`,k)]:[]],j=[w(e,{id:`${a}-capture-mesh-status`,operation:q,invocationCount:1,bindings:[...A,O(`meshState`,h,`read_write`)],declarations:f+H,body:`
  let vertices = liveVertexCount[liveVertexCountOffset];
  let faces = liveFaceCount[liveFaceCountOffset];
  let inputIncomplete = vertices > VERTEX_CAPACITY || faces > FACE_CAPACITY ||
    (faces > 0u && vertices == 0u) || vertices != requiredVertexCount[requiredVertexCountOffset] ||
    faces != requiredFaceCount[requiredFaceCountOffset] || sourceOverflow[sourceOverflowOffset] != 0u ||
    sourceComplete[sourceCompleteOffset] != 1u${k?` || smoothingLimit[smoothingLimitOffset] != 0u`:``};
  meshState[meshStateOffset + LIVE_VERTEX_COUNT] = min(vertices, VERTEX_CAPACITY);
  meshState[meshStateOffset + LIVE_FACE_COUNT] = min(faces, FACE_CAPACITY);
  meshState[meshStateOffset + INPUT_INCOMPLETE] = u32(inputIncomplete);`})];if(l===0||u===0)j.push(T(e,{id:`${a}-empty-geometry`,operation:q,view:g,type:`f32`,value:`0.0`}),T(e,{id:`${a}-empty-volume`,operation:q,view:D,type:`u32`,value:`0u`}),w(e,{id:`${a}-empty-edges`,operation:q,invocationCount:1,bindings:[O(`meshState`,h),O(`edgeSummary`,x,`read_write`)],declarations:H,body:`
  edgeSummary[edgeSummaryOffset] = meshState[meshStateOffset + LIVE_FACE_COUNT];
  edgeSummary[edgeSummaryOffset + 1u] = 0u;
  edgeSummary[edgeSummaryOffset + 2u] = 0u;
  edgeSummary[edgeSummaryOffset + 3u] = 0u;`}));else{let t=p(`face-metrics`,`float32`,u*B),n=p(`invalid-flags`,`uint32`,u),r=p(`lower-keys`,`uint32`,d),i=p(`upper-keys`,`uint32`,d),c=p(`edge-references`,`uint32`,d),S=p(`upper-sorted-keys`,`uint32`,d),C=p(`upper-sorted-references`,`uint32`,d),T=p(`permuted-lower-keys`,`uint32`,d),k=p(`sorted-lower-keys`,`uint32`,d),A=p(`sorted-references`,`uint32`,d),M=p(`edge-flags`,`uint32`,d*V.length),N=p(`volume-terms`,`float32`,u),P=p(`unresolved-volume-terms`,`uint32`,u),F=p(`volume-candidate`,`uint32`,1),I=p(`component-row-offsets`,`uint32`,l+1),L=p(`component-neighbors`,`uint32`,d),R=b(l);j.push(w(e,{id:`${a}-faces-and-edges`,operation:q,invocationCount:u,bindings:[O(`positions`,o),O(`triangles`,s),O(`meshState`,h),O(`faceMetrics`,t,`read_write`),O(`invalidFlags`,n,`read_write`),O(`lowerKeys`,r,`read_write`),O(`upperKeys`,i,`read_write`),O(`edgeReferences`,c,`read_write`)],declarations:f+ee,body:te}),...new v({id:`${a}-sort-upper-endpoint`,keys:i,values:c,outputKeys:S,outputValues:C,keyBits:R}).getCommandNodes(e),w(e,{id:`${a}-permute-lower-endpoint`,operation:q,invocationCount:d,bindings:[O(`upperSortedReferences`,C),O(`lowerKeys`,r),O(`permutedLowerKeys`,T,`read_write`)],body:`
  let edge = upperSortedReferences[upperSortedReferencesOffset + index] >> 1u;
  permutedLowerKeys[permutedLowerKeysOffset + index] = lowerKeys[lowerKeysOffset + edge];`}),...new v({id:`${a}-sort-lower-endpoint`,keys:T,values:C,outputKeys:k,outputValues:A,keyBits:R}).getCommandNodes(e),w(e,{id:`${a}-classify-edge-runs`,operation:q,invocationCount:d,bindings:[O(`sortedLowerKeys`,k),O(`sortedReferences`,A),O(`upperKeys`,i),O(`edgeFlags`,M,`read_write`)],declarations:f+ne,body:re}),...new _({id:`${a}-count-excluded-faces`,input:n,output:m(x,0,1),operation:`sum`}).getCommandNodes(e));for(let[t,n]of V.entries())j.push(...new _({id:`${a}-count-${n}`,input:m(M,t*d,d),output:m(x,t+1,1),operation:`sum`}).getCommandNodes(e));for(let[n,r]of z.entries())j.push(...new _({id:`${a}-reduce-${r}`,input:m(t,n*u,u),output:m(g,n,1),operation:n===0?`sum`:n<=3?`min`:`max`}).getCommandNodes(e));j.push(w(e,{id:`${a}-volume-eligibility`,operation:q,invocationCount:1,bindings:[O(`meshState`,h),O(`edgeSummary`,x),O(`geometrySummary`,g),O(`volumeCandidate`,F,`read_write`)],declarations:G,body:`volumeCandidate[volumeCandidateOffset] = u32(isVolumeCandidate());`}),w(e,{id:`${a}-volume-component-adjacency`,operation:q,invocationCount:Math.max(l+1,d),bindings:[O(`sortedLowerKeys`,k),O(`sortedReferences`,A),O(`upperKeys`,i),O(`rowOffsets`,I,`read_write`),O(`columnIndices`,L,`read_write`),O(`volumeCandidate`,F)],declarations:f+y(`sortedLowerKeys`),body:`
  let useEdges = volumeCandidate[volumeCandidateOffset] != 0u;
  if (index <= VERTEX_CAPACITY) {
    // The final row offset lands before all sentinel edge rows. Skipped inputs have empty CSR.
    var rowStart = 0u;
    if (useEdges) { rowStart = lowerBoundSortedLowerKeys(0u, EDGE_COUNT, index); }
    rowOffsets[rowOffsetsOffset + index] = rowStart;
  }
  if (useEdges && index < EDGE_COUNT) {
    let edge = sortedReferences[sortedReferencesOffset + index] >> 1u;
    columnIndices[columnIndicesOffset + index] = upperKeys[upperKeysOffset + edge];
  }`}));let{labels:H,fixedPoint:U}=E(e,j,{id:`${a}-volume`,operation:q,laplacian:{rowOffsets:I,columnIndices:L},fixedPoint:{resourceSuffix:`component-fixed-point`,bindingName:`componentFixedPoint`},eligibility:{binding:O(`volumeCandidate`,F),disableWhen:`volumeCandidate[volumeCandidateOffset] == 0u`},accountWorkload:!0});j.push(w(e,{id:`${a}-volume-component-result`,operation:q,invocationCount:1,bindings:[O(`volumeCandidate`,F),O(`componentFixedPoint`,U),O(`volumeDiagnostics`,D,`read_write`)],declarations:W,body:`
  let attempted = volumeCandidate[volumeCandidateOffset] != 0u;
  let converged = attempted && componentFixedPoint[componentFixedPointOffset] != 0u;
  volumeDiagnostics[volumeDiagnosticsOffset + VOLUME_COMPONENTS_CONVERGED] = u32(converged);
  volumeDiagnostics[volumeDiagnosticsOffset + VOLUME_COMPONENT_LIMIT_REACHED] = u32(attempted && !converged);`}),w(e,{id:`${a}-signed-volume-terms`,operation:q,invocationCount:u,bindings:[O(`positions`,o),O(`triangles`,s),O(`faceMetrics`,t),O(`componentLabels`,H),O(`volumeDiagnostics`,D),O(`volumeTerms`,N,`read_write`),O(`unresolvedFlags`,P,`read_write`)],declarations:f+ie,body:ae}),...new _({id:`${a}-reduce-signed-volume`,input:N,output:m(g,7,1),operation:`sum`}).getCommandNodes(e),...new _({id:`${a}-count-unresolved-volume-terms`,input:P,output:m(D,2,1),operation:`sum`}).getCommandNodes(e))}let M=[O(`meshState`,h),O(`geometrySummary`,g),O(`edgeSummary`,x),O(`volumeDiagnostics`,D)];j.push(w(e,{id:`${t}-publish-geometry`,operation:q,invocationCount:1,bindings:[...M,O(`area`,i.area,`read_write`),O(`minimum`,i.minimum,`read_write`),O(`maximum`,i.maximum,`read_write`),O(`signedVolume`,i.signedVolume,`read_write`)],declarations:K+S,body:oe}),w(e,{id:`${t}-publish-edge-counts`,operation:q,invocationCount:1,bindings:[O(`edgeSummary`,x),O(`boundaryEdgeCount`,i.boundaryEdgeCount,`read_write`),O(`nonManifoldEdgeCount`,i.nonManifoldEdgeCount,`read_write`),O(`inconsistentWindingEdgeCount`,i.inconsistentWindingEdgeCount,`read_write`)],body:`
  boundaryEdgeCount[boundaryEdgeCountOffset] = edgeSummary[edgeSummaryOffset + 1u];
  nonManifoldEdgeCount[nonManifoldEdgeCountOffset] = edgeSummary[edgeSummaryOffset + 2u];
  inconsistentWindingEdgeCount[inconsistentWindingEdgeCountOffset] = edgeSummary[edgeSummaryOffset + 3u];`}),w(e,{id:`${t}-publish-status`,operation:q,invocationCount:1,bindings:[...M,O(`validity`,i.validity,`read_write`),O(`complete`,i.status.complete,`read_write`),O(`inputIncomplete`,i.status.inputIncomplete,`read_write`),O(`invalidCount`,i.status.invalidCount,`read_write`)],declarations:K,body:`
  validity[validityOffset] = u32(isSignedVolumeValid());
  complete[completeOffset] = u32(isComplete());
  inputIncomplete[inputIncompleteOffset] = meshState[meshStateOffset + INPUT_INCOMPLETE];
  invalidCount[invalidCountOffset] = edgeSummary[edgeSummaryOffset];`}));let N=L.flatMap((e,t)=>{let n=i.status[e];return n?[{name:e,view:n,word:t}]:[]});return N.length>0&&j.push(w(e,{id:`${t}-publish-volume-diagnostics`,operation:q,invocationCount:1,bindings:[O(`volumeDiagnostics`,D),...N.map(({name:e,view:t})=>O(e,t,`read_write`))],body:N.map(({name:e,word:t})=>`${e}[${e}Offset] = volumeDiagnostics[volumeDiagnosticsOffset + ${t}u];`).join(`
`)})),j}var ce=384,le=new Set([`xzy`,`yxz`,`zyx`]),ue=new Set([`eun`,`neu`,`une`]),de=new Map([[`east`,`e`],[`easting`,`e`],[`west`,`e`],[`westing`,`e`],[`north`,`n`],[`northing`,`n`],[`south`,`n`],[`southing`,`n`],[`up`,`u`],[`down`,`u`]]),fe=new Set([`west`,`westing`,`south`,`southing`,`down`]),pe=class{id;spatialContext;estimatedCommandNodeCount=ce;mesh;output;constructor(r){let o=i(r,[`id`,`mesh`,`output`]),s=o.id??`mesh-measures`;this.id=s;let p=new h(s,o.mesh);this.spatialContext=t(`${s} mesh.frame.spatialContext`,p.frame.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}),g(s,p.frame,this.spatialContext);let _=p.frame.axes.map(e=>e.trim().toLowerCase()),v=_.map(e=>de.get(e)),y=v.every(e=>e!==void 0)&&new Set(v).size===3,b=_.filter(e=>fe.has(e)).length%2!=0,x=y&&ue.has(v.join(``))!==b;e(s,!le.has(_.join(``))&&!x,`mesh.frame.axes must use a right-handed storage order for recognized XYZ or compass axes`),l(s,`mesh.positions.length`,p.positions.length,0,j),l(s,`mesh.triangles.length`,p.triangles.length,0,M),this.mesh=p,e(s,o.output!=null&&typeof o.output==`object`,`output must supply caller-owned views`);let S=i(o.output,[`area`,`minimum`,`maximum`,`signedVolume`,`boundaryEdgeCount`,`nonManifoldEdgeCount`,`inconsistentWindingEdgeCount`,`validity`,`status`]);e(s,S.status!=null&&typeof S.status==`object`,`output.status must supply one-row uint32 destinations`);let C=a(s,S.status,R);this.output=Object.freeze({...S,status:C});let w=this.getOutputViews(),T={id:s,contributor:`GPUMeshMeasures`},E=L.map(e=>`output.status.${e}`);for(let[t,n]of Object.entries(w)){if(n===void 0&&E.includes(t))continue;let r=t===`output.minimum`||t===`output.maximum`?`float32x3`:t===`output.area`||t===`output.signedVolume`?`float32`:`uint32`;e(T,n!==void 0,`${t} must be one packed view`),u(n,[r],T,t),c(T,t,n,1)}let{normals:D,triangleSourceRows:O,vertexSourceRows:k}=p,A={...this.getInputViews(),"mesh.normals":D,"mesh.triangleSourceRows":O,"mesh.vertexSourceRows":k,"mesh.status.iterationCount":p.status.iterationCount,"mesh.status.converged":p.status.converged};f(s,w,A),n(s,w,A),m(s,w,{strictAlignedBindings:!0}),d(s,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,mesh:n,output:r}=this,{"mesh.positions":i,"mesh.triangles":a,...c}=this.getInputViews(),u={...c,...this.getOutputViews()};s(t,e,[i,a,...Object.values(u)]);let d=n.positions.length>0&&n.triangles.length>0;if(p(e,t,d?{...u,"mesh.positions":i,"mesh.triangles":a}:u),d){let r=n.triangles.length,i=`reduce mesh.triangles capacity`,a=r*B*4;o(e.device,t,`face measurement scratch`,a,i);let s=r*3*V.length*4;o(e.device,t,`edge incidence scratch`,s,i),l(t,`edge incidence scratch byteLength`,s,0,e.device.limits.maxBufferSize);let c=(n.positions.length+1)*4;o(e.device,t,`component row offset scratch`,c,`reduce mesh.positions capacity`),l(t,`face measurement scratch byteLength`,a,0,e.device.limits.maxBufferSize),l(t,`component row offset scratch byteLength`,c,0,e.device.limits.maxBufferSize)}return se(e,t,n,r)}getInputViews(){let{positions:e,triangles:t,status:n}=this.mesh;return{"mesh.positions":e,"mesh.triangles":t,...Object.fromEntries(I.map(e=>[`mesh.status.${e}`,n[e]]))}}getOutputViews(){let{area:e,minimum:t,maximum:n,signedVolume:r,boundaryEdgeCount:i,nonManifoldEdgeCount:a,inconsistentWindingEdgeCount:o,validity:s,status:c}=this.output;return{"output.area":e,"output.minimum":t,"output.maximum":n,"output.signedVolume":r,"output.boundaryEdgeCount":i,"output.nonManifoldEdgeCount":a,"output.inconsistentWindingEdgeCount":o,"output.validity":s,"output.status.complete":c.complete,"output.status.inputIncomplete":c.inputIncomplete,"output.status.invalidCount":c.invalidCount,"output.status.converged":c.converged,"output.status.iterationLimitReached":c.iterationLimitReached,"output.status.unresolvedCount":c.unresolvedCount}}},J=Uint32Array.of(0,2,1,0,1,3,0,3,2,1,2,3),me=Uint32Array.of(0,1,2,0,3,1,0,2,3,1,3,2),Y=.12,X=.24,Z=.038,Q=.105,$=.135,he=4,ge=k({parameters:A,caption:`Drag the apex, open the tetrahedron or reverse its winding to compare the GPU measurements.`,createInputs:({world:e})=>({width:e.width,positions:Float32Array.of(0,0,0,2,0,0,0,3,0,0,0,he),projected:new Float32Array(8)}),build(e,t){let n=e.upload(`mesh-positions`,`float32x3`,t.positions),r=e.upload(`mesh-triangles`,`uint32x3`,J),i=e.allocate(`projected`,`float32x2`,4),a=e.upload(`volume-plot-center`,`float32`,Float32Array.of(.5)),o=e.upload(`volume-zero-line`,`float32x4`,Float32Array.of(.68*t.width,.48,.78*t.width,.48)),s=(t,n)=>e.upload(t,`uint32`,Uint32Array.of(n)),c=s(`mesh-vertex-count`,4),l=s(`mesh-face-count`,4),u=s(`mesh-required-face-count`,4),d=t=>e.allocate(t,`uint32`,1).view,f=e.allocate(`area`,`float32`,1),p=e.allocate(`signed-volume`,`float32`,1),m=e.allocate(`boundary-edge-count`,`uint32`,1);return e.graph.add(new pe({mesh:{frame:{id:`tetrahedron-meters`,axes:[`x`,`y`,`z`],units:[`meters`,`meters`,`meters`]},positions:n.view,triangles:r.view,status:{vertexCount:c.view,requiredVertexCount:s(`mesh-required-vertex-count`,4).view,count:l.view,requiredCount:u.view,overflow:s(`mesh-overflow`,0).view,complete:s(`mesh-complete`,1).view}},output:{area:f.view,minimum:e.allocate(`minimum`,`float32x3`,1).view,maximum:e.allocate(`maximum`,`float32x3`,1).view,signedVolume:p.view,boundaryEdgeCount:m.view,nonManifoldEdgeCount:d(`non-manifold-edge-count`),inconsistentWindingEdgeCount:d(`inconsistent-winding-edge-count`),validity:d(`validity`),status:{complete:d(`complete`),inputIncomplete:d(`input-incomplete`),invalidCount:d(`invalid-count`)}}})),{outputs:{projected:i,triangles:r,faceCount:l,area:f,signedVolume:p,boundaryEdgeCount:m,volumeCenter:a,zeroLine:o},update(e){let a=Uint32Array.of(e[`mesh.status.count`]);l.write(a),u.write(a),r.write(e[`mesh.triangles`]===1?me:J),n.write(t.positions);for(let e=0;e<4;e++){let[n,r,i]=t.positions.subarray(3*e,3*e+3);t.projected[2*e]=t.width*(Y+$*n+.1*r+Z*i),t.projected[2*e+1]=X+.072*r+Q*i}i.write(t.projected)}}},interaction:{kind:`drag`,hint:`drag the apex`,rest:[.272,.3400000000000001],resolve(e,{inputs:t,outputs:n,peek:r}){let i=Math.fround(Math.round(10*Math.max(1.5,Math.min(5.5,(e.y-X)/Q)))/10),a=(e.x/t.width-Y-Z*i)/$,o=Math.fround(Math.round(10*Math.max(-1,Math.min(1,a)))/10),s=o!==t.positions[9]||i!==t.positions[11];t.positions[9]=o,t.positions[11]=i;let c=r(n.signedVolume)?.[0],l=r(n.boundaryEdgeCount)?.[0],u=r(n.area)?.[0];return{rerun:s,glyphs:[{shape:`crosshair`,at:[t.width*(Y+$*o+Z*i),X+Q*i]}],readout:c===void 0||l===void 0||u===void 0?`Measuring mesh`:`${Number.isFinite(c)?`${c.toFixed(2)} m³`:`Volume unavailable`} · ${l} boundary · ${u.toFixed(1)} m²`}}},draw:({outputs:e})=>[{layer:`triangles`,context:!0,positions:e.projected,triangles:e.triangles,count:e.faceCount},{layer:`chart`,kind:`bars`,values:e.area,range:[0,32],panel:[.54,.24,.64,.72]},{layer:`lines`,context:!0,segments:e.zeroLine,alpha:.55},{layer:`chart`,kind:`scatter`,values:e.signedVolume,xValues:e.volumeCenter,range:[-6,6],panel:[.68,.24,.78,.72],radius:5},{layer:`chart`,kind:`bars`,values:e.boundaryEdgeCount,range:[0,4],panel:[.82,.24,.92,.72]},{layer:`text`,labels:[{text:`Area`,at:[.59,.81],space:`canvas`},{text:`Volume`,at:[.73,.81],space:`canvas`},{text:`Boundary`,at:[.87,.81],space:`canvas`}]}]});export{ge as default};