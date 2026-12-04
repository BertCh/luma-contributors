import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,r as n}from"./gpu-line-simplification-7u1V8XqZ.js";import{b as r,s as i}from"./spatial-context-DmS4L1rK.js";import{n as a}from"./segment-storage-validation--BHhSzUa.js";import{d as o,n as s,r as c}from"./construction-snapshot-DoJVhTks.js";import{i as l}from"./graph-chunk-dispatch-DLy3DHz3.js";import{D as u,N as d,O as f,_ as p,j as m,v as h,w as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as _}from"./raster-storage-preflight-7PdhsIKy.js";import{a as v,n as y,o as b,t as x}from"./gpu-raster-mask-polygons-B_O2jQwH.js";import{t as S}from"./binary-search-wgsl-KqEjkes6.js";import{n as ee}from"./exact-orientation-wgsl-Dp1z44NC.js";import{i as C}from"./key-pair-grouping-DcTZfS57.js";import{d as te}from"./wgsl-common-BKrfDSni.js";import{s as w,t as T}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as E}from"./gpu-coverage-simplification-CqZ0u5st.js";import{t as D}from"./gpu-scan-DYqXBYCv.js";import{t as O}from"./raster-band-CkYV6eRc.js";import{t as k}from"./gpu-raster-grid-Czdi1kaA.js";import{n as A}from"./define-run-CmSjKmXo.js";import{a as j}from"./pointer-overlay-BrluZLp7.js";import{rl as M}from"./entry-preview-BpX85BBF.js";import{t as N}from"./bands-B1XJ904f.js";import{o as P,s as F}from"./labels-DCti69jO.js";var I=`GPURasterMaskPolygonSimplification`,L=`
const LINK_STRIDE: u32 = 4u;
const OWNER_WORD: u32 = 0u;
const NEXT_WORD: u32 = 1u;
const PREVIOUS_WORD: u32 = 2u;
const RING_WORD: u32 = 3u;
const MISSING: u32 = 0xffffffffu;
fn link(vertex: u32, word: u32) -> u32 {
  return spanLinks[spanLinksOffset + LINK_STRIDE * vertex + word];
}
`,R=`
fn pointAt(vertex: u32) -> vec2u {
  let word = pointsOffset + 2u * vertex;
  return vec2u(points[word], points[word + 1u]);
}
`;function z(e,t){let{id:n,live:r,liveWords:i,points:a,implicitRings:s,simplifiedRings:c,sortedItems:l,keepMask:u,shortcutGuard:d}=t,f=a.length,p=o(e,`${n}-span-rank`,`uint32`,f),m=o(e,`${n}-span-kept-rows`,`uint32`,f),h=o(e,`${n}-span-links`,`uint32x4`,f),g=o(e,`${n}-span-peer-ends`,`uint32`,f),_=(e,t)=>({name:e,view:t,type:`u32`,access:`read`}),v=(e,t)=>({name:e,view:t,type:`u32`,access:`read_write`}),y={name:`shortcutGuard`,view:d,type:`atomic<u32>`,access:`read_write`};return[...new D({id:`${n}-span-rank-scan`,input:u,output:p,mode:`exclusive`}).getCommandNodes(e),w(e,{id:`${n}-span-kept-rows`,operation:I,variant:`span-kept-rows`,bindings:[_(`keepMask`,u),_(`keepRank`,p),v(`keptRows`,m)],invocationCount:f,body:`if (keepMask[keepMaskOffset + index] != 0u) {
    keptRows[keptRowsOffset + keepRank[keepRankOffset + index]] = index;
  }`}),w(e,{id:`${n}-link-source-spans`,operation:I,variant:`link-source-spans`,bindings:[_(`live`,r),_(`implicitRings`,s),_(`simplifiedRings`,c),_(`keepMask`,u),_(`keepRank`,p),_(`keptRows`,m),v(`spanLinks`,h)],invocationCount:f,declarations:i+S(`implicitRings`)+L,body:`
  if (live[liveOffset + RUN_SIMPLIFICATION] == 0u) { return; }
  let ringCount = live[liveOffset + LIVE_RING_COUNT];
  if (index >= implicitRings[implicitRingsOffset + ringCount]) { return; }
  let ring = upperBoundImplicitRings(0u, ringCount + 1u, index) - 1u;
  let firstRank = simplifiedRings[simplifiedRingsOffset + ring];
  let endRank = simplifiedRings[simplifiedRingsOffset + ring + 1u];
  let base = spanLinksOffset + LINK_STRIDE * index;
  spanLinks[base + RING_WORD] = ring;
  if (endRank <= firstRank) {
    spanLinks[base + OWNER_WORD] = MISSING;
    return;
  }
  let rank = keepRank[keepRankOffset + index];
  let precedingRank = select(endRank - 1u, rank - 1u, rank > firstRank);
  let ownerRank = select(precedingRank, rank, keepMask[keepMaskOffset + index] != 0u);
  let nextRank = select(ownerRank + 1u, firstRank, ownerRank + 1u == endRank);
  let previousRank = select(ownerRank - 1u, endRank - 1u, ownerRank == firstRank);
  spanLinks[base + OWNER_WORD] = keptRows[keptRowsOffset + ownerRank];
  spanLinks[base + NEXT_WORD] = keptRows[keptRowsOffset + nextRank];
  spanLinks[base + PREVIOUS_WORD] = keptRows[keptRowsOffset + previousRank];`}),w(e,{id:`${n}-find-coincident-spans`,operation:I,variant:`find-coincident-spans`,bindings:[_(`live`,r),_(`points`,a),_(`sortedItems`,l),_(`keepMask`,u),_(`spanLinks`,h),v(`peerEnds`,g),y],invocationCount:f,declarations:`
${i}
${L}
${R}
const OCCURRENCE_RADIUS: u32 = 3u;`,body:`
  if (live[liveOffset + RUN_SIMPLIFICATION] == 0u) { return; }
  let liveLength = live[liveOffset + LIVE_VERTEX_COUNT] - live[liveOffset + LIVE_RING_COUNT];
  if (index >= liveLength) { return; }
  let vertex = sortedItems[sortedItemsOffset + index];
  if (keepMask[keepMaskOffset + vertex] == 0u) { return; }
  let startPoint = pointAt(vertex);
  let endPoint = pointAt(link(vertex, NEXT_WORD));
  if (all(startPoint == endPoint)) {
    atomicOr(&shortcutGuard[shortcutGuardOffset], 1u);
    peerEnds[peerEndsOffset + vertex] = MISSING;
    return;
  }
  var peerEnd = MISSING;
  let firstOccurrence = max(index, OCCURRENCE_RADIUS) - OCCURRENCE_RADIUS;
  for (var step = 0u; step <= 2u * OCCURRENCE_RADIUS; step++) {
    let occurrence = firstOccurrence + step;
    if (occurrence >= liveLength || occurrence > index + OCCURRENCE_RADIUS) { break; }
    let other = sortedItems[sortedItemsOffset + occurrence];
    if (other == vertex || keepMask[keepMaskOffset + other] == 0u ||
        any(pointAt(other) != startPoint)) { continue; }
    if (all(pointAt(link(other, NEXT_WORD)) == endPoint)) {
      atomicOr(&shortcutGuard[shortcutGuardOffset], 1u);
    }
    if (all(pointAt(link(other, PREVIOUS_WORD)) == endPoint)) {
      if (peerEnd != MISSING || link(other, RING_WORD) == link(vertex, RING_WORD)) {
        atomicOr(&shortcutGuard[shortcutGuardOffset], 1u);
      }
      peerEnd = other;
    }
  }
  peerEnds[peerEndsOffset + vertex] = peerEnd;`}),w(e,{id:`${n}-check-coincident-span-provenance`,operation:I,variant:`check-coincident-span-provenance`,bindings:[_(`live`,r),_(`points`,a),_(`implicitRings`,s),_(`spanLinks`,h),_(`peerEnds`,g),y],invocationCount:f,declarations:`
${i}
${L}
${R}
fn forwardSteps(first: u32, last: u32, ringLength: u32) -> u32 {
  return select(last + ringLength - first, last - first, last >= first);
}`,body:`
  if (live[liveOffset + RUN_SIMPLIFICATION] == 0u ||
      index >= live[liveOffset + LIVE_VERTEX_COUNT] - live[liveOffset + LIVE_RING_COUNT]) { return; }
  let owner = link(index, OWNER_WORD);
  if (owner == MISSING) { return; }
  let peerEnd = peerEnds[peerEndsOffset + owner];
  if (peerEnd == MISSING) { return; }
  let ring = link(index, RING_WORD);
  let ringLength = implicitRings[implicitRingsOffset + ring + 1u] - implicitRings[implicitRingsOffset + ring];
  let peerRing = link(peerEnd, RING_WORD);
  let peerBegin = implicitRings[implicitRingsOffset + peerRing];
  let peerLength = implicitRings[implicitRingsOffset + peerRing + 1u] - peerBegin;
  let spanLength = forwardSteps(owner, link(owner, NEXT_WORD), ringLength);
  let peerSpanLength = forwardSteps(link(peerEnd, PREVIOUS_WORD), peerEnd, peerLength);
  if (spanLength != peerSpanLength) {
    atomicOr(&shortcutGuard[shortcutGuardOffset], 1u);
    return;
  }
  let step = forwardSteps(owner, index, ringLength);
  let peer = peerBegin + (peerEnd - peerBegin + peerLength - step) % peerLength;
  if (any(pointAt(index) != pointAt(peer))) {
    atomicOr(&shortcutGuard[shortcutGuardOffset], 1u);
  }`})]}var B=`GPURasterMaskPolygonSimplification`,ne=1,re=3,ie=2**-16,ae=2**22,V=[...b,`inputIncomplete`,`candidateOverflow`,`approximation`,`converged`,`iterationLimitReached`],H=`
const LIVE_POLYGON_COUNT: u32 = 0u;
const LIVE_RING_COUNT: u32 = 1u;
const LIVE_VERTEX_COUNT: u32 = 2u;
const INPUT_INCOMPLETE: u32 = 3u;
const RUN_SIMPLIFICATION: u32 = 4u;
`,U=`
const USE_SIMPLIFICATION: u32 = 0u;
const CANDIDATE_OVERFLOW: u32 = 1u;
const CONVERGED: u32 = 2u;
`,W=`
const OUTPUT_COUNT: u32 = 0u;
const OUTPUT_RING_COUNT: u32 = 2u;
const OUTPUT_VERTEX_COUNT: u32 = 4u;
`,G=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read`}),K=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read_write`});function q(e,t){let{id:n,input:r,output:i,parameters:a}=t,s=Math.max(1,r.positions.length),c=Math.max(2,r.ringOffsets.length),l=Math.max(2,r.polygonOffsets.length),u=i.polygonOffsets.length-1,d=i.ringOffsets.length-1,f=[],p=(t,r)=>o(e,`${n}-${t}`,`uint32`,r),m=t=>o(e,`${n}-${t}`,`float32x2`,s);function h(t,r){f.push(w(e,{id:`${n}-${t}`,operation:B,variant:t,...r}))}let g=p(`live`,5),_=m(`implicit-positions`),v=p(`implicit-rings`,c),y=p(`packed-polygons`,l),b=p(`feature-offsets`,l),x=p(`point-first-word`,s),D=p(`point-second-word`,s),O=r.positions.length>0,k=p(`metric-unsafe`,1);f.push(T(e,{id:`${n}-metric-unsafe-clear`,operation:B,view:k,type:`u32`,value:`0u`})),O&&h(`check-metric-range`,{bindings:[G(`vertexCount`,r.status.vertexCount),G(`sourcePositions`,r.positions),K(`metricUnsafe`,k,`atomic<u32>`)],invocationCount:r.positions.length,declarations:`
const MINIMUM_NONZERO_WORD: u32 = bitcast<u32>(f32(${ie}));
const MAXIMUM_WORD: u32 = bitcast<u32>(f32(${ae}));
fn outsideMetricRange(word: u32) -> bool {
  let magnitude = word & 0x7fffffffu;
  return magnitude != 0u && (magnitude < MINIMUM_NONZERO_WORD || magnitude > MAXIMUM_WORD);
}`,body:`
  if (index >= vertexCount[vertexCountOffset]) { return; }
  let word = sourcePositionsOffset + 2u * index;
  if (outsideMetricRange(sourcePositions[word]) || outsideMetricRange(sourcePositions[word + 1u])) {
    atomicOr(&metricUnsafe[metricUnsafeOffset], 1u);
  }`}),h(`read-live-counts`,{bindings:[G(`count`,r.status.count),G(`ringCount`,r.status.ringCount),G(`vertexCount`,r.status.vertexCount),G(`complete`,r.status.complete),G(`overflow`,r.status.overflow),G(`tolerance`,a,`f32`),G(`metricUnsafe`,k),K(`live`,g)],invocationCount:1,declarations:H+te,body:`
  let polygonCount = count[countOffset];
  let inputIncomplete = complete[completeOffset] == 0u || overflow[overflowOffset] != 0u;
  let distanceTolerance = tolerance[toleranceOffset];
  live[liveOffset + LIVE_POLYGON_COUNT] = polygonCount;
  live[liveOffset + LIVE_RING_COUNT] = ringCount[ringCountOffset];
  live[liveOffset + LIVE_VERTEX_COUNT] = vertexCount[vertexCountOffset];
  live[liveOffset + INPUT_INCOMPLETE] = u32(inputIncomplete);
  live[liveOffset + RUN_SIMPLIFICATION] =
    u32(polygonCount != 0u && !inputIncomplete && metricUnsafe[metricUnsafeOffset] == 0u &&
        isFiniteFloat(distanceTolerance) && distanceTolerance > 0.0);`}),h(`implicit-ring-offsets`,{bindings:[G(`live`,g),G(`closedRings`,r.ringOffsets),K(`implicitRings`,v)],invocationCount:c,declarations:H,body:`
  var implicitBegin = 0u;
  if (live[liveOffset + RUN_SIMPLIFICATION] != 0u) {
    let ring = min(index, live[liveOffset + LIVE_RING_COUNT]);
    implicitBegin = closedRings[closedRingsOffset + ring] - ring;
  }
  implicitRings[implicitRingsOffset + index] = implicitBegin;`}),h(`coverage-feature-offsets`,{bindings:[G(`live`,g),G(`sourcePolygons`,r.polygonOffsets),K(`packedPolygons`,y),K(`featureOffsets`,b)],invocationCount:l,declarations:H,body:`
  var polygon = 0u;
  var firstRing = 0u;
  if (live[liveOffset + RUN_SIMPLIFICATION] != 0u) {
    polygon = min(index, live[liveOffset + LIVE_POLYGON_COUNT]);
    firstRing = sourcePolygons[sourcePolygonsOffset + polygon];
  }
  packedPolygons[packedPolygonsOffset + index] = firstRing;
  featureOffsets[featureOffsetsOffset + index] = polygon;`}),h(`implicit-positions`,{bindings:[...O?[G(`live`,g),G(`implicitRings`,v),G(`closedPositions`,r.positions)]:[],K(`implicitPositions`,_),K(`pointFirstWord`,x),K(`pointSecondWord`,D)],invocationCount:s,declarations:O?H+S(`implicitRings`):``,body:`
  var point = vec2u(0xffffffffu);
  ${O?`
  let ringCount = live[liveOffset + LIVE_RING_COUNT];
  let liveVertexCount = live[liveOffset + LIVE_VERTEX_COUNT];
  if (live[liveOffset + RUN_SIMPLIFICATION] != 0u && index < liveVertexCount - ringCount) {
    let ring = upperBoundImplicitRings(0u, ringCount + 1u, index) - 1u;
    let sourceWord = closedPositionsOffset + 2u * (index + ring);
    point = vec2u(closedPositions[sourceWord], closedPositions[sourceWord + 1u]);
  }`:``}
  implicitPositions[implicitPositionsOffset + index * 2u] = point.x;
  implicitPositions[implicitPositionsOffset + index * 2u + 1u] = point.y;
  pointFirstWord[pointFirstWordOffset + index] = point.x;
  pointSecondWord[pointSecondWordOffset + index] = point.y;`});let A=p(`simplified-rings`,c),j=m(`simplified-positions`),M=p(`keep-mask`,s),N=p(`topology-statistics`,4),P=p(`coverage-converged`,1),F=p(`coverage-overflow`,1);f.push(...new E({id:`${n}-coverage`,positions:_,ringOffsets:v,polygonOffsets:y,featureOffsets:b,spatialContext:t.spatialContext,parameters:a,simplifyBoundary:t.simplifyBoundary,maximumIterations:t.maximumIterations,topologyIterationCount:t.topologyIterationCount,topologyPairCapacity:t.topologyPairCapacity,output:{positions:j,ringOffsets:A,outputMask:M,topologyStatistics:N,status:{converged:P,overflow:F}}}).getCommandNodes(e));let I=p(`shortcut-guard`,1);if(f.push(T(e,{id:`${n}-shortcut-guard-clear`,operation:B,view:I,type:`u32`,value:`0u`})),O){let t=C(e,`${n}-contact`,B,s,x,D);f.push(...t.nodes),f.push(...z(e,{id:n,live:g,liveWords:H,points:_,implicitRings:v,simplifiedRings:A,sortedItems:t.sortedItems,keepMask:M,shortcutGuard:I})),h(`check-point-contacts`,{bindings:[G(`live`,g),G(`implicitRings`,v),G(`points`,_),G(`sortedItems`,t.sortedItems),G(`keepMask`,M),G(`simplifiedRings`,A),K(`shortcutGuard`,I,`atomic<u32>`)],invocationCount:s,declarations:`
${H}
${S(`implicitRings`)}
const OCCURRENCE_RADIUS: u32 = 3u;
fn pointAt(vertex: u32) -> vec2u {
  let word = pointsOffset + vertex * 2u;
  return vec2u(points[word], points[word + 1u]);
}
fn matches(sortedIndex: u32, point: vec2u) -> bool {
  return all(pointAt(sortedItems[sortedItemsOffset + sortedIndex]) == point);
}
fn neighbours(vertex: u32, ringCount: u32) -> vec4u {
  let ring = upperBoundImplicitRings(0u, ringCount + 1u, vertex) - 1u;
  let begin = implicitRings[implicitRingsOffset + ring];
  let end = implicitRings[implicitRingsOffset + ring + 1u];
  let previous = select(vertex - 1u, end - 1u, vertex == begin);
  let following = select(vertex + 1u, begin, vertex + 1u == end);
  return vec4u(pointAt(previous), pointAt(following));
}`,body:`
  if (live[liveOffset + RUN_SIMPLIFICATION] == 0u) { return; }
  let ringCount = live[liveOffset + LIVE_RING_COUNT];
  let liveLength = implicitRings[implicitRingsOffset + ringCount];
  if (index >= liveLength) { return; }
  let vertex = sortedItems[sortedItemsOffset + index];
  let point = pointAt(vertex);
  let previous = index > 0u && matches(index - 1u, point);
  let following = index + 1u < liveLength && matches(index + 1u, point);
  if (!previous && !following) { return; }
  let ring = upperBoundImplicitRings(0u, ringCount + 1u, vertex) - 1u;
  let ringBegin = implicitRings[implicitRingsOffset + ring];
  let ringEnd = implicitRings[implicitRingsOffset + ring + 1u];
  let simplifiedLength = simplifiedRings[simplifiedRingsOffset + ring + 1u] -
    simplifiedRings[simplifiedRingsOffset + ring];
  if (simplifiedLength < ringEnd - ringBegin) {
    let firstOccurrence = max(index, OCCURRENCE_RADIUS) - OCCURRENCE_RADIUS;
    for (var step = 0u; step <= 2u * OCCURRENCE_RADIUS; step++) {
      let occurrence = firstOccurrence + step;
      if (occurrence >= liveLength || occurrence > index + OCCURRENCE_RADIUS) { break; }
      let sibling = sortedItems[sortedItemsOffset + occurrence];
      if (sibling != vertex && sibling >= ringBegin && sibling < ringEnd &&
          all(pointAt(sibling) == point)) {
        atomicOr(&shortcutGuard[shortcutGuardOffset], 1u);
        return;
      }
    }
  }
  if (keepMask[keepMaskOffset + vertex] != 0u) { return; }
  if ((previous && following) ||
      (index > 1u && matches(index - 2u, point)) ||
      (index + 2u < liveLength && matches(index + 2u, point))) {
    atomicOr(&shortcutGuard[shortcutGuardOffset], 1u);
    return;
  }
  let other = sortedItems[sortedItemsOffset + select(index + 1u, index - 1u, previous)];
  let forward = neighbours(vertex, ringCount);
  let backward = neighbours(other, ringCount);
  if (keepMask[keepMaskOffset + other] != 0u || any(forward != backward.zwxy)) {
    atomicOr(&shortcutGuard[shortcutGuardOffset], 1u);
  }`}),h(`check-ring-winding`,{bindings:[G(`live`,g),G(`packedPolygons`,y),G(`implicitRings`,v),G(`original`,_),G(`simplifiedRings`,A),G(`simplified`,j),K(`shortcutGuard`,I,`atomic<u32>`)],invocationCount:c-1,declarations:`
${H}
${S(`packedPolygons`)}
${ee}
fn simplifiedPoint(vertex: u32) -> vec2f {
  let word = simplifiedOffset + 2u * vertex;
  return bitcast<vec2f>(vec2u(simplified[word], simplified[word + 1u]));
}`,body:`
  if (live[liveOffset + RUN_SIMPLIFICATION] == 0u || index >= live[liveOffset + LIVE_RING_COUNT]) { return; }
  let polygon = upperBoundPackedPolygons(0u, live[liveOffset + LIVE_POLYGON_COUNT] + 1u, index) - 1u;
  let shell = packedPolygons[packedPolygonsOffset + polygon] == index;
  let begin = simplifiedRings[simplifiedRingsOffset + index];
  let end = simplifiedRings[simplifiedRingsOffset + index + 1u];
  if (end - begin < 3u) {
    atomicOr(&shortcutGuard[shortcutGuardOffset], 1u);
    return;
  }
  let originalWord = originalOffset + 2u * implicitRings[implicitRingsOffset + index];
  let originalFirst = vec2u(original[originalWord], original[originalWord + 1u]);
  let first = simplifiedPoint(begin);
  if (any(bitcast<vec2u>(first) != originalFirst) ||
      orientSign(simplifiedPoint(end - 1u), first, simplifiedPoint(begin + 1u)) != select(-1, 1, shell)) {
    atomicOr(&shortcutGuard[shortcutGuardOffset], 1u);
  }`})}let L=p(`choice`,3);h(`choose-geometry`,{bindings:[G(`live`,g),G(`coverageConverged`,P),G(`coverageOverflow`,F),G(`topologyStatistics`,N),G(`shortcutGuard`,I),K(`choice`,L)],invocationCount:1,declarations:H+U,body:`
  let ran = live[liveOffset + RUN_SIMPLIFICATION] != 0u;
  let lostCandidates = ran &&
    topologyStatistics[topologyStatisticsOffset + ${re}u] != 0u;
  let certified = topologyStatistics[topologyStatisticsOffset + ${ne}u] == 0u &&
    coverageOverflow[coverageOverflowOffset] == 0u && shortcutGuard[shortcutGuardOffset] == 0u;
  choice[choiceOffset + USE_SIMPLIFICATION] = u32(ran && certified && !lostCandidates);
  choice[choiceOffset + CANDIDATE_OVERFLOW] = u32(lostCandidates);
  choice[choiceOffset + CONVERGED] = u32(!ran || coverageConverged[coverageConvergedOffset] != 0u);`});let R=p(`output-counts`,V.length);h(`apply-output-capacities`,{bindings:[G(`live`,g),G(`choice`,L),G(`polygonOffsets`,r.polygonOffsets),G(`closedRings`,r.ringOffsets),G(`simplifiedRings`,A),K(`counts`,R)],invocationCount:1,declarations:`
${H}
${U}
${S(`polygonOffsets`)}
const POLYGON_CAPACITY: u32 = ${u}u;
const RING_CAPACITY: u32 = ${d}u;
const VERTEX_CAPACITY: u32 = ${i.positions.length}u;
fn closedVertexOffset(ring: u32, useSimplification: bool) -> u32 {
  if (useSimplification) { return simplifiedRings[simplifiedRingsOffset + ring] + ring; }
  return closedRings[closedRingsOffset + ring];
}`,body:`
  let useSimplification = choice[choiceOffset + USE_SIMPLIFICATION] != 0u;
  let liveCount = live[liveOffset + LIVE_POLYGON_COUNT];
  let liveRings = live[liveOffset + LIVE_RING_COUNT];
  let requiredVertices = closedVertexOffset(liveRings, useSimplification);
  var lower = 0u;
  var upper = upperBoundPolygonOffsets(0u, min(liveCount, POLYGON_CAPACITY) + 1u, RING_CAPACITY);
  // Find the last whole polygon whose terminal ring fits the remaining vertex constraint.
  while (lower + 1u < upper) {
    let middle = lower + (upper - lower) / 2u;
    let endRing = polygonOffsets[polygonOffsetsOffset + middle];
    if (closedVertexOffset(endRing, useSimplification) <= VERTEX_CAPACITY) {
      lower = middle;
    } else {
      upper = middle;
    }
  }
  let retainedRings = polygonOffsets[polygonOffsetsOffset + lower];
  let retainedVertices = closedVertexOffset(retainedRings, useSimplification);
  let inputIncomplete = live[liveOffset + INPUT_INCOMPLETE];
  let overflow = u32(lower != liveCount);
  let converged = choice[choiceOffset + CONVERGED];
  counts[countsOffset] = lower;
  counts[countsOffset + 1u] = liveCount;
  counts[countsOffset + 2u] = retainedRings;
  counts[countsOffset + 3u] = liveRings;
  counts[countsOffset + 4u] = retainedVertices;
  counts[countsOffset + 5u] = requiredVertices;
  counts[countsOffset + 6u] = overflow;
  counts[countsOffset + 7u] = u32(inputIncomplete == 0u && overflow == 0u);
  counts[countsOffset + 8u] = inputIncomplete;
  counts[countsOffset + 9u] = choice[choiceOffset + CANDIDATE_OVERFLOW];
  counts[countsOffset + 10u] =
    u32(useSimplification && retainedVertices < closedRings[closedRingsOffset + retainedRings]);
  counts[countsOffset + 11u] = converged;
  counts[countsOffset + 12u] = 1u - converged;`}),h(`publish-ring-offsets`,{bindings:[G(`counts`,R),G(`choice`,L),G(`closedRings`,r.ringOffsets),G(`simplifiedRings`,A),K(`destination`,i.ringOffsets)],invocationCount:Math.min(i.ringOffsets.length,r.ringOffsets.length),declarations:U+W,body:`
  if (index <= counts[countsOffset + OUTPUT_RING_COUNT]) {
    destination[destinationOffset + index] = select(
      closedRings[closedRingsOffset + index], simplifiedRings[simplifiedRingsOffset + index] + index,
      choice[choiceOffset + USE_SIMPLIFICATION] != 0u);
  }`});let q=Math.min(r.positions.length,i.positions.length);q>0&&h(`publish-closed-positions`,{bindings:[G(`counts`,R),G(`choice`,L),G(`original`,r.positions),G(`simplified`,j),G(`simplifiedRings`,A),K(`destination`,i.positions)],invocationCount:q,declarations:U+W,body:`
  if (index >= counts[countsOffset + OUTPUT_VERTEX_COUNT]) { return; }
  var point: vec2u;
  if (choice[choiceOffset + USE_SIMPLIFICATION] != 0u) {
    var ring = 0u;
    var upper = counts[countsOffset + OUTPUT_RING_COUNT];
    while (ring + 1u < upper) {
      let middle = ring + (upper - ring) / 2u;
      let closedBegin = simplifiedRings[simplifiedRingsOffset + middle] + middle;
      if (closedBegin <= index) { ring = middle; } else { upper = middle; }
    }
    let openBegin = simplifiedRings[simplifiedRingsOffset + ring];
    let openEnd = simplifiedRings[simplifiedRingsOffset + ring + 1u];
    let vertex = index - ring;
    let sourceWord = simplifiedOffset + 2u * select(vertex, openBegin, vertex == openEnd);
    point = vec2u(simplified[sourceWord], simplified[sourceWord + 1u]);
  } else {
    let sourceWord = originalOffset + 2u * index;
    point = vec2u(original[sourceWord], original[sourceWord + 1u]);
  }
  destination[destinationOffset + 2u * index] = point.x;
  destination[destinationOffset + 2u * index + 1u] = point.y;`});for(let[e,t,n,a]of[[`polygon-offsets`,r.polygonOffsets,i.polygonOffsets,!0],[`polygon-class-value`,r.polygonClassValue,i.polygonClassValue,!1],[`source-feature-rows`,r.sourceFeatureRows,i.sourceFeatureRows,!1],[`source-polygon-area`,r.polygonArea,i.sourcePolygonArea,!1]]){let r=Math.min(t.length,n.length,u+Number(a));r!==0&&h(`publish-${e}`,{bindings:[G(`counts`,R),G(`source`,t),K(`destination`,n)],invocationCount:r,declarations:W,body:`
  if (index < counts[countsOffset + OUTPUT_COUNT] + ${Number(a)}u) {
    destination[destinationOffset + index] = source[sourceOffset + index];
  }`})}for(let[e,t]of V.entries())h(`publish-status-${t}`,{bindings:[G(`counts`,R),K(`destination`,i.status[t])],invocationCount:1,body:`destination[destinationOffset] = counts[countsOffset + ${e}u];`});return f}var oe=5*y,se=4,ce=5,le=8,J=[`positions`,`ringOffsets`,`polygonOffsets`,`polygonClassValue`],ue=[...J,`polygonArea`,`sourceFeatureRows`,`status`],de=[...J,`sourcePolygonArea`,`sourceFeatureRows`,`status`],Y=class{id;estimatedCommandNodeCount;spatialContext;input;output;parameters;simplifyBoundary;maximumIterations;topologyPairCapacity;constructor(n){let{id:a=`raster-mask-polygon-simplification`,input:o,output:u,spatialContext:d,parameters:f,simplifyBoundary:_=!1,maximumIterations:v=64,topologyPairCapacity:y}=s(n,[`id`,`input`,`output`,`spatialContext`,`parameters`,`simplifyBoundary`,`maximumIterations`,`topologyPairCapacity`]);this.id=a,this.spatialContext=r(`${a} spatialContext`,d,{...i,measure:`distance`}),e(a,o&&typeof o==`object`,`input must be a mask polygon port`),e(a,u&&typeof u==`object`,`output must be a caller-owned polygon port`);let x=s(o,ue),S=s(u,de);e(a,x.status&&typeof x.status==`object`,`input.status must provide the mask polygon status views`),e(a,S.status&&typeof S.status==`object`,`output.status must provide the simplification status views`),this.input={...x,status:s(x.status,b)},this.output={...S,status:c(a,S.status,V)},this.parameters=f,this.simplifyBoundary=_,this.maximumIterations=v,e(a,typeof _==`boolean`,`simplifyBoundary must be a boolean`),p(a,`maximumIterations`,v,1,t),m(f,[`float32`],`${a} parameters`,a),e(a,f.length>=4,`parameters must have at least 4 float32 rows`),X(a,`input`,this.input,this.input.polygonArea,`polygonArea`,b),X(a,`output`,this.output,this.output.sourcePolygonArea,`sourcePolygonArea`,V),this.topologyPairCapacity=y??Math.max(256,4*this.input.positions.length),p(a,`topologyPairCapacity`,this.topologyPairCapacity,1),g(a,this.outputViews,this.inputViews),l(a,this.outputViews,{separateDispatches:!0}),this.estimatedCommandNodeCount=4096+ce*v,h(a,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,input:n,output:r,parameters:i,spatialContext:o,simplifyBoundary:s,maximumIterations:c,topologyPairCapacity:l}=this,d=[...Object.values(this.inputViews),...Object.values(this.outputViews)];u(t,e,d),f(t,`required storage bindings`,le,e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`);let p=Math.max(1,n.positions.length);return a(e,t,p,p,l),_(e,t,d.filter(e=>e.length>0),{"coverage arc positions":16*p,"source span links":16*p,"coverage ring offsets":4*Math.max(2,n.ringOffsets.length),"coverage feature offsets":4*Math.max(2,n.polygonOffsets.length)}),q(e,{id:t,input:n,output:r,parameters:i,spatialContext:o,simplifyBoundary:s,maximumIterations:c,topologyPairCapacity:l,topologyIterationCount:se})}get inputViews(){return{...Z(`input`,this.input),parameters:this.parameters}}get outputViews(){return Z(`output`,this.output)}};function X(t,n,r,i,a,o){m(r.positions,[`float32x2`],`${t} ${n}.positions`,t),f(t,`${n}.positions length`,r.positions.length,oe);for(let e of[`ringOffsets`,`polygonOffsets`]){let i=`${n}.${e}`;m(r[e],[`uint32`],`${t} ${i}`,t),p(t,`${i} length`,r[e].length,1,y+1)}let s=r.polygonOffsets.length-1;for(let[o,c,l]of[[`polygonClassValue`,r.polygonClassValue,`uint32`],[`sourceFeatureRows`,r.sourceFeatureRows,`uint32`],[a,i,`float32`]])m(c,[l],`${t} ${n}.${o}`,t),e(t,c.length>=s,`${n}.${o} must have at least ${s} rows (polygon capacity)`);for(let e of o){let i=`${n}.status.${e}`;m(r.status[e],[`uint32`],`${t} ${i}`,t),d(t,i,r.status[e],1)}}function Z(e,{status:t,...n}){return Object.fromEntries([...Object.entries(n).map(([t,n])=>[`${e}.${t}`,n]),...Object.entries(t).map(([t,n])=>[`${e}.status.${t}`,n])])}var Q=[`........`,`.1122...`,`.1112.3.`,`.1112...`,`.1112...`,`........`];function $(e,t){let n=e.allocate(`${t}-positions`,`float32x2`,32),r=e.allocate(`${t}-ring-offsets`,`uint32`,5),i=e.allocate(`${t}-ring-count`,`uint32`,1),a=n=>e.allocate(`${t}-${n}`,`uint32`,1).view;return{positions:n,ringOffsets:r,ringCount:i,scalar:a,columns:{positions:n.view,ringOffsets:r.view,polygonOffsets:e.allocate(`${t}-polygon-offsets`,`uint32`,5).view,polygonClassValue:e.allocate(`${t}-classes`,`uint32`,4).view,sourceFeatureRows:e.allocate(`${t}-source-rows`,`uint32`,4).view},area:e.allocate(`${t}-areas`,`float32`,4).view,status:{count:a(`count`),ringCount:i.view,vertexCount:a(`vertex-count`),requiredCount:a(`required-count`),requiredRingCount:a(`required-ring-count`),requiredVertexCount:a(`required-vertex-count`),overflow:a(`overflow`),complete:a(`complete`)}}}var fe=A({parameters:M,rebuildOn:[`simplifyBoundary`],buildCache:2,caption:`The outline shows the simplified rings over the original class cells.`,createInputs({world:e}){let t=Q[0].length,n=Q.length;return{grid:k({width:t,height:n,origin:[0,n]}),classes:Uint32Array.from(Q.join(``),e=>e===`.`?4294967295:Number(e)),columns:t,rows:n,xScale:e.width/t,yScale:e.height/n}},build(e,{grid:t,classes:r},i){let a=e.upload(`classes`,`uint32`,r),o=$(e,`source`),s=$(e,`simplified`),c=v({},t),l=e.upload(`mask-parameters`,`float32`,c),u=e.allocate(`simplification-parameters`,`float32`,4,Y),d={...o.columns,polygonArea:o.area,status:o.status};return e.graph.add(new x({grid:t,input:O(a.view,t,{id:`classes`}),parameters:l.view,output:d})),e.graph.add(new Y({input:d,parameters:u.view,simplifyBoundary:i.simplifyBoundary===1,maximumIterations:8,output:{...s.columns,sourcePolygonArea:s.area,status:{...s.status,inputIncomplete:s.scalar(`input-incomplete`),candidateOverflow:s.scalar(`candidate-overflow`),approximation:s.scalar(`approximation`),converged:s.scalar(`converged`),iterationLimitReached:s.scalar(`iteration-limit-reached`)}}})),{outputs:{classes:a,positions:s.positions,ringOffsets:s.ringOffsets,ringCount:s.ringCount},update(e){u.write(n({tolerance:e.tolerance}))}}},async afterRun({inputs:e,outputs:t,upload:n}){let[r,i,[a]]=await Promise.all([P(t.positions),F(t.ringOffsets),F(t.ringCount)]);if(a===0)return;let o=new Float32Array(4*(i[a]-a)),{xScale:s,yScale:c}=e,l=0;for(let e=0;e<a;e++)for(let t=i[e];t+1<i[e+1];t++)o[l++]=r[2*t]*s,o[l++]=r[2*t+1]*c,o[l++]=r[2*t+2]*s,o[l++]=r[2*t+3]*c;return n(`simplified-ring-segments`,`float32x4`,o)},interaction:j(M,{kind:`reach`,hint:`change boundary tolerance`,x:`tolerance`,decorate(e,t,{world:n}){let r=e.tolerance*n.width/Q[0].length;return{glyphs:[{shape:`line`,from:[t.x-r,t.y],to:[t.x+r,t.y]}]}}}),draw:({inputs:e,outputs:t,extra:n})=>[N(e,t.classes,{context:!0}),...n?[{layer:`lines`,segments:n,radius:1.6}]:[]]});export{fe as default};