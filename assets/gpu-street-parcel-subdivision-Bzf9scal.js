import{b as e,s as t}from"./spatial-context-DmS4L1rK.js";import{c as n,d as r,n as i,r as a}from"./construction-snapshot-DoJVhTks.js";import{a as o,i as s}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as c,D as l,N as u,_ as d,j as f,v as p,w as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as h}from"./gpu-scan-DYqXBYCv.js";import{t as g}from"./binary-search-wgsl-KqEjkes6.js";import{d as _,s as v,u as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as b,t as x}from"./exact-orientation-wgsl-Dp1z44NC.js";import{r as S}from"./analysis-validation-error-CvcPbFHS.js";var C=`street-parcel-extraction`,w=`GPUStreetParcelExtraction`,T=4096,E=2*T,D=2**-126,O=2**-40,k=999999995904,A=4096,j=[`count`,`requiredCount`,`overflow`,`inputIncomplete`,`candidateOverflow`,`invalidCount`,`unresolvedCount`,`complete`],M=`const NONE: u32 = 0xffffffffu;`,N=`
fn supportedCoordinate(value: f32) -> bool {
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;
  let minimum = bitcast<u32>(${y(O)}f);
  let maximum = bitcast<u32>(${y(k)}f);
  return magnitude == 0u || (magnitude >= minimum && magnitude <= maximum);
}
fn supportedPoint(point: vec2f) -> bool {
  return supportedCoordinate(point.x) && supportedCoordinate(point.y);
}
`,P=`
fn nodePosition(row: u32) -> vec2f {
  let address = nodePositionsOffset + 2u * row;
  return vec2f(nodePositions[address], nodePositions[address + 1u]);
}
`,ee=`
fn writeHalfEdge(row: u32, first: vec2f, last: vec2f) {
  let address = endpointsOffset + 4u * row;
  endpoints[address] = first.x;
  endpoints[address + 1u] = first.y;
  endpoints[address + 2u] = last.x;
  endpoints[address + 3u] = last.y;
}
fn piecePosition(row: u32) -> vec2f {
  let address = positionsOffset + 2u * row;
  return vec2f(positions[address], positions[address + 1u]);
}
`,F=`
  let forward = 2u * index;
  let reverse = forward + 1u;
  writeHalfEdge(forward, vec2f(0.0), vec2f(0.0));
  writeHalfEdge(reverse, vec2f(0.0), vec2f(0.0));
  edgeRows[edgeRowsOffset + index] = NONE;
  if (forward >= halfEdgeCount[halfEdgeCountOffset]) { return; }
  let edge = upperBoundPieceOffsets(0u, source[sourceOffset], index) - 1u;
  let first = pieceOffsets[pieceOffsetsOffset + edge];
  let terminal = pieceOffsets[pieceOffsetsOffset + edge + 1u];
  if (index + 1u == terminal) { return; }
  var start = piecePosition(index);
  var end = piecePosition(index + 1u);
  if (index == first) { start = nodePosition(edgeNodes[edgeNodesOffset + 2u * edge]); }
  if (index + 2u == terminal) { end = nodePosition(edgeNodes[edgeNodesOffset + 2u * edge + 1u]); }
  if (all(start == end)) { return; }
  writeHalfEdge(forward, start, end);
  writeHalfEdge(reverse, end, start);
  edgeRows[edgeRowsOffset + index] = edge;
`,I=`
fn firstPoint(row: u32) -> vec2f {
  let address = endpointsOffset + 4u * row;
  return vec2f(endpoints[address], endpoints[address + 1u]);
}
fn lastPoint(row: u32) -> vec2f {
  let address = endpointsOffset + 4u * row + 2u;
  return vec2f(endpoints[address], endpoints[address + 1u]);
}
`,te=`
fn ringEndForParcelCount(parcelCount: u32, requiredCount: u32, requiredRingCount: u32) -> u32 {
  if (parcelCount == requiredCount) { return requiredRingCount; }
  return polygonStarts[polygonStartsOffset + parcelCount];
}
fn vertexEndForRingCount(ringCount: u32) -> u32 {
  if (ringCount == 0u) { return 0u; }
  return vertexScan[vertexScanOffset + ringCount - 1u];
}
`,L=`street-parcel-subdivision`,R=`GPUStreetParcelSubdivision`,z=2*T,B=2**-21,V=2**-21,H=Object.freeze({notProcessed:0,split:1,disjoint:2,tangent:3,unsupportedHole:4,unsupportedShell:5,overflow:6,invalid:7,unresolved:8}),U=[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`inputIncomplete`,`invalidCount`,`unresolvedCount`,`complete`];function W(e,t){S(L,e?.length===2,`parameters first line endpoint must have exactly two coordinates`),S(L,t?.length===2,`parameters second line endpoint must have exactly two coordinates`);let n=[e[0],e[1],t[0],t[1]],r=new Float32Array(4);for(let[e,t]of n.entries()){let n=Number.isFinite(t)?Math.fround(t):NaN,i=Math.abs(n);S(L,Number.isFinite(n)&&(i===0||i>=O)&&i<=999999995904&&(n!==0||t===0),`parameters line coordinate ${e} must be zero or have float32 magnitude in [2^-40, float32(10^12)]`),r[e]=n}return S(L,r[0]!==r[2]||r[1]!==r[3],`parameters line endpoints must be distinct in float32`),r}var G=Object.entries(H).map(([e,t])=>`const code${e[0].toUpperCase()}${e.slice(1)}: u32 = ${t}u;`).join(`
`),K=`
const PLAN_WORDS: u32 = 11u;

struct CutHit {
  vertex: u32,
  interior: u32,
  position: vec2f,
}

fn chainSteps(start: u32, stop: u32, shellLength: u32) -> u32 {
  return (stop + shellLength - start) % shellLength;
}

fn childLength(first: CutHit, last: CutHit, shellLength: u32) -> u32 {
  return 1u + chainSteps(first.vertex, last.vertex, shellLength) + last.interior;
}
`,q=K+`
fn readHit(address: u32) -> CutHit {
  return CutHit(plan[address], plan[address + 1u], vec2f(
    bitcast<f32>(plan[address + 2u]), bitcast<f32>(plan[address + 3u])));
}
`,J=`
fn blockPosition(row: u32) -> vec2f {
  let address = positionsOffset + 2u * row;
  return vec2f(positions[address], positions[address + 1u]);
}
`,ne=G+K+J+N+b+x+`
const EDGE_AREA_FRACTION: f32 = ${y(B)};
const LINE_RESIDUAL_FACTOR: f32 = ${y(V)};

struct CutPlan {
  code: u32,
  shellStart: u32,
  shellLength: u32,
  leftHit: CutHit,
  rightHit: CutHit,
}

fn onlyCode(code: u32) -> CutPlan {
  let empty = CutHit(0u, 0u, vec2f(0.0));
  return CutPlan(code, 0u, 0u, empty, empty);
}

fn writeHit(address: u32, hit: CutHit) {
  plan[address] = hit.vertex;
  plan[address + 1u] = hit.interior;
  plan[address + 2u] = bitcast<u32>(hit.position.x);
  plan[address + 3u] = bitcast<u32>(hit.position.y);
}

struct RoundedCrossing {
  position: vec2f,
  usable: bool,
}

fn roundedCrossing(edgeStart: vec2f, edgeEnd: vec2f, lineFirst: vec2f, lineSecond: vec2f) -> RoundedCrossing {
  // Sort both traversals of the same street edge identically, including when distances tie.
  let reversed = edgeStart.x > edgeEnd.x || (edgeStart.x == edgeEnd.x && edgeStart.y > edgeEnd.y);
  let first = select(edgeStart, edgeEnd, reversed);
  let second = select(edgeEnd, edgeStart, reversed);
  let firstMagnitude = abs(orientExactDeterminant(lineFirst, lineSecond, first));
  let secondMagnitude = abs(orientExactDeterminant(lineFirst, lineSecond, second));
  let magnitudeSum = firstMagnitude + secondMagnitude;
  if (!isFiniteBits(magnitudeSum) || !(min(firstMagnitude, secondMagnitude) > 0.0)) {
    return RoundedCrossing(first, false);
  }

  let useSecond = secondMagnitude < firstMagnitude;
  let nearer = select(first, second, useSecond);
  let farther = select(second, first, useSecond);
  // Signed determinants vary affinely along the edge. Start at the nearer endpoint.
  var point = nearer + (min(firstMagnitude, secondMagnitude) / magnitudeSum) * (farther - nearer);
  if (lineFirst.x == lineSecond.x) { point.x = lineFirst.x; }
  if (lineFirst.y == lineSecond.y) { point.y = lineFirst.y; }
  let inBounds = all(point >= min(first, second)) && all(point <= max(first, second));
  return RoundedCrossing(point, inBounds && any(point != first) && any(point != second));
}

fn isSmallDeterminant(value: f32, limit: f32) -> bool {
  // The shared predicate truncates to float32 magnitude. A strict comparison to a
  // representable limit leaves room for the discarded bits. Exact zero always passes.
  return isFiniteBits(value) && (value == 0.0 || abs(value) < limit);
}

fn maxComponentMagnitude(delta: vec2f) -> f32 {
  return max(abs(delta.x), abs(delta.y));
}

fn hitFitsBounds(
  shellStart: u32, shellLength: u32, hit: CutHit, lineFirst: vec2f, lineSecond: vec2f, edgeAreaLimit: f32
) -> bool {
  if (hit.interior == 0u) { return true; }
  let edgeStart = blockPosition(shellStart + hit.vertex);
  let edgeEnd = blockPosition(shellStart + (hit.vertex + 1u) % shellLength);
  // Replacing edgeStart -> edgeEnd with two segments changes signed area by half this determinant.
  if (!isSmallDeterminant(orientExactDeterminant(edgeStart, edgeEnd, hit.position), edgeAreaLimit)) {
    return false;
  }
  if (lineFirst.x == lineSecond.x || lineFirst.y == lineSecond.y) { return true; }
  let lineSpan = maxComponentMagnitude(lineSecond - lineFirst);
  let edgeSpan = maxComponentMagnitude(edgeEnd - edgeStart);
  let residualLimit = (lineSpan * LINE_RESIDUAL_FACTOR) * edgeSpan;
  return isSmallDeterminant(orientExactDeterminant(lineFirst, lineSecond, hit.position), residualLimit);
}

fn separatesChain(shellStart: u32, shellLength: u32, first: CutHit, last: CutHit) -> bool {
  // Exclude the original cut vertices. All other vertices must stay on the interior side
  // of the shared closing edge after intersection rounding.
  let stop = chainSteps(first.vertex, last.vertex, shellLength) + last.interior;
  for (var step = 1u; step < stop; step++) {
    let point = blockPosition(shellStart + (first.vertex + step) % shellLength);
    if (orientSign(last.position, first.position, point) != 1) { return false; }
  }
  return true;
}

fn planBlock(parent: u32, lineFirst: vec2f, lineSecond: vec2f) -> CutPlan {
  let shellRing = polygonOffsets[polygonOffsetsOffset + parent];
  let ringEnd = polygonOffsets[polygonOffsetsOffset + parent + 1u];
  if (ringEnd <= shellRing || ringEnd > INPUT_RING_CAPACITY ||
      (parent == 0u && shellRing != 0u)) {
    return onlyCode(codeInvalid);
  }
  if (ringEnd - shellRing > 1u) { return onlyCode(codeUnsupportedHole); }
  let shellStart = ringOffsets[ringOffsetsOffset + shellRing];
  let shellEnd = ringOffsets[ringOffsetsOffset + ringEnd];
  if (shellEnd <= shellStart || shellEnd > INPUT_POSITION_CAPACITY ||
      shellEnd - shellStart < 3u || (parent == 0u && shellStart != 0u)) {
    return onlyCode(codeInvalid);
  }
  let shellLength = shellEnd - shellStart;
  let first = blockPosition(shellStart);
  var previous = blockPosition(shellEnd - 1u);
  var current = first;
  if (!supportedPoint(first) || !supportedPoint(previous)) { return onlyCode(codeInvalid); }
  let firstSide = orientSign(lineFirst, lineSecond, first);
  var currentSide = firstSide;
  var positive = false;
  var negative = false;
  var touches = false;
  var lineEdge = false;
  var hasPositiveTurn = false;
  var hasNegativeTurn = false;
  var largestTurnEstimate = -1.0;
  var areaFirst = first;
  var areaSecond = first;
  var areaThird = first;
  var unusableHit = false;
  var leftCount = 0u;
  var rightCount = 0u;
  var leftHit = CutHit(0u, 0u, vec2f(0.0));
  var rightHit = leftHit;
  // One stored shell is a bounded neighbourhood. Its previous/current/next cursor wraps once.
  for (var vertex = 0u; vertex < shellLength; vertex++) {
    var next = first;
    var nextSide = firstSide;
    if (vertex + 1u < shellLength) {
      next = blockPosition(shellStart + vertex + 1u);
      if (!supportedPoint(next)) { return onlyCode(codeInvalid); }
      nextSide = orientSign(lineFirst, lineSecond, next);
    }
    if (all(current == next)) { return onlyCode(codeInvalid); }
    let turn = orientSign(previous, current, next);
    if (turn == 2 || currentSide == 2 || nextSide == 2) { return onlyCode(codeUnresolved); }
    hasPositiveTurn = hasPositiveTurn || turn > 0;
    hasNegativeTurn = hasNegativeTurn || turn < 0;
    if (turn > 0) {
      // A larger witness permits more of the area budget. The approximate estimate only
      // selects a triangle, whose true area is bounded above by the convex shell's area.
      let incoming = current - previous;
      let outgoing = next - current;
      let areaEstimate = abs(incoming.x * outgoing.y - incoming.y * outgoing.x);
      if (areaEstimate > largestTurnEstimate) {
        largestTurnEstimate = areaEstimate;
        areaFirst = previous;
        areaSecond = current;
        areaThird = next;
      }
    }
    positive = positive || currentSide > 0;
    negative = negative || currentSide < 0;
    touches = touches || currentSide == 0;
    lineEdge = lineEdge || (currentSide == 0 && nextSide == 0);

    if (nextSide != 0 && currentSide != nextSide) {
      var hit = CutHit(vertex, 0u, current);
      if (currentSide != 0) {
        let crossing = roundedCrossing(current, next, lineFirst, lineSecond);
        unusableHit = unusableHit || !crossing.usable;
        hit = CutHit(vertex, 1u, crossing.position);
      }
      if (nextSide > 0) {
        leftHit = hit;
        leftCount += 1u;
      } else {
        rightHit = hit;
        rightCount += 1u;
      }
    }
    previous = current;
    current = next;
    currentSide = nextSide;
  }

  if (!hasPositiveTurn || hasNegativeTurn) { return onlyCode(codeUnsupportedShell); }
  if (!positive || !negative) { return onlyCode(select(codeDisjoint, codeTangent, touches)); }
  if (unusableHit || lineEdge || leftCount != 1u || rightCount != 1u ||
      leftHit.vertex == rightHit.vertex || all(leftHit.position == rightHit.position) ||
      childLength(leftHit, rightHit, shellLength) < 3u || childLength(rightHit, leftHit, shellLength) < 3u) {
    return onlyCode(codeUnresolved);
  }
  // The two edge replacements together can change the area by at most 2^-20 of the parent.
  let areaWitness = orientExactDeterminant(areaFirst, areaSecond, areaThird);
  let edgeAreaLimit = areaWitness * EDGE_AREA_FRACTION;
  if (!hitFitsBounds(shellStart, shellLength, leftHit, lineFirst, lineSecond, edgeAreaLimit) ||
      !hitFitsBounds(shellStart, shellLength, rightHit, lineFirst, lineSecond, edgeAreaLimit)) {
    return onlyCode(codeUnresolved);
  }
  if (!separatesChain(shellStart, shellLength, leftHit, rightHit) ||
      !separatesChain(shellStart, shellLength, rightHit, leftHit)) {
    return onlyCode(codeUnresolved);
  }
  return CutPlan(codeSplit, shellStart, shellLength, leftHit, rightHit);
}
`,re=q+J+M+`
fn writeBoundary(row: u32, point: vec2f, halfEdge: u32) {
  let address = outputPositionsOffset + 2u * row;
  outputPositions[address] = point.x;
  outputPositions[address + 1u] = point.y;
  outputHalfEdges[outputHalfEdgesOffset + row] = halfEdge;
}

fn writeChild(
  destination: u32, shellStart: u32, shellLength: u32, first: CutHit, last: CutHit
) {
  writeBoundary(destination, first.position, halfEdges[halfEdgesOffset + shellStart + first.vertex]);
  let steps = chainSteps(first.vertex, last.vertex, shellLength);
  for (var step = 1u; step <= steps; step++) {
    let source = shellStart + (first.vertex + step) % shellLength;
    var halfEdge = halfEdges[halfEdgesOffset + source];
    if (step == steps && last.interior == 0u) { halfEdge = NONE; }
    writeBoundary(destination + step, blockPosition(source), halfEdge);
  }
  if (last.interior != 0u) { writeBoundary(destination + steps + 1u, last.position, NONE); }
}
`,Y=`
fn lineFirstPoint() -> vec2f {
  return vec2f(line[lineOffset], line[lineOffset + 1u]);
}
fn lineSecondPoint() -> vec2f {
  return vec2f(line[lineOffset + 2u], line[lineOffset + 3u]);
}
`;function ie(e,t,n){let r=n*11*Uint32Array.BYTES_PER_ELEMENT;c(e.device,t,`parent subdivision plan`,r,`reduce blocks.sourceFeatureRows length`),d(t,`parent subdivision plan byteLength`,r,1,e.device.limits.maxBufferSize)}function X(e,t,n){let{blocks:i,output:a,parameters:o}=n,{geometry:s,status:c}=a,l=i.sourceFeatureRows.length,u=a.sourceFeatureRows.length,d=(n,i)=>r(e,`${t}-internal-${n}`,`uint32`,i),f=_,p=(e,t)=>_(e,t,`read_write`),m=(n,r)=>v(e,{id:`${t}-${n}`,operation:R,...r}),y=d(`header`,4),b=d(`diagnostics`,2),x=d(`plan`,l*11),S=d(`child-demand`,l),C=d(`vertex-demand`,l),w=d(`child-prefix`,l),T=d(`vertex-prefix`,l),E=d(`publication`,4),D=f(`line`,o),O=f(`header`,y),k=f(`plan`,x),A=f(`childPrefix`,w),j=f(`vertexPrefix`,T),M=f(`publication`,E),P=f(`positions`,i.geometry.positions);return[m(`read-block-status`,{invocationCount:1,bindings:[f(`blockCount`,i.status.count),f(`blockRequired`,i.status.requiredCount),f(`blockOverflow`,i.status.overflow),f(`blockCandidate`,i.status.candidateOverflow),f(`blockIncomplete`,i.status.inputIncomplete),f(`blockInvalid`,i.status.invalidCount),f(`blockUnresolved`,i.status.unresolvedCount),p(`header`,y)],declarations:`override PARENT_CAPACITY: u32;`,constants:{PARENT_CAPACITY:l},body:`
  let live = blockCount[blockCountOffset];
  let required = blockRequired[blockRequiredOffset];
  let invalid = live > PARENT_CAPACITY || required < live;
  header[headerOffset] = min(live, PARENT_CAPACITY);
  header[headerOffset + 1u] = u32(invalid || required != live ||
    blockOverflow[blockOverflowOffset] != 0u || blockCandidate[blockCandidateOffset] != 0u ||
    blockIncomplete[blockIncompleteOffset] != 0u || blockInvalid[blockInvalidOffset] != 0u ||
    blockUnresolved[blockUnresolvedOffset] != 0u);
  header[headerOffset + 2u] = u32(blockCandidate[blockCandidateOffset] != 0u);
  header[headerOffset + 3u] = u32(invalid);`}),m(`check-line-and-certificate`,{invocationCount:1,bindings:[D,f(`blockComplete`,i.status.complete),p(`header`,y),p(`diagnostics`,b)],declarations:N+Y,body:`
  let first = lineFirstPoint();
  let second = lineSecondPoint();
  header[headerOffset + 1u] |= u32(blockComplete[blockCompleteOffset] != 1u);
  header[headerOffset + 3u] |= u32(!supportedPoint(first) || !supportedPoint(second) || all(first == second));
  diagnostics[diagnosticsOffset] = 0u;
  diagnostics[diagnosticsOffset + 1u] = 0u;`}),m(`classify-shells`,{invocationCount:l,workgroupSize:32,bindings:[O,D,P,f(`polygonOffsets`,i.geometry.polygonOffsets),f(`ringOffsets`,i.geometry.ringOffsets),p(`plan`,x),_(`diagnostics`,b,`atomic`)],declarations:`
override INPUT_RING_CAPACITY: u32;
override INPUT_POSITION_CAPACITY: u32;
`+ne+Y,constants:{INPUT_RING_CAPACITY:i.geometry.ringOffsets.length-1,INPUT_POSITION_CAPACITY:i.geometry.positions.length},body:`
  let address = planOffset + PLAN_WORDS * index;
  plan[address] = codeNotProcessed;
  if (index >= header[headerOffset] || header[headerOffset + 1u] != 0u ||
      header[headerOffset + 3u] != 0u) { return; }

  let result = planBlock(index, lineFirstPoint(), lineSecondPoint());
  plan[address] = result.code;
  if (result.code == codeInvalid) { atomicAdd(&diagnostics[diagnosticsOffset], 1u); }
  if (result.code == codeUnsupportedHole || result.code == codeUnsupportedShell ||
      result.code == codeUnresolved) { atomicAdd(&diagnostics[diagnosticsOffset + 1u], 1u); }
  if (result.code != codeSplit) { return; }

  plan[address + 1u] = result.shellStart;
  plan[address + 2u] = result.shellLength;
  writeHit(address + 3u, result.leftHit);
  writeHit(address + 7u, result.rightHit);`}),m(`count-pair-demands`,{invocationCount:l,bindings:[k,p(`childDemand`,S),p(`vertexDemand`,C)],declarations:G+q,body:`
  let address = planOffset + PLAN_WORDS * index;
  var children = 0u;
  var vertices = 0u;
  if (plan[address] == codeSplit) {
    let leftHit = readHit(address + 3u);
    let rightHit = readHit(address + 7u);
    // The chains together use every source vertex and both copies of each interior hit.
    vertices = plan[address + 2u] + 2u + leftHit.interior + rightHit.interior;
    children = 2u;
  }
  childDemand[childDemandOffset + index] = children;
  vertexDemand[vertexDemandOffset + index] = vertices;`}),...new h({id:`${t}-scan-children`,input:S,output:w,mode:`inclusive`}).getCommandNodes(e),...new h({id:`${t}-scan-vertices`,input:C,output:T,mode:`inclusive`}).getCommandNodes(e),m(`fit-whole-pairs`,{invocationCount:1,bindings:[A,j,p(`publication`,E)],declarations:`
override PARENT_CAPACITY: u32;
override CHILD_CAPACITY: u32;
override VERTEX_CAPACITY: u32;
`+g(`childPrefix`)+g(`vertexPrefix`),constants:{PARENT_CAPACITY:l,CHILD_CAPACITY:u,VERTEX_CAPACITY:s.positions.length},body:`
  let parentEnd = min(
    upperBoundChildPrefix(0u, PARENT_CAPACITY, CHILD_CAPACITY),
    upperBoundVertexPrefix(0u, PARENT_CAPACITY, VERTEX_CAPACITY)
  );
  var children = 0u;
  var vertices = 0u;
  if (parentEnd > 0u) {
    children = childPrefix[childPrefixOffset + parentEnd - 1u];
    vertices = vertexPrefix[vertexPrefixOffset + parentEnd - 1u];
  }
  publication[publicationOffset] = parentEnd;
  publication[publicationOffset + 1u] = children;
  publication[publicationOffset + 2u] = childPrefix[childPrefixOffset + PARENT_CAPACITY - 1u];
  publication[publicationOffset + 3u] = vertices;`}),m(`write-boundaries`,{invocationCount:l,bindings:[k,M,j,P,f(`halfEdges`,i.boundaryHalfEdges),p(`outputPositions`,s.positions),p(`outputHalfEdges`,a.boundaryHalfEdges)],declarations:G+re,body:`
  let address = planOffset + PLAN_WORDS * index;
  if (index >= publication[publicationOffset] || plan[address] != codeSplit) { return; }
  var vertexStart = 0u;
  if (index > 0u) { vertexStart = vertexPrefix[vertexPrefixOffset + index - 1u]; }
  let shellStart = plan[address + 1u];
  let shellLength = plan[address + 2u];
  let leftHit = readHit(address + 3u);
  let rightHit = readHit(address + 7u);
  writeChild(vertexStart, shellStart, shellLength, leftHit, rightHit);
  writeChild(vertexStart + childLength(leftHit, rightHit, shellLength), shellStart, shellLength, rightHit, leftHit);`}),m(`write-child-offsets`,{invocationCount:u+1,bindings:[M,A,j,k,p(`featureOffsets`,s.featureOffsets),p(`polygonOffsets`,s.polygonOffsets),p(`ringOffsets`,s.ringOffsets),p(`sourceRows`,a.sourceFeatureRows)],declarations:g(`childPrefix`)+q,body:`
  let written = publication[publicationOffset + 1u];
  let row = min(index, written);
  featureOffsets[featureOffsetsOffset + index] = row;
  polygonOffsets[polygonOffsetsOffset + index] = row;
  var vertexStart = publication[publicationOffset + 3u];
  if (index < written) {
    let parent = upperBoundChildPrefix(0u, publication[publicationOffset], index);
    sourceRows[sourceRowsOffset + index] = parent;
    vertexStart = 0u;
    if (parent > 0u) { vertexStart = vertexPrefix[vertexPrefixOffset + parent - 1u]; }
    if (index % 2u == 1u) {
      let address = planOffset + PLAN_WORDS * parent;
      vertexStart += childLength(readHit(address + 3u), readHit(address + 7u), plan[address + 2u]);
    }
  }
  ringOffsets[ringOffsetsOffset + index] = vertexStart;`}),m(`write-parent-codes`,{invocationCount:l,bindings:[k,M,p(`parentCodes`,a.subdivisionCodes)],declarations:G+q,body:`
  let code = plan[planOffset + PLAN_WORDS * index];
  parentCodes[parentCodesOffset + index] =
    select(code, codeOverflow, code == codeSplit && index >= publication[publicationOffset]);`}),m(`write-counts`,{invocationCount:1,bindings:[M,O,p(`countOut`,c.count),p(`requiredOut`,c.requiredCount),p(`overflowOut`,c.overflow),p(`candidateOut`,c.candidateOverflow),p(`inputIncompleteOut`,c.inputIncomplete)],body:`
  let count = publication[publicationOffset + 1u];
  let required = publication[publicationOffset + 2u];
  countOut[countOutOffset] = count;
  requiredOut[requiredOutOffset] = required;
  overflowOut[overflowOutOffset] = u32(count < required);
  candidateOut[candidateOutOffset] = header[headerOffset + 2u];
  inputIncompleteOut[inputIncompleteOutOffset] = header[headerOffset + 1u];`}),m(`write-completeness`,{invocationCount:1,bindings:[M,O,f(`diagnostics`,b),p(`invalidOut`,c.invalidCount),p(`unresolvedOut`,c.unresolvedCount),p(`completeOut`,c.complete)],body:`
  let invalid = diagnostics[diagnosticsOffset] + header[headerOffset + 3u];
  let unresolved = diagnostics[diagnosticsOffset + 1u];
  invalidOut[invalidOutOffset] = invalid;
  unresolvedOut[unresolvedOutOffset] = unresolved;
  completeOut[completeOutOffset] = u32(invalid == 0u && unresolved == 0u &&
    header[headerOffset + 1u] == 0u && publication[publicationOffset + 1u] == publication[publicationOffset + 2u]);`})]}var ae=class{id;spatialContext;props;estimatedCommandNodeCount=32;constructor(r){let o=i(r,[`id`,`blocks`,`spatialContext`,`parameters`,`output`]),c=o.id??`street-parcel-subdivision`;this.id=c,this.spatialContext=e(c,o.spatialContext&&n(o.spatialContext),t),p(c,this.estimatedCommandNodeCount),S(c,!!o.blocks,`blocks is required`),S(c,!!o.output,`output is required`);let l=i(o.blocks,[`geometry`,`sourceFeatureRows`,`boundaryHalfEdges`,`status`]),h=i(o.output,[`geometry`,`sourceFeatureRows`,`boundaryHalfEdges`,`subdivisionCodes`,`status`]);S(c,!!l.geometry,`blocks.geometry is required`),S(c,!!l.status,`blocks.status is required`),S(c,!!h.geometry,`output.geometry is required`),S(c,!!h.status,`output.status is required`);let g=[`kind`,`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`],_=Object.freeze({...l,geometry:i(l.geometry,g),status:i(l.status,j)}),v=Object.freeze({...h,geometry:i(h.geometry,g),status:a(c,h.status,U)});S(c,_.geometry.kind===`polygons`,`blocks.geometry.kind must be polygons`),S(c,v.geometry.kind===`polygons`,`output.geometry.kind must be polygons`);let y=Q({blocks:_,parameters:o.parameters}),b=$(v),x={...y,...b};for(let[e,t]of Object.entries(x)){let n=e===`parameters`?`float32x4`:e.endsWith(`.positions`)?`float32x2`:`uint32`;f(t,[n],{id:c,contributor:R},e),(e===`parameters`||e.includes(`.status.`))&&u(c,e,t,1)}let C=_.sourceFeatureRows.length,w=_.geometry.positions.length,T=v.sourceFeatureRows.length;d(c,`blocks.sourceFeatureRows length`,C,1,z),d(c,`blocks.geometry.positions length`,w,1,z),d(c,`blocks.geometry.ringOffsets length`,_.geometry.ringOffsets.length,2,z+1),u(c,`blocks.geometry.featureOffsets`,_.geometry.featureOffsets,C+1),u(c,`blocks.geometry.polygonOffsets`,_.geometry.polygonOffsets,C+1),u(c,`blocks.boundaryHalfEdges`,_.boundaryHalfEdges,w),d(c,`output.sourceFeatureRows length`,T,1,2*C),d(c,`output.geometry.positions length`,v.geometry.positions.length,1,w+4*C),u(c,`output.geometry.featureOffsets`,v.geometry.featureOffsets,T+1),u(c,`output.geometry.polygonOffsets`,v.geometry.polygonOffsets,T+1),u(c,`output.geometry.ringOffsets`,v.geometry.ringOffsets,T+1),u(c,`output.boundaryHalfEdges`,v.boundaryHalfEdges,v.geometry.positions.length),u(c,`output.subdivisionCodes`,v.subdivisionCodes,C),m(c,b,y),s(c,b),this.props=Object.freeze({...o,blocks:_,spatialContext:this.spatialContext,output:v})}getCommandNodes(e){return Z(e,this.id,this.props),X(e,this.id,this.props)}};function Z(e,t,n){let r={...Q(n),...$(n.output)};l(t,e,Object.values(r)),o(e,t,r),ie(e,t,n.blocks.sourceFeatureRows.length)}function Q({blocks:e,parameters:t}){return{"blocks.geometry.positions":e.geometry.positions,"blocks.geometry.featureOffsets":e.geometry.featureOffsets,"blocks.geometry.polygonOffsets":e.geometry.polygonOffsets,"blocks.geometry.ringOffsets":e.geometry.ringOffsets,"blocks.sourceFeatureRows":e.sourceFeatureRows,"blocks.boundaryHalfEdges":e.boundaryHalfEdges,...Object.fromEntries(j.map(t=>[`blocks.status.${t}`,e.status[t]])),parameters:t}}function $(e){return{"output.geometry.positions":e.geometry.positions,"output.geometry.featureOffsets":e.geometry.featureOffsets,"output.geometry.polygonOffsets":e.geometry.polygonOffsets,"output.geometry.ringOffsets":e.geometry.ringOffsets,"output.sourceFeatureRows":e.sourceFeatureRows,"output.boundaryHalfEdges":e.boundaryHalfEdges,"output.subdivisionCodes":e.subdivisionCodes,...Object.fromEntries(U.map(t=>[`output.status.${t}`,e.status[t]]))}}export{T as _,W as a,te as c,I as d,ee as f,E as g,D as h,X as i,P as l,C as m,$ as n,F as o,A as p,Z as r,N as s,ae as t,M as u,w as v,j as y};