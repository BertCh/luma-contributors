import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{i as t,n,r}from"./gpu-delaunay-tessellation-J8bZnw0d.js";import{t as i}from"./common-BvC4CAOY.js";import{b as a}from"./spatial-context-DmS4L1rK.js";import{d as o,n as s,r as c}from"./construction-snapshot-DoJVhTks.js";import{t as l}from"./gpu-compaction-By9Qv3eQ.js";import{C as u,_ as d,j as f,v as p,w as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as h}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{s as g,t as _}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as v}from"./status-MPS6789t.js";import{n as y}from"./exact-orientation-wgsl-Dp1z44NC.js";import{n as b,t as x}from"./triangle-circumcircle-wgsl-D3_EHAxH.js";import{a as S,i as C}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as w}from"./gpu-scan-DYqXBYCv.js";import{t as T}from"./binary-search-wgsl-KqEjkes6.js";import{a as E}from"./wgsl-common-BKrfDSni.js";import{s as D}from"./point-observations-CeqP-hIo.js";import{t as O}from"./pointer-driver-CjmdXmUy.js";import{d as k,n as A}from"./parameters-CuJ8ejtu.js";import{A as j,C as M,E as ee,S as te,T as ne,b as re,h as ie,j as ae,m as oe,p as se,w as N,x as ce}from"./pointer-overlay-BrluZLp7.js";var P=31122951,F=2147483647,I=[`count`,`requiredCount`,`vertexCount`,`requiredVertexCount`,`overflow`,`complete`,`invalidCount`,`candidateOverflow`,`unresolvedCount`],L=I.length;function R(e){return I.map((t,n)=>({field:t,word:n,view:e.status[t]}))}function z(e){let{geometry:t,sourceFeatureRows:n}=e;return{"output.polygons.geometry.positions":t.positions,"output.polygons.geometry.featureOffsets":t.featureOffsets,"output.polygons.geometry.polygonOffsets":t.polygonOffsets,"output.polygons.geometry.ringOffsets":t.ringOffsets,"output.polygons.sourceFeatureRows":n,...Object.fromEntries(R(e).map(({field:e,view:t})=>[`output.polygons.status.${e}`,t]))}}function B(t,n){let{geometry:r,sourceFeatureRows:i,status:a}=n;return e(t,typeof r==`object`&&!!r&&!Array.isArray(r),`output.polygons.geometry must be a polygon geometry object`),e(t,typeof a==`object`&&!!a&&!Array.isArray(a),`output.polygons.status must be a status object`),{geometry:s(r,[`kind`,`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`]),sourceFeatureRows:i,status:c(t,a,I,`output.polygons.status`)}}function V(t,n,r){let{geometry:i,sourceFeatureRows:a}=r;d(t,`positions rows with output.polygons`,n,0,P),e(t,i.kind===`polygons`,`output.polygons.geometry.kind must be polygons`),f(i.positions,[`float32x2`],`${t} output.polygons.geometry.positions`),d(t,`output.polygons.geometry.positions rows`,i.positions.length,0,F),f(a,[`uint32`],`${t} output.polygons.sourceFeatureRows`);let o=a.length;d(t,`output.polygons.sourceFeatureRows rows`,o,0,4294967294);for(let n of[`featureOffsets`,`polygonOffsets`,`ringOffsets`]){let r=`output.polygons.geometry.${n}`,a=i[n];f(a,[`uint32`],`${t} ${r}`),e(t,a.length===o+1,`${r} must contain sourceFeatureRows.length + 1 rows (${o+1})`)}for(let{field:n,word:i,view:a}of R(r)){let r=`output.polygons.status.${n}`;a===void 0?e(t,i>=6,`${r} is required`):(f(a,[`uint32`],`${t} ${r}`),e(t,a.length===1,`${r} must contain one uint32 row`))}C(t,z(r),{separateDispatches:!0}),n>0&&o>0&&i.positions.length>0&&C(t,{"output.polygons.geometry.positions":i.positions,"output.polygons.sourceFeatureRows":a,"output.polygons.geometry.ringOffsets":i.ringOffsets}),C(t,{"output.polygons.geometry.featureOffsets":i.featureOffsets,"output.polygons.geometry.polygonOffsets":i.polygonOffsets,"output.polygons.geometry.ringOffsets":i.ringOffsets})}function H(e,t){return{vertexWords:138*e,linkWords:4*Math.max(e,t)}}var U=`
const READY: u32 = 0u;
const TRIANGLE_COUNT: u32 = 1u;
const INVALID_COUNT: u32 = 2u;
const CANDIDATE_OVERFLOW: u32 = 3u;
const UNRESOLVED_COUNT: u32 = 4u;
const TOPOLOGY_FAILURE: u32 = 5u;
const NO_LINK: u32 = 0xffffffffu;
`,W=`
fn coordinateIsUsable(value: f32) -> bool {
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;
  return magnitude == 0u || (magnitude >= 0x00800000u && magnitude < 0x7f800000u);
}
`,G=`
${W}
${E}
fn readPosition(row: u32) -> vec2f {
  let base = positionsOffset + 2u * row;
  return vec2f(positions[base], positions[base + 1u]);
}
// Finite f32 in numerical order, with both zero signs sharing a key.
fn orderedCoordinateKey(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  if ((bits & 0x7fffffffu) == 0u) { return 0x80000000u; }
  return getOrderedKey(value);
}
fn positionKey(point: vec2f) -> vec2u {
  return vec2u(orderedCoordinateKey(point.x), orderedCoordinateKey(point.y));
}
`,K=`
fn readBounds() -> vec4f {
  return vec4f(
    clipBounds[clipBoundsOffset], clipBounds[clipBoundsOffset + 1u],
    clipBounds[clipBoundsOffset + 2u], clipBounds[clipBoundsOffset + 3u]
  );
}
`,q=`
fn linkNeighbors(edge: u32, firstSite: u32, secondSite: u32) {
  let firstLink = 2u * edge;
  let secondLink = firstLink + 1u;
  let firstPrevious = atomicExchange(&heads[headsOffset + firstSite], firstLink);
  let secondPrevious = atomicExchange(&heads[headsOffset + secondSite], secondLink);
  let firstBase = linksOffset + 2u * firstLink;
  let secondBase = linksOffset + 2u * secondLink;
  links[firstBase] = secondSite;
  links[firstBase + 1u] = firstPrevious;
  links[secondBase] = firstSite;
  links[secondBase + 1u] = secondPrevious;
}
`,le=`
${y}
${b}
${G}
${K}
${U}
const MAXIMUM_NEIGHBOR_COUNT: u32 = 64u;
const MAXIMUM_OPEN_VERTEX_COUNT: u32 = 68u;
const MAXIMUM_CLOSED_VERTEX_COUNT: u32 = 69u;

struct VoronoiRing {
  // Allow a repeated first vertex until the closing duplicate is removed.
  vertices: array<vec2f, MAXIMUM_CLOSED_VERTEX_COUNT>,
  length: u32,
}

fn appendVertex(ring: ptr<function, VoronoiRing>, point: vec2f) -> bool {
  let length = (*ring).length;
  if (length > 0u && all((*ring).vertices[length - 1u] == point)) { return true; }
  if (length == MAXIMUM_CLOSED_VERTEX_COUNT) { return false; }
  (*ring).vertices[length] = point;
  (*ring).length = length + 1u;
  return true;
}

fn maximumMagnitude(point: vec2f) -> f32 {
  return max(abs(point.x), abs(point.y));
}

fn survivesScaling(point: vec2f, scaledPoint: vec2f) -> bool {
  let zero = vec2u(0u);
  let magnitudeMask = vec2u(0x7fffffffu);
  return coordinateIsUsable(scaledPoint.x) && coordinateIsUsable(scaledPoint.y) &&
    all(((bitcast<vec2u>(point) & magnitudeMask) == zero) ==
      ((bitcast<vec2u>(scaledPoint) & magnitudeMask) == zero));
}

struct VoronoiSide {
  distance: f32,
  usable: bool,
}

fn bisectorSide(point: vec2f, first: vec2f, second: vec2f, direction: vec2f) -> VoronoiSide {
  if (direction.x == 0.0 || direction.y == 0.0) {
    let axis = select(0u, 1u, direction.x == 0.0);
    // Add the sites before subtracting, so nearby points survive cancellation
    // between opposite sites. Omitting the normal's magnitude only rescales t.
    // Rounding the sum cannot cross the exactly representable doubled point.
    let distance = 2.0 * point[axis] - (first[axis] + second[axis]);
    if (distance == 0.0) {
      // This determinant is first + second - 2 * point. Check that a rounded
      // zero is a true tie before accepting it on both sides of the bisector.
      let orientation = orientSign(
        vec2f(first[axis], -1.0), vec2f(second[axis], 1.0), vec2f(point[axis], 0.0)
      );
      if (orientation != 0) { return VoronoiSide(0.0, false); }
    }
    return VoronoiSide(select(-distance, distance, direction[axis] > 0.0), true);
  }
  // Keeping the point-to-site displacements separate avoids rounding the
  // midpoint onto a close site in the usual oblique case.
  return VoronoiSide(dot((point - first) + (point - second), direction), true);
}

fn clipVoronoiRing(
  ring: ptr<function, VoronoiRing>, first: vec2f, second: vec2f, bounds: vec4f, keepLowSide: bool
) -> bool {
  let extent = max(max(maximumMagnitude(first), maximumMagnitude(second)),
    max(maximumMagnitude(bounds.xy), maximumMagnitude(bounds.zw)));
  let power = frexp(extent).exp;
  let scaledFirst = scaleTrianglePosition(first, -power);
  let scaledSecond = scaleTrianglePosition(second, -power);
  let scaledMinimum = scaleTrianglePosition(bounds.xy, -power);
  let scaledMaximum = scaleTrianglePosition(bounds.zw, -power);
  if (!survivesScaling(first, scaledFirst) || !survivesScaling(second, scaledSecond) ||
      !survivesScaling(bounds.xy, scaledMinimum) ||
      !survivesScaling(bounds.zw, scaledMaximum)) { return false; }
  let direction = getScaledTriangleEdge(first, second).direction;
  if (all(direction == vec2f(0.0)) ||
      (first.x != second.x && (direction.x == 0.0 || scaledFirst.x == scaledSecond.x)) ||
      (first.y != second.y && (direction.y == 0.0 || scaledFirst.y == scaledSecond.y))) {
    return false;
  }
  let sideMultiplier = select(-1.0, 1.0, keepLowSide);
  var clipped: VoronoiRing;
  var previous = (*ring).vertices[(*ring).length - 1u];
  var scaledPrevious = scaleTrianglePosition(previous, -power);
  if (!survivesScaling(previous, scaledPrevious)) { return false; }
  let initialSide = bisectorSide(scaledPrevious, scaledFirst, scaledSecond, direction);
  if (!initialSide.usable) { return false; }
  var previousSide = sideMultiplier * initialSide.distance;
  var maximumSideMagnitude = abs(previousSide);
  for (var vertexIndex = 0u; vertexIndex < MAXIMUM_OPEN_VERTEX_COUNT; vertexIndex++) {
    if (vertexIndex == (*ring).length) { break; }
    let current = (*ring).vertices[vertexIndex];
    let scaledCurrent = scaleTrianglePosition(current, -power);
    if (!survivesScaling(current, scaledCurrent)) { return false; }
    let side = bisectorSide(scaledCurrent, scaledFirst, scaledSecond, direction);
    if (!side.usable) { return false; }
    let currentSide = sideMultiplier * side.distance;
    maximumSideMagnitude = max(maximumSideMagnitude, abs(currentSide));
    if ((previousSide < 0.0 && currentSide > 0.0) || (previousSide > 0.0 && currentSide < 0.0)) {
      let previousMagnitude = abs(previousSide);
      let currentMagnitude = abs(currentSide);
      // Interpolate from the closer endpoint so the fraction never exceeds one half.
      let closer = select(scaledCurrent, scaledPrevious, previousMagnitude < currentMagnitude);
      let farther = select(scaledPrevious, scaledCurrent, previousMagnitude < currentMagnitude);
      let fraction = min(previousMagnitude, currentMagnitude) / (previousMagnitude + currentMagnitude);
      let scaledCrossing = select(
        closer + fraction * (farther - closer),
        0.5 * (scaledPrevious + scaledCurrent),
        previousMagnitude == currentMagnitude
      );
      // Preserve constant coordinates (in particular rectangle sides), and keep the rounded
      // crossing within its edge's coordinate intervals when restoring the original scale.
      let crossing = scaleTrianglePosition(scaledCrossing, power);
      if (!appendVertex(&clipped, clamp(crossing, min(previous, current), max(previous, current)))) {
        return false;
      }
    }
    if (currentSide <= 0.0 && !appendVertex(&clipped, current)) { return false; }
    previous = current;
    scaledPrevious = scaledCurrent;
    previousSide = currentSide;
  }
  if (direction.x != 0.0 && direction.y != 0.0) {
    // Treat a whole ring in the float32 cancellation band as unresolved. This
    // includes a vanished oblique bisector for which both cells see only ties.
    let termMagnitude = 2.0 * max(abs(scaledMinimum), abs(scaledMaximum)) +
      abs(scaledFirst) + abs(scaledSecond);
    let cancellationBound = 9.5367431640625e-7 * dot(termMagnitude, abs(direction));
    if (maximumSideMagnitude <= cancellationBound) { return false; }
  }
  if (clipped.length > 1u && all(clipped.vertices[0] == clipped.vertices[clipped.length - 1u])) {
    clipped.length--;
  }
  if (clipped.length > MAXIMUM_OPEN_VERTEX_COUNT) { return false; }
  *ring = clipped;
  return true;
}
`;function ue(e){return`const SITE_COUNT: u32 = ${e}u;\n${le}`}var de=`
// Dispatch over sorted ranks for duplicate detection, but write by source row for stable scans.
let site = sortedSites[sortedSitesOffset + index];
vertexCounts[vertexCountsOffset + site] = 0u;
if (atomicLoad(&state[stateOffset + READY]) == 0u ||
    atomicLoad(&state[stateOffset + INVALID_COUNT]) != 0u) { return; }
let point = readPosition(site);
let triangleCount = atomicLoad(&state[stateOffset + TRIANGLE_COUNT]);
// The second half of heads is a per-site mark written by malformed edge invocations.
// This sole writer of the count for this site runs before other per-site failure paths.
if (heads[headsOffset + SITE_COUNT + site] == 0u) {
  atomicAdd(&state[stateOffset + UNRESOLVED_COUNT], 1u);
  return;
}
var link = heads[headsOffset + site];
if (index > 0u) {
  let previousSite = sortedSites[sortedSitesOffset + index - 1u];
  if (all(positionKey(point) == positionKey(readPosition(previousSite)))) {
    if (link != NO_LINK) {
      atomicAdd(&state[stateOffset + UNRESOLVED_COUNT], 1u);
      atomicStore(&state[stateOffset + TOPOLOGY_FAILURE], 1u);
    }
    return;
  }
}
if (triangleCount == 0u) {
  let first = readPosition(sortedSites[sortedSitesOffset]);
  let last = readPosition(sortedSites[sortedSitesOffset + SITE_COUNT - 1u]);
  if (orientSign(first, last, point) != 0) {
    atomicAdd(&state[stateOffset + UNRESOLVED_COUNT], 1u);
    atomicStore(&state[stateOffset + TOPOLOGY_FAILURE], 1u);
    return;
  }
} else if (link == NO_LINK) {
  atomicAdd(&state[stateOffset + UNRESOLVED_COUNT], 1u);
  atomicStore(&state[stateOffset + TOPOLOGY_FAILURE], 1u);
  return;
}

// Atomic insertion order is arbitrary. Sort the bounded list by source row before clipping.
var neighborRows: array<u32, MAXIMUM_NEIGHBOR_COUNT>;
var neighborCount = 0u;
for (var neighborIndex = 0u; neighborIndex < MAXIMUM_NEIGHBOR_COUNT; neighborIndex++) {
  if (link == NO_LINK) { break; }
  let base = linksOffset + 2u * link;
  let neighbor = links[base];
  link = links[base + 1u];
  var insertion = neighborIndex;
  for (var shift = 0u; shift < MAXIMUM_NEIGHBOR_COUNT; shift++) {
    if (insertion == 0u || neighborRows[insertion - 1u] < neighbor) { break; }
    neighborRows[insertion] = neighborRows[insertion - 1u];
    insertion--;
  }
  neighborRows[insertion] = neighbor;
  neighborCount++;
}
if (link != NO_LINK) {
  atomicStore(&state[stateOffset + CANDIDATE_OVERFLOW], 1u);
  atomicAdd(&state[stateOffset + UNRESOLVED_COUNT], 1u);
  return;
}

let bounds = readBounds();
var ring: VoronoiRing;
ring.length = 4u;
ring.vertices[0] = bounds.xy;
ring.vertices[1] = vec2f(bounds.z, bounds.y);
ring.vertices[2] = bounds.zw;
ring.vertices[3] = vec2f(bounds.x, bounds.w);
for (var neighborIndex = 0u; neighborIndex < MAXIMUM_NEIGHBOR_COUNT; neighborIndex++) {
  if (neighborIndex == neighborCount || ring.length < 3u) { break; }
  let neighbor = neighborRows[neighborIndex];
  let first = readPosition(min(site, neighbor));
  let second = readPosition(max(site, neighbor));
  if (!clipVoronoiRing(&ring, first, second, bounds, site < neighbor)) {
    atomicAdd(&state[stateOffset + UNRESOLVED_COUNT], 1u);
    return;
  }
}
if (ring.length < 3u) { return; }

// The retained region is convex and in rectangle winding. An orientation fan
// distinguishes positive-area geometry from line or point contacts after rounding.
var areaSign = 0i;
for (var corner = 2u; corner < MAXIMUM_OPEN_VERTEX_COUNT; corner++) {
  if (corner == ring.length) { break; }
  let orientation = orientSign(ring.vertices[0], ring.vertices[corner - 1u], ring.vertices[corner]);
  if (orientation == 1) { areaSign = 1i; break; }
  if (orientation != 0) { areaSign = orientation; }
}
if (areaSign != 1i) {
  if (areaSign != 0i) { atomicAdd(&state[stateOffset + UNRESOLVED_COUNT], 1u); }
  return;
}

let vertexBase = scratchPositionsOffset + 2u * MAXIMUM_CLOSED_VERTEX_COUNT * site;
for (var corner = 0u; corner < MAXIMUM_CLOSED_VERTEX_COUNT; corner++) {
  if (corner > ring.length) { break; }
  let position = ring.vertices[select(corner, 0u, corner == ring.length)];
  scratchPositions[vertexBase + 2u * corner] = position.x;
  scratchPositions[vertexBase + 2u * corner + 1u] = position.y;
}
vertexCounts[vertexCountsOffset + site] = ring.length + 1u;
`,J=`GPUVoronoiDiagram`;function Y(e,t,n=`u32`){return{name:e,view:t,type:n,access:`read`}}function X(e,t,n=`u32`){return{name:e,view:t,type:n,access:`read_write`}}function fe(e,t){let{id:n,positions:r,clipBounds:i,output:a,triangleCapacity:s}=t,c=r.length,l=t.sortedEdges.length,{vertexWords:u,linkWords:d}=H(c,l),f=(t,r)=>o(e,`${n}-${t}`,`uint32`,r),p=f(`state`,6),m=f(`vertex-counts`,c),v=f(`ring-flags`,c),y=f(`vertex-offsets`,c),b=f(`feature-indices`,c),x=f(`publication`,L),S=o(e,`${n}-positions`,`float32`,u),C=[g(e,{id:`${n}-prepare`,operation:J,invocationCount:1,bindings:[Y(`clipBounds`,i,`f32`),Y(`requested`,t.requestedTriangleCount),Y(`invalidTriangles`,t.invalidTriangleCount),...t.upstreamIncomplete?[Y(`upstreamIncomplete`,t.upstreamIncomplete)]:[],X(`state`,p)],declarations:`${U}
${W}
${K}`,body:`let bounds = readBounds();
let boundsValid = coordinateIsUsable(bounds.x) && coordinateIsUsable(bounds.y) &&
  coordinateIsUsable(bounds.z) && coordinateIsUsable(bounds.w) && all(bounds.xy < bounds.zw);
let requestedCount = requested[requestedOffset];
let upstream = ${t.upstreamIncomplete?`upstreamIncomplete[upstreamIncompleteOffset]`:`0u`};
let capacityLoss = requestedCount > ${s}u || (upstream & 1u) != 0u;
let invalidCount = invalidTriangles[invalidTrianglesOffset] + select(1u, 0u, boundsValid);
state[stateOffset + READY] = select(0u, 1u, !capacityLoss && upstream == 0u && invalidCount == 0u);
state[stateOffset + TRIANGLE_COUNT] = min(requestedCount, ${s}u);
state[stateOffset + INVALID_COUNT] = invalidCount;
state[stateOffset + CANDIDATE_OVERFLOW] = select(0u, 1u, capacityLoss);
state[stateOffset + UNRESOLVED_COUNT] = 0u;
state[stateOffset + TOPOLOGY_FAILURE] = 0u;`})];if(c>0){let a=f(`site-rows`,c),o=f(`x-keys`,c),s=f(`y-keys`,c),u=f(`sorted-coordinate-keys`,2*c),x=f(`neighbor-heads`,2*c),E=f(`neighbor-links`,d),D=h(e,{id:`${n}-site-sort`,operation:J,indices:a,indicesAreIdentity:!0,keys:[{view:o},{view:s}]});C.push(g(e,{id:`${n}-site-keys`,operation:J,invocationCount:c,bindings:[Y(`positions`,r,`f32`),X(`siteRows`,a),X(`firstKeys`,o),X(`secondKeys`,s),X(`state`,p,`atomic<u32>`)],declarations:`${U}
${G}
const INVALID_COORDINATE_KEY: u32 = 0xffffffffu;`,body:`let point = readPosition(index);
let usable = coordinateIsUsable(point.x) && coordinateIsUsable(point.y);
if (!usable) { atomicAdd(&state[stateOffset + INVALID_COUNT], 1u); }
siteRows[siteRowsOffset + index] = index;
let keys = positionKey(point);
firstKeys[firstKeysOffset + index] = select(INVALID_COORDINATE_KEY, keys.x, usable);
secondKeys[secondKeysOffset + index] = select(INVALID_COORDINATE_KEY, keys.y, usable);`}),...D.nodes,g(e,{id:`${n}-pack-collinear-site-keys`,operation:J,invocationCount:c,bindings:[Y(`sortedSites`,D.sortedIndices),Y(`sortedFirstKeys`,D.sortedPrimaryKeys),Y(`secondKeys`,s),Y(`state`,p),X(`coordinates`,u)],declarations:U,body:`if (state[stateOffset + READY] == 0u ||
    state[stateOffset + INVALID_COUNT] != 0u || state[stateOffset + TRIANGLE_COUNT] != 0u) { return; }
let site = sortedSites[sortedSitesOffset + index];
let base = coordinatesOffset + 2u * index;
coordinates[base] = secondKeys[secondKeysOffset + site];
coordinates[base + 1u] = sortedFirstKeys[sortedFirstKeysOffset + index];`}),_(e,{id:`${n}-clear-neighbor-heads`,operation:J,view:x,type:`u32`,value:`0xffffffffu`})),l>0&&C.push(g(e,{id:`${n}-link-delaunay-neighbors`,operation:J,invocationCount:l,bindings:[Y(`sortedEdges`,t.sortedEdges),Y(`sortedMinimumKeys`,t.sortedMinimumKeys),Y(`edgeMaximumKeys`,t.edgeMaximumKeys),X(`heads`,x,`atomic<u32>`),X(`links`,E),X(`state`,p,`atomic<u32>`)],declarations:`${U}
${q}
fn edgeKey(rank: u32) -> vec2u {
  let edge = sortedEdges[sortedEdgesOffset + rank];
  return vec2u(sortedMinimumKeys[sortedMinimumKeysOffset + rank], edgeMaximumKeys[edgeMaximumKeysOffset + edge]);
}`,body:`if (atomicLoad(&state[stateOffset + READY]) == 0u ||
    atomicLoad(&state[stateOffset + INVALID_COUNT]) != 0u ||
    atomicLoad(&state[stateOffset + TRIANGLE_COUNT]) == 0u) { return; }
let key = edgeKey(index);
if (key.x >= ${c}u || (index > 0u && all(edgeKey(index - 1u) == key))) { return; }
// The first occurrence represents the undirected edge (one hull or two interior incidences).
if (index + 2u < ${l}u && all(edgeKey(index + 2u) == key)) {
  atomicStore(&state[stateOffset + TOPOLOGY_FAILURE], 1u);
  atomicStore(&heads[headsOffset + ${c}u + key.x], 0u);
  atomicStore(&heads[headsOffset + ${c}u + key.y], 0u);
}
linkNeighbors(index, key.x, key.y);`})),C.push(g(e,{id:`${n}-link-collinear-neighbors`,operation:J,invocationCount:c,bindings:[Y(`sortedSites`,D.sortedIndices),Y(`coordinates`,u),X(`heads`,x,`atomic<u32>`),X(`links`,E),Y(`state`,p)],declarations:`${U}
${q}
${T(`coordinates`,`u64`)}
fn keyAt(rank: u32) -> vec2u {
  let base = coordinatesOffset + 2u * rank;
  return vec2u(coordinates[base + 1u], coordinates[base]);
}`,body:`if (index == 0u || state[stateOffset + READY] == 0u ||
    state[stateOffset + INVALID_COUNT] != 0u || state[stateOffset + TRIANGLE_COUNT] != 0u) { return; }
let previousKey = keyAt(index - 1u);
if (all(keyAt(index) == previousKey)) { return; }
// The previous coordinate run may contain duplicates. Its first sorted row owns the site.
let previousOwner = lowerBoundCoordinates(0u, index, previousKey);
linkNeighbors(index, sortedSites[sortedSitesOffset + previousOwner], sortedSites[sortedSitesOffset + index]);`}),g(e,{id:`${n}-clip-cells`,operation:J,invocationCount:c,bindings:[Y(`positions`,r,`f32`),Y(`clipBounds`,i,`f32`),Y(`sortedSites`,D.sortedIndices),Y(`heads`,x),Y(`links`,E),X(`state`,p,`atomic<u32>`),X(`vertexCounts`,m),X(`scratchPositions`,S,`f32`)],declarations:ue(c),body:de}),g(e,{id:`${n}-flag-rings`,operation:J,invocationCount:c,bindings:[Y(`vertexCounts`,m),X(`ringFlags`,v)],body:`ringFlags[ringFlagsOffset + index] = select(0u, 1u, vertexCounts[vertexCountsOffset + index] != 0u);`}),...new w({id:`${n}-vertex-scan`,input:m,output:y}).getCommandNodes(e),...new w({id:`${n}-feature-scan`,input:v,output:b}).getCommandNodes(e))}let E=a.sourceFeatureRows.length,D=a.geometry.positions.length;C.push(_(e,{id:`${n}-clear-source-rows`,operation:J,view:a.sourceFeatureRows,type:`u32`,value:`0xffffffffu`}),g(e,{id:`${n}-select-whole-ring-prefix`,operation:J,invocationCount:1,bindings:[Y(`state`,p),...c>0?[Y(`featureIndices`,b),Y(`vertexOffsets`,y),Y(`vertexCounts`,m)]:[],X(`publication`,x)],declarations:`${U}
${c>0?`${T(`featureIndices`)}${T(`vertexOffsets`)}
fn inclusiveCounts(row: u32) -> vec2u {
  let vertexCount = vertexCounts[vertexCountsOffset + row];
  return vec2u(
    featureIndices[featureIndicesOffset + row] + select(0u, 1u, vertexCount != 0u),
    vertexOffsets[vertexOffsetsOffset + row] + vertexCount
  );
}`:``}`,body:`let invalidCount = state[stateOffset + INVALID_COUNT];
let candidateOverflow = state[stateOffset + CANDIDATE_OVERFLOW];
let unresolvedCount = state[stateOffset + UNRESOLVED_COUNT];
let ready = state[stateOffset + READY] != 0u && invalidCount == 0u &&
  state[stateOffset + TOPOLOGY_FAILURE] == 0u;
var required = vec2u(0u);
var written = vec2u(0u);
${c>0?`if (ready) {
  required = inclusiveCounts(${c-1}u);
  let capacity = vec2u(${E}u, ${D}u);
  if (all(required <= capacity)) {
    written = required;
  } else {
    // If an inclusive total exceeds capacity, the first exclusive prefix above
    // capacity follows the offending ring. When only the last ring overflows,
    // the search returns SITE_COUNT, so subtracting one still locates the ring.
    var firstDropped = ${c}u;
    if (required.x > capacity.x) {
      firstDropped = upperBoundFeatureIndices(0u, ${c}u, capacity.x) - 1u;
    }
    if (required.y > capacity.y) {
      firstDropped = min(firstDropped, upperBoundVertexOffsets(0u, ${c}u, capacity.y) - 1u);
    }
    written = vec2u(
      featureIndices[featureIndicesOffset + firstDropped],
      vertexOffsets[vertexOffsetsOffset + firstDropped]
    );
  }
}`:``}
let overflow = any(written < required);
let complete = ready && !overflow && candidateOverflow == 0u && unresolvedCount == 0u;
publication[publicationOffset] = written.x;
publication[publicationOffset + 1u] = required.x;
publication[publicationOffset + 2u] = written.y;
publication[publicationOffset + 3u] = required.y;
publication[publicationOffset + 4u] = select(0u, 1u, overflow);
publication[publicationOffset + 5u] = select(0u, 1u, complete);
publication[publicationOffset + 6u] = invalidCount;
publication[publicationOffset + 7u] = candidateOverflow;
publication[publicationOffset + 8u] = unresolvedCount;`})),c>0&&E>0&&D>0&&C.push(g(e,{id:`${n}-publish-rings`,operation:J,invocationCount:c,bindings:[Y(`publication`,x),Y(`featureIndices`,b),Y(`vertexOffsets`,y),Y(`vertexCounts`,m),Y(`scratchPositions`,S,`f32`),X(`positionsOut`,a.geometry.positions,`f32`),X(`sourceRows`,a.sourceFeatureRows),X(`ringOffsets`,a.geometry.ringOffsets)],declarations:`const MAXIMUM_CLOSED_VERTEX_COUNT: u32 = 69u;`,body:`let length = vertexCounts[vertexCountsOffset + index];
let feature = featureIndices[featureIndicesOffset + index];
if (length == 0u || feature >= publication[publicationOffset]) { return; }
let start = vertexOffsets[vertexOffsetsOffset + index];
sourceRows[sourceRowsOffset + feature] = index;
ringOffsets[ringOffsetsOffset + feature] = start;
let sourceBase = scratchPositionsOffset + 2u * MAXIMUM_CLOSED_VERTEX_COUNT * index;
let outputBase = positionsOutOffset + 2u * start;
for (var corner = 0u; corner < MAXIMUM_CLOSED_VERTEX_COUNT; corner++) {
  if (corner == length) { break; }
  positionsOut[outputBase + 2u * corner] = scratchPositions[sourceBase + 2u * corner];
  positionsOut[outputBase + 2u * corner + 1u] = scratchPositions[sourceBase + 2u * corner + 1u];
}`})),C.push(g(e,{id:`${n}-publish-offsets`,operation:J,invocationCount:a.geometry.featureOffsets.length,bindings:[Y(`publication`,x),X(`featureOffsets`,a.geometry.featureOffsets),X(`polygonOffsets`,a.geometry.polygonOffsets),X(`ringOffsets`,a.geometry.ringOffsets)],body:`let count = publication[publicationOffset];
// Empty capacity rows share the live terminal at each level.
let polygonAndRingOffset = min(index, count);
featureOffsets[featureOffsetsOffset + index] = polygonAndRingOffset;
polygonOffsets[polygonOffsetsOffset + index] = polygonAndRingOffset;
if (index >= count) {
  ringOffsets[ringOffsetsOffset + index] = publication[publicationOffset + 2u];
}`}));for(let{field:t,word:r,view:i}of R(a))i&&C.push(g(e,{id:`${n}-publish-${t}`,operation:J,invocationCount:1,bindings:[Y(`publication`,x),X(`statusOut`,i)],body:`statusOut[statusOutOffset] = publication[publicationOffset + ${r}u];`}));return C}var pe=357913941,me=1073741823,he=96,ge=64;function Z(e){return{segments:e.segments,siteIds:e.siteIds,...e.status}}function Q(e){if(!Number.isSafeInteger(e)||e<0)throw Error(`triangleCapacity must be a non-negative safe integer`);return 3*e}var _e=class{id;props;estimatedCommandNodeCount;spatialContext;constructor(e){let{id:t,spatialContext:n,positions:r,triangles:i,triangleCount:o,triangleStatus:s,clipBounds:c,output:l}=e,{segments:u,siteIds:d,status:f,polygons:m}=l;this.id=t??`voronoi-diagram`,e={id:t,spatialContext:n,positions:r,triangles:i,triangleCount:o,clipBounds:c,triangleStatus:s&&{overflow:s.overflow,converged:s.converged,complete:s.complete,candidateOverflow:s.candidateOverflow},output:{segments:u,siteIds:d,...m&&{polygons:B(this.id,m)},status:{complete:f.complete,unresolvedCount:f.unresolvedCount,count:f.count,requiredCount:f.requiredCount,overflow:f.overflow,invalidCount:f.invalidCount,candidateOverflow:f.candidateOverflow,uncertainCount:f.uncertainCount,iterationCount:f.iterationCount,converged:f.converged,iterationLimitReached:f.iterationLimitReached,approximation:f.approximation}}},this.props=e,this.spatialContext=a(this.id,e.spatialContext);let h=this.id;this.validateProps(h,e),this.estimatedCommandNodeCount=ge+(m?4:2)*he,p(this.id,this.estimatedCommandNodeCount)}validateProps(n,r){if(e(n,r.output.status.unresolvedCount===void 0,`output.status.unresolvedCount is unsupported; use output.status.converged or complete`),r.triangleStatus&&v(`${n} triangleStatus`,r.triangleStatus),f(r.positions,[`float32x2`],`${n} positions`),f(r.triangles,[`uint32x3`],`${n} triangles`),f(r.triangleCount,[`uint32`],`${n} triangleCount`),r.triangleCount.length<1)throw Error(`${n} triangleCount must contain one row`);if(f(r.clipBounds,[`float32x4`],`${n} clipBounds`),r.clipBounds.length!==1)throw Error(`${n} clipBounds must contain one row`);if(f(r.output.segments,[`float32x4`],`${n} output.segments`),f(r.output.siteIds,[`uint32x2`],`${n} output.siteIds`),r.output.segments.length!==r.output.siteIds.length)throw Error(`${n} output segment and site capacities must match`);v(`${n} output.status`,r.output.status),e(n,!!r.output.status.requiredCount,`output.status.requiredCount is required`),d(n,`triangles rows`,r.triangles.length,0,pe),d(n,`output.segments rows`,r.output.segments.length,0,me);let i=Z(r.output),a=r.output.polygons;a&&V(n,r.positions.length,a);for(let e of[`complete`,`candidateOverflow`]){let t=r.triangleStatus?.[e];t!==void 0&&f(t,[`uint32`],`${n} triangleStatus.${e}`)}let o=a?{...i,...z(a)}:i;t(n,o),C(n,{requiredCount:i.requiredCount,count:i.count,overflow:i.overflow}),C(n,{requiredCount:i.requiredCount,segments:i.segments}),C(n,{requiredCount:i.requiredCount,siteIds:i.siteIds}),C(n,{invalidCount:r.output.status.invalidCount,converged:r.output.status.converged}),m(n,{"output.status.count":r.output.status.count,"output.status.overflow":r.output.status.overflow},{"output.status.requiredCount":r.output.status.requiredCount}),m(n,{"output.status.converged":r.output.status.converged},{"output.status.invalidCount":r.output.status.invalidCount}),m(n,{"output.status.complete":r.output.status.complete},{"output.status.invalidCount":r.output.status.invalidCount,"output.status.requiredCount":r.output.status.requiredCount}),m(n,a?o:Object.values(i),[r.positions,r.triangles,r.triangleCount,r.clipBounds,r.triangleStatus?.overflow,r.triangleStatus?.converged,r.triangleStatus?.complete,r.triangleStatus?.candidateOverflow])}getCommandNodes(e){let{id:t,props:n}=this,{output:r}=n,{polygons:a}=r;if(S(e,t,{positions:n.positions,triangles:n.triangles,triangleCount:n.triangleCount,clipBounds:n.clipBounds,triangleOverflow:n.triangleStatus?.overflow,triangleConverged:n.triangleStatus?.converged,triangleComplete:n.triangleStatus?.complete,triangleCandidateOverflow:n.triangleStatus?.candidateOverflow,...Z(r),...a&&z(a)}),u(e.device,t,`candidate segment scratch`,Math.max(n.triangles.length*48,4),`reduce triangles rows`),a){let{vertexWords:r}=H(n.positions.length,3*n.triangles.length);u(e.device,t,`polygon vertex scratch`,Math.max(4*r,4),`reduce positions rows`)}let s=n.triangles.length,c=n.triangleStatus?o(e,`${t}-input-control`,`uint32`,2):void 0,d=c?e.createDataView(c.buffer,{format:`uint32`,length:1,byteOffset:c.byteOffset}):n.triangleCount,f=c&&e.createDataView(c.buffer,{format:`uint32`,length:1,byteOffset:c.byteOffset+4}),p=f?[{name:`upstreamIncomplete`,view:f,type:`u32`,access:`read`}]:[],m=f?`upstreamIncomplete[upstreamIncompleteOffset] != 0u`:`false`,v=f?`(upstreamIncomplete[upstreamIncompleteOffset] & 1u) != 0u`:`false`,y=3*s,b=o(e,`${t}-centers`,`float32`,3*s),x=o(e,`${t}-candidate-ids`,`uint32`,y),C=o(e,`${t}-candidate-flags`,`uint32`,y),w=o(e,`${t}-edge-minimum-keys`,`uint32`,y),T=o(e,`${t}-edge-maximum-keys`,`uint32`,y),E=i(32-Math.clz32(n.positions.length),1,32),D=h(e,{id:`${t}-edge-sort`,operation:`GPUVoronoiDiagram`,indices:x,keys:[{view:w,keyBits:E},{view:T,keyBits:E}]}),O=o(e,`${t}-neighbors`,`uint32`,y),k=o(e,`${t}-candidate-segments`,`float32`,4*y),A=o(e,`${t}-compact-candidate-ids`,`uint32`,y),j=r.status.invalidCount??o(e,`${t}-invalid-count`,`uint32`,1),M=[...c?[g(e,{id:`${t}-prepare-input`,operation:`GPUVoronoiDiagram`,invocationCount:1,bindings:[{name:`requested`,view:n.triangleCount,type:`u32`,access:`read`},...n.triangleStatus?.overflow?[{name:`upstreamOverflow`,view:n.triangleStatus.overflow,type:`u32`,access:`read`}]:[],...n.triangleStatus?.converged?[{name:`upstreamConverged`,view:n.triangleStatus.converged,type:`u32`,access:`read`}]:[],...n.triangleStatus?.complete?[{name:`upstreamComplete`,view:n.triangleStatus.complete,type:`u32`,access:`read`}]:[],...n.triangleStatus?.candidateOverflow?[{name:`upstreamCandidateOverflow`,view:n.triangleStatus.candidateOverflow,type:`u32`,access:`read`}]:[],{name:`control`,view:c,type:`u32`,access:`read_write`}],body:`let requestedCount = requested[requestedOffset];
let capacityLoss = requestedCount > ${s}u
  ${n.triangleStatus?.overflow?`|| upstreamOverflow[upstreamOverflowOffset] != 0u`:``}
  ${n.triangleStatus?.candidateOverflow?`|| upstreamCandidateOverflow[upstreamCandidateOverflowOffset] != 0u`:``};
let solverLoss = ${n.triangleStatus?.converged?`upstreamConverged[upstreamConvergedOffset] == 0u`:`false`};
let certificateLoss = ${n.triangleStatus?.complete?`upstreamComplete[upstreamCompleteOffset] != 1u`:`false`};
let incomplete = capacityLoss || solverLoss || certificateLoss;
control[controlOffset] = select(requestedCount, 0u, incomplete);
control[controlOffset + 1u] = select(0u, 1u, capacityLoss) | select(0u, 2u, solverLoss) |
  select(0u, 4u, certificateLoss);`})]:[],g(e,{id:`${t}-initialize`,operation:`GPUVoronoiDiagram`,variant:`initialize`,bindings:[{name:`invalidCount`,view:j,type:`u32`,access:`read_write`}],invocationCount:1,body:`invalidCount[invalidCountOffset] = 0u;`}),g(e,{id:`${t}-circumcenters`,operation:`GPUVoronoiDiagram`,variant:`parallel-circumcenters`,bindings:[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`triangles`,view:n.triangles,type:`u32`,access:`read`},{name:`triangleCountIn`,view:d,type:`u32`,access:`read`},{name:`centers`,view:b,type:`f32`,access:`read_write`},{name:`invalidCount`,view:j,type:`atomic<u32>`,access:`read_write`}],invocationCount:s,declarations:ve({pointCount:n.positions.length,triangleCapacity:s}),body:`let triangleCount = min(triangleCountIn[triangleCountInOffset], TRIANGLE_CAPACITY);
  let center = circumcenter(index);
  let base = centersOffset + 3u * index;
  centers[base] = center.x;
  centers[base + 1u] = center.y;
  centers[base + 2u] = select(0.0, center.z, index < triangleCount);
  if (index < triangleCount && center.z == 0.0) { atomicAdd(&invalidCount[invalidCountOffset], 1u); }`}),g(e,{id:`${t}-edge-keys`,operation:`GPUVoronoiDiagram`,variant:`parallel-edge-keys`,bindings:[{name:`triangles`,view:n.triangles,type:`u32`,access:`read`},{name:`triangleCountIn`,view:d,type:`u32`,access:`read`},{name:`candidateIds`,view:x,type:`u32`,access:`read_write`},{name:`edgeMinimumKeys`,view:w,type:`u32`,access:`read_write`},{name:`edgeMaximumKeys`,view:T,type:`u32`,access:`read_write`}],invocationCount:y,declarations:`const POINT_COUNT: u32 = ${n.positions.length}u;
const TRIANGLE_CAPACITY: u32 = ${s}u;`,body:`let triangleCount = min(triangleCountIn[triangleCountInOffset], TRIANGLE_CAPACITY);
  let triangle = index / 3u;
  let edge = index % 3u;
  candidateIds[candidateIdsOffset + index] = index;
  var minimum = POINT_COUNT;
  var maximum = POINT_COUNT;
  if (triangle < triangleCount) {
    let a = triangles[trianglesOffset + 3u * triangle + edge];
    let b = triangles[trianglesOffset + 3u * triangle + (edge + 1u) % 3u];
    if (a < POINT_COUNT && b < POINT_COUNT) {
      minimum = min(a, b);
      maximum = max(a, b);
    }
  }
  edgeMinimumKeys[edgeMinimumKeysOffset + index] = minimum;
  edgeMaximumKeys[edgeMaximumKeysOffset + index] = maximum;`}),...D.nodes,g(e,{id:`${t}-classify-edges`,operation:`GPUVoronoiDiagram`,variant:`sorted-edge-classification`,bindings:[{name:`sortedCandidates`,view:D.sortedIndices,type:`u32`,access:`read`},{name:`sortedMinimumKeys`,view:D.sortedPrimaryKeys,type:`u32`,access:`read`},{name:`edgeMaximumKeys`,view:T,type:`u32`,access:`read`},{name:`centers`,view:b,type:`f32`,access:`read`},{name:`neighbors`,view:O,type:`u32`,access:`read_write`},{name:`candidateFlags`,view:C,type:`u32`,access:`read_write`}],invocationCount:y,declarations:`const POINT_COUNT: u32 = ${n.positions.length}u;
const TRIANGLE_CAPACITY: u32 = ${s}u;
const CANDIDATE_COUNT: u32 = ${y}u;
fn sortedTriangle(row: u32) -> u32 {
  return sortedCandidates[sortedCandidatesOffset + row] / 3u;
}
fn sortedMaximumKey(row: u32) -> u32 {
  return edgeMaximumKeys[edgeMaximumKeysOffset + sortedCandidates[sortedCandidatesOffset + row]];
}
fn sortedKeyEquals(row: u32, minimum: u32, maximum: u32) -> bool {
  return sortedMinimumKeys[sortedMinimumKeysOffset + row] == minimum && sortedMaximumKey(row) == maximum;
}
fn isValidCenter(triangle: u32) -> bool {
  return centers[centersOffset + 3u * triangle + 2u] != 0.0;
}`,body:`let candidate = sortedCandidates[sortedCandidatesOffset + index];
  let triangle = candidate / 3u;
  let minimum = sortedMinimumKeys[sortedMinimumKeysOffset + index];
  var neighbor = TRIANGLE_CAPACITY;
  var accepted = false;
  if (minimum < POINT_COUNT) {
    let maximum = sortedMaximumKey(index);
    // Lower bound of this key's run in [0, index].
    var low = 0u;
    var high = index;
    while (low < high) {
      let middle = (low + high) >> 1u;
      let middleMinimum = sortedMinimumKeys[sortedMinimumKeysOffset + middle];
      if (middleMinimum < minimum || (middleMinimum == minimum && sortedMaximumKey(middle) < maximum)) {
        low = middle + 1u;
      } else {
        high = middle;
      }
    }
    // Skip this triangle's own rows (at most three, contiguous) at the head of the run.
    var row = low;
    while (row < CANDIDATE_COUNT && sortedTriangle(row) == triangle && sortedKeyEquals(row, minimum, maximum)) {
      row++;
    }
    if (row < CANDIDATE_COUNT && sortedKeyEquals(row, minimum, maximum)) {
      neighbor = sortedTriangle(row);
    }
    accepted = isValidCenter(triangle) &&
      (neighbor == TRIANGLE_CAPACITY || (neighbor > triangle && isValidCenter(neighbor)));
  }
  neighbors[neighborsOffset + candidate] = neighbor;
  candidateFlags[candidateFlagsOffset + candidate] = select(0u, 1u, accepted);`})];M.push(g(e,{id:`${t}-clip-segments`,operation:`GPUVoronoiDiagram`,variant:`clip-segments`,bindings:[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`triangles`,view:n.triangles,type:`u32`,access:`read`},{name:`clipBounds`,view:n.clipBounds,type:`f32`,access:`read`},{name:`centers`,view:b,type:`f32`,access:`read`},{name:`neighbors`,view:O,type:`u32`,access:`read`},{name:`candidateFlags`,view:C,type:`u32`,access:`read_write`},{name:`candidateSegments`,view:k,type:`f32`,access:`read_write`}],invocationCount:y,declarations:`${ye({pointCount:n.positions.length,triangleCapacity:s})}
fn centerAt(triangle: u32) -> vec2<f32> {
  return vec2<f32>(centers[centersOffset + 3u * triangle], centers[centersOffset + 3u * triangle + 1u]);
}
// Liang-Barsky clip of a segment (0 <= t <= 1) or ray (t >= 0); returns (t0, t1, 1) or zeros.
fn clipParametric(origin: vec2<f32>, direction: vec2<f32>, isRay: bool, bounds: vec4<f32>) -> vec3<f32> {
  var enter = 0.0;
  var leave = 1.0;
  var hasExit = !isRay;
  for (var axis = 0u; axis < 2u; axis++) {
    let low = bounds[axis];
    let high = bounds[axis + 2u];
    if (direction[axis] == 0.0) {
      if (origin[axis] < low || origin[axis] > high) { return vec3<f32>(0.0); }
    } else {
      let first = (low - origin[axis]) / direction[axis];
      let second = (high - origin[axis]) / direction[axis];
      enter = max(enter, min(first, second));
      let exit = max(first, second);
      if (hasExit) { leave = min(leave, exit); } else { leave = exit; hasExit = true; }
    }
  }
  if (!hasExit || !(enter <= leave)) { return vec3<f32>(0.0); }
  return vec3<f32>(enter, leave, 1.0);
}`,body:`let triangle = index / 3u;
let edge = index % 3u;
let slot = candidateSegmentsOffset + 4u * index;
candidateSegments[slot] = 0.0; candidateSegments[slot + 1u] = 0.0; candidateSegments[slot + 2u] = 0.0; candidateSegments[slot + 3u] = 0.0;
if (candidateFlags[candidateFlagsOffset + index] == 0u) { return; }
let bounds = vec4<f32>(clipBounds[clipBoundsOffset], clipBounds[clipBoundsOffset + 1u], clipBounds[clipBoundsOffset + 2u], clipBounds[clipBoundsOffset + 3u]);
let neighbor = neighbors[neighborsOffset + index];
let center = centerAt(triangle);
var origin = center;
var direction = vec2<f32>(0.0);
let isRay = neighbor >= TRIANGLE_CAPACITY;
if (neighbor < TRIANGLE_CAPACITY) {
  direction = centerAt(neighbor) - center;
} else {
  let a = site(vertex(triangle, edge));
  let b = site(vertex(triangle, (edge + 1u) % 3u));
  let edgeDirection = getScaledTriangleEdge(a, b).direction;
  let edgeExtent = max(abs(edgeDirection.x), abs(edgeDirection.y));
  // The third center word carries the certified triangle orientation, including clockwise input.
  direction = centers[centersOffset + 3u * triangle + 2u] * vec2f(edgeDirection.y, -edgeDirection.x) / edgeExtent;
}
let clipped = clipParametric(origin, direction, isRay, bounds);
if (clipped.z == 0.0) { candidateFlags[candidateFlagsOffset + index] = 0u; return; }
let start = origin + clipped.x * direction;
let end = origin + clipped.y * direction;
candidateSegments[slot] = start.x; candidateSegments[slot + 1u] = start.y; candidateSegments[slot + 2u] = end.x; candidateSegments[slot + 3u] = end.y;`}),...new l({id:`${t}-compact-edges`,input:x,flags:C,output:A,count:r.status.requiredCount}).getCommandNodes(e),g(e,{id:`${t}-materialize`,operation:`GPUVoronoiDiagram`,variant:`parallel-materialization`,bindings:[{name:`compactCandidateIds`,view:A,type:`u32`,access:`read`},{name:`candidateSegments`,view:k,type:`f32`,access:`read`},{name:`requiredCount`,view:r.status.requiredCount,type:`u32`,access:`read`},{name:`segmentsOut`,view:r.segments,type:`f32`,access:`read_write`}],invocationCount:r.segments.length,body:`if (index >= requiredCount[requiredCountOffset]) { return; }
  let candidate = compactCandidateIds[compactCandidateIdsOffset + index];
  let source = candidateSegmentsOffset + 4u * candidate;
  let segmentBase = segmentsOutOffset + 4u * index;
  segmentsOut[segmentBase] = candidateSegments[source];
  segmentsOut[segmentBase + 1u] = candidateSegments[source + 1u];
  segmentsOut[segmentBase + 2u] = candidateSegments[source + 2u];
  segmentsOut[segmentBase + 3u] = candidateSegments[source + 3u];`}),g(e,{id:`${t}-materialize-site-ids`,operation:`GPUVoronoiDiagram`,variant:`parallel-site-id-materialization`,bindings:[{name:`triangles`,view:n.triangles,type:`u32`,access:`read`},{name:`compactCandidateIds`,view:A,type:`u32`,access:`read`},{name:`requiredCount`,view:r.status.requiredCount,type:`u32`,access:`read`},{name:`siteIdsOut`,view:r.siteIds,type:`u32`,access:`read_write`}],invocationCount:r.siteIds.length,declarations:`fn vertex(triangle: u32, corner: u32) -> u32 {
  return triangles[trianglesOffset + 3u * triangle + corner];
}`,body:`if (index >= requiredCount[requiredCountOffset]) { return; }
  let candidate = compactCandidateIds[compactCandidateIdsOffset + index];
  let triangle = candidate / 3u;
  let edge = candidate % 3u;
  let a = vertex(triangle, edge);
  let b = vertex(triangle, (edge + 1u) % 3u);
  let siteBase = siteIdsOutOffset + 2u * index;
  siteIdsOut[siteBase] = min(a, b);
  siteIdsOut[siteBase + 1u] = max(a, b);`}),g(e,{id:`${t}-publish-status`,operation:`GPUVoronoiDiagram`,variant:`publish-status`,bindings:[{name:`requiredCountIn`,view:r.status.requiredCount,type:`u32`,access:`read`},{name:`countOut`,view:r.status.count,type:`u32`,access:`read_write`},{name:`overflowOut`,view:r.status.overflow,type:`u32`,access:`read_write`},...p],invocationCount:1,declarations:`const OUTPUT_CAPACITY: u32 = ${r.segments.length}u;`,body:`let requiredCount = requiredCountIn[requiredCountInOffset];
  countOut[countOutOffset] = min(requiredCount, OUTPUT_CAPACITY);
  overflowOut[overflowOutOffset] = select(0u, 1u, requiredCount > OUTPUT_CAPACITY || ${v});`}));for(let n of[`uncertainCount`,`iterationCount`,`iterationLimitReached`,`approximation`]){let i=r.status[n];i&&M.push(_(e,{id:`${t}-publish-${n}`,operation:`GPUVoronoiDiagram`,view:i,type:`u32`,value:`0u`,componentCount:1}))}r.status.candidateOverflow&&M.push(g(e,{id:`${t}-publish-candidateOverflow`,operation:`GPUVoronoiDiagram`,bindings:[{name:`requested`,view:n.triangleCount,type:`u32`,access:`read`},...p,{name:`candidateOverflow`,view:r.status.candidateOverflow,type:`u32`,access:`read_write`}],invocationCount:1,body:`candidateOverflow[candidateOverflowOffset] = select(0u, 1u, requested[requestedOffset] > ${s}u || ${v});`}));for(let i of[`converged`,`complete`]){let a=r.status[i];a&&M.push(g(e,{id:`${t}-publish-${i}`,operation:`GPUVoronoiDiagram`,bindings:[{name:`requested`,view:n.triangleCount,type:`u32`,access:`read`},...p,{name:`invalidCount`,view:j,type:`u32`,access:`read`},...i===`complete`?[{name:`required`,view:r.status.requiredCount,type:`u32`,access:`read`}]:[],{name:`converged`,view:a,type:`u32`,access:`read_write`}],invocationCount:1,body:`converged[convergedOffset] = select(0u, 1u, invalidCount[invalidCountOffset] == 0u && requested[requestedOffset] <= ${s}u && !(${m}) ${i===`complete`?`&& required[requiredOffset] <= ${r.segments.length}u`:``});`}))}return a&&M.push(...fe(e,{id:`${t}-polygons`,positions:n.positions,clipBounds:n.clipBounds,requestedTriangleCount:n.triangleCount,triangleCapacity:s,invalidTriangleCount:j,upstreamIncomplete:f,sortedEdges:D.sortedIndices,sortedMinimumKeys:D.sortedPrimaryKeys,edgeMaximumKeys:T,output:a})),M}};function ve(e){return`
const POINT_COUNT: u32 = ${e.pointCount}u;
const TRIANGLE_CAPACITY: u32 = ${e.triangleCapacity}u;
${y}
${x}
fn site(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}
fn vertex(triangle: u32, corner: u32) -> u32 {
  return triangles[trianglesOffset + 3u * triangle + corner];
}
fn circumcenter(triangle: u32) -> vec3<f32> {
  let aRow = vertex(triangle, 0u);
  let bRow = vertex(triangle, 1u);
  let cRow = vertex(triangle, 2u);
  if (aRow >= POINT_COUNT || bRow >= POINT_COUNT || cRow >= POINT_COUNT) {
    return vec3<f32>(0.0, 0.0, 0.0);
  }
  let a = site(aRow);
  let b = site(bRow);
  let c = site(cRow);
  let circle = getTriangleCircumcircle(a, b, c);
  if (circle.orientation == 0) { return vec3f(0.0); }
  let center = circle.center;
  // Nearly collinear triangles can overflow; NaN fails both comparisons.
  if (!(abs(center.x) <= ORIENT_FLOAT_MAXIMUM && abs(center.y) <= ORIENT_FLOAT_MAXIMUM)) {
    return vec3<f32>(0.0, 0.0, 0.0);
  }
  return vec3<f32>(center, f32(circle.orientation));
}
`}function ye(e){return`
${b}
const POINT_COUNT: u32 = ${e.pointCount}u;
const TRIANGLE_CAPACITY: u32 = ${e.triangleCapacity}u;
fn site(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}
fn vertex(triangle: u32, corner: u32) -> u32 {
  return triangles[trianglesOffset + 3u * triangle + corner];
}`}var be=A,$=96,xe=async e=>{let{device:t}=e;te(t);let i=ee(e.theme),a=k(be,e.parameters),o=e.width/e.height,s={worldWidth:o,worldHeight:1,width:e.width,height:e.height},c=ae(e.seed),{positions:l}=D(c,{width:o,height:1},$,!0),u=Float32Array.from({length:192},()=>c()*Math.PI*2),d=Float32Array.from(l),f=r($),p=Q(f),m=N(t,d),h=M(t,f*3),g=M(t,1),_=M(t,1),v=M(t,1),y=N(t,Float32Array.of(0,0,o,1)),b=M(t,p*4),x=M(t,p*2),S=M(t,1),C=M(t,1),w=M(t,1),T=M(t,$),E=e=>ie.create(t,`demo-delaunay-voronoi-${e}`,t=>{let i=r(e),a=Q(i),o=j(t,`positions`,m,`float32x2`,e),s=j(t,`triangle-count`,g,`uint32`,1),c=j(t,`triangles`,h,`uint32x3`,i);t.add(new n({positions:o,output:{triangles:c,status:{count:s,requiredCount:j(t,`triangle-required`,_,`uint32`,1),overflow:j(t,`triangle-overflow`,v,`uint32`,1)}}})),t.add(new _e({positions:o,triangles:c,triangleCount:s,clipBounds:j(t,`clip-bounds`,y,`float32x4`,1),output:{segments:j(t,`segments`,b,`float32x4`,a),siteIds:j(t,`segment-sites`,x,`uint32x2`,a),status:{count:j(t,`segment-count`,S,`uint32`,1),requiredCount:j(t,`segment-required`,C,`uint32`,1),overflow:j(t,`segment-overflow`,w,`uint32`,1)}}}))}),A=new Map([[$,await E($)]]),P=new Set,F=$,I=!1,L=new ce(t,m,h,g,f),R=new re(t,b,S,p),z=new se(t,m,T,$),B=null,V=!!e.pointerState?.initial,H=e.reducedMotion?4:0,U=new oe(()=>{let e=H,n=a.wander/100,r=Math.round(a.sites),o=A.get(r);o?F=r:(P.has(r)||(P.add(r),E(r).then(e=>{I?e.destroy():(A.set(r,e),U.request())})),o=A.get(F));for(let t=1;t<$;t++)d[t*2]=l[t*2]+Math.sin(e*.6+u[t*2])*n,d[t*2+1]=l[t*2+1]+Math.cos(e*.5+u[t*2+1])*n;let[c,f]=B??[l[0],l[1]];d[0]=c,d[1]=f,m.write(d),o?.run(),z.setInstanceCount(F);let p=i.categories[0],h=i.categories[1];L.update(s,i,{radius:.7,solid:[p[0],p[1],p[2],.45]}),R.update(s,i,{radius:1.1,solid:[h[0],h[1],h[2],.95]}),z.update(s,i,{mode:-1,radius:3,solid:[...i.ink,1]}),ne(t,i,[L,R,z,...W.getLayers()])}),W=O({device:t,view:s,theme:i,reducedMotion:e.reducedMotion,kind:`drag`,hint:`drag a site`,rest:e=>e.toUnit([l[0],l[1]]),pointerState:e.pointerState,reportReadout:e.reportReadout,requestDraw:()=>U.request(),resolve(e,t){return B=[e.x,e.y],U.request(),{glyphs:[{shape:`ring`,at:B,radius:t.pixelSize*9},{shape:`crosshair`,at:B,size:5}],readout:`site 1 ${V?`moved`:`at its gauge`} · ${Math.round(a.sites)} sites`}}});return{gesture:W.gesture,render(t){e.reducedMotion||(H=t/1e3),W.advance(t),U.flush()},setParameters(e){Object.assign(a,e),U.request()},resize(e,t){s.width=e,s.height=t,W.refresh(),U.request()},setPointer(e){e&&(V=!0),W.setPointer(e)},resetPointer(){V=!1,W.resetPointer()},destroy(){I=!0,U.cancel(),W.destroy(),L.destroy(),R.destroy(),z.destroy();for(let e of A.values())e.destroy();for(let e of[m,h,g,_,v,y,b,x,S,C,w,T])e.destroy()}}};export{xe as default,be as parameters};