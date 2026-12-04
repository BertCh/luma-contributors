import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t,s as n}from"./spatial-context-DmS4L1rK.js";import{a as r}from"./spatial-frame-DJCrTFVk.js";import{d as i,n as a}from"./construction-snapshot-DoJVhTks.js";import{a as o}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as s,D as c,M as l,N as u,_ as d,i as f,j as p,v as m,w as h,x as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as _}from"./spatial-output-validation-j0DABPkV.js";import{t as v}from"./gpu-graph-connected-components-DPeZ-kdB.js";import{o as y,s as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as x}from"./gpu-scan-DYqXBYCv.js";import{n as S,t as C}from"./exact-orientation-wgsl-Dp1z44NC.js";import{d as w}from"./wgsl-common-BKrfDSni.js";import{t as T}from"./gpu-convex-straight-skeleton-BSTLU1cE.js";import{n as ee,t as te}from"./gpu-group-convex-hull-DGK4IYs5.js";import{i as E}from"./spatial-wgsl-point-helpers-DcOgpqmI.js";import{t as D}from"./spatial-predicate-wgsl-RSZ9wQS2.js";import{n as O}from"./define-run-CmSjKmXo.js";import{d as k,s as A}from"./pointer-overlay-BrluZLp7.js";import{Kd as j}from"./entry-preview-BpX85BBF.js";import{s as M}from"./shape-segments-C12eHnty.js";var N=256,P=[`reset`,`hook`,`jump`],F=1;function I(e){return 4+(e+F)*(P.length+1)}function ne(t,n,r,a){let o=r.length,s=o+F,c=(e,r)=>i(t,`${n}-component-${e}`,`uint32`,r),l=c(`offsets`,o+1),u=c(`neighbors`,o**2),d=c(`adjacency-mask`,o**2),p=c(`labels`,o),m=c(`converged`,1),h=y(t,{id:`${n}-component-gate`,operation:`GPUMapGeneralization`,shapes:[[1,N],[o,N]]}),g=[b(t,{id:`${n}-component-offsets`,operation:`GPUMapGeneralization`,invocationCount:o+1,bindings:[{name:`offsets`,view:l,type:`u32`,access:`read_write`}],body:`offsets[offsetsOffset + index] = index * ${o}u;`}),b(t,{id:`${n}-component-edges`,operation:`GPUMapGeneralization`,invocationCount:o**2,bindings:[{name:`adjacency`,view:r,type:`u32`,access:`read`},{name:`neighbors`,view:u,type:`u32`,access:`read_write`},{name:`adjacencyMask`,view:d,type:`u32`,access:`read_write`}],body:`let row = index / ${o}u;
let neighbor = index % ${o}u;
let edge = (adjacency[adjacencyOffset + row] & (1u << neighbor)) != 0u;
neighbors[neighborsOffset + index] = neighbor;
adjacencyMask[adjacencyMaskOffset + index] = u32(neighbor > row && edge);`}),b(t,{id:`${n}-arm-components`,operation:`GPUMapGeneralization`,invocationCount:1,bindings:[{name:`frame`,view:a,type:`u32`,access:`read`},h.binding],body:`if (frame[frameOffset] != 0u) {
  ${h.armWGSL}
} else {
  ${h.disarmWGSL}
}`})],_=`${n}-weak-components`,[x,...S]=f(t,()=>v(t,{id:_,offsets:l,neighbors:u,adjacencyMask:d,output:p,converged:m,iterations:s}));e(n,x?.id===`${_}-initialize`&&S.length===s*P.length,`published component solver must declare an initializer and three passes per round`),g.push(x);for(let r=0;r<s;r++){for(let[t,i]of P.entries()){let a=S[r*P.length+t];e(n,a?.type===`compute`&&!a.condition&&a.id===`${_}-iteration-${r}-${i}`,`published component solver iteration ${r} must declare an unconditional ${i} pass`);let{condition:o,extraResources:s}=h.getGate(t===0?0:1);g.push({...a,condition:o,resources:[...a.resources??[],...s]})}g.push(b(t,{id:`${n}-component-stop-${r}`,operation:`GPUMapGeneralization`,invocationCount:1,bindings:[{name:`converged`,view:m,type:`u32`,access:`read`},h.binding],body:`if (converged[convergedOffset] != 0u) { ${h.disarmWGSL} }`}))}return{nodes:g,labels:p,converged:m}}var L=2**24,R=2**30,z=2**50,B=2**-81;function re({targetScale:e,minimumArea:t=0,minimumSeparation:n=0,minimumWidth:r=0,aggregationDistance:i=0,targetFeatureCount:a=1}){let o=`map-generalization`;g(o,`targetScale`,e,1,R),d(o,`targetFeatureCount`,a,1,32);let s=[[`minimumArea`,t,e**2,z],[`minimumSeparation`,n,e,R],[`minimumWidth`,r,e,R],[`aggregationDistance`,i,e,R]].map(([e,t,n,r])=>{g(o,e,t,0);let i=t*n;return g(o,`${e} in native units`,i,0,r),i});return new Float32Array([...s,a])}var ie=`
const MAXIMUM_RING_VERTICES = 16u;
const MISSING = 0xffffffffu;
const POINT_KIND = 1u;
const LINE_KIND = 2u;
const POLYGON_KIND = 3u;
const REPLACEMENT_BIT = 4u;
`,ae=`${w}
fn validSettings() -> bool {
  let area = parameters[parametersOffset];
  let separation = parameters[parametersOffset + 1u];
  let width = parameters[parametersOffset + 2u];
  let aggregation = parameters[parametersOffset + 3u];
  let desiredCount = parameters[parametersOffset + 4u];
  return isFiniteFloat(area) && isFiniteFloat(separation) && isFiniteFloat(width) &&
    isFiniteFloat(aggregation) && isFiniteFloat(desiredCount) &&
    area >= 0.0 && area <= ${z}.0 &&
    separation >= 0.0 && separation <= ${R}.0 &&
    width >= 0.0 && width <= ${R}.0 &&
    aggregation >= 0.0 && aggregation <= ${R}.0 &&
    desiredCount >= 1.0 && desiredCount <= 32.0 &&
    floor(desiredCount) == desiredCount;
}
`,oe=`
let firstVertex = ringOffsets[ringOffsetsOffset + index];
let endVertex = ringOffsets[ringOffsetsOffset + index + 1u];
ringRanges[ringRangesOffset + index * 2u] = 0u;
ringRanges[ringRangesOffset + index * 2u + 1u] = 0u;
let measureOffset = measuresOffset + index * 4u;
for (var component = 0u; component < 4u; component++) {
  measures[measureOffset + component] = 0.0;
}
if (endVertex > VERTEX_COUNT || firstVertex >= endVertex) { return; }
var vertexCount = endVertex - firstVertex;
if (vertexCount < 3u || vertexCount > MAXIMUM_RING_VERTICES + 1u) { return; }
let origin = readOriginal(firstVertex);
if (all(origin == readOriginal(endVertex - 1u))) { vertexCount--; }
if (vertexCount < 3u || vertexCount > MAXIMUM_RING_VERTICES) { return; }
for (var vertex = 0u; vertex < vertexCount; vertex++) {
  let position = readOriginal(firstVertex + vertex);
  if (!isFiniteFloat(position.x) || !isFiniteFloat(position.y) ||
      any(abs(position) > vec2f(${L}.0))) { return; }
}
let winding = orientSign(origin, readOriginal(firstVertex + 1u), readOriginal(firstVertex + 2u));
if (winding != -1 && winding != 1) { return; }
var minimumWidth = 3.0e38;
var doubleArea = 0.0;
var weightedCenter = vec2f(0.0);
for (var vertex = 0u; vertex < vertexCount; vertex++) {
  let nextVertex = (vertex + 1u) % vertexCount;
  let start = readOriginal(firstVertex + vertex);
  let ending = readOriginal(firstVertex + nextVertex);
  let edge = ending - start;
  let edgeLength = length(edge);
  if (!(edgeLength > 0.0)) { return; }
  var supportWidth = 0.0;
  for (var other = 0u; other < vertexCount; other++) {
    if (other == vertex || other == nextVertex) { continue; }
    let position = readOriginal(firstVertex + other);
    // Every nonincident vertex must be strictly on the interior side of every edge.
    let numerator = orientExactDeterminant(start, ending, position);
    if (!isFiniteFloat(numerator) || sign(numerator) != f32(winding)) { return; }
    supportWidth = max(supportWidth, abs(numerator) / edgeLength);
  }
  minimumWidth = min(minimumWidth, supportWidth);
  if (vertex > 0u && nextVertex != 0u) {
    let firstRay = start - origin;
    let secondRay = ending - origin;
    let triangleDoubleArea = orientExactDeterminant(origin, start, ending);
    if (!isFiniteFloat(triangleDoubleArea)) { return; }
    doubleArea += triangleDoubleArea;
    weightedCenter += (firstRay + secondRay) * triangleDoubleArea;
  }
}
if (!(minimumWidth > 0.0) || !isFiniteFloat(minimumWidth) || !isFiniteFloat(doubleArea) ||
    abs(doubleArea) < ${2*B}) { return; }
let center = origin + weightedCenter / (3.0 * doubleArea);
if (!isFiniteFloat(center.x) || !isFiniteFloat(center.y)) { return; }
ringRanges[ringRangesOffset + index * 2u] = firstVertex;
ringRanges[ringRangesOffset + index * 2u + 1u] = vertexCount;
measures[measureOffset] = center.x;
measures[measureOffset + 1u] = center.y;
measures[measureOffset + 2u] = abs(doubleArea) * 0.5;
measures[measureOffset + 3u] = minimumWidth;
`,se=`
struct Footprint {
  firstVertex: u32,
  vertexCount: u32,
  kind: u32,
  replacement: bool,
}
${E(`readOriginal`,`positions`)}
fn originalFootprint(row: u32) -> Footprint {
  let offset = ringRangesOffset + row * 2u;
  return Footprint(ringRanges[offset], ringRanges[offset + 1u], POLYGON_KIND, false);
}
`,ce=`
${E(`readReplacement`,`replacements`)}
fn proposedFootprint(row: u32) -> Footprint {
  let offset = proposalsOffset + row * 4u;
  return Footprint(proposals[offset], proposals[offset + 1u], proposals[offset + 2u], true);
}
`;function V(e){return`${D}
fn footprintVertex(shape: Footprint, vertex: u32) -> vec2f {
  ${e?`if (shape.replacement) { return readReplacement(shape.firstVertex + vertex); }`:``}
  return readOriginal(shape.firstVertex + vertex);
}
fn containsVertex(shape: Footprint, position: vec2f) -> bool {
  var positive = false;
  var negative = false;
  for (var vertex = 0u; vertex < shape.vertexCount; vertex++) {
    let side = orient(
      footprintVertex(shape, vertex),
      footprintVertex(shape, (vertex + 1u) % shape.vertexCount),
      position
    );
    positive = positive || side > 0.0;
    negative = negative || side < 0.0;
    if (positive && negative) { return false; }
  }
  return positive || negative;
}
fn boundaryEdgeCount(shape: Footprint) -> u32 {
  return select(1u, shape.vertexCount, shape.kind == POLYGON_KIND);
}
fn boundaryEnd(shape: Footprint, edge: u32) -> vec2f {
  return footprintVertex(shape, (edge + 1u) % shape.vertexCount);
}
fn withinClearance(firstShape: Footprint, secondShape: Footprint, clearance: f32) -> bool {
  // Edge checks alone would miss one occupied footprint entirely within another.
  if (firstShape.kind == POLYGON_KIND && containsVertex(firstShape, footprintVertex(secondShape, 0u))) { return true; }
  if (secondShape.kind == POLYGON_KIND && containsVertex(secondShape, footprintVertex(firstShape, 0u))) { return true; }
  let firstEdgeCount = boundaryEdgeCount(firstShape);
  let secondEdgeCount = boundaryEdgeCount(secondShape);
  for (var firstEdge = 0u; firstEdge < firstEdgeCount; firstEdge++) {
    let firstStart = footprintVertex(firstShape, firstEdge);
    let firstEnd = boundaryEnd(firstShape, firstEdge);
    for (var secondEdge = 0u; secondEdge < secondEdgeCount; secondEdge++) {
      if (segmentWithinDistance(
        firstStart, firstEnd, footprintVertex(secondShape, secondEdge),
        boundaryEnd(secondShape, secondEdge), clearance
      )) { return true; }
    }
  }
  // The caller checks uncertainOrientation before accepting the result of this predicate.
  return false;
}
`}var le=`
fn readCenter(row: u32) -> vec2f {
  let offset = measuresOffset + row * 4u;
  return vec2f(measures[offset], measures[offset + 1u]);
}
fn gridPosition(row: u32, minimum: vec2f, cellWidth: f32, gridSide: u32) -> vec2f {
  // Zero span puts every feature in the same cell.
  if (!(cellWidth > 0.0)) { return vec2f(0.0); }
  return clamp((readCenter(row) - minimum) / cellWidth, vec2f(0.0), vec2f(f32(gridSide)));
}
fn spreadCellBits(value: u32) -> u32 {
  return (value & 1u) | ((value & 2u) << 1u) | ((value & 4u) << 2u);
}
fn gridCell(position: vec2f, gridSide: u32) -> vec2u {
  return min(vec2u(position), vec2u(gridSide - 1u));
}
`,ue=`
priorities[prioritiesOffset + index] = MISSING;
if (frame[frameOffset] == 0u) { return; }
let desiredCount = min(FEATURE_COUNT, u32(parameters[parametersOffset + 4u]));
var gridSide = 1u;
while (gridSide * gridSide < desiredCount) { gridSide++; }
var minimum = readCenter(index);
var maximum = minimum;
for (var other = 0u; other < FEATURE_COUNT; other++) {
  minimum = min(minimum, readCenter(other));
  maximum = max(maximum, readCenter(other));
}
let span = maximum - minimum;
let cellWidth = max(span.x, span.y) / f32(gridSide);
let position = gridPosition(index, minimum, cellWidth, gridSide);
let cell = gridCell(position, gridSide);
let cellCenter = vec2f(cell) + 0.5;
let deviation = position - cellCenter;
let score = dot(deviation, deviation);
var layer = 0u;
for (var other = 0u; other < FEATURE_COUNT; other++) {
  let otherPosition = gridPosition(other, minimum, cellWidth, gridSide);
  if (any(gridCell(otherPosition, gridSide) != cell)) { continue; }
  let otherDeviation = otherPosition - cellCenter;
  let otherScore = dot(otherDeviation, otherDeviation);
  if (otherScore < score || (otherScore == score && other < index)) { layer++; }
}
// Visit spatially interleaved cells within each layer, ahead of taking duplicates in any cell.
let morton = spreadCellBits(cell.x) | (spreadCellBits(cell.y) << 1u);
priorities[prioritiesOffset + index] = layer * 64u + (reverseBits(morton) >> 26u);
`,de=`
var retained = 0u;
if (frame[frameOffset] != 0u) {
  let desiredCount = min(FEATURE_COUNT, u32(parameters[parametersOffset + 4u]));
  var available = 0xffffffffu >> (32u - FEATURE_COUNT);
  for (var slot = 0u; slot < desiredCount; slot++) {
    if (available == 0u) { break; }
    var selected = 0u;
    var bestPriority = MISSING;
    var remaining = available;
    while (remaining != 0u) {
      let row = firstTrailingBit(remaining);
      remaining &= remaining - 1u;
      let priority = priorities[prioritiesOffset + row];
      if (priority < bestPriority) {
        bestPriority = priority;
        selected = row;
      }
    }
    retained |= 1u << selected;
    available &= ~neighbors[neighborsOffset + selected];
  }
}
for (var row = 0u; row < FEATURE_COUNT; row++) {
  decisions[decisionsOffset + row] = (retained >> row) & 1u;
}
`,fe=`
fn coordinateOrder(first: vec2f, second: vec2f) -> bool {
  return first.x < second.x || (first.x == second.x && first.y < second.y);
}
`,pe=`
let measureOffset = measuresOffset + index * 4u;
let proposalOffset = proposalsOffset + index * 4u;
let firstVertex = index * 2u;
proposals[proposalOffset] = firstVertex;
proposals[proposalOffset + 1u] = 0u;
proposals[proposalOffset + 2u] = 0u;
proposals[proposalOffset + 3u] = 0u;
if (frame[frameOffset] == 0u) { return; }
if (measures[measureOffset + 2u] < parameters[parametersOffset]) {
  replacements[replacementsOffset + firstVertex * 2u] = measures[measureOffset];
  replacements[replacementsOffset + firstVertex * 2u + 1u] = measures[measureOffset + 1u];
  proposals[proposalOffset + 1u] = 1u;
  proposals[proposalOffset + 2u] = POINT_KIND;
  proposals[proposalOffset + 3u] = 1u;
  return;
}
if (measures[measureOffset + 3u] >= parameters[parametersOffset + 2u]) { return; }
proposals[proposalOffset + 3u] = 1u;
let skeletonOffset = skeletonStatusOffset + index * 4u;
if (skeletonStatus[skeletonOffset + 3u] != 0u) { return; }
let arcCount = min(skeletonStatus[skeletonOffset], SEGMENT_CAPACITY);
var bestLength = 0.0;
var bestIsRidge = false;
var bestArc = vec4f(0.0);
for (var arc = 0u; arc < arcCount; arc++) {
  let row = index * SEGMENT_CAPACITY + arc;
  let offset = segmentsOffset + row * 4u;
  let segment = vec4f(segments[offset], segments[offset + 1u], segments[offset + 2u], segments[offset + 3u]);
  let ridge = sourceEdges[sourceEdgesOffset + row * 2u] == MISSING &&
    sourceEdges[sourceEdgesOffset + row * 2u + 1u] == MISSING;
  let arcLength = length(segment.zw - segment.xy);
  if (!(arcLength > 0.0) || !isFiniteFloat(arcLength)) { continue; }
  let ordered = select(segment, segment.zwxy, coordinateOrder(segment.zw, segment.xy));
  let earlier = coordinateOrder(ordered.xy, bestArc.xy) ||
    (all(ordered.xy == bestArc.xy) && coordinateOrder(ordered.zw, bestArc.zw));
  let betterLength = arcLength > bestLength || (arcLength == bestLength && earlier);
  if ((ridge && !bestIsRidge) || (ridge == bestIsRidge && betterLength)) {
    bestIsRidge = ridge;
    bestLength = arcLength;
    bestArc = ordered;
  }
}
if (!(bestLength > 0.0)) { return; }
let offset = replacementsOffset + firstVertex * 2u;
replacements[offset] = bestArc.x;
replacements[offset + 1u] = bestArc.y;
replacements[offset + 2u] = bestArc.z;
replacements[offset + 3u] = bestArc.w;
proposals[proposalOffset + 1u] = 2u;
proposals[proposalOffset + 2u] = LINE_KIND;
`,H=32,U=(e,t,n)=>({name:e,view:t,type:n,access:`read`}),W=(e,t,n)=>({name:e,view:t,type:n,access:`read_write`});function G(e,t,n,r){let{mode:a,positions:o,ringOffsets:c,parameters:l,output:u}=r,d=c.length-1,f=o.length,p=Math.max(16*d,a===`collapse`?16*d*H:0,a===`aggregation`?Math.max(8*f,4*d**2):0);s(e.device,t,`map generalization scratch`,p,`reduce the number of features or vertices`),a===`aggregation`&&ee(e.device,t,f,d,0,!1);let m=(n,r,a)=>i(e,`${t}-${n}`,r,a),h=(n,r)=>b(e,{id:`${t}-${n}`,operation:`GPUMapGeneralization`,variant:n,workgroupSize:64,...r,declarations:`const FEATURE_COUNT = ${d}u;
const VERTEX_COUNT = ${f}u;
${ie}
${r.declarations??``}`}),g=m(`ring-ranges`,`uint32x2`,d),_=m(`measures`,`float32x4`,d),v=m(`frame`,`uint32`,3),y=m(`decisions`,`uint32`,d),D=U(`positions`,o,`f32`),O=U(`ringOffsets`,c,`u32`),k=U(`parameters`,l,`f32`),A=U(`ringRanges`,g,`u32`),j=U(`measures`,_,`f32`),M=U(`frame`,v,`u32`),N=[h(`classify-rings`,{invocationCount:d,bindings:[D,O,W(`ringRanges`,g,`u32`),W(`measures`,_,`f32`)],declarations:`${E(`readOriginal`,`positions`)}
${w}
${S}
${C}`,body:oe}),h(`validate-frame`,{invocationCount:1,bindings:[O,A,k,W(`frame`,v,`u32`)],declarations:ae,body:`var offsetsUsable = ringOffsets[ringOffsetsOffset] == 0u &&
  ringOffsets[ringOffsetsOffset + FEATURE_COUNT] == VERTEX_COUNT;
var invalidCount = 0u;
for (var row = 0u; row < FEATURE_COUNT; row++) {
  offsetsUsable = offsetsUsable &&
    ringOffsets[ringOffsetsOffset + row] <= ringOffsets[ringOffsetsOffset + row + 1u];
  invalidCount += select(0u, 1u, ringRanges[ringRangesOffset + row * 2u + 1u] == 0u);
}
frame[frameOffset] = select(0u, 1u, offsetsUsable && invalidCount == 0u && validSettings());
frame[frameOffset + 1u] = select(FEATURE_COUNT, invalidCount, offsetsUsable);
frame[frameOffset + 2u] = select(0u, 1u, offsetsUsable);`})],P=a===`typification`?void 0:m(`proposals`,`uint32x4`,d),F=a===`typification`?void 0:m(`replacements`,`float32x2`,a===`collapse`?2*d:f),I=P&&U(`proposals`,P,`u32`),L=F&&U(`replacements`,F,`f32`),R=W(`decisions`,y,`u32`),z,B;if(a===`collapse`&&P&&F&&I&&L){let r=m(`skeleton-offsets`,`uint32`,d+1),i=m(`skeleton-segments`,`float32x4`,d*H),a=m(`skeleton-source-edges`,`uint32x2`,d*H),s=m(`skeleton-status`,`uint32x4`,d);N.push(h(`prepare-skeleton`,{invocationCount:d+1,bindings:[O,M,W(`safeOffsets`,r,`u32`)],body:`safeOffsets[safeOffsetsOffset + index] =
  select(0u, ringOffsets[ringOffsetsOffset + index], frame[frameOffset] != 0u);`}),...new T({id:`${t}-skeleton`,spatialContext:n,positions:o,ringOffsets:r,maximumVertices:16,maximumIterations:16,segmentCapacity:H,offsetDistance:0,output:{segments:i,sourceEdges:a,offsetPositions:m(`skeleton-offset-positions`,`float32x2`,d*16),status:s}}).getCommandNodes(e),h(`propose-collapse`,{invocationCount:d,bindings:[M,k,j,U(`segments`,i,`f32`),U(`sourceEdges`,a,`u32`),U(`skeletonStatus`,s,`u32`),W(`replacements`,F,`f32`),W(`proposals`,P,`u32`)],declarations:`const SEGMENT_CAPACITY = ${H}u;
${w}
${fe}`,body:pe}),h(`screen-collapse`,{invocationCount:d,bindings:[D,A,k,I,L,R],declarations:se+ce+V(!0),body:`decisions[decisionsOffset + index] = 0u;
if (proposals[proposalsOffset + index * 4u + 3u] == 0u) { return; }
decisions[decisionsOffset + index] = 2u;
let proposed = proposedFootprint(index);
if (proposed.vertexCount == 0u) { return; }
let original = originalFootprint(index);
for (var vertex = 0u; vertex < proposed.vertexCount; vertex++) {
  if (!containsVertex(original, footprintVertex(proposed, vertex)) || uncertainOrientation) { return; }
}
let clearance = parameters[parametersOffset + 1u];
for (var other = 0u; other < FEATURE_COUNT; other++) {
  if (other == index) { continue; }
  let neighbor = originalFootprint(other);
  let originalContact = withinClearance(original, neighbor, 0.0);
  let proposedConflict = withinClearance(proposed, neighbor, clearance);
  // A former contact is protected if lost. A surviving contact also fails clearance.
  if (originalContact || proposedConflict || uncertainOrientation) { return; }
}
decisions[decisionsOffset + index] = 1u;`}))}if(a!==`collapse`){let r=m(`adjacency`,`uint32`,d),i=m(`uncertain-edges`,`uint32`,1);if(N.push(h(`initialize-adjacency`,{invocationCount:d,bindings:[W(`adjacency`,r,`u32`),W(`uncertainEdges`,i,`u32`)],body:`adjacency[adjacencyOffset + index] = 1u << index;
if (index == 0u) { uncertainEdges[uncertainEdgesOffset] = 0u; }`}),h(`compare-footprints`,{invocationCount:d**2,bindings:[D,A,k,M,W(`adjacency`,r,`atomic<u32>`),W(`uncertainEdges`,i,`atomic<u32>`)],declarations:se+V(!1),body:`let firstRow = index / FEATURE_COUNT;
let secondRow = index % FEATURE_COUNT;
if (frame[frameOffset] == 0u || firstRow >= secondRow) { return; }
let clearance = parameters[parametersOffset + ${a===`aggregation`?3:1}u];
let touches = withinClearance(originalFootprint(firstRow), originalFootprint(secondRow), clearance);
if (uncertainOrientation) { atomicOr(&uncertainEdges[uncertainEdgesOffset], 1u); }
if (touches || uncertainOrientation) {
  atomicOr(&adjacency[adjacencyOffset + firstRow], 1u << secondRow);
  atomicOr(&adjacency[adjacencyOffset + secondRow], 1u << firstRow);
}`})),a===`typification`){let e=m(`typification-priorities`,`uint32`,d);N.push(h(`grid-priorities`,{invocationCount:d,bindings:[M,k,j,W(`priorities`,e,`u32`)],declarations:le,body:ue}),h(`select-grid-features`,{invocationCount:1,bindings:[M,k,U(`priorities`,e,`u32`),U(`neighbors`,r,`u32`),R],body:de}))}else if(P&&F&&I&&L){let a=ne(e,t,r,v);z=a.labels,B=a.converged;let s=U(`componentLabels`,z,`u32`),c=U(`componentsConverged`,B,`u32`),l=m(`group-sizes`,`uint32`,d),u=U(`groupSizes`,l,`u32`),p=m(`hull-labels`,`uint32`,f),g=m(`hull-counts`,`uint32`,d),_=m(`hull-offsets`,`uint32`,d+1),y=m(`hull-overflow`,`uint32`,1),b=m(`hull-indices`,`uint32`,f);N.push(...a.nodes,h(`size-aggregation-groups`,{invocationCount:d,bindings:[c,s,W(`groupSizes`,l,`u32`)],body:`var memberCount = 0u;
if (componentsConverged[componentsConvergedOffset] != 0u &&
    componentLabels[componentLabelsOffset + index] == index) {
  for (var member = 0u; member < FEATURE_COUNT; member++) {
    memberCount += u32(componentLabels[componentLabelsOffset + member] == index);
  }
}
groupSizes[groupSizesOffset + index] = memberCount;`}),h(`label-hull-vertices`,{invocationCount:f,bindings:[O,M,s,u,W(`labels`,p,`u32`)],body:`labels[labelsOffset + index] = MISSING;
if (frame[frameOffset] == 0u) { return; }
for (var row = 0u; row < FEATURE_COUNT; row++) {
  if (index < ringOffsets[ringOffsetsOffset + row + 1u]) {
    let root = componentLabels[componentLabelsOffset + row];
    if (root < FEATURE_COUNT && groupSizes[groupSizesOffset + root] > 1u) {
      labels[labelsOffset + index] = root;
    }
    break;
  }
}`}),...new te({id:`${t}-hull`,spatialContext:n,positions:o,labels:p,groupCount:d,maximumVerticesPerGroup:f,vertexCapacity:f,prefilterLevels:0,extremePointFilter:!1,output:{vertexIndices:b,vertexPositions:F,offsets:_,counts:g,status:{overflow:y}}}).getCommandNodes(e),h(`propose-aggregation`,{invocationCount:d,bindings:[u,U(`hullOffsets`,_,`u32`),U(`hullCounts`,g,`u32`),U(`hullOverflow`,y,`u32`),W(`proposals`,P,`u32`)],body:`let requested = groupSizes[groupSizesOffset + index] > 1u;
let emitted = hullCounts[hullCountsOffset + index];
let usable = requested && emitted >= 3u && hullOverflow[hullOverflowOffset] == 0u;
let offset = proposalsOffset + index * 4u;
proposals[offset] = hullOffsets[hullOffsetsOffset + index];
proposals[offset + 1u] = select(0u, emitted, usable);
proposals[offset + 2u] = POLYGON_KIND;
proposals[offset + 3u] = select(0u, 1u, requested);`}),h(`screen-aggregation`,{invocationCount:d,bindings:[D,A,k,I,L,s,U(`uncertainEdges`,i,`u32`),R],declarations:se+ce+V(!0),body:`decisions[decisionsOffset + index] = 0u;
if (proposals[proposalsOffset + index * 4u + 3u] == 0u) { return; }
decisions[decisionsOffset + index] = 2u;
let proposed = proposedFootprint(index);
if (proposed.vertexCount == 0u || uncertainEdges[uncertainEdgesOffset] != 0u) { return; }
let clearance = parameters[parametersOffset + 1u];
for (var other = 0u; other < FEATURE_COUNT; other++) {
  let source = originalFootprint(other);
  if (componentLabels[componentLabelsOffset + other] == index) {
    // The shared hull orders vertices on a lattice, then publishes original coordinates.
    // Require all source vertices to lie on the left of all original-coordinate hull edges.
    for (var vertex = 0u; vertex < source.vertexCount; vertex++) {
      let position = footprintVertex(source, vertex);
      var inside = false;
      for (var edge = 0u; edge < proposed.vertexCount; edge++) {
        let orientation = orient(footprintVertex(proposed, edge), boundaryEnd(proposed, edge), position);
        if (orientation < 0.0 || uncertainOrientation) { return; }
        inside = inside || orientation > 0.0;
      }
      if (!inside) { return; }
    }
  } else {
    if (withinClearance(proposed, source, clearance) || uncertainOrientation) { return; }
    let otherProposal = proposedFootprint(other);
    if (otherProposal.vertexCount > 0u) {
      if (withinClearance(proposed, otherProposal, clearance) || uncertainOrientation) { return; }
    }
  }
}
decisions[decisionsOffset + index] = 1u;`}))}}let re=m(`plan`,`uint32x4`,d),G=m(`feature-flags`,`uint32`,d+1),K=m(`vertex-counts`,`uint32`,d+1),q=m(`feature-prefix`,`uint32`,d+1),J=m(`vertex-prefix`,`uint32`,d+1),me=U(`plan`,re,`u32`),Y=U(`featurePrefix`,q,`u32`),X=U(`vertexPrefix`,J,`u32`),Z=U(`decisions`,y,`u32`),Q=u.status;return N.push(h(`plan-output`,{invocationCount:d+1,bindings:[M,A,Z,...z?[U(`componentLabels`,z,`u32`)]:[],...I?[I]:[],W(`plan`,re,`u32`),W(`featureFlags`,G,`u32`),W(`vertexCounts`,K,`u32`)],body:`featureFlags[featureFlagsOffset + index] = 0u;
vertexCounts[vertexCountsOffset + index] = 0u;
if (index == FEATURE_COUNT) { return; }
let ringOffset = ringRangesOffset + index * 2u;
var vertexCount = ringRanges[ringOffset + 1u];
var firstVertex = ringRanges[ringOffset];
var representative = index;
var kind = POLYGON_KIND;
if (frame[frameOffset + 2u] == 0u || vertexCount == 0u) {
  representative = MISSING;
  vertexCount = 0u;
} else if (frame[frameOffset] != 0u) {
  ${a===`typification`?`
  if (decisions[decisionsOffset + index] == 0u) {
    representative = MISSING;
    vertexCount = 0u;
  }`:`
  let proposedRoot = ${a===`aggregation`?`componentLabels[componentLabelsOffset + index]`:`index`};
  if (proposedRoot < FEATURE_COUNT && decisions[decisionsOffset + proposedRoot] == 1u) {
    representative = proposedRoot;
    let proposalOffset = proposalsOffset + proposedRoot * 4u;
    firstVertex = proposals[proposalOffset];
    vertexCount = select(0u, proposals[proposalOffset + 1u], index == proposedRoot);
    kind = proposals[proposalOffset + 2u] | REPLACEMENT_BIT;
  }`}
}
let offset = planOffset + index * 4u;
plan[offset] = representative;
plan[offset + 1u] = firstVertex;
plan[offset + 2u] = vertexCount;
plan[offset + 3u] = kind;
featureFlags[featureFlagsOffset + index] = select(0u, 1u, vertexCount > 0u);
vertexCounts[vertexCountsOffset + index] = vertexCount;`}),...new x({id:`${t}-scan-features`,input:G,output:q}).getCommandNodes(e),...new x({id:`${t}-scan-vertices`,input:K,output:J}).getCommandNodes(e),h(`publish-features`,{invocationCount:d+1,bindings:[me,Y,X,W(`geometryOffsets`,u.geometryOffsets,`u32`),W(`geometryTypes`,u.geometryTypes,`u32`),W(`sourceFeatureRows`,u.sourceFeatureRows,`u32`),W(`representativeRows`,u.representativeRows,`u32`)],body:`let destination = featurePrefix[featurePrefixOffset + index];
if (index == FEATURE_COUNT) {
  geometryOffsets[geometryOffsetsOffset + destination] = vertexPrefix[vertexPrefixOffset + index];
  return;
}
let offset = planOffset + index * 4u;
let representative = plan[offset];
var compactRepresentative = MISSING;
if (representative != MISSING) {
  compactRepresentative = featurePrefix[featurePrefixOffset + representative];
}
representativeRows[representativeRowsOffset + index] = compactRepresentative;
if (plan[offset + 2u] == 0u) { return; }
geometryOffsets[geometryOffsetsOffset + destination] = vertexPrefix[vertexPrefixOffset + index];
geometryTypes[geometryTypesOffset + destination] = plan[offset + 3u] & 3u;
sourceFeatureRows[sourceFeatureRowsOffset + destination] = index;`}),h(`publish-vertices`,{invocationCount:d,bindings:[D,me,X,...L?[L]:[],W(`outputPositions`,u.positions,`f32`)],declarations:`${E(`readOriginal`,`positions`)}
${L?E(`readReplacement`,`replacements`):``}`,body:`let offset = planOffset + index * 4u;
let firstVertex = plan[offset + 1u];
let vertexCount = plan[offset + 2u];
let vertexDestination = vertexPrefix[vertexPrefixOffset + index];
for (var vertex = 0u; vertex < vertexCount; vertex++) {
  ${L?`var position: vec2f;
  if ((plan[offset + 3u] & REPLACEMENT_BIT) != 0u) {
    position = readReplacement(firstVertex + vertex);
  } else {
    position = readOriginal(firstVertex + vertex);
  }`:`let position = readOriginal(firstVertex + vertex);`}
  let destination = outputPositionsOffset + (vertexDestination + vertex) * 2u;
  outputPositions[destination] = position.x;
  outputPositions[destination + 1u] = position.y;
}`}),h(`publish-cardinality`,{invocationCount:1,bindings:[Y,W(`resultCount`,Q.count,`u32`),W(`requiredCount`,Q.requiredCount,`u32`),W(`overflow`,Q.overflow,`u32`)],body:`let published = featurePrefix[featurePrefixOffset + FEATURE_COUNT];
resultCount[resultCountOffset] = published;
requiredCount[requiredCountOffset] = published;
overflow[overflowOffset] = 0u;`}),h(`publish-diagnostics`,{invocationCount:1,bindings:[M,...a===`typification`?[k,Y]:[Z],...B?[U(`componentsConverged`,B,`u32`)]:[],W(`invalidCount`,Q.invalidCount,`u32`),W(`unresolvedCount`,Q.unresolvedCount,`u32`),W(`approximation`,Q.approximation,`u32`),W(`complete`,Q.complete,`u32`)],body:`let usable = frame[frameOffset] != 0u;
var unresolved = 0u;
if (usable) {
  ${a===`typification`?`
  let desiredCount = min(FEATURE_COUNT, u32(parameters[parametersOffset + 4u]));
  unresolved = desiredCount - featurePrefix[featurePrefixOffset + FEATURE_COUNT];`:`
  for (var row = 0u; row < FEATURE_COUNT; row++) {
    unresolved += select(0u, 1u, decisions[decisionsOffset + row] == 2u);
  }`}
  ${B?`unresolved += u32(componentsConverged[componentsConvergedOffset] == 0u);`:``}
}
invalidCount[invalidCountOffset] = frame[frameOffset + 1u];
unresolvedCount[unresolvedCountOffset] = unresolved;
approximation[approximationOffset] = 1u;
complete[completeOffset] = select(0u, 1u, usable && unresolved == 0u);`})),N}var K=`GPUMapGeneralization`,q=[`positions`,`geometryOffsets`,`geometryTypes`,`sourceFeatureRows`,`representativeRows`],J=[`count`,`requiredCount`,`overflow`,`invalidCount`,`unresolvedCount`,`approximation`,`complete`],me=768,Y=32,X=class{id;spatialContext;estimatedCommandNodeCount;props;constructor(i){let{id:o=`map-generalization`,spatialContext:s,mode:c,positions:f,ringOffsets:g,parameters:v,output:y}=a(i,[`id`,`spatialContext`,`mode`,`positions`,`ringOffsets`,`parameters`,`output`]);this.id=o;let b={id:o,contributor:K};if(e(o,c===`typification`||c===`aggregation`||c===`collapse`,`mode must be typification, aggregation or collapse`),this.spatialContext=t(`${o} spatialContext`,s,{...n,metricsByCoordinateSpace:c===`collapse`?{planar:[`native`]}:void 0,measure:c===`collapse`?void 0:`distance`}),c===`collapse`){let t=this.spatialContext.frame,n=t?.crs?r(t.crs.trim().toUpperCase()):void 0,i=[t?.unit,n].find(e=>e?.degreesPerUnit!==void 0);e(o,i===void 0,`spatialContext frame units ${i?.name} are angular; use a planar linear frame`)}e(o,y&&typeof y==`object`,`output must be a port map`);let x=a(y,[`positions`,`geometryOffsets`,`geometryTypes`,`sourceFeatureRows`,`representativeRows`,`status`]);e(o,x.status&&typeof x.status==`object`,`output.status must contain the supported one-row uint32 ports`),l(o,x.status,J,e=>`output.status.${String(e)} is unsupported`);let S=a(x.status,J);this.props=Object.freeze({mode:c,positions:f,ringOffsets:g,parameters:v,output:Object.freeze({...x,status:S})}),p(f,[`float32x2`],b,`positions`),p(g,[`uint32`],b,`ringOffsets`),p(v,[`float32`],b,`parameters`);let C=g.length-1;d(o,`ringOffsets feature count`,C,1,32),d(o,`positions rows`,f.length,3,C*17),u(o,`parameters`,v,5);let w=this.props.output;for(let e of q){let t=w[e],n=e===`positions`?f.length:e===`geometryOffsets`?C+1:C;p(t,[e===`positions`?`float32x2`:`uint32`],b,`output.${e}`),u(o,`output.${e}`,t,n)}for(let e of J)p(S[e],[`uint32`],b,`output.status.${e}`),u(o,`output.status.${e}`,S[e],1);let T=Z(w);h(o,T,{positions:f,ringOffsets:g,parameters:v}),_(o,T,[[w.geometryOffsets,w.geometryTypes,w.sourceFeatureRows,w.representativeRows],[S.count,S.requiredCount,S.overflow],[S.invalidCount,S.unresolvedCount,S.approximation,S.complete]]),this.estimatedCommandNodeCount=Y+(c===`aggregation`?me+I(C):0),m(o,this.estimatedCommandNodeCount)}getCommandNodes(e){let{positions:t,ringOffsets:n,parameters:r,output:i}=this.props,a={positions:t,ringOffsets:n,parameters:r,...Z(i)};return c(this.id,e,Object.values(a)),o(e,this.id,a),G(e,this.id,this.spatialContext,this.props)}};function Z(e){return Object.fromEntries([...q.map(t=>[`output.${t}`,e[t]]),...J.map(t=>[`output.status.${t}`,e.status[t]])])}var Q=[`typification`,`aggregation`,`collapse`],$=A(j,`targetScale`),he=$.default,ge=[[[-4,-2],[-2,-2],[-4,0]],[[-1.2,-2],[3.8,-2],[3.8,-.6],[-1.2,-.6]],[[-4,.85],[-1.8,.85],[-1.8,2.85],[-4,2.85]],[[-.75,.25],[3.4,.25],[3.4,3.15],[-.75,3.15]]];function _e(e,t,n,r,i){let a=e.allocate(`display-lines`,`float32x4`,t.length),o=e.allocate(`display-points`,`float32x2`,r.length),s=e.allocate(`display-line-count`,`uint32`,1);return M(e,{id:`draw-generalized-geometry`,invocationCount:1,bindings:[{name:`positions`,buffer:t,access:`read`},{name:`offsets`,buffer:n,access:`read`},{name:`kinds`,buffer:r,access:`read`},{name:`published`,buffer:i,access:`read`},{name:`lines`,buffer:a,access:`read_write`},{name:`points`,buffer:o,access:`read_write`},{name:`lineCounts`,buffer:s,access:`read_write`}],body:`
      var lineRow = 0u;
      var pointRow = 0u;
      for (var row = 0u; row < published[publishedOffset]; row++) {
        let first = offsets[offsetsOffset + row];
        let end = offsets[offsetsOffset + row + 1u];
        let kind = kinds[kindsOffset + row];
        if (kind == 1u) {
          let inputBase = positionsOffset + 2u * first;
          let outputBase = pointsOffset + 2u * pointRow;
          points[outputBase] = positions[inputBase];
          points[outputBase + 1u] = positions[inputBase + 1u];
          pointRow++;
        } else {
          let edgeEnd = select(first + 1u, end, kind == 3u);
          for (var vertex = first; vertex < edgeEnd; vertex++) {
            let next = select(vertex + 1u, first, vertex + 1u == end);
            let startBase = positionsOffset + 2u * vertex;
            let nextBase = positionsOffset + 2u * next;
            let outputBase = linesOffset + 4u * lineRow;
            lines[outputBase] = positions[startBase];
            lines[outputBase + 1u] = positions[startBase + 1u];
            lines[outputBase + 2u] = positions[nextBase];
            lines[outputBase + 3u] = positions[nextBase + 1u];
            lineRow++;
          }
        }
      }
      lineCounts[lineCountsOffset] = lineRow;
      // The dots layer draws every row, so move unused slots outside the viewport on every replay.
      for (var row = pointRow; row < ${o.length}u; row++) {
        let outputBase = pointsOffset + 2u * row;
        points[outputBase] = -4.0;
        points[outputBase + 1u] = -4.0;
      }`}),{lines:a,points:o,lineCount:s}}var ve=O({parameters:j,caption:`Synthetic footprints in grey. Bright outlines, centerlines and dots are GPU results.`,createInputs({world:e}){let t=e.width>=e.height?3:2,n=6/t,r=Math.min(e.width/t,e.height/n)*.1,i=[],a=[0],o=[];for(let s=0;s<n;s++)for(let c=0;c<t;c++){let l=(c+.5)/t*e.width,u=(s+.5)/n*e.height,d=r*(.85+.06*(s*t+c));for(let e of ge){let t=e.map(([e,t])=>[l+e*d,u+t*d]);for(let[e,n]of t.entries())i.push(...n),o.push(...n,...t[(e+1)%t.length]);a.push(i.length/2)}}let s=[e.width*.34,e.height*.55],c=[e.width,0];return{unit:r,positions:Float32Array.from(i),ringOffsets:Uint32Array.from(a),outline:Float32Array.from(o),anchor:s,furthest:c,reach:Math.hypot(c[0]-s[0],c[1]-s[1])}},rebuildOn:[`mode`],buildCache:Q.length,build(e,t,n){let r=e.upload(`source-positions`,`float32x2`,t.positions),i=e.upload(`ring-offsets`,`uint32`,t.ringOffsets),a=e.upload(`source-outline`,`float32x4`,t.outline),o=i.length-1,s=e.allocate(`parameters`,`float32`,5),c=e.allocate(`positions`,`float32x2`,r.length),l=e.allocate(`geometry-offsets`,`uint32`,o+1),u=e.allocate(`geometry-types`,`uint32`,o),d=e.allocate(`count`,`uint32`,1),f=t=>e.allocate(t,`uint32`,1).view;e.graph.add(new X({mode:Q[n.mode],positions:r.view,ringOffsets:i.view,parameters:s.view,output:{positions:c.view,geometryOffsets:l.view,geometryTypes:u.view,sourceFeatureRows:e.allocate(`source-rows`,`uint32`,o).view,representativeRows:e.allocate(`representative-rows`,`uint32`,o).view,status:{count:d.view,requiredCount:f(`required-count`),overflow:f(`overflow`),invalidCount:f(`invalid-count`),unresolvedCount:f(`unresolved-count`),approximation:f(`approximation`),complete:f(`complete`)}}}));let p=_e(e,c,l,u,d),m=t.unit/he;return{outputs:{outline:a,count:d,...p},update:({targetScale:e})=>s.write(re({targetScale:e,targetFeatureCount:12,minimumArea:4*m**2,minimumWidth:2.5*m,minimumSeparation:.4*m,aggregationDistance:1.1*m}))}},interaction:{kind:`reach`,hint:`stretch map scale`,rest:({inputs:e,toUnit:t})=>{let{anchor:n,furthest:r}=e,i=($.default-$.min)/($.max-$.min);return t([n[0]+i*(r[0]-n[0]),n[1]+i*(r[1]-n[1])])},resolve(e,{inputs:t,outputs:n,peek:r}){let i=Math.hypot(e.x-t.anchor[0],e.y-t.anchor[1]),a=k($,$.min+i/t.reach*($.max-$.min)),o=r(n.count)?.[0];return{values:{targetScale:a},glyphs:[{shape:`dot`,at:t.anchor},{shape:`line`,from:t.anchor,to:[e.x,e.y],dashed:!0}],readout:o===void 0?`1:${a}`:`1:${a} · ${o} features`}}},draw:({outputs:e,theme:t})=>[{layer:`lines`,context:!0,segments:e.outline,radius:1},{layer:`lines`,segments:e.lines,count:e.lineCount,color:[...t.categories[1],1],radius:2.4},{layer:`dots`,positions:e.points,color:[...t.categories[1],1],radius:6}]});export{ve as default};