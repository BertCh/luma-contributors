import{n as e,t}from"./refinement-output-validation-o71PoGGY.js";import{t as n}from"./refinement-construction-snapshot-CjwlMh4N.js";import{a as r}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as i}from"./validate-outline-output-passes-BsmPd4Rg.js";import{b as a}from"./spatial-context-DmS4L1rK.js";import{_ as o,j as s,w as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as l,u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as d}from"./spatial-wgsl-point-helpers-DcOgpqmI.js";var f=class{id;props;spatialContext;maximumVertices;maximumIterations;segmentCapacity;constructor(r){this.id=r.id??`convex-straight-skeleton`,r={...r,...r.spatialContext?{spatialContext:n(r.spatialContext)}:{},output:{...r.output}},this.props=r,t({id:this.id,contributor:`GPUConvexStraightSkeleton`},`offsetDistance`,r.offsetDistance),t({id:this.id,contributor:`GPUConvexStraightSkeleton`},`eventTolerance`,r.eventTolerance??1e-5,!0),this.spatialContext=a(this.id,r.spatialContext),this.maximumVertices=r.maximumVertices??32,this.maximumIterations=r.maximumIterations??this.maximumVertices,this.segmentCapacity=r.segmentCapacity??this.maximumVertices*2,o(this.id,`maximumVertices`,this.maximumVertices,3,64),o(this.id,`maximumIterations`,this.maximumIterations,0,128),o(this.id,`segmentCapacity`,this.segmentCapacity,1),s(r.positions,[`float32x2`],`${this.id} positions`,{id:this.id,contributor:`GPUConvexStraightSkeleton`}),s(r.ringOffsets,[`uint32`],`${this.id} ringOffsets`,{id:this.id,contributor:`GPUConvexStraightSkeleton`}),s(r.output.segments,[`float32x4`],`${this.id} output.segments`,{id:this.id,contributor:`GPUConvexStraightSkeleton`}),s(r.output.sourceEdges,[`uint32x2`],`${this.id} output.sourceEdges`,{id:this.id,contributor:`GPUConvexStraightSkeleton`}),s(r.output.offsetPositions,[`float32x2`],`${this.id} output.offsetPositions`,{id:this.id,contributor:`GPUConvexStraightSkeleton`}),s(r.output.status,[`uint32x4`],`${this.id} output.status`,{id:this.id,contributor:`GPUConvexStraightSkeleton`});let l=r.ringOffsets.length-1;for(let[t,n,i]of[[`segments`,l*this.segmentCapacity,`(ringOffsets.length - 1) * segmentCapacity`],[`sourceEdges`,l*this.segmentCapacity,`(ringOffsets.length - 1) * segmentCapacity`],[`offsetPositions`,l*this.maximumVertices,`(ringOffsets.length - 1) * maximumVertices`],[`status`,l,`ringOffsets.length - 1`]])e({id:this.id,contributor:`GPUConvexStraightSkeleton`},`output.${t}`,r.output[t],n,i);i(this.id,r.output,[Object.keys(r.output)]),c(this.id,Object.values(r.output),[r.positions,r.ringOffsets])}getCommandNodes(e){let{props:t,id:n,maximumVertices:i,segmentCapacity:a,maximumIterations:o}=this;return r(e,n,Object.fromEntries([t.positions,t.ringOffsets,...Object.values(t.output)].map((e,t)=>[`binding.${t}`,e]))),[l(e,{id:`${n}-events`,operation:`GPUConvexStraightSkeleton`,variant:`convex-wavefront`,invocationCount:t.ringOffsets.length-1,bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`offsets`,view:t.ringOffsets,type:`u32`,access:`read`},{name:`segments`,view:t.output.segments,type:`f32`,access:`read_write`},{name:`sourceEdges`,view:t.output.sourceEdges,type:`u32`,access:`read_write`},{name:`offsetPositions`,view:t.output.offsetPositions,type:`f32`,access:`read_write`},{name:`status`,view:t.output.status,type:`u32`,access:`read_write`}],declarations:`const MAXIMUM_VERTICES: u32 = ${i}u;
const SEGMENT_CAPACITY: u32 = ${a}u;
const REQUESTED_DISTANCE: f32 = ${u(t.offsetDistance)};
const EVENT_TOLERANCE: f32 = ${u(t.eventTolerance??1e-5)};
${d(`point`,`positions`)}
fn cross(left: vec2f, right: vec2f) -> f32 { return left.x * right.y - left.y * right.x; }
fn intersection(left: vec3f, right: vec3f, time: f32) -> vec2f {
  let determinant = cross(left.xy, right.xy);
  return vec2f((left.z + time) * right.y - left.y * (right.z + time), left.x * (right.z + time) - (left.z + time) * right.x) / determinant;
}
fn writeArc(polygon: u32, slot: u32, start: vec2f, end: vec2f, left: u32, right: u32) {
  if (slot >= SEGMENT_CAPACITY) { return; }
  let destination = polygon * SEGMENT_CAPACITY + slot;
  segments[segmentsOffset + destination * 4u] = start.x; segments[segmentsOffset + destination * 4u + 1u] = start.y;
  segments[segmentsOffset + destination * 4u + 2u] = end.x; segments[segmentsOffset + destination * 4u + 3u] = end.y;
  sourceEdges[sourceEdgesOffset + destination * 2u] = left; sourceEdges[sourceEdgesOffset + destination * 2u + 1u] = right;
}`,body:`let first = min(offsets[offsetsOffset + index], ${t.positions.length}u);
let last = min(offsets[offsetsOffset + index + 1u], ${t.positions.length}u);
var count = last - first;
if (count > 1u && all(point(first) == point(last - 1u))) { count--; }
var flags = 0u; var required = 0u; var offsetCount = 0u; var offsetWritten = false;
if (count < 3u || count > MAXIMUM_VERTICES) { flags = 1u; }
var edges: array<vec3f, MAXIMUM_VERTICES>;
var edgeIds: array<u32, MAXIMUM_VERTICES>;
var births: array<vec2f, MAXIMUM_VERTICES>;
var orientation = 0.0;
if (flags == 0u) {
  orientation = sign(cross(point(first + 1u) - point(first), point(first + 2u) - point(first + 1u)));
  for (var vertex = 0u; vertex < count; vertex++) {
    let nextVertexIndex = (vertex + 1u) % count;
    let current = point(first + vertex); let next = point(first + nextVertexIndex);
    if (any((bitcast<vec2u>(current) & vec2u(0x7f800000u)) == vec2u(0x7f800000u))) { flags |= 8u; }
    let tangent = next - current;
    for (var otherVertexIndex = 0u; otherVertexIndex < count; otherVertexIndex++) {
      // The edge endpoints are on its own supporting line by definition. With
      // slanted float32 edges, recomputing that cross product can round slightly
      // negative and falsely reject an otherwise strictly convex polygon.
      if (otherVertexIndex == vertex || otherVertexIndex == nextVertexIndex) { continue; }
      let otherPoint = point(first + otherVertexIndex);
      if (all(otherPoint == current) || cross(tangent, otherPoint - current) * orientation < 0.0) { flags |= 1u; }
    }
    let following = point(first + (vertex + 2u) % count) - next;
    if (cross(tangent, following) * orientation <= 0.0) { flags |= 1u; }
    let normal = orientation * vec2f(-tangent.y, tangent.x) / length(tangent);
    edges[vertex] = vec3f(normal, dot(normal, current)); edgeIds[vertex] = first + vertex; births[vertex] = current;
  }
}
var time = 0.0; var iterations = 0u;
loop {
  if (flags != 0u || count < 3u) { break; }
  var eventTimes: array<f32, MAXIMUM_VERTICES>;
  var eventPositions: array<vec2f, MAXIMUM_VERTICES>;
  var nextTime = 3.0e38;
  for (var vertex = 0u; vertex < count; vertex++) {
    let previous = (vertex + count - 1u) % count; let next = (vertex + 1u) % count;
    let currentPoint = intersection(edges[previous], edges[vertex], time);
    let nextPoint = intersection(edges[vertex], edges[next], time);
    let currentVelocity = intersection(vec3f(edges[previous].xy, 0.0), vec3f(edges[vertex].xy, 0.0), 1.0);
    let nextVelocity = intersection(vec3f(edges[vertex].xy, 0.0), vec3f(edges[next].xy, 0.0), 1.0);
    let tangent = orientation * vec2f(edges[vertex].y, -edges[vertex].x);
    let shrinkRate = dot(nextVelocity - currentVelocity, tangent);
    eventTimes[vertex] = 3.0e38;
    if (shrinkRate < 0.0) { eventTimes[vertex] = max(time, time - dot(nextPoint - currentPoint, tangent) / shrinkRate); }
    nextTime = min(nextTime, eventTimes[vertex]);
  }
  if (nextTime == 3.0e38) { flags |= 8u; break; }
  if (!offsetWritten && REQUESTED_DISTANCE < nextTime) {
    offsetCount = count; offsetWritten = true;
    for (var vertex = 0u; vertex < count; vertex++) {
      let current = intersection(edges[(vertex + count - 1u) % count], edges[vertex], REQUESTED_DISTANCE);
      let destination = (index * MAXIMUM_VERTICES + vertex) * 2u;
      offsetPositions[offsetPositionsOffset + destination] = current.x; offsetPositions[offsetPositionsOffset + destination + 1u] = current.y;
    }
  }
  if (iterations >= ${o}u) { flags |= 4u; break; }
  let epsilon = EVENT_TOLERANCE * max(1.0, abs(nextTime));
  var removed: array<u32, MAXIMUM_VERTICES>; var survivors = 0u;
  for (var vertex = 0u; vertex < count; vertex++) {
    removed[vertex] = select(0u, 1u, eventTimes[vertex] <= nextTime + epsilon);
    if (removed[vertex] == 0u) { survivors++; }
    eventPositions[vertex] = intersection(edges[(vertex + count - 1u) % count], edges[vertex], nextTime);
  }
  for (var vertex = 0u; vertex < count; vertex++) {
    let previous = (vertex + count - 1u) % count;
    if (removed[previous] != 0u || removed[vertex] != 0u || survivors < 3u) {
      if (distance(births[vertex], eventPositions[vertex]) > epsilon) {
        writeArc(index, required, births[vertex], eventPositions[vertex], edgeIds[previous], edgeIds[vertex]); required++;
      }
    }
  }
  if (survivors < 3u) {
    // Simultaneous opposing collapses leave a terminal ridge (e.g. a rectangle).
    var left = eventPositions[0]; var right = left; var longest = 0.0;
    for (var vertex = 0u; vertex < count; vertex++) {
      for (var other = vertex + 1u; other < count; other++) {
        let separation = distance(eventPositions[vertex], eventPositions[other]);
        if (separation > longest) { longest = separation; left = eventPositions[vertex]; right = eventPositions[other]; }
      }
    }
    if (longest > epsilon) { writeArc(index, required, left, right, 0xffffffffu, 0xffffffffu); required++; }
    count = 0u; time = nextTime; break;
  }
  var retained: array<u32, MAXIMUM_VERTICES>; var kept = 0u;
  for (var vertex = 0u; vertex < count; vertex++) { if (removed[vertex] == 0u) { retained[kept] = vertex; kept++; } }
  // Event positions are no longer needed after arc emission. Reuse them for the next
  // births before compacting edges in place; ascending retained IDs never read an overwritten edge.
  for (var vertex = 0u; vertex < survivors; vertex++) {
    let current = retained[vertex]; let previous = retained[(vertex + survivors - 1u) % survivors];
    if ((previous + 1u) % count == current) { eventPositions[vertex] = births[current]; }
    else { eventPositions[vertex] = intersection(edges[previous], edges[current], nextTime); }
  }
  for (var vertex = 0u; vertex < survivors; vertex++) {
    edges[vertex] = edges[retained[vertex]]; edgeIds[vertex] = edgeIds[retained[vertex]]; births[vertex] = eventPositions[vertex];
  }
  count = survivors; time = nextTime; iterations++;
}
if (required > SEGMENT_CAPACITY) { flags |= 2u; }
status[statusOffset + index * 4u] = min(required, SEGMENT_CAPACITY); status[statusOffset + index * 4u + 1u] = required;
status[statusOffset + index * 4u + 2u] = offsetCount; status[statusOffset + index * 4u + 3u] = flags;`})]}};export{f as t};