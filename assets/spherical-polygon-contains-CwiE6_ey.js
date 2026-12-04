import{i as e,t}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{t as n}from"./assert-unit-vector-CYkih_L1.js";import{d as r,g as i,m as a}from"./construction-snapshot-DoJVhTks.js";import{o,r as s}from"./analysis-validation-error-CvcPbFHS.js";import{s as c,u as l}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as u}from"./spatial-wgsl-point-helpers-DcOgpqmI.js";import{C as d,O as f,g as p,j as m,v as h,w as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as _,i as v,n as y,o as b,r as x}from"./graph-chunk-dispatch-DLy3DHz3.js";import{b as S}from"./spatial-context-DmS4L1rK.js";import{a as C,c as w,i as T,n as E,s as D}from"./spherical-limits-D3n_fm7G.js";import{t as O}from"./lightning-C0gvbE9a.js";import{n as k}from"./define-run-CmSjKmXo.js";import{d as A,s as j}from"./pointer-overlay-BrluZLp7.js";import{i as M}from"./polygons--0zAAHu9.js";import{a as N,i as P,o as F,t as I}from"./spherical-surveys-Vp2aL65w.js";import{i as L}from"./pointer-CXys5Ipi.js";import{vg as R}from"./entry-preview-BpX85BBF.js";function z(e){return`
fn sphericalRingProjectedDelta(point:vec3f,anchor:vec3f,pole:vec3f)->vec3f {
  // Subtract the packed vectors first (exact for nearby f32 components), before projection.
  let difference=point-anchor;
  let correction=dot(pole,difference)/dot(pole,anchor);
  return (difference-anchor*correction)/dot(pole,point);
}
fn sphericalRingSignedArea(begin:u32,end:u32,pole:vec3f)->f32 {
  let anchor=${e}(begin);var area=0.0;
  if(dot(pole,anchor)<=0.0){return 0.0;}
  for(var vertex=begin+1u;vertex+1u<end;vertex++) {
    let first=${e}(vertex);let second=${e}(vertex+1u);
    if(dot(pole,first)>0.0&&dot(pole,second)>0.0) {
      let firstDelta=sphericalRingProjectedDelta(first,anchor,pole);
      let secondDelta=sphericalRingProjectedDelta(second,anchor,pole);
      area+=dot(pole,cross(firstDelta,secondDelta));
    }
  }
  return area;
}`}var B=8,V=256,H=16777216,U=class{props;id;estimatedCommandNodeCount;chunkPlan;chunked;spatialContext;constructor(e){this.props=e,this.id=e.id??`spherical-polygon-contains`,this.spatialContext=S(this.id,e.spatialContext??E,D),e.hemisphereCenter&&n(e.hemisphereCenter,this.id,`hemisphereCenter`),m(e.positions,[`float32x3`],`${this.id} positions`);for(let[t,n]of Object.entries({ringOffsets:e.ringOffsets,polygonOffsets:e.polygonOffsets}))m(n,[`uint32`],`${this.id} ${t}`);this.chunkPlan=x(this.id,{queries:e.queries,polygonIndices:e.polygonIndices,contains:e.output.contains,status:e.output.status});for(let e of this.chunkPlan.chunks){m(e.views.queries,[`float32x3`],`${this.id} queries`);for(let t of[`polygonIndices`,`contains`,`status`])m(e.views[t],[`uint32`],`${this.id} ${t}`)}v(this.id,e.output),this.chunked=[e.queries,e.polygonIndices,...Object.values(e.output)].some(e=>p(e)),this.estimatedCommandNodeCount=this.chunked?3+this.chunkPlan.nonemptyChunkCount*2:3,h(this.id,this.estimatedCommandNodeCount),s(this.id,e.ringOffsets.length>=1&&e.polygonOffsets.length>=1,`ringOffsets and polygonOffsets must hold at least one entry`),s(this.id,e.queries.length===e.polygonIndices.length&&e.output.contains.length===e.queries.length&&e.output.status.length===e.queries.length,`polygonIndices, output.contains and output.status must hold one entry per query`),w(this.id,e.tolerance??1e-6,C,T),g(this.id,Object.values(e.output),[e.positions,e.ringOffsets,e.polygonOffsets,e.queries,e.polygonIndices])}getCommandNodes(e){let{props:n,id:i}=this;_(e,i,{positions:n.positions,ringOffsets:n.ringOffsets,polygonOffsets:n.polygonOffsets,queries:n.queries,polygonIndices:n.polygonIndices,...n.output}),this.chunked&&b(e,i,this.chunkPlan);let a=this.chunkPlan.chunks.reduce((e,t)=>Math.max(e,t.length),0),o=Math.max(n.ringOffsets.length-1,1);d(e.device,i,`ringCenters`,o*12,`reduce the packed ring count`),d(e.device,i,`ringFailures`,o*4,`reduce the packed ring count`),this.chunked&&d(e.device,i,`chunk results`,Math.max(a,1)*8,`reduce the query chunk size`),f(i,`storage bindings`,B,e.device.limits.maxStorageBuffersPerShaderStage);let s=this.chunkPlan.chunks.map(n=>t(i,n.length,V,e.device.limits.maxComputeWorkgroupsPerDimension)),p=l(n.tolerance??1e-6),m=n.ringOffsets.length-1,h=r(e,`${i}-ring-centers`,`float32x3`,Math.max(m,1)),g=r(e,`${i}-ring-failures`,`uint32`,Math.max(m,1)),v=`const POLYGON_TOLERANCE: f32 = ${p};
${u(`polygonPosition`,`positions`)}
${z(`polygonPosition`)}
fn polygonUnit(point: vec3f) -> bool { let squared = dot(point, point); return (bitcast<u32>(squared) & 0x7f800000u) != 0x7f800000u && abs(squared - 1.0) <= 1e-4; }
fn polygonEdgeNormal(first: vec3f, second: vec3f) -> vec3f {
  let firstDirection = normalize(first);
  let secondDirection = normalize(second);
  // Form a small difference before the cross product to retain tiny off-axis arcs.
  let difference = secondDirection - select(-firstDirection, firstDirection, dot(firstDirection, secondDirection) >= 0.0);
  return cross(firstDirection, difference);
}
fn polygonOnArc(first: vec3f, second: vec3f, point: vec3f, margin: f32) -> bool {
  let firstDirection = normalize(first);
  let secondDirection = normalize(second);
  let pointDirection = normalize(point);
  // Endpoint chord distance can be exactly zero while the incident plane residual
  // rounds above the angular band. Accept the finite endpoint caps first.
  if (min(distance(firstDirection, pointDirection), distance(secondDirection, pointDirection)) <= 2.0 * sin(margin * 0.5)) { return true; }
  let normal = normalize(polygonEdgeNormal(first, second));
  // The projection belongs to the finite minor arc only when both sides are
  // nonnegative. Expanding both side tests by margin aliases a short arc's antipode.
  let firstSide = dot(cross(firstDirection, pointDirection), normal);
  let secondSide = dot(cross(pointDirection, secondDirection), normal);
  if (firstSide >= 0.0 && secondSide >= 0.0) {
    return abs(dot(normal, pointDirection)) <= sin(margin);
  }
  return false;
}`,x=[c(e,{id:`${i}-ring-center`,operation:`GPUSphericalPolygonContains`,variant:`ring-center`,invocationCount:Math.max(m,1),bindings:[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`ringOffsets`,view:n.ringOffsets,type:`u32`,access:`read`},{name:`ringCenters`,view:h,type:`f32`,access:`read_write`},{name:`ringFailures`,view:g,type:`atomic<u32>`,access:`read_write`}],declarations:v,body:`if (index >= ${m}u) { return; }
let begin = ringOffsets[ringOffsetsOffset + index]; let end = ringOffsets[ringOffsetsOffset + index + 1u];
var failure = 0u; var center = vec3f(0.0);
if (begin > end || end > ${n.positions.length}u || end - begin < 3u) { failure = 1u; }
else {
  for (var vertex = begin; vertex < end; vertex++) { let value = polygonPosition(vertex); if (!polygonUnit(value)) { failure = 1u; } center += value; }
  // The supplied ring represents its smaller region; complement is explicit at polygon level.
  ${n.hemisphereCenter?`center = vec3f(${n.hemisphereCenter.join(`,`)});`:``}
  if (length(center) <= POLYGON_TOLERANCE) { failure = 1u; } else { center = normalize(center); }
}
// Local projected differences retain small off-axis ring area without O(1) cancellation.
var signedArea = 0.0;
if (failure == 0u) {
  signedArea = sphericalRingSignedArea(begin, end, center);
}
let clockwise = select(0u, 2u, signedArea < 0.0);
ringCenters[ringCentersOffset + index * 3u] = center.x; ringCenters[ringCentersOffset + index * 3u + 1u] = center.y; ringCenters[ringCentersOffset + index * 3u + 2u] = center.z;
// Bit 0: failure. Bit 1: clockwise about the pole.
atomicStore(&ringFailures[ringFailuresOffset + index], failure | clockwise);`}),c(e,{id:`${i}-ring-edges`,operation:`GPUSphericalPolygonContains`,variant:`ring-edges`,invocationCount:Math.max(n.positions.length,1),bindings:[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`ringOffsets`,view:n.ringOffsets,type:`u32`,access:`read`},{name:`ringCenters`,view:h,type:`f32`,access:`read`},{name:`ringFailures`,view:g,type:`atomic<u32>`,access:`read_write`}],declarations:v,body:`if (index >= ${n.positions.length}u || ${m}u == 0u) { return; }
// Locate the ring that owns this vertex by binary search over the ring offsets.
var low = 0u; var high = ${m}u;
for (var step = 0u; step < 32u && low + 1u < high; step++) {
  let middle = (low + high) / 2u;
  if (ringOffsets[ringOffsetsOffset + middle] <= index) { low = middle; } else { high = middle; }
}
let ring = low;
let begin = ringOffsets[ringOffsetsOffset + ring]; let end = ringOffsets[ringOffsetsOffset + ring + 1u];
if (index < begin || index >= end || (atomicLoad(&ringFailures[ringFailuresOffset + ring]) & 1u) != 0u) { return; }
let center = vec3f(ringCenters[ringCentersOffset + ring * 3u], ringCenters[ringCentersOffset + ring * 3u + 1u], ringCenters[ringCentersOffset + ring * 3u + 2u]);
let edge = index;
let next = select(edge + 1u, begin, edge + 1u == end);
let first = polygonPosition(edge); let second = polygonPosition(next);
let normal = polygonEdgeNormal(first, second);
var failure = 0u;
if (length(normal) <= POLYGON_TOLERANCE || dot(center, first) <= POLYGON_TOLERANCE) { failure = 1u; }
// Reject crossing/touching nonadjacent arcs instead of assigning an invalid ring a fill.
for (var other = begin; other < end && failure == 0u; other++) {
  let otherNext = select(other + 1u, begin, other + 1u == end);
  if (other == edge || other == next || otherNext == edge) { continue; }
  let third = polygonPosition(other); let fourth = polygonPosition(otherNext);
  let crossing = cross(normal, polygonEdgeNormal(third, fourth));
  if (length(crossing) > POLYGON_TOLERANCE * POLYGON_TOLERANCE) {
    let intersection = normalize(crossing);
    if ((polygonOnArc(first, second, intersection, POLYGON_TOLERANCE) && polygonOnArc(third, fourth, intersection, POLYGON_TOLERANCE)) || (polygonOnArc(first, second, -intersection, POLYGON_TOLERANCE) && polygonOnArc(third, fourth, -intersection, POLYGON_TOLERANCE))) { failure = 1u; }
  } else if (polygonOnArc(first, second, third, POLYGON_TOLERANCE) || polygonOnArc(first, second, fourth, POLYGON_TOLERANCE)) { failure = 1u; }
}
// Bit 1 holds the ring orientation; only bit 0 marks a failure.
if (failure != 0u) { atomicOr(&ringFailures[ringFailuresOffset + ring], 1u); }`})];if(!this.chunked)return[...x,c(e,this.getQueryKernelProps(n,g,v))];let{slots:S,nodes:C}=y(e,{id:`${i}-chunks`,plan:this.chunkPlan}),w=r(e,`${i}-chunk-results`,`uint32x2`,a),T=[];for(let e of this.chunkPlan.chunks){if(e.length===0)continue;let t={...n,queries:e.views.queries,polygonIndices:e.views.polygonIndices,output:{contains:e.views.contains,status:e.views.status}},r=this.getQueryKernelProps(t,g,v,w);T.push(this.createChunkQueryNode(`${i}-query-${e.chunkIndex}`,S[e.chunkIndex],s[e.chunkIndex],r,{queries:3,polygonIndices:1,results:2})),T.push(this.createChunkQueryNode(`${i}-scatter-${e.chunkIndex}`,S[e.chunkIndex],s[e.chunkIndex],{id:`${i}-scatter`,operation:`GPUSphericalPolygonContains`,variant:`scatter`,invocationCount:e.length,bindings:[{name:`results`,view:w,type:`u32`,access:`read`},{name:`contains`,view:t.output.contains,type:`u32`,access:`read_write`},{name:`status`,view:t.output.status,type:`u32`,access:`read_write`}],body:`contains[containsOffset + index] = results[resultsOffset + index * 2u];
status[statusOffset + index] = results[resultsOffset + index * 2u + 1u];`},{results:2,contains:1,status:1}))}return[...x,...C,...T]}createChunkQueryNode(t,n,r,s,c){let l=`${s.bindings.map((e,t)=>`@group(0) @binding(${t}) var<storage, ${e.access}> ${e.name}: array<${e.type}>;\n`+(e.name in c?`var<private> ${e.name}Offset: u32;`:`const ${e.name}Offset: u32 = ${i(e.view)}u;`)).join(`
`)}
@group(0) @binding(${s.bindings.length}) var<storage, read> chunkParameters: array<u32>;
${s.declarations??``}
@compute @workgroup_size(${V})
fn main(@builtin(workgroup_id) workgroupId: vec3<u32>,
  @builtin(num_workgroups) workgroupCount: vec3<u32>,
  @builtin(local_invocation_index) localInvocationIndex: u32) {
  let workgroupIndex = (workgroupId.z * workgroupCount.y + workgroupId.y) * workgroupCount.x + workgroupId.x;
  if (workgroupIndex >= ${H}u) { return; }
  let index = workgroupIndex * ${V}u + localInvocationIndex;
  if (index >= chunkParameters[1]) { return; }
  ${Object.entries(c).map(([e,t])=>`${e}Offset = arrayLength(&${e}) - chunkParameters[1] * ${t}u;`).join(`
  `)}
  ${s.body}
}`;return o({id:t,workload:{operation:s.operation,...s.variant?{variant:s.variant}:{},commandCount:1,maximumInvocationCount:s.invocationCount,maximumWorkgroupCount:r.x*r.y*r.z},resources:[...s.bindings.map(e=>({buffer:e.view,usage:e.access===`read`?`storage-read`:`storage-read-write`})),{buffer:n,usage:`storage-read`}],compile:({device:t})=>{let i=new e(t,{id:s.id,source:l,shaderLayout:{bindings:[...s.bindings.map((e,t)=>({name:e.name,group:0,location:t,type:e.access===`read`?`read-only-storage`:`storage`})),{name:`chunkParameters`,group:0,location:s.bindings.length,type:`read-only-storage`}]}});return{encode:({computePass:e,getBuffer:t})=>i.dispatch(e,{bindings:Object.fromEntries([...s.bindings.map(e=>[e.name,a(e.view,t)]),[`chunkParameters`,a(n,t)]]),...r}),destroy:()=>i.destroy()}}})}getQueryKernelProps(e,t,n,r){let{id:i}=this;return{id:i,operation:`GPUSphericalPolygonContains`,variant:`${e.boundary??`closed`}-${!!e.complement}`,invocationCount:e.queries.length,bindings:[{name:`positions`,view:e.positions,type:`f32`,access:`read`},{name:`ringOffsets`,view:e.ringOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:e.polygonOffsets,type:`u32`,access:`read`},{name:`queries`,view:e.queries,type:`f32`,access:`read`},{name:`polygonIndices`,view:e.polygonIndices,type:`u32`,access:`read`},...r?[{name:`results`,view:r,type:`u32`,access:`read_write`}]:[{name:`contains`,view:e.output.contains,type:`u32`,access:`read_write`},{name:`status`,view:e.output.status,type:`u32`,access:`read_write`}],{name:`ringFailures`,view:t,type:`u32`,access:`read`}],declarations:n,body:`let queryOffset = queriesOffset + index * 3u;
let queryPoint = vec3f(queries[queryOffset], queries[queryOffset + 1u], queries[queryOffset + 2u]);
var point = queryPoint;
let polygon = polygonIndices[polygonIndicesOffset + index];
var failure = 0u; var inside = false; var boundary = false;
if (!polygonUnit(point) || polygon >= ${e.polygonOffsets.length-1}u) { failure = 1u; }
if (failure == 0u) {
  point = normalize(point);
  let firstRing = polygonOffsets[polygonOffsetsOffset + polygon]; let lastRing = polygonOffsets[polygonOffsetsOffset + polygon + 1u];
  if (firstRing > lastRing || lastRing >= ${e.ringOffsets.length}u) { failure = 1u; }
  for (var ring = firstRing; ring < lastRing && failure == 0u; ring++) {
    // Ring validity (range, unit vectors, hemisphere, arc crossings) is precomputed per ring.
    // Bit 0: the ring failed validation. Bit 1: the ring is clockwise about its pole.
    let ringFlags = ringFailures[ringFailuresOffset + ring];
    if ((ringFlags & 1u) != 0u) { failure = 1u; break; }
    let begin = ringOffsets[ringOffsetsOffset + ring]; let end = ringOffsets[ringOffsetsOffset + ring + 1u];
    var winding = 0.0; var ringBoundary = false;
    for (var edge = begin; edge < end; edge++) {
      let next = select(edge + 1u, begin, edge + 1u == end);
      let first = polygonPosition(edge); let second = polygonPosition(next);
      // Boundary directions must be normalized once, just like the packed endpoints.
      ringBoundary = ringBoundary || polygonOnArc(first, second, queryPoint, POLYGON_TOLERANCE);
      // Use small differences near either the query or its antipode before tangent projection.
      // Direct dot(first,second)-dot(point,first)*dot(point,second) loses tiny off-axis angles.
      let firstDifference = first - select(-point, point, dot(point, first) >= 0.0);
      let secondDifference = second - select(-point, point, dot(point, second) >= 0.0);
      let firstTangent = cross(point, firstDifference); let secondTangent = cross(point, secondDifference);
      let numerator = dot(point, cross(firstTangent, secondTangent)); let denominator = dot(firstTangent, secondTangent);
      // Only the zero tangent pair has no angle; a fixed cutoff drops valid tiny rings.
      if (abs(numerator) + abs(denominator) > 0.0) { winding += atan2(numerator, denominator); }
    }
    // A counterclockwise ring winds 2 pi around its region (and -2 pi around the antipodal mirror
    // image of it); a clockwise ring the opposite, so its winding is negated first.
    let orientedWinding = select(winding, -winding, (ringFlags & 2u) != 0u);
    let ringInside = orientedWinding > 3.141592653589793;
    if (ring == firstRing) { inside = ringInside; } else { inside = inside && !ringInside; }
    boundary = boundary || ringBoundary;
  }
}
var accepted = ${e.complement?`!inside`:`inside`};
if (boundary && failure == 0u) { failure = 2u; accepted = ${e.boundary!==`open`}; }
${r?`results[resultsOffset + index * 2u]`:`contains[containsOffset + index]`} = select(0u, 1u, accepted && failure != 1u);
${r?`results[resultsOffset + index * 2u + 1u]`:`status[statusOffset + index]`} = failure;`}}},W=12,G=j(R,`exclusionLongitude`),K=j(R,`size`),q=k({parameters:R,geographicWindow:I,caption:`GOES lightning detections inside Lake Michigan, excluding an adjustable survey zone. The mapped exterior omits islands.`,createInputs:()=>{let e=O({width:16,height:10},4096),[t,n,r,i]=I,a=[];for(let o=0;o<e.count;o++){let s=e.positions[o*2]-99,c=e.positions[o*2+1]+36;s>=t&&s<=r&&c>=n&&c<=i&&a.push([s,c])}return{queries:a,shore:P(`Lake Michigan`)}},build(e,{queries:t,shore:n},r){let i=n.length+W,a=e.allocate(`positions`,`float32x3`,i),o=e.allocate(`exclusion-outline`,`float32x4`,W),s=e.upload(`shore-outline`,`float32x4`,N([n])),c=e.allocate(`contains`,`uint32`,t.length);return e.graph.add(new U({positions:a.view,ringOffsets:e.upload(`ring-offsets`,`uint32`,Uint32Array.of(0,n.length,i)).view,polygonOffsets:e.upload(`polygon-offsets`,`uint32`,Uint32Array.of(0,2)).view,queries:e.upload(`queries-xyz`,`float32x3`,M([t])).view,polygonIndices:e.upload(`polygon-indices`,`uint32`,new Uint32Array(t.length)).view,complement:r.complement===1,output:{contains:c.view,status:e.allocate(`status`,`uint32`,t.length).view}})),{outputs:{contains:c,exclusionOutline:o,shoreOutline:s,queries:e.upload(`queries`,`float32x2`,Float32Array.from(t.flat()))},update:e=>{let t=F(e.exclusionLongitude,e.size,e.holeSize,W),r=[n,t];a.write(M(r)),o.write(N([t]))}}},rebuildOn:[`complement`],interaction:{kind:`place`,hint:`place the exclusion`,rest:({toUnit:e})=>e([G.default,K.default]),resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=A(G,e.x),o=A(K,e.y),s=i(n.contains),c=0;if(s)for(let e of s)c+=+(e>0);return{values:{exclusionLongitude:a,size:o},glyphs:[{shape:`crosshair`,at:[a,o],size:6}],readout:`hole ${L(a,o)} · ${r.holeSize} km · ${s?c:`…`} inside`}}},draw:({outputs:e,theme:t})=>[{layer:`lines`,context:!0,segments:e.shoreOutline,radius:1.7,color:[...t.ink,.85]},{layer:`dots`,positions:e.queries,values:e.contains,radius:5},{layer:`lines`,context:!0,segments:e.exclusionOutline,radius:4.2,color:[.98,.53,.22,1]}]});export{q as default};