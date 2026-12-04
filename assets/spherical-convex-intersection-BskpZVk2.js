import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{s as t}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as n,_ as r,j as i,w as a}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as o}from"./construction-snapshot-DoJVhTks.js";import{b as s}from"./spatial-context-DmS4L1rK.js";import{l as c}from"./wgsl-common-BKrfDSni.js";import{a as l,i as u}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as d,c as f,i as p,n as m,s as h}from"./spherical-limits-D3n_fm7G.js";import{t as g}from"./spherical-convex-validation-wgsl-BQ3OmlR8.js";import{n as _}from"./define-run-CmSjKmXo.js";import{d as v,s as y}from"./pointer-overlay-BrluZLp7.js";import{i as b,m as x}from"./kernels-dkC2Ti97.js";import{i as S}from"./polygons--0zAAHu9.js";import{a as C,i as w,n as T,o as E,r as D}from"./spherical-surveys-Vp2aL65w.js";import{yg as O}from"./entry-preview-BpX85BBF.js";var k=class{id;spatialContext;props;constructor(t){let n=o(t,[`id`,`spatialContext`,`firstPositions`,`secondPositions`,`firstOffsets`,`secondOffsets`,`capacity`,`tolerance`,`output`]),c=o(n.output,[`positions`,`counts`,`status`,`measures`]);this.id=n.id??`spherical-convex-intersection`,this.spatialContext=s(this.id,n.spatialContext??m,h);let l=Object.freeze({...n,...n.spatialContext?{spatialContext:this.spatialContext}:{},output:c});this.props=l;for(let e of[l.firstPositions,l.secondPositions,l.output.positions])i(e,[`float32x3`],this.id);for(let e of[l.firstOffsets,l.secondOffsets,l.output.status])i(e,[`uint32`],this.id);i(l.output.counts,[`uint32x2`],this.id),l.output.measures&&(i(l.output.measures,[`float32x4`],this.id),e(this.id,l.output.measures.length===l.firstOffsets.length-1,`output.measures must hold one entry per row`));let g=l.firstOffsets.length-1;e(this.id,g>=0&&l.secondOffsets.length===g+1,`firstOffsets and secondOffsets must describe the same number of rows`),r(this.id,`capacity`,l.capacity,1,64),e(this.id,l.output.positions.length===g*l.capacity&&l.output.counts.length===g&&l.output.status.length===g,`output.positions must hold rows times capacity entries, and output.counts and output.status one entry per row`),f(this.id,l.tolerance??1e-6,d,p),a(this.id,Object.values(l.output),[l.firstPositions,l.secondPositions,l.firstOffsets,l.secondOffsets]),u(this.id,l.output)}getCommandNodes(e){let{props:r,id:i}=this;return l(e,i,{firstPositions:r.firstPositions,secondPositions:r.secondPositions,firstOffsets:r.firstOffsets,secondOffsets:r.secondOffsets,...r.output}),n(i,e,[r.firstPositions,r.secondPositions,r.firstOffsets,r.secondOffsets,...Object.values(r.output)]),[t(e,{id:i,operation:`GPUSphericalConvexIntersection`,variant:`closed-hemisphere-convex`,invocationCount:r.firstOffsets.length-1,bindings:[{name:`firstPositions`,view:r.firstPositions,type:`f32`,access:`read`},{name:`secondPositions`,view:r.secondPositions,type:`f32`,access:`read`},{name:`firstOffsets`,view:r.firstOffsets,type:`u32`,access:`read`},{name:`secondOffsets`,view:r.secondOffsets,type:`u32`,access:`read`},{name:`output`,view:r.output.positions,type:`f32`,access:`read_write`},{name:`counts`,view:r.output.counts,type:`u32`,access:`read_write`},{name:`status`,view:r.output.status,type:`u32`,access:`read_write`},...r.output.measures?[{name:`measures`,view:r.output.measures,type:`f32`,access:`read_write`}]:[]],declarations:`const SPHERICAL_TOLERANCE: f32 = ${r.tolerance??1e-6};
${c}
fn spherePosition(second: bool, row: u32) -> vec3f {
  if (second) { let offset = secondPositionsOffset + row * 3u; return vec3f(secondPositions[offset], secondPositions[offset + 1u], secondPositions[offset + 2u]); }
  let offset = firstPositionsOffset + row * 3u; return vec3f(firstPositions[offset], firstPositions[offset + 1u], firstPositions[offset + 2u]);
}
fn sphereContains(second: bool, begin: u32, end: u32, point: vec3f) -> bool {
  for (var edge = begin; edge < end; edge++) {
    let next = select(edge + 1u, begin, edge + 1u == end);
    let normal = normalize(cross(spherePosition(second, edge), spherePosition(second, next)));
    if (dot(normal, point) < -SPHERICAL_TOLERANCE) { return false; }
  }
  return true;
}
${g}
fn sphereTriangleArea(first: vec3f, second: vec3f, third: vec3f) -> f32 {
  return 2.0 * atan2(abs(dot(first, cross(second - first, third - first))), 1.0 + dot(first, second) + dot(second, third) + dot(third, first));
}
fn spherePolygonArea(second: bool, begin: u32, end: u32) -> f32 {
  var area = 0.0;
  for (var vertex = begin + 1u; vertex + 1u < end; vertex++) { area += sphereTriangleArea(spherePosition(second, begin), spherePosition(second, vertex), spherePosition(second, vertex + 1u)); }
  return area;
}
fn sphereOnArc(first: vec3f, second: vec3f, point: vec3f) -> bool {
  let normal = normalize(cross(first, second));
  return dot(cross(first, point), normal) >= -SPHERICAL_TOLERANCE && dot(cross(point, second), normal) >= -SPHERICAL_TOLERANCE;
}
fn sphereAppend(candidates: ptr<function, array<vec3f, 64>>, count: ptr<function, u32>, point: vec3f) {
  for (var previous = 0u; previous < min(*count, 64u); previous++) { if (length((*candidates)[previous] - point) <= SPHERICAL_TOLERANCE * 4.0) { return; } }
  if (*count < 64u) { (*candidates)[*count] = point; }
  *count += 1u;
}`,body:`let firstBegin = firstOffsets[firstOffsetsOffset + index]; let firstEnd = firstOffsets[firstOffsetsOffset + index + 1u];
let secondBegin = secondOffsets[secondOffsetsOffset + index]; let secondEnd = secondOffsets[secondOffsetsOffset + index + 1u];
var failure = 0u; var count = 0u; var candidates: array<vec3f, 64>;
if (!sphereValid(false, firstBegin, firstEnd, ${r.firstPositions.length}u) || !sphereValid(true, secondBegin, secondEnd, ${r.secondPositions.length}u)) { failure = 1u; }
if (failure == 0u) {
  for (var vertex = firstBegin; vertex < firstEnd; vertex++) { let point = spherePosition(false, vertex); if (sphereContains(true, secondBegin, secondEnd, point)) { sphereAppend(&candidates, &count, point); } }
  for (var vertex = secondBegin; vertex < secondEnd; vertex++) { let point = spherePosition(true, vertex); if (sphereContains(false, firstBegin, firstEnd, point)) { sphereAppend(&candidates, &count, point); } }
  for (var firstEdge = firstBegin; firstEdge < firstEnd; firstEdge++) {
    let firstStart = spherePosition(false, firstEdge); let firstStop = spherePosition(false, select(firstEdge + 1u, firstBegin, firstEdge + 1u == firstEnd));
    let firstNormal = normalize(cross(firstStart, firstStop));
    for (var secondEdge = secondBegin; secondEdge < secondEnd; secondEdge++) {
      let secondStart = spherePosition(true, secondEdge); let secondStop = spherePosition(true, select(secondEdge + 1u, secondBegin, secondEdge + 1u == secondEnd));
      let secondNormal = normalize(cross(secondStart, secondStop));
      let crossing = cross(firstNormal, secondNormal); let magnitude = length(crossing);
      // Coincident planes are handled by contained endpoints. Near-parallel distinct planes are uncertain.
      if (magnitude <= SPHERICAL_TOLERANCE) {
        if (abs(dot(firstNormal, secondStart)) > SPHERICAL_TOLERANCE) { failure |= 4u; }
        continue;
      }
      for (var side = 0u; side < 2u; side++) {
        let point = crossing / magnitude * select(1.0, -1.0, side == 1u);
        if (sphereOnArc(firstStart, firstStop, point) && sphereOnArc(secondStart, secondStop, point) && sphereContains(false, firstBegin, firstEnd, point) && sphereContains(true, secondBegin, secondEnd, point)) { sphereAppend(&candidates, &count, point); }
      }
    }
  }
}
if (count > 64u) { failure |= 4u; }
if (count > ${r.capacity}u) { failure |= 2u; }
var center = vec3f(0.0);
for (var vertex = 0u; vertex < min(count, 64u); vertex++) { center += candidates[vertex]; }
if (count > 2u && length(center) > SPHERICAL_TOLERANCE) {
  center = normalize(center);
  let tangent = normalize(candidates[0] - center * dot(center, candidates[0]));
  let bitangent = cross(center, tangent);
  for (var vertex = 1u; vertex < min(count, 64u); vertex++) {
    let point = candidates[vertex]; let angle = guardedAtan2(dot(point, bitangent), dot(point, tangent)); var insertion = vertex;
    while (insertion > 0u) {
      let previous = candidates[insertion - 1u];
      if (guardedAtan2(dot(previous, bitangent), dot(previous, tangent)) <= angle) { break; }
      candidates[insertion] = previous; insertion -= 1u;
    }
    candidates[insertion] = point;
  }
}
let written = select(min(count, ${r.capacity}u), 0u, (failure & 5u) != 0u);
for (var slot = 0u; slot < ${r.capacity}u; slot++) {
  var point = vec3f(0.0); if (slot < written) { point = candidates[slot]; }
  let offset = outputOffset + (index * ${r.capacity}u + slot) * 3u;
  output[offset] = point.x; output[offset + 1u] = point.y; output[offset + 2u] = point.z;
}
counts[countsOffset + index * 2u] = written; counts[countsOffset + index * 2u + 1u] = count;
status[statusOffset + index] = failure;
${r.output.measures?`var intersectionArea = 0.0; var sourceFraction = 0.0; var targetFraction = 0.0; var unionArea = 0.0;
if (failure == 0u) {
  for (var vertex = 1u; vertex + 1u < count; vertex++) { intersectionArea += sphereTriangleArea(candidates[0], candidates[vertex], candidates[vertex + 1u]); }
  let firstArea = spherePolygonArea(false, firstBegin, firstEnd); let secondArea = spherePolygonArea(true, secondBegin, secondEnd);
  sourceFraction = intersectionArea / firstArea; targetFraction = intersectionArea / secondArea; unionArea = firstArea + secondArea - intersectionArea;
} else { intersectionArea = bitcast<f32>(0x7fc00000u | (index & 0u)); sourceFraction = intersectionArea; targetFraction = intersectionArea; unionArea = intersectionArea; }
measures[measuresOffset + index * 4u] = intersectionArea; measures[measuresOffset + index * 4u + 1u] = sourceFraction; measures[measuresOffset + index * 4u + 2u] = targetFraction; measures[measuresOffset + index * 4u + 3u] = unionArea;`:``}`})]}},A=32,j=y(O,`separation`),M=y(O,`surveyLatitude`),N=_({parameters:O,geographicWindow:T,caption:`A modeled survey footprint intersects the convex envelope of Lake Superior. The mapped shoreline provides context.`,createInputs:()=>{let e=w(`Lake Superior`);return{shore:e,hull:D(e)}},build(e,{shore:t,hull:n},r){let i=r.sides,a=e.allocate(`second-positions`,`float32x3`,i),o=e.allocate(`intersection`,`float32x3`,A),s=e.allocate(`counts`,`uint32x2`,1);e.graph.add(new k({firstPositions:e.upload(`hull`,`float32x3`,S([n])).view,secondPositions:a.view,firstOffsets:e.upload(`first-offsets`,`uint32`,Uint32Array.of(0,n.length)).view,secondOffsets:e.upload(`second-offsets`,`uint32`,Uint32Array.of(0,i)).view,capacity:A,output:{positions:o.view,counts:s.view,status:e.allocate(`status`,`uint32`,1).view}}));let c=x(e,`intersection`,o),l=e.allocate(`survey-outline`,`float32x4`,i);return{outputs:{shore:e.upload(`shore`,`float32x4`,C([t])),hull:e.upload(`hull-outline`,`float32x4`,C([n])),outline:l,counts:s,ring:b(e,`intersection`,c,s,A)},update:e=>{let t=E(e.separation,e.surveyLatitude,130,i,e.rotation);a.write(S([t])),l.write(C([t]))}}},rebuildOn:[`sides`],interaction:{kind:`drag`,hint:`drag the footprint`,rest:({toUnit:e})=>e([j.default,M.default]),resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=v(j,e.x),o=v(M,e.y),s=i(n.counts);return{values:{separation:a,surveyLatitude:o},glyphs:[{shape:`crosshair`,at:[a,o]}],readout:`intersection ${s?s[0]:`…`} vertices`}}},draw:({outputs:e,theme:t})=>[{layer:`lines`,context:!0,segments:e.shore,radius:1.3,color:[...t.muted,.9]},{layer:`lines`,context:!0,segments:e.hull,radius:1.2,color:[.45,.65,1,.85]},{layer:`lines`,context:!0,segments:e.outline,radius:1.2,color:[1,.6,.35,.85]},{layer:`lines`,segments:e.ring,radius:3,color:[...t.ink,1]}]});export{N as default};