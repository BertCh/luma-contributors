import{t as e}from"./spatial-statistics-collective-node-CzcacNSu.js";import{i as t}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as n}from"./spatial-statistics-bindings-Du05cp3H.js";import{c as r,d as i,n as a,v as o}from"./construction-snapshot-DoJVhTks.js";import{r as s,s as c,t as l}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as u,_ as d,g as f,j as p,u as m,w as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as g}from"./status-MPS6789t.js";import{b as _,n as v,y}from"./spatial-context-DmS4L1rK.js";import{n as b,r as x}from"./lon-lat-ring-wgsl-Dipgc8Pt.js";import{p as S}from"./wgsl-common-BKrfDSni.js";import{n as C}from"./exact-orientation-wgsl-Dp1z44NC.js";var w={selectedCount:0,valueCount:1,sum:2,mean:3,minimum:4,maximum:5,histogramOutsideCount:6,flags:7,histogram:8},T={selectionTruncated:1,regionTruncated:2,candidatesTruncated:4},E=Object.freeze({edgeModels:v,coordinateSpaces:Object.freeze([`planar`,`longitude-latitude`]),metrics:Object.freeze([`none`,`native`])}),D=Object.freeze({...E,measure:`distance`});function O(e,t,n){let r=_(e,t,n===`radius`?D:E);if(n===`radius`&&r.coordinateSpace===`longitude-latitude`)throw Error(`${e} radius regions need planar coordinates`);return r}function k(e,t,n,r){if(t!==void 0&&(r.kind===`pick-region`||r.kind===`mask`||`screenTransform`in r&&r.screenTransform!==void 0))throw Error(`${e} regionSpatialContext needs a region in position coordinates`);y(e,`region`,t,n,E.edgeModels)}function A(e){let t;switch(e.kind){case`rectangle`:t={...a(e,[`bounds`,`screenTransform`]),kind:`rectangle`};break;case`polygon`:t={...a(e,[`vertices`,`vertexCount`,`screenTransform`]),kind:`polygon`};break;case`radius`:t={...a(e,[`circle`]),kind:`radius`};break;case`mask`:{let n=a(e,[`mask`,`summary`,`status`]);t={...n,kind:`mask`,...n.status?{status:a(n.status,[`overflow`])}:{}};break}case`pick-region`:t={...a(e,[`picks`,`batchIndex`]),kind:`pick-region`}}return Object.freeze(t)}function j(e){let t=a(e,[`mask`,`status`]);return Object.freeze({...t,status:a(t.status,[`overflow`,`antimeridianUncertainCount`,`poleUncertainCount`])})}function M(e){let t=a(e,[`summary`,`mask`,`selectedRows`,`drawInstanceCount`,`status`]),n=t.selectedRows&&a(t.selectedRows,[`ids`,`status`]);return Object.freeze({...t,...t.status?{status:a(t.status,[`overflow`,`candidateOverflow`,`antimeridianUncertainCount`,`poleUncertainCount`])}:{},...n?{selectedRows:Object.freeze({...n,status:a(n.status,[`count`,`requiredCount`,`overflow`,`candidateOverflow`])})}:{}})}function N(e,t){t.kind===`rectangle`?(p(t.bounds,[`float32`],`${e} bounds`),d(e,`bounds.length`,t.bounds.length,4,4)):(p(t.vertices,[`float32x2`],`${e} vertices`),d(e,`vertices.length`,t.vertices.length,3,2**53-1),o(t.vertexCount,`${e} vertexCount`),d(e,`vertexCount.length`,t.vertexCount.length,1,2**53-1)),t.screenTransform&&(p(t.screenTransform,[`float32`],`${e} screenTransform`),d(e,`screenTransform.length`,t.screenTransform.length,20,20))}var P=S,F=[`id`,`spatialContext`,`regionSpatialContext`,`positions`,`region`,`output`],I=class{id;props;spatialContext;constructor(e){let n=a(e,F),i=Object.freeze({...n,...n.spatialContext?{spatialContext:r(n.spatialContext)}:{},...n.regionSpatialContext?{regionSpatialContext:r(n.regionSpatialContext)}:{},region:A(n.region),output:j(n.output)});this.id=i.id??`region-mask`,this.props=i,this.spatialContext=O(this.id,i.spatialContext,i.region.kind),k(this.id,i.regionSpatialContext,this.spatialContext,i.region);let{id:s}=this,{positions:c,region:l,output:u}=i;for(let e of m(c))p(e,[`float32x2`],`${s} positions`);if(o(u.mask,`${s} output.mask`),u.mask.length!==c.length)throw Error(`${s} output.mask length must equal positions length`);if(g(`${s} output.status`,u.status),!u.status.overflow)throw Error(`${s} output.status.overflow is required`);if(N(s,l),t(s,{mask:u.mask,...u.status}),h(s,[u.mask,u.status.overflow,u.status.antimeridianUncertainCount,u.status.poleUncertainCount],L(i)),u.mask.buffer===u.status.overflow.buffer)throw Error(`${s} output.mask and overflow must use separate buffers`)}getCommandNodes(t){n(t,this.id,this.props,{});let{id:r,props:i}=this,{positions:a,region:o}=i,s=i.output.mask,{overflow:l}=i.output.status;u(r,t,[s,l,i.output.status.antimeridianUncertainCount,i.output.status.poleUncertainCount,...L(i)]);let d=o.kind===`polygon`,p=o.kind===`rectangle`?o.bounds:o.vertices,h=o.kind===`polygon`?o.vertices.length:0,g=R(t,r,`GPURegionMask`,this.spatialContext,o,i.output.status),_=[{name:`overflow`,view:l,type:`u32`,access:`read_write`}];o.kind===`polygon`&&_.push({name:`vertexCount`,view:o.vertexCount,type:`u32`,access:`read`}),g.push(c(t,{id:`${r}-overflow`,operation:`GPURegionMask`,variant:`overflow`,bindings:_,invocationCount:1,body:d?`overflow[overflowOffset] = select(0u, 1u, vertexCount[vertexCountOffset] > ${h}u);`:`overflow[overflowOffset] = 0u;`}));let v=o.screenTransform?`
struct RegionPoint { position: vec2f, valid: bool }
fn toRegionSpace(world: vec2f) -> RegionPoint {
  let t = screenTransformOffset;
  let column0 = vec4f(screenTransform[t], screenTransform[t + 1u], screenTransform[t + 2u], screenTransform[t + 3u]);
  let column1 = vec4f(screenTransform[t + 4u], screenTransform[t + 5u], screenTransform[t + 6u], screenTransform[t + 7u]);
  let column3 = vec4f(screenTransform[t + 12u], screenTransform[t + 13u], screenTransform[t + 14u], screenTransform[t + 15u]);
  let clip = column0 * world.x + column1 * world.y + column3;
  if (!(clip.w > 0.0)) { return RegionPoint(vec2f(0.0), false); }
  let ndc = clip.xy / clip.w;
  let pixel = vec2f(
    (ndc.x * 0.5 + 0.5) * screenTransform[t + 16u],
    (0.5 - ndc.y * 0.5) * screenTransform[t + 17u]
  );
  return RegionPoint(pixel, isFiniteValue(pixel.x) && isFiniteValue(pixel.y));
}`:`
struct RegionPoint { position: vec2f, valid: bool }
fn toRegionSpace(world: vec2f) -> RegionPoint { return RegionPoint(world, true); }`,y=d?`
fn readVertex(vertexIndex: u32) -> vec2f {
  return vec2f(shape[shapeOffset + vertexIndex * 2u], shape[shapeOffset + vertexIndex * 2u + 1u]);
}
${C}
// Inclusive even-odd test, the boundary rule of the rectangle region and of published
// GPUPointSpatialQuery: a point on an edge or a vertex is inside. Elsewhere it is the crossing
// test (PNPOLY, half-open in y) with an exact side test: an edge that straddles the point's y is
// crossed when the point lies strictly left of the upward edge (right of a downward one), decided
// by the sign of the exact orientation rather than an f32 crossing x. A point is on an edge when
// it is inside the edge's bounding box and the exact orientation is zero. Edges whose sign cannot
// be certified count no crossing and no boundary.
fn isInsideRegion(point: vec2f) -> bool {
  let activeCount = min(vertexCount[vertexCountOffset], ${h}u);
  if (activeCount < 3u) { return false; }
  var inside = false;
  var previous = readVertex(activeCount - 1u);
  for (var vertexIndex = 0u; vertexIndex < activeCount; vertexIndex++) {
    let current = readVertex(vertexIndex);
    let straddles = (current.y > point.y) != (previous.y > point.y);
    let inBox = all(point >= min(previous, current)) && all(point <= max(previous, current));
    if (straddles || inBox) {
      let sign = orientSign(previous, current, point);
      if (inBox && sign == 0) { return true; }
      if (straddles && sign != 2 && sign != 0 && (sign > 0) == (current.y > previous.y)) { inside = !inside; }
    }
    previous = current;
  }
  return inside;
}`:`
// Inclusive bounds; invalid bounds (non-finite or min > max) select nothing.
fn isInsideRegion(point: vec2f) -> bool {
  let minimum = vec2f(shape[shapeOffset], shape[shapeOffset + 1u]);
  let maximum = vec2f(shape[shapeOffset + 2u], shape[shapeOffset + 3u]);
  let validBounds = isFiniteValue(minimum.x) && isFiniteValue(minimum.y) &&
    isFiniteValue(maximum.x) && isFiniteValue(maximum.y) && all(minimum <= maximum);
  return validBounds && all(point >= minimum) && all(point <= maximum);
}`,b=f(a),x=0;for(let[n,i]of m(a).entries()){if(i.length>0){let a=[{name:`positions`,view:i,type:`f32`,access:`read`},{name:`shape`,view:p,type:`f32`,access:`read`},{name:`outputMask`,view:s,type:`u32`,access:`read_write`}];o.kind===`polygon`&&a.push({name:`vertexCount`,view:o.vertexCount,type:`u32`,access:`read`}),o.screenTransform&&a.push({name:`screenTransform`,view:o.screenTransform,type:`f32`,access:`read`}),g.push(e(t,{id:b?`${r}-chunk-${n}`:r,operation:`GPURegionMask`,variant:`${o.kind}${o.screenTransform?`-screen`:``}`,bindings:a,invocationCount:i.length,parameterValues:[x],declarations:`
${P}
${v}
${y}`,body:`if (index >= INVOCATION_COUNT) { return; }
  let ROW_START = getChunkParameter(36u);
  let world = vec2f(positions[positionsOffset + index * 2u], positions[positionsOffset + index * 2u + 1u]);
  var selected = false;
  if (isFiniteValue(world.x) && isFiniteValue(world.y)) {
    let regionPoint = toRegionSpace(world);
    selected = regionPoint.valid && isInsideRegion(regionPoint.position);
  }
  outputMask[outputMaskOffset + ROW_START + index] = select(0u, 1u, selected);`}))}x+=i.length}return g}};function L(e){let{region:t}=e;return[e.positions,...t.kind===`rectangle`?[t.bounds]:[t.vertices,t.vertexCount],...t.screenTransform?[t.screenTransform]:[]]}function R(e,t,n,r,a,o){if(r.coordinateSpace!==`longitude-latitude`||a.kind!==`polygon`||a.screenTransform||!o||!x(o))return[];let c=[];for(let r of[`antimeridianUncertainCount`,`poleUncertainCount`]){let i=o[r];i&&c.push(l(e,{id:`${t}-clear-${r}`,operation:n,view:i,type:`u32`,value:`0u`,componentCount:1}))}let u=i(e,`${t}-lasso-ring-offsets`,`uint32`,2),d=e.createDataView(u.buffer,{format:`uint32`,length:1}),f=e.createDataView(u.buffer,{format:`uint32`,length:1,byteOffset:4});c.push(l(e,{id:`${t}-lasso-ring-start`,operation:n,view:d,type:`u32`,value:`0u`,componentCount:1}));let p=e.createDataView(a.vertices.buffer,{format:`uint32`,length:a.vertices.length,byteOffset:a.vertices.byteOffset});return c.push(s(e,{id:`${t}-lasso-ring-end`,operation:n,requiredCount:a.vertexCount,output:{ids:p,status:{count:f,overflow:i(e,`${t}-lasso-check-overflow`,`uint32`,1)}}})),c.push(b(e,{id:`${t}-lon-lat-polygon-check-0`,operation:n,positions:a.vertices,ringOffsets:u,status:o})),c}export{A as a,w as c,N as i,O as l,P as n,M as o,R as r,T as s,I as t,k as u};