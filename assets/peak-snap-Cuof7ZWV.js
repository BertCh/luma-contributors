import{d as e}from"./construction-snapshot-DoJVhTks.js";import{n as t,r as n}from"./vertical-datum-CNu7jLiK.js";import{s as r,t as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as a,O as o,f as s,j as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as l,f as u,r as d,u as f}from"./raster-grid-004g_EJ0.js";import{d as p,f as m,i as h,l as g,m as _,n as v,p as y,r as b,v as x}from"./raster-band-utils-CSuUYOxG.js";import{a as S,i as C,n as w,o as T,r as E}from"./terrain-features-utils-DHZL_bKw.js";import{a as D}from"./raster-grid-metadata-DO6MhI3g.js";import{n as O}from"./define-run-CmSjKmXo.js";import{t as k}from"./pixel-to-world-DVWuc-or.js";import{a as A,c as j,d as M,g as N,h as P,p as F}from"./terrain-CcCFv0Z5.js";import{Z as I}from"./entry-preview-BpX85BBF.js";var L={unchanged:0,snapped:1,onRing:2,rejectedMove:3,rejectedHeight:4,noData:5,outside:6};function R(e){return s(e,20)}var z={cellSizeIndex:3,northEdgeIndex:5};function B(e,t,n=new Float32Array(8)){let r=`getGPUTerrainPeakSnapParameterValues`;g(r,n,8);let i=e.radius??150,a=e.maximumMove??300,o=e.maximumHeightChange??80;return T(r,`radius`,i,0,!0),T(r,`maximumMove`,a,0),T(r,`maximumHeightChange`,o,0),C(r,d(t).cellSize),_(`getGPUTerrainPeakSnapParameterValues`,t),n[0]=i,n[1]=a,n[2]=o,n[7]=e.interior===!1?0:1,u(n,t,z),n}var V=class{id;props;constructor(e){this.id=e.id??`terrain-peak-snap`,this.props=e;let{id:r}=this;if(e.candidateVerticalDatum!==void 0&&!e.candidateHeights)throw Error(`${r} candidateVerticalDatum needs candidateHeights`);t(r,e.candidateVerticalDatum,n(e.elevation,e.elevationVerticalDatum),`candidate`);let{output:i}=e,a=i.status?.radiusClamped;D(r,e.grid),f(r,e.cellSizeMode??`uniform`),y(r,e.grid,e.cellSizeMode),_(r,e.grid),S(r,e.maximumRadiusPixels),c(e.candidates,[`float32x2`],`${r} candidates`);let o=e.candidates.length;if(o<1)throw Error(`${r} candidates must contain at least one row`);x(r,e.parameters,8);for(let[t,n]of[[`candidateHeights`,e.candidateHeights],[`candidateRadii`,e.candidateRadii],[`output.heights`,i.heights],[`output.snapDistance`,i.snapDistance]])if(n&&(c(n,[`float32`],`${r} ${t}`),n.length!==o))throw Error(`${r} ${t} must contain one value per candidate`);if(c(i.positions,[`float32x2`],`${r} output.positions`),i.positions.length!==o)throw Error(`${r} output.positions must contain one value per candidate`);if(c(i.snapStatus,[`uint32`],`${r} output.snapStatus`),i.snapStatus.length!==o)throw Error(`${r} output.snapStatus must contain one value per candidate`);if(a&&(c(a,[`uint32`],`${r} output.status.radiusClamped`),a.length<1))throw Error(`${r} output.status.radiusClamped must contain one row`);m(r,[i.positions,i.heights,i.snapStatus,i.snapDistance,a],[...b(e.elevation),e.parameters,e.candidates,e.candidateHeights,e.candidateRadii])}getCommandNodes(t){let{id:n,props:s}=this,{output:c}=s,{width:u,height:d}=s.grid,f=c.status?.radiusClamped;p(n,t,s.elevation,[]),a(n,t,[s.parameters,s.candidates,s.candidateHeights,s.candidateRadii,c.positions,c.heights,c.snapStatus,c.snapDistance,f]);let m=s.candidates.length;o(n,`candidates rows`,m,R(t.device));let g=s.cellSizeMode??`uniform`,_=S(n,s.maximumRadiusPixels),y=h(t,n,s.elevation,s.grid,!0),b=[...y.nodes],x=y.band.validity,C=e(t,`${n}-results`,`uint32`,m*5);f&&b.push(i(t,{id:`${n}-overflow-clear`,operation:`GPUTerrainPeakSnap`,view:f,type:`u32`,value:`0u`,componentCount:1}));let T=[{name:`elevationValues`,view:y.band.storage.values,type:`f32`,access:`read`},{name:`elevationValidity`,view:x,type:`u32`,access:`read`},{name:`settings`,view:s.parameters,type:`f32`,access:`read`},{name:`candidates`,view:s.candidates,type:`f32`,access:`read`},...s.candidateHeights?[{name:`candidateHeights`,view:s.candidateHeights,type:`f32`,access:`read`}]:[],...s.candidateRadii?[{name:`candidateRadii`,view:s.candidateRadii,type:`f32`,access:`read`}]:[],{name:`results`,view:C,type:`u32`,access:`read_write`},...f?[{name:`overflowValues`,view:f,type:`atomic<u32>`,access:`read_write`}]:[]],D=L;return b.push(r(t,{id:`${n}-search`,operation:`GPUTerrainPeakSnap`,variant:`disc-${g}`,bindings:T,invocationCount:m*256,workgroupSize:256,guardIndex:!1,declarations:`const WIDTH: u32 = ${u}u;
const HEIGHT: u32 = ${d}u;
const CANDIDATE_COUNT: u32 = ${m}u;
var<workgroup> reduceIndex: array<u32, 256>;
var<workgroup> reduceHeight: array<f32, 256>;
// True when (height, index) beats the incumbent: higher first, lower index on ties, any pixel beats none.
fn isBetterPixel(height: f32, pixelIndex: u32, incumbentHeight: f32, incumbentIndex: u32) -> bool {
  if (pixelIndex == NO_INDEX) { return false; }
  return incumbentIndex == NO_INDEX || height > incumbentHeight ||
    (height == incumbentHeight && pixelIndex < incumbentIndex);
}
const MAXIMUM_RADIUS_PIXELS: i32 = ${_};
const NO_INDEX: u32 = 0xffffffffu;
const STATUS_UNCHANGED: u32 = ${D.unchanged}u;
const STATUS_SNAPPED: u32 = ${D.snapped}u;
const STATUS_ON_RING: u32 = ${D.onRing}u;
const STATUS_REJECTED_MOVE: u32 = ${D.rejectedMove}u;
const STATUS_REJECTED_HEIGHT: u32 = ${D.rejectedHeight}u;
const STATUS_NO_DATA: u32 = ${D.noData}u;
const STATUS_OUTSIDE: u32 = ${D.outside}u;
${E}
${v}
${l(g,z)}
${w}
var<private> snapStatus: u32;
var<private> snapPosition: vec2<f32>;
var<private> snapHeight: f32;
var<private> snapDistanceValue: f32;
fn isValidPixel(column: u32, row: u32) -> bool {
  return elevationValidity[elevationValidityOffset + row * WIDTH + column] != 0u;
}
fn getElevation(column: u32, row: u32) -> f32 {
  return elevationValues[elevationValuesOffset + row * WIDTH + column];
}
// Bilinear DEM at an in-grid position; NaN unless all four surrounding pixels are valid.
fn sampleElevation(position: vec2<f32>, seed: u32) -> f32 {
  let base = vec2<u32>(floor(position));
  let next = min(base + vec2<u32>(1u), vec2<u32>(WIDTH - 1u, HEIGHT - 1u));
  let fraction = position - floor(position);
  if (!isValidPixel(base.x, base.y) || !isValidPixel(next.x, base.y) ||
      !isValidPixel(base.x, next.y) || !isValidPixel(next.x, next.y)) {
    return getQuietNaN(seed);
  }
  let top = mix(getElevation(base.x, base.y), getElevation(next.x, base.y), fraction.x);
  let bottom = mix(getElevation(base.x, next.y), getElevation(next.x, next.y), fraction.x);
  return mix(top, bottom, fraction.y);
}
var<private> snapNearest: vec2<i32>;
var<private> snapCell: vec2<f32>;
var<private> snapRadiusSquared: f32;
var<private> snapExtent: vec2<i32>;
var<private> snapDemHeight: f32;
// Validates the candidate and sets up the disc search. Returns false when snapStatus is final.
fn prepareSnap(index: u32, candidate: vec2<f32>, isLeader: bool) -> bool {
  snapStatus = STATUS_OUTSIDE;
  snapPosition = candidate;
  snapHeight = getQuietNaN(index);
  snapDistanceValue = 0.0;
  if (!(isFiniteValue(candidate.x) && isFiniteValue(candidate.y) &&
      candidate.x >= 0.0 && candidate.y >= 0.0 &&
      candidate.x <= f32(WIDTH - 1u) && candidate.y <= f32(HEIGHT - 1u))) {
    return false;
  }
  let demHeight = sampleElevation(candidate, index);
  snapHeight = demHeight;
  snapStatus = STATUS_NO_DATA;
  let nearest = vec2<i32>(i32(floor(candidate.x + 0.5)), i32(floor(candidate.y + 0.5)));
  let cell = getGroundCellSize(u32(nearest.y));
  var requested = settings[settingsOffset];
  ${s.candidateRadii?`let candidateRadius = candidateRadii[candidateRadiiOffset + index];
  if (isFiniteValue(candidateRadius) && candidateRadius > 0.0) { requested = candidateRadius; }`:``}
  if (!(isFiniteValue(cell.x) && isFiniteValue(cell.y) && cell.x > 0.0 && cell.y > 0.0 &&
      isFiniteValue(requested) && requested > 0.0)) {
    return false;
  }
  ${f?`if (isLeader && isRadiusClamped(requested, cell)) { atomicMax(&overflowValues[overflowValuesOffset], 1u); }`:``}
  let radius = getEffectiveRadius(requested, cell);
  let radiusSquared = radius * radius;
  let extentX = getDiscExtent(radius, cell.x);
  let extentY = getDiscExtent(radius, cell.y);
  snapNearest = nearest;
  snapCell = cell;
  snapRadiusSquared = radiusSquared;
  snapExtent = vec2<i32>(extentX, extentY);
  snapDemHeight = demHeight;
  return true;
}
// Applies the move, height, and ring policies to the disc maximum found by the cooperative scan.
fn finishSnap(index: u32, candidate: vec2<f32>, bestIndex: u32, bestHeight: f32) {
  let nearest = snapNearest;
  let cell = snapCell;
  let radiusSquared = snapRadiusSquared;
  let demHeight = snapDemHeight;
  if (bestIndex == NO_INDEX) { return; }
  let bestPixel = vec2<i32>(i32(bestIndex % WIDTH), i32(bestIndex / WIDTH));
  if (settings[settingsOffset + 7u] != 0.0 &&
      isOnDiscRing(bestPixel, candidate, cell, radiusSquared)) {
    snapStatus = STATUS_ON_RING;
    return;
  }
  if (bestPixel.x == nearest.x && bestPixel.y == nearest.y) {
    snapStatus = STATUS_UNCHANGED;
    return;
  }
  let moveX = (f32(bestPixel.x) - candidate.x) * cell.x;
  let moveY = (f32(bestPixel.y) - candidate.y) * cell.y;
  let moveSquared = moveX * moveX + moveY * moveY;
  let maximumMove = settings[settingsOffset + 1u];
  if (moveSquared > maximumMove * maximumMove) {
    snapStatus = STATUS_REJECTED_MOVE;
    return;
  }
  var reference = demHeight;
  ${s.candidateHeights?`let candidateHeight = candidateHeights[candidateHeightsOffset + index];
  if (isFiniteValue(candidateHeight)) { reference = candidateHeight; }`:``}
  if (isFiniteValue(reference) &&
      abs(bestHeight - reference) > settings[settingsOffset + 2u]) {
    snapStatus = STATUS_REJECTED_HEIGHT;
    return;
  }
  snapStatus = STATUS_SNAPPED;
  snapPosition = vec2<f32>(f32(bestPixel.x), f32(bestPixel.y));
  snapHeight = bestHeight;
  snapDistanceValue = sqrt(moveSquared);
}`,body:`let candidateIndex = workgroupIndex;
  let isLeader = localInvocationIndex == 0u;
  let inRange = candidateIndex < CANDIDATE_COUNT;
  var candidate = vec2<f32>(0.0, 0.0);
  if (inRange) {
    candidate = vec2<f32>(candidates[candidatesOffset + 2u * candidateIndex], candidates[candidatesOffset + 2u * candidateIndex + 1u]);
  }
  snapStatus = STATUS_OUTSIDE;
  snapPosition = candidate;
  snapHeight = getQuietNaN(candidateIndex);
  snapDistanceValue = 0.0;
  let prepared = inRange && prepareSnap(candidateIndex, candidate, isLeader);
  // The whole workgroup scans one candidate's disc; the (height, -index) maximum is order independent.
  var bestIndex = NO_INDEX;
  var bestHeight = 0.0;
  if (prepared) {
    let extent = snapExtent;
    let spanX = u32(2 * extent.x + 1);
    let scanCount = spanX * u32(2 * extent.y + 1);
    for (var scan = localInvocationIndex; scan < scanCount; scan += 256u) {
      let offsetX = i32(scan % spanX) - extent.x;
      let offsetY = i32(scan / spanX) - extent.y;
      let pixel = snapNearest + vec2<i32>(offsetX, offsetY);
      if (pixel.x < 0 || pixel.y < 0 || pixel.x >= i32(WIDTH) || pixel.y >= i32(HEIGHT)) { continue; }
      if (!isInDisc(pixel, candidate, snapCell, snapRadiusSquared)) { continue; }
      if (!isValidPixel(u32(pixel.x), u32(pixel.y))) { continue; }
      let pixelIndex = u32(pixel.y) * WIDTH + u32(pixel.x);
      let pixelHeight = elevationValues[elevationValuesOffset + pixelIndex];
      if (isBetterPixel(pixelHeight, pixelIndex, bestHeight, bestIndex)) {
        bestIndex = pixelIndex;
        bestHeight = pixelHeight;
      }
    }
  }
  reduceIndex[localInvocationIndex] = bestIndex;
  reduceHeight[localInvocationIndex] = bestHeight;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
    if (localInvocationIndex < stride) {
      let otherIndex = reduceIndex[localInvocationIndex + stride];
      let otherHeight = reduceHeight[localInvocationIndex + stride];
      if (isBetterPixel(otherHeight, otherIndex, reduceHeight[localInvocationIndex], reduceIndex[localInvocationIndex])) {
        reduceIndex[localInvocationIndex] = otherIndex;
        reduceHeight[localInvocationIndex] = otherHeight;
      }
    }
    workgroupBarrier();
  }
  if (isLeader && inRange) {
    if (prepared && reduceIndex[0] != NO_INDEX) {
      finishSnap(candidateIndex, candidate, reduceIndex[0], reduceHeight[0]);
    }
    let resultBase = resultsOffset + 5u * candidateIndex;
    results[resultBase] = snapStatus;
    results[resultBase + 1u] = bitcast<u32>(snapPosition.x);
    results[resultBase + 2u] = bitcast<u32>(snapPosition.y);
    results[resultBase + 3u] = bitcast<u32>(snapHeight);
    results[resultBase + 4u] = bitcast<u32>(snapDistanceValue);
  }`}),r(t,{id:`${n}-unpack`,operation:`GPUTerrainPeakSnap`,variant:`unpack`,bindings:[{name:`results`,view:C,type:`u32`,access:`read`},{name:`positionValues`,view:c.positions,type:`f32`,access:`read_write`},{name:`heightValues`,view:c.heights,type:`u32`,access:`read_write`},{name:`statusValues`,view:c.snapStatus,type:`u32`,access:`read_write`},...c.snapDistance?[{name:`distanceValues`,view:c.snapDistance,type:`u32`,access:`read_write`}]:[]],invocationCount:m,body:`let resultBase = resultsOffset + 5u * index;
  statusValues[statusValuesOffset + index] = results[resultBase];
  positionValues[positionValuesOffset + 2u * index] = bitcast<f32>(results[resultBase + 1u]);
  positionValues[positionValuesOffset + 2u * index + 1u] = bitcast<f32>(results[resultBase + 2u]);
  heightValues[heightValuesOffset + index] = results[resultBase + 3u];
  ${c.snapDistance?`distanceValues[distanceValuesOffset + index] = results[resultBase + 4u];`:``}`})),b}},H=11,U=[`unchanged`,`snapped`,`on a ring`,`move too long`,`height off`,`no data`,`outside`],W=[[.55,.58,.65],[.2,.8,.4],[.95,.65,.2],[.9,.25,.25],[.65,.3,.85],[.4,.4,.4],[.4,.4,.4]],G=O({parameters:I,caption:`Survey points on the inner Grand Canyon move to nearby summits or are rejected by the distance and height limits.`,createInputs:async e=>{let{random:t}=e,n=await A(e,64,`local`),r=j(n,H,8).map(e=>({column:e%n.columns,row:Math.floor(e/n.columns),height:n.elevation[e]+(t()-.5)*160,direction:t()*Math.PI*2,amount:.4+.6*t()})),i=r[0],a=[Math.min(i.column+2,n.columns-1),Math.min(i.row+1,n.rows-1)];return{...n,peaks:r,carried:a}},build(e,t){let{grid:n,band:r}=P(e,t),i=t.peaks.length+1,a=e.allocate(`candidates`,`float32x2`,i),o=e.allocate(`candidate-heights`,`float32`,i),s=e.allocate(`candidates-drawn`,`float32x2`,i),c=e.allocate(`parameters`,`float32`,8),l=e.allocate(`snapped`,`float32x2`,i),u=e.allocate(`heights`,`float32`,i),d=e.allocate(`snap-status`,`uint32`,i);e.graph.add(new V({grid:n,elevation:r,maximumRadiusPixels:24,candidates:a.view,candidateHeights:o.view,parameters:c.view,output:{positions:l.view,heights:u.view,snapStatus:d.view}}));let f=k(e,`snapped-drawn`,l,t,t.world,.5);return{outputs:{terrainContext:N(e,t.detail),snapped:l,heights:u,snappedDrawn:f,snapStatus:d,candidatesDrawn:s},update:e=>{let r=t.peaks.map(n=>[Math.min(Math.max(n.column+Math.cos(n.direction)*n.amount*e.offset,0),t.columns-1),Math.min(Math.max(n.row+Math.sin(n.direction)*n.amount*e.offset,0),t.rows-1)]),[i,l]=t.carried;r.push([i,l]),a.write(Float32Array.from(r.flat())),o.write(Float32Array.from([...t.peaks.map(e=>e.height),t.elevation[Math.round(l)*t.columns+Math.round(i)]])),s.write(Float32Array.from(r.flatMap(([e,n])=>M(t,t.world,e,n)))),c.write(B({radius:e.radius,maximumMove:e.maximumMove,maximumHeightChange:e.maximumHeightChange},n))}}},interaction:{kind:`drag`,hint:`drop a survey point`,rest:({inputs:e})=>[(e.carried[0]+.5)/e.columns,(e.carried[1]+.5)/e.rows],resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){t.carried=[Math.min(Math.max(e.x/i.width*t.columns-.5,0),t.columns-1),Math.min(Math.max((1-e.y/i.height)*t.rows-.5,0),t.rows-1)];let o=F(t,i),s=[{shape:`ring`,at:[e.x,e.y],radius:r.radius*o},{shape:`ring`,at:[e.x,e.y],radius:r.maximumMove*o,dashed:!0}],c=a(n.snapped),l=a(n.snapStatus),u=a(n.heights),d=t.peaks.length,f=a(n.candidatesDrawn);c&&l&&f&&t.peaks.forEach((e,n)=>{let a=[f[n*2],f[n*2+1]];if(s.push({shape:`ring`,at:a,radius:r.radius*o}),l[n]!==1)return;let u=M(t,i,c[n*2],c[n*2+1]);s.push({shape:`arrow`,from:a,to:u})});let p=`radius ${r.radius} m · maximumMove ${r.maximumMove} m`;return c&&l&&u&&(l[d]===1&&s.push({shape:`arrow`,from:[e.x,e.y],to:M(t,i,c[d*2],c[d*2+1])}),p=`${U[l[d]]??`unknown`} · top ${Math.round(u[d])} m · radius ${r.radius} m`),{rerun:!0,glyphs:s,readout:p}}},draw:({outputs:e})=>[e.terrainContext,{layer:`dots`,context:!0,positions:e.candidatesDrawn,radius:5},{layer:`dots`,positions:e.snappedDrawn,values:e.snapStatus,ramp:`categorical`,categories:W,radius:19}]});export{G as default};