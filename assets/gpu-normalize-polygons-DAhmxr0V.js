import{t as e}from"./refinement-empty-nodes-6uFlziUT.js";import{n as t}from"./refinement-output-validation-o71PoGGY.js";import{a as n}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as r}from"./validate-outline-output-passes-BsmPd4Rg.js";import{i}from"./refinement-storage-validation-BWBLmr9Q.js";import{d as a}from"./construction-snapshot-DoJVhTks.js";import{_ as o,j as s,w as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as l}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as u}from"./gpu-geometry-orientation-Bc5wwa8D.js";import{i as d}from"./spatial-wgsl-point-helpers-DcOgpqmI.js";var f=class{id;props;constructor(e){this.id=e.id??`normalize-polygons`,e={...e,output:{...e.output}},this.props=e,s(e.positions,[`float32x2`],`${this.id} positions`,{id:this.id,contributor:`GPUNormalizePolygons`});for(let t of[`ringOffsets`,`polygonOffsets`,`featureOffsets`])s(e[t],[`uint32`],`${this.id} ${t}`,{id:this.id,contributor:`GPUNormalizePolygons`}),o(this.id,t,e[t].length,1);for(let n of[`positions`,`ringOffsets`,`polygonOffsets`])s(e.output[n],[n===`positions`?`float32x2`:`uint32`],`${this.id} output.${n}`,{id:this.id,contributor:`GPUNormalizePolygons`}),t({id:this.id,contributor:`GPUNormalizePolygons`},`output.${n}`,e.output[n],e[n].length,`${n}.length`);r(this.id,e.output,[Object.keys(e.output)]),c(this.id,Object.values(e.output),[e.positions,e.ringOffsets,e.polygonOffsets,e.featureOffsets])}getCommandNodes(e){let{props:t,id:r}=this;if(t.positions.length===0)return this.getEmptyPositionNodes(e);n(e,r,Object.fromEntries([t.positions,t.ringOffsets,t.polygonOffsets,t.featureOffsets,...Object.values(t.output)].map((e,t)=>[`binding.${t}`,e]))),i(e,r,{canonical:(t.ringOffsets.length-1)*16,orientedPositions:t.positions.length*8,orientationFlags:(t.ringOffsets.length-1)*4,parameters:16});let o=a(e,`${r}-canonical-rings`,`uint32x4`,t.ringOffsets.length-1),s=a(e,`${r}-oriented`,`float32x2`,t.positions.length),c=a(e,`${r}-orientation-parameters`,`float32`,4),f=[l(e,{id:`${r}-parameters`,operation:`GPUNormalizePolygons`,invocationCount:4,bindings:[{name:`parameters`,view:c,type:`f32`,access:`read_write`}],body:`parameters[parametersOffset + index] = select(0.0, 1.0, index == 0u);`}),...new u({...t,id:`${r}-orient`,mode:`orient-polygons`,parameters:c,output:{positions:s}}).getCommandNodes(e)],p=`${d(`point`,`positions`)}
fn comparePoints(left: vec2f, right: vec2f) -> i32 {
  if (left.x < right.x || (left.x == right.x && left.y < right.y)) { return -1; }
  if (left.x > right.x || (left.x == right.x && left.y > right.y)) { return 1; }
  return 0;
}`;return[...f,l(e,{id:`${r}-rings`,operation:`GPUNormalizePolygons`,variant:`rings`,invocationCount:t.ringOffsets.length-1,bindings:[{name:`positions`,view:s,type:`f32`,access:`read`},{name:`ringOffsets`,view:t.ringOffsets,type:`u32`,access:`read`},{name:`canonical`,view:o,type:`u32`,access:`read_write`}],declarations:p,body:`let first = ringOffsets[ringOffsetsOffset + index];
let total = ringOffsets[ringOffsetsOffset + index + 1u] - first;
var closed = 0u;
if (total > 1u && all(point(first) == point(first + total - 1u))) { closed = 1u; }
let length = total - closed;
var bestStart = 0u; var bestReverse = 0u;
for (var candidate = 0u; candidate < length; candidate++) {
  for (var reverse = 0u; reverse < 1u; reverse++) {
    for (var element = 0u; element < length; element++) {
      let left = point(first + (candidate + select(element, length - element, reverse == 1u)) % length);
      let right = point(first + (bestStart + select(element, length - element, bestReverse == 1u)) % length);
      let comparison = comparePoints(left, right);
      if (comparison < 0) { bestStart = candidate; bestReverse = reverse; }
      if (comparison != 0) { break; }
    }
  }
}
canonical[canonicalOffset + index * 4u] = bestStart;
canonical[canonicalOffset + index * 4u + 1u] = length;
canonical[canonicalOffset + index * 4u + 2u] = bestReverse;
canonical[canonicalOffset + index * 4u + 3u] = closed;`}),l(e,{id:`${r}-parts`,operation:`GPUNormalizePolygons`,variant:`parts`,invocationCount:t.featureOffsets.length-1,bindings:[{name:`positions`,view:s,type:`f32`,access:`read`},{name:`ringOffsets`,view:t.ringOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:t.polygonOffsets,type:`u32`,access:`read`},{name:`featureOffsets`,view:t.featureOffsets,type:`u32`,access:`read`},{name:`canonical`,view:o,type:`u32`,access:`read`},{name:`outPositions`,view:t.output.positions,type:`f32`,access:`read_write`},{name:`outRingOffsets`,view:t.output.ringOffsets,type:`u32`,access:`read_write`},{name:`outPolygonOffsets`,view:t.output.polygonOffsets,type:`u32`,access:`read_write`}],declarations:`${p}
fn canonicalPoint(ring: u32, element: u32) -> vec2f {
  let base = canonicalOffset + ring * 4u;
  let length = canonical[base + 1u];
  let offset = canonical[base] + select(element, length - element, canonical[base + 2u] == 1u);
  return point(ringOffsets[ringOffsetsOffset + ring] + offset % length);
}
fn compareRings(left: u32, right: u32) -> i32 {
  let leftLength = canonical[canonicalOffset + left * 4u + 1u];
  let rightLength = canonical[canonicalOffset + right * 4u + 1u];
  let leftCount = leftLength + canonical[canonicalOffset + left * 4u + 3u];
  let rightCount = rightLength + canonical[canonicalOffset + right * 4u + 3u];
  if (leftCount != rightCount) { return select(1, -1, leftCount < rightCount); }
  for (var element = 0u; element < min(leftLength, rightLength); element++) {
    let comparison = comparePoints(canonicalPoint(left, element), canonicalPoint(right, element));
    if (comparison != 0) { return comparison; }
  }
  if (leftLength != rightLength) { return select(1, -1, leftLength < rightLength); }
  let leftClosed = canonical[canonicalOffset + left * 4u + 3u];
  let rightClosed = canonical[canonicalOffset + right * 4u + 3u];
  return select(select(1, -1, leftClosed < rightClosed), 0, leftClosed == rightClosed);
}
fn sortedRing(polygon: u32, slot: u32) -> u32 {
  let first = polygonOffsets[polygonOffsetsOffset + polygon];
  let last = polygonOffsets[polygonOffsetsOffset + polygon + 1u];
  if (slot == 0u) { return first; }
  for (var candidate = first + 1u; candidate < last; candidate++) {
    var rank = 1u;
    for (var other = first + 1u; other < last; other++) {
      let comparison = compareRings(other, candidate);
      if (comparison > 0 || (comparison == 0 && other < candidate)) { rank++; }
    }
    if (rank == slot) { return candidate; }
  }
  return first;
}
fn comparePolygons(left: u32, right: u32) -> i32 {
  let leftLength = polygonOffsets[polygonOffsetsOffset + left + 1u] - polygonOffsets[polygonOffsetsOffset + left];
  let rightLength = polygonOffsets[polygonOffsetsOffset + right + 1u] - polygonOffsets[polygonOffsetsOffset + right];
  for (var slot = 0u; slot < min(leftLength, rightLength); slot++) {
    let comparison = compareRings(sortedRing(left, slot), sortedRing(right, slot));
    if (comparison != 0) { return comparison; }
  }
  return select(select(1, -1, leftLength < rightLength), 0, leftLength == rightLength);
}`,body:`let firstPolygon = featureOffsets[featureOffsetsOffset + index];
let lastPolygon = featureOffsets[featureOffsetsOffset + index + 1u];
var destinationRing = polygonOffsets[polygonOffsetsOffset + firstPolygon];
var destinationVertex = ringOffsets[ringOffsetsOffset + destinationRing];
for (var slot = 0u; slot < lastPolygon - firstPolygon; slot++) {
  var polygon = firstPolygon;
  for (var candidate = firstPolygon; candidate < lastPolygon; candidate++) {
    var rank = 0u;
    for (var other = firstPolygon; other < lastPolygon; other++) {
      let comparison = comparePolygons(other, candidate);
      if (comparison > 0 || (comparison == 0 && other < candidate)) { rank++; }
    }
    if (rank == slot) { polygon = candidate; break; }
  }
  outPolygonOffsets[outPolygonOffsetsOffset + firstPolygon + slot] = destinationRing;
  let ringCount = polygonOffsets[polygonOffsetsOffset + polygon + 1u] - polygonOffsets[polygonOffsetsOffset + polygon];
  for (var ringSlot = 0u; ringSlot < ringCount; ringSlot++) {
    let ring = sortedRing(polygon, ringSlot);
    outRingOffsets[outRingOffsetsOffset + destinationRing] = destinationVertex;
    let length = canonical[canonicalOffset + ring * 4u + 1u];
    let closed = canonical[canonicalOffset + ring * 4u + 3u];
    for (var element = 0u; element < length + closed; element++) {
      let current = canonicalPoint(ring, element % length);
      outPositions[outPositionsOffset + destinationVertex * 2u] = current.x + 0.0;
      outPositions[outPositionsOffset + destinationVertex * 2u + 1u] = current.y + 0.0;
      destinationVertex++;
    }
    destinationRing++;
  }
}
// A unique invocation owns the two terminal offsets.
if (index == ${t.featureOffsets.length-2}u) {
  outPolygonOffsets[outPolygonOffsetsOffset + lastPolygon] = destinationRing;
  outRingOffsets[outRingOffsetsOffset + destinationRing] = destinationVertex;
}`})]}getEmptyPositionNodes(t){let{props:r,id:i}=this,a=e(t,i,`GPUNormalizePolygons`,{ringOffsets:{view:r.output.ringOffsets,value:0},...r.featureOffsets.length===1?{polygonOffsets:{view:r.output.polygonOffsets,value:0}}:{}});return r.featureOffsets.length===1?a:(n(t,i,{polygonOffsets:r.polygonOffsets,featureOffsets:r.featureOffsets,"output.polygonOffsets":r.output.polygonOffsets}),[...a,l(t,{id:`${i}-empty-parts`,operation:`GPUNormalizePolygons`,variant:`empty-parts`,invocationCount:r.featureOffsets.length-1,bindings:[{name:`polygonOffsets`,view:r.polygonOffsets,type:`u32`,access:`read`},{name:`featureOffsets`,view:r.featureOffsets,type:`u32`,access:`read`},{name:`outPolygonOffsets`,view:r.output.polygonOffsets,type:`u32`,access:`read_write`}],declarations:`fn ringCount(polygon: u32) -> u32 {
  return polygonOffsets[polygonOffsetsOffset + polygon + 1u] - polygonOffsets[polygonOffsetsOffset + polygon];
}`,body:`let firstPolygon = featureOffsets[featureOffsetsOffset + index];
let lastPolygon = featureOffsets[featureOffsetsOffset + index + 1u];
var destinationRing = polygonOffsets[polygonOffsetsOffset + firstPolygon];
for (var slot = 0u; slot < lastPolygon - firstPolygon; slot++) {
  var polygon = firstPolygon;
  for (var candidate = firstPolygon; candidate < lastPolygon; candidate++) {
    var rank = 0u;
    for (var other = firstPolygon; other < lastPolygon; other++) {
      if (ringCount(other) > ringCount(candidate) || (ringCount(other) == ringCount(candidate) && other < candidate)) { rank++; }
    }
    if (rank == slot) { polygon = candidate; break; }
  }
  outPolygonOffsets[outPolygonOffsetsOffset + firstPolygon + slot] = destinationRing;
  destinationRing += ringCount(polygon);
}
if (index == ${r.featureOffsets.length-2}u) {
  outPolygonOffsets[outPolygonOffsetsOffset + lastPolygon] = destinationRing;
}`})])}};export{f as t};