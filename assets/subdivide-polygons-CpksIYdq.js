import{n as e}from"./analysis-validation-error-CvcPbFHS.js";import{c as t,d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{b as i}from"./spatial-context-DmS4L1rK.js";import{a}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as o}from"./validate-outline-output-passes-BsmPd4Rg.js";import{i as s}from"./refinement-storage-validation-BWBLmr9Q.js";import{n as c,r as l}from"./scan-total-B7xJNn_n.js";import{s as u,t as d}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as f}from"./gpu-scan-DYqXBYCv.js";import{a as p,i as m,n as h,t as g}from"./gpu-polygon-triangulation-B52DfEnC.js";import{_,j as v,w as y}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as b}from"./exact-orientation-wgsl-Dp1z44NC.js";import{i as x}from"./spatial-wgsl-point-helpers-DcOgpqmI.js";import{j as S}from"./pointer-overlay-BrluZLp7.js";import{n as C}from"./define-run-CmSjKmXo.js";import{n as w,s as T,v as E,y as D}from"./polygon-set-DMrGwuDH.js";import{l as O,r as k,t as A}from"./pointer-support-0C5G28pV.js";import{s as j}from"./shape-segments-C12eHnty.js";import{kd as M}from"./entry-preview-BpX85BBF.js";function N(e,t){let{props:r,id:i,maximumVertices:a}=t,o=Math.max(1,r.positions.length+2*(r.ringOffsets.length-1)),s={positions:n(e,`${i}-seed-positions`,`float32x2`,o*128),pieces:n(e,`${i}-seed-pieces`,`uint32x4`,o),status:n(e,`${i}-seed-status`,`uint32x4`,1)},d=Math.min(o,P),f=n(e,`${i}-split-queue`,`float32`,33280*d),p=n(e,`${i}-leaf-counts`,`uint32`,o),m=n(e,`${i}-leaf-offsets`,`uint32`,o),h=n(e,`${i}-leaf-total`,`uint32`,1),g=n(e,`${i}-exhausted`,`uint32`,1),_=t=>u(e,{id:`${i}-rectilinear-${t}`,operation:`GPUSubdividePolygons`,variant:`rectilinear-queue-${t}`,invocationCount:d,bindings:[{name:`inputPositions`,view:s.positions,type:`f32`,access:`read`},{name:`inputPieces`,view:s.pieces,type:`u32`,access:`read`},{name:`inputStatus`,view:s.status,type:`u32`,access:`read`},{name:`queue`,view:f,type:`f32`,access:`read_write`},...t===`count`?[{name:`leafCounts`,view:p,type:`u32`,access:`read_write`},{name:`exhaustedFlag`,view:g,type:`atomic<u32>`,access:`read_write`}]:[{name:`leafOffsets`,view:m,type:`u32`,access:`read`},{name:`positions`,view:r.output.positions,type:`f32`,access:`read_write`},{name:`pieces`,view:r.output.pieces,type:`u32`,access:`read_write`}]],declarations:`${c}
const LIMIT:u32=${a}u;
const CAPACITY:u32=${r.output.pieces.length}u;
const THREADS:u32=${d}u;
const QUEUE_BASE:u32=33280u;
fn queuePoint(slot:u32,vertex:u32,thread:u32)->vec2f {let base=queueOffset+thread*QUEUE_BASE+slot*260u+vertex*2u;return vec2f(queue[base],queue[base+1u]);}
fn storePoint(slot:u32,vertex:u32,thread:u32,point:vec2f) {let base=queueOffset+thread*QUEUE_BASE+slot*260u+vertex*2u;queue[base]=point.x;queue[base+1u]=point.y;}`,body:F(t,r.maximumSplits??4096)});return[...new L({...r,id:`${i}-seeds`,method:`convex`,maximumVertices:128,output:s}).getCommandNodes(e),R(e,i,r.output.pieces),u(e,{id:`${i}-clear-counts`,operation:`GPUSubdividePolygons`,variant:`rectilinear-clear`,invocationCount:o,bindings:[{name:`leafCounts`,view:p,type:`u32`,access:`read_write`},{name:`exhaustedFlag`,view:g,type:`u32`,access:`read_write`}],body:`leafCounts[leafCountsOffset + index] = 0u; if (index == 0u) { exhaustedFlag[exhaustedFlagOffset] = 0u; }`}),_(`count`),...l(e,{id:`${i}-leaf-scan`,operation:`GPUSubdividePolygons`,counts:p,offsets:m,rowCount:o,total:h}),_(`write`),u(e,{id:`${i}-rectilinear-status`,operation:`GPUSubdividePolygons`,variant:`rectilinear-status`,invocationCount:1,bindings:[{name:`leafTotal`,view:h,type:`u32`,access:`read`},{name:`exhaustedFlag`,view:g,type:`u32`,access:`read`},{name:`inputStatus`,view:s.status,type:`u32`,access:`read`},{name:`status`,view:r.output.status,type:`u32`,access:`read_write`}],declarations:`const CAPACITY:u32=${r.output.pieces.length}u;`,body:`let required=leafTotal[leafTotalOffset];
status[statusOffset]=min(required,CAPACITY);status[statusOffset+1u]=required;
status[statusOffset+2u]=inputStatus[inputStatusOffset+2u]|select(0u,1u,required>CAPACITY);
status[statusOffset+3u]=inputStatus[inputStatusOffset+3u]|select(0u,0x80000000u,exhaustedFlag[exhaustedFlagOffset]!=0u);`})]}var P=256;function F(e,t){return`for(var seed=index;seed<inputStatus[inputStatusOffset];seed+=THREADS) {
 var leaves=0u;
 let initialCount=inputPieces[inputPiecesOffset+seed*4u];
 for(var vertex=0u;vertex<initialCount;vertex++) {let base=inputPositionsOffset+(seed*128u+vertex)*2u;storePoint(0u,vertex,index,vec2f(inputPositions[base],inputPositions[base+1u]));}
 queue[queueOffset+index*QUEUE_BASE+256u]=f32(initialCount);var pending=1u;var work=0u;var exhausted=false;
 loop {
  if(pending==0u) {break;}
  if(work>=${t}u) {exhausted=true;break;} work++;pending--;
  let count=u32(queue[queueOffset+index*QUEUE_BASE+pending*260u+256u]);
  var polygon:array<vec2f,128>;var lower=vec2f(3e38);var upper=vec2f(-3e38);
  for(var vertex=0u;vertex<count;vertex++) {let point=queuePoint(pending,vertex,index);polygon[vertex]=point;lower=min(lower,point);upper=max(upper,point);}
  if(count<=LIMIT) {
   ${e===`write`?`let required=getSaturatedScanSum(leafOffsets[leafOffsetsOffset+seed],leaves);
   if(required<CAPACITY) {
    pieces[piecesOffset+required*4u]=count;
    for(var column=1u;column<4u;column++) {pieces[piecesOffset+required*4u+column]=inputPieces[inputPiecesOffset+seed*4u+column];}
    for(var vertex=0u;vertex<count;vertex++) {let base=positionsOffset+(required*LIMIT+vertex)*2u;positions[base]=polygon[vertex].x;positions[base+1u]=polygon[vertex].y;}
   }`:``} leaves++;continue;
  }
  let axis=select(1u,0u,upper.x-lower.x>=upper.y-lower.y);let middle=lower[axis]+(upper[axis]-lower[axis])*0.5;
  if(!(middle>lower[axis] && middle<upper[axis]) || pending+2u>128u) {exhausted=true;break;}
  for(var half=0u;half<2u;half++) {
   var clipped:array<vec2f,130>;var clippedCount=0u;
   for(var vertex=0u;vertex<count;vertex++) {
    let first=polygon[vertex];let last=polygon[(vertex+1u)%count];let firstInside=select(first[axis]<=middle,first[axis]>=middle,half==1u);let lastInside=select(last[axis]<=middle,last[axis]>=middle,half==1u);
    if(firstInside) {clipped[clippedCount]=first;clippedCount++;}
    if(firstInside!=lastInside) {let fraction=(middle-first[axis])/(last[axis]-first[axis]);if(fraction>0.0 && fraction<1.0) {var crossing=first+fraction*(last-first);crossing[axis]=middle;clipped[clippedCount]=crossing;clippedCount++;}}
   }
   // Exact collinear vertices carry no corner information and need not consume the vertex limit.
   var compact:array<vec2f,130>;var compactCount=0u;
   for(var vertex=0u;vertex<clippedCount;vertex++) {
    let previous=clipped[(vertex+clippedCount-1u)%clippedCount];let current=clipped[vertex];let next=clipped[(vertex+1u)%clippedCount];let incoming=current-previous;let outgoing=next-current;
    if(all(current==previous) || incoming.x*outgoing.y-incoming.y*outgoing.x==0.0) {continue;}
    compact[compactCount]=current;compactCount++;
   }
   if(compactCount<3u) {continue;}
   if(compactCount>128u) {exhausted=true;break;}
   for(var vertex=0u;vertex<compactCount;vertex++) {storePoint(pending,vertex,index,compact[vertex]);}
   queue[queueOffset+index*QUEUE_BASE+pending*260u+256u]=f32(compactCount);pending++;
  }
 }
 ${e===`count`?`leafCounts[leafCountsOffset+seed]=leaves;if(exhausted) {atomicStore(&exhaustedFlag[exhaustedFlagOffset],1u);}`:``}
}`}function I(e,t){let n=Math.max(1,e+2*t);return{seedPositions:n*128*8,seedPieces:n*16,splitQueue:33280*Math.min(n,P)*4,leafCountsAndScan:n*4}}var L=class{id;props;maximumVertices;constructor(n){let a=r(n,[`id`,`spatialContext`,`method`,`maximumSplits`,`maximumVertices`,`maximumWork`,`positions`,`ringOffsets`,`polygonOffsets`,`featureOffsets`,`output`]),s=Object.freeze({...a,spatialContext:a.spatialContext&&t(a.spatialContext),output:r(a.output,[`positions`,`pieces`,`status`])});this.id=s.id??`subdivide-polygons`,this.props=s,i(this.id,s.spatialContext),this.maximumVertices=s.maximumVertices??32,e(this.id,`method`,s.method===void 0?`convex`:s.method,[`convex`,`rectilinear`]),p(this.id,s);let c={id:this.id,contributor:`GPUSubdividePolygons`};v(s.positions,[`float32x2`],c,`positions`);for(let e of[`ringOffsets`,`polygonOffsets`,`featureOffsets`])v(s[e],[`uint32`],c,e),_(this.id,`${e}.length (including terminal offset)`,s[e].length);if(_(this.id,`maximumVertices`,this.maximumVertices,s.method===`rectilinear`?4:3,128),_(this.id,`maximumSplits`,s.maximumSplits??4096,1,65536),_(this.id,`positions`,s.positions.length,1,2147483647),v(s.output.positions,[`float32x2`],c,`output.positions`),v(s.output.pieces,[`uint32x4`],c,`output.pieces`),v(s.output.status,[`uint32x4`],c,`output.status`),s.output.positions.length!==s.output.pieces.length*this.maximumVertices||s.output.status.length!==1)throw Error(`Subdivision output capacity mismatch`);o(this.id,s.output,[[`positions`,`pieces`],[`status`]]),y(this.id,Object.values(s.output),[s.positions,s.ringOffsets,s.polygonOffsets,s.featureOffsets])}getCommandNodes(e){let{props:t,id:r,maximumVertices:i}=this;a(e,r,Object.fromEntries([t.positions,t.ringOffsets,t.polygonOffsets,t.featureOffsets,...Object.values(t.output)].map((e,t)=>[`binding.${t}`,e])));let o=t.polygonOffsets.length-1;if(o===0)return[R(e,r,t.output.pieces),d(e,{id:`${r}-empty-status`,operation:`GPUSubdividePolygons`,view:t.output.status,type:`u32`,value:`0u`})];if(m(e.device,r,t.positions.length,t.ringOffsets.length-1,o),s(e,r,{indices:Math.max(3,h(t.positions.length,t.ringOffsets.length-1,o))*4,polygonInfo:o*8,triangleOffsets:(o+1)*4,...t.method===`rectilinear`?I(t.positions.length,t.ringOffsets.length-1):{}}),t.method===`rectilinear`)return N(e,this);let c=t.polygonOffsets.length-1,l=Math.max(3,h(t.positions.length,t.ringOffsets.length-1,c)),p=n(e,`${r}-indices`,`uint32`,l),_=n(e,`${r}-valid`,`uint32`,c),v=n(e,`${r}-triangle-offsets`,`uint32`,c+1),y=n(e,`${r}-polygon-info`,`uint32`,Math.max(c*2,1)),S=Math.max(Math.floor(l/3),1),C=n(e,`${r}-consumed`,`uint32`,S),w=n(e,`${r}-piece-vertex-counts`,`uint32`,S),T=n(e,`${r}-piece-flags`,`uint32`,S),E=n(e,`${r}-piece-offsets`,`uint32`,S),D=n=>u(e,{id:`${r}-merge-${n}`,operation:`GPUSubdividePolygons`,variant:`convex-merge-${n}`,invocationCount:c,bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`indices`,view:p,type:`u32`,access:`read`},{name:`consumed`,view:C,type:`u32`,access:`read_write`},{name:`info`,view:y,type:`u32`,access:`read`},{name:`triangleOffsets`,view:v,type:`u32`,access:`read`},...n===`count`?[{name:`pieceVertexCounts`,view:w,type:`u32`,access:`read_write`}]:[{name:`pieceOffsets`,view:E,type:`u32`,access:`read`},{name:`outPositions`,view:t.output.positions,type:`f32`,access:`read_write`},{name:`pieces`,view:t.output.pieces,type:`u32`,access:`read_write`}]],declarations:`${b}
const MAXIMUM_VERTICES: u32 = ${i}u;
const PIECE_CAPACITY: u32 = ${t.output.pieces.length}u;
${x(`point`,`positions`)}
fn triangle(row: u32) -> vec3u { return vec3u(indices[indicesOffset + row * 3u] & 0x7fffffffu, indices[indicesOffset + row * 3u + 1u], indices[indicesOffset + row * 3u + 2u]); }
fn turn(first: u32, second: u32, third: u32) -> i32 {
  return orientSign(point(first), point(second), point(third));
}`,body:`let polygon = index;
if (info[infoOffset + polygon * 2u] != 0u) { return; }
let first = triangleOffsets[triangleOffsetsOffset + polygon];
let last = triangleOffsets[triangleOffsetsOffset + polygon + 1u];
let feature = info[infoOffset + polygon * 2u + 1u];
for (var seed = first; seed < last; seed++) {
  if (consumed[consumedOffset + seed] != 0u) { continue; }
    let initial = triangle(seed); let orientation = turn(initial.x, initial.y, initial.z);
    if (orientation == 0) { continue; }
    var boundary: array<u32, MAXIMUM_VERTICES>;
    boundary[0] = initial.x; boundary[1] = initial.y; boundary[2] = initial.z;
    var vertexCount = 3u;
    consumed[consumedOffset + seed] = 1u;
    loop {
      if (vertexCount >= MAXIMUM_VERTICES) { break; }
      var merged = false;
      for (var candidate = first; candidate < last; candidate++) {
        if (consumed[consumedOffset + candidate] != 0u) { continue; }
        let current = triangle(candidate);
        if (turn(current.x, current.y, current.z) == 0) { continue; }
        for (var edge = 0u; edge < vertexCount; edge++) {
          for (var side = 0u; side < 3u; side++) {
            if (boundary[edge] != current[(side + 1u) % 3u] || boundary[(edge + 1u) % vertexCount] != current[side]) { continue; }
            let inserted = current[(side + 2u) % 3u];
            var proposed: array<u32, MAXIMUM_VERTICES>;
            for (var vertex = 0u; vertex <= vertexCount; vertex++) {
              if (vertex <= edge) { proposed[vertex] = boundary[vertex]; }
              else if (vertex == edge + 1u) { proposed[vertex] = inserted; }
              else { proposed[vertex] = boundary[vertex - 1u]; }
            }
            var convex = true;
            for (var vertex = 0u; vertex <= vertexCount; vertex++) {
              let direction = turn(proposed[vertex], proposed[(vertex + 1u) % (vertexCount + 1u)], proposed[(vertex + 2u) % (vertexCount + 1u)]);
              if (direction == 2 || direction * orientation < 0) { convex = false; }
              if (vertex != edge + 1u && proposed[vertex] == inserted) { convex = false; }
            }
            if (!convex) { continue; }
            for (var vertex = 0u; vertex <= vertexCount; vertex++) { boundary[vertex] = proposed[vertex]; }
            vertexCount++; consumed[consumedOffset + candidate] = 1u; merged = true; break;
          }
          if (merged) { break; }
        }
        if (merged) { break; }
      }
      if (!merged) { break; }
    }
  ${n===`count`?`pieceVertexCounts[pieceVertexCountsOffset + seed] = vertexCount;`:`let required = pieceOffsets[pieceOffsetsOffset + seed];
  if (required < PIECE_CAPACITY) {
    pieces[piecesOffset + required * 4u] = vertexCount;
    pieces[piecesOffset + required * 4u + 1u] = feature;
    pieces[piecesOffset + required * 4u + 2u] = polygon;
    pieces[piecesOffset + required * 4u + 3u] = seed;
    for (var vertex = 0u; vertex < vertexCount; vertex++) {
      let value = point(boundary[vertex]); let destination = (required * MAXIMUM_VERTICES + vertex) * 2u;
      outPositions[outPositionsOffset + destination] = value.x; outPositions[outPositionsOffset + destination + 1u] = value.y;
    }
  }`}
}`});return[...new g({...t,id:`${r}-triangulation`,output:{indices:p,valid:_,triangleOffsets:v}}).getCommandNodes(e),R(e,r,t.output.pieces),u(e,{id:`${r}-polygon-info`,operation:`GPUSubdividePolygons`,variant:`polygon-info`,invocationCount:c,bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`indices`,view:p,type:`u32`,access:`read`},{name:`valid`,view:_,type:`u32`,access:`read`},{name:`triangleOffsets`,view:v,type:`u32`,access:`read`},{name:`featureOffsets`,view:t.featureOffsets,type:`u32`,access:`read`},{name:`info`,view:y,type:`u32`,access:`read_write`}],declarations:`${b}
${x(`point`,`positions`)}`,body:`var rejected = valid[validOffset + index] == 0u;
if (!rejected) {
  for (var candidate = triangleOffsets[triangleOffsetsOffset + index]; candidate < triangleOffsets[triangleOffsetsOffset + index + 1u]; candidate++) {
    let current = vec3u(indices[indicesOffset + candidate * 3u] & 0x7fffffffu, indices[indicesOffset + candidate * 3u + 1u], indices[indicesOffset + candidate * 3u + 2u]);
    if (orientSign(point(current.x), point(current.y), point(current.z)) == 2) { rejected = true; }
  }
}
// Largest feature whose first polygon is at or before this polygon (feature 0 is the default).
var low = 1u; var high = ${t.featureOffsets.length}u;
while (low < high) {
  let middle = (low + high) >> 1u;
  if (featureOffsets[featureOffsetsOffset + middle] <= index) { low = middle + 1u; } else { high = middle; }
}
info[infoOffset + index * 2u] = select(0u, 1u, rejected);
info[infoOffset + index * 2u + 1u] = low - 1u;`}),u(e,{id:`${r}-consumed-reset`,operation:`GPUSubdividePolygons`,variant:`convex-consumed-reset`,invocationCount:S,bindings:[{name:`indices`,view:p,type:`u32`,access:`read`},{name:`consumed`,view:C,type:`u32`,access:`read_write`},{name:`pieceVertexCounts`,view:w,type:`u32`,access:`read_write`}],body:`consumed[consumedOffset + index] = indices[indicesOffset + index * 3u] >> 31u;
pieceVertexCounts[pieceVertexCountsOffset + index] = 0u;`}),D(`count`),u(e,{id:`${r}-piece-flags`,operation:`GPUSubdividePolygons`,variant:`convex-piece-flags`,invocationCount:S,bindings:[{name:`pieceVertexCounts`,view:w,type:`u32`,access:`read`},{name:`pieceFlags`,view:T,type:`u32`,access:`read_write`}],body:`pieceFlags[pieceFlagsOffset + index] = select(0u, 1u, pieceVertexCounts[pieceVertexCountsOffset + index] != 0u);`}),...new f({id:`${r}-piece-scan`,input:T,output:E,mode:`exclusive`}).getCommandNodes(e),u(e,{id:`${r}-consumed-reset-write`,operation:`GPUSubdividePolygons`,variant:`convex-consumed-reset`,invocationCount:S,bindings:[{name:`indices`,view:p,type:`u32`,access:`read`},{name:`consumed`,view:C,type:`u32`,access:`read_write`},{name:`pieceVertexCounts`,view:w,type:`u32`,access:`read_write`}],body:`consumed[consumedOffset + index] = indices[indicesOffset + index * 3u] >> 31u;
pieceVertexCounts[pieceVertexCountsOffset + index] = 0u;`}),D(`write`),u(e,{id:`${r}-merge-status`,operation:`GPUSubdividePolygons`,variant:`convex-merge-status`,invocationCount:1,bindings:[{name:`pieceFlags`,view:T,type:`u32`,access:`read`},{name:`pieceOffsets`,view:E,type:`u32`,access:`read`},{name:`status`,view:t.output.status,type:`u32`,access:`read_write`}],declarations:`const PIECE_CAPACITY: u32 = ${t.output.pieces.length}u;`,body:`let required = pieceOffsets[pieceOffsetsOffset + ${S-1}u] + pieceFlags[pieceFlagsOffset + ${S-1}u];
status[statusOffset] = min(required, PIECE_CAPACITY); status[statusOffset + 1u] = required;
status[statusOffset + 2u] = select(0u, 1u, required > PIECE_CAPACITY); status[statusOffset + 3u] = 0u;`}),u(e,{id:`${r}-invalid-count`,operation:`GPUSubdividePolygons`,variant:`convex-invalid-count`,invocationCount:c,bindings:[{name:`info`,view:y,type:`u32`,access:`read`},{name:`status`,view:t.output.status,type:`atomic<u32>`,access:`read_write`}],body:`if (info[infoOffset + index * 2u] != 0u) { atomicAdd(&status[statusOffset + 3u], 1u); }`})]}};function R(e,t,n){return u(e,{id:`${t}-zero-pieces`,operation:`GPUSubdividePolygons`,variant:`zero-pieces`,invocationCount:n.length*4,bindings:[{name:`pieces`,view:n,type:`u32`,access:`read_write`}],body:`pieces[piecesOffset + index] = 0u;`})}var z=24,B={vertexCount:12,rows:2,columns:4},V=C({parameters:M,caption:`Each star split into convex pieces, one color per piece.`,createInputs:({seed:e,world:t})=>{let n=T(S(e),t,{...B,irregularity:.45});return{seed:e,world:t,set:n,...k(n,2)}},build(e,t,n){let r=E(e,t.set),i=n.maximumVertices,a=t.set.count*z,o=a*i,s=e.allocate(`piece-vertices`,`float32x2`,o),c=e.allocate(`pieces`,`uint32x4`,a);e.graph.add(new L({positions:r.positions.view,featureOffsets:r.featureOffsets.view,polygonOffsets:r.polygonOffsets.view,ringOffsets:r.ringOffsets.view,method:`convex`,maximumVertices:i,output:{positions:s.view,pieces:c.view,status:e.allocate(`status`,`uint32x4`,1).view}}));let l=e.allocate(`piece-edges`,`uint32x2`,o),u=e.allocate(`piece-categories`,`uint32`,o);return j(e,{id:`piece-rings`,invocationCount:o,bindings:[{name:`pieces`,buffer:c,access:`read`},{name:`edges`,buffer:l,access:`read_write`},{name:`categories`,buffer:u,access:`read_write`}],body:`let piece = index / ${i}u;
  let slot = index % ${i}u;
  let vertexCount = pieces[piecesOffset + piece * 4u];
  let isWritten = slot < vertexCount;
  edges[edgesOffset + index * 2u] = index;
  edges[edgesOffset + index * 2u + 1u] = select(index, piece * ${i}u + (slot + 1u) % max(vertexCount, 1u), isWritten);
  categories[categoriesOffset + index] = select(0xffffffffu, piece, isWritten);`}),{outputs:{...r,pieceVertices:s,edges:l,categories:u,pieces:c},update:e=>{let n=T(S(t.seed),t.world,{...B,irregularity:e.irregularity});w(n,t.drag),t.set=n,D(r,n)}}},interaction:{kind:`drag`,hint:`push a vertex inward`,rest:({inputs:e,toUnit:t})=>t(O(e)),resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=A(t,e,0,.4),o=t.drag?.feature??0,s=i(n.pieces),c=0;if(s)for(let e=0;e<s.length;e+=4)s[e]>0&&s[e+1]===o&&c++;return{rerun:!0,glyphs:a.glyphs,readout:`maximumVertices ${r.maximumVertices} · ${s?c:`...`} pieces`}}},rebuildOn:[`maximumVertices`],draw:({inputs:e,outputs:t})=>[{layer:`lines`,context:!0,segments:t.outline,count:e.set.outlineCount},{layer:`segments`,nodes:t.pieceVertices,edges:t.edges,values:t.categories,radius:2.2}]});export{V as default};