import{n as e,r as t}from"./analysis-validation-error-CvcPbFHS.js";import{r as n}from"./geometry-storage-validation-B30NLr5Y.js";import{n as r,t as i}from"./refinement-output-validation-o71PoGGY.js";import{a}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as o}from"./validate-outline-output-passes-BsmPd4Rg.js";import{i as s}from"./refinement-storage-validation-BWBLmr9Q.js";import{n as c}from"./gpu-snap-rounded-noding-D7UFzj9W.js";import{d as l,n as u}from"./construction-snapshot-DoJVhTks.js";import{t as d}from"./gpu-scan-DYqXBYCv.js";import{n as f,t as p}from"./gpu-make-valid-bJ7Mp1GP.js";import{n as m,r as h,t as g}from"./topology-status-Bc1c6AYr.js";import{O as _,d as v,h as y,j as b,l as x,w as S}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as C,u as w}from"./wgsl-kernel-nodes-fscJqtt3.js";import{b as T}from"./spatial-context-DmS4L1rK.js";import{i as E}from"./spatial-wgsl-point-helpers-DcOgpqmI.js";import{t as D}from"./half-up-rounding-C17gEbUF.js";import{t as O}from"./refinement-construction-snapshot-CjwlMh4N.js";function k(e){let{polygons:t,output:n,lattice:r}=e,i={lattice:r};for(let[e,t]of[[`output.polygons`,n.polygons],[`output.nodedSegments`,n.nodedSegments],[`output.nodedSegments.status`,n.nodedSegments.status],[`output.directedEdges`,n.directedEdges],[`output.directedEdges.status`,n.directedEdges.status],[`output.diagnostics`,n.diagnostics],[`output.status`,n.status]])for(let[n,r]of Object.entries(t))y(r)&&(i[`${e}.${n}`]=r);return{inputs:{"polygons.positions":t.positions,"polygons.ringOffsets":t.ringOffsets,"polygons.polygonOffsets":t.polygonOffsets,"polygons.featureOffsets":t.featureOffsets,"polygons.sourceIds":t.sourceIds},outputs:i}}var A=`${D}
fn normalizePrecisionCoordinate(value: f32, step: f32) -> f32 {
  let quotient = bitcast<f32>(bitcast<u32>(value / step));
  let certified = roundGridHalfUp(value, 0.0, step);
  let candidate = roundHalfUp(quotient);
  if (candidate == certified) { return quotient; }
  let increase = certified > candidate;
  let boundary = select(certified + 0.5, certified - 0.5, increase);
  let bits = bitcast<u32>(boundary);
  let nudged = bitcast<f32>(select(bits - 1u, bits + 1u, increase == (boundary > 0.0)));
  // Where the half boundary rounds onto an integer, one step past it leaves the certified cell.
  if (roundHalfUp(nudged) != certified) { return certified; }
  return nudged;
}
`,j=class{id;props;constructor(n){let a=u(n,[`id`,`spatialContext`,`polygons`,`intersectionCapacity`,`gridSize`,`lattice`,`mode`,`spatialSort`,`leafCapacity`,`output`]);this.id=a.id??`polygon-precision-reduction`;let o=u(a.output,[`nodedSegments`,`directedEdges`,`polygons`,`diagnostics`,`status`]),s=u(o.nodedSegments,[`endpoints`,`sourceFeatureIds`,`sourceRingIds`,`sourceEdgeIds`,`sourceStartParameters`,`sourceEndParameters`,`status`]),c=u(o.directedEdges,[`endpoints`,`sourceSegmentIds`,`sourceFeatureIds`,`twinIds`,`ringIds`,`flags`,`status`]),l=g(s.status),d=g(c.status);for(let[e,n]of[[`nodedSegments.status`,l],[`directedEdges.status`,d]])t(this.id,!(`requiredRingCount`in n),`output.${e}.requiredRingCount is final-only; use output.${e}.requiredCount for segments or output.status.requiredRingCount for final rings`);let f=g(o.status);for(let[e,t]of[[`nodedSegments.status`,l],[`directedEdges.status`,d],[`status`,f]])h(this.id,t,`output.${e}`);m(this.id,f);let p=Object.freeze({...a,...a.spatialContext?{spatialContext:O(a.spatialContext)}:{},polygons:u(a.polygons,[`kind`,`positions`,`ringOffsets`,`polygonOffsets`,`featureOffsets`,`sourceIds`]),output:Object.freeze({...o,nodedSegments:Object.freeze({...s,status:l}),directedEdges:Object.freeze({...c,status:d}),polygons:u(o.polygons,[`kind`,`positions`,`ringOffsets`,`polygonOffsets`,`featureOffsets`,`sourceIds`]),diagnostics:u(o.diagnostics,[`edgeClasses`,`closedRingCount`,`openChainCount`,`cutEdgeCount`,`dangleCount`,`unusedEdgeCount`]),status:f})});this.props=p,i({id:this.id,contributor:`GPUPolygonPrecisionReduction`},`gridSize`,p.gridSize,!0),e({id:this.id,contributor:`GPUPolygonPrecisionReduction`},`mode`,p.mode===void 0?`valid-output`:p.mode,[`valid-output`,`keep-collapsed`]),b(p.lattice,[`float32`],`${this.id} lattice`,{id:this.id,contributor:`GPUPolygonPrecisionReduction`}),r({id:this.id,contributor:`GPUPolygonPrecisionReduction`},`lattice`,p.lattice,4,`[originX, originY, actualGridSize, 0]`);let{inputs:_,outputs:v}=k(p);S(this.id,v,_)}getCommandNodes(e){let{props:t,id:n}=this,{inputs:r,outputs:i}=k(t);a(e,n,{...r,...i});let o=t.polygons.ringOffsets.length-1,u=t.polygons.positions.length+2*o,m=u+t.intersectionCapacity,h=t.output.nodedSegments.endpoints.length,g=Math.max(h+u,2*m),y=t.output.polygons.ringOffsets.length-1;_(n,`closed positions rows + intersectionCapacity`,m,c(e.device,0)),s(e,n,{closedPositions:u*8,closedOffsets:(o+1)*4,hotPixelSegmentTables:m*128,crossingTerms:t.intersectionCapacity*8*4,candidateListsAndScan:g*2*4,nodedLatticeEndpoints:h*16,parityRecords:h*5*4,parityHierarchy:(2*v(h)-1)*8,ringBoundsAndProbes:y*16,ringShellRecords:y*3*4,ringShellHierarchy:(2*v(y)-1)*8,...t.leafCapacity?{requestedHierarchy:(2*t.leafCapacity-1)*8}:{}});let b=t.polygons.ringOffsets.length-1,S=l(e,`${n}-closed-positions`,`float32x2`,t.polygons.positions.length+b),T=l(e,`${n}-closed-offsets`,`uint32`,b+1),D=l(e,`${n}-closed-lengths`,`uint32`,b+1),O=l(e,`${n}-nonempty`,`uint32`,1),j=w(t.gridSize),M=[C(e,{id:`${n}-close-lengths`,operation:`GPUPolygonPrecisionReduction`,variant:`closed-lengths`,invocationCount:b+1,bindings:[{name:`positions`,view:t.polygons.positions,type:`f32`,access:`read`},{name:`offsets`,view:t.polygons.ringOffsets,type:`u32`,access:`read`},{name:`lengths`,view:D,type:`u32`,access:`read_write`}],declarations:`${E(`point`,`positions`)}`,body:`var length = 0u;
if (index < ${b}u) {
  let first = offsets[offsetsOffset + index]; let last = offsets[offsetsOffset + index + 1u];
  length = last - first;
  if (last > first && any(point(first) != point(last - 1u))) { length++; }
}
lengths[lengthsOffset + index] = length;`}),...new d({id:`${n}-close-scan`,input:D,output:T,mode:`exclusive`}).getCommandNodes(e),C(e,{id:`${n}-close-rings`,operation:`GPUPolygonPrecisionReduction`,variant:`close-rings`,invocationCount:b,bindings:[{name:`positions`,view:t.polygons.positions,type:`f32`,access:`read`},{name:`offsets`,view:t.polygons.ringOffsets,type:`u32`,access:`read`},{name:`outPositions`,view:S,type:`f32`,access:`read_write`},{name:`outOffsets`,view:T,type:`u32`,access:`read`}],declarations:`${E(`point`,`positions`)}
${A}
fn writePoint(vertex: u32, value: vec2f) { outPositions[outPositionsOffset + vertex * 2u] = normalizePrecisionCoordinate(value.x, ${j}); outPositions[outPositionsOffset + vertex * 2u + 1u] = normalizePrecisionCoordinate(value.y, ${j}); }`,body:`var written = outOffsets[outOffsetsOffset + index];
let first = offsets[offsetsOffset + index]; let last = offsets[offsetsOffset + index + 1u];
for (var vertex = first; vertex < last; vertex++) { writePoint(written, point(vertex)); written++; }
if (last > first && any(point(first) != point(last - 1u))) { writePoint(written, point(first)); }`})],N=new p({...t,id:n,polygons:{...t.polygons,positions:S,ringOffsets:T},precision:{vertexTolerance:.25,storage:`float32`,predicates:`exact-or-uncertain`},snapRounding:{gridSize:1,lattice:t.lattice}}),P=f(e,N,r=>C(e,{id:`${n}-correct-snap-input`,operation:`GPUPolygonPrecisionReduction`,variant:`correct-snap-input`,invocationCount:u,bindings:[{name:`positions`,view:t.polygons.positions,type:`f32`,access:`read`},{name:`originalOffsets`,view:t.polygons.ringOffsets,type:`u32`,access:`read`},{name:`closedOffsets`,view:T,type:`u32`,access:`read`},{name:`lattice`,view:t.lattice,type:`f32`,access:`read`},{name:`snapPositions`,view:r,type:`f32`,access:`read_write`}],declarations:`${E(`point`,`positions`)}
${A}`,body:`var ring = 0u; var high = ${b}u;
while (ring + 1u < high) {
  let middle = (ring + high) / 2u;
  if (closedOffsets[closedOffsetsOffset + middle] + middle <= index) { ring = middle; } else { high = middle; }
}
let first = closedOffsets[closedOffsetsOffset + ring]; let last = closedOffsets[closedOffsetsOffset + ring + 1u];
var closedRow = index - ring;
if (index < first + ring || closedRow >= last) { closedRow = first; }
let originalFirst = originalOffsets[originalOffsetsOffset + ring]; let originalLast = originalOffsets[originalOffsetsOffset + ring + 1u];
var originalRow = originalFirst + closedRow - first;
if (originalRow >= originalLast) { originalRow = originalFirst; }
if (originalLast <= originalFirst) { return; }
let value = point(originalRow);
let cell = lattice[latticeOffset + 2u]; let step = ${j} * cell;
snapPositions[snapPositionsOffset + index * 2u] = normalizePrecisionCoordinate(value.x, step) * cell;
snapPositions[snapPositionsOffset + index * 2u + 1u] = normalizePrecisionCoordinate(value.y, step) * cell;`}));return[...M,...P,C(e,{id:`${n}-original-edge-rows`,operation:`GPUPolygonPrecisionReduction`,variant:`original-edge-rows`,invocationCount:h,bindings:[{name:`count`,view:t.output.nodedSegments.status.count,type:`u32`,access:`read`},{name:`sourceRings`,view:t.output.nodedSegments.sourceRingIds,type:`u32`,access:`read`},{name:`sourceEdges`,view:t.output.nodedSegments.sourceEdgeIds,type:`u32`,access:`read_write`},{name:`closedOffsets`,view:T,type:`u32`,access:`read`},{name:`originalOffsets`,view:t.polygons.ringOffsets,type:`u32`,access:`read`}],body:`if (index >= count[countOffset]) { return; }
let ring = sourceRings[sourceRingsOffset + index];
if (ring >= ${b}u) { return; }
sourceEdges[sourceEdgesOffset + index] = sourceEdges[sourceEdgesOffset + index] - closedOffsets[closedOffsetsOffset + ring] + originalOffsets[originalOffsetsOffset + ring];`}),C(e,{id:`${n}-clear-nonempty`,operation:`GPUPolygonPrecisionReduction`,invocationCount:1,bindings:[{name:`nonempty`,view:O,type:`u32`,access:`read_write`}],body:`nonempty[nonemptyOffset]=0u;`}),C(e,{id:`${n}-flag-nonempty`,operation:`GPUPolygonPrecisionReduction`,invocationCount:b,bindings:[{name:`offsets`,view:t.polygons.ringOffsets,type:`u32`,access:`read`},{name:`nonempty`,view:O,type:`atomic<u32>`,access:`read_write`}],body:`if(offsets[offsetsOffset+index]!=offsets[offsetsOffset+index+1u]) {atomicOr(&nonempty[nonemptyOffset],1u);}`}),...[t.output.status,t.output.nodedSegments.status,t.output.directedEdges.status].map((r,i)=>{let a=x(r);return C(e,{id:`${n}-empty-status-${i}`,operation:`GPUPolygonPrecisionReduction`,invocationCount:1,bindings:[{name:`nonempty`,view:O,type:`u32`,access:`read`},{name:`emptyLattice`,view:t.lattice,type:`f32`,access:`read_write`},...a.map((e,t)=>({name:`status${t}`,view:e,type:`u32`,access:`read_write`}))],body:`if(nonempty[nonemptyOffset]!=0u) {return;}
emptyLattice[emptyLatticeOffset] = 0.0; emptyLattice[emptyLatticeOffset + 1u] = 0.0; emptyLattice[emptyLatticeOffset + 2u] = 1.0; emptyLattice[emptyLatticeOffset + 3u] = 0.0;
${a.map((e,t)=>`status${t}[status${t}Offset] = 0u;`).join(`
`)}`})}),...[t.output.polygons.positions,t.output.nodedSegments.endpoints,t.output.directedEdges.endpoints].map((r,i)=>C(e,{id:`${n}-restore-grid-${i}`,operation:`GPUPolygonPrecisionReduction`,invocationCount:r.length*(r.format===`float32x2`?2:4),bindings:[{name:`values`,view:r,type:`f32`,access:`read_write`}],body:`values[valuesOffset + index] *= ${w(t.gridSize)};`})),C(e,{id:`${n}-restore-lattice`,operation:`GPUPolygonPrecisionReduction`,invocationCount:3,bindings:[{name:`lattice`,view:t.lattice,type:`f32`,access:`read_write`}],body:`lattice[latticeOffset + index] *= ${w(t.gridSize)};`})]}},M=`${D}
fn oddFloatSignificand(value: f32) -> vec2i {
  let bits = bitcast<u32>(value);
  let biased = (bits >> 23u) & 255u;
  var significand = (bits & 8388607u) | select(8388608u, 0u, biased == 0u);
  var exponent = select(i32(biased) - 150, -149, biased == 0u);
  for (var shift = 0u; shift < 24u && significand != 0u && (significand & 1u) == 0u; shift++) {
    significand = significand >> 1u; exponent++;
  }
  return vec2i(i32(significand), exponent);
}
fn isExactGridMultiple(value: f32, step: f32) -> bool {
  if (value == 0.0) { return true; }
  let numerator = oddFloatSignificand(value);
  let denominator = oddFloatSignificand(step);
  return u32(numerator.x) % u32(denominator.x) == 0u && numerator.y >= denominator.y;
}
fn roundLineGridCoordinate(value: f32, step: f32) -> f32 {
  let large = (bitcast<u32>(value / step) & 0x7fffffffu) >= 0x4b800000u;
  if (large && (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u && isExactGridMultiple(value, step)) {
    return value;
  }
  return roundGridHalfUp(value, 0.0, step) * step;
}
`,N=class{id;props;spatialContext;constructor(t){this.id=t.id??`line-precision-reduction`,t={...t,...t.spatialContext?{spatialContext:O(t.spatialContext)}:{},output:{...t.output}},this.props=t,i({id:this.id,contributor:`GPULinePrecisionReduction`},`gridSize`,t.gridSize,!0),e({id:this.id,contributor:`GPULinePrecisionReduction`},`mode`,t.mode,[`valid-output`,`keep-collapsed`]),this.spatialContext=T(this.id,t.spatialContext);for(let[e,n]of[[`positions`,t.positions],[`output.positions`,t.output.positions]])b(n,[`float32x2`],`${this.id} ${e}`,{id:this.id,contributor:`GPULinePrecisionReduction`});for(let[e,n]of[[`lineOffsets`,t.lineOffsets],[`output.lineOffsets`,t.output.lineOffsets],[`output.status`,t.output.status]])b(n,[`uint32`],`${this.id} ${e}`,{id:this.id,contributor:`GPULinePrecisionReduction`});r({id:this.id,contributor:`GPULinePrecisionReduction`},`output.positions`,t.output.positions,t.positions.length,`positions.length`,!0),r({id:this.id,contributor:`GPULinePrecisionReduction`},`output.lineOffsets`,t.output.lineOffsets,t.lineOffsets.length,`lineOffsets.length`),r({id:this.id,contributor:`GPULinePrecisionReduction`},`output.status`,t.output.status,t.lineOffsets.length-1,`lineOffsets.length - 1`),o(this.id,t.output,[[`positions`,`lineOffsets`],[`status`]]),n(this.id,[t.output.lineOffsets],[t.output.positions]),S(this.id,Object.values(t.output),[t.positions,t.lineOffsets])}getCommandNodes(e){let{props:t,id:n}=this;a(e,n,Object.fromEntries([t.positions,t.lineOffsets,...Object.values(t.output)].map((e,t)=>[`binding.${t}`,e]))),s(e,n,{staged:t.positions.length*8,keptCountsAndScan:t.lineOffsets.length*4});let r=t.lineOffsets.length-1,i=l(e,`${n}-staged`,`float32x2`,Math.max(t.positions.length,1)),o=l(e,`${n}-kept-counts`,`uint32`,r+1);return[C(e,{id:`${n}-reduce`,operation:`GPULinePrecisionReduction`,variant:`round-lines`,invocationCount:r+1,bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`offsets`,view:t.lineOffsets,type:`u32`,access:`read`},{name:`outPositions`,view:i,type:`f32`,access:`read_write`},{name:`keptCounts`,view:o,type:`u32`,access:`read_write`},{name:`status`,view:t.output.status,type:`u32`,access:`read_write`}],declarations:`${M}
const GRID: f32 = ${w(t.gridSize)};
${E(`point`,`positions`)}
fn writePoint(vertex: u32, value: vec2f) { outPositions[outPositionsOffset + vertex * 2u] = value.x; outPositions[outPositionsOffset + vertex * 2u + 1u] = value.y; }`,body:`if (index == ${r}u) { keptCounts[keptCountsOffset + index] = 0u; return; }
let line = index;
let first = min(offsets[offsetsOffset + line], ${t.positions.length}u);
let last = min(offsets[offsetsOffset + line + 1u], ${t.positions.length}u);
var kept = 0u; var previous = vec2f(0.0); var invalid = false;
for (var vertex = first; vertex < last; vertex++) {
  let value = point(vertex);
  if (any((bitcast<vec2u>(value) & vec2u(0x7f800000u)) == vec2u(0x7f800000u))) { invalid = true; }
  // Round half up from the exact fraction. floor(scaled + 0.5) is wrong in f32 wherever the sum
  // is inexact: odd integers from 2^23 move to the even neighbour, and 0.49999997 rounds to 1.
  let rounded = vec2f(roundLineGridCoordinate(value.x, GRID), roundLineGridCoordinate(value.y, GRID));
  if (any((bitcast<vec2u>(rounded) & vec2u(0x7f800000u)) == vec2u(0x7f800000u))) { invalid = true; }
  if (kept == 0u || any(rounded != previous)) { writePoint(first + kept, rounded); previous = rounded; kept++; }
}
var resultStatus = 0u;
if (invalid) { kept = 0u; resultStatus = 3u; }
else if (kept == 1u) {
  ${t.mode===`keep-collapsed`?`if (last - first >= 2u) { writePoint(first + 1u, previous); kept = 2u; resultStatus = 2u; } else { kept = 0u; resultStatus = 1u; }`:`kept = 0u; resultStatus = 1u;`}
}
keptCounts[keptCountsOffset + line] = kept; status[statusOffset + line] = resultStatus;`}),...new d({id:`${n}-scan`,input:o,output:t.output.lineOffsets,mode:`exclusive`}).getCommandNodes(e),C(e,{id:`${n}-compact`,operation:`GPULinePrecisionReduction`,variant:`compact-lines`,invocationCount:r,bindings:[{name:`offsets`,view:t.lineOffsets,type:`u32`,access:`read`},{name:`staged`,view:i,type:`f32`,access:`read`},{name:`keptCounts`,view:o,type:`u32`,access:`read`},{name:`outOffsets`,view:t.output.lineOffsets,type:`u32`,access:`read`},{name:`outPositions`,view:t.output.positions,type:`f32`,access:`read_write`}],body:`let first = min(offsets[offsetsOffset + index], ${t.positions.length}u);
let destination = outOffsets[outOffsetsOffset + index];
for (var vertex = 0u; vertex < keptCounts[keptCountsOffset + index]; vertex++) {
  outPositions[outPositionsOffset + (destination + vertex) * 2u] = staged[stagedOffset + (first + vertex) * 2u];
  outPositions[outPositionsOffset + (destination + vertex) * 2u + 1u] = staged[stagedOffset + (first + vertex) * 2u + 1u];
}`})]}};export{j as n,N as t};