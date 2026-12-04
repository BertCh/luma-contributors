import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./s2-covering-option-validation-Bi1dSWQ9.js";import{t as n}from"./gpu-scan-DYqXBYCv.js";import{c as r,d as i,n as a}from"./construction-snapshot-DoJVhTks.js";import{t as o}from"./dggs-DHUGOOTR.js";import{c as s,n as c,s as l}from"./spherical-limits-D3n_fm7G.js";import{b as u}from"./spatial-context-DmS4L1rK.js";import{s as d,u as f}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as p,O as m,_ as h,j as g,v as _,w as v}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as y,n as b,r as x,t as S}from"./s2-covering-support-Dggs18Wm.js";import{i as C,r as w}from"./cell-dispatch-validation--MeYF3T2.js";import{n as T}from"./define-run-CmSjKmXo.js";import{M as E,N as D,d as O,s as k}from"./pointer-overlay-BrluZLp7.js";import{r as A,t as j}from"./point-observations-CeqP-hIo.js";import{t as M}from"./cells-CRsd45TB.js";import{n as N,t as P}from"./polygons--0zAAHu9.js";import{kg as F}from"./entry-preview-BpX85BBF.js";var I=4294967295,L=15,R=1e-6,z=.01,B=1e-6,V=6,H=8,U=64;function W(e){let t=a(e,[`id`,`spatialContext`,`caps`,`level`,`mode`,`capacity`,`tolerance`,`refinement`,`frontierCapacity`,`output`]);return Object.freeze({...t,output:a(t.output,[`cells`,`counts`,`status`]),...t.spatialContext?{spatialContext:r(t.spatialContext)}:{}})}var G=class{id;spatialContext;frontierCapacity;estimatedCommandNodeCount;props;constructor(n){let r=W(n);this.props=r,this.id=r.id??`s2-cap-covering`,this.spatialContext=u(this.id,r.spatialContext??c,l),g(r.caps,[`float32x4`],this.id),g(r.output.cells,[`uint32x2`],this.id),g(r.output.counts,[`uint32x2`],this.id),g(r.output.status,[`uint32`],this.id),h(this.id,`output.cells components`,r.output.cells.length*2,0,I),h(this.id,`caps components`,r.caps.length*4,0,I),t(this.id,r,[`uniform`,`level-synchronous`]);let i=r.refinement===`level-synchronous`;h(this.id,`level`,r.level,0,i?L:8),h(this.id,`capacity`,r.capacity,1,Math.min(I,6*4**r.level)),e(this.id,r.output.cells.length===r.caps.length*r.capacity&&r.output.counts.length===r.caps.length&&r.output.status.length===r.caps.length,`output.cells must hold caps times capacity entries, and output.counts and output.status one entry per cap`),s(this.id,r.tolerance??1e-5,R,z),this.frontierCapacity=r.frontierCapacity??H*r.capacity+U,i?(h(this.id,`frontierCapacity`,this.frontierCapacity,Math.max(r.capacity,V),4294967295),m(this.id,`caps times frontierCapacity`,r.caps.length*this.frontierCapacity,2**24)):e(this.id,r.frontierCapacity===void 0,`frontierCapacity needs refinement 'level-synchronous'`),this.estimatedCommandNodeCount=i?4+(r.level+1)*(2+b(r.caps.length*this.frontierCapacity+1)):1,_(this.id,this.estimatedCommandNodeCount),C(this.id,r.output,i?[{counts:r.output.counts,status:r.output.status}]:[r.output]),v(this.id,Object.values(r.output),[r.caps])}getCommandNodes(e){let{props:t,id:n}=this,r=t.refinement===`level-synchronous`,i=t.caps.length*this.frontierCapacity;if(w(e,n,{caps:t.caps,...t.output},r?[[`frontier scratch`,i*8],[`count and offset scratch`,(i+1)*4],[`list count scratch`,t.caps.length*4]]:[]),r&&x(e,n,t.level+1),p(n,e,[t.caps,...Object.values(t.output)]),t.refinement===`level-synchronous`)return this.getLevelSynchronousNodes(e);let a=f(t.tolerance??1e-5);return[d(e,{id:n,operation:`GPUS2CapCovering`,variant:t.mode??`exterior`,invocationCount:t.caps.length,bindings:[{name:`caps`,view:t.caps,type:`f32`,access:`read`},{name:`cells`,view:t.output.cells,type:`u32`,access:`read_write`},{name:`counts`,view:t.output.counts,type:`u32`,access:`read_write`},{name:`status`,view:t.output.status,type:`u32`,access:`read_write`}],declarations:`${o.source}\n${y}`,body:`let offset = capsOffset + index * 4u; let center = vec3f(caps[offset], caps[offset + 1u], caps[offset + 2u]); let radius = caps[offset + 3u];
var failure = 0u; var count = 0u;
if ((bitcast<u32>(dot(center, center)) & 0x7f800000u) == 0x7f800000u || (bitcast<u32>(radius) & 0x7f800000u) == 0x7f800000u || abs(dot(center, center) - 1.0) > 1e-4 || radius < 0.0 || radius > 3.1415928) { failure = 1u; }
if (failure == 0u) {
  for (var candidate = 0u; candidate < ${6*4**t.level}u; candidate++) {
    let face = candidate / ${4**t.level}u; let position = candidate % ${4**t.level}u;
    let cell = dggs_u64_shift_left(vec2u(0u, face), 61u) | dggs_u64_shift_left(vec2u(0u, position), ${61-2*t.level}u) | dggs_u64_shift_left(vec2u(0u, 1u), ${60-2*t.level}u);
    let selected = ${t.mode===`interior`?`3.141592653589793 - s2AnalysisDistance(cell, -center) <= radius - ${a}`:`s2AnalysisDistance(cell, center) <= radius + ${a}`};
    if (selected) {
      if (count < ${t.capacity}u) { let output = cellsOffset + (index * ${t.capacity}u + count) * 2u; cells[output] = cell.y; cells[output + 1u] = cell.x; }
      count += 1u;
    }
  }
}
for (var slot = min(count, ${t.capacity}u); slot < ${t.capacity}u; slot++) { let output = cellsOffset + (index * ${t.capacity}u + slot) * 2u; cells[output] = 0u; cells[output + 1u] = 0u; }
if (count > ${t.capacity}u) { failure |= 2u; }
counts[countsOffset + index * 2u] = min(count, ${t.capacity}u); counts[countsOffset + index * 2u + 1u] = count; status[statusOffset + index] = failure;`})]}getLevelSynchronousNodes(e){let{props:t,id:r,frontierCapacity:a}=this,s=`GPUS2CapCovering`,c=`${t.mode??`exterior`}-level-synchronous`,l=t.caps.length,u=l*a,p=t.level+1,m=f(t.tolerance??1e-5),h=f(B),g=S(e,r,p),_=[i(e,`${r}-frontier-a`,`uint32x2`,u),i(e,`${r}-frontier-b`,`uint32x2`,u)],v=i(e,`${r}-round-counts`,`uint32`,u+1),b=i(e,`${r}-round-offsets`,`uint32`,u+1),x=i(e,`${r}-list-counts`,`uint32`,l),C=[...g.nodes,d(e,{id:`${r}-start`,operation:s,variant:c,invocationCount:l,bindings:[{name:`caps`,view:t.caps,type:`f32`,access:`read`},{name:`list`,view:_[0],type:`u32`,access:`read_write`},{name:`counts`,view:v,type:`u32`,access:`read_write`},{name:`listCounts`,view:x,type:`u32`,access:`read_write`},{name:`status`,view:t.output.status,type:`u32`,access:`read_write`}],body:`let offset = capsOffset + index * 4u; let center = vec3f(caps[offset], caps[offset + 1u], caps[offset + 2u]); let radius = caps[offset + 3u];
var failure = 0u;
if ((bitcast<u32>(dot(center, center)) & 0x7f800000u) == 0x7f800000u || (bitcast<u32>(radius) & 0x7f800000u) == 0x7f800000u || abs(dot(center, center) - 1.0) > 1e-4 || radius < 0.0 || radius > 3.1415928) { failure = 1u; }
status[statusOffset + index] = failure; listCounts[listCountsOffset + index] = select(6u, 0u, failure != 0u);
if (failure == 0u) {
  for (var face = 0u; face < 6u; face++) {
    let row = (index * ${a}u + face) * 2u;
    list[listOffset + row] = 0u; list[listOffset + row + 1u] = (2u * face + 1u) << 28u;
  }
}
if (index == 0u) { counts[countsOffset + ${u}u] = 0u; }`})];for(let i=0;i<p;i++){let l=_[i%2],f=_[(i+1)%2];C.push(d(e,{id:`${r}-classify-${i}`,operation:s,variant:c,invocationCount:u,bindings:[{name:`roundParameters`,view:g.slots[i],type:`u32`,access:`read`},{name:`caps`,view:t.caps,type:`f32`,access:`read`},{name:`list`,view:l,type:`u32`,access:`read`},{name:`counts`,view:v,type:`u32`,access:`read_write`},{name:`listCounts`,view:x,type:`u32`,access:`read`}],declarations:`${o.source}\n${y}`,body:`let capIndex = index / ${a}u; let slot = index % ${a}u;
var count = 0u;
if (slot < min(listCounts[listCountsOffset + capIndex], ${a}u)) {
  let offset = capsOffset + capIndex * 4u; let center = vec3f(caps[offset], caps[offset + 1u], caps[offset + 2u]); let radius = caps[offset + 3u];
  ${t.mode===`interior`?`if (radius <= ${m}) { counts[countsOffset + index] = 0u; return; }`:``}
  let cell = vec2u(list[listOffset + index * 2u + 1u], list[listOffset + index * 2u]);
  let nearest = s2AnalysisDistance(cell, center);
  if (roundParameters[roundParametersOffset] == ${t.level}u) {
    let selected = ${t.mode===`interior`?`3.141592653589793 - s2AnalysisDistance(cell, -center) <= radius - ${m}`:`nearest <= radius + ${m}`};
    count = select(0u, 1u, selected);
  } else {
    // A child is no closer to the cap than its parent, so the parent bounds every descendant.
    let kept = nearest <= radius ${t.mode===`interior`?`-`:`+`} ${m} + ${h};
    count = select(0u, 4u, kept);
  }
}
counts[countsOffset + index] = count;`}),...new n({id:`${r}-scan-${i}`,input:v,output:b,mode:`exclusive`}).getCommandNodes(e),d(e,{id:`${r}-write-${i}`,operation:s,variant:c,invocationCount:u,bindings:[{name:`source`,view:l,type:`u32`,access:`read`},{name:`destination`,view:f,type:`u32`,access:`read_write`},{name:`counts`,view:v,type:`u32`,access:`read`},{name:`offsets`,view:b,type:`u32`,access:`read`},{name:`listCounts`,view:x,type:`u32`,access:`read_write`},{name:`status`,view:t.output.status,type:`atomic<u32>`,access:`read_write`}],declarations:o.source,body:`let capIndex = index / ${a}u; let slot = index % ${a}u;
let base = offsets[offsetsOffset + capIndex * ${a}u];
let count = counts[countsOffset + index]; let start = offsets[offsetsOffset + index] - base;
if (slot == 0u) {
  // The next list length is unclamped so a frontier overflow stays visible.
  let total = offsets[offsetsOffset + (capIndex + 1u) * ${a}u] - base;
  listCounts[listCountsOffset + capIndex] = total;
  if (total > ${a}u) { atomicOr(&status[statusOffset + capIndex], 4u); }
}
if (count != 0u) {
  let cell = vec2u(source[sourceOffset + index * 2u + 1u], source[sourceOffset + index * 2u]);
  let row = capIndex * ${a}u + start;
  if (count == 1u) {
    if (start < ${a}u) { destination[destinationOffset + row * 2u] = cell.y; destination[destinationOffset + row * 2u + 1u] = cell.x; }
  } else {
    let level = dggs_s2_get_level(cell);
    let marker = dggs_u64_shift_left(vec2u(0u, 1u), 2u * (30u - level)); let childMarker = dggs_u64_shift_right(marker, 2u);
    var child = dggs_u64_add(dggs_u64_subtract(cell, marker), childMarker); let step = dggs_u64_shift_left(childMarker, 1u);
    for (var childSlot = 0u; childSlot < 4u; childSlot++) {
      if (start + childSlot < ${a}u) { destination[destinationOffset + (row + childSlot) * 2u] = child.y; destination[destinationOffset + (row + childSlot) * 2u + 1u] = child.x; }
      child = dggs_u64_add(child, step);
    }
  }
}`}))}let w=_[p%2];return C.push(d(e,{id:`${r}-cells`,operation:s,variant:c,invocationCount:l*t.capacity,bindings:[{name:`list`,view:w,type:`u32`,access:`read`},{name:`listCounts`,view:x,type:`u32`,access:`read`},{name:`status`,view:t.output.status,type:`u32`,access:`read`},{name:`cells`,view:t.output.cells,type:`u32`,access:`read_write`}],body:`let capIndex = index / ${t.capacity}u; let slot = index % ${t.capacity}u;
var low = 0u; var high = 0u;
if ((status[statusOffset + capIndex] & 5u) == 0u && slot < min(listCounts[listCountsOffset + capIndex], ${a}u)) {
  let row = (capIndex * ${a}u + slot) * 2u; low = list[listOffset + row]; high = list[listOffset + row + 1u];
}
cells[cellsOffset + index * 2u] = low; cells[cellsOffset + index * 2u + 1u] = high;`}),d(e,{id:`${r}-publish`,operation:s,variant:c,invocationCount:l,bindings:[{name:`listCounts`,view:x,type:`u32`,access:`read`},{name:`counts`,view:t.output.counts,type:`u32`,access:`read_write`},{name:`status`,view:t.output.status,type:`u32`,access:`read_write`}],body:`var failure = status[statusOffset + index]; var written = 0u; var required = 0u;
if ((failure & 5u) == 0u) {
  required = listCounts[listCountsOffset + index]; written = min(required, ${t.capacity}u);
  if (required > ${t.capacity}u) { failure |= 2u; }
}
counts[countsOffset + index * 2u] = written; counts[countsOffset + index * 2u + 1u] = required; status[statusOffset + index] = failure;`})),C}},K=256,q=k(F,`radius`),J=Math.cos((j[1]+j[3])/2*Math.PI/180),Y=Math.PI/180,X=T({parameters:F,geographicWindow:j,caption:`S2 covers for hypothetical search radii around three observed Honshu epicenters.`,createInputs:()=>{let e=A([[141.2,36.6],[142.3,37.5],[141.6,38.1]]);return{centers:e,index:D(e.flat()),held:-1}},build(e,t,n){let r=t.centers.length,i=e.allocate(`caps`,`float32x4`,r),a=e.allocate(`cap-outline`,`float32x4`,r*64),o=e.allocate(`cells`,`uint32x2`,r*K),s=e.allocate(`counts`,`uint32x2`,r),c=e.allocate(`cap-status`,`uint32`,r);return e.graph.add(new G({caps:i.view,level:n.level,mode:n.mode===0?`exterior`:`interior`,capacity:K,output:{cells:o.view,counts:s.view,status:c.view}})),{outputs:{outline:a,counts:s,sources:e.upload(`sources`,`uint32`,Uint32Array.from({length:r*K},(e,t)=>Math.floor(t/K))),fill:M(e,`s2`,o)},update:e=>{i.write(Float32Array.from(t.centers.flatMap(([t,n])=>[...N(t,n),e.radius*Y]))),a.write(Float32Array.from(t.centers.flatMap(t=>[...P(t,e.radius)])))}}},rebuildOn:[`level`,`mode`],interaction:{kind:`reach`,hint:`set the cap radius`,rest:({toUnit:e,inputs:t})=>{let[n,r]=t.centers[0];return e([n+q.default/J,r])},resolve(e,{inputs:t,outputs:n,values:r,peek:i}){t.held=E(t.index,e.x,e.y,t.held);let[a,o]=t.centers[t.held],s=Math.hypot((e.x-a)*J,e.y-o),c=O(q,s),l=i(n.counts);return{values:{radius:c},glyphs:[{shape:`line`,from:[a,o],to:[e.x,e.y]},{shape:`dot`,at:[a,o]},{shape:`crosshair`,at:[e.x,e.y],size:6}],readout:`cap radius ${c.toFixed(2)}° · ${l?l[t.held*2]:`…`} cells at level ${r.level}`}}},draw:({outputs:e})=>[{layer:`polygons`,positions:e.fill.boundaries,indices:e.fill.indices,owners:e.fill.owners,values:e.sources,triangleCount:e.fill.triangleCount,alpha:.7},{layer:`triangles`,positions:e.fill.boundaries,triangles:e.fill.wireframe,count:e.fill.wireframeCount,radius:1,color:[1,1,1,.5]},{layer:`lines`,context:!0,segments:e.outline,radius:1.8}]});export{X as default};