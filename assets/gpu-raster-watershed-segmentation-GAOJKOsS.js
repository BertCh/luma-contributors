import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{r as t}from"./raster-storage-preflight-7PdhsIKy.js";import{d as n,n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{n as a}from"./raster-grid-metadata-DO6MhI3g.js";import{O as o,_ as s,l as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as l}from"./status-MPS6789t.js";import{b as u,c as d,d as f,i as p,r as m}from"./raster-band-utils-CSuUYOxG.js";import{s as h}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as g}from"./raster-watershed-forest-fbPyud6n.js";import{a as _,i as v,o as y,r as b,s as x}from"./raster-expansion-utils-Cvwnu3CN.js";var S=16384,C=1073741823,w=32;function T(t,n,r){let{method:i,connectivity:a,maximumSteps:c,maximumIterations:l}=r;if(e(t,i===void 0||[`fifo`,`scikit-image`,`minimum-spanning-forest`].includes(i),`method must be 'fifo', 'scikit-image' or 'minimum-spanning-forest'`),e(t,a===void 0||a===4||a===8,`connectivity must be 4 or 8`),i===`minimum-spanning-forest`){o(t,`grid cells`,n,C),e(t,c===void 0,`maximumSteps applies to the fifo and scikit-image methods only`);let r=l??Math.ceil(Math.log2(n))+1;s(t,`maximumIterations`,r,1,w);return}o(t,i===`scikit-image`?`scikit-image grid cells`:`fifo grid cells`,n,S),e(t,l===void 0,`maximumIterations applies to the minimum-spanning-forest method only`);let u=c??n;e(t,Number.isInteger(u)&&u>0,`maximumSteps must be a positive integer`)}var E=class{id;props;constructor(t){let n=r(t,[`id`,`grid`,`input`,`markers`,`connectivity`,`method`,`maximumSteps`,`maximumIterations`,`output`]),o=n.id??`raster-watershed-segmentation`,s=r(n.output,[`labels`,`status`]),f=Object.freeze({...n,grid:a(n.grid),input:Object.freeze(d(n.input)),output:Object.freeze({...s,status:i(o,s.status,[`converged`,`iterationLimitReached`])})});this.id=o,this.props=f,u(this.id,f.input,f.grid),v(this.id,`input`,f.input),y(this.id,f,{markers:[`uint32`],"output.labels":[`uint32`],"output.status.converged":[`uint32`],"output.status.iterationLimitReached":[`uint32`]},[`output.status.iterationLimitReached`]),e(this.id,!!f.output.status.converged,`output.status.converged is required; provide a uint32 convergence view`);let p=x(this.id,f.grid,[...m(f.input),f.markers],c(f.output));T(this.id,p,f);let{storage:h,validity:g}=f.input;h.kind===`buffer`&&(e(this.id,h.values.length===p,`input.storage.values must contain exactly one sample per pixel (${p} rows)`),e(this.id,g===void 0||g?.length===p,`input.validity must contain exactly one flag per pixel (${p} rows)`)),b(f.markers,p,this.id,`markers`),b(f.output.labels,p,this.id,`output.labels`),b(f.output.status.converged,1,this.id,`output.status.converged`),b(f.output.status.iterationLimitReached,1,this.id,`output.status.iterationLimitReached`),l(this.id,f.output.status)}getCommandNodes(e){f(this.id,e,this.props.input,[]);let r=this.props,i=r.grid.width*r.grid.height;t(e,this.id,[...m(r.input),r.markers,...c(r.output)],{"canonical band and forest planes":i*4,"forest gate":r.method===`minimum-spanning-forest`?12:0,[r.method===`scikit-image`?`scikit-image queue`:`fifo queue`]:r.method!==`minimum-spanning-forest`&&Math.ceil(i/4)*16+Math.ceil(i*3/4)*16>e.device.limits.maxComputeWorkgroupStorageSize?i*12:0});let{id:a,props:o}=this,{grid:s,output:l}=o,u=s.width*s.height;_(a,e,[...m(o.input),o.markers,...c(l)]);let d=p(e,a,o.input,s,!0),v=this.getIterationLimitNodes(e);if(o.method===`minimum-spanning-forest`)return[...d.nodes,...g(e,a,o,d.band),...v];let y=o.method===`scikit-image`,b=y&&o.connectivity===8,x=b?`abs(columnOffset) + abs(rowOffset) != distance`:`(columnOffset == 0 && rowOffset == 0)${o.connectivity===8?``:` || abs(columnOffset) + abs(rowOffset) > 1`}`,S=Math.ceil(u/4)*16+Math.ceil(u*3/4)*16<=e.device.limits.maxComputeWorkgroupStorageSize,C=S?[]:[{name:`costs`,view:n(e,`${a}-costs`,`float32`,u),type:`f32`,access:`read_write`},{name:`queueState`,view:n(e,`${a}-queue`,`uint32`,u*3),type:`u32`,access:`read_write`}];return[...d.nodes,h(e,{id:a,operation:`GPURasterWatershedSegmentation`,invocationCount:1,bindings:[{name:`elevation`,view:d.band.storage.values,type:`f32`,access:`read`},{name:`validity`,view:d.band.validity,type:`u32`,access:`read`},{name:`markers`,view:o.markers,type:`u32`,access:`read`},{name:`labels`,view:l.labels,type:`u32`,access:`read_write`},...C,{name:`converged`,view:l.status.converged,type:`u32`,access:`read_write`}],declarations:`
${S?`var<workgroup> costs: array<f32, ${u}>;
var<workgroup> queueState: array<u32, ${u*3}>;
const costsOffset: u32 = 0u;
const queueStateOffset: u32 = 0u;`:``}
const AGE_START: u32 = ${u}u;
const HEAP_START: u32 = ${u*2}u;
var<private> pendingCount: u32;
fn heapCell(slot: u32) -> u32 { return queueState[queueStateOffset + HEAP_START + slot]; }
fn setHeapCell(slot: u32, cell: u32) {
  queueState[queueStateOffset + HEAP_START + slot] = cell;
}
fn precedes(first: u32, second: u32) -> bool {
  let firstCost = costs[costsOffset + first];
  let secondCost = costs[costsOffset + second];
  return firstCost < secondCost || (firstCost == secondCost && queueState[queueStateOffset + AGE_START + first] < queueState[queueStateOffset + AGE_START + second]);
}
fn insertCell(cell: u32) {
  // Extracted costs never decrease. The first discovery has cost max(parent cost, elevation),
  // so no later parent can strictly improve it. Each cell enters the queue only once.
  var slot = pendingCount;
  pendingCount++;
  loop {
    if (slot == 0u) { break; }
    let parent = (slot - 1u) / 2u;
    let parentCell = heapCell(parent);
    if (!precedes(cell, parentCell)) { break; }
    setHeapCell(slot, parentCell);
    slot = parent;
  }
  setHeapCell(slot, cell);
}
fn removeMinimum() -> u32 {
  let result = heapCell(0u);
  pendingCount--;
  if (pendingCount > 0u) {
    // An equal key never displaces the last leaf. The left child wins equal child keys.
    let replacement = heapCell(pendingCount);
    var slot = 0u;
    loop {
      var child = slot * 2u + 1u;
      if (child >= pendingCount) { break; }
      if (child + 1u < pendingCount && precedes(heapCell(child + 1u), heapCell(child))) { child++; }
      let childCell = heapCell(child);
      if (!precedes(childCell, replacement)) { break; }
      setHeapCell(slot, childCell);
      slot = child;
    }
    setHeapCell(slot, replacement);
  }
  return result;
}`,body:`
pendingCount = 0u;
var age = 0u;
for (var cell = 0u; cell < ${u}u; cell++) {
  let marker = markers[markersOffset + cell];
  let valid = validity[validityOffset + cell] != 0u;
  let seeded = valid && marker > 0u && marker < 0xfffffffeu;
  labels[labelsOffset + cell] = select(0u, marker, seeded);
  queueState[queueStateOffset + cell] = u32(!valid || marker != 0u);
  if (seeded) {
    costs[costsOffset + cell] = elevation[elevationOffset + cell];
    queueState[queueStateOffset + AGE_START + cell] = age;
    ${y?``:`age++;`}
    insertCell(cell);
  }
}
${y?`age = 2u;`:``}
var complete = false;
for (var step = 0u; step <= ${Math.min(o.maximumSteps??u,u)}u; step++) {
  if (pendingCount == 0u) { complete = true; break; }
  if (step == ${Math.min(o.maximumSteps??u,u)}u) { break; }
  let best = removeMinimum();
  let bestCost = costs[costsOffset + best];
  ${b?`for (var distance = 1; distance <= 2; distance++) {`:``}
  for (var rowOffset = -1; rowOffset <= 1; rowOffset++) {
    for (var columnOffset = -1; columnOffset <= 1; columnOffset++) {
      if (${x}) { continue; }
      let column = i32(best % ${s.width}u) + columnOffset;
      let row = i32(best / ${s.width}u) + rowOffset;
      if (column < 0 || row < 0 || column >= ${s.width} || row >= ${s.height}) { continue; }
      let neighbor = u32(row) * ${s.width}u + u32(column);
      if (queueState[queueStateOffset + neighbor] != 0u) { continue; }
      queueState[queueStateOffset + neighbor] = 1u;
      costs[costsOffset + neighbor] = max(bestCost, elevation[elevationOffset + neighbor]);
      labels[labelsOffset + neighbor] = labels[labelsOffset + best];
      queueState[queueStateOffset + AGE_START + neighbor] = age;
      age++;
      insertCell(neighbor);
    }
  }
  ${b?`}`:``}
}
converged[convergedOffset] = u32(complete);
if (!complete) {
  for (var cell = 0u; cell < ${u}u; cell++) {
    if (validity[validityOffset + cell] != 0u && markers[markersOffset + cell] == 0u) { labels[labelsOffset + cell] = 0xfffffffeu; }
  }
}`}),...v]}getIterationLimitNodes(e){let{status:t}=this.props.output;return t.iterationLimitReached?[h(e,{id:`${this.id}-iteration-status`,operation:`GPURasterWatershedSegmentation`,variant:`iteration-status`,invocationCount:1,bindings:[{name:`converged`,view:t.converged,type:`u32`,access:`read`},{name:`iterationLimitReached`,view:t.iterationLimitReached,type:`u32`,access:`read_write`}],body:`iterationLimitReached[iterationLimitReachedOffset] = 1u - min(converged[convergedOffset], 1u);`})]:[]}};export{E as t};