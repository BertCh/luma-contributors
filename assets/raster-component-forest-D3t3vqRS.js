import{d as e}from"./construction-snapshot-DoJVhTks.js";import{r as t}from"./weak-component-forest-DgpVziQK.js";import{s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";var r=4294967295,i=1024,a=`${r}u`,o=`0xffffffffu`;function s(r,i,s,d,f,p,m,h,g){let{input:_,grid:v,foregroundClasses:y,parameters:b,maximumIterations:x=32}=d,{converged:S,iterationCount:C}=f,w=m.length,T=d.connectivity===8?4:2,E=e(r,`${i}-adjacency-offsets`,`uint32`,w+1),D=e(r,`${i}-adjacency-neighbors`,`uint32`,w*T),O=[_.format===`uint32`?`category != ${o}`:`true`,_.validity?`inputValidity[inputValidityOffset + index] != 0u`:`true`,b?`((parameters[parametersOffset + 0u] & 1u) == 0u || category != parameters[parametersOffset + 1u])`:_.noDataValue===void 0?`true`:`category != ${_.noDataValue>>>0}u`,y?c(y.length):`true`].join(` && `);return[n(r,{id:`${i}-topology`,operation:s,variant:`equal-class-lattice`,bindings:[l(`classValues`,_.storage.values),..._.validity?[l(`inputValidity`,_.validity)]:[],...y?.length?[l(`foregroundClasses`,y)]:[],...b?[l(`parameters`,b)]:[],u(`vertexMask`,p),u(`offsets`,E),u(`neighbors`,D)],invocationCount:w,declarations:`const WIDTH: u32 = ${v.width}u;
const HEIGHT: u32 = ${v.height}u;
const NEIGHBOR_SLOTS: u32 = ${T}u;

fn writeNeighbor(slot: u32, neighbor: u32, category: u32, inBounds: bool) {
  var endpoint = ${a};
  if (inBounds && classValues[classValuesOffset + neighbor] == category) {
    endpoint = neighbor;
  }
  neighbors[neighborsOffset + slot] = endpoint;
}`,body:`let category = classValues[classValuesOffset + index];
  vertexMask[vertexMaskOffset + index] = u32(${O});
  let column = index % WIDTH;
  let row = index / WIDTH;
  let hasRight = column + 1u < WIDTH;
  let hasBelow = row + 1u < HEIGHT;
  let firstSlot = index * NEIGHBOR_SLOTS;
  offsets[offsetsOffset + index] = firstSlot;
  if (index == 0u) { offsets[offsetsOffset + ${w}u] = ${D.length}u; }
  writeNeighbor(firstSlot, index + 1u, category, hasRight);
  writeNeighbor(firstSlot + 1u, index + WIDTH, category, hasBelow);
  ${T===4?`writeNeighbor(firstSlot + 2u, index + WIDTH - 1u, category, hasBelow && column > 0u);
  writeNeighbor(firstSlot + 3u, index + WIDTH + 1u, category, hasBelow && hasRight);`:``}`}),...t(r,{id:i,operation:s,offsets:E,neighbors:D,vertexMask:p,parents:m,converged:S,iterationCount:C,forestReady:h,maximumIterations:x,solverWorkgroupCount:g})]}function c(e){return e===0?`false`:`(${Array.from({length:e},(e,t)=>`category == foregroundClasses[foregroundClassesOffset + ${t}u]`).join(` || `)})`}function l(e,t){return{name:e,view:t,type:`u32`,access:`read`}}function u(e,t){return{name:e,view:t,type:`u32`,access:`read_write`}}export{i as n,s as r,r as t};