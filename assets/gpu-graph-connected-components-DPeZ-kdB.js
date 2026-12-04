import{i as e,n as t,t as n}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{g as r,m as i,v as a}from"./construction-snapshot-DoJVhTks.js";var o=256,s=4294967295;function c(e,{id:t=`gpu-graph-connected-components`,offsets:n,neighbors:r,output:i,converged:o,vertexMask:s,adjacencyMask:c},u,d){for(let[e,t,l]of[[`offsets`,n,i.length+1],[`neighbors`,r,r.length],[`output`,i,i.length],[`converged`,o,1],[`vertexMask`,s,i.length],[`adjacencyMask`,c,r.length]])if(t&&(a(t,e),t.length!==l))throw Error(`${e} must contain ${l} rows`);l(e,{id:t,vertexCount:i.length,offsets:n,neighbors:r,output:i,converged:o,vertexMask:s,adjacencyMask:c,maxComputeWorkgroupsPerDimension:d},u)}function l(e,t,n){if((t.vertexCount!==0||t.converged)&&(d(e,t),t.vertexCount!==0&&t.neighbors.length!==0))for(let r=0;r<n;r++)t.converged&&f(e,{state:t,iteration:r}),p(e,{state:t,iteration:r}),m(e,{state:t,iteration:r})}function u(e){return e.overflow?`overflow[${r(e.overflow)}u] != 0u`:`overflow[${r(e.offsets)+e.vertexCount}u] > ${e.neighbors.length}u`}function d(e,n){let i={...n.vertexCount?{output:{view:n.output,usage:`storage-write`,atomic:!0}}:{},...n.vertexMask&&n.vertexCount?{vertexMask:{view:n.vertexMask,usage:`storage-read`}}:{},overflow:{view:n.overflow??n.offsets,usage:`storage-read`},...n.converged?{converged:{view:n.converged,usage:`storage-write`,atomic:!0}}:{}},a=n.converged?`const CONVERGED_OFFSET: u32 = ${r(n.converged)}u;`:``,c=n.vertexMask?`vertexMask[${r(n.vertexMask)}u + index] != 0u`:`true`,l=n.vertexCount?`if (index < VERTEX_COUNT) {
    let component = select(${s}u, index, !hasOverflow && (${c}));
    atomicStore(&output[OUTPUT_OFFSET + index], component);
  }`:``,d=n.converged?`if (index == 0u) {
    let emptyAndValid = (VERTEX_COUNT == 0u || ${n.neighbors.length}u == 0u) && !hasOverflow;
    atomicStore(&converged[CONVERGED_OFFSET], select(0u, 1u, emptyAndValid));
  }`:``,f=_(Math.max(n.vertexCount,1),n.maxComputeWorkgroupsPerDimension),p=`
const VERTEX_COUNT: u32 = ${n.vertexCount}u;
const OUTPUT_OFFSET: u32 = ${r(n.output)}u;
${a}
${h(i)}

@compute @workgroup_size(${o})
fn main(
  @builtin(workgroup_id) workgroupId: vec3<u32>,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${t(f,o)}
  let hasOverflow = ${u(n)};
  ${l}
  ${d}
}`;g(e,{id:`${n.id}-initialize`,source:p,bindings:i,dispatchLayout:f})}function f(e,n){let{state:i}=n,a=i.converged,s={overflow:{view:i.overflow??i.offsets,usage:`storage-read`},converged:{view:a,usage:`storage-write`,atomic:!0}},c=_(1,i.maxComputeWorkgroupsPerDimension),l=`
const CONVERGED_OFFSET: u32 = ${r(a)}u;
${h(s)}

@compute @workgroup_size(${o})
fn main(
  @builtin(workgroup_id) workgroupId: vec3<u32>,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${t(c,o)}
  if (index != 0u) { return; }
  atomicStore(&converged[CONVERGED_OFFSET], select(1u, 0u, (${u(i)})));
}`;g(e,{id:`${i.id}-iteration-${n.iteration}-reset`,source:l,bindings:s,dispatchLayout:c})}function p(e,n){let{state:i}=n,a={offsets:{view:i.offsets,usage:`storage-read`},neighbors:{view:i.neighbors,usage:`storage-read`},...i.adjacencyMask?{adjacencyMask:{view:i.adjacencyMask,usage:`storage-read`}}:{},output:{view:i.output,usage:`storage-read-write`,atomic:!0},overflow:{view:i.overflow??i.offsets,usage:`storage-read`},...i.converged?{converged:{view:i.converged,usage:`storage-read-write`,atomic:!0}}:{}},s=i.converged?`const CONVERGED_OFFSET: u32 = ${r(i.converged)}u;`:``,c=i.converged?`if (previous > lower) { atomicStore(&converged[CONVERGED_OFFSET], 0u); }`:``,l=_(i.vertexCount,i.maxComputeWorkgroupsPerDimension),d=i.adjacencyMask?`if (adjacencyMask[${r(i.adjacencyMask)}u + slot] == 0u) { continue; }`:``,f=`
const VERTEX_COUNT: u32 = ${i.vertexCount}u;
const CAPACITY: u32 = ${i.neighbors.length}u;
const OFFSETS_OFFSET: u32 = ${r(i.offsets)}u;
const NEIGHBORS_OFFSET: u32 = ${r(i.neighbors)}u;
const OUTPUT_OFFSET: u32 = ${r(i.output)}u;
${s}
${h(a)}

@compute @workgroup_size(${o})
fn main(
  @builtin(workgroup_id) workgroupId: vec3<u32>,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${t(l,o)}
  if (index >= VERTEX_COUNT || (${u(i)})) { return; }
  let first = min(offsets[OFFSETS_OFFSET + index], CAPACITY);
  let last = min(offsets[OFFSETS_OFFSET + index + 1u], CAPACITY);
  for (var slot = first; slot < last; slot++) {
    ${d}
    let neighbor = neighbors[NEIGHBORS_OFFSET + slot];
    if (neighbor >= VERTEX_COUNT) { continue; }
    let sourceComponent = atomicLoad(&output[OUTPUT_OFFSET + index]);
    let neighborComponent = atomicLoad(&output[OUTPUT_OFFSET + neighbor]);
    if (sourceComponent >= VERTEX_COUNT || neighborComponent >= VERTEX_COUNT) { continue; }
    let lower = min(sourceComponent, neighborComponent);
    let higher = max(sourceComponent, neighborComponent);
    if (higher == lower) { continue; }
    let previous = atomicMin(&output[OUTPUT_OFFSET + higher], lower);
    ${c}
  }
}`;g(e,{id:`${i.id}-iteration-${n.iteration}-hook`,source:f,bindings:a,dispatchLayout:l})}function m(e,n){let{state:i}=n,a={output:{view:i.output,usage:`storage-read-write`,atomic:!0},overflow:{view:i.overflow??i.offsets,usage:`storage-read`},...i.converged?{converged:{view:i.converged,usage:`storage-read-write`,atomic:!0}}:{}},s=i.converged?`const CONVERGED_OFFSET: u32 = ${r(i.converged)}u;`:``,c=i.converged?`if (previous > parentComponent) {
    atomicStore(&converged[CONVERGED_OFFSET], 0u);
  }`:``,l=_(i.vertexCount,i.maxComputeWorkgroupsPerDimension),d=`
const VERTEX_COUNT: u32 = ${i.vertexCount}u;
const OUTPUT_OFFSET: u32 = ${r(i.output)}u;
${s}
${h(a)}

@compute @workgroup_size(${o})
fn main(
  @builtin(workgroup_id) workgroupId: vec3<u32>,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${t(l,o)}
  if (index >= VERTEX_COUNT || (${u(i)})) { return; }
  let component = atomicLoad(&output[OUTPUT_OFFSET + index]);
  if (component >= VERTEX_COUNT) { return; }
  let parentComponent = atomicLoad(&output[OUTPUT_OFFSET + component]);
  if (parentComponent >= component) { return; }
  let previous = atomicMin(&output[OUTPUT_OFFSET + index], parentComponent);
  ${c}
}`;g(e,{id:`${i.id}-iteration-${n.iteration}-jump`,source:d,bindings:a,dispatchLayout:l})}function h(e){return Object.entries(e).map(([e,t],n)=>`@group(0) @binding(${n}) var<storage, ${t.usage===`storage-read`?`read`:`read_write`}> ${e}: array<${t.atomic?`atomic<u32>`:`u32`}>;`).join(`
`)}function g(t,n){t.addComputePass({id:n.id,resources:Object.values(n.bindings).map(({view:e,usage:t})=>({buffer:e,usage:t})),compile:({device:t})=>{let r=new e(t,{id:n.id,source:n.source,shaderLayout:{bindings:Object.entries(n.bindings).map(([e,t],n)=>({name:e,type:t.usage===`storage-read`?`read-only-storage`:`storage`,group:0,location:n}))}});return{encode:({computePass:e,getBuffer:t})=>{let a={};for(let[e,r]of Object.entries(n.bindings))a[e]=i(r.view,t);let o=a;r.dispatch(e,{bindings:o,x:n.dispatchLayout.x,y:n.dispatchLayout.y,z:n.dispatchLayout.z})},destroy:()=>r.destroy()}}})}function _(e,t){return n(`GPUGraphAlgorithmsConnectedComponents`,e,o,t)}var v=32,y=1024;function b(e,t){let n=t.iterations??v;x(n,t.id??`gpu-graph-connected-components`),c(e,t,n,e.device.limits.maxComputeWorkgroupsPerDimension)}function x(e,t){if(!Number.isSafeInteger(e)||e<1||e>y)throw Error(`${t} iterations must be a safe integer between one and 1024`)}export{b as t};