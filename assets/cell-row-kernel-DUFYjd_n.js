import{c as e,u as t}from"./model-tR2_a-vx.js";import{i as n,t as r}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{o as i}from"./analysis-validation-error-CvcPbFHS.js";import{m as a,n as o}from"./construction-snapshot-DoJVhTks.js";import{_ as s,g as c}from"./wgsl-kernel-nodes-fscJqtt3.js";var l=16777216;function u(e,t,n){return n.map(n=>r(t,Math.max(n.length,1),256,e.device.limits.maxComputeWorkgroupsPerDimension))}function d(l,u){let d=Object.freeze({name:`chunkParameters`,view:u.parameters,type:`u32`,access:`read`}),p=u.bindings.map(({name:e,view:t,type:n,access:r,components:i,scope:a})=>Object.freeze({name:e,view:t,type:n,access:r,components:i,scope:a})),m=Object.freeze([d,...p]),{id:h,preparedSource:g,declarations:_,body:v}=o(u,[`id`,`preparedSource`,`declarations`,`body`]),y=u.kernelId??h,b=g?.source;b===void 0&&(b=f(d,p,_,v),g?.fp64Module&&(b=new t().assembleWGSLShader({platformInfo:e(l.device),source:b,modules:[g.fp64Module],defines:{LUMA_FP64_INTEGER_ARITHMETIC:!0},shaderStage:`compute`,computeEntryPoint:`main`,scanVertexAttributes:!1}).source),g&&(g.source=b));let x=Object.freeze({entryPoint:`main`,workgroupSize:Object.freeze([256,1,1]),bindings:Object.freeze(m.map((e,t)=>Object.freeze({name:e.name,group:0,location:t,type:e.access===`read`?`read-only-storage`:`storage`}))),source:b}),S=u.layout?{...u.layout}:r(u.operation,Math.max(u.length,1),256,l.device.limits.maxComputeWorkgroupsPerDimension),C=u.recordKernel===!1?void 0:{id:h,operation:u.operation,variant:u.variant,source:x.source,body:v,...g?{}:{declarations:_},entryPoint:x.entryPoint,workgroupSize:x.workgroupSize,workgroups:[S.x,S.y,S.z],invocationCount:u.length,constants:{},bindings:g?m.map(({name:e,view:t,type:n,access:r})=>({name:e,view:t,type:n,access:r})):m,textures:[],indirect:!1};return C&&s(l,C),i({id:h,kernel:x,resources:m.map(e=>({buffer:e.view,usage:e.access===`read`?`storage-read`:`storage-read-write`})),workload:{operation:u.operation,variant:u.variant,commandCount:1,maximumInvocationCount:u.length,maximumWorkgroupCount:S.x*S.y*S.z},compile:function e({device:t}){let r=new n(t,{id:y,source:x.source,shaderLayout:{bindings:[...x.bindings]}});return C&&c(l,C,e),{encode:({computePass:e,getBuffer:t})=>r.dispatch(e,{bindings:Object.fromEntries(m.map(e=>[e.name,a(e.view,t)])),...S}),destroy:()=>r.destroy()}}})}function f(e,t,n,r){let i=[e,...t].map((e,t)=>`@group(0) @binding(${t}) var<storage, ${e.access}> ${e.name}: array<${e.type}>;`).join(`
`),a=t.map(e=>`let ${e.name}Offset = arrayLength(&${e.name}) - ${e.scope===`total`?`chunkParameters[2]`:`rowCount`} * ${e.components}u;`).join(`
  `);return`${i}
${n??``}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) workgroupId: vec3u,
  @builtin(num_workgroups) workgroupCount: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32) {
  let workgroupIndex = (workgroupId.z * workgroupCount.y + workgroupId.y) * workgroupCount.x + workgroupId.x;
  if (workgroupIndex >= ${l}u) { return; }
  let index = workgroupIndex * 256u + localInvocationIndex;
  let rowCount = chunkParameters[1];
  if (index >= rowCount) { return; }
  let chunkParametersOffset = 0u;
  ${a}
  ${r}
}`}export{u as n,d as t};