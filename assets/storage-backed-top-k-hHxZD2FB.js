import{rt as e}from"./dist-DkmyNt-b.js";import{i as t,t as n}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{o as r,r as i}from"./analysis-validation-error-CvcPbFHS.js";import{g as a,h as o,m as s}from"./construction-snapshot-DoJVhTks.js";import{C as c}from"./gpu-contributor-utils-OuVhDNj4.js";function l(e,t){let n=n=>`${e}[(${t}) + (${n}) * 2u]`,r=n=>`${e}[(${t}) + (${n}) * 2u + 1u]`;return{readRow:n,readDistance:e=>`bitcast<f32>(${r(e)})`,writeRow:(e,t)=>`${n(e)} = ${t};`,writeDistance:(e,t)=>`${r(e)} = bitcast<u32>(${t});`}}var u=64,d=12,f=8,p=new WeakMap;function m(l,m){i(m.id,m.bindings.length<=Math.min(f,l.device.limits.maxStorageBuffersPerShaderStage),`bindings must fit TOP_K_MAXIMUM_BINDINGS (8) and the device storage binding limit`);let h=new Uint32Array(d);h[0]=m.invocationCount,h[9]=m.firstRow??0,h[10]=m.batchIndex??0;let g=m.declarations??``,_=m.body;for(let[e,t]of m.bindings.entries()){c(l.device,m.id,t.name,o(t.view).size,`reduce the bound view length`);let n=e+1;h[n]=a(t.view);let r=`selectionSettings[${Math.floor(n/4)}].${`xyzw`[n%4]}`,i=RegExp(`\\b${t.name}Offset\\b`,`g`);g=g.replace(i,r),_=_.replace(i,r)}let v=`${m.bindings.map((e,t)=>`@group(0) @binding(${t}) var<storage, ${e.access}> ${e.name}: array<${e.type}>;`).join(`
`)}
@group(0) @binding(${m.bindings.length}) var<uniform> selectionSettings: array<vec4<u32>, 3>;
${g}
@compute @workgroup_size(${u})
fn main(@builtin(local_invocation_index) localInvocationIndex: u32,
        @builtin(workgroup_id) workgroupId: vec3<u32>,
        @builtin(num_workgroups) workgroupCounts: vec3<u32>) {
  ${m.bindings.map(e=>`_ = &${e.name};`).join(`
`)}
  let index = ((workgroupId.z * workgroupCounts.y + workgroupId.y) * workgroupCounts.x + workgroupId.x) * ${u}u + localInvocationIndex;
  if (index >= selectionSettings[0].x) { return; }
  let batchFirstRow = selectionSettings[2].y;
  let batchIndex = selectionSettings[2].z;
  ${_}
}`,y=n(m.operation,Math.max(1,m.invocationCount),u,l.device.limits.maxComputeWorkgroupsPerDimension),b=r({id:m.id,resources:m.bindings.map(e=>({buffer:e.view,usage:e.access===`read`?`storage-read`:`storage-read-write`})),workload:{operation:m.operation,...m.variant?{variant:m.variant}:{},maximumInvocationCount:m.invocationCount,maximumWorkgroupCount:y.x*y.y*y.z},compile:({device:n})=>{let r=n.createBuffer({id:`${m.id}-selection-settings`,data:h,usage:e.UNIFORM|e.COPY_DST}),i;try{i=new t(n,{id:m.id,source:v,shaderLayout:{bindings:[...m.bindings.map((e,t)=>({name:e.name,type:e.access===`read`?`read-only-storage`:`storage`,group:0,location:t})),{name:`selectionSettings`,type:`uniform`,group:0,location:m.bindings.length}]}})}catch(e){throw r.destroy(),e}return{encode:({computePass:e,getBuffer:t})=>{let n={selectionSettings:r};for(let e of m.bindings)n[e.name]=s(e.view,t);i.dispatch(e,{bindings:n,x:y.x,y:y.y,z:y.z})},destroy:()=>{i.destroy(),r.destroy()}}}});return p.set(b,{source:v,settings:h,bindings:m.bindings,layout:y}),b}export{l as n,m as t};