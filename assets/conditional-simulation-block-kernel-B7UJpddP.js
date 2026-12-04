import{rt as e}from"./dist-DkmyNt-b.js";import{i as t,t as n}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{o as r,r as i}from"./analysis-validation-error-CvcPbFHS.js";import{g as a,m as o}from"./construction-snapshot-DoJVhTks.js";import{a as s}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as c}from"./graph-chunk-groups-Dy8Uitqd.js";var l=12,u=256;function d(d,f){c(d,f.id,f.bindings.length,u),s(d,f.id,Object.fromEntries(f.bindings.map(e=>[e.name,e.view]))),i(f.id,f.bindings.length+4<=l&&f.invocationCount%u===0,`blocked update needs at most eight storage bindings and complete 256-invocation tiles`);let p=new Uint32Array(l);p[0]=f.blockStart,p[1]=f.invocationCount/u,f.bindings.forEach((e,t)=>{p[4+t]=a(e.view)});let m=n(f.id,f.invocationCount,u,d.device.limits.maxComputeWorkgroupsPerDimension),h=`${f.bindings.map((e,t)=>`@group(0) @binding(${t}) var<storage, ${e.access}> ${e.name}: array<${e.type}>;\nvar<private> ${e.name}Offset: u32;`).join(`
`)}
struct SimulationBlockParameters { words: array<vec4u, ${l/4}> }
@group(0) @binding(${f.bindings.length}) var<uniform> simulationBlockParameters: SimulationBlockParameters;
fn getChunkParameter(word: u32) -> u32 { return simulationBlockParameters.words[word / 4u][word % 4u]; }
${f.declarations??``}
@compute @workgroup_size(${u})
fn main(@builtin(workgroup_id) workgroupId: vec3u,
  @builtin(num_workgroups) workgroupCount: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32) {
  // Address-only references retain every declared binding in WebGPU's inferred layout.
  ${f.bindings.map(e=>`_ = &${e.name};`).join(`
  `)}
  let workgroupIndex = (workgroupId.z * workgroupCount.y + workgroupId.y) * workgroupCount.x + workgroupId.x;
  // All lanes in a padded workgroup return together. Never guard local invocation indices.
  if (workgroupIndex >= getChunkParameter(1u)) { return; }
  let index = workgroupIndex * ${u}u + localInvocationIndex;
  ${f.bindings.map((e,t)=>`${e.name}Offset = getChunkParameter(${4+t}u);`).join(`
  `)}
  ${f.body}
}`;return r({id:f.id,condition:f.condition,resources:[...f.bindings.map(e=>({buffer:e.view,usage:e.access===`read`?`storage-read`:`storage-read-write`})),...f.extraResources??[]],workload:{operation:f.operation,...f.variant?{variant:f.variant}:{},commandCount:1,maximumInvocationCount:f.invocationCount,maximumWorkgroupCount:m.x*m.y*m.z},compile:({device:n})=>{let r=n.createBuffer({id:`${f.id}-block-parameters`,data:p,usage:e.UNIFORM|e.COPY_DST}),i;try{i=new t(n,{id:`${f.operation}-${f.variant}`,source:h,shaderLayout:{bindings:[...f.bindings.map((e,t)=>({name:e.name,type:e.access===`read`?`read-only-storage`:`storage`,group:0,location:t})),{name:`simulationBlockParameters`,type:`uniform`,group:0,location:f.bindings.length}]}})}catch(e){throw r.destroy(),e}return{encode:({computePass:e,getBuffer:t})=>i.dispatch(e,{bindings:Object.fromEntries([...f.bindings.map(e=>[e.name,o(e.view,t)]),[`simulationBlockParameters`,{buffer:r,offset:0,size:p.byteLength}]]),...m}),destroy:()=>{i.destroy(),r.destroy()}}}})}export{d as t};