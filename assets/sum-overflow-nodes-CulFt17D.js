import{d as e,g as t,m as n}from"./construction-snapshot-DoJVhTks.js";import{rt as r}from"./dist-DkmyNt-b.js";import{i,t as a}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{o}from"./analysis-validation-error-CvcPbFHS.js";import{C as s,O as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as l}from"./cell-key-wgsl-ZjNTwhE5.js";import{s as u}from"./wgsl-kernel-nodes-fscJqtt3.js";var d=8,f=256,p=2**24;function m(e,s){c(s.id,`kernel storage bindings`,s.bindings.length,d);let l=a(s.operation,Math.max(s.invocationCount,1),f,e.device.limits.maxComputeWorkgroupsPerDimension),u=new Uint32Array(16);u.set([s.invocationCount,l.x,l.y,s.rowOffset??0]),u[12]=s.halfWidth??0;let m=new Map([[`INVOCATION_COUNT`,`groupParameters[0].x`],[`GROUP_ROW_OFFSET`,`groupParameters[0].w`],[`GROUP_HALF_WIDTH`,`groupParameters[3].x`]]);for(let[e,n]of s.bindings.entries())u[4+e]=t(n.view),m.set(`${n.name}Offset`,`groupParameters[${1+Math.floor(e/4)}][${e%4}]`);let h=e=>e.replace(/\b[A-Za-z_][A-Za-z_0-9]*\b/g,e=>m.has(e)?`(${m.get(e)})`:e),g=`
${s.bindings.map((e,t)=>`@group(0) @binding(${t}) var<storage, ${e.access}> ${e.name}: array<${e.type}>;`).join(`
`)}
@group(0) @binding(${s.bindings.length}) var<uniform> groupParameters: array<vec4u, 4>;
${h(s.declarations??``)}
@compute @workgroup_size(${f})
fn main(@builtin(local_invocation_index) localInvocationIndex: u32,
        @builtin(workgroup_id) workgroupId: vec3u) {
  ${s.bindings.map(e=>`_ = &${e.name};`).join(`
  `)}
  let workgroupIndex = (workgroupId.z * groupParameters[0].z + workgroupId.y) * groupParameters[0].y + workgroupId.x;
  if (workgroupIndex >= ${p}u) { return; }
  let index = workgroupIndex * ${f}u + localInvocationIndex;
  ${s.guardIndex===!1?``:`if (index >= groupParameters[0].x) { return; }`}
  ${h(s.body)}
}`;return o({id:s.id,resources:s.bindings.map(e=>({buffer:e.view,usage:e.access===`read`?`storage-read`:`storage-read-write`})),workload:{operation:s.operation,...s.variant?{variant:s.variant}:{},commandCount:1,maximumInvocationCount:s.invocationCount,maximumWorkgroupCount:l.x*l.y*l.z},compile:({device:e})=>{let t=e.createBuffer({id:`${s.id}-parameters`,usage:r.UNIFORM|r.COPY_DST,data:u}),a;try{a=new i(e,{id:s.id,source:g,shaderLayout:{bindings:[...s.bindings.map((e,t)=>({name:e.name,type:e.access===`read`?`read-only-storage`:`storage`,group:0,location:t})),{name:`groupParameters`,type:`uniform`,group:0,location:s.bindings.length}]}})}catch(e){throw t.destroy(),e}return{encode:({computePass:e,getBuffer:r})=>{let i={groupParameters:t};for(let e of s.bindings)i[e.name]=n(e.view,r);a.dispatch(e,{bindings:i,x:l.x,y:l.y,z:l.z})},destroy:()=>{a.destroy(),t.destroy()}}}})}function h(t,n){s(t.device,n.id,`sum overflow words`,n.capacity*8,`reduce sum capacity`),s(t.device,n.id,`sum overflow guards`,(n.capacity+1)*4,`reduce sum capacity`);let r=e(t,`${n.id}-words`,`uint32x2`,n.capacity),i=e(t,`${n.id}-guards`,`uint32`,n.capacity+1),a=[u(t,{id:`${n.id}-clear`,operation:`DataframeSumOverflow`,variant:`clear`,invocationCount:n.capacity,bindings:[{name:`words`,view:r,type:`u32`,access:`read_write`},{name:`guards`,view:i,type:`u32`,access:`read_write`}],body:`words[wordsOffset + 2u * index] = 0u;
  words[wordsOffset + 2u * index + 1u] = 0u;
  guards[guardsOffset + index] = 0u;
  if (index == 0u) { guards[guardsOffset + ${n.capacity}u] = 0u; }`})],o=n.useGroupDispatchUniforms?m:u;for(let[e,s]of n.chunks.entries())a.push(o(t,{rowOffset:s.rowOffset??0,id:`${n.id}-accumulate-${e}`,operation:`DataframeSumOverflow`,variant:`accumulate`,invocationCount:s.values.length,bindings:[{name:`values`,view:s.values,type:`u32`,access:`read`},{name:`groups`,view:s.groups,type:`u32`,access:`read`},...n.retainedGroups?[{name:`retainedGroups`,view:n.retainedGroups,type:`u32`,access:`read`}]:[],...s.permutation?[{name:`permutation`,view:s.permutation,type:`u32`,access:`read`}]:[],{name:`words`,view:r,type:`atomic<u32>`,access:`read_write`},{name:`guards`,view:i,type:`atomic<u32>`,access:`read_write`}],declarations:l(n.sumScale),body:`let group = groups[groupsOffset + index + ${n.useGroupDispatchUniforms?`GROUP_ROW_OFFSET`:`${s.rowOffset??0}u`}];
  if (group == 0xffffffffu) { return; }
  ${n.retainedGroups?`if (retainedGroups[retainedGroupsOffset + group] == 0u) { return; }`:``}
  let row = ${s.permutation?`permutation[permutationOffset + index]`:`index`};
  let bits = values[valuesOffset + row];
  if ((bits & 0x7f800000u) == 0x7f800000u) { return; }
  let value = bitcast<f32>(bits);
  if (abs(value * SUM_SCALE) > MAXIMUM_SCALED_VALUE) {
    atomicOr(&guards[guardsOffset + ${n.capacity}u], 1u);
  }
  let scaled = cellScaleValue(value);
  let previousLow = atomicAdd(&words[wordsOffset + 2u * group], scaled.y);
  let high = scaled.x + select(0u, 1u, previousLow + scaled.y < previousLow);
  var guardCarry = select(0u, 0xffffffffu, (scaled.x >> 31u) != 0u) + select(0u, 1u, high < scaled.x);
  if (high != 0u) {
    let previousHigh = atomicAdd(&words[wordsOffset + 2u * group + 1u], high);
    guardCarry += select(0u, 1u, previousHigh + high < previousHigh);
  }
  if (guardCarry != 0u) { atomicAdd(&guards[guardsOffset + group], guardCarry); }`}));return a.push(u(t,{id:`${n.id}-check`,operation:`DataframeSumOverflow`,variant:`check`,invocationCount:n.capacity,bindings:[{name:`words`,view:r,type:`u32`,access:`read`},{name:`guards`,view:i,type:`atomic<u32>`,access:`read_write`}],body:`let signWord = select(0u, 0xffffffffu, (words[wordsOffset + 2u * index + 1u] >> 31u) != 0u);
  if (atomicLoad(&guards[guardsOffset + index]) != signWord) {
    atomicOr(&guards[guardsOffset + ${n.capacity}u], 1u);
  }`}),u(t,{id:`${n.id}-publish`,operation:`DataframeSumOverflow`,variant:`publish`,invocationCount:1,bindings:[{name:`guards`,view:i,type:`u32`,access:`read`},{name:`sumOverflow`,view:n.output,type:`u32`,access:`read_write`}],body:`sumOverflow[sumOverflowOffset] = guards[guardsOffset + ${n.capacity}u];`})),a}export{m as n,h as t};