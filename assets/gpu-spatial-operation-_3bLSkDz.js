import{at as e}from"./dist-DkmyNt-b.js";import{h as t}from"./analysis-validation-error-CvcPbFHS.js";import{i as n,t as r}from"./gpu-chunk-utils-DgInFgjk.js";import{g as i,h as a,y as o}from"./construction-snapshot-DoJVhTks.js";import{n as s,t as c}from"./gpu-dispatch-utils-Bq7ZJYzD.js";var l=[`float32x2`,`float32x3`,`float32x4`,`uint32`,`float32`];function u(u,d){n(u,Object.values(d.inputs),Object.values(d.outputs));let f=[...Object.entries(d.inputs),...Object.entries(d.outputs)];for(let[,e]of f)o(e,l,d.id);if(!d.length)return[];let p=Object.values(d.outputs);for(let t=0;t<p.length;t++)for(let n=t+1;n<p.length;n++){if(p[t].buffer!==p[n].buffer)continue;let r=a(p[t]),i=a(p[n]);e(r.offset+r.size<=i.offset||i.offset+i.size<=r.offset)}let m=c(d.id,d.length,256,u.device.limits.maxComputeWorkgroupsPerDimension),h=f.map(([n,r],a)=>{let o=a>=Object.keys(d.inputs).length,s=o&&d.atomicOutputs;e(!s||r.format===`uint32`);let c=r.format===`uint32`?`u32`:`f32`,l=t(r.format).components,u=l===1?c:`vec${l}f`,f=`${i(r)}u + row * ${l}u`,p=n[0].toUpperCase()+n.slice(1),m=Array.from({length:l},(e,t)=>`${n}[offset + ${t}u]`),h=s?`atomicLoad(&${n}[offset])`:l===1?m[0]:`${u}(${m.join(`, `)})`,g=s?`atomicStore(&${n}[offset], value);`:l===1?`${m[0]} = value;`:m.map((e,t)=>`${e} = value[${t}];`).join(` `);return`@group(0) @binding(${a}) var<storage, ${o?`read_write`:`read`}> ${n}: array<${s?`atomic<u32>`:c}>;
fn read${p}(row: u32) -> ${u} { let offset = ${f}; return ${h}; }
${o?`fn write${p}(row: u32, value: ${u}) { let offset = ${f}; ${g} }`:``}
${s?`fn add${p}(row: u32, value: u32) { atomicAdd(&${n}[${f}], value); }
fn min${p}(row: u32, value: u32) { atomicMin(&${n}[${f}], value); }`:``}`}).join(`
`);return[r(u,{...d,dispatch:m,source:`${h}
fn safeNormal(value: vec3f) -> vec3f {
  let scale = max(max(abs(value.x), abs(value.y)), abs(value.z));
  if (!(scale > 0.0) || scale > 3.402823e38) { return vec3f(0.0); }
  let scaled = value / scale;
  let magnitude = length(scaled);
  if (!(magnitude > 0.0)) { return vec3f(0.0); }
  return scaled / magnitude;
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) workgroupId: vec3u, @builtin(local_invocation_index) localInvocationIndex: u32) {
  ${s(m,256)}
  if (index >= ${d.length}u) { return; }
  ${d.body}
}`})]}export{u as t};