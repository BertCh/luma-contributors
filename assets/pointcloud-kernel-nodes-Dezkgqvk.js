import{y as e}from"./construction-snapshot-DoJVhTks.js";import{f as t,r as n}from"./analysis-validation-error-CvcPbFHS.js";import{C as r,D as i,F as a,O as o,T as s,_ as c,j as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as u,y as d}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as f}from"./scaled-quotient-wgsl-UDyhQag6.js";import{a as p,i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";function h(t,r){p(t,r.id,{...r.inputs,...r.outputs});let a=Object.entries(r.inputs),s=Object.entries(r.outputs),c=[...a,...s];i(r.id,t,c.map(([,e])=>e));for(let[,t]of c)e(t,[`float32x3`,`uint32`,`float32`],r.id);if(!r.length)return[];let l=c.map(([e,t],n)=>({name:e,view:t,type:t.format===`uint32`?`u32`:`f32`,access:n>=a.length?`read_write`:`read`})),d=r.cooperative?.workgroupSize;d!==void 0&&(n(r.id,Number.isInteger(d)&&d>=2&&!(d&d-1)&&d<=t.device.limits.maxComputeInvocationsPerWorkgroup,`cooperative workgroupSize must be a power of two in [2, ${t.device.limits.maxComputeInvocationsPerWorkgroup}]`),o(r.id,`cooperative rows x workgroupSize`,r.length*d,4294967295));let f=`${g(r)}
${r.declarations??``}
${r.cooperative?.declarations??``}
fn runPointCloudRow(index: u32, localInvocationIndex: u32) {
  ${r.body}
}`;return[u(t,{id:r.id,operation:`GPUPointCloud`,bindings:l,invocationCount:d?r.length*d:r.length,...d?{workgroupSize:d,guardIndex:!1}:{},declarations:f,modules:r.modules,body:d?`if (workgroupIndex >= ${r.length}u) { return; }
  runPointCloudRow(workgroupIndex, localInvocationIndex);`:`runPointCloudRow(index, localInvocationIndex);`})]}function g(e,t){let n=Object.entries(e.inputs);return`${[...n,...Object.entries(e.outputs)].map(([e,r],i)=>{d(`pointcloud`,`binding`,e);let a=i>=n.length,o=r.format===`uint32`?`u32`:`f32`,s=r.format===`float32x3`,c=s?`vec3f`:o,l=`${t?.[e]??`${e}Offset`} + row * ${s?3:1}u`,u=e[0].toUpperCase()+e.slice(1),f=s?`vec3f(${e}[offset], ${e}[offset + 1u], ${e}[offset + 2u])`:`${e}[offset]`,p=s?`${e}[offset] = value.x; ${e}[offset + 1u] = value.y; ${e}[offset + 2u] = value.z;`:`${e}[offset] = value;`;return`fn read${u}(row: u32) -> ${c} { let offset = ${l}; return ${f}; }
${a?`fn write${u}(row: u32, value: ${c}) { let offset = ${l}; ${p} }`:``}`}).join(`
`)}
${f}
fn getPointCloudQuotient2(value: vec2f, divisor: f32) -> vec2f {
  return vec2f(getScaledQuotient(value.x, divisor, 1.0, 0), getScaledQuotient(value.y, divisor, 1.0, 0));
}
fn getPointCloudQuotient3(value: vec3f, divisor: f32) -> vec3f {
  return vec3f(getScaledQuotient(value.x, divisor, 1.0, 0), getScaledQuotient(value.y, divisor, 1.0, 0), getScaledQuotient(value.z, divisor, 1.0, 0));
}
fn safeNormal(value: vec3f) -> vec3f {
  let scale = max(max(abs(value.x), abs(value.y)), abs(value.z));
  if (!(scale > 0.0) || scale > 3.402823e38) { return vec3f(0.0); }
  let scaled = getPointCloudQuotient3(value, scale);
  let magnitude = length(scaled);
  if (!(magnitude > 0.0)) { return vec3f(0.0); }
  return scaled / magnitude;
}
`}function _(e,n){let r=Object.entries(n).filter(e=>!!e[1]),i=r.map(([,e])=>({...e,format:`uint32`,byteStride:4,rowByteLength:4,length:e.length?((e.length-1)*e.byteStride+e.rowByteLength)/4:0})),a=i.reduce((e,t)=>e+t.length,0);try{m(e,{pointCloudFields:new t({id:`${e}-logical-fields`,name:`logical fields`,format:`uint32`,length:a,valueLength:a,stride:1,byteStride:4,rowByteLength:4,data:i})})}catch(e){throw e instanceof Error?Error(e.message.replace(/pointCloudFields chunk (\d+)/g,(e,t)=>r[Number(t)]?.[0]??t)):e}}function v(e,t,r,i=[{inputs:t,outputs:r}],a){a&&s(e,{...t,...r},a);for(let[n,i]of Object.entries({...t,...r}))i&&l(i,a?.[n]?.formats??[`float32x3`,`uint32`,`float32`],`${e} ${n}`);_(e,r);for(let[n,i]of Object.entries(t))i&&_(e,{...r,[`input ${n}`]:i});for(let t of i){let r=Object.fromEntries(Object.entries(t.outputs).filter(([,e])=>e&&e.length>0));if(!Object.keys(r).length)continue;m(e,r);let i=new Set(Object.values(r).map(e=>y(e)));for(let[r,a]of Object.entries(t.inputs??{}))a&&n(e,!i.has(y(a)),`input ${r} and writable outputs must not share a physical storage buffer in one dispatch`)}}function y(e){return e.buffer.defaultBuffer?a(e.buffer.defaultBuffer):e.buffer}function b(e,t,n){for(let[i,a]of Object.entries(n))c(t,`${i} allocation byteLength`,Math.max(a,4),0,e.device.limits.maxBufferSize),r(e.device,t,i,Math.max(a,4),`reduce the row count or grid dimensions`)}export{b as a,v as i,h as n,_ as r,g as t};