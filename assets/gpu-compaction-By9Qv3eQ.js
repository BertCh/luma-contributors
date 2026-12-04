import{n as e}from"./gpu-command-dispatch-metadata-DJKMHSaj.js";import{f as t,o as n}from"./analysis-validation-error-CvcPbFHS.js";import{i as r,n as i,t as a}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{n as o,t as s}from"./gpu-scan-DYqXBYCv.js";import{d as c,g as l,m as u,u as d,v as f}from"./construction-snapshot-DoJVhTks.js";import{t as p}from"./graph-vector-view-utils-yrbf6rx_.js";var m=256,h=class{id;input;flags;output;count;constructor(e){if(this.id=e.id??`gpu-compaction`,this.input=e.input,this.flags=e.flags,this.output=e.output,this.count=e.count,S(this.input,`${this.id} input`),S(this.flags,`${this.id} flags`),S(this.output,`${this.id} output`),f(this.count,`${this.id} count`),this.flags.length!==this.input.length)throw Error(`${this.id} flags.length must equal input.length`);if(this.output.length<this.input.length)throw Error(`${this.id} output must contain at least input.length rows`);if(this.count.length<1)throw Error(`${this.id} count must contain one uint32 row`)}getCommandNodes(e){let t=[];return t.push(...g(this,e,e.device.limits.maxComputeWorkgroupsPerDimension)),t}};function g(e,n,r){let u=[];for(let t of[...x(e.input),...x(e.flags),...x(e.output),e.count])if(t.buffer.graph!==n)throw Error(`${e.id} views must belong to the target graph`);if(e.input.length===0)return u.push(..._(n,e.id,e.count)),u;let f=e.flags instanceof t?d(n,`${e.id}-offsets`,e.flags):c(n,`${e.id}-offsets`,`uint32`,e.flags.length),p=e.flags instanceof t?d(n,`${e.id}-flags`,e.flags):c(n,`${e.id}-flags`,`uint32`,e.flags.length);for(let[t,o]of x(e.flags).entries()){if(!o.length)continue;let s=x(p)[t],c=a(e.id,o.length,m,r);u.push(...b(n,{id:`${e.id}-normalize-${t}`,source:`
@group(0) @binding(0) var<storage, read> inputValues: array<u32>;
@group(0) @binding(1) var<storage, read_write> outputValues: array<u32>;
@compute @workgroup_size(${m}) fn main(
  @builtin(local_invocation_index) localInvocationIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  ${i(c,m)}
  if (index >= ${o.length}u) { return; }
  outputValues[${l(s)}u + index] = min(inputValues[${l(o)}u + index], 1u);
}`,resources:[{buffer:o,usage:`storage-read`},{buffer:s,usage:`storage-write`}],bindings:{inputValues:o,outputValues:s},dispatchLayout:c}))}let h=new s({id:`${e.id}-scan`,input:p,output:f});return u.push(...o(h,n,r)),u.push(...v(n,e.id,e.input,e.flags,f,e.output,e.count,r)),u}function _(t,i,a){let o=[],s=`${i}-clear-count`;return o.push(n({id:s,resources:[{buffer:a,usage:`storage-write`}],compile:({device:e})=>{let t=new r(e,{id:s,source:`const COUNT_OFFSET: u32 = ${l(a)}u;
@group(0) @binding(0) var<storage, read_write> outputCount: array<u32>;
@compute @workgroup_size(1) fn main() { outputCount[COUNT_OFFSET] = 0u; }`,shaderLayout:{bindings:[{name:`outputCount`,type:`storage`,group:0,location:0}]}});return{encode:({computePass:e,getBuffer:n})=>{t.dispatch(e,{bindings:{outputCount:u(a,n)},x:1})},destroy:()=>t.destroy()}}})),o.map(t=>e(t,[1,1,1]))}function v(e,n,r,i,o,s,c,l){let u=[],d=p(e,[r,i,o]),f=d.map(e=>e[0]),h=d.map(e=>e[1]),g=d.map(e=>e[2]),_=x(s),v=f.map((e,t)=>e.length>0?t:-1).filter(e=>e>=0),b=_.map((e,t)=>e.length>0?t:-1).filter(e=>e>=0),S=v[v.length-1],C=b[b.length-1],w=d.length>1||s instanceof t,T=0;for(let t=0;t<_.length;t++){let r=_[t],i=T+r.length;if(r.length>0)for(let o of v){let s=o===S&&t===C;u.push(...y(e,{id:w?`${n}-scatter-input-${o}-output-${t}`:`${n}-scatter`,input:f[o],flags:h[o],offsets:g[o],output:r,outputStart:T,outputEnd:i,count:s?c:void 0,dispatchLayout:a(`GPUCompaction`,f[o].length,m,l)}))}T=i}return u}function y(e,t){let n=[],r=t.count?`@group(0) @binding(4) var<storage, read_write> outputCount: array<u32>;`:``,a=t.count?`if (index == ELEMENT_COUNT - 1u) {
    outputCount[COUNT_OFFSET] = outputIndex + flag;
  }`:``,o=`
const ELEMENT_COUNT: u32 = ${t.input.length}u;
const INPUT_OFFSET: u32 = ${l(t.input)}u;
const FLAGS_OFFSET: u32 = ${l(t.flags)}u;
const OFFSETS_OFFSET: u32 = ${l(t.offsets)}u;
const OUTPUT_OFFSET: u32 = ${l(t.output)}u;
const OUTPUT_START: u32 = ${t.outputStart}u;
const OUTPUT_END: u32 = ${t.outputEnd}u;
${t.count?`const COUNT_OFFSET: u32 = ${l(t.count)}u;`:``}
@group(0) @binding(0) var<storage, read> inputValues: array<u32>;
@group(0) @binding(1) var<storage, read> flags: array<u32>;
@group(0) @binding(2) var<storage, read> offsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> outputValues: array<u32>;
${r}

@compute @workgroup_size(${m}) fn main(
  @builtin(local_invocation_index) localInvocationIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  ${i(t.dispatchLayout,m)}
  if (index >= ELEMENT_COUNT) { return; }
  let flag = min(flags[FLAGS_OFFSET + index], 1u);
  let outputIndex = offsets[OFFSETS_OFFSET + index];
  if (flag != 0u && outputIndex >= OUTPUT_START && outputIndex < OUTPUT_END) {
    outputValues[OUTPUT_OFFSET + outputIndex - OUTPUT_START] = inputValues[INPUT_OFFSET + index];
  }
  ${a}
}`;return n.push(...b(e,{id:t.id,source:o,resources:[{buffer:t.input,usage:`storage-read`},{buffer:t.flags,usage:`storage-read`},{buffer:t.offsets,usage:`storage-read`},{buffer:t.output,usage:`storage-write`},...t.count?[{buffer:t.count,usage:`storage-write`}]:[]],bindings:{inputValues:t.input,flags:t.flags,offsets:t.offsets,outputValues:t.output,...t.count?{outputCount:t.count}:{}},dispatchLayout:t.dispatchLayout})),n}function b(t,i){let a=[];return a.push(n({id:i.id,workload:{operation:`GPUCompaction`,commandCount:1,maximumWorkgroupCount:i.dispatchLayout.x*i.dispatchLayout.y*i.dispatchLayout.z,maximumInvocationCount:i.dispatchLayout.x*i.dispatchLayout.y*i.dispatchLayout.z*m,readByteLength:i.resources.reduce((e,t)=>e+(t.usage===`storage-read`||t.usage===`storage-read-write`?t.buffer.length*t.buffer.rowByteLength:0),0),writeByteLength:i.resources.reduce((e,t)=>e+(t.usage===`storage-write`||t.usage===`storage-read-write`?t.buffer.length*t.buffer.rowByteLength:0),0)},resources:i.resources,compile:({device:e})=>{let t=new r(e,{id:i.id,source:i.source,shaderLayout:{bindings:Object.keys(i.bindings).map((e,t)=>({name:e,type:`storage`,group:0,location:t}))}});return{encode:({computePass:e,getBuffer:n})=>{let r={};for(let[e,t]of Object.entries(i.bindings))r[e]=u(t,n);t.dispatch(e,{bindings:r,x:i.dispatchLayout.x,y:i.dispatchLayout.y,z:i.dispatchLayout.z})},destroy:()=>t.destroy()}}})),a.map(t=>e(t,[i.dispatchLayout.x,i.dispatchLayout.y,i.dispatchLayout.z]))}function x(e){return e instanceof t?e.data:[e]}function S(e,t){for(let n of x(e))f(n,t)}export{g as n,h as t};