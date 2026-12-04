import{f as e,o as t}from"./analysis-validation-error-CvcPbFHS.js";import{i as n,n as r,t as i}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{g as a,m as o,v as s}from"./construction-snapshot-DoJVhTks.js";import{t as c}from"./graph-vector-view-utils-yrbf6rx_.js";var l=256,u=class{id;inputs;output;operation;constructor(e){if(this.id=e.id??`gpu-mask`,this.inputs=e.inputs,this.output=e.output,this.operation=e.operation??`and`,this.inputs.length===0)throw Error(`${this.id} requires at least one input mask`);if(this.operation===`not`&&this.inputs.length!==1)throw Error(`${this.id} not requires exactly one input mask`);let t=f(this.output);for(let e of t)s(e,`${this.id} output`);for(let[e,n]of this.inputs.entries()){for(let t of f(n))s(t,`${this.id} input ${e}`);if(n.length!==this.output.length)throw Error(`${this.id} input ${e} length must equal output length`);for(let e of f(n))if(t.some(t=>t.buffer===e.buffer))throw Error(`${this.id} output must use separate buffers from input masks`)}}getCommandNodes(e){let t=[];return t.push(...d(this,e,e.device.limits.maxComputeWorkgroupsPerDimension)),t}};function d(e,t,n){let r=[],a=[e.output,...e.inputs];for(let n of a.flatMap(f))if(n.buffer.graph!==t)throw Error(`${e.id} masks must belong to the target graph`);let o=c(t,[e.output,...e.inputs]);for(let[a,s]of o.entries()){let[c,...u]=s;c.length!==0&&r.push(...p(t,{id:o.length>1?`${e.id}-chunk-${a}`:e.id,inputs:u,output:c,operation:e.operation,dispatchLayout:i(`GPUMask`,c.length,l,n)}))}return r}function f(t){return t instanceof e?t.data:[t]}function p(e,i){let s=[],c=i.inputs.map((e,t)=>`const INPUT_${t}_OFFSET: u32 = ${a(e)}u;
@group(0) @binding(${t}) var<storage, read> input${t}: array<u32>;`).join(`
`),u=i.inputs.map((e,t)=>`input${t}[INPUT_${t}_OFFSET + index] != 0u`),d=m(i.operation,u),f=i.inputs.length,p=`
const ELEMENT_COUNT: u32 = ${i.output.length}u;
const OUTPUT_OFFSET: u32 = ${a(i.output)}u;
${c}
@group(0) @binding(${f}) var<storage, read_write> outputMask: array<u32>;

@compute @workgroup_size(${l})
fn main(
  @builtin(local_invocation_index) localInvocationIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  ${r(i.dispatchLayout,l)}
  if (index >= ELEMENT_COUNT) {
    return;
  }
  outputMask[OUTPUT_OFFSET + index] = select(0u, 1u, ${d});
}`,h={},g=[];for(let[e,t]of i.inputs.entries())h[`input${e}`]=t,g.push({buffer:t,usage:`storage-read`});return h.outputMask=i.output,g.push({buffer:i.output,usage:`storage-write`}),s.push(t({id:i.id,resources:g,compile:({device:e})=>{let t=new n(e,{id:i.id,source:p,shaderLayout:{bindings:Object.keys(h).map((e,t)=>({name:e,type:`storage`,group:0,location:t}))}});return{encode:({computePass:e,getBuffer:n})=>{let r={};for(let[e,t]of Object.entries(h))r[e]=o(t,n);t.dispatch(e,{bindings:r,x:i.dispatchLayout.x,y:i.dispatchLayout.y,z:i.dispatchLayout.z})},destroy:()=>t.destroy()}}})),s}function m(e,t){switch(e){case`and`:return t.map(e=>`(${e})`).join(` && `);case`or`:return t.map(e=>`(${e})`).join(` || `);case`xor`:return`(${t.map(e=>`select(0u, 1u, ${e})`).join(` ^ `)}) != 0u`;case`difference`:return[`(${t[0]})`,...t.slice(1).map(e=>`!(${e})`)].join(` && `);case`not`:return`!(${t[0]})`}}export{d as n,u as t};