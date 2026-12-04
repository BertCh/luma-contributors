import{rt as e}from"./dist-DkmyNt-b.js";import{f as t,l as n,o as r}from"./analysis-validation-error-CvcPbFHS.js";import{d as i,g as a,m as o,y as s}from"./construction-snapshot-DoJVhTks.js";import{i as c,n as l,t as u}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{n as d,t as f}from"./graph-vector-view-utils-yrbf6rx_.js";import{n as p,t as m}from"./gpu-command-dispatch-metadata-DJKMHSaj.js";import{t as h}from"./gpu-subgroup-utils-QYBHgloD.js";import{n as g}from"./gpu-chunk-utils-DgInFgjk.js";var _=16384,v=new WeakMap;function y(e){let t=e,n=v.get(t);return n||(n=new b(e),v.set(t,n)),n}var b=class{id;graph;buffer;capacityByteLength;nextByteOffset=0;slots=new Map;views=new Map;constructor(t,n=`gpu-value-arena`,r=_){if(this.id=n,this.graph=t,!Number.isSafeInteger(r)||r<=0||r%4!=0)throw Error(`${this.id} capacityByteLength must be a positive multiple of 4`);this.capacityByteLength=r,this.buffer=t.createTransientBuffer({id:`${this.id}-buffer`,byteLength:r,usage:e.STORAGE|e.COPY_SRC|e.COPY_DST})}allocate(e,t){if(!e)throw Error(`${this.id} slot id must not be empty`);if(this.slots.has(e))throw Error(`${this.id} slot "${e}" already exists`);if(![`float32`,`uint32`,`sint32`].includes(t))throw Error(`${this.id} unsupported slot format ${t}`);if(this.nextByteOffset+4>this.capacityByteLength)throw Error(`${this.id} capacity exceeded while allocating "${e}"`);let r=Object.freeze({id:e,format:t,byteOffset:this.nextByteOffset});return this.nextByteOffset+=4,this.slots.set(e,r),this.views.set(e,new n(this.buffer,{format:t,length:1,byteOffset:r.byteOffset,byteStride:4,rowByteLength:4})),r}get(e){return this.slots.get(e)}getSlots(){return Object.freeze([...this.slots.values()])}getView(e){let t=this.views.get(e.id);if(!t)throw Error(`${this.id} does not contain slot "${e.id}"`);return t}get byteLength(){return this.nextByteOffset}get size(){return this.slots.size}get availableByteLength(){return this.capacityByteLength-this.nextByteOffset}},x=class{id;format;arena;slot;constructor(e,t){this.id=t.id,this.format=t.format,this.arena=e,this.slot=t}get byteOffset(){return this.slot.byteOffset}get wordOffset(){return this.slot.byteOffset>>>2}get view(){return this.arena.getView(this.slot)}};function S(e,t,n){let r=y(e);return new x(r,r.allocate(t,n))}function C(e){switch(e){case`float32`:return`f32`;case`uint32`:return`u32`;case`sint32`:return`i32`}}function w(e,t=`gpuValues`){let n=`${t}[${e.wordOffset}u]`;switch(e.format){case`float32`:return`bitcast<f32>(${n})`;case`uint32`:return n;case`sint32`:return`bitcast<i32>(${n})`}}function T(e,t,n=`gpuValues`){let r=`${n}[${e.wordOffset}u]`;switch(e.format){case`float32`:return`${r} = bitcast<u32>(${t});`;case`uint32`:return`${r} = ${t};`;case`sint32`:return`${r} = bitcast<u32>(${t});`}}function E(e,t,n=`gpuValues`){return`@group(${e}) @binding(${t}) var<storage, read_write> ${n}: array<u32>;`}var D=class{id;active;workgroups;dispatchBuffer;constructor(t,n){if(this.id=n.id,this.active=n.active,this.workgroups=n.workgroups,n.active.arena.graph!==t)throw Error(`${this.id} active scalar must belong to target graph`);this.dispatchBuffer=t.createTransientBuffer({id:`${this.id}-dispatch`,byteLength:12,usage:e.STORAGE|e.INDIRECT|e.COPY_SRC})}getUpdateCommandNodes(e,t=`${this.id}-update`){if(this.active.arena.graph!==e)throw Error(`${this.id} active scalar must belong to target graph`);let n=this.active.arena.buffer,[i,a,o]=this.workgroups,s=`${E(0,0)}
@group(0) @binding(1) var<storage, read_write> dispatch: array<u32>;
@compute @workgroup_size(1)
fn main() {
  let enabled = ${w(this.active)} != 0u;
  dispatch[0] = select(0u, ${i}u, enabled);
  dispatch[1] = ${a}u;
  dispatch[2] = ${o}u;
}`;return[r({id:t,workload:{operation:`GPUScalarDispatchGate`,commandCount:1,maximumWorkgroupCount:1,maximumInvocationCount:1,readByteLength:4,writeByteLength:12},resources:[{buffer:n,usage:`storage-read`},{buffer:this.dispatchBuffer,usage:`storage-write`}],compile:({device:e})=>{let r=new c(e,{id:t,source:s,shaderLayout:{bindings:[{name:`gpuValues`,type:`read-only-storage`,group:0,location:0},{name:`dispatch`,type:`storage`,group:0,location:1}]}});return{encode:({computePass:e,getBuffer:t})=>{let i={gpuValues:t(n),dispatch:t(this.dispatchBuffer)};r.dispatch(e,{bindings:i,x:1,y:1,z:1})},destroy:()=>r.destroy()}}})]}get condition(){return{id:`${this.id}-active`,source:`gpu`,mode:`indirect`,buffer:this.dispatchBuffer}}};function O(e,t,n){return t.flatMap(t=>{let r=m(t);if(t.type!==`compute`||t.condition||!r)throw Error(`Gated primitives must expose unconditional compute nodes with exact dispatch geometry`);let i=new D(e,{id:`${t.id}-gate`,active:n,workgroups:r});return[...i.getUpdateCommandNodes(e).map(e=>p(e,[1,1,1])),{...t,condition:i.condition}]})}var k=class{id;operation;left;right;output;constructor(e){this.id=e.id??`gpu-scalar-${e.operation}`,this.operation=e.operation,this.left=e.left,this.right=e.right,this.output=e.output,A(this)}getCommandNodes(e){let t=this.left.arena;if(this.right&&this.right.arena!==t)throw Error(`${this.id} operands must belong to the same GPUValueArena`);if(this.output.arena!==t)throw Error(`${this.id} output must belong to the same GPUValueArena`);if(t.graph!==e)throw Error(`${this.id} scalars must belong to the target graph`);let n=t.buffer,i=j(this);return[p(r({id:this.id,workload:{operation:`GPUScalarCompute`,commandCount:1,maximumWorkgroupCount:1,maximumInvocationCount:1,readByteLength:this.right?8:4,writeByteLength:4},resources:[{buffer:n,usage:`storage-write`}],compile:({device:e})=>{let t=new c(e,{id:this.id,source:i,shaderLayout:{bindings:[{name:`gpuValues`,type:`storage`,group:0,location:0}]}});return{encode:({computePass:e,getBuffer:r})=>{let i={gpuValues:r(n)};t.dispatch(e,{bindings:i,x:1,y:1,z:1})},destroy:()=>t.destroy()}}}),[1,1,1])]}};function A(e){let t=e.operation===`copy`||e.operation===`sqrt`,n=N(e.operation);if(!t&&!e.right)throw Error(`${e.id} ${e.operation} requires a right operand`);if(t&&e.right)throw Error(`${e.id} ${e.operation} does not accept a right operand`);if(e.right&&e.right.format!==e.left.format)throw Error(`${e.id} input scalar formats must match`);if(e.operation===`sqrt`&&e.left.format!==`float32`)throw Error(`${e.id} sqrt currently requires float32 input`);if(n){if(e.output.format!==`uint32`)throw Error(`${e.id} comparison output must be uint32`)}else if(e.output.format!==e.left.format)throw Error(`${e.id} arithmetic output format must match input format`)}function j(e){let t=w(e.left),n=e.right?w(e.right):void 0,r=M(e.operation,t,n);return`${E(0,0)}\n@compute @workgroup_size(1) fn main(){${T(e.output,r)}}`}function M(e,t,n){switch(e){case`copy`:return t;case`add`:return`(${t} + ${n})`;case`subtract`:return`(${t} - ${n})`;case`multiply`:return`(${t} * ${n})`;case`divide`:return`(${t} / ${n})`;case`sqrt`:return`sqrt(${t})`;case`min`:return`min(${t}, ${n})`;case`max`:return`max(${t}, ${n})`;case`equal`:return`select(0u,1u,${t} == ${n})`;case`not-equal`:return`select(0u,1u,${t} != ${n})`;case`less-than`:return`select(0u,1u,${t} < ${n})`;case`less-than-or-equal`:return`select(0u,1u,${t} <= ${n})`;case`greater-than`:return`select(0u,1u,${t} > ${n})`;case`greater-than-or-equal`:return`select(0u,1u,${t} >= ${n})`}}function N(e){return[`equal`,`not-equal`,`less-than`,`less-than-or-equal`,`greater-than`,`greater-than-or-equal`].includes(e)}var P=class{props;id;constructor(e){this.props=e,this.id=e.id??`${e.output.id}-literal`}getCommandNodes(e){let{output:t,value:n}=this.props;if(t.arena.graph!==e)throw Error(`${this.id} output must belong to target graph`);let i=t.format===`float32`?`f32(${n})`:t.format===`uint32`?`${n}u`:`${n}i`,a=`
${E(0,0)}

@compute @workgroup_size(1)
fn main() {
  ${T(t,i)}
}
`,o=t.arena.buffer;return[p(r({id:this.id,workload:{operation:`GPUScalarLiteral`,commandCount:1,maximumWorkgroupCount:1,maximumInvocationCount:1,readByteLength:0,writeByteLength:4},resources:[{buffer:o,usage:`storage-write`}],compile:({device:e})=>{let t=new c(e,{id:this.id,source:a,shaderLayout:{bindings:[{name:`gpuValues`,type:`storage`,group:0,location:0}]}});return{encode:({computePass:e,getBuffer:n})=>{let r={gpuValues:n(o)};t.dispatch(e,{bindings:r,x:1,y:1,z:1})},destroy:()=>t.destroy()}}}),[1,1,1])]}},F=256,I=class e{props;id;constructor(e){this.props=e,this.id=e.id??`gpu-vector-scalar-madd`;for(let[t,n]of Object.entries({input:e.input,addend:e.addend,output:e.output}))for(let e of d(n))s(e,[`float32`],`${this.id} ${t}`);if(e.input.length!==e.addend.length||e.input.length!==e.output.length)throw Error(`${this.id} vector lengths must match`)}getCommandNodes(n){let{input:i,scale:s,addend:d,output:m,gate:h}=this.props;if(i instanceof t||d instanceof t||m instanceof t)return f(n,[i,d,m]).flatMap(([t,r,i],a)=>new e({id:`${this.id}-chunk-${a}`,input:t,addend:r,output:i,scale:s,gate:h}).getCommandNodes(n));if([i,d,m].some(e=>e.buffer.graph!==n)||s.arena.graph!==n)throw Error(`${this.id} resources must belong to target graph`);if(m.length===0)return[];let g=s.arena.buffer,_=u(`GPUVectorScalarMADD`,m.length,F,n.device.limits.maxComputeWorkgroupsPerDimension),v=i===m?`outputValues`:`inputValues`,y=d===m?`outputValues`:`addendValues`,b=`
const LENGTH: u32 = ${m.length}u;
const I: u32 = ${a(i)}u;
const A: u32 = ${a(d)}u;
const O: u32 = ${a(m)}u;

${i===m?``:`@group(0) @binding(0) var<storage, read> inputValues: array<f32>;`}
${d===m?``:`@group(0) @binding(1) var<storage, read> addendValues: array<f32>;`}
@group(0) @binding(2) var<storage, read_write> outputValues: array<f32>;
${E(0,3)}

@compute @workgroup_size(${F})
fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${l(_,F)}
  if (index >= LENGTH) {
    return;
  }

  let x = ${v}[I + index];
  let y = ${y}[A + index];
  outputValues[O + index] = ${w(s)} * x + y;
}
`,x=[p(r({id:this.id,workload:{operation:`GPUVectorScalarMADD`,commandCount:1,maximumWorkgroupCount:_.x*_.y*_.z,maximumInvocationCount:_.x*_.y*_.z*F,readByteLength:i.length*8+4,writeByteLength:m.length*4},resources:[...i===m?[]:[{buffer:i,usage:`storage-read`}],...d===m?[]:[{buffer:d,usage:`storage-read`}],{buffer:m,usage:i===m||d===m?`storage-read-write`:`storage-write`},{buffer:g,usage:`storage-read`}],compile:({device:e})=>{let t=new c(e,{id:this.id,source:b,shaderLayout:{bindings:[...i===m?[]:[{name:`inputValues`,type:`read-only-storage`,group:0,location:0}],...d===m?[]:[{name:`addendValues`,type:`read-only-storage`,group:0,location:1}],{name:`outputValues`,type:`storage`,group:0,location:2},{name:`gpuValues`,type:`read-only-storage`,group:0,location:3}]}});return{encode:({computePass:e,getBuffer:n})=>{let r={...i===m?{}:{inputValues:o(i,n)},...d===m?{}:{addendValues:o(d,n)},outputValues:o(m,n),gpuValues:n(g)};t.dispatch(e,{bindings:r,x:_.x,y:_.y,z:_.z})},destroy:()=>t.destroy()}}}),[_.x,_.y,_.z])];return h?O(n,x,h.active):x}};function L(e){if(!Number.isSafeInteger(e)||e<1)throw Error(`reduction length must be positive`);let t=[];do e=Math.ceil(e/256),t.push(e);while(e>1);return t}function R(e,t){let n=[],r=t.input,a=t.inputB===r?void 0:t.inputB,o=t.inputB===r;for(let[s,c]of L(r.length).entries()){let l=c>1?i(e,`${t.id}-partials-${s}`,`float32`,c):void 0;n.push(z(e,{id:`${t.id}-level-${s}`,input:r,inputB:a,square:o,output:l,finalScalar:l?void 0:t.output,accumulate:t.accumulate})),l&&(r=l),a=void 0,o=!1}return n}function z(e,t){let n=t.output?.length??1,i=g(n,e.device.limits.maxComputeWorkgroupsPerDimension),a=t.finalScalar?.arena.buffer,s=t.inputB?2:1,l=B(t,i,h(e.device,{requiresSubgroupId:!0})===`subgroups`);return p(r({id:t.id,workload:{operation:`GPUDotProductScalar`,commandCount:1,maximumWorkgroupCount:i.x*i.y*i.z,maximumInvocationCount:i.x*i.y*i.z*256,readByteLength:t.input.length*4*(t.inputB?2:1),writeByteLength:n*4},resources:[{buffer:t.input,usage:`storage-read`},...t.inputB?[{buffer:t.inputB,usage:`storage-read`}]:[],...t.output?[{buffer:t.output,usage:`storage-write`}]:[],...a?[{buffer:a,usage:`storage-read-write`}]:[]],compile:({device:e})=>{let n=new c(e,{id:t.id,source:l,shaderLayout:{bindings:[{name:`inputValues`,type:`read-only-storage`,group:0,location:0},...t.inputB?[{name:`inputBValues`,type:`read-only-storage`,group:0,location:1}]:[],{name:t.output?`outputValues`:`gpuValues`,type:`storage`,group:0,location:s}]}});return{encode:({computePass:e,getBuffer:r})=>{let s={inputValues:o(t.input,r)};t.inputB&&(s.inputBValues=o(t.inputB,r)),t.output&&(s.outputValues=o(t.output,r)),a&&(s.gpuValues=r(a)),n.dispatch(e,{bindings:s,...i})},destroy:()=>n.destroy()}}}),[i.x,i.y,i.z])}function B(e,t,n){let r=e.inputB?2:1,i=`inputValues[${a(e.input)}u + index]`,o=e.inputB?`${i} * inputBValues[${a(e.inputB)}u + index]`:e.square?`${i} * ${i}`:i,s=e.output?`outputValues[${a(e.output)}u + groupIndex] = total;`:T(e.finalScalar,e.accumulate?`${w(e.finalScalar)} + total`:`total`);return`${n?`enable subgroups;
requires subgroup_id;
`:``}
@group(0) @binding(0) var<storage, read> inputValues: array<f32>;
${e.inputB?`@group(0) @binding(1) var<storage, read> inputBValues: array<f32>;`:``}
${e.output?`@group(0) @binding(${r}) var<storage, read_write> outputValues: array<f32>;`:E(0,r)}
${n?H:V}
@compute @workgroup_size(256)
fn main(
  @builtin(local_invocation_index) lane: u32,
  @builtin(workgroup_id) workgroupId: vec3u${n?`,
  @builtin(subgroup_invocation_id) subgroupInvocationId: u32,
  @builtin(subgroup_size) subgroupSize: u32,
  @builtin(subgroup_id) subgroupId: u32`:``}
) {
  let groupIndex = workgroupId.x + ${t.x}u * (workgroupId.y + ${t.y}u * workgroupId.z);
  if (groupIndex >= ${e.output?.length??1}u) { return; }
  let index = groupIndex * 256u + lane;
  var value = 0.0;
  if (index < ${e.input.length}u) { value = ${o}; }
  let total = reduceValue(value, lane${n?`, subgroupInvocationId, subgroupSize, subgroupId`:``});
  if (lane == 0u) { ${s} }
}`}var V=`
var<workgroup> reductionScratch: array<f32, 256>;
fn reduceValue(value: f32, lane: u32) -> f32 {
  reductionScratch[lane] = value;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride /= 2u) {
    if (lane < stride) { reductionScratch[lane] += reductionScratch[lane + stride]; }
    workgroupBarrier();
  }
  return reductionScratch[0];
}`,H=`
var<workgroup> subgroupTotals: array<f32, 64>;
fn reduceValue(value: f32, lane: u32, subgroupInvocationId: u32, subgroupSize: u32, subgroupId: u32) -> f32 {
  let subtotal = subgroupAdd(value);
  if (subgroupInvocationId == 0u) { subgroupTotals[subgroupId] = subtotal; }
  workgroupBarrier();
  let subgroupCount = 256u / subgroupSize;
  for (var stride = subgroupCount / 2u; stride > 0u; stride /= 2u) {
    if (lane < stride) { subgroupTotals[lane] += subgroupTotals[lane + stride]; }
    workgroupBarrier();
  }
  return subgroupTotals[0];
}`,U=class{props;id;constructor(e){this.props=e,this.id=e.id??`gpu-dot-product-scalar`;for(let t of[e.left,e.right])for(let e of d(t))s(e,[`float32`],this.id);if(e.left.length!==e.right.length||e.left.length>4294967295)throw Error(`${this.id} inputs must have equal uint32-addressable lengths`)}getCommandNodes(e){let{left:t,right:n,output:r,gate:i}=this.props;if(r.arena.graph!==e||i&&i.active.arena.graph!==e||[t,n].flatMap(d).some(t=>t.buffer.graph!==e))throw Error(`${this.id} resources must belong to target graph`);let a=[],o=0;for(let i of f(e,[t,n]))for(let t=0;t<i[0].length;){let n=Math.min(i[0].length-t,...i.map(n=>Math.floor((e.device.limits.maxStorageBufferBindingSize-(n.byteOffset+t*4)%256)/4)));if(n<1)throw Error(`Dot product span must fit a storage binding`);let s=e.createDataView(i[0].buffer,{format:`float32`,byteOffset:i[0].byteOffset+t*4,length:n}),c=i[1]===i[0]?s:e.createDataView(i[1].buffer,{format:`float32`,byteOffset:i[1].byteOffset+t*4,length:n});a.push(...R(e,{id:`${this.id}-chunk-${o}`,input:s,inputB:c,output:r,accumulate:o>0})),o++,t+=n}return o||a.push(...new P({id:this.id,output:r,value:0}).getCommandNodes(e)),i?O(e,a,i.active):a}};export{D as a,w as c,E as d,k as i,T as l,I as n,O as o,P as r,S as s,U as t,C as u};