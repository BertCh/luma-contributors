import{f as e,o as t}from"./analysis-validation-error-CvcPbFHS.js";import{i as n,n as r,t as i}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{d as a,f as o,g as s,m as c,p as l,u,v as d}from"./construction-snapshot-DoJVhTks.js";import{t as f}from"./gpu-scan-DYqXBYCv.js";import{n as p,t as m}from"./graph-vector-view-utils-yrbf6rx_.js";var h=256,g=class{id;props;constructor(e){this.id=e.id??`gpu-scan-uint64`,this.props=Object.freeze({...e,id:this.id}),v(this.props)}getCommandNodes(t){let n=[],r=this.props;for(let e of[r.inputLow,r.inputHigh,r.outputLow,r.outputHigh])if(p(e).some(e=>e.buffer.graph!==t))throw Error(`${this.id} views must belong to the target graph`);if(r.inputLow.length===0)return n;let i=l(t,r.outputLow,r.inputLow.length),o=l(t,r.outputHigh,r.inputLow.length);n.push(...new f({id:`${this.id}-low`,input:r.inputLow,output:i,mode:`inclusive`}).getCommandNodes(t));let s=r.inputHigh instanceof e?u(t,`${this.id}-adjusted-high`,r.inputHigh):a(t,`${this.id}-adjusted-high`,`uint32`,r.inputHigh.length),c=m(t,[r.inputHigh,i,s]),d;for(let[e,[r,i,a]]of c.entries())n.push(..._(t,`${this.id}-carry-${e}`,r,i,a,d)),d=t.createDataView(i.buffer,{format:`uint32`,length:1,byteOffset:i.byteOffset+(i.length-1)*4});return n.push(...new f({id:`${this.id}-high`,input:s,output:o,mode:`inclusive`}).getCommandNodes(t)),n}};function _(e,a,o,l,u,d){let f=[],p=o.length,m=i(`GPUScanUint64`,p,h,e.device.limits.maxComputeWorkgroupsPerDimension),g=`const LENGTH: u32 = ${p}u;
const INPUT_HIGH_OFFSET: u32 = ${s(o)}u;
const PREFIX_LOW_OFFSET: u32 = ${s(l)}u;
const OUTPUT_OFFSET: u32 = ${s(u)}u;
@group(0) @binding(0) var<storage, read> inputHigh: array<u32>;
@group(0) @binding(1) var<storage, read> prefixLow: array<u32>;
@group(0) @binding(2) var<storage, read_write> adjustedHigh: array<u32>;
${d?`@group(0) @binding(3) var<storage, read> previousLow: array<u32>;`:``}
@compute @workgroup_size(${h})
fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${r(m,h)}
  if (index >= LENGTH) {
    return;
  }
  var preceding = ${d?`previousLow[${s(d)}u]`:`0u`};
  if (index > 0u) {
    preceding = prefixLow[PREFIX_LOW_OFFSET + index - 1u];
  }
  let carry = select(0u, 1u, prefixLow[PREFIX_LOW_OFFSET + index] < preceding);
  adjustedHigh[OUTPUT_OFFSET + index] = inputHigh[INPUT_HIGH_OFFSET + index] + carry;
}`;return f.push(t({id:a,workload:{operation:`GPUScanUint64`,commandCount:1,maximumWorkgroupCount:Math.ceil(p/h),maximumInvocationCount:Math.ceil(p/h)*h,readByteLength:(p*2+ +!!d)*Uint32Array.BYTES_PER_ELEMENT,writeByteLength:p*Uint32Array.BYTES_PER_ELEMENT},resources:[{buffer:o,usage:`storage-read`},{buffer:l,usage:`storage-read`},{buffer:u,usage:`storage-write`},...d?[{buffer:d,usage:`storage-read`}]:[]],compile:({device:e})=>{let t=new n(e,{id:a,source:g,shaderLayout:{bindings:[{name:`inputHigh`,type:`read-only-storage`,group:0,location:0},{name:`prefixLow`,type:`read-only-storage`,group:0,location:1},{name:`adjustedHigh`,type:`storage`,group:0,location:2},...d?[{name:`previousLow`,type:`read-only-storage`,group:0,location:3}]:[]]}});return{encode:({computePass:e,getBuffer:n})=>{let r={inputHigh:c(o,n),prefixLow:c(l,n),adjustedHigh:c(u,n)};d&&(r.previousLow=c(d,n)),t.dispatch(e,{bindings:r,x:m.x,y:m.y,z:m.z})},destroy:()=>t.destroy()}}})),f}function v(e){for(let[t,n]of Object.entries({inputLow:e.inputLow,inputHigh:e.inputHigh,outputLow:e.outputLow,outputHigh:e.outputHigh}))for(let r of p(n))d(r,`${e.id} ${t}`);if(e.inputHigh.length!==e.inputLow.length||e.outputLow.length<e.inputLow.length||e.outputHigh.length<e.inputLow.length)throw Error(`${e.id} inputs must match and outputs must cover every input row`);let t=p(e.inputLow),n=p(e.inputHigh),r=p(e.outputLow),i=p(e.outputHigh);if(r.some(e=>[...t,...n,...i].some(t=>t.buffer===e.buffer))||i.some(e=>t.some(t=>t.buffer===e.buffer)))throw Error(`${e.id} split-word outputs must use safe separate buffers`);for(let t of[r,i])for(let[n,r]of t.entries())if(t.slice(0,n).some(e=>o(e,r)))throw Error(`${e.id} output chunks must not overlap`)}export{g as t};